"""Splitting a batch is right when the ANSWER was too long and futile when the
THINKING was.

Found by running a preview on DeepSeek V4 Pro at reasoning level `max`
(2026-08-11, job 62ca30ac, chapter c002 of *Stev*, 117 blocks / 2 batches):

    20:02:56  request sent
    20:06:56  16 001 of 16 001 output tokens on hidden reasoning, finish=length
              Could not extract JSON (raw=0 chars)
              Batch 0-63: splitting into 32+32

Four minutes, a full ceiling's worth of billed output, and not one character of
translation. Then the split path — correct for its own case and exactly wrong
for this one, because **reasoning is billed per REQUEST, not per block**. Each
half thinks just as long and hits the same wall, so a 64-block batch becomes a
binary tree of 127 doomed calls:

    64 → 32+32 → 16×4 → 8×8 → 4×16 → 2×32 → 1×64

The user cancelled after the first split. Had they not, one chapter would have
cost ~2 000 000 output tokens to produce nothing.

The fix distinguishes the two cases and stops the run on the second, because the
cause is a SETTING: the next batch would do the same thing, and so would the
next book.
"""
from __future__ import annotations

import pytest

import app.jobs as jobs_mod
from app.translator import (
    _REASONING_BOUND_SHARE,
    ReasoningFilledOutputCap,
    _translate_batch,
)


class _Details:
    def __init__(self, reasoning_tokens):
        self.reasoning_tokens = reasoning_tokens


class _Usage:
    def __init__(self, completion, reasoning, prompt=7643):
        self.completion_tokens = completion
        self.prompt_tokens = prompt
        self.completion_tokens_details = _Details(reasoning)


class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content, finish):
        self.message = _Msg(content)
        self.finish_reason = finish


class _Response:
    """A provider reply, shaped like the one the field case produced."""

    def __init__(self, *, content, finish, completion, reasoning):
        self.choices = [_Choice(content, finish)]
        self.usage = _Usage(completion, reasoning)


def _truncated_response(*, completion, reasoning, content=""):
    return _Response(content=content, finish="length",
                     completion=completion, reasoning=reasoning)


BLOCKS = [{"id": i, "html": f"<p>Block {i}</p>"} for i in range(64)]


@pytest.fixture()
def calls(monkeypatch):
    """Record every LLM call the batch path makes, so a split cascade is
    countable rather than inferred.

    Patched at `_acompletion_with_backoff` — the provider call itself — and NOT
    at `_post_blocks_to_llm`, which is where the truncation is detected and
    classified. Stubbing that one out replaces the code under test with the
    test's own opinion of it; an earlier version of this file did exactly that
    and proved nothing.
    """
    seen: list[int] = []

    def _make(response):
        async def _fake(*_a, **_k):
            seen.append(1)
            return response
        return _fake

    return seen, _make


@pytest.mark.asyncio
async def test_a_reasoning_bound_truncation_raises_instead_of_splitting(calls, monkeypatch):
    """The field case, reproduced: the whole ceiling on thinking, no output."""
    seen, make = calls
    monkeypatch.setattr(
        "app.translator._acompletion_with_backoff",
        make(_truncated_response(completion=16001, reasoning=16001)),
        raising=False,
    )

    with pytest.raises(ReasoningFilledOutputCap) as err:
        await _translate_batch(BLOCKS, "Swedish", "deepseek/deepseek-v4-pro", None, "")

    # ONE call. Not 127.
    assert len(seen) == 1, (
        f"the split cascade ran anyway — {len(seen)} calls made, each paying a "
        f"full output ceiling to produce nothing"
    )
    msg = str(err.value)
    assert "reasoning" in msg.lower()
    assert "Advanced" in msg, (
        "the error does not name where the setting is — the user can fix this "
        "in ten seconds and no retry policy can"
    )


@pytest.mark.asyncio
async def test_an_answer_bound_truncation_still_splits(calls, monkeypatch):
    """D-087's case must be untouched. A long ANSWER is exactly what splitting
    fixes, and breaking that to fix the other one would trade a rare failure for
    a common one."""
    seen, make = calls
    # Truncated with barely any reasoning: the answer itself did not fit.
    monkeypatch.setattr(
        "app.translator._acompletion_with_backoff",
        make(_truncated_response(completion=16000, reasoning=120)),
        raising=False,
    )

    result = await _translate_batch(
        BLOCKS, "Swedish", "deepseek/deepseek-v4-pro", None, "")

    assert result is None       # nothing survived, but that is the rescue's job
    assert len(seen) > 1, (
        "an answer-bound truncation no longer splits — D-087's behaviour was "
        "broken while fixing the reasoning case"
    )


@pytest.mark.asyncio
async def test_the_boundary_is_where_the_constant_says(calls, monkeypatch):
    """Just under the share splits; at it, raises. Pinned because the constant
    is a judgement call and the two behaviours are opposites."""
    seen, make = calls
    just_under = int(16000 * _REASONING_BOUND_SHARE) - 100
    monkeypatch.setattr(
        "app.translator._acompletion_with_backoff",
        make(_truncated_response(completion=16000, reasoning=just_under)),
        raising=False,
    )
    await _translate_batch(BLOCKS, "Swedish", "deepseek/deepseek-v4-pro", None, "")
    assert len(seen) > 1, "just under the threshold must still split"

    seen.clear()
    at_share = int(16000 * _REASONING_BOUND_SHARE) + 100
    monkeypatch.setattr(
        "app.translator._acompletion_with_backoff",
        make(_truncated_response(completion=16000, reasoning=at_share)),
        raising=False,
    )
    with pytest.raises(ReasoningFilledOutputCap):
        await _translate_batch(BLOCKS, "Swedish", "deepseek/deepseek-v4-pro", None, "")
    assert len(seen) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("share", [0.2, 0.4, 0.6, 0.8])
async def test_a_mixed_truncation_still_splits(calls, monkeypatch, share: float):
    """A long answer that had SOME thinking in front of it is the ordinary case,
    and splitting is what fixes it.

    Hardcoded shares, deliberately not derived from `_REASONING_BOUND_SHARE`:
    the boundary test above reads the constant, so it moves with it and cannot
    notice the threshold being lowered. This one pins the BEHAVIOUR — a batch
    that is 80% reasoning and 20% answer still has an answer, and aborting the
    user's book over it would be the fix doing more damage than the bug.
    """
    seen, make = calls
    monkeypatch.setattr(
        "app.translator._acompletion_with_backoff",
        make(_truncated_response(completion=16000, reasoning=int(16000 * share))),
        raising=False,
    )
    await _translate_batch(BLOCKS, "Swedish", "deepseek/deepseek-v4-pro", None, "")
    assert len(seen) > 1, (
        f"a truncation that was {share:.0%} reasoning aborted the run instead "
        f"of splitting — the threshold has been lowered into the range where "
        f"ordinary over-long answers live"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [object(), "16000", 3.5, None])
async def test_a_non_numeric_reasoning_count_cannot_crash_the_handler(
    calls, monkeypatch, bad,
):
    """This runs on the failure path. A provider reporting `reasoning_tokens` as
    anything but an int — or a test double that auto-creates the attribute —
    must not raise inside the handler and turn a recoverable truncation into a
    crashed job. Found by an existing D-087 test whose MagicMock response made
    the comparison explode."""
    seen, make = calls
    resp = _truncated_response(completion=16000, reasoning=bad)
    monkeypatch.setattr("app.translator._acompletion_with_backoff", make(resp), raising=False)

    await _translate_batch(BLOCKS, "Swedish", "deepseek/deepseek-v4-pro", None, "")
    assert len(seen) > 1, (
        "an unreadable reasoning count stopped the split — unknown must mean "
        "'not reasoning-bound' and keep the old behaviour"
    )


@pytest.mark.asyncio
async def test_a_provider_without_reasoning_counts_is_unaffected(calls, monkeypatch):
    """Not every provider reports reasoning tokens. Absent counts must read as
    "not reasoning-bound" and split as before — never as a reason to abort a run
    that was working."""
    seen, make = calls
    resp = _truncated_response(completion=16000, reasoning=None)
    resp.usage.completion_tokens_details = None
    monkeypatch.setattr("app.translator._acompletion_with_backoff", make(resp), raising=False)

    await _translate_batch(BLOCKS, "Swedish", "mistral/mistral-large-latest", None, "")
    assert len(seen) > 1, (
        "a provider that reports no reasoning tokens stopped splitting — the "
        "absence of a number must not be read as a reasoning problem"
    )


def test_the_abort_is_classified_as_fatal_not_transient() -> None:
    """It must reach status=failed with its message, not be retried by the
    backoff or counted as a provider outage. The four errors it joins are all
    "the account or configuration is broken"."""
    jobs_mod._ensure_litellm()
    assert ReasoningFilledOutputCap in jobs_mod._FATAL_TRANSLATION_ERRORS

    from app.translator import RescueProviderOutage
    assert not issubclass(ReasoningFilledOutputCap, RescueProviderOutage), (
        "classified as a provider outage — that path ends the job "
        "'interrupted' and offers Resume, which would repeat the burn"
    )


def test_the_chapter_loop_re_raises_it() -> None:
    """`translate_chapter` promises never to raise, so the loop's handler order
    is what decides whether this reaches the user or is swallowed into a chapter
    written in the source language."""
    src = (jobs_mod.__file__ and open(jobs_mod.__file__, encoding="utf-8").read())
    loop = src.split("except _FATAL_TRANSLATION_ERRORS:", 1)
    assert len(loop) > 1, "the fatal re-raise arm is gone from the chapter loop"
    assert loop[1].lstrip().startswith("raise"), (
        "the fatal arm no longer re-raises — a configuration fault would be "
        "logged and the chapter written in the source language"
    )
