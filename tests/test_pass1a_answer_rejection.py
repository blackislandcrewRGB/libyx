"""P1: a Pass 1a that answers in the wrong field gets asked again.

The self-correction retry has always been sitting in `_call_json_schema`, and
the collapse measured in `docs/PASS1A_FIELD_COLLAPSE_INVESTIGATION.md` could
never reach it: every `FastGlossary` field carries a default (D-316 — a required
field the narrowed prompt never mentions would fail on the first well-behaved
model), so an answer holding only `idiomatic_phrases` is structurally VALID.

`accept` is the second gate. It asks the caller, which knows what it requested,
rather than making the schema claim fields are required when the prompt may not
have asked for them.

THE TWO PATHS END DIFFERENTLY, and that is the point of the separate exception:
an unparseable answer that runs out of retries RAISES, because it is nothing; a
rejected answer that runs out of retries is RETURNED, because a third of a
glossary beats none and the candidate and term passes can still build on it.
"""

from __future__ import annotations

import json
import logging
from unittest.mock import patch

import pytest

import app.glossary as G
from app.glossary import FastGlossary, pass1a_answer_rejection

_COLLAPSED = json.dumps({"idiomatic_phrases": [
    {"phrase": "in the feed", "suggested_translation": "i flödet",
     "frequency": "common", "context": "c"}]})
_COMPLETE = json.dumps({
    "names": ["Mensah"],
    "terms": [{"term": "governor module", "description": "d"}],
    "idiomatic_phrases": [
        {"phrase": "in the feed", "suggested_translation": "i flödet",
         "frequency": "common", "context": "c"}],
})


def _response(payload: str):
    class _Msg:
        content = payload
        tool_calls = None

    class _Choice:
        message = _Msg()
        finish_reason = "stop"

    class _Usage:
        prompt_tokens = 10
        completion_tokens = 10
        total_tokens = 20

    class _Resp:
        choices = [_Choice()]
        usage = _Usage()

    return _Resp()


async def _run(payloads, *, asked=(True, True, True), retries=1):
    """Drive `_call_json_schema` over a scripted list of model answers.

    Records every call rather than raising on an unexpected one: a mock that
    raises turns "called twice when it should have been called once" into a
    green test somewhere else (`feedback_mutation_harness`).
    """
    sent: list[dict] = []
    replies = list(payloads)

    async def fake(**kwargs):
        sent.append(kwargs)
        return _response(replies[min(len(sent) - 1, len(replies) - 1)])

    with patch.object(G, "_acompletion_with_backoff", fake):
        out = await G._call_json_schema(
            model="claude-haiku-4-5-20251001",
            system_prompt="p", user_content="book",
            schema=FastGlossary.model_json_schema(),
            schema_name="FastGlossary", max_tokens=100, caller="t",
            validate_with=FastGlossary, max_validation_retries=retries,
            accept=lambda r: pass1a_answer_rejection(
                r, asked_names=asked[0], asked_terms=asked[1],
                asked_idioms=asked[2]),
        )
    return out, sent


# ── The rule ─────────────────────────────────────────────────────────────────

def test_the_measured_collapse_is_rejected():
    """The shape that started this: 0 names, 0 terms, idioms only."""
    reason = pass1a_answer_rejection(
        FastGlossary.model_validate(json.loads(_COLLAPSED)),
        asked_names=True, asked_terms=True, asked_idioms=True)
    assert reason and "names" in reason and "terms" in reason


def test_the_rule_fires_on_a_single_missing_field():
    """Deliberately aggressive, and measured: `idiomatic_phrases` is written by
    Pass 1a alone, and 1 of 69 stored glossaries has none — so the false-positive
    cost is ~1.4 % of books paying for one extra call. The false NEGATIVE costs
    the names and terms of a whole book, on 11 of 15 measured calls."""
    partial = FastGlossary.model_validate(json.loads(_COMPLETE))
    partial.idiomatic_phrases = []
    assert pass1a_answer_rejection(
        partial, asked_names=True, asked_terms=True, asked_idioms=True)


def test_a_complete_answer_is_accepted():
    assert pass1a_answer_rejection(
        FastGlossary.model_validate(json.loads(_COMPLETE)),
        asked_names=True, asked_terms=True, asked_idioms=True) is None


def test_a_field_that_was_not_asked_for_cannot_reject():
    """A terms-only run legitimately returns no names — retrying it would bill
    the user twice to be told what they asked for."""
    assert pass1a_answer_rejection(
        FastGlossary.model_validate(
            {"terms": [{"term": "t", "description": "d"}]}),
        asked_names=False, asked_terms=True, asked_idioms=False) is None


# ── The retry ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_collapsed_answer_is_asked_again():
    out, sent = await _run([_COLLAPSED, _COMPLETE])
    assert len(sent) == 2, "the collapse did not reach the retry"
    assert out.names == ["Mensah"], "the retry's better answer was discarded"


@pytest.mark.asyncio
async def test_the_retry_shows_the_model_its_own_answer():
    """The shipped correction prompt is the right correction for this failure —
    it already says required fields must be present and non-empty."""
    _out, sent = await _run([_COLLAPSED, _COMPLETE])
    second = sent[1]["messages"]
    assert any(_COLLAPSED[:40] in str(m.get("content", "")) for m in second), \
        "the retry did not carry the rejected answer back to the model"
    assert any("non-empty" in str(m.get("content", "")) for m in second)


@pytest.mark.asyncio
async def test_a_complete_answer_costs_no_extra_call():
    _out, sent = await _run([_COMPLETE])
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_an_unrescued_answer_is_kept_rather_than_raised():
    """A third of a glossary beats none.

    The candidate pass and the term pass both build on whatever Pass 1a
    returned; raising here would throw away a paid answer AND the two
    supplements' only starting point.
    """
    out, sent = await _run([_COLLAPSED, _COLLAPSED])
    assert len(sent) == 2, "the retry budget was not spent"
    assert out.idiomatic_phrases, "the paid answer was thrown away"
    assert out.names == []


@pytest.mark.asyncio
async def test_the_shortfall_is_still_reported_when_the_retry_fails(caplog):
    with caplog.at_level(logging.WARNING):
        await _run([_COLLAPSED, _COLLAPSED])
    assert any("keeping the incomplete answer" in r.getMessage()
               for r in caplog.records), \
        "an answer kept after a failed retry left no trace"


@pytest.mark.asyncio
async def test_an_unparseable_retry_does_not_destroy_the_short_answer():
    """MEASURED, and it cost a real answer: a rejected Pass 1a whose retry
    returned `idiomatic_phrases` as a JSON-encoded string raised out of the
    validation handler and threw away 20 usable names.

    "A third of a glossary beats none" has to hold ACROSS the retry, not only
    at the end of it — the retry can come back worse than what it corrected.
    """
    out, sent = await _run([_COLLAPSED, '{"names": "not a list"}'])
    assert len(sent) == 2
    assert out.idiomatic_phrases, "the paid, usable answer was discarded"


@pytest.mark.asyncio
async def test_a_schema_failure_still_raises():
    """The two rejections take the same path and must not end the same way.

    An answer that cannot be parsed is nothing, so it raises and lets the caller
    fall back further; a rejected answer is poor but usable. Collapsing the two
    would either throw away usable glossaries or hand callers unparsed junk.
    """
    with pytest.raises(Exception):
        await _run(['{"names": "not a list"}'])


@pytest.mark.asyncio
async def test_zero_retries_still_returns_the_answer():
    out, sent = await _run([_COLLAPSED], retries=0)
    assert len(sent) == 1
    assert out.idiomatic_phrases


def test_the_realtime_pass_wires_the_gate():
    import inspect
    src = inspect.getsource(G.build_glossary_fast)
    assert "accept=" in src and "pass1a_answer_rejection" in src, \
        "Pass 1a stopped gating its own answer"
