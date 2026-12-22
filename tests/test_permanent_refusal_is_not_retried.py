"""A 429 that can never turn into a yes must not be waited on.

Most 429s mean "slow down" and the backoff ladder is the right answer. Two
kinds never are — an account with no money, and a quota the plan does not
include (limit: 0) — and both were classified only AFTER the retries had given
up, three layers above the ladder that was doing the waiting.

MEASURED before the fix, by driving `_acompletion_with_backoff` with each
provider's real billing 429 and recording the sleeps
(docs/BALANCE_EXHAUSTION_INVESTIGATION.md):

    one call        4 HTTP attempts, 110 s of waiting
    one block-batch 3 ladders — 331 s and 12 refused round trips

all of it re-asking a question with a fixed answer, on a screen that says
nothing is wrong. The classification that ends the run, the sentence about
topping up, and the keeping of already-translated chapters are all unchanged —
this only removes the waiting in front of them.

THE RISK, and it is the reason the phrase list is what it is: a marker that
matched a *transient* condition would turn a recoverable blip into an abort.
Providers routinely link to billing docs from throttling errors that are not
billing failures — Google's own daily-quota text does — so every marker has to
mean "there is no money", never "money is mentioned". The last two tests here
are that boundary.
"""

from __future__ import annotations

import asyncio
import inspect

import pytest

import app.translator as T
from app.jobs import _ensure_litellm

litellm = _ensure_litellm()

# What each provider actually sends. Same four the investigation measured.
BILLING = {
    "anthropic": 'Your credit balance is too low to access the Anthropic API.',
    "openai": ("You exceeded your current quota, please check your plan and "
               "billing details. (insufficient_quota)"),
    "google": ("429 RESOURCE_EXHAUSTED. Your prepayment credits are depleted. "
               "Please purchase more."),
    "mistral": '429 {"message":"Insufficient balance"}',
}
ZERO_LIMIT = ("429 RESOURCE_EXHAUSTED: Quota exceeded for quota metric "
              "'free_tier_requests, limit: 0, model: gemini-3.1-pro")
# Real throttling. Must still be retried.
TRANSIENT = {
    "plain": "429 Too Many Requests. Please retry shortly.",
    # The trap: a throttling error that links to billing docs.
    "google daily quota": (
        "429 RESOURCE_EXHAUSTED: Quota exceeded for "
        "generate_requests_per_model_per_day. For more on quotas and billing, "
        "see https://ai.google.dev/gemini-api/docs/rate-limits"
    ),
    "openai tpm": ("Rate limit reached for gpt-5.6 in organization org-x on "
                   "tokens per min (TPM): Limit 30000. Please try again."),
}


def _rate_limit(msg: str) -> Exception:
    return litellm.RateLimitError(message=msg, llm_provider="anthropic", model="m")


# ── The predicate ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("provider", sorted(BILLING))
def test_every_providers_out_of_money_wording_is_permanent(provider):
    assert T._is_permanent_account_error(_rate_limit(BILLING[provider]))


def test_a_zero_quota_is_permanent_too():
    """Not "used up" but "not on your plan" — waiting is wrong in a second way."""
    assert T._is_permanent_account_error(_rate_limit(ZERO_LIMIT))


@pytest.mark.parametrize("label", sorted(TRANSIENT))
def test_real_throttling_is_not_permanent(label):
    """The boundary the whole fix rests on. A false positive here converts a
    blip that would have cleared in ten seconds into an aborted run."""
    assert not T._is_permanent_account_error(_rate_limit(TRANSIENT[label])), label


def test_a_daily_quota_that_mentions_billing_is_still_retried():
    """Stated separately from the parametrised case because it is the specific
    trap the marker list was written against: Google's daily-quota text links
    to a billing page, and "billing" as a bare marker would have caught it."""
    exc = _rate_limit(TRANSIENT["google daily quota"])
    assert not T._is_permanent_account_error(exc)
    from app.jobs import _is_daily_quota_error
    assert _is_daily_quota_error(exc), "…and it is still recognised as a daily quota"


# ── The ladder ───────────────────────────────────────────────────────────────

def _drive(exc_factory) -> tuple[int, list[float]]:
    """Run one `_acompletion_with_backoff` against a stub that always raises.

    Returns (HTTP attempts, the waits the ladder asked for). No network: the
    litellm call is replaced and every sleep is recorded rather than slept.
    """
    slept: list[float] = []
    calls = {"n": 0}
    real_sleep = asyncio.sleep

    async def fake_sleep(d, *a, **k):
        slept.append(float(d))
        return await real_sleep(0)

    async def boom(**kwargs):
        calls["n"] += 1
        raise exc_factory()

    orig_acompletion = litellm.acompletion
    T.asyncio.sleep = fake_sleep
    litellm.acompletion = boom
    try:
        with pytest.raises(Exception):
            asyncio.run(T._acompletion_with_backoff(
                model="claude-opus-4-8",
                messages=[{"role": "user", "content": "x"}],
                _caller="test"))
    finally:
        litellm.acompletion = orig_acompletion
        T.asyncio.sleep = real_sleep
    # The adaptive pre-call delay is sub-second and is not a retry wait.
    return calls["n"], [w for w in slept if w >= 1.0]


def test_an_empty_account_is_asked_exactly_once():
    attempts, waits = _drive(lambda: _rate_limit(BILLING["anthropic"]))
    assert attempts == 1, f"{attempts} refused round trips for a fixed answer"
    assert waits == [], f"waited {sum(waits):.0f}s on a refusal that cannot clear"


def test_a_transient_429_still_gets_the_whole_ladder():
    """The fix must not have quietly disabled retrying."""
    attempts, waits = _drive(lambda: _rate_limit(TRANSIENT["plain"]))
    assert attempts == len(T._RATE_LIMIT_WAITS) + 1 == 4
    assert len(waits) == 3
    assert sum(waits) > 90, "the 10/30/60 ladder should still be roughly 100s"


def test_the_short_circuit_raises_rather_than_returning():
    """The caller's arms are what keep the finished chapters and write the
    sentence about topping up. This may only skip the waiting in front of
    them — swallowing the exception would lose the abort entirely."""
    src = inspect.getsource(T._acompletion_with_backoff)
    arm = src[src.index("if _is_permanent_account_error(exc):"):]
    assert "raise" in arm[: arm.index("jittered =")]


# ── The outer loop ───────────────────────────────────────────────────────────

def test_the_block_batch_loop_stops_resending_too():
    """The inner ladder declining to wait is not enough on its own: the batch
    loop would send the same blocks `_MAX_RETRIES` more times, which is three
    refusals instead of one."""
    for fn in (T._translate_batch, T._polish_batch_with_retries) if hasattr(
            T, "_polish_batch_with_retries") else (T._translate_batch,):
        src = inspect.getsource(fn)
        assert "_is_permanent_account_error(exc)" in src, fn.__name__
        arm = src[src.index("_is_permanent_account_error(exc)"):]
        assert arm[: arm.index("\n\n")].count("break") == 1, fn.__name__


def test_both_retry_loops_in_translator_have_the_guard():
    """Translate and polish each carry their own copy of the loop; a guard in
    one of them is a guard in half the app."""
    src = (T.__file__ and open(T.__file__, encoding="utf-8").read()) or ""
    assert src.count("if _is_permanent_account_error(exc):") == 3, (
        "expected the call ladder plus both block-batch loops")


# ── Nothing downstream moved ────────────────────────────────────────────────

def test_the_user_facing_classification_is_unchanged():
    """jobs.py still owns the wording, and still tells the two apart — "add
    credits" and "upgrade the plan" are different instructions."""
    from app.jobs import _provider_outage_cause

    cause, guidance, _daily, key = _provider_outage_cause(
        _rate_limit(BILLING["google"]), resume_action="Resume")
    assert "out of credits" in cause
    assert "add credits" in guidance.lower()
    assert key == "error.outage.billing"

    cause, guidance, _daily, key = _provider_outage_cause(
        _rate_limit(ZERO_LIMIT), resume_action="Resume")
    assert key == "error.outage.zeroLimit"
    assert "paid tier" in guidance.lower()


def test_jobs_still_exports_the_predicates_under_their_old_names():
    """They moved to translator.py so the ladder could reach them; every caller
    and test addresses them here."""
    from app import jobs
    assert jobs._is_billing_exhausted_error(_rate_limit(BILLING["openai"]))
    assert jobs._is_unavailable_quota_error(_rate_limit(ZERO_LIMIT))
    assert jobs._BILLING_EXHAUSTED_MARKERS
