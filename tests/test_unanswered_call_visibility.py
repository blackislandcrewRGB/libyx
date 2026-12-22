"""A call that never answers costs money. Libyx has to count it and say so.

FIELD MEASUREMENT 2026-09-02 (gpt-5.6-luna + reasoning High). The screen said
`SPENT $0.05`; the OpenAI balance fell $1.39. Reconstructed from the run's own
log, the arithmetic closes to 8%:

    37   calls Libyx started
  + 58   retries the OpenAI SDK made underneath, which nobody configured
  ────
    95   HTTP requests that reached the provider and generated a reply
     3   replies that came back and were booked

`record_usage` prices `response.usage`, and a timed-out call has no response —
so the aggregator was right about everything it saw and blind to 92 requests.
The model finishes generating on the provider's side whether or not the client
is still listening, and bills for it.

Four things are pinned here, one per fix (docs/INVISIBLE_SPEND_INVESTIGATION.md):

  F1  one retry ladder. `max_retries=0` goes on the wire, so the SDK cannot
      multiply Libyx's three attempts into nine billed generations.
  F2  sent / answered / unanswered are counted, including the final attempt,
      which raises instead of sleeping and was the easiest one to miss.
  F3  the unanswered calls get a PRICE RANGE, and it never touches `cost_usd`.
  F5  the streak resets on a reply — a run that recovers must stop accusing.
"""
from __future__ import annotations

import asyncio

import pytest

import app.translator as tr

# The module is imported lazily inside _ensure_litellm, so there is no
# `tr._litellm` to patch — the call site holds a local. Patching the real
# module is therefore the honest seam, and this call is also what populates
# `_PROVIDER_ERRORS`, without which the retry ladder catches nothing.
litellm = tr._ensure_litellm()


@pytest.fixture(autouse=True)
def _clean_stats():
    tr.reset_call_stats()
    yield
    tr.reset_call_stats()


def _timeout(model: str = "gpt-5.6-luna") -> Exception:
    return litellm.Timeout(f"{model} took too long", model=model,
                           llm_provider="openai")


class _Reply:
    """The shape _log_response_diagnostics tolerates: no usage, no headers."""
    usage = None
    model = "gpt-5.6-luna"
    _hidden_params = {}
    choices: list = []


def _run(**kwargs):
    return asyncio.run(tr._acompletion_with_backoff("test", **kwargs))


# ── F1 ─────────────────────────────────────────────────────────────────────

def test_the_sdk_gets_no_retry_ladder_of_its_own(monkeypatch) -> None:
    """The measured multiplier. Without this the provider SDK retries twice
    more per call, each one a full generation Libyx neither sees nor counts."""
    seen: list[dict] = []

    async def _fake(**kw):
        seen.append(kw)
        return _Reply()

    monkeypatch.setattr(litellm, "acompletion", _fake)
    _run(model="gpt-5.6-luna", messages=[{"role": "user", "content": "hi"}])
    assert seen[0]["max_retries"] == 0


def test_an_explicit_retry_count_still_wins(monkeypatch) -> None:
    """`setdefault`, not an assignment: a caller that has a reason to let the
    SDK retry keeps it. Nothing in the app does today — this pins that the
    line is a default rather than a lock."""
    seen: list[dict] = []

    async def _fake(**kw):
        seen.append(kw)
        return _Reply()

    monkeypatch.setattr(litellm, "acompletion", _fake)
    _run(model="gpt-5.6-luna", messages=[], max_retries=2)
    assert seen[0]["max_retries"] == 2


# ── F2 ─────────────────────────────────────────────────────────────────────

def test_a_reply_counts_as_sent_and_answered(monkeypatch) -> None:
    async def _fake(**kw):
        return _Reply()

    monkeypatch.setattr(litellm, "acompletion", _fake)
    _run(model="gpt-5.6-luna", messages=[])
    st = tr.call_stats_snapshot()["openai"]
    assert (st["sent"], st["answered"], st["unanswered"]) == (1, 1, 0)
    assert st["consecutive_failures"] == 0


def test_every_attempt_is_counted_including_the_last(monkeypatch) -> None:
    """The ladder is three waits plus a final attempt that RAISES instead of
    sleeping. That last one is the call that ends the chapter — the most
    expensive one to lose — and it takes a different code path to get there."""
    monkeypatch.setattr(tr, "_RATE_LIMIT_WAITS", (0, 0, 0))

    async def _fake(**kw):
        raise _timeout()

    monkeypatch.setattr(litellm, "acompletion", _fake)
    with pytest.raises(Exception):
        _run(model="gpt-5.6-luna", messages=[])
    st = tr.call_stats_snapshot()["openai"]
    assert st["sent"] == 4, "3 retried attempts + the final one"
    assert st["unanswered"] == 4, f"the final attempt went uncounted: {st}"
    assert st["answered"] == 0
    assert st["last_error"] == "Timeout"


def test_the_counters_belong_to_a_run_not_to_the_process(monkeypatch) -> None:
    """They are module state, so without this a second book would open with the
    first one's failures still on screen."""
    async def _fake(**kw):
        return _Reply()

    monkeypatch.setattr(litellm, "acompletion", _fake)
    _run(model="gpt-5.6-luna", messages=[])
    assert tr.call_stats_snapshot()
    tr.reset_call_stats()
    assert tr.call_stats_snapshot() == {}


def test_providers_are_counted_apart(monkeypatch) -> None:
    """A failing OpenAI must not make a healthy Anthropic look broken — the
    same isolation _LAST_HEADERS_BY_PROVIDER already keeps."""
    async def _fake(**kw):
        if kw["model"].startswith("gpt-"):
            raise _timeout(kw["model"])
        return _Reply()

    monkeypatch.setattr(tr, "_RATE_LIMIT_WAITS", ())
    monkeypatch.setattr(litellm, "acompletion", _fake)
    with pytest.raises(Exception):
        _run(model="gpt-5.6-luna", messages=[])
    _run(model="claude-haiku-4-5-20251001", messages=[])
    snap = tr.call_stats_snapshot()
    assert snap["openai"]["unanswered"] == 1
    assert snap["anthropic"]["answered"] == 1
    assert snap["anthropic"]["consecutive_failures"] == 0


# ── F5 ─────────────────────────────────────────────────────────────────────

def test_a_reply_clears_the_streak(monkeypatch) -> None:
    """The streak is "is it broken NOW". A run that recovers after two timeouts
    must stop telling the user it has stalled — and the totals must not, since
    those two calls were still paid for."""
    calls = {"n": 0}

    async def _fake(**kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise _timeout(kw["model"])
        return _Reply()

    monkeypatch.setattr(tr, "_RATE_LIMIT_WAITS", (0, 0, 0))
    monkeypatch.setattr(litellm, "acompletion", _fake)
    _run(model="gpt-5.6-luna", messages=[])
    st = tr.call_stats_snapshot()["openai"]
    assert st["consecutive_failures"] == 0
    assert st["last_error"] is None
    assert (st["sent"], st["answered"], st["unanswered"]) == (3, 1, 2)


def test_the_live_snapshot_carries_the_counters(monkeypatch) -> None:
    """The transport. `rate_limit` is a free-form dict all the way to the
    frontend, so these fields reach the screen without a Rust change — but only
    if the snapshot actually includes them when there are no headers at all."""
    async def _fake(**kw):
        raise _timeout(kw["model"])

    monkeypatch.setattr(tr, "_RATE_LIMIT_WAITS", ())
    monkeypatch.setattr(litellm, "acompletion", _fake)
    with pytest.raises(Exception):
        _run(model="gpt-5.6-luna", messages=[])
    snap = tr.current_rate_limit_snapshot("gpt-5.6-luna")
    assert snap is not None, "no headers yet must not mean no readout"
    assert snap["requests_sent"] == 1
    assert snap["requests_unanswered"] == 1
    assert snap["consecutive_failures"] == 1
    assert snap["last_error"] == "Timeout"


# ── F3 ─────────────────────────────────────────────────────────────────────

def test_nothing_failed_means_no_estimate() -> None:
    """Silence is the right output on a healthy run — a $0.00 range would be a
    widget teaching the user to ignore this corner of the screen."""
    from app.jobs import _unbilled_estimate_usd
    assert _unbilled_estimate_usd("gpt-5.6-luna", 0) == (None, None)


def test_the_estimate_is_a_range_around_the_measured_run(monkeypatch) -> None:
    """Low end = what this run's own answered calls averaged; high end = a
    reply that filled the ceiling. The real charge sat inside the bracket:
    95 requests at the measured size came to $1.50 against $1.39 billed."""
    import app.jobs as jobs

    class _Agg:
        def snapshot(self):
            # One answered call, the first one this run actually booked.
            return {"gpt-5.6-luna": {"calls": 1, "prompt_tokens": 11_000,
                                     "completion_tokens": 11_334}}

    monkeypatch.setattr(jobs, "current_aggregator", lambda: _Agg())
    low, high = jobs._unbilled_estimate_usd("gpt-5.6-luna", 21)
    # 21 × (11 000 × $0.20/M + 11 334 × $1.20/M)
    assert low == pytest.approx(21 * (11_000 * 0.2 + 11_334 * 1.2) / 1e6, rel=0.01)
    # …and the ceiling (16 000 tokens) is the top of the bracket.
    assert high == pytest.approx(21 * (11_000 * 0.2 + 16_000 * 1.2) / 1e6, rel=0.01)
    assert high > low


def test_the_estimate_never_pretends_to_be_the_bill(monkeypatch) -> None:
    """`cost_usd` is what was BOOKED, and account_balance.reconcile compares it
    against what the provider actually charged. Folding an estimate in would
    destroy the one measurement that can catch this class of bug."""
    import app.jobs as jobs

    class _Agg:
        def snapshot(self):
            return {"gpt-5.6-luna": {"calls": 1, "prompt_tokens": 11_000,
                                     "completion_tokens": 11_334}}

    monkeypatch.setattr(jobs, "current_aggregator", lambda: _Agg())
    booked = jobs._running_cost_usd()
    low, high = jobs._unbilled_estimate_usd("gpt-5.6-luna", 21)
    assert high > booked, "the premise: the invisible part dwarfs the booked part"
    assert jobs._running_cost_usd() == booked, "the estimate moved cost_usd"


def test_an_unpriced_model_says_nothing(monkeypatch) -> None:
    """Same policy as _running_cost_usd: no number beats a wrong number."""
    import app.jobs as jobs
    monkeypatch.setattr("app.pricing.resolve_pricing", lambda m: None)
    assert jobs._unbilled_estimate_usd("custom/whatever", 5) == (None, None)
