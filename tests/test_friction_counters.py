"""Provider waits and rescued blocks — the two things a run never counted.

docs/RUN_DEBRIEF_INVESTIGATION.md stage B. The retry ladder in
`translator._acall_with_retries` has always LOGGED each back-off and never
tallied one, so a run that spent twenty minutes being 429ed looked identical to
a run that never saw one: same cost, same output, same silence. The rescue path
(`_resurrect_untranslated_blocks`) had the same shape — it returned a count that
went to a log line and nowhere else, while every rescued paragraph is a paid
call that produced no new text.

The stage-C measurement over the real corpus found that "more input tokens —
re-sends, retries, splits" is the commonest reason a run cost more than usual
(named in 13 of 18 cases) and had to infer it from token counts alone. These
counters say it outright.

Two failure modes are pinned hard because both produce a green suite that
verifies nothing:

* a counter that never reaches the summary file — the increment is easy to test
  in isolation and easy to lose on the way to disk;
* a clean run that starts writing zeroes, which would make every summary
  written before this differ from an identical run written after it.
"""
from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from app.usage_aggregator import (
    UsageAggregator,
    record_blocks_rescued,
    record_provider_wait,
    set_current_aggregator,
)


@pytest.fixture()
def agg() -> UsageAggregator:
    a = UsageAggregator()
    set_current_aggregator(a)
    return a


# ── The counters themselves ─────────────────────────────────────────────────

def test_rate_limits_are_counted_apart_from_other_retries(agg: UsageAggregator) -> None:
    """The two ask the user for different things — a quota to raise, versus a
    provider to wait out — so folding them makes the line unactionable."""
    record_provider_wait(rate_limited=True)
    record_provider_wait(rate_limited=True)
    record_provider_wait(rate_limited=False)
    assert agg.rate_limit_waits == 2
    assert agg.provider_retry_waits == 1


def test_rescued_blocks_accumulate_across_chapters(agg: UsageAggregator) -> None:
    record_blocks_rescued(3)
    record_blocks_rescued(2)
    assert agg.blocks_rescued == 5


def test_a_zero_rescue_records_nothing(agg: UsageAggregator) -> None:
    record_blocks_rescued(0)
    assert agg.blocks_rescued == 0


def test_the_hooks_are_silent_without_an_aggregator() -> None:
    """They run inside the error path of a paid call that is already going
    badly. A counter must never be what turns a survivable 429 into a failure."""
    set_current_aggregator(None)
    record_provider_wait(rate_limited=True)   # must not raise
    record_blocks_rescued(4)                  # must not raise


# ── The snapshot ────────────────────────────────────────────────────────────

def test_a_clean_run_snapshots_nothing(agg: UsageAggregator) -> None:
    """Byte-identical to a summary written before these counters existed, so
    no reader has to tell "nothing happened" from "older book"."""
    assert agg.friction_snapshot() == {}


def test_only_non_zero_counters_are_snapshotted(agg: UsageAggregator) -> None:
    record_provider_wait(rate_limited=True)
    snap = agg.friction_snapshot()
    assert snap == {"rate_limit_waits": 1}, (
        f"a clean counter was written as a zero: {snap}"
    )


def test_the_snapshot_carries_every_counter_when_they_fire(agg: UsageAggregator) -> None:
    record_provider_wait(rate_limited=True)
    record_provider_wait(rate_limited=False)
    record_blocks_rescued(7)
    agg.record_split_fallback()
    assert agg.friction_snapshot() == {
        "rate_limit_waits": 1,
        "provider_retry_waits": 1,
        "blocks_rescued": 7,
        "split_fallback_events": 1,
    }


# ── All the way to disk ─────────────────────────────────────────────────────

def test_the_counters_reach_the_run_summary(agg: UsageAggregator) -> None:
    """The failure mode this file exists for: an increment that is correct in
    memory and never lands in the file the receipt reads."""
    from app.jobs import _build_run_stats

    record_provider_wait(rate_limited=True)
    record_blocks_rescued(2)
    stats = _build_run_stats({"model": "claude-sonnet-4-6"}, "translate")
    assert stats["rate_limit_waits"] == 1
    assert stats["blocks_rescued"] == 2


def test_a_clean_run_writes_no_friction_keys(agg: UsageAggregator) -> None:
    from app.jobs import _build_run_stats

    stats = _build_run_stats({"model": "claude-sonnet-4-6"}, "translate")
    for k in ("rate_limit_waits", "provider_retry_waits",
              "blocks_rescued", "split_fallback_events"):
        assert k not in stats, (
            f"{k} was written as a zero — every summary now differs from one "
            "an identical run wrote before these counters existed"
        )


def test_the_counters_reach_the_failure_receipt(agg: UsageAggregator, tmp_path) -> None:
    """They matter more here than anywhere: 'rate-limited twenty times and then
    gave up' is a different afternoon from 'died on the first call', and the
    two were indistinguishable."""
    from app.jobs import build_failure_receipt
    from app.storage import BookPaths

    paths = BookPaths(epub_id="b", root=tmp_path / "book")
    paths.chapters.mkdir(parents=True)
    record_provider_wait(rate_limited=True)
    record_provider_wait(rate_limited=True)
    record_blocks_rescued(1)

    r = build_failure_receipt({"epub_id": "b", "error": "gave up"}, paths)
    assert r["rate_limit_waits"] == 2
    assert r["blocks_rescued"] == 1


def test_a_broken_aggregator_does_not_cost_us_the_summary(agg: UsageAggregator) -> None:
    """_build_run_stats runs at the end of a finished, paid run. A counter that
    raises must not take the whole summary — and with it the colophon, the
    Library card and the cost figure — down with it."""
    from app.jobs import _build_run_stats

    def _boom(self):
        raise RuntimeError("snapshot exploded")

    with patch.object(UsageAggregator, "friction_snapshot", _boom):
        stats = _build_run_stats({"model": "claude-sonnet-4-6"}, "translate")
    assert stats["kind"] == "translate", "a counter failure lost the summary"


# ── The wiring at the real call sites ───────────────────────────────────────

def _ok_response(litellm, model: str):
    """A real ModelResponse, so the success leg runs the same diagnostics path a
    live call does rather than tripping over a bare dict."""
    return litellm.ModelResponse(**{
        "id": "x", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    })


def _drive_ladder(monkeypatch, failures: list[Exception]) -> int:
    """Run the REAL ladder (`translator._acompletion_with_backoff`) against a
    provider that raises `failures` in order and then succeeds.

    The stub RECORDS and returns on the success leg rather than raising all the
    way through: a harness whose mock always raises produces a green test that
    proves only that the error path exists, never that the call completes and
    the counter survives to the end.
    """
    import litellm

    import app.translator as tr

    calls = {"n": 0}

    async def fake_acompletion(**kwargs):
        i = calls["n"]
        calls["n"] += 1
        if i < len(failures):
            raise failures[i]
        return _ok_response(litellm, kwargs.get("model", ""))

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setattr(tr, "_compute_adaptive_delay", lambda *a, **k: 0.0)
    # Zero-length waits: the counter is under test, not the 10/30/60s
    # arithmetic, and the suite must not actually sleep two minutes.
    monkeypatch.setattr(tr, "_RATE_LIMIT_WAITS", (0, 0, 0))

    resp = asyncio.run(tr._acompletion_with_backoff(
        "test", model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hi"}]))
    assert resp is not None, "the ladder never reached its success leg"
    return calls["n"]


def test_the_retry_ladder_counts_its_waits(agg: UsageAggregator, monkeypatch) -> None:
    """Two 429s then a success: two counted waits, and the call still returns."""
    import litellm

    attempts = _drive_ladder(monkeypatch, [
        litellm.RateLimitError(message="slow down", llm_provider="anthropic",
                               model="claude-sonnet-4-6"),
        litellm.RateLimitError(message="slow down", llm_provider="anthropic",
                               model="claude-sonnet-4-6"),
    ])
    assert attempts == 3, f"the ladder made {attempts} attempts, expected 3"
    assert agg.rate_limit_waits == 2, (
        f"two 429s produced {agg.rate_limit_waits} counted waits"
    )
    assert agg.provider_retry_waits == 0, "a 429 was counted as a generic retry"


def test_a_timeout_is_not_counted_as_a_rate_limit(
    agg: UsageAggregator, monkeypatch,
) -> None:
    """The distinction the whole two-counter split exists for."""
    import litellm

    _drive_ladder(monkeypatch, [
        litellm.Timeout(message="too slow", llm_provider="anthropic",
                        model="claude-sonnet-4-6"),
    ])
    assert agg.provider_retry_waits == 1
    assert agg.rate_limit_waits == 0, "a timeout was reported as a rate limit"


def test_a_call_that_never_fails_counts_nothing(
    agg: UsageAggregator, monkeypatch,
) -> None:
    """The control. Without it, a counter that increments unconditionally would
    pass both tests above."""
    attempts = _drive_ladder(monkeypatch, [])
    assert attempts == 1
    assert agg.friction_snapshot() == {}, (
        "a clean call recorded friction that never happened"
    )


def test_the_rescue_counts_only_what_it_wrote() -> None:
    """`_resurrect_untranslated_blocks` returns 0 when the repaired file could
    not be written. Counting the attempt would report repairs the book on disk
    does not have."""
    import inspect

    from app import jobs

    src = inspect.getsource(jobs._resurrect_untranslated_blocks)
    write_fail = src.index("leaving as-is")
    record = src.index("record_blocks_rescued")
    assert record > write_fail, (
        "blocks are tallied before the write is known to have succeeded"
    )
