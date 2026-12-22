"""The rate-limit readout reaches the job row while the run is happening.

Libyx has captured providers' rate-limit headers on every call for a long time
and used them only to choose a sleep. The consequence was a screen that goes
quiet for 10-60 s at a time — correctly, while a throttle clears — and looks
exactly like a hung app doing so. D-367's field report was this shape.

Pinned here: the readout rides the existing 5 s spend pulse (no new timer, no
new API call), it CLEARS when the condition ends, and it can never take a run
down with it.
"""
from __future__ import annotations

import asyncio

from app import jobs


class _Agg:
    """Minimal bound aggregator — see test_live_spend_keeps_moving for why the
    critic counters have to be here."""

    def __init__(self) -> None:
        self.calls = 1
        self.critic_calls = 0
        self.polish_skipped_by_critic = 0
        self.polish_triggered_by_critic = 0
        self.critic_disabled_count = 0
        self.critic_skipped_too_short = 0
        self.critic_failed = 0

    def snapshot(self) -> dict:
        return {"deepseek/deepseek-v4-pro": {
            "prompt_tokens": 1000, "completion_tokens": 10_000}}


class _Runner:
    def __init__(self) -> None:
        self.writes: list[dict] = []

    async def set_state(self, job_id: str, **kwargs):
        self.writes.append(kwargs)


def _drive(monkeypatch, snapshots, *, tick: float = 0.01, work_ticks: int = 14):
    """Run a wave-shaped body under the pulse. `snapshots` is a list consumed
    one entry per tick (the last entry repeats), so a test can make the
    rate-limit state appear and then go away."""
    monkeypatch.setattr(jobs, "current_aggregator", lambda: _Agg())
    monkeypatch.setattr(jobs, "_SPEND_PULSE_SECONDS", tick)

    seen = {"i": 0}

    def fake_snapshot(model):
        i = min(seen["i"], len(snapshots) - 1)
        seen["i"] += 1
        val = snapshots[i]
        if isinstance(val, Exception):
            raise val
        return val

    monkeypatch.setattr(jobs, "_rate_limit_snapshot_for", fake_snapshot)

    runner = _Runner()

    async def main():
        async with jobs._spend_pulse(runner, "job-1", "claude-sonnet-5"):
            for _ in range(work_ticks):
                await asyncio.sleep(tick)

    asyncio.run(main())
    return runner


HEADROOM = {"provider": "anthropic", "tightest": "requests",
            "requests": {"remaining": 12, "limit": 1000}}
WAITING = {"provider": "deepseek", "tightest": None,
           "waiting_seconds": 30.0, "waiting_is_rate_limit": True}


def test_headroom_reaches_the_job_row(monkeypatch) -> None:
    runner = _drive(monkeypatch, [HEADROOM])
    written = [w["rate_limit"] for w in runner.writes if "rate_limit" in w]
    assert written, "the live view never received a rate-limit snapshot"
    assert written[0]["requests"] == {"remaining": 12, "limit": 1000}


def test_a_backoff_wait_is_published_even_without_headers(monkeypatch) -> None:
    """DeepSeek and Gemini send no rate-limit headers at all, so the wait is
    the ONLY thing that can explain a stalled screen on those providers."""
    runner = _drive(monkeypatch, [WAITING])
    written = [w["rate_limit"] for w in runner.writes if "rate_limit" in w]
    assert written and written[0]["waiting_seconds"] == 30.0
    assert written[0]["waiting_is_rate_limit"] is True


def test_the_readout_is_cleared_when_the_condition_ends(monkeypatch) -> None:
    """Otherwise a finished wave leaves "waiting 30 s" frozen on screen."""
    runner = _drive(monkeypatch, [WAITING, WAITING, None])
    written = [w["rate_limit"] for w in runner.writes if "rate_limit" in w]
    assert written[-1] is None, (
        f"last published rate-limit state was {written[-1]!r}, not a clear")


def test_the_clear_happens_once_not_every_tick(monkeypatch) -> None:
    """A `rate_limit: None` on every tick would rewrite the job row forever on
    the two providers that never report anything."""
    runner = _drive(monkeypatch, [None])
    assert not [w for w in runner.writes if "rate_limit" in w], (
        "a provider that reports nothing must not write a rate_limit key at all")


def test_clear_is_written_once_after_a_real_reading(monkeypatch) -> None:
    runner = _drive(monkeypatch, [HEADROOM, None, None, None, None])
    clears = [w for w in runner.writes
              if "rate_limit" in w and w["rate_limit"] is None]
    assert len(clears) == 1, f"expected exactly one clear, got {len(clears)}"


def test_a_failing_snapshot_does_not_stop_the_spend_figure(monkeypatch) -> None:
    """The readout is decoration. The money figure is not, and it shares the
    tick — so a broken snapshot must not take the pulse down with it."""
    runner = _drive(monkeypatch, [RuntimeError("headers exploded")])
    costs = [w["cost_usd"] for w in runner.writes if "cost_usd" in w]
    assert len(costs) >= 2, (
        "the spend figure stopped moving when the rate-limit readout raised")


def test_snapshot_helper_is_none_without_a_model() -> None:
    assert jobs._rate_limit_snapshot_for(None) is None
    assert jobs._rate_limit_snapshot_for("") is None


def test_snapshot_helper_swallows_translator_errors(monkeypatch) -> None:
    """Real call path, not the fake: if translator raises, the job must not."""
    import app.translator as translator

    def boom(model, **kw):
        raise RuntimeError("nope")

    monkeypatch.setattr(translator, "current_rate_limit_snapshot", boom)
    assert jobs._rate_limit_snapshot_for("claude-sonnet-5") is None
