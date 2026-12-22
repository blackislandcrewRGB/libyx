"""The "spent so far" figure must move while a chapter is being translated.

THE DEFECT. `cost_usd` is priced off the bound usage aggregator, which is
updated per LLM CALL — the number was always fresh. What was rare was the
WRITE: it happened at chapter milestones, and a chapter is not a milestone
until it is finished. So the figure on screen stood still for a whole chapter
and then jumped.

Reported at 8 chapters at once, where it froze for ~15 minutes: the run screen
read "SPENT $0.02" while the tokens already spent priced at $0.19, and the user
reasonably concluded the run was nearly free. But the wave only made it
VISIBLE. At the default one-at-a-time a five-minute chapter froze it for five
minutes, and a chapter that needs three batches for fifteen — the same bug, at
a size nobody had complained about.

Two things are pinned here, and the second is why this is a clock rather than a
per-chapter write: money moves BETWEEN a chapter's calls, so a write that waits
for the chapter is still a freeze.
"""
from __future__ import annotations

import asyncio

import pytest

from app import jobs


class _Agg:
    """Stands in for the bound usage aggregator: a counter that grows as calls
    land, which is exactly what makes the live figure available at all.

    Carries the critic counters too, because `_usage_snapshot_kwargs` reads
    them — an earlier version of this stub left them off, the pulse task died
    on the AttributeError, and the tests below went red for the right reason.
    That is also why the pulse guards the whole tick and not just the write."""

    def __init__(self) -> None:
        self.calls = 0
        self.critic_calls = 0
        self.polish_skipped_by_critic = 0
        self.polish_triggered_by_critic = 0
        self.critic_disabled_count = 0
        self.critic_skipped_too_short = 0
        self.critic_failed = 0

    def snapshot(self) -> dict:
        if not self.calls:
            return {}
        return {"deepseek/deepseek-v4-pro": {
            "prompt_tokens": 1000 * self.calls,
            "completion_tokens": 10_000 * self.calls,
        }}


class _Runner:
    def __init__(self) -> None:
        self.writes: list[dict] = []

    async def set_state(self, job_id: str, **kwargs):
        self.writes.append(kwargs)


def _drive(monkeypatch, *, calls_during: int, tick: float = 0.01,
           work_ticks: int = 12, fail_writes: bool = False):
    """Run one wave-shaped body under the pulse, landing `calls_during` LLM
    calls while it runs. Returns the runner's writes."""
    agg = _Agg()
    monkeypatch.setattr(jobs, "current_aggregator", lambda: agg)
    monkeypatch.setattr(jobs, "_SPEND_PULSE_SECONDS", tick)

    runner = _Runner()
    if fail_writes:
        async def boom(job_id: str, **kwargs):
            raise RuntimeError("db is busy")
        runner.set_state = boom  # type: ignore[method-assign]

    async def main():
        async with jobs._spend_pulse(runner, "job-1"):
            # The "chapter": several calls land, spread over the body's life.
            for i in range(work_ticks):
                if i and i % max(1, work_ticks // max(calls_during, 1)) == 0:
                    agg.calls += 1
                await asyncio.sleep(tick)
        return "done"

    return asyncio.run(main()), runner


def test_the_figure_moves_before_the_chapter_finishes(monkeypatch) -> None:
    """The whole point. Under the old code the first write of any kind came
    after the wave; here the row is updated while the work is still running."""
    result, runner = _drive(monkeypatch, calls_during=3)
    assert result == "done"
    costs = [w["cost_usd"] for w in runner.writes if "cost_usd" in w]
    assert len(costs) >= 2, (
        f"only {len(costs)} spend write(s) during the body — the figure would "
        "still stand still while the user watches"
    )


def test_the_figure_only_ever_grows(monkeypatch) -> None:
    """A number that goes backwards on a screen reads as a refund. The
    aggregator only accumulates, and the pulse must not reorder that."""
    _, runner = _drive(monkeypatch, calls_during=4)
    costs = [w["cost_usd"] for w in runner.writes if "cost_usd" in w]
    assert costs == sorted(costs), costs
    assert costs[-1] > 0


def test_no_price_is_published_before_the_first_call_lands(monkeypatch) -> None:
    """An empty aggregator prices to nothing, and `_running_cost_kwargs`
    returns {} rather than 0.0 — showing $0.00 as a measurement would be a
    claim, not an absence. The pulse must not invent one.

    It DOES still write the counters beside it, which is what keeps the row's
    updated_at moving while a long chapter runs — the signal the startup sweep
    uses to tell a live job from an abandoned one (D-376)."""
    _, runner = _drive(monkeypatch, calls_during=0, work_ticks=6)
    assert runner.writes, "the row went silent entirely"
    assert not any("cost_usd" in w for w in runner.writes), (
        "published a price with nothing measured yet"
    )


def test_the_pulse_stops_when_the_work_does(monkeypatch) -> None:
    """It is scoped to the wave. A pulse that outlived it would keep writing to
    a finished job's row — and race the terminal write that sets the final
    cost."""
    _, runner = _drive(monkeypatch, calls_during=2)
    before = len(runner.writes)

    async def wait():
        await asyncio.sleep(0.05)

    asyncio.run(wait())
    assert len(runner.writes) == before


def test_a_failed_write_does_not_kill_the_run(monkeypatch) -> None:
    """A stale number on a screen is a cosmetic loss; an exception escaping the
    pulse would take the wave — and the book — with it."""
    result, _ = _drive(monkeypatch, calls_during=3, fail_writes=True)
    assert result == "done"


def test_the_body_still_propagates_its_own_failure(monkeypatch) -> None:
    """The pulse wraps the wave, and the wave is where fatal errors escape from
    (a reasoning-filled output cap, a cancellation). Swallowing those would be
    far worse than a frozen figure."""
    agg = _Agg()
    monkeypatch.setattr(jobs, "current_aggregator", lambda: agg)
    monkeypatch.setattr(jobs, "_SPEND_PULSE_SECONDS", 0.01)
    runner = _Runner()

    async def main():
        async with jobs._spend_pulse(runner, "job-1"):
            raise ValueError("the model filled its output cap with thinking")

    with pytest.raises(ValueError):
        asyncio.run(main())


def test_live_and_final_are_priced_the_same_way() -> None:
    """The pulse reads the same two helpers the milestone writes use. A second
    pricing path is how a live figure and a receipt start disagreeing."""
    import inspect

    src = inspect.getsource(jobs._spend_pulse)
    assert "_running_cost_kwargs()" in src
    assert "_usage_snapshot_kwargs()" in src
