"""A start command for a job already marked cancelled must not run.

The shape this guards against is the second half of
`surf-giveup-clock-races-cold-start`. `start_translation` writes its JSON
command into the sidecar's stdin pipe *before* Python is ready, and the
frontend then invokes `subscribe_progress`, whose give-up clock used to run
from that invoke. If the clock fired first the user got a failure screen — and
the sidecar, booting on regardless, read the queued line and began a full paid
translation with no UI attached to it.

The timing half is fixed in Rust (the give-up now keys on a live sidecar child,
not elapsed time). This is the independent half: whenever anything declares a
job dead, it marks the row `cancelled`, and a `cancelled` row must be refused
here — at the dispatcher, before any handler can spend.

`JobRunner.cancel` was already built for exactly this order of events ("safe to
call before the job's first set_state — creates the row if it doesn't exist
yet, so a cancel request issued immediately after submit is never silently
lost"). What was missing was anyone reading it before the work began: the
`is_cancelled` checks in `app/jobs.py` all sit inside the chapter loop or later,
so the earliest of them still lets a chapter be paid for.
"""

from __future__ import annotations

import json

import pytest

from cli import sidecar


@pytest.fixture
def runner(tmp_path):
    """A started JobRunner on an isolated DB."""
    from app.job_runner import JobRunner

    r = JobRunner(str(tmp_path / "state.db"))
    return r


def _start_commands() -> list[str]:
    """Every dispatcher command that can begin paid work.

    Derived from the live handler table rather than a hand-written list, so a
    new `start_*` command is covered the day it is added — the point of putting
    the guard at the dispatcher instead of in each handler.
    """
    return sorted(c for c in sidecar._HANDLERS if c.startswith("start"))


@pytest.mark.asyncio
@pytest.mark.parametrize("cmd", _start_commands())
async def test_a_cancelled_job_is_refused_before_its_handler_runs(
    cmd, runner, monkeypatch
):
    await runner.start()
    try:
        await runner.cancel("j-dead")
        assert await runner.is_cancelled("j-dead")

        called = False

        async def _spy(*_a, **_kw):
            nonlocal called
            called = True

        # Record rather than raise: a handler that raises is swallowed by
        # _dispatch's own `except Exception`, which would turn a real failure
        # into a green test.
        monkeypatch.setitem(sidecar._HANDLERS, cmd, _spy)

        line = json.dumps({"cmd": cmd, "job_id": "j-dead"})
        await sidecar._dispatch(runner, {}, line)

        assert not called, (
            f"{cmd} reached its handler for a job the app had already declared "
            "dead — the queued command starts a paid run behind a failure screen"
        )
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_an_uncancelled_job_still_starts(runner, monkeypatch):
    """The guard must not swallow ordinary work."""
    await runner.start()
    try:
        called = False

        async def _spy(*_a, **_kw):
            nonlocal called
            called = True

        monkeypatch.setitem(sidecar._HANDLERS, "start", _spy)
        await sidecar._dispatch(runner, {}, json.dumps({"cmd": "start", "job_id": "j-ok"}))
        assert called, "a normal start must still reach its handler"
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_cancel_and_shutdown_are_not_gated(runner, monkeypatch):
    """A cancelled job must still be cancellable and the app still quittable.

    Gating these on `cancelled` would make a second Cancel press a no-op on the
    provider side, where the batch may still be settling.
    """
    await runner.start()
    try:
        await runner.cancel("j-dead")
        seen = []

        async def _spy(_r, _j, payload):
            seen.append(payload.get("cmd"))

        for cmd in ("cancel", "shutdown"):
            monkeypatch.setitem(sidecar._HANDLERS, cmd, _spy)
            await sidecar._dispatch(
                runner, {}, json.dumps({"cmd": cmd, "job_id": "j-dead"})
            )
        assert seen == ["cancel", "shutdown"]
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_the_refusal_leaves_a_terminal_row_not_a_running_one(runner):
    """The refused job must not be left looking alive.

    A row at `cancelled=1` with no status is invisible to every terminal-status
    reader, so the Library would render the book as in progress forever.
    """
    await runner.start()
    try:
        await runner.cancel("j-dead")
        await sidecar._dispatch(
            runner, {}, json.dumps({"cmd": "start", "job_id": "j-dead"})
        )
        state = await runner.get_state("j-dead")
        assert state.get("status") == "cancelled", (
            f"refused job left at status={state.get('status')!r}"
        )
    finally:
        await runner.stop()
