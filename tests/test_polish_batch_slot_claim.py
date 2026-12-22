"""Starting a polish batch twice on the same book must cost one bill, not two.

docs/POLISH_BATCH_PROGRESS_UX_INVESTIGATION.md P6. The one-job-per-book guard
(`_refuse_if_book_busy`, D-056 §F) asks one question: is there a row with
status='running' for this epub_id? It does not itself claim anything. So the
handler that passes it has to write that row before it yields, or the guard is
blind for as long as the job takes to get there.

`_handle_start_batch` (translate) has done exactly that since its glossary
phase made the window minutes long. `_handle_start_polish_batch` was written
without it, and `polish_book_batch_job` does not reach its first
`status="running"` write until after the file checks, the target-language
persist and a LIVE model preflight — a network round trip. Two starts inside
that window both pass, and the second submits a second paid batch.

The first test reproduces the mechanism against the real runner; the second
pins the fix in the handler that needs it.
"""

from __future__ import annotations

import asyncio
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
SIDECAR = (REPO / "cli" / "sidecar.py").read_text(encoding="utf-8")


def run(coro):
    return asyncio.run(coro)


def _handler(name: str) -> str:
    body = SIDECAR.split(f"async def {name}(", 1)[1]
    return body.split("\nasync def ", 1)[0]


def test_the_guard_does_not_claim_the_slot_itself(make_runner):
    """The mechanism, against the real JobRunner.

    Two jobs ask the guard about the same book with nothing written in between,
    and BOTH are cleared to proceed — which is correct behaviour for a guard
    that only reads. It is the caller's job to write. One `set_state` between
    the two questions changes the second answer, and that is the entire fix.
    """
    from cli.sidecar import _refuse_if_book_busy

    async def _scenario():
        runner = make_runner()
        await runner.start()

        first_refused = await _refuse_if_book_busy(
            runner, "job-A", "book-1", cmd="start_polish_batch")
        second_refused = await _refuse_if_book_busy(
            runner, "job-B", "book-1", cmd="start_polish_batch")
        assert not first_refused
        assert not second_refused, (
            "sanity: a read-only guard cannot refuse the second start on its own"
        )

        # Now the first job claims the slot the way a start handler must.
        await runner.set_state(
            "job-A", status="running", epub_id="book-1", phase="starting")

        third_refused = await _refuse_if_book_busy(
            runner, "job-C", "book-1", cmd="start_polish_batch")
        assert third_refused, (
            "a claimed book still let a third start through — the guard is "
            "not reading what the claim writes"
        )
        state = await runner.get_state("job-C")
        assert state["status"] == "failed"
        await runner.stop()

    run(_scenario())


def test_polish_batch_claims_the_slot_before_it_yields():
    """The fix, where it has to be.

    Anchored on ordering, not just presence: a claim written after
    `asyncio.create_task` would compile, read fine, and leave the window exactly
    as wide as before.
    """
    fn = _handler("_handle_start_polish_batch")
    marker = 'status="running", epub_id=epub_id, phase="starting"'
    assert marker in fn, (
        "the polish batch handler no longer claims the book at all — a second "
        "start passes the guard for the whole of the preflight"
    )
    guard = fn.index("_refuse_if_book_busy")
    claim = fn.index(marker)
    schedule = fn.index("asyncio.create_task")
    assert guard < claim < schedule, (
        "the polish batch handler must claim the book between asking the guard "
        "and scheduling the job — anywhere else and a second start still gets "
        "through"
    )


def test_translate_batch_still_claims_it_the_same_way():
    """The precedent this mirrors. If it ever moves, the two handlers have
    diverged again and the reason for the polish one is gone with it."""
    fn = _handler("_handle_start_batch")
    guard = fn.index("_refuse_if_book_busy")
    claim = fn.index('status="running", epub_id=paths.epub_id, phase="starting"')
    schedule = fn.index("asyncio.create_task")
    assert guard < claim < schedule
