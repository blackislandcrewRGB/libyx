"""Cancel must reach a finalize task, not just the job row.

WHAT THIS PROTECTS. `_handle_cancel` has two channels: the DB flag, read
cooperatively at batch boundaries, and `task.cancel()`, which raises at the
in-flight HTTP call. It finds the task in the sidecar's `jobs` dict.

Finalize is the one dispatch that never lands there. `poll_batch_jobs` spawns
it through `_spawn_finalize_task`, which anchors the Task in a module-level set
in `app/jobs.py` — a lifetime anchor, not a registry, with no job_id to look up
by. The batch job's own registered task returned right after submit, so
`jobs.get(job_id)` finds a *done* task and `_handle_cancel` takes the else
branch: it writes the terminal `cancelled` and sends no cancel at all. The
screen says cancelled; the finalize keeps running.

WHAT THE SWEEP GOT WRONG (R11, rated `likely`). It claimed the DB flag is not
read on this path either — that `_translate_batch` has no `should_stop` and the
grep hits belong elsewhere. It does not, but it does not need one: the finalize
threads `should_stop=lambda: runner.is_cancelled(job_id)` into
`_redo_whole_garbled_chapter` (`app/jobs.py`), which passes it to
`translate_chapter`, which checks it after every sub-batch
(`app/translator.py`). It is checked again when the redo returns, and between
chapters. So spending does NOT continue unbounded on the redo path, and the
severity is a good deal lower than filed.

What survives is the registration gap itself, which is certain rather than
likely, and one place where the flag genuinely is not read: the per-block
rescue gather gets no cancellation check, so a Cancel there keeps paying to the
end of the current chapter's block set. `task.cancel()` is the channel that
covers both, and it is the one that was missing.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock


def _runner():
    r = MagicMock()
    r.cancel = AsyncMock()
    r.set_state = AsyncMock()
    r.get_state = AsyncMock(return_value={"status": "running"})
    r.get_running_job_for_epub = AsyncMock(return_value=None)
    r.get_running_job_for_output_path = AsyncMock(return_value=None)   # D-703
    r.get_epub_id_for_job = AsyncMock(return_value=None)
    return r


def test_a_finalize_task_is_reachable_by_cancel():
    """The task poll_batch_jobs spawns must answer a Cancel for its job.

    The probe is a CancelledError caught INSIDE the coroutine, checked while
    the loop is still running. `task.cancelled()` after `asyncio.run` returns
    proves nothing: the runner cancels every task still pending at shutdown, so
    that assertion passes whether or not the cancel was ever delivered.
    """
    from app.jobs import _spawn_finalize_task
    from cli.sidecar import _handle_cancel

    async def _run():
        started = asyncio.Event()
        cancelled_inside = asyncio.Event()

        async def _long_finalize():
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                cancelled_inside.set()
                raise

        task = _spawn_finalize_task(_long_finalize(), name="finalize_x",
                                    job_id="job-F")
        await started.wait()

        # Exactly what the sidecar holds at this point: the batch submit job's
        # own task returned after submit and was reaped, so the dict is empty.
        jobs: dict = {}
        await _handle_cancel(_runner(), jobs, {"job_id": "job-F"})

        # One real tick is enough for a delivered cancel to reach the sleeping
        # coroutine; nothing here waits on the task itself, so a cancel that
        # never arrives is observed as absent rather than as a hang.
        await asyncio.sleep(0.05)
        delivered = cancelled_inside.is_set()

        task.cancel()  # tidy up whether or not the handler did it
        try:
            await task
        except asyncio.CancelledError:
            pass
        return delivered

    delivered = asyncio.run(_run())
    assert delivered, (
        "Cancel wrote the terminal status and sent no task.cancel() — the "
        "finalize is still running, and still spending, behind a screen that "
        "says the run was cancelled"
    )


def test_the_anchor_still_keeps_an_unnamed_finalize_alive():
    """`job_id` is optional; the lifetime anchor must not depend on it.

    `_spawn_finalize_task` exists because a fire-and-forget Task with no strong
    reference is collectable. That guarantee has to survive the registry being
    added next to it.
    """
    from app import jobs as jobs_mod

    async def _run():
        done = asyncio.Event()

        async def _work():
            done.set()

        task = jobs_mod._spawn_finalize_task(_work(), name="anon")
        assert task in jobs_mod._finalize_tasks
        await done.wait()
        await task
        return task

    task = asyncio.run(_run())
    assert task.done()
    assert task not in jobs_mod._finalize_tasks, "the anchor must release"


def test_the_registry_releases_when_the_finalize_ends():
    """A finished finalize must not sit in the registry shadowing a later job.

    The dict is keyed by job_id, and job ids are reused across a book's runs.
    A stale entry would make `_handle_cancel` cancel an already-dead task and
    skip the terminal-status write the live job needs.
    """
    from app import jobs as jobs_mod

    async def _run():
        async def _work():
            return None

        task = jobs_mod._spawn_finalize_task(_work(), name="f", job_id="job-G")
        assert jobs_mod._finalize_task_for("job-G") is task
        await task
        await asyncio.sleep(0)
        return jobs_mod._finalize_task_for("job-G")

    assert asyncio.run(_run()) is None
