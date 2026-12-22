"""Tests for cli/sidecar.py cancel mechanics.

Focus: task.cancel() is sent in addition to the DB flag, and CancelledError
in the _run() wrapper updates the DB status before re-raising.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def run(coro):
    return asyncio.run(coro)


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_runner():
    r = MagicMock()
    r.cancel = AsyncMock()
    r.set_state = AsyncMock()
    # Start handlers now consult the one-job-per-book concurrency guard
    # (_refuse_if_book_busy → get_running_job_for_epub). Default to "idle".
    r.get_running_job_for_epub = AsyncMock(return_value=None)
    # …and the one-job-per-destination-file guard beside it (D-703,
    # _refuse_if_output_claimed). Default to "nobody is writing there".
    r.get_running_job_for_output_path = AsyncMock(return_value=None)
    return r


# ── _handle_cancel ────────────────────────────────────────────────────────────

def test_cancel_calls_task_cancel_on_running_task():
    """_handle_cancel must call task.cancel() so the LLM HTTP call is interrupted."""
    from cli.sidecar import _handle_cancel

    async def _run():
        runner = _make_runner()
        task = MagicMock(spec=asyncio.Task)
        task.done.return_value = False
        jobs = {"job-1": task}

        await _handle_cancel(runner, jobs, {"job_id": "job-1"})

        runner.cancel.assert_awaited_once_with("job-1")
        task.cancel.assert_called_once()

    run(_run())


def test_cancel_skips_task_cancel_when_task_already_done():
    from cli.sidecar import _handle_cancel

    async def _run():
        runner = _make_runner()
        task = MagicMock(spec=asyncio.Task)
        task.done.return_value = True
        jobs = {"job-1": task}

        await _handle_cancel(runner, jobs, {"job_id": "job-1"})

        runner.cancel.assert_awaited_once_with("job-1")
        task.cancel.assert_not_called()

    run(_run())


def test_cancel_handles_unknown_job_id():
    """Missing job_id in the jobs dict must not raise."""
    from cli.sidecar import _handle_cancel

    async def _run():
        runner = _make_runner()
        await _handle_cancel(runner, {}, {"job_id": "nonexistent"})
        runner.cancel.assert_awaited_once_with("nonexistent")

    run(_run())


def test_run_wrapper_updates_db_on_cancelled_error():
    """When the job task is cancelled, _run() marks the job cancelled in DB."""
    from cli.sidecar import _handle_start

    async def _run():
        runner = _make_runner()
        jobs: dict = {}

        async def _slow_job(*args, **kwargs):
            await asyncio.sleep(60)  # simulate blocked LLM call
            return {"status": "complete"}

        fake_paths = MagicMock()
        fake_paths.epub_id = "epub-abc"

        with (
            patch("app.jobs.translate_book_job", side_effect=_slow_job),
            patch("app.storage.new_book", return_value=fake_paths),
            # Bypass the upload preflight — this test exercises the cancel path,
            # not validation, and the fake path has no real file to validate.
            patch("cli.sidecar._validate_and_read_epub_upload",
                  AsyncMock(return_value=b"fake")),
        ):
            payload = {
                "job_id": "job-2",
                "epub_path": "/fake/book.epub",
                "target": "Swedish",
                "model": "mistral/mistral-small-latest",
                "glossary_mode": "off",
            }
            await _handle_start(runner, jobs, payload)

            task = jobs["job-2"]
            # Yield so the task reaches the asyncio.sleep inside _slow_job
            await asyncio.sleep(0)

            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

        # The book is marked busy ('running') synchronously before _run is
        # scheduled — so the one-job-per-book guard isn't blind during the
        # (possibly long) glossary phase.
        runner.set_state.assert_any_await(
            "job-2", status="running", epub_id="epub-abc", phase="starting",
            # …and which passes the run will pay for, which a refocus mid-run
            # rebuilds the chip row and the journey stations from
            # (BACKGROUND_JOBS_INVESTIGATION.md §7.1). Off across the board here
            # because this payload asks for a bare translate.
            journey={"glossary": False, "voice": False, "series": False,
                     "reviewer": False, "bilingual": False},
            # …and the destination this run claims, so the NEXT start can be
            # refused before it aims a second book at the same file (D-703).
            # None here because this payload carries no output_path — and a run
            # without one writes inside its own book folder, where nothing can
            # collide with it.
            output_path_claim=None,
            # The same write also persists the pre-run quote. None here because
            # this payload carries none — which is what a resume, a preview and
            # an unpriced configuration all send. Asserted rather than ignored:
            # the exact shape is what would catch `epub_id` going missing from
            # this call, and that guard is why the assertion is exact at all.
            cost_estimate_usd=None,
        )
        # _run() must then have marked the job cancelled in DB on cancellation.
        runner.set_state.assert_any_await(
            "job-2", status="cancelled", phase="cancelled"
        )

    run(_run())
