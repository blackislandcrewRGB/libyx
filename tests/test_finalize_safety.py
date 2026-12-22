"""Tests for finalize dispatch + failure safety (audit K1/H1).

K1 — startup-resume must dispatch finalize by batch `kind`: a polish batch
resumed through the translate finalizer finds every translated chapter
already complete, skips them all, and overwrites the user's polish
destination with the unpolished draft. These tests exercise the real
cli.sidecar._dispatch_startup_resume (the old tests re-implemented the
loop inline and could not catch the mis-dispatch).

H1 — finalize stranding: any exception escaping a finalizer used to leave
batch_state at 'ready_to_finalize' with a job stuck at 'running' forever
(_finalize_batch_job_safe caught only OSError; the polish finalizer had no
wrapper at all; fetch failures returned early without touching
batch_state). Both wrappers now convert every failure into a failed job
with a bounded resume-retry budget (finalize_attempts in batch extra).
"""

from __future__ import annotations

import asyncio
import logging
import time
from unittest.mock import AsyncMock, patch

import pytest

from app import jobs
from app.job_runner import JobRunner


def run(coro):
    return asyncio.run(coro)


async def _plant_batch(
    runner: JobRunner,
    *,
    epub_id: str = "epub1",
    job_id: str = "job1",
    kind: str | None = "translate",
    status: str = "ready_to_finalize",
    **extra,
) -> None:
    fields: dict = {
        "job_id": job_id,
        "status": status,
        "provider": "anthropic",
        "provider_batch_id": "batch_abc",
        "model": "claude-sonnet-4-6",
        "target_language": "Swedish",
        "submitted_at": time.time() - 3600,
        "next_check_at": time.time(),
        "poll_step": 3,
        "total_chapters": 5,
        **extra,
    }
    if kind is not None:
        fields["kind"] = kind
    await runner.set_batch_state(epub_id, **fields)


# ── K1: startup-resume dispatches by kind ────────────────────────────────────


def test_startup_resume_dispatches_translate_to_translate_wrapper(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, kind="translate")

        translate_fn = AsyncMock(return_value={})
        polish_fn = AsyncMock(return_value={})
        jobs_dict: dict = {}
        from cli import sidecar
        with (
            patch("app.jobs._finalize_batch_job_safe", translate_fn),
            patch("app.jobs._finalize_polish_batch_job_safe", polish_fn),
        ):
            n = await sidecar._dispatch_startup_resume(runner, jobs_dict)
            await asyncio.sleep(0)
        assert n == 1
        translate_fn.assert_awaited_once_with(runner, "job1", "epub1")
        polish_fn.assert_not_awaited()

    run(_run())


def test_startup_resume_dispatches_polish_to_polish_wrapper(make_runner):
    """The K1 regression: a ready_to_finalize polish batch at startup must
    reach finalize_polish_batch_job, never the translate finalizer."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, kind="polish")

        translate_fn = AsyncMock(return_value={})
        polish_fn = AsyncMock(return_value={})
        jobs_dict: dict = {}
        from cli import sidecar
        with (
            patch("app.jobs._finalize_batch_job_safe", translate_fn),
            patch("app.jobs._finalize_polish_batch_job_safe", polish_fn),
        ):
            n = await sidecar._dispatch_startup_resume(runner, jobs_dict)
            await asyncio.sleep(0)
        assert n == 1
        polish_fn.assert_awaited_once_with(runner, "job1", "epub1")
        translate_fn.assert_not_awaited()

    run(_run())


def test_startup_resume_skips_unknown_kind(make_runner, caplog):
    """Unknown (and None/legacy) kind: warn and skip, mirroring the
    poll-loop dispatch. No finalizer must run."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, epub_id="epub_u", job_id="job_u",
                           kind="something_new")
        await _plant_batch(runner, epub_id="epub_n", job_id="job_n", kind=None)

        translate_fn = AsyncMock(return_value={})
        polish_fn = AsyncMock(return_value={})
        jobs_dict: dict = {}
        from cli import sidecar
        with (
            patch("app.jobs._finalize_batch_job_safe", translate_fn),
            patch("app.jobs._finalize_polish_batch_job_safe", polish_fn),
        ):
            with caplog.at_level(logging.WARNING, logger="cli.sidecar"):
                n = await sidecar._dispatch_startup_resume(runner, jobs_dict)
                await asyncio.sleep(0)
        assert n == 0
        translate_fn.assert_not_awaited()
        polish_fn.assert_not_awaited()
        assert any("unknown batch kind" in r.message.lower()
                   for r in caplog.records)

    run(_run())


def test_startup_resume_skips_non_ready_rows(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, epub_id="epub_s", job_id="job_s",
                           kind="translate", status="submitted")
        await _plant_batch(runner, epub_id="epub_p", job_id="job_p",
                           kind="polish", status="polling")

        translate_fn = AsyncMock(return_value={})
        polish_fn = AsyncMock(return_value={})
        jobs_dict: dict = {}
        from cli import sidecar
        with (
            patch("app.jobs._finalize_batch_job_safe", translate_fn),
            patch("app.jobs._finalize_polish_batch_job_safe", polish_fn),
        ):
            n = await sidecar._dispatch_startup_resume(runner, jobs_dict)
            await asyncio.sleep(0)
        assert n == 0
        translate_fn.assert_not_awaited()
        polish_fn.assert_not_awaited()

    run(_run())


# ── K1: defensive kind guard in finalize_batch_job ───────────────────────────


def test_finalize_batch_job_refuses_polish_kind(make_runner):
    """Even if mis-dispatched, finalize_batch_job must refuse a polish
    batch without touching job or batch state."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, kind="polish")

        result = await jobs.finalize_batch_job(
            runner, job_id="job1", epub_id="epub1")
        assert result == {"error": "wrong_kind"}

        meta = await runner.get_batch_state("epub1")
        assert meta.get("status") == "ready_to_finalize"

    run(_run())


def test_finalize_batch_job_allows_missing_kind(make_runner):
    """Pre-kind legacy rows (kind=None) default to translate and must get
    PAST the guard. We assert it by letting it fail at the next step
    (missing API key) instead of returning wrong_kind."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, kind=None)

        with patch("app.jobs.get_api_key", return_value=None):
            result = await jobs.finalize_batch_job(
                runner, job_id="job1", epub_id="epub1")
        assert result == {"error": "no_api_key"}

    run(_run())


# ── H1: catch-all + retry budget in the safety wrappers ─────────────────────


def test_wrapper_converts_non_oserror_to_failed_with_retry_budget(make_runner):
    """A non-OSError escaping finalize_batch_job used to strand the batch.
    Now: job failed, batch kept at ready_to_finalize with finalize_attempts=1
    so startup-resume retries on next launch."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, kind="translate")

        boom = AsyncMock(side_effect=ValueError("unexpected"))
        with patch.object(jobs, "finalize_batch_job", boom):
            result = await jobs._finalize_batch_job_safe(
                runner, "job1", "epub1")

        assert "error" in result
        state = await runner.get_state("job1")
        assert state.get("status") == "failed"
        assert "retry on next app start" in (state.get("error") or "")

        meta = await runner.get_batch_state("epub1")
        assert meta.get("status") == "ready_to_finalize"
        assert meta.get("finalize_attempts") == 1

    run(_run())


def test_wrapper_marks_batch_failed_when_budget_exhausted(make_runner):
    """Attempt _FINALIZE_MAX_ATTEMPTS exhausts the budget: batch_state goes
    failed so the restart-resume loop terminates."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(
            runner, kind="translate",
            finalize_attempts=jobs._FINALIZE_MAX_ATTEMPTS - 1,
        )

        boom = AsyncMock(side_effect=ValueError("deterministic bug"))
        with patch.object(jobs, "finalize_batch_job", boom):
            await jobs._finalize_batch_job_safe(runner, "job1", "epub1")

        state = await runner.get_state("job1")
        assert state.get("status") == "failed"

        meta = await runner.get_batch_state("epub1")
        assert meta.get("status") == "failed"
        assert meta.get("failed_at") is not None

    run(_run())


def test_polish_wrapper_handles_oserror(make_runner):
    """The polish finalizer used to be dispatched bare — a disk-full OSError
    (the exact §7.6 scenario) stranded the batch. The new wrapper must
    convert it to a failed job with the disk-full message.

    errno 28 is ENOSPC, so this case really is a full disk and still says so.
    The wording changed when the wrapper stopped calling *every* OSError a full
    disk — see _write_error_message and tests/test_windows_stdin_encoding.py."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, kind="polish")

        boom = AsyncMock(side_effect=OSError(28, "No space left on device"))
        with patch.object(jobs, "finalize_polish_batch_job", boom):
            result = await jobs._finalize_polish_batch_job_safe(
                runner, "job1", "epub1")

        assert "Disk full" in result["error"]
        state = await runner.get_state("job1")
        assert state.get("status") == "failed"
        assert "Disk full" in (state.get("error") or "")
        # First failure: batch stays resumable.
        meta = await runner.get_batch_state("epub1")
        assert meta.get("status") == "ready_to_finalize"
        assert meta.get("finalize_attempts") == 1

    run(_run())


def test_polish_wrapper_promotes_status_to_running(make_runner):
    """Parity with _finalize_batch_job_safe: resume-after-restart must
    re-promote the job from 'interrupted' before finalize runs."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_state("job1", status="interrupted", phase="batch_polling")

        seen: dict = {}

        async def fake_finalize(runner_, *, job_id, epub_id):
            seen.update(await runner_.get_state(job_id))
            return {"epub_id": epub_id, "status": "complete"}

        with patch.object(jobs, "finalize_polish_batch_job", fake_finalize):
            await jobs._finalize_polish_batch_job_safe(runner, "job1", "epub1")

        assert seen.get("status") == "running"
        assert seen.get("phase") == "finalizing"

    run(_run())


# ── H1: fetch failure raises (handled by the wrappers, not in-function) ─────


@pytest.mark.parametrize("finalizer,kind", [
    (jobs.finalize_batch_job, "translate"),
    (jobs.finalize_polish_batch_job, "polish"),
])
def test_fetch_failure_raises_for_wrapper_to_handle(
        make_runner, finalizer, kind):
    """fetch_batch_results failure must propagate as RuntimeError so the
    safety wrapper applies the bounded-retry policy. The old in-function
    handling marked the job failed but left batch_state stranded at
    ready_to_finalize forever."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, kind=kind)

        def fetch_boom(*a, **kw):
            raise ConnectionError("provider 5xx")

        with (
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.fetch_batch_results", fetch_boom),
        ):
            with pytest.raises(RuntimeError, match="provider 5xx"):
                await finalizer(runner, job_id="job1", epub_id="epub1")

    run(_run())


def test_fetch_failure_through_wrapper_keeps_batch_resumable(make_runner):
    """End-to-end through the wrapper: transient fetch failure → job failed
    with retry note, batch still ready_to_finalize, attempt counted."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await _plant_batch(runner, kind="polish")

        def fetch_boom(*a, **kw):
            raise ConnectionError("network blip")

        with (
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.fetch_batch_results", fetch_boom),
        ):
            result = await jobs._finalize_polish_batch_job_safe(
                runner, "job1", "epub1")

        assert "network blip" in result["error"]
        meta = await runner.get_batch_state("epub1")
        assert meta.get("status") == "ready_to_finalize"
        assert meta.get("finalize_attempts") == 1
        state = await runner.get_state("job1")
        assert state.get("status") == "failed"

    run(_run())
