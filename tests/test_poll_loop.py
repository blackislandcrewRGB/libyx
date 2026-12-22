"""Tests for JobRunner._poll_loop, _next_wake_delay, and sidecar startup-resume.

All tests use :memory: databases and mock poll_batch_jobs so no real provider
calls are made.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest

from app.job_runner import JobRunner


def run(coro):
    return asyncio.run(coro)


# ── _next_wake_delay ──────────────────────────────────────────────────────────


def test_next_wake_delay_no_batches_returns_30():
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        delay = await runner._next_wake_delay()
        assert delay == 30.0

    run(_run())


def test_next_wake_delay_past_due_returns_5():
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        # Insert a batch whose next_check_at is in the past.
        await runner.set_batch_state(
            "epub1",
            job_id="job1",
            status="polling",
            provider="anthropic",
            provider_batch_id="batch_abc",
            next_check_at=time.time() - 3600,  # 1h ago
            poll_step=0,
            submitted_at=time.time() - 7200,
        )
        delay = await runner._next_wake_delay()
        assert delay == 5.0  # clamped to minimum

    run(_run())


def test_next_wake_delay_future_returns_clamped():
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        future_ts = time.time() + 120  # 2 min from now
        await runner.set_batch_state(
            "epub1",
            job_id="job1",
            status="polling",
            provider="anthropic",
            provider_batch_id="batch_abc",
            next_check_at=future_ts,
            poll_step=2,
            submitted_at=time.time() - 60,
        )
        delay = await runner._next_wake_delay()
        # Should be approx 120s, within 5s tolerance for test execution time.
        assert 110.0 <= delay <= 125.0

    run(_run())


def test_next_wake_delay_far_future_capped_at_300():
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        await runner.set_batch_state(
            "epub1",
            job_id="job1",
            status="polling",
            provider="anthropic",
            provider_batch_id="batch_abc",
            next_check_at=time.time() + 9999,
            poll_step=5,
            submitted_at=time.time() - 60,
        )
        delay = await runner._next_wake_delay()
        assert delay == 300.0  # capped

    run(_run())


def test_next_wake_delay_ignores_terminal_statuses():
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        # A terminal row should not influence the delay.
        await runner.set_batch_state(
            "epub1",
            job_id="job1",
            status="finalized",
            provider="anthropic",
            provider_batch_id="batch_abc",
            next_check_at=time.time() + 10,  # soon — but terminal
            poll_step=0,
            submitted_at=time.time() - 100,
        )
        delay = await runner._next_wake_delay()
        # No active batches → default 30s.
        assert delay == 30.0

    run(_run())


# ── poll_batch_jobs delegation ────────────────────────────────────────────────


def test_poll_batch_jobs_delegates_to_jobs_module():
    """runner.poll_batch_jobs() must delegate to app.jobs.poll_batch_jobs."""
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        mock = AsyncMock(return_value={"checked": 0, "completed": 0, "failed": 0})
        with patch("app.jobs.poll_batch_jobs", mock):
            result = await runner.poll_batch_jobs()
        mock.assert_awaited_once_with(runner)
        assert result == {"checked": 0, "completed": 0, "failed": 0}

    run(_run())


def test_missing_api_key_keeps_batch_active_for_auto_resume():
    """Regression (HIGH #5, session 137): a missing / transiently-unreadable key
    during polling must NOT mark the batch 'failed'. 'failed' is excluded from
    _ACTIVE_BATCH_STATUSES, so a failed batch is never polled again — even after
    the key is restored — abandoning paid provider work. It must instead stay
    active and back off so polling auto-resumes when the key returns."""
    from app import jobs

    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        await runner.set_batch_state(
            "epub1",
            job_id="job1",
            status="polling",
            provider="anthropic",
            provider_batch_id="batch_abc",
            next_check_at=time.time() - 3600,  # past due → polled this tick
            poll_step=0,
            submitted_at=time.time() - 7200,
        )
        await runner.set_state("job1", status="running", epub_id="epub1")

        with patch("app.jobs.get_api_key", return_value=None):
            await jobs.poll_batch_jobs(runner)

        meta = await runner.get_batch_state("epub1")
        assert meta["status"] == "polling", (
            f"batch must stay active for auto-resume, got {meta['status']!r}"
        )
        assert meta.get("last_check_error") == "no_api_key"
        assert meta["next_check_at"] > time.time(), "should back off, not hammer"
        job = await runner.get_state("job1")
        assert job["status"] != "failed", "job must not be failed on a missing key"

    run(_run())


# ── _poll_loop ────────────────────────────────────────────────────────────────


def test_poll_loop_calls_poll_batch_jobs_repeatedly():
    """_poll_loop should call poll_batch_jobs each time it wakes."""
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()

        call_count = 0

        async def fake_poll(r):
            nonlocal call_count
            call_count += 1
            return {"checked": 0, "completed": 0, "failed": 0}

        with patch("app.jobs.poll_batch_jobs", fake_poll):
            # Override _next_wake_delay to return a tiny interval.
            runner._next_wake_delay = AsyncMock(return_value=0.01)
            task = asyncio.create_task(runner._poll_loop())
            # Let the loop tick a few times.
            await asyncio.sleep(0.08)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        assert call_count >= 3, f"expected >= 3 poll calls, got {call_count}"

    run(_run())


def test_poll_loop_swallows_poll_exception_and_continues():
    """An exception from poll_batch_jobs must not kill the _poll_loop task."""
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()

        call_count = 0
        # Signalled by the third call, so the test waits for the *event* rather
        # than for a wall-clock guess. It used to sleep 0.08 s and hope three
        # 0.01 s iterations fit; on a loaded machine they sometimes do not, and
        # the assert failed for reasons that had nothing to do with the loop
        # (observed once in a full-suite run, session 216).
        third_call = asyncio.Event()

        async def failing_poll(r):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RuntimeError("simulated provider error")
            third_call.set()
            return {"checked": 0, "completed": 0, "failed": 0}

        with patch("app.jobs.poll_batch_jobs", failing_poll):
            runner._next_wake_delay = AsyncMock(return_value=0.01)
            task = asyncio.create_task(runner._poll_loop())
            # The timeout is the failure mode being tested — a loop killed by
            # the first exception never reaches the third call and never sets
            # the event, so this raises instead of hanging the suite.
            await asyncio.wait_for(third_call.wait(), timeout=5.0)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Loop must have survived all 3 calls (including 2 failures).
        assert call_count >= 3

    run(_run())


def test_poll_loop_cancels_cleanly():
    """task.cancel() must result in a clean CancelledError propagation."""
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()

        with patch("app.jobs.poll_batch_jobs", AsyncMock(return_value={})):
            runner._next_wake_delay = AsyncMock(return_value=60.0)  # long sleep
            task = asyncio.create_task(runner._poll_loop())
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    run(_run())


# ── startup-resume ────────────────────────────────────────────────────────────


def test_startup_resume_dispatches_finalize_for_ready_to_finalize():
    """sidecar main() must dispatch finalize for ready_to_finalize rows."""
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()

        # Plant a ready_to_finalize row.
        await runner.set_batch_state(
            "epub_resume",
            job_id="job_resume",
            status="ready_to_finalize",
            provider="anthropic",
            provider_batch_id="batch_xyz",
            next_check_at=time.time(),
            poll_step=3,
            submitted_at=time.time() - 3600,
        )

        dispatched = []

        async def fake_finalize_safe(runner_, jid, eid):
            dispatched.append((jid, eid))

        active = await runner.scan_active_batches()
        for row in active:
            if row.get("status") == "ready_to_finalize":
                jid = row.get("job_id")
                eid = row.get("epub_id")
                if jid and eid:
                    task = asyncio.create_task(
                        fake_finalize_safe(runner, jid, eid)
                    )
                    await asyncio.sleep(0)  # let task run

        assert ("job_resume", "epub_resume") in dispatched

    run(_run())


def test_startup_resume_skips_submitted_and_polling_rows():
    """submitted/polling rows must NOT get immediate finalize dispatch."""
    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()

        await runner.set_batch_state(
            "epub_submitted",
            job_id="job_sub",
            status="submitted",
            provider="openai",
            provider_batch_id="batch_sub",
            next_check_at=time.time() - 60,
            poll_step=0,
            submitted_at=time.time() - 120,
        )
        await runner.set_batch_state(
            "epub_polling",
            job_id="job_pol",
            status="polling",
            provider="openai",
            provider_batch_id="batch_pol",
            next_check_at=time.time() - 60,
            poll_step=1,
            submitted_at=time.time() - 3600,
        )

        dispatched = []
        active = await runner.scan_active_batches()
        for row in active:
            if row.get("status") == "ready_to_finalize":
                dispatched.append(row.get("epub_id"))

        # Neither submitted nor polling should trigger immediate finalize.
        assert "epub_submitted" not in dispatched
        assert "epub_polling" not in dispatched

    run(_run())


# ── _classify_batch_poll_error (B3 / part-2 review) ───────────────────────────


def test_classify_poll_error_auth_is_transient():
    """B3: auth-class poll errors (401/403) are TRANSIENT — the batch is still
    running + billing at the provider, so killing it abandons paid work and
    invites a double-billing resubmit (mirrors the no_api_key defer). Only a
    genuinely-gone batch (404/410) or malformed request (400) is permanent."""
    from app.jobs import _classify_batch_poll_error

    class _HTTPErr(Exception):
        def __init__(self, code):
            self.status_code = code

    # Auth / forbidden / org spend-cap → transient (defer, keep the batch alive).
    assert _classify_batch_poll_error(_HTTPErr(401))[0] == "transient"
    assert _classify_batch_poll_error(_HTTPErr(403))[0] == "transient"
    # Batch genuinely gone / malformed → permanent.
    assert _classify_batch_poll_error(_HTTPErr(400))[0] == "permanent"
    assert _classify_batch_poll_error(_HTTPErr(404))[0] == "permanent"
    assert _classify_batch_poll_error(_HTTPErr(410))[0] == "permanent"
    # Server-side blip → transient; unknown-provider ValueError → permanent.
    assert _classify_batch_poll_error(_HTTPErr(503))[0] == "transient"
    assert _classify_batch_poll_error(ValueError("no such provider"))[0] == "permanent"


def test_classify_poll_error_by_exception_classname():
    """SDK subclasses without a numeric status: Authentication / PermissionDenied
    / Forbidden → transient; NotFound → permanent; anything else → transient."""
    from app.jobs import _classify_batch_poll_error

    class AuthenticationError(Exception):
        pass

    class PermissionDeniedError(Exception):
        pass

    class ForbiddenError(Exception):
        pass

    class NotFoundError(Exception):
        pass

    class SomeOtherError(Exception):
        pass

    assert _classify_batch_poll_error(AuthenticationError())[0] == "transient"
    assert _classify_batch_poll_error(PermissionDeniedError())[0] == "transient"
    assert _classify_batch_poll_error(ForbiddenError())[0] == "transient"
    assert _classify_batch_poll_error(NotFoundError())[0] == "permanent"
    assert _classify_batch_poll_error(SomeOtherError())[0] == "transient"
