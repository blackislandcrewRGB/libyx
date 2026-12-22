"""Tests for JobRunner — SQLite-backed job state store (D-006).

All tests use :memory: databases via the make_runner fixture so they
are isolated and leave no files on disk.
"""

from __future__ import annotations

import asyncio
import time

import aiosqlite
import pytest

from app.job_runner import JobRunner


# ── helpers ──────────────────────────────────────────────────────────────────


def run(coro):
    return asyncio.run(coro)


# ── start / schema ───────────────────────────────────────────────────────────


def test_start_creates_tables(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        cur = await runner._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='job_state'"
        )
        assert await cur.fetchone() is not None, "job_state table not found"
        cur = await runner._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='batch_state'"
        )
        assert await cur.fetchone() is not None, "batch_state table not found"

    run(_run())


def test_start_is_idempotent(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        conn_first = runner._conn
        await runner.start()
        assert runner._conn is conn_first, "start() must not reopen connection"

    run(_run())


# ── set_state / get_state ────────────────────────────────────────────────────


def test_set_get_state_hot_cols(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_state(
            "job-1", status="running", epub_id="book-1", submitted_at=1234.5
        )
        state = await runner.get_state("job-1")
        assert state["status"] == "running"
        assert state["epub_id"] == "book-1"
        assert state["submitted_at"] == pytest.approx(1234.5)

    run(_run())


def test_set_state_dict_hot_col_roundtrip(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        usage = {"claude-sonnet-4-6": {"calls": 3, "prompt_tokens": 500}}
        await runner.set_state("job-1", usage_by_model=usage)
        state = await runner.get_state("job-1")
        assert state["usage_by_model"] == usage

    run(_run())


def test_set_state_extra_rmw_preserves_existing_keys(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_state("job-1", custom_a="alpha")
        await runner.set_state("job-1", custom_b="beta")
        state = await runner.get_state("job-1")
        assert state["custom_a"] == "alpha", "existing extra key overwritten"
        assert state["custom_b"] == "beta", "new extra key missing"

    run(_run())


def test_get_state_returns_empty_for_unknown_job(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        state = await runner.get_state("no-such-job")
        assert state == {}

    run(_run())


# ── is_cancelled / cancel ─────────────────────────────────────────────────────


def test_is_cancelled_false_by_default(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_state("job-1", status="running")
        assert await runner.is_cancelled("job-1") is False

    run(_run())


def test_cancel_sets_cancelled_true(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_state("job-1", status="running")
        await runner.cancel("job-1")
        assert await runner.is_cancelled("job-1") is True

    run(_run())


def test_cancel_creates_row_for_missing_job(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        # cancel() must upsert — no row beforehand must not be a no-op.
        await runner.cancel("ghost-job")
        assert await runner.is_cancelled("ghost-job") is True

    run(_run())


def test_cancel_before_set_state_survives_subsequent_set_state(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        # Simulate: cancel arrives before the job's first set_state.
        await runner.cancel("pre-cancel-job")
        # Job starts and writes its initial state — must not clear cancelled.
        await runner.set_state("pre-cancel-job", status="running", phase="reading_epub")
        assert await runner.is_cancelled("pre-cancel-job") is True
        state = await runner.get_state("pre-cancel-job")
        assert state["status"] == "running"   # job state is visible
        assert state["cancelled"] == 1        # cancel flag is preserved

    run(_run())


# ── set_batch_state / get_batch_state ────────────────────────────────────────


def test_set_get_batch_state(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_batch_state(
            "epub-1", status="submitted", submitted_at=9999.0, total_chapters=5
        )
        state = await runner.get_batch_state("epub-1")
        assert state["status"] == "submitted"
        assert state["submitted_at"] == pytest.approx(9999.0)
        assert state["total_chapters"] == 5

    run(_run())


# ── scan_active_batches ───────────────────────────────────────────────────────


def test_scan_active_batches_returns_correct_subset(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        for epub_id, status in [
            ("e-submitted", "submitted"),
            ("e-polling", "polling"),
            ("e-ready", "ready_to_finalize"),
            ("e-done", "finalized"),
            ("e-failed", "failed"),
        ]:
            await runner.set_batch_state(epub_id, status=status)
        active = await runner.scan_active_batches()
        ids = {b["epub_id"] for b in active}
        assert ids == {"e-submitted", "e-polling", "e-ready"}

    run(_run())


# ── poll_batch_jobs stub ──────────────────────────────────────────────────────


def test_poll_batch_jobs_returns_dict(make_runner):
    async def _run():
        runner = make_runner()
        await runner.start()
        result = await runner.poll_batch_jobs()
        assert isinstance(result, dict)

    run(_run())


# ── stop ──────────────────────────────────────────────────────────────────────


def test_stop_marks_running_interrupted_and_closes(make_runner, tmp_path):
    db_path = str(tmp_path / "runner.db")

    async def _run():
        runner = make_runner(db_path)
        await runner.start()
        await runner.set_state("job-running", status="running")
        await runner.set_state("job-complete", status="complete")
        await runner.stop()
        assert runner._conn is None

        async with aiosqlite.connect(db_path) as conn:
            cur = await conn.execute(
                "SELECT status FROM job_state WHERE job_id = ?", ("job-running",)
            )
            row = await cur.fetchone()
            assert row[0] == "interrupted"

            cur = await conn.execute(
                "SELECT status FROM job_state WHERE job_id = ?", ("job-complete",)
            )
            row = await cur.fetchone()
            assert row[0] == "complete"

    run(_run())


# ── start — orphan-row reconciliation (R-01) ─────────────────────────────────


def test_start_reconciles_stale_orphan_running_rows(make_runner, tmp_path):
    """start() must flip stale status='running' rows to 'interrupted'.

    Simulates a hard-kill scenario: seed a 'running' row, backdate its
    updated_at past the recovery grace window (simulating a long-dead
    runner), then open a fresh runner and call start(). The stale orphan
    must be reconciled to 'interrupted'; non-running rows are untouched.
    """
    db_path = str(tmp_path / "runner.db")

    async def _seed():
        runner = make_runner(db_path)
        await runner.start()
        await runner.set_state("orphan-job", status="running", epub_id="book-1")
        await runner.set_state("done-job", status="complete")
        # Backdate the orphan past the grace window so start()-recovery
        # treats it as a hard-killed leftover.
        await runner._conn.execute(
            "UPDATE job_state SET updated_at = ? WHERE job_id = ?",
            (time.time() - 300.0, "orphan-job"),
        )
        await runner._conn.commit()
        await runner._conn.close()
        runner._conn = None

    async def _restart():
        before = time.time()
        runner = make_runner(db_path)
        await runner.start()

        orphan = await runner.get_state("orphan-job")
        assert orphan["status"] == "interrupted", (
            f"expected 'interrupted', got {orphan['status']!r}"
        )
        assert orphan["updated_at"] >= before, "updated_at must be refreshed"

        done = await runner.get_state("done-job")
        assert done["status"] == "complete", "non-running row must be untouched"

    run(_seed())
    run(_restart())


def test_start_preserves_fresh_running_rows_from_peer_runner(make_runner, tmp_path):
    """start() must NOT clobber a peer runner's live running row.

    Scenario: UI sidecar is mid-translation (fresh updated_at). A developer
    launches a CLI tool that opens its own JobRunner against the same DB.
    The CLI's start()-recovery must preserve the peer's row because it's
    presumed alive — only rows older than the grace window are reconciled.
    """
    db_path = str(tmp_path / "runner.db")

    async def _scenario():
        # Peer ("UI sidecar") writes a fresh running row.
        peer = make_runner(db_path)
        await peer.start()
        await peer.set_state("ui-job", status="running", epub_id="book-1")
        # Don't stop() the peer — it's still alive.
        await peer._conn.close()  # release lock; row still has fresh updated_at
        peer._conn = None

        # CLI starts a parallel runner against the same DB.
        cli = make_runner(db_path)
        await cli.start()

        ui_state = await cli.get_state("ui-job")
        assert ui_state["status"] == "running", (
            f"peer's fresh running row was clobbered: status={ui_state['status']!r}"
        )

        await cli.stop()

    run(_scenario())
