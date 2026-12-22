"""Tests for the seen_at migration in batch_state.

Covers:
1. Fresh install: seen_at column exists from DDL and is readable/writable.
2. Existing install: ALTER TABLE migration adds seen_at; finalized rows are
   backfilled so they don't resurface as new banners after upgrade.
3. Idempotency: calling start() twice does not raise.
"""
from __future__ import annotations

import asyncio
import sqlite3

import pytest

from app.job_runner import JobRunner


def test_seen_at_present_on_fresh_install(make_runner):
    """seen_at column exists on a fresh in-memory install."""
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state("epub-a", status="finalized", seen_at=1_700_000_000.0)
        return await runner.get_batch_state("epub-a")

    state = asyncio.run(_run())
    assert state["seen_at"] == pytest.approx(1_700_000_000.0)


def test_migration_adds_seen_at_to_existing_db(tmp_path):
    """ALTER TABLE migration runs when seen_at is absent from existing DB."""
    db_path = tmp_path / "state.db"

    # Simulate an older DB: full production schema minus the seen_at column.
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE batch_state (
            epub_id              TEXT PRIMARY KEY,
            job_id               TEXT,
            status               TEXT,
            kind                 TEXT,
            provider             TEXT,
            provider_batch_id    TEXT,
            next_check_at        REAL,
            poll_step            INTEGER,
            submitted_at         REAL,
            completed_at         REAL,
            failed_at            REAL,
            finalized_at         REAL,
            total_chapters       INTEGER,
            output_path          TEXT,
            last_provider_status TEXT,
            last_check_error     TEXT,
            extra                TEXT NOT NULL DEFAULT '{}',
            updated_at           REAL NOT NULL
        )
    """)
    conn.execute(
        "INSERT INTO batch_state (epub_id, status, finalized_at, updated_at)"
        " VALUES ('old-epub', 'finalized', 1700000000.0, 1700000001.0)"
    )
    conn.execute(
        "INSERT INTO batch_state (epub_id, status, updated_at)"
        " VALUES ('polling-epub', 'polling', 1700000002.0)"
    )
    conn.commit()
    conn.close()

    runner = JobRunner(str(db_path))
    asyncio.run(runner.start())

    conn2 = sqlite3.connect(str(db_path))
    # Finalized row must have seen_at backfilled (not NULL).
    row_finalized = conn2.execute(
        "SELECT seen_at FROM batch_state WHERE epub_id = 'old-epub'"
    ).fetchone()
    assert row_finalized is not None
    assert row_finalized[0] is not None, "finalized row should be backfilled"

    # Non-finalized row must remain NULL so it does not appear as seen.
    row_polling = conn2.execute(
        "SELECT seen_at FROM batch_state WHERE epub_id = 'polling-epub'"
    ).fetchone()
    assert row_polling is not None
    assert row_polling[0] is None, "polling row must not be backfilled"
    conn2.close()

    asyncio.run(runner.stop())


def test_migration_idempotent(tmp_path):
    """Calling start() twice (column already present) does not raise."""
    db_path = tmp_path / "state.db"
    runner = JobRunner(str(db_path))

    async def _run():
        await runner.start()
        # Second start() — seen_at already in schema, ALTER is a no-op.
        await runner.start()

    asyncio.run(_run())
    asyncio.run(runner.stop())


def test_get_epub_id_for_job(make_runner):
    """get_epub_id_for_job returns epub_id for a known job, None for unknown."""
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_state("job-x", epub_id="epub-x", status="running")
        found = await runner.get_epub_id_for_job("job-x")
        missing = await runner.get_epub_id_for_job("no-such-job")
        return found, missing

    found, missing = asyncio.run(_run())
    assert found == "epub-x"
    assert missing is None
