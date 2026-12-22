"""Session 6 new tests: batch state roundtrip, scan semantics, cross-row isolation.

These cover the JobRunner batch API that replaces the Redis batch hash
(_set_batch_meta / _get_batch_meta / _scan_batch_meta) for the batch
functions ported in this session.

Three test groups:
1. Batch state roundtrip — hot cols and extra survive set/get.
2. Scan semantics — scan_active_batches returns only active statuses.
3. Cross-row isolation — batch_state and job_state are independent rows;
   finalize reads consistent values from both without cross-contamination.
"""

from __future__ import annotations

import asyncio

import pytest


# ── 1. Batch state roundtrip ────────────────────────────────────────────


def test_batch_state_hot_cols_roundtrip(make_runner):
    """Fields in _BATCH_HOT_COLS survive a set_batch_state/get_batch_state
    cycle without corruption or type coercion."""
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "epub-hot",
            status="submitted",
            kind="translate",
            provider="mistral",
            provider_batch_id="batch-abc",
            total_chapters=12,
            submitted_at=1_700_000_000.0,
            poll_step=3,
        )
        return await runner.get_batch_state("epub-hot")

    state = asyncio.run(_run())

    assert state["status"] == "submitted"
    assert state["kind"] == "translate"
    assert state["provider"] == "mistral"
    assert state["provider_batch_id"] == "batch-abc"
    assert state["total_chapters"] == 12
    assert state["submitted_at"] == pytest.approx(1_700_000_000.0)
    assert state["poll_step"] == 3


def test_batch_state_extra_roundtrip(make_runner):
    """Long-tail fields (custom_id_map, target_language, model, intensity)
    that are NOT in _BATCH_HOT_COLS route to the `extra` JSON column and
    survive a set/get roundtrip intact."""
    runner = make_runner()

    custom_id_map = {"cust_0001": "ch01", "cust_0002": "ch02"}

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "epub-extra",
            status="polling",
            kind="polish",
            provider="anthropic",
            provider_batch_id="batch-xyz",
            target_language="Swedish",
            model="claude-sonnet-4-6",
            intensity="thorough",
            custom_id_map=custom_id_map,
            custom_instructions="Keep it formal.",
        )
        return await runner.get_batch_state("epub-extra")

    state = asyncio.run(_run())

    assert state["status"] == "polling"
    assert state["target_language"] == "Swedish"
    assert state["model"] == "claude-sonnet-4-6"
    assert state["intensity"] == "thorough"
    assert state["custom_id_map"] == custom_id_map
    assert state["custom_instructions"] == "Keep it formal."


def test_batch_state_returns_empty_dict_when_missing(make_runner):
    """get_batch_state for an unknown epub_id returns {} (falsy), not None,
    matching the `if not existing_meta:` guard in the submit functions."""
    runner = make_runner()

    async def _run():
        await runner.start()
        return await runner.get_batch_state("nonexistent-epub")

    result = asyncio.run(_run())

    assert result == {}
    assert not result  # must be falsy for the guard to work


# ── 2. Scan semantics ────────────────────────────────────────────────────


def test_scan_active_batches_returns_only_active(make_runner):
    """scan_active_batches returns submitted/polling/ready_to_finalize rows
    and excludes terminal statuses (failed, cancelled, finalized)."""
    runner = make_runner()

    active_statuses = ("submitted", "polling", "ready_to_finalize")
    terminal_statuses = ("failed", "cancelled", "finalized")
    all_statuses = active_statuses + terminal_statuses

    async def _run():
        await runner.start()
        for status in all_statuses:
            await runner.set_batch_state(
                f"epub-{status}",
                status=status,
                kind="translate",
                provider="mistral",
                provider_batch_id=f"batch-{status}",
            )
        return await runner.scan_active_batches()

    results = asyncio.run(_run())

    returned_statuses = {r["status"] for r in results}
    assert returned_statuses == set(active_statuses), (
        f"scan_active_batches returned unexpected statuses: {returned_statuses}"
    )
    # Terminal statuses must be absent.
    for status in terminal_statuses:
        assert not any(r["status"] == status for r in results), (
            f"Terminal status {status!r} leaked into scan results"
        )


def test_scan_active_batches_includes_epub_id(make_runner):
    """Each dict returned by scan_active_batches includes epub_id so the
    poller can identify which book each batch belongs to."""
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "epub-scan-id-test",
            status="submitted",
            kind="translate",
            provider="anthropic",
            provider_batch_id="batch-scan",
        )
        rows = await runner.scan_active_batches()
        return [r for r in rows if r.get("epub_id") == "epub-scan-id-test"]

    matches = asyncio.run(_run())

    assert len(matches) == 1
    assert matches[0]["epub_id"] == "epub-scan-id-test"
    assert matches[0]["provider_batch_id"] == "batch-scan"


# ── 3. Cross-row isolation ───────────────────────────────────────────────


def test_batch_state_and_job_state_are_independent_rows(make_runner):
    """batch_state and job_state are separate SQLite tables.

    Writing to one must not affect the other. This mirrors the production
    path where finalize_batch_job / finalize_polish_batch_job call both
    runner.set_batch_state(epub_id, ...) and runner.set_state(job_id, ...)
    in the same function, and then reads them back via get_batch_state and
    get_state without cross-contamination.
    """
    runner = make_runner()

    async def _run():
        await runner.start()

        # Write distinct values to each table.
        await runner.set_batch_state(
            "epub-cross",
            status="ready_to_finalize",
            kind="translate",
            provider="mistral",
            provider_batch_id="batch-cross",
            total_chapters=5,
            target_language="Swedish",   # extra field
        )
        await runner.set_state(
            "job-cross",
            status="running",
            phase="recovery",
            epub_id="epub-cross",
            model="mistral/mistral-large-latest",
            target_language="Swedish",
            submitted_at=1_700_000_000.0,
        )

        batch = await runner.get_batch_state("epub-cross")
        job = await runner.get_state("job-cross")
        return batch, job

    batch, job = asyncio.run(_run())

    # Batch-specific fields must be in batch, not in job.
    assert batch["status"] == "ready_to_finalize"
    assert batch["kind"] == "translate"
    assert batch["provider_batch_id"] == "batch-cross"
    assert batch["total_chapters"] == 5
    assert batch["target_language"] == "Swedish"

    # Job-specific fields must be in job, not in batch.
    assert job["status"] == "running"
    assert job["phase"] == "recovery"
    assert job["model"] == "mistral/mistral-large-latest"
    assert job["submitted_at"] == pytest.approx(1_700_000_000.0)

    # No cross-contamination: values written to one table don't appear in the other.
    # total_chapters was only written to batch; submitted_at only to job.
    assert job.get("total_chapters") is None, (
        f"batch-only field total_chapters leaked into job state: {job.get('total_chapters')}"
    )
    assert batch.get("submitted_at") is None or batch.get("submitted_at") == 0.0, (
        f"job-only submitted_at value leaked into batch (unexpected non-zero)"
    )
    # provider_batch_id is a hot col in both tables, but was only written to batch.
    assert job.get("provider_batch_id") is None, (
        f"provider_batch_id from batch leaked into job: {job.get('provider_batch_id')}"
    )


def test_finalize_sees_consistent_batch_and_job_state(make_runner):
    """Simulates the finalize read sequence: batch meta is read first to
    get provider/model/etc., then job state is read for _build_run_stats.
    Both reads must return correct values even when written in separate
    set_state / set_batch_state calls."""
    runner = make_runner()

    async def _run():
        await runner.start()

        # Simulate what poll_batch_jobs + submit job wrote.
        await runner.set_batch_state(
            "epub-finalize-sim",
            status="ready_to_finalize",
            kind="polish",
            provider="anthropic",
            provider_batch_id="batch-finalize-sim",
            model="claude-sonnet-4-6",        # extra
            target_language="Swedish",        # extra
            intensity="standard",             # extra
            custom_id_map={"c0001": "ch01"},  # extra
            job_id="job-finalize-sim",        # hot
        )
        await runner.set_state(
            "job-finalize-sim",
            status="running",
            phase="batch_completed",
            epub_id="epub-finalize-sim",
            model="claude-sonnet-4-6",
            target_language="Swedish",
            mode="polish-batch",
            submitted_at=1_700_100_000.0,
        )

        # Finalize read sequence.
        batch = await runner.get_batch_state("epub-finalize-sim")
        job = await runner.get_state("job-finalize-sim")
        return batch, job

    batch, job = asyncio.run(_run())

    # Batch meta yields all fields finalize_polish_batch_job needs.
    assert batch["kind"] == "polish"
    assert batch["provider"] == "anthropic"
    assert batch["provider_batch_id"] == "batch-finalize-sim"
    assert batch["model"] == "claude-sonnet-4-6"
    assert batch["target_language"] == "Swedish"
    assert batch["intensity"] == "standard"
    assert batch["custom_id_map"] == {"c0001": "ch01"}
    assert batch["job_id"] == "job-finalize-sim"

    # Job state yields what _build_run_stats needs.
    assert job["status"] == "running"
    assert job["submitted_at"] == pytest.approx(1_700_100_000.0)
    assert job["mode"] == "polish-batch"
