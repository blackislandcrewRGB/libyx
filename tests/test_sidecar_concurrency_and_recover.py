"""Tests for two Tier-1 robustness fixes in cli/sidecar.py:

  1. `_refuse_if_book_busy` — the one-job-per-book concurrency guard now
     applied to the start handlers (previously only preview/recover had it).
  2. `_handle_recover_batch` dispatch-by-kind — a polish batch must route
     through the polish finalizer, not the translate one, and an unknown /
     errored finalize must end terminally (never stuck at running).

Style mirrors tests/test_cli_sidecar.py: a real :memory: JobRunner driven
through asyncio.run(_inner()).
"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.job_runner import JobRunner
from cli import sidecar


def run(coro):
    return asyncio.run(coro)


def _make_runner() -> JobRunner:
    return JobRunner(":memory:")


# ── F8: cancel must not overwrite a terminal status ─────────────────────────

def test_cancel_does_not_overwrite_terminal_complete():
    """A cancel racing a just-finished job (task absent) must NOT flip a paid
    'complete' to 'cancelled' — that would invite a re-run + re-bill."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_state("done1", epub_id="E", status="complete", phase="done")
            await sidecar._handle_cancel(runner, {}, {"job_id": "done1"})
            assert (await runner.get_state("done1"))["status"] == "complete"
        finally:
            await runner.stop()

    run(_inner())


def test_cancel_writes_cancelled_for_non_terminal():
    """A cancel on a still-running task-absent job must write cancelled so the
    UI unfreezes (None/non-terminal → write)."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_state("run1", epub_id="E", status="running", phase="translating")
            await sidecar._handle_cancel(runner, {}, {"job_id": "run1"})
            assert (await runner.get_state("run1"))["status"] == "cancelled"
        finally:
            await runner.stop()

    run(_inner())


# ── F9: lazy reconcile of a phantom 'running' row from a crashed process ─────

def test_get_running_job_reconciles_phantom_from_previous_boot():
    """A running row last touched before THIS process booted is a crashed
    previous sidecar's phantom — reconcile it and free the book."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_state("ghost", epub_id="E", status="running")
            # Simulate booting AFTER the row was last written (previous process).
            runner._boot_time = time.time() + 3600
            assert await runner.get_running_job_for_epub("E") is None
            assert (await runner.get_state("ghost"))["status"] == "interrupted"
        finally:
            await runner.stop()

    run(_inner())


def test_get_running_job_keeps_live_in_process_job():
    """A running row written AFTER boot belongs to a live in-process job (e.g.
    mid-long-chapter) and must keep blocking — never reconciled."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_state("live", epub_id="E", status="running")
            assert await runner.get_running_job_for_epub("E") == "live"
            assert (await runner.get_state("live"))["status"] == "running"
        finally:
            await runner.stop()

    run(_inner())


def test_get_running_job_keeps_phantom_backed_by_active_batch():
    """A pre-boot running row that still has a live provider batch must stay
    busy — the batch will be finalized on the next poll/restart."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_state("bjob", epub_id="E", status="running",
                                   provider_batch_id="msgbatch_x")
            await runner.set_batch_state("E", job_id="bjob", status="polling")
            runner._boot_time = time.time() + 3600
            assert await runner.get_running_job_for_epub("E") == "bjob"
            assert (await runner.get_state("bjob"))["status"] == "running"
        finally:
            await runner.stop()

    run(_inner())


# ── 1. concurrency guard ────────────────────────────────────────────────────

def test_refuse_if_book_busy_blocks_second_job():
    """A running job for epub E must block a second job on E and mark it failed."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_state("jobA", epub_id="E", status="running")
            refused = await sidecar._refuse_if_book_busy(
                runner, "jobB", "E", cmd="start",
            )
            assert refused is True
            row = await runner.get_state("jobB")
            assert row["status"] == "failed"
            assert "already running" in (row.get("error") or "")
        finally:
            await runner.stop()

    run(_inner())


def test_refuse_if_book_busy_allows_when_idle():
    """No running job for the book → guard lets the new job through."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            # A different book is busy; ours is free.
            await runner.set_state("jobA", epub_id="OTHER", status="running")
            refused = await sidecar._refuse_if_book_busy(
                runner, "jobB", "E", cmd="start",
            )
            assert refused is False
            assert await runner.get_state("jobB") == {}
        finally:
            await runner.stop()

    run(_inner())


def test_refuse_if_book_busy_ignores_self():
    """A job must not block itself (e.g. a retry reusing the same job_id)."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_state("jobA", epub_id="E", status="running")
            refused = await sidecar._refuse_if_book_busy(
                runner, "jobA", "E", cmd="start",
            )
            assert refused is False
        finally:
            await runner.stop()

    run(_inner())


# ── 2. recover_batch dispatch-by-kind ───────────────────────────────────────

async def _dispatch_recover_and_drain(runner, epub_id: str, job_id: str):
    """Dispatch a recover_batch command and await the background _run task."""
    jobs: dict = {}
    await sidecar._dispatch(runner, jobs, json.dumps({
        "cmd": "recover_batch", "job_id": job_id, "epub_id": epub_id,
    }))
    task = jobs.get(job_id)
    if task is not None:
        await task
    return jobs


def test_recover_batch_dispatches_polish_finalizer(tmp_path):
    """A failed POLISH batch routed through recover must call the polish
    finalizer (not the translate one) and tag job_kind='polish'."""
    src = tmp_path / "source.epub"
    src.write_bytes(b"PK\x03\x04stub")  # only needs to exist; finalizer is mocked

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_batch_state(
                "epubP", kind="polish", status="failed",
                provider="anthropic", provider_batch_id="msgbatch_p",
            )
            from app import jobs as _jobs
            translate_fin = AsyncMock(return_value={"status": "complete"})
            polish_fin = AsyncMock(return_value={"epub_id": "epubP", "status": "complete"})
            with patch.object(_jobs, "_finalize_batch_job_safe", translate_fin), \
                 patch.object(_jobs, "_finalize_polish_batch_job_safe", polish_fin), \
                 patch("app.storage.book_paths",
                       return_value=SimpleNamespace(source=src)):
                await _dispatch_recover_and_drain(runner, "epubP", "jobP")

            polish_fin.assert_awaited_once()
            translate_fin.assert_not_awaited()
            row = await runner.get_state("jobP")
            assert row.get("job_kind") == "polish"
        finally:
            await runner.stop()

    run(_inner())


def test_recover_batch_dispatches_translate_finalizer(tmp_path):
    """A translate batch (the default when kind is absent) routes through the
    translate finalizer in salvage mode."""
    src = tmp_path / "source.epub"
    src.write_bytes(b"PK\x03\x04stub")

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_batch_state(
                "epubT", kind="translate", status="failed",
                provider="mistral", provider_batch_id="bt_x",
            )
            from app import jobs as _jobs
            translate_fin = AsyncMock(return_value={"status": "complete"})
            polish_fin = AsyncMock(return_value={"status": "complete"})
            with patch.object(_jobs, "_finalize_batch_job_safe", translate_fin), \
                 patch.object(_jobs, "_finalize_polish_batch_job_safe", polish_fin), \
                 patch("app.storage.book_paths",
                       return_value=SimpleNamespace(source=src)):
                await _dispatch_recover_and_drain(runner, "epubT", "jobT")

            translate_fin.assert_awaited_once()
            assert translate_fin.await_args.kwargs.get("salvage") is True
            polish_fin.assert_not_awaited()
            row = await runner.get_state("jobT")
            assert row.get("job_kind") == "translate"
        finally:
            await runner.stop()

    run(_inner())


def test_recover_batch_unknown_kind_fails_terminally(tmp_path):
    """An unrecognised batch kind must end the job as failed without calling
    any finalizer (never left stuck at running)."""
    src = tmp_path / "source.epub"
    src.write_bytes(b"PK\x03\x04stub")

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_batch_state("epubX", kind="something_new", status="failed")
            from app import jobs as _jobs
            translate_fin = AsyncMock()
            polish_fin = AsyncMock()
            with patch.object(_jobs, "_finalize_batch_job_safe", translate_fin), \
                 patch.object(_jobs, "_finalize_polish_batch_job_safe", polish_fin), \
                 patch("app.storage.book_paths",
                       return_value=SimpleNamespace(source=src)):
                await _dispatch_recover_and_drain(runner, "epubX", "jobX")

            translate_fin.assert_not_awaited()
            polish_fin.assert_not_awaited()
            row = await runner.get_state("jobX")
            assert row["status"] == "failed"
            assert "unknown kind" in (row.get("error") or "").lower()
        finally:
            await runner.stop()

    run(_inner())


def test_recover_batch_error_return_marks_failed(tmp_path):
    """A finalizer that returns {"error": ...} WITHOUT raising must still drive
    the job to a terminal failed status — not leave it stuck at running."""
    src = tmp_path / "source.epub"
    src.write_bytes(b"PK\x03\x04stub")

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            await runner.set_batch_state("epubE", kind="polish", status="failed")
            from app import jobs as _jobs
            polish_fin = AsyncMock(return_value={"error": "wrong_kind"})
            with patch.object(_jobs, "_finalize_batch_job_safe", AsyncMock()), \
                 patch.object(_jobs, "_finalize_polish_batch_job_safe", polish_fin), \
                 patch("app.storage.book_paths",
                       return_value=SimpleNamespace(source=src)):
                await _dispatch_recover_and_drain(runner, "epubE", "jobE")

            row = await runner.get_state("jobE")
            assert row["status"] == "failed"
            assert "wrong_kind" in (row.get("error") or "")
        finally:
            await runner.stop()

    run(_inner())
