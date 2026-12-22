"""Tests for poll_batch_jobs dispatch by `kind` (translate vs polish).

Ported from epub-translator-llm/tests/test_polish_batch_dispatch.py §1
(cron-dispatch section). The FastAPI route tests (§2 in Epyx) are not
portable — Libyx has no routes; dispatch happens via the sidecar handler
(_handle_start_polish_batch). Sidecar-dispatch tests are added below as
a Libyx-specific supplement.
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, patch

import pytest

from app.job_runner import JobRunner


# ── Helpers ───────────────────────────────────────────────────────────────────


def run(coro):
    return asyncio.run(coro)


async def _make_runner_with_batch(kind: str | None, status: str = "polling") -> JobRunner:
    """Return a started in-memory runner with one batch row pre-inserted."""
    runner = JobRunner(":memory:")
    await runner.start()
    fields: dict = {
        "job_id": "job1",
        "provider": "anthropic",
        "provider_batch_id": "batch_abc",
        "model": "claude-sonnet-4-6",
        "submitted_at": 0,
        "next_check_at": 0,
        "poll_step": 1,
        "total_chapters": 5,
        "status": status,
    }
    if kind is not None:
        fields["kind"] = kind
    await runner.set_batch_state("book1", **fields)
    return runner


# ── Cron dispatch by kind (ported verbatim in spirit) ─────────────────────────


def test_poll_dispatches_translate_kind_to_translate_finalize():
    async def _run():
        runner = await _make_runner_with_batch(kind="translate")
        translate_fn = AsyncMock(return_value={})
        polish_fn = AsyncMock(return_value={})
        with (
            patch("app.jobs.check_batch_status", return_value="completed"),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs._finalize_batch_job_safe", translate_fn),
            patch("app.jobs._finalize_polish_batch_job_safe", polish_fn),
        ):
            await runner.poll_batch_jobs()
            await asyncio.sleep(0)  # let create_task tick
        translate_fn.assert_awaited_once()
        polish_fn.assert_not_awaited()

    run(_run())


def test_poll_dispatches_polish_kind_to_polish_finalize():
    async def _run():
        runner = await _make_runner_with_batch(kind="polish")
        translate_fn = AsyncMock(return_value={})
        polish_fn = AsyncMock(return_value={})
        with (
            patch("app.jobs.check_batch_status", return_value="completed"),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs._finalize_batch_job_safe", translate_fn),
            patch("app.jobs._finalize_polish_batch_job_safe", polish_fn),
        ):
            await runner.poll_batch_jobs()
            await asyncio.sleep(0)
        polish_fn.assert_awaited_once()
        translate_fn.assert_not_awaited()

    run(_run())


def test_poll_null_kind_warns_and_skips(caplog):
    """SQLite returns None for the kind column when not set (unlike Redis hash
    which omits the key entirely). None is not "translate" — the code falls
    into the unknown-kind branch. Libyx always writes kind explicitly, so no
    legacy-compat path is needed here (contrast with Epyx's arq variant)."""
    async def _run():
        runner = await _make_runner_with_batch(kind=None)
        translate_fn = AsyncMock(return_value={})
        polish_fn = AsyncMock(return_value={})
        with (
            patch("app.jobs.check_batch_status", return_value="completed"),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs._finalize_batch_job_safe", translate_fn),
            patch("app.jobs._finalize_polish_batch_job_safe", polish_fn),
        ):
            with caplog.at_level(logging.WARNING, logger="app.jobs"):
                await runner.poll_batch_jobs()
                await asyncio.sleep(0)
        translate_fn.assert_not_awaited()
        polish_fn.assert_not_awaited()

    run(_run())


def test_poll_warns_and_skips_unknown_kind(caplog):
    """An unrecognised kind must NOT enqueue anything — warning logged."""
    async def _run():
        runner = await _make_runner_with_batch(kind="something_new")
        translate_fn = AsyncMock(return_value={})
        polish_fn = AsyncMock(return_value={})
        with (
            patch("app.jobs.check_batch_status", return_value="completed"),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs._finalize_batch_job_safe", translate_fn),
            patch("app.jobs._finalize_polish_batch_job_safe", polish_fn),
        ):
            with caplog.at_level(logging.WARNING, logger="app.jobs"):
                await runner.poll_batch_jobs()
                await asyncio.sleep(0)
        translate_fn.assert_not_awaited()
        polish_fn.assert_not_awaited()
        assert any(
            "unknown batch kind" in r.message.lower()
            and "something_new" in r.message
            for r in caplog.records
        ), [r.message for r in caplog.records]

    run(_run())


# ── Sidecar dispatch (Libyx-specific — replaces Epyx route tests) ──────────────


def test_handle_start_polish_batch_dispatches_to_batch_job(tmp_path):
    """_handle_start_polish_batch routes to polish_book_batch_job (not realtime)."""
    import asyncio
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock, patch

    # Minimal fake paths — source.epub + glossary.json both "exist".
    fake_paths = MagicMock()
    fake_paths.source.exists.return_value = True
    fake_paths.glossary.exists.return_value = True

    batch_job_called_with: dict = {}

    async def fake_batch_job(runner, **kwargs):
        batch_job_called_with.update(kwargs)
        return {"status": "submitted"}

    payload = {
        "job_id": "job-pb-1",
        "epub_id": "abc123def456",
        "target_language": "svenska",
        "model": "claude-sonnet-4-6",
        "intensity": "standard",
        "custom_instructions": "",
        "output_path": str(tmp_path / "out.epub"),
    }

    runner = MagicMock()
    runner.set_state = AsyncMock()
    # Start handlers now consult the one-job-per-book concurrency guard
    # (_refuse_if_book_busy → get_running_job_for_epub). Default to "idle".
    runner.get_running_job_for_epub = AsyncMock(return_value=None)
    # …and the one-job-per-destination-file guard beside it (D-703).
    runner.get_running_job_for_output_path = AsyncMock(return_value=None)
    jobs: dict = {}

    async def _run():
        from cli.sidecar import _handle_start_polish_batch
        with (
            patch("app.jobs.polish_book_batch_job", fake_batch_job),
            patch("app.storage.book_paths", return_value=fake_paths),
        ):
            await _handle_start_polish_batch(runner, jobs, payload)
            # Let the background task run
            task = jobs.get("job-pb-1")
            if task:
                await task

    asyncio.run(_run())

    assert batch_job_called_with.get("epub_id") == "abc123def456"
    assert batch_job_called_with.get("model") == "claude-sonnet-4-6"
    assert batch_job_called_with.get("intensity") == "standard"


def test_handle_start_polish_batch_skips_if_source_missing(tmp_path, caplog):
    """Missing source.epub → early return, no task created."""
    from unittest.mock import AsyncMock, MagicMock, patch

    fake_paths = MagicMock()
    fake_paths.source.exists.return_value = False

    payload = {
        "job_id": "job-pb-2",
        "epub_id": "abc123def456",
        "target_language": "svenska",
        "model": "claude-sonnet-4-6",
        "intensity": "standard",
        "custom_instructions": "",
        "output_path": str(tmp_path / "out.epub"),
    }

    runner = MagicMock()
    runner.set_state = AsyncMock()
    # Start handlers now consult the one-job-per-book concurrency guard
    # (_refuse_if_book_busy → get_running_job_for_epub). Default to "idle".
    runner.get_running_job_for_epub = AsyncMock(return_value=None)
    # …and the one-job-per-destination-file guard beside it (D-703).
    runner.get_running_job_for_output_path = AsyncMock(return_value=None)
    jobs: dict = {}

    async def _run():
        from cli.sidecar import _handle_start_polish_batch
        with (
            patch("app.storage.book_paths", return_value=fake_paths),
        ):
            with caplog.at_level(logging.ERROR, logger="cli.sidecar"):
                await _handle_start_polish_batch(runner, jobs, payload)

    asyncio.run(_run())

    assert "job-pb-2" not in jobs, "no task should have been created"
    assert any("source.epub missing" in r.message for r in caplog.records)
