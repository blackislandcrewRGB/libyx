"""Unit tests for the `final` parameter on translate_book_job.

Tests that:
  - final=True (default)  → status="complete" is written (existing behaviour).
  - final=False           → status="complete" is never written; job ends at
                            phase="translate_done", status="running".

LLM calls are mocked so no real API calls are made.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.translator import ChapterOmissionReport  # noqa: E402


def _make_epub(tmp_path: Path) -> Path:
    p = tmp_path / "test.epub"
    p.write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    )
    return p


def _run_translate(tmp_path, make_runner, *, final: bool):
    """Run translate_book_job with the given `final` flag; return state writes."""
    from app.jobs import translate_book_job
    from app.storage import BookPaths, new_book

    epub_bytes = _make_epub(tmp_path).read_bytes()
    paths = new_book("test.epub", epub_bytes)
    output_path = tmp_path / "out.epub"

    state_writes: list[dict] = []

    async def _run():
        runner = make_runner()
        await runner.start()
        original = runner.set_state

        async def spy(job_id_, **kwargs):
            state_writes.append({"job_id": job_id_, **kwargs})
            return await original(job_id_, **kwargs)

        runner.set_state = spy

        with (
            patch(
                "app.jobs.translate_chapter",
                new=AsyncMock(return_value=("<!-- translated -->", "{}", ChapterOmissionReport())),
            ),
            patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch(
                "app.jobs._emit_single_pass_calibration",
                new=AsyncMock(return_value=None),
            ),
        ):
            await translate_book_job(
                runner,
                job_id="final-test",
                epub_id=paths.epub_id,
                target_language="svenska",
                model="claude-haiku-4-5-20251001",
                final=final,
                output_path=output_path,
            )

    asyncio.run(_run())
    return state_writes


def test_final_true_writes_complete(tmp_path, make_runner):
    """final=True (default) must write status='complete' — existing behaviour."""
    writes = _run_translate(tmp_path, make_runner, final=True)
    terminal = [w for w in writes if w.get("status") in ("complete", "failed")]
    assert len(terminal) >= 1, "Expected at least one terminal status write"
    assert terminal[-1]["status"] == "complete"


def test_final_false_no_complete_write(tmp_path, make_runner):
    """final=False must not write status='complete'; job ends at translate_done."""
    writes = _run_translate(tmp_path, make_runner, final=False)
    complete_writes = [w for w in writes if w.get("status") == "complete"]
    assert complete_writes == [], (
        f"final=False must not write status='complete', got: {complete_writes}"
    )


def test_final_false_ends_at_translate_done(tmp_path, make_runner):
    """final=False: last status write has phase='translate_done', status='running'."""
    writes = _run_translate(tmp_path, make_runner, final=False)
    status_writes = [w for w in writes if "status" in w]
    assert status_writes, "Expected at least one status write"
    last = status_writes[-1]
    assert last["status"] == "running", f"Expected status='running', got: {last}"
    assert last.get("phase") == "translate_done", (
        f"Expected phase='translate_done', got: {last}"
    )


def test_final_false_records_output_path(tmp_path, make_runner):
    """final=False: translate_done write must include output_path."""
    writes = _run_translate(tmp_path, make_runner, final=False)
    td_writes = [w for w in writes if w.get("phase") == "translate_done"]
    assert td_writes, "Expected translate_done write"
    assert "output_path" in td_writes[-1], (
        "translate_done write must include output_path"
    )
