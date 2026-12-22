"""Tests for polish_preview_job — one-chapter before/after polish sample.

Mocks the polish LLM call; exercises real filesystem I/O (chapter selection,
before/after file writes, summary). The job runs on an already-translated book
(source.epub + chapters/*.xhtml + glossary.json).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402
from app.epub_backend import documents


def _ch_xhtml(title: str, n_words: int, prefix: str = "word") -> bytes:
    body = " ".join(f"{prefix}{i}" for i in range(n_words))
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        f"<head><title>{title}</title></head>"
        f"<body><p>{body}</p></body>"
        "</html>"
    ).encode()


def _setup_translated_book(epub_id: str = "pp-test"):
    """Register a book with source.epub + translated chapters/ + glossary.json."""
    from app.storage import WORK_DIR, book_paths, safe_id, write_text_atomic
    from app.epub import safe_read_epub

    book_root = WORK_DIR / epub_id
    book_root.mkdir(parents=True, exist_ok=True)

    source_bytes = build_epub_with_landmarks(
        [
            ("bodymatter", "html/ch1.xhtml", "Chapter 1"),
            ("bodymatter", "html/ch2.xhtml", "Chapter 2"),
        ],
        extra_files={
            "html/ch1.xhtml": _ch_xhtml("Chapter 1", 2000),
            "html/ch2.xhtml": _ch_xhtml("Chapter 2", 1600),
        },
    )
    paths = book_paths(epub_id)
    paths.source.write_bytes(source_bytes)

    # Write a "translated" chapter file per spine chapter (translated prose so
    # the before-column differs visibly from the mocked polished after-column).
    paths.chapters.mkdir(parents=True, exist_ok=True)
    book = safe_read_epub(paths.source)
    for item in documents(book):
        cid = item.get_id()
        write_text_atomic(
            paths.chapters / f"{safe_id(cid)}.xhtml",
            _ch_xhtml(f"Translated {cid}", 1800, prefix="oversatt").decode(),
        )

    paths.glossary.write_text(
        json.dumps({
            "names": ["Anna"], "terms": [], "schema_version": "2.0",
            "extracted_by": {"names": "claude-haiku-4-5-20251001"},
        }),
        encoding="utf-8",
    )
    return paths


def _run_polish_preview(**overrides):
    from app.jobs import polish_preview_job

    paths = _setup_translated_book()
    polished_html = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>x</title></head>'
        "<body><p>POLISHED TEXT</p></body></html>"
    )

    async def _run(make_runner):
        runner = make_runner()
        await runner.start()
        with (
            patch(
                "app.jobs.polish_chapter_blocks",
                new=AsyncMock(return_value=(polished_html, [])),
            ),
            patch("app.jobs._ensure_litellm"),
        ):
            result = await polish_preview_job(
                runner,
                job_id="pp-job",
                epub_id=paths.epub_id,
                target_language="Swedish",
                model="claude-haiku-4-5-20251001",
                **overrides,
            )
        return result, paths, runner

    return _run


def test_polish_preview_writes_before_and_after(make_runner):
    result, paths, runner = asyncio.run(_run_polish_preview()(make_runner))

    # Both columns exist on disk.
    assert paths.polish_preview_translated.exists()
    sid = result["chapter_sid"]
    polished_path = paths.polish_preview_root / f"{sid}.xhtml"
    assert polished_path.exists()

    before = paths.polish_preview_translated.read_text(encoding="utf-8")
    after = polished_path.read_text(encoding="utf-8")
    assert "oversatt" in before  # pre-polish translated text
    assert "POLISHED TEXT" in after  # post-polish text
    assert before != after


def test_polish_preview_selects_first_real_chapter(make_runner):
    result, _paths, _runner = asyncio.run(_run_polish_preview()(make_runner))
    # ch1 is 2000 words (>1500 threshold) and first in spine → picked.
    assert result["selection_reason"] == "first_chapter_meeting_threshold"
    assert result["word_count"] >= 1500


def test_polish_preview_summary_has_cost_split(make_runner):
    result, paths, _runner = asyncio.run(_run_polish_preview()(make_runner))
    assert paths.polish_preview_summary.exists()
    summary = json.loads(paths.polish_preview_summary.read_text(encoding="utf-8"))
    # Polish has no one-time leg; per-chapter == full cost for extrapolation.
    assert summary["one_time_cost_usd"] == 0.0
    assert summary["translation_cost_usd"] == summary["cost_usd"]
    assert summary["total_book_words"] > 0
    assert summary["preview_chapter_sid"] == result["chapter_sid"]


def test_polish_preview_status_complete_and_kind(make_runner):
    _result, paths, runner = asyncio.run(_run_polish_preview()(make_runner))
    state = asyncio.run(runner.get_state("pp-job"))
    assert state["status"] == "complete"
    assert state["job_kind"] == "polish_preview"


def test_polish_preview_no_translation_fails(make_runner):
    """A book with no chapters/ can't be polish-previewed."""
    from app.jobs import polish_preview_job
    from app.storage import WORK_DIR, book_paths

    epub_id = "pp-notrans"
    book_root = WORK_DIR / epub_id
    book_root.mkdir(parents=True, exist_ok=True)
    paths = book_paths(epub_id)
    paths.source.write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    )

    async def _run():
        runner = make_runner()
        await runner.start()
        with pytest.raises(RuntimeError):
            await polish_preview_job(
                runner, job_id="pp-notrans-job", epub_id=epub_id,
                target_language="Swedish", model="claude-haiku-4-5-20251001",
            )
        return await runner.get_state("pp-notrans-job")

    state = asyncio.run(_run())
    assert state["status"] == "failed"
