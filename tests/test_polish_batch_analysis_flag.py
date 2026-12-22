"""Regression (D-139): polish-batch submit must persist include_analysis,
include_colophon, and critic_guidance_only into the DB-backed batch state.

The bug: polish_book_batch_job built two metadata dicts — the disk-only one
carried include_analysis, but the `batch_meta` dict used for set_batch_state
(and the second, overwriting save_batch_metadata) omitted it. Since
finalize_polish_batch_job reads runner.get_batch_state() FIRST, it never saw
include_analysis → silently skipped the analysis afterword + post-polish
re-review, and the before→after quality report never appeared.
"""
from __future__ import annotations

import asyncio
import json
import re
import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.job_runner import JobRunner
from app.storage import BookPaths, load_batch_metadata


def _safe_id(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", name) or "chapter"
    suffix = hashlib.md5(name.encode("utf-8")).hexdigest()[:6]
    return f"{sanitized}_{suffix}"


def _fake_book(chapter_id: str = "chapter01"):
    item = MagicMock()
    item.get_id.return_value = chapter_id
    item.get_name.return_value = f"{chapter_id}.xhtml"
    item.get_content.return_value = b"<html><body><p>source</p></body></html>"
    book = MagicMock()
    book.get_items_of_type.return_value = [item]
    book.spine = []
    book.language = "en"
    return book


def test_polish_batch_submit_persists_analysis_flag(tmp_path):
    epub_id = "test-analysis-flag"
    chapter_id = "chapter01"
    root = tmp_path / epub_id
    root.mkdir()
    (root / "source.epub").write_bytes(b"fake")
    (root / "glossary.json").write_text('{"names":[],"terms":[],"idiomatic_phrases":[]}')
    (root / "meta.json").write_text(json.dumps({
        "filename": "t.epub", "epub_id": epub_id, "uploaded_at": "2026-01-01T00:00:00",
    }))

    fake_paths = BookPaths(epub_id=epub_id, root=root)
    fake_paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    fake_paths.chapters.mkdir(parents=True, exist_ok=True)
    (fake_paths.chapters / f"{_safe_id(chapter_id)}.xhtml").write_bytes(
        b"<html><body><p>translated</p></body></html>"
    )

    # Non-empty chapter_specs so submit reaches the provider call + batch_meta
    # write (the empty path early-returns before it).
    spec = {"chapter_id": chapter_id, "system_prompt": "sys",
            "block_batches": [[{"id": 0, "html": "<p>x</p>"}]]}

    async def _inner():
        from app.jobs import polish_book_batch_job

        runner = JobRunner(":memory:")
        await runner.start()

        with (
            patch("app.jobs.book_paths", return_value=fake_paths),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.safe_read_epub", return_value=_fake_book(chapter_id)),
            patch("app.jobs.read_nav_landmarks", return_value={}),
            patch("app.jobs._run_critic_for_all_chapters", return_value={}),
            patch("app.jobs._build_polish_chapter_specs",
                  return_value=([spec], [], {chapter_id: [0]})),
            patch("app.jobs.current_aggregator", return_value=None),
            patch("app.jobs._submit_anthropic_polish_batch",
                  return_value=("prov-batch-1", {"ch0000_b00": chapter_id})),
        ):
            await polish_book_batch_job(
                runner,
                job_id="job-analysis",
                epub_id=epub_id,
                target_language="Swedish",
                intensity="standard",
                model="claude-haiku-4-5-20251001",
                include_colophon=True,
                critic_guidance_only=True,
                include_analysis=True,
            )

        return await runner.get_batch_state(epub_id)

    db_state = asyncio.run(_inner())

    # The DB-backed batch state is what finalize reads first — the flags MUST
    # be here, not only on disk.
    assert db_state.get("include_analysis") is True, (
        "include_analysis missing from DB batch state — finalize would skip "
        "the afterword + post-polish review"
    )
    assert db_state.get("include_colophon") is True
    assert db_state.get("critic_guidance_only") is True

    # Disk meta (overwritten by the second save_batch_metadata) must agree.
    disk_meta = load_batch_metadata(fake_paths)
    assert disk_meta is not None
    assert disk_meta.get("include_analysis") is True
    assert disk_meta.get("include_colophon") is True
