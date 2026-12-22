"""Integration test — finalize_batch_job must not crash when
_translate_single_block_plaintext raises a non-provider exception.

Motivation: 2026-05-08 crash where plaintext fallback raised and left
finalize_batch_job stuck in phase="recovery" with no EPUB output. The
try/except at jobs.py wraps the call so any code bug (TypeError,
AttributeError, etc.) is logged at ERROR level and the block falls
through to the EPYX-UNTRANSLATED path, preserving all other progress.

Session 6: migrated from _FakeRedis+ctx to make_runner (JobRunner).

Run with: pytest tests/test_finalize_plaintext_exception.py -v
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


async def _chapter_redo_gives_up(*, xhtml_bytes, **_kw):
    """translate_chapter stub that gives up: returns the original unchanged.

    Phase C detects this (output == input) and falls back to the per-block
    rescue path, which is what this test exercises.
    """
    from app.translator import ChapterOmissionReport
    return xhtml_bytes.decode("utf-8"), "", ChapterOmissionReport()


# ── test ────────────────────────────────────────────────────────────────


def test_finalize_plaintext_exception_logs_and_continues(
    tmp_path: Path,
    make_runner,
    caplog,
) -> None:
    """When _translate_single_block_plaintext raises TypeError, the block
    gets an EPYX-UNTRANSLATED marker, the chapter file is written, and the
    job completes normally. An ERROR log with traceback is emitted.

    Path to plaintext fallback exercised here:
      translate_chapter (Phase C chapter-level redo) → gives up (returns the
        original unchanged) — finalize falls back to the per-block path
      _translate_single_block   → returns text (ok)
      _try_apply_translation    → (False, "strict") — forces self-correct path
      _translate_single_block_self_correct → None — skips to plaintext
      _translate_single_block_plaintext    → raises TypeError  ← the trigger
    """
    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths

    epub_id = "plaintext-exc-test"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()

    # 1-chapter EPUB with one <p> block (item ID = "chap1").
    landmarks = [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    epub_bytes = build_epub_with_landmarks(landmarks)
    (book_root / "source.epub").write_bytes(epub_bytes)

    # Chapter IS in the batch but with no markers → all blocks become missing.
    custom_id_map = {"cust_0001": "chap1"}
    meta = {
        "epub_id": epub_id,
        "job_id": "test-job-plaintext-exc",
        "provider": "anthropic",
        "provider_batch_id": "fake-plaintext-exc",
        "model": "claude-sonnet-4-6",
        "target_language": "svenska",
        "submitted_at": 0.0,
        "next_check_at": 0.0,
        "poll_step": 0,
        "total_chapters": 1,
        "custom_id_map": custom_id_map,
        "status": "ready_to_finalize",
    }
    (book_root / "batch_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    fetch_result = BatchFetchResult(
        text_by_custom_id={"cust_0001": "Text without any markers"},
        usage_records=[],
    )

    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        with caplog.at_level(logging.ERROR, logger="app.jobs"), \
             patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch_result), \
             patch("app.jobs._translate_single_block",
                   new=AsyncMock(return_value="<p>Translated text</p>")), \
             patch("app.jobs.translate_chapter", new=_chapter_redo_gives_up), \
             patch("app.jobs._try_apply_translation", return_value=(False, "strict")), \
             patch("app.jobs._translate_single_block_self_correct",
                   new=AsyncMock(return_value=None)), \
             patch("app.jobs._translate_single_block_plaintext",
                   new=AsyncMock(side_effect=TypeError("simulated plaintext crash"))), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write"):
            return await jobs.finalize_batch_job(
                runner, job_id="test-job-plaintext-exc", epub_id=epub_id,
            )

    result = asyncio.run(_run())

    # Job must complete without crashing.
    assert isinstance(result, dict), result
    assert "error" not in result, result

    # Chapter file must be written (job did not abort mid-chapter).
    # safe_id adds a 6-hex MD5 suffix: "chap1" → "chap1_<hex>.xhtml".
    from app.storage import safe_id
    chapter_path = book_root / "chapters" / f"{safe_id('chap1')}.xhtml"
    assert chapter_path.exists(), (
        f"chapter file not written at {chapter_path}; "
        f"chapters dir: {list((book_root / 'chapters').iterdir())}"
    )

    # Block must have EPYX-UNTRANSLATED marker (original preserved with signal).
    content = chapter_path.read_text(encoding="utf-8")
    assert "EPYX-UNTRANSLATED" in content, (
        f"EPYX-UNTRANSLATED marker missing from chapter output:\n{content[:400]}"
    )

    # ERROR log must be emitted with traceback captured by logger.exception().
    error_msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("Plaintext fallback raised" in m for m in error_msgs), (
        f"Expected ERROR log 'Plaintext fallback raised', got:\n{error_msgs}"
    )
