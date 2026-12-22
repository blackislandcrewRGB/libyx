"""Chapters entirely absent from batch results must be rescued, not
written through in the source language.

Audit K4: finalize_batch_job wrote the original (source-language) bytes
for any translatable chapter whose every sub-batch was missing from the
results — below the D-084 abort threshold this produced a "complete" book
with silently untranslated chapters. Worse, the source XHTML passes
_chapter_is_complete (has <body> + <p>), so every retry permanently
skipped the chapter. Fixed by routing fully-missing chapters through the
same per-block rescue cascade as partially-missing chapters.

Harness mirrors test_finalize_plaintext_exception.py: real
finalize_batch_job over a 3-chapter fixture EPUB, mocked provider fetch.
Three chapters keep the miss ratio at 1/3 — below the D-084 guard.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import sys
sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


def _setup_book(tmp_path: Path, epub_id: str) -> Path:
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()
    landmarks = [
        ("bodymatter", "html/ch1.xhtml", "Chapter 1"),
        ("bodymatter", "html/ch2.xhtml", "Chapter 2"),
        ("bodymatter", "html/ch3.xhtml", "Chapter 3"),
    ]
    (book_root / "source.epub").write_bytes(build_epub_with_landmarks(landmarks))

    custom_id_map = {
        "cust_0001": "chap1",
        "cust_0002": "chap2",
        "cust_0003": "chap3",
    }
    meta = {
        "epub_id": epub_id,
        "job_id": f"job-{epub_id}",
        "provider": "anthropic",
        "provider_batch_id": "fake-batch",
        "model": "claude-sonnet-4-6",
        "target_language": "svenska",
        "kind": "translate",
        "submitted_at": 0.0,
        "next_check_at": 0.0,
        "poll_step": 0,
        "total_chapters": 3,
        "custom_id_map": custom_id_map,
        "status": "ready_to_finalize",
    }
    (book_root / "batch_metadata.json").write_text(
        json.dumps(meta), encoding="utf-8")
    return book_root


def _chapter_redo_success(text: str):
    """A translate_chapter stub returning a valid translated chapter.

    Phase C routes a fully-missing chapter through the chapter-level redo
    (one translate_chapter call) instead of per-block rescue; tests that
    exercise that path patch app.jobs.translate_chapter with this.
    """
    from app.translator import ChapterOmissionReport

    async def _redo(*, xhtml_bytes, **_kw):
        xhtml = (
            '<?xml version="1.0"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            f"<p>{text}</p></body></html>"
        )
        return xhtml, "", ChapterOmissionReport()
    return _redo


def _run_finalize(book_root: Path, epub_id: str, fetch_result, rescue_mock,
                  chapter_redo_mock=None):
    from app import jobs
    from app.storage import BookPaths

    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    chapter_redo = (
        chapter_redo_mock
        if chapter_redo_mock is not None
        else _chapter_redo_success("Räddad översättning för kapitel tre")
    )

    async def _go(runner):
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch_result), \
             patch("app.jobs._translate_single_block", new=rescue_mock), \
             patch("app.jobs.translate_chapter", new=chapter_redo), \
             patch("app.jobs._translate_single_block_self_correct",
                   new=AsyncMock(return_value=None)), \
             patch("app.jobs._translate_single_block_plaintext",
                   new=AsyncMock(return_value=None)), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write"):
            result = await jobs.finalize_batch_job(
                runner, job_id=f"job-{epub_id}", epub_id=epub_id)
            state = await runner.get_state(f"job-{epub_id}")
            return result, state
    return _go


# Long enough that the omission guard (ratio vs the ~23-char stub source)
# doesn't route the delivered chapters to rescue as "suspiciously short".
_BATCH_RESULTS = {
    "cust_0001": "⟦P0⟧Detta är den översatta texten för ett⟦/P0⟧",
    "cust_0002": "⟦P0⟧Detta är den översatta texten för två⟦/P0⟧",
    # cust_0003 entirely absent — miss ratio 1/3, below the D-084 abort.
}


def test_fully_missing_chapter_is_rescued_not_source_passthrough(
        tmp_path, make_runner):
    from app.batch_providers import BatchFetchResult
    from app.storage import safe_id

    epub_id = "missing-ch-rescue"
    book_root = _setup_book(tmp_path, epub_id)
    fetch = BatchFetchResult(
        text_by_custom_id=dict(_BATCH_RESULTS), usage_records=[])
    rescue = AsyncMock(return_value="Räddad översättning för kapitel tre")

    runner = make_runner()
    result, state = asyncio.run(
        _run_finalize(book_root, epub_id, fetch, rescue)(runner))

    assert "error" not in result, result
    assert result["rescue"]["total"] == 1
    assert result["rescue"]["succeeded"] == 1
    # Phase C: a fully-missing chapter is whole-garbled (ratio 1.0), so the
    # single _translate_single_block await is the canary probe; the content
    # itself comes from the chapter-level redo (translate_chapter stub).
    rescue.assert_awaited_once()

    # H4: the completion write must populate job_state.cost_usd (0.0 here —
    # no usage recorded in this mocked run — but present, not NULL).
    assert state.get("status") == "complete"
    assert state.get("cost_usd") is not None

    ch3 = book_root / "chapters" / f"{safe_id('chap3')}.xhtml"
    assert ch3.exists()
    content = ch3.read_text(encoding="utf-8")
    assert "Räddad översättning för kapitel tre" in content
    assert "stub for html/ch3.xhtml" not in content, (
        "source-language passthrough — the K4 bug")
    assert "EPYX-UNTRANSLATED" not in content

    # Delivered chapters untouched by rescue.
    ch1 = (book_root / "chapters" / f"{safe_id('chap1')}.xhtml").read_text(
        encoding="utf-8")
    assert "Detta är den översatta texten för ett" in ch1


def test_recovery_finalize_backfills_run_metadata_for_details(
        tmp_path, make_runner):
    """A recovered book's production_summary must carry model/mode/started_at so
    the Library 'Details' panel isn't blank.

    recover_batch runs finalize under a *fresh* job_id whose state was never
    stamped with the original run's metadata (the submitter does that on the
    batch job; recovery mints a new one). _build_run_stats reads model/mode/
    started_at off the job state, so without a backfill the rebuilt
    production_summary.json carries empty fields and Details hides the
    Model/Mode/Time rows for every recovered book. finalize backfills them from
    the batch meta it already loaded.
    """
    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths

    epub_id = "recover-details"
    book_root = _setup_book(tmp_path, epub_id)
    # _setup_book hardcodes submitted_at=0.0, which is falsy in _build_run_stats'
    # `started_at = submitted_at or started_at`; use a real timestamp so the
    # backfilled started_at is observable.
    meta_path = book_root / "batch_metadata.json"
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    m["submitted_at"] = 1700000000.0
    meta_path.write_text(json.dumps(m), encoding="utf-8")

    fetch = BatchFetchResult(
        text_by_custom_id=dict(_BATCH_RESULTS), usage_records=[])
    rescue = AsyncMock(return_value="Räddad översättning")
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    captured: dict = {}

    async def _go(runner):
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch), \
             patch("app.jobs._translate_single_block", new=rescue), \
             patch("app.jobs.translate_chapter",
                   new=_chapter_redo_success("Räddad översättning")), \
             patch("app.jobs._translate_single_block_self_correct",
                   new=AsyncMock(return_value=None)), \
             patch("app.jobs._translate_single_block_plaintext",
                   new=AsyncMock(return_value=None)), \
             patch("app.jobs._save_production_summary",
                   side_effect=lambda _paths, stats, **_kw: captured.update(stats)), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write"):
            # salvage=True mirrors recover_batch; the fresh job carries no
            # model/mode on its state.
            return await jobs.finalize_batch_job(
                runner, job_id=f"job-{epub_id}", epub_id=epub_id, salvage=True)

    runner = make_runner()
    result = asyncio.run(_go(runner))

    assert "error" not in result, result
    # Backfilled from the batch meta — Details now renders these rows.
    assert captured.get("model") == "claude-sonnet-4-6"
    assert captured.get("model_label")          # non-null → Model row shows
    assert captured.get("mode") == "batch"
    assert captured.get("started_at") == 1700000000.0


def test_fully_missing_chapter_failed_rescue_is_visible(tmp_path, make_runner):
    """When the whole rescue cascade fails, the chapter must carry
    EPYX-UNTRANSLATED markers — a visible, countable failure — instead of
    silently passing the source text off as translated."""
    from app.batch_providers import BatchFetchResult
    from app.storage import safe_id

    epub_id = "missing-ch-failed"
    book_root = _setup_book(tmp_path, epub_id)
    fetch = BatchFetchResult(
        text_by_custom_id=dict(_BATCH_RESULTS), usage_records=[])
    rescue = AsyncMock(return_value=None)  # cascade fails entirely

    # Phase C: the chapter-level redo gives up too (returns the original
    # unchanged) → finalize falls back to the per-block path, whose failures
    # must be STAMPED — the visibility guarantee under test.
    from app.translator import ChapterOmissionReport

    async def _redo_gives_up(*, xhtml_bytes, **_kw):
        return xhtml_bytes.decode("utf-8"), "", ChapterOmissionReport()

    runner = make_runner()
    result, _state = asyncio.run(
        _run_finalize(book_root, epub_id, fetch, rescue,
                      chapter_redo_mock=_redo_gives_up)(runner))

    assert "error" not in result, result
    assert result["rescue"]["failed"] == 1

    ch3 = book_root / "chapters" / f"{safe_id('chap3')}.xhtml"
    content = ch3.read_text(encoding="utf-8")
    assert "EPYX-UNTRANSLATED" in content, (
        "failed rescue must be visibly marked, not silent source passthrough")
