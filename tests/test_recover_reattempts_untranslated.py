"""Recover (salvage) re-attempts EPYX-UNTRANSLATED chapters — the freeze-trap fix.

Before: once a block was stamped EPYX-UNTRANSLATED, its chapter passed
_chapter_is_complete forever, so finalize skipped it on every recover and the
only way to retry was a manual un-stamp script. Now finalize_batch_job(salvage=
True) drops the stale stamped chapter and rebuilds it (reinsert + per-block
rescue), so a user can keep clicking Recover until the book is clean.
Auto-resume (salvage=False) still skips stamped chapters (Fix C — no re-spend).

See docs/GEMINI_CONTENT_FILTER_INVESTIGATION.md (session 139).
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.storage import (
    _chapter_has_untranslated, _chapter_is_complete, count_untranslated_blocks,
    safe_id,
)


_CLEAN_CHAPTER = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml" '
    'xmlns:epub="http://www.idpf.org/2007/ops">\n'
    "<head><title>Done</title></head>\n"
    "<body><p>Översatt paragraf.</p></body>\n</html>\n"
)
_STAMPED_CHAPTER = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml" '
    'xmlns:epub="http://www.idpf.org/2007/ops">\n'
    "<head><title>Gap</title></head>\n"
    '<body><p data-epyx-untranslated="true" data-epyx-block-id="0">Source '
    "left untranslated.<!-- EPYX-UNTRANSLATED-0 --></p></body>\n</html>\n"
)


def test_chapter_has_untranslated_helper(tmp_path: Path) -> None:
    clean = tmp_path / "clean.xhtml"; clean.write_text(_CLEAN_CHAPTER, "utf-8")
    stamped = tmp_path / "stamped.xhtml"; stamped.write_text(_STAMPED_CHAPTER, "utf-8")
    assert _chapter_has_untranslated(stamped) is True
    assert _chapter_has_untranslated(clean) is False
    assert _chapter_has_untranslated(tmp_path / "missing.xhtml") is False
    # Both pass the structural completeness check — only the marker differs.
    assert _chapter_is_complete(stamped) and _chapter_is_complete(clean)


_ASTERISK_STAMPED = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml">\n<head><title>x</title></head>\n'
    '<body><p data-epyx-untranslated="true" data-epyx-block-id="0">*'
    "<!-- EPYX-UNTRANSLATED-0 --></p></body>\n</html>\n"
)


def test_count_untranslated_excludes_punctuation(tmp_path: Path) -> None:
    (tmp_path / "prose.xhtml").write_text(_STAMPED_CHAPTER, "utf-8")   # real gap
    (tmp_path / "star.xhtml").write_text(_ASTERISK_STAMPED, "utf-8")   # just '*'
    (tmp_path / "clean.xhtml").write_text(_CLEAN_CHAPTER, "utf-8")     # no gap
    # Only the letter-bearing prose block counts; the '*' scene-break does not.
    assert count_untranslated_blocks(tmp_path) == 1


def _setup(work_root: Path, epub_id: str):
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    # build_epub_with_landmarks emits document item ids 'chap1' / 'chap2'.
    landmarks = [
        ("bodymatter", "html/ch1.xhtml", "Kapitel 1"),
        ("bodymatter", "html/ch2.xhtml", "Kapitel 2"),
    ]
    (book_root / "source.epub").write_bytes(build_epub_with_landmarks(landmarks))
    chapters_dir = book_root / "chapters"; chapters_dir.mkdir()
    chapter_ids = ["chap1", "chap2"]
    # Files must live at the safe_id names finalize reads. chap1 carries an
    # EPYX-UNTRANSLATED gap; chap2 is clean.
    (chapters_dir / f"{safe_id('chap1')}.xhtml").write_text(_STAMPED_CHAPTER, "utf-8")
    (chapters_dir / f"{safe_id('chap2')}.xhtml").write_text(_CLEAN_CHAPTER, "utf-8")
    custom_id_map = {f"chapter_{i:04d}": cid for i, cid in enumerate(chapter_ids)}
    meta = {
        "epub_id": epub_id, "job_id": "test-job-id", "provider": "mistral",
        "provider_batch_id": "fake-batch-id", "model": "mistral/mistral-large-latest",
        "target_language": "svenska", "submitted_at": 0.0, "next_check_at": 0.0,
        "poll_step": 0, "total_chapters": len(chapter_ids),
        "custom_id_map": custom_id_map, "status": "ready_to_finalize",
    }
    (book_root / "batch_metadata.json").write_text(json.dumps(meta), "utf-8")
    return book_root, custom_id_map


def _fetch_result(custom_id_map):
    from app.batch_providers import BatchFetchResult
    text = {cid: f"⟦P0⟧Översättning {chap}.⟦/P0⟧" for cid, chap in custom_id_map.items()}
    return BatchFetchResult(text_by_custom_id=text, usage_records=[])


def _run_finalize(tmp_path, make_runner, *, salvage, rescue_side_effect):
    """rescue_side_effect drives the mocked _translate_single_block (the
    surgical per-block re-rescue call)."""
    from app import jobs
    from app.storage import BookPaths
    from unittest.mock import AsyncMock
    epub_id = "freeze-trap-test"
    work_root = tmp_path / "work"
    _, custom_id_map = _setup(work_root, epub_id)
    fake_paths = BookPaths(epub_id=epub_id, root=work_root / epub_id)
    chap1_file = fake_paths.chapters / f"{safe_id('chap1')}.xhtml"
    runner = make_runner()
    rescue_mock = AsyncMock(side_effect=rescue_side_effect)

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results",
                   return_value=_fetch_result(custom_id_map)), \
             patch("app.jobs._translate_single_block", new=rescue_mock), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write") as epub_write:
            res = await jobs.finalize_batch_job(
                runner, job_id="test-job-id", epub_id=epub_id, salvage=salvage,
            )
            return res, epub_write.call_count

    (result, epub_writes), chap1_file = asyncio.run(_run()), chap1_file
    return result, chap1_file, rescue_mock, epub_writes


def test_auto_resume_skips_stamped_chapter(tmp_path, make_runner) -> None:
    # salvage=False (auto-resume): stamped chapter stays "complete", surgical
    # re-rescue never fires, stamp preserved.
    result, chap1_file, rescue_mock, _ = _run_finalize(
        tmp_path, make_runner, salvage=False,
        rescue_side_effect=lambda *a, **k: "<p>nope</p>",
    )
    assert "error" not in result, result
    assert _chapter_has_untranslated(chap1_file), "auto-resume must keep the stamp"
    assert rescue_mock.call_count == 0, "auto-resume must not re-rescue"


def test_recover_surgically_clears_only_stamped_block(tmp_path, make_runner) -> None:
    # salvage=True: the stamped block is re-translated IN PLACE → stamp gone.
    result, chap1_file, rescue_mock, _ = _run_finalize(
        tmp_path, make_runner, salvage=True,
        rescue_side_effect=lambda *a, **k: "<em>Prevedeno.</em>",
    )
    assert "error" not in result, result
    assert rescue_mock.call_count == 1, "exactly the one stamped block re-rescued"
    assert chap1_file.exists()
    assert not _chapter_has_untranslated(chap1_file), "stamp must be cleared"
    assert "Prevedeno" in chap1_file.read_text("utf-8"), "translation applied in place"


def test_recover_aborts_recoverable_on_provider_outage(tmp_path, make_runner) -> None:
    # A sustained 503 during recover must ABORT RECOVERABLE — never add stamps,
    # never write a finished EPUB (the session-139 503-storm regression).
    import litellm
    err = litellm.ServiceUnavailableError(
        message="503", llm_provider="gemini", model="gemini-2.5-pro")
    result, chap1_file, _, epub_writes = _run_finalize(
        tmp_path, make_runner, salvage=True, rescue_side_effect=err,
    )
    assert result.get("status") == "failed" and result.get("reason") == "rate_limited", result
    assert _chapter_has_untranslated(chap1_file), "outage must NOT clear/lose the stamp"
    assert epub_writes == 0, "no finished EPUB may be written on a recoverable abort"
