"""Integration test for Fix C step 1 — finalize_batch_job must not redo
work for chapters whose output file is already structurally complete.

Origin: Fix C investigation §3.3 documents a real arq retry of
finalize_batch_job after 836 seconds. Without the skip, every retry
re-extracts markers, re-applies translations, and re-runs every rescue
LLM call. This test simulates a "second attempt" by pre-populating the
chapter files and verifies that no rescue LLM calls fire.

Session 6: migrated from _FakeRedis+ctx to make_runner (JobRunner).

Run with: python3 -m pytest tests/test_finalize_skip_completed.py -v
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

# build_epub helper sits in a fixtures package without an __init__; add it
# to sys.path so we can import it the same way other fixture-based tests do.
sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


# ── helpers ─────────────────────────────────────────────────────────────


_COMPLETED_CHAPTER = """\
<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>Done</title></head>
<body><p>Översatt paragraf från en tidigare körning.</p></body>
</html>
"""


def _setup_workdir_with_completed_chapters(
    work_root: Path, epub_id: str,
) -> tuple[Path, list[str], dict[str, str]]:
    """Build a minimal book directory mirroring what JobRunner would see when
    finalize_batch_job retries after a successful first attempt.

    Returns (book_root, chapter_ids, custom_id_map).
    """
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)

    # 2-chapter source EPUB with one <p> per chapter — enough to satisfy
    # _chapter_is_complete and walk through finalize's spine loop twice.
    landmarks = [
        ("bodymatter", "html/ch1.xhtml", "Kapitel 1"),
        ("bodymatter", "html/ch2.xhtml", "Kapitel 2"),
    ]
    epub_bytes = build_epub_with_landmarks(landmarks)
    (book_root / "source.epub").write_bytes(epub_bytes)

    # Pre-populate chapters/ with already-finalized output. _chapter_is_complete
    # accepts these — that's the contract this test exercises.
    chapters_dir = book_root / "chapters"
    chapters_dir.mkdir()
    chapter_ids = ["chap1", "chap2"]
    for chapter_id in chapter_ids:
        (chapters_dir / f"{chapter_id}.xhtml").write_text(
            _COMPLETED_CHAPTER, encoding="utf-8",
        )

    # batch_metadata.json — finalize reads this when runner has no row.
    custom_id_map = {f"chapter_{i:04d}": cid for i, cid in enumerate(chapter_ids)}
    meta = {
        "epub_id": epub_id,
        "job_id": "test-job-id",
        "provider": "mistral",
        "provider_batch_id": "fake-batch-id",
        "model": "mistral/mistral-large-latest",
        "target_language": "svenska",
        "submitted_at": 0.0,
        "next_check_at": 0.0,
        "poll_step": 0,
        "total_chapters": len(chapter_ids),
        "custom_id_map": custom_id_map,
        "status": "ready_to_finalize",
    }
    (book_root / "batch_metadata.json").write_text(
        json.dumps(meta), encoding="utf-8",
    )

    return book_root, chapter_ids, custom_id_map


def _make_fetch_batch_results(custom_id_map: dict[str, str]):
    """Return a stub `fetch_batch_results` that yields one well-formed
    marker per chapter — the same shape the real Mistral SDK returns
    after a successful batch."""
    from app.batch_providers import BatchFetchResult

    text_by_custom_id = {
        cid: f"⟦P0⟧Översättning från batchen för {chapter_id}.⟦/P0⟧"
        for cid, chapter_id in custom_id_map.items()
    }
    return BatchFetchResult(
        text_by_custom_id=text_by_custom_id,
        usage_records=[],
    )


# ── the actual test ─────────────────────────────────────────────────────


def test_finalize_skips_chapters_already_complete_on_disk(
    tmp_path: Path,
    make_runner,
) -> None:
    """Simulates the second attempt of a finalize_batch_job that completed
    chapter writes on the first attempt before crashing somewhere later
    (e.g. mid-rebuild). On retry, every chapter file already passes
    _chapter_is_complete, so the per-chapter skip path fires and no
    rescue LLM call should be made.

    This is the "verify second run does no LLM work" check required by
    the Fix C plan."""
    from app import jobs

    epub_id = "fix-c-test-epub"
    work_root = tmp_path / "work"
    book_root, chapter_ids, custom_id_map = (
        _setup_workdir_with_completed_chapters(work_root, epub_id)
    )

    # Redirect book_paths to the test's tmp work root.
    fake_paths_obj_root = work_root / epub_id
    from app.storage import BookPaths
    fake_paths = BookPaths(epub_id=epub_id, root=fake_paths_obj_root)

    # Provider mock + LLM-call counter.
    fetch_result = _make_fetch_batch_results(custom_id_map)
    translate_single_block_calls: list[tuple] = []

    async def _fake_translate_single_block(*args, **kwargs):
        translate_single_block_calls.append((args, kwargs))
        return "<p>should never be returned</p>"

    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch_result), \
             patch(
                 "app.jobs._translate_single_block",
                 side_effect=_fake_translate_single_block,
             ), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch(
                 "app.jobs._post_normalize_finalise", return_value=None,
             ), \
             patch("app.jobs.epub_safe_write"):
            return await jobs.finalize_batch_job(
                runner, job_id="test-job-id", epub_id=epub_id,
            )

    result = asyncio.run(_run())

    # The test's only hard assertion: no rescue LLM calls fired.
    # The _chapter_is_complete-based skip means the entire reinsert +
    # rescue body for both chapters was skipped.
    assert translate_single_block_calls == [], (
        f"Expected zero rescue LLM calls on second attempt, "
        f"got {len(translate_single_block_calls)}: {translate_single_block_calls}"
    )

    # Sanity: finalize ran to completion (didn't crash with an early error
    # path that would also yield zero LLM calls trivially).
    assert isinstance(result, dict), result
    assert "error" not in result, result

    # The chapter files we pre-wrote are still on disk and unchanged
    # (the skip took the `continue` branch before any write).
    for chapter_id in chapter_ids:
        path = fake_paths_obj_root / "chapters" / f"{chapter_id}.xhtml"
        assert path.read_text(encoding="utf-8") == _COMPLETED_CHAPTER, (
            f"chapter {chapter_id} was rewritten despite being complete"
        )
