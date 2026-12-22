"""H9 — per-block rescue runs with bounded concurrency, not serially.

The four rescue loops awaited one LLM call at a time; the per-provider
semaphores (4-8 parallel) were never saturated by any call site. With
~10-30s per rescue call, parse-failed batches produced documented 8h and
11h finalize stalls. The loops now fan out via asyncio.gather bounded by
_RESCUE_CONCURRENCY (4).

These tests drive each rescue loop through its real code path with a
tracking fake that records the maximum number of in-flight calls:
serial execution shows max=1; the fix shows 2 ≤ max ≤ _RESCUE_CONCURRENCY.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import sys
sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.translator import _RESCUE_CONCURRENCY, translate_chapter


class _ConcurrencyTracker:
    """Async callable that tracks max simultaneous in-flight invocations."""

    def __init__(self, result: str = "Översatt innehåll i blocket."):
        self.result = result
        self.current = 0
        self.max_seen = 0
        self.calls = 0

    async def __call__(self, *args, **kwargs):
        self.calls += 1
        self.current += 1
        self.max_seen = max(self.max_seen, self.current)
        await asyncio.sleep(0.01)  # let other tasks overlap
        self.current -= 1
        return self.result


_N_BLOCKS = 8


def _chapter_bytes(n: int = _N_BLOCKS) -> bytes:
    paras = "".join(
        f"<p>Source paragraph number {i} with enough text in it.</p>"
        for i in range(n)
    )
    return (
        "<?xml version='1.0' encoding='utf-8'?>"
        "<html xmlns='http://www.w3.org/1999/xhtml'><body>"
        f"{paras}</body></html>"
    ).encode()


def _assert_bounded_parallel(tracker: _ConcurrencyTracker) -> None:
    assert tracker.calls == _N_BLOCKS, tracker.calls
    assert tracker.max_seen >= 2, (
        f"rescue ran serially (max in-flight = {tracker.max_seen})")
    assert tracker.max_seen <= _RESCUE_CONCURRENCY, tracker.max_seen


def test_translate_chapter_phase2_rescue_is_parallel():
    tracker = _ConcurrencyTracker()
    with patch("app.translator._translate_batch",
               new=AsyncMock(return_value=None)), \
         patch("app.translator._translate_single_block", new=tracker):
        asyncio.run(translate_chapter(
            xhtml_bytes=_chapter_bytes(),
            target_language="Swedish",
            model="mistral/mistral-small-latest",
            glossary=None,
            prev_summary="",
        ))
    _assert_bounded_parallel(tracker)


def test_polish_chapter_blocks_rescue_is_parallel():
    from app import translator
    tracker = _ConcurrencyTracker()
    with patch("app.translator._polish_batch",
               new=AsyncMock(return_value=[])), \
         patch("app.translator._polish_single_block", new=tracker):
        asyncio.run(translator.polish_chapter_blocks(
            _chapter_bytes(),
            target_language="Swedish",
            intensity="standard",
            model="claude-sonnet-4-6",
            glossary=None,
        ))
    _assert_bounded_parallel(tracker)


def test_apply_polish_results_rescue_is_parallel():
    from app import jobs
    tracker = _ConcurrencyTracker()
    with patch.object(jobs, "_polish_single_block", tracker):
        asyncio.run(jobs._apply_polish_results_to_chapter(
            raw_xhtml_bytes=_chapter_bytes(),
            polished_blocks=[],   # nothing applied → all blocks to rescue
            target_language="Swedish",
            intensity="standard",
            model="claude-sonnet-4-6",
            glossary_dict=None,
            source_xhtml_bytes=None,
        ))
    _assert_bounded_parallel(tracker)


def test_finalize_batch_rescue_is_parallel(tmp_path, make_runner):
    """The loop behind the documented 8-11h stalls: finalize_batch_job's
    per-block rescue, driven through the real finalizer."""
    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths

    epub_id = "rescue-parallel"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()

    landmarks = [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    epub_bytes = build_epub_with_landmarks(
        landmarks, extra_files={"html/ch1.xhtml": _chapter_bytes()})
    (book_root / "source.epub").write_bytes(epub_bytes)

    meta = {
        "epub_id": epub_id,
        "job_id": "job-rp",
        "provider": "anthropic",
        "provider_batch_id": "batch-rp",
        "model": "claude-sonnet-4-6",
        "target_language": "svenska",
        "kind": "translate",
        "submitted_at": 0.0,
        "next_check_at": 0.0,
        "poll_step": 0,
        "total_chapters": 1,
        "custom_id_map": {"cust_0001": "chap1"},
        "status": "ready_to_finalize",
    }
    (book_root / "batch_metadata.json").write_text(
        json.dumps(meta), encoding="utf-8")

    # Chapter is in the results but with no markers → every block missing.
    # Phase C routes that through the chapter-level redo first; stub it to
    # give up (return the original) so the per-block gather — the loop under
    # test — runs for every block, plus one canary probe call.
    fetch = BatchFetchResult(
        text_by_custom_id={"cust_0001": "Text without any markers"},
        usage_records=[])
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    tracker = _ConcurrencyTracker(
        result="<p>Översatt innehåll i blocket.</p>")

    async def _chapter_redo_gives_up(*, xhtml_bytes, **_kw):
        from app.translator import ChapterOmissionReport
        return xhtml_bytes.decode("utf-8"), "", ChapterOmissionReport()

    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch), \
             patch.object(jobs, "_translate_single_block", tracker), \
             patch("app.jobs.translate_chapter", new=_chapter_redo_gives_up), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write"):
            return await jobs.finalize_batch_job(
                runner, job_id="job-rp", epub_id=epub_id)

    result = asyncio.run(_run())
    assert "error" not in result, result
    # canary (serial, 1 call) + the bounded-parallel per-block gather.
    assert tracker.calls == _N_BLOCKS + 1, tracker.calls
    assert tracker.max_seen >= 2, (
        f"rescue ran serially (max in-flight = {tracker.max_seen})")
    assert tracker.max_seen <= _RESCUE_CONCURRENCY, tracker.max_seen
    assert result["rescue"]["succeeded"] == _N_BLOCKS
