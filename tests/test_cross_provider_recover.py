"""Cross-provider Recover: the per-block rescue may run on a different PROVIDER
than the original batch (e.g. recover a quota-exhausted Gemini batch on
Anthropic). The rescue provider is derived from the chosen rescue model; its API
key must be configured or finalize aborts recoverably with a clear message
(never silently stamps source language).

See docs/RECOVER_GEMINI_ROBUSTNESS_INVESTIGATION.md §6.

Run with: pytest tests/test_cross_provider_recover.py -v
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


def _gemini_batch_meta(epub_id: str) -> dict:
    return {
        "epub_id": epub_id,
        "job_id": f"job-{epub_id}",
        "provider": "google",
        "provider_batch_id": "fake-batch",
        "model": "gemini/gemini-3.1-pro-preview",
        "target_language": "Slovenian",
        "submitted_at": 0.0,
        "next_check_at": 0.0,
        "poll_step": 0,
        "total_chapters": 1,
        "custom_id_map": {"cust_0001": "chap1"},
        "status": "ready_to_finalize",
    }


def _setup(tmp_path: Path, epub_id: str):
    from app.storage import BookPaths

    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    )
    (book_root / "batch_metadata.json").write_text(
        json.dumps(_gemini_batch_meta(epub_id)), encoding="utf-8"
    )
    return BookPaths(epub_id=epub_id, root=book_root)


def test_cross_provider_recover_requires_rescue_key(tmp_path, make_runner):
    """Gemini batch recovered with an Anthropic model, but no Anthropic key →
    abort recoverably with an actionable message, before any fetch/rescue."""
    from app import jobs
    from app.batch_providers import BatchFetchResult

    epub_id = "xprov-missing-key"
    fake_paths = _setup(tmp_path, epub_id)
    runner = make_runner()
    # fetch_batch_results is sync (run via asyncio.to_thread) → plain Mock.
    fetch_result = BatchFetchResult(
        text_by_custom_id={"cust_0001": "Text without markers"}, usage_records=[])
    epub_writer = AsyncMock()

    # Original provider (google) key present; rescue provider (anthropic) absent.
    def _key(provider: str):
        return "g-key" if provider == "google" else None

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", side_effect=_key), \
             patch("app.jobs.fetch_batch_results", return_value=fetch_result) as fetch, \
             patch("app.jobs.epub_safe_write", new=epub_writer):
            result = await jobs.finalize_batch_job(
                runner, job_id=f"job-{epub_id}", epub_id=epub_id,
                salvage=True, model_override="claude-opus-4-8",
            )
            # Preflight runs BEFORE the result fetch / any rescue call.
            fetch.assert_not_called()
            return result, await runner.get_batch_state(epub_id)

    result, batch_state = asyncio.run(_run())

    assert result.get("error") == "no_rescue_api_key", result
    epub_writer.assert_not_called()
    # Batch stays recoverable so the user can add the key and retry.
    assert batch_state.get("status") == "failed", batch_state
    assert "anthropic" in (batch_state.get("last_check_error") or "").lower()


def test_cross_provider_recover_proceeds_with_both_keys(tmp_path, make_runner):
    """With both keys configured, the preflight passes and the rescue runs on the
    chosen cross-provider model (not the original Gemini model)."""
    from app import jobs
    from app.batch_providers import BatchFetchResult

    epub_id = "xprov-both-keys"
    fake_paths = _setup(tmp_path, epub_id)
    runner = make_runner()
    # fetch_batch_results is sync (asyncio.to_thread) → plain Mock.
    fetch_result = BatchFetchResult(
        text_by_custom_id={"cust_0001": "Text without markers"}, usage_records=[])
    single_block = AsyncMock(return_value="<p>prevedeno besedilo tukaj</p>")

    # Phase C: the fully-garbled chapter first tries a chapter-level redo.
    # Capture its model (must be the override), then give up (return the
    # original) so the per-block path runs too — both legs must use the
    # cross-provider rescue model.
    redo_models: list[str] = []

    async def _chapter_redo_gives_up(*, xhtml_bytes, model, **_kw):
        from app.translator import ChapterOmissionReport
        redo_models.append(model)
        return xhtml_bytes.decode("utf-8"), "", ChapterOmissionReport()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="present"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch_result) as fetch, \
             patch("app.jobs._translate_single_block", new=single_block), \
             patch("app.jobs.translate_chapter", new=_chapter_redo_gives_up), \
             patch("app.jobs._translate_single_block_self_correct",
                   new=AsyncMock(return_value=None)), \
             patch("app.jobs._translate_single_block_plaintext",
                   new=AsyncMock(return_value=None)), \
             patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write"):
            result = await jobs.finalize_batch_job(
                runner, job_id=f"job-{epub_id}", epub_id=epub_id,
                salvage=True, model_override="claude-opus-4-8",
            )
            fetch.assert_called()  # we got past the preflight
            return result

    result = asyncio.run(_run())

    # Did NOT abort on the key gate.
    assert result.get("error") != "no_rescue_api_key", result
    # The gap rescue ran on the cross-provider model, not the original Gemini one.
    assert single_block.await_count >= 1
    used_models = {
        (c.args[2] if len(c.args) > 2 else c.kwargs.get("model"))
        for c in single_block.await_args_list
    }
    assert used_models == {"claude-opus-4-8"}, used_models
    # The Phase C chapter-level redo also ran on the override model.
    assert redo_models == ["claude-opus-4-8"], redo_models
