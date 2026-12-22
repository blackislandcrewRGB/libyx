"""finalize_batch_job must ABORT (and stay recoverable) when a per-block
rescue hits a provider rate-limit / daily quota — never silently stamp
EPYX-UNTRANSLATED, which would leave source-language text in the finished book.

Regression for the 2026-06-29 Tata/Gemini incident: a Recover on gemini-3.1-pro
exhausted the 250-requests/day quota mid-rescue; every remaining block then
failed all fallbacks and fell back to source language → a "finished" EPUB with
English paragraphs. A rate-limit is transient/time-bounded, not an
untranslatable block: stop, keep the batch recoverable, tell the user.

Run with: pytest tests/test_finalize_rate_limit_abort.py -v
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


def _make_daily_quota_rate_limit_error():
    """A real litellm.RateLimitError whose message marks it as a per-day quota
    exhaustion (so _is_daily_quota_error returns True)."""
    import litellm

    msg = (
        "litellm.RateLimitError: geminiException - Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_requests_per_model_per_day, "
        "limit: 250, model: gemini-3.1-pro. Please retry in 16h22m."
    )
    try:
        return litellm.RateLimitError(
            message=msg, llm_provider="gemini", model="gemini-3.1-pro",
        )
    except TypeError:
        # Older/newer signature fallback.
        return litellm.RateLimitError(msg)


def _make_503_error():
    """A real litellm.ServiceUnavailableError (a 503 / provider-overloaded
    outage). NOT a RateLimitError — the OLD batch fresh-rescue catch
    (`_is_rate_limit_error`) missed it and stamped the block; the broadened
    catch (`_is_transient_provider_error`, P3) must now abort recoverably."""
    import litellm

    return litellm.ServiceUnavailableError(
        message="litellm.ServiceUnavailableError: geminiException - 503 "
                "The model is overloaded. Please try again later.",
        llm_provider="gemini",
        model="gemini-3.1-pro-preview",
    )


def test_finalize_rate_limit_aborts_and_stays_recoverable(
    tmp_path: Path,
    make_runner,
) -> None:
    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths, safe_id

    epub_id = "ratelimit-abort-test"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()

    landmarks = [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    (book_root / "source.epub").write_bytes(build_epub_with_landmarks(landmarks))

    # Chapter sent to the batch but returns text with no markers → all blocks
    # become "missing" → routed through realtime rescue, which rate-limits.
    custom_id_map = {"cust_0001": "chap1"}
    meta = {
        "epub_id": epub_id,
        "job_id": "test-job-ratelimit",
        "provider": "google",
        "provider_batch_id": "fake-ratelimit",
        "model": "gemini/gemini-3.1-pro-preview",
        "target_language": "Slovenian",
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
    epub_writer = AsyncMock()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch_result), \
             patch("app.jobs._translate_single_block",
                   new=AsyncMock(side_effect=_make_daily_quota_rate_limit_error())), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write", new=epub_writer):
            result = await jobs.finalize_batch_job(
                runner, job_id="test-job-ratelimit", epub_id=epub_id,
            )
            batch_state = await runner.get_batch_state(epub_id)
            return result, batch_state

    result, batch_state = asyncio.run(_run())

    # 1. Aborted with a rate-limit reason (not a normal completion).
    assert result.get("status") == "failed", result
    assert result.get("reason") == "rate_limited", result
    assert result.get("daily_quota") is True, result

    # 2. No EPUB was written — we did NOT produce a "finished" book with gaps.
    epub_writer.assert_not_called()

    # 3. The chapter under rescue was NOT written with an English fallback.
    chapter_path = book_root / "chapters" / f"{safe_id('chap1')}.xhtml"
    if chapter_path.exists():
        content = chapter_path.read_text(encoding="utf-8")
        assert "EPYX-UNTRANSLATED" not in content, (
            "rate-limited block must NOT be stamped EPYX-UNTRANSLATED (English "
            f"fallback) — it should abort recoverable instead:\n{content[:400]}"
        )

    # 4. Batch stays recoverable (status='failed' → Library offers Recover).
    assert batch_state.get("status") == "failed", batch_state
    assert "quota" in (batch_state.get("last_check_error") or "").lower() \
        or "rate" in (batch_state.get("last_check_error") or "").lower(), batch_state


def test_finalize_503_outage_aborts_and_stays_recoverable(
    tmp_path: Path,
    make_runner,
) -> None:
    """P3 regression: a sustained 503 (ServiceUnavailableError) on the batch
    fresh-rescue path must abort RECOVERABLE, not stamp EPYX-UNTRANSLATED.

    Before P3 the catch only special-cased RateLimitError (`_is_rate_limit_error`)
    so a 503-storm fell through to `_mark_block_untranslated` → source language in
    a "finished" book — the session-139 regression, left unfixed on the batch
    path. The broadened `_is_transient_provider_error` catch now aborts."""
    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths, safe_id

    epub_id = "outage-503-abort-test"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()

    landmarks = [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    (book_root / "source.epub").write_bytes(build_epub_with_landmarks(landmarks))

    meta = {
        "epub_id": epub_id,
        "job_id": "test-job-503",
        "provider": "google",
        "provider_batch_id": "fake-503",
        "model": "gemini/gemini-3.1-pro-preview",
        "target_language": "Slovenian",
        "submitted_at": 0.0,
        "next_check_at": 0.0,
        "poll_step": 0,
        "total_chapters": 1,
        "custom_id_map": {"cust_0001": "chap1"},
        "status": "ready_to_finalize",
    }
    (book_root / "batch_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    # Text without markers → all blocks "missing" → fresh-rescue path → 503.
    fetch_result = BatchFetchResult(
        text_by_custom_id={"cust_0001": "Text without any markers"},
        usage_records=[],
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()
    epub_writer = AsyncMock()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch_result), \
             patch("app.jobs._translate_single_block",
                   new=AsyncMock(side_effect=_make_503_error())), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write", new=epub_writer):
            result = await jobs.finalize_batch_job(
                runner, job_id="test-job-503", epub_id=epub_id,
            )
            batch_state = await runner.get_batch_state(epub_id)
            return result, batch_state

    result, batch_state = asyncio.run(_run())

    # Aborted recoverably — a 503 is transient, not an untranslatable block.
    assert result.get("status") == "failed", result
    assert result.get("reason") == "rate_limited", result
    # A 503 is NOT a daily quota → generic transient guidance, not the quota one.
    assert result.get("daily_quota") is False, result

    # No EPUB written.
    epub_writer.assert_not_called()

    # The block was NOT stamped with an English fallback (the pre-P3 behavior).
    chapter_path = book_root / "chapters" / f"{safe_id('chap1')}.xhtml"
    if chapter_path.exists():
        content = chapter_path.read_text(encoding="utf-8")
        assert "EPYX-UNTRANSLATED" not in content, (
            "503 outage must NOT stamp EPYX-UNTRANSLATED — abort recoverable "
            f"instead:\n{content[:400]}"
        )

    # Batch stays recoverable.
    assert batch_state.get("status") == "failed", batch_state
