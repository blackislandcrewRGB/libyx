"""Phase C — whole-garbled translate chapters are re-done in ONE
chapter-level call (translate_chapter), not N per-block calls.

RESCUE_IMPROVEMENT_INVESTIGATION §9: when ≥80% of a chapter's translatable
blocks came back missing/rejected from the batch, finalize_batch_job routes
the chapter through _redo_whole_garbled_chapter (canary probe +
translate_chapter with a timeout) instead of the per-block rescue flood that
burst provider RPM caps (the Andrej report). The per-block path stays the
fallback net and the only path for partial misses.

The two correctness traps under test:
  * "kept original" (K4-class): translate_chapter can give up and return the
    original with NO stamps — writing it would ship a source-language chapter
    that passes _chapter_is_complete forever. Must fall back to per-block.
  * recoverability: a sustained transient provider error (canary, or
    RescueProviderOutage out of translate_chapter) must abort RECOVERABLE —
    never stamp, never write a "finished" book (session-139 regression class).

Harness mirrors test_finalize_missing_chapter_rescue.py: real
finalize_batch_job over a fixture EPUB, mocked provider fetch.

Run with: pytest tests/test_finalize_whole_chapter_rescue.py -v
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


_N_BLOCKS = 5

# Five-block chapter body; block texts sized so a same-length "translation"
# passes the omission guard (ratio vs source well above 0.60).
_SRC_BLOCKS = [
    f"Source paragraph number {i} with some real prose text in it."
    for i in range(_N_BLOCKS)
]
_CHAPTER_XHTML = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml">\n'
    "<head><title>c1</title></head>\n"
    "<body>" + "".join(f"<p>{t}</p>" for t in _SRC_BLOCKS) + "</body>\n"
    "</html>\n"
).encode("utf-8")

_TRANSLATED = [
    f"Översatt stycke nummer {i} med lite riktig prosatext i sig."
    for i in range(_N_BLOCKS)
]


def _markers(indices) -> str:
    """A marker response covering exactly `indices`."""
    return "\n".join(f"⟦P{i}⟧{_TRANSLATED[i]}⟦/P{i}⟧" for i in indices)


def _redo_xhtml(text: str = "Helt omgjord kapiteltext.", stamped: int = 0) -> str:
    """A plausible translate_chapter success output; `stamped` blocks carry
    the EPYX-UNTRANSLATED marker (internal rescue failed non-transiently)."""
    stamped_ps = "".join(
        f'<p data-epyx-untranslated="true" data-epyx-block-id="{i}">'
        f"{_SRC_BLOCKS[i]}<!-- EPYX-UNTRANSLATED-{i} --></p>"
        for i in range(stamped)
    )
    return (
        '<?xml version="1.0"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        f"<p>{text}</p>{stamped_ps}</body></html>"
    )


def _chapter_redo_success(**outer_kw):
    from app.translator import ChapterOmissionReport

    async def _redo(*, xhtml_bytes, **_kw):
        return _redo_xhtml(**outer_kw), "", ChapterOmissionReport()
    return _redo


async def _chapter_redo_gives_up(*, xhtml_bytes, **_kw):
    from app.translator import ChapterOmissionReport
    return xhtml_bytes.decode("utf-8"), "", ChapterOmissionReport()


def _setup_book(tmp_path: Path, epub_id: str) -> Path:
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()
    landmarks = [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks(
            landmarks, extra_files={"html/ch1.xhtml": _CHAPTER_XHTML},
        )
    )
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
        "total_chapters": 1,
        "custom_id_map": {"cust_0001": "chap1"},
        "status": "ready_to_finalize",
    }
    (book_root / "batch_metadata.json").write_text(
        json.dumps(meta), encoding="utf-8")
    return book_root


def _run_finalize(book_root: Path, epub_id: str, response_text: str, *,
                  single_block, chapter_redo, expect_raises=None):
    """Run finalize_batch_job with the standard patch set. `response_text` is
    the batch's marker payload for the single chapter."""
    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths

    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    fetch = BatchFetchResult(
        text_by_custom_id={"cust_0001": response_text}, usage_records=[])

    async def _go(runner):
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch), \
             patch("app.jobs._translate_single_block", new=single_block), \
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
            if expect_raises is not None:
                with pytest.raises(expect_raises):
                    await jobs.finalize_batch_job(
                        runner, job_id=f"job-{epub_id}", epub_id=epub_id)
                result = None
            else:
                result = await jobs.finalize_batch_job(
                    runner, job_id=f"job-{epub_id}", epub_id=epub_id)
            state = await runner.get_state(f"job-{epub_id}")
            batch_state = await runner.get_batch_state(epub_id)
            return result, state, batch_state
    return _go


def _chapter_file(book_root: Path) -> Path:
    from app.storage import safe_id
    return book_root / "chapters" / f"{safe_id('chap1')}.xhtml"


# ── 1. Whole-garbled → chapter-level redo, not per-block ────────────────


def test_whole_garbled_chapter_uses_chapter_level_redo(tmp_path, make_runner):
    """Garbled response (zero markers) → ONE translate_chapter call; the only
    _translate_single_block await is the canary probe."""
    epub_id = "wholegarble-redo"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(return_value="<p>kanariefågel</p>")
    redo_calls: list[bytes] = []

    async def _spy_redo(*, xhtml_bytes, **kw):
        from app.translator import ChapterOmissionReport
        redo_calls.append(xhtml_bytes)
        return _redo_xhtml(), "", ChapterOmissionReport()

    runner = make_runner()
    result, state, _ = asyncio.run(_run_finalize(
        book_root, epub_id, "Gibberish with no markers at all",
        single_block=single_block, chapter_redo=_spy_redo)(runner))

    assert "error" not in result, result
    assert len(redo_calls) == 1  # ONE chapter-level call
    assert b"Source paragraph number 0" in redo_calls[0]  # fed the source
    single_block.assert_awaited_once()  # the canary — no per-block flood
    # All 5 missing translatable blocks count as redone in one step.
    assert result["rescue"]["total"] == _N_BLOCKS
    assert result["rescue"]["succeeded"] == _N_BLOCKS
    assert result["rescue"]["failed"] == 0
    content = _chapter_file(book_root).read_text(encoding="utf-8")
    assert "Helt omgjord kapiteltext." in content
    assert "EPYX-UNTRANSLATED" not in content
    assert state.get("status") == "complete"


# ── 2. Partial miss stays surgical per-block ─────────────────────────────


def test_partial_miss_stays_per_block(tmp_path, make_runner):
    """1 of 5 blocks missing (20% < 80%) → per-block rescue as today;
    translate_chapter is never called."""
    epub_id = "partial-perblock"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(return_value=f"<p>{_TRANSLATED[4]}</p>")
    chapter_redo = AsyncMock(
        side_effect=AssertionError("chapter-level redo must not fire"))

    runner = make_runner()
    result, state, _ = asyncio.run(_run_finalize(
        book_root, epub_id, _markers(range(4)),  # P0–P3 present, P4 missing
        single_block=single_block, chapter_redo=chapter_redo)(runner))

    assert "error" not in result, result
    chapter_redo.assert_not_awaited()
    single_block.assert_awaited_once()  # per-block rescue of block 4 only
    assert result["rescue"]["total"] == 1
    content = _chapter_file(book_root).read_text(encoding="utf-8")
    assert _TRANSLATED[0] in content and _TRANSLATED[4] in content


# ── 3. Ratio boundary (counted over TRANSLATABLE blocks) ─────────────────


def test_ratio_boundary_fires_at_exactly_080(tmp_path, make_runner):
    """4 of 5 translatable blocks missing (exactly 0.8) → redo fires."""
    epub_id = "ratio-at-080"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(return_value="<p>kanariefågel</p>")
    chapter_redo = AsyncMock(wraps=_chapter_redo_success())

    runner = make_runner()
    result, _, _ = asyncio.run(_run_finalize(
        book_root, epub_id, _markers([0]),  # only P0 delivered → 4/5 missing
        single_block=single_block, chapter_redo=chapter_redo)(runner))

    assert "error" not in result, result
    chapter_redo.assert_awaited_once()
    assert result["rescue"]["total"] == 4  # the 4 missing blocks


def test_ratio_below_080_stays_per_block(tmp_path, make_runner):
    """3 of 5 missing (0.6 < 0.8) → surgical per-block, no redo."""
    epub_id = "ratio-below-080"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(return_value="<p>räddat stycke</p>")
    chapter_redo = AsyncMock(
        side_effect=AssertionError("chapter-level redo must not fire"))

    runner = make_runner()
    result, _, _ = asyncio.run(_run_finalize(
        book_root, epub_id, _markers([0, 1]),  # P0, P1 delivered → 3/5 missing
        single_block=single_block, chapter_redo=chapter_redo)(runner))

    assert "error" not in result, result
    chapter_redo.assert_not_awaited()
    assert single_block.await_count == 3  # per-block for the 3 missing


# ── 4/5. Recoverable abort: canary + RescueProviderOutage ────────────────


def _rate_limit_error():
    import litellm
    msg = (
        "litellm.RateLimitError: geminiException - Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_requests_per_model_per_day"
    )
    try:
        return litellm.RateLimitError(
            message=msg, llm_provider="gemini", model="gemini-3.1-pro")
    except TypeError:
        return litellm.RateLimitError(msg)


def test_canary_rate_limit_aborts_recoverable(tmp_path, make_runner):
    """Provider already dead when the redo starts → the canary aborts
    recoverable BEFORE translate_chapter runs. No file, no stamps."""
    epub_id = "canary-429"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(side_effect=_rate_limit_error())
    chapter_redo = AsyncMock(
        side_effect=AssertionError("redo must not run when the canary dies"))

    runner = make_runner()
    result, state, batch_state = asyncio.run(_run_finalize(
        book_root, epub_id, "Gibberish with no markers at all",
        single_block=single_block, chapter_redo=chapter_redo)(runner))

    assert result.get("status") == "failed", result
    assert result.get("reason") == "rate_limited", result
    assert result.get("daily_quota") is True, result
    chapter_redo.assert_not_awaited()
    assert not _chapter_file(book_root).exists()
    assert batch_state.get("status") == "failed"  # recoverable, not terminal
    assert state.get("status") == "failed"


def test_redo_provider_outage_aborts_recoverable(tmp_path, make_runner):
    """RescueProviderOutage out of translate_chapter (outage began mid-redo)
    → same recoverable abort; nothing written."""
    from app.translator import RescueProviderOutage

    epub_id = "redo-outage"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(return_value="<p>kanariefågel</p>")
    chapter_redo = AsyncMock(
        side_effect=RescueProviderOutage("503 The model is overloaded"))

    runner = make_runner()
    result, state, batch_state = asyncio.run(_run_finalize(
        book_root, epub_id, "Gibberish with no markers at all",
        single_block=single_block, chapter_redo=chapter_redo)(runner))

    assert result.get("status") == "failed", result
    assert result.get("reason") == "rate_limited", result
    assert not _chapter_file(book_root).exists()
    assert batch_state.get("status") == "failed"
    assert state.get("status") == "failed"


# ── 6. Give-up (kept original) → per-block fallback, never written ───────


def test_redo_gave_up_falls_back_to_per_block(tmp_path, make_runner):
    """translate_chapter returns the original unchanged (the K4 trap) → the
    output is NOT written; the per-block path runs and stamps its failures."""
    epub_id = "redo-gaveup"
    book_root = _setup_book(tmp_path, epub_id)
    # Canary succeeds; per-block rescue then fails (None) → stamps.
    single_block = AsyncMock(return_value=None)

    runner = make_runner()
    result, state, _ = asyncio.run(_run_finalize(
        book_root, epub_id, "Gibberish with no markers at all",
        single_block=single_block, chapter_redo=_chapter_redo_gives_up)(runner))

    assert "error" not in result, result
    # 1 canary + 5 per-block rescues.
    assert single_block.await_count == 1 + _N_BLOCKS
    content = _chapter_file(book_root).read_text(encoding="utf-8")
    # Failures are STAMPED (visible + recoverable) — not silent passthrough.
    assert "EPYX-UNTRANSLATED" in content
    assert result["rescue"]["failed"] == _N_BLOCKS


# ── 7. Timeout → per-block fallback ──────────────────────────────────────


def test_redo_timeout_falls_back_to_per_block(tmp_path, make_runner):
    """A redo exceeding _CHAPTER_REDO_TIMEOUT_S is abandoned; the per-block
    path completes the chapter."""
    epub_id = "redo-timeout"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(return_value="<p>räddat stycke</p>")

    async def _slow_redo(**_kw):
        await asyncio.sleep(5.0)
        raise AssertionError("unreachable — must be cancelled by wait_for")

    runner = make_runner()
    with patch("app.jobs._CHAPTER_REDO_TIMEOUT_S", 0.05):
        result, state, _ = asyncio.run(_run_finalize(
            book_root, epub_id, "Gibberish with no markers at all",
            single_block=single_block, chapter_redo=_slow_redo)(runner))

    assert "error" not in result, result
    assert single_block.await_count == 1 + _N_BLOCKS  # canary + per-block
    content = _chapter_file(book_root).read_text(encoding="utf-8")
    assert "räddat stycke" in content
    assert state.get("status") == "complete"


# ── 8. Cancel during redo → partial output discarded ─────────────────────


def test_cancel_during_redo_discards_partial_output(tmp_path, make_runner):
    """A cancel that lands while translate_chapter runs must NOT persist the
    partial (stamped) output — a written file passes _chapter_is_complete and
    would freeze the chapter half-translated forever."""
    epub_id = "redo-cancel"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(return_value="<p>kanariefågel</p>")
    runner = make_runner()

    async def _redo_then_cancelled(*, xhtml_bytes, **_kw):
        from app.translator import ChapterOmissionReport
        await runner.cancel(f"job-{epub_id}")
        # translate_chapter would return a partial, stamped chapter here.
        return _redo_xhtml(stamped=2), "", ChapterOmissionReport()

    result, state, batch_state = asyncio.run(_run_finalize(
        book_root, epub_id, "Gibberish with no markers at all",
        single_block=single_block, chapter_redo=_redo_then_cancelled)(runner))

    assert result.get("status") == "cancelled", result
    assert not _chapter_file(book_root).exists(), (
        "partial redo output must be discarded on cancel")
    assert state.get("status") == "cancelled"
    assert batch_state.get("status") == "cancelled"


# ── 9. Fatal errors propagate to the safety wrapper ──────────────────────


def test_fatal_error_from_redo_propagates(tmp_path, make_runner):
    """An AuthenticationError out of the redo is NOT swallowed or stamped —
    it propagates so _finalize_batch_job_safe applies the shared failure
    policy (bounded resume-retry)."""
    import litellm

    epub_id = "redo-fatal"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(return_value="<p>kanariefågel</p>")

    def _auth_error():
        try:
            return litellm.AuthenticationError(
                message="invalid api key", llm_provider="anthropic",
                model="claude-sonnet-4-6")
        except TypeError:
            return litellm.AuthenticationError("invalid api key")

    chapter_redo = AsyncMock(side_effect=_auth_error())

    runner = make_runner()
    result, _, _ = asyncio.run(_run_finalize(
        book_root, epub_id, "Gibberish with no markers at all",
        single_block=single_block, chapter_redo=chapter_redo,
        expect_raises=litellm.AuthenticationError)(runner))

    assert result is None  # finalize raised instead of returning
    assert not _chapter_file(book_root).exists()


# ── 10. Stamped-partial redo output → counted + recoverable ──────────────


def test_stamped_partial_redo_counts_failed_blocks(tmp_path, make_runner):
    """A redo whose internal rescue stamped 2 blocks: output IS written (same
    semantics as per-block failures), the stamps count as rescue_failed, and
    the chapter stays surgically recoverable."""
    from app.storage import _chapter_has_untranslated

    epub_id = "redo-stamped"
    book_root = _setup_book(tmp_path, epub_id)
    single_block = AsyncMock(return_value="<p>kanariefågel</p>")

    runner = make_runner()
    result, state, _ = asyncio.run(_run_finalize(
        book_root, epub_id, "Gibberish with no markers at all",
        single_block=single_block,
        chapter_redo=_chapter_redo_success(stamped=2))(runner))

    assert "error" not in result, result
    assert result["rescue"]["total"] == _N_BLOCKS
    assert result["rescue"]["failed"] == 2
    assert result["rescue"]["succeeded"] == _N_BLOCKS - 2
    ch = _chapter_file(book_root)
    assert _chapter_has_untranslated(ch)
    assert state.get("status") == "complete"
