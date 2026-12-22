"""The realtime translate loop must ABORT (and stay recoverable) when a per-block
rescue hits a sustained transient provider outage — never silently stamp
EPYX-UNTRANSLATED, which would leave source-language text in a "complete" book.

Realtime mirror of test_finalize_rate_limit_abort.py (the batch/recover path).
Regression for D-164's open item: translator._rescue_block used to call
_translate_single_block WITHOUT raise_provider_errors, so a 503/rate-limit was
swallowed to None and the block stamped EPYX-UNTRANSLATED. It now raises
RescueProviderOutage; the loop ends the job status='interrupted' (Resume banner)
and writes no output EPUB.

Run with: pytest tests/test_realtime_provider_outage_abort.py -v
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.translator import (  # noqa: E402
    RescueProviderOutage,
    _ensure_litellm,
    _translate_single_block,
    translate_chapter,
)

# Real operation populates _PROVIDER_ERRORS (incl. RateLimitError) inside
# _acompletion_with_backoff; these tests mock that out, so prime it directly so
# _rescue_block's `except _PROVIDER_ERRORS` can match a litellm RateLimitError.
_ensure_litellm()


def _rate_limit_error():
    import litellm

    return litellm.RateLimitError(
        message="429/503 provider busy",
        llm_provider="gemini",
        model="gemini-2.5-flash",
    )


def _make_epub(tmp_path: Path) -> bytes:
    return build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    )


def _run_with_outage(tmp_path, make_runner):
    """Run translate_book_job with translate_chapter raising a provider outage
    on the first chapter. Returns (result_dict, state_writes, output_path)."""
    from app.jobs import translate_book_job
    from app.storage import new_book

    paths = new_book("outage.epub", _make_epub(tmp_path))
    output_path = tmp_path / "out.epub"
    state_writes: list[dict] = []

    async def _run():
        runner = make_runner()
        await runner.start()
        original = runner.set_state

        async def spy(job_id_, **kwargs):
            state_writes.append({"job_id": job_id_, **kwargs})
            return await original(job_id_, **kwargs)

        runner.set_state = spy

        with (
            patch(
                "app.jobs.translate_chapter",
                new=AsyncMock(
                    side_effect=RescueProviderOutage(
                        "litellm.RateLimitError: provider busy (503)"
                    )
                ),
            ),
            patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
            patch(
                "app.jobs._emit_single_pass_calibration",
                new=AsyncMock(return_value=None),
            ),
        ):
            return await translate_book_job(
                runner,
                job_id="outage-test",
                epub_id=paths.epub_id,
                target_language="svenska",
                model="claude-haiku-4-5-20251001",
                output_path=output_path,
            )

    result = asyncio.run(_run())
    return result, state_writes, output_path


def test_realtime_outage_ends_interrupted(tmp_path, make_runner):
    """A provider outage during rescue ends the job status='interrupted' so the
    Resume banner (get_interrupted_jobs filters on exactly this status) appears."""
    result, writes, _ = _run_with_outage(tmp_path, make_runner)

    assert result["status"] == "interrupted"
    assert result["reason"] == "provider_outage"

    status_writes = [w for w in writes if "status" in w]
    assert status_writes, "expected at least one status write"
    assert status_writes[-1]["status"] == "interrupted"


def test_realtime_outage_never_completes_or_fails(tmp_path, make_runner):
    """The job must NOT be marked complete/failed — a transient outage is
    recoverable, not a finished book and not a hard failure."""
    _, writes, _ = _run_with_outage(tmp_path, make_runner)

    bad = [w for w in writes if w.get("status") in ("complete", "failed")]
    assert bad == [], f"transient outage must stay recoverable, got: {bad}"


def test_realtime_outage_writes_no_output_epub(tmp_path, make_runner):
    """Abort happens before the EPUB rebuild — no "finished" file with
    source-language blocks is ever written."""
    _, _, output_path = _run_with_outage(tmp_path, make_runner)
    assert not output_path.exists(), "no output EPUB may be written on outage abort"


# ── F2: the abort must SAY why (field report 2026-08-11) ────────────────────
#
# This arm RETURNS rather than raises, so it never reaches sidecar.py's
# `except Exception` — the only place that writes `error`. The row therefore
# carried status='interrupted' with error=NULL, and the frontend's interrupted
# branch hides the error UI outright, so a rate-limited run reached the user as
# "Translation cancelled at chapter 27 of 238." — the word *cancelled*, for
# something they never cancelled, with no cause and not even a "copy report"
# button. The reporting user could only find the rate limit by generating a
# diagnostics dump and reading the raw log.


def _interrupted_write(writes):
    hits = [w for w in writes if w.get("status") == "interrupted"]
    assert hits, "expected an interrupted status write"
    return hits[-1]


def test_the_interrupted_row_carries_an_error(tmp_path, make_runner):
    _, writes, _ = _run_with_outage(tmp_path, make_runner)
    assert _interrupted_write(writes).get("error"), (
        "an interrupted row with error=NULL is exactly the field bug: the "
        "screen shows a neutral 'cancelled' with no cause")


def test_the_message_names_the_cause_and_reassures_about_paid_work(
    tmp_path, make_runner,
):
    """Two things the user needs and neither was on screen: why it stopped, and
    that the chapters they already paid for are not lost."""
    _, writes, _ = _run_with_outage(tmp_path, make_runner)
    err = _interrupted_write(writes)["error"].lower()
    assert "rate-limit" in err or "busy" in err, err
    assert "saved" in err and "free" in err, err
    assert "resume" in err, "the message must name the button that continues"


def test_the_message_is_localizable_and_keeps_the_raw_text_for_the_categorizer(
    tmp_path, make_runner,
):
    """D-216 shape: `error` is the English fallback, `error_key` + `error_params`
    are what the frontend renders. The raw provider text rides in
    error_params.detail because the frontend's categorizeError matches on
    substrings like "ratelimiterror"/"429" that the human-readable prose
    deliberately does not contain."""
    _, writes, _ = _run_with_outage(tmp_path, make_runner)
    write = _interrupted_write(writes)
    assert write.get("error_key", "").startswith("error.outage."), write.get("error_key")
    params = write.get("error_params") or {}
    assert "ratelimiterror" in str(params.get("detail", "")).lower(), (
        "the raw provider text must survive into error_params.detail, or the "
        "frontend cannot categorize the failure")
    # The counts the message interpolates. Asserted as the invariant rather
    # than as literals: `done` is the chapters SAFE on disk (one less than the
    # chapter that was in flight), and that off-by-one is the whole reason the
    # sentence can promise "already translated … reused for free".
    assert params["done"] == params["current"] - 1
    assert params["total"] >= params["current"] >= 1


def test_status_is_still_interrupted_not_failed(tmp_path, make_runner):
    """Saying why must not change WHAT it is. `interrupted` is what
    get_interrupted_jobs filters on for the Resume banner; `failed` would offer
    Try again / Start over, both of which re-pay for the whole book."""
    result, writes, _ = _run_with_outage(tmp_path, make_runner)
    assert result["status"] == "interrupted"
    assert _interrupted_write(writes)["status"] == "interrupted"


# ── Foundation: the _translate_single_block flag the fix relies on ───────────

_BLOCK = "<p>The cat sat on the mat in the warm afternoon sun.</p>"


def test_single_block_reraises_provider_error_with_flag():
    """raise_provider_errors=True must RE-RAISE a transient provider error — the
    foundation of the realtime abort — instead of swallowing it to None."""
    with patch(
        "app.translator._acompletion_with_backoff",
        new=AsyncMock(side_effect=_rate_limit_error()),
    ):
        with pytest.raises(Exception) as ei:
            asyncio.run(_translate_single_block(
                _BLOCK, "Slovenian", "gemini/gemini-2.5-flash", None,
                raise_provider_errors=True,
            ))
    import litellm
    assert isinstance(ei.value, litellm.RateLimitError)


def test_single_block_swallows_provider_error_without_flag():
    """Default (no flag) preserves the legacy swallow-to-None behavior so the
    main-pass and content-filter paths are unchanged."""
    with patch(
        "app.translator._acompletion_with_backoff",
        new=AsyncMock(side_effect=_rate_limit_error()),
    ):
        out = asyncio.run(_translate_single_block(
            _BLOCK, "Slovenian", "gemini/gemini-2.5-flash", None,
        ))
    assert out is None


# ── End-to-end through translate_chapter's real rescue path ──────────────────

def test_translate_chapter_raises_outage_on_rescue_provider_error():
    """Full realtime rescue path: with the main batch pass producing nothing
    (every block routed to per-block rescue) and the rescue call hitting a
    sustained provider outage, translate_chapter must raise RescueProviderOutage
    — never stamp EPYX-UNTRANSLATED and return a "complete" chapter."""
    chapter = (
        "<?xml version='1.0' encoding='utf-8'?>"
        "<html xmlns='http://www.w3.org/1999/xhtml'><body>"
        "<p>Source paragraph with enough text to translate properly.</p>"
        "</body></html>"
    ).encode()
    with (
        patch("app.translator._translate_batch", new=AsyncMock(return_value=None)),
        patch(
            "app.translator._translate_single_block",
            new=AsyncMock(side_effect=_rate_limit_error()),
        ),
    ):
        with pytest.raises(RescueProviderOutage):
            asyncio.run(translate_chapter(
                xhtml_bytes=chapter,
                target_language="Slovenian",
                model="gemini/gemini-2.5-flash",
                glossary=None,
                prev_summary="",
            ))
