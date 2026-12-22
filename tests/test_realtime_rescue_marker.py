"""Realtime per-block rescue must stamp EPYX-UNTRANSLATED when the rescue call
comes back None / empty / hallucinated — mirroring the batch path's K4 fix
(jobs.py:8083/8093/8102).

Before this fix translator._rescue_block returned from those three branches
*without* a marker, so a marker-less source paragraph passed
_chapter_is_complete and count_untranslated_blocks and shipped untranslated in
a "complete" chapter, unrecoverable via Recover (which only re-does
EPYX-UNTRANSLATED blocks). Part-3 bug-hunt finding T1.

Distinct from test_realtime_provider_outage_abort.py: that covers the *provider
error* path (abort recoverable); this covers the *non-provider* give-up paths
(stamp the block + keep going).

Async tests use asyncio.run() — this project's convention.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

from app.translator import _ensure_litellm, translate_chapter

# _rescue_block's `except _PROVIDER_ERRORS` is evaluated lazily; prime litellm so
# the tuple is populated (matches test_realtime_provider_outage_abort.py).
_ensure_litellm()

_CHAPTER = (
    "<?xml version='1.0' encoding='utf-8'?>"
    "<html xmlns='http://www.w3.org/1999/xhtml'><body>"
    "<p>Source paragraph with enough text to translate properly.</p>"
    "</body></html>"
).encode()


def _run_rescue_returning(value: str | None) -> str:
    """Run translate_chapter with the main batch pass empty (every block routed
    to per-block rescue) and _translate_single_block returning `value`.

    Returns the serialized xhtml_out so tests can grep for the marker.
    """
    with (
        patch("app.translator._translate_batch", new=AsyncMock(return_value=None)),
        patch(
            "app.translator._translate_single_block",
            new=AsyncMock(return_value=value),
        ),
    ):
        xhtml_out, _summary, _omission = asyncio.run(
            translate_chapter(
                xhtml_bytes=_CHAPTER,
                target_language="Slovenian",
                model="gemini/gemini-2.5-flash",
                glossary=None,
                prev_summary="",
            )
        )
    return xhtml_out


def test_rescue_none_stamps_marker() -> None:
    """Rescue returns None (truncation / persistent content-filter) → the block
    must be stamped, not left as unmarked source language."""
    out = _run_rescue_returning(None)
    assert "EPYX-UNTRANSLATED" in out, (
        "None-rescue left the source block unmarked — it would pass "
        "_chapter_is_complete and ship untranslated"
    )
    assert 'data-epyx-untranslated="true"' in out


def test_rescue_empty_stamps_marker() -> None:
    """Rescue returns structural-only output (no translatable text) → stamped."""
    out = _run_rescue_returning("<span></span>")
    assert "EPYX-UNTRANSLATED" in out


def test_rescue_hallucination_stamps_marker() -> None:
    """Rescue returns a >2x-source hallucination → stamped (kept as source)."""
    out = _run_rescue_returning("<p>" + "blah " * 200 + "</p>")
    assert "EPYX-UNTRANSLATED" in out


# ── T6: a non-provider exception in rescue is contained, not chapter-fatal ───

_TWO_BLOCK_CHAPTER = (
    "<?xml version='1.0' encoding='utf-8'?>"
    "<html xmlns='http://www.w3.org/1999/xhtml'><body>"
    "<p>First paragraph with enough text to translate properly.</p>"
    "<p>Second paragraph with enough text to translate properly.</p>"
    "</body></html>"
).encode()


def test_rescue_nonprovider_exception_does_not_fail_chapter() -> None:
    """A non-provider exception during a block's rescue must be contained to
    that block (stamped EPYX-UNTRANSLATED), not propagate out of gather and fail
    the whole chapter — discarding the concurrent sibling's paid work. Contrast
    the provider-outage path, which DOES abort the chapter recoverable
    (test_realtime_provider_outage_abort.py)."""
    with (
        patch("app.translator._translate_batch", new=AsyncMock(return_value=None)),
        patch(
            "app.translator._translate_single_block",
            new=AsyncMock(side_effect=ValueError("unexpected response shape")),
        ),
    ):
        xhtml_out, _summary, _omission = asyncio.run(
            translate_chapter(
                xhtml_bytes=_TWO_BLOCK_CHAPTER,
                target_language="Slovenian",
                model="gemini/gemini-2.5-flash",
                glossary=None,
                prev_summary="",
            )
        )
    # Chapter completed (no raise); both blocks stamped, not one ValueError
    # taking the whole chapter down.
    assert xhtml_out.count("EPYX-UNTRANSLATED") == 2
