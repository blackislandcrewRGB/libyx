"""Verify that _set_inner_html_recover fires as the 3rd-tier fallback in
all three polish apply/rescue locations (Batch Z / D-050 BM-H01):

  1. translator.polish_chapter_blocks — apply loop
  2. translator.polish_chapter_blocks — rescue loop
  3. jobs._apply_polish_results_to_chapter — apply loop
  4. jobs._apply_polish_results_to_chapter — rescue loop
  5. batch_marker.reinsert_translations — apply loop

The strategy: supply malformed inline HTML that satisfies all three
conditions simultaneously:
  a. _set_inner_html (strict XML) rejects it
  b. _fix_loose_ampersands leaves it unchanged (no loose &)
  c. _set_inner_html_recover (lxml recover-mode) accepts it

The unclosed-span pattern from test_malformed_xml_recovery.py is used
throughout so the fixture is grounded in a real-world production bug.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock, patch

from lxml import etree

from app.translator import _set_inner_html, _set_inner_html_recover

# ── shared fixture ──────────────────────────────────────────────────────────

_XHTML_NS = "http://www.w3.org/1999/xhtml"

# Malformed inline HTML: unclosed <span> that strict parser rejects but
# lxml recover-mode can salvage.  Matches the drop-cap repro in
# test_malformed_xml_recovery.py (chapter 19/28 of The Contentment Files).
_MALFORMED = (
    '<span class="Drop-cap">D</span>'
    '<span class="Drop-cap">röm'
    '<span>mar är fönstret</span>'
)

_RAW_CHAPTER = (
    b'<?xml version="1.0"?>'
    b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    b'<p>The first paragraph.</p>'
    b'<p>The second paragraph.</p>'
    b'<p>The third paragraph.</p>'
    b'</body></html>'
)


def _make_p() -> etree._Element:
    return etree.fromstring(f'<p xmlns="{_XHTML_NS}" class="pf"/>')


def _inner_text(elem: etree._Element) -> str:
    return "".join(elem.itertext())


# Confirm the fixture actually exercises the 3-tier path
def test_fixture_strict_fails_recover_succeeds():
    """Sanity: _MALFORMED must fail strict and succeed recover — otherwise
    the tests below don't prove anything."""
    p = _make_p()
    assert _set_inner_html(p, _MALFORMED) is False, (
        "strict parse must reject _MALFORMED — fixture assumption violated"
    )
    p2 = _make_p()
    assert _set_inner_html_recover(p2, _MALFORMED) is True, (
        "recover must accept _MALFORMED — fixture assumption violated"
    )


# ── 3. jobs._apply_polish_results_to_chapter — apply loop ──────────────────

def test_apply_loop_jobs_recover_tier(monkeypatch):
    """Block 0 comes back with malformed HTML that strict parse rejects.
    With the 3rd tier, it must land in processed_ids so rescue never fires."""
    from app import jobs

    polished = [
        {"id": 0, "html": _MALFORMED},
        {"id": 1, "html": "Den andra texten."},
        {"id": 2, "html": "Den tredje texten."},
    ]

    monkeypatch.setattr(
        jobs, "_polish_single_block",
        AsyncMock(side_effect=AssertionError("rescue must not run")),
    )

    out, changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    # Recovered text must appear; original must be gone.
    assert "Drömmar" in out or "röm" in out, (
        f"recovered text absent from output: {out[:300]}"
    )
    assert "The first paragraph." not in out


# ── 4. jobs._apply_polish_results_to_chapter — rescue loop ──────────────────

def test_rescue_loop_jobs_recover_tier(monkeypatch):
    """Block 0 is missing from polished_blocks (rescue fires). rescue
    returns malformed HTML. With the 3rd tier, it must still land in the
    output rather than being silently dropped."""
    from app import jobs

    polished: list[dict] = []  # all 3 blocks missing → rescue fires for all

    async def _mock_rescue(html, *_args, **_kwargs):
        return _MALFORMED  # malformed — needs recover tier

    monkeypatch.setattr(jobs, "_polish_single_block", _mock_rescue)

    out, changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    # All three rescue attempts should land via recover tier.
    assert "röm" in out, (
        f"recover-rescued text absent from output: {out[:300]}"
    )


# ── 1 & 2. translator.polish_chapter_blocks ─────────────────────────────────

def test_apply_loop_translator_recover_tier(monkeypatch):
    """Block 0 polished result is malformed HTML. With 3rd tier it must be
    written (not skipped), so rescue is never triggered for it."""
    from app import translator

    async def _fake_polish_batch(blocks, *_args, **_kwargs):
        return [{"id": b["id"], "html": _MALFORMED} for b in blocks]

    monkeypatch.setattr(translator, "_polish_batch", _fake_polish_batch)
    monkeypatch.setattr(
        translator, "_polish_single_block",
        AsyncMock(side_effect=AssertionError("rescue must not run")),
    )

    result, changes = asyncio.run(translator.polish_chapter_blocks(
        xhtml_bytes=_RAW_CHAPTER,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary=None,
        custom_instructions="",
    ))

    assert "röm" in result or "Drömmar" in result, (
        f"recover-applied text absent from output: {result[:300]}"
    )


def test_rescue_loop_translator_recover_tier(monkeypatch):
    """Block 0 missing from batch response → rescue fires and returns
    malformed HTML. With 3rd tier, it must still land in output."""
    from app import translator

    async def _fake_empty_batch(blocks, *_args, **_kwargs):
        return []

    async def _rescue(html, *_args, **_kwargs):
        return _MALFORMED

    monkeypatch.setattr(translator, "_polish_batch", _fake_empty_batch)
    monkeypatch.setattr(translator, "_polish_single_block", _rescue)

    result, changes = asyncio.run(translator.polish_chapter_blocks(
        xhtml_bytes=_RAW_CHAPTER,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary=None,
        custom_instructions="",
    ))

    assert "röm" in result, (
        f"rescue recover-tier text absent from output: {result[:300]}"
    )


# ── 5. batch_marker.reinsert_translations ───────────────────────────────────

def test_reinsert_translations_recover_tier():
    """Block 0 translation is malformed HTML. With 3rd tier it must NOT
    appear in the missing list — the recover path saves it."""
    from app.batch_marker import reinsert_translations

    # Build a minimal root with two <p> elements.
    root = etree.fromstring(
        f'<body xmlns="{_XHTML_NS}">'
        '<p>Original first.</p>'
        '<p>Original second.</p>'
        '</body>'
    )
    elements = root.findall(f"{{{_XHTML_NS}}}p")

    translations = {
        0: _MALFORMED,          # malformed — needs recover
        1: "Clean translation.", # well-formed
    }

    _root_copy, _new_elements, missing = reinsert_translations(
        root, elements, translations, chapter="test-ch",
    )

    assert 0 not in missing, (
        f"block 0 ended up in missing despite recover succeeding: missing={missing}"
    )
    assert 1 not in missing, "well-formed block 1 must not be in missing"
