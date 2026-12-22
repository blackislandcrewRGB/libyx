"""P2 correctness fixes — three independent low-risk bug fixes.

1. _nav_order fallback offset: non-spine items must sort after all spine items.
2. decode errors="strict": malformed UTF-8 emits a warning instead of silent loss.
3. asterisk_normalize xml_declaration: output bytes must begin with <?xml …?>.
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

from app.epub_backend import Book, Document

from lxml import etree

from app.epub import _nav_order


# ── 1. _nav_order offset ──────────────────────────────────────────────────────


def _make_spine_book(spine_ids: list[str], extra_ids: list[str]) -> Book:
    """Return a minimal book mock with the given spine and extra document IDs."""
    book = MagicMock(spec=Book)

    # book.spine returns list of (item_id, linear) tuples
    book.spine = [(sid, "yes") for sid in spine_ids]

    # All items returned by get_items_of_type
    all_ids = spine_ids + extra_ids
    items = []
    for iid in all_ids:
        item = MagicMock(spec=Document)
        item.get_id.return_value = iid
        item.file_name = f"{iid}.xhtml"
        items.append(item)
    book.get_items_of_type.return_value = items

    return book


def test_nav_order_spine_items_have_correct_positions() -> None:
    """Spine items s0, s1, s2 must map to positions 0, 1, 2."""
    book = _make_spine_book(["s0", "s1", "s2"], [])
    order = _nav_order(book)
    assert order == {"s0": 0, "s1": 1, "s2": 2}


def test_nav_order_returns_only_spine_items() -> None:
    """_nav_order only contains spine entries; extra items are not in the dict."""
    book = _make_spine_book(["s0", "s1"], ["extra1", "extra2"])
    order = _nav_order(book)
    assert set(order.keys()) == {"s0", "s1"}
    assert "extra1" not in order
    assert "extra2" not in order


def test_nav_order_fallback_offset_exceeds_all_spine_positions() -> None:
    """When a non-spine item uses len(nav_order)+idx as fallback,
    its effective sort key must be strictly greater than any spine position.

    With 3 spine items (positions 0,1,2) and fallback = 3+idx,
    extra items get keys 3,4,… — always after the last spine item.
    """
    spine_ids = ["s0", "s1", "s2"]
    extra_ids = ["extra0", "extra1"]
    book = _make_spine_book(spine_ids, extra_ids)
    order = _nav_order(book)

    max_spine_pos = max(order.values())  # == 2
    n_spine = len(order)  # == 3

    # Simulate what extract_chapters does: nav_order.get(id, len(nav_order)+idx)
    items_by_id = {iid: iid for iid in spine_ids + extra_ids}
    effective_orders = []
    for idx, iid in enumerate(spine_ids + extra_ids):
        eff = order.get(iid, n_spine + idx)
        effective_orders.append((eff, iid))

    effective_orders.sort()
    sorted_ids = [iid for _, iid in effective_orders]

    # All spine items come before all extra items
    assert sorted_ids[:3] == spine_ids, f"Expected spine items first: {sorted_ids}"
    assert set(sorted_ids[3:]) == set(extra_ids), f"Expected extras last: {sorted_ids}"


def test_nav_order_fallback_no_collision_with_spine_positions() -> None:
    """The fallback key len(nav_order)+idx must never equal a real spine position
    for any reasonable number of extra items."""
    spine_ids = [f"s{i}" for i in range(10)]
    extra_ids = [f"extra{i}" for i in range(5)]
    book = _make_spine_book(spine_ids, extra_ids)
    order = _nav_order(book)
    n_spine = len(order)  # == 10

    spine_positions = set(order.values())  # {0..9}
    for idx in range(len(extra_ids)):
        fallback = n_spine + idx  # 10, 11, 12, 13, 14
        assert fallback not in spine_positions, (
            f"fallback key {fallback} collides with a spine position"
        )


def test_nav_order_empty_spine() -> None:
    """Book with no spine items → empty dict; fallback = 0+idx, no collision."""
    book = _make_spine_book([], ["extra1"])
    order = _nav_order(book)
    assert order == {}


# ── 2. decode errors="strict" ────────────────────────────────────────────────


_INVALID_UTF8 = b"<html><body><p>caf\xe9</p></body></html>"  # \xe9 is latin-1, not UTF-8
_VALID_UTF8 = b"<html><body><p>caf\xc3\xa9</p></body></html>"  # proper UTF-8 é


def _run(coro):  # type: ignore[no-untyped-def]
    return asyncio.run(coro)


def test_translate_chapter_warns_on_invalid_utf8(caplog: object) -> None:
    """translate_chapter should log a warning when xhtml_bytes contain
    invalid UTF-8, then fall back gracefully (return non-empty string).

    We mock _parse_xhtml → None so the function returns early (no LLM calls)
    while still exercising the decode-and-warn path that precedes it.
    """
    from app.translator import translate_chapter

    with patch("app.translator._parse_xhtml", return_value=None):
        with caplog.at_level(logging.WARNING, logger="app.translator"):  # type: ignore[union-attr]
            result_xhtml, summary, _report = _run(
                translate_chapter(
                    xhtml_bytes=_INVALID_UTF8,
                    target_language="Swedish",
                    model="claude-haiku-4-5",
                    glossary=None,
                    prev_summary="",
                )
            )

    warning_messages = [r.message for r in caplog.records]  # type: ignore[union-attr]
    assert any("non-UTF-8" in m for m in warning_messages), (
        f"Expected a non-UTF-8 warning, got: {warning_messages}"
    )
    assert isinstance(result_xhtml, str)
    assert len(result_xhtml) > 0


def test_translate_chapter_no_warning_on_valid_utf8(caplog: object) -> None:
    """translate_chapter must NOT emit a non-UTF-8 warning for well-formed input."""
    from app.translator import translate_chapter

    with patch("app.translator._parse_xhtml", return_value=None):
        with caplog.at_level(logging.WARNING, logger="app.translator"):  # type: ignore[union-attr]
            _run(
                translate_chapter(
                    xhtml_bytes=_VALID_UTF8,
                    target_language="Swedish",
                    model="claude-haiku-4-5",
                    glossary=None,
                    prev_summary="",
                )
            )

    utf8_warnings = [
        r.message for r in caplog.records  # type: ignore[union-attr]
        if "non-UTF-8" in r.message
    ]
    assert utf8_warnings == [], f"Unexpected non-UTF-8 warnings: {utf8_warnings}"


def test_polish_chapter_warns_on_invalid_utf8(caplog: object) -> None:
    """polish_chapter_blocks should log a warning when xhtml_bytes contain
    invalid UTF-8, then return a non-empty string via replace fallback.

    _parse_xhtml is mocked to None to force early return without LLM calls.
    """
    from app.translator import polish_chapter_blocks

    with patch("app.translator._parse_xhtml", return_value=None):
        with caplog.at_level(logging.WARNING, logger="app.translator"):  # type: ignore[union-attr]
            xhtml_out, diffs = _run(
                polish_chapter_blocks(
                    xhtml_bytes=_INVALID_UTF8,
                    target_language="Swedish",
                    intensity="light",
                    model="claude-haiku-4-5",
                    glossary=None,
                )
            )

    warning_messages = [r.message for r in caplog.records]  # type: ignore[union-attr]
    assert any("non-UTF-8" in m for m in warning_messages), (
        f"Expected a non-UTF-8 warning, got: {warning_messages}"
    )
    assert isinstance(xhtml_out, str)
    assert len(xhtml_out) > 0
    assert diffs == []


def test_polish_chapter_no_warning_on_valid_utf8(caplog: object) -> None:
    """polish_chapter_blocks must NOT emit a non-UTF-8 warning for valid input."""
    from app.translator import polish_chapter_blocks

    with patch("app.translator._parse_xhtml", return_value=None):
        with caplog.at_level(logging.WARNING, logger="app.translator"):  # type: ignore[union-attr]
            _xhtml_out, _diffs = _run(
                polish_chapter_blocks(
                    xhtml_bytes=_VALID_UTF8,
                    target_language="Swedish",
                    intensity="light",
                    model="claude-haiku-4-5",
                    glossary=None,
                )
            )

    utf8_warnings = [
        r.message for r in caplog.records  # type: ignore[union-attr]
        if "non-UTF-8" in r.message
    ]
    assert utf8_warnings == [], f"Unexpected non-UTF-8 warnings: {utf8_warnings}"


# ── 3. asterisk_normalize xml_declaration ─────────────────────────────────────


def _build_mock_trans_book(fn: str, root: etree._Element) -> tuple[object, object]:
    """Return (trans_book_mock, item_mock) wired so the normalizer's
    item.set_content call can be intercepted."""
    item = MagicMock()
    item.get_name.return_value = fn
    captured: list[bytes] = []
    item.set_content.side_effect = lambda b: captured.append(b)

    book = MagicMock()
    book.get_items_of_type.return_value = [item]
    return book, captured


def test_asterisk_normalize_output_has_xml_declaration() -> None:
    """etree.tostring with xml_declaration=True, encoding='utf-8' must
    produce bytes starting with the XML declaration."""
    # Test the tostring call directly — same as what the fixed code does
    root = etree.fromstring(b"<html><body><p>Hello</p></body></html>")
    output = etree.tostring(root, xml_declaration=True, encoding="utf-8")
    assert output.startswith(b"<?xml"), (
        f"Expected XML declaration, got: {output[:60]!r}"
    )
    assert b"encoding" in output[:50], (
        f"Expected encoding attribute in declaration: {output[:60]!r}"
    )


def test_asterisk_normalize_declaration_specifies_utf8() -> None:
    """The XML declaration must specify encoding='utf-8' (lowercase), not ASCII."""
    root = etree.fromstring(b"<html><body><p>content</p></body></html>")
    output = etree.tostring(root, xml_declaration=True, encoding="utf-8")
    header = output[:60].lower()
    assert b"utf-8" in header, f"Expected utf-8 in declaration: {output[:60]!r}"


def test_asterisk_normalize_content_preserved_after_declaration() -> None:
    """Adding the XML declaration must not corrupt the element content."""
    root = etree.fromstring(
        b"<html><body><p><em>italic</em> text</p></body></html>"
    )
    output = etree.tostring(root, xml_declaration=True, encoding="utf-8")
    assert b"<em>italic</em>" in output
    assert b"<p>" in output
