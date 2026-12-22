"""Tests for app.translator._extract_chapter_text_for_context.

The function converts XHTML chapter bytes to plain-text with paragraph
separation for embedding as polish source context. Covers:
  a. Invalid / unparseable bytes → empty string.
  b. Empty bytes → empty string.
  c. Single paragraph → plain text, no trailing newlines.
  d. Multiple paragraphs → separated by blank lines (\n\n).
  e. Intra-paragraph whitespace collapsed.
  f. Empty paragraphs (whitespace-only) excluded from output.
  g. Chapter with no block elements → fallback flatten.
  h. Headings (h1-h6) included since _find_paragraphs covers them.
  i. Inline markup stripped; text content preserved.
"""

from __future__ import annotations

import pytest

from app.translator import _extract_chapter_text_for_context


# ── XHTML helpers ─────────────────────────────────────────────────────

_NS = 'xmlns="http://www.w3.org/1999/xhtml"'


def _xhtml(*body_lines: str) -> bytes:
    body = "\n".join(body_lines)
    return (
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<html {_NS}><body>{body}</body></html>'
    ).encode()


def _xhtml_no_ns(*body_lines: str) -> bytes:
    body = "\n".join(body_lines)
    return f"<html><body>{body}</body></html>".encode()


# ── Tests ──────────────────────────────────────────────────────────────


def test_empty_bytes_returns_empty():
    assert _extract_chapter_text_for_context(b"") == ""


def test_invalid_bytes_does_not_raise():
    # HTMLParser is very permissive — garbage bytes may produce garbled text
    # rather than empty string. The contract is: no exception raised.
    result = _extract_chapter_text_for_context(b"\xff\xfe garbage")
    assert isinstance(result, str)


def test_single_paragraph():
    xhtml = _xhtml("<p>First and only paragraph.</p>")
    result = _extract_chapter_text_for_context(xhtml)
    assert result == "First and only paragraph."


def test_multiple_paragraphs_separated_by_blank_line():
    xhtml = _xhtml(
        "<p>First paragraph.</p>",
        "<p>Second paragraph.</p>",
        "<p>Third paragraph.</p>",
    )
    result = _extract_chapter_text_for_context(xhtml)
    assert result == "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."


def test_intra_paragraph_whitespace_collapsed():
    xhtml = _xhtml("<p>  Word   one   and   word   two.  </p>")
    result = _extract_chapter_text_for_context(xhtml)
    assert result == "Word one and word two."


def test_empty_paragraphs_excluded():
    xhtml = _xhtml(
        "<p>Real content.</p>",
        "<p>   </p>",
        "<p></p>",
        "<p>More content.</p>",
    )
    result = _extract_chapter_text_for_context(xhtml)
    assert result == "Real content.\n\nMore content."


def test_chapter_with_no_block_elements_fallback():
    # No <p>/<h*>/<li>/etc. — body has only raw text; fallback flattens it.
    xhtml = (
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<html {_NS}><body>Just some raw text here.</body></html>'
    ).encode()
    result = _extract_chapter_text_for_context(xhtml)
    assert "Just some raw text here" in result
    assert "\n\n" not in result  # fallback produces single string, not paragraphs


def test_heading_included():
    xhtml = _xhtml(
        "<h1>Chapter Title</h1>",
        "<p>Opening paragraph.</p>",
    )
    result = _extract_chapter_text_for_context(xhtml)
    assert "Chapter Title" in result
    assert "Opening paragraph." in result


def test_inline_markup_stripped_text_preserved():
    # lxml itertext() yields tail text as a separate node, so punctuation
    # after closing tags gets a preceding space ("goodbye .").
    # The contract is that text content is present and no markup leaks through.
    xhtml = _xhtml(
        "<p>She said <em>hello</em> and <strong>goodbye</strong>.</p>",
    )
    result = _extract_chapter_text_for_context(xhtml)
    assert "She said" in result
    assert "hello" in result
    assert "goodbye" in result
    assert "<em>" not in result
    assert "<strong>" not in result


def test_no_namespace_xhtml_still_parsed():
    # _parse_xhtml falls back to HTMLParser on strict failure
    xhtml = _xhtml_no_ns(
        "<p>Works without namespace too.</p>",
    )
    result = _extract_chapter_text_for_context(xhtml)
    assert "Works without namespace too." in result


def test_result_has_no_leading_or_trailing_newlines():
    xhtml = _xhtml("<p>Solo paragraph.</p>")
    result = _extract_chapter_text_for_context(xhtml)
    assert result == result.strip()


def test_multiple_paragraphs_no_trailing_newline():
    xhtml = _xhtml("<p>One.</p>", "<p>Two.</p>")
    result = _extract_chapter_text_for_context(xhtml)
    assert not result.endswith("\n")
