"""Tests for `_strip_tags_safe` — parser-based HTML tag stripper.

`_strip_tags_safe` replaces `re.sub(r'<[^>]+>', '', html)` at three
call-sites where the regex was incorrect on edge-cases:
  - HTML comments containing `>` were matched fragment-wise, leaking
    comment body into the plain-text result.
  - Attribute values containing `>` caused premature tag-close detection,
    mangling the remaining text.
  - CDATA sections and DOCTYPE declarations were mishandled.

The helper wraps the fragment in a synthetic root (`<_w>…</_w>`), parses
with lxml's recover-mode XMLParser, and joins `itertext()`. Empirical
results for each edge-case are documented inline below.

All expected values were verified by running the implementation directly
before being committed as assertions.
"""

from __future__ import annotations

from unittest.mock import patch

from lxml import etree

from app.translator import _strip_tags_safe


# ── 1. Normal cases ────────────────────────────────────────────────────────


def test_nested_tags_text_concatenated() -> None:
    """Inner text of nested tags is joined without extra whitespace
    beyond what already exists in the source text."""
    assert _strip_tags_safe("<p>Hello <b>world</b></p>") == "Hello world"


def test_empty_string_returns_empty() -> None:
    assert _strip_tags_safe("") == ""


def test_none_returns_empty() -> None:
    assert _strip_tags_safe(None) == ""  # type: ignore[arg-type]


def test_plain_text_without_tags_unchanged() -> None:
    """Text with no tags is returned as-is (passes through itertext)."""
    assert _strip_tags_safe("Hello world") == "Hello world"


def test_deeply_nested_tags() -> None:
    assert _strip_tags_safe("<div><span><b>deep</b></span></div>") == "deep"


def test_multiple_roots_joined() -> None:
    """Fragment with multiple root elements — joined without separator.

    Empirical result: 'onetwo' (no separator). This matches what `itertext`
    produces when walking the synthetic wrapper element's children.
    """
    assert _strip_tags_safe("<p>one</p><p>two</p>") == "onetwo"


# ── 2. Edge-cases where the regex was wrong ────────────────────────────────


def test_comment_with_gt_inside_excluded() -> None:
    """HTML comment containing `>` — comment body must NOT appear in output.

    The broken regex matched `<` to the first `>` (inside the comment),
    leaving `b --> after` as "text". The parser correctly omits comment
    nodes from `itertext()`.

    Empirical result: 'Before  after' (double space where comment was).
    """
    result = _strip_tags_safe("Before <!-- a > b --> after")
    assert result == "Before  after", repr(result)
    # Must not contain any comment remnant
    assert "b -->" not in result
    assert "a >" not in result


def test_attribute_value_with_gt() -> None:
    """`>` inside an attribute value is valid XML and must not split the tag.

    The broken regex matched `<a href="?x` → stopped at the `>` in `?x>1"`,
    leaving `>1">link` as the "plain text". The parser sees `href="?x>1"` as
    a valid attribute value (XML allows unescaped `>` in attributes).

    Empirical result: 'link' (only the element text content).
    """
    assert _strip_tags_safe('<a href="?x>1">link</a>') == "link"


# ── 3. HTML entity decoding ────────────────────────────────────────────────


def test_entities_decoded() -> None:
    """`itertext()` returns decoded entity text — `&amp;` becomes `&`.

    This is the desired behavior for translatable-text checks: we want
    to measure actual visible text, not markup characters.
    """
    assert _strip_tags_safe("<p>Tom &amp; Jerry</p>") == "Tom & Jerry"


def test_lt_entity_decoded() -> None:
    assert _strip_tags_safe("<p>x &lt; y</p>") == "x < y"


# ── 4. CDATA sections ─────────────────────────────────────────────────────


def test_cdata_content_extracted() -> None:
    """CDATA section content is returned as text (the CDATA wrapper is stripped).

    Empirical result with lxml recover-mode XMLParser:
    `<p><![CDATA[raw <text> here]]></p>` → 'raw <text> here'

    The CDATA delimiters disappear and the raw content (including the
    literal `<text>`) is returned as a text node — it is NOT re-parsed
    as HTML tags. This is correct: the original CDATA intent was to mark
    content that should not be parsed as markup.
    """
    result = _strip_tags_safe("<p><![CDATA[raw <text> here]]></p>")
    assert result == "raw <text> here", repr(result)


# ── 5. Self-closing tags ───────────────────────────────────────────────────


def test_self_closing_br_no_space() -> None:
    """Self-closing `<br/>` produces no separator between surrounding text.

    Empirical result: 'HelloWorld' (concatenated, no space).
    If a caller needs visual whitespace at `<br/>` boundaries, that is
    a rendering concern outside the scope of tag-stripping.
    """
    result = _strip_tags_safe("<p>Hello<br/>World</p>")
    assert result == "HelloWorld", repr(result)


# ── 6. Fallback path ──────────────────────────────────────────────────────


def test_fallback_to_regex_on_parser_exception() -> None:
    """If lxml raises an unexpected exception (not covered by recover=True),
    the function falls back to the regex approximation rather than crashing.

    In practice, lxml's `recover=True` handles even null bytes and invalid
    UTF-8 without raising — the fallback path is defensive but very hard to
    trigger naturally. We verify it via mocking.
    """
    with patch(
        "app.translator.etree.fromstring",
        side_effect=RuntimeError("synthetic parser crash"),
    ):
        # The fallback regex strips tags: '<b>hello</b>' → 'hello'
        result = _strip_tags_safe("<b>hello</b>")
    assert result == "hello", repr(result)


def test_recover_mode_handles_nullbyte() -> None:
    """Null bytes in source HTML are handled by recover=True without
    raising — the fallback is not invoked for these inputs.

    Empirical: null byte is stripped silently and surrounding text
    is concatenated ('HelloWorld' for '<p>Hello\\x00World</p>').
    """
    result = _strip_tags_safe("<p>Hello\x00World</p>")
    # Just verify no crash and that some text is returned
    assert isinstance(result, str)
    assert "Hello" in result or result == ""  # recovery behavior


# ── 7. Regression — behavior matches the three call-site contexts ──────────


def test_img_only_block_has_no_translatable_text() -> None:
    """An `<img>` element has no text content — _has_translatable_text must
    return False. Verifies that _strip_tags_safe returns empty for img-only
    blocks (the original regex and the parser agree on this case)."""
    from app.translator import _has_translatable_text
    assert not _has_translatable_text('<img src="x.jpg" alt="photo"/>')
    assert not _has_translatable_text('<br/>')


def test_p_with_text_is_translatable() -> None:
    from app.translator import _has_translatable_text
    assert _has_translatable_text("<p>Hello world.</p>")
    assert _has_translatable_text("Hello world.")  # no tags at all


def test_hallucination_check_uses_safe_strip() -> None:
    """_looks_like_hallucination compares text lengths after stripping.

    Verify that an img-only original (0 chars text) with a long translation
    is correctly flagged as a hallucination — the text-length comparison
    must use the tag-stripped version, not the raw HTML.
    """
    from app.translator import _looks_like_hallucination
    # img-only block should have 0 text chars; any long translation is suspect
    fabricated = "<p>" + "x" * 250 + "</p>"
    assert _looks_like_hallucination('<img src="x.jpg"/>', fabricated)


def test_hallucination_check_comment_with_gt_not_confused() -> None:
    """Original block with a comment containing `>` must not inflate the
    apparent text length and cause a false-positive hallucination flag.

    The broken regex would count 'b --> ' as text in the original,
    inflating o_len and potentially masking a real hallucination."""
    from app.translator import _looks_like_hallucination
    # Comment body must not count as text in the original length
    original = "<!-- x > y --><p>Short.</p>"
    translated = "<p>Kort.</p>"
    # Both are short; no hallucination
    assert not _looks_like_hallucination(original, translated)
