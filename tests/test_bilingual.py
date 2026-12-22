"""Unit tests for app/bilingual.py — bilingual EPUB chapter expansion.

Covers:
  - apply_bilingual_expansion inserts sibling elements in correct order
  - class attributes are applied correctly to translated and original elements
  - CSS <link> is injected into <head> and is idempotent
  - EPYX-UNTRANSLATED blocks receive libyx-original class but are not duplicated
  - Block count mismatch triggers assertion error
  - Non-translatable chapters (no <p> blocks) pass through unchanged
  - _add_class preserves existing classes and avoids duplicates
  - css_href_for_chapter computes correct relative paths
"""

from __future__ import annotations

import pytest
from lxml import etree

from app.bilingual import (
    BILINGUAL_CSS,
    CSS_FILE_NAME,
    _add_class,
    _inject_css_link,
    apply_bilingual_expansion,
    css_href_for_chapter,
    make_bilingual_css_item,
)


# ── helpers ──────────────────────────────────────────────────────────────────

_NS = "http://www.w3.org/1999/xhtml"


def _xhtml(body_content: str) -> bytes:
    return (
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<html xmlns="{_NS}">'
        f'<head><title>Test</title></head>'
        f'<body>{body_content}</body>'
        f'</html>'
    ).encode("utf-8")


def _parse(xhtml: bytes) -> etree._Element:
    return etree.fromstring(xhtml)


def _blocks(root: etree._Element) -> list[etree._Element]:
    ns = {"x": _NS}
    return root.xpath("//x:p | //x:h1 | //x:h2", namespaces=ns)


# ── _add_class ────────────────────────────────────────────────────────────────

def test_add_class_no_existing():
    assert _add_class(None, "foo") == "foo"


def test_add_class_with_existing():
    assert _add_class("bar", "foo") == "bar foo"


def test_add_class_no_duplicate():
    assert _add_class("foo bar", "foo") == "foo bar"


def test_add_class_empty_string():
    assert _add_class("", "foo") == "foo"


# ── css_href_for_chapter ──────────────────────────────────────────────────────

def test_css_href_root_level():
    href = css_href_for_chapter("chapter01.xhtml")
    assert href == CSS_FILE_NAME


def test_css_href_one_level_deep():
    href = css_href_for_chapter("Text/chapter01.xhtml")
    assert href == f"../{CSS_FILE_NAME}"


def test_css_href_two_levels_deep():
    href = css_href_for_chapter("EPUB/Text/chapter01.xhtml")
    assert href == f"../../{CSS_FILE_NAME}"


def test_css_href_always_forward_slash():
    """EPUB hrefs must be "/"-separated regardless of host OS. The function
    uses posixpath, so nested paths never produce Windows backslashes."""
    for nested in ("Text/chapter01.xhtml", "EPUB/Text/chapter01.xhtml",
                   "OEBPS/xhtml/part1/chapter01.xhtml"):
        href = css_href_for_chapter(nested)
        assert "\\" not in href
        assert href == "../" * nested.count("/") + CSS_FILE_NAME


# ── make_bilingual_css_item ───────────────────────────────────────────────────

def test_make_bilingual_css_item():
    item = make_bilingual_css_item()
    assert item.file_name == CSS_FILE_NAME
    assert item.media_type == "text/css"
    assert BILINGUAL_CSS.encode("utf-8") == item.content


def test_bilingual_css_emphasis_regression():
    """CSS must not flatten author emphasis inside .libyx-original blocks.

    Regression: font-style:italic on .libyx-original made <i>/<em> children
    visually indistinguishable from the surrounding grey block.  Fix restores
    italic to children via explicit descendant rules while keeping the block
    itself normal-style.
    """
    assert "font-style: italic" not in BILINGUAL_CSS.split(".libyx-original {")[1].split("}")[0], (
        ".libyx-original block must not set font-style: italic"
    )
    assert ".libyx-original i," in BILINGUAL_CSS, (
        "CSS must contain .libyx-original i descendant rule"
    )
    assert ".libyx-original em {" in BILINGUAL_CSS, (
        "CSS must contain .libyx-original em descendant rule"
    )
    assert "font-style: italic" in BILINGUAL_CSS.split(".libyx-original i,")[1], (
        "descendant i/em rule must set font-style: italic"
    )


# ── _inject_css_link ─────────────────────────────────────────────────────────

def test_inject_css_link_adds_link():
    root = _parse(_xhtml("<p>text</p>"))
    _inject_css_link(root, "../styles/test.css")
    ns = {"x": _NS}
    links = root.xpath("//x:link[@rel='stylesheet']", namespaces=ns)
    assert len(links) == 1
    assert links[0].get("href") == "../styles/test.css"


def test_inject_css_link_idempotent():
    root = _parse(_xhtml("<p>text</p>"))
    _inject_css_link(root, "../styles/test.css")
    _inject_css_link(root, "../styles/test.css")
    ns = {"x": _NS}
    links = root.xpath("//x:link[@rel='stylesheet']", namespaces=ns)
    # Should still be exactly one libyx-bilingual link
    bilingual_links = [l for l in links if l.get("href") == "../styles/test.css"]
    assert len(bilingual_links) == 1


# ── apply_bilingual_expansion — basic ────────────────────────────────────────

def test_expansion_translation_first_default():
    source = _xhtml("<p>Hello world.</p>")
    translated = _xhtml("<p>Hej världen.</p>")

    result = apply_bilingual_expansion(source, translated)
    root = _parse(result)
    ns = {"x": _NS}
    paras = root.xpath("//x:p", namespaces=ns)

    assert len(paras) == 2
    # translation_first: translated element comes first, original after
    assert "libyx-translation" in (paras[0].get("class") or "")
    assert "libyx-original"    in (paras[1].get("class") or "")
    assert paras[0].text == "Hej världen."
    assert paras[1].text == "Hello world."


def test_expansion_original_first():
    source = _xhtml("<p>Hello world.</p>")
    translated = _xhtml("<p>Hej världen.</p>")

    result = apply_bilingual_expansion(source, translated, order="original_first")
    root = _parse(result)
    ns = {"x": _NS}
    paras = root.xpath("//x:p", namespaces=ns)

    assert len(paras) == 2
    assert "libyx-original"    in (paras[0].get("class") or "")
    assert "libyx-translation" in (paras[1].get("class") or "")
    assert paras[0].text == "Hello world."
    assert paras[1].text == "Hej världen."


def test_expansion_multiple_blocks():
    source     = _xhtml("<p>First.</p><p>Second.</p>")
    translated = _xhtml("<p>Första.</p><p>Andra.</p>")

    result = apply_bilingual_expansion(source, translated)
    root = _parse(result)
    ns = {"x": _NS}
    paras = root.xpath("//x:p", namespaces=ns)

    assert len(paras) == 4
    assert paras[0].text == "Första."
    assert paras[1].text == "First."
    assert paras[2].text == "Andra."
    assert paras[3].text == "Second."


def test_expansion_preserves_heading_tag():
    source     = _xhtml("<h1>Chapter One</h1><p>Text.</p>")
    translated = _xhtml("<h1>Kapitel Ett</h1><p>Text på svenska.</p>")

    result = apply_bilingual_expansion(source, translated)
    root = _parse(result)
    ns = {"x": _NS}
    h1s = root.xpath("//x:h1", namespaces=ns)
    ps  = root.xpath("//x:p",  namespaces=ns)

    assert len(h1s) == 2
    assert len(ps)  == 2


def test_expansion_css_link_in_head():
    source     = _xhtml("<p>Hello.</p>")
    translated = _xhtml("<p>Hej.</p>")
    css_href   = "../libyx-bilingual.css"

    result = apply_bilingual_expansion(source, translated, css_href=css_href)
    root = _parse(result)
    ns = {"x": _NS}
    links = root.xpath(f"//x:link[@href='{css_href}']", namespaces=ns)
    assert len(links) == 1


# ── EPYX-UNTRANSLATED handling ────────────────────────────────────────────────

def test_epyx_untranslated_not_duplicated():
    source = _xhtml("<p>Hello world.</p>")
    translated = _xhtml('<p data-epyx-untranslated="true">Hello world.</p>')

    result = apply_bilingual_expansion(source, translated)
    root = _parse(result)
    ns = {"x": _NS}
    paras = root.xpath("//x:p", namespaces=ns)

    # Should be exactly ONE paragraph (not duplicated)
    assert len(paras) == 1
    # Should carry libyx-original class to signal untranslated state
    assert "libyx-original" in (paras[0].get("class") or "")
    # libyx-translation class should NOT be on the untranslated block
    assert "libyx-translation" not in (paras[0].get("class") or "")


def test_epyx_untranslated_mixed_with_translated():
    source     = _xhtml("<p>Hello.</p><p>World.</p>")
    translated = _xhtml(
        '<p data-epyx-untranslated="true">Hello.</p><p>Världen.</p>'
    )

    result = apply_bilingual_expansion(source, translated)
    root = _parse(result)
    ns = {"x": _NS}
    paras = root.xpath("//x:p", namespaces=ns)

    # Block 0: untranslated → 1 element (libyx-original); block 1: translated → 2 elements
    assert len(paras) == 3
    assert "libyx-original" in (paras[0].get("class") or "")
    # block 1 translation
    assert "libyx-translation" in (paras[1].get("class") or "")
    assert paras[1].text == "Världen."
    # block 1 original
    assert "libyx-original" in (paras[2].get("class") or "")
    assert paras[2].text == "World."


# ── Block count mismatch ──────────────────────────────────────────────────────

def test_block_count_mismatch_returns_monolingual():
    """Block count mismatch must return the translated XHTML unchanged, not raise.

    The previous assert-then-log pattern had an inverted contract: the log said
    "returning monolingual translation" but the assert crashed the caller. Fixed
    in bilingual.py to do an explicit return instead.
    """
    source     = _xhtml("<p>One.</p><p>Two.</p>")
    translated = _xhtml("<p>Ett.</p>")  # one block missing

    result = apply_bilingual_expansion(source, translated)
    # Must get the translated (monolingual) xhtml back — not an exception
    assert result is not None
    root = _parse(result)
    ns = {"x": _NS}
    paras = root.xpath("//x:p", namespaces=ns)
    # Only the translated block should be present (no bilingual duplication)
    assert len(paras) == 1
    assert paras[0].text == "Ett."
    # No libyx-original or libyx-translation classes — expansion did not run
    classes = paras[0].get("class") or ""
    assert "libyx-original" not in classes
    assert "libyx-translation" not in classes


# ── Pass-through for chapters with no blocks ──────────────────────────────────

def test_no_blocks_returns_translated_unchanged():
    source     = _xhtml("<div><img src='cover.jpg'/></div>")
    translated = _xhtml("<div><img src='cover.jpg'/></div>")

    result = apply_bilingual_expansion(source, translated)
    # No blocks means no expansion; result should be the translated xhtml
    root = _parse(result)
    ns = {"x": _NS}
    paras = root.xpath("//x:p", namespaces=ns)
    assert len(paras) == 0


# ── Inline markup preserved ───────────────────────────────────────────────────

def test_inline_markup_preserved_in_translation():
    source     = _xhtml("<p>She said <em>hello</em>.</p>")
    translated = _xhtml("<p>Hon sa <em>hej</em>.</p>")

    result = apply_bilingual_expansion(source, translated)
    root = _parse(result)
    ns = {"x": _NS}
    paras = root.xpath("//x:p", namespaces=ns)

    assert len(paras) == 2
    # The translated paragraph should still contain the <em> child
    trans_para = next(p for p in paras if "libyx-translation" in (p.get("class") or ""))
    em = trans_para.xpath("x:em", namespaces=ns)
    assert len(em) == 1
    assert em[0].text == "hej"


# ── Existing class preservation ───────────────────────────────────────────────

def test_existing_class_preserved():
    source     = _xhtml('<p class="indent">Hello.</p>')
    translated = _xhtml('<p class="indent">Hej.</p>')

    result = apply_bilingual_expansion(source, translated)
    root = _parse(result)
    ns = {"x": _NS}
    paras = root.xpath("//x:p", namespaces=ns)

    for p in paras:
        classes = (p.get("class") or "").split()
        assert "indent" in classes
