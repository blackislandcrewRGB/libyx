"""Named character references must not survive into a chapter file.

HTML defines ~2 100 of them, XML defines five, and an XHTML document with no DTD
is the second kind. `&nbsp;` reaches Libyx from both ends — 482 documents across
11 of the 115 library books carry them in the SOURCE (behind a DOCTYPE), and the
MODEL emits them unprompted (measured: 11 chapter files on disk, one book whose
source has none, so the model wrote `30&nbsp;000 dollar` itself).

Either way the chapter file stops parsing as XML, silently: `etree.tostring` on
an Element drops the DOCTYPE that defined the reference, and every on-disk reader
of that chapter — `count_untranslated_blocks`, `resurrect`, Compare's XHTML parse
— skips it without a word. The shipped EPUB is fine (ebooklib resolves them on
write), which is exactly why nobody noticed.

See docs/I18N_INVESTIGATION.md F6.7.
"""

from __future__ import annotations

import re

import pytest
from lxml import etree

import app.batch_marker as batch_marker
from app.translator import (
    _find_paragraphs,
    _inner_html,
    _parse_xhtml,
    _set_inner_html,
    _set_inner_html_recover,
    _try_apply_translation,
    resolve_named_entities,
)

_DOCTYPE = (
    b'<?xml version="1.0" encoding="utf-8"?>\n'
    b'<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
    b'"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">\n'
)


def _chapter(body: str) -> bytes:
    return _DOCTYPE + (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        f"{body}</body></html>"
    ).encode("utf-8")


# ── the pure transform ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a&nbsp;b", "a\xa0b"),
        ("&laquo;&nbsp;Bonjour&nbsp;&raquo;", "«\xa0Bonjour\xa0»"),
        ("30&nbsp;000&nbsp;dollar", "30\xa0000\xa0dollar"),
        ("&mdash;&hellip;&rsquo;&shy;&zwnj;", "—…’\xad‌"),
    ],
)
def test_named_references_become_their_character(raw: str, expected: str) -> None:
    assert resolve_named_entities(raw) == expected


@pytest.mark.parametrize("raw", ["Tom &amp; Jerry", "a &lt; b", "x &gt; y",
                                 "&quot;q&quot;", "&apos;a&apos;"])
def test_the_five_xml_defined_names_are_left_alone(raw: str) -> None:
    """`&amp;` is the escape for a literal ampersand — resolving it would break
    the very document it appears in."""
    assert resolve_named_entities(raw) == raw


@pytest.mark.parametrize("raw", ["&notareal;", "&#160;", "&#xA0;", "a & b",
                                 "", "no ampersand here"])
def test_everything_else_is_passed_through(raw: str) -> None:
    """Numeric references are already legal XML; an unknown name is the
    author's text and mangling it would be worse than passing it on."""
    assert resolve_named_entities(raw) == raw


def test_a_non_utf8_declaration_is_refused_rather_than_corrupted() -> None:
    """The substitution injects UTF-8 bytes, so a document declaring another
    encoding is left exactly as it was."""
    from app.translator import _resolve_named_entities_bytes

    latin = b'<?xml version="1.0" encoding="iso-8859-1"?><p>a&nbsp;b</p>'
    assert _resolve_named_entities_bytes(latin) == latin
    utf8 = b'<?xml version="1.0" encoding="utf-8"?><p>a&nbsp;b</p>'
    assert "\xa0" in _resolve_named_entities_bytes(utf8).decode("utf-8")


# ── the source side ──────────────────────────────────────────────────────────


def test_source_entities_never_reach_the_block_payload() -> None:
    """lxml keeps an undefined entity as an `_Entity` node, so the payload used
    to read `Il a dit&nbsp;:` — six characters of tokens for one space, which
    the length guards then counted as six characters of prose."""
    root = _parse_xhtml(_chapter(
        '<p>Il a dit&nbsp;: &laquo;&nbsp;Bonjour&nbsp;&raquo; &mdash; fin</p>'))
    payload = _inner_html(_find_paragraphs(root)[0])
    assert "&nbsp;" not in payload
    assert "&mdash;" not in payload
    assert payload == "Il a dit\xa0: «\xa0Bonjour\xa0» — fin"


def test_an_untranslated_source_block_serialises_as_valid_xml() -> None:
    """`etree.tostring` on an Element drops the DOCTYPE that defined the
    reference, so a block nobody translated shipped a dangling one."""
    root = _parse_xhtml(_chapter("<p>a&nbsp;b</p>"))
    out = etree.tostring(root, encoding="unicode", method="xml")
    assert "&nbsp;" not in out
    etree.fromstring(out.encode("utf-8"))  # must not raise


def test_the_batch_path_resolves_them_too() -> None:
    _els, marked, _root = batch_marker.extract_chapter_markers(
        _chapter("<p>Il a dit&nbsp;: fin</p>"))
    assert "&nbsp;" not in marked
    assert "\xa0" in marked


# ── the model side ───────────────────────────────────────────────────────────


def _fresh_block() -> etree._Element:
    return etree.fromstring('<p xmlns="http://www.w3.org/1999/xhtml">x</p>')


def test_model_emitted_entity_applies_at_the_strict_level() -> None:
    """Before: the strict parse failed on it, `_fix_loose_ampersands` left it
    alone (it looks like a valid entity), and recover-mode kept it as an
    `_Entity` node whose tail satisfied the text-mass guard."""
    elem = _fresh_block()
    ok, level = _try_apply_translation(elem, "Han sa&nbsp;: 30&nbsp;000 kronor",
                                       block_id=0)
    assert (ok, level) == (True, "strict")
    assert elem.text == "Han sa\xa0: 30\xa0000 kronor"
    assert not len(elem), "the entity became a child node instead of text"


def test_the_written_chapter_parses_as_xml() -> None:
    doc = etree.fromstring(
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>x</p></body></html>')
    para = doc.find(".//{http://www.w3.org/1999/xhtml}p")
    assert _try_apply_translation(para, "a&nbsp;b&hellip;c", block_id=0)[0]
    written = etree.tostring(doc, encoding="unicode", method="xml")
    assert "&nbsp;" not in written and "&hellip;" not in written
    etree.fromstring(written.encode("utf-8"))  # must not raise


def test_both_inner_html_setters_resolve() -> None:
    for setter in (_set_inner_html, _set_inner_html_recover):
        elem = _fresh_block()
        assert setter(elem, "a&nbsp;<em>b&mdash;c</em>"), setter.__name__
        assert "\xa0" in (elem.text or ""), setter.__name__
        assert "—" in "".join(elem.itertext()), setter.__name__


def test_a_model_ampersand_still_reaches_the_amp_fix() -> None:
    """Resolution must not shadow `_fix_loose_ampersands`: a bare `&` is still
    the model's most common malformation and still has to be repaired."""
    elem = _fresh_block()
    ok, level = _try_apply_translation(elem, "Tom & Jerry", block_id=0)
    assert (ok, level) == (True, "amp-fix")
    assert elem.text == "Tom & Jerry"


def test_real_world_shape_from_the_library() -> None:
    """The shape a model wrote into a real book (the words are ours), whose
    source carried no entity at all (docs/I18N_INVESTIGATION.md F6.7b)."""
    root = _parse_xhtml(_chapter("<p>placeholder</p>"))
    para = _find_paragraphs(root)[0]
    assert _try_apply_translation(
        para,
        "Föreningen hade köpt en båt, värderad till mer än 30&nbsp;000 dollar, "
        "för 3&nbsp;500 på loppis.",
        block_id=0,
    )[0]
    written = etree.tostring(root, encoding="unicode", method="xml")
    assert "&nbsp;" not in written
    assert re.search(r"30\xa0000 dollar", written)
    etree.fromstring(written.encode("utf-8"))
