"""One malformed block in a model reply must not fail a paid batch book.

D-723, docs/BATCH_FINALIZE_USER_REPORT_INVESTIGATION.md. A user's bug report
showed two batch books failing at finalize with `ValueError: Invalid tag name
':'`. The model had returned a block carrying `<:>`; `XMLParser(recover=True)`
keeps an unbound prefix as the literal tag string, and `etree.QName()` raises
on it. The raise came out of `_lost_link_text` inside `reinsert_translations`
and took the whole job with it, after every request had been paid for.

Two layers, pinned separately:

1. `app.xml_names.local_name` never raises, and the checks that read model
   output use it (root cause).
2. `reinsert_translations` routes a block whose check raises to rescue
   instead of failing the chapter (so the next unforeseen shape cannot do it
   again).

No LLM calls.
"""
from __future__ import annotations

import pathlib
import re

import pytest
from lxml import etree

import app.batch_marker as batch_marker
from app.batch_marker import extract_chapter_markers, reinsert_translations
from app.translator import (
    _emphasis_elements,
    _empty_anchors,
    _links_with_text,
    _lost_link_text,
    _parse_fragment_lenient,
)
from app.xml_names import local_name

REPO = pathlib.Path(__file__).resolve().parents[1]

# Shapes a recovering parse keeps as illegal tag strings. The first is the
# report's own.
_MALFORMED = [
    '<p>x <:>y</p>',
    '<p>see <a href="#n1">1</a> and <:x>foo</:x></p>',
    '<p>a <a:b href="#x">t</a:b></p>',
]


def test_the_recovering_parser_really_keeps_illegal_tags():
    # The premise. If lxml ever stops doing this the rest of the file is moot,
    # and this is what should say so.
    tags = {e.tag for s in _MALFORMED for e in _parse_fragment_lenient(s).iter()}
    assert {":", ":x", "a:b"} <= tags
    for tag in (":", ":x", "a:b"):
        with pytest.raises(ValueError):
            etree.QName(tag)


@pytest.mark.parametrize("tag, want", [
    ("p", "p"),
    ("{http://www.w3.org/1999/xhtml}em", "em"),
    (":", ""),
    (":x", ""),
    ("a:b", ""),       # unbound prefix: garbage, NOT <b> (bold)
])
def test_local_name(tag, want):
    class El:  # the helper only reads `.tag`
        pass
    el = El()
    el.tag = tag
    assert local_name(el) == want


def test_local_name_of_a_comment_is_empty():
    root = etree.fromstring("<p><!-- c --></p>")
    assert local_name(root[0]) == ""


@pytest.mark.parametrize("html", _MALFORMED)
def test_the_checks_that_read_model_output_do_not_raise(html):
    _links_with_text(html)
    _emphasis_elements(html)
    _empty_anchors(html)
    _lost_link_text('<p>x <a href="#n1">1</a></p>', html)


def test_a_real_link_beside_garbage_is_still_counted():
    assert _links_with_text(_MALFORMED[1]) == {"#n1": 1}
    # …and a dropped one beside garbage is still caught.
    assert _lost_link_text('<p>x <a href="#n1">1</a></p>', _MALFORMED[0]) == ["#n1"]


def test_no_qname_left_at_the_sites_that_read_model_output():
    # The six call sites in translator.py plus the three sibling modules that
    # walk recovering-parser trees. A new `etree.QName(el).localname` in these
    # files is how the crash comes back.
    for rel in ("app/translator.py", "app/fidelity.py", "app/typography.py",
                "app/translation_markup.py"):
        src = (REPO / rel).read_text(encoding="utf-8")
        assert not re.search(r"etree\.QName\([a-z_]+\)\.localname", src), rel


_CHAPTER = (
    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    '<p>First paragraph, with a note <a href="#n1">1</a>.</p>'
    "<p>Second paragraph.</p>"
    "</body></html>"
)


def test_a_malformed_block_does_not_fail_the_chapter():
    elements, _marked, root = extract_chapter_markers(_CHAPTER.encode("utf-8"))
    copy, _new, missing = reinsert_translations(
        root, elements,
        {0: 'Första stycket, med en not <a href="#n1">1</a> <:>.', 1: "Andra stycket."},
        chapter="c1",
    )
    out = etree.tostring(copy, encoding="unicode")
    assert "Andra stycket." in out      # the rest of the chapter is applied
    assert 1 not in missing


def test_a_check_that_raises_sends_its_block_to_rescue(monkeypatch):
    # B2: whatever the next unforeseen shape is, it costs one block's retry,
    # never the book.
    def boom(*_a, **_k):
        raise ValueError("Invalid tag name ':'")
    monkeypatch.setattr(batch_marker, "_lost_link_text", boom)
    elements, _marked, root = extract_chapter_markers(_CHAPTER.encode("utf-8"))
    copy, _new, missing = reinsert_translations(
        root, elements, {0: "Första.", 1: "Andra."}, chapter="c1",
    )
    assert missing == [0, 1]            # both routed to rescue, nothing raised
    assert etree.tostring(copy, encoding="unicode")


def test_region_refusal_has_its_own_message():
    ts = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
    body = ts[ts.index("function categorizeError("):]
    i_region = body.index('"user location is not supported"')
    i_auth = body.index('"authenticationerror"')
    assert i_region < i_auth
    assert 't("error.provider.regionUnsupported")' in body[i_region:i_auth]
    en = (REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8")
    assert '"error.provider.regionUnsupported"' in en
