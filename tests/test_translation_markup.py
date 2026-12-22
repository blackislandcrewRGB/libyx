"""Markup the model invented is detected, never repaired.

`<är/>` is well-formed XML — a legal element name — so
`app.storage.save_chapter_xhtml` cannot see it and says so. This is the other
half: the source document's own vocabulary plus a specification allowlist, and
anything failing both is an invented name.

`[measured 2026-09-09, all 3 183 saved chapters in 85 work directories]`:
**0 false positives**, and the one known book flagged with its 96 occurrences.
The names that appear in a translated chapter and not in its source are
otherwise ordinary inline XHTML the translator adds — `em` (74 occurrences in
5 books), `span` (18 in 3), `strong`, `b`, `q`, `i` — which is why the
allowlist matters and why the guess that SVG and MathML would be the risk was
wrong.
"""
from __future__ import annotations

from app.translation_markup import KNOWN_ELEMENTS, unknown_element_names

SOURCE = (b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
          b"<p>Summer is almost over.</p></body></html>")


def test_the_measured_corruption_is_flagged():
    """`<h2>F<örnyelsens/><äsong/></h2>` — the real shape, from one book."""
    translated = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<h2>F<örnyelsens/><äsong/></h2></body></html>").encode("utf-8")
    found = unknown_element_names(translated, SOURCE)
    assert set(found) == {"örnyelsens", "äsong"}


def test_inline_markup_the_translator_adds_is_not_flagged():
    """The measured false-positive risk, and it is the plainest markup there is.

    A translator that emphasises a word writes `<em>`; the source chapter may
    never have used one. 74 occurrences across 5 books — every one of them
    correct, and every one of them a false positive for a detector that only
    compared against the source.
    """
    translated = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<p>Sommaren är <em>nästan</em> <strong>slut</strong>.</p>"
        "</body></html>").encode("utf-8")
    assert unknown_element_names(translated, SOURCE) == {}


def test_a_name_the_source_already_used_is_the_publishers_business():
    """The first clause. Exotic-but-real markup passes without an allowlist entry."""
    source = (b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
              b"<custom-thing>x</custom-thing></body></html>")
    translated = (b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                  b"<custom-thing>y</custom-thing></body></html>")
    assert unknown_element_names(translated, source) == {}


def test_svg_and_mathml_are_known():
    """Named because the brief predicted these would be the false positives.

    They were not — they never appeared as new names at all — but they are in
    the vocabulary so that a book which does embed them stays quiet.
    """
    for name in ("svg", "path", "math", "mi", "mrow", "foreignObject"):
        assert name in KNOWN_ELEMENTS


def test_a_chapter_that_does_not_parse_is_still_examined():
    """`recover=True` on purpose: the worst input is the one worth asking about."""
    translated = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<p>a &nbsp; b <är/></p></body></html>").encode("utf-8")
    assert "är" in unknown_element_names(translated, SOURCE)
