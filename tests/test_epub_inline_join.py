"""`_item_to_text` joins inline markup without inventing a space.

The renderer used to be `" ".join(el.itertext())`, which put a space at every
child-element boundary — so an element wrapping part of a word split that word.
MEASURED over 93 books (docs/GLOSSARY_ZERO_COUNTS_INVESTIGATION.md §6): 42.3 % of
leaf blocks rendered differently under the correct join, and the three dominant
shapes were all mid-word — a drop cap, an accent in its own span, a ligature in
its own span.

`Candrakīrti` is the case that found it: *The Vanishing Self* prints the name 41
times, the extraction stored it correctly, and the counter read zero, because the
text said `Candrak ī rti`.

The tests below pin BOTH halves. A `"".join` would pass every repair test here
and fail `test_a_line_break_still_separates`, which is the whole reason this is a
tag-aware walk rather than a one-character change.
"""
from __future__ import annotations

import pytest
from lxml import etree

from app.epub import _TEXT_BLOCK_TAGS, _TEXT_BREAK_TAGS, _text_with_breaks


def render(markup: str) -> str:
    return _text_with_breaks(etree.fromstring(markup, etree.HTMLParser()))


# ─── the repairs ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("markup,expected", [
    # an accent in its own span — the case that found the bug
    ('<p>a note upon Candrak<span class="accent">ī</span>rti and Hume</p>',
     "a note upon Candrakīrti and Hume"),
    # a drop cap
    ('<p><span class="dropcap">T</span>he house was quiet</p>',
     "The house was quiet"),
    # a ligature in its own span
    ('<p>o<span class="lig">ff</span>icer</p>', "officer"),
    # italics ending a word, punctuation outside them
    ('<p>with <em>Finis Est</em>, and</p>', "with Finis Est, and"),
    # a link followed by its sentence's full stop
    ('<p>See <a href="#x">www.example.com</a>.</p>', "See www.example.com."),
    # nested inline markup
    ('<p>a<b>b<i>c</i>d</b>e</p>', "abcde"),
])
def test_inline_markup_does_not_split_a_word(markup, expected):
    assert render(markup) == expected


# ─── the separations that must survive ───────────────────────────────────────

def test_a_line_break_still_separates():
    """`<em>Rumour Born</em><br/>Fisher (b.?)` is a real line in *Orchards of the
    Moon*. A plain `"".join` renders it `BornFisher`, which is why the join is
    tag-aware."""
    assert render('<p><em>Rumour Born</em><br/>Fisher (b.?)</p>') == \
        "Rumour Born Fisher (b.?)"


@pytest.mark.parametrize("markup,expected", [
    ('<div><p>one</p><p>two</p></div>', "one two"),
    ('<blockquote><p>one</p><p>two</p></blockquote>', "one two"),
    ('<ul><li>one</li><li>two</li></ul>', "one two"),
    ('<table><tr><td>one</td><td>two</td></tr></table>', "one two"),
    ('<div>loose<hr/>text</div>', "loose text"),
])
def test_a_block_boundary_still_separates(markup, expected):
    assert render(markup) == expected


def test_existing_whitespace_is_collapsed_not_doubled():
    assert render('<p>a <em>b</em>  c\n  d</p>') == "a b c d"


def test_a_comment_is_skipped_but_its_tail_is_kept():
    assert render('<p>before<!-- note -->after</p>') == "beforeafter"


def test_text_before_and_after_a_block_child_both_survive():
    assert render('<div>head<p>middle</p>tail</div>') == "head middle tail"


# ─── the invariant the fix must not touch ────────────────────────────────────

def test_the_break_set_extends_the_block_set_rather_than_replacing_it():
    """Two different questions. `_TEXT_BLOCK_TAGS` decides where a LINE ends, and
    those newlines feed `select_representative_samples`; `_TEXT_BREAK_TAGS`
    decides where a SPACE goes. Widening the first to fix the second would
    silently re-shape glossary sampling — MEASURED line-count delta over the
    93-book library after this change: 0."""
    assert _TEXT_BLOCK_TAGS < _TEXT_BREAK_TAGS
    assert "br" in _TEXT_BREAK_TAGS and "br" not in _TEXT_BLOCK_TAGS


def test_a_block_element_is_not_promoted_to_a_line_by_this_change():
    from app.epub import _item_to_text

    class _Item:
        def get_content(self):
            return (b"<html><body><div>loose</div>"
                    b"<p>one <span>tw</span>o</p><p>three</p></body></html>")

    # Two <p> lines. The <div> is a break for spacing but not a line of its own,
    # exactly as before; the loss guard is what decides whether its text is kept.
    out = _item_to_text(_Item())
    assert "two" in out          # the span no longer splits the word
    assert out.count("\n") in (0, 1)


def test_markup_that_omits_the_space_is_reproduced_rather_than_repaired():
    """The known limit, measured rather than discovered later.

    `Nora<a id="page266"/>Lindell` is a real line in *The Call of the Strange*,
    and `dandled</em>him` one in *The History of Mr Pardew*: the EPUB's own markup
    has no whitespace there, so a browser renders one word too. The old
    space-join papered over it by accident.

    MEASURED over 93 books: 8 tokens merge this way against ~3 500 words repaired.
    Inventing a space back would mean guessing which empty anchors and which
    inline-tag boundaries stand for one — and the same markers sit MID-WORD
    elsewhere, where a guess would re-break what this fix repaired."""
    assert render('<p>Nora<a id="page266"/>Lindell, for his advice</p>') == \
        "NoraLindell, for his advice"
    assert render('<p>I’ve <em>dandled</em>him.</p>') == "I’ve dandledhim."


def test_an_empty_or_unparseable_item_still_yields_nothing():
    class _Empty:
        def get_content(self):
            return b""

    from app.epub import _item_to_text
    assert _item_to_text(_Empty()) == ""
