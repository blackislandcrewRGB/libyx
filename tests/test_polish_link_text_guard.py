"""The invisible one: polish drops a footnote marker's visible text.

`<a href="…#ch01e53">53</a>` comes back as `<a href="…#ch01e53"></a>`, or the
element is gone entirely. Either way the number has vanished from the page and
every structural check still passes — the block count is right, the block is
not empty, the XML is valid, and a tag multiset either sees the anchor as
present or as one dropped tag among the hundreds a legitimate rewrite drops.

Calibrated over 26 862 rewritten blocks in 31 books before being switched on:
321 blocks in 5 books (1.20 %), 319 anchors removed outright and 2 emptied in
place. Every distinct shape inspected — 290 numeric endnote markers, 23
cross-references, 6 visible URLs — with no legitimate class among them.
See docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md §8.

No LLM calls.
"""

import pytest

from app.translator import _links_with_text, _lost_link_text

NOTE = '<a href="../Text/Notes.xhtml#ch01e53" id="ch01en53">53</a>'
NOTE_EMPTY = '<a href="../Text/Notes.xhtml#ch01e53" id="ch01en53"></a>'


def test_emptied_marker_is_caught():
    """The shape that keeps the anchor and loses the number."""
    before = f'"Jag är Peggy!"{NOTE} Att Mason skulle visa sig ha…'
    after = f'"Jag är Peggy!"{NOTE_EMPTY} Att hon skulle visa sig ha…'
    assert _lost_link_text(before, after) == ["../Text/Notes.xhtml#ch01e53"]


def test_removed_marker_is_caught():
    """The commoner shape: the whole element is gone. 319 of the 321."""
    before = f"LaVeys kombination var oemotståndlig.{NOTE}"
    after = "LaVeys kombination var helt oemotståndlig."
    assert _lost_link_text(before, after) == ["../Text/Notes.xhtml#ch01e53"]


def test_a_retypeset_marker_is_not_a_loss():
    """The destination is what a rewrite may not change; the marker's own
    typography is fair game. Superscripting it, or moving it inside the
    sentence, must not cost a rescue call.
    """
    before = f"En mening.{NOTE}"
    after = ('En omskriven mening.<sup>'
             '<a href="../Text/Notes.xhtml#ch01e53" id="ch01en53">53</a></sup>')
    assert _lost_link_text(before, after) == []


def test_multiple_markers_are_counted_per_destination():
    """Three notes on one paragraph, one dropped — the other two must not mask
    it, and the one that went must be named."""
    a = '<a href="#n1">67</a>'
    b = '<a href="#n2">68</a>'
    c = '<a href="#n3">69</a>'
    before = f"En förklaring{a} till bokens{b} popularitet{c}."
    after = f"En förklaring{a} till bokens genomslag{c}."
    assert _lost_link_text(before, after) == ["#n2"]


def test_two_anchors_to_the_same_target_are_counted_not_deduped():
    before = '<a href="#x">1</a> och <a href="#x">2</a>'
    assert _lost_link_text(before, '<a href="#x">1</a>') == ["#x"]
    assert _lost_link_text(before, before) == []


def test_blocks_without_links_are_free():
    """The hot path: almost every block has no anchors at all, and must not
    pay for a parse of the polished side to find that out."""
    assert _lost_link_text("Ren prosa utan länkar.", "Omskriven prosa.") == []
    assert _lost_link_text("", "") == []
    assert _lost_link_text("<em>bara emfas</em>", "<i>bara emfas</i>") == []


def test_an_anchor_that_never_had_text_is_not_a_loss():
    """Page-break and footnote-TARGET anchors are empty by construction. They
    are a real loss too, but they are re-insertable without a model, so they
    are not this guard's business — see §8 and the anchor-restore work.
    """
    assert _lost_link_text('<a id="page10"></a>Text.', "Text omskriven.") == []


def test_id_only_anchors_are_keyed_on_id():
    before = '<a id="ref9">9</a> i marginalen'
    assert _lost_link_text(before, "i marginalen") == ["ref9"]


@pytest.mark.parametrize("html", [
    '<a href="#x">1</a',                       # truncated tag
    '<a href="#x">1</a> <b>unclosed',          # unbalanced
    "<a>",                                     # no destination at all
])
def test_malformed_input_never_raises(html):
    assert isinstance(_lost_link_text(html, "text"), list)
    assert isinstance(_links_with_text(html), dict)
