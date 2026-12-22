"""Empty navigation anchors are put back without asking a model.

`<a id="page129"/>` and `<span epub:type="pagebreak" id="page_49"/>` carry no
text, so no content guard can see them go, and re-polishing drops them again.
Translate takes essentially all of them — 338 in one book, 4 survivors, and
those four are in chapters it never touched (§3c). They are also the one loss
that needs no model: the element is empty, so restoring it is a copy.

Placement is deliberately coarse — the paragraph, not the offset inside it.
11 499 of the 18 520 anchors in this library sit mid-paragraph, in a paragraph
that has been rewritten, and there is no honest way to recover a character
offset from a rewrite. What is recoverable exactly is which paragraph an anchor
belonged to, which is the granularity a reader navigates at.

No LLM calls.
"""

import pytest

from app.translator import _empty_anchors, restore_missing_anchors

PAGE = '<a id="page10"></a>'
BREAK = ('<span aria-label=" page 49. " epub:type="pagebreak" id="page_49" '
         'role="doc-pagebreak"></span>')


def test_a_dropped_anchor_comes_back():
    before = f"Halvard gav sig av mot Norrfjäll, {PAGE}en ödemark."
    after = "Halvard skulle ge sig av mot Norrfjäll, en ödemark."
    out = restore_missing_anchors(before, after)
    assert 'id="page10"' in out
    assert out.endswith(after), "the prose must be untouched"


def test_the_paragraph_is_preserved_even_though_the_offset_is_not():
    """The guarantee is 'never in the wrong paragraph', not 'same character
    offset'. A mid-paragraph anchor returns at the head of its own block."""
    before = f"Första meningen. {PAGE}Andra meningen."
    after = "En helt omskriven mening, och sedan en till."
    out = restore_missing_anchors(before, after)
    assert out == PAGE + after


def test_an_anchor_after_all_the_text_returns_at_the_tail():
    before = f"Sista stycket.{PAGE}"
    after = "Ett omskrivet sista stycke."
    assert restore_missing_anchors(before, after) == after + PAGE


def test_an_anchor_the_model_kept_is_not_duplicated():
    before = f"{PAGE}Text."
    after = f"{PAGE}Omskriven text."
    assert restore_missing_anchors(before, after) == after
    assert after.count('id="page10"') == 1


def test_an_id_reattached_to_a_real_element_counts_as_present():
    """Models sometimes move the id onto a neighbouring element instead of
    keeping the empty one. That is not a loss, and restoring would create a
    duplicate id — invalid XHTML."""
    before = f"{PAGE}Text."
    after = '<span id="page10">Omskriven text.</span>'
    assert restore_missing_anchors(before, after) == after


def test_several_anchors_keep_their_relative_order():
    before = ('<a id="p1"></a>Ett. <a id="p2"></a>Två. '
              '<span id="p3"></span>Tre.')
    out = restore_missing_anchors(before, "Omskrivet.")
    assert out.index('"p1"') < out.index('"p2"') < out.index('"p3"')
    assert out.endswith("Omskrivet.")


# ── ordering against anchors the model kept ─────────────────────────────
#
# 1 623 blocks in this library carry two or more anchors, and the model often
# keeps some and drops others. Putting the dropped ones at the block head
# regardless inverts them against a survivor sitting mid-paragraph — which on
# page anchors reads in the reader as page numbers running backwards. Measured
# before the pin was added: 170 of 1 623 multi-anchor blocks inverted; after: 0
# caused by the restoration (the 3 that remain are blocks where the model
# itself reordered or duplicated the anchors it kept).

def test_a_restored_anchor_lands_after_a_surviving_predecessor():
    before = ('<a id="a1"></a>Första. <span id="pg7"></span>Andra. '
              '<a id="a2"></a>Tredje.')
    # the model kept only the page break, in the middle of its rewrite
    after = 'Helt omskriven text <span id="pg7"></span>med mitten kvar.'
    out = restore_missing_anchors(before, after)
    assert out.index('"a1"') < out.index('"pg7"') < out.index('"a2"'), out


def test_a_restored_anchor_lands_before_a_surviving_successor():
    """The case with no preceding survivor to pin to. Without the second
    direction it would be appended at the tail and end up after the anchor it
    is supposed to precede — 296 before page296, not after."""
    before = 'Text.<a id="p296"></a><span id="page296"></span>'
    after = 'Omskriven text.<span id="page296"></span>'
    out = restore_missing_anchors(before, after)
    assert out.index('"p296"') < out.index('"page296"'), out


def test_a_run_of_restored_anchors_keeps_its_internal_order():
    before = ('<span id="keep"></span>Ett. <a id="r1"></a>Två. '
              '<a id="r2"></a>Tre. <a id="r3"></a>Fyra.')
    after = '<span id="keep"></span>Allt omskrivet.'
    out = restore_missing_anchors(before, after)
    assert (out.index('"keep"') < out.index('"r1"')
            < out.index('"r2"') < out.index('"r3"')), out


def test_restoration_never_introduces_a_duplicate_id():
    """Duplicate ids are invalid XHTML. Verified across the library: 0 blocks
    gain a duplicate the model did not already have."""
    before = '<a id="x"></a>Ett. <a id="y"></a>Två.'
    after = '<a id="x"></a>Omskrivet.'
    out = restore_missing_anchors(before, after)
    assert out.count('id="x"') == 1
    assert out.count('id="y"') == 1


def test_epub3_pagebreak_spans_carry_all_their_attributes_back():
    out = restore_missing_anchors(f"{BREAK}Text.", "Omskriven text.")
    for attr in ('epub:type="pagebreak"', 'id="page_49"',
                 'role="doc-pagebreak"', 'aria-label'):
        assert attr in out, f"lost {attr}"


def test_images_are_never_restored():
    """An invisible anchor moved to the top of a paragraph is harmless; an
    image is not."""
    before = '<img id="fig3" src="fig3.jpg"/>Bildtext.'
    assert restore_missing_anchors(before, "Omskriven bildtext.") == (
        "Omskriven bildtext.")


def test_an_anchor_with_text_is_not_this_helpers_business():
    """A footnote MARKER has text and a position that matters; it belongs to
    _lost_link_text, which rejects the block instead of moving the marker."""
    before = '<a href="#n1" id="ref1">53</a> och sedan.'
    assert restore_missing_anchors(before, "och sedan omskrivet.") == (
        "och sedan omskrivet.")


def test_blocks_without_anchors_are_free():
    plain = "Ren prosa."
    assert restore_missing_anchors("Ren källprosa.", plain) is plain


@pytest.mark.parametrize("html", ['<a id="x">', "<a id=", "<<>>", ""])
def test_malformed_input_never_raises(html):
    assert isinstance(restore_missing_anchors(html, "text"), str)
    assert isinstance(restore_missing_anchors("text", html), str)
    assert isinstance(_empty_anchors(html), list)


def test_restoration_is_idempotent():
    before = f"{PAGE}Text."
    once = restore_missing_anchors(before, "Omskriven text.")
    assert restore_missing_anchors(before, once) == once
