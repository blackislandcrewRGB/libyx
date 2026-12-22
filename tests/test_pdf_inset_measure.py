"""An inset block is set to a measure of its own, and read against the page's it
shreds into one paragraph per line.

`docs/SCIENTIFIC_ARTICLE_INVESTIGATION.md` §7. One paper's abstract is set inside
the body measure — left margin 99.3pt against the body's 71.0, right edge 492
against 527.6 — so **every** line of it ends short of the page's measure, the
weakest paragraph signal fires on each one, and a 1,035-character abstract
arrives as fifteen paragraphs of one line each. That is roughly 5x the calls, and
it is invisible in the output: the text is all there, cut in the wrong places.

What identifies the block's own measure is that it IS a measure. Set text is
exact, so a run of lines ending at the same x within a point of each other is a
setting; a paragraph's last line ends where its sentence happened to stop.
Measured: the abstract page carries 15 lines at x1≈492 against the page's own
527, and the two ordinary body pages beside it carry no second cluster at all.

The block still closes in the right place, and that falls out of the same fact:
an inset block's LAST line ends short of the inset measure too. The abstract and
the keyword list under it, set to the same measure, stay two blocks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_extract import (  # noqa: E402
    INSET_MEASURE_MIN_LINES,
    INSET_MEASURE_TOLERANCE,
    JUSTIFIED_TOLERANCE,
    TextLine,
    Typography,
    _inset_measures,
    _is_short,
    _starts_paragraph,
)

pytest.importorskip("pdfminer", reason="pdfminer.six drives the PDF chain")

# The measured paper: body 71.0 to 527.6, abstract inset to 99.3 to 492.
TYPO = Typography(body_left=71.0, right_edge=527.6, justified=True,
                  indent_x=None, leading=3.0, para_gap=None, body_size=12.0,
                  signals=("measure",), body_font="bookantiqua")


def line(x1: float, *, y1: float = 500.0, x0: float = 99.3,
         text: str = "a line of the abstract") -> TextLine:
    return TextLine(text=text, x0=x0, x1=x1, y0=y1 - 12.0, y1=y1, size=12.0,
                    page=0, base=y1 - 12.0)


ABSTRACT = [line(x, y1=546.9 - 16 * n)
            for n, x in enumerate([492.1, 491.8, 491.8, 491.9, 492.1, 491.9,
                                   492.0, 491.8, 492.1, 491.9])]
BODY = [line(x, x0=71.0, y1=400.0 - 16 * n)
        for n, x in enumerate([527.5, 527.6, 527.4, 527.6, 527.5, 527.6])]


# ── finding the measure ────────────────────────────────────────────────────

def test_an_inset_block_has_a_measure_of_its_own():
    assert _inset_measures(ABSTRACT + BODY, TYPO) == pytest.approx((491.9,), abs=0.3)


def test_an_ordinary_page_has_no_second_measure():
    """The two body pages beside the abstract carry no cluster at all — which is
    what makes this safe to ask of every page."""
    endings = [line(x, x0=71.0, y1=400.0 - 16 * n)
               for n, x in enumerate([527.6, 527.5, 380.2, 527.6, 421.7,
                                      527.5, 298.0, 527.6, 466.1])]
    assert _inset_measures(endings, TYPO) == ()


def test_three_lines_ending_together_at_the_MARGIN_are_not_a_measure():
    """Two lines can end together by chance, and an inset worth rescuing is
    longer than that — when the right edge is all the evidence there is.

    Read at the margin, where it is: three lines that merely end together say
    nothing about being a block. D-462 adds a second, stronger piece of evidence
    from the LEFT, and the test below is the same three lines with it.
    """
    assert INSET_MEASURE_MIN_LINES == 4
    at_margin = [line(x, x0=71.0, y1=546.9 - 16 * n)
                 for n, x in enumerate([492.1, 491.8, 491.8])]
    assert _inset_measures(at_margin + BODY, TYPO) == ()
    assert _inset_measures(ABSTRACT[:4] + BODY, TYPO)


def test_three_lines_that_are_also_INDENTED_are_a_measure():
    """A paragraph indents its first line and returns to the margin; a quotation
    stays in for its whole length, so a RUN of indented lines is not the
    coincidence a shared right edge can be. Three rather than four, because the
    right-edge rule needs FIVE lines to fire on a quotation — its last line stops
    short like any other last line — and a four-line quotation came out as four
    separate paragraphs.
    """
    assert _inset_measures(ABSTRACT[:3] + BODY, TYPO) == pytest.approx(
        (492.1,), abs=0.3)


def test_the_window_is_tight_not_the_ragged_allowance():
    """`JUSTIFIED_TOLERANCE`'s eight points exist for ragged books, where line
    ends carry no information. Using it here would let unrelated sentence
    endings invent a measure."""
    assert INSET_MEASURE_TOLERANCE < JUSTIFIED_TOLERANCE
    spread = [line(x) for x in (480.0, 483.5, 487.0, 490.5, 494.0)]
    assert _inset_measures(spread + BODY, TYPO) == ()


# ── using it ───────────────────────────────────────────────────────────────

def test_a_line_full_to_its_own_measure_is_not_short():
    insets = _inset_measures(ABSTRACT + BODY, TYPO)
    assert _is_short(ABSTRACT[0], TYPO), "the page's measure still calls it short"
    assert not _is_short(ABSTRACT[0], TYPO, insets)


def test_the_page_measure_still_wins_for_a_full_line():
    insets = _inset_measures(ABSTRACT + BODY, TYPO)
    assert not _is_short(BODY[0], TYPO, insets)


def test_the_block_still_closes_at_its_own_last_line():
    """The abstract and the keyword list under it are set to the same measure
    and must stay two blocks. They do, because the abstract's last line ends
    short of the inset measure just as a paragraph's does of the page's."""
    insets = _inset_measures(ABSTRACT + BODY, TYPO)
    last = line(318.4, y1=546.9 - 16 * 10, text="Renaissance, and the Classical Age.")
    keywords = line(492.0, y1=546.9 - 16 * 11, text="KEYWORDS: God; Spinoza;")
    assert _is_short(last, TYPO, insets)
    assert _starts_paragraph(last, keywords, TYPO, insets)


def test_the_abstracts_own_lines_no_longer_open_paragraphs():
    insets = _inset_measures(ABSTRACT + BODY, TYPO)
    opened = sum(1 for prev, nxt in zip(ABSTRACT, ABSTRACT[1:])
                 if _starts_paragraph(prev, nxt, TYPO, insets))
    assert opened == 0
    without = sum(1 for prev, nxt in zip(ABSTRACT, ABSTRACT[1:])
                  if _starts_paragraph(prev, nxt, TYPO))
    assert without == len(ABSTRACT) - 1, "the fixture lost the real defect"


def test_a_book_without_the_measure_signal_is_untouched():
    """Only the books whose own layout carries the signal consult it at all."""
    ragged = Typography(body_left=71.0, right_edge=527.6, justified=False,
                        indent_x=12.0, leading=3.0, para_gap=None, body_size=12.0,
                        signals=("indent",), body_font="bookantiqua")
    insets = _inset_measures(ABSTRACT + BODY, ragged)
    assert not _starts_paragraph(ABSTRACT[0], ABSTRACT[1], ragged, insets)


# ── …and how close a line has to come (D-466) ──────────────────────────────

def test_a_line_inside_a_run_is_allowed_the_pages_own_tolerance():
    """A paper's three-item definition block lost its first item.

    "The Gardener Rule: Ordinary garden walls (at least often)" ends at
    470.6 against the block's 475.7 — five points short of a measure the other
    three lines set — so "are dry or damp." became a paragraph of its own.
    The block is set ragged, where five points is one short word and not a
    statement about anything.
    """
    insets = (475.69,)
    edge = line(470.57, x0=127.46, text="The Cognitivist Tenet: …(at least often)")
    assert _is_short(edge, TYPO, insets), "outside a run the tight band still holds"
    assert not _is_short(edge, TYPO, insets, in_run=True)


def test_the_wide_tolerance_is_refused_to_a_line_outside_a_run():
    """The restriction IS the safety. Eight points is a wide net on a 527pt
    measure and ordinary body lines land in it by chance — granted to every
    line it cost the 26-book corpus a title off the ±25% count and 327 blocks
    from one book alone."""
    insets = _inset_measures(ABSTRACT + BODY, TYPO)
    near = line(486.0, x0=71.0, text="an ordinary body line ending near 492")
    assert _is_short(near, TYPO, insets)
    assert not _is_short(near, TYPO, insets, in_run=True)


def test_the_block_still_closes_at_its_own_last_line_inside_a_run():
    """The wider band must not swallow the end of the block. The abstract's last
    line stops 174pt short of the measure; eight does not reach that."""
    insets = _inset_measures(ABSTRACT + BODY, TYPO)
    last = line(318.4, y1=546.9 - 16 * 10, text="Renaissance, and the Classical Age.")
    assert _is_short(last, TYPO, insets, in_run=True)
