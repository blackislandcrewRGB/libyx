"""A quotation cut by the page turn keeps its measure across the seam.

WHAT THIS PROTECTS. `page_margin` reads "the left edge most of this page's lines
start at", and on a page carrying a long block quotation most of the lines are
the quotation's. Marlow's page 41 sets 20 lines of Federalist No. 51 in at 70.5
against 11 lines of prose at 60, so the page reports 70 — and from there nothing
on it counts as pulled IN from the margin and the page offers no run at all.
Page 42 carries the two lines the quotation runs on to. Two lines cannot cluster
a measure and cannot raise a run of three, so all page 42 knew was the page's
own measure, which the quotation stops 10 points short of. The weakest paragraph
signal fired and the word "itself.18" reached the reader as a paragraph of its
own, standing between the quotation and the paragraph after it.

`indented_runs` already joins a run across the page turn. What it could not do
was read the NEIGHBOUR, because it asked the neighbour in the neighbour's own
frame — which on that page is the quotation's indent. It now asks in the frame
of the page doing the joining.

Three things a later change could quietly undo, each pinned below:

  1. THE WIDE FIX IS OUT OF BOUNDS. Overriding `page_margin` itself with the
     book's margin was built and FELL on the 57-PDF corpus gate: on a book
     printed on two frames it forces a whole page into one indented run, which
     grants `_is_short` `JUSTIFIED_TOLERANCE` on every line of it. One book lost
     1,493 blocks of 3,620, four separate paragraphs of its preface merged into
     a single 2,115-character block. The borrowed frame must not leave the seam.
  2. IT ONLY LENGTHENS A RUN THIS PAGE ALREADY HAS. `indented_runs` returns
     early when the page raises no run of its own, and the neighbour's half is
     accepted only where the two share a left edge.
  3. THREE LINES STILL MAKE A RUN. The tail half is two lines; it is not a run
     alone, and `INDENTED_BLOCK_MIN_LINES` is applied after the join.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_extract import (  # noqa: E402
    INDENTED_BLOCK_MIN_LINES,
    TextLine,
    Typography,
    _is_short,
    _raw_indented_runs,
    indented_block_measures,
    indented_runs,
    inset_margin,
    page_margin,
)

BOOK_LEFT = 60.0
TYPO = Typography(body_left=BOOK_LEFT, right_edge=338.4, justified=True,
                  indent_x=70.5, leading=14.0, para_gap=6.0, body_size=10.5,
                  signals=("indent", "gap", "measure"),
                  body_font="minionpro-regular")


def line(x0: float, x1: float, y1: float, *, size: float = 10.5,
         page: int = 41, text: str = "a line") -> TextLine:
    return TextLine(text=text, x0=x0, x1=x1, y0=y1 - size, y1=y1, size=size,
                    page=page, base=y1 - size)


# Page 41 as it is printed: eleven lines of prose against twenty of quotation,
# which is what makes the quotation's indent the page's commonest left edge.
PROSE = [line(BOOK_LEFT, 338.4, 533.1 - 14.0 * n) for n in range(11)]
QUOTE = [line(70.5, 327.8, 378.1 - 14.0 * n, size=10.0) for n in range(20)]
PAGE_41 = [*PROSE, *QUOTE]

# …and page 42: the two lines the quotation runs on to, then prose.
TAIL = [line(70.5, 327.75, 534.4, size=10.0, page=42),
        line(70.5, 98.51, 521.8, size=10.0, page=42, text="itself.18")]
PAGE_42 = [*TAIL, *[line(BOOK_LEFT, 338.4, 491.1 - 14.0 * n, page=42)
                    for n in range(20)]]


# ── why the neighbour cannot answer in its own frame ────────────────────────

def test_a_page_that_is_mostly_quotation_reports_the_quotation_s_indent():
    """Still true of `page_margin`, and it must stay true: that answer also
    decides whether the book is printed on two frames (D-713)."""
    assert page_margin(PAGE_41) == 70.0


def test_the_inset_question_sees_past_it():
    """…but the question "is this run pulled in?" now asks `inset_margin`,
    which reads the prose's edge on a page like this one (D-713), so the page
    raises its own run instead of relying on the seam."""
    assert inset_margin(PAGE_41) == BOOK_LEFT
    assert [len(r) for r in _raw_indented_runs(PAGE_41)] == [len(QUOTE)]


def test_asked_in_the_other_page_s_frame_it_finds_the_run():
    runs = _raw_indented_runs(PAGE_41, page_margin(PAGE_42))
    assert [len(r) for r in runs] == [len(QUOTE)]


def test_an_ordinary_page_still_reports_its_own_margin():
    assert page_margin(PAGE_42) == BOOK_LEFT


# ── and what that buys the quotation ────────────────────────────────────────

def test_the_run_is_joined_across_the_page_turn():
    joined = indented_runs(PAGE_42, PAGE_41, None)
    assert len(joined) == 1
    assert len(joined[0]) == len(QUOTE) + len(TAIL)


def test_neither_half_is_a_run_on_its_own():
    assert len(TAIL) < INDENTED_BLOCK_MIN_LINES
    assert indented_runs(PAGE_42, None, None) == []


def test_the_tail_page_then_knows_the_quotation_s_measure():
    assert indented_block_measures(PAGE_42, None, None) == ()
    assert indented_block_measures(PAGE_42, PAGE_41, None) == (327.8,)


def test_and_the_line_before_itself_is_no_longer_short():
    measures = indented_block_measures(PAGE_42, PAGE_41, None)
    assert _is_short(TAIL[0], TYPO, (), in_run=True)
    assert not _is_short(TAIL[0], TYPO, measures, in_run=True)


# ── and what it must not reach ──────────────────────────────────────────────

def test_a_page_with_no_run_of_its_own_borrows_nothing():
    """The early return is the fence: the neighbour's frame is only ever used to
    lengthen a run this page already raised."""
    all_prose = [line(BOOK_LEFT, 338.4, 533.1 - 14.0 * n, page=42)
                 for n in range(20)]
    assert indented_runs(all_prose, PAGE_41, None) == []


def test_a_neighbour_at_another_left_edge_is_not_the_same_object():
    elsewhere = [*[line(120.0, 327.8, 196.8 - 14.0 * n, size=10.0)
                   for n in range(11)],
                 *[line(BOOK_LEFT, 338.4, 533.1 - 14.0 * n) for n in range(11)]]
    joined = indented_runs(PAGE_42, elsewhere, None)
    assert joined == []
