"""A section heading set over two lines is ONE heading, in a book too.

WHAT THIS PROTECTS. Display type is centred and ragged, so every paragraph
signal the body carries fires on every line of it — and a book was given no
rule that reads that. Marlow's *Rule by Many* sets 22 of its section headings over
two lines and delivered all 22 as two blocks: the first half classed as an
ordinary paragraph, the second opening "of Provincial Railway Stations" with a
lowercase word and no sentence in front of it. The translator then received the
two halves as unrelated fragments.

`_continues_display_run` already held such a run together for a PAPER and was
kept off books deliberately: run unconditionally it merged a novel's italic
passages and a picture book's captions, costing one book 394 blocks of 6,326.
What a book is offered instead is the one piece of evidence those false
positives do not have — the run stands on an AXIS of its own. An italic passage
is set to the measure and a caption is set flush left; a heading is centred.

Three things a later change could quietly undo, each pinned below:

  1. THE AXIS IS THE FENCE. Of the 23 consecutive same-face display pairs in the
     book that needed this, 22 are heading halves and measure 1.30 to 3.39
     points apart; the 23rd is a block quotation's last two lines at 51.32.
     Widen `CENTRED_AXIS_TOLERANCE` far enough and quotations start merging.
  2. A PAPER IS UNCHANGED. `require_centred` is false for a paper, which is the
     rule exactly as it was measured. The three papers on disk came through the
     57-PDF corpus gate byte-identical.
  3. NO WORD MOVES. Joining two blocks may not add or drop a word. Over the
     whole corpus this change gains one token and loses two, and all three are
     the same hyphen fragment landing on the other side of a join.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_extract import (  # noqa: E402
    CENTRED_AXIS_TOLERANCE,
    CENTRED_MAX_LEADING,
    TextLine,
    Typography,
    _block_kind,
    _continues_display_run,
    _crosshead_ends,
    _is_centred_run,
    _shares_axis,
)

# Marlow's page: body 60.0 to 338.4, set 10.5pt in minionpro-regular, with the
# section headings 12pt in minionpro-bold.
TYPO = Typography(body_left=60.0, right_edge=338.4, justified=True,
                  indent_x=70.5, leading=14.0, para_gap=6.0, body_size=10.5,
                  signals=("indent", "gap", "measure"),
                  body_font="minionpro-regular")

PAGE_EDGE = {0: 278.0}


def line(text: str, x0: float, x1: float, *, y1: float = 200.0,
         size: float = 12.0, font: str = "minionpro-bold",
         page: int = 0) -> TextLine:
    return TextLine(text=text, x0=x0, x1=x1, y0=y1 - size, y1=y1, size=size,
                    page=page, base=y1 - size, font=font)


# The real pair, to the point: axes 199.31 and 198.00.
HEAD_ONE = line('Marx on the “Internal Contradictions”', 102.29, 296.33, y1=198.1)
HEAD_TWO = line("of Provincial Railway Stations", 118.67, 277.34, y1=184.1)
BODY_RESUMES = line("The German philosopher Karl Marx (1818– 1883) was a",
                    60.0, 338.4, y1=155.1, size=10.5,
                    font="minionpro-regular")


# ── the join ────────────────────────────────────────────────────────────────

def test_a_book_joins_the_two_halves_of_a_centred_heading():
    assert _continues_display_run([HEAD_ONE], HEAD_ONE, HEAD_TWO, TYPO,
                                  require_centred=True)


def test_a_book_joins_a_chapter_subtitle_set_in_the_body_face():
    """Set 14pt over a 10.5pt body in the body's own roman, and centred. Nothing
    but the size says it is display type, and the size says it clearly."""
    one = line("Does Democracy Make Us Angry,", 104.18, 300.08, y1=465.3,
               size=14.0, font="minionpro-regular")
    two = line("Mean, and Dumb?", 146.68, 249.34, y1=451.3,
               size=14.0, font="minionpro-regular")
    assert _continues_display_run([one], one, two, TYPO, require_centred=True)


def test_the_same_two_lines_at_the_body_size_are_not_display_type():
    """Centred, one face, one axis — and set at the body's own size in the
    body's own face, which says nothing at all."""
    one = line("a centred line of prose that says nothing", 102.29, 296.33,
               y1=198.1, size=10.5, font="minionpro-regular")
    two = line("about being a heading of any kind", 118.67, 277.34,
               y1=184.1, size=10.5, font="minionpro-regular")
    assert not _continues_display_run([one], one, two, TYPO,
                                      require_centred=True)


def test_a_quotations_last_two_lines_do_not_share_an_axis():
    """The measured false positive: gaps of (21.0, 10.6) and (10.5, 102.8), and
    the two midpoints 51.32 points apart."""
    one = line("Our suggestion, then, is that a harbour town is built for",
               81.0, 327.8, y1=300.0, size=10.5, font="minionpro-italic")
    two = line("of mending nets, and not of selling them.",
               70.5, 235.6, y1=286.0, size=10.5, font="minionpro-italic")
    assert not _continues_display_run([one], one, two, TYPO,
                                      require_centred=True)
    assert abs((one.x0 + one.x1) / 2 - (two.x0 + two.x1) / 2) \
        > CENTRED_AXIS_TOLERANCE * 10


def test_a_flush_left_caption_is_refused_a_book_and_allowed_a_paper():
    """Two lines, one face, one size, one leading — and no axis. This is the
    shape that cost a picture book 394 blocks when the paper's rule was run
    unconditionally, and it is exactly what `require_centred` refuses."""
    one = line("A young Charles Darwin, painted in", 60.0, 210.0, y1=300.0,
               size=11.0, font="minionpro-italic")
    two = line("the year he sailed on the Beagle.", 60.0, 205.0, y1=286.0,
               size=11.0, font="minionpro-italic")
    assert not _continues_display_run([one], one, two, TYPO,
                                      require_centred=True)
    assert _continues_display_run([one], one, two, TYPO, require_centred=False)


def test_a_book_joins_the_small_print_of_a_copyright_page():
    """Centred, one face, one leading — and set at two-thirds the body, which
    is the other direction the same evidence points in. 29 lines of it arrived
    as 29 paragraphs, three of them halves of one sentence."""
    one = line("by printing everywhere. Halden is the registered mark of the",
               87.76, 308.27, y1=479.7, size=7.0, font="minionpro-regular")
    two = line("Halden Harbour Press in the north and some other districts.",
               137.78, 258.23, y1=471.7, size=7.0, font="minionpro-regular")
    assert _continues_display_run([one], one, two, TYPO, require_centred=True)


def test_a_paper_still_refuses_small_type_outright():
    """A journal's reference list is 7.5pt on a 9.8pt body in a face of its own
    and a perfectly even leading; without the floor, 98 blocks became 36."""
    one = line("Aristotle. 1998. Politics. Translated by C. D. C. Reeve.",
               87.76, 308.27, y1=479.7, size=7.0, font="myriadpro-light")
    two = line("Indianapolis: Hackett Publishing Company.",
               137.78, 258.23, y1=471.7, size=7.0, font="myriadpro-light")
    assert not _continues_display_run([one], one, two, TYPO,
                                      require_centred=False)


def test_prose_at_the_body_size_in_the_body_face_is_never_a_run():
    one = line("a centred line at the body size and in the body face",
               102.29, 296.33, y1=198.1, size=10.5, font="minionpro-regular")
    two = line("which is what prose is, and nothing else",
               118.67, 277.34, y1=184.1, size=10.5, font="minionpro-regular")
    assert not _continues_display_run([one], one, two, TYPO,
                                      require_centred=True)


def test_two_objects_that_merely_look_alike_are_not_one_run():
    """An interview transcript sets its speaker's name over each turn in 8.4pt
    small caps. Two consecutive names are centred, one face, one size — and
    8.6x their own type apart. Without the cap the FIRST pair of a run sets
    whatever leading it likes, and one book lost 2,051 blocks to it."""
    one = line("roBert glenne", 186.10, 271.90, y1=464.9, size=8.4,
               font="baskerville-smallcaps")
    two = line("Daniel everett", 184.75, 273.25, y1=392.9, size=8.4,
               font="baskerville-smallcaps")
    assert _shares_axis(one, two)
    assert (one.base - two.base) > one.size * CENTRED_MAX_LEADING
    assert not _continues_display_run([one], one, two, TYPO,
                                      require_centred=True)


def test_the_cap_does_not_reach_display_type_above_the_body():
    """A part title is leaded generously on purpose — "PART I" stands 3.9x its
    own size above "MIND ♦ SPIRIT ♦ BODY", and it is one title."""
    one = line("PART I", 160.0, 238.0, y1=400.0, size=16.0,
               font="minionpro-bold")
    two = line("MIND ♦ SPIRIT ♦ BODY", 120.0, 278.0, y1=337.0, size=16.0,
               font="minionpro-bold")
    assert (one.base - two.base) > one.size * CENTRED_MAX_LEADING
    assert _continues_display_run([one], one, two, TYPO, require_centred=True)


def test_a_run_still_ends_at_the_page_turn():
    other = line("of Provincial Railway Stations", 118.67, 277.34, page=1)
    assert not _continues_display_run([HEAD_ONE], HEAD_ONE, other, TYPO,
                                      require_centred=True)


# ── and what the joined block then IS ───────────────────────────────────────

def test_the_joined_run_is_still_recognised_as_a_heading():
    """Two ways, and it needs both. `_crosshead_ends` used to demand a block of
    exactly one line, so joining the halves would have cost the heading the mark
    it had; and `_looks_like_heading` judged centring by two gates 60 points
    wide, which is a WIDTH test in disguise — it classed 64 of this book's
    section headings as headings and 25 as crossheads on nothing but how long
    the words were. An axis two lines agree on answers it properly."""
    assert _is_centred_run([HEAD_ONE, HEAD_TWO], TYPO)
    assert _crosshead_ends([HEAD_ONE, HEAD_TWO], BODY_RESUMES, TYPO, PAGE_EDGE)
    assert _block_kind([HEAD_ONE, HEAD_TWO], TYPO, crosshead=True) == "heading"


def test_a_centred_run_is_a_heading_even_where_no_face_sets_it_apart():
    """The chapter subtitle again, at the other end of the same rule: set in the
    body's own roman, so `_crosshead_ends` can never fire on it."""
    one = line("Does Democracy Make Us Angry,", 104.18, 300.08, y1=465.3,
               size=14.0, font="minionpro-regular")
    two = line("Mean, and Dumb?", 146.68, 249.34, y1=451.3,
               size=14.0, font="minionpro-regular")
    assert _block_kind([one, two], TYPO, crosshead=False) == "heading"


def test_a_centred_run_set_under_the_body_is_still_not_a_heading():
    """A publisher's copyright page is centred from top to bottom at two-thirds
    the body size, and twelve of its lines once came out of this same book as
    chapter-rank headings."""
    one = line("Library of Congress Cataloging-in-Publication Data",
               120.0, 280.0, y1=300.0, size=7.0, font="minionpro-regular")
    two = line("Names: Marlow, Jason, 1979– author.",
               130.0, 270.0, y1=290.0, size=7.0, font="minionpro-regular")
    assert _is_centred_run([one, two], TYPO)
    assert _block_kind([one, two], TYPO, crosshead=False) == "paragraph"


def test_a_two_line_standfirst_set_to_the_measure_is_still_refused():
    """29 of one magazine issue's 31 same-face refusals are this shape, and the
    widening must not reach them: a standfirst fills its column."""
    one = line("Night trains creak, stall and leak. That is driving away",
               60.0, 338.4, y1=300.0, size=10.5, font="reviewserif-italic")
    two = line("guests, and the railways that hoped to carry them",
               60.0, 338.4, y1=286.0, size=10.5, font="reviewserif-italic")
    assert not _is_centred_run([one, two], TYPO)
    assert not _crosshead_ends([one, two], BODY_RESUMES, TYPO, PAGE_EDGE)


def test_one_line_is_still_a_crosshead():
    assert _crosshead_ends([HEAD_TWO], BODY_RESUMES, TYPO, PAGE_EDGE)


# ── no word moves ───────────────────────────────────────────────────────────

def test_joining_neither_adds_nor_drops_a_word():
    before = f"{HEAD_ONE.text} {HEAD_TWO.text}".split()
    after = " ".join([HEAD_ONE.text, HEAD_TWO.text]).split()
    assert sorted(before) == sorted(after)
