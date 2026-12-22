"""A paper's section headings are sentences, and two rules refused them.

`docs/SCIENTIFIC_ARTICLE_INVESTIGATION.md` §3 proposed lifting the two-line cap
in `_looks_like_heading`. Measuring the failure found a different cause and a
second cap:

  * **The run broke at its own last line, and the ruler was why.** A display
    run's leading was measured from the box top, which follows the tallest glyph
    on each line — "…the Primacy | of the Object and the Criticism of the
    Idealistic | Subject" steps 19.40 then 22.84 by the box against a rounding
    tolerance of 1.0, and 19.39 then 19.45 by the baseline. The orphan then
    passed the size test alone and reached the reader as a section heading
    reading "Subject".
  * **The refusal was the CHARACTER cap, not the line cap.** Two of that paper's
    four section headings are 87 and 105 characters.

Both caps guard against a paragraph being read as a heading, and a block set
wholly in a non-body face at more than body size is not a paragraph. The
exemption is spent on size alone and never on centring — that is measured, and
the counter-example is in `test_a_centred_affiliation_is_not_a_heading`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_extract import (  # noqa: E402
    TextLine,
    Typography,
    _block_kind,
    _continues_display_run,
    _is_display_run,
    _leading_between,
    _looks_like_heading,
)

pytest.importorskip("pdfminer", reason="pdfminer.six drives the PDF chain")

# The measured journal: 9.5pt body in one face, section headings 14.9pt in
# another, body block running x 51.0 to 393.1.
TYPO = Typography(body_left=51.0, right_edge=393.1, justified=True,
                  indent_x=None, leading=1.5, para_gap=None, body_size=9.5,
                  signals=("indent",), body_font="advttd027cc2c")
DISPLAY = "advtt382fe7bb.b"


def line(text: str, *, y1: float, base: float | None = None, x0: float = 59.5,
         x1: float = 385.6, size: float = 14.9, font: str = DISPLAY) -> TextLine:
    return TextLine(text=text, x0=x0, x1=x1, y0=y1 - size, y1=y1, size=size,
                    page=5, base=y1 - 18.35 if base is None else base, font=font)


# The real three-line heading, with the real coordinates. The box tops are what
# the old rule read; the baselines are what the new one reads.
HEADING_RUN = [
    line("2 Lask's 'Heretical' Neo-Kantianism: The Primacy",
         y1=446.77, base=428.42),
    line("of the Object and the Criticism of the Idealistic",
         y1=427.37, base=409.03, x0=74.3, x1=385.8),
    line("Subject", y1=404.53, base=389.59, x0=74.3, x1=121.8),
]


# ── the ruler ──────────────────────────────────────────────────────────────

def test_the_leading_is_measured_where_the_text_sits():
    """19.40 / 22.84 by the box; 19.39 / 19.45 by the baseline. Set text is
    exact — it was the ruler that was not."""
    by_box = [HEADING_RUN[0].y1 - HEADING_RUN[1].y1,
              HEADING_RUN[1].y1 - HEADING_RUN[2].y1]
    by_base = [_leading_between(HEADING_RUN[0], HEADING_RUN[1]),
               _leading_between(HEADING_RUN[1], HEADING_RUN[2])]
    assert abs(by_box[0] - by_box[1]) > 3.0, "the fixture lost the real defect"
    assert abs(by_base[0] - by_base[1]) < 0.1


def test_a_line_without_a_baseline_falls_back_to_its_box():
    """`TextLine.base` is None for lines built without characters to measure —
    tests, and the shifted copies `_align_columns` makes."""
    a = TextLine(text="a", x0=0, x1=10, y0=90, y1=100, size=10, page=0)
    b = TextLine(text="b", x0=0, x1=10, y0=78, y1=88, size=10, page=0)
    assert _leading_between(a, b) == 12.0


def test_the_run_holds_together_to_its_last_line():
    """The regression this exists for: the third line broke away and became a
    section heading of one word."""
    current = HEADING_RUN[:2]
    assert _continues_display_run(current, current[-1], HEADING_RUN[2], TYPO)


def test_the_run_still_ends_at_the_byline_under_it():
    """The tolerance is a rounding allowance, not a threshold with a population
    on either side. A byline shares the face and the size and steps twice as
    far — 31.11 against a title's 15.60 — and must still end the run."""
    byline = line("Jacques J. Rozenberg", y1=373.42, base=358.14)
    assert not _continues_display_run(HEADING_RUN[:2], HEADING_RUN[1], byline, TYPO)


# ── the caps ───────────────────────────────────────────────────────────────

def test_a_paper_may_have_a_section_heading_that_is_a_sentence():
    """87 and 105 characters, and both are real section headings."""
    assert _looks_like_heading(HEADING_RUN, TYPO, True)
    two_liner = [line("3 Kracauer's Detective Novel: From the Criticism of",
                      y1=591.40, base=573.05),
                 line("Judgment to the Criticism of 'Ratio'", y1=571.95,
                      base=553.60, x0=66.0, x1=292.5)]
    assert len(" ".join(l.text for l in two_liner)) > 80
    assert _looks_like_heading(two_liner, TYPO, True)


def test_the_cap_is_raised_and_not_removed():
    """The gap the number sits in, from both sides.

    A journal's six real headings measure 16, 26, 50, 88, 106 and 119
    characters. Reading a 5,938-block popular-science book as a paper — the
    wrong button, but the only place this rule can be wrong — promoted 35 blocks
    over 80 characters, and the SHORTEST of those is 151, running to 553.
    Nothing falls between 119 and 151, so lifting the cap entirely turned a
    picture book's standfirsts into section headings.
    """
    from app.pdf_extract import HEADING_MAX_CHARS_DISPLAY

    assert 119 < HEADING_MAX_CHARS_DISPLAY < 151
    standfirst = [
        line("The origins of the harbour wall can be followed far back in time, "
             "several hundred years or more. The first stones were laid down "
             "well over 400 years ago, before the town itself had a name,",
             y1=400.0, base=386.0, size=14.0),
        line("and the earliest of them were small, fist-sized boulders whose "
             "descendants would in time come to occupy every continent on "
             "earth, on almost every scrap of land there is.",
             y1=382.0, base=368.0, size=14.0),
    ]
    assert _is_display_run(standfirst, TYPO), "fixture is not display type"
    assert not _looks_like_heading(standfirst, TYPO, True)


def test_a_book_keeps_both_caps():
    """Offered only when the caller says the document is a paper — the same
    gate `_continues_display_run` is behind, and for the same measured reason."""
    assert not _looks_like_heading(HEADING_RUN, TYPO, False)


def test_a_centred_affiliation_is_not_a_heading():
    """The counter-example that narrowed the exemption to size alone.

    95 characters, centred, in the display face — but at the BODY's own size.
    With the exemption reaching the centring test as well, one paper's author
    affiliation was promoted to a section heading.
    """
    affiliation = [
        line("Centre National de la Recherche Scientifique, France",
             y1=593.9, base=581.9, x0=170.6, x1=430.8, size=12.0),
        line("Correspondence email address: someone@example.com",
             y1=578.3, base=566.3, x0=169.8, x1=428.6, size=12.0),
    ]
    body_sized = Typography(body_left=71.0, right_edge=527.6, justified=True,
                            indent_x=None, leading=3.0, para_gap=None,
                            body_size=12.0, signals=("indent",),
                            body_font="bookantiqua")
    assert _is_display_run(affiliation, body_sized), "fixture is not display type"
    assert not _looks_like_heading(affiliation, body_sized, True)


def test_three_lines_of_body_prose_are_still_not_a_heading():
    body = [line("Ethical sensitivity is the ability to recognise that a",
                 y1=400.0, base=390.0, size=9.5, font=TYPO.body_font),
            line("situation carries a moral question at all, which is",
                 y1=387.0, base=377.0, size=9.5, font=TYPO.body_font),
            line("where the four-component model begins its account.",
                 y1=374.0, base=364.0, size=9.5, font=TYPO.body_font)]
    assert not _is_display_run(body, TYPO)
    assert not _looks_like_heading(body, TYPO, True)


# ── what a display run is ──────────────────────────────────────────────────

def test_display_type_is_one_face_at_one_size_and_not_the_bodys():
    assert _is_display_run(HEADING_RUN, TYPO)
    mixed = [HEADING_RUN[0], line("in the body face", y1=427.37, base=409.03,
                                  font=TYPO.body_font)]
    assert not _is_display_run(mixed, TYPO)
    smaller = [line("a", y1=400.0, base=390.0, size=7.5),
               line("b", y1=387.0, base=377.0, size=7.5)]
    assert not _is_display_run(smaller, TYPO), \
        "apparatus set below the body size is not display type"


def test_the_kind_carries_the_answer_through():
    """`_block_kind` is the only caller, and the flag has to reach it — the
    heading was found and then thrown away once before (D-447)."""
    assert _block_kind(HEADING_RUN, TYPO, False, True) == "heading"
    assert _block_kind(HEADING_RUN, TYPO, False, False) == "paragraph"
