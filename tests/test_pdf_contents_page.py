"""On a table of contents the page number belongs to its row.

WHAT THIS PROTECTS. Two fragments sharing a baseline are normally one line —
except a running head and the folio at the other end of the page foot, which
are two. Joined, the running head carries a number that is different on every
page, so it never recurs and `find_furniture` cannot strike it; that is why a
wide gap next to a page number splits the baseline in two.

A table of contents is the same shape and means the opposite thing. Marlow's
*Rule by Many* sets fourteen rows as "entry ……… number", and eleven of them came
apart: "1. Democracy: Why or Why Not?" and "1" arrived as two paragraphs. Worse,
the number then had nowhere to go but the head of the next line, so the book
listed a chapter called "277 Works Cited" and another called "291 Index".

Three things a later change could quietly undo, each pinned below:

  1. BOTH HALVES OF THE TEST ARE THE CORPUS. Over 24,305 columns, 24,162 cut
     nothing and the running-head case cuts once. Three cuts keeps a near-empty
     page from qualifying on two; a quarter of the baselines keeps a page of
     prose with a chart in it from qualifying on five. What is left is 49
     columns, and they are contents pages.
  2. THE DEFAULT IS THE OLD BEHAVIOUR. A column that is not a contents column
     splits exactly as it did, which is what keeps a weekly's running heads
     strikeable.
  3. NO WORD MOVES. This changes where a line ENDS, never what is in it.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_extract import (  # noqa: E402
    _CONTENTS_MIN_ROWS,
    _CONTENTS_MIN_SHARE,
    TextLine,
    _merge_baseline_fragments,
)


def line(text: str, x0: float, x1: float, y1: float,
         size: float = 11.0) -> TextLine:
    return TextLine(text=text, x0=x0, x1=x1, y0=y1 - size, y1=y1, size=size,
                    page=5, base=y1 - size)


def row(entry: str, number: str, y1: float) -> list[TextLine]:
    """One contents row: the entry at the margin, the folio at the measure."""
    return [line(entry, 60.0, 60.0 + 3.6 * len(entry), y1),
            line(number, 336.0 - 5.3 * len(number), 336.0, y1)]


ENTRIES = [
    ("1. Democracy: Why or Why Not?", "1"),
    ("2. For Stability: Stability through Shared Power", "19"),
    ("3. Against Stability: Passion and Polarization", "41"),
    ("7. Against Wisdom: Garbage In, Garbage Out", "143"),
    ("8. For Liberty: The Consent of the Governed?", "173"),
]
CONTENTS = [l for n, (entry, number) in enumerate(ENTRIES)
            for l in row(entry, number, 426.0 - 22.5 * n)]


def texts(lines: list[TextLine]) -> list[str]:
    return [l.text for l in _merge_baseline_fragments(lines)]


# ── the contents page ───────────────────────────────────────────────────────

def test_each_row_keeps_its_page_number():
    assert texts(CONTENTS) == [f"{entry} {number}" for entry, number in ENTRIES]


def test_and_the_number_never_reaches_the_row_below():
    for text in texts(CONTENTS):
        assert not text[0].isdigit() or text.startswith(("1.", "2.", "3.",
                                                         "7.", "8."))


# ── and what it must not reach ──────────────────────────────────────────────

def test_a_running_head_is_still_cut_from_its_folio():
    """One cut on the page, which is what a running head is."""
    page = [line("Democracy", 60.0, 130.0, 560.0),
            line("23", 320.0, 336.0, 560.0),
            *[line(f"a line of ordinary prose number {n}", 60.0, 336.0,
                   533.0 - 14.0 * n) for n in range(20)]]
    assert texts(page)[:2] == ["Democracy", "23"]


def test_two_cuts_on_a_near_empty_page_are_not_a_contents_page():
    """`_CONTENTS_MIN_ROWS` is what stops a page with almost nothing on it from
    reaching the share threshold on two rows."""
    assert _CONTENTS_MIN_ROWS == 3
    page = [*row("Notes", "277", 500.0), *row("Index", "303", 470.0)]
    assert texts(page) == ["Notes", "277", "Index", "303"]


def test_a_chart_on_a_page_of_prose_is_not_a_contents_page():
    """`_CONTENTS_MIN_SHARE` is what stops five right-aligned numbers among
    forty lines of prose from turning the page into a contents list."""
    assert _CONTENTS_MIN_SHARE == 0.25
    page = [*[l for n in range(5) for l in row(f"series {n}", f"{n}0",
                                               500.0 - 12.0 * n)],
            *[line(f"a line of ordinary prose number {n}", 60.0, 336.0,
                   420.0 - 14.0 * n) for n in range(40)]]
    out = texts(page)
    assert "series 0 00" not in out
    assert out[:2] == ["series 0", "00"]


# ── the invariant ───────────────────────────────────────────────────────────

def test_no_word_is_added_or_lost():
    before = sorted(" ".join(l.text for l in CONTENTS).split())
    after = sorted(" ".join(texts(CONTENTS)).split())
    assert before == after
