"""The margin a quotation is measured against — three ways the import missed one.

docs/PDF_TYPOGRAPHY_INVESTIGATION.md §7, D-713. Each case is one real page of
one book, rebuilt here from its coordinates with invented words:

  * A — a margin that wanders 61.4–62.7 splits over three `round()` buckets,
    and a quotation set cleanly at 74 outnumbers each of them;
  * B — a page with more quotation than prose reports the quotation's edge;
  * C — a quotation cut by the page turn in a book on two frames stands at 74
    on one page and 70.8 on the next, against margins of 62 and 58.

And the three pages that broke the first version of B, which must stay as they
were: a page of notes set with hanging indents, an index in two columns, and an
index whose entries and turnovers alternate.

Only `inset_margin` changes. `page_margin` is pinned unchanged, because it also
decides whether a whole book is printed on two frames, and moving it cost one
scanned book 970 paragraphs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_extract import (  # noqa: E402
    TextLine,
    indented_runs,
    inset_margin,
    page_margin,
)

pytest.importorskip("pdfminer", reason="pdfminer.six drives the PDF chain")


def page(rows, *, number: int = 0, top: float = 600.0) -> list[TextLine]:
    """(x0, x1) pairs, top to bottom, twelve points apart."""
    return [TextLine(text=f"words of line {n}", x0=x0, x1=x1,
                     y0=top - 12 * n - 10, y1=top - 12 * n, size=10.0,
                     page=number, base=top - 12 * n - 10)
            for n, (x0, x1) in enumerate(rows)]


FULL = 372.0

# ── A: a wandering margin ───────────────────────────────────────────────────

WANDERING = page([(62.6, FULL), (62.4, FULL), (62.3, FULL), (61.8, FULL),
                  (61.4, FULL), (61.3, FULL), (61.2, FULL),
                  (74.3, 360.0), (74.2, 359.0), (74.2, 360.0), (74.1, 359.5),
                  (74.3, 359.8), (74.0, 359.4), (74.1, 359.9),
                  (62.1, FULL), (62.0, FULL)])


def test_a_wandering_margin_is_one_margin():
    assert page_margin(WANDERING) == 74.0, "the raw rule this fixes"
    assert inset_margin(WANDERING) in (61.0, 62.0)
    runs = indented_runs(WANDERING)
    assert [len(r) for r in runs] == [7]


def test_a_point_of_jitter_never_moves_the_margin():
    """On a scanned page a one-point move pushes the lines beside the margin
    past the tolerance and invents runs."""
    jitter = page([(44.2, FULL)] * 6 + [(45.1, FULL)] * 5 + [(46.0, FULL)] * 2
                  + [(43.0, FULL)] * 2)
    assert inset_margin(jitter) == page_margin(jitter)


# ── B: mostly quotation ─────────────────────────────────────────────────────

MOSTLY_QUOTE = page([(57.3, 367.0), (57.3, 367.1), (57.4, 366.9),
                     (70.6, 355.0), (70.5, 355.2), (70.6, 354.8), (70.6, 355.1),
                     (70.5, 355.0), (70.6, 354.9), (70.6, 355.2), (70.5, 355.0),
                     (70.6, 200.0),
                     (57.3, 367.0), (57.2, 367.1)])


def test_a_page_of_mostly_quotation_is_measured_from_the_prose():
    assert page_margin(MOSTLY_QUOTE) == 71.0, "the documented limit"
    assert inset_margin(MOSTLY_QUOTE) == 57.0
    assert [len(r) for r in indented_runs(MOSTLY_QUOTE)] == [9]


def test_notes_with_hanging_indents_are_left_alone():
    """Each note opens at the edge and turns over indented — and the turnovers
    run the full measure, which a quotation's lines do not."""
    notes = page([(60.0, FULL), (70.0, FULL), (70.0, FULL), (70.0, 200.0),
                  (60.0, FULL), (70.0, FULL), (70.0, 180.0),
                  (60.0, FULL), (70.0, FULL), (70.0, FULL), (70.0, 220.0)])
    assert inset_margin(notes) == page_margin(notes) == 70.0


def test_the_left_column_of_an_index_is_not_the_right_columns_margin():
    left = [(60.0, 180.0)] * 6
    right = [(220.0, 340.0), (230.0, 330.0)] * 5
    index = page(left + right)
    assert inset_margin(index) == page_margin(index)


def test_an_index_whose_entries_and_turnovers_alternate_is_left_alone():
    rows = []
    for _ in range(6):
        rows += [(60.0, FULL), (72.0, 250.0)]
    rows += [(72.0, 300.0)]
    index = page(rows)
    assert page_margin(index) == 72.0
    assert inset_margin(index) == 72.0


# ── C: across the page turn, on two frames ─────────────────────────────────

def test_a_quotation_cut_by_the_page_turn_is_joined_by_its_depth():
    verso = page([(61.8, FULL)] * 6 + [(74.0, 359.7), (73.7, 359.9)], number=16)
    recto = page([(70.8, 356.5), (70.8, 356.2), (70.6, 145.1)]
                 + [(58.5, 368.3)] * 8, number=17)
    here = indented_runs(verso, None, recto)
    assert [len(r) for r in here] == [5]
    there = indented_runs(recto, verso, None)
    assert [len(r) for r in there] == [5]


def test_depth_alone_does_not_join_runs_away_from_the_seam():
    """Position is required once the frames differ: a quotation mid-page on the
    next page is not the rest of this one."""
    verso = page([(61.8, FULL)] * 6 + [(74.0, 359.7), (73.7, 359.9)], number=16)
    recto = page([(58.5, 368.3)] * 3 + [(70.8, 356.5), (70.8, 356.2), (70.6, 145.1)]
                 + [(58.5, 368.3)] * 5, number=17)
    assert indented_runs(verso, None, recto) == []
