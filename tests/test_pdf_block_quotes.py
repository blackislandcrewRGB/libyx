"""An indented quotation is one block, and says so in the markup (D-462).

Reported from the outside: a paper's indented definition block. It was coming out
as one paragraph PER LINE, because the rule that holds an inset block together
reads the right edge and needs four lines to agree — and a four-line quotation
offers it three, its last line stopping short like any other last line.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_epub import blocks_to_xhtml  # noqa: E402
from app.pdf_extract import (  # noqa: E402
    Block,
    TextLine,
    indented_block_measures,
    indented_runs,
)


def line(text: str, x0: float, x1: float, y1: float) -> TextLine:
    return TextLine(text=text, x0=x0, x1=x1, y0=y1 - 14, y1=y1, size=12.0, page=3)


def page() -> list[TextLine]:
    """A page of body at the margin with a four-line quotation set inside it —
    the shape of the reported paper, to its real coordinates."""
    body = [line(f"An ordinary line of the page, number {n}.", 70.8, 527.4,
                 600.0 - 25 * n) for n in range(8)]
    quote = [
        line("Harbour Plan Without Repairs: An arrangement where the harbour",
             127.5, 470.7, 380.0),
        line("wall loses dozens of its largest stones, several whole lengths of",
             127.5, 470.6, 355.0),
        line("iron railing, and possibly the old lamp house, before the",
             127.5, 470.7, 330.0),
        line("winter storms have even begun.", 127.5, 322.1, 305.0),
    ]
    tail = [line("That is how I shall describe the repairs.", 70.8, 527.4, 280.0)]
    return [*body, *quote, *tail]


def test_a_quotation_is_found_from_the_left_where_a_paragraph_is_not():
    """A paragraph indents its FIRST line and returns to the margin; a quotation
    stays in for its whole length. It has to be read that way round, because on
    the reported paper the two indents are the same distance — the first-line
    indent is 127.0 and the quotation's left edge is 127.5."""
    runs = indented_runs(page())
    assert len(runs) == 1
    assert len(runs[0]) == 4
    assert runs[0][0].text.startswith("Harbour Plan")


def test_the_measure_is_where_the_FULL_lines_reach():
    """The maximum, not the median. A run's last line stops where its sentence
    stopped, and averaging it in would put the measure short of where the full
    lines actually reach — which is the number `_is_short` compares against."""
    assert indented_block_measures(page()) == (470.7,)


def test_a_paragraph_that_merely_opens_on_an_indent_is_not_a_quotation():
    lines = [line("An ordinary line of the page.", 70.8, 527.4, 600.0),
             line("A paragraph opening on its indent, first line only.",
                  127.0, 527.4, 575.0),
             line("and the second line returns to the margin.", 70.8, 527.4, 550.0),
             line("as does the third.", 70.8, 400.0, 525.0)]
    assert indented_runs(lines) == []


def test_a_deferred_note_does_not_cut_a_quotation_in_half():
    """A note carried to the foot of the page arrives still wearing the
    coordinates it had inside the article, so it sits in the middle of the list."""
    lines = page()
    note = line("14 Singer, Peter, 1972 …", 70.8, 520.0, 90.0)
    note = TextLine(**{**note.__dict__, "aside": True, "aside_kind": "note"})
    runs = indented_runs([*lines[:10], note, *lines[10:]])
    assert len(runs) == 1 and len(runs[0]) == 4


# ── …and what the container does with one ───────────────────────────────────

def test_a_paper_marks_it_up_and_a_book_does_not():
    """The same block, two containers, and the difference is one tag — the shape
    `crosshead_tag` already has. A book keeps the `<p>` until that is measured."""
    blocks = [Block("paragraph", "Ordinary prose.", 0),
              Block("paragraph", "A quoted definition.", 0, inset=True)]
    assert "<blockquote>A quoted definition.</blockquote>" in blocks_to_xhtml(
        blocks, "A Paper", crosshead_tag="h2", inset_tag="blockquote")
    assert "<p>A quoted definition.</p>" in blocks_to_xhtml(blocks, "A Book")


def test_a_bibliography_entry_is_not_a_quotation():
    """A reference list is set with a HANGING indent, so its continuation lines
    are pulled in exactly as a quotation's are. Two of one paper's inset blocks
    and one of another's are reference entries, and the tag would dress them up
    as somebody's quoted words — on blocks no reader is meant to read that way
    and no model is ever sent."""
    blocks = [Block("paragraph", "Marlow, Jason, 2016, Against the Many.", 0,
                    inset=True)]
    xhtml = blocks_to_xhtml(blocks, "A Paper", crosshead_tag="h2",
                            inset_tag="blockquote", verbatim=frozenset({0}))
    assert "<blockquote" not in xhtml
    assert 'data-libyx-verbatim="apparatus"' in xhtml


# ── …and what the page turn does to one (D-463) ─────────────────────────────

def test_a_quotation_the_page_turn_cuts_in_half_is_still_one_quotation():
    """Reported from the outside: "…let's simply hand the cup to the" and
    "second one." arriving as two paragraphs.

    A six-line quotation set four lines at the foot of one page and two at the
    head of the next. The two-line half is under the minimum, so it offers no
    measure — and its first line, full to the quotation's 470.4 and stopping
    57pt short of the page's 527.4, was then read as the end of a paragraph.
    """
    def quoted(text: str, x1: float, y1: float, page: int) -> TextLine:
        return TextLine(text=text, x0=127.5, x1=x1, y0=y1 - 14, y1=y1,
                        size=12.0, page=page)

    first = [line("An ordinary line of the page.", 70.8, 527.4, 600.0 - 25 * n)
             for n in range(6)]
    first += [quoted("“Suppose the harbour town puts on a kite parade.", 470.5, 340.0, 15),
              quoted("In the end just two kites arrive. Although there", 470.3, 315.0, 15),
              quoted("were plenty of long kites and some bright ones, few", 470.6, 290.0, 15),
              quoted("kites are both long and bright. The mayor says,", 470.6, 265.0, 15)]
    second = [quoted("that’s one dull kite! Let’s simply hand the cup to the", 470.4, 754.0, 16),
              quoted("second one.”", 207.3, 728.0, 16)]
    second += [line("The first kite is the municipal one.", 70.8, 527.4, 690.0 - 25 * n)
               for n in range(6)]

    assert indented_runs(second) == [], "two lines are not a quotation on their own"
    joined = indented_runs(second, previous=first)
    assert len(joined) == 1 and len(joined[0]) == 6
    assert indented_block_measures(second, previous=first) == (470.6,)
    # …and the same answer reached from the other side, so the run's own page
    # marks its lines inset whichever end of it the caller is standing at.
    assert len(indented_runs(first, following=second)[0]) == 6


def test_a_page_whose_neighbour_indents_elsewhere_is_not_joined_to_it():
    """The seam is the two runs sharing a left edge. A quotation set to one
    indent and a verse set to another are two objects, and neither may lend the
    other a measure."""
    def at(x0: float, y1: float, page: int) -> TextLine:
        return TextLine(text="A pulled-in line of somebody's block.", x0=x0,
                        x1=x0 + 343.0, y0=y1 - 14, y1=y1, size=12.0, page=page)

    first = [line("An ordinary line of the page.", 70.8, 527.4, 600.0 - 25 * n)
             for n in range(6)]
    first += [at(127.5, 340.0 - 25 * n, 15) for n in range(4)]
    second = [at(99.0, 754.0 - 25 * n, 16) for n in range(2)]
    second += [line("An ordinary line of the page.", 70.8, 527.4, 690.0 - 25 * n)
               for n in range(6)]
    assert indented_runs(second, previous=first) == []
