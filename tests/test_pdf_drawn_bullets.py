"""A list whose bullet the typesetter DREW instead of typing (D-508).

Reported from the outside: a book's seven-item list arriving as one paragraph
of running prose — "Sweep the step. Rinse every cup on the shelf. Hang
the coats." — with every item's full stop still in it and no way to see from the
text that the items were ever separate.

The bullets are in the PDF, as vector discs painted beside each line. They reach
the text pipeline as nothing at all, so each item is a naked, short, indented
line among other naked, short, indented lines — which is exactly the shape
`_starts_paragraph` deliberately welds into one block, because a run at one
indent is a quotation and shredding it is the fault that rule exists to prevent.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_epub import blocks_to_xhtml  # noqa: E402
from app.pdf_extract import Block, TextLine, bullet_columns  # noqa: E402


def line(text: str, x0: float, x1: float, y1: float) -> TextLine:
    return TextLine(text=text, x0=x0, x1=x1, y0=y1 - 15, y1=y1, size=15.0, page=28)


def disc(x0: float, y_middle: float, size: float = 4.5):
    """One drawn bullet, as `_bullet_marks` reports it."""
    return (x0, x0 + size, y_middle - size / 2, y_middle + size / 2)


def a_list() -> tuple[list[TextLine], list[tuple[float, float, float, float]]]:
    """The reported book's page, to its real coordinates: seven items at
    x0=121.24, each with a 4.5pt disc at x0=107.3."""
    items = [
        "Sweep the step.",
        "Rinse every cup on the shelf.",
        "Hang the coats.",
        "Open a window and wait.",
        "Mend the gate.",
        "Count the spoons before the guests have gone home.",
        "Leave the lamp on in the hall.",
    ]
    lines = [line(t, 121.24, 121.24 + 8 * len(t), 504.5 - 17.25 * n)
             for n, t in enumerate(items)]
    marks = [disc(107.3, (l.y0 + l.y1) / 2) for l in lines]
    return lines, marks


def test_every_item_of_a_drawn_bullet_list_is_found():
    lines, marks = a_list()
    opens = bullet_columns(lines, marks)
    assert len(opens) == 7
    assert opens == {id(l) for l in lines}


def test_prose_around_the_list_is_not_swept_in():
    """The lines above and below the list stand at the body's own margin and
    carry no mark. A rule that reached them would open a paragraph in the middle
    of the sentence."""
    lines, marks = a_list()
    before = line("In these situations we must:", 99.63, 285.36, 530.0)
    after = line("We must cultivate mental stillness.", 99.63, 485.30, 360.0)
    opens = bullet_columns([before, *lines, after], marks)
    assert id(before) not in opens
    assert id(after) not in opens


def test_a_map_is_not_a_list():
    """The bound that separates a list from a MAP. A corpus magazine paints city
    markers of six different sizes, from 1.3pt to 11.8pt, each near a place
    name — and without the size and left-edge agreement it scored 57 "items" on
    two pages, all of them the same few names counted over and over."""
    names = ["Sarobi", "Kabul", "TAJIKISTAN", "UZBEKISTAN"]
    lines = [line(t, 250.0 + 30 * n, 300.0 + 30 * n, 500.0 - 40 * n)
             for n, t in enumerate(names)]
    # Markers at six left edges and six sizes, as the real map paints them.
    marks = [disc(l.x0 - 8, (l.y0 + l.y1) / 2, size)
             for l, size in zip(lines, (1.3, 2.4, 3.7, 11.8))]
    assert bullet_columns(lines, marks) == set()


def test_one_mark_cannot_claim_the_same_line_twice():
    """1:1 pairing. Six markers along one latitude all reach the same place
    name, and without this every one of them counted as an item."""
    only = line("Kabul", 300.0, 340.0, 500.0)
    middle = (only.y0 + only.y1) / 2
    marks = [disc(290.0, middle) for _ in range(6)]
    assert bullet_columns([only], marks) == set()


def test_two_items_are_not_a_list():
    """`INDENTED_BLOCK_MIN_LINES` — the same floor `indented_runs` uses, and for
    the same reason: two lines can agree by chance. A 19th-century novel in the
    corpus offers exactly two, on its title-page list of other works."""
    lines, marks = a_list()
    assert bullet_columns(lines[:2], marks[:2]) == set()


def test_a_mark_to_the_RIGHT_of_the_text_is_not_a_bullet():
    """A bullet stands to the left of the item it marks. A mark on the other
    side is a chart's dot or the end of a leader, and the gap must be positive
    for the pairing to happen at all."""
    lines, _ = a_list()
    marks = [disc(l.x1 + 4, (l.y0 + l.y1) / 2) for l in lines]
    assert bullet_columns(lines, marks) == set()


# ── …and what the container writes (D-508) ──────────────────────────────────

def test_a_run_of_bullet_blocks_becomes_one_list():
    blocks = [
        Block("paragraph", "In these situations we must:", 28),
        Block("paragraph", "Sweep the step.", 28, inset=True, bullet=True),
        Block("paragraph", "Hang the coats.", 28, inset=True, bullet=True),
        Block("paragraph", "Mend the gate.", 28, inset=True, bullet=True),
        Block("paragraph", "We must cultivate mental stillness.", 28),
    ]
    xhtml = blocks_to_xhtml(blocks, "A Book")
    assert "<ul>\n<li>Sweep the step.</li>" in xhtml
    assert "<li>Mend the gate.</li>\n</ul>" in xhtml
    # …and the prose on either side is untouched.
    assert "<p>In these situations we must:</p>" in xhtml
    assert "<p>We must cultivate mental stillness.</p>" in xhtml


def test_the_printed_bullet_is_not_written_back_into_the_words():
    """`<li>` says "item" in markup. A bullet re-inserted as a character would
    be translated, counted and paid for as a word."""
    blocks = [Block("paragraph", "Hang the coats.", 28, inset=True, bullet=True)
              for _ in range(3)]
    xhtml = blocks_to_xhtml(blocks, "A Book")
    assert "•" not in xhtml
    assert "<li>Hang the coats.</li>" in xhtml


def test_a_list_that_ends_the_document_is_still_closed():
    blocks = [Block("paragraph", "Only item.", 28, inset=True, bullet=True)]
    xhtml = blocks_to_xhtml(blocks, "A Book")
    assert xhtml.count("<ul>") == 1
    assert xhtml.count("</ul>") == 1
    assert xhtml.index("</ul>") < xhtml.index("</body>")


def test_a_bare_li_is_a_block_to_the_translator():
    """The item has to stay translatable, or the fix would silently drop the
    list out of the book. `translator._BLOCK_SELECTOR_NS` matches
    `//x:li[not(.//x:p) and not(.//x:li)]`."""
    from lxml import etree

    from app.translator import _find_paragraphs

    blocks = [Block("paragraph", f"Item {n}.", 28, inset=True, bullet=True)
              for n in range(3)]
    root = etree.fromstring(blocks_to_xhtml(blocks, "A Book").encode("utf-8"))
    found = [e.text for e in _find_paragraphs(root)]
    assert "Item 0." in found and "Item 2." in found


# ── …and the same shape without any bullet at all (D-509) ───────────────────

def test_an_epigraph_set_one_clause_per_line_is_not_one_paragraph():
    """The reported book's other complaint, and the one with no mark to read:
    seven italic clauses, each on its own line, each a finished sentence. The
    book's own published EPUB sets them as seven paragraphs."""
    from app.pdf_extract import per_line_runs

    clauses = [
        "Patient as somebody mending a fishing net.",
        "Quick as a swallow over open water.",
        "Heavy as a bell.",
        "Plain as new bread.",
        "Crooked as an orchard path.",
        "Quiet as a stairwell.",
        "Bright as a row of pans.",
    ]
    # Twelve lines of body, not four: `page_margin` reads the page's most
    # common left edge, and a page that is mostly quotation reports the
    # QUOTATION's indent as its margin — so nothing on it is pulled in.
    body = [line(f"An ordinary line of prose, number {n}.", 76.99, 528.4,
                 900.0 - 17 * n) for n in range(12)]
    quote = [line(t, 111.34, 111.34 + 6.9 * len(t), 430.0 - 17.25 * n)
             for n, t in enumerate(clauses)]
    tail = [line("The neighbours would say that she had mended it.",
                 76.99, 514.9, 290.0)]
    found = per_line_runs([*body, *quote, *tail])
    assert found == {id(l) for l in quote}


def test_a_wrapped_quotation_is_still_one_block():
    """The condition that keeps this off ordinary quoted prose: a wrapped
    quotation's lines end where the measure ran out, not where the sentence
    did — and two of them agreeing on a right edge means the block was set to a
    measure and is full to it."""
    from app.pdf_extract import per_line_runs

    # Twelve lines of body, not four: `page_margin` reads the page's most
    # common left edge, and a page that is mostly quotation reports the
    # QUOTATION's indent as its margin — so nothing on it is pulled in.
    body = [line(f"An ordinary line of prose, number {n}.", 76.99, 528.4,
                 900.0 - 17 * n) for n in range(12)]
    # Four lines full to one measure, the last stopping short as any last line
    # does — and every one of them ending on a full stop, which is the only way
    # this could be confused with the shape above.
    quote = [
        line("A quotation whose first line is full to its measure.",
             111.34, 470.7, 430.0),
        line("A second line, also full to that same measure.",
             111.34, 470.6, 412.0),
        line("A third line, full to it as well.", 111.34, 470.7, 395.0),
        line("And a fourth that stops short.", 111.34, 322.1, 378.0),
    ]
    assert per_line_runs([*body, *quote]) == set()


def test_two_clauses_are_not_a_list():
    """`indented_runs`' own floor — see `INDENTED_BLOCK_MIN_LINES`."""
    from app.pdf_extract import per_line_runs

    # Twelve lines of body, not four: `page_margin` reads the page's most
    # common left edge, and a page that is mostly quotation reports the
    # QUOTATION's indent as its margin — so nothing on it is pulled in.
    body = [line(f"An ordinary line of prose, number {n}.", 76.99, 528.4,
                 900.0 - 17 * n) for n in range(12)]
    pair = [line("Heavy as a bell.", 111.34, 254.5, 430.0),
            line("Plain as new bread.", 111.34, 246.2, 412.0)]
    assert per_line_runs([*body, *pair]) == set()


def test_a_run_whose_lines_do_not_all_finish_is_left_alone():
    """One line ending mid-clause is enough to say the block wraps."""
    from app.pdf_extract import per_line_runs

    # Twelve lines of body, not four: `page_margin` reads the page's most
    # common left edge, and a page that is mostly quotation reports the
    # QUOTATION's indent as its margin — so nothing on it is pulled in.
    body = [line(f"An ordinary line of prose, number {n}.", 76.99, 528.4,
                 900.0 - 17 * n) for n in range(12)]
    run = [line("Heavy as a bell.", 111.34, 254.5, 430.0),
           line("Plain as new bread and also rather", 111.34, 300.2, 412.0),
           line("longer than it first appeared.", 111.34, 280.4, 395.0)]
    assert per_line_runs([*body, *run]) == set()
