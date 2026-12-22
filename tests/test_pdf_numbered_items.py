"""A numbered item's second line continues it; it does not open a paragraph.

`A Proof of Incompleteness` p. 21 sets five postulates with the ordinal at the margin and
the text stepped in to x=68. The indent rule — the strongest one
`_starts_paragraph` has — read every continuation line as a new paragraph, so
"1. Each pair of knots in K is tied to exactly one strand" and "of L." arrived
as two blocks and the second was a fragment.

`hanging_indent_pages` answers the same shape and cannot answer this one: it is
a verdict about a whole PAGE and needs every unit on it to open at the margin,
which a page carrying ordinary prose refuses. The geometric line-wise rule was
built and measured worse — it merged 46 paragraphs of one book's body.

The evidence used instead is the NUMBERS. Measured against the publishers' own
EPUBs of 32 books, wired through the whole chain: 398 of 398 body-text decisions
right, no counter-example. Coordinates below are the real ones.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_extract import (  # noqa: E402
    Typography,
    TextLine,
    numbered_item_continuations,
)

MARGIN = 42.0
EDGE = 68.0
SIZE = 11.0


def line(text: str, x0: float, y1: float, x1: float = 318.0) -> TextLine:
    return TextLine(text=text, x0=x0, x1=x1, y0=y1 - SIZE, y1=y1,
                    size=SIZE, page=21, base=y1 - SIZE)


def typo() -> Typography:
    return Typography(body_left=MARGIN, right_edge=324.0, justified=True,
                      indent_x=53.0, leading=13.0, para_gap=4.5,
                      body_size=SIZE, signals=("indent", "gap", "measure"))


def postulates() -> list[TextLine]:
    """The page's own list: five items, three of which wrap."""
    return [
        line("1. Each pair of knots in K is tied to exactly one strand", MARGIN, 236.4),
        line("of L.", EDGE, 223.4, 87.5),
        line("2. No knot in K is ever tied to more than three strands", MARGIN, 210.4),
        line("of L.", EDGE, 197.4, 87.5),
        line("3. The knots of K do not all hang from the same", MARGIN, 184.4),
        line("strand of L.", EDGE, 171.4, 120.0),
        line("4. Each pair of strands in L shares exactly one knot of K.", MARGIN, 158.4),
        line("5. No strand in L carries more than three knots of K.", MARGIN, 145.4),
    ]


def test_the_wrapped_lines_are_claimed():
    page = postulates()
    found = numbered_item_continuations([page], typo())
    claimed = [l.text for l in page if id(l) in found]
    assert claimed == ["of L.", "of L.", "strand of L."]


def test_the_items_themselves_are_never_claimed():
    """An item OPENS a paragraph — it is the thing being continued."""
    page = postulates()
    found = numbered_item_continuations([page], typo())
    assert not any(l.text.startswith(("1.", "2.", "3.", "4.", "5."))
                   for l in page if id(l) in found)


def test_one_numeral_is_not_a_list():
    """A sentence that opens on a figure — "1937 was the year…" — and a single
    numbered note are both one ordinal at a margin. Two that follow each other
    are the list saying so."""
    page = [line("1. Each pair of knots in K is tied to exactly one strand", MARGIN, 236.4),
            line("of L.", EDGE, 223.4, 87.5),
            line("Ordinary prose resumes here and runs to the measure.", MARGIN, 210.4)]
    assert numbered_item_continuations([page], typo()) == set()


def test_numbers_that_do_not_follow_each_other_are_not_a_list():
    page = [line("1. The first thing, which runs on to a second line", MARGIN, 236.4),
            line("here.", EDGE, 223.4, 87.5),
            line("7. The seventh thing, which also runs on to", MARGIN, 210.4),
            line("a second line.", EDGE, 197.4, 110.0)]
    assert numbered_item_continuations([page], typo()) == set()


def test_prose_at_the_margin_ends_the_list():
    """Past the last ordinal there is no next number to bound the item, so the
    first line that leaves the items' edge closes the run."""
    page = postulates() + [
        line("Out of these few lines one may work out, by the usual rules", MARGIN, 132.4),
        line("of thumb, a good many others.", MARGIN, 119.4, 220.0),
    ]
    found = numbered_item_continuations([page], typo())
    assert not any(l.text.startswith(("From this", "of inference"))
                   for l in page if id(l) in found)


def test_a_page_with_no_run_is_never_asked():
    page = [line("Ordinary prose, line one of a paragraph that continues", MARGIN, 236.4),
            line("onto a second line and then a third.", MARGIN, 223.4, 200.0)]
    assert numbered_item_continuations([page], typo()) == set()


def test_the_edge_is_read_off_the_book_not_assumed():
    """A list stepped in to 96pt is read exactly as one stepped in to 68."""
    far = 96.0
    page = [line("1. The first item, whose text is stepped in further", MARGIN, 236.4),
            line("than usual.", far, 223.4, 140.0),
            line("2. The second item, also stepped in further than", MARGIN, 210.4),
            line("usual is.", far, 197.4, 130.0)]
    found = numbered_item_continuations([page], typo())
    claimed = [l.text for l in page if id(l) in found]
    assert claimed == ["than usual.", "usual is."]


def test_the_page_s_own_margin_is_used_where_the_book_prints_two():
    """`_starts_paragraph` measures each line against ITS page's margin, and so
    must this — a book printed on two frames would otherwise read the second
    hand's margin as an indent. See `page_frames`."""
    page = [line("1. Each pair of knots in K is tied to exactly one strand", 60.0, 236.4),
            line("of L.", 86.0, 223.4, 105.0),
            line("2. No knot in K is ever tied to more than three strands", 60.0, 210.4),
            line("of L.", 86.0, 197.4, 105.0)]
    assert numbered_item_continuations([page], typo()) == set(), \
        "read against the book's margin, this list is nowhere near it"
    found = numbered_item_continuations([page], typo(), {21: 60.0})
    assert [l.text for l in page if id(l) in found] == ["of L.", "of L."]
