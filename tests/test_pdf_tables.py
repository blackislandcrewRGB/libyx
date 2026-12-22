"""A table's cells survive the join that makes prose readable.

`docs/PDF_OUTPUT_INVESTIGATION.md` §15: pdfminer hands Libyx each cell as its
own object at its own x, and `_merge_baseline_fragments` glues everything on a
shared baseline because that is what puts a justified line back together. A
table went through that join and came out as one run-on string —
"∼ 1 not ∨ 2 or ⊃ 3 If . . . then" — which is both unreadable and paid for as
prose.

The coordinates below are the real ones, read off `A Proof of Incompleteness` p. 65: three
columns at x=42, 139/165 and 234, eleven rows, and one cell that wraps onto a
second printed line. That page is also the one that made the question hard —
its middle column is 1, 2, 3 … 10, so every row cuts on a folio token and the
page qualified as a table of CONTENTS (`_CONTENTS_MIN_SHARE`), which switched
the folio split off and glued the cells together.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_epub import blocks_to_xhtml  # noqa: E402
from app.pdf_extract import (  # noqa: E402
    Block,
    TextLine,
    _merge_baseline_fragments,
    _table_regions,
    _baseline_groups,
)

#: The page's body type, and the leading its rows are set on.
SIZE = 9.0
LEADING = 11.0


def cell(text: str, x0: float, y1: float, size: float = SIZE) -> TextLine:
    """One cell, as pdfminer delivers it: its own object at its own x."""
    return TextLine(text=text, x0=x0, x1=x0 + 0.5 * size * len(text),
                    y0=y1 - size, y1=y1, size=size, page=65, base=y1 - size)


def a_table(rows: list[tuple[str, str, str]], top: float = 489.3) -> list[TextLine]:
    """`A Proof of Incompleteness` Table 2, to its own measure.

    The header's middle cell stands at x=139 and the body's at x=165, which is
    the page's own arrangement: the labels are set flush to their column, the
    numerals under them are centred in it. Kept rather than tidied, because a
    header that does not line up with its body is exactly what the corridor
    test has to survive.
    """
    lines: list[TextLine] = []
    for n, (left, middle, right) in enumerate(rows):
        y = top - LEADING * n
        lines.extend([cell(left, 42.0, y),
                      cell(middle, 139.0 if n == 0 else 165.0, y),
                      cell(right, 234.0, y)])
    return lines


TABLE_2 = [
    ("Constant Signs", "Gödel Number", "Meaning"),
    ("∼", "1", "not"),
    ("∨", "2", "or"),
    ("⊃", "3", "If . . . then"),
    ("∃", "4", "There is an . . ."),
    ("=", "5", "equals"),
]


def prose(text: str, y1: float) -> TextLine:
    """One line of the body, set to the page's full measure."""
    return TextLine(text=text, x0=42.0, x1=318.0, y0=y1 - 11.0, y1=y1,
                    size=11.0, page=65, base=y1 - 11.0)


def test_the_cells_come_back_as_cells():
    merged = _merge_baseline_fragments(a_table(TABLE_2))
    assert len(merged) == len(TABLE_2)
    assert merged[0].cells == ("Constant Signs", "Gödel Number", "Meaning")
    assert merged[1].cells == ("∼", "1", "not")
    assert merged[3].cells == ("⊃", "3", "If . . . then")


def test_the_line_text_is_byte_for_byte_what_it_always_was():
    """The whole safety argument: only the container reads `cells`.

    Every rule between here and the EPUB reads `text`, and if a row's text
    changed, each of them would be answering a different question than the one
    the corpus was measured on.
    """
    merged = _merge_baseline_fragments(a_table(TABLE_2))
    assert merged[1].text == "∼ 1 not"
    assert merged[0].text == "Constant Signs Gödel Number Meaning"


def test_two_rows_are_not_a_table():
    """A running head and its folio share a baseline too — see _TABLE_MIN_ROWS."""
    merged = _merge_baseline_fragments(a_table(TABLE_2[:2]))
    assert all(not line.cells for line in merged)


def test_two_columns_are_not_a_table():
    """A number and a chapter title is a CONTENTS list, and reading those wrong
    is what `_CONTENTS_MIN_SHARE` exists for. Deliberately narrow: see
    `_TABLE_MIN_COLUMNS`."""
    lines: list[TextLine] = []
    for n, (number, title) in enumerate([("1", "Democracy: Why or Why Not?"),
                                         ("2", "The Rule of the Many"),
                                         ("3", "Against Politics"),
                                         ("4", "Works Cited")]):
        y = 500.0 - LEADING * n
        lines.extend([cell(number, 42.0, y), cell(title, 165.0, y)])
    merged = _merge_baseline_fragments(lines)
    assert all(not line.cells for line in merged)


def test_prose_is_never_read_as_a_grid():
    """Three consecutive lines of the body carry no wide gaps at all."""
    lines = [prose("baskets ‘x’, ‘y’, ‘z’, etc., in which apples and", 334.9),
             prose("pears can be stacked overnight; the smaller baskets", 321.9),
             prose("‘r’, etc., in which walnuts can be stacked; and", 308.9)]
    merged = _merge_baseline_fragments(lines)
    assert all(not line.cells for line in merged)
    assert [l.text for l in merged] == [l.text for l in lines]


def test_the_columns_have_to_agree_down_the_run():
    """Rows with gaps in DIFFERENT places are not a grid.

    Three lines that each happen to carry one wide space — a heading beside a
    folio, then two lines of a poem set with a caesura — have a gap each, and
    nothing runs down the page between them. The corridor test is what says so.
    """
    lines = [cell("alpha", 42.0, 500.0), cell("one", 250.0, 500.0),
             cell("beta", 42.0, 489.0), cell("two", 120.0, 489.0),
             cell("gamma", 42.0, 478.0), cell("three", 290.0, 478.0)]
    merged = _merge_baseline_fragments(lines)
    assert all(not line.cells for line in merged)


def test_a_wrapped_cell_is_carried_into_the_row_above():
    """"The immediate" / "successor of" is one cell printed on two lines."""
    rows = TABLE_2 + [("s", "7", "The immediate")]
    lines = a_table(rows)
    lines.append(cell("successor of", 234.0, 489.3 - LEADING * len(rows)))
    merged = _merge_baseline_fragments(lines)
    assert len(merged) == len(rows)
    assert merged[-1].cells == ("s", "7", "The immediate successor of")
    assert merged[-1].text == "s 7 The immediate successor of"


def test_a_lone_line_at_the_margin_ends_the_table():
    """A wrapped cell is carried; the prose the table stopped for is not.

    Both arrive as one run on a baseline of their own. What separates them is
    WHERE: inside the last column, or back at the page's own margin.
    """
    lines = a_table(TABLE_2)
    lines.append(prose("Numerical variables are associated with primes.",
                       489.3 - LEADING * len(TABLE_2)))
    merged = _merge_baseline_fragments(lines)
    assert len(merged) == len(TABLE_2) + 1
    assert not merged[-1].cells
    assert merged[-1].text.startswith("Numerical variables")


def test_the_contents_rule_no_longer_sees_the_table_it_explains():
    """The regression this whole change had to avoid re-introducing.

    Table 2's middle column is bare numbers, so every row cuts on a folio token
    and the page qualified as a contents list — which turned the folio split
    OFF for the prose around it. Read as a table, those rows stop voting.
    """
    groups = _baseline_groups(a_table(TABLE_2))
    tabled = _table_regions(groups)
    assert set(tabled) == set(range(len(TABLE_2)))


def test_the_block_is_written_as_a_table():
    block = Block(kind="table", text="a b c d e f", page=65, size=SIZE,
                  cells=(("Sign", "Number", "Meaning"), ("∼", "1", "not")))
    xhtml = blocks_to_xhtml([block], "probe")
    assert "<table" in xhtml
    assert "<th>Sign</th><th>Number</th><th>Meaning</th>" in xhtml
    assert "<td>∼</td><td>1</td><td>not</td>" in xhtml


def test_a_cell_is_a_block_the_translator_can_see():
    """`translator._find_paragraphs` matches `//x:td[not(.//x:p)]`, so a bare
    cell is translated exactly as a publisher's own table is. A `<p>` inside
    would hide the cell from that selector and the words would never be sent."""
    from lxml import etree

    from app.translator import _find_paragraphs

    block = Block(kind="table", text="x", page=65, size=SIZE,
                  cells=(("Sign", "Meaning"), ("∼", "not")))
    xhtml = blocks_to_xhtml([block], "probe")
    root = etree.fromstring(xhtml.encode("utf-8"), etree.HTMLParser())
    found = ["".join(el.itertext()) for el in _find_paragraphs(root)]
    assert "Sign" in found and "not" in found


def test_a_single_row_table_writes_no_header():
    """`<th>` says "these are the labels for the rows below", and one row has
    none below it."""
    block = Block(kind="table", text="a b", page=65, size=SIZE,
                  cells=(("∼", "not"),))
    xhtml = blocks_to_xhtml([block], "probe")
    assert "<th>" not in xhtml
    assert "<td>∼</td><td>not</td>" in xhtml


# ── The page a table divided ────────────────────────────────────────────────
#
# `detect_columns` refuses a split whose gutter is too WIDE to be one. A table
# whose spacing is narrow slips through: `A Proof of Incompleteness` p. 66 sets two
# three-column tables with the stub at the body margin, leaving a 6pt corridor —
# 6.5% of the narrower column against a 50% limit — and the page passed as a
# two-column spread. Its rows were cut down the middle. See
# `_columns_unless_a_table_made_them`.

from app.pdf_extract import (  # noqa: E402
    Column,
    _columns_unless_a_table_made_them,
    detect_columns,
)


def wide(text: str, y1: float, x0: float = 42.0, x1: float = 318.0) -> TextLine:
    """One line of prose, set to the page's full measure."""
    return TextLine(text=text, x0=x0, x1=x1, y0=y1 - 11.0, y1=y1,
                    size=11.0, page=66, base=y1 - 11.0)


def test_a_page_divided_only_by_a_table_collapses_to_one_column():
    lines = a_table(TABLE_2, top=489.3)
    lines += [wide(f"prose line {n} running the whole measure", 420.0 - 13.0 * n)
              for n in range(12)]
    proposed = [Column(25.7, 117.8), Column(123.9, 324.2)]
    assert len(_columns_unless_a_table_made_them(lines, proposed)) == 1


def test_a_page_with_no_table_keeps_the_columns_it_was_given():
    """Nothing to take out, so nothing to reconsider — the question is never
    asked, which is what keeps this off every ordinary page."""
    lines = [wide(f"left {n}", 500.0 - 13.0 * n, 42.0, 150.0) for n in range(12)]
    lines += [wide(f"right {n}", 500.0 - 13.0 * n, 175.0, 300.0) for n in range(12)]
    proposed = [Column(42.0, 150.0), Column(175.0, 300.0)]
    assert _columns_unless_a_table_made_them(lines, proposed) == proposed


def test_real_columns_carrying_a_table_stay_columns():
    """The guard that matters. The magazine's THREE-column page does yield
    tabled lines and stays three columns without them, so the rule declines —
    finding a table is not enough, the split has to COLLAPSE without it."""
    lines = [wide(f"left column line {n}", 500.0 - 13.0 * n, 42.0, 150.0)
             for n in range(14)]
    lines += [wide(f"right column line {n}", 500.0 - 13.0 * n, 175.0, 300.0)
              for n in range(14)]
    # …and a small grid inside the left column, which must not license a merge
    # across the page.
    for n, row in enumerate([("a", "1", "x"), ("b", "2", "y"), ("c", "3", "z")]):
        y = 300.0 - 11.0 * n
        lines += [cell(row[0], 42.0, y), cell(row[1], 80.0, y),
                  cell(row[2], 120.0, y)]
    proposed = [Column(42.0, 150.0), Column(175.0, 300.0)]
    kept = _columns_unless_a_table_made_them(lines, proposed)
    assert kept == proposed, "a genuine two-column page lost its columns"


def test_the_rule_only_ever_runs_where_a_split_was_proposed():
    """`_read_page` asks it after `detect_columns`, never instead of it: a page
    that was already one column is not re-examined, so it cannot change."""
    lines = a_table(TABLE_2) + [wide("prose", 400.0)]
    assert len(detect_columns(lines)) < 2
