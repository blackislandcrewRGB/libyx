"""Rebuilding paragraphs from lines — the step that decides the bill.

Step 2 of docs/PDF_TRANSLATION_INVESTIGATION.md §13.3. The failure this guards
against is invisible in the output: one `<p>` per LINE instead of per paragraph
keeps every word of the text and still costs ~5x the LLM calls (§4.2), strips the
model of sentence context, and weakens drift detection. Nothing about the
resulting EPUB looks wrong.

What these pin, in the order they were learned from 31 real books that exist in
both PDF and EPUB:

  1. No constant holds. Indents run 1–30 pt, leading 0.16–7.05 pt, and roughly a
     fifth of books are ragged-right, where the right margin carries no
     information at all. The thresholds are therefore READ OFF each book, and
     `measure_typography` is what these tests mostly exercise.
  2. A book carrying none of the three signals must SAY so rather than emit a
     paragraph per line — the expensive failure has to be detectable.
  3. pdfminer hands back one visual line as several fragments, out of order.
     Everything downstream reads the wrong line ends until they are remerged.
  4. A line-final hyphen is decided against the book's own vocabulary, not a
     dictionary, because the source language is one of 22.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataclasses import replace  # noqa: E402

from app.pdf_extract import (  # noqa: E402
    REFERENCE_MARK,
    Block,
    Column,
    TextLine,
    Typography,
    _changes_flow,
    _crosses_column,
    _join_hyphenated,
    _looks_like_heading,
    _merge_baseline_fragments,
    _read_page,
    _drop_subvisible,
    _margin_lines,
    _margin_rows,
    _apparatus_ends,
    _crosshead_ends,
    _crosshead_opens,
    _leading_gap,
    undecidable_hyphens,
    _letters,
    _font_face,
    _repair_inline_hyphens,
    second_elements,
    _starts_paragraph,
    _strip_furniture,
    _strip_stamped,
    _adrift_lines,
    _iter_text_lines,
    _ornament_fonts,
    _stacked_bands,
    _unruled_chart_seeds,
    _defer_boxed_inserts,
    _defer_captions,
    band_rules,
    build_vocabulary,
    detect_columns,
    find_ruled_boxes,
    extract_book,
    find_furniture,
    Folios,
    is_apparatus_text,
    _is_publisher_mark,
    folio_series,
    measure_typography,
    order_by_columns,
    read_pages,
)
from fixtures.build_pdf import book_pages, build_pdf  # noqa: E402

pytest.importorskip("pdfminer", reason="pdfminer.six drives the extractor")

BODY_LEFT = 72.0
MEASURE = 540.0


def line(text: str, *, x0: float = BODY_LEFT, x1: float = MEASURE,
         y: float = 700.0, size: float = 12.0, page: int = 0,
         font: str = "", font_share: float = 1.0,
         colour: tuple[float, ...] = (), colour_share: float = 1.0) -> TextLine:
    return TextLine(text=text, x0=x0, x1=x1, y0=y, y1=y + 10, size=size, page=page,
                    font=font, font_share=font_share,
                    colour=colour, colour_share=colour_share)


def typography(**overrides) -> Typography:
    """A Typography with sane defaults, so a new field does not rewrite 10 tests."""
    values = dict(body_left=BODY_LEFT, right_edge=MEASURE, justified=True,
                  indent_x=BODY_LEFT + 18, leading=4.0,
                  para_gap=8.0, body_size=12.0,
                  signals=("indent", "gap", "measure"))
    values.update(overrides)
    return Typography(**values)


def column(texts, *, leading: float = 4.0, indent_first: float | None = None,
           short_last: bool = True, page: int = 0, top: float = 700.0):
    """A running column of lines, top to bottom, in reading order."""
    out = []
    y = top
    for index, text in enumerate(texts):
        x0 = indent_first if (index == 0 and indent_first is not None) else BODY_LEFT
        x1 = MEASURE if not (short_last and index == len(texts) - 1) else MEASURE - 150
        out.append(line(text, x0=x0, x1=x1, y=y, page=page))
        y -= 10 + leading
    return out


# ── Finding 1: the thresholds are read off the book ─────────────────────────

def test_typography_learns_an_indent_it_was_not_told_about():
    """Indent width is a property of the book: 1 pt in one, 30 pt in another."""
    for delta in (6.0, 18.0, 30.0):
        pages = [column(["a" * 60, "b" * 60, "c" * 60, "d" * 60],
                        indent_first=BODY_LEFT + delta, page=p) for p in range(8)]
        typo = measure_typography(pages)
        assert typo.indent_x == pytest.approx(BODY_LEFT + delta, abs=1.0), (
            f"indent of {delta} pt not found")
        assert "indent" in typo.signals


def test_typography_reports_a_ragged_right_book_as_unjustified():
    """~1 in 5 corpus books is ragged-right; there the measure means nothing."""
    ragged = []
    for page_no in range(8):
        y = 700.0
        for index in range(10):
            # Line ends scattered over 90 pt — no measure to speak of.
            ragged.append(line(f"line {index} of page {page_no}",
                               x1=MEASURE - (index * 9) % 90, y=y, page=page_no))
            y -= 14
    typo = measure_typography([ragged])
    assert not typo.justified
    assert "measure" not in typo.signals


def test_typography_finds_the_measure_in_a_justified_book():
    pages = [column(["x" * 60] * 8, short_last=False, page=p) for p in range(8)]
    typo = measure_typography(pages)
    assert typo.justified
    assert "measure" in typo.signals
    assert typo.right_edge == pytest.approx(MEASURE, abs=1.0)


def test_a_uniform_gap_is_not_a_paragraph_gap():
    """If every line break clears the threshold, the gap says nothing.

    Three corpus books have perfectly uniform leading. A rule that fires on every
    break would cut the book into one paragraph per line — the exact failure this
    module exists to avoid — so the signal must switch itself off.
    """
    pages = [column(["x" * 60] * 10, leading=4.0, short_last=False, page=p)
             for p in range(8)]
    typo = measure_typography(pages)
    assert typo.para_gap is None
    assert "gap" not in typo.signals


def test_a_tightly_set_book_gets_headroom_the_ratio_does_not_give_it():
    """`PARA_GAP_FACTOR` is a RATIO, so on a book set with a point of white
    space between its lines it leaves 0.6pt of headroom — less than the noise in
    the measurement it reads. `_leading_gap` measures between BOXES, and a box
    is as tall as the ink in it: one journal's line holding only "theory."
    stands 2.15pt lower than a line carrying capitals, cleared a 2.40pt
    threshold, and the last word of the paragraph became a paragraph.

    The floor removed all four of that paper's remaining mid-sentence blocks and
    two of the magazine's three cut sentences, and moved 7 of the 26 corpus
    books by a handful of blocks each.
    """
    def spaced(leading: float, page: int) -> list[TextLine]:
        """Two paragraphs, the second opened by a gap of a whole extra line."""
        first = column(["x" * 60] * 6, leading=leading, page=page)
        second = column(["y" * 60] * 6, leading=leading, page=page,
                        top=first[-1].y0 - (10 + leading) * 2)
        return [*first, *second]

    tight = [spaced(1.5, p) for p in range(6)]
    typo = measure_typography(tight)
    assert typo.leading == pytest.approx(1.5, abs=0.1)
    assert typo.para_gap == pytest.approx(4.0, abs=0.1), \
        "1.5 + 2.5, not 1.5 x 1.6"
    # …and a loosely set book keeps the ratio, which is the larger of the two
    # there and the number every book on the corpus was measured with.
    loose = [spaced(14.0, p) for p in range(6)]
    assert measure_typography(loose).para_gap == pytest.approx(22.4, abs=0.2)


# ── A journal's apparatus is not set to the body's measure (D-471) ──────────

def test_a_page_that_leaves_a_size_ragged_is_not_asked_the_measure_rule():
    """One article sets its declarations and reference list at 7.5pt RAGGED,
    ending anywhere between 245 and 292 against a body measure of 292.9. Most of
    those lines therefore "stopped short" of a measure they were never set to,
    and four of the paper's paragraphs were cut mid-sentence by it.

    Per PAGE and per SIZE, because one size answers for objects that have
    nothing to do with each other: a book's block quotes are justified at 9pt
    and its back matter is ragged at 9pt.
    """
    from app.pdf_extract import ragged_sizes

    def ragged_page(number: int) -> list[TextLine]:
        return [line("apparatus", x1=MEASURE - (i * 7) % 45, y=700.0 - 10 * i,
                     size=7.5, page=number) for i in range(14)]

    def justified_page(number: int) -> list[TextLine]:
        return [line("prose", x1=MEASURE, y=700.0 - 10 * i, size=7.5,
                     page=number) for i in range(14)]

    assert ragged_sizes([ragged_page(7)], 9.8) == {(7, 7.5)}
    assert ragged_sizes([justified_page(7)], 9.8) == frozenset()
    # …the BODY's own size is never asked — `measure_typography` already
    # answered that, on a sample chosen to be body.
    body_sized = [line("prose", x1=MEASURE - (i * 7) % 45, y=700.0 - 10 * i,
                       size=9.8, page=7) for i in range(14)]
    assert ragged_sizes([body_sized], 9.8) == frozenset()
    # …and a handful of lines cannot tell a rag from short paragraphs.
    assert ragged_sizes([ragged_page(7)[:6]], 9.8) == frozenset()


def test_a_subheading_in_the_apparatus_own_face_still_ends_the_block():
    """`_crosshead_ends` asks whether the line under the heading returns to the
    BODY face — and a journal's apparatus has a body of its own. One article
    sets its declarations in myriadpro-light with the subheadings in
    myriadpro-semibold, against a body in warnockpro-regular.

    Same family, and the heading the HEAVIER of the two. Without the weight
    test a wholly italic line inside a paragraph is a heading, and one paper's
    Latin quotations opened two paragraphs mid-sentence.
    """
    from app.pdf_extract import _crosshead_ends

    typo = replace(typography(body_size=9.8), body_font="warnockpro-regular")
    edges = {7: MEASURE - BODY_LEFT}

    def apparatus(text: str, font: str, x1: float) -> TextLine:
        return replace(line(text, x1=x1, y=700.0, size=7.5, page=7), font=font)

    heading = apparatus("Funding", "myriadpro-semibold", BODY_LEFT + 40)
    under = apparatus("No funding was received.", "myriadpro-light", MEASURE)
    assert _crosshead_ends([heading], under, typo, edges, True)
    # …not offered to a book, which is where it has not been measured.
    assert not _crosshead_ends([heading], under, typo, edges, False)
    # …and an italic line inside a paragraph is not a heading: it names no
    # weight, so it compares equal to its own roman.
    italic = apparatus("(Dei potentia est ipsa ipsius essentia)",
                       "bookantiqua-italic", BODY_LEFT + 40)
    roman = apparatus("is identified with His power.", "bookantiqua", MEASURE)
    assert not _crosshead_ends([italic], roman, typo, edges, True)


# ── Finding 2: a book with no signal must say so ────────────────────────────

def test_a_book_with_no_signals_is_reported_not_shredded():
    """The expensive failure has to be detectable by the caller."""
    flat = []
    for page_no in range(6):
        y = 700.0
        for index in range(10):
            # No indent, uniform leading, ragged right: nothing to go on.
            flat.append(line(f"page {page_no} line {index}",
                             x1=MEASURE - (index * 7) % 80, y=y, page=page_no))
            y -= 14
    typo = measure_typography([flat])
    assert typo.signals == ()
    assert not typo.usable


# ── Finding 3: fragments of one visual line ─────────────────────────────────

def test_fragments_of_one_line_are_remerged_in_reading_order():
    """pdfminer splits a justified line at a wide word gap, and reverses it.

    Taken from a real corpus book: "perfect happiness. We won't" came back as
    two pieces, the right-hand one first. Up to 21% of lines in some books.
    """
    pieces = [
        TextLine("happiness. We won't", x0=200.0, x1=380.0, y0=500.0, y1=512.0,
                 size=12.0, page=0),
        TextLine("perfect", x0=72.0, x1=130.0, y0=500.0, y1=512.0, size=12.0, page=0),
    ]
    merged = _merge_baseline_fragments(pieces)
    assert len(merged) == 1
    assert merged[0].text == "perfect happiness. We won't"
    assert merged[0].x0 == 72.0 and merged[0].x1 == 380.0


def test_an_initial_capital_does_not_swallow_the_lines_beside_it():
    """A drop cap is one character of a line and three lines tall.

    Merged on the bounding box it takes the two lines under it with it, and the
    dehyphenation that runs between lines then has no break left to repair:
    "sent American spe-" + "cial forces" came out as "spe- cial". Real
    coordinates, from the opening line of a leader.
    """
    cap = TextLine(text="WHEN OLD CAPTAIN HALVORSEN hired three spe-",
                   x0=31.46, x1=277.45, y0=602.72, y1=629.35, size=9.5,
                   page=0, base=619.85)
    below = TextLine(text="cial carpenters to raise the harbour's bell, Nicolas Ma-",
                     x0=56.23, x1=277.45, y0=606.33, y1=615.83, size=9.5,
                     page=0, base=606.33)
    assert cap.has_initial and not below.has_initial
    merged = _merge_baseline_fragments([cap, below])
    assert [m.text for m in merged] == [cap.text, below.text]


def test_lines_on_different_baselines_are_not_merged():
    stacked = [
        TextLine("first line", x0=72.0, x1=300.0, y0=520.0, y1=532.0, size=12.0, page=0),
        TextLine("second line", x0=72.0, x1=300.0, y0=500.0, y1=512.0, size=12.0, page=0),
    ]
    merged = _merge_baseline_fragments(stacked)
    assert [m.text for m in merged] == ["first line", "second line"]


# ── Columns: the failure a magazine made unmissable ─────────────────────────

def columnar_page(n_lines: int = 12, gutter: float = 12.0,
                  width: float = 160.0, page: int = 0) -> list[TextLine]:
    """Three columns of text, all sharing the same baselines — a magazine page."""
    out: list[TextLine] = []
    for column in range(3):
        x0 = BODY_LEFT + column * (width + gutter)
        y = 700.0
        for index in range(n_lines):
            out.append(TextLine(text=f"column {column} line {index} of this page",
                                x0=x0, x1=x0 + width, y0=y, y1=y + 10,
                                size=9.0, page=page))
            y -= 12
    return out


def test_three_columns_are_found():
    columns = detect_columns(columnar_page())
    assert len(columns) == 3, f"found {len(columns)} columns"
    assert columns[0].x1 < columns[1].x0 < columns[1].x1 < columns[2].x0


def test_a_single_column_page_is_left_alone():
    """The fix must be a no-op on the books that already worked.

    Every novel in the corpus is single-column, and reordering one would be a
    regression dressed as a feature.
    """
    page = column(["a full line of ordinary running prose here"] * 20,
                  short_last=False)
    assert len(detect_columns(page)) == 1
    assert [l.text for l in _read_page(page)] == [l.text for l in page]


def test_columns_are_read_down_not_across():
    """The bug itself: sorting by (-y, x) interleaves three unrelated sentences.

    Real output before this existed, from one page of a news magazine:
        "walk in groups. Malaysia's government cerns about a haze episode
         comparable to Japan now routinely turns away or detai…"
    """
    read = [l.text for l in _read_page(columnar_page())]
    first_column = [t for t in read if t.startswith("column 0")]
    assert read[:len(first_column)] == first_column, (
        f"columns were read across, not down: {read[:4]}")


def test_a_chart_label_is_not_welded_to_the_prose_it_shares_a_baseline_with():
    """A chart drawn across the gutter narrows the column beside it, and a line
    of body text then shares a baseline with the chart's axis label. Welded, the
    joined line takes the MEDIAN of the two sizes — so it comes out smaller than
    the page's body type and is read as the chart's, carrying the prose inside it
    to the foot of the page. Three faults in one article, from one weld.
    """
    pieces = [
        TextLine("crates to the ferry. But the crew has so far only",
                 x0=72.0, x1=254.0, y0=500.0, y1=509.0, size=9.5, page=0),
        TextLine("Inverted scale",
                 x0=271.0, x1=309.0, y0=501.0, y1=508.0, size=7.0, page=0),
    ]
    merged = _merge_baseline_fragments(pieces)
    assert len(merged) == 2, f"the axis label was welded into the prose: {merged[0].text!r}"
    assert merged[0].size == 9.5, "the prose line's own type size was averaged away"


def test_a_line_that_changes_size_against_the_word_beside_it_is_still_one_line():
    """The gap is half the evidence. A run-in opening set in small capitals, a
    superscript note mark — one printed line legitimately changes size, and it
    does so against the word beside it, not across a chart.
    """
    pieces = [
        TextLine("THE WARNINGS", x0=72.0, x1=138.0, y0=500.0, y1=509.0,
                 size=7.5, page=0),
        TextLine("were unmistakable. A long, wet harvest was coming",
                 x0=141.0, x1=318.0, y0=500.0, y1=509.0, size=9.5, page=0),
    ]
    merged = _merge_baseline_fragments(pieces)
    assert len(merged) == 1, "a run-in opening was split off its own sentence"


def test_two_short_cells_at_different_sizes_are_left_alone():
    """Size and gap alone cut far more than the chart labels the rule is for.
    Over 228 corpus PDFs they moved 49 books — a table's cells, an RPG character
    sheet's fields, an OCR layer arriving as loose characters. All of those are
    SHORT on both sides of the gap; the fault is a long line of set prose with a
    label parked beside it. See `FRAGMENT_PROSE_CHARS`.
    """
    pieces = [
        TextLine("STR 14", x0=72.0, x1=104.0, y0=500.0, y1=509.0, size=9.0, page=0),
        TextLine("DEX 11", x0=180.0, x1=208.0, y0=501.0, y1=507.0, size=7.0, page=0),
    ]
    assert len(_merge_baseline_fragments(pieces)) == 1, \
        "two short fields on one row were read as prose and a label"


def test_a_label_beside_a_line_of_prose_is_still_cut_when_it_is_long():
    """…and the guard above must not close the rule. A chart's unit line runs to
    a few words — "Price of rope, metres per crown" is 31 characters — so the
    label side is bounded at a label's length, not at a word's.
    """
    pieces = [
        TextLine("will five corners of the old market, from pottery",
                 x0=72.0, x1=254.0, y0=500.0, y1=509.0, size=9.5, page=0),
        TextLine("Price of rope, metres per crown",
                 x0=271.0, x1=351.0, y0=501.0, y1=508.0, size=7.0, page=0),
    ]
    assert len(_merge_baseline_fragments(pieces)) == 2, \
        "a chart's unit line was welded into the prose beside it"


def test_a_contents_row_keeps_its_page_number_even_at_another_size():
    """The same shape means the opposite thing on a contents page — the number is
    the other half of the row, not furniture. `split` is already false there, and
    the size cut has to be under it, which is why it cannot live in
    `_baseline_groups` where the folio rule's own protection cannot reach it.
    """
    rows = []
    for n, (title, page) in enumerate([("The Concept of Authority", "3"),
                                       ("The Concept of Autonomy", "12"),
                                       ("Unanimous Direct Democracy", "22"),
                                       ("Representative Democracy", "27"),
                                       ("Majoritarian Democracy", "38")]):
        y = 500.0 - n * 14.0
        rows.append(TextLine(title, x0=72.0, x1=220.0, y0=y, y1=y + 9.8,
                             size=9.8, page=0))
        rows.append(TextLine(page, x0=290.0, x1=300.0, y0=y, y1=y + 8.8,
                             size=8.8, page=0))
    merged = _merge_baseline_fragments(rows)
    assert len(merged) == 5, "a contents row came apart from its page number"
    assert merged[0].text.endswith("3")


def test_fragments_are_not_merged_across_a_gutter():
    """Three columns share every baseline; merging by baseline glues them."""
    merged = _read_page(columnar_page())
    assert all(t.text.count("column") == 1 for t in merged), (
        "text from two columns ended up on one line")


def test_columns_are_slid_onto_one_origin():
    """Indents and the measure are facts about the COLUMN, not the page.

    Left alone, column 2 and 3 start hundreds of points right of the body
    margin, so their first line reads as indented and opens a spurious
    paragraph at every column break — cutting a sentence in half.
    """
    read = _read_page(columnar_page())
    lefts = {round(l.x0) for l in read}
    assert len(lefts) == 1, f"columns were not aligned: {sorted(lefts)}"


def test_a_narrow_marginal_note_does_not_split_the_page():
    """A pull quote is not a column, and splitting on one reorders for nothing."""
    page = column(["a full line of ordinary running prose here"] * 20,
                  short_last=False)
    page.append(TextLine("a note", x0=560.0, x1=600.0, y0=400.0, y1=410.0,
                         size=8.0, page=0))
    assert len(detect_columns(page)) == 1


def test_a_spanning_headline_does_not_hide_the_gutters():
    """A headline set across the full width crosses every gutter.

    A strict "nothing covers this x" test would then see one column on a page
    that plainly has three.
    """
    page = columnar_page()
    page.append(TextLine("A Headline Across The Whole Page", x0=BODY_LEFT,
                         x1=BODY_LEFT + 3 * 160 + 2 * 12, y0=730.0, y1=748.0,
                         size=18.0, page=0))
    assert len(detect_columns(page)) == 3


def test_nothing_is_lost_when_a_page_is_split_into_columns():
    """Every line must survive the reordering — dropping one deletes paid text."""
    page = columnar_page()
    page.append(TextLine("A Headline Across The Whole Page", x0=BODY_LEFT,
                         x1=BODY_LEFT + 3 * 160 + 2 * 12, y0=730.0, y1=748.0,
                         size=18.0, page=0))
    before = sorted(l.text for l in page)
    after = sorted(t for l in _read_page(page) for t in [l.text])
    assert len(after) == len(before)
    assert set(before) == set(after)


def test_display_type_crossing_a_gutter_does_not_hide_it():
    """Kickers, headlines and standfirsts all cross, and a count of them loses.

    The leader page that made this unmissable carried two articles: six display
    lines crossed one gutter against a floor of four, the page was read as one
    column, and its two columns came out interleaved line by line. Every one of
    them is alone at its height, which is what the coverage projection now asks.
    """
    page = columnar_page(n_lines=14)
    span = BODY_LEFT + 3 * 160 + 2 * 12
    middle = (BODY_LEFT + span) / 2
    for index, (text, size, width) in enumerate([
        ("Venezuela", 9.0, 40.0),
        ("Marco's method", 24.0, 168.0),
        ("America's efforts to restore Venezuelan democracy", 9.0, 364.0),
        ("Punishing Putin", 9.0, 61.0),
        ("The wrong weapon", 24.0, 203.0),
        ("Giving Donald Trump new tariff powers", 9.0, 274.0),
    ]):
        y = 730.0 + index * 20
        page.append(TextLine(text=text, x0=middle - width / 2, x1=middle + width / 2,
                             y0=y, y1=y + size, size=size, page=0))
    assert len(detect_columns(page)) == 3


def test_a_table_is_not_three_columns():
    """Its cells stand further apart than they are wide — that is not a gutter.

    Read as columns, a table is delivered as every sign, then every number, then
    every meaning, in three lists.
    """
    rows = [("~", "1", "not"), ("v", "2", "or"), ("=", "5", "equals"),
            ("0", "6", "zero"), ("s", "7", "the immediate successor of"),
            ("(", "8", "punctuation mark"), (")", "9", "punctuation mark")]
    page: list[TextLine] = []
    y = 700.0
    for _ in range(4):                      # enough rows to pass the line floor
        for sign, number, meaning in rows:
            for text, x0, width in ((sign, 42.0, 5.0), (number, 165.0, 4.0),
                                    (meaning, 234.0, 8.0 * len(meaning))):
                page.append(TextLine(text=text, x0=x0, x1=x0 + width,
                                     y0=y, y1=y + 9, size=9.0, page=0))
            y -= 11
    assert len(detect_columns(page)) == 1


def test_columns_of_wildly_different_widths_are_not_a_grid():
    """A page of endnotes, justified with word spaces wide enough to read as one.

    Every row breaks just after its short first word, the recurring hole 70pt
    from the margin looks like a gutter, and the "columns" come out 70pt and
    383pt wide. A grid does not do that.
    """
    page: list[TextLine] = []
    y = 700.0
    for index in range(30):
        page.append(TextLine(text=f"Word{index}", x0=77.0, x1=133.0,
                             y0=y, y1=y + 13, size=13.0, page=0))
        page.append(TextLine(text=f"the rest of endnote {index} runs to the measure",
                             x0=198.0, x1=535.0, y0=y, y1=y + 13, size=13.0, page=0))
        y -= 20
    assert len(detect_columns(page)) == 1


def test_a_sliver_joins_its_neighbour_instead_of_felling_the_page():
    """A strip holding a handful of lines is not a column — and abandoning the
    page's whole column structure over one is the wrong remedy.

    A magazine's contents page is plainly two halves, and its ragged right-hand
    titles read as three extra gutters. The slivers those left felled a page
    whose real layout the other gutters had found exactly, and the fallback
    merged every shared baseline ACROSS the centre: two unrelated listings came
    out on one line, 38 times.
    """
    from app.pdf_extract import _absorb_slivers

    lines = [line(f"{40 + i} A listed article", x0=BODY_LEFT,
                  x1=BODY_LEFT + 110.0, y=700.0 - 12.0 * i) for i in range(20)]
    lines += [line(f"{60 + i} Another listed article", x0=BODY_LEFT + 250.0,
                   x1=BODY_LEFT + 360.0, y=700.0 - 12.0 * i) for i in range(18)]
    # …and the two lines that ran long enough to leave a strip of their own.
    lines += [line("a title that overruns", x0=BODY_LEFT + 370.0,
                   x1=BODY_LEFT + 420.0, y=700.0 - 12.0 * i) for i in range(2)]
    found = [Column(BODY_LEFT, BODY_LEFT + 120.0),
             Column(BODY_LEFT + 250.0, BODY_LEFT + 362.0),
             Column(BODY_LEFT + 368.0, BODY_LEFT + 422.0)]

    columns = _absorb_slivers(found, lines)
    assert len(columns) == 2, \
        f"kept {len(columns)}: {[(c.x0, c.x1) for c in columns]}"
    assert columns[1].x0 == found[1].x0 and columns[1].x1 == found[2].x1, \
        "the sliver joined the wrong side"


def test_a_rule_across_two_columns_fences_off_what_is_below_it():
    """A page is not always the same shape all the way down.

    One letters page runs four columns and gives the lower half of the middle
    two to a single long letter. Read as plain columns the letter is spliced
    into its neighbours: its own sentence was cut at "Overall, the prime min-"
    and resumed forty lines later, with another correspondent in between.
    """
    page = columnar_page(n_lines=30)
    columns = detect_columns(page)
    # Across the second and third columns only — the first runs the full height.
    rules = [(columns[1].x0, columns[2].x1, 700.0 - 12.0 * 15 + 6.0)]

    cuts = band_rules(rules, columns, page)
    read = order_by_columns(page, columns, cuts)
    order = [l.text for l in read]
    above = order.index("column 1 line 14 of this page")
    below = order.index("column 1 line 15 of this page")
    third = order.index("column 2 line 0 of this page")
    assert above < third < below, (
        "the fenced-off region was read before the column beside it")


def test_a_rule_under_a_running_head_does_not_fence_anything_off():
    """45 of one issue's rules sit under a running head with 2-5 lines above
    them and 11 are real dividers with 26-73. Cutting at the first kind would
    put every column's second region after every column's first, for nothing."""
    page = columnar_page(n_lines=30)
    page.append(line("The Weekly Review August 15th 2026", x0=BODY_LEFT,
                     x1=BODY_LEFT + 200.0, y=740.0, size=8.0))
    rules = [(BODY_LEFT, BODY_LEFT + 500.0, 735.0)]
    assert band_rules(rules, detect_columns(page), page) == {}


def test_a_deferred_box_does_not_continue_the_paragraph_it_interrupted():
    """The seam a deferral leaves behind is invisible to every geometric rule."""
    prose = TextLine(text="the third-longest pollen inci-", x0=BODY_LEFT,
                     x1=MEASURE, y0=400.0, y1=412.0, size=12.0, page=0)
    heading = TextLine(text="ALSO IN THIS SECTION", x0=BODY_LEFT, x1=BODY_LEFT + 90,
                       y0=120.0, y1=132.0, size=12.0, page=0, aside=True)
    assert _changes_flow(prose, heading)
    assert not _changes_flow(None, prose)
    assert not _changes_flow(prose, prose)


def test_a_short_page_is_not_analysed_for_columns():
    """A title page has too few lines to infer a layout from."""
    assert len(detect_columns(column(["a line", "another line"]))) == 1


def test_a_line_beside_an_initial_capital_is_not_an_indent():
    """It is pushed right by the ornament, not stepped in by the typesetter."""
    typo = typography()
    cap = TextLine(text="WHEN OLD CAPTAIN HALVORSEN hired three spe-",
                   x0=BODY_LEFT, x1=MEASURE, y0=400.0, y1=440.0, size=12.0,
                   page=0, base=428.0)
    beside = line("cial carpenters to raise the dictator", x0=typo.indent_x,
                  y=386.0)
    plain = TextLine(text="an ordinary line ending the paragraph above",
                     x0=BODY_LEFT, x1=MEASURE, y0=400.0, y1=412.0, size=12.0,
                     page=0, base=400.0)
    assert not _starts_paragraph(cap, beside, typo), "the capital indented it"
    assert _starts_paragraph(plain, beside, typo), "a real indent still opens one"


def test_text_wrapped_around_a_picture_is_not_an_indent():
    """A paragraph opens AT the indent, not anywhere to the right of it.

    Text set around a picture steps in far further than a paragraph does — 64pt
    against 12 — and read as an opening it cuts a sentence in half at the top of
    every wrap.
    """
    typo = typography()
    before = line("the harbour office must report how much rope and tar it")
    wrapped = line("has ordered, how much has been carried to",
                   x0=typo.body_left + 64.0, y=686.0)
    assert not _starts_paragraph(before, wrapped, typo)
    # The paragraph indent itself still opens one, and so does a first line that
    # sits a little off it — books whose indent varies must not lose their
    # openings to this edge.
    assert _starts_paragraph(before, line("A new thought begins",
                                          x0=typo.indent_x, y=686.0), typo)
    assert _starts_paragraph(before, line("A new thought begins",
                                          x0=typo.indent_x + 10.0, y=686.0), typo)


def test_a_chart_axis_is_not_a_heading():
    """A magazine issue produced 250 "headings", most of them graph numbers.

    Bare numbers meet every geometric test for a heading — short, set clear of
    the body, isolated — and are none. chapter_detect._heading_like rejects the
    same shape downstream, so accepting it here only inflates the block count.
    """
    typo = typography()
    assert not _looks_like_heading([line("30", x0=300.0, x1=316.0)], typo)
    assert not _looks_like_heading([line("2024 25 26", x0=300.0, x1=360.0)], typo)
    assert _looks_like_heading([line("Chapter 30", x0=270.0, x1=340.0)], typo)


# ── Magazine furniture: boxes, printer's marks, multi-part running heads ────

def test_a_ruled_box_is_deferred_to_the_end_of_the_page():
    """An insert is not the next thing to read.

    Real output before this: the article ran "…the northern orchards ripen
    early, Halden is", then seven lines of a contents box, then "offering a
    different example…". The box is real text, so it is MOVED, never dropped —
    deleting it silently is the one error here invisible in the output.
    """
    page = columnar_page(n_lines=14)
    box_lines = []
    y = 120.0
    for index in range(6):
        box_lines.append(TextLine(text=f"{20 + index} A listed article",
                                  x0=BODY_LEFT + 172.0, x1=BODY_LEFT + 300.0,
                                  y0=y, y1=y + 10, size=9.0, page=0))
        y -= 15
    page.extend(box_lines)
    # Eight hairline rules across column 2, the way the magazine draws them.
    rules = [(BODY_LEFT + 172.0, BODY_LEFT + 332.0, 132.0 - 15.0 * i) for i in range(8)]

    read = _read_page(page, rules)
    texts = [l.text for l in read]
    listed = [t for t in texts if "A listed article" in t]
    assert listed, "the box was dropped instead of moved"
    first_listed = texts.index(listed[0])
    assert first_listed >= len(texts) - len(listed) - 1, (
        f"box still sits mid-page at {first_listed} of {len(texts)}")


def test_one_rule_is_not_a_box():
    """A heading underline is a single rule, and fencing off everything below it
    would swallow the article."""
    columns = detect_columns(columnar_page())
    assert find_ruled_boxes([(BODY_LEFT, BODY_LEFT + 160.0, 400.0)], columns) == []


def test_a_page_that_is_mostly_box_is_left_alone():
    """When nearly everything is "inside a box" the rules were a table frame,
    and reading them as an aside would defer the article itself."""
    page = column(["a full line of ordinary running prose here"] * 20,
                  short_last=False)
    rules = [(BODY_LEFT, MEASURE, 700.0 - 12.0 * i) for i in range(12)]
    assert [l.text for l in _read_page(page, rules)] == \
        [l.text for l in _read_page(page, [])]


def test_deferring_a_box_never_loses_a_line():
    """Moving is safe; dropping is not. Whatever the rules say, every line
    must still be there afterwards."""
    page = columnar_page(n_lines=14)
    rules = [(BODY_LEFT, BODY_LEFT + 160.0, 700.0 - 12.0 * i) for i in range(10)]
    before = sorted(l.text for l in page)
    after = sorted(l.text for l in _read_page(page, rules))
    assert after == before


def test_subvisible_text_is_dropped():
    """A printer's control mark is not for the reader.

    One magazine sets 'C002' in 1pt against a 9pt body, and because it sits at
    the top of a column it arrived glued to the front of the article.
    """
    typo = typography(body_size=9.0)
    page = [line("C002", size=1.0), line("real body text here", size=9.0),
            line("a footnote, smaller but meant to be read", size=7.0)]
    kept = _drop_subvisible([page], typo)[0]
    assert [l.text for l in kept] == ["real body text here",
                                      "a footnote, smaller but meant to be read"]


def test_a_running_head_in_several_pieces_is_all_furniture():
    """A folio, the publication and the section are set on ONE line.

    Taking a single line found one of them and left the others to be translated
    as body text — which is how a magazine's page numbers survived into the
    prose.
    """
    typo = typography(leading=1.0)
    page = [
        line("19", x0=BODY_LEFT, x1=BODY_LEFT + 12, y=732.0),
        line("The Weekly Review August 15th 2026", x0=200.0, x1=400.0, y=732.0),
        *column([f"body line {i} of the article" for i in range(10)], top=700.0),
    ]
    margin = _margin_lines(page, typo)
    assert {l.text for l in margin} >= {"19", "The Weekly Review August 15th 2026"}


# ── Homeless paragraphs: captions, chart headings, stamped-in text ──────────

def test_a_caption_under_a_picture_is_deferred_to_the_end_of_the_page():
    """A caption belongs to its picture, not to the column the picture sits in.

    Left in the flow it lands between the two halves of one sentence, because
    the column's prose runs straight past it: an issue read "…allows Congress to
    'make or al-", then a photo caption, then "ter those regulations".
    """
    page = columnar_page(n_lines=14)
    caption = TextLine(text="Why oh why", x0=BODY_LEFT, x1=BODY_LEFT + 70.0,
                       y0=520.0, y1=530.0, size=9.0, page=0)
    page.append(caption)
    picture = (BODY_LEFT, 532.6, BODY_LEFT + 160.0, 700.0)

    read = _read_page(page, [], [picture])
    assert [l.text for l in read][-1] == "Why oh why", "caption not carried to the foot"
    assert next(l for l in read if l.text == "Why oh why").aside, \
        "caption not marked, so the paragraph it interrupts stays closed"


def test_a_line_of_prose_below_a_picture_is_not_its_caption():
    """Text set beneath a picture keeps its place. Measured over one issue: the
    captions clear the picture by 2.6pt and the first line of prose by 10.9."""
    page = columnar_page(n_lines=14)
    picture = (BODY_LEFT, 700.0 - 12.0 * 3 - 11.0, BODY_LEFT + 160.0, 700.0)
    assert [l.text for l in _read_page(page, [], [picture])] == \
        [l.text for l in _read_page(page, [], [])]


def test_a_short_line_still_on_the_column_s_grid_is_prose_not_a_caption():
    """The gap alone cannot answer this, and no constant can be tuned to.

    Measured: one magazine's prose sits 8.35pt below a picture and one book's
    genuine "Figure 1.6" captions sit 6.94-7.15pt below theirs. What separates
    them is WHO placed the line — a caption is placed by its picture, and text
    resuming under a picture is placed by the column, which keeps its leading
    whatever is dropped into it. So a line still on the column's baseline grid
    is prose however close under the picture it sits.
    """
    page = columnar_page(n_lines=14)
    # The line three below the picture, set short — so the width test, which is
    # what normally saves prose here, cannot speak for it.
    short = next(l for l in page if l.y1 == 650.0 and l.x0 == BODY_LEFT)
    page[page.index(short)] = replace(short, x1=BODY_LEFT + 100.0)
    picture = (BODY_LEFT, 653.0, BODY_LEFT + 160.0, 700.0)

    carried = [l.text for l in _read_page(page, [], [picture]) if l.aside]
    assert not carried, f"prose on the column's own grid was deferred: {carried}"


def display_line(text: str, *, y: float, x0: float = 150.0, x1: float = 420.0,
                 font: str = "bookantiqua-bold", size: float = 12.0):
    line = TextLine(text=text, x0=x0, x1=x1, y0=y, y1=y + 12.0, size=size, page=0)
    return replace(line, font=font, font_share=1.0)


def test_a_centred_title_is_one_block_and_stops_at_its_byline():
    """Display type is centred and ragged by design, so every paragraph signal
    the body carries fires on every line of it. One journal article's three-line
    title came out as three paragraphs, the last of them the single word
    "QUATENUS". What holds the run together is one face, one size and one
    leading — and the leading, read off the run's own first two lines, is what
    stops it at the byline: 15.60pt inside the title, 31.11pt down to the name.
    """
    from app.pdf_extract import _continues_display_run

    typo = typography(body_size=12.0, body_font="bookantiqua")
    first  = display_line("THE SPINOZIST GOD VERSUS THE GOD OF JEWISH", y=678.0)
    second = display_line("PHILOSOPHY FROM THE MIDDLE AGES", y=662.4)
    third  = display_line("QUATENUS", y=646.8)
    byline = display_line("Jacques J. Rozenberg", y=615.7)

    assert _continues_display_run([first], first, second, typo)
    assert _continues_display_run([first, second], second, third, typo)
    assert not _continues_display_run([first, second, third], third, byline, typo), \
        "the byline steps twice as far and is not part of the title"


def test_the_body_face_is_never_a_display_run():
    """Otherwise every paragraph in the book would join the one before it."""
    from app.pdf_extract import _continues_display_run

    typo = typography(body_size=12.0, body_font="bookantiqua")
    a = display_line("ordinary prose, first line", y=400.0, font="bookantiqua")
    b = display_line("ordinary prose, second line", y=384.4, font="bookantiqua")
    assert not _continues_display_run([a], a, b, typo)


def test_apparatus_set_smaller_than_the_body_is_not_display_type():
    """A reference list is one face, one size and a perfectly even leading — and
    it is not a title. Without the floor, one article's bibliography merged from
    98 blocks into 36, one of them 2,945 characters holding four references.
    """
    from app.pdf_extract import _continues_display_run

    typo = typography(body_size=9.8, body_font="warnockpro-regular")
    a = display_line("1. Rest JR. Moral development: advances in", y=300.0,
                     font="minionpro", size=7.5)
    b = display_line("research and theory. New York: Praeger; 1986.", y=290.0,
                     font="minionpro", size=7.5)
    assert not _continues_display_run([a], a, b, typo)


def test_a_crosshead_with_no_letters_in_it_is_not_a_subheading():
    """A folio meets every test a crosshead has — alone on its line, in another
    face, short — and is a page number. `_looks_like_heading` already refuses
    the same shape for the same reason. Without the same refusal for crossheads,
    five page numbers in one journal article came out of article mode as
    subheadings reading "61".
    """
    from app.pdf_extract import _block_kind

    typo = typography(body_size=9.0)
    assert _block_kind([line("Brothers in arms", size=9.0)], typo, True) == "crosshead"
    assert _block_kind([line("61", size=9.0)], typo, True) == "paragraph"
    # …and the answer is still only asked when the face rule said so.
    assert _block_kind([line("Brothers in arms", size=9.0)], typo, False) == "paragraph"


def test_a_line_set_apart_in_the_body_s_own_weight_is_not_a_subheading():
    """The city under a reader's signature is not a heading of the letters page.

    `Houston`, set in `reviewserif-lightitalic` under `CHARLES HOLTSCLAW`,
    was published as one: alone on its line, wholly in a face that is not the
    body's, short of the measure — every geometric test a crosshead has. What it
    is not is HEAVIER. An italic names no weight, so it compares equal to its own
    roman, which is exactly why the test is on the face name.
    """
    from app.pdf_extract import _block_kind

    typo = typography(body_size=9.0, body_font="reviewserif-light")
    heading = line("Brothers in arms", size=9.0, font="reviewserif-semibold")
    city = line("Houston", size=9.0, font="reviewserif-lightitalic")
    assert _block_kind([heading], typo, True) == "crosshead"
    assert _block_kind([city], typo, True) == "paragraph"
    # …but the block still ENDS there. A caption or a signature set apart from
    # the body is its own block whatever we call it — refusing that welded 19
    # figure captions onto the paragraphs under them in one book.


def test_an_unnamed_face_does_not_silently_refuse_every_crosshead():
    """A PDF that embeds no font names cannot answer the weight question.

    An unanswered question must not read as "no": the document would lose every
    subheading it has, silently, and nothing in the output would show why.
    """
    from app.pdf_extract import _block_kind

    named = typography(body_size=9.0, body_font="reviewserif-light")
    unnamed = typography(body_size=9.0, body_font="")
    faceless = line("Brothers in arms", size=9.0)
    assert _block_kind([faceless], unnamed, True) == "crosshead"
    assert _block_kind([faceless], named, True) == "crosshead"


def test_a_crosshead_inside_an_all_bold_box_is_found_by_its_colour():
    """A boxed feature set wholly in the crosshead's own semibold.

    There is no change of face anywhere in it, so nothing that reads the FACE
    can find its heading — and a magazine's second way of setting a subheading
    apart is colour. Two shapes in one issue: `The ponds in winter`, which heads
    a box printed entirely in bold, and `Housewarming`, whose paragraph opens
    on a bold run-in in the crosshead's own face. (The strings are public
    domain stand-ins; what the test needs is the colour and the face — D-643.)
    """
    from app.pdf_extract import _crosshead_ends

    typo = typography(body_size=9.0, body_font="reviewserif-light")
    edges = {0: MEASURE - BODY_LEFT}
    red, grey = (0.89, 0.0, 0.058), (0.102, 0.101, 0.095)
    crosshead = line("The ponds in winter", size=9.0, x1=BODY_LEFT + 78,
                     font="reviewserif-semibold", colour=red)
    box_body = line("The village in winter", size=9.0,
                    font="reviewserif-semibold", colour=grey)
    assert _crosshead_ends([crosshead], box_body, typo, edges)
    # …and the same two lines in one colour are one block, as they were before.
    same = replace(crosshead, colour=grey)
    assert not _crosshead_ends([same], box_body, typo, edges)


def test_a_hyperlink_is_a_colour_change_and_is_not_a_subheading():
    """Colour alone is what a LINK is; colour plus a heavier face is a crosshead.

    Without the weight test in the colour branch, a book of endnotes broke
    before all 24 of its URLs and cut every citation in two.
    """
    from app.pdf_extract import _crosshead_ends

    typo = typography(body_size=9.0, body_font="georgia")
    edges = {0: MEASURE - BODY_LEFT}
    citation = line('Wood, "Habits Across the Lifespan," 2006,', size=9.0,
                    x1=BODY_LEFT + 90, font="georgia", colour=(0.0, 0.0, 0.0))
    url = line("https://www.researchgate.net/publication/315552294", size=9.0,
               font="georgia", colour=(0.0, 0.0, 0.93))
    assert not _crosshead_ends([citation], url, typo, edges)


def test_a_ligature_is_two_letters_by_the_time_anything_reads_the_text():
    """"ﬁrst" is one codepoint and the reader, the translator and the search box
    all need two. 712 of them in one 80-page issue, across 316 distinct words.

    Only the presentation-forms block, never NFKC: full compatibility folding
    also rewrites an ellipsis into three periods and the spaces a typesetter
    chose.
    """
    from app.pdf_extract import _fold_ligatures

    assert _fold_ligatures("ﬁrst inﬂation ofﬁce eﬀort") == "first inflation office effort"
    assert _fold_ligatures("waiting…") == "waiting…"
    assert _fold_ligatures("naïve — 3½") == "naïve — 3½"


def test_a_page_wide_headline_does_not_stretch_its_column_s_measure():
    """The width test has to keep working on a page that carries a headline.

    `Column.holds` judges a line by its midpoint, so a headline set across two
    columns is owned by one of them — and it is far wider than the prose beneath
    it. Measuring the column against the widest line it HOLDS therefore lifted
    the limit above every body line on the page, which left the width test unable
    to reject anything and the caption rule deciding on the vertical gap alone.
    On a real issue that carried off "Iranian-backed Houthi rebels", the first
    line of an article, to a photograph that has no caption at all — and magazine
    mode then dropped it for being a short aside.
    """
    page = columnar_page(n_lines=14)
    page.append(TextLine(text="The world this week Politics",
                         x0=BODY_LEFT, x1=BODY_LEFT + 252.0,
                         y0=716.0, y1=730.0, size=18.0, page=0))
    picture = (BODY_LEFT, 700.0 - 12.0 * 3 - 11.0, BODY_LEFT + 160.0, 700.0)
    read = _read_page(page, [], [picture])
    carried = [l.text for l in read if l.aside]
    assert not carried, f"prose carried off as a caption: {carried}"


def test_notes_at_a_page_foot_are_carried_to_the_end_of_it():
    """A note is an aside the eye drops to and returns from. Read in place it
    lands between the last sentence of the page and its own second half on the
    page after — measured over three journal articles, 11 sentences arrive in
    two halves that way. `extract_book` already holds the interrupted paragraph
    OPEN across an aside, which is why they are MARKED and not merely moved.
    """
    from app.pdf_extract import _defer_footnotes

    page = column([f"body line {i} of the article" for i in range(9)], top=700.0)
    notes = [line("7 In the Short Treatise, Spinoza asserted that", size=10.0,
                  y=560.0 - 12 * i) for i in range(3)]
    read = _defer_footnotes(page + notes, [])
    assert [l.aside for l in read[-3:]] == [True, True, True]
    assert not any(l.aside for l in read[:-3]), "body text was carried off"
    assert [l.text for l in read[:-3]] == [l.text for l in page]


def test_a_folio_below_the_notes_does_not_hide_them():
    """The page number sits BELOW the notes and is set in the body's own size,
    so walking up from the bottom hit it first and found nothing — 23 notes in
    one journal stayed in the flow because a "61" stood under them."""
    from app.pdf_extract import _defer_footnotes

    page = column([f"body line {i} of the article" for i in range(9)], top=700.0)
    notes = [line("8 Yosef ben Shlomo pointed out that Spinoza", size=10.0, y=560.0)]
    folio = [line("61", size=12.0, y=520.0)]
    read = _defer_footnotes(page + notes + folio, [])
    assert [l.text for l in read if l.aside] == \
        ["8 Yosef ben Shlomo pointed out that Spinoza"]


def test_a_column_that_is_all_apparatus_has_no_notes_in_it():
    """Apparatus needs prose ABOVE it: that is what makes it apparatus rather
    than the column's own content. A column of nothing but small type is a
    sidebar, a table or a notes page — not a page foot."""
    from app.pdf_extract import _defer_footnotes

    left = [line(f"body line {i} of the article", x0=BODY_LEFT, x1=BODY_LEFT + 160,
                 size=12.0, y=700.0 - 12 * i) for i in range(9)]
    right = [line(f"9 A note, the {i}th", x0=BODY_LEFT + 172, x1=BODY_LEFT + 332,
                  size=10.0, y=700.0 - 12 * i) for i in range(9)]
    columns = [Column(x0=BODY_LEFT, x1=BODY_LEFT + 160),
               Column(x0=BODY_LEFT + 172, x1=BODY_LEFT + 332)]
    assert not any(l.aside for l in _defer_footnotes(left + right, columns))


def chart_page(*, heading: str = "Envelope, please") -> tuple[list, list, float]:
    """A three-column page whose middle column ends in a chart.

    The chart is set clear of the body baselines, the way one is on the page: a
    heading at the body size, a standfirst in small type, then the gridlines.
    """
    page = columnar_page(n_lines=10)
    mid = BODY_LEFT + 172.0
    page.append(TextLine(text=heading, x0=mid, x1=mid + 64.0,
                         y0=550.0, y1=559.0, size=9.0, page=0))
    page.append(TextLine(text="United States, % of voters", x0=mid, x1=mid + 96.0,
                         y0=537.0, y1=544.0, size=7.5, page=0))
    page.append(TextLine(text="60", x0=mid + 140.0, x1=mid + 152.0,
                         y0=515.0, y1=522.0, size=7.0, page=0))
    rules = [(mid, mid + 160.0, 512.0 - 16.0 * i) for i in range(6)]
    return page, rules, mid


def test_a_charts_heading_goes_with_the_chart():
    """The rules bound the plot; the heading stands above the standfirst above
    the topmost gridline, out of reach of a margin measured from the rules."""
    page, rules, _ = chart_page()
    read = _read_page(page, rules)
    heading = next(l for l in read if l.text == "Envelope, please")
    assert heading.aside, "the chart's heading was left in the middle of the article"


def test_growing_a_chart_does_not_reach_down_into_the_article():
    """Type at the body size is taken only UPWARD, off a line of small type,
    because that is where a chart's heading sits. Taken in every direction it
    carried off the short last line of the paragraph BELOW the chart, and a
    deferred paragraph tail is a worse error than an interrupting heading — the
    heading merely interrupts a sentence, the tail is carried away from one.
    """
    from app.pdf_extract import _grow_aside

    mid = BODY_LEFT + 172.0
    label = TextLine(text="2.0", x0=mid + 140.0, x1=mid + 152.0,
                     y0=500.0, y1=507.0, size=7.0, page=0)
    above = TextLine(text="Envelope, please", x0=mid, x1=mid + 64.0,
                     y0=512.0, y1=521.0, size=9.0, page=0)
    below = TextLine(text="the sentence this paragraph ends on", x0=mid,
                     x1=mid + 120.0, y0=486.0, y1=495.0, size=9.0, page=0)
    lines = [above, label, below]
    columns = [Column(mid, mid + 160.0)]
    claimed = {id(label)}
    _grow_aside(lines, claimed, columns, 9.0)

    assert id(above) in claimed, "the chart's heading was not taken"
    assert id(below) not in claimed, "a paragraph's last line was deferred with the chart"


def test_growing_a_chart_does_not_take_the_article_wrapped_beside_it():
    """A chart drawn across the gutter narrows the columns around it, so every
    wrapped line of prose is short — and `short` alone then reads the article as
    the chart's heading. Three lines of one article were carried to the foot of
    the page that way. What separates them is the measure each is set to.
    """
    from app.pdf_extract import _grow_aside

    mid = BODY_LEFT + 172.0
    # The chart sits low in the column; the article wraps in a narrow measure
    # beside it, every line the same width because the page is justified.
    labels = [
        TextLine(text=value, x0=mid + 4.0, x1=mid + 16.0,
                 y0=y, y1=y + 6.0, size=6.0, page=0)
        for value, y in (("2.0", 500.0), ("1.6", 512.0), ("1.2", 524.0))
    ]
    wrap = [
        TextLine(text=f"the article runs on beside the chart {n}", x0=mid + 60.0,
                 x1=mid + 160.0, y0=y, y1=y + 9.0, size=9.0, page=0)
        for n, y in enumerate((498.0, 509.0, 520.0))
    ]
    # …and the line immediately above the region, which is what the heading test
    # reaches for. It is the wrap's own next line, not a heading.
    above = TextLine(text="and this line is the wrap continuing", x0=mid + 60.0,
                     x1=mid + 160.0, y0=531.0, y1=540.0, size=9.0, page=0)
    # …and the column's own full measure, above and below the chart, which is
    # what `short` is judged against and what the chart has narrowed the wrap
    # away from. Without these the wrap is not short and the fault cannot occur.
    full = [
        TextLine(text=f"a full line of ordinary running prose here {n}", x0=mid,
                 x1=mid + 180.0, y0=y, y1=y + 9.0, size=9.0, page=0)
        for n, y in enumerate((560.0, 571.0, 460.0, 471.0))
    ]
    lines = [*labels, *wrap, above, *full]
    columns = [Column(mid, mid + 180.0)]
    claimed = {id(l) for l in labels}
    _grow_aside(lines, claimed, columns, 9.0)

    assert id(above) not in claimed, "the article's own next line was read as the chart's heading"
    for line in wrap:
        assert id(line) not in claimed, f"prose wrapped beside the chart was deferred: {line.text!r}"


def test_growing_a_chart_stops_at_a_full_line():
    """Growth is bounded by the question the box margin already asks. A line of
    set prose is neither short nor small, so the region stops at the first one."""
    page, rules, mid = chart_page()
    prose = TextLine(text="a full line of ordinary running prose here", x0=mid,
                     x1=mid + 160.0, y0=563.0, y1=572.0, size=9.0, page=0)
    page.append(prose)

    read = _read_page(page, rules)
    assert not next(l for l in read if l.text == prose.text).aside


def test_growing_a_chart_does_not_reach_across_an_unrelated_claimed_line():
    """A column can hold two unrelated deferred regions at once — a dateline
    near its top, a chart near its foot — and a single box per column reads
    them as one, inflating `high` with the dateline's own height so the
    chart's real heading below it can never clear `line.y0 >= high` and is
    never claimed. Reproduces `docs/MAGAZINE_ARTICLE_BOUNDARY_INVESTIGATION.md`
    §3: "Come home, old friend" — a chart's heading — welded into the sentence
    it interrupted, because `WASHINGTON, DC` sat 500pt above it in the same
    column.
    """
    from app.pdf_extract import _grow_aside

    mid = BODY_LEFT + 172.0
    dateline = TextLine(text="WASHINGTON, DC", x0=mid, x1=mid + 70.0,
                        y0=643.0, y1=650.0, size=5.0, page=0)
    chart_label = TextLine(text="2.0", x0=mid + 140.0, x1=mid + 152.0,
                           y0=100.0, y1=108.0, size=7.0, page=0)
    heading = TextLine(text="Come home, old friend", x0=mid, x1=mid + 70.0,
                       y0=116.0, y1=125.0, size=9.0, page=0)
    # Ordinary prose sitting in the gap between the two islands — present so
    # `width` has a full-measure line to judge `short` against, and itself a
    # check that the gap between the islands is not swept up as one region.
    prose = TextLine(text="a full line of ordinary running prose here", x0=mid,
                     x1=mid + 180.0, y0=300.0, y1=309.0, size=9.0, page=0)
    lines = [dateline, chart_label, heading, prose]
    columns = [Column(mid, mid + 180.0)]
    claimed = {id(dateline), id(chart_label)}
    _grow_aside(lines, claimed, columns, 9.0)

    assert id(heading) in claimed, \
        "the chart's own heading was not taken — an unrelated line elsewhere in the column blocked it"
    assert id(prose) not in claimed, \
        "prose between the two unrelated islands was swept into a merged region"


def stamp_char(text: str, font: str, x0: float, size: float = 9.0):
    """One ``LTChar``, built by hand — `_strip_stamped` reads five attributes."""
    from pdfminer.layout import LTChar

    char = LTChar.__new__(LTChar)
    char._text = text
    char.fontname = font
    char.x0, char.x1 = x0, x0 + size * 0.5
    char.size = size
    return char


def stamped_line(prose: str, stamp: str, *, space_font: str = "Helvetica",
                 body: str = "LIGBPI+ReviewSerif-Light", native_space: bool = False):
    """A line of body text with ``stamp`` written into it by another tool.

    The page's own font carries no space glyph, so every space on the line comes
    from ``space_font`` — unless ``native_space``, which puts one space of the
    body's own into the prose, the way an ordinary document does.
    """
    out, x = [], 0.0
    text = prose.replace(" ", "\u00a0") if not native_space else prose
    for ch in text:
        out.append(stamp_char(" " if ch == "\u00a0" else ch,
                              space_font if ch == "\u00a0" else body, x))
        x += 4.5
    for word in stamp.split():
        for ch in word:
            out.append(stamp_char(ch, body, x))
            x += 4.5
        out.append(stamp_char(" ", space_font, x))
        x += 4.5
    return out


def test_a_stamped_run_is_still_removed():
    """The case the rule exists for, and the one the corpus confirms is real."""
    line = stamped_line("beingshuffledoutlastyear,", "For Free Mags")
    kept = _strip_stamped(line)
    assert kept is not None, "the stamp was not recognised at all"
    text = "".join(c.get_text() for c in kept)
    assert "Free" not in text and "Mags" not in text, f"stamp survived: {text!r}"
    assert text.startswith("beingshuffledoutlastyear,"), f"prose damaged: {text!r}"


def test_a_line_that_spaces_itself_is_not_a_stamped_line():
    """The premise is that the page has NO space glyphs, so the stamp brought
    its own. A line that already spaces itself has not been stamped — it is an
    ordinary document whose space runs carry a different font from its prose.

    Measured over the corpus: the two real stamps carry 0 spaces of their own;
    the false positives in one journal article carry 7, 9, 13 and 7, and the
    rule deleted the word "two" from a sentence about two contradictory points
    of view.
    """
    line = stamped_line("the juxtaposition of these two", "contradictory points",
                        space_font="TimesNewRomanPSMT",
                        body="BookAntiqua", native_space=True)
    assert _strip_stamped(line) is None


def test_a_font_that_spaces_the_whole_page_is_the_document_s_own():
    """Some publishers ship an invisible OCR layer that supplies every space.

    It looks exactly like a stamp on any single line — a font that inks nothing
    and only spaces. What tells them apart is reach: that layer covers 87-100%
    of every page's lines, the one real stamp in the corpus covers 1.1% of its
    page. Without this the author of one article lost his given name.
    """
    # The real byline, character for character: the publisher's font has no
    # space glyph, so the one space between the names comes from the OCR layer.
    line, x = [], 0.0
    for char, font in [*[(c, "ADVTTA+AdvTT052d8736") for c in "Giacomo"],
                       (" ", "GlyphLessFont"),
                       *[(c, "ADVTTA+AdvTT052d8736") for c in "Gambaro*"]]:
        line.append(stamp_char(char, font, x))
        x += 4.5
    kept = _strip_stamped(line)
    assert kept is not None, "the shape really is stamp-like"
    assert "".join(c.get_text() for c in kept) == "Gambaro*", (
        "this is the amputation the corpus measured")
    assert _strip_stamped(line, frozenset({"glyphlessfont"})) is None


def test_text_stamped_into_a_line_by_a_third_party_is_removed():
    """A file passed around outside its publisher can arrive with advertising
    written into the text, at the body size and in the body's own font. What the
    stamp cannot reuse is the space: the page has no space glyphs at all, so the
    stamp brings its own, in a font that inks nothing else on the line."""
    from app.pdf_extract import _font_family

    assert _font_family("LIGBPI+ReviewSerif-Light") == "reviewserif"
    assert _font_family("LIGBPI+ReviewSerif-Light") == _font_family("ReviewSerif-Medium")
    assert _font_family("Helvetica") != _font_family("LIGBPI+ReviewSerif-Light")


def test_one_typeface_is_one_family_however_the_foundry_spells_it():
    """Word writes Times New Roman's roman and its italic under names that share
    no suffix — `TimesNewRomanPSMT` against `TimesNewRomanPS-ItalicMT`. Read as
    two families they look like a stamp, and the rule deleted a real word.
    """
    from app.pdf_extract import _font_family

    assert _font_family("TimesNewRomanPSMT") == _font_family("TimesNewRomanPS-ItalicMT")
    assert _font_family("TimesNewRomanPSMT") == _font_family("TimesNewRomanPS-BoldMT")
    assert _font_family("ArialMT") == _font_family("Arial-BoldMT")
    # …and two typefaces are still two.
    assert _font_family("TimesNewRomanPSMT") != _font_family("BookAntiqua")
    assert _font_family("GlyphLessFont") != _font_family("AdvTT052d8736")


# ── Finding 4: hyphens are decided against the book ─────────────────────────

def test_line_break_hyphen_is_joined_when_the_book_attests_the_word():
    words = {"försvar", "soldaten"}
    assert _join_hyphenated("och deras för-", "svar mot", words, set()) == \
        "och deras försvar mot"


def test_real_hyphen_is_kept_when_the_book_attests_the_compound():
    assert _join_hyphenated("the well-known anti-", "hero of", set(), {"anti-hero"}) == \
        "the well-known anti-hero of"


def test_capitalised_second_element_keeps_its_hyphen():
    """"Anglo-Saxon" is the author's hyphen, and no vocabulary is needed to see it."""
    assert _join_hyphenated("the Anglo-", "Saxon kings", set(), set()) == \
        "the Anglo-Saxon kings"


def test_a_one_letter_first_element_keeps_its_hyphen():
    """No hyphenation table breaks a word after its first letter.

    So "U-" is the author's hyphen even when nothing attests it, and the
    unattested default turned "U-turned" into "Uturned" — not a misspelling of
    anything, so no speller downstream can put it back.
    """
    assert _join_hyphenated("he U-", "turned and announced", set(), set()) == \
        "he U-turned and announced"


def test_a_continuation_mark_does_not_stand_between_a_word_and_its_end():
    """"…cancer inci- ⏩" then "▸ dence in the country" is one word, not two.

    The glyphs are a typesetting instruction to somebody holding the paper, and
    they land between the halves whenever a word breaks over a page turn.
    """
    assert _join_hyphenated("the third-longest pollen inci- ⏩",
                            "▸ dence in the country", {"incidence"}, set()) == \
        "the third-longest pollen incidence in the country"


def test_unattested_hyphen_defaults_to_joining():
    """Line-break hyphens vastly outnumber real ones, and a hyphen left mid-word
    is a word no speller in any of the 22 source languages will forgive."""
    assert _join_hyphenated("an unre-", "peatable word", set(), set()) == \
        "an unrepeatable word"


def test_vocabulary_separates_plain_words_from_hyphenated_forms():
    pages = [[line("the well-known soldier stood"), line("beside the försvar")]]
    words, hyphenated = build_vocabulary(pages)
    assert "soldier" in words and "försvar" in words
    assert "well-known" in hyphenated
    assert "well-known" not in words


# ── The paragraph rules themselves ──────────────────────────────────────────

def test_indent_starts_a_paragraph_and_a_flush_line_continues_one():
    typo = typography()
    # One leading apart (10 pt of line box + 4 pt of leading), so the gap rule
    # stays silent and the indent is the only thing distinguishing the two.
    previous = line("a full line reaching the measure", y=700.0)
    indented = line("a new thought", x0=BODY_LEFT + 18, y=686.0)
    flush = line("continuing the same one", y=686.0)
    assert _starts_paragraph(previous, indented, typo)
    assert not _starts_paragraph(previous, flush, typo)


def test_a_block_quote_is_one_block_not_one_per_line():
    """An indent only opens a paragraph when it STEPS IN from the body margin.

    A quoted extract is set at the indent for its whole length, and reading each
    of its lines as a new paragraph is exactly the shredding this module exists
    to prevent. Measured on a corpus book that is a third quoted matter: it came
    out at 2.4x the real book, with 85% of its "paragraphs" under sixty
    characters, until this rule stepped.
    """
    typo = typography(para_gap=None, signals=("indent",))
    body = line("the narrative resumes here at the margin", y=700.0)
    quote_open = line("I had scarcely entered the room when", x0=BODY_LEFT + 18, y=686.0)
    quote_cont = line("she turned and addressed me directly", x0=BODY_LEFT + 18, y=672.0)

    assert _starts_paragraph(body, quote_open, typo), "stepping in opens a block"
    assert not _starts_paragraph(quote_open, quote_cont, typo), (
        "a second line at the same indent continues the quote")


def test_a_hanging_indent_is_not_a_paragraph_opening():
    """The same step read backwards (D-466).

    A numbered list hangs its item number out at 109.5 and sets the item's
    continuation in at 127.5 — which is where the book's paragraph indent also
    is. Every continuation line therefore opened a paragraph of its own, and a
    paper's three-item list arrived as six blocks with three of them beginning
    mid-sentence: "hedges or fences (under the usual terms of the
    rule)", "choice", "competence goes up…".

    What says otherwise is that the line it steps in FROM is not at the margin.
    A paragraph indent steps in from the margin; a hanging indent steps in from
    somewhere already indented.
    """
    typo = typography(para_gap=None, signals=("indent",))
    item = line("(1) If gardeners are offered a straight choice between two",
                x0=BODY_LEFT + 38, y=700.0)
    runs_on = line("hedges or fences (under the usual terms of the parish)",
                   x0=BODY_LEFT + 18, y=686.0)
    assert not _starts_paragraph(item, runs_on, typo)
    # …and the same line after a line at the margin still opens one, which is
    # the rule this narrows and must not break.
    at_margin = line("ordinary prose ending at the measure", y=700.0)
    assert _starts_paragraph(at_margin, runs_on, typo)


# ── A book printed on two frames, verso and recto (D-469) ───────────────────

def test_the_head_of_a_page_on_the_other_frame_does_not_open_a_paragraph():
    """A journal that alternates its margins sets the same text block at two
    different x — 51.0 on its even pages and 59.5 on its odd. Read against one
    book-wide margin, every line on one hand "steps in" from the other, so the
    first line of every second page opened a paragraph in mid-sentence. Nine of
    one paper's ten remaining mid-sentence openings were exactly that, every one
    of them at its odd pages' margin.
    """
    from app.pdf_extract import page_frames

    typo = typography(body_left=51.0, indent_x=51.0 + 17.0, para_gap=None,
                      signals=("indent",))
    frames = {4: 51.0, 5: 60.0}
    ends_even = line("…as the path to the lower harbour,", x0=51.0, page=4)
    opens_odd = line("the implementation of it is superior", x0=59.5, page=5)
    assert not _starts_paragraph(ends_even, opens_odd, typo, margins=frames)
    # …and a real indent ON that frame still opens one: 59.5 + 17.
    indented_odd = line("A new paragraph begins here", x0=76.5, page=5)
    assert _starts_paragraph(opens_odd, indented_odd, typo, margins=frames)
    # And the other half of the same fault: read as an ABSOLUTE x, the indent
    # this paper reports is 60.0 — its odd pages' MARGIN, nine points from a
    # `body_left` of 51 — which fires on the head of every odd page. Measured
    # as a step from each line's own frame it is 17, and the frames stop the
    # absolute reading firing even if it is handed one.
    bogus = typography(body_left=51.0, indent_x=60.0, para_gap=None,
                       signals=("indent",))
    assert _starts_paragraph(ends_even, opens_odd, bogus)
    assert not _starts_paragraph(ends_even, opens_odd, bogus, margins=frames)


def test_two_frames_are_found_only_where_both_hold_a_real_share():
    """A page's own margin is a NOISIER number than the book's, and handing
    every page its own FELL on the 26-pair corpus gate — 19/26 within ±25%
    became 18/26, one book losing 502 blocks of 2,575, because a scanned book's
    left edge jitters by a point or two per page. So the page margins are
    clustered instead, and a frame is a cluster holding a real share of the
    pages. Where only one survives this returns nothing and every caller falls
    back to the book's own margin.
    """
    from app.pdf_extract import page_frames

    def page(number: int, x0: float) -> list[TextLine]:
        return [line("a line of prose", x0=x0, y=700.0 - 14 * i, page=number)
                for i in range(6)]

    alternating = [page(n, 51.0 if n % 2 == 0 else 60.0) for n in range(10)]
    assert page_frames(alternating) == {n: (51.0 if n % 2 == 0 else 60.0)
                                       for n in range(10)}
    one_frame = [page(n, 51.0) for n in range(10)]
    assert page_frames(one_frame) == {}
    # One odd page out of ten is not a frame — it is an odd page.
    almost = [page(n, 60.0 if n == 3 else 51.0) for n in range(10)]
    assert page_frames(almost) == {}


def test_a_pages_measure_is_not_lost_to_a_rounding_split():
    """`page_widths` counts with a point of slack. One paper's page 9 holds
    thirteen body lines of width 456.32 — which rounds to 456 eight times and
    457 five times — and nine lines of a quotation at 343. Counted exactly, 343
    won with nine against eight, so the body line that ended the page read as
    overrunning the page's measure by a third and `_crosses_column` cut the
    sentence that ran onto page 10.
    """
    from app.pdf_extract import page_widths

    page = [line("prose", x0=70.8, x1=70.8 + w, y=700.0 - 14 * i, page=9)
            for i, w in enumerate([456.4] * 8 + [456.6] * 5 + [343.0] * 9)]
    assert page_widths([page]) == {9: 456.0}


def test_consecutive_indented_paragraphs_still_separate():
    """The step-in rule must not merge ordinary paragraphs.

    Normal prose alternates: an indented opener, then flush continuation lines,
    then the next indented opener. Each opener's predecessor sits at the body
    margin, so each one still steps in.
    """
    typo = typography(para_gap=None, signals=("indent",))
    first_open = line("the first paragraph begins", x0=BODY_LEFT + 18, y=700.0)
    first_cont = line("and runs on to its end here", y=686.0)
    second_open = line("the second paragraph begins", x0=BODY_LEFT + 18, y=672.0)

    assert not _starts_paragraph(first_open, first_cont, typo)
    assert _starts_paragraph(first_cont, second_open, typo)


def test_a_short_previous_line_ends_the_paragraph_in_a_justified_book():
    typo = typography(indent_x=None, para_gap=None, signals=("measure",))
    short = line("that was the end of it.", x1=MEASURE - 200)
    assert _starts_paragraph(short, line("A new thought begins", y=680.0), typo)


def test_the_measure_rule_is_not_applied_to_a_ragged_book():
    """Every line is short in a ragged book — the rule would fire on all of them."""
    typo = typography(justified=False, para_gap=None, signals=("indent",))
    short = line("a line that simply ended", x1=MEASURE - 200)
    following = line("and this one continues it", y=680.0)
    assert not _starts_paragraph(short, following, typo)


def test_the_first_line_always_starts_a_paragraph():
    typo = typography(indent_x=None, para_gap=None, signals=("measure",))
    assert _starts_paragraph(None, line("Once upon a time"), typo)


def test_a_paragraph_continues_across_a_page_break():
    """A page break is not a paragraph break, and the gap rule cannot speak there.

    The last line of one page and the first of the next are in different
    coordinate frames, so a naive vertical comparison would read the jump as an
    enormous gap and split every page boundary.
    """
    typo = typography()
    last = line("a full line running to the measure", y=100.0, page=0)
    first = line("and continuing here", y=700.0, page=1)
    assert not _starts_paragraph(last, first, typo)


# ── Headings ────────────────────────────────────────────────────────────────

def test_a_centred_short_line_is_a_heading():
    typo = typography()
    centred = line("Chapter 28", x0=270.0, x1=340.0)
    assert _looks_like_heading([centred], typo)


def test_a_larger_font_is_a_heading_even_when_left_aligned():
    typo = typography(indent_x=None, para_gap=None, signals=("measure",))
    big = line("CARNIFEX", x1=200.0, size=18.0)
    assert _looks_like_heading([big], typo)


def test_an_ordinary_short_paragraph_is_not_a_heading():
    """A paragraph's last line is short for the same reason a heading is."""
    typo = typography(indent_x=None, para_gap=None, signals=("measure",))
    tail = line("was wicked.", x1=BODY_LEFT + 60)
    assert not _looks_like_heading([tail], typo)


def test_centred_small_print_is_not_a_heading():
    """A copyright page is centred from top to bottom and is not twelve headings.

    Marlow's *Rule by Many* sets its imprint page at 7pt against a 10.5pt body,
    every line of it centred, and twelve of them came out at chapter rank —
    "© Oxford University Press 2023", "Names: Marlow, Jason, 1979– author.",
    both ISBN lines, the DOI, the Library of Congress block. Centring is what a
    small page does with small print; it is not a claim of rank.
    """
    typo = typography()
    for text in ("© Oxford University Press 2023",
                 "Names: Marlow, Jason, 1979– author.",
                 "DOI: 10.1093/ oso/ 9780197558812.001.0001"):
        small = line(text, x0=260.0, x1=350.0, size=7.0)
        assert not _looks_like_heading([small], typo), text


def test_a_centred_line_at_the_body_size_is_still_a_heading():
    """The refusal is aimed at SMALLER, and the slack is a typesetter's.

    12.96pt and 13pt are one size everywhere else in this module, so a heading
    set at the body's own size — which is what a centred chapter number is in a
    book that reserves its display type for the title — keeps its rank.
    """
    typo = typography()
    for size in (12.0, 11.5):
        centred = line("Chapter 28", x0=270.0, x1=340.0, size=size)
        assert _looks_like_heading([centred], typo), size


# ── Furniture ───────────────────────────────────────────────────────────────

def _page_with_furniture(page_no: int, body: list[str]) -> list[TextLine]:
    """A realistic page: running head, a full text block, folio.

    The body must be a real page's worth of lines. With only two or three, most
    of the page's line gaps ARE the furniture gaps, and no estimate of the
    book's leading can tell the two apart — which is a property of the fixture,
    not of the book.
    """
    return [
        line("THE PICTURE OF DORIAN GRAY", y=760.0, page=page_no),
        *column(body, page=page_no, top=700.0),
        line(f"— {page_no + 12} —", y=60.0, page=page_no),
    ]


def test_running_heads_and_folios_are_dropped():
    pages = [
        _page_with_furniture(p, [f"body sentence {p} number {i} of the page"
                                 for i in range(12)])
        for p in range(10)
    ]
    typo = measure_typography(pages)
    furniture = find_furniture(pages, typo)
    assert "the picture of dorian gray" in furniture
    assert "— # —" in furniture, "a folio must normalise to one recurring line"


def test_a_repeated_sentence_in_the_body_is_not_furniture():
    """Dropping the author's own repetition would delete paid-for text.

    Only lines at the top and bottom of the page are eligible, so a refrain in
    the middle of the page survives however often it recurs.
    """
    pages = []
    for page_no in range(10):
        body = []
        for index in range(12):
            body.append("He said nothing." if index % 4 == 1
                        else f"line {index} of page {page_no} carrying its own words")
        pages.append(_page_with_furniture(page_no, body))
    typo = measure_typography(pages)
    furniture = find_furniture(pages, typo)
    assert "the picture of dorian gray" in furniture
    assert "he said nothing." not in furniture, (
        "a refrain inside the text block is the author's, not furniture")


def test_a_running_head_that_alternates_verso_and_recto_is_still_furniture():
    """Half the book's pages is the wrong bar for a head printed on every OTHER.

    The printer's convention is the author on the verso and the title on the
    recto, so neither string can ever reach half the pages — and which of the two
    clears a bar set at exactly half is decided by rounding. One paper: 28 pages,
    the verso head on 14 and the recto head on 13, threshold 14. The recto head
    stayed, and six times it landed inside a sentence that ran over the page
    turn.
    """
    pages = []
    for page_no in range(20):
        head = ("Jens Johansson & Olle Risberg" if page_no % 2
                else f"A Simple Analysis of Harm • {page_no + 509}")
        pages.append([
            line(head, y=760.0, page=page_no),
            *column([f"body sentence {page_no} number {i} of the page"
                     for i in range(12)], page=page_no, top=700.0),
        ])
    furniture = find_furniture(pages, measure_typography(pages))
    assert "jens johansson & olle risberg" in furniture
    assert "a simple analysis of harm • #" in furniture, (
        "a head printed on every other page is a running head, not prose")


def test_a_line_on_both_sides_of_the_opening_still_needs_half_the_book():
    """The side rule is for a head that alternates, and only for one.

    A line appearing on a handful of pages of BOTH parities has no printer's
    convention behind it — counting it against one side would be counting it
    against a page count it was never measured over.
    """
    pages = []
    for page_no in range(20):
        extra = ([line("Ergo AN OPEN ACCESS", y=755.0, page=page_no)]
                 if page_no in (0, 1, 2, 3) else [])
        pages.append([
            line("THE PICTURE OF DORIAN GRAY", y=760.0, page=page_no),
            *extra,
            *column([f"body sentence {page_no} number {i} of the page"
                     for i in range(12)], page=page_no, top=700.0),
        ])
    furniture = find_furniture(pages, measure_typography(pages))
    assert "the picture of dorian gray" in furniture
    assert "ergo an open access" not in furniture


# ── The running head that never recurs (D-496) ──────────────────────────────

# Named, not numbered, and that is the fixture's whole load. `_normalise_furniture`
# turns every digit into "#", so "Chapter 3" and "Chapter 7" are ONE recurring
# string and the recurrence rule catches them after all. Marlow's chapters are
# called "For Stability" and "Against Stability", which is why his rectos reach
# the prose — and a fixture that numbers them proves nothing.
_CHAPTER_HEADS = ("For Stability", "Against Stability", "For Virtue",
                  "Against Virtue", "For Wisdom", "Against Wisdom")


def _book_with_chapter_heads(per_chapter: int = 10,
                             first_folio: int = 3) -> list[list[TextLine]]:
    """A book set the way a printer sets one: verso the title, recto the chapter.

    This is Marlow's *Rule by Many* in miniature and it is the whole point of the
    rule. The verso head is one string on every verso and reaches the furniture
    list on recurrence alone. The recto head is the CHAPTER's title, so it is
    one string per chapter, each on a handful of rectos — under every recurrence
    threshold there is, and therefore welded into the prose of the page beneath.
    """
    pages = []
    for index in range(len(_CHAPTER_HEADS) * per_chapter):
        folio = index + first_folio
        head = (f"{folio} DEMOCRACY" if index % 2
                else f"{_CHAPTER_HEADS[index // per_chapter]} {folio}")
        pages.append([
            line(head, y=760.0, page=index),
            *column([f"body sentence {index} number {i} of the page"
                     for i in range(12)], page=index, top=700.0),
        ])
    return pages


def test_a_head_that_changes_with_the_chapter_is_found_by_its_folio():
    pages = _book_with_chapter_heads()
    typo = measure_typography(pages)
    series = folio_series(pages, typo)
    assert series is not None and series.offset == 3, (
        "the offset from the PDF's page index to the printed folio")
    assert series.sizes == pytest.approx((12.0,)), (
        "and the type the page numbers are set in, read off the series itself")


def test_the_chapter_head_is_struck_with_the_folio_that_named_it():
    pages = _book_with_chapter_heads()
    typo = measure_typography(pages)
    furniture = find_furniture(pages, typo)
    assert not any("for stability" in f for f in furniture), (
        "the fixture is pointless unless recurrence really does miss this head")
    dropped: Counter[str] = Counter()
    kept = _strip_furniture(pages, furniture, typo,
                            folios=folio_series(pages, typo), dropped=dropped)
    surviving = [l.text for page in kept for l in page]
    assert not [t for t in surviving if t.split(" ")[0] in ("For", "Against")]
    assert not [t for t in surviving if t.endswith("DEMOCRACY")]
    assert dropped["running_head"] == 30, (
        "the receipt counts the rows recurrence did NOT already claim — the "
        "thirty rectos, not the thirty versos find_furniture struck")
    assert all(t.startswith("body sentence") for t in surviving)


def test_a_book_whose_margins_carry_no_series_keeps_them():
    """Below the bar nothing is struck, and that is most of the corpus.

    Twenty-one of the 51 readable PDFs print no folio the margin bands can see.
    Their margin numbers are a scatter — a figure caption, a year, an ISBN — and
    no single offset lines two of them up, so the rule declines to fire and
    those books come out exactly as they do today.
    """
    pages = []
    for index in range(20):
        stray = ("FIGURE 30. The upper chart plots a rising-falling curve"
                 if index == 4 else "[Version 4.0—by ???]" if index == 9
                 else "First printing December, 1982")
        pages.append([
            line(stray, y=760.0, page=index),
            *column([f"body sentence {index} number {i} of the page"
                     for i in range(12)], page=index, top=700.0),
        ])
    typo = measure_typography(pages)
    assert folio_series(pages, typo) is None


def test_a_number_glued_to_a_word_is_not_a_folio():
    """The marker on an epigraph is not the page number it happens to equal.

    "—Rabindranath Tagore, Stray Birds22" stands clear of the text block on a
    chapter opener, and on the page whose folio is 22 a rule reading digits
    alone deletes a line the reader can see printed.
    """
    folios = Folios(offset=0, sizes=(12.0,))
    assert not folios.carried_by(line("—Rabindranath Tagore, Stray Birds22"), 22)
    assert folios.carried_by(line("Stray Birds 22"), 22)


def test_a_doi_is_not_a_page_number():
    """"9780197558812.003.0002" offers "003" and "0002" to anything counting digits."""
    folios = Folios(offset=0, sizes=(12.0,))
    doi = line("DOI: 10.1093/ oso/ 9780197558812.003.0002")
    assert not folios.carried_by(doi, 2)
    assert not folios.carried_by(doi, 3)
    assert not folios.carried_by(line("1. Get rich! Crypto is a parade of wealth"), 1), (
        "a numbered opener is not a folio either")


def _book_with_a_chapter_stamp(chapters: int = 5, per_chapter: int = 6,
                               mark: str = "Democracy. Jason Marlow, Oxford "
                                           "University Press. © Oxford "
                                           "University Press 2023.") -> list[list[TextLine]]:
    """A book that stamps its publisher's line at the foot of each chapter.

    Eleven pages of 329 in the real one, which is why no recurrence bar reaches
    it: `find_furniture` asks for half the book, and half of one SIDE of the
    opening at the least.
    """
    pages = []
    for index in range(chapters * per_chapter):
        opening = index % per_chapter == 0
        pages.append([
            *([] if opening else [line(f"Democracy {index}", y=760.0, page=index)]),
            *column([f"body sentence {index} number {i} of the page"
                     for i in range(12)], page=index, top=700.0),
            *([line(mark, y=40.0, page=index, size=7.5)] if opening else []),
        ])
    return pages


def test_a_publishers_chapter_stamp_is_furniture_though_it_barely_recurs():
    """Five pages of thirty is under every bar `find_furniture` otherwise holds.

    What lets it through is the second signal: the line says something no
    author's prose says. Both are required — see `_is_publisher_mark` for the
    corpus measurement showing the copyright test is unsafe on a BLOCK and safe
    on a margin line.
    """
    pages = _book_with_a_chapter_stamp()
    typo = measure_typography(pages)
    stamps: set[str] = set()
    furniture = find_furniture(pages, typo, stamps=stamps)
    assert stamps, "the stamp must be named separately, for the receipt"
    dropped: Counter[str] = Counter()
    kept = _strip_furniture(pages, furniture, typo, stamps=stamps, dropped=dropped)
    surviving = [l.text for page in kept for l in page]
    assert not [t for t in surviving if "Oxford University Press" in t]
    assert dropped["publisher_mark"] == 5
    assert all(t.startswith(("body sentence", "Democracy ")) for t in surviving)


def test_a_line_that_barely_recurs_and_says_nothing_special_is_kept():
    """One signal is not enough, and this is the half that keeps prose safe."""
    pages = _book_with_a_chapter_stamp(mark="A note on the text and its sources.")
    typo = measure_typography(pages)
    stamps: set[str] = set()
    kept = _strip_furniture(pages, find_furniture(pages, typo, stamps=stamps), typo,
                            stamps=stamps)
    assert not stamps
    assert [l.text for page in kept for l in page
            if "A note on the text" in l.text], "five pages is not a running head"


def test_the_copyright_test_is_wider_than_the_apparatus_one_on_purpose():
    """The publisher's stamp puts the symbol in the MIDDLE of the line.

    `is_apparatus_text` anchors its copyright patterns at the start, which is
    right for the block-level rule it serves — asked of a block, "carries ©
    anywhere" claims 13,616 extra words across the corpus, among them a
    136-word paragraph of prose and a 733-word one. `_is_publisher_mark` is
    allowed the wider test because it is only ever asked of a margin line.
    """
    stamp = ("Democracy. Jason Marlow, Oxford University Press. "
             "© Oxford University Press 2023.")
    assert not is_apparatus_text(stamp), (
        "the anchored rule cannot see it — that is what needs the widening")
    assert _is_publisher_mark(stamp)
    assert _is_publisher_mark("DOI: 10.1093/ oso/ 9780197558812.003.0001")
    assert not _is_publisher_mark("He said nothing, and the room stayed quiet.")


def _book_with_roman_front_matter(preface: int = 3) -> list[list[TextLine]]:
    """A book numbered the way books are: roman in front, arabic from page 1.

    The front matter's first page is a section opener and carries a blind folio,
    exactly as Marlow's does — so the roman sequence is two pages long, which
    is the whole reason it cannot be believed on a share of the book.
    """
    pages = []
    for index in range(preface):
        head = ("" if not index
                else f"{_roman(index + 1)} Preface and Acknowledgments"
                if index % 2 else f"Preface and Acknowledgments {_roman(index + 1)}")
        pages.append([
            *([line(head, y=760.0, page=index)] if head else []),
            *column([f"preface sentence {index} number {i} of the page"
                     for i in range(12)], page=index, top=700.0),
        ])
    for step in range(24):
        index = preface + step
        folio = step + 1
        head = (f"{folio} DEMOCRACY" if step % 2
                else f"For Stability {folio}")
        pages.append([
            line(head, y=760.0, page=index),
            *column([f"body sentence {index} number {i} of the page"
                     for i in range(12)], page=index, top=700.0),
        ])
    return pages


def _roman(value: int) -> str:
    out = ""
    for number, numeral in ((10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while value >= number:
            out += numeral
            value -= number
    return out


def test_the_front_matter_is_numbered_in_roman_and_is_still_furniture():
    """Two pages is all a preface gives, and leaving them costs the same fault.

    Marlow's preface carries exactly "viii Preface and Acknowledgments" and
    "Preface and Acknowledgments ix". Unread, the first of them lands inside the
    sentence running over the page turn — "…the garden is mostly viii Preface and
    Acknowledgments" — which is the arabic rule's own failure in the same book.
    """
    pages = _book_with_roman_front_matter()
    typo = measure_typography(pages)
    series = folio_series(pages, typo)
    assert series is not None and series.offset == -2, "the body's own sequence"
    assert series.roman == 1, "and the front matter's, counted from its own start"
    kept = _strip_furniture(pages, set(), typo, folios=series)
    surviving = [l.text for page in kept for l in page]
    assert not [t for t in surviving if "Preface and Acknowledgments" in t]
    assert all(t.startswith(("preface sentence", "body sentence"))
               for t in surviving)


def test_a_roman_numeral_on_one_page_alone_is_not_a_sequence():
    """A numeral that agrees with its page once is a coincidence.

    A running head reading "Chapter IX" cannot reach the bar either — a chapter
    covers many pages, so its numeral matches the page it stands on at most
    once and never twice running.
    """
    pages = _book_with_roman_front_matter()
    # Strike the second of the two roman folios, leaving one lone agreement.
    pages[2] = [l for l in pages[2] if "Preface" not in l.text]
    series = folio_series(pages, measure_typography(pages))
    assert series is not None and series.offset == -2
    assert series.roman is None


def test_a_roman_numeral_set_in_the_wrong_type_is_not_a_folio():
    """The roman sequence leans on the size the arabic one already proved."""
    pages = _book_with_roman_front_matter()
    pages[1] = [replace(l, size=30.0) if "Preface" in l.text else l
                for l in pages[1]]
    pages[2] = [replace(l, size=30.0) if "Preface" in l.text else l
                for l in pages[2]]
    series = folio_series(pages, measure_typography(pages))
    assert series is not None and series.roman is None


def test_a_part_title_set_in_display_type_is_not_a_page_number():
    """"Part 1:" over page 1 is a rank, not a location.

    One corpus book opens its first part on the page whose own folio is 1 and
    sets the words across the head band in 30pt against a 10pt body. Read on
    digits alone the part title is deleted — 30pt of it, on a page that has
    nothing else at the top. What refuses it is the size the book's OTHER page
    numbers are set in (`Folios.size`), not the body size: an illustrated book
    measures its captions as the body and prints its folios half again as
    large, and a ceiling hung on the body threw 157 of them away.
    """
    typo = typography()
    pages = []
    for index in range(20):
        head = (line("Part 1:", x0=370.0, x1=474.0, y=760.0, page=index, size=30.0)
                if index == 8
                else line(f"Running Head {index + 1}", y=760.0, page=index))
        pages.append([head, *column([f"body sentence {index} number {i} of the page"
                                     for i in range(12)], page=index, top=700.0)])
    kept = _strip_furniture(pages, set(), typo, folios=Folios(offset=1, sizes=(12.0,)))
    assert "Part 1:" in [l.text for l in kept[8]], (
        "the folio for page index 8 is 9, so nothing on that page is one — but "
        "the guard must hold even where the number does match")
    struck = _strip_furniture(pages, set(), typo,
                              folios=Folios(offset=-7, sizes=(12.0,)))
    assert "Part 1:" in [l.text for l in struck[8]], (
        "page index 8 is now folio 1, which 'Part 1:' prints — and it is still "
        "a title, because it is set at three times the body")


def test_a_zero_padded_folio_is_a_folio():
    """One corpus book prints its page numbers as "010", "011", "012"."""
    folios = Folios(offset=0, sizes=(12.0,))
    assert folios.carried_by(line("010 UNDERSTANDING OUR PAST"), 10)
    assert folios.carried_by(line("BACK IN TIME 011"), 11)


# ── End to end, through a real PDF ──────────────────────────────────────────

def _justified_pdf_pages(count: int) -> list[list]:
    """Pages of a justified, indented book — three paragraphs each.

    Built by the shared fixture so the geometry is a real page's: lines that fit
    the measure, a genuine indent, and a short tail per paragraph. An earlier
    version wrote lines that overflowed the page, which left the book with NO
    paragraph signals — everything merged into one block and the assertions
    below passed without exercising a single rule.
    """
    return book_pages(count, paragraphs_per_page=3)


def test_extract_book_produces_paragraphs_not_lines(tmp_path):
    """The whole point, measured the way M2 measures it.

    The fixture writes 15 lines per page in 3 paragraphs. Anything close to 15
    blocks per page means the book was shredded.
    """
    path = tmp_path / "book.pdf"
    path.write_bytes(build_pdf(_justified_pdf_pages(10)))
    book = extract_book(path)

    paragraphs = [b for b in book.blocks if b.kind == "paragraph"]
    assert paragraphs, "no paragraphs at all"
    assert book.stats["lines_per_block"] > 2.0, (
        f"one block per {book.stats['lines_per_block']} lines — the book was shredded")
    assert len(paragraphs) < book.stats["lines"] / 2


def test_extracted_text_reads_as_continuous_prose(tmp_path):
    """Lines joined into a paragraph must not lose or duplicate their words."""
    path = tmp_path / "book.pdf"
    path.write_bytes(build_pdf(_justified_pdf_pages(6)))
    book = extract_book(path)
    joined = " ".join(b.text for b in book.blocks)
    assert "harbour lantern meridian quarry" in joined, "words were lost in the join"
    assert "and there it ended" in joined, "paragraph tails were lost"
    assert "  " not in joined, "double spaces betray a bad join"


def test_read_pages_finds_text_inside_a_form_xobject(tmp_path):
    """Same trap as the classifier: default LAParams never lays out figure text."""
    path = tmp_path / "form.pdf"
    path.write_bytes(build_pdf(_justified_pdf_pages(4), form_xobject=True))
    pages = read_pages(path)
    assert sum(len(p) for p in pages) > 0, "text drawn through a form was invisible"


def test_blocks_are_frozen():
    with pytest.raises(Exception):
        Block("paragraph", "text", 0).text = "other"  # type: ignore[misc]


# ── Pictures ────────────────────────────────────────────────────────────────
#
# The rules here came from measuring 8 books / 94 illustrated pages, and two of
# the three thresholds sit in genuinely empty gaps in that corpus (see
# IMAGE_MAX_CLUSTER and IMAGE_MAX_PAGE_SHARE). What these tests pin is the
# behaviour those measurements bought — above all that a picture never reaches
# `blocks`, because `blocks` is what the payload is built from and what M2
# counts.

def _page_with_pictures(count: int, boxes):
    """A normal book, plus `boxes` placed on page 0."""
    return build_pdf(book_pages(count, paragraphs_per_page=3), pictures={0: boxes})


def test_a_photograph_is_carried_out_of_the_pdf(tmp_path):
    """The happy path: a JPEG on a page of prose comes across, bytes intact."""
    path = tmp_path / "illustrated.pdf"
    path.write_bytes(_page_with_pictures(4, [(100, 400, 300, 200)]))
    book = extract_book(path)

    assert len(book.images) == 1, book.discarded_images
    picture = book.images[0]
    assert picture.page == 0
    assert picture.media_type == "image/jpeg"
    assert picture.data.startswith(b"\xff\xd8"), "the stored JPEG bytes were altered"


def test_pictures_never_become_blocks(tmp_path):
    """The property the whole design rests on.

    `blocks` feeds the LLM payload and is what M2 counts. If a picture could
    reach it, carrying images would silently change a measured number and put a
    non-text item in front of a model.
    """
    boxes = [(100, 400, 300, 200), (100, 100, 200, 150)]
    with_pictures = tmp_path / "with.pdf"
    without = tmp_path / "without.pdf"
    pages = book_pages(4, paragraphs_per_page=3)
    with_pictures.write_bytes(build_pdf(pages, pictures={0: boxes}))
    without.write_bytes(build_pdf(pages))

    rich, plain = extract_book(with_pictures), extract_book(without)
    assert rich.images, "the fixture carried no pictures"
    assert [(b.kind, b.text) for b in rich.blocks] == \
           [(b.kind, b.text) for b in plain.blocks], (
        "adding pictures to a PDF changed its text blocks")


def test_a_full_page_image_is_the_page_not_a_picture(tmp_path):
    """A scanned leaf carries its own text; re-importing it would double it."""
    path = tmp_path / "plate.pdf"
    path.write_bytes(_page_with_pictures(4, [(0, 0, 612, 792)]))
    book = extract_book(path)
    assert len(book.discarded_images) == 1, "the fixture's plate never reached the rule"
    assert book.images == []
    assert "IS the page" in book.discarded_images[0]


def test_a_sliced_illustration_is_dropped_whole(tmp_path):
    """One picture cut into a grid is not many pictures.

    A magazine page carried 44 abutting fragments, each a near-blank smudge on
    its own. Reassembling them would mean decoding and stitching every tile;
    carrying them individually would scatter 44 smudges through the article.
    """
    tiles = [(100 + column * 20, 400 + row * 20, 20, 20)
             for row in range(3) for column in range(3)]
    path = tmp_path / "sliced.pdf"
    path.write_bytes(_page_with_pictures(4, tiles))
    book = extract_book(path)
    # Counted, not just checked for emptiness: an assertion that the kept list
    # is empty passes just as well when the fixture drew nothing at all, which
    # is precisely how §16.4's test passed without testing anything.
    assert len(book.discarded_images) == len(tiles), \
        f"the fixture's {len(tiles)} tiles did not all reach the rule"
    assert book.images == [], "a sliced illustration was carried as fragments"
    assert all("tiles of a sliced illustration" in d for d in book.discarded_images)


def test_two_adjacent_pictures_are_not_a_slice(tmp_path):
    """The gap the threshold sits in: 93 of 94 pages peak at 2 touching boxes."""
    path = tmp_path / "pair.pdf"
    path.write_bytes(_page_with_pictures(4, [(100, 400, 120, 120), (220, 400, 120, 120)]))
    book = extract_book(path)
    assert len(book.images) == 2, book.discarded_images


def test_decoration_and_rules_are_not_pictures(tmp_path):
    """A section icon and a hairline divider are furniture, not illustration."""
    path = tmp_path / "decorated.pdf"
    path.write_bytes(_page_with_pictures(4, [(100, 400, 8, 8), (100, 300, 200, 1)]))
    book = extract_book(path)
    assert book.images == []
    assert len(book.discarded_images) == 2


def test_cmyk_is_refused_because_e_readers_render_it_wrong(tmp_path):
    """Read from the JPEG's own frame header, not the PDF's colour-space entry.

    That entry is usually an indirect reference to an ICC profile, which says
    less about the file than the file does.
    """
    path = tmp_path / "cmyk.pdf"
    path.write_bytes(build_pdf(book_pages(4, paragraphs_per_page=3),
                               pictures={0: [(100, 400, 300, 200)]},
                               picture_channels=4))
    book = extract_book(path)
    assert len(book.discarded_images) == 1, "the fixture's picture never reached the rule"
    assert book.images == []
    assert "CMYK" in book.discarded_images[0]
    # The same geometry in RGB must be kept, or this test would also pass if the
    # picture had been refused for its size.
    rgb = tmp_path / "rgb.pdf"
    rgb.write_bytes(build_pdf(book_pages(4, paragraphs_per_page=3),
                              pictures={0: [(100, 400, 300, 200)]}))
    assert len(extract_book(rgb).images) == 1


def test_a_refused_picture_is_recorded_not_merely_counted(tmp_path):
    """Silently dropping a picture is the failure that cannot be seen later.

    Same reasoning as the magazine's discarded furniture (D-433): a count says
    something went missing, a record says what.
    """
    path = tmp_path / "mixed.pdf"
    path.write_bytes(_page_with_pictures(4, [(0, 0, 612, 792), (100, 400, 8, 8)]))
    book = extract_book(path)
    assert len(book.discarded_images) == 2
    assert all(detail.startswith("p1 ") for detail in book.discarded_images), \
        "a discard must name the page it was on"


def test_with_images_false_leaves_the_blocks_alone(tmp_path):
    """The measurement scripts read blocks only; they must not pay for pictures."""
    path = tmp_path / "illustrated.pdf"
    path.write_bytes(_page_with_pictures(4, [(100, 400, 300, 200)]))
    assert extract_book(path, with_images=False).images == []
    assert [b.text for b in extract_book(path, with_images=False).blocks] == \
           [b.text for b in extract_book(path).blocks]


def test_jpeg_channel_count_is_read_from_the_frame_header():
    from app.pdf_extract import _jpeg_components
    from fixtures.build_pdf import jpeg_bytes

    assert _jpeg_components(jpeg_bytes(3)) == 3
    assert _jpeg_components(jpeg_bytes(4)) == 4
    assert _jpeg_components(jpeg_bytes(1)) == 1
    assert _jpeg_components(b"not a jpeg at all") is None
    assert _jpeg_components(b"\xff\xd8") is None, "a truncated JPEG must not crash"


def test_the_box_margin_does_not_swallow_the_line_of_prose_above_it():
    """A body line ending one line above a box must stay in the article.

    Real output before this: "…says Mia Falk of the Institute for Rope-making,
    Da-" kept its place while "vis, keeper of a museum of kites and" was carried
    to the foot of the page — a word broken in half, with the two halves in
    different paragraphs. It missed by less than a point; the box topped out at
    y=71.7, the 18pt heading margin lifted that to 89.7, and the line's centre
    sat at 88.8.
    """
    page = columnar_page(n_lines=14)
    column_x0 = BODY_LEFT + 172.0
    column_x1 = column_x0 + 160.0
    # A full-measure line of prose immediately above the box's first rule.
    prose = TextLine(text="Zhang of the Institute for Rope-making, Da-",
                     x0=column_x0, x1=column_x1, y0=134.0, y1=144.0,
                     size=9.0, page=0)
    # The box's own heading, in the same band but SHORT — this one belongs to
    # the box, and is what the margin exists for.
    heading = TextLine(text="ALSO IN THIS SECTION",
                       x0=column_x0, x1=column_x0 + 78.0, y0=122.0, y1=132.0,
                       size=9.0, page=0)
    box_lines = [TextLine(text=f"{20 + i} A listed article",
                          x0=column_x0, x1=column_x0 + 128.0,
                          y0=105.0 - 15.0 * i, y1=115.0 - 15.0 * i,
                          size=9.0, page=0) for i in range(6)]
    page.extend([prose, heading, *box_lines])
    rules = [(column_x0, column_x1, 118.0 - 15.0 * i) for i in range(8)]

    texts = [l.text for l in _read_page(page, rules)]
    assert prose.text in texts, "the prose line was lost entirely"
    assert heading.text in texts, "the box heading was lost entirely"
    listed = [t for t in texts if "A listed article" in t]
    assert listed, "the box was dropped instead of moved"

    # The prose must come before the deferred box; the heading must go with it.
    assert texts.index(prose.text) < texts.index(listed[0]), (
        "a full-measure line of prose was deferred with the box")
    assert texts.index(heading.text) > texts.index(prose.text), (
        "the box's own heading was left behind in the article")


def test_a_short_line_above_a_box_still_goes_with_it():
    """The margin's whole purpose, kept intact.

    Guards the fix above from being over-applied: chart labels and axis titles
    sitting above a box are furniture, and 20 of the 25 lines the margin caught
    across one issue were exactly that.
    """
    page = columnar_page(n_lines=14)
    column_x0 = BODY_LEFT + 172.0
    column_x1 = column_x0 + 160.0
    label = TextLine(text="$ per barrel", x0=column_x0, x1=column_x0 + 34.0,
                     y0=134.0, y1=144.0, size=9.0, page=0)
    box_lines = [TextLine(text=f"{20 + i} A listed article",
                          x0=column_x0, x1=column_x0 + 128.0,
                          y0=105.0 - 15.0 * i, y1=115.0 - 15.0 * i,
                          size=9.0, page=0) for i in range(6)]
    page.extend([label, *box_lines])
    rules = [(column_x0, column_x1, 118.0 - 15.0 * i) for i in range(8)]

    texts = [l.text for l in _read_page(page, rules)]
    listed = [t for t in texts if "A listed article" in t]
    assert listed, "the box was dropped instead of moved"
    assert texts.index(label.text) > texts.index("column 0 line 13 of this page"), (
        "a chart label above the box was left in the article flow")


def test_a_running_head_set_in_pieces_is_struck_whole():
    """Only one piece of a magazine's head recurs; all of it must still go.

    The head reads "[The Weekly Review August 15th 2026][Leaders 7]". The first half
    is on every page and recurs its way into the furniture list; the section half
    changes every few pages and never does. Struck by equality, the title went
    and "Leaders 7" stayed — and was then joined onto the prose beneath it:
    "…Democracies should engage with it anyway 8 Leaders".
    """
    pages = []
    sections = ["Leaders", "Britain", "Asia", "Culture", "Finance", "Europe"]
    for page_no in range(12):
        head_left = line("The Weekly Review August 15th 2026", x0=BODY_LEFT,
                         x1=BODY_LEFT + 105, y=760.0, size=8.0, page=page_no)
        # The section half changes every other page, so it can never recur.
        head_right = line(f"{sections[page_no // 2]} {page_no}", x0=BODY_LEFT + 200,
                          x1=BODY_LEFT + 250, y=760.0, size=8.0, page=page_no)
        body = column([f"page {page_no} line {i} of ordinary running prose here"
                       for i in range(12)], page=page_no, top=700.0)
        pages.append([head_left, head_right, *body])

    typo = measure_typography(pages)
    furniture = find_furniture(pages, typo)
    assert "the weekly review august #th #" in furniture, "the recurring half was not found"

    stripped = _strip_furniture(pages, furniture, typo)
    left = [l.text for page in stripped for l in page]
    assert not any("The Weekly Review" in t for t in left), "the recurring half survived"
    assert not any(t.startswith("Leaders") for t in left), (
        "the section half of the running head was left in the text")
    assert any("ordinary running prose" in t for t in left), "the body was deleted"


def test_containment_does_not_reach_into_prose():
    """The guard on the containment rule.

    A short recurring string must not delete a body line that merely contains
    it; only a margin line the string mostly accounts for is furniture.
    """
    from app.pdf_extract import _is_furniture

    furniture = {"the weekly review august #th #"}
    assert _is_furniture("8 Leaders The Weekly Review August 15th 2026", furniture)
    assert _is_furniture("The Weekly Review August 15th 2026 77", furniture)
    assert not _is_furniture(
        "She had read The Weekly Review August 15th 2026 from cover to cover that "
        "evening, and thought little of it", furniture), \
        "containment reached into a sentence"


def test_a_short_line_at_a_column_break_ends_its_paragraph():
    """Across a column break the vertical gap is a jump between frames.

    `_starts_paragraph` refuses to read the gap across a PAGE break for that
    reason, and a column break has the same problem — reading order leaves the
    foot of one column for the head of the next, so the gap goes negative and no
    rule spoke at all. A photo caption at the foot of a column was therefore
    glued to the top of the next: "Where did my hat go?" + "ic furniture—might
    make it vanish."
    """
    page = columnar_page(n_lines=12)
    caption = TextLine(text="Why oh why can’t I?", x0=BODY_LEFT,
                       x1=BODY_LEFT + 70.0, y0=34.0, y1=44.0, size=9.0, page=0)
    page.append(caption)

    texts = [l.text for l in _read_page(page)]
    order = texts.index(caption.text)
    following = texts[order + 1]
    typo = measure_typography([page])
    edge = {0: 160.0}
    from app.pdf_extract import _crosses_column
    assert _crosses_column(caption, [l for l in _read_page(page)][order + 1], typo, edge), (
        f"a caption at the column foot did not end its paragraph before {following!r}")


def test_a_full_line_at_a_column_break_still_flows_on():
    """Prose really does run from one column into the next mid-sentence.

    The rule must fire on a line that stopped early, never on one that filled
    its measure — otherwise every column boundary becomes a paragraph break and
    the book is shredded.
    """
    from app.pdf_extract import _crosses_column

    typo = typography()
    full = TextLine(text="a line that runs the whole width of its column here",
                    x0=BODY_LEFT, x1=BODY_LEFT + 160.0, y0=40.0, y1=50.0,
                    size=9.0, page=0)
    nextcol = TextLine(text="and the sentence continues over here",
                       x0=BODY_LEFT, x1=BODY_LEFT + 160.0, y0=700.0, y1=710.0,
                       size=9.0, page=0)
    assert not _crosses_column(full, nextcol, typo, {0: 160.0}), (
        "a full line at a column break was treated as a paragraph end")


def test_the_page_measure_is_a_width_not_a_line_end():
    """`_align_columns` moves later columns to a shared origin and leaves the
    first, so two columns of the same width end at different x. Measuring where
    a line ENDS therefore made a short line in the first column look full."""
    from app.pdf_extract import _crosses_column

    typo = typography()
    # Same width as the measure, but starting at the untouched first column's
    # origin — so its x1 is far to the right of the other columns'.
    shifted_full = TextLine(text="full width, first column", x0=72.0, x1=232.0,
                            y0=40.0, y1=50.0, size=9.0, page=0)
    nextcol = TextLine(text="the next column opens", x0=0.8, x1=160.8,
                       y0=700.0, y1=710.0, size=9.0, page=0)
    assert not _crosses_column(shifted_full, nextcol, typo, {0: 160.0})


# ── A running head set on two baselines ─────────────────────────────────────

def _two_line_head_page() -> list[TextLine]:
    """A page whose head is set as two lines rather than two pieces of one.

    The magazine sets ``[The Weekly Review August 15th 2026][48 Britain]`` side by
    side on most pages and stacked on some. Stacked, the second piece stands
    only 2pt clear of the body and was left among the body lines.
    """
    page = [
        TextLine("The Weekly Review August 15th 2026", x0=97.0, x1=202.0,
                 y0=732.0, y1=740.0, size=8.0, page=1),
        TextLine("48 Britain", x0=31.0, x1=71.0,
                 y0=722.0, y1=730.0, size=8.0, page=1),
    ]
    y = 700.0
    for index in range(6):
        page.append(TextLine(f"a line of ordinary running prose number {index}",
                             x0=BODY_LEFT, x1=MEASURE, y0=y, y1=y + 10.0,
                             size=12.0, page=1))
        y -= 14.0
    return page


def test_a_head_set_on_two_baselines_is_margin_in_full():
    """Both pieces, or the lower one joins the paragraph running over the page.

    The lower piece stands 2pt clear of the text and the band is 8, so taking
    only the anchor's baseline leaves it behind — where it was read as prose:
    "…had a significant 48 Britain | business career."
    """
    typo = typography(leading=4.0)
    found = {l.text for l in _margin_lines(_two_line_head_page(), typo)}
    assert "The Weekly Review August 15th 2026" in found
    assert "48 Britain" in found


def test_a_two_line_head_is_struck_as_one_object():
    """Only the publication line recurs, so the section piece goes with it.

    The section changes every few pages and never reaches the furniture list on
    its own. It is removed because it belongs to the same head, which is why the
    band and not the baseline has to be the unit.
    """
    typo = typography(leading=4.0)
    page = _two_line_head_page()
    kept = _strip_furniture([page], {"the weekly review august #th #"}, typo)[0]
    assert "48 Britain" not in {l.text for l in kept}
    assert len([l for l in kept if "ordinary running prose" in l.text]) == 6


def test_the_head_band_does_not_reach_into_an_evenly_set_page():
    """A page with no furniture on it must yield no margin lines at all."""
    typo = typography(leading=4.0)
    page = column(["a full line of ordinary running prose here"] * 8,
                  short_last=False)
    assert _margin_lines(page, typo) == []


def test_margin_rows_and_margin_lines_agree():
    """The two readings of the same page must not disagree about its furniture."""
    typo = typography(leading=4.0)
    page = _two_line_head_page()
    assert sorted(l.text for l in _margin_lines(page, typo)) == \
        sorted(l.text for row in _margin_rows(page, typo) for l in row)


# ── A line that overruns the measure at a column break ──────────────────────

def _boundary(width: float, *, edge: float = 160.0):
    """A line ``width`` wide at the foot of page 0, and page 1's first line."""
    prev = TextLine("the outgoing line", x0=31.0, x1=31.0 + width,
                    y0=100.0, y1=110.0, size=9.0, page=0)
    nxt = TextLine("the incoming line", x0=31.0, x1=31.0 + edge,
                   y0=700.0, y1=710.0, size=9.0, page=1)
    return prev, nxt, {0: edge}


def test_a_standfirst_does_not_continue_into_the_next_column():
    """A line set wider than the measure was set to a width of its own.

    A headline, a standfirst or a chart label overruns because it is not body
    text, and reading it as a continuation put a section's standfirst in front
    of the middle of somebody else's paragraph.
    """
    prev, nxt, edge = _boundary(160.0 * 1.3)
    assert _crosses_column(prev, nxt, typography(), edge) is True


def test_a_full_line_still_flows_into_the_next_column():
    """The common case: prose really does run from one column into the next."""
    prev, nxt, edge = _boundary(160.0)
    assert _crosses_column(prev, nxt, typography(), edge) is False


def test_a_line_barely_over_the_measure_still_flows():
    """A body line pushed past the measure by its own 'continues' glyph.

    Measured at 1.08x on the real issue, against genuine furniture at 1.21x and
    up. The threshold sits in the empty band between them, and this is the side
    that must not break.
    """
    prev, nxt, edge = _boundary(160.0 * 1.08)
    assert _crosses_column(prev, nxt, typography(), edge) is False


# ── A change of type size ───────────────────────────────────────────────────

def test_a_headline_does_not_continue_the_previous_paragraph():
    """18pt against a 12pt body is a different object, whatever the geometry.

    This is the only signal that survives a page break, where the gap rule is
    silent by construction — so without it a section headline at the top of a
    page continued the sentence that ended the page before.
    """
    body = line("…audible from southern Halden, upper Norvik and Port Amsel.")
    head = line("The world this week Business", size=18.0, page=1)
    assert _starts_paragraph(body, head, typography(signals=())) is True


def test_an_article_opening_in_small_caps_is_not_a_new_paragraph():
    """A magazine opens its articles a point under the body, and continues.

    At 1.11x this is the reason the threshold is a fifth and not a tenth: a
    tenth broke the paragraph after the first line of every article.
    """
    opening = line("AS THE SEVENTH long winter came to an end,", size=10.0)
    below = line("the case for replacing the roof was made", size=9.0)
    assert _starts_paragraph(opening, below, typography(signals=())) is False


def test_a_chart_source_note_does_not_join_the_prose_beside_it():
    """6pt furniture welded to 9pt prose — five blocks of one issue carried it."""
    note = line("Source: “The British General Election of 2024”", size=6.0)
    prose = line("ber 10 which mentioned “growth” four times).", size=9.0)
    assert _starts_paragraph(note, prose, typography(signals=())) is True


# ── A chart drawn without a grid ────────────────────────────────────────────

def _chart_page(chart_lines: int) -> list[TextLine]:
    """A column of prose with ``chart_lines`` of small type dropped into it."""
    page = []
    y = 700.0
    for index in range(6):
        page.append(TextLine(f"a line of ordinary running prose number {index}",
                             x0=BODY_LEFT, x1=MEASURE, y0=y, y1=y + 10.0,
                             size=12.0, page=0))
        y -= 14.0
    y -= 20.0
    for index in range(chart_lines):
        page.append(TextLine(f"axis label {index}", x0=BODY_LEFT + 6, x1=BODY_LEFT + 90,
                             y0=y, y1=y + 8.0, size=8.0, page=0))
        y -= 11.0
    return page


def test_an_unruled_chart_is_found_by_its_type():
    """No rules fence it off, so its size is all that is left to know it by."""
    page = _chart_page(4)
    seeds = _unruled_chart_seeds(page, 12.0)
    assert len(seeds) == 4
    assert not any(id(l) in seeds for l in page if "running prose" in l.text)


def test_one_small_line_is_not_a_chart():
    """A running head naming the chapter is small and comes ALONE.

    One book carried 248 of them — heads that change every few pages and so
    never recur their way into the furniture list. A chart never comes alone.
    """
    assert _unruled_chart_seeds(_chart_page(1), 12.0) == set()
    assert _unruled_chart_seeds(_chart_page(2), 12.0) == set()


def test_a_chart_between_two_halves_of_a_paragraph_is_deferred():
    """The whole point: the sentence must close over the chart, not around it."""
    page = _chart_page(4)
    prose = [l for l in page if "running prose" in l.text]
    # the article carries on beneath the chart
    y = min(l.y0 for l in page) - 24.0
    page.append(TextLine("and the sentence carries on down here to its end",
                         x0=BODY_LEFT, x1=MEASURE, y0=y, y1=y + 10.0,
                         size=12.0, page=0))
    out = _defer_boxed_inserts(page, [], detect_columns(page))
    kinds = [l.aside for l in out]
    assert kinds.count(True) >= 4
    body = [l for l in out if not l.aside]
    assert len(body) == len(prose) + 1
    # …and every deferred line still exists. Dropping one deletes paid text.
    assert len(out) == len(page)


# ── Hyphens a fragment merge left inside a line ─────────────────────────────

WORDS = {"within", "department", "chancellor"}


def test_a_word_broken_inside_a_line_is_closed_up():
    """pdfminer hands one visual line back in pieces, and merging them split a
    word in the middle of a sentence: "Both lie with- in a patched -up harbour
    and trade depart- ment". `_join_hyphenated` never sees it — it only ever
    looks at the seam between two LINES."""
    text = "Both lie with- in a trade depart- ment which absorbed the brief"
    assert _repair_inline_hyphens(text, WORDS, set()) == \
        "Both lie within a trade department which absorbed the brief"


def test_a_suspended_hyphen_is_left_exactly_as_it_was():
    """"tobacco- or onion-scented" is written that way on purpose.

    This is why the default here is the opposite of `_join_hyphenated`'s: that
    one joins when nothing is attested, because between two lines a hyphen is
    far more often the typesetter's. Inside a line it is usually meant, and
    joining these produces a word nobody wrote — "tobaccoor".
    """
    for text in ("the horrors of tobacco- or onion-scented porters",
                 "the four 16- and 17-year-olds who wrote in"):
        assert _repair_inline_hyphens(text, WORDS, set()) == text


def test_a_line_that_begins_on_a_hyphen_loses_only_its_space():
    """"souped" | "-up" — the break is on the other side of the hyphen.

    Nothing needs deciding: the compound keeps its hyphen either way. It is the
    SPACE that did not belong, and the trailing-hyphen test never fired because
    the head has no hyphen to find.
    """
    assert _join_hyphenated("a souped", "-up business", WORDS, set()) == \
        "a souped-up business"


def test_a_bullet_is_not_a_broken_compound():
    """A bullet is a hyphen and a SPACE, and a minus sign precedes a digit."""
    assert _join_hyphenated("the list", "- one item", WORDS, set()) == \
        "the list - one item"
    assert _join_hyphenated("growth of", "-5% this year", WORDS, set()) == \
        "growth of -5% this year"


def test_a_single_letter_is_never_the_start_of_a_broken_word():
    """No hyphenation table leaves one character behind.

    A book of lecture notes closed "I- A" to "IA" and "L- M" to "LM" — forms
    its own index had made words — until this guard, which is `_join_hyphenated`'s
    and is here for its reasons.
    """
    vocab = {"ia", "lm", "within"}
    for text in ("part I- A of the lecture", "section L- M of the index"):
        assert _repair_inline_hyphens(text, vocab, set()) == text


def test_a_capitalised_second_element_is_the_authors_hyphen():
    """"Anglo-Saxon" is a compound somebody wrote, not a word that broke."""
    assert _repair_inline_hyphens("the Anglo- Saxon world", {"anglosaxon"}, set()) \
        == "the Anglo- Saxon world"


def test_a_number_on_its_own_is_a_chart_label_wherever_it_sits():
    """A tick label can neither continue a sentence nor begin one.

    So unlike a chart's heading it needs no company to prove what it is. A '2'
    standing 46pt above its own chart, in a different column from anything
    already claimed, cut a sentence in two: "…in the harvest's first | 2 | dozen of
    baskets than the spring before."
    """
    page = _chart_page(1)                      # one small line: not a run
    stray = TextLine("2", x0=300.0, x1=304.0, y0=690.0, y1=697.0,
                     size=7.0, page=0)
    page.append(stray)
    seeds = _unruled_chart_seeds(page, 12.0)
    assert id(stray) in seeds


def test_a_number_at_the_body_size_is_left_alone():
    """A year in a sentence, a figure in a table: only SMALL type qualifies."""
    page = _chart_page(1)
    inline = TextLine("2026", x0=300.0, x1=316.0, y0=690.0, y1=700.0,
                      size=12.0, page=0)
    page.append(inline)
    assert id(inline) not in _unruled_chart_seeds(page, 12.0)


# ── A compound the book never writes, in a form it does ─────────────────────

def test_a_recurring_second_element_keeps_the_hyphen():
    """"seventh-highest" tells you "fifth-highest" without ever writing it.

    Neither "fifthhighest" nor "fifth-highest" is attested, and the default is
    to join — which produced "fifthhighest", "batterypowered", "fastgrowing"
    and "suicidebombing" in one issue. Measured over that issue the default got
    6 of 34 right and this gets 28.
    """
    seconds = second_elements({"seventh-highest", "solar-powered"})
    assert _join_hyphenated("the fifth-", "highest peak", set(), set(), seconds) \
        == "the fifth-highest peak"
    assert _join_hyphenated("a battery-", "powered taxi", set(), set(), seconds) \
        == "a battery-powered taxi"


def test_an_unattested_second_element_still_joins():
    """The default is unchanged where nothing at all is attested."""
    assert _join_hyphenated("depart-", "ment of trade", set(), set(),
                            second_elements({"seventh-highest"})) \
        == "department of trade"


def test_the_books_own_word_still_wins():
    """An attested closed form outranks the compound test, as it always did."""
    seconds = second_elements({"part-time"})
    assert _join_hyphenated("with-", "in the hour", {"within"}, set(), seconds) \
        == "within the hour"


def test_a_two_letter_second_element_is_not_evidence():
    """"-to" follows a hyphen in ten of one issue's compounds and broke two
    names in half — "Ernes-to", "Al-to". Counting was tried and is backwards:
    "-powered" and "-growing", both real repairs, recur once each."""
    assert second_elements({"rags-to-riches", "day-to-day"}) == {"riches", "day"}


# ── A standing cross-reference note ─────────────────────────────────────────

def test_apparatus_does_not_continue_the_sentence_above_it():
    """"→ ALSO IN THIS SECTION" is not the next words of the paragraph."""
    prose = line("…and the party has not recovered since")
    note = line(f"{REFERENCE_MARK} Read more at: weeklyreview.com/Britain")
    assert _starts_paragraph(prose, note, typography(signals=())) is True


def test_apparatus_does_not_run_into_the_next_column():
    """A note is set in whatever space is left at the foot of a column.

    The text at the top of the next one is the article resuming, not the note
    continuing — and geometry cannot tell them apart, because the note's last
    line fills 74% of the measure, exactly what a paragraph's last line does.
    Without this the magazine's postal address read on into a reader's letter,
    and discarding the note then discarded 637 characters of the letter.
    """
    typo = typography(leading=4.0)
    note = [line(f"{REFERENCE_MARK} Letters should be addressed", y=90.0),
            line("weeklyreview.com/letters", x1=BODY_LEFT + 82, y=70.0)]
    resumes = line("The ponds in winter, the village’s finest hours", y=600.0)
    assert _apparatus_ends(note, note[-1], resumes, typo) is True


def test_prose_still_flows_into_the_next_column():
    """Only a block the mark OPENED is stopped by the seam."""
    typo = typography(leading=4.0)
    prose = [line("the party has not recovered since,", y=90.0),
             line("and its members know it", y=70.0)]
    resumes = line("which is why the leadership keeps changing", y=600.0)
    assert _apparatus_ends(prose, prose[-1], resumes, typo) is False


def test_a_note_that_has_not_reached_the_seam_keeps_going():
    """Inside its own column the note is ordinary text and reads on."""
    typo = typography(leading=4.0)
    note = [line(f"{REFERENCE_MARK} Letters should be addressed", y=90.0)]
    assert _apparatus_ends(note, note[-1], line("to the Editor at:", y=80.0),
                           typo) is False


# ── A crosshead, set in another weight ──────────────────────────────────────

BODY_FACE = "reviewserif-light"
BOLD_FACE = "reviewserif-semibold"


def _faced(text, face, *, x1=MEASURE, y=700.0, share=1.0):
    return TextLine(text=text, x0=BODY_LEFT, x1=x1, y0=y, y1=y + 10.0,
                    size=12.0, page=0, font=face, font_share=share)


def test_the_subset_prefix_is_not_part_of_the_face():
    """The same face carries a different prefix on every page it is subset for,
    and the WEIGHT is the whole question here — unlike `_font_family`, which
    drops it on purpose."""
    assert _font_face("LIGBPI+ReviewSerif-Light") == "reviewserif-light"
    assert _font_face("LIGBPH+ReviewSerif-SemiBold") == "reviewserif-semibold"
    assert _font_face("LIGBPI+ReviewSerif-Light") != \
        _font_face("LIGBPH+ReviewSerif-SemiBold")


def test_a_crosshead_does_not_introduce_its_paragraph_from_inside_it():
    """"You have no power here!" is the same SIZE as the paragraph beneath it,
    the same measure and one normal leading away. Only the weight differs."""
    typo = typography(body_font=BODY_FACE)
    head = [_faced("You have no power here!", BOLD_FACE, x1=BODY_LEFT + 96)]
    body = _faced("The government now takes in around $4bn", BODY_FACE)
    assert _crosshead_ends(head, body, typo, {0: 300.0}) is True


def test_an_article_opening_in_another_face_is_not_a_crosshead():
    """The magazine opens every article in small caps — also another face, also
    the first line of its block, but a line of set prose running the full
    measure. Breaking after it cut a word in half: "…sent American spe- | cial
    carpenters to raise the harbour's bell"."""
    typo = typography(body_font=BODY_FACE)
    opening = [_faced("WHEN OLD CAPTAIN HALVORSEN hired three spe-",
                      "reviewserif-smallcaps", x1=BODY_LEFT + 300)]
    body = _faced("cial carpenters to raise the harbour’s bell", BODY_FACE)
    assert _crosshead_ends(opening, body, typo, {0: 300.0}) is False


def test_a_line_of_italics_inside_a_paragraph_is_not_a_crosshead():
    """Breaking on ANY change of face was tried and measured far worse — 6 cut
    sentences became 34 and 804 blocks became 900, because a line whose italics
    outweigh its roman flips its dominant face mid-sentence. What makes a
    crosshead is not the change but its EXTENT: one line, alone."""
    typo = typography(body_font=BODY_FACE)
    started = [_faced("Norvik, Halden and Port Amsel signed a lighthouse",
                      BODY_FACE),
               _faced("co-operation agreement,", "reviewserif-italic",
                      x1=BODY_LEFT + 90)]
    body = _faced("which was considered as binding as any handshake", BODY_FACE)
    assert _crosshead_ends(started, body, typo, {0: 300.0}) is False


def test_a_paragraph_that_merely_OPENS_in_bold_is_not_a_crosshead():
    """"The first weekend. You surely" is bold for two thirds of its line and
    body for the rest, and breaking after it cuts the sentence the run-in opens.

    The dominant face alone cannot tell it from a crosshead — both come out
    bold. What separates them is how much of the line the face accounts for:
    crossheads sit at 1.00, run-ins and small-caps openings at 0.50-0.89.
    """
    typo = typography(body_font=BODY_FACE)
    run_in = [_faced("The first weekend. You surely", BOLD_FACE,
                     x1=BODY_LEFT + 120, share=0.69)]
    body = _faced("want a ladder, and in your final couple of days", BODY_FACE)
    assert _crosshead_ends(run_in, body, typo, {0: 300.0}) is False


def test_a_whole_line_in_another_face_still_is_one():
    """The same line, wholly bold, is the subheading it looks like."""
    typo = typography(body_font=BODY_FACE)
    head = [_faced("Hang it up, hang it up there", BOLD_FACE,
                   x1=BODY_LEFT + 200, share=1.0)]
    body = _faced("The last chore is checking that the lamps get filled",
                  BODY_FACE)
    assert _crosshead_ends(head, body, typo, {0: 300.0}) is True


# ── A crosshead landing mid-sentence, with no paragraph gap before it ───────

def test_a_crosshead_with_no_gap_before_it_is_recognised_on_arrival():
    """`_crosshead_ends` can only close a crosshead already isolated in
    `current` — this is the other half, asked of the line about to be
    appended. Reproduces the reported shape: `…for several national-` /
    `Ruled out` / `ities. Through the second rehearsal…`, where the
    sentence never pauses for the heading at all."""
    typo = typography(body_font=BODY_FACE)
    previous = _faced("…tarian programmes for several national-", BODY_FACE)
    line = _faced("Ruled out", BOLD_FACE, x1=BODY_LEFT + 64)
    assert _crosshead_opens(previous, line, typo, {0: 300.0}) is True


def test_a_crosshead_does_not_open_with_no_broken_word_before_it():
    """The first, broader version of this rule fired 25 times on one issue —
    on every article's own kicker-and-headline pair, which a DIFFERENT rule
    already separates correctly (just not through `_starts_paragraph`).
    `_TRAILING_HYPHEN_RE` is what tells the two apart: a kicker follows the
    end of the PREVIOUS article, never a broken word — same test
    `_starts_paragraph` asks first, for the same reason."""
    typo = typography(body_font=BODY_FACE)
    previous = _faced("Republican, told The Weekly Review that DHS has been.",
                      BODY_FACE)
    line = _faced("Ruled out", BOLD_FACE, x1=BODY_LEFT + 64)
    assert _crosshead_opens(previous, line, typo, {0: 300.0}) is False


def test_a_crosshead_does_not_open_after_another_crosshead():
    """Two heavy-face lines in a row is `_crosshead_ends`'s own question — a
    crosshead can only interrupt BODY text, or a run of same-face crossheads
    would keep re-triggering the hold-open dance on every line."""
    typo = typography(body_font=BODY_FACE)
    previous = _faced("A previous heading over-", "reviewserif-smallcaps")
    line = _faced("Ruled out", BOLD_FACE, x1=BODY_LEFT + 64)
    assert _crosshead_opens(previous, line, typo, {0: 300.0}) is False


def test_an_ordinary_continuation_does_not_open_a_crosshead():
    """No face change, so there is nothing here for this rule to say —
    `_starts_paragraph` already owns an ordinary short line."""
    typo = typography(body_font=BODY_FACE)
    previous = _faced("…for several national-", BODY_FACE)
    line = _faced("short line", BODY_FACE, x1=BODY_LEFT + 64)
    assert _crosshead_opens(previous, line, typo, {0: 300.0}) is False


def test_an_italic_of_the_bodys_own_weight_does_not_open_a_crosshead():
    """An italic cut of the body's own weight class compares equal on
    `_font_weight` and cannot pass — same reasoning `_heavier_than_body` uses
    for a settled crosshead, asked here of the incoming line instead."""
    typo = typography(body_font=BODY_FACE)
    previous = _faced("…for several national-", BODY_FACE)
    line = _faced("a Latin aside", "reviewserif-lightitalic", x1=BODY_LEFT + 64)
    assert _crosshead_opens(previous, line, typo, {0: 300.0}) is False


def test_a_bold_run_in_does_not_open_a_crosshead():
    """"The first weekend. You surely" is bold for two thirds of its line
    and body for the rest — an ordinary paragraph opening on a run-in, not a
    heading landing mid-sentence. `font_share` is what tells them apart."""
    typo = typography(body_font=BODY_FACE)
    previous = _faced("…for several national-", BODY_FACE)
    line = _faced("The first weekend. You surely", BOLD_FACE,
                 x1=BODY_LEFT + 120, share=0.69)
    assert _crosshead_opens(previous, line, typo, {0: 300.0}) is False


def test_a_full_width_bold_line_does_not_open_a_crosshead():
    """A standfirst set in the heavier face but run to the column's own
    measure is not a crosshead — short is what separates the two."""
    typo = typography(body_font=BODY_FACE)
    previous = _faced("…for several national-", BODY_FACE)
    line = _faced("A standfirst that runs the width of the column", BOLD_FACE,
                 x1=BODY_LEFT + 296)
    assert _crosshead_opens(previous, line, typo, {0: 300.0}) is False


def test_the_books_own_name_outranks_the_capital_guard():
    """"Open-" | "AI" in a magazine that writes OpenAI on every page.

    A capitalised second element is normally the author's compound, and that
    test used to be asked before the vocabulary was consulted at all.
    """
    assert _join_hyphenated("of Halden and Open-", "AI may unlock",
                            {"openai"}, set()) == "of Halden and OpenAI may unlock"


def test_a_lower_case_prefix_keeps_its_hyphen_before_a_capital():
    """"post-Medieval" is a prefix on a capitalised word, not one word broken —
    the single case in seven books where the vocabulary alone was wrong."""
    assert _join_hyphenated("in post-", "Medieval Europe",
                            {"postmedieval"}, set()) == "in post-Medieval Europe"


def test_a_compound_the_book_never_closes_keeps_its_hyphen():
    """Anglo-Saxon: capitalised second element, and no attested closed form."""
    assert _join_hyphenated("the Anglo-", "Saxon world", {"openai"}, set()) \
        == "the Anglo-Saxon world"


# ── A ligature is one codepoint and two letters ─────────────────────────────

def test_a_ligature_counts_as_the_letters_it_carries():
    """"ﬁ" is U+FB01. Decomposition alone would also split "à" into a letter
    and an accent, and "pied-à-terre" is a genuine one-letter element."""
    assert _letters("ﬁ") == 2
    assert _letters("ﬄ") == 3
    assert _letters("é") == 1
    assert _letters("à") == 1


def test_a_word_broken_after_a_ligature_is_still_joined():
    """The single-letter rule read "ﬁ-nancial" as a one-letter prefix and kept
    the hyphen, in a magazine that sets every "fi" as a ligature."""
    assert _join_hyphenated("who offered ﬁ-", "nancial support", set(), set()) \
        == "who offered ﬁnancial support"


def test_a_genuine_one_letter_element_keeps_its_hyphen():
    """No hyphenation table leaves one letter behind, so U-turn, X-ray and
    e-mail are the author's — and so is the à of pied-à-terre."""
    assert _join_hyphenated("made a U-", "turn on policy", {"uturn"}, set()) \
        == "made a U-turn on policy"
    assert _join_hyphenated("a pied-à-", "terre in Paris", set(), set()) \
        == "a pied-à-terre in Paris"


# ── What the rule could not decide, recorded rather than resolved ───────────

def test_an_undecidable_hyphen_is_recorded_with_its_context():
    """The set where all four of the rule's questions come back empty.

    69 per book across the corpus, and the guess it makes is right 64.7% of the
    time against the publishers' own EPUBs — which is why the question leaves
    this module rather than being answered inside it.
    """
    pages = [[line("…and in the mean-", y=700.0),
              line("time the government waited", y=690.0)]]
    found = undecidable_hyphens(pages, words=set(), hyphenated=set(),
                                seconds=set())
    assert [(c.prefix, c.suffix, c.rule) for c in found] == [("mean", "time", "join")]
    assert "mean" not in found[0].before          # the stem is stripped off
    assert found[0].after.startswith("the government")


def test_a_hyphen_the_book_itself_answers_is_not_recorded():
    """Only what the four questions leave open leaves the module."""
    pages = [[line("…and in the mean-", y=700.0),
              line("time the government waited", y=690.0)]]
    assert undecidable_hyphens(pages, {"meantime"}, set(), set()) == []
    assert undecidable_hyphens(pages, set(), {"mean-time"}, set()) == []


def test_the_rules_own_answer_travels_with_the_candidate():
    """So a failure to reach a model is a no-op rather than a guess of its own."""
    pages = [[line("…a battery-", y=700.0), line("powered taxi arrived", y=690.0)]]
    found = undecidable_hyphens(pages, set(), set(), {"powered"})
    assert found[0].rule == "keep"
    assert found[0].hyphenated == "battery-powered"
    assert found[0].joined == "batterypowered"


# ── A word is not finished, so the paragraph is not either ──────────────────

def test_a_paragraph_never_opens_inside_a_hyphenated_word():
    """"an awkward corner of the col-" | "lective potato patch".

    Found while measuring something else: 299 paragraphs across eleven books
    opened inside one word, and both halves reach the reader split between two
    paragraphs. No typesetter breaks off mid-word and starts again, so this
    outranks every other rule — it is not evidence about the layout, it is the
    word itself.
    """
    typo = typography(leading=1.0, para_gap=1.6)
    broken = line("an awkward corner of the col-", y=700.0)
    # 4pt of white against a 1.6pt threshold: a paragraph gap by any reading,
    # and the gap rule alone would open one here.
    rest = line("lective potato patch. Four", y=686.0)
    assert _leading_gap(broken, rest) > typo.para_gap
    assert _starts_paragraph(broken, rest, typo) is False


def test_an_ordinary_line_still_obeys_the_gap():
    """The guard is about the hyphen, not about switching the gap rule off."""
    typo = typography(leading=1.0, para_gap=1.6)
    finished = line("an awkward corner of the process.", y=700.0)
    opening = line("Four other things follow from that", y=686.0)
    assert _starts_paragraph(finished, opening, typo) is True


# ── who owns a line ──────────────────────────────────────────────────────────
# Three faults reported off one weekly's issue, all of the shape "a line was
# given to the wrong owner". See docs/MAGAZINE_COLUMN_OWNERSHIP_INVESTIGATION.md.

def test_a_page_number_is_not_a_word_of_the_running_head_beside_it():
    """They share a baseline at the page foot and stand 30pt apart. Joined, the
    string carries the page number and is therefore unique on every page — so
    `find_furniture`, which works on recurrence, found NOTHING across 80 pages
    and every running head reached the prose."""
    from app.pdf_extract import _merge_baseline_fragments

    merged = _merge_baseline_fragments([
        line("28", x0=35.0, x1=44.4, y=16.0, size=6.5),
        line("THE METROPOLITAN, MARCH 9, 2026", x0=74.7, x1=192.7, y=16.0, size=6.5),
    ])
    assert [m.text for m in merged] == ["28", "THE METROPOLITAN, MARCH 9, 2026"]


def test_a_stretched_word_space_is_still_one_line():
    """The gap that a justified line legitimately opens. Measured over the
    corpus, the widest is 2.90x the type size and not one reaches 3.0x."""
    from app.pdf_extract import _merge_baseline_fragments

    merged = _merge_baseline_fragments([
        line("perfect happiness. We", x0=72.0, x1=200.0, y=500.0, size=12.0),
        line("won't", x0=224.0, x1=260.0, y=500.0, size=12.0),   # 2.0x the size
    ])
    assert len(merged) == 1


def test_a_wide_gap_between_two_scraps_of_a_facsimile_is_not_a_folio():
    """The narrowing the corpus forced. Split on width alone, a scanned book's
    handwriting plates come apart into one block per scrap and the book went from
    1.73 to 2.12 times its real length. One side of the gap has to BE a page
    number, which noise is not."""
    from app.pdf_extract import _merge_baseline_fragments

    merged = _merge_baseline_fragments([
        line("ii#f -w;rf..", x0=100.0, x1=160.0, y=400.0, size=7.0),
        line(",.,.", x0=320.0, x1=360.0, y=400.0, size=7.0),     # 22x the size
    ])
    assert len(merged) == 1


def test_a_title_centred_over_three_columns_belongs_to_the_page():
    """`Column.holds` judges on the midpoint, so a page title centred over an ODD
    grid lands inside the middle column and is emitted as that column's first
    line — between "may be offer-" and "ing the industry" on the measured page.
    """
    from app.pdf_extract import Column, _page_headers

    columns = [Column(35.0, 195.5), Column(203.6, 366.1), Column(374.2, 534.7)]
    title = line("THE DESK", x0=228.3, x1=338.7, y=709.5, size=22.0)
    body = [title]
    for i, column in enumerate(columns):
        for n in range(6):
            body.append(line(f"body {i}-{n}", x0=column.x0, x1=column.x1,
                             y=660.0 - n * 12, size=10.5))
    assert id(title) in _page_headers(body, columns)


def test_a_crosshead_opening_a_column_is_not_a_page_title():
    """The test a page header passes and a crosshead cannot: a crosshead has its
    neighbours' text beside it at the same height."""
    from app.pdf_extract import Column, _page_headers

    columns = [Column(35.0, 195.5), Column(203.6, 366.1), Column(374.2, 534.7)]
    crosshead = line("A Change of Subject", x0=203.6, x1=330.0, y=660.0, size=16.0)
    body = [crosshead]
    for i, column in enumerate(columns):
        for n in range(6):
            body.append(line(f"body {i}-{n}", x0=column.x0, x1=column.x1,
                             y=672.0 - n * 12, size=10.5))
    assert _page_headers(body, columns) == set()


def test_a_gutter_that_display_type_fills_is_found_one_level_down():
    """The article-opening page: a photograph fills the top left, so two of the
    three columns exist only in the lower half while the third runs the full
    height — and every display line finds a companion in that third column, so
    D-439's guard passes them all and the gutter they cross is missed.

    Asking the same question of one column's OWN lines breaks it open: in that
    set the display lines have no companions left.
    """
    from app.pdf_extract import detect_columns

    lines = []
    # The full-height column on the right.
    for n in range(30):
        lines.append(line(f"right {n}", x0=374.0, x1=534.0, y=740.0 - n * 12, size=10.5))
    # Two columns, lower half only, with a gutter comfortably over
    # `_MIN_GUTTER_PT`. The projection buckets are 2pt, so a gutter at the
    # minimum leaves only three empty buckets once the lines either side have
    # claimed their own — that arithmetic is not what this test is about.
    for n in range(20):
        lines.append(line(f"left {n}", x0=35.0, x1=186.0 - (n % 5) * 3,
                          y=250.0 - n * 12, size=10.5))
        lines.append(line(f"mid {n}", x0=204.0, x1=365.0 - (n % 4) * 3,
                          y=250.0 - n * 12, size=10.5))
    # Display type across the two, each at the height of a right-column line.
    for n, text in enumerate(("KICKER", "THE HEADLINE", "the standfirst", "BY A NAME")):
        lines.append(line(text, x0=51.0, x1=346.0, y=740.0 - n * 12, size=11.0))

    columns = detect_columns(lines)
    assert len(columns) == 3, [(c.x0, c.x1) for c in columns]


# ── Ornaments, stacked pieces, and captions with no picture ─────────────────
#
# A second reading of the same magazine issue after D-475, in
# docs/MAGAZINE_READING_ORDER_INVESTIGATION.md. Three mechanisms, all of them
# reading order or text that should never have been text.


class FakeFigure(list):
    """The smallest thing `_ornament_fonts` walks: a list of ``LTChar``."""


def glyph(text: str, font: str, *, x0: float = 0.0, width: float | None = None,
          size: float = 10.0, y0: float = 700.0):
    from pdfminer.layout import LTChar

    char = LTChar.__new__(LTChar)
    char._text = text
    char.fontname = font
    char.x0 = x0
    char.x1 = x0 + (size * 0.5 if width is None else width)
    char.y0, char.y1 = y0, y0 + size
    char.size = size
    return char


def prose_glyphs(font: str = "AdobeCaslonPro-Regular", size: float = 10.0):
    """Enough distinct characters that the font is plainly setting text."""
    return [glyph(ch, font, x0=n * 5.0, size=size)
            for n, ch in enumerate("the quick brown fox jumps over a lazy dog")]


def test_a_rule_font_glyph_is_an_ornament_not_text():
    """The section break a magazine draws as one 40pt character "1".

    Both halves of the test are load-bearing: it inks a single character, and it
    draws that character far wider than any letter can be. See
    `ORNAMENT_MIN_STRETCH`.
    """
    page = FakeFigure(prose_glyphs()
                      + [glyph("1", "PXHOAT+TMPKirbyRule-Regular",
                               x0=200.0, width=157.5, size=40.0)])
    found = _ornament_fonts(page)
    assert "tmpkirbyrule" in found, found
    assert "adobecaslonpro" not in found, "the body font was called an ornament"


def test_an_ornament_glued_to_a_byline_leaves_no_trace():
    """The wiring, not just the classifier.

    On the measured page pdfminer handed back ONE text line carrying the byline
    and the 40pt ornament beneath it. Two things had to happen: the glyph must
    not print, and the line's BOX must shrink to what is left — the inflated box
    put the byline 30 points higher than it is printed, and `order_by_columns`
    sorts on y1, so it was read a line early, in the middle of a sentence.
    """
    from pdfminer.layout import LTTextLineHorizontal

    chars = [glyph(ch, "TMPAdobeCaslonPro-Italic", x0=98.0 + n * 4.5,
                   size=11.0, y0=203.0)
             for n, ch in enumerate("\u2014Gabriel Ravenscombe")]
    chars.append(glyph("1", "PXHOAT+TMPKirbyRule-Regular",
                       x0=35.0, width=157.5, size=40.0, y0=191.0))
    line = LTTextLineHorizontal.__new__(LTTextLineHorizontal)
    line._objs = chars
    line.x0, line.x1 = 35.0, 192.7
    line.y0, line.y1 = 191.0, 231.0

    read = list(_iter_text_lines(line, 0, frozenset(),
                                 ornaments=frozenset({"tmpkirbyrule"})))
    assert len(read) == 1, read
    assert read[0].text == "\u2014Gabriel Ravenscombe", read[0].text
    assert read[0].y1 == pytest.approx(214.0), \
        f"the ornament's box survived: y1={read[0].y1}"


def test_a_line_that_is_only_an_ornament_yields_nothing():
    from pdfminer.layout import LTTextLineHorizontal

    line = LTTextLineHorizontal.__new__(LTTextLineHorizontal)
    line._objs = [glyph("1", "PXHOAT+TMPKirbyRule-Regular",
                        x0=204.7, width=157.5, size=40.0, y0=575.0)]
    line.x0, line.x1 = 204.7, 362.2
    line.y0, line.y1 = 575.0, 615.0
    assert list(_iter_text_lines(line, 0, frozenset(),
                                 ornaments=frozenset({"tmpkirbyrule"}))) == []


def test_a_sideways_credit_line_is_not_an_ornament():
    """A credit set vertically up the page edge reports a rotated box.

    Its 3.3pt letters measure 1.8x their own size by the same arithmetic the
    ornament fails at 3.9x — which is why width alone cannot decide, and the
    alphabet test is what separates them: this font inks a whole word.
    """
    page = FakeFigure(
        [glyph(ch, "TMPNeutraface-Book", x0=538.0, width=6.0, size=3.3, y0=50.0 - n)
         for n, ch in enumerate("PHOTOGRAPH")])
    assert _ornament_fonts(page) == frozenset()


def test_a_scanned_book_s_hyphen_font_is_not_an_ornament():
    """The false positive the CORPUS found, and the reason for the scale test.

    An OCR'd book supplies its hyphens from a one-character subset font of its
    own. That glyph measures 4.0x its own size — wider than the real ornament's
    3.94x — so width and alphabet together are not enough. What separates them is
    that an ornament is set at DISPLAY size: measured over 32 books, the four
    real ornaments run 1.25-3.81x the page's median glyph and every false
    candidate 0.30-0.63x. Without this the rule deleted a hyphen from the middle
    of a word in two books.
    """
    page = FakeFigure(prose_glyphs(size=9.6)
                      + [glyph("-", "Fd626532", x0=119.5, width=11.3, size=2.8)])
    assert _ornament_fonts(page) == frozenset()


def test_a_scanned_run_of_letters_is_not_an_ornament():
    """pdfminer hands one scanned item back as "e-o" — three letters, one glyph.

    A set of size one is not the same question as a character of length one, and
    the corpus is where that distinction cost something: dropping this takes
    three letters out of "passage-or".
    """
    page = FakeFigure(prose_glyphs(size=9.6)
                      + [glyph("e-o", "Fd633953", x0=228.5, width=21.4, size=7.0)])
    assert _ornament_fonts(page) == frozenset()


def test_a_drop_cap_is_not_an_ornament():
    """One distinct character, but set at a letter's own proportions."""
    page = FakeFigure(prose_glyphs()
                      + [glyph("T", "Caslon-DropCap", x0=300.0, width=30.0, size=42.0)])
    assert _ornament_fonts(page) == frozenset()


def stacked_page() -> list[TextLine]:
    """Two pieces on one page: three columns, and a blank strip across all of them.

    No rule, no picture and no spanning line marks the seam — which is the whole
    difficulty. See `_stacked_bands`.
    """
    out: list[TextLine] = []
    for index in range(3):
        x0 = BODY_LEFT + index * 172.0
        for n in range(6):                       # the piece above the strip
            y = 700.0 - n * 12.0
            out.append(TextLine(text=f"upper {index}.{n} running prose on this page",
                                x0=x0, x1=x0 + 160.0, y0=y, y1=y + 10.0,
                                size=9.0, page=0))
        for n in range(6):                       # …and the piece below it
            y = 600.0 - n * 12.0
            out.append(TextLine(text=f"lower {index}.{n} running prose on this page",
                                x0=x0, x1=x0 + 160.0, y0=y, y1=y + 10.0,
                                size=9.0, page=0))
    return out


def test_two_pieces_stacked_on_one_page_are_read_in_turn():
    """Every column's upper half before any column's lower half.

    Without the strip, `order_by_columns` reads each column whole and hands the
    first piece's tail straight to the second piece's head — four welds on the
    measured page, three of them mid-word.
    """
    page = stacked_page()
    columns = detect_columns(page)
    assert len(columns) == 3, f"found {len(columns)} columns"
    assert len(_stacked_bands(page, columns)) == 1, "the seam was not found"
    read = [l.text for l in order_by_columns(page, columns)]
    last_upper = max(n for n, t in enumerate(read) if t.startswith("upper"))
    first_lower = min(n for n, t in enumerate(read) if t.startswith("lower"))
    assert last_upper < first_lower, read


def test_an_ordinary_paragraph_space_does_not_stack_a_page():
    """One column's paragraph gap is not a seam — every column must show one."""
    page = [l for l in stacked_page()]
    moved = []
    for l in page:
        # Close the strip in two of the three columns, leaving one gap behind.
        if l.text.startswith("lower") and not l.text.startswith("lower 0"):
            moved.append(replace(l, y0=l.y0 + 88.0, y1=l.y1 + 88.0))
        else:
            moved.append(l)
    columns = detect_columns(moved)
    assert _stacked_bands(moved, columns) == []


def cartooned_page() -> tuple[list[TextLine], TextLine]:
    """Three columns, a cartoon caption at the foot, and one column running past it.

    The geometry of the measured page: columns 1 and 2 stop halfway down, the
    caption straddles the gutter between them near the page foot, and column 0
    carries on BELOW the caption's top edge.
    """
    out: list[TextLine] = []
    for index in range(3):
        x0 = BODY_LEFT + index * 172.0
        depth = 40 if index == 0 else 20
        for n in range(depth):
            y = 700.0 - n * 12.0
            out.append(TextLine(text=f"column {index} line {n} of this page",
                                x0=x0, x1=x0 + 160.0, y0=y, y1=y + 10.0,
                                size=9.0, page=0))
    left, right = BODY_LEFT + 172.0, BODY_LEFT + 2 * 172.0 + 160.0
    middle = (left + right) / 2
    caption = TextLine(text="\u201cI like counting the boats from the window.\u201d",
                       x0=middle - 75.0, x1=middle + 75.0, y0=236.0, y1=248.0,
                       size=12.0, page=0, font="adobecaslonpro-italic")
    out.append(caption)
    return out, caption


def test_a_caption_with_no_picture_does_not_cut_a_band():
    """A cartoon's caption straddles a gutter and is held by no column.

    It has to be recognised BEFORE `order_by_columns`, because `spans()` would
    otherwise read it as a headline and cut a band across the whole page at the
    foot of it — stranding the lines of a column the caption never touches, and
    welding a word in half two columns away.
    """
    page, caption = cartooned_page()
    columns = detect_columns(page)
    assert len(columns) == 3, f"found {len(columns)} columns"
    adrift = _adrift_lines(page, columns)
    assert id(caption) in adrift, "the caption was not recognised"

    read = [l.text for l in order_by_columns(page, columns, None, None, adrift)]
    first = [read.index(t) for t in (f"column {i} line 0 of this page"
                                     for i in range(3))]
    assert first == sorted(first), f"columns read out of order: {first}"
    stranded = [t for t in read[read.index("column 1 line 0 of this page"):]
                if t.startswith("column 0")]
    assert not stranded, f"column 0 lines stranded past column 1: {stranded}"


def test_without_the_rule_the_caption_is_read_as_prose():
    """What the rule is left holding, once the band model stopped cutting.

    This page used to strand a column without the rule: `spans()` read the
    caption as a headline and flushed the WHOLE page's band at the foot of it.
    That half is now prevented one step earlier — a line spanning some columns
    cuts only the ones it reaches — so the geometry no longer reproduces the
    ordering fault, and asserting that it does would pin a fault that is fixed.

    What still differs is the caption's KIND. Unrecognised, it is emitted as an
    ordinary line of the article's prose; recognised, it leaves the flow as an
    aside and the reader gets it as a caption.
    """
    page, caption = cartooned_page()
    columns = detect_columns(page)

    plain = _defer_captions(order_by_columns(page, columns), [], columns, set())
    assert not [l for l in plain if l.text == caption.text and l.aside], \
        "the caption left the flow with no rule to recognise it"

    adrift = _adrift_lines(page, columns)
    marked = _defer_captions(
        order_by_columns(page, columns, None, None, adrift), [], columns, adrift)
    assert [l for l in marked if l.text == caption.text
            and l.aside_kind == "caption"], "the caption was not deferred"


def partial_span_page() -> list[TextLine]:
    """A section front: a wide block over two columns of three, listings in the third.

    The geometry of the measured page. The masthead and standfirst are set across
    columns 0 and 1 and stop halfway down; column 2 carries listings that run the
    full height of the page; below the wide block all three columns resume.
    """
    out: list[TextLine] = []
    for index in range(3):
        x0 = BODY_LEFT + index * 172.0
        # Column 2 runs the whole page; 0 and 1 only resume below the wide block.
        top = 700.0 if index == 2 else 520.0
        for n in range(int((top - 220.0) / 12.0)):
            y = top - n * 12.0
            out.append(TextLine(text=f"column {index} line {n} of this page",
                                x0=x0, x1=x0 + 160.0, y0=y, y1=y + 10.0,
                                size=9.0, page=0))
    for n in range(14):
        y = 700.0 - n * 12.0
        out.append(TextLine(text=f"wide line {n} across two columns",
                            x0=BODY_LEFT + 6.0, x1=BODY_LEFT + 172.0 + 154.0,
                            y0=y, y1=y + 10.0, size=10.5, page=0))
    return out


def test_a_partial_span_line_does_not_cut_the_columns_it_misses():
    """The band a spanning line cuts reaches only as far as the line does.

    Cut page-wide, each of the wide block's lines flushed the whole band, so the
    listings column came out one line at a time between them — two pieces
    alternating a line at a time, which is what the reader reported as
    unreadable. Cut per column, the listings column carries no cut at all and is
    read whole.
    """
    page = partial_span_page()
    columns = detect_columns(page)
    assert len(columns) == 3, f"found {len(columns)} columns"

    read = [l.text for l in order_by_columns(page, columns)]
    assert sorted(read) == sorted(l.text for l in page), "text lost or gained"

    listings = [i for i, t in enumerate(read) if t.startswith("column 2 line ")]
    assert listings == list(range(listings[0], listings[0] + len(listings))), \
        "the listings column was diced by the wide block's cuts"
    assert [read[i] for i in listings] == sorted(
        (t for t in read if t.startswith("column 2 line ")),
        key=lambda t: int(t.split()[3])), "the listings column was reordered"


def test_a_column_s_own_first_line_is_not_adrift():
    """Nothing above it means nothing left it behind."""
    page = columnar_page(n_lines=12)
    columns = detect_columns(page)
    head = TextLine(text="An italic standfirst opening the column",
                    x0=columns[0].x0, x1=columns[0].x0 + 150.0,
                    y0=760.0, y1=774.0, size=12.0, page=0,
                    font="adobecaslonpro-italic")
    page.append(head)
    assert _adrift_lines(page, columns) == set()


def test_an_italic_line_inside_the_flow_is_not_adrift():
    """A quoted title set italic in running prose stays in the prose."""
    page = columnar_page(n_lines=12)
    columns = detect_columns(page)
    inside = TextLine(text="Quiet Days", x0=columns[0].x0,
                      x1=columns[0].x0 + 90.0, y0=640.0, y1=652.0,
                      size=12.0, page=0, font="adobecaslonpro-italic")
    page.append(inside)
    assert _adrift_lines(page, columns) == set()
