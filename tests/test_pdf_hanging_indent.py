"""Things on a book page that are not prose, and were read as prose.

Measured on Iwao Hirose's *Egalitarianism* (Routledge 2015) —
docs/PDF_GLOSSARY_AND_GLYPHS_INVESTIGATION.md — and, for the last group,
docs/PDF_PHANTOM_SPACE_INVESTIGATION.md.

  * a glossary, a bibliography and a note list set their entries flush left and
    continue them stepped in, which is a first-line indent read backwards;
  * ``(cid:N)`` is pdfminer's admission that a glyph could not be read at all,
    and it reached the reader's book verbatim;
  * a square root drawn in two pieces — a hook and a bar built by repeating the
    ffi ligature — spelled itself out as ``p ffiffiffi``;
  * a bold cut whose name spells its weight ``.B``, which no weight table reads;
  * a space drawn back inside a ligature, which broke the word at it.

The load-bearing test in the first group is the pair: the same page shape must
be read one way when the units open stepped in and the other way when they open
at the margin. A rule that only ever answers "hanging" would merge prose, which
is exactly how the previous attempt at this failed on the 26-pair corpus.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_extract import (  # noqa: E402
    HANGING_MIN_OPENINGS,
    _drop_phantom_spaces,
    build_vocabulary,
    RADICAL_JOIN_TOLERANCE,
    TextLine,
    Typography,
    _drop_radicals,
    _drop_unmappable,
    hanging_indent_pages,
)

pytest.importorskip("pdfminer", reason="pdfminer.six drives the extractor")

BODY_LEFT = 72.0
MEASURE = 540.0
# Hirose sets its paragraph indent 10pt in and its glossary continuations 24pt
# in. Both are inside INDENT_MAX_DELTA, which is the whole difficulty.
PARAGRAPH_INDENT = 10.0
HANGING_STEP = 24.0


def typography(**overrides) -> Typography:
    values = dict(body_left=BODY_LEFT, right_edge=MEASURE, justified=True,
                  indent_x=BODY_LEFT + PARAGRAPH_INDENT, leading=2.0,
                  para_gap=5.0, body_size=10.0,
                  signals=("indent", "gap", "measure"))
    values.update(overrides)
    return Typography(**values)


def page(rows, *, number: int = 0) -> list[TextLine]:
    """``rows`` is ``(step in points, full?)`` per line, top-down."""
    out = []
    for index, (step, full) in enumerate(rows):
        y = 700.0 - index * 12.0
        out.append(TextLine(text=f"line {index}", x0=BODY_LEFT + step,
                            x1=MEASURE if full else MEASURE - 120.0,
                            y0=y, y1=y + 10.0, size=10.0, page=number))
    return out


def entries(count: int, *, lines_each: int = 3) -> list[tuple[float, bool]]:
    """A glossary: the term flush left, its continuation stepped in, and a last
    line that stops short because the entry has ended."""
    rows = []
    for _ in range(count):
        rows.append((0.0, True))
        rows += [(HANGING_STEP, True)] * (lines_each - 2)
        rows.append((HANGING_STEP, False))
    return rows


def paragraphs(count: int, *, lines_each: int = 4) -> list[tuple[float, bool]]:
    """Prose: the first line stepped in, the rest at the margin, the last short."""
    rows = []
    for _ in range(count):
        rows.append((PARAGRAPH_INDENT, True))
        rows += [(0.0, True)] * (lines_each - 2)
        rows.append((0.0, False))
    return rows


# ── which edge a unit opens on ──────────────────────────────────────────────

def test_a_page_of_entries_is_a_hanging_indent():
    """Hirose's glossary: nine entries, every one of them opening at the margin.

    Left to the indent rule each entry arrives as two blocks, the second opening
    mid-sentence — "allotment objection An objection to shared greenhouses,
    according to which" | "it is remarkably draughty that…".
    """
    assert hanging_indent_pages([page(entries(9))], typography(), {}) == {0}


def test_the_same_page_shape_the_right_way_up_is_prose():
    """Same two edges, same number of units — but the unit opens on the step in.

    This is the pair the whole rule rests on. Geometry alone cannot separate a
    glossary from prose; the ORDER of the two edges can.
    """
    assert hanging_indent_pages([page(paragraphs(9))], typography(), {}) == frozenset()


def test_one_paragraph_opening_refuses_the_whole_page():
    """A prose paragraph that happens to end flush to the measure is protected
    by its neighbours, which is what the rejected line-wise rule could not do.

    Marlow's *Rule by Many* is why: refusing the indent wherever the line above
    filled its measure merged 13 notes and 59 reference entries and 46 paragraphs
    of the body with them.
    """
    rows = entries(9) + paragraphs(1)
    assert hanging_indent_pages([page(rows)], typography(), {}) == frozenset()


def test_a_page_too_thin_to_have_said_anything():
    assert hanging_indent_pages([page(entries(HANGING_MIN_OPENINGS - 1))],
                                typography(), {}) == frozenset()


def test_a_handful_of_events_is_not_a_convention():
    """Six openings in 135 lines flagged a three-column magazine page read in
    book mode, where the columns interleave — and welded two paragraphs of a
    profile together. A list opens a unit every two to four lines."""
    from app.pdf_extract import HANGING_MIN_OPENING_SHARE

    rows = entries(6) + [(0.0, True)] * 120
    assert len(rows) * HANGING_MIN_OPENING_SHARE > 6
    assert hanging_indent_pages([page(rows)], typography(), {}) == frozenset()


def test_a_ragged_book_is_never_asked():
    """Where a unit ends is read off which lines stop short, and an unjustified
    book has no such evidence — `measure_typography` already switches the
    short-line rule off there. Ungated, this welded 54 prose paragraphs in
    `Crimson Queen`.
    """
    ragged = typography(justified=False, signals=("indent", "gap"))
    assert hanging_indent_pages([page(entries(9))], ragged, {}) == frozenset()


def test_a_book_with_no_indent_convention_is_never_asked():
    plain = typography(indent_x=None, signals=("gap", "measure"))
    assert hanging_indent_pages([page(entries(9))], plain, {}) == frozenset()


def test_each_page_answers_against_its_own_frame():
    """The same margin question `_starts_paragraph` asks, so a book printed on
    two frames is read on the frame the page is actually on. See `page_frames`."""
    shifted = [TextLine(text=line.text, x0=line.x0 + 40.0, x1=line.x1,
                        y0=line.y0, y1=line.y1, size=line.size, page=1)
               for line in page(entries(9), number=1)]
    assert hanging_indent_pages([shifted], typography(), {}) == frozenset()
    assert hanging_indent_pages([shifted], typography(),
                                {1: BODY_LEFT + 40.0}) == {1}


def test_a_flush_left_page_may_be_flagged_freely():
    """A copyright page steps in nowhere, so the verdict has nothing to suppress
    and being wrong about it costs nothing."""
    flush = [(0.0, index % 3 != 2) for index in range(24)]
    assert hanging_indent_pages([page(flush)], typography(), {}) == {0}


# ── the glyph the PDF would not name ────────────────────────────────────────

def test_the_bullet_that_reached_the_reader():
    """Hirose's first page lists the book's own contents with "(cid:2)" where the
    bullets are."""
    assert _drop_unmappable("(cid:2) shared greenhouses") == "shared greenhouses"


def test_the_marker_that_is_a_word_gap():
    """The SAME marker in the same book is a no-break space the font named
    honestly and pdfminer's glyph list happens to lack. Deleted rather than
    spaced, it welds three words into one."""
    assert _drop_unmappable("This(cid:2)page(cid:2)intentionally(cid:2)left") \
        == "This page intentionally left"


def test_text_without_the_marker_is_returned_untouched():
    assert _drop_unmappable("ordinary prose (2011) with parentheses") \
        == "ordinary prose (2011) with parentheses"


# ── the sign that is drawn, not set ─────────────────────────────────────────

def radical(x0: float, *, bar: str = "ffiffiffi", y: float = 500.0,
            page_number: int = 0) -> list[TextLine]:
    """A square root as this typesetter draws it: a hook, then a bar of repeated
    ffi ligatures whose left edge touches the hook's right edge."""
    hook = TextLine(text="p", x0=x0, x1=x0 + 9.0, y0=y, y1=y + 11.0,
                    size=11.0, page=page_number)
    return [hook,
            TextLine(text=bar, x0=x0 + 9.0, x1=x0 + 14.0, y0=y + 2.7,
                     y1=y + 13.7, size=11.0, page=page_number)]


def test_the_root_sign_goes_and_the_sentence_stays():
    prose = TextLine(text="the sum of the square-root curve", x0=BODY_LEFT,
                     x1=MEASURE, y0=497.0, y1=508.0, size=11.0, page=0)
    kept = _drop_radicals([prose, *radical(200.0)])
    assert [line.text for line in kept] == [prose.text]


def test_a_lone_letter_that_touches_nothing_is_kept():
    """pdfminer hands back one-glyph fragments of real lines, so a "p" is only a
    radical's hook when a bar of nothing begins where it ends."""
    stray = TextLine(text="p", x0=200.0, x1=209.0, y0=500.0, y1=511.0,
                     size=11.0, page=0)
    assert _drop_radicals([stray]) == [stray]


def test_a_letter_standing_clear_of_the_bar_is_kept():
    hook, bar = radical(200.0)
    far = TextLine(text="p", x0=hook.x0 - 40.0,
                   x1=bar.x0 - RADICAL_JOIN_TOLERANCE - 1.0,
                   y0=hook.y0, y1=hook.y1, size=11.0, page=0)
    assert [line.text for line in _drop_radicals([far, bar])] == ["p"]


@pytest.mark.parametrize("text", ["first", "office", "ffi", "fluffy", "affirm"])
def test_a_word_carrying_a_ligature_is_not_a_bar(text):
    """`_fold_ligatures` has already spelled every ligature out by here, so the
    test has to be that the WHOLE line is one of them repeated."""
    line = TextLine(text=text, x0=200.0, x1=240.0, y0=500.0, y1=511.0,
                    size=11.0, page=0)
    assert _drop_radicals([line]) == [line]


# ── the weight a font name spells in shorthand ──────────────────────────────

def test_a_bold_cut_named_with_a_suffix_is_bold():
    """`AdvOT9d51072e.B` is the bold of a family whose roman is `AdvTT92d39c78`.

    Without this the two compare equal, no crosshead in the book can pass
    `_heavier_than_body`, and 20 of its 36 numbered section headings were
    delivered as ordinary paragraphs — while the other 16, identical in face and
    size, came out as headings on nothing but how long the words were.
    """
    from app.pdf_extract import _font_weight, _heavier_than_body

    assert _font_weight("advot9d51072e.b") == 700
    assert _heavier_than_body("advot9d51072e.b",
                              typography(body_font="advtt92d39c78"))


def test_a_slope_is_not_a_weight():
    """The same system writes its italic `.I`. An italic must keep comparing
    equal to its own roman — a standfirst, an epigraph and a figure caption are
    all set apart in italic and none of them is a subheading."""
    from app.pdf_extract import _font_weight, _heavier_than_body

    assert _font_weight("advtt2f30966c.i") == 400
    assert not _heavier_than_body("advtt2f30966c.i",
                                  typography(body_font="advtt92d39c78"))


# ── the receipt ─────────────────────────────────────────────────────────────

def test_the_drawn_sign_is_counted_by_what_it_removed():
    """A rule that quietly takes text out is the one fault a reader cannot see,
    which is why `_strip_furniture` already counts its three deletions.
    `read_pages` counts this one the same way — by the difference the filter
    made — so the number can never drift from what was actually struck. See
    `extract_book`'s stats for why it stops at the log rather than reaching the
    import receipt."""
    prose = TextLine(text="the sum of the square-root curve", x0=BODY_LEFT,
                     x1=MEASURE, y0=497.0, y1=508.0, size=11.0, page=0)
    read = [prose, *radical(200.0)]
    assert len(read) - len(_drop_radicals(read)) == 2


# ── end to end, on a PDF built for it ──────────────────────────────────────

def written(pages, **kwargs) -> "list":
    """`extract_book` over a PDF assembled line by line."""
    import tempfile

    from app.pdf_extract import extract_book
    from fixtures.build_pdf import build_pdf

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
        handle.write(build_pdf(pages, **kwargs))
        path = handle.name
    try:
        return extract_book(path, with_images=False)
    finally:
        Path(path).unlink(missing_ok=True)


def test_the_seam_where_a_region_begins_keeps_its_break():
    """The rule compares TWO LINES and they need not be on the same page.

    A handbook whose list items open with a bullet sets them at five different
    left edges, so one page of items answered "hanging" and the page before it
    did not — and the item that opened the second page was welded onto the one
    that ended the first: "…a warmer bass note than a borrowed tuba, and that's
    what the hall wants." | "The drums. There's a bucket…".

    Three things the fixture has to get right for the seam to be reached at all:
    the prose page ENDS ON A FULL LINE (a short one closes the block by the
    measure rule and the indent is never asked), the entries page OPENS stepped
    in, and there is enough prose that the entries page's own left edge does not
    become a second frame — see `page_frames`.
    """
    from fixtures.build_pdf import FULL_LINE_CHARS, book_pages

    step, indented = 28.8, 61            # 72 + 28.8 + 61 x 7.2pt = the measure
    # Padded to the exact character count, not merely written long: a line one
    # word short of the measure is a SHORT line, and a short line followed by a
    # stepped-in one is a unit opening — which refuses the verdict and leaves
    # the fixture proving nothing.
    def full(text: str, chars: int = FULL_LINE_CHARS) -> str:
        return text.ljust(chars, "x")[:chars]

    prose = book_pages(12)
    prose[-1][-1] = full("prose runs on to the very foot of this page")
    entries_page: list = [
        (step, full("Item zero opens the page already stepped in", indented))]
    for index in range(7):
        entries_page.append(
            (step, full(f"the continuation of entry {index}", indented)))
        entries_page.append((step, f"and it stops short {index}."))
        entries_page.append(full(f"Term{index} opens flush left and runs on"))

    book = written([*prose, entries_page])
    texts = [b.text for b in book.blocks]
    welded = [t for t in texts if "prose runs on to the very foot" in t
              and "Item zero" in t]
    assert not welded, welded
    assert any(t.startswith("Item zero") for t in texts), texts[-4:]


def test_an_unreadable_glyph_never_reaches_a_block():
    """`broken_font` draws through a Type0 font with no ToUnicode CMap — the
    shape one corpus book's bullets have, and there every glyph on the page.

    Nothing is left, which is the honest answer: a file whose every glyph is
    unreadable has no text in it, and `app/pdf_classify.py` refuses it on the
    same evidence before it is ever registered. What this pins is that the
    marker does not reach a block and that the count says how much went.
    """
    from fixtures.build_pdf import book_pages

    book = written(book_pages(3), broken_font=True)
    assert not any("(cid:" in b.text for b in book.blocks)
    assert book.blocks == []
    assert book.stats["unmappable_glyphs_dropped"] > 900


# ── a compound has a word on both sides of its hyphen ──────────────────────

def test_a_dash_prefixed_fragment_still_teaches_its_tail():
    """Refusing it was built and measured WORSE. It fixes one word — a
    philosophy book's "φ-ing" leaves "-ing", which made "report-" | "ing" keep
    its hyphen — and costs two: a poem that sets its dashes as hyphens is where
    the evidence that "and" follows a dash in that book comes from, and without
    it "season-and" welded into "seasonand"."""
    from app.pdf_extract import second_elements

    assert second_elements({"-and"}) == {"and"}
    assert second_elements({"control--versus"}) == {"versus"}
    assert second_elements({"seventh-highest"}) == {"highest"}


def test_a_real_compound_is_still_learned():
    page = [TextLine(text="a well-being of seventh-highest rank", x0=BODY_LEFT,
                     x1=MEASURE, y0=700.0, y1=710.0, size=10.0, page=0)]
    _words, hyphenated = build_vocabulary([page])
    assert hyphenated == {"well-being", "seventh-highest"}


# ── the space the page leaves no room for ──────────────────────────────────

def glyph(text: str, x0: float, x1: float, size: float = 10.0):
    """One LTChar with nothing on it but the three things the rule reads.

    Built by hand rather than through a fixture PDF: pdfminer puts a glyph drawn
    out of sequence into a text line of its OWN, so a PDF written to carry a
    phantom space does not reproduce the shape a real one has — where the space
    sits inside the line, between its two neighbours. What the corpus books
    actually hand `_drop_phantom_spaces` is this.
    """
    from pdfminer.layout import LTChar

    char = LTChar.__new__(LTChar)
    char._text = text
    char.size = size
    char.set_bbox((x0, 0.0, x1, size))
    return char


def test_a_space_inside_a_ligature_is_not_a_space():
    """"key ﬁ gures": the ligature spans 114.62-118.70, the space is drawn at
    116.66-118.36, and the "g" begins at 118.70 — exactly where the ligature
    ended. 7,511 broken words repaired across the corpus."""
    items = [glyph("k", 100.0, 104.0), glyph("\ufb01", 104.0, 108.0),
             glyph(" ", 106.0, 108.0), glyph("g", 108.0, 112.0)]
    kept = _drop_phantom_spaces(items)
    assert "".join(item.get_text() for item in kept) == "k\ufb01g"


def test_the_ligature_pdfminer_spells_out_counts_too():
    """One book's font names its ligature honestly in a ToUnicode CMap, so what
    arrives is the STRING "fi" rather than the character — 1,534 broken words in
    that book alone."""
    items = [glyph("l", 100.0, 104.0), glyph("fi", 104.0, 108.0),
             glyph(" ", 106.0, 108.0), glyph("e", 108.0, 112.0)]
    kept = _drop_phantom_spaces(items)
    assert "".join(item.get_text() for item in kept) == "lfie"


def test_two_ordinary_letters_that_touch_are_left_alone():
    """The wider rule — any two letters whose boxes touch — was measured and
    reads 1,016 welded words into the corpus: an OCR'd book whose glyph boxes
    overlap by a third of a character gives "claimthat" and "believethat"."""
    items = [glyph("m", 100.0, 104.0), glyph("t", 104.0, 108.0),
             glyph(" ", 106.0, 108.0), glyph("w", 108.0, 112.0)]
    assert _drop_phantom_spaces(items) is None


def test_an_ordinary_word_space_after_a_ligature_is_left_alone():
    items = [glyph("l", 100.0, 104.0), glyph("fi", 104.0, 108.0),
             glyph(" ", 108.0, 110.0), glyph("A", 110.5, 114.5)]
    assert _drop_phantom_spaces(items) is None


def test_a_hyphen_is_left_alone_on_purpose():
    """The same shape appears in "COVID- 19" and "10.1093/ oso/", and joining
    those is not worth taking the same question to the neighbours where a real
    word space also reads as touching."""
    items = [glyph("D", 100.0, 104.0), glyph("-", 104.0, 108.0),
             glyph(" ", 106.0, 108.0), glyph("1", 108.0, 112.0)]
    assert _drop_phantom_spaces(items) is None
