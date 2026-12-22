"""A paper's footnotes: out of the prose, into the foot of their chapter (D-460).

The reported fault was that notes "appear everywhere" in the middle of the text.
Half of it was the page number (D-459); this is the other half.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lxml import etree, html as LH  # noqa: E402

from app.pdf_epub import (  # noqa: E402
    BookMetadata,
    blocks_to_xhtml,
    build_epub,
    note_anchors,
    note_groups,
)
from app.pdf_extract import (  # noqa: E402
    NOTE_MARK_CLOSE,
    NOTE_MARK_OPEN,
    Block,
    ExtractedBook,
    TextLine,
    Typography,
    note_label,
    note_references,
)

EMPTY_TYPOGRAPHY = Typography(0.0, 0.0, False, None, 0.0, None, 0.0, ())


def mark(number: str) -> str:
    return f"{NOTE_MARK_OPEN}{number}{NOTE_MARK_CLOSE}"


def extracted(blocks: list[Block]) -> ExtractedBook:
    return ExtractedBook(blocks=blocks, typography=EMPTY_TYPOGRAPHY,
                         furniture=[], pages=1)


def paper() -> list[Block]:
    """Two sections, three notes, one of them printed a section late."""
    return [
        Block("heading", "A Paper", 0, size=16.0),
        Block("crosshead", "1. BACKGROUND", 1, size=13.0),
        Block("paragraph", f"The climate is changing.{mark('1')} It is.", 1, size=12.0),
        Block("paragraph", "1 See the WHO summary.", 1, size=10.0, aside=True,
              aside_kind="note"),
        Block("crosshead", "2. THE ANSWER", 2, size=13.0),
        Block("paragraph", f"So we must act.{mark('2')} Quickly.", 2, size=12.0),
        Block("paragraph", "2 Broome, 2012, p.45", 2, size=10.0, aside=True,
              aside_kind="note"),
    ]


def sections_of(path: Path) -> dict[str, str]:
    with zipfile.ZipFile(path) as archive:
        return {n.rsplit("/", 1)[-1]: archive.read(n).decode("utf-8")
                for n in archive.namelist()
                if n.endswith(".xhtml") and "nav" not in n}


def write(tmp_path: Path, blocks: list[Block]) -> dict[str, str]:
    out = tmp_path / "p.epub"
    build_epub(tmp_path / "p.pdf", extracted(blocks), out, mode="article",
               metadata=BookMetadata("A Paper", "", "en", "test", "test"))
    return sections_of(out)


# ── Reading the marker off the page ─────────────────────────────────────────

def test_only_a_raised_digit_is_a_note_reference():
    """A plain digit in a sentence is a year, a page, a quantity. Only the fence
    `_text_with_note_marks` put there says a typesetter raised it."""
    assert note_references(f"confront.{mark('3')} In this paper") == ["3"]
    assert note_references("Broome, John, 2012, Climate Matters") == []


def test_a_note_label_is_read_raised_or_not():
    """One journal sets its note labels at the note's own size: requiring the
    raised form found 0 of 22 there while finding 63 of 70 in the paper beside
    it. The lookahead is what keeps a year from being read as a label."""
    assert note_label("3 These dimensions cross") == "3"
    assert note_label(f"{mark('1')} See, WHO summary") == "1"
    assert note_label("8See.https://www.carbonbrief.org/x") == "8"
    assert note_label("2013 Edition), Edward N. Zalta (ed.)") is None
    assert note_label("University Press, pp. 71-100.") is None


# ── One note, however many blocks the page broke it into ────────────────────

def test_a_note_that_runs_on_stays_one_note():
    """9 of one paper's 70 note blocks and 1 of another's 18 are continuations —
    a block quote inside a long note. A new note begins where a label does."""
    blocks = [
        Block("paragraph", "Prose.", 0, size=12.0),
        Block("paragraph", "40 Here is the example:", 0, size=10.0, aside=True,
              aside_kind="note"),
        Block("paragraph", "Suppose pc = 0.51, that is…", 0, size=10.0, aside=True,
              aside_kind="note"),
        Block("paragraph", "41 Ibid. p.57", 0, size=10.0, aside=True,
              aside_kind="note"),
    ]
    assert note_groups(blocks) == [("40", [1, 2]), ("41", [3])]


def test_only_a_note_leaves_the_flow():
    """Three rules defer a line and all three set `aside`. On the two-column
    journal article 30 of 36 aside blocks are table cells and figure captions;
    carrying those to the foot of the chapter would move the paper's tables."""
    blocks = [
        Block("paragraph", "Prose.", 0, size=12.0),
        Block("paragraph", "Table 1 Outcomes across clusters", 0, size=8.0,
              aside=True, aside_kind="insert"),
        Block("paragraph", "1 A real note.", 0, size=8.0, aside=True,
              aside_kind="note"),
    ]
    assert note_groups(blocks) == [("1", [2])]


def test_a_note_line_with_no_letters_in_it_is_still_the_note():
    """Reported from the outside: "229-243." standing alone between two halves of
    a sentence. It is the last line of a reference — a page range and nothing
    else — and D-452's rule stepped over any letterless line so a page number
    below the notes could not stop the walk. That rule could not tell the two
    apart, because walking up from the foot reaches both before it has seen a
    note to compare them with. The decision is held until one turns up: on the
    measured page the body is 12.0, the notes 9.96 and the folio 11.04.
    """
    from app.pdf_extract import Column, _defer_footnotes

    def line(text, y1, size):
        return TextLine(text=text, x0=70.0, x1=520.0, y0=y1 - 12, y1=y1,
                        size=size, page=10)

    # A real page's worth of body, so the page median is the BODY's size — the
    # number every test in this function is measured against.
    page = [line(f"Body line {n} of the page, set in the text face.",
                 600.0 - 25 * n, 12.0) for n in range(12)]
    page += [line("13 “Tremendous amount of hardship” as in…", 124.7, 9.96),
             line("14 Singer, Peter, 1972 “Famine, Affluence, and Morality”,", 96.1, 9.96),
             line("229-243.", 80.9, 9.96),
             line("11", 60.0, 11.04)]
    out = _defer_footnotes(page, [Column(x0=70.0, x1=520.0)])
    asides = {l.text for l in out if l.aside}
    assert "229-243." in asides, "a page range is the note it ends"
    assert "11" not in asides, "and the folio is still not a note"
    assert out[0].text.startswith("Body line 0"), "the body keeps its order"


# ── …and over the page turn (D-467) ─────────────────────────────────────────

def note(text: str, page: int, left: float = 70.8,
         ends_full: bool = False) -> Block:
    return Block("paragraph", text, page, size=10.0, aside=True,
                 aside_kind="note", left=left, ends_full=ends_full)


def _page_turn(second: str = "is large. Vestergren, T, Hollman, S, and Lindqvist, A.",
               left: float = 70.8, full: bool = False) -> list[Block]:
    """Page 16 ends inside note 26; page 17 opens with the rest of it.

    The deferral puts each page's notes at the end of THAT page, so a whole
    page of prose stands between the two halves.
    """
    return [
        Block("paragraph", f"Prose on page 16.{mark('26')}", 16, size=12.0),
        note("24 Estlund, David M, 2008.", 16),
        note("25 The reason for including these guidelines.", 16),
        note("26 The great number of lanterns is required by…the group", 16,
             ends_full=full),
        Block("paragraph", "A paragraph that runs from page 16 onto page 17.", 16,
              size=12.0),
        note(second, 17, left),
        note("27 Making sure that a large proportion…", 17),
    ]


def test_a_note_continued_on_the_next_page_is_still_that_note():
    """Reported after D-463 closed: a nameless fragment at the foot of the
    chapter, with no number and nothing linking to it. One in each of three
    papers. It is the rest of the note above, and only a page of prose — the
    page it runs onto — stands between them."""
    groups = note_groups(_page_turn())
    assert [label for label, _members in groups] == ["24", "25", "26", "27"]
    assert len(dict(zip([g[0] for g in groups], [g[1] for g in groups]))["26"]) == 2


def test_a_fragment_out_of_its_pages_note_column_continues_nothing():
    """The measurement that decides it. One paper's note area opens with a
    displayed quotation the deferral swallowed out of the body — same size,
    same page, nameless, continuing nothing — and it is set 17pt inside the
    column its page's real notes are set to."""
    groups = note_groups(_page_turn(
        second="What is completely new and unprecedented […] consists […] in",
        left=70.8 + 17.0))
    assert [label for label, _members in groups] == ["24", "25", "26", None, "27"]


def test_a_nameless_note_does_not_reach_back_past_one_page():
    """"Never something a page and a half earlier" is `_adjacent_note`'s rule,
    and this must not widen it."""
    blocks = _page_turn()
    far = [*blocks[:5], note("a fragment two pages later.", 18), blocks[6]]
    assert [label for label, _members in note_groups(far)] == \
        ["24", "25", "26", None, "27"]


# ── …when the run-on opens with a number (D-468) ────────────────────────────

def test_a_number_that_opens_a_run_on_is_not_that_notes_label():
    """The journal that raises none of its 33 note labels: note 18 runs off the
    foot of page 8 with "…see the letter to Husserl dated" and page 9's note
    area opens "24 December 1911, in which Lask states…". That has exactly the
    shape of note 24 and was read as it — so note 18 lost its second half and
    marker 24 popped up two different notes.

    What says otherwise is not the number: it is that the note above was still
    FULL when the page ran out."""
    groups = note_groups(_page_turn(
        second="24 December 1911, in which Lask states: “When I spoke…", full=True))
    assert [label for label, _members in groups] == ["24", "25", "26", "27"]
    assert len(groups[2][1]) == 2, "the fragment is the rest of note 26"


def test_a_note_that_stopped_short_does_not_swallow_the_next_page():
    """The same fragment with the note above ended — which is every other page
    turn in that paper, all fourteen of them. Then the number IS the label."""
    groups = note_groups(_page_turn(
        second="24 December 1911, in which Lask states: “When I spoke…"))
    assert [label for label, _members in groups] == ["24", "25", "26", "24", "27"]


def test_a_raised_number_at_the_same_seam_is_still_a_label():
    """The safety, and the reason the geometry cannot carry this alone: the
    OTHER paper ends a note 4.6pt short of its measure at one page turn and the
    next page really does open with note 17 — against the 4.0pt that opens the
    run-on above. There is no threshold between 4.0 and 4.6. The typesetter's
    own raised numeral is what settles it."""
    groups = note_groups(_page_turn(
        second=f"{mark('17')} Vandamme, Pierre-Étienne, 2020.", full=True))
    assert [label for label, _members in groups] == ["24", "25", "26", "17", "27"]


# ── Where a note lands ──────────────────────────────────────────────────────

def test_a_note_follows_its_marker_not_the_page_it_was_printed_on(tmp_path):
    """An EPUB pops a footnote up only when the note and the link that opens it
    are in the same document, so the reference decides the section."""
    blocks = paper()
    # note 1 printed AFTER the second section has already begun
    moved = [*blocks[:3], *blocks[4:6], blocks[3], blocks[6]]
    groups = note_groups(moved)
    anchors = note_anchors(moved, groups)
    assert [label for label, _m in groups] == ["1", "2"]
    # note 1 anchors on the block carrying its marker, which is index 2
    assert anchors[0] == 2

    docs = write(tmp_path, moved)
    background = next(v for v in docs.values() if "1. BACKGROUND" in v)
    assert 'id="fn1"' in background, "the note goes where its marker is"
    assert 'href="#fn1"' in background


def test_every_link_lands_in_its_own_document(tmp_path):
    docs = write(tmp_path, paper())
    for name, raw in docs.items():
        body = LH.fromstring(raw.encode("utf-8")).find(".//body")
        ids = {e.get("id") for e in body.iter() if e.get("id")}
        for element in body.iter("{http://www.w3.org/1999/xhtml}a"):
            target = (element.get("href") or "").lstrip("#")
            assert target in ids, f"{name}: {target} is not in this document"


def test_an_ambiguous_number_is_left_unlinked():
    """One paper reads the same label off two different notes. Writing both
    produced two `id="fn24"` in one document — an invalid id, and a link that
    would open whichever the reader reached first."""
    body = Block("paragraph", f"Text.{mark('24')} More.", 0, size=12.0)
    note = Block("paragraph", "24 One note.", 0, size=10.0, aside=True,
                 aside_kind="note")
    other = Block("paragraph", "24 A different one.", 0, size=10.0, aside=True,
                  aside_kind="note")
    xhtml = blocks_to_xhtml([body], "A Paper", crosshead_tag="h2",
                            notes=[("24", [note]), ("24", [other])])
    assert 'id="fn24"' not in xhtml
    assert "noteref" not in xhtml
    assert ">24<" not in xhtml or "href" not in xhtml


# ── Nothing leaks, nothing stops being translated ───────────────────────────

def test_no_private_use_character_ever_reaches_the_reader(tmp_path):
    """The fences are carried IN the text, so a pair broken by a column break
    would otherwise print a replacement glyph in somebody's book."""
    blocks = [*paper(),
              Block("paragraph", f"A half-fence {NOTE_MARK_OPEN}7 survives.",
                    2, size=12.0)]
    for raw in write(tmp_path, blocks).values():
        assert NOTE_MARK_OPEN not in raw and NOTE_MARK_CLOSE not in raw


def test_a_note_is_still_a_block_the_translator_pays_for(tmp_path):
    """`//x:aside[not(.//x:p)]` is in `_BLOCK_SELECTOR_NS`. Moving the notes must
    not quietly stop them being translated — a footnote is somebody's prose."""
    from app.translator import _find_paragraphs

    docs = write(tmp_path, paper())
    found = 0
    for raw in docs.values():
        for block in _find_paragraphs(etree.fromstring(raw.encode("utf-8"))):
            if etree.QName(block).localname == "aside":
                found += 1
    assert found == 2, "both notes must still be translatable blocks"


# ── The notes and the page's furniture are neighbours (D-463) ───────────────

def test_a_numbered_note_never_continues_the_note_above_it():
    """Reported from the outside: notes 28 and 56 had no number of their own.

    Both were printed, both reached the foot of the chapter, and neither had a
    link — because each had been swallowed by the note above it. Geometry cannot
    see the seam: note 27's last line reaches 521.2 of a 527.4 measure, which is
    a paragraph running on by every rule there is. The raised label at the start
    of the next line is what says otherwise.
    """
    from app.pdf_extract import _note_label_opens

    def note(text: str) -> TextLine:
        return TextLine(text=text, x0=70.8, x1=521.2, y0=88.0, y1=98.0,
                        size=9.96, page=17, aside=True, aside_kind="note")

    full = note("…to lend some weight to the chosen colour.")
    assert _note_label_opens(full, note(f"{mark('28')} See, Marlow 2008, ch.7."))
    assert not _note_label_opens(full, note("continues without a number."))
    # A label at the note's OWN size is a year or a page as often as a number,
    # so on its own it says nothing — see the test below for what has to hold
    # before it is read.
    assert not _note_label_opens(full, note("28 See, Marlow 2008, ch.7."))
    prose = TextLine(text=f"{mark('28')} in the running text", x0=70.8, x1=521.2,
                     y0=400.0, y1=412.0, size=12.0, page=17)
    assert not _note_label_opens(full, prose)
    assert not _note_label_opens(prose, prose)


def test_an_unraised_label_is_read_where_the_note_above_stopped_short():
    """The journal that raises NONE of its labels. The raised rule finds nothing
    there, and no other signal reaches inside a note area — the notes are flush
    left, set on one even leading, and five of them merged into one block at a
    time. The one thing that separates them is where the note above ended.
    """
    from app.pdf_extract import _note_label_opens

    def line(text: str, x1: float) -> TextLine:
        return TextLine(text=text, x0=51.02, x1=x1, y0=88.0, y1=98.0,
                        size=7.97, page=2, aside=True, aside_kind="note")

    measure = 383.9
    ended = line("2 See for example Kiesel 2005.", 152.90)
    running = line("…on Lask’s influence on Lukács is Kavoulakos 2018. See also", 383.86)
    opens = line("3 One of the most comprehensive works on Lask’s influence", 383.86)

    assert _note_label_opens(ended, opens, measure)
    # …and the same line, read after a note line that was still full, is that
    # note continuing: "24 December 1911" after "…see the letter to Husserl
    # dated". Which is the whole reason the measure is asked for.
    assert not _note_label_opens(running, opens, measure)
    # No measure for this margin — the notes agreed on nothing — is silence,
    # not permission.
    assert not _note_label_opens(ended, opens)


def test_a_note_margins_measure_is_read_off_the_whole_book():
    """Per margin and over the book, not per page.

    `measure_typography` returns ONE right edge for a book, and a journal that
    alternates its margins verso and recto has two — 383.9 on its even pages
    and 392.4 on its odd. The 95th percentile lands on the second, only 40% of
    the book's lines reach it, and the book is read as unjustified. Asking the
    question per PAGE does not work either: two of that paper's notes stand on
    pages holding a single full note line, and one line agrees with nothing.
    """
    from app.pdf_extract import note_measures

    def line(x0: float, x1: float, page: int, kind: str = "note") -> TextLine:
        return TextLine(text="a line", x0=x0, x1=x1, y0=88.0, y1=98.0,
                        size=7.97, page=page, aside=bool(kind), aside_kind=kind)

    pages = [
        [line(51.02, 383.86, 2), line(51.02, 383.84, 2), line(51.02, 152.90, 2)],
        [line(59.53, 392.34, 3), line(59.53, 392.39, 3), line(59.53, 137.97, 3)],
        # one full note line and one short one: no measure of its own
        [line(51.02, 383.85, 4), line(51.02, 201.58, 4)],
        # prose is not apparatus, however wide it is set
        [line(51.02, 500.00, 5, kind="")],
    ]
    assert note_measures(pages) == {51: 383.86, 60: 392.39}


def test_a_margin_whose_note_lines_agree_on_nothing_has_no_measure():
    """The same rule `indented_block_measures` applies, and for the same reason:
    a ragged block has no measure to be full to, and calling its longest line's
    edge one would tell every other line that it fell short of something."""
    from app.pdf_extract import note_measures

    ragged = [[TextLine(text="a line", x0=51.02, x1=x1, y0=88.0, y1=98.0,
                        size=7.97, page=2, aside=True, aside_kind="note")
               for x1 in (300.0, 340.0, 383.9)]]
    assert note_measures(ragged) == {}


def test_a_citations_own_page_number_is_not_the_pages():
    """"Res Publica, vol. 18/no. 3, p," — with the 243 deleted.

    A folio is a short line of nothing but digits, and so is the tail of a
    citation whose page number wrapped. The note deferral has already told these
    apart, so the rule reads its answer instead of guessing again. It costs
    twice over: the short line was also what told the paragraph builder the note
    had ended, so the note below it was swallowed by the one above.
    """
    from app.pdf_extract import _drop_folios

    typo = Typography(0.0, 0.0, False, None, 0.0, None, 12.0, ())
    page = [
        TextLine(text="…Res Publica, vol. 18/no. 3, p,", x0=70.8, x1=526.9,
                 y0=99.5, y1=109.5, size=9.96, page=34, aside=True,
                 aside_kind="note"),
        TextLine(text="243", x0=70.8, x1=89.9, y0=85.2, y1=95.2, size=9.96,
                 page=34, aside=True, aside_kind="note"),
        TextLine(text="35", x0=513.3, x1=527.0, y0=49.0, y1=60.0, size=11.04,
                 page=34),
    ]
    kept, dropped = _drop_folios([page], typo)
    assert dropped == 1
    assert [l.text for l in kept[0]] == ["…Res Publica, vol. 18/no. 3, p,", "243"], \
        "the citation keeps its page number, and the folio still goes"


def test_the_folios_band_does_not_take_the_note_standing_beside_it():
    """One paper lost notes 9, 14 and 16 whole this way.

    The margin band grows a baseline at a time until it stands clear of the text
    block, and on a page whose last note ends one leading above the page number
    it grows through the note. The row is then struck as one object because the
    folio in it recurs — taking text the reader can see printed on the page, and
    saying nothing.
    """
    from app.pdf_extract import _strip_furniture

    typo = Typography(body_left=70.9, right_edge=527.0, justified=True,
                      indent_x=None, leading=4.0, para_gap=8.0, body_size=12.0,
                      signals=("measure",))
    page = [TextLine(text=f"An ordinary line of the page, number {n}.",
                     x0=70.9, x1=527.0, y0=600.0 - 25 * n, y1=612.0 - 25 * n,
                     size=12.0, page=4) for n in range(8)]
    page += [
        TextLine(text="9 According to M. Gueroult, it was Hegel who…",
                 x0=70.9, x1=520.0, y0=83.4, y1=93.4, size=9.96, page=4,
                 aside=True, aside_kind="note"),
        TextLine(text="5", x0=300.0, x1=306.0, y0=70.0, y1=81.0, size=11.0,
                 page=4),
    ]
    kept = _strip_furniture([page], {"#"}, typo)[0]
    assert "5" not in {l.text for l in kept}, "the page number is still furniture"
    assert any(l.text.startswith("9 According") for l in kept), \
        "and the note beside it is not"


def _line(text: str, size: float, y: float) -> TextLine:
    """One printed line at ``y``, set to the page's full measure."""
    return TextLine(text=text, x0=58.5, x1=448.2, y0=y, y1=y + size,
                    size=size, page=0)


def test_a_note_that_is_itself_on_the_furniture_list_is_struck():
    """Dragged in by a ROW-MATE is the whole of the exemption above.

    Read as "a note is never furniture" it cost one paper 28 blocks. Its running
    FOOT — the journal, the volume and the year, one line under the text block —
    is claimed by the note deferral on every page, because it is set small and it
    is the last thing in its column, which is what a note is. Exempted whole, it
    recurred 27 times on the furniture list and was struck 0 times, arriving in
    the book as 28 footnotes saying "Ergo • vol. 9, no. 19 • 2022". An author's
    note does not print the same sentence on 27 pages.
    """
    from app.pdf_extract import _strip_furniture

    typo = Typography(body_left=70.9, right_edge=527.0, justified=True,
                      indent_x=None, leading=4.0, para_gap=8.0, body_size=12.0,
                      signals=("measure",))
    page = [TextLine(text=f"An ordinary line of the page, number {n}.",
                     x0=70.9, x1=527.0, y0=600.0 - 25 * n, y1=612.0 - 25 * n,
                     size=12.0, page=4) for n in range(8)]
    page.append(TextLine(text="Ergo • vol. 9, no. 19 • 2022",
                         x0=198.2, x1=305.8, y0=49.1, y1=59.1, size=10.0,
                         page=4, aside=True, aside_kind="note"))
    kept = _strip_furniture([page], {"ergo • vol. #, no. # • #"}, typo)[0]
    assert "Ergo • vol. 9, no. 19 • 2022" not in {l.text for l in kept}


def test_the_journals_apparatus_is_apparatus_whatever_it_is_set_in():
    """The size test alone stopped the walk one line short of the notes.

    A paper prints its contact block at the foot of page one and its DOI on the
    line UNDER it, in the body's own 11pt. The walk met the DOI, could not call
    an 11pt line a note, and never reached two 9pt lines that plainly were. All
    three then stood in the flow between the last sentence of page one and its
    own second half on page two.
    """
    from app.pdf_extract import _defer_footnotes

    body = [_line(f"body line {i} of the article", 11.0, 700.0 - 14 * i)
            for i in range(9)]
    foot = [
        _line("Contact: Erik Exempel <erik.exempel@example.org>", 9.0, 86.4),
        _line("Anna Exempel <anna.exempel@example.org>", 9.0, 75.5),
        _line("https://doi.org/10.1234/example.2275", 11.0, 43.7),
    ]
    read = _defer_footnotes(body + foot, [])
    assert [l.text for l in read if l.aside] == [l.text for l in foot], \
        "the foot apparatus stayed in the flow"
    assert [l.text for l in read if not l.aside] == [l.text for l in body]


def test_a_url_in_the_prose_is_not_a_page_foot():
    """The apparatus rule reads a line at the FOOT of a column, walking up from
    the bottom — it cannot reach a link the author wrote into a sentence, because
    the body line under it ends the walk before the link is met."""
    from app.pdf_extract import _defer_footnotes

    body = [_line(f"body line {i} of the article", 11.0, 700.0 - 14 * i)
            for i in range(4)]
    body.insert(1, _line("https://doi.org/10.1234/example is the paper we mean",
                         11.0, 690.0))
    assert not any(l.aside for l in _defer_footnotes(body, []))


# ── Two markers set touching (D-463) ────────────────────────────────────────

def test_two_markers_set_side_by_side_are_two_notes():
    """"3334" in the prose, notes 33 and 34 with no link.

    Measured on the glyphs, the gaps between the four digits are −0.03pt each:
    there is no geometry here at all. The only evidence that this is two numbers
    is that the paper has a note 33 and a note 34 and nothing else pointing at
    either — so that is what is read, and only when it reads exactly one way.
    """
    from app.pdf_epub import split_adjacent_refs

    blocks = [
        Block("paragraph", f"…do not come easily for us. {mark('3334')} Here are", 20),
        Block("paragraph", f"Earlier, note three.{mark('3')} And four.{mark('4')}", 2),
        Block("paragraph", "33 Gifford, Robert, 2011, …", 20, aside=True,
              aside_kind="note"),
        Block("paragraph", "34 Another source that speaks to this…", 20,
              aside=True, aside_kind="note"),
        Block("paragraph", "3 A note nobody disputes.", 2, aside=True,
              aside_kind="note"),
        Block("paragraph", "4 Nor this one.", 2, aside=True, aside_kind="note"),
    ]
    out = split_adjacent_refs(blocks, note_groups(blocks))
    assert out[0].text.endswith(f"us. {mark('33')}{mark('34')} Here are")
    assert note_references(out[0].text) == ["33", "34"]
    assert out[1].text == blocks[1].text, "a marker that is one marker is untouched"


def test_a_run_that_reads_more_than_one_way_is_left_alone():
    """Restricting the parts to notes NOTHING else points at is what makes the
    answer unique. Take that away and "3334" also reads as 3-3-3-4."""
    from app.pdf_epub import split_adjacent_refs

    blocks = [
        Block("paragraph", f"A citation.{mark('3334')}", 1),
        *[Block("paragraph", f"{n} A note.", 1, aside=True, aside_kind="note")
          for n in ("3", "4", "33", "34")],
    ]
    out = split_adjacent_refs(blocks, note_groups(blocks))
    assert out[0].text == blocks[0].text
