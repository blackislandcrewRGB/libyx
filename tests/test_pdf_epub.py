"""Packing reconstructed prose into a book the rest of Libyx already opens.

Step 3 of docs/PDF_TRANSLATION_INVESTIGATION.md §13.3 — the point where new code
stops. What matters here is not that a valid EPUB comes out, but that it is the
PARTICULAR shape the existing chain consumes, and two of those properties look
like formatting details a later tidy-up would happily change:

  1. Blocks are direct children of <body>. `chapter_detect.iter_content_children`
     partitions on exactly those, so a per-paragraph wrapper collapses the whole
     book into one partition unit and Detect chapters has nothing to cut at.
  2. Headings are <h1>. Step 2 already knows which blocks are headings;
     `extract_candidates` looks for heading-shaped blocks, and writing them as
     styled paragraphs would throw that knowledge away and make the detector
     rediscover it from text alone.

The metadata tests pin a measured fact rather than a hypothetical: PDF title
fields are unreliable in three specific ways, and the mojibake one is a real bug
with a real cause (UTF-16BE decoded as little-endian).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_epub import (  # noqa: E402
    BookMetadata,
    build_magazine_epub,
    _clean_metadata_value,
    _decode_pdf_text,
    _title_from_filename,
    assign_images_to_articles,
    blocks_to_xhtml,
    section_starts,
    build_epub,
    convert,
    detect_language,
    image_hrefs,
    interleave,
)
from app.pdf_extract import (  # noqa: E402
    Block,
    ExtractedBook,
    TextLine,
    Typography,
    extract_book,
)
from fixtures.build_pdf import book_pages, build_pdf  # noqa: E402
from app.epub_backend import Book, Document, documents, images

pytest.importorskip("pdfminer", reason="pdfminer.six drives the PDF chain")

EMPTY_TYPOGRAPHY = Typography(0.0, 0.0, False, None, 0.0, None, 0.0, ())


def extracted(blocks: list[Block]) -> ExtractedBook:
    return ExtractedBook(blocks=blocks, typography=EMPTY_TYPOGRAPHY,
                         furniture=[], pages=len(blocks), stats={})


def novel_pdf(tmp_path: Path, name: str = "book.pdf") -> Path:
    """A justified, indented book with chapter headings — the healthy case."""
    path = tmp_path / name
    path.write_bytes(build_pdf(book_pages(12, heading_every=4)))
    return path


def opf_of(epub_path: Path) -> str:
    """The package document, read out of the zip.

    Reading the .epub's raw bytes does not work: the OPF is deflate-compressed
    inside it, so a metadata string that IS present is invisible to a substring
    check on the file.
    """
    import zipfile

    with zipfile.ZipFile(epub_path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".opf"))
        return archive.read(name).decode("utf-8")


# ── The shape the existing chain consumes ───────────────────────────────────

def test_blocks_are_direct_children_of_body(tmp_path):
    """chapter_detect partitions on <body>'s direct children — nothing else."""
    from lxml import html as LH

    from app.chapter_detect import _content_root

    xhtml = blocks_to_xhtml(
        [Block("heading", "Chapter 1", 0), Block("paragraph", "It began.", 0),
         Block("paragraph", "It continued.", 1)],
        "A Book",
    )
    container = _content_root(LH.fromstring(xhtml.encode('utf-8')))
    tags = [child.tag.lower() for child in container if isinstance(child.tag, str)]
    assert tags == ["h1", "p", "p"], (
        f"blocks must be body's own children, got {tags}")


def test_headings_are_h1_so_the_chapter_detector_can_see_them():
    xhtml = blocks_to_xhtml([Block("heading", "Chapter 4", 0)], "A Book")
    assert "<h1>Chapter 4</h1>" in xhtml


def test_a_crosshead_is_a_paragraph_in_a_book_and_a_subheading_in_a_magazine():
    """The same block, two containers, and the difference is deliberate.

    A magazine arrives already divided into articles, so a subheading inside one
    can be marked up as what it is. A book is a monolith `chapter_detect` still
    has to cut, and `epub._chapter_title_from_content` names a document after its
    FIRST h1/h2/h3 — so a book keeps the <p> it has always had until that is
    measured. See `blocks_to_xhtml`.
    """
    blocks = [Block("paragraph", "The piece opened.", 0),
              Block("crosshead", "Turning into a great gig", 0),
              Block("paragraph", "And carried on.", 0)]
    assert "<p>Turning into a great gig</p>" in blocks_to_xhtml(blocks, "A Book")
    assert "<h2>Turning into a great gig</h2>" in blocks_to_xhtml(
        blocks, "An Issue", crosshead_tag="h2")


def _bodies(path):
    """Every document of an EPUB except the nav, in spine order."""

    from app.epub import safe_read_epub

    opened = safe_read_epub(path)
    order = {item_id: pos for pos, (item_id, _) in enumerate(opened.spine)}
    return [i for i in sorted(documents(opened),
                              key=lambda it: order.get(it.get_id(), 999))
            if i.get_name() != "nav.xhtml"]


def test_a_book_stays_one_document_and_a_paper_is_cut_at_its_sections(tmp_path):
    """The two modes now differ in SHAPE, and that is the decision.

    A book stays the monolith `chapter_detect` was built to cut, because telling
    a chapter opener from a running head needs the detector D-196 already has. A
    paper prints its sections in a type of their own, so `section_starts` reads
    them here and the app gets real chapters — the unit the grid, the
    per-chapter cost, Compare and resume all count in.

    Magazine mode is not an option for a paper: measured on three real journal
    articles it discards two of them entirely (docs/SCIENTIFIC_ARTICLE_INVESTIGATION.md
    §1), which is why article mode is a third answer and not a re-use of the second.
    """
    source = novel_pdf(tmp_path)
    book_out, article_out = tmp_path / "b.epub", tmp_path / "a.epub"
    convert(source, book_out, mode="book")
    convert(source, article_out, mode="article")

    assert len(_bodies(book_out)) == 1, "a book is one document for the detector"
    assert len(_bodies(article_out)) > 1, "a paper is cut at its own headings"
    assert 'name="libyx:source-mode" content="book"' in opf_of(book_out)
    assert 'name="libyx:source-mode" content="article"' in opf_of(article_out)


def test_a_paper_with_no_readable_section_structure_stays_one_document(tmp_path):
    """The empty answer is the safe one, and it is the answer that keeps a paper
    importable at all. `section_starts` needs a heading size more than one
    heading shares; a paper that states no such rank is written exactly as it
    was written before any of this existed.
    """
    blocks = [Block("heading", "A Paper With One Heading", 0, size=16.0),
              Block("paragraph", "It began, and then it carried on.", 0, size=12.0),
              Block("paragraph", "And then it stopped.", 1, size=12.0)]
    out = tmp_path / "flat.epub"
    build_epub(tmp_path / "flat.pdf", extracted(blocks), out, mode="article",
               metadata=BookMetadata("A Paper", "", "en", "test", "test"))
    assert len(_bodies(out)) == 1


# ── The page number that severed a paragraph ────────────────────────────────

def test_a_page_number_no_longer_cuts_the_paragraph_the_notes_interrupt():
    """The fault the reader actually saw, and it was not the notes.

    A folio is the LAST thing on its page, below the notes, so once the notes
    have been carried to the foot it stands between them and the paragraph they
    interrupted. `extract_book` holds that paragraph open across an aside
    (D-452) and hands it back when the body resumes — but the first body line it
    met was the page number, which ends a block on its own, so the halves were
    already apart before the next page was reached. Then `_is_folio` deleted the
    number downstream, leaving a sentence cut in half with nothing between the
    pieces to explain it.
    """
    from app.pdf_extract import _drop_folios

    typo = Typography(0.0, 0.0, False, None, 0.0, None, 12.0, ())
    page = [
        TextLine(text="we can explain how harbours, by their very",
                 x0=70.0, x1=520.0, y0=120.0, y1=132.0, size=12.0, page=3),
        TextLine(text="4", x0=300.0, x1=306.0, y0=60.0, y1=71.0, size=11.0, page=3),
    ]
    kept, dropped = _drop_folios([page], typo)
    assert dropped == 1
    assert [l.text for l in kept[0]] == ["we can explain how harbours, by their very"]


def test_the_running_heads_reach_the_receipt_from_a_book(tmp_path):
    """A book's count is not a paper's, and both have to survive the container.

    `folios_dropped` is article-only by design — a stray digit is a paper's
    problem — but a running head struck by its folio happens in `extract_book`,
    before either mode is chosen, and a BOOK is where it happens 163 times. The
    number is a deletion, so the rule is `_is_folio`'s: never silent.
    """
    blocks = [Block("paragraph", "The people had little power.", 0, size=12.0)]
    book = ExtractedBook(blocks=blocks, typography=EMPTY_TYPOGRAPHY, furniture=[],
                         pages=1, stats={"running_heads_dropped": 163})
    meta = build_epub(tmp_path / "src.pdf", book, tmp_path / "out.epub")
    assert (meta.running_heads_dropped, meta.folios_dropped) == (163, 0)


def test_the_publishers_marks_reach_the_receipt_too(tmp_path):
    """A third deletion needs a third number, not a share of somebody else's.

    A running head is identified by the page number it carries; a publisher's
    mark by recurring while saying what prose does not say. Reported together
    they would say "furniture" and mean nothing a reader could check.
    """
    blocks = [Block("paragraph", "The people had little power.", 0, size=12.0)]
    book = ExtractedBook(blocks=blocks, typography=EMPTY_TYPOGRAPHY, furniture=[],
                         pages=1, stats={"running_heads_dropped": 164,
                                         "publisher_marks_dropped": 11})
    meta = build_epub(tmp_path / "src.pdf", book, tmp_path / "out.epub")
    assert (meta.running_heads_dropped, meta.publisher_marks_dropped) == (164, 11)


def test_a_numbered_heading_set_large_is_not_a_page_number():
    """Shape alone would eat a section numbered "4" over its own chapter. Size is
    read as well, so the rule stays aimed at the 11pt digit at the page foot."""
    from app.pdf_extract import _drop_folios

    page = [TextLine(text="4", x0=70.0, x1=90.0, y0=700.0, y1=720.0,
                     size=18.0, page=3)]
    kept, dropped = _drop_folios(
        [page], Typography(0.0, 0.0, False, None, 0.0, None, 12.0, ()))
    assert dropped == 0 and len(kept[0]) == 1


# ── Which headings open a section (`section_starts`) ────────────────────────

def _paper() -> list[Block]:
    """A numbered paper: 12pt body, 13pt sections, subsections at the body size.

    The shape of `thesis.pdf` — and of the case that prompted all of this,
    where the sections came out as one chapter and the reader had no way in.
    """
    return [
        Block("paragraph", "Uppsala universitet", 0, size=12.0),
        Block("heading", "Does c harbour justify a shared tool shed?", 0, size=16.0),
        Block("heading", "\u201cRattfardigar hamnarna en gemensam verktygsbod?\u201d",
              0, size=16.0),
        Block("paragraph", "Abstract: In these pages I will suggest that\u2026", 0, size=12.0),
        Block("crosshead", "1. BACKGROUND", 1, size=13.0),
        Block("crosshead", "1.1 Why is the harbour a problem?", 1, size=12.0),
        Block("paragraph", "To mend the harbour, one must measure it.", 1, size=12.0),
        Block("crosshead", "2. INTRODUCING THE SOLUTION", 2, size=13.0),
        Block("paragraph", "In this part I will show at length why\u2026", 2, size=12.0),
        Block("crosshead", "3. THE ANSWER", 3, size=13.0),
        Block("paragraph", "What we must then ask ourselves is\u2026", 3, size=12.0),
        Block("crosshead", "References", 4, size=12.0),
        Block("paragraph", "\u2014 Marlow, Jason, 2016, Against the Many.", 4, size=12.0),
    ]


def _starts(blocks, **kw):
    kw.setdefault("title_index", 1)
    return section_starts(blocks, **kw)


def test_the_section_rank_is_the_largest_size_more_than_one_heading_shares():
    """A rank a document uses ONCE is not a rank.

    The paper prints its title twice, once translated, and the second one is a
    heading at the title's own 16pt that no index excludes. Read as "the largest
    heading size", it alone would have been level 1 and the paper would have come
    out in two chapters, both of them wrong.
    """
    starts = _starts(_paper())
    assert [_paper()[i].text for i in starts] == [
        "1. BACKGROUND", "2. INTRODUCING THE SOLUTION", "3. THE ANSWER"]


def test_a_numbered_subsection_never_opens_a_section():
    """The author's own numbering outranks the type it is set in: "1.1" is under
    "1" whatever size the typesetter gave it. Insurance against a paper that sets
    both levels alike — which none of the four measured papers does.
    """
    blocks = _paper()
    blocks[5] = Block("crosshead", "1.1 Why is the harbour a problem?", 1, size=13.0)
    assert 5 not in _starts(blocks)


def test_a_section_heading_printed_above_its_own_subsection_is_recovered():
    """The one shape the extractor cannot see, and it is not a rare one.

    `pdf_extract._crosshead_ends` establishes a subheading's EXTENT by the body
    resuming on the next line, so a section heading printed directly above its
    own first subsection heading is delivered as prose — which is how
    "1. BACKGROUND" arrived as a paragraph while "2. INTRODUCING THE SOLUTION",
    set identically, did not.
    """
    blocks = _paper()
    blocks[4] = Block("paragraph", "1. BACKGROUND", 1, size=13.0)
    assert 4 in _starts(blocks), "a block set in the section size IS a section"


def test_the_sweep_never_fires_when_the_sections_are_set_at_the_body_size():
    """The fence on the sweep, and the paper it exists for: `agatheos` sets every
    heading at the body's own 12pt, so promoting prose at that size would offer
    every short paragraph in the paper as a chapter.
    """
    blocks = [Block("heading", "A Title", 0, size=12.0),
              Block("crosshead", "Introduction", 0, size=12.0),
              Block("paragraph", "It began.", 0, size=12.0),
              Block("paragraph", "A short line.", 1, size=12.0),
              Block("crosshead", "Conclusion", 1, size=12.0),
              Block("paragraph", "It ended.", 1, size=12.0)]
    assert _starts(blocks, title_index=0) == [1, 4]


def test_the_reference_list_is_a_section_even_below_the_section_size():
    """`thesis` sets "References" at the body size, one rank under its other
    sections, and it is a section all the same. Libyx has already located it for
    its own reasons, so it is ADDED rather than measured.
    """
    blocks = _paper()
    assert 11 not in _starts(blocks), "12pt is a rank below this paper's sections"
    assert 11 in _starts(blocks, bibliography=12)


def test_a_section_with_nothing_under_it_is_not_a_section():
    """`bmc` sets its "Keywords \u2026" line in the heading size because the journal
    sets it there. A start whose whole section is its own opening block rejoins
    what stood above it.
    """
    blocks = [Block("heading", "A Title", 0, size=24.0),
              Block("crosshead", "Abstract", 0, size=10.3),
              Block("paragraph", "We asked whether\u2026", 0, size=7.5),
              Block("paragraph", "Keywords: ethics, moral intensity", 0, size=10.3),
              Block("crosshead", "Background", 1, size=10.3),
              Block("paragraph", "Ethical sensitivity is\u2026", 1, size=7.5)]
    assert _starts(blocks, title_index=0) == [1, 4]


def test_the_byline_under_the_title_is_not_a_section():
    """One paper sets its byline at the body's own size, alone on its line and
    centred, which is a heading by every test `_looks_like_heading` has — so it
    opened a chapter holding nothing but the author's name.

    What identifies it is the affiliation mark, not the position. A section
    heading that merely happens to be numbered — "1 Becoming a Second Lask",
    "1. BACKGROUND" — does not raise its digit; both papers with a byline raise
    theirs.
    """
    from app.pdf_extract import NOTE_MARK_CLOSE, NOTE_MARK_OPEN

    mark = f"{NOTE_MARK_OPEN}1{NOTE_MARK_CLOSE}"
    blocks = [Block("heading", "A Paper About Something", 0, size=16.0),
              Block("heading", f"Jacques J. Rozenberg{mark}", 0, size=12.0),
              Block("crosshead", "Introduction", 0, size=12.0),
              Block("paragraph", "It began.", 0, size=12.0),
              Block("crosshead", "Conclusion", 1, size=12.0),
              Block("paragraph", "It ended.", 1, size=12.0)]
    assert _starts(blocks, title_index=0) == [2, 4]
    # …and a first section that really does stand under the title keeps it.
    plain = [Block("heading", "A Paper About Something", 0, size=16.0),
             Block("crosshead", "1. BACKGROUND", 0, size=12.0),
             Block("paragraph", "It began.", 0, size=12.0),
             Block("crosshead", "2. CONCLUSION", 1, size=12.0),
             Block("paragraph", "It ended.", 1, size=12.0)]
    assert _starts(plain, title_index=0) == [1, 3]


def test_the_split_conserves_the_text_and_rebases_the_verbatim_marks(tmp_path):
    """Two index-shaped things travel with a section, and both are re-based:
    `blocks_to_xhtml` counts `verbatim` from the list it is GIVEN, and the
    pictures are shared out by which section reaches their page first.
    """
    import zipfile

    from lxml import html as LH

    def prose(path):
        out = []
        with zipfile.ZipFile(path) as archive:
            for name in sorted(n for n in archive.namelist()
                               if n.endswith(".xhtml") and "nav" not in n):
                body = LH.fromstring(archive.read(name)).find(".//body")
                out += [((child.text_content() or "").strip(),
                         child.get("data-libyx-verbatim"))
                        for child in body if isinstance(child.tag, str)]
        return out

    source, blocks = tmp_path / "p.pdf", _paper()
    meta = BookMetadata("A Paper", "", "en", "test", "test")
    split, mono = tmp_path / "split.epub", tmp_path / "mono.epub"
    build_epub(source, extracted(blocks), split, mode="article", metadata=meta)
    monkey = section_starts
    try:
        import app.pdf_epub as pe

        pe.section_starts = lambda *a, **k: []
        build_epub(source, extracted(blocks), mono, mode="article", metadata=meta)
    finally:
        pe.section_starts = monkey
    assert len(_bodies(split)) > 1 and len(_bodies(mono)) == 1
    assert prose(split) == prose(mono), "the split may not move or drop a block"
    assert any(mark for _, mark in prose(split)), "the reference list is still carried"


def test_a_subheading_is_a_paragraph_in_a_book_and_a_heading_in_a_paper():
    """The one tag, asserted directly — `convert` cannot synthesize a crosshead."""
    blocks = [Block("paragraph", "The piece opened.", 0),
              Block("crosshead", "Materials and methods", 0),
              Block("paragraph", "And carried on.", 0)]
    assert "<p>Materials and methods</p>" in blocks_to_xhtml(blocks, "A Book")
    assert "<h2>Materials and methods</h2>" in blocks_to_xhtml(
        blocks, "A Paper", crosshead_tag="h2")


def test_a_paper_is_named_after_its_own_first_page():
    """A paper prints its title in the largest type on page one. Two of the three
    measured articles carried no Title field at all and landed in the library
    called `91714AD4-9AE6-11F1-8E16-D2BA22A280F5` and `s12910-026-01521-4`.
    """
    from app.pdf_epub import page_one_title

    book = extracted([
        Block("paragraph", "ISSN: 2004-9331.", 0, size=10.0),
        Block("paragraph", "THE SPINOZIST GOD VERSUS THE GOD OF JEWISH PHILOSOPHY",
              0, size=12.0),
        Block("heading", "Jacques J. Rozenberg", 0, size=12.0),
        Block("paragraph", "ABSTRACT: Although presented by…", 0, size=12.0),
    ])
    assert page_one_title(book) == \
        "THE SPINOZIST GOD VERSUS THE GOD OF JEWISH PHILOSOPHY"


def test_page_one_offers_nothing_when_its_largest_type_is_a_paragraph():
    """A typescript sets everything at one size, and its first paragraph is not
    a title. The length bound is what refuses it."""
    from app.pdf_epub import page_one_title

    book = extracted([Block("paragraph", "Once upon a time, " * 40, 0, size=12.0)])
    assert page_one_title(book) == ""


def test_only_a_paper_is_named_off_its_page(tmp_path):
    """Book mode keeps the chain it has: the PDF's Title field, then the
    filename. A book's page one is a title page, not a paper's first page, and
    that has not been measured."""
    from app.pdf_epub import build_metadata
    from app.pdf_extract import extract_book

    source = novel_pdf(tmp_path)
    book = extract_book(source, with_images=False)
    assert build_metadata(source, book, "article").title_source in \
        ("pdf_metadata", "page_one", "filename")
    assert build_metadata(source, book, "book").title_source in \
        ("pdf_metadata", "filename"), "book mode must not read page one"


def test_an_unknown_mode_is_refused_before_anything_is_paid_for(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="book"):
        convert(novel_pdf(tmp_path), tmp_path / "x.epub", mode="paper")


def test_detect_chapters_finds_the_headings_in_a_synthesized_book(tmp_path):
    """The handoff, end to end, through the REAL chapter detector.

    This is the whole justification for emitting a monolith: the chain from one
    enormous document to real chapters is already built (D-196), and step 3 only
    has to hand it the input it expects.
    """


    from app.chapter_detect import extract_candidates, flatten_content_blocks
    from app.epub import safe_read_epub

    output = tmp_path / "out.epub"
    convert(novel_pdf(tmp_path), output)

    book = safe_read_epub(output)
    items = [(i.get_id(), i.get_name(), i.get_content())
             for i in documents(book)]
    blocks = flatten_content_blocks(items)
    assert len(blocks) > 10, "the monolith arrived with no partitionable blocks"

    found = {c.text for c in extract_candidates(blocks)}
    assert "Chapter 1" in found and "Chapter 2" in found, (
        f"chapter headings did not survive into candidates: {sorted(found)[:6]}")


def test_the_book_is_one_document_not_many(tmp_path):
    """A monolith on purpose. Splitting here would mean a second, worse detector."""


    from app.epub import safe_read_epub

    output = tmp_path / "out.epub"
    convert(novel_pdf(tmp_path), output)
    book = safe_read_epub(output)
    bodies = [i for i in documents(book)
              if i.get_name() != "nav.xhtml"]
    assert len(bodies) == 1


def test_xhtml_escapes_text_that_would_otherwise_break_the_document():
    xhtml = blocks_to_xhtml(
        [Block("paragraph", 'Smith & Sons said "<not a tag>"', 0)], "A & B")
    assert "&amp;" in xhtml and "&lt;not a tag&gt;" in xhtml
    from lxml import html as LH

    LH.fromstring(xhtml.encode('utf-8'))  # must parse


# ── Metadata: measured to be unreliable in three specific ways ──────────────

def test_utf16be_title_without_a_byte_order_mark_is_not_byte_swapped():
    """The real bug behind '桔⁥敒⁤畑敥…'.

    PDF text strings are UTF-16BE and the byte-order mark is optional. Decoding
    as plain `utf-16` without one yields little-endian — every pair of bytes
    swapped. Several corpus titles and authors arrived this way.
    """
    assert _decode_pdf_text("The Crimson Queen".encode("utf-16-be")) == "The Crimson Queen"
    assert _decode_pdf_text("The Crimson Queen".encode("utf-16")) == "The Crimson Queen"
    assert _decode_pdf_text("Robert Lewis Stanton".encode("utf-16-be")) == \
        "Robert Lewis Stanton"


def test_plain_ascii_metadata_survives_untouched():
    assert _decode_pdf_text(b"James Clay") == "James Clay"
    assert _decode_pdf_text(None) == ""


@pytest.mark.parametrize("junk", ["", "  ", "Cover", "untitled", "PDF",
                                  "Alver Layout Klump.indd", "book.pdf", "1998"])
def test_junk_metadata_is_rejected(junk):
    """40% of the corpus has no title, and some of what it has is the typesetter's."""
    assert _clean_metadata_value(junk) == ""


def test_a_real_title_is_kept():
    assert _clean_metadata_value("  The Picture of  Dorian Vane ") == \
        "The Picture of Dorian Vane"


def test_filename_is_the_fallback_and_is_cleaned():
    assert _title_from_filename(Path("/x/The Picture of Dorian Vane (6217).pdf")) == \
        "The Picture of Dorian Vane"
    assert _title_from_filename(Path("/x/A_New_World.pdf")) == "A New World"


def test_metadata_records_where_the_title_came_from(tmp_path):
    """A guess and a fact must be distinguishable — the colophon says one of them."""
    output = tmp_path / "out.epub"
    meta = convert(novel_pdf(tmp_path, "The Harbour Lantern.pdf"), output)
    assert meta.title_source in ("pdf_metadata", "filename")
    assert meta.title


def test_language_is_detected_from_the_text_not_assumed():
    english = [Block("paragraph", "It was the best of times, it was the worst of "
                                  "times, it was the age of wisdom, it was the age "
                                  "of foolishness, it was the epoch of belief.", 0)] * 3
    assert detect_language(english) == "en"


def test_language_is_blank_rather_than_wrong_on_too_little_text():
    """Below the threshold the detector's answer is noise; a blank is honest."""
    assert detect_language([Block("paragraph", "Hej.", 0)]) == ""


# ── Provenance ──────────────────────────────────────────────────────────────

def test_the_epub_records_that_it_came_from_a_pdf(tmp_path):
    """§10 risk 2: the assess scorecard grades chapter structure, landmarks and
    TOC — and on a PDF-derived book Libyx synthesized all three. Only a caller
    that knows the source was a PDF can decline to present that as a judgement
    of the book. The colophon needs it too, to stop claiming an EPUB source.
    """
    from app.epub import safe_read_epub

    output = tmp_path / "out.epub"
    convert(novel_pdf(tmp_path), output)
    opf = opf_of(output)
    assert 'name="libyx:source-format" content="pdf"' in opf
    safe_read_epub(output)  # and it still opens


def test_source_filename_is_recorded(tmp_path):
    output = tmp_path / "out.epub"
    convert(novel_pdf(tmp_path, "Havets Jägare.pdf"), output)
    assert "<dc:source>Havets Jägare.pdf</dc:source>" in opf_of(output)


# ── The gate still gates ────────────────────────────────────────────────────

def test_convert_refuses_what_the_classifier_refuses(tmp_path):
    """Step 1 exists to refuse before money is spent; step 3 must not route past it."""
    scanned = tmp_path / "scan.pdf"
    scanned.write_bytes(build_pdf([[] for _ in range(12)],
                                  image_pages=set(range(12))))
    with pytest.raises(ValueError) as excinfo:
        convert(scanned, tmp_path / "out.epub")
    assert "image" in str(excinfo.value).lower()


def test_build_epub_accepts_overridden_metadata(tmp_path):
    """A title read off a filename is a guess, and the user can correct it."""
    from app.epub import safe_read_epub

    output = tmp_path / "out.epub"
    chosen = BookMetadata(title="Kopparhavets Jägare", author="Anna Andersson",
                          language="sv", title_source="user",
                          language_source="user")
    book = extracted([Block("heading", "Kapitel 1", 0),
                      Block("paragraph", "Det var en gång.", 0)])
    build_epub(tmp_path / "src.pdf", book, output, metadata=chosen)

    written = safe_read_epub(output)
    assert written.get_metadata("DC", "title")[0][0] == "Kopparhavets Jägare"
    assert written.get_metadata("DC", "language")[0][0] == "sv"


def test_empty_extraction_is_refused_with_a_clear_error(tmp_path):
    """An EPUB with no text is a paid translation of nothing.

    Left to ebooklib this surfaces as lxml's "Document is empty" raised from
    inside the nav generator, naming neither the book nor the reason.
    """
    meta = BookMetadata("T", "", "en", "user", "user")
    with pytest.raises(ValueError, match="No text"):
        build_epub(tmp_path / "src.pdf", extracted([]), tmp_path / "out.epub",
                   metadata=meta)

    empty = tmp_path / "empty.pdf"
    empty.write_bytes(build_pdf([[] for _ in range(12)]))
    with pytest.raises(ValueError):
        convert(empty, tmp_path / "out2.epub")


def test_round_trip_preserves_the_prose(tmp_path):
    """The words that went in are the words that come out."""


    from app.epub import safe_read_epub

    source = novel_pdf(tmp_path)
    before = extract_book(source)
    output = tmp_path / "out.epub"
    convert(source, output)

    book = safe_read_epub(output)
    text = b"".join(i.get_content()
                    for i in documents(book)).decode()
    sample = [b.text for b in before.blocks if b.kind == "paragraph"][1]
    assert sample[:60] in text


# ── Magazine mode: one document per article ─────────────────────────────────

def _issue(*articles):
    from app.pdf_magazine import MagazineIssue

    return MagazineIssue(articles=list(articles), discarded=[], stats={})


def _article(title: str, body: str, page: int = 0):
    from app.pdf_magazine import Article

    return Article(title=title, blocks=[Block("paragraph", body, page)],
                   pages={page})


def _meta() -> BookMetadata:
    return BookMetadata("An Issue", "", "en", "user", "user")


def test_a_magazine_becomes_one_document_per_article(tmp_path):
    """The opposite shape from a book, and for the opposite reason.

    A book arrives undivided because Libyx has a good chapter detector to run on
    it. A magazine arrives ALREADY divided — the issue told us where each
    article starts — and handing that to a detector which would rediscover it
    from text alone throws away knowledge we were given for free.
    """


    from app.epub import safe_read_epub

    output = tmp_path / "issue.epub"
    build_magazine_epub(tmp_path / "issue.pdf", _issue(
        _article("Reap what you sow", "Iowa is restless. " * 20),
        _article("Trading arm", "The tariff weapon is new. " * 20, page=2),
    ), output, metadata=_meta())

    book = safe_read_epub(output)
    bodies = [i for i in documents(book)
              if i.get_name() != "nav.xhtml"]
    assert len(bodies) == 2


def test_each_article_title_reaches_the_table_of_contents(tmp_path):
    """The titles are what the reader navigates by on a Kobo."""
    import zipfile

    output = tmp_path / "issue.epub"
    build_magazine_epub(tmp_path / "issue.pdf", _issue(
        _article("Reap what you sow", "Iowa is restless. " * 20),
        _article("Trading arm", "The tariff weapon is new. " * 20, page=2),
    ), output, metadata=_meta())

    with zipfile.ZipFile(output) as archive:
        nav = archive.read(
            next(n for n in archive.namelist() if n.endswith("nav.xhtml"))).decode()
    assert "Reap what you sow" in nav and "Trading arm" in nav


def test_an_article_carries_its_headline_into_its_chapter(tmp_path):
    import zipfile

    output = tmp_path / "issue.epub"
    build_magazine_epub(tmp_path / "issue.pdf",
                        _issue(_article("Reap what you sow", "Iowa is restless. " * 20)),
                        output, metadata=_meta())
    with zipfile.ZipFile(output) as archive:
        chapter = archive.read(
            next(n for n in archive.namelist() if "article_001" in n)).decode()
    assert "<h1>Reap what you sow</h1>" in chapter


def test_a_magazine_import_reports_what_it_threw_away(tmp_path):
    """Magazine mode is the only conversion that DISCARDS text outright rather
    than carrying it verbatim, and it discards an unbounded share of an issue —
    `pdf_magazine` calls that the one irreversible choice in the PDF chain and
    tallies it for exactly this reason. The tally stopped at MagazineIssue.stats:
    every receipt field kept its default, so Proof & Fix's "What the import did"
    card fell through to "Nothing was recorded about this import." for a
    conversion that had just dropped a third of the pages.

    The two furniture deletions come from the EXTRACTION, whose `_strip_furniture`
    is not mode-gated — it strikes running heads and publisher's marks here
    exactly as it does for a book, and those counts were being discarded too.
    """
    from app.pdf_epub import _magazine_metadata
    from app.pdf_magazine import MagazineIssue

    pdf = tmp_path / "issue.pdf"
    pdf.write_bytes(build_pdf([["An Issue", "Body text."]]))
    kept = [_article(f"Article {i}", "Prose. " * 40, page=i) for i in range(3)]
    thrown = [Block("paragraph", "A chart label.", 1) for _ in range(41)]
    issue = MagazineIssue(articles=kept, discarded=thrown, stats={
        "articles": 3, "discarded_blocks": len(thrown),
        "discarded_chars": sum(len(b.text) for b in thrown)})

    meta = _magazine_metadata(pdf, issue, stats={"running_heads_dropped": 7,
                                                 "publisher_marks_dropped": 2})

    assert meta.blocks_discarded == 41
    assert meta.sections_written == 3          # one document per article
    assert meta.running_heads_dropped == 7
    assert meta.publisher_marks_dropped == 2


def test_a_magazine_receipt_survives_a_stats_dict_that_is_missing_or_junk(tmp_path):
    """`segment` is the only producer today, but a receipt that raises on a key
    it did not expect would cost the whole conversion for a cosmetic number."""
    from app.pdf_epub import _magazine_metadata
    from app.pdf_magazine import MagazineIssue

    pdf = tmp_path / "issue.pdf"
    pdf.write_bytes(build_pdf([["An Issue", "Body text."]]))
    issue = MagazineIssue(articles=[_article("One", "Prose. " * 40)],
                          discarded=[], stats={"discarded_blocks": "not a number"})

    meta = _magazine_metadata(pdf, issue, stats=None)
    assert meta.blocks_discarded == 0
    assert meta.sections_written == 1


def test_book_mode_drops_no_page_numbers_so_zero_is_the_true_count(tmp_path):
    """Guards against "fixing" `folios_dropped = 0` in the book branch into a
    number. `pdf_extract._drop_folios` is gated on `defer_footnotes`, which
    `convert` sets only for mode="article" — deliberately, because a book's
    stray digits have not been measured. Nothing is removed in book mode, so 0
    is the honest count and not a placeholder: measured here by checking the
    page numbers are still in the text.
    """
    from app.pdf_extract import extract_book

    pages = [[f"Heading {p}"] + [f"Body line {n} of page {p}." for n in range(12)]
             + [str(p + 1)] for p in range(4)]
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(build_pdf(pages))
    extracted = extract_book(pdf, join_display_runs=False, defer_footnotes=False,
                             hoist_masthead=False)

    assert extracted.stats.get("folios_dropped") == 0
    text = "\n".join(b.text for b in extracted.blocks)
    assert all(str(p + 1) in text for p in range(4))


def test_the_magazine_mode_is_recorded_in_the_metadata(tmp_path):
    """Anything downstream that grades chapter structure (§10 risk 2) needs to
    know Libyx invented these chapters from an issue's own headlines."""
    output = tmp_path / "issue.epub"
    build_magazine_epub(tmp_path / "issue.pdf",
                        _issue(_article("Reap what you sow", "Iowa is restless. " * 20)),
                        output, metadata=_meta())
    assert 'name="libyx:source-mode" content="magazine"' in opf_of(output)


def test_an_issue_with_no_articles_is_refused(tmp_path):
    with pytest.raises(ValueError, match="No articles"):
        build_magazine_epub(tmp_path / "issue.pdf", _issue(), tmp_path / "out.epub",
                            metadata=_meta())


def test_convert_rejects_an_unknown_mode(tmp_path):
    with pytest.raises(ValueError, match="Unknown mode"):
        convert(novel_pdf(tmp_path), tmp_path / "out.epub", mode="newspaper")


# ── Pictures in the container ───────────────────────────────────────────────

def _illustrated(tmp_path, boxes, count=4):
    from app.pdf_extract import extract_book
    path = tmp_path / "illustrated.pdf"
    path.write_bytes(build_pdf(book_pages(count, paragraphs_per_page=3),
                               pictures=boxes))
    return path, extract_book(path)


def test_a_picture_reaches_the_epub_as_a_manifest_item(tmp_path):
    """Bytes in the file, and an <img> that points at them.

    Both halves matter: a manifest item nothing references is dead weight, and
    an <img> with no item behind it is a broken book.
    """
    import zipfile

    source, book = _illustrated(tmp_path, {0: [(100, 400, 300, 200)]})
    out = tmp_path / "book.epub"
    build_epub(source, book, out)

    with zipfile.ZipFile(out) as archive:
        names = archive.namelist()
        images = [n for n in names if "/images/" in n or n.startswith("images/")]
        assert len(images) == 1, names
        assert archive.read(images[0]).startswith(b"\xff\xd8"), "bytes were re-encoded"
        document = next(archive.read(n) for n in names if n.endswith("book.xhtml"))
    assert b"<img " in document
    href = images[0].split("images/")[-1]
    assert href.encode() in document, "the <img> does not point at the stored file"


def test_a_picture_is_not_a_translatable_block(tmp_path):
    """The reason carrying pictures costs nothing.

    `translator._find_paragraphs` is the payload's definition of a block, and it
    must not see an image. If this ever fails, every illustrated book starts
    paying to 'translate' its pictures.
    """
    from lxml import etree

    from app.translator import _find_paragraphs, _has_translatable_text, _inner_html

    _, book = _illustrated(tmp_path, {0: [(100, 400, 300, 200)]})
    hrefs = image_hrefs(book.images)
    xhtml = blocks_to_xhtml(book.blocks, "Illustrated", book.images, hrefs)
    root = etree.fromstring(xhtml.encode("utf-8"))

    blocks = _find_paragraphs(root)
    assert blocks, "the fixture produced no blocks at all"
    assert not any(b.tag.endswith("img") for b in blocks), \
        "an image was selected as a translatable block"
    assert all(_has_translatable_text(_inner_html(b)) for b in blocks), \
        "a structural-only block reached the payload"


def test_a_picture_sits_with_the_text_it_was_printed_beside(tmp_path):
    """Page order, not document order: a page-2 picture must not lead the book."""
    import re

    _, book = _illustrated(tmp_path, {2: [(100, 400, 300, 200)]}, count=4)
    hrefs = image_hrefs(book.images)
    xhtml = blocks_to_xhtml(book.blocks, "Illustrated", book.images, hrefs)

    children = re.findall(r"<(p|h1|img)\b", xhtml)
    assert "img" in children, "the picture never reached the markup"
    position = children.index("img")
    assert position > 0, "a picture from page 3 opened the book"
    assert position < len(children) - 1, "a picture from page 3 closed the book"


def test_interleave_keeps_the_blocks_in_their_given_order(tmp_path):
    """Reading order is decided upstream and must survive being interleaved.

    On a multi-column page the block order is NOT top-to-bottom — a block at the
    head of column two sits higher than one at the foot of column one. Re-sorting
    by height here would undo §17.
    """
    from app.pdf_extract import Block, PageImage

    blocks = [Block("paragraph", "first", page=0, top=200.0),
              Block("paragraph", "second", page=0, top=700.0),
              Block("paragraph", "third", page=1, top=400.0)]
    image = PageImage(page=0, top=750.0, x0=0, y0=0, x1=10, y1=10, data=b"\xff\xd8")
    merged = interleave(blocks, [image])

    assert [b.text for b in merged if isinstance(b, Block)] == \
           ["first", "second", "third"], "interleaving re-sorted the blocks"
    assert isinstance(merged[0], PageImage), "the page's picture should lead its text"


def test_a_picture_on_a_page_with_no_text_still_appears(tmp_path):
    """A full-page plate has no block to hang off; dropping it would be silent."""
    from app.pdf_extract import Block, PageImage

    blocks = [Block("paragraph", "before", page=0, top=700.0),
              Block("paragraph", "after", page=2, top=700.0)]
    plate = PageImage(page=1, top=700.0, x0=0, y0=0, x1=10, y1=10, data=b"\xff\xd8")
    merged = interleave(blocks, [plate])
    assert [type(m).__name__ for m in merged] == ["Block", "PageImage", "Block"]


def test_a_magazine_photograph_goes_to_the_article_that_reaches_its_page(tmp_path):
    """A magazine page is shared; reading order breaks the tie."""
    from app.pdf_extract import Block, PageImage
    from app.pdf_magazine import Article

    first = Article(title="Opening", blocks=[Block("paragraph", "a", page=18)],
                    pages={18})
    second = Article(title="Next", blocks=[Block("paragraph", "b", page=18),
                                           Block("paragraph", "c", page=19)],
                     pages={18, 19})
    image = PageImage(page=18, top=700.0, x0=0, y0=0, x1=10, y1=10, data=b"\xff\xd8")

    owners = assign_images_to_articles([first, second], [image])
    assert owners == [[image], []], "the picture went to the wrong article"


def test_an_orphan_photograph_is_left_out_of_the_manifest(tmp_path):
    """A picture on an advert page belongs to no article.

    Writing it into the manifest anyway would leave an item nothing references,
    which is weight in the file and a validator warning.
    """
    from app.pdf_extract import Block, PageImage
    from app.pdf_magazine import Article

    article = Article(title="Only", blocks=[Block("paragraph", "a", page=4)], pages={4})
    orphan = PageImage(page=9, top=700.0, x0=0, y0=0, x1=10, y1=10, data=b"\xff\xd8")
    assert assign_images_to_articles([article], [orphan]) == [[]]


def test_chapter_detection_still_works_on_an_illustrated_book(tmp_path):
    """Pictures share the block coordinate system; they must not disturb it.

    `iter_content_children` partitions on <body>'s direct children, and an <img>
    is now one of them. Both detection and the eventual re-split walk that same
    iterator, so an image cannot desynchronise them — but an image whose empty
    text read as a heading-shaped block would corrupt the candidate list, and
    that is worth pinning rather than assuming.
    """


    from app.chapter_detect import extract_candidates, flatten_content_blocks
    from app.epub import safe_read_epub

    path = tmp_path / "illustrated.pdf"
    path.write_bytes(build_pdf(book_pages(12, heading_every=4),
                               pictures={1: [(100, 400, 300, 200)],
                                         5: [(100, 300, 250, 180)]}))
    output = tmp_path / "out.epub"
    convert(path, output)

    book = safe_read_epub(output)
    items = [(i.get_id(), i.get_name(), i.get_content())
             for i in documents(book)]
    blocks = flatten_content_blocks(items)

    found = {c.text for c in extract_candidates(blocks)}
    assert "Chapter 1" in found and "Chapter 2" in found, (
        f"pictures broke chapter detection: {sorted(found)[:6]}")
    assert "" not in found, "an image was offered as a chapter heading"


def test_a_magazine_article_opens_with_its_headline_not_a_photograph(tmp_path):
    """A reader arriving from the table of contents must land on the title.

    The opening page's picture would otherwise be interleaved ahead of the
    headline, because the headline carries that page's number too.
    """
    import re

    from app.pdf_extract import Block, PageImage
    from app.pdf_magazine import Article, MagazineIssue

    article = Article(title="A Headline",
                      blocks=[Block("paragraph", "The story begins.", page=18),
                              Block("paragraph", "It continues.", page=19)],
                      pages={18, 19})
    picture = PageImage(page=18, top=700.0, x0=0, y0=0, x1=300, y1=200,
                        data=b"\xff\xd8\xff\xd9")
    issue = MagazineIssue(articles=[article], discarded=[], stats={})

    source = tmp_path / "issue.pdf"
    source.write_bytes(build_pdf(book_pages(4, paragraphs_per_page=2)))
    out = tmp_path / "issue.epub"
    build_magazine_epub(source, issue, out, images=[picture])

    import zipfile

    with zipfile.ZipFile(out) as archive:
        doc = next(archive.read(n) for n in archive.namelist()
                   if n.endswith("article_001.xhtml")).decode()
    order = re.findall(r"<(h1|p|img)\b", doc)
    assert order[0] == "h1", f"the article did not open with its headline: {order[:4]}"
    assert "img" in order, "the fixture's picture never reached the document"


def test_pictures_are_told_to_fit_the_page(tmp_path):
    """A picture keeps its printed pixel size; wide ones would overflow.

    Inline rather than a stylesheet because ebooklib rebuilds each document's
    <head> as it writes, so a <link> added here would not survive.
    """
    _, book = _illustrated(tmp_path, {0: [(100, 400, 300, 200)]})
    xhtml = blocks_to_xhtml(book.blocks, "Illustrated", book.images,
                            image_hrefs(book.images))
    assert 'style="max-width:100%;height:auto"' in xhtml
