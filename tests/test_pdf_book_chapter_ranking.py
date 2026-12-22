"""A book PDF states which of its headings open chapters — in TYPE.

WHAT THIS PROTECTS. `pdf_extract` marks a heading by geometry and cannot rank
two of them, so a book's chapter titles and its sub-sub-headings both came out
`<h1>`: 112 of them in one 11-chapter book. `chapter_detect` reads the flattened
TEXT and not the type, so it had nothing to tell them apart with — it guessed
from wording, understood only NUMBERED openings, and on a book whose chapters
are named ("For Stability", "Against Stability") found its eleven boundaries in
the ENDNOTES, where "Chapter 1"…"Chapter 11" are printed. Accepting that guess
would have produced one enormous chapter followed by eleven endnote fragments.

The fix reads the same type `section_starts` reads for a paper, refuses the
answer unless it looks like a book's chapter list, writes what survives as `<h1>`
with every other heading at `<h2>`, and reads it back in the assessment.

Three things a later change could quietly undo, each pinned below:

  1. THE GATE. `section_starts` was calibrated on four papers. On the 55 readable
     book PDFs it proposes 306 sections for one book (148 of them under 200
     words), and for another leaves 84% of the text before its first cut. The
     thresholds are the corpus measurement; drop them and those books come out
     worse than they do today.
  2. NO WORD MOVES. The ranking chooses a tag. It must not add, drop or alter a
     single word — both tags are in the translator's block selector, so the
     payload and the bill are unchanged.
  3. AN UNRANKED DOCUMENT IS REFUSED. A Calibre monolith has no headings, and a
     conversion whose type said nothing leaves every heading at `<h1>`. Reading
     those back as chapters would cut a book at every subheading it has.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chapter_detect import Block as DetectBlock  # noqa: E402
from app.chapter_detect import ranked_heading_boundaries  # noqa: E402
from app.pdf_epub import (  # noqa: E402
    BOOK_TINY_SECTION_WORDS,
    MAX_BOOK_SECTIONS,
    accepted_book_sections,
    blocks_to_xhtml,
)
from app.pdf_extract import Block  # noqa: E402
from app.epub_backend import Book, new_book, new_document, new_ncx, new_nav, TocLink


def _chapter(title: str, words: int, *, size: float = 16.0) -> list[Block]:
    """A chapter heading set above `words` words of body text."""
    return [Block("heading", title, 0, size=size),
            Block("paragraph", " ".join(["word"] * words), 0, size=10.0)]


def _book(n_chapters: int, words_each: int = 3000) -> list[Block]:
    out: list[Block] = []
    for i in range(n_chapters):
        out.extend(_chapter(f"Chapter Title {i}", words_each))
    return out


# ── 1. The gate ─────────────────────────────────────────────────────────────

def test_a_plain_book_is_accepted():
    blocks = _book(11)
    starts = accepted_book_sections(blocks)
    assert len(starts) == 11
    assert [blocks[i].text for i in starts] == [f"Chapter Title {i}" for i in range(11)]


def test_a_book_split_into_more_sections_than_a_book_has_is_refused():
    """306 sections on a 126 000-word book, measured. The book sets its
    sub-sub-headings at the size its chapters use, and every one became a
    chapter."""
    blocks = _book(MAX_BOOK_SECTIONS + 1, words_each=400)
    assert accepted_book_sections(blocks) == []


def test_a_book_whose_sections_are_mostly_stubs_is_refused():
    """A 200-word chapter is a subheading with a paragraph under it, whatever
    size it is printed at. Measured: 77% of one book's proposed chapters."""
    blocks: list[Block] = []
    for i in range(4):
        blocks.extend(_chapter(f"Real Chapter {i}", 3000))
    for i in range(8):
        blocks.extend(_chapter(f"Stub {i}", BOOK_TINY_SECTION_WORDS - 50))
    assert accepted_book_sections(blocks) == []


def test_a_split_that_leaves_most_of_the_book_in_one_lump_is_refused():
    """84% of one book sat before its first proposed cut. That is not a reading
    of the book's structure; it is three headings found near the end."""
    blocks = [Block("paragraph", " ".join(["word"] * 40_000), 0, size=10.0)]
    for i in range(3):
        blocks.extend(_chapter(f"Late Heading {i}", 1000))
    assert accepted_book_sections(blocks) == []


def test_one_heading_is_not_a_chapter_list():
    """`section_starts` needs two members at a size before it calls that size a
    rank; the same argument applies to the answer as a whole."""
    assert accepted_book_sections(_book(1)) == []


# ── 2. The ranking moves a tag and nothing else ─────────────────────────────

def _texts(xhtml: str) -> list[tuple[str, str]]:
    from lxml import etree
    root = etree.fromstring(xhtml.encode("utf-8"), etree.XMLParser(recover=True))
    body = root.find(".//{*}body")
    return [(etree.QName(el).localname, "".join(el.itertext())) for el in body]


def test_ranking_changes_tags_and_never_a_word():
    blocks = _book(6)
    starts = frozenset(accepted_book_sections(blocks))
    assert starts, "the fixture must be accepted for this test to mean anything"
    before = _texts(blocks_to_xhtml(blocks, "t"))
    after = _texts(blocks_to_xhtml(blocks, "t", chapter_starts=starts))
    assert [t for _tag, t in before] == [t for _tag, t in after], "a word moved"
    assert len(before) == len(after), "a block appeared or vanished"


def test_a_named_opening_is_h1_and_every_other_heading_drops_to_h2():
    blocks = _book(3)
    # A subheading the geometry also called a heading, set smaller — the case
    # that produced 112 <h1> in an 11-chapter book.
    blocks.insert(2, Block("heading", "A Subheading", 0, size=12.0))
    starts = frozenset(accepted_book_sections(blocks))
    tags = _texts(blocks_to_xhtml(blocks, "t", chapter_starts=starts))
    assert ("h1", "Chapter Title 0") in tags
    assert ("h2", "A Subheading") in tags


def test_an_empty_ranking_writes_exactly_what_it_always_wrote():
    """A paper, a magazine, and a book whose type said nothing all take this
    path — it must be byte-identical to the markup before the feature."""
    blocks = _book(3)
    assert blocks_to_xhtml(blocks, "t") == \
        blocks_to_xhtml(blocks, "t", chapter_starts=frozenset())


# ── 3. Reading it back ──────────────────────────────────────────────────────

def _detect_blocks(triples: list[tuple[str, str, bool]]) -> list[DetectBlock]:
    return [DetectBlock(index=i, doc_id="d", text=t, bold=False, tag=tag,
                        chapter_mark=mark)
            for i, (tag, t, mark) in enumerate(triples)]


def test_declared_openings_are_read_back_as_the_chapter_list():
    blocks = _detect_blocks([("h1", "One", True), ("p", "body", False),
                             ("h2", "a subheading", False), ("p", "body", False),
                             ("h1", "Two", True), ("p", "body", False)])
    got = ranked_heading_boundaries(blocks)
    assert [b.title for b in got] == ["One", "Two"]
    assert [b.block_index for b in got] == [0, 4]


def test_a_document_that_declares_nothing_is_refused():
    """Headings, but nobody read the type: a Calibre monolith's own markup, or a
    conversion whose type said nothing. Cutting at every heading would break the
    book at every subheading it has."""
    blocks = _detect_blocks([("h1", "One", False), ("p", "body", False),
                             ("h1", "a subheading", False), ("p", "body", False),
                             ("h1", "Two", False), ("p", "body", False)])
    assert ranked_heading_boundaries(blocks) == []


def test_the_mark_is_read_and_not_the_h1_h2_rank():
    """A book whose EVERY heading opens a chapter demotes nothing, so its markup
    is indistinguishable from an unranked one. Inferring from the rank would
    refuse a perfectly good chapter list over a missing <h2>."""
    blocks = _detect_blocks([("h1", "One", True), ("p", "body", False),
                             ("h1", "Two", True), ("p", "body", False)])
    assert [b.title for b in ranked_heading_boundaries(blocks)] == ["One", "Two"]


def test_a_calibre_monolith_has_nothing_to_read_back():
    """No headings at all — which is why `chapter_detect` exists."""
    blocks = _detect_blocks([("p", "One", False), ("p", "body", False),
                             ("p", "Two", False)])
    assert ranked_heading_boundaries(blocks) == []


def test_a_single_opening_is_a_title_page_not_a_chapter_list():
    blocks = _detect_blocks([("h1", "The Book", True), ("h2", "sub", False),
                             ("p", "body", False)])
    assert ranked_heading_boundaries(blocks) == []


# ── 4. What the assessment then offers ──────────────────────────────────────

def test_the_assessment_offers_the_typography_and_says_so(tmp_path):
    """End to end through the real EPUB writer and the real assessment: a
    ranked book must arrive at the Detect chapters dialog as its own chapter
    list, badged reliable — not as a numbering guess the reader is told to spend
    an AI call on."""
    from app.epub import epub_safe_write, safe_read_epub, spine_documents_from_book
    from app.chapter_detect import detect_monolith, flatten_content_blocks
    from app.translatability import assess_epub

    # Over MONOLITH_MIN_WORDS, or the book is not a monolith and none of this
    # is reached.
    blocks = _book(9, words_each=2200)
    starts = frozenset(accepted_book_sections(blocks))
    assert len(starts) == 9

    book = new_book()
    book.set_identifier("rank-test")
    book.set_title("A Book")
    book.set_language("en")
    doc = new_document(title="A Book", file_name="book.xhtml", lang="en")
    doc.set_content(blocks_to_xhtml(blocks, "A Book",
                                    chapter_starts=starts).encode("utf-8"))
    book.add_item(doc)
    book.toc = (TocLink("book.xhtml", "A Book", "book"),)
    book.add_item(new_ncx())
    book.add_item(new_nav())
    book.spine = ["nav", doc]
    path = tmp_path / "ranked.epub"
    epub_safe_write(book, path)

    docs, *_ = spine_documents_from_book(safe_read_epub(path))
    assert detect_monolith(docs, []) is not None   # the helper is reachable
    flat = flatten_content_blocks(docs)
    assert sum(1 for b in flat if b.chapter_mark) == 9, \
        "the chapter marks did not survive the EPUB write"

    report = assess_epub(path)
    assert report.is_monolith, "a one-document book of this size is a monolith"
    assert len(report.monolith_boundaries) == 9
    assert report.monolith_confidence == "high"
    assert report.monolith_confidence_reason_key == "detect.confidence.fromTypography"
    assert [b["title"] for b in report.monolith_boundaries] == \
        [f"Chapter Title {i}" for i in range(9)]


def test_the_reason_string_exists_in_the_catalog():
    """The backend sends a key; the frontend renders it. A key with no string
    behind it shows the English fallback in every one of the 42 languages."""
    import json
    en = json.loads((Path(__file__).resolve().parents[1]
                     / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert "detect.confidence.fromTypography" in en
    assert "{{count}}" in en["detect.confidence.fromTypography"]
