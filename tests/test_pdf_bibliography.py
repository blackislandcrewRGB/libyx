"""A scientific paper's reference list is carried across untranslated.

A cited title is the title of a work that exists under that name. Translated, it
stops leading anywhere: the reader cannot find the source, and the app has paid
for the damage. Measured on the three papers in
docs/SCIENTIFIC_ARTICLE_INVESTIGATION.md §6, the reference list is 15.0%, 10.1%
and 17.7% of the document's words.

Two mechanisms have to keep agreeing for this to work, and they live in different
modules:

  1. `pdf_epub` decides WHICH blocks (`bibliography_start`) and marks them with
     one attribute, leaving them as direct children of ``<body>`` — the
     structural invariant `chapter_detect.iter_content_children` depends on.
  2. `translator._find_paragraphs` — the single definition of a block for
     translation, polish, drift, rescue, fidelity and the estimate — subtracts
     anything carrying that attribute.

The load-bearing test here is the one that runs both: a marked block must not be
selected while its neighbours are. If the attribute name ever drifts on either
side, the reference list silently starts being billed again, and nothing else in
the app would notice.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_epub import (  # noqa: E402
    MAX_VERBATIM_WORD_SHARE,
    bibliography_start,
    blocks_to_xhtml,
    build_epub,
)
from app.pdf_extract import Block, ExtractedBook, Typography  # noqa: E402
from fixtures.build_pdf import book_pages, build_pdf  # noqa: E402

pytest.importorskip("pdfminer", reason="pdfminer.six drives the PDF chain")

EMPTY_TYPOGRAPHY = Typography(0.0, 0.0, False, None, 0.0, None, 0.0, ())

PROSE = ("Spinoza's use of the adverb quatenus marks a perspectival shift that "
         "the medieval commentators did not intend, and the difference matters.")
ENTRY = "Klein, J. R. (2003). Nature and Its Modes. Philosophy 4(1), 33-52."


def paper(*, body: int = 12, entries: int = 8, label: str = "References",
          before: tuple[str, ...] = (), after: tuple[str, ...] = ()) -> ExtractedBook:
    """A paper: prose, then a label, then entries."""
    blocks = [Block(kind="heading", text="A Paper", page=1, size=18.0)]
    blocks += [Block(kind="paragraph", text=f"{n}. {PROSE}", page=1, size=10.0)
               for n in range(body)]
    blocks += [Block(kind="crosshead", text=t, page=2, size=12.0) for t in before]
    if label:
        blocks.append(Block(kind="heading", text=label, page=3, size=12.0))
    blocks += [Block(kind="paragraph", text=f"{n}. {ENTRY}", page=3, size=10.0)
               for n in range(entries)]
    blocks += [Block(kind="paragraph", text=t, page=3, size=10.0) for t in after]
    return ExtractedBook(blocks=blocks, typography=EMPTY_TYPOGRAPHY,
                         furniture=[], pages=3, stats={})


def selected(xhtml: str) -> list[str]:
    """The texts `_find_paragraphs` would send to a model, body only."""
    from lxml import etree

    from app.translator import _find_paragraphs

    root = etree.fromstring(xhtml.encode("utf-8"))
    return [" ".join((b.text or "").split()) for b in _find_paragraphs(root)
            if b.tag.rsplit("}", 1)[-1] != "title"]


# ── the boundary ───────────────────────────────────────────────────────────

def test_the_list_starts_after_the_signpost_not_at_it():
    """"References" is a word in the reader's language; the entries are not.

    A Swedish translation whose last section is headed *References* has stopped
    one block too early, so the label block itself stays translatable.
    """
    book = paper()
    start = bibliography_start(book)
    assert start is not None
    assert book.blocks[start - 1].text == "References"
    assert ENTRY in book.blocks[start].text


@pytest.mark.parametrize("label", [
    "References", "REFERENCES", "References:", "6. References", "VI. References",
    "Bibliography", "Works Cited", "Literaturverzeichnis", "Bibliografi",
    "Källförteckning", "Références", "Bibliografía", "参考文献", "Литература",
])
def test_a_papers_own_word_for_its_reference_list(label):
    """The label table is flat across languages because an exact match on a
    one-to-three-word label does not collide, and the source language of a paper
    is exactly the thing a conversion must not have to be right about."""
    assert bibliography_start(paper(label=label)) is not None


def test_a_label_inside_a_sentence_is_not_a_label():
    """`jtph` says "two philosophical references" in its own body. A substring
    rule would have carried the rest of that paper across untranslated."""
    book = paper(label="", before=(
        "It has been overlooked that this work opens with two philosophical "
        "references, neither of them acknowledged.",))
    assert bibliography_start(book) is None


def test_the_last_label_wins():
    """A paper that discusses bibliographies can head a section "Bibliography"
    halfway down and still end with its own list. The list is the one at the
    bottom, so the reader keeps the discussion of it."""
    book = paper(label="References", before=("Bibliography",))
    start = bibliography_start(book)
    assert start is not None
    assert book.blocks[start - 1].text == "References"
    texts = [b.text for b in book.blocks[start:]]
    assert not any(t == "Bibliography" for t in texts)


def test_a_label_that_would_carry_most_of_the_paper_is_refused():
    """The backstop for the only failure mode here that is silent.

    A missed list is a bill and an over-long one shows up in the receipt, but a
    label matched in the MIDDLE ships everything after it untranslated and reads,
    to whoever opens the book, as a translation that simply stopped.
    """
    greedy = paper(body=2, entries=60)
    carried = sum(len(b.text.split()) for b in greedy.blocks[-60:])
    total = sum(len(b.text.split()) for b in greedy.blocks)
    assert carried / total > MAX_VERBATIM_WORD_SHARE, "fixture is not over the ceiling"
    assert bibliography_start(greedy) is None


def test_a_paper_with_no_reference_list_carries_nothing():
    assert bibliography_start(paper(label="", entries=0)) is None


def test_a_label_as_the_very_last_block_carries_nothing():
    assert bibliography_start(paper(entries=0)) is None


# ── the two mechanisms, run together ───────────────────────────────────────

def test_the_reference_list_is_not_a_translatable_block():
    """The load-bearing one. Marked blocks leave the payload; their neighbours
    stay in it. This is what makes the list free rather than merely tagged."""
    book = paper()
    start = bibliography_start(book)
    xhtml = blocks_to_xhtml(book.blocks, "A Paper", crosshead_tag="h2",
                            verbatim=frozenset(range(start, len(book.blocks))))

    assert xhtml.count("data-libyx-verbatim") == len(book.blocks) - start
    texts = selected(xhtml)
    assert "References" in texts, "the signpost stopped being translated"
    assert any(PROSE in t for t in texts), "the paper's own prose left the payload"
    assert not any(ENTRY in t for t in texts), "a citation was still sent to a model"
    assert len(texts) == start


def test_the_entries_keep_their_place_among_bodys_children():
    """No wrapper element, and that is not a style choice.

    A ``<section>`` around the list would collapse it into ONE top-level child —
    `chapter_detect.iter_content_children` partitions on those — and would be
    read by `epub.chapter_is_non_translatable`, whose layer 3 takes the first
    ``<section>`` in a body as the whole document's type. A paper is a single
    document, so an ``epub:type="bibliography"`` section at its foot would have
    marked the entire paper non-translatable and skipped it whole.
    """
    from lxml import etree

    book = paper()
    start = bibliography_start(book)
    xhtml = blocks_to_xhtml(book.blocks, "A Paper", crosshead_tag="h2",
                            verbatim=frozenset(range(start, len(book.blocks))))
    root = etree.fromstring(xhtml.encode("utf-8"))
    body = root.xpath("//*[local-name()='body']")[0]
    assert len(body) == len(book.blocks), "blocks stopped being body's own children"
    assert not root.xpath("//*[local-name()='section']")


def test_the_paper_is_still_translated_as_a_whole(tmp_path):
    """End to end, through the real container: a converted paper must not read as
    a chapter to skip. The regression this pins would cost the whole paper, not
    the reference list."""
    from app.epub import chapter_is_non_translatable

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(build_pdf(book_pages(3)))
    out = tmp_path / "paper.epub"
    meta = build_epub(pdf, paper(), out, mode="article")

    assert meta.references_carried == 8
    assert meta.folios_dropped == 0

    import zipfile
    with zipfile.ZipFile(out) as archive:
        name = next(n for n in archive.namelist() if n.endswith("book.xhtml"))
        document = archive.read(name)
    assert chapter_is_non_translatable(document, filename="book.xhtml") == (False, None)


def test_a_book_never_carries_a_reference_list(tmp_path):
    """Gated to the mode the user chose, not to the shape of the text.

    A book's reference list is normally its own chapter, which
    `chapter_is_non_translatable` already carries verbatim off epub:type or
    filename. A book that is NOT marked that way has a far wider vocabulary of
    section headings — "Litteratur" over a chapter of prose is a real thing in a
    way it is not over a paper's last page.
    """
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(build_pdf(book_pages(3)))
    out = tmp_path / "book.epub"
    meta = build_epub(pdf, paper(), out, mode="book")

    assert meta.references_carried == 0
    import zipfile
    with zipfile.ZipFile(out) as archive:
        name = next(n for n in archive.namelist() if n.endswith("book.xhtml"))
        document = archive.read(name).decode("utf-8")
    assert "data-libyx-verbatim" not in document


def test_an_unmarked_document_is_selected_exactly_as_before():
    """The carve-out is a pure function of an attribute nothing else writes.

    Scanned across the 1003-EPUB library: zero documents carry it, so
    `_find_paragraphs` returns the same list it always did for every book that
    already exists.
    """
    book = paper()
    plain = blocks_to_xhtml(book.blocks, "A Paper", crosshead_tag="h2")
    assert "data-libyx-verbatim" not in plain
    assert len(selected(plain)) == len(book.blocks)
