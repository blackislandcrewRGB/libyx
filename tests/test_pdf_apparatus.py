"""The journal's own apparatus is not the paper, and must not be paid for.

`docs/SCIENTIFIC_ARTICLE_INVESTIGATION.md` §10 listed what reaches the reader
today: an ISSN, a DOI, a copyright notice, an ORCID URL, a licence paragraph, a
section label, an access badge, and bare page numbers surviving as blocks of
their own. Three rules answer it, and they are deliberately different in kind:

  * **Geometric** — everything printed above the paper's own title on page one
    is the journal speaking (`_masthead_end`). Certain, and it needs no list.
  * **By content** — an identifier or a licence, wherever it sits
    (`_is_apparatus`). A list of patterns, which is only acceptable because the
    action is to CARRY the block, never to remove it.
  * **By shape** — a block with no letters in it is a folio (`_is_folio`). The
    one deletion, and the argument for it is that `find_furniture` already
    deletes exactly these wherever its geometry happens to work.

The fourth fix is not a rule at all but an ORDERING: on the measured paper the
words "Open Access" are the highest thing on page one and were read five blocks
in, splitting a sentence of the abstract in half. See `_hoist_masthead`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_epub import (  # noqa: E402
    _is_apparatus,
    _is_folio,
    _masthead_end,
    build_epub,
    carry_verbatim,
)
from app.pdf_extract import (  # noqa: E402
    Block,
    ExtractedBook,
    TextLine,
    Typography,
    _hoist_masthead,
)
from fixtures.build_pdf import book_pages, build_pdf  # noqa: E402

pytest.importorskip("pdfminer", reason="pdfminer.six drives the PDF chain")

EMPTY_TYPOGRAPHY = Typography(0.0, 0.0, False, None, 0.0, None, 0.0, ())

PROSE = ("Ethical sensitivity is the ability to recognise that a situation "
         "carries a moral question at all, which is where the model begins.")


def block(text: str, *, kind: str = "paragraph", size: float = 10.0,
          page: int = 0, aside: bool = False) -> Block:
    return Block(kind=kind, text=text, page=page, size=size, aside=aside)


def masthead_paper() -> list[Block]:
    """A journal's first page: strip, title, byline, abstract."""
    return [
        block("AGATHEOS - European Journal for Philosophy of Religion"),
        block("Vol 3 No 1, 2026, pp. 58-80"),
        block("ISSN: 2004-9331."),
        block("DOI: 10.69574/aejpr.v3i1.57311"),
        block("Copyright 2026, The Author(s)"),
        block("THE SPINOZIST GOD VERSUS THE GOD OF JEWISH PHILOSOPHY", size=14.0),
        block("Jacques J. Rozenberg", kind="heading", size=14.0),
        block(PROSE, size=14.0),
        block(PROSE, size=14.0, page=1),
    ]


# ── the geometric rule ─────────────────────────────────────────────────────

def test_everything_above_the_title_is_the_journal_speaking():
    """Five blocks on the measured paper, and not one of them is the author's."""
    blocks = masthead_paper()
    assert _masthead_end(blocks) == 5
    assert carry_verbatim(blocks) == frozenset({0, 1, 2, 3, 4})


def test_a_first_page_with_nothing_above_its_title_carries_nothing():
    blocks = masthead_paper()[5:]
    assert _masthead_end(blocks) == 0


def test_the_rule_stops_at_the_end_of_page_one():
    """A later page's largest block is a section heading, not a second title.

    Without the page-one bound, a paper whose first page happened to set nothing
    large would take the whole document down to its biggest heading.
    """
    blocks = [block("Small note"), block("Title", size=20.0),
              block(PROSE), block("HUGE LATER HEADING", size=40.0, page=4)]
    assert _masthead_end(blocks) == 1


def test_a_letterless_block_is_not_the_title():
    """A folio set in the page's largest type must not anchor the masthead —
    the same refusal `page_one_title_block` makes, for the same reason."""
    blocks = [block("Journal of Things"), block("99", size=20.0),
              block("A Real Title", size=20.0), block(PROSE)]
    assert _masthead_end(blocks) == 2


# ── the content rule ───────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "ISSN: 2004-9331.",
    "DOI: 10.69574/aejpr.v3i1.57311",
    "https://doi.org/10.1234/journal-2025-0034",
    "https://orcid.org/0000-0000-0000-0000",
    "Copyright 2026, The Author(s)",
    "© The Author(s) 2026. Open Access This article is licensed under a "
    "Creative Commons Attribution 4.0 International License.",
    "Open Access. © 2026 the author(s), published by De Gruyter. This work is "
    "licensed under the Creative Commons Attribution 4.0 License.",
    "Received January 3, 2026; accepted March 13, 2026; published online",
    "*Corresponding author: Anna Exempel, Philosophy Department, Uppsala",
    "someone@example.ac.za",
])
def test_the_journals_own_apparatus_is_recognised(text):
    assert _is_apparatus(block(text))


@pytest.mark.parametrize("text", [
    # The two traps the patterns were tightened against. Both are sentences a
    # real paper opens with, and both matched an earlier, looser rule.
    "Copyright law in the United States has never settled this question, and "
    "the cases since 1976 have made it worse.",
    "Creative Commons has changed how scholarly work circulates, and this "
    "paper asks what that did to citation practice.",
    PROSE,
    "Abstract: The article examines the influence of Emil Lask's neo-Kantianism.",
])
def test_a_sentence_about_the_apparatus_is_not_the_apparatus(text):
    assert not _is_apparatus(block(text))


# ── the shape rule ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,is_folio", [
    ("58", True),
    ("1", True),
    ("2026", True),
    ("58-80", False),          # a page RANGE is part of a citation
    ("60.2 69.7", False),      # a deferred table's row
    ("Chapter 4", False),
    ("", False),
])
def test_a_folio_is_a_block_with_no_letters_in_it(text, is_folio):
    assert _is_folio(block(text)) is is_folio


def test_a_table_cell_is_never_dropped():
    """An aside is exempt: a deferred table arrives as one block per cell, and
    a cell holding a single number is indistinguishable from a folio by text."""
    assert not _is_folio(block("94", aside=True))


# ── the ordering ───────────────────────────────────────────────────────────

def line(text: str, *, x0: float, y1: float, size: float) -> TextLine:
    return TextLine(text=text, x0=x0, x1=x0 + 60.0, y0=y1 - 12.0, y1=y1,
                    size=size, page=0)


def test_the_badge_at_the_top_of_the_page_is_read_at_the_top():
    """The measured failure: "Open Access" is the highest line on page one and
    was read after the abstract had begun, splitting a sentence in half.

    Both halves of the strip sit on ONE baseline at opposite edges — 700.7
    against 701.0 — so bottom-up ordering alone would still put the right-hand
    one first. Within a row it is left to right.
    """
    page = [
        line("abstract second half", x0=63.0, y1=386.7, size=10.0),
        line("abstract first half", x0=63.0, y1=494.7, size=10.0),
        line("The Paper's Title", x0=56.7, y1=668.2, size=24.0),
        line("Open Access", x0=221.8, y1=701.0, size=13.0),
        line("R E S E A R C H", x0=60.8, y1=700.7, size=13.0),
    ]
    out = _hoist_masthead(page)
    assert [l.text for l in out][:2] == ["R E S E A R C H", "Open Access"]
    assert len(out) == len(page), "the hoist dropped a line"
    assert {l.text for l in out} == {l.text for l in page}


def test_a_strip_already_in_printed_order_is_untouched():
    """Two of the three measured papers. A rule that only reorders what is out
    of printed order cannot lose text — that is what bounds it."""
    page = [
        line("Journal of Things 2026; 7(2)", x0=51.0, y1=626.0, size=8.0),
        line("Giacomo Gambaro*", x0=51.0, y1=591.5, size=12.0),
        line("The Crisis of Neo-Kantianism", x0=51.0, y1=576.8, size=16.9),
        line("Abstract: the article examines", x0=51.0, y1=467.7, size=9.5),
    ]
    assert [l.text for l in _hoist_masthead(page)] == [l.text for l in page]


def test_nothing_above_the_title_leaves_the_page_alone():
    page = [
        line("The Paper's Title", x0=56.7, y1=701.0, size=24.0),
        line("body", x0=63.0, y1=494.7, size=10.0),
    ]
    assert _hoist_masthead(page) is page or \
        [l.text for l in _hoist_masthead(page)] == [l.text for l in page]


# ── end to end ─────────────────────────────────────────────────────────────

def test_a_paper_carries_its_apparatus_and_drops_its_folios(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(build_pdf(book_pages(3)))
    blocks = masthead_paper() + [block("58"), block("59", page=1)]
    book = ExtractedBook(blocks=blocks, typography=EMPTY_TYPOGRAPHY,
                         furniture=[], pages=2, stats={})
    out = tmp_path / "paper.epub"
    meta = build_epub(pdf, book, out, mode="article")

    assert meta.apparatus_carried == 5
    assert meta.folios_dropped == 2
    assert meta.references_carried == 0

    import zipfile
    with zipfile.ZipFile(out) as archive:
        name = next(n for n in archive.namelist() if n.endswith("book.xhtml"))
        document = archive.read(name).decode("utf-8")
    assert "ISSN: 2004-9331." in document, "the apparatus was deleted, not carried"
    # Nothing above the title outranks the title. A section label set larger
    # than the body is a heading by every geometric test, and would then be the
    # FIRST h1 in the document — which is what `_chapter_title_from_content`
    # reads if anyone runs Detect chapters on a converted paper.
    first_h1 = document.index("<h1")
    assert "THE SPINOZIST GOD" in document[first_h1:first_h1 + 200], \
        "a masthead block outranked the paper's own title"
    assert ">58<" not in document and ">59<" not in document
    assert document.count("data-libyx-verbatim") == 5


def test_a_book_keeps_its_page_numbers_and_pays_for_its_apparatus(tmp_path):
    """Gated on the mode the user chose. None of these rules is offered to a
    book: its own reference list and front matter are a chapter-level question
    that `chapter_is_non_translatable` already answers."""
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(build_pdf(book_pages(3)))
    blocks = masthead_paper() + [block("58")]
    book = ExtractedBook(blocks=blocks, typography=EMPTY_TYPOGRAPHY,
                         furniture=[], pages=2, stats={})
    meta = build_epub(pdf, book, tmp_path / "book.epub", mode="book")

    assert (meta.apparatus_carried, meta.folios_dropped) == (0, 0)
    import zipfile
    with zipfile.ZipFile(tmp_path / "book.epub") as archive:
        name = next(n for n in archive.namelist() if n.endswith("book.xhtml"))
        document = archive.read(name).decode("utf-8")
    assert ">58<" in document
    assert "data-libyx-verbatim" not in document


def test_a_book_conversion_never_even_asks(tmp_path, monkeypatch):
    """The guard that makes "book mode is unchanged" a fact rather than a diff.

    Every rule in this file is reached only through `mode == "article"` or the
    `hoist_masthead` flag. If a later change moves one of them into the shared
    path, a book starts losing its page numbers — silently, since a dropped
    folio looks like a folio that was never there.
    """
    import app.pdf_extract as extract

    def explode(*_args, **_kwargs):
        raise AssertionError("book mode reached a paper's rule")

    monkeypatch.setattr(extract, "_hoist_masthead", explode)
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(build_pdf(book_pages(6, heading_every=3)))
    book = extract.extract_book(pdf, with_images=False)
    assert book.blocks, "the fixture produced no blocks"
