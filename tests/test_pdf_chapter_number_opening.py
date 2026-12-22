"""A chapter that opens on its NUMBER opens there, not at its title.

WHAT THIS PROTECTS. A printed book commonly sets the chapter number above the
chapter's name, in the largest type on the page. A numeral is not a heading —
`_looks_like_heading` refuses a block with no letters in it, because a folio, a
page number and a rule of dots meet every other test a heading has — so it
arrives as an ordinary paragraph standing immediately above the title. The cut
is made AT the title, and the numeral is therefore left as the last paragraph of
the chapter BEFORE: Marlow's *Rule by Many* ended its Democracy chapter on a
paragraph reading "2", eleven times over, once per chapter.

Two answers are wanted from one place and they are different answers. Where the
chapter OPENS is the numeral. What the chapter is CALLED is the title. Marking
the numeral `<h1>` would give the second answer away — `epub._extract_title`
takes the first `<h1>`/`<h2>`/`<h3>` of a document, so every chapter in the
library and the reading view would be listed as "2", "3", "4". So the numeral
takes the mark and keeps its own tag, the title keeps the `<h1>`, and
`chapter_detect.ranked_heading_boundaries` — which says in its own docstring
that it reads the mark and not the rank — takes the title from the block below.

Three things a later change could quietly undo, each pinned below:

  1. THE GATE IS UNTOUCHED. `chapter_openings` runs AFTER
     `accepted_book_sections` has decided. It may move a boundary; it may not
     create, drop or veto one, and it is never asked about a paper.
  2. THE TITLE SURVIVES THE MARK. A boundary whose own text has no letters is
     titled from the block below it — the same thing `heuristic_boundaries` does
     for the same shape.
  3. FOUR THINGS MAKE A CHAPTER NUMBER. Directly above the title, on the same
     page, nothing but digits, and set no smaller than the title. Drop the last
     one and a stray folio starts opening chapters.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chapter_detect import Block as DetectBlock  # noqa: E402
from app.chapter_detect import ranked_heading_boundaries  # noqa: E402
from app.pdf_epub import (  # noqa: E402
    accepted_book_sections,
    blocks_to_xhtml,
    chapter_openings,
)
from app.pdf_extract import Block  # noqa: E402


def _chapter(number: str, title: str, words: int = 3000, *,
             page: int = 0, number_size: float = 22.0,
             title_size: float = 18.0) -> list[Block]:
    """A chapter printed the way Marlow's is: number, name, then the text."""
    return [Block("paragraph", number, page, size=number_size),
            Block("heading", title, page, size=title_size),
            Block("paragraph", " ".join(["word"] * words), page, size=10.5)]


def _book() -> list[Block]:
    out: list[Block] = []
    for i, title in enumerate(["For Stability", "Against Stability",
                               "For Virtue", "Against Virtue"], start=1):
        out.extend(_chapter(str(i), title, page=i))
    return out


# ── where a chapter opens ───────────────────────────────────────────────────

def test_the_opening_is_the_numeral_above_the_title():
    blocks = _book()
    starts = accepted_book_sections(blocks)
    assert [blocks[i].text for i in starts] == \
        ["For Stability", "Against Stability", "For Virtue", "Against Virtue"]
    assert chapter_openings(blocks, starts) == [i - 1 for i in starts]
    assert [blocks[i].text for i in chapter_openings(blocks, starts)] == \
        ["1", "2", "3", "4"]


def test_a_title_with_no_numeral_over_it_opens_at_itself():
    blocks = [Block("heading", "Contents", 0, size=18.0),
              Block("paragraph", " ".join(["word"] * 3000), 0, size=10.5),
              *_chapter("1", "For Stability", page=1)]
    starts = accepted_book_sections(blocks)
    openings = chapter_openings(blocks, starts)
    assert blocks[openings[0]].text == "Contents"
    assert blocks[openings[1]].text == "1"


def test_a_folio_is_not_a_chapter_number():
    """Set at the body's size, which is what separates a page number that
    survived from a chapter number printed in display type."""
    blocks = _book()
    blocks[6] = Block("paragraph", "3", 3, size=10.5)
    starts = accepted_book_sections(blocks)
    assert chapter_openings(blocks, starts)[2] == starts[2]


def test_a_numeral_on_the_page_before_is_not_this_chapter_s():
    blocks = _book()
    blocks[6] = Block("paragraph", "3", 2, size=22.0)
    starts = accepted_book_sections(blocks)
    assert chapter_openings(blocks, starts)[2] == starts[2]


def test_a_number_with_a_word_on_it_is_a_title_and_stays_one():
    blocks = _book()
    blocks[6] = Block("paragraph", "Chapter 3", 3, size=22.0)
    starts = accepted_book_sections(blocks)
    assert chapter_openings(blocks, starts)[2] == starts[2]


def test_the_gate_still_decides_and_this_never_adds_a_boundary():
    blocks = _book()
    starts = accepted_book_sections(blocks)
    assert len(chapter_openings(blocks, starts)) == len(starts)


# ── what the markup then says ───────────────────────────────────────────────

def _markup(blocks: list[Block]) -> str:
    starts = accepted_book_sections(blocks)
    return blocks_to_xhtml(blocks, "Democracy",
                           chapter_starts=frozenset(starts),
                           chapter_marks=frozenset(
                               chapter_openings(blocks, starts)))


def test_the_numeral_carries_the_mark_and_the_title_carries_the_rank():
    xml = _markup(_book())
    assert '<p data-libyx-chapter="typography">1</p>' in xml
    assert "<h1>For Stability</h1>" in xml
    assert 'data-libyx-chapter="typography">For Stability' not in xml


def test_without_the_second_set_the_markup_is_exactly_what_it_always_was():
    blocks = _book()
    starts = frozenset(accepted_book_sections(blocks))
    assert blocks_to_xhtml(blocks, "Democracy", chapter_starts=starts) == \
        blocks_to_xhtml(blocks, "Democracy", chapter_starts=starts,
                        chapter_marks=starts)


def test_no_word_moves():
    blocks = _book()
    xml = _markup(blocks)
    for block in blocks:
        assert block.text in xml


# ── and what the detector reads back ────────────────────────────────────────

def _detect(xml: str) -> list:
    import re
    body = xml.split("<body>", 1)[1].rsplit("</body>", 1)[0]
    rows = re.findall(r"<(\w+)([^>]*)>(.*?)</\1>", body, flags=re.S)
    return ranked_heading_boundaries([
        DetectBlock(index=i, doc_id="book", text=text, bold=False, tag=tag,
                    chapter_mark="data-libyx-chapter" in attrs)
        for i, (tag, attrs, text) in enumerate(rows)])


def test_the_boundary_is_the_numeral_and_the_title_is_the_name():
    bounds = _detect(_markup(_book()))
    assert [b.anchor for b in bounds] == ["1", "2", "3", "4"]
    assert [b.title for b in bounds] == \
        ["For Stability", "Against Stability", "For Virtue", "Against Virtue"]


def test_a_marked_title_still_titles_itself():
    blocks = [Block("heading", f"Chapter {i}", i, size=18.0)
              for i in range(1, 5)]
    bounds = ranked_heading_boundaries([
        DetectBlock(index=i, doc_id="book", text=b.text, bold=False, tag="h1",
                    chapter_mark=True)
        for i, b in enumerate(blocks)])
    assert [b.title for b in bounds] == \
        ["Chapter 1", "Chapter 2", "Chapter 3", "Chapter 4"]
