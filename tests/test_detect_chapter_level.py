"""Two faults that made one book report "No obvious chapters found".

`A Proof of Incompleteness`, converted from PDF, has nine chapter titles set at 18pt and
found none of them. Both halves of Detect chapters failed, for unrelated
reasons, and either alone would have been survivable:

  * The deterministic rank takes the largest type size more than one heading
    shares. On this book that is the COVER — the author's name set over two
    lines in 82pt — and its two members are adjacent blocks, so the collapse
    inside `section_starts` left one start and the book was refused for
    proposing fewer than two. The title page then offers 40pt twice, opening a
    four-word section. 18pt, shared by ten headings, was never reached.
  * The AI fallback then raised `'str' object has no attribute 'get'` and threw
    every boundary away, because the model answered "list the chapters" with a
    list of chapter NAMES rather than a list of objects — which the schema asks
    for but does not enforce (`strict: False`).

Sizes below are the book's real ones.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.chapter_detect import resolve_boundaries  # noqa: E402
from app.pdf_epub import (  # noqa: E402
    accepted_book_sections,
    heading_levels,
    section_starts,
)
from app.pdf_extract import Block  # noqa: E402

BODY = 11.0
WORDS = " ".join(["word"] * 400)


def head(text: str, size: float, page: int = 0) -> Block:
    return Block(kind="heading", text=text, page=page, size=size)


def para(page: int = 0, text: str = WORDS) -> Block:
    return Block(kind="paragraph", text=text, page=page, size=BODY)


def a_book() -> list[Block]:
    """A cover in 82pt, a title page in 40pt, six chapters in 18pt."""
    blocks = [head("Naylor &", 82.0), head("Newbold", 82.0)]        # cover, adjacent
    blocks += [para(1)]
    blocks += [head("Ernest", 17.0, 3), head("Naylor", 40.0, 3),
               head("and", 17.0, 3), head("James R.", 17.0, 3),
               head("Newbold", 40.0, 3)]                           # title page
    for n, title in enumerate(["INTRODUCTION", "THE PROBLEM OF CONSISTENCY",
                               "ABSOLUTE PROOFS OF CONSISTENCY",
                               "THE IDEA OF MAPPING", "GÖDEL'S PROOFS",
                               "CONCLUDING REFLECTIONS"]):
        blocks += [head(title, 18.0, 10 + n * 10)]
        blocks += [para(10 + n * 10) for _ in range(3)]
    return blocks


# ── 1. The rank, and the cover that won it ──────────────────────────────────

def test_the_cover_is_the_largest_shared_size():
    """Not a fix — the fact the fix is about. 82pt IS shared by two headings."""
    assert heading_levels(a_book())[0] == 82.0


def test_the_top_level_alone_cannot_divide_the_book():
    """One start, which is what the book gate refused. Unchanged behaviour."""
    assert len(section_starts(a_book(), level=82.0)) < 2


def test_the_book_gate_reaches_the_level_that_does_divide_it():
    blocks = a_book()
    starts = accepted_book_sections(blocks)
    assert [blocks[i].text for i in starts] == [
        "INTRODUCTION", "THE PROBLEM OF CONSISTENCY",
        "ABSOLUTE PROOFS OF CONSISTENCY", "THE IDEA OF MAPPING",
        "GÖDEL'S PROOFS", "CONCLUDING REFLECTIONS"]


def test_the_title_page_level_is_refused_on_its_four_word_section():
    """40pt is reached before 18pt and must be rejected on its own merits —
    by the tiny-section threshold, not by anything new."""
    assert len(section_starts(a_book(), level=40.0)) == 2
    assert 18.0 in heading_levels(a_book())


def test_a_book_whose_top_level_works_is_decided_on_the_first_turn():
    """The safety argument: nothing that passes today can change, because the
    loop stops at the first level that passes and that is the level the single
    answer always used."""
    blocks = []
    for n, title in enumerate(["ONE", "TWO", "THREE"]):
        blocks += [head(title, 18.0, n * 10)]
        blocks += [para(n * 10) for _ in range(3)]
    assert heading_levels(blocks)[0] == 18.0
    assert accepted_book_sections(blocks) == section_starts(blocks)


def test_a_paper_is_never_offered_a_level():
    """`section_starts` still ranks on `max(shared)` when nothing asks
    otherwise — the four papers it was calibrated on say that is right."""
    blocks = a_book()
    assert section_starts(blocks) == section_starts(blocks, level=82.0)


# ── 2. The AI fallback, and the shape it could not survive ──────────────────

class _B:
    def __init__(self, index: int, text: str) -> None:
        self.index, self.text, self.bold = index, text, False


def _blocks() -> list[_B]:
    return [_B(0, "INTRODUCTION"), _B(1, "some prose"),
            _B(2, "GÖDEL'S PROOFS"), _B(3, "more prose")]


def test_a_bare_string_is_its_own_anchor():
    """The reported crash. A model asked to list the chapters may answer with
    the list of names, which is what the words asked for."""
    got = resolve_boundaries(["INTRODUCTION", "GÖDEL'S PROOFS"], _blocks(), [])
    assert [b.block_index for b in got] == [0, 2]


def test_one_unusable_entry_does_not_cost_the_others():
    got = resolve_boundaries(
        [{"anchor": "INTRODUCTION"}, 42, None, {"anchor": "GÖDEL'S PROOFS"}],
        _blocks(), [])
    assert [b.block_index for b in got] == [0, 2]


def test_a_chapters_value_that_is_not_a_list_yields_nothing_quietly():
    """Iterating a string would hand the loop one CHARACTER per turn — each a
    valid `str` anchor matching nothing, which is a silent nothing."""
    assert resolve_boundaries("INTRODUCTION", _blocks(), []) == []
    assert resolve_boundaries({"anchor": "INTRODUCTION"}, _blocks(), []) == []


def test_the_object_form_still_carries_title_and_kind():
    got = resolve_boundaries(
        [{"anchor": "INTRODUCTION", "title": "Introduction", "kind": "part"}],
        _blocks(), [])
    assert (got[0].title, got[0].kind) == ("Introduction", "part")


def test_a_bare_string_takes_its_title_from_the_block_it_matched():
    got = resolve_boundaries(["INTRODUCTION"], _blocks(), [])
    assert got[0].title == "INTRODUCTION"
    assert got[0].kind == "chapter"
