"""Which copy of a repeated heading `extract_candidates` keeps.

A book that prints a table of contents prints every chapter title there BEFORE
it prints it at the chapter's own opening. Keeping the first copy — which is
what the dedup did — hands the model nothing but the contents list, and every
boundary it returns lands inside it: 41 chapters of one line each and one
holding the whole book.

The rule measured into place: keep the first copy FOLLOWED BY PROSE, because a
contents-list line is followed by another contents-list line while a real
opening is followed by its chapter. See
docs/PDF_CONTENTS_LIST_INVESTIGATION.md — 11 of 49 corpus monoliths print a
shadowing contents list, and the A/B moves 454 of 8 207 candidates while adding
and dropping none.
"""
from __future__ import annotations

from app.chapter_detect import Block, extract_candidates, heuristic_boundaries

PROSE = ("The harbour is draughty, crowded, badly lit and hard to leave, and "
         "to sweep it properly takes as long as to sweep the shore itself, which "
         "is the whole difficulty this chapter sets out to describe at length.")


def _b(index: int, text: str, *, tag: str = "p", bold: bool = False) -> Block:
    return Block(index=index, doc_id="book", text=text, tag=tag, bold=bold)


def _contents_then_body() -> list[Block]:
    """The reported book's shape, in miniature: a printed contents list whose
    every line is printed again at its own chapter."""
    titles = ["LIGHT A LAMP", "COUNT YOUR BOATS", "CLOSE THE GATE"]
    blocks = [_b(0, "CONTENTS", tag="h2")]
    blocks += [_b(i + 1, t) for i, t in enumerate(titles)]      # 1, 2, 3
    at = 4
    for t in titles:                                            # 4.. the body
        blocks.append(_b(at, t, tag="h2"))
        blocks.append(_b(at + 1, PROSE))
        blocks.append(_b(at + 2, PROSE))
        at += 3
    return blocks


def _by_text(blocks) -> dict[str, int]:
    return {c.text: c.block_index for c in extract_candidates(blocks)}


# ── 1. The failure this exists to stop ──────────────────────────────────────

def test_a_chapter_title_is_found_at_its_chapter_not_in_the_contents_list():
    kept = _by_text(_contents_then_body())
    assert kept["LIGHT A LAMP"] == 4
    assert kept["COUNT YOUR BOATS"] == 7
    assert kept["CLOSE THE GATE"] == 10


def test_the_contents_list_copies_are_the_ones_left_behind():
    """Blocks 1-3 are the printed list. Not one of them may survive as the
    place a chapter opens, or the chapter is one line long."""
    kept = set(_by_text(_contents_then_body()).values())
    assert not (kept & {1, 2, 3})


def test_a_chapter_opening_on_its_numeral_still_counts_as_followed_by_prose():
    """`PART I` → `1` → `Some Background` is the studio handbook's shape. It
    works because `_heading_like` rejects a bare number — pinned here, because
    without it the real opening looks like another contents-list line."""
    blocks = [
        _b(0, "PART I Mixing Techniques", tag="h2"),   # the contents list
        _b(1, "Chapter 1 Some Background"),
        _b(2, "PART I Mixing Techniques", tag="h1"),   # the real opening
        _b(3, "1"),
        _b(4, "Some Background", tag="h1"),
        _b(5, PROSE),
    ]
    assert _by_text(blocks)["PART I Mixing Techniques"] == 2


# ── 2. What must NOT change ─────────────────────────────────────────────────

def test_a_running_header_still_collapses_to_one_candidate():
    """The reason the dedup exists. A header printed on every page must not be
    offered as a chapter opening once per page — whichever copy is kept."""
    blocks = []
    for page in range(6):
        blocks.append(_b(page * 2, "PART ONE MIND"))
        blocks.append(_b(page * 2 + 1, PROSE))
    cands = [c for c in extract_candidates(blocks) if c.text == "PART ONE MIND"]
    assert len(cands) == 1


def test_a_title_no_copy_of_which_opens_a_chapter_keeps_the_first():
    """The fallback, and it is what keeps the rule from ever DROPPING a
    candidate: a heading every copy of which is followed by another heading
    comes out exactly where it did before."""
    blocks = [
        _b(0, "APPENDICES", tag="h2"),
        _b(1, "TABLES", tag="h2"),
        _b(2, "APPENDICES", tag="h2"),
        _b(3, "FIGURES", tag="h2"),
    ]
    assert _by_text(blocks)["APPENDICES"] == 0


def test_a_title_printed_once_does_not_move():
    blocks = [_b(0, "LIGHT A LAMP", tag="h2"), _b(1, PROSE)]
    assert _by_text(blocks)["LIGHT A LAMP"] == 0


def test_the_rule_never_adds_or_drops_a_candidate():
    """The corpus assertion, in miniature: the set of candidate TEXTS is a
    property of the book, and only the index each one carries may move."""
    blocks = _contents_then_body()
    texts = [c.text for c in extract_candidates(blocks)]
    assert sorted(texts) == sorted(set(texts)), "one candidate per text"
    heading_texts = {b.text for b in blocks if b.text in
                     {"LIGHT A LAMP", "COUNT YOUR BOATS", "CLOSE THE GATE"}}
    assert heading_texts <= set(texts)


# ── 3. The order everything downstream assumes ──────────────────────────────

def test_candidates_come_out_in_ascending_block_order():
    """The old walk got this for free by keeping the index it was standing on.
    `heuristic_boundaries` emits in candidate order and `segment_word_counts`
    measures from one boundary to the next — hand those a list that goes
    30, 1139, 556 and the middle chapter comes out negative."""
    indexes = [c.block_index for c in extract_candidates(_contents_then_body())]
    assert indexes == sorted(indexes)


def test_the_free_guess_stays_in_order_too():
    """Same pin one layer up, because that is the surface a reader sees before
    any model call."""
    blocks = [
        _b(0, "CONTENTS", tag="h2"),
        _b(1, "PART ONE"), _b(2, "PART TWO"),
        _b(3, "PART TWO", tag="h1"), _b(4, PROSE),   # deliberately body-inverted
        _b(5, "PART ONE", tag="h1"), _b(6, PROSE),
    ]
    found = [b.block_index for b in heuristic_boundaries(extract_candidates(blocks))]
    assert found == sorted(found)


# ── 4. The candidate's own `next` describes where it ended up ───────────────

def test_the_follower_shown_to_the_model_is_the_kept_copys_follower():
    """`next` is in the payload the model classifies on. Reporting the contents
    list's follower for a body index would be evidence about a block that is no
    longer the candidate."""
    kept = {c.text: c for c in extract_candidates(_contents_then_body())}
    assert kept["LIGHT A LAMP"].next.startswith("The harbour is draughty")
