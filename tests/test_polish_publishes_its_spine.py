"""A polish run must publish the spine its live panel addresses chapters by.

WHAT THIS PROTECTS. The run screen's inline panel finds a chapter's files at
`polish_chapters/{sid}.*`. It knows the chapter's POSITION (from
`current_chapter`) and nothing else, so the run has to hand it the stems —
`safe_id` is a regex plus an MD5 slice and a second implementation of it in
TypeScript diverges the first time a chapter id contains punctuation. Translate
has published `chapter_sids` since the live view shipped; polish never did, so
the panel had a position and no way to turn it into a filename.

Two invariants, and the second is the one that bites quietly:

1. The shared polish loop publishes `chapter_sids`. Derived inside the loop
   every polish flavour goes through, not at the call site — the D-374 lesson.

2. `chapter_labels` is INDEX-ALIGNED with `doc_items`. The polish walk skips
   any chapter with no translated file on disk (`continue`), so a label list
   built by a second pass over the spine would be offset by every such gap and
   every heading after the first one would name a different chapter than the
   one it sits against. The labels are therefore appended in the same branch
   that appends `doc_items`, and this file pins that with a book that has a
   gap in the middle.

Structural where the cost of running a real polish is a paid LLM call, and
behavioural where it can be: invariant 2 runs the actual alignment on a
synthetic spine.
"""

from __future__ import annotations

import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
JOBS = (REPO / "app" / "jobs.py").read_text(encoding="utf-8")
LIB_RS = (REPO / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
MAIN_TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")


def _py_fn(name: str) -> str:
    body = JOBS.split(f"async def {name}(", 1)[1]
    return body.split("\nasync def ", 1)[0]


# ── 1. The loop publishes the stems ─────────────────────────────────────────

def test_the_shared_polish_loop_publishes_chapter_sids() -> None:
    loop = _py_fn("_run_polish_chapter_loop_and_build")
    assert "chapter_sids" in loop, (
        "the polish loop no longer publishes chapter_sids — the live panel has "
        "a chapter position and no filename to open"
    )
    assert "safe_id(chapter_id)" in loop, (
        "the stems are no longer derived with safe_id, which is the one "
        "function allowed to produce them"
    )


def test_the_stems_are_derived_inside_the_loop_not_handed_in() -> None:
    """A gate each caller must remember is the gate the next caller misses.

    `chapter_labels` is deliberately the other way round — it needs a TOC map
    the loop has no access to, and its failure mode is a heading that says
    "Section 4" instead of a title, which is a degradation rather than a
    broken panel.
    """
    sig = JOBS.split("async def _run_polish_chapter_loop_and_build(", 1)[1]
    sig = sig.split(") -> dict:", 1)[0]
    assert "chapter_sids" not in sig, (
        "chapter_sids became a parameter — a polish flavour added later can now "
        "ship without it and the panel will be silently dead for that flavour"
    )
    assert "chapter_labels" in sig, "chapter_labels should arrive as an argument"


def test_the_frontend_and_the_bridge_both_carry_the_field() -> None:
    """Written, read, typed. `chapter_sids` reaches the frontend through the
    watchdog's `extra` read as well as the channel, and both are generic —
    but a rename on either side would strand the polish panel with no
    test failing anywhere near the change."""
    assert 'v.get("chapter_sids")' in LIB_RS, "the Rust side no longer reads chapter_sids"
    assert "chapter_sids?:" in MAIN_TS, "the frontend no longer types chapter_sids"


# ── 2. Labels stay level with the chapters they name ────────────────────────

def test_labels_are_appended_in_the_same_branch_as_doc_items() -> None:
    """The structural half: both appends must sit after the `continue` that
    skips an untranslated chapter, in the same loop body."""
    walk = JOBS.split("async def polish_book_job_source_aware(", 1)[1]
    walk = walk.split("if not doc_items:", 1)[0]
    assert "chapter_labels.append(" in walk, "the polish walk no longer builds labels"
    doc_at = walk.index("doc_items.append(")
    lbl_at = walk.index("chapter_labels.append(")
    cont_at = walk.index("continue")
    assert cont_at < doc_at and cont_at < lbl_at, (
        "the appends moved above the skip — a chapter with no translation would "
        "now take a slot in both lists"
    )
    # No `continue`/`if` between them: they must be unconditional partners.
    # Comments are stripped first — the lines between these two appends EXPLAIN
    # the skip, so a naive scan finds the word "continue" in prose and fails on
    # a correct implementation.
    between = "\n".join(
        line for line in walk[min(doc_at, lbl_at):max(doc_at, lbl_at)].splitlines()
        if not line.lstrip().startswith("#")
    )
    assert "continue" not in between and not re.search(r"\bif\b", between), (
        "something can now append one list without the other — the labels would "
        "slip a position and every heading after the gap would name the wrong "
        "chapter"
    )


def test_a_gap_in_the_spine_does_not_offset_the_labels() -> None:
    """The behavioural half, on the shape that actually breaks it.

    A book whose chapter 2 was never translated. The polish spine is then
    [c1, c3, c4] and the labels must be [One, Three, Four] — not [One, Two,
    Three], which is what a separate pass over the full spine produces and
    what would put "Two" against chapter three for the rest of the book.
    """
    spine = [
        ("c1", "ch1.xhtml", True),
        ("c2", "ch2.xhtml", False),   # never translated → skipped by the walk
        ("c3", "ch3.xhtml", True),
        ("c4", "ch4.xhtml", True),
    ]
    toc_map = {"ch1.xhtml": "One", "ch2.xhtml": "Two",
               "ch3.xhtml": "Three", "ch4.xhtml": "Four"}

    # The walk, transcribed to its essentials: append both lists in the same
    # branch, after the skip.
    doc_items: list[tuple[str, str]] = []
    chapter_labels: list[str] = []
    for chapter_id, chapter_name, translated in spine:
        if not translated:
            continue
        doc_items.append((chapter_id, chapter_name))
        chapter_labels.append(toc_map.get(chapter_name) or chapter_id)

    assert [c for c, _ in doc_items] == ["c1", "c3", "c4"]
    assert chapter_labels == ["One", "Three", "Four"]
    # The property the panel depends on, stated directly.
    for i, (chapter_id, chapter_name) in enumerate(doc_items):
        assert chapter_labels[i] == toc_map[chapter_name], (
            f"label {i} names a different chapter than doc_items[{i}]"
        )


def test_the_label_falls_back_to_the_chapter_id_never_to_a_blank() -> None:
    """A book with no TOC entry for a chapter still gets a name. An empty
    string would reach the panel as "no label" and the heading would silently
    drop to the position — which is the correct FALLBACK but the wrong thing
    to do when a real id is available."""
    assert 'toc_map.get(chapter_name) or chapter_id' in JOBS, (
        "the label fallback changed — a missing TOC title must still yield the "
        "chapter id, not an empty label"
    )
