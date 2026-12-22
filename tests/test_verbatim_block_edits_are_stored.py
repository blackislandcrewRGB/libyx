"""An edit the reader can make must be stored, and one that was not must not be counted.

WHAT THIS PROTECTS. Two halves of one lie.

THE BACKEND HALF. `_save_chapter_edits_impl` anchors each incoming edit by TEXT
in "the partition that owns the file" (D-404) — but it asked
`_find_paragraphs(root)` for that partition, which subtracts every block marked
`data-libyx-verbatim`. An article-mode PDF import stamps the reference list, the
masthead, the DOI and the licence line with exactly that. The compare viewer has
no notion of the attribute and draws them as ordinary editable rows, so a reader
correcting a mangled reference sends an edit for a paragraph the save handler
cannot see. It lands in `unmatched` and is dropped.

That is the wrong partition for this question, and the codebase already says so
in `_find_paragraphs`' own docstring: a carry-verbatim block "is still a
paragraph the reader can SEE and point at", so a surface that addresses what the
reader is looking at "has to address the partition the reader is looking at, not
the partition the translator bills for". `app/source_edit.py` was given
`include_verbatim=True` for precisely that reason; the chapter-edit path never
got it. The block is physically in the chapter file and in the delivered EPUB,
so an edit to it is applicable — refusing it was an accident of reusing the
translator's billing partition, not a safety property.

`apply_edits_to_chapter` has to move with it. Edits are stored by INDEX into
this partition and applied by index into the same one, so changing one side
alone would make every edit after a verbatim block stale. Only books that
actually carry verbatim blocks see any index shift at all, and for those the
stored `was` guard turns a shifted index into a reported stale, never a
misapplied edit.

THE FRONTEND HALF, which survives the fix because `unmatched` has other causes
(a `was` that no longer matches because a later polish rewrote the paragraph).
`compareSaveChapterEdits`' comment claims it mirrors "what the backend actually
stored… read back rather than assumed", and then stores every entry of the
array it built locally. So a dropped edit kept its row mark and was counted by
both the "N paragraphs you rewrote" chip and the build dialog's "with N edits",
while the rebuilt EPUB did not contain it. The backend now reports which input
entries it accepted, and the frontend keeps only those.

HOW THIS WAS SETTLED. The sweep's procedure was to convert a paper in article
mode and correct a reference line. That needs a real PDF and a paid run, so the
equivalent state is constructed directly here: a chapter file carrying a
`data-libyx-verbatim="apparatus"` block, driven through the real
`_save_chapter_edits_impl` and the real `apply_edits_to_chapter`.
"""

from __future__ import annotations

import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")

CHAPTER = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>c</title></head>'
    "<body>"
    "<p>An ordinary translated paragraph.</p>"
    '<p data-libyx-verbatim="apparatus">Smith, J. (2019). A mangled refernce.</p>'
    "<p>Another ordinary translated paragraph.</p>"
    "</body></html>"
).encode("utf-8")

_FIXED = "Smith, J. (2019). A corrected reference."


@pytest.fixture()
def book(tmp_path):
    """A book folder with one chapter that carries an apparatus block."""
    from app.storage import BookPaths, safe_id

    root = tmp_path / "bk"
    root.mkdir()
    paths = BookPaths(epub_id="bk", root=root)
    paths.chapters.mkdir(parents=True, exist_ok=True)
    (paths.chapters / f"{safe_id('ch1')}.xhtml").write_bytes(CHAPTER)
    return paths


def _save(paths, blocks):
    """The real anchoring function, shared by the single-chapter save and
    find-and-replace — so both entry points are covered by testing it."""
    from cli.sidecar import _resolve_and_save_chapter

    return _resolve_and_save_chapter(paths, "translate", "ch1", blocks)


# ── the backend half ────────────────────────────────────────────────────────

def test_an_edit_to_an_apparatus_block_is_stored(book):
    res = _save(book, [{"was": "Smith, J. (2019). A mangled refernce.",
                  "html": _FIXED, "occurrence": 0}])
    assert res["ok"] is True
    assert res["unmatched"] == [], (
        "the reader corrected a paragraph the viewer drew as editable and the "
        "save handler could not see it"
    )
    assert res["blocks"] == 1


def test_the_stored_edit_reaches_the_rebuilt_chapter(book):
    from app.rebuild import (EditReport, apply_edits_to_chapter,
                             load_chapter_edits)
    from app.storage import safe_id

    _save(book, [{"was": "Smith, J. (2019). A mangled refernce.",
            "html": _FIXED, "occurrence": 0}])
    edits = load_chapter_edits(book, "translate", safe_id("ch1"))
    report = EditReport()
    out = apply_edits_to_chapter(CHAPTER, edits, chapter_label="ch1",
                                 report=report)
    assert report.applied == 1, (
        f"stored but not applied — stale={report.stale} "
        f"detail={report.stale_detail}"
    )
    assert _FIXED in out.decode("utf-8")


def test_an_ordinary_block_after_a_verbatim_one_still_lands_right(book):
    """The index-shift check. Both sides must use the same partition."""
    from app.rebuild import (EditReport, apply_edits_to_chapter,
                             load_chapter_edits)
    from app.storage import safe_id

    _save(book, [{"was": "Another ordinary translated paragraph.",
            "html": "The last paragraph, rewritten.", "occurrence": 0}])
    edits = load_chapter_edits(book, "translate", safe_id("ch1"))
    report = EditReport()
    out = apply_edits_to_chapter(CHAPTER, edits, chapter_label="ch1",
                                 report=report).decode("utf-8")
    assert report.applied == 1 and report.stale == 0
    assert "The last paragraph, rewritten." in out
    assert "A mangled refernce." in out, "it edited the wrong paragraph"


def test_a_genuinely_absent_paragraph_is_still_reported_unmatched(book):
    """The guard must not have become 'accept everything'."""
    res = _save(book, [{"was": "No paragraph in this chapter says this.",
                  "html": "x", "occurrence": 0}])
    assert res["blocks"] == 0
    assert len(res["unmatched"]) == 1


# ── the frontend half ───────────────────────────────────────────────────────

def test_the_backend_reports_which_entries_it_accepted(book):
    """A list of `was` prefixes cannot be mapped back; positions can."""
    res = _save(book, [
        {"was": "An ordinary translated paragraph.", "html": "a",
         "occurrence": 0},
        {"was": "Nothing matches this one.", "html": "b", "occurrence": 0},
    ])
    assert res["accepted"] == [0], (
        "the frontend needs to know WHICH of the edits it sent were kept, by "
        "position — the unmatched list carries truncated text and cannot be "
        "matched back to an entry"
    )


def test_the_frontend_records_only_what_came_back_accepted():
    start = TS.index("async function compareSaveChapterEdits(")
    fn = TS[start: TS.index("\n}\n", start)]
    assert "accepted" in fn, (
        "compareSaveChapterEdits still mirrors the array it built locally — its own "
        "comment says it reads back what the backend stored, and it does not"
    )
    mirror = fn[fn.index("const stored"):]
    assert "accepted" in mirror[:400], (
        "the accepted set must gate the mirror itself, not merely be read"
    )
