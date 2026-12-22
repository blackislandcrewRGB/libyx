"""A chapter selection survives the pause in the glossary editor.

A reader deselected every story of an anthology but one, was quoted about $1, and
paid about $6 for the whole book. The selection was dropped between the editor's
Translate button and the start payload
(docs/CHAPTER_SELECTION_LOST_INVESTIGATION.md):

`resumeTranslationFromEditor` re-keys the selection from the dropped file's path
to the book's new epub_id and renders with no path. That render assesses the book
again, by id, while `lastAssessedEpubId` still holds the path assessment's null,
and `runTranslatabilityCheck` read the mismatch as a switch to another book. It
cleared the selection and restored the persisted one. The glossary start never
persists one, so the map came back empty, and the save dialog in between made
sure the assessment always landed first.

Measured in the browser harness (`translate-review` scenario), one chapter of
twelve selected: before the fix the `start_translation` payload carried
`chapterOverrides: null`; after it, the seven deselected ids.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def _fn_body(src: str, signature: str) -> str:
    assert signature in src, f"{signature} is gone"
    return src.split(signature, 1)[1].split("\n}", 1)[0]


def _switch_branch(body: str) -> str:
    """The `if (...)` that clears the selection on a by-id assessment."""
    i = body.index("chapterOverrides.clear();")
    return body[body.rindex("if (", 0, i):i]


def test_a_selection_bound_to_this_book_is_not_cleared_by_its_own_assessment():
    body = _fn_body(_ts(), "async function runTranslatabilityCheck(")
    cond = _switch_branch(body)
    assert "prevAssessedEpubId !== source.epubId" in cond, cond
    assert "selectionIsThisBook" in cond, (
        "the clear runs on any epub_id mismatch again — the editor's resume "
        "assesses the same book by id after a path assessment, so the reader's "
        "chapter selection is wiped and the whole book is billed: " + cond
    )
    assert "chapterOverridesEpubId === source.epubId" in body, body


def test_the_resume_binds_the_selection_to_the_book_before_it_renders():
    """The guard above only works because the resume binds the selection first.
    If the bind moves after the render, the assessment finds nothing bound."""
    body = _fn_body(_ts(), "async function resumeTranslationFromEditor(")
    bind = body.index("chapterOverridesEpubId = epubId;")
    render = body.index('render({ kind: "file-picked", path: ""')
    assert bind < render, body


def test_a_library_continue_on_another_book_still_starts_from_its_own_selection():
    """The leak guard the clear exists for. A Library "Continue" unbinds the
    selection before it assesses, so another book's picks cannot pass as this
    book's and be sent with its run."""
    src = _ts()
    i = src.index("chapterOverridesEpubId = null;   // re-bound when the by-id assessment renders the picker")
    before = src[src.rindex("\n}", 0, i):i]
    assert "chapterOverrides.clear();" in before, before
