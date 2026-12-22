"""The two doors between Compare & Edit and the names & terms editor.

A term that drifted is noticed while reading the book side by side, and the
place to fix it is the glossary editor. Until these buttons existed the trip
either way went out through the Library and back in through an overflow menu.

Both doors can lose work, and in different ways — the reader holds paragraphs
that may not be committed yet, the editor holds a list that may not be saved —
so each test below names the loss it prevents rather than the button it checks.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX_HTML = (REPO / "index.html").read_text(encoding="utf-8")
STYLES = (REPO / "src/styles.css").read_text(encoding="utf-8")
EN = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))


def _listener(src: str, opener: str) -> str:
    """One `x.addEventListener("click", …)` block, braces balanced."""
    i = src.index(opener)
    j = src.index("{", i)
    depth, k = 0, j
    while k < len(src):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                break
        k += 1
    return src[j:k]


def _button_tag(html: str, button_id: str) -> str:
    m = re.search(r"<button[^>]*\bid=\"" + re.escape(button_id) + r"\"[^>]*>", html)
    assert m, f"#{button_id} is gone from index.html"
    return m.group(0)


def _key(dotted: str):
    """en.json is FLAT — the dots are part of the key, not a path into it."""
    assert dotted in EN, f"{dotted} is not in en.json"
    return EN[dotted]


def test_both_doors_exist_and_borrow_the_library_card_words():
    """Reusing the Library's own keys is what keeps these buttons out of the
    i18n debt: the strings are already translated into 42 languages, and the
    two ways into the same screen say the same thing on the way in."""
    assert 'id="compare-glossary-edit"' in INDEX_HTML
    assert 'id="glossary-edit-compare-btn"' in INDEX_HTML
    for k in ("library.action.edit_glossary", "library.action.write_glossary",
              "library.action.compare_versions"):
        assert isinstance(_key(k), str)
    assert 'data-i18n="library.action.compare_versions"' in INDEX_HTML, \
        "the editor's door invented a string instead of reusing the card's"
    assert 'data-i18n="library.action.edit_glossary"' in INDEX_HTML


def test_leaving_the_reader_flushes_what_was_typed():
    """THE data loss on this side: a paragraph typed a second ago is committed
    on a timer, so a button that navigates away without the guard leaves it
    behind — the same defect the export button was fixed for."""
    body = _listener(MAIN_TS, "compareGlossEditBtn?.addEventListener")
    assert "compareGuardExit()" in body, \
        "the glossary door leaves the reader without flushing unsaved paragraphs"
    assert "editGlossaryFromLibrary" in body


def test_the_reader_does_not_redraw_an_editor_that_is_already_open():
    """THE data loss on the other side: with the editor open underneath (it
    opened this dialog on top of itself), re-entering it re-reads glossary.json
    and repaints the screen — silently discarding every unsaved row. Closing is
    the way back, so the door returns early instead."""
    body = _listener(MAIN_TS, "compareGlossEditBtn?.addEventListener")
    assert 'kind === "glossary-review"' in body and "s.epubId === entry.epub_id" in body, \
        "the door re-enters the editor blindly and can repaint unsaved rows"
    assert body.index("compareDialog.close()") < body.index("editGlossaryFromLibrary"), \
        "the dialog must be gone before the screen behind it is replaced"


def test_the_editors_door_opens_over_the_screen_instead_of_leaving_it():
    """The editor keeps its unsaved list precisely because nothing navigates:
    the reader is a modal on top. A leave-guard here would be the tell that
    somebody changed that."""
    body = _listener(MAIN_TS, "glossaryEditCompareBtn.addEventListener")
    # `openBookViewer` and not `openCompareDialog` since session 301: a book with
    # one text goes to Proof & Fix and a book with two to Compare & Edit, and the
    # choice is made in one place so three callers cannot answer it three ways.
    assert "openBookViewer(entry)" in body
    assert "render(" not in body and "switchTab" not in body, \
        "the editor now navigates to Compare and drops the unsaved glossary"


def test_the_editors_door_is_gated_on_the_book_having_been_translated():
    """A book with no translation has nothing to put beside the original. The
    gate is the Library card's own list of statuses, at module scope so the
    third caller could not answer the question differently from the first two."""
    assert re.search(r"^const CHAPTERS_HIDDEN = new Set", MAIN_TS, re.M), \
        "CHAPTERS_HIDDEN is back inside a function, where callers must copy it"
    assert MAIN_TS.count("CHAPTERS_HIDDEN = new Set") == 1, "the gate has been copied"
    body = _listener(MAIN_TS, "async function resolveGlossaryEditorCompare")
    assert "CHAPTERS_HIDDEN.has(entry.status)" in body, \
        "the editor offers Compare on books that were never run"
    assert 's.kind !== "glossary-review" || s.epubId !== epubId' in body, \
        "a lookup landing after the screen moved on can hand this book's door " \
        "to the next book"
    assert "glossaryEditCompareBtn.hidden = !glossaryEditorCompareEntry" in MAIN_TS, \
        "a re-render of the editor can now resurrect the button on a book " \
        "with nothing to compare"


def test_the_library_lookup_does_not_overwrite_the_shelf_behind_its_back():
    """`_libraryBooks` is what the shelf renders from. Replacing it from a
    lookup while the Library tab is drawn leaves a DOM that no longer matches
    the array it came from."""
    body = _listener(MAIN_TS, "async function libraryEntryById")
    assert "_libraryBooks =" not in body, \
        "the lookup writes back into the shelf's cache"
    assert "list_library" in body


def test_the_new_control_keeps_the_toolbars_one_set_of_metrics():
    """D-412: Find…/Export…/Build EPUB… were unified to one height, one radius
    and one type size. A button added to that row with `btn-gear`'s own metrics
    puts the row back to reading as parts."""
    m = re.search(r"((?:\.[\w-]+,\s*)+\.compare-build) \{", STYLES)
    assert m and ".compare-glossedit" in m.group(1), \
        "the glossary door is not in the toolbar's shared metrics rule"
    assert 'class="btn-gear compare-glossedit"' in INDEX_HTML


def test_back_keeps_its_end_of_the_editors_action_bar():
    """The bar is `space-between`. A second loose child parks itself in the
    middle of it, reading as belonging to neither end."""
    assert 'class="glossary-edit-actions-left"' in INDEX_HTML
    assert ".glossary-edit-actions-left" in STYLES
    left = INDEX_HTML[INDEX_HTML.index('class="glossary-edit-actions-left"'):][:900]
    assert 'id="glossary-edit-back-btn"' in left and 'id="glossary-edit-compare-btn"' in left
