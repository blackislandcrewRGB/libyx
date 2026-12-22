"""Three editor guards: unsaved changes, the filter, and duplicates.

All three share one invariant, and it is the reason this file exists:
`collectEditedGlossary` reads EVERY matching input under `#glossary-edit-body`.
So anything that makes an entry invisible must hide it, never detach it. The tab
panels were the first size of this trap, D-279's rare-tail the size before that
(it had to become a `<details>` rather than a filter for exactly this reason),
and the filter added here is the third. A filter implemented with `.remove()`
would delete every entry the user filtered out, at save, silently.

The duplicate handling is asymmetric on purpose, and only measurement showed
why. Of the 69 duplicate NAMES in the 67-book library, 68 are byte-identical —
removing the extras loses nothing. Of the 23 duplicate TERMS, **not one** is
identical: each pair carries a different description, written by two extraction
passes ("Via negativa" has two). Auto-merging those would throw away a
description the user has never seen, so terms are marked and left alone.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src/styles.css").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    head = f"function {name}("
    assert head in MAIN, f"{name} not found"
    return MAIN.split(head, 1)[1].split("\n}\n", 1)[0]


# ─── E3: unsaved changes ────────────────────────────────────────────────────

def test_back_asks_before_discarding():
    """Back is the one exit that does not save."""
    handler = MAIN.split('glossaryEditBackBtn.addEventListener("click"', 1)[1] \
                  .split("glossaryEditSaveBtn.addEventListener", 1)[0]
    assert "confirmLeaveGlossaryEditor()" in handler
    # and it must bail out on "no", not fall through to leaving anyway
    assert re.search(r"if \(!\(await confirmLeaveGlossaryEditor\(\)\)\) return;",
                     handler), "the confirm's answer is not acted on"


def test_the_baseline_comes_from_the_save_path_not_from_disk():
    """`collectEditedGlossary` normalises — blank rows are dropped, "auto"
    becomes null. A baseline read from the loaded dict would differ from the
    first collect and report every glossary as dirty the moment it opened."""
    assert "JSON.stringify(collectEditedGlossary())" in _fn("markGlossaryEditorClean")
    assert "JSON.stringify(collectEditedGlossary())" in _fn("glossaryEditorIsDirty")


def test_opening_and_saving_both_reset_the_baseline():
    """Open → clean. Save → clean again, or Back after a save would still warn."""
    assert "markGlossaryEditorClean();" in _fn("enterGlossaryReview")
    assert "markGlossaryEditorClean();" in _fn("saveEditedGlossary")


def test_a_failed_guard_never_traps_the_user():
    """A guard that throws must let you leave, not lock you in the view."""
    assert "return false;" in _fn("glossaryEditorIsDirty")
    leave = _fn("confirmLeaveGlossaryEditor")
    assert "catch" in leave and "return true;" in leave


def test_the_confirm_cannot_stack():
    """D-211: the confirm is awaited while the editor is still open, so further
    Back clicks would pile up identical dialogs."""
    assert "glossaryLeaveConfirmPending" in _fn("confirmLeaveGlossaryEditor")


# ─── E4: the filter ─────────────────────────────────────────────────────────

def test_the_filter_hides_and_never_removes():
    """The trap. Filtered-out rows stay in the DOM or they are gone at save."""
    body = _fn("buildEditorFilter")
    assert "classList.toggle(\"ge-filtered-out\"" in body
    for banned in (".remove()", "removeChild", "innerHTML", "replaceChildren"):
        assert banned not in body, \
            f"the filter uses {banned} — filtered-out entries would be deleted on save"
    assert ".ge-filtered-out" in CSS, "no rule actually hides a filtered-out row"


def test_the_filter_does_not_fight_the_folded_tail():
    """Two independent reasons to be invisible. Using [hidden] here would
    collide with the rare-tail's own show/hide, so it uses a class — and it
    opens the tail when a match is inside it, or a list with results reads as
    having none."""
    body = _fn("buildEditorFilter")
    assert "d.open = true" in body, "a match inside the folded tail stays hidden"
    assert "row.hidden" not in body


def test_all_three_long_lists_have_one():
    """Names, terms and phrases are the lists that get long; measured p90 is
    279 inputs and the widest book is 1 697."""
    render = _fn("renderGlossaryEditor")
    assert render.count("buildEditorFilter(") == 2, "names and terms both need one"
    assert "buildEditorFilter(" in _fn("renderIdiomSection")


# ─── E6: duplicates ─────────────────────────────────────────────────────────

def test_duplicates_are_marked_in_both_lists():
    render = _fn("renderGlossaryEditor")
    assert "dupNames" in render and "dupTerms" in render
    assert render.count("markDuplicate(") == 2
    assert ".ge-dup" in CSS, "duplicates are marked with a class nothing styles"


def test_terms_are_never_auto_merged():
    """NOT ONE of the 23 duplicate terms in the library is identical — every
    pair carries a different description. A button that removed the extras
    would discard a description the user never saw."""
    render = _fn("renderGlossaryEditor")
    # the dedupe button exists for names...
    assert 'id = "ge-dedupe-names-btn"' in render
    # ...and there is no sibling for terms
    assert "dedupe-terms" not in MAIN and "ge-dedupe-terms-btn" not in MAIN
    # instead the terms list explains why they are still there
    assert 'id = "ge-dup-terms-note"' in render


def test_the_name_dedupe_keeps_entries_that_differ_in_case():
    """68 of the 69 duplicate names are byte-identical; the one that is not
    (`TI` vs `Ti`) may be two different things. The button compares the exact
    string, not a lowercased key, so it can never be the reason a real entry
    disappears."""
    render = _fn("renderGlossaryEditor")
    click = render.split('id = "ge-dedupe-names-btn"', 1)[1].split("namesSec.appendChild(dedupe)", 1)[0]
    assert "const exact = inp.value.trim();" in click
    assert "toLowerCase()" not in click, \
        "the dedupe folds case — it would silently merge two distinct spellings"


def test_the_button_promises_what_it_will_actually_remove():
    """Caught by clicking it: sized off the case-folded set, the button said
    "Remove 3 duplicate names" and then removed two — because the pair it
    counted (`TI`/`Ti`) is the pair it deliberately refuses to touch. The mark
    and the offer answer different questions."""
    render = _fn("renderGlossaryEditor")
    assert "exactDupCount" in render
    assert 'removeNames", { count: exactDupCount }' in render
    assert 'removeNames", { count: dupNames.size }' not in render, \
        "the button is sized off the case-folded set again"


def test_the_dedupe_covers_the_folded_tail():
    """A duplicate whose twin sits behind the collapsed <details> is still a
    duplicate; scoping the sweep to the visible wrap would miss it."""
    render = _fn("renderGlossaryEditor")
    click = render.split('id = "ge-dedupe-names-btn"', 1)[1].split("namesSec.appendChild(dedupe)", 1)[0]
    assert "namesPanel.querySelectorAll" in click, \
        "the dedupe sweep is scoped narrower than the whole names panel"


# ─── strings ────────────────────────────────────────────────────────────────

def test_every_new_string_exists():
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    used = set(re.findall(
        r't\("(glossaryEdit\.(?:leave|filter|dup)[A-Za-z.]*)"', MAIN))
    assert len(used) >= 7, f"only {len(used)} referenced"
    for k in sorted(used):
        assert k in en or f"{k}_other" in en, f"missing en.json key: {k}"
