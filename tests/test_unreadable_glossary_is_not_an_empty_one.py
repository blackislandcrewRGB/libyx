"""A glossary that could not be READ must never look like a book that has none.

WHAT THIS PROTECTS. `enterGlossaryReview` asked the backend for the glossary
and, on any failure at all, seeded the editor with
`{ names: [], terms: [], schema_version: "2.0" }` and drew the table. A
permissions error, a partial write, an I/O blip — all of them rendered as a
book whose extraction found nothing.

That is a destructive shape, not just a confusing one. The screen is an editor;
the natural next action on an empty editor is to add an entry and press Save,
and Save writes the whole document. So a transient read failure invited the
user to replace a glossary they paid to extract with an empty one.

The sweep found the correct pattern already in the same file:
`openGlossaryPeek` separates "no glossary on disk" from "could not load" on an
os-error-2 heuristic. This pins that the editor uses THE SAME discrimination —
one helper, called from both, so the two cannot drift — and that the unreadable
state gets its own treatment rather than the absent one.

The treatment is the point. `keychain.rs` took the same lesson for an
unparseable key store: sameness with "absent" is what invites the destructive
save, so the unreadable state has to be visibly different AND has to close the
door. Blocking the save is the load-bearing half; the message only explains it.
"""

from __future__ import annotations

import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(
    encoding="utf-8"))


def _fn(header: str, end: str = "\n}\n") -> str:
    start = TS.index(header)
    return TS[start: TS.index(end, start)]


# ── one discrimination, not two ─────────────────────────────────────────────

def test_the_absence_heuristic_has_exactly_one_definition():
    """A second copy would drift, and the drift is silent on both screens."""
    assert TS.count('os error 2') == 1, (
        "the 'is this file merely absent' test is written more than once — "
        "put it in one helper and call it from both readers"
    )


def test_the_peek_uses_the_shared_helper():
    fn = _fn("async function openGlossaryPeek(")
    assert "glossaryErrorIsAbsence(" in fn


def test_the_editor_uses_the_shared_helper():
    fn = _fn("async function enterGlossaryReview(")
    assert "glossaryErrorIsAbsence(" in fn, (
        "the editor still treats every read failure as 'this book has no "
        "glossary' — which is the empty table the user then saves"
    )


# ── the unreadable state is its own state ───────────────────────────────────

def test_an_unreadable_glossary_does_not_seed_an_empty_editable_one():
    """The empty seed must be reachable only for a genuinely absent file."""
    fn = _fn("async function enterGlossaryReview(")
    seed = 'schema_version: "2.0"'
    assert seed in fn, "sanity: the empty-glossary seed still lives here"
    head, _, _tail = fn.partition(seed)
    assert "glossaryErrorIsAbsence(" in head, (
        "the empty seed is written before the absent/unreadable question is "
        "asked, so an I/O error still produces an empty glossary"
    )


def test_saving_is_blocked_while_the_glossary_is_unreadable():
    """The load-bearing half. Every save path funnels through here."""
    fn = _fn("async function saveEditedGlossary(")
    guard = fn[: fn.index("collectEditedGlossary()")]
    assert "glossaryLoadError" in guard, (
        "the save guard must come BEFORE the editor is read — otherwise the "
        "empty table is already collected and one more line would write it"
    )
    assert "return false" in guard


def test_the_four_save_paths_all_go_through_that_one_guard():
    """Three buttons save and one navigates after saving; a guard in only one
    of them would leave the other three writing the empty document."""
    assert TS.count("saveEditedGlossary()") == 5, (
        "a save path was added or removed — check it is covered by the "
        "glossaryLoadError guard"
    )


def test_the_error_state_is_cleared_when_a_later_book_loads_fine():
    """A sticky flag would lock the editor for every book opened afterwards."""
    fn = _fn("async function enterGlossaryReview(")
    assert "glossaryLoadError = null" in fn


# ── the user is told which of the two it is ─────────────────────────────────

def test_the_editor_has_its_own_wording_for_unreadable():
    assert "glossaryEdit.couldNotLoad" in EN
    assert "glossaryEdit.saveBlockedUnreadable" in EN
    for key in ("glossaryEdit.couldNotLoad", "glossaryEdit.saveBlockedUnreadable"):
        assert EN[key].strip(), f"{key} is empty"


def test_the_unreadable_message_names_the_error():
    assert "{{error}}" in EN["glossaryEdit.couldNotLoad"], (
        "a bare 'could not load' leaves the user with nothing to act on — the "
        "backend's reason is the only clue whether this is permissions, a "
        "half-written file, or a disk problem"
    )


def test_the_blocked_save_says_why_rather_than_failing_silently():
    fn = _fn("async function saveEditedGlossary(")
    guard = fn[: fn.index("collectEditedGlossary()")]
    assert "glossaryEdit.saveBlockedUnreadable" in guard
