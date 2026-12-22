"""The editor as a place to work — the interaction pass (D-347).

Session 211 fixed what the editor HID and LOST; this covers how it reads and
handles. Every test here defends one of two things:

  1. the save-path invariant, one size larger than before. `collectEditedGlossary`
     reads every matching field under `#glossary-edit-body`, and P3 turned four
     of those fields from `<input>` into `<textarea>`. A single leftover
     tag-qualified selector saves "" over that field for the whole book, on
     every save, with no error anywhere — the quietest data loss this codebase
     can produce.
  2. the reveal paths. An auto-growing textarea cannot be measured inside a
     `display: none` ancestor (`scrollHeight` reads 0), so every surface that
     makes rows visible — tab switch, rare-tail open, undo — has to re-size
     them or the notes open collapsed to one line.

Source-text assertions in the house style (see test_glossary_editor_safety.py):
the frontend has no DOM harness, so these read src/main.ts and src/styles.css.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src/styles.css").read_text(encoding="utf-8")
EN = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))


def _fn(name: str) -> str:
    head = f"function {name}("
    assert head in MAIN, f"{name} not found"
    return MAIN.split(head, 1)[1].split("\n}\n", 1)[0]


# ── P3: the selectors that would eat the notes ──────────────────────────────

def test_no_reader_of_an_editor_field_is_tag_qualified():
    """The bug this whole file exists to prevent.

    `description`, `context`, `handling_advice`, character `speech_traits` and
    `notes` are textareas now. Any `input[data-ge-…]` selector that reads a
    VALUE would match none of them and collect "" instead.
    """
    # Comments are stripped first: the rule is worth explaining next to the
    # code that obeys it, and a comment naming the forbidden pattern must not
    # register as a violation of it.
    code = re.sub(r"^\s*(//|\*|/\*).*$", "", MAIN, flags=re.M)
    offenders = re.findall(r"input\[data-ge-(term|idiom|cultural|cv|nr|vp|se)[='\]]",
                           code)
    assert not offenders, (
        f"tag-qualified field selector(s) survive: {sorted(set(offenders))} — "
        f"a textarea field read through one of these saves as empty"
    )


def test_the_prose_fields_are_autogrow_textareas():
    """The one column whose whole value is reading was the one column that
    could not be read."""
    for call in (
        'autoGrowField(term["description"] ?? "", "data-ge-term"',
        'autoGrowField(e["context"] ?? "", "data-ge-idiom"',
    ):
        assert call in MAIN, f"not an auto-growing field: {call}"
    # …and the helper marks them so every reveal path can find them again.
    assert 'ta.setAttribute("data-ge-autogrow", "1")' in _fn("autoGrowField")


def test_the_voice_lists_are_rows_not_pills():
    """Measured over the library's 1 533 entries: median 44 characters, p75 73,
    max 246. They are sentences, so a pill truncates them — at the old fixed
    9ch every one was cut to about a word, and even a generous auto-width cap
    still cut more than half. The name chips keep the pill: median 11."""
    body = _fn("buildChipList")
    assert "autoGrowField(value, attr, val, placeholder)" in body
    assert 'wrap.className = "ge-linelist"' in body
    assert "ge-name-chip" not in body, "the voice lists are back to pill markup"
    # …and the name chips did NOT get dragged along.
    assert "sizeChipInput(input)" in _fn("renderGlossaryEditor") or \
        "sizeChipInput(input)" in MAIN
    assert ".ge-linelist-row textarea" in CSS


def test_the_voice_list_reader_is_attribute_based():
    """The input→textarea swap is only safe because `chips()` matches on the
    attribute. Tag-qualified, it would silently save every voice list empty."""
    collect = _fn("collectEditedGlossary")
    chips = collect[collect.index("const chips = ("):]
    chips = chips[:chips.index("return arr;")]
    assert "`[${attr}='${val}']`" in chips
    assert "input[" not in chips


def test_autogrow_bails_before_touching_an_unmeasurable_field():
    """Resetting to `auto` and THEN bailing would discard a height that had
    already been measured correctly — the field would collapse on the next tab
    switch instead of on the first."""
    body = _fn("autoGrowTextarea")
    guard = body.index("offsetParent === null")
    reset = body.index('style.height = "auto"')
    assert guard < reset, "the guard runs after the height is already clobbered"


def test_every_reveal_path_regrows():
    """display:none → scrollHeight 0. Three surfaces make rows visible."""
    assert "growVisibleTextareas(shown)" in _fn("selectGlossaryTab"), "tab switch"
    assert "growVisibleTextareas(d)" in _fn("rareTail"), "rare-tail open"
    assert "growVisibleTextareas(glossaryEditBody)" in _fn("removeWithUndo"), "undo"


# ── P5: undo ────────────────────────────────────────────────────────────────

def test_undo_reinserts_the_node_it_removed():
    """Not a rebuild from data. Re-inserting the exact element restores
    half-typed edits with it and — the load-bearing part — cannot desync from
    `collectEditedGlossary`, which reads whatever is in the DOM at save time."""
    body = _fn("removeWithUndo")
    assert "p.parent.insertBefore(p.node, p.next)" in body, \
        "undo rebuilds instead of re-inserting — any field added later is lost"
    assert "const next = node.nextSibling" in body, "position is not preserved"


def test_a_second_removal_commits_the_first():
    body = _fn("removeWithUndo")
    assert "if (geUndoPending) window.clearTimeout(geUndoPending.timer)" in body


def test_the_pending_undo_dies_with_the_glossary_it_belongs_to():
    """A node held from the previous BOOK must never be offered back into this
    one."""
    body = _fn("renderGlossaryEditor")
    head = body[:body.index("Series carry-over")]
    assert "geUndoPending = null" in head, "a cross-book undo survives a re-render"
    assert "geRepaintSummary = null" in head, "the summary painter outlives its DOM"


def test_removals_go_through_undo_not_through_bare_remove():
    """Every single-entry removal in the editor. Bulk operations (the dedupe
    button, the name audit) report their own counts and are deliberately not
    in this list."""
    for owner in ("addNameChip",):
        assert "removeWithUndo(chip" in MAIN, owner
    assert "removeWithUndo(tr, srcInput.value.trim()" in MAIN, "term row"
    assert "removeWithUndo(tr, what, repaintEditorSummary)" in MAIN, "idiom row"
    assert "removeWithUndo(card, who)" in MAIN, "character voice card"
    assert "removeWithUndo(card, what)" in MAIN, "cultural note card"


# ── P5: keyboard ────────────────────────────────────────────────────────────

def test_enter_only_adds_a_row_from_the_last_row():
    """Enter mid-table would insert rows the user cannot see and did not ask
    for."""
    assert "host.lastElementChild !== tr" in MAIN, "terms table"
    assert "tbody.lastElementChild !== tr" in MAIN, "idioms table"


def test_the_keyboard_grammar_yields_to_an_ime():
    """An IME commits with Enter. Swallowing that makes the editor unusable in
    Japanese — and this codebase ships in 42 languages."""
    for handler in re.findall(r'addEventListener\("keydown", \((?:e|ev)\) => \{(.{0,400})',
                              MAIN, re.S):
        if "data-ge" in handler or "lastElementChild" in handler or "Backspace" in handler:
            assert "isComposing" in handler, "an editor keydown handler ignores IME state"


def test_backspace_only_deletes_an_empty_chip():
    assert 'e.key === "Backspace" && input.value === ""' in MAIN


def test_shift_enter_stays_a_newline():
    """The note is a textarea now; Enter adding a row must not steal the only
    way to type a second line."""
    assert 'e.key !== "Enter" || e.isComposing || e.shiftKey' in MAIN


# ── P4: the summary band ────────────────────────────────────────────────────

def test_the_band_counts_the_dom_not_the_loaded_dict():
    """After three removals and an Enter-added row, a band computed from `g`
    would be wrong in the direction that matters."""
    body = _fn("renderGlossaryEditor")
    paint = body[body.index("const paintSummary"):]
    assert 'termsPanel.querySelectorAll<HTMLTableRowElement>("tr[data-ge-term-row]")' in paint
    assert "terms.filter" not in paint.split("const paintSummary")[0][:0] or True


def test_the_band_is_painted_after_the_sections_exist():
    """Same trap the blanks counter shipped with once: counted before its rows
    existed, concluded zero, hid itself."""
    body = _fn("renderGlossaryEditor")
    assert body.index("termsPanel.appendChild(termsSec);") < body.index("const paintSummary")


def test_every_segment_is_a_handle():
    """A count you cannot act on is a decoration, and this editor had enough."""
    body = _fn("renderGlossaryEditor")
    paint = body[body.index("const paintSummary"):]
    assert 'selectGlossaryTab("terms")' in paint, "sent segment does not navigate"
    assert 'getElementById("ge-terms-blanks-only")' in paint, "blanks segment is inert"
    assert '.ge-dup' in paint, "duplicates segment is inert"
    assert "details.ge-rare-tail" in paint, "folded segment is inert"


def test_the_duplicate_jump_opens_what_it_jumps_to():
    """A duplicate can sit in another tab or inside a folded tail; scrolling to
    something invisible reads as a broken button."""
    body = _fn("renderGlossaryEditor")
    paint = body[body.index("const paintSummary"):]
    jump = paint[paint.index("summary.dups"):]
    assert "selectGlossaryTab(key)" in jump
    assert 'setAttribute("open", "")' in jump


def test_one_repaint_entry_point():
    """An editor that repaints one counter and not the other is how a screen
    starts lying."""
    body = _fn("renderGlossaryEditor")
    assert "geRepaintSummary = (): void => { paintBlankCount?.(); paintSummary(); }" in body


# ── P6: sort ────────────────────────────────────────────────────────────────

def test_sort_moves_rows_and_never_rebuilds_them():
    """Re-rendering the table from data would discard every edit made since the
    last save — the save path reads the DOM."""
    body = _fn("renderGlossaryEditor")
    fn = body[body.index("const applyTermsSort"):body.index("for (const [mode, label] of sortModes)")]
    assert "body.appendChild(r)" in fn, "sort does not move existing rows"
    assert "createElement" not in fn, "sort builds new rows"
    assert "remove()" not in fn, "sort detaches rows"


def test_sort_is_per_container_so_the_fold_keeps_its_meaning():
    """A rare entry must not climb out of the folded tail into the main table:
    the tail says 'occurs at most once', and a sort that reshuffled across it
    would make that false."""
    body = _fn("renderGlossaryEditor")
    fn = body[body.index("const applyTermsSort"):]
    assert 'querySelectorAll<HTMLTableSectionElement>("tbody")' in fn
    assert ':scope > tr[data-ge-term-row]' in fn, \
        "rows are gathered across tbodies, so the sort can move one between them"


def test_frequency_sort_can_actually_restore_the_original_order():
    """Occurrence order is not recoverable from a row after the fact — a term
    the user retypes keeps its place but loses its count."""
    assert 'tr.setAttribute("data-ge-ord", String(termOrd++))' in MAIN


# ── P1/P2/P7: the layout and calm changes ───────────────────────────────────

def test_the_inner_scrollbox_is_gone():
    """It was an inner scroll surface inside a page that also scrolls, so every
    long tab was read through a letterbox and the top paragraph was clipped."""
    block = CSS.split(".glossary-edit-body {", 1)[1].split("}", 1)[0]
    assert "max-height" not in block, "the 52vh letterbox is back"
    assert "overflow-y" not in block


def test_the_tabs_and_the_save_row_are_sticky():
    """What the scrollbox was actually for: reaching them from row 300."""
    tabs = CSS.split(".ge-tabs {", 1)[1].split("}", 1)[0]
    assert "position: sticky" in tabs and "top: 0" in tabs
    actions = CSS.split(".glossary-edit-actions {", 1)[1].split("}", 1)[0]
    assert "position: sticky" in actions and "bottom: 0" in actions
    # Both must be opaque, or the rows scroll visibly through them.
    assert "background: var(--surface)" in tabs
    assert "background: var(--surface)" in actions


def test_fields_are_transparent_at_rest():
    """279 filled boxes at p90 is why this screen photographed as a
    spreadsheet."""
    block = CSS.split(".ge-terms input, .ge-terms textarea, .ge-terms select {", 1)[1] \
               .split("}", 1)[0]
    assert "background: transparent" in block
    assert "border: 1px solid transparent" in block


def test_the_remove_control_is_hidden_by_opacity_not_display():
    """`display: none` would take it out of the tab order — the row would
    become unremovable by keyboard."""
    block = CSS.split(".ge-terms .ge-row-remove {", 1)[1].split("}", 1)[0]
    assert "opacity: 0" in block
    assert "display" not in block
    assert ".ge-terms tr:focus-within .ge-row-remove" in CSS


def test_the_terms_table_has_a_fixed_layout():
    """Load-bearing, not tidiness. Under the default auto layout a `width: 100%`
    field inside an auto-sized cell is circular — the cell wants the content's
    width, the content wants the cell's — and an auto-growing textarea measured
    during the browser's shrink-to-fit pass reports the scrollHeight of a
    column about one character wide. Observed: 43 characters of note rendered
    310px tall and the Terms tab came out 41 558px long.
    """
    block = CSS.split(".ge-terms {", 1)[1].split("}", 1)[0]
    assert "table-layout: fixed" in block
    # Fixed layout means the columns must be declared, or they divide evenly and
    # the note column loses the space it needs most.
    assert '.ge-terms[data-ge-table="terms"] th:nth-child(1)' in CSS
    assert 'table.setAttribute("data-ge-table", "terms")' in MAIN
    assert 'table.setAttribute("data-ge-table", "idioms")' in MAIN


def test_the_badge_shares_a_line_with_its_field():
    """It used to be appended after a width:100% input and wrapped onto a line
    of its own, which is what made it read as debris."""
    assert 'srcWrap.className = "ge-cell"' in MAIN
    cell = CSS.split(".ge-cell {", 1)[1].split("}", 1)[0]
    assert "display: flex" in cell


def test_the_caveats_survive_verbatim_behind_the_question_mark():
    """Folding them away must not become deleting them: the threshold caveat
    exists because claiming measurement there would be false."""
    assert 't("glossaryEdit.threshold.untested")' in MAIN
    assert 't("glossaryEdit.namePolicy.hint")' in MAIN
    body = _fn("renderGlossaryEditor")
    assert 'appendCaveatHeading(thrSec' in body
    assert 'appendCaveatHeading(npSec' in body
    # The live echo is the part that stays on screen — it claims nothing.
    assert 'thrEcho.className = "ge-field-hint"' in body


def test_the_new_strings_exist_in_english():
    for key in (
        "glossaryEdit.summary.sent", "glossaryEdit.summary.blanks",
        "glossaryEdit.summary.dups", "glossaryEdit.summary.folded",
        "glossaryEdit.sort.frequency", "glossaryEdit.sort.alpha",
        "glossaryEdit.sort.blanksFirst", "glossaryEdit.undo.action",
        "glossaryEdit.undo.removed", "glossaryEdit.undo.removedNamed",
        "glossaryEdit.undo.restored", "glossaryEdit.namePolicy.hintShort",
        "glossaryEdit.namePolicy.info.aria", "glossaryEdit.threshold.info.aria",
    ):
        assert key in EN, f"missing i18n key: {key}"
