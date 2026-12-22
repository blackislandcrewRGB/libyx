"""Structural tests for the in-place translation editor in the compare view.

The editor's failure modes are all silent — an edit written to the wrong
paragraph, or deleted by a save that could not see it — so the invariants that
prevent them are pinned here at the source level, the way the rest of the
frontend's load-bearing wiring is.

Each test names the data loss it prevents. None of them is about style.
"""

from __future__ import annotations

import re
from pathlib import Path

MAIN_TS = (Path(__file__).resolve().parents[1] / "src" / "main.ts").read_text(encoding="utf-8")
INDEX_HTML = (Path(__file__).resolve().parents[1] / "index.html").read_text(encoding="utf-8")
STYLES = (Path(__file__).resolve().parents[1] / "src" / "styles.css").read_text(encoding="utf-8")
SIDECAR = (Path(__file__).resolve().parents[1] / "cli" / "sidecar.py").read_text(encoding="utf-8")


def _fn_body(src: str, opener: str) -> str:
    i = src.index(opener)
    depth = 0
    j = src.index("{", i)
    start = j
    while j < len(src):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return src[start:j]


def test_editing_forces_the_unfiltered_view():
    """THE data-loss bug this prevents: the save reads the DOM, and the
    Changed/Identical filter keeps hidden rows out of the DOM entirely — so
    saving from a filtered view would delete every edit it could not see.

    Lives in `compareSetEditMode` since the toggle became a button: the mode is
    now reachable from more than one caller, so the rule belongs with the state
    change rather than with the click that used to be its only route in."""
    body = _fn_body(MAIN_TS, "async function compareSetEditMode(")
    assert "compareSetFilter(false)" in body, \
        "turning on editing no longer forces the unfiltered view"
    assert "compareFilterAll.disabled = true" in body, \
        "the filter is still usable while editing — hidden rows would be dropped"


def test_the_editor_matches_stored_edits_by_text_not_by_index():
    """D-404: the viewer's rows come from COMPARE_BLOCK_SELECTOR and the backend
    files edits against _find_paragraphs. Those are not the same list, so an
    index carried across that boundary shows a correction on the wrong
    paragraph."""
    body = _fn_body(MAIN_TS, "function compareApplyEdits(")
    assert "byText" in body, "edits are no longer matched by their text"
    assert "dataset.was" in body, "the paragraph's original text is not recorded"
    assert "occurrence" in body, \
        "a repeated paragraph can no longer be disambiguated"


def test_the_save_sends_text_and_never_a_row_index():
    body = _fn_body(MAIN_TS, "async function compareSaveChapterEdits(")
    assert "was: row.dataset.was" in body, \
        "the save no longer sends the paragraph's original text as the anchor"
    assert "occurrence: Number(row.dataset.occurrence" in body, \
        "the save no longer sends which occurrence of a repeated paragraph it is"
    assert "cmpBlock" not in body.replace("data-cmp-block", ""), \
        "the save sends the viewer's block index — it means nothing on the backend"


def test_the_backend_anchors_edits_in_its_own_partition():
    """One resolver, used by both entry points. A book-wide replacement that
    resolved blocks differently from a typed edit would be a second, subtly
    different editor — the same correction landing in two different paragraphs
    depending on which button produced it."""
    resolver = SIDECAR[SIDECAR.index("def _resolve_and_save_chapter("):]
    resolver = resolver[:resolver.index("\ndef ", 10)]
    assert "_find_paragraphs" in resolver, \
        "the backend no longer resolves edits in its own partition"
    assert "hits = [i for i, t in enumerate(texts) if t == was]" in resolver, \
        "the backend no longer matches on text"

    for entry in ("def _save_chapter_edits_impl(", "def _save_book_edits_impl("):
        body = SIDECAR[SIDECAR.index(entry):]
        body = body[:body.index("\ndef ", 10)]
        assert "_resolve_and_save_chapter(" in body, \
            f"{entry.strip()} anchors edits its own way again"


def test_every_exit_from_a_chapter_flushes_pending_edits():
    """The columns are rebuilt from scratch on each chapter change; anything
    typed and not yet committed goes with the old DOM.

    Routed through `compareGuardExit` rather than calling the save directly —
    a stronger version of the same invariant, because the guard also refuses to
    proceed when the save came back a failure."""
    goto = _fn_body(MAIN_TS, "function compareGoToChapter(")
    assert "compareGuardExit(" in goto

    guard = _fn_body(MAIN_TS, "async function compareGuardExit(")
    assert "compareFlushEdits(" in guard, "the exit guard no longer flushes"
    flush = _fn_body(MAIN_TS, "async function compareFlushEdits(")
    assert "compareSaveChapterEdits(" in flush, "the flush no longer saves"

    src = MAIN_TS[MAIN_TS.index('compareRight.addEventListener("focusout"'):][:400]
    assert "compareSaveChapterEdits()" in src, "leaving a paragraph does not save it"

    closer = MAIN_TS[MAIN_TS.index('compareDialog.addEventListener("close"'):][:400]
    assert "compareSaveChapterEdits()" in closer, \
        "closing the dialog drops the paragraph still under the cursor"


def test_leaving_a_chapter_saves_it_under_its_own_id():
    """The <select>'s change event fires with `value` ALREADY on the new
    chapter; saving then would file the old chapter's paragraphs under the new
    one."""
    assert "compareLeavingChapter" in MAIN_TS
    goto = _fn_body(MAIN_TS, "function compareGoToChapter(")
    assert "compareGuardExit(leaving)" in goto, \
        "the flush no longer names the chapter the edits belong to"


def test_a_refused_save_stops_the_chapter_change():
    """Before the guard, a save that failed still drew the next chapter — and
    the outgoing DOM was the only copy of what had been typed."""
    goto = _fn_body(MAIN_TS, "function compareGoToChapter(")
    assert "if (ok) draw()" in goto, \
        "the next chapter is drawn whether or not the flush landed"


def test_export_and_build_wait_for_the_flush():
    """Both read the overlay from DISK, in another process. Clicking the button
    blurs the paragraph and does fire a save — but nothing waited for it, so the
    file could be built without the paragraph typed a moment earlier."""
    for btn in ("compareExportBtn?.addEventListener", "compareBuildBtn?.addEventListener"):
        src = MAIN_TS[MAIN_TS.index(btn):][:320]
        assert "compareGuardExit()" in src, \
            f"{btn} runs without waiting for pending edits to reach disk"


def test_the_exit_guard_only_asks_when_the_save_refused():
    """A prompt on every chapter change would be a question the app already
    knows the answer to — this app autosaves. The dialog is for the one case
    where leaving actually costs the user a sentence."""
    guard = _fn_body(MAIN_TS, "async function compareGuardExit(")
    assert "if (await compareFlushEdits(chapterIndex)) return true" in guard, \
        "the guard asks before it has tried to save"
    assert "compareAskUnsaved()" in guard


def test_the_unsaved_dialog_names_what_happens_to_the_work():
    """Three outcomes, no 'Cancel' — in a save prompt 'Cancel' is ambiguous
    about which of the two things is being cancelled."""
    for el in ("compare-unsaved-stay", "compare-unsaved-discard", "compare-unsaved-save"):
        assert f'id="{el}"' in INDEX_HTML, f"{el} is gone from the dialog"
    body = _fn_body(MAIN_TS, "function compareAskUnsaved(")
    # Staying is the answer to a missing dialog and to Escape: the whole premise
    # is that something did not reach disk, and leaving silently loses it.
    assert "return Promise.resolve(false)" in body, \
        "a dialog that cannot be shown no longer defaults to staying"
    assert "compareAsking" in body, "two Close clicks can strand the first promise"


def test_editing_starts_off_on_every_book():
    """A mode that persisted across books would let a stray keystroke change a
    book the user only opened to look at."""
    body = _fn_body(MAIN_TS, "async function openCompareDialog(")
    assert "compareEditing = false" in body
    assert "compareRenderEditMode()" in body, \
        "the toggle is not repainted, so it can open pressed on an unedited book"
    paint = _fn_body(MAIN_TS, "function compareRenderEditMode(")
    assert 'setAttribute("aria-pressed"' in paint, \
        "the mode is styled but not announced"


def test_the_edit_toggle_is_a_button_not_a_checkbox():
    """Which state you are in decides whether a keystroke changes the book, so
    it cannot look like the checkboxes that decide which rows are on screen."""
    i = INDEX_HTML.index('id="compare-edit-toggle"')
    tag = INDEX_HTML[INDEX_HTML.rindex("<", 0, i):i]
    assert tag.startswith("<button"), "the edit mode is a checkbox again"
    assert 'aria-pressed' in INDEX_HTML[i:i + 200]


def test_a_failed_save_leaves_the_dirty_flag_up():
    """The flag is what the exit guard reads. Clearing it on a failure would
    make the app certain that work it never stored is safe."""
    body = _fn_body(MAIN_TS, "async function compareSaveChapterEdits(")
    assert body.count("compareMarkDirty()") == 2, \
        "a refused save no longer records that the edits are still only on screen"
    assert "compareDirty = false" in body, \
        "a successful save never clears the flag — the guard would ask forever"


def test_the_pairing_decides_which_version_is_edited():
    """On a polished book it is the polished text that ships; an edit to the
    draft would never reach a reader. Frontend and backend must agree."""
    body = _fn_body(MAIN_TS, "function compareEditPass(")
    assert '"translate" : "polish"' in body
    assert '"source_translation": "translate"' in SIDECAR
    assert '"source_polished": "polish"' in SIDECAR
    assert '"translation_polished": "polish"' in SIDECAR


def test_the_original_markup_is_captured_before_anything_is_laid_over_it():
    """origHtml is what Undo restores and what "is this edited?" is measured
    against. Capturing it after an overlay was applied would make the overlay
    the new original — and Undo would restore the edit."""
    body = _fn_body(MAIN_TS, "function compareApplyEdits(")
    capture = body.index("row.dataset.origHtml = compareRowHtml(row)")
    overlay = body.index("row.innerHTML = entry.html")
    assert capture < overlay, "the original markup is captured too late"


def test_no_read_of_a_rows_markup_takes_the_viewers_own_furniture_with_it():
    """The echo badge is rendered as the row's FIRST CHILD, and the save reads
    the row's markup — so a bare `row.innerHTML` on any of these paths puts
    "Same as the original" into the overlay, and from there into the book.

    Echoed rows are the ones most likely to be edited by hand: they are the
    paragraphs that came back untranslated."""
    for fn, needle in [
        # `=` and not `==`: the guard line above it reads `=== undefined`.
        ("function compareApplyEdits(", "row.dataset.origHtml = "),
        ("async function compareSaveChapterEdits(", "const now = "),
        ("async function compareRunParagraphAction(", "current_html:"),
    ]:
        body = _fn_body(MAIN_TS, fn)
        line = next(l for l in body.splitlines() if needle in l)
        assert "compareRowHtml(row)" in line, \
            f"{fn} reads a row's markup raw: {line.strip()}"


def test_escape_backs_out_of_the_smallest_thing_first():
    """Three things nest here: what has been typed into this paragraph, the
    search panel, the book. Escape has to take them innermost-first, or one
    keypress throws away more than the user was pointing at."""
    # Anchored on the compare dialog's own handler — `if (e.key === "Escape")`
    # appears in three other places in the file.
    src = MAIN_TS[MAIN_TS.index('compareDialog.addEventListener("keydown"'):][:4000]
    block = src.index("compareEscapeBlock()")
    panel = src.index("compareFindPanel && !compareFindPanel.hidden")
    assert block < panel, \
        "Escape closes the search panel before undoing the paragraph"


def test_escape_restores_the_last_SAVED_text_not_the_machines():
    """The block bar's revert goes back to the machine's paragraph; that is the
    wrong size for "I mistyped just now". Undoing a keystroke must not also throw
    away the sentence the user wrote yesterday and already committed."""
    body = _fn_body(MAIN_TS, "function compareEscapeBlock(")
    assert "dataset.savedHtml" in body, "Escape no longer reads the saved text"
    assert "dataset.origHtml" not in body.split("row.innerHTML = saved")[0], \
        "Escape restores the machine's paragraph instead of the last save"

    # …and the saved text has to move forward with every commit, or Escape keeps
    # undoing to wherever the chapter happened to be drawn.
    save = _fn_body(MAIN_TS, "async function compareSaveChapterEdits(")
    assert "row.dataset.savedHtml = compareRowHtml(row)" in save, \
        "a successful save does not become the new undo target"
    apply_ = _fn_body(MAIN_TS, "function compareApplyEdits(")
    assert "row.dataset.savedHtml = compareRowHtml(row)" in apply_, \
        "a freshly drawn chapter has no undo target"


def test_escape_falls_through_when_there_is_nothing_to_undo():
    """Otherwise Escape stops closing the search panel and the book the moment
    the caret happens to be in a paragraph."""
    body = _fn_body(MAIN_TS, "function compareEscapeBlock(")
    assert "return false" in body
    assert "=== saved" in body or "compareRowHtml(row) === saved" in body, \
        "an untouched paragraph is treated as having something to undo"


def test_copy_original_takes_the_PAIRED_row():
    """With rows filtered out of the DOM the Nth rendered row is not block N —
    'Changed' omits rows entirely. Copying by position would hand the user the
    wrong sentence, silently and plausibly."""
    bar = _fn_body(MAIN_TS, "function compareEnsureBlockBar(")
    copy = bar[bar.index("cmp-blockbar-copy"):]
    assert "compareLeft.querySelector" in copy, \
        "Copy original no longer reads the other column"
    assert 'data-cmp-block="${CSS.escape(idx)}"' in copy, \
        "Copy original addresses the row by position rather than by id"


def test_the_row_markers_are_never_nodes_inside_the_row():
    """The save reads the row's markup, so a marker parked in there is written
    into the overlay and from there into the finished book — the echo-badge bug
    (D-408), one layer down, and the gutter is a far easier place to make it
    again: a marker on every marked row rather than one badge on a few.

    The dot this used to check was a pseudo-element for that reason; it is now a
    gutter mark in a layer of its own, which is the same guarantee made
    structurally rather than by CSS trick."""
    apply_ = _fn_body(MAIN_TS, "function compareApplyEdits(")
    assert "createElement" not in apply_, \
        "something is now inserting a node into edited rows"
    gutter = _fn_body(MAIN_TS, "function compareRenderGutter(")
    assert "compareRight.appendChild(layer)" in gutter, \
        "the gutter layer hangs off a row rather than the column"
    assert "row.appendChild" not in gutter and "row.innerHTML" not in gutter, \
        "a gutter marker is being written into the paragraph it marks"
    # Positioned over the row, from the row's own offset — no geometry needed,
    # so it survives a chapter whose structure diverged and has none.
    assert "row.offsetTop" in gutter


def test_a_gutter_marker_is_a_button_only_where_a_filter_exists():
    """A dropped glossary form has no row filter. A marker that opened nothing
    would be a control that does nothing — the rule the note chips follow."""
    gutter = _fn_body(MAIN_TS, "function compareRenderGutter(")
    assert 'kind === "edited" ? () => compareSetEditedFilter(true)' in gutter
    assert 'kind === "echo" ? () => compareSetSignal("echo")' in gutter
    assert 'document.createElement(opens ? "button" : "span")' in gutter, \
        "every marker is a button, including the ones that open nothing"


def test_a_filtered_out_row_gets_no_gutter_marker():
    """Its offsetTop is meaningless while it is hidden, so the mark would stack
    at the top of the column pointing at nothing."""
    gutter = _fn_body(MAIN_TS, "function compareRenderGutter(")
    assert 'classList.contains("cmp-row-filtered")' in gutter


def test_the_rail_badge_is_styled_by_the_class_the_rail_renders():
    """This rule named `.compare-rail-item`, which exists nowhere in the app, so
    the badge had been drawing unstyled since it was added."""
    assert ".compare-rail-item .compare-rail-edited {" not in STYLES, \
        "the dead selector is back"
    assert ".compare-rail-row .compare-rail-edited" in STYLES
    rail = _fn_body(MAIN_TS, "function compareRenderRail(")
    assert 'className = "compare-rail-row"' in rail, \
        "the rail renders a different class than its badge rule targets"


def test_the_rail_badge_carries_the_count_not_only_a_glyph():
    """The rail's job is which chapter to go back to, and one paragraph
    rewritten reads very differently from forty."""
    rail = _fn_body(MAIN_TS, "function compareRenderRail(")
    assert "String(editedHere)" in rail, "the count is back in the tooltip only"
    # …and the pencil beside it is the shared mark, not a literal glyph — one
    # drawing per concept, wherever that concept appears.
    assert 'compareMark("edited")' in rail, "the rail draws its own pencil again"


def test_hovering_a_paragraph_marks_it_in_BOTH_columns():
    """The columns are two independent lists kept roughly level by the scroll
    sync (compareMeasureGeom), and roughly is the problem — the target language
    runs longer in one place and shorter in another, so by mid-chapter nothing on
    screen says which paragraph answers which."""
    body = _fn_body(MAIN_TS, "function comparePairRows(")
    assert "[compareLeft, compareRight]" in body, \
        "the pairing marks one column, which is the half that was never in doubt"
    assert 'data-cmp-block="${CSS.escape(block)}"' in body, \
        "the pairing addresses the opposite row by position rather than by id"


def test_the_pairing_is_wired_on_both_columns_and_clears_on_leave():
    # The listener loop, not `comparePairRows`'s own loop over the two columns —
    # both open with the same line.
    src = MAIN_TS[MAIN_TS.index("// Pairing: both columns, both ways"):][:800]
    assert '"mouseover"' in src and "comparePairRows(comparePairTarget(e))" in src
    assert '"mouseleave"' in src and "comparePairRows(null)" in src, \
        "the highlight survives the pointer leaving the column"


def test_the_pairing_memo_is_dropped_when_the_columns_are_rebuilt():
    """`comparePairRows` returns early when the index has not changed — that is
    what keeps it cheap while the pointer moves within one paragraph. After a
    redraw the marked rows are gone but the memo still names them, so hovering
    the same block index would do nothing and the highlight would never return.
    """
    body = _fn_body(MAIN_TS, "function compareRenderChapter(")
    assert "comparePairedBlock = null" in body, \
        "a redrawn chapter keeps a memo of rows that no longer exist"
    opened = _fn_body(MAIN_TS, "async function openCompareDialog(")
    assert "comparePairedBlock = null" in opened, \
        "the memo survives into the next book"


def test_clicking_the_original_focuses_the_paired_translation():
    """The original is where you look to decide what the translation should say,
    so it is where the hand is when you decide to change it."""
    src = MAIN_TS[MAIN_TS.index('compareLeft.addEventListener("click"'):][:1400]
    assert "if (!compareEditing) return" in src, \
        "clicking the original steals focus outside edit mode too"
    assert "isCollapsed" in src, \
        "a click that ended a text selection still steals focus — which loses " \
        "both the selection and the Find-in-book button it exists for"
    assert 'data-cmp-block="${CSS.escape(idx)}"' in src, \
        "the click focuses by position rather than by id"
    assert "preventScroll: true" in src, \
        "focus scrolls one column out from under the scroll sync"


def test_the_pairing_tint_composes_with_the_edited_tint():
    """One paragraph can be both edited and paired, and has to say both. An
    edited row already owns its background-COLOR, so a second rule on the same
    property could only lose to it or erase it."""
    rule = STYLES[STYLES.index("[data-cmp-block].cmp-row-paired {"):]
    rule = rule[:rule.index("}")]
    assert "background-image" in rule, \
        "the pairing tint overwrites the edited row's own background"
    assert "background-color" not in rule
    # And the other half of the same contract: the edited rule must not use the
    # `background` SHORTHAND, which silently resets background-image to none.
    edited = STYLES[STYLES.index("[data-cmp-block].cmp-edited {"):]
    edited = edited[:edited.index("}")]
    assert "background-color:" in edited and "\n  background:" not in edited, \
        "the edited tint went back to the shorthand and erases the pairing tint"


# ── tint discipline (refinement brief, phase 2) ─────────────────────────────

def test_a_block_background_means_edited_and_nothing_else():
    """Three states used to fill a row's background: an edit, an echo, and the
    pairing hover. Two of them had other markers as well — an echoed row carries
    a labelled badge, a left edge AND a gutter mark, which is three statements of
    one fact laid over a reading surface. A rewritten paragraph is the only state
    with no words of its own in the column, so the fill is reserved for it."""
    echo = STYLES[STYLES.index(".cmp-row-identical {"):]
    echo = echo[:echo.index("}")]
    assert "background" not in echo, \
        "the echoed row has taken a background fill back"
    assert "border-left" in echo, "the echoed row lost its edge as well as its fill"


def test_the_edited_tint_stands_down_when_every_visible_row_is_edited():
    """With the Edited filter on, the per-row tint marks all of them and thereby
    marks none, while turning the column into one block of colour over the text
    it exists to let you read. The filter is the statement; the gutter's pencil
    is the per-row marker.

    Verified in the browser, not argued: with the class on, an edited row
    computes a transparent background and no shadow; a paired one KEEPS its
    gradient; a hovered one gets the 6% hover tint and its 3px edge back."""
    body = _fn_body(MAIN_TS, "function compareApplyEditedFilter(")
    assert 'compareRight.classList.toggle("cmp-filter-edited", on)' in body, \
        "the column is never told the filter is on, only which rows it hid"
    rule = STYLES[STYLES.index(".compare-col-right.cmp-filter-edited"):]
    head, decls = rule[:rule.index("{")], rule[rule.index("{"):rule.index("}")]
    assert ":not(:hover)" in head and ":not(:focus)" in head, \
        "standing the tint down also silences the row under the pointer or caret"
    assert "background-color: transparent" in decls, \
        "the shorthand is back — it erases the pairing gradient with the tint"


def test_every_jump_positions_BOTH_columns_from_the_geometry():
    """The defect this pins: a search hit scrolled the translation to the
    paragraph and left the original wherever it was, so the reader got the found
    sentence beside an unrelated part of the source.

    `scrollIntoView` cannot be the mechanism. One call moves one column and the
    other stays put; two calls fire two scroll events and the sync handler then
    repositions whichever moved first. Both jumps go through the one helper that
    places the pair from the measured geometry."""
    body = _fn_body(MAIN_TS, "function compareJumpToBlock(")
    assert "compareScrollToBlock(block)" in body
    assert "compareLeft" in body and "compareRight" in body
    assert "scrollIntoView" not in body

    for fn in ("function compareRenderFindResults(", "function compareGlossJump("):
        assert "scrollIntoView" not in _fn_body(MAIN_TS, fn), \
            f"{fn} scrolls a column by itself instead of jumping through the helper"
        assert "compareJumpToBlock(" in _fn_body(MAIN_TS, fn)


def test_the_whole_glossary_row_leads_to_its_evidence():
    """The row IS the finding, and a finding you have to aim at — a small
    "show →" at the far end — is one most readers never open."""
    body = _fn_body(MAIN_TS, "function compareGlossRowEl(")
    assert 'el.addEventListener("click"' in body, \
        "only the small button still reaches the evidence"
    # A listener on the row, never a <button> wrapping it: the row already holds
    # two buttons of its own, and the DOM silently reparents a nested button out.
    assert 'closest("button")' in body, \
        "clicking the row's own action buttons also jumps"


def test_the_glossary_jump_marks_the_term_not_just_the_paragraph():
    """A ring around a 300-word block answers "which paragraph" when the row
    asked "which word"."""
    jump = _fn_body(MAIN_TS, "function compareGlossJump(")
    assert "compareMarkTerm(at.block, row)" in jump
    # After the draw: the jump may change chapter, and the nodes the ranges are
    # built from do not exist until it has.
    assert "setTimeout" in jump, "the term is marked before its paragraph exists"

    mark = _fn_body(MAIN_TS, "function compareMarkTerm(")
    assert "row.probe.source" in mark and "row.probe.target" in mark, \
        "both columns are marked for the same form"
    assert "CSS.highlights.set(COMPARE_HL_TERM" in mark
    assert "createElement" not in mark, \
        "the glossary mark inserts a node into the book's paragraphs"


def test_the_term_mark_and_the_search_mark_are_separate_layers():
    """They answer different questions about the same paragraph and have to be
    able to be on screen at once."""
    assert 'const COMPARE_HL_NAME = "cmp-find"' in MAIN_TS
    assert 'const COMPARE_HL_TERM = "cmp-term"' in MAIN_TS
    assert "::highlight(cmp-term)" in STYLES


def test_a_jump_addresses_the_row_by_id_and_not_by_position():
    """With rows omitted by a filter, the Nth rendered row is not block N — the
    jump would ring and centre a different paragraph than the one clicked."""
    body = _fn_body(MAIN_TS, "function compareJumpToBlock(")
    assert 'data-cmp-block="' in body
    assert "rows[" not in body


def test_a_jump_waits_for_the_chapter_to_be_drawn():
    """With editing on, changing chapter flushes the outgoing one FIRST, so the
    new rows do not exist yet when the call returns. Positioning on a frame
    timer instead of on the draw lands on the old chapter's rows."""
    body = _fn_body(MAIN_TS, "function compareJumpToBlock(")
    assert "compareGoToChapter(chapter, () =>" in body, \
        "the jump does not wait for the chapter it asked for"
    goto = _fn_body(MAIN_TS, "function compareGoToChapter(")
    # …and both branches of the chapter change must run the callback.
    assert goto.count("draw") >= 3


def test_what_the_file_contains_is_asked_where_the_file_is_built():
    """The bilingual switch used to sit in the view's toolbar, among the controls
    that decide which ROWS are on screen — so the one control there that changed
    the FILE looked like one that changed the view."""
    i = INDEX_HTML.index('id="compare-build-bilingual"')
    before = INDEX_HTML[:i]
    # The nearest enclosing landmark: it must be the dialog, not the toolbar.
    assert before.rindex('<dialog id="compare-build-dialog"') > before.rindex('class="compare-toolbar"'), \
        "the bilingual switch is back among the view's own controls"
    body = _fn_body(MAIN_TS, "function compareOpenBuildDialog(")
    assert "compareBuildDlg.showModal()" in body
    # …and it says what the build will carry, either way: "no edits" is the
    # answer to "will this quietly bake in something I forgot about".
    assert "compare.build.noEdits" in body and "compare.build.withEdits" in body


def test_the_build_dialog_degrades_to_building():
    """A missing dialog must not be a Build button that does nothing."""
    body = _fn_body(MAIN_TS, "function compareOpenBuildDialog(")
    assert body.count("compareBuildEdited()") == 2, \
        "a dialog that cannot open leaves the user with a dead button"


def test_the_focused_paragraph_keeps_its_edited_edge():
    """Both rules set box-shadow and the focus one wins, so the marker saying
    "you rewrote this" used to vanish at exactly the moment you went back to
    it."""
    rule = STYLES[STYLES.index(".cmp-editing [data-cmp-block].cmp-edited:focus {"):]
    rule = rule[:rule.index("}")]
    assert "inset 3px 0 0 0 var(--accent)" in rule, \
        "focusing an edited row takes its accent edge away again"
    assert rule.count("inset") == 2, "the focus ring and the edited edge are not both drawn"


def test_the_chapter_pill_stays_beside_the_chapter_it_describes():
    """It was moved OUT of the control row on purpose (D-403): an unlabelled word
    next to a checkbox, describing a chapter three controls away. The header's
    meta line is book-level provenance — models, cost, words — and a per-chapter
    fact does not belong in it."""
    i = INDEX_HTML.index('id="compare-chapter-state"')
    before = INDEX_HTML[:i]
    assert before.rindex('class="compare-chapterbar"') > before.rindex('class="compare-toolbar"'), \
        "the chapter pill drifted back into the control row"
    meta = _fn_body(MAIN_TS, "function compareRenderMeta(")
    assert "chapter" not in meta.lower().replace("chapters", ""), \
        "the book-level provenance line has taken on a per-chapter fact"


def test_the_build_writes_a_new_file_and_never_the_users_book():
    """The delivered EPUB may only be a STARTING FOLDER for the save dialog.
    A rebuild is not a byte-copy of the book the user already has — it is what
    today's chapters and today's code produce — so overwriting their file from a
    viewer would replace a known book with a different one, silently."""
    body = _fn_body(MAIN_TS, "async function compareBuildEdited(")
    assert "await save({" in body, \
        "the build no longer asks the user where to put the new EPUB"
    # the delivered path is only ever the dialog's default location…
    anchor_line = next(l for l in body.splitlines() if "const anchor" in l)
    assert "output_path" in anchor_line
    assert "defaultSaveInDir(anchor" in body
    # …and what actually gets written is what the dialog returned.
    invoke_call = body[body.index('invoke<RebuildResultPayload>'):]
    assert "outPath," in invoke_call
    assert "output_path" not in invoke_call, \
        "the build passes the delivered book's own path as the target"


def test_the_editor_controls_exist_in_the_dialog():
    # `compare-edit-state` was a sentence stranded among the chapter's facts;
    # it is the edit CHIP in the quality bar now, and its two undos live in that
    # chip's drawer — count and controls finally in one place.
    for el in ("compare-edit-toggle", "compare-revert", "compare-build",
               "compare-edit-panel"):
        assert f'id="{el}"' in INDEX_HTML, f"{el} is missing from the dialog"


# ── find & replace across the book ───────────────────────────────────────────

def test_word_boundaries_are_unicode_aware_not_ascii():
    """MEASURED, and \\b is wrong in BOTH directions on Swedish: it reports a
    boundary inside "råkupol" (a false hit on "kupol") and misses "ö" as a word
    of its own (a real hit lost). Both because å/ä/ö are not \\w characters."""
    body = _fn_body(MAIN_TS, "function compareFindRegex(")
    assert "\\\\p{L}" in body, "the word boundary is no longer Unicode-aware"
    assert "(?<!" in body, "the lookbehind boundary is gone"
    # …and \b survives only as the fallback for an engine without lookbehind.
    lookaround = body.index("(?<!")
    fallback = body.index("\\\\b")
    assert lookaround < fallback, "\\b is used before the Unicode boundary"


def test_replacement_runs_on_text_nodes_never_on_markup():
    """Searching the serialised HTML would let a query like "em" rewrite <em>
    into <kupolen>, and a query with a quote could break an attribute."""
    body = _fn_body(MAIN_TS, "function compareFindReplaceInEl(")
    assert "createTreeWalker" in body and "SHOW_TEXT" in body, \
        "the replacement no longer walks text nodes"
    assert "innerHTML" not in body, \
        "the replacement touches serialised markup"


def test_matches_are_marked_without_touching_the_dom():
    """THE bug this shape prevents: the save reads a row's markup, so a <mark>
    wrapped around a matched word would be written into the overlay and from
    there into the finished book — the echo-badge bug (D-408) again. The
    furniture strip cannot rescue it either: that removes an element WITH its
    children, and here the children are the book's own prose.

    The Custom Highlight API paints ranges and creates no element at all."""
    body = _fn_body(MAIN_TS, "function compareMarkMatches(")
    assert "CSS.highlights.set" in body, "matches are no longer painted as ranges"
    assert "createElement" not in body, \
        "the search is inserting a node into the book's paragraphs"
    assert "innerHTML" not in body
    assert "::highlight(cmp-find)" in STYLES, "the painted ranges have no style"


def test_the_highlight_api_is_feature_detected():
    """WebKit has had it since Safari 17.2 and Chromium since 105, but WebView2
    on Windows ships behind that. The honest degradation is the block-level ring
    the jump already draws — not a dead search box."""
    src = MAIN_TS[MAIN_TS.index("const COMPARE_CAN_HIGHLIGHT"):][:400]
    assert '"highlights" in CSS' in src
    body = _fn_body(MAIN_TS, "function compareMarkMatches(")
    assert "if (!COMPARE_CAN_HIGHLIGHT) return" in body


def test_the_marks_are_repainted_when_their_nodes_are_replaced():
    """A Range holds live node references and every chapter change replaces
    every node it could point at."""
    body = _fn_body(MAIN_TS, "function compareRenderChapter(")
    assert "compareMarkMatches()" in body, \
        "a redrawn chapter keeps ranges into nodes that no longer exist"
    src = MAIN_TS[MAIN_TS.index('compareRight.addEventListener("input"'):][:600]
    assert "compareClearMatchMarks()" in src, \
        "typing moves the text under the marks and they are left painted"


def test_the_match_stepper_walks_the_whole_book():
    """The hit list below shows the first 300; a book can hold more, and the
    matches worth reaching are as often in chapter 30 as chapter 1."""
    body = _fn_body(MAIN_TS, "function compareStepMatch(")
    assert "compareJumpToBlock(hit.chapter, hit.block" in body, \
        "the stepper no longer changes chapter to reach a match"
    assert "% n" in body, "the stepper no longer wraps"
    assert "compareFindCursor < 0" in body, \
        "the first press lands on the second match rather than the first"


def test_the_stepper_cursor_does_not_survive_a_different_search():
    """It is an index into the hit list, and a new query builds a new list — the
    same number would name an unrelated paragraph."""
    body = _fn_body(MAIN_TS, "function compareRunFind(")
    assert "const wasAt = compareFindHits[compareFindCursor]" in body
    assert "findIndex(" in body, \
        "the cursor is dropped even when the same paragraph still matches"
    assert "h.chapter === wasAt.chapter && h.block === wasAt.block" in body


def test_replacing_everywhere_asks_first_and_the_question_carries_the_count():
    """The widest action in the dialog, and it rewrites paragraphs in chapters
    the user has never opened. Reading a figure and agreeing to it are different
    acts."""
    body = _fn_body(MAIN_TS, "async function compareReplaceEverywhere(")
    ask = body.index("tauriConfirm(")
    write = body.index('invoke<')
    assert ask < write, "the replacement runs before the question is answered"
    assert "if (!go) return" in body, "the answer is not honoured"
    assert "count: compareFindTotal" in body, "the question omits the count"

    # The ternary sits above the key, so the window has to reach backwards.
    at = MAIN_TS.index("compare.find.replaceAllN")
    src = MAIN_TS[at - 300:at + 200]
    assert "compareFindTotal > 0" in src, \
        "the button no longer carries the number it is about"


def test_the_replace_undo_records_chapters_that_had_no_overlay():
    """The backend reads a chapter present with an empty block list as "revert
    this chapter" and a chapter absent as "leave it alone". A replacement that
    put the FIRST edit into a chapter has to be undone by the first reading —
    omitting it would leave the replacement standing there."""
    body = _fn_body(MAIN_TS, "async function compareReplaceEverywhere(")
    assert "undo.push({ chapter_id: ch.chapter_id, blocks: keep })" in body, \
        "the undo no longer snapshots the chapter's prior overlay"
    # `keep` is the stored overlay — empty for an untouched chapter, which is
    # exactly the instruction that reverts it.
    assert "const keep = compareStoredBlocks(ch)" in body

    impl = SIDECAR[SIDECAR.index("def _save_book_edits_impl("):]
    impl = impl[:impl.index("\ndef ", 10)]
    flat = " ".join(impl.split())
    assert "empty block list is a revert of that chapter" in flat, \
        "the backend contract the undo relies on is no longer stated"


def test_the_replace_undo_is_armed_only_after_the_backend_accepted():
    body = _fn_body(MAIN_TS, "async function compareReplaceEverywhere(")
    fail = body.index("if (!res || res.ok === false)")
    arm = body.index("compareLastReplace = {")
    assert fail < arm, "an undo is offered for a replacement that may not have run"


def test_the_replace_undo_is_withdrawn_when_anything_else_moves():
    """It holds a snapshot of specific overlays. Once something else has changed
    an edit, restoring that snapshot deletes the newer work — silently, and in
    chapters the user is not looking at."""
    for fn, why in [
        ("async function compareSaveChapterEdits(", "a typed edit"),
        ("async function compareTermCommit(", "the term sweep"),
        ("async function compareRevertBook(", "undoing the whole book"),
    ]:
        body = _fn_body(MAIN_TS, fn)
        assert "compareDropReplaceUndo()" in body, \
            f"{why} leaves a stale replace-undo armed"

    # …but not on every blur: the save runs whenever focus leaves a paragraph,
    # and withdrawing the offer because the caret moved would take it away
    # before the user had read the sentence offering it.
    save = _fn_body(MAIN_TS, "async function compareSaveChapterEdits(")
    line = next(l for l in save.splitlines() if "compareDropReplaceUndo()" in l)
    assert "if (changed)" in line, \
        "the undo is withdrawn by a save that changed nothing"


def test_the_replace_undo_refuses_to_cross_the_pass_boundary():
    """A replacement is filed against one pass; the pairing decides which pass is
    on screen. Undoing across that boundary writes the draft's overlays over the
    polished ones."""
    body = _fn_body(MAIN_TS, "async function compareUndoReplace(")
    assert "undo.passKind !== compareEditPass()" in body
    assert "passKind: undo.passKind" in body, \
        "the undo is written to whichever pass happens to be showing"


def test_the_replace_undo_goes_through_the_same_save_as_everything_else():
    """Same path as a typed edit and as the replacement itself — an undo that
    wrote overlays its own way would be a second, subtly different editor."""
    body = _fn_body(MAIN_TS, "async function compareUndoReplace(")
    assert '"save_book_edits"' in body
    assert "compareReloadEdits(entry.epub_id)" in body, \
        "the screen is not re-read from disk after the undo"


def test_the_original_column_is_never_replaceable():
    """The original is the author's book. Searching it is useful; rewriting it
    is not something this app may offer."""
    body = _fn_body(MAIN_TS, "function compareRenderFindResults(")
    assert "compareFindReplaceRow.hidden = !searchingRight" in body
    assert "!searchingRight ||" in body, \
        "Replace everywhere is enabled while searching the original"


def test_replace_re_sends_the_edits_it_is_keeping():
    """The book-wide save REPLACES each chapter's whole overlay, so an existing
    edit left out of the payload would be silently dropped by a replacement
    somewhere else in the same chapter."""
    body = _fn_body(MAIN_TS, "async function compareReplaceEverywhere(")
    assert "compareStoredBlocks(ch)" in body, \
        "a replacement no longer reads the edits already on this chapter"
    # …and that helper is where the reading now lives. Extracted because the
    # undo needs exactly the same list — the chapter as it stood before.
    # Sliced rather than brace-matched: the signature's return type is itself an
    # object literal, so the first `{` after the name is not the body's.
    helper = MAIN_TS[MAIN_TS.index("function compareStoredBlocks("):][:700]
    assert "compareEditsForChapter(ch)" in helper
    assert "sort((a, b) => a.idx - b.idx)" in helper, \
        "the kept edits are no longer in the document order the backend resolves in"
    assert "for (const e of keep)" in body, \
        "the edits a replacement did not touch are no longer re-sent"
    assert "replaced.has(key(e.was, e.occurrence))" in body, \
        "a paragraph the replacement rewrote is still also sent as a kept edit"
    # Keyed on text AND occurrence: a book can repeat a paragraph verbatim and
    # have both copies edited differently, and a text-only key collapses them.
    assert "const key = (was: string, occ: number)" in body, \
        "kept edits are keyed on text alone — duplicate paragraphs would collapse"


def test_replace_reloads_from_disk_rather_than_assuming(tmp_path=None):
    body = _fn_body(MAIN_TS, "async function compareReplaceEverywhere(")
    assert "compareReloadEdits(" in body, \
        "the screen no longer reconciles with what the backend stored"


def test_replace_goes_through_one_call_for_the_whole_book():
    body = _fn_body(MAIN_TS, "async function compareReplaceEverywhere(")
    assert '"save_book_edits"' in body, \
        "a replacement spawns the sidecar once per chapter again"


def test_search_state_does_not_survive_into_another_book():
    body = _fn_body(MAIN_TS, "async function openCompareDialog(")
    assert "compareFindHits = []" in body
    assert "compareFindQ.value = \"\"" in body


def test_the_find_controls_exist_in_the_dialog():
    for el in ("compare-find", "compare-find-q", "compare-find-r",
               "compare-find-side", "compare-find-case", "compare-find-word",
               "compare-find-apply", "compare-find-results"):
        assert f'id="{el}"' in INDEX_HTML, f"{el} is missing from the dialog"


def test_undoing_the_whole_book_asks_first_and_names_the_number():
    """The only action in the dialog that discards work the user cannot get back
    by pressing the same button again."""
    body = _fn_body(MAIN_TS, "async function compareRevertBook(")
    assert "tauriConfirm(" in body, "undoing the whole book no longer asks"
    assert "count: book" in body, "the confirmation does not say how much is lost"
    assert '"clear_book_edits"' in body


def test_undoing_the_whole_book_is_offered_only_when_it_differs_from_the_chapter():
    """Beside a chapter undo that would do exactly the same thing, a second
    button is a choice with no difference and a far worse failure mode if the
    wrong one is picked."""
    body = _fn_body(MAIN_TS, "function compareRenderEditState(")
    assert "chapters <= 1 && chapter === book" in body, \
        "the book-wide undo shows even when it is identical to the chapter undo"


def test_the_dialog_is_sized_for_working_in():
    """It became an editing surface; the two things that decide whether proofing
    a book in it is bearable are how much text is on screen and how much of it is
    the chapter you are in."""
    css = (Path(__file__).resolve().parents[1] / "src" / "styles.css").read_text(encoding="utf-8")
    block = css[css.index(".compare-dialog {"):css.index(".compare-toolbar {")]
    assert "98vw" in block, "the dialog is narrow again"
    assert "height: 94vh" in block, \
        "the dialog sizes to its content again — chapters resize the window"


# ── pair levelling and row density (refinement brief, phase 4) ──────────────

def test_the_levelling_clears_itself_before_it_measures():
    """The padding it writes becomes part of the next pass's "natural" height.
    Not cleared first, each render would add the previous render's fill again
    and the columns would ratchet taller every time the chapter was redrawn."""
    body = _fn_body(MAIN_TS, "function compareEqualisePairs(")
    clear = body.index('removeProperty("--cmp-fill")')
    assert clear < body.index("getBoundingClientRect"), \
        "the levelling measures its own previous padding as natural height"
    # …and it bails AFTER clearing, so an unpairable chapter is left clean
    # rather than wearing the last pairable one's fill.
    assert clear < body.index("L.length !== R.length"), \
        "a chapter that cannot be paired keeps the previous chapter's padding"


def test_the_levelling_reads_every_row_before_it_writes_any():
    """A write between two reads forces the browser to lay the whole column out
    again — once per row, on a 600-paragraph chapter."""
    body = _fn_body(MAIN_TS, "function compareEqualisePairs(")
    first_write = body.index('setProperty("--cmp-fill"')
    assert body.rindex("getBoundingClientRect") < first_write, \
        "the levelling interleaves reads and writes"


def test_the_levelling_writes_a_variable_and_never_a_node():
    """Two rules at once. The sheet keeps ownership of the row's real padding,
    so `--cmp-fill` can only ever ADD to it — and it is an attribute, not a
    child, because the save reads `row.innerHTML` and anything parked inside a
    row is written into the finished book (D-408)."""
    body = _fn_body(MAIN_TS, "function compareEqualisePairs(")
    assert "style.paddingBottom" not in body, \
        "the levelling took the row's padding away from the style sheet"
    assert "appendChild" not in body and "createElement" not in body, \
        "the levelling puts a node inside a row — that node lands in the EPUB"
    assert "var(--cmp-fill, 0px)" in STYLES, \
        "nothing reads the fill, so the levelling computes and does not apply"


def test_the_levelling_skips_rows_the_filter_hid():
    """A `display: none` row reports a zero rect, so a hidden row between two
    visible ones makes the span of the row above it meaningless — and the
    padding computed from it lands on a visible paragraph."""
    body = _fn_body(MAIN_TS, "function compareEqualisePairs(")
    assert 'classList.contains("cmp-row-filtered")' in body


def test_nothing_is_measured_before_the_pairs_are_levelled():
    """Every row top below an uneven pair moves when the shorter side is padded
    out — so geometry taken first describes a layout that no longer exists, and
    every strip mark and gutter mark plotted from it is in the wrong place."""
    for fn in ("function compareRenderChapter(", "function compareApplyEditedFilter("):
        body = _fn_body(MAIN_TS, fn)
        assert body.index("compareEqualisePairs()") < body.index("compareMeasureGeom()"), \
            f"{fn} measures before it levels"


def test_the_row_rhythm_stays_out_of_the_padding_shorthand():
    """The row's BOTTOM padding belongs to the rhythm and to the levelling's
    fill. A shorthand anywhere else on the row silently reclaims it, and the
    levelling would go on being computed and stop being applied."""
    rule = STYLES[STYLES.index(".cmp-editing [data-cmp-block] {"):]
    rule = rule[:rule.index("}")]
    assert "padding:" not in rule, "the editing rule reclaimed the row's bottom padding"
    assert "padding-top" in rule and "padding-inline" in rule


def test_the_hairline_has_no_last_child_exemption():
    """It would be asymmetric, which is the one thing this line cannot be: the
    gutter layer is the right column's last DOM child, so the last ROW is
    `:last-child` on the left and not on the right."""
    assert "[data-cmp-block]:last-child" not in STYLES, \
        "the closing hairline is drawn in one column and not the other"


def test_the_tightened_rhythm_is_the_default_and_the_flag_is_the_opt_out():
    """`ui_flag_get` returns false for everyone who has never touched this, so
    the stored flag has to mean "give me the old roominess" — not "give me the
    new tightness", which would leave the default unchanged for every existing
    reader while claiming to have changed it."""
    assert 'COMPARE_DENSITY_FLAG = "compareRoomyRows"' in MAIN_TS
    assert "let compareRoomyRows = false;" in MAIN_TS
    # The one `.compare-columns` block, not a second one declaring the same
    # selector — two rules with one selector is where the halves drift apart.
    assert STYLES.count(".compare-columns {") == 1, \
        "the row rhythm is declared in a second .compare-columns block"
    base = STYLES[STYLES.index(".compare-columns {"):]
    base = base[:base.index("}")]
    assert "--cmp-row-gap: 0.48em" in base, "the default rhythm is not the tightened one"
    roomy = STYLES[STYLES.index(".compare-columns.cmp-roomy {"):]
    roomy = roomy[:roomy.index("}")]
    assert "--cmp-row-gap: 0.7em" in roomy, "the opt-out no longer restores the old rhythm"


def test_changing_the_density_re_levels_the_pairs():
    """`--cmp-fill` holds a pixel difference measured at the old rhythm, and
    every row's natural height just changed. Left alone, the columns would come
    out of alignment in the act of making them denser."""
    body = _fn_body(MAIN_TS, "async function compareSetDensity(")
    assert body.index("compareApplyDensity()") < body.index("compareEqualisePairs()")
    for after in ("compareMeasureGeom()", "compareRenderStrip()", "compareRenderGutter()"):
        assert after in body, f"{after} is not redone after the rhythm changed"
    assert 'invoke("ui_flag_set", { name: COMPARE_DENSITY_FLAG' in body, \
        "the choice does not survive a restart"


# ── header hierarchy and the rename (layout brief, phase 1) ─────────────────

def test_the_book_is_the_heading_and_the_tool_is_the_label():
    """You arrive here from a library of books with one of them in mind, so the
    question the top of this dialog has to answer is which book — not what the
    screen is called, which you answered by clicking. The old order had a 20px
    view name over an unstyled <p> holding the title: `.modal-sub` had no rule
    anywhere in the sheet."""
    head = INDEX_HTML[INDEX_HTML.index('<dialog id="compare-dialog"'):]
    head = head[:head.index("</header>")]
    assert '<h2 id="compare-sub"' in head, "the book title is not the heading"
    assert 'id="compare-title" class="compare-eyebrow"' in head, \
        "the view name is not the small label above it"
    assert head.index('id="compare-title"') < head.index('id="compare-sub"'), \
        "the label sits below the thing it labels"
    # Both, in that order: a screen reader still announces the tool, then the book.
    assert 'aria-labelledby="compare-title compare-sub"' in head
    assert "compare-booktitle" in STYLES and ".compare-eyebrow" in STYLES


def test_the_view_is_named_the_same_thing_everywhere():
    """A view called one thing in the library menu and another in its own header
    is two views to the reader. Display strings only — the i18n KEYS still say
    `compare_versions`, because a key is an identifier and renaming it churns
    42 locale files to change nothing anybody reads."""
    import json as _json
    en = _json.loads(
        (Path(__file__).resolve().parents[1] / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    name = "Compare & Edit"
    for key in ("compare.title", "library.action.compare_versions"):
        assert en[key] == name, f"{key} does not say {name!r}"
    for key in ("polish.edits.buildHint", "library.action.compare_versions.title"):
        assert "Compare versions" not in en[key], \
            f"{key} still calls the view by its old name"


# ── toolbar hierarchy (layout brief, phase 2) ───────────────────────────────

def test_the_file_writing_action_is_the_only_filled_control():
    """Build EPUB… is the end of the workflow this view exists for, and it was a
    ghost button indistinguishable from the view switches beside it."""
    # rindex: the shared toolbar-metrics block lists `.compare-build` too, and
    # the standalone rule is the later of the two.
    rule = STYLES[STYLES.rindex(".compare-build {"):]
    rule = rule[:rule.index("}")]
    assert "background: var(--action)" in rule, "the primary action is not filled"
    for state in (".compare-build:hover", ".compare-build:active"):
        assert state in STYLES, f"{state} has no state of its own"
    # One selector, one rule — a second `.compare-export {` block is where the
    # two halves drift apart, which is the defect this sweep just fixed twice.
    assert STYLES.count(".compare-export {") == 1
    export = STYLES[STYLES.index(".compare-export {"):]
    export = export[:export.index("}")]
    assert "border: 1px solid var(--border)" in export and "background: none" in export, \
        "Export is no longer the outlined alternative to Build"


def test_the_action_colour_is_not_the_accent_and_not_a_new_hue():
    """Two constraints at once. It cannot be `--accent`: inside this view the
    accent already MEANS edited (`--edited` IS the accent — row tints, gutter
    pencils, chips), so a solid accent button competes with a live signal, and
    cream on it is 4.73:1. And it cannot be a new hue: a desaturated green was
    tested against the palette and rejected for being the app's only green,
    spent on one button. A deeper tone of the same hue, 9.05:1."""
    assert re.search(r"^\s*--action:\s*#5A4326;", STYLES, re.M), \
        "the action tone changed without its measurement being redone"
    dark = STYLES[STYLES.index("@media (prefers-color-scheme: dark)"):]
    assert "--action:        #C9A463;" in dark, \
        "dark mode has no action tone — a dark fill on a dark ground"
    for name in ("--action-ink", "--action-hover", "--action-active"):
        assert STYLES.count(name + ":") >= 2, f"{name} is missing from one theme"


def test_the_toolbar_is_one_row_of_one_size():
    """Three heights and two radii in one row is what made this read as parts
    rather than as a design. The transparent border on the borderless ones is
    load-bearing: without it they sit two pixels short of their neighbours."""
    block = STYLES[STYLES.index(".compare-findbtn,"):]
    block = block[:block.index("}")]
    for prop in ("padding: 0.25rem 0.7rem", "font-size: 12.5px",
                 "border-radius: var(--cmp-r-control)", "border: 1px solid transparent"):
        assert prop in block, f"the shared toolbar metric {prop!r} is gone"


# ── collapse and resize (layout brief, phase 3) ─────────────────────────────

def test_the_collapsed_findings_bar_keeps_every_count():
    """A findings bar that could hide a nonzero count would be worse than one
    that takes the room. Collapsing drops the PROSE — the label — and nothing
    else; the mark and the value stay, and nothing leaves the DOM.

    Measured: on a 900px window with six findings the bar goes 105px → 38px,
    which is three lines of the text it was sitting on top of."""
    assert ".compare-quality.is-collapsed .compare-chip-label { display: none; }" in STYLES
    for kept in (".compare-chip-value", ".compare-chip {"):
        rule = ".compare-quality.is-collapsed " + kept
        assert f"{rule} {{ display: none" not in STYLES, \
            f"collapsing hides {kept}, which is a finding rather than a word"
    body = _fn_body(MAIN_TS, "function compareApplyQualityCollapsed(")
    assert "compareTogglePanel(compareOpenPanel)" in body, \
        "a collapsed bar can sit above an open drawer — the same cost, less said"


def test_the_rail_width_is_clamped_in_one_place():
    """Three callers move it — the drag, the arrow keys and the loader — and a
    value stored on a wider window is exactly the case that needs the clamp. So
    the clamp is in the setter, not at the call sites."""
    body = _fn_body(MAIN_TS, "function compareSetRailWidth(")
    assert "COMPARE_RAIL_W_MAX" in body and "COMPARE_RAIL_W_MIN" in body
    for caller in ("function compareLoadRailWidth(", "function compareInitRailGrip("):
        assert "compareSetRailWidth(" in _fn_body(MAIN_TS, caller), \
            f"{caller} sets the width without going through the clamp"


def test_the_grip_captures_the_pointer_and_answers_the_keyboard():
    """The pointer leaves a 6px track on the first move — without capture the
    drag ends there. And a separator with no keyboard path is a control the
    people who need it most cannot reach."""
    body = _fn_body(MAIN_TS, "function compareInitRailGrip(")
    assert "setPointerCapture" in body and "releasePointerCapture" in body
    assert '"pointercancel"' in body, "a cancelled drag leaves the body in resize mode"
    assert "ArrowLeft" in body and "ArrowRight" in body
    assert 'role="separator"' in INDEX_HTML[INDEX_HTML.index('id="compare-rail-grip"') - 200:
                                           INDEX_HTML.index('id="compare-rail-grip"') + 200]
    # Narrow windows drop the rail; a grip left behind becomes a 6px strip
    # above the text, because the remaining tracks stack as rows.
    narrow = STYLES[STYLES.index("@media (max-width: 900px)"):]
    assert ".compare-rail-grip { display: none; }" in narrow[:narrow.index("@media", 10)]


def test_a_dragged_width_re_levels_and_re_measures():
    """The columns are narrower or wider, so every paragraph just re-wrapped —
    the same invalidation the window-resize handler answers."""
    body = _fn_body(MAIN_TS, "function compareInitRailGrip(")
    for after in ("compareEqualisePairs()", "compareMeasureGeom()",
                  "compareRenderStrip()", "compareRenderGutter()"):
        assert body.count(after) >= 2, \
            f"{after} is missing from the drag end or the keyboard path"


def test_numeric_preferences_do_not_share_the_terms_gate_s_file():
    """`ui_flags.json` is typed `HashMap<String, bool>` and holds
    `termsAcceptedV<N>`. Loosening that map to take numbers changes how the file
    parses, and a parse that goes wrong there re-gates every user on the Terms
    of Use. A second file cannot do that to the first one."""
    root = Path(__file__).resolve().parents[1] / "src-tauri" / "src"
    prefs = (root / "ui_prefs.rs").read_text(encoding="utf-8")
    assert "ui_prefs.json" in prefs and "HashMap<String, f64>" in prefs
    assert "HashMap<String, bool>" in (root / "ui_flags.rs").read_text(encoding="utf-8"), \
        "ui_flags was widened after all — the terms gate now shares a parser"
    lib = (root / "lib.rs").read_text(encoding="utf-8")
    for cmd in ("ui_pref_get_num", "ui_pref_set_num"):
        assert f"fn {cmd}(" in lib and f"            {cmd}," in lib, \
            f"{cmd} is defined but never registered, or the reverse"
    # A NaN width would collapse the pane it sizes, with no way for a caller to
    # notice it in a layout value.
    assert "is_finite()" in prefs


# ── the header gets out of the way (layout brief, phase 4) ──────────────────

def test_three_of_the_four_scroll_outcomes_were_already_true():
    """Measured before deciding, and it decided the phase. A page-scroll
    conversion was meant to deliver four things; the fixed frame already gives
    three. The toolbar never scrolls because it sits outside the scrollers, the
    column heads are already `position: sticky` inside their columns, and the
    rail already has its own internal scroll. Only the header's 89px was real.

    This test pins the three so a future change cannot quietly remove one and
    make the conversion look necessary again."""
    head = STYLES[STYLES.index(".compare-col-head {"):]
    assert "position: sticky" in head[:head.index("}")], \
        "the column heads stopped being sticky"
    rail = STYLES[STYLES.index(".compare-rail-list {"):]
    assert "overflow-y: auto" in rail[:rail.index("}")], \
        "the rail lost its own scroll and now rides the page"
    inner = STYLES[STYLES.index(".compare-inner {"):]
    assert "height: 94vh" in inner[:inner.index("}")], \
        "the frame is no longer fixed — the toolbar now scrolls away with it"


def test_the_condense_thresholds_cannot_oscillate():
    """Condensing GROWS the columns by the height it frees, which moves the
    scroll — so one threshold would sit exactly where its own effect crosses it.
    The gap is chosen against the MEASURED reclaim, so a clamp at the bottom
    cannot carry scrollTop across both. Not unlikely — impossible.

    The reclaim is a property of the header and it changed when the header
    became one band: 38px when it was three stacked rows (89 → 51), 17px now
    (52 → 35, measured in the dev harness on a real scroll with a paint forced,
    so the number is the settled one). The bound below is that measurement. Re-measure
    it if the header's shape changes again — a stale number here would pass a
    gap that has stopped clearing the real recovery."""
    on = int(re.search(r"COMPARE_CONDENSE_ON = (\d+)", MAIN_TS).group(1))
    off = int(re.search(r"COMPARE_CONDENSE_OFF = (\d+)", MAIN_TS).group(1))
    assert on - off > 17, \
        "the hysteresis gap no longer clears the height the header gives back"
    body = _fn_body(MAIN_TS, "function compareUpdateCondensed(")
    assert "COMPARE_CONDENSE_MIN_RANGE" in body, \
        "a chapter with nothing to scroll now pops its header for one wheel click"
    assert "if (next === compareCondensed) return" in body, \
        "the class is rewritten on every scroll event"


def test_the_condensed_header_still_says_which_book():
    """A dialog that stops naming the book it is showing is the defect the
    header rebuild just fixed. What goes is the eyebrow and the provenance
    line — the screen you know you are on, and a fact you read once."""
    assert ".cmp-condensed .compare-eyebrow," in STYLES
    assert ".cmp-condensed .compare-meta { display: none; }" in STYLES
    booktitle = STYLES[STYLES.index(".cmp-condensed .compare-booktitle {"):]
    booktitle = booktitle[:booktitle.index("}")]
    assert "display: none" not in booktitle, "the condensed header drops the book"
    assert "font-size" in booktitle


def test_the_condense_listener_does_not_wait_for_a_book():
    """The scroll SYNC is wired on first open behind `compareScrollWired`. This
    needs no book — the columns are in the HTML from the start — and wiring it
    at startup is also what let it be exercised without one."""
    startup = MAIN_TS[MAIN_TS.index("compareInitRailGrip();"):][:900]
    assert 'compareRight.addEventListener("scroll", compareUpdateCondensed' in startup
    assert 'compareLeft.addEventListener("scroll", compareUpdateCondensed' in startup
    opener = _fn_body(MAIN_TS, "async function openCompareDialog(")
    assert "compareUpdateCondensed" not in opener, \
        "the condense is wired twice — once per open, so N opens means N handlers"


# ── the radius scale (layout brief, phase 5) ────────────────────────────────

def test_the_view_has_four_radii_and_a_rule_for_which_is_which():
    """It had ELEVEN — 1, 2, 3, 4, 5, 6, 7, 8, 0, 50% and 999px — including
    three separate radii for things that are all just buttons."""
    for token in ("--cmp-r-mark: 3px", "--cmp-r-control: 7px"):
        assert token in STYLES, f"{token} is gone"
    # Every control in the view resolves to the one control radius.
    # `.compare-editbtn` is not in this list any more because it no longer
    # exists: the edit toggle became one half of a Read/Edit segment and wears
    # `.compare-seg` / `.compare-seg-btn`, which are still checked here. The
    # rule it was pinning did not go anywhere — the control it was pinning did.
    for sel in (".compare-seg", ".compare-density",
                ".compare-qcollapse", ".compare-find-q", ".compare-chip",
                ".compare-jump", ".cmp-blockbar-btn"):
        rule = STYLES[STYLES.index(sel + " {"):]
        rule = rule[:rule.index("}")]
        if "border-radius" not in rule:
            continue
        assert "var(--cmp-r-control)" in rule, \
            f"{sel} carries a hand-written radius again"


def test_prose_is_not_rounded_like_a_control():
    """The row treatments keep their own 5px and the strip's ticks keep 2px.
    They wrap PROSE, not interface — rounding a paragraph like a button makes it
    look clickable, and a 3px radius on a 3px-tall tick is a lozenge."""
    for sel in ("[data-cmp-block].cmp-row-paired", ".compare-strip-mark"):
        rule = STYLES[STYLES.index(sel + " {"):]
        rule = rule[:rule.index("}")]
        assert "var(--cmp-r-control)" not in rule, \
            f"{sel} was rounded like a button"


def test_the_keyboard_and_the_tooltips_survived_the_layout_change():
    """The shortcuts hang off the DIALOG, so restructuring the header and the
    toolbar inside it cannot reach them — pinned so a future restructure that
    DOES move them is caught here."""
    keys = MAIN_TS[MAIN_TS.index('compareDialog.addEventListener("keydown"'):][:2600]
    for shortcut in ('e.key === "Enter"', 'e.key === "s"', 'e.key === "f"',
                     'e.key === "Escape"'):
        assert shortcut in keys, f"{shortcut} is no longer handled"
    # Cmd+Enter still scrolls the next paragraph into view — that depends on the
    # column being a scroller, which phase 4 deliberately left alone.
    assert 'next.scrollIntoView({ block: "center" })' in keys
