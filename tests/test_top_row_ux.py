"""Book / Languages / Speed — the top row's claims and its two doors.

docs/BOOK_LANGUAGES_SPEED_UX_INVESTIGATION.md. Every assertion below stands for
a specific way the row told the user something that was not true, or made a
control hard to read. The catalogue (en.json) is the authority on copy: the
markup is only a pre-boot fallback that translateDOM overwrites.
"""
from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src" / "styles.css").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))

# styles.css with comments stripped — every "is this rule gone?" assertion has
# to survive a comment that explains WHY it is gone (which names the selector).
CSS_BARE = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)

# main.ts, same treatment and for the same reason: this repo documents a removal
# where it happened, so the comment recording that `batch.slaCopy` is gone
# contains the string "batch.slaCopy" and fails a naive absence check. Line
# comments only where the line STARTS with `//`, so a "https://" inside a string
# literal is never mistaken for one.
TS_BARE = re.sub(r"^\s*//.*$", "", re.sub(r"/\*.*?\*/", "", TS, flags=re.S), flags=re.M)


def _fn(src: str, sig: str) -> str:
    """The body of a top-level function, brace-matched."""
    i = src.index(sig)
    depth, j = 0, src.index("{", i)
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise AssertionError(f"unbalanced braces after {sig!r}")


# ── 1. The idle screen stops vouching for a file that is gone ───────────────

def test_clearing_the_form_forgets_the_detected_language():
    """The bug the user's idle screenshot caught: "Translating English
    (detected) → Swedish" with no book on screen. updateLangSummary already had
    the right guard — it compares the select against `detectedSourceLang` and
    drops the marker when they diverge — but clearTranslateForm reset neither
    the variable nor the rendered line, so the claim outlived its evidence."""
    fn = _fn(TS, "function clearTranslateForm(")
    assert "detectedSourceLang = null" in fn, \
        "clearing the form no longer forgets which language was detected"
    assert "updateLangSummary()" in fn, \
        "the summary line is not re-rendered, so the stale text stays on screen"


def test_the_detection_marker_has_exactly_one_writer():
    """Two copies of "should we say (detected)?" is how the guard and the clear
    path got out of step in the first place. The marker may be decided in ONE
    place and read from anywhere.

    That place is `detectedSourceMark`, extracted out of updateLangSummary when
    the Simple flow's language row became its second reader — a second reader is
    exactly the pressure that produced the original second copy, so it got a
    function to call instead of a rule to restate."""
    writers = [m for m in re.finditer(r't\("languages\.detected"\)', TS)]
    assert len(writers) == 1, \
        f"languages.detected is written from {len(writers)} places, expected 1"
    owner = _fn(TS, "function detectedSourceMark(")
    assert 't("languages.detected")' in owner, \
        "the marker moved out of detectedSourceMark — the guard moved with it?"
    # The guard is the whole point of the single writer: without it the mark
    # claims a detection after the user has picked a different source language.
    assert "detectedSourceLang" in owner, \
        "detectedSourceMark no longer checks what was actually detected"
    assert "detectedSourceMark(" in _fn(TS, "function updateLangSummary("), \
        "updateLangSummary stopped reading the one writer"


# ── 2. The glossary's bill lives with the glossary ──────────────────────────

def test_the_long_book_cost_tip_renders_beside_the_option_it_prices():
    """It used to be appended to the translatability scorecard — three of five
    lines under a header reading "Looks good to translate", about a section-5
    decision. Toggling Auto-glossary then changed the height of a panel three
    sections up, usually off-screen from the control that caused it."""
    fn = _fn(TS, "function appendGlossaryCoverage(")
    assert "glossary-sub" in fn, \
        "the tip no longer targets the glossary panel"
    assert "translatabilityPanel" not in fn, \
        "the tip is back in the book's health scorecard"
    assert "long-book-cost-tip" in fn, "the tip lost its class"


def test_the_tip_still_removes_its_own_previous_copy():
    """It is re-rendered on every estimate refresh and on the toggle. Without a
    remove-first it would stack one paragraph per keystroke."""
    fn = _fn(TS, "function appendGlossaryCoverage(")
    remove_at = fn.index(".long-book-cost-tip")
    append_at = fn.index("appendChild")
    assert remove_at < append_at, "the tip appends before clearing the old copy"
    assert "?.remove()" in fn


def test_the_tip_keeps_every_gate_it_had():
    """The move is presentational. The three conditions that decide WHETHER a
    book gets the tip are measured (D-288) and must survive it."""
    fn = _fn(TS, "function appendGlossaryCoverage(")
    for gate in ("glossaryToggle.checked", "proper_noun_estimate",
                 "COVERAGE_MIN_ENTITIES", "glossary_coverage", "COVERAGE_LOW"):
        assert gate in fn, f"the tip lost its {gate} gate"


def test_the_scorecard_style_for_the_tip_is_gone():
    """A dead rule for a class nothing emits is a trap: the next person to add
    `.tp-coverage` gets a silently styled element in the wrong panel."""
    assert ".tp-coverage" not in CSS_BARE, ".tp-coverage is back in the CSS"
    # Anchored on the brace: a bare substring check passes against
    # `.long-book-cost-tip-XX`, which styles nothing this code emits.
    assert re.search(r"\.long-book-cost-tip\s*\{", CSS_BARE), \
        "the tip has no style rule at its new home"


# ── 3. One door per Speed header, one key for its copy ──────────────────────

def test_the_speed_header_has_a_single_help_door():
    """A bare "?" beside a labeled "How reliable?" pill, with nothing saying
    which held what — while the model section had settled on labeled pills."""
    for header_id in ("speed-info-btn", "polish-speed-info-btn"):
        assert f'id="{header_id}"' in HTML, f"{header_id} disappeared entirely"
    assert "batch-reliability-btn" not in HTML, \
        "the second Speed door is back"
    assert "batch-reliability-help-modal" not in HTML, \
        "the standalone reliability dialog is back"
    assert "batch-reliability" not in TS_BARE, \
        "main.ts still registers the retired reliability modal"


def test_the_reliability_content_survived_the_merge():
    """Deleting a door must not delete what was behind it. Both tabs keep their
    OWN reliability prose — the subjects genuinely differ (a lost translation
    vs a lost polish), which is why there are two key families, not one."""
    for prefix in ("tl", "pl"):
        for suffix in ("heading", "p1", "p2", "p3", "footer"):
            key = f"prose.pop.{prefix}.batchReliability.{suffix}"
            assert key in EN, f"{key} was dropped from the catalogue"
            # The closing quote matters: `key in HTML` also matches a typo'd
            # `…headingXX`, which renders as a raw key on screen.
            assert re.search(re.escape(key) + r'["; ]', HTML), \
                f"{key} is in the catalogue but on no screen"


def test_the_batch_meta_copy_has_one_key_and_no_writer():
    """`batch.slaCopy` held text character-identical to `speed.batch.meta` and
    was written onto the same element on every mode switch and model change — a
    vestige of when the SLA copy varied by provider. translateDOM owns that
    element; a second writer restating a static string can only drift."""
    assert "batch.slaCopy" not in EN, "the duplicate SLA key is back"
    assert "batch.slaCopy" not in TS_BARE, "something still reads the duplicate key"
    assert "updateBatchSlaCopy" not in TS_BARE, "the vestigial writer is back"
    assert "speed.batch.meta" in EN, "the surviving SLA key went missing"


def test_the_surviving_door_is_a_labeled_pill():
    """"?" next to "$ Prices" and "✦ Reasoning" one section down was the last
    bare-glyph help door in this column."""
    assert EN.get("speed.aboutBatch"), "the door has no label in the catalogue"
    for header_id in ("speed-info-btn", "polish-speed-info-btn"):
        m = re.search(r'<button[^>]*id="' + header_id + r'"[^>]*>', HTML)
        assert m and "info-btn-labeled" in m.group(0), \
            f"{header_id} is not a labeled pill"
    for gone in ("speed.reliable", "speed.reliable.aria"):
        assert gone not in EN, f"{gone} outlived the button it labelled"


# ── 4. The file row's controls ──────────────────────────────────────────────

def test_the_change_file_button_says_what_it_does():
    """"↩" reads as undo or reply — the one glyph on this row nobody guesses.
    ✕ keeps its glyph deliberately: that one IS universal."""
    m = re.search(r'<button id="change-btn"[^>]*>([^<]*)</button>', HTML)
    assert m, "the change-file button vanished"
    assert "↩" not in m.group(1), "the ambiguous glyph is back"
    assert EN.get("book.change"), "the button has no label in the catalogue"
    assert "book.change;" in m.group(0), \
        "the label is not wired to the catalogue (translateDOM would not fill it)"


def test_clearing_a_customised_book_asks_first():
    """✕ discards the chapter picker's overrides and re-do marks, and sits one
    slot from "Change file" — a misclick was minutes of picking gone, no undo."""
    fn = _fn(TS, "async function clearBookWithGuard(")
    assert "chapterOverrides.size" in fn and "retranslateIds.size" in fn, \
        "the guard no longer measures what would actually be lost"
    assert "ok = await tauriConfirm(" in fn, "the guard no longer confirms"
    assert "if (!ok) return;" in fn, \
        "the answer is collected and then ignored — the clear runs either way"
    # Both halves of the re-entrancy guard, not just the name: the `finally`
    # that resets the flag keeps the identifier alive even with the check gone.
    assert "if (clearBookConfirmPending) return;" in fn, \
        "no re-entrancy check — queued clicks stack native dialogs (D-211)"
    assert "clearBookConfirmPending = true;" in fn, \
        "the re-entrancy flag is never raised, so the check can never fire"
    assert 'clearBtn.addEventListener("click",   () => void clearBookWithGuard())' in TS, \
        "the ✕ button bypasses the guard"


def test_an_uncustomised_clear_stays_one_click():
    """A confirm on an empty form trains people to click through the one that
    matters. The dialog is for real losses only."""
    fn = _fn(TS, "async function clearBookWithGuard(")
    guard = fn[:fn.index("tauriConfirm")]
    assert "> 0" in guard, \
        "the confirm is not conditional on there being something to lose"
    assert re.search(r"if \(customised > 0\)", fn), \
        "the zero-customisation path no longer skips the dialog"


def test_the_confirm_states_the_size_of_the_loss():
    """"Are you sure?" is not information. The count is the whole reason a
    reader can answer the question."""
    msg = EN.get("book.clearConfirm", "")
    assert msg, "the confirm has no message in the catalogue"
    assert "{{count}}" in msg, "the confirm does not say how much would be lost"
    assert EN.get("book.clearConfirmTitle"), "the confirm has no title"
    fn = _fn(TS, "async function clearBookWithGuard(")
    assert "count: customised" in fn, "the count is not passed to the message"
