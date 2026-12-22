"""Proof & Fix — the invariants that would fail SILENTLY.

The view itself is exercised by using it. What these pin are the four ways it
can break without anything looking broken: a regex that throws only on old
macOS, a replacement that quietly eats the user's text, a redraw that takes the
caret out of the sentence being typed, and an undo that addresses the wrong
paragraph. Each is a thing that reads as "nothing happened" rather than as a
fault.

See docs/IMPORT_PROOFING_VIEW_INVESTIGATION.md.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX = (REPO / "index.html").read_text(encoding="utf-8")
EN = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
SOURCE_EDIT = (REPO / "app/source_edit.py").read_text(encoding="utf-8")

PROOF = MAIN[MAIN.index("// ═══ Proof & Fix"):]


def _find_all(haystack: str, needle: str) -> list[int]:
    """Every offset of `needle`, not just the first. A breakpoint can be shared
    by two views, and a lookup that takes the first hit is asserting about the
    order of the stylesheet rather than about the rule it names."""
    out, at = [], haystack.find(needle)
    while at != -1:
        out.append(at)
        at = haystack.find(needle, at + 1)
    return out


def test_find_uses_no_lookbehind():
    """Lookbehind is Safari 16.4; the app's floor is macOS 12.3 (D-441).

    There the RegExp constructor throws, `proofFindPattern`'s catch returns
    null, and Find does nothing at all — on exactly the machines least able to
    report why. The whole-word case is done with a leading capture group
    instead, which is why the pattern has to say whether it added one.
    """
    assert "(?<" not in PROOF, "a lookbehind is back in the proofing view"
    assert "lead: whole" in PROOF, \
        "the pattern no longer reports whether it captured the leading character"
    assert "found.lead ? `$1" in PROOF, \
        "the captured character before a whole-word match is not put back — a " \
        "replace would eat the space, comma or quote in front of every hit"


def test_a_replacement_is_literal_text():
    """`$&` and `$1` are substitution syntax to String.replace. A user typing a
    price or a regex fragment into "Replace with" would otherwise get something
    other than what they typed, everywhere in the book, in one press.

    Scoped to the literal mode since D-707: in pattern mode a group reference is
    half the point, and the doubling is what has to be skipped there. Both
    halves are asserted, because the substring alone would survive someone
    dropping the condition in either direction.
    """
    assert 'replacement.replace(/\\$/g, "$$$$")' in PROOF
    assert 'found.pattern ? replacement : replacement.replace(/\\$/g, "$$$$")' in PROOF, \
        "the literal/pattern split on $-doubling is gone — one of the two modes " \
        "is now wrong about what a $ in the replacement box means"


def test_replace_walks_text_nodes_and_not_markup():
    """Running the pattern over a block's HTML string would let a query that
    happens to spell a tag or an attribute value rewrite the book's markup — and
    a query spanning an <em> boundary would silently not match."""
    body = PROOF[PROOF.index("function proofReplaceInHtml("):]
    body = body[: body.index("\n}\n")]
    assert "createTreeWalker" in body and "NodeFilter.SHOW_TEXT" in body
    assert ".replace(" in body and "innerHTML.replace" not in body


def test_a_text_only_save_does_not_redraw():
    """`set_block` replaces one paragraph and moves nothing. Redrawing for it is
    what took the caret out of the sentence being typed on every pause — the bug
    this view was split out after (ef67384, §1 of the investigation)."""
    body = PROOF[PROOF.index("async function proofSend("):]
    body = body[: body.index("\n}\n")]
    assert 'const structural = ops.some((o) => o.op !== "set_block");' in body
    assert "if (structural) {" in body
    assert "proofStampRows();" in body, \
        "the no-redraw path must still re-address the rows: the backend finds a " \
        "block by the text it USED to hold"


def test_every_op_that_can_be_undone_says_how_and_the_rest_say_they_cannot():
    """A delete has no inverse without `insert_block`, which is why it was added.
    The two chapter ops whose inverse cannot be addressed must disable the
    button with a reason rather than offer a press that fails."""
    assert '"insert_block"' in SOURCE_EDIT
    assert "insert_block" in SOURCE_EDIT[SOURCE_EDIT.index("BLOCK_OPS = ("):][:200]
    body = PROOF[PROOF.index("function proofInverseOf("):]
    body = body[: body.index("\n}\n")]
    for op, inverse in (("split_block", "merge_block"),
                        ("merge_block", "split_block"),
                        ("delete", "insert_block")):
        assert inverse in body, f"{op} has lost its inverse"
    # …and the two that cannot.
    assert PROOF.count("inverse: null,") >= 2
    assert EN["proof.undo.cannot"]


def test_the_merge_inverse_agrees_with_the_python_that_made_the_seam():
    """`_merge_into` swallows a trailing hyphen when the lower half starts with a
    lowercase letter — `str.islower()`, which is true of every lowercase letter
    in Unicode. A Latin-1 character class here computes the seam one character
    off on a Greek or Cyrillic book, and the undo splits in the wrong place."""
    assert "head.endsWith(\"-\") && /^\\p{Ll}/u.test(tail)" in PROOF
    assert 'head.endswith("-") and tail[:1].islower()' in SOURCE_EDIT


def test_the_toolbar_hangs_off_the_measure_and_not_the_scroller():
    """`.cmp-blockbar` is absolutely positioned and every row's `offsetTop` is
    read against its offset parent. Appended to the full-width column instead,
    the bar parks at the far right of the window — a hand's width from the
    paragraph it acts on, on any wide screen."""
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    assert ".proof-measure {" in css
    block = css[css.index(".proof-measure {"):]
    block = block[: block.index("}")]
    assert "position: relative" in block
    assert 'querySelector(".proof-measure")' in PROOF


def test_no_new_string_is_left_untranslatable():
    """en.json is the only locale file a feature change may touch — the
    42-language sweep is batched at release."""
    for key in re.findall(r't\("(proof\.[^"{]*)"', PROOF):
        assert key in EN, key


def test_the_prompt_dialog_is_reachable_from_both_views():
    """A <dialog> nested inside a CLOSED dialog is `display: none`, and
    `showModal()` on it shows nothing. Renaming a chapter from Proof & Fix would
    have hung on an invisible modal."""
    # Indentation is the tell, and it is the honest one: every top-level dialog
    # in this file sits at four spaces, and anything nested inside one is at
    # eight or more.
    line = next(ln for ln in INDEX.split("\n") if 'id="compare-prompt"' in ln)
    assert len(line) - len(line.lstrip()) == 4, \
        "the shared prompt is nested inside another dialog again"


# ── the one hint that measured well enough to ship ───────────────────────────
# Nine shape rules were run over the 31 books that exist as both a PDF and a real
# EPUB; eight were dropped on their own numbers. What makes the survivor
# shippable is that it is NARROW — it fires on zero paragraphs of the median
# correctly-typeset book. Every assertion here defends that narrowness, because
# every plausible "improvement" to this rule widens it back into the noise the
# measurement rejected.

MEASURE = (REPO / "scripts/measure_proof_hints.py").read_text(encoding="utf-8")


def test_the_hint_is_the_pair_and_never_half_of_it():
    """Measured: "starts lower-case" alone fires on 3.4% of a real book's
    paragraphs and "ends without a full stop" on 9.8% — an index is hundreds of
    the first and a list is dozens of the second. Only the two together are
    evidence, because no correctly-typeset book contains a LONG paragraph that
    stops mid-sentence followed by one that opens lower-case."""
    body = PROOF[PROOF.index("function proofIsSeam("):]
    body = body[: body.index("\n}\n")]
    # Both halves, in one condition. A rule that returned true on either would
    # be the 3.4% rule again.
    assert "PROOF_SEAM_MIN" in body, "the length floor is gone — this is the index rule again"
    assert "PROOF_TERMINAL.has" in body
    assert "toLowerCase() === head" in body
    assert "upper.heading || lower.heading" in body


def test_the_shipped_rule_and_the_measured_rule_are_the_same_rule():
    """The numbers were produced by the Python in scripts/measure_proof_hints.py.
    If the TypeScript drifts from it, the badge on screen is defended by a
    measurement of something else."""
    assert "_LONG = 200" in MEASURE
    assert "const PROOF_SEAM_MIN = 200;" in PROOF
    # The same sixteen characters count as "this sentence finished".
    py = re.search(r"_TERMINAL = set\('(.+?)'\)", MEASURE).group(1)
    py = py.replace("\\'", "'")
    ts = re.search(r"PROOF_TERMINAL = new Set\(\[(.+?)\]\);", PROOF, re.S).group(1)
    # Every element is a single character, quoted either way — `'"'` and `"'"`
    # are both in the list, so a naive alternation spans them.
    ts_chars = {a or b for a, b in re.findall(r"""\"(.)\"|'(.)'""", ts)}
    assert set(py) == ts_chars, \
        f"the two sides disagree about terminal punctuation: {set(py)} vs {ts_chars}"


def test_the_eight_rejected_rules_stay_in_the_tree_with_their_numbers():
    """Kept as code, not as a paragraph in a report: the next person to think
    "we should also flag short paragraphs" can re-run it in a minute instead of
    rediscovering that it is 71% wrong."""
    for rejected in ("r1_starts_lower", "r2a_ends_hyphen", "r2b_ends_unfinished",
                     "r3_digits_only", "r4_short_between_long",
                     "r6_says_it_again", "r9_number_welded_in"):
        assert f"def {rejected}(" in MEASURE, f"{rejected} has been deleted"
    assert "NOISE FLOOR" in MEASURE, "the column the decision was made on is gone"


def test_the_queue_carries_the_repair_and_not_only_the_diagnosis():
    """A hint that says "something is wrong here" and stops is a hint that has
    to be learnt. The queue names the keystroke that fixes it — on the button
    that makes the same correction, which is where a person looking for it is
    already pointing."""
    assert "⌥↑" in EN["proof.queue.join.title"]
    assert 'join.title = t("proof.queue.join.title")' in PROOF


def test_landing_on_a_hint_puts_the_caret_in_the_paragraph_it_repairs():
    """The fix is ⌥↑ on the lower half. Landing with the row merely scrolled
    into view makes the hint and the fix two gestures instead of one."""
    body = PROOF[PROOF.index("async function proofGoToFlag("):]
    body = body[: body.index("\n}\n")]
    assert "row.focus({ preventScroll: true })" in body


def test_a_judgement_is_never_recorded_on_this_side_alone():
    """`proofDismissed` is rebuilt from the reply and never added to locally.
    A local add would paper over a TS/Python key mismatch — the queue would look
    right for the session and ask the same question again on the next open."""
    body = PROOF[PROOF.index("async function proofQueueDismiss("):]
    body = body[: body.index("\n}\n")]
    assert "proofDismissed.add(" not in body and "proofDismissed.delete(" not in body
    assert "proofDismissed = new Set(res.dismissed ?? [])" in PROOF


def test_judging_a_hint_can_be_taken_back_without_the_whole_book():
    """"Looks fine" writes metadata, so it cannot travel through `edit_source` —
    but it is still a thing a person can press by mistake, and the only other
    way back would be "Put the book back", which throws away the session."""
    assert "undo?: () => Promise<boolean>" in PROOF
    body = PROOF[PROOF.index("async function proofUndo("):]
    body = body[: body.index("\n}\n")]
    assert "step?.undo" in body
    assert 'restore: [proofFlagPayload(flag)]' in PROOF


def test_a_join_from_the_queue_is_the_same_correction_as_the_keystroke():
    """Not a second implementation of merge: the queue navigates to the pair and
    runs the op the toolbar and ⌥↑ run, so it produces exactly one undo entry
    and the same inverse."""
    body = PROOF[PROOF.index("async function proofQueueJoin("):]
    body = body[: body.index("\n}\n")]
    assert 'proofRunOp("merge_block", row)' in body
    assert "await proofGoToFlag(flag)" in body, \
        "a correction made in a chapter the reader cannot see is one they cannot check"


# ── the three modes ──────────────────────────────────────────────────────────
# The view was reorganised around what the reader is DOING — proofreading,
# reviewing what the import flagged, judging the chapter structure — and the one
# thing that must survive that is the text: same column, same place, same
# measure in all three. Everything below defends that, or the decisions the
# modes made about where a control lives.

def test_the_text_column_is_not_touched_by_the_mode_switch():
    """The whole premise: only the SURROUNDINGS change role. A mode that moved,
    resized or re-rendered the column would make switching modes cost the
    reader their place in the book."""
    body = PROOF[PROOF.index("function proofSetMode("):]
    body = body[: body.index("\n}\n")]
    for forbidden in ("proofRenderChapter", "proofCol.replaceChildren",
                      "proofGoToChapter", "proofSetRailWidth"):
        assert forbidden not in body, \
            f"switching mode calls {forbidden} — the column is not supposed to move"


def test_the_measure_is_never_squeezed_by_the_panel():
    """Below the breakpoint the panel lies OVER the text instead of taking a
    grid track from it: 46rem is the width at which a line still reads as prose,
    and a compressed column is the one thing this view cannot afford."""
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    # The 1200px block that is ABOUT this panel, not whichever one comes first
    # in the sheet. 1200px is a shared breakpoint — Compare & Edit drops its
    # toolbar group separators at the same width, because that is where its row
    # starts wrapping — so "the first block at this width" is an assertion about
    # file order rather than about the panel.
    blocks = [
        css[m:][: css[m:].index("\n}\n")]
        for m in _find_all(css, "@media (max-width: 1200px)")
    ]
    block = next(b for b in blocks if ".proof-panel" in b)
    assert "position: absolute" in block


def test_the_panel_is_out_of_the_accessibility_tree_when_it_is_shut():
    """A zero-width panel is still a panel to a screen reader — it would read
    the whole queue out to somebody who is in Proofread mode."""
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    block = css[css.index(".proof-panel {"):]
    block = block[: block.index("}")]
    assert "visibility: hidden" in block
    assert "width: 0" in block


def test_a_chapter_is_renamed_in_exactly_one_place():
    """The chapter bar used to carry a pencil that opened a PROMPT for the thing
    the rail already renames in place. Two ways to make one correction, and the
    one with a dialog was the worse of them."""
    assert 'id="proof-rename"' not in INDEX
    assert "proofRenameChapter" not in MAIN
    assert "proofBeginInlineRename" in PROOF


def test_the_tiny_chapter_threshold_is_the_shape_of_the_fault():
    """Two paragraphs, because that is what a promoted heading looks like: the
    heading and at most the line under it. Three would start flagging short
    chapters, which books have."""
    assert "const PROOF_TINY_CHAPTER = 2;" in PROOF
    body = PROOF[PROOF.index("function proofChapterIsTiny("):]
    body = body[: body.index("\n}\n")]
    assert "blocks > 0" in body, "a chapter with no readable text is not a promoted heading"


def test_the_first_chapter_cannot_be_joined_upward():
    """There is nothing above it. Disabled rather than absent — the reason is a
    fact about the book, and a control that vanishes has to be reconstructed —
    and a disabled control must not go on promising what it will not do."""
    rail = PROOF[PROOF.index("function proofRenderRail("):]
    rail = rail[: rail.index("\n}\n")]
    assert "join.disabled = i === 0;" in rail
    assert 'proof.mergeChapter.first' in rail
    assert EN["proof.mergeChapter.first"]


def test_the_rail_and_the_panel_judge_a_chapter_by_the_SAME_rule():
    """They did not, and it showed: the rail tagged a two-paragraph title page
    while the panel beside it said nothing looked wrong. The predicate was
    always shared — the panel simply dropped chapter 1 on the floor afterwards,
    because it had no repair to offer it."""
    health = PROOF[PROOF.index("function proofHealthCard("):]
    health = health[: health.index("\n}\n")]
    rail = PROOF[PROOF.index("function proofRenderRail("):]
    rail = rail[: rail.index("\n}\n")]
    assert "proofChapterIsTiny(ch)" in health and "proofChapterIsTiny(ch)" in rail
    assert "i > 0 &&" not in health, \
        "the panel is skipping the first chapter again — the rail still tags it"


def test_a_stray_heading_at_the_front_is_repaired_from_the_other_side():
    """Chapter 1 cannot join upward, so the chapter after it joins into IT —
    which is `merge_chapter` run on chapter 2, the op the backend already has
    (pinned by test_two_chapters_can_be_joined_into_one). Nothing new is asked
    of it, so the confirm, the undo entry and the landing place are the ones
    every other chapter join uses."""
    health = PROOF[PROOF.index("function proofHealthCard("):]
    health = health[: health.index("\n}\n")]
    assert "const target = first ? 1 : i;" in health
    assert "proofMergeChapter(target)" in health
    assert "proof.structure.joinNext" in health and EN["proof.structure.joinNext"]
    # …and a one-chapter book is told there is nothing to join it with, rather
    # than offered a button that would merge it with itself.
    assert "proofChapters.length > 1" in health
    assert EN["proof.structure.firstAlone"]


def test_the_empty_state_describes_the_rule_that_exists():
    """It said "Every chapter has text in it", which is a different rule from
    the one being applied — and reading it is what made the contradiction look
    like two predicates rather than one filter."""
    assert "text in it" not in EN["proof.structure.healthNone"]
    assert EN["proof.structure.health"] == "Chapter health", \
        "'Worth a look' means torn paragraphs in this view; a second meaning " \
        "for it is a second thing to learn"


# ── discoverability ──────────────────────────────────────────────────────────
# The four Alt-chords were the fastest way to use this view and could not be
# found by using it: the string listing them was never rendered anywhere, and
# the four buttons that do the same work were unlabelled glyphs.

def test_every_paragraph_button_says_what_it_does_and_which_key_does_it():
    """⁋ and ␡ are not words. Each button now carries the words AND the chord,
    which is the only place the shortcuts are said."""
    table = PROOF[PROOF.index("const PROOF_OPS:"):]
    table = table[: table.index("\n];\n")]
    for chord in ("⌥⏎", "⌥↑", "⌥⌫"):
        assert chord in table, f"{chord} is no longer shown on the button that does it"
    for key in ("proof.bar.split", "proof.bar.merge", "proof.bar.delete"):
        assert key in table and EN[key]
    assert '"⌥⇧N"' in PROOF, "starting a chapter has lost its chord"
    assert EN["proof.bar.newChapter"]


def test_the_paragraph_buttons_still_act_on_mousedown():
    """Documented bug class: the paragraph has focus, and a click blurs it
    first — which fires the save and can take the row out from under the button
    before its own handler runs."""
    body = PROOF[PROOF.index("function proofEnsureBlockBar("):]
    body = body[: body.index("\n}\n")]
    assert 'addEventListener("mousedown"' in body
    assert 'addEventListener("click"' not in body


def test_the_shortcut_strip_is_dismissed_for_good_and_not_for_the_session():
    """A person who knows the chords should not be told again on every book.
    `ui_flags.json` and not localStorage — D-152: an unclean exit on Windows can
    drop the most recently written localStorage values."""
    assert 'const PROOF_KEYS_FLAG = "proofKeysSeen";' in PROOF
    assert 'invoke("ui_flag_set", { name: PROOF_KEYS_FLAG, value: !show })' in PROOF
    assert 'invoke<boolean>("ui_flag_get", { name: PROOF_KEYS_FLAG })' in PROOF
    assert 'id="proof-keys"' in INDEX


def test_hiding_the_strip_is_durable_and_reversible():
    """Durable is right — being told the same five keys on every book is what
    turns a tip into furniture. Durable with no way back is a door that locks
    behind you, which is what a reader found by pressing it."""
    assert 'id="proof-keys-toggle"' in INDEX
    assert EN["proof.keys.toggle"]
    body = PROOF[PROOF.index("function proofShowKeysBar("):]
    body = body[: body.index("\n}\n")]
    assert 'value: !show' in body, "the toggle must write the choice, not only apply it"
    assert 'aria-pressed' in body, \
        "the button has to say which of the two states the view is in"
    # …and opening the view must not write back what it just read.
    load = PROOF[PROOF.index("async function proofLoadKeysBar("):]
    load = load[: load.index("\n}\n")]
    assert "persist: false" in load


def test_the_strip_lists_the_chords_the_view_actually_binds():
    """A strip that named a key the view does not listen for would be worse than
    no strip: the reader presses it, nothing happens, and they stop trusting the
    other four."""
    keydown = PROOF[PROOF.index('proofCol.addEventListener("keydown"'):]
    keydown = keydown[: keydown.index("\n  });\n")]
    strip = INDEX[INDEX.index('id="proof-keys"'):]
    strip = strip[: strip.index("</div>")]
    for chord, guard in (("⌥⏎", 'e.key === "Enter"'),
                         ("⌥↑", 'e.key === "ArrowUp"'),
                         ("⌥⌫", 'e.key === "Backspace"'),
                         ("⌥⇧N", 'e.key === "N"')):
        assert chord in strip, f"{chord} is not on the strip"
        assert guard in keydown, f"{chord} is on the strip but nothing listens for it"
    assert "esc" in strip and 'e.key === "Escape"' in keydown


# ── what the view says back ──────────────────────────────────────────────────

def test_the_status_line_is_gone_and_nothing_still_points_at_it():
    """It never cleared itself, so a sentence from three corrections ago was
    still on screen reading as a report on the last one."""
    assert 'id="proof-status"' not in INDEX
    assert "proofStatusEl" not in MAIN
    assert 'id="proof-toasts"' in INDEX


def test_a_refusal_does_not_time_itself_out():
    """A message saying a correction did NOT happen has to be read, and the
    reader was mid-sentence when it appeared. Only the informative ones go."""
    body = PROOF[PROOF.index("function proofToast("):]
    body = body[: body.index("\n}\n")]
    assert "if (!opts.problem) window.setTimeout(dismiss, PROOF_TOAST_MS);" in body
    problems = {"proof.saveFailed", "proof.someRefused", "proof.queue.failed",
                "proof.mergeNeedsAbove", "proof.noChapterAbove",
                "proof.undo.cannot", "proof.splitNeedsCaret"}
    # Every CALL, not every mention: these keys also name a button's tooltip.
    calls = [PROOF[m.start():m.start() + 260]
             for m in re.finditer(r"proofSetStatus\(", PROOF)]
    assert calls
    seen = set()
    for call in calls:
        for problem in problems & {k for k in problems if k in call}:
            seen.add(problem)
            assert "problem: true" in call, \
                f"{problem} would disappear before it was read"
    assert seen == problems, f"no longer reported at all: {problems - seen}"


def test_a_correction_carries_its_own_way_back():
    """The toolbar's Undo is the same op — but it is at the far end of a wide
    toolbar, and the moment a correction turns out to be wrong is the moment it
    lands. Only the ones that HAVE an inverse offer it."""
    body = PROOF[PROOF.index("async function proofSend("):]
    body = body[: body.index("\n}\n")]
    assert "opts.inverse ? { undo: () => proofUndo() } : {}" in body
    assert "!opts.silent && opts.label" in body, \
        "typing would toast on every debounce"


# ── the rail, and the two keys nobody could find ─────────────────────────────

def test_the_rail_behaves_like_the_list_it_says_it_is():
    """It carried `role="listbox"` and took focus, and the arrow keys did
    nothing in it — the equivalent rail in Compare & Edit has stepped with
    ↑/↓ since it was built."""
    assert 'role="listbox"' in INDEX
    wire = PROOF[PROOF.index("function proofWire("):]
    assert 'proofRailList?.addEventListener("keydown"' in wire
    body = wire[wire.index('proofRailList?.addEventListener("keydown"'):]
    body = body[: body.index("  });")]
    assert '"ArrowUp"' in body and '"ArrowDown"' in body
    assert "proofGoToChapter" in body


def test_escape_in_the_find_panel_closes_the_panel_and_not_the_book():
    """It used to fall through to the dialog: dismiss a search box, lose the
    book you were reading."""
    body = PROOF[PROOF.index('proofFindPanel?.addEventListener("keydown"'):]
    body = body[: body.index("  });")]
    assert "e.stopPropagation();" in body, "the dialog still gets the Escape"
    assert "proofFindPanel.hidden = true;" in body
    assert "proofFindPanel.hidden) return;" in body, \
        "a closed panel would swallow the Escape that closes the view"


def test_the_rail_says_where_there_is_still_something_to_judge():
    """Capped: past three the answer to "is there anything left here" is
    "several", and a map that becomes a table stops being a map."""
    rail = PROOF[PROOF.index("function proofRenderRail("):]
    rail = rail[: rail.index("\n}\n")]
    assert "Math.min(3, waiting)" in rail
    assert "proofOpenFlags().filter" in rail, \
        "the dots count dismissed flags too — the reader would be sent back to " \
        "chapters they have already judged"


def test_the_view_says_on_its_own_surface_that_it_costs_nothing():
    """The Library tooltip that got the reader here is gone by the time they are
    looking at a screen full of buttons in an app that spends money on models."""
    assert 'class="proof-free"' in INDEX
    assert EN["proof.free"] and EN["proof.free.title"]


# ── the look, where it is load-bearing ───────────────────────────────────────

def test_the_context_panel_gets_a_track_of_its_own():
    """Found by LOOKING, not by a test: a bare `1fr` on the text column is
    `minmax(auto, 1fr)`, whose floor is the column's own min-content — so the
    column refused to yield, and the panel opened about 50px wide with its
    contents sheared off at the window edge. Every test passed while it did."""
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    block = css[css.index(".proof-body {"):]
    block = block[: block.index("}")]
    assert "minmax(0, 1fr)" in block, \
        "the text column can starve the panel's track again"
    assert "max-content" in block


def test_the_paragraph_card_is_dropped_when_the_frame_moves():
    """It is positioned against the frame as it was when the pointer arrived.
    Switching mode moves the frame under it."""
    body = PROOF[PROOF.index("function proofSetMode("):]
    body = body[: body.index("\n}\n")]
    assert "proofHideBlockBar();" in body


def test_the_badge_tells_none_left_apart_from_none_at_all():
    """"You have been through these" and "this book was clean" are different
    facts, and an absent badge says the second about both."""
    body = PROOF[PROOF.index("function proofRenderSeams("):]
    body = body[: body.index("\n}\n")]
    assert "seen === 0" in body
    assert '"✓"' in body and "is-done" in body
    assert EN["proof.badge.allDone"]


def test_the_receipt_finds_its_number_without_taking_the_sentence_apart():
    """These sentences are translated into 42 languages and the count does not
    lead in all of them — and nothing built here may become markup."""
    body = PROOF[PROOF.index("function proofReceiptRow("):]
    body = body[: body.index("\n}\n")]
    assert "createTextNode" in body and "innerHTML" not in body
    assert "\\d" in body


# ── the sheet on the desk ────────────────────────────────────────────────────
# The view reads as a page of a book laid on a desk rather than as a form in a
# window. Three of those pieces are load-bearing rather than decorative, and
# each fails silently: a hairline that comes back, a page margin that eats the
# measure, and a positioned sheet that steals the paragraph card's origin.

CSS = (REPO / "src/styles.css").read_text(encoding="utf-8")


def _css_block(selector: str) -> str:
    """The declarations of the FIRST rule with this selector."""
    start = CSS.index(selector + " {") + len(selector) + 2
    return CSS[start: CSS.index("}", start)]


def test_no_hairline_is_ruled_under_a_paragraph():
    """The comparison view rules one under every row because two columns have to
    agree about where a pair ends. One column has nothing to line up against,
    and a line under every paragraph is what makes a book read as a form —
    while still looking, in a diff, exactly like the rule that is correct next
    door."""
    block = _css_block(".proof-col [data-cmp-block]")
    assert "border-bottom: none" in block, \
        "the paragraph hairline is back — this is the comparison view's rule, " \
        "and it does not belong on a single column"


def test_the_page_margin_yields_before_the_measure_does():
    """Measured at 1440px with the context panel open: a fixed 64px page margin
    took the text from 644px to 622px. 46rem is the one width in this view that
    may not be squeezed, so the margin is a ceiling and the room decides."""
    block = _css_block(".proof-sheet")
    assert "min(var(--proof-sheet-pad)" in block and "46rem" in block, \
        "the sheet's margin is a fixed width again — it will take the room out " \
        "of the measure the moment the panel opens"


def test_the_sheet_is_not_the_paragraph_card_s_origin():
    """`proofShowBlockBar` writes `top` from a row's `offsetTop`, and both are
    read against the nearest POSITIONED ancestor. Positioning the sheet would
    move the card's origin off the measure and drop it by the page's top margin
    — on every paragraph, in a way that still looks like a card."""
    block = _css_block(".proof-sheet")
    assert "position:" not in block, \
        "the sheet is positioned — the measure is no longer the card's origin"


# ── how a chapter opens ──────────────────────────────────────────────────────


def test_the_opening_is_the_view_s_and_never_the_book_s():
    """A correction reads a row's own `innerHTML` and addresses it by the text
    it holds. Chrome that ended up INSIDE a row would be written into the EPUB
    the next time that paragraph was touched — the D-408 failure, and one that
    only shows up in the exported file."""
    body = PROOF[PROOF.index("function proofDressOpening("):]
    body = body[: body.index("\n}\n")]
    assert "cmpBlock" not in body, \
        "the opening numbers itself as a block — it would be counted, editable " \
        "and eventually saved into the book"
    assert 'setAttribute("contenteditable", "false")' in body
    # Prepended to the measure and placed AFTER the heading — siblings of the
    # rows, never children of one.
    assert "measure.prepend(marker)" in body
    assert "first.after(rule)" in body


def test_the_ornament_is_drawn_only_where_the_book_has_a_title():
    """A chapter that opens straight into prose gets the marker and nothing
    else. Ruling an ornament under a first sentence would be the view saying
    something about the book that the book does not say."""
    body = PROOF[PROOF.index("function proofDressOpening("):]
    body = body[: body.index("\n}\n")]
    assert "/^h[1-6]$/i.test(first.tagName)" in body
    assert EN["proof.opening.marker"]


def test_the_interface_underline_is_off_the_book_s_own_headings():
    """`h1::after` is a bare element selector, so the app's hand-drawn swash was
    being stretched across a chapter's own title — a curve drawn in a 48-unit
    box, printed across 639 of them. The motif is reused deliberately instead,
    at its own width, under the title."""
    assert "h1::after {" in CSS, "the swash this reuses is gone"
    assert ".proof-col [data-cmp-block]::after { content: none; }" in CSS


# ── the map, and what the book adds up to ────────────────────────────────────


def test_the_total_is_about_the_book_and_not_the_chapter_on_screen():
    """"98 paragraphs" used to float alone above the text, reporting the CHAPTER
    while sitting nowhere near it. A total answers a question about the BOOK,
    which is what the rail is a picture of — so it lives at the foot of the
    rail and sums every chapter."""
    body = PROOF[PROOF.index("function proofRenderRailFoot("):]
    body = body[: body.index("\n}\n")]
    assert "proofChapters.reduce" in body, "the foot reports one chapter again"
    assert 'id="proof-rail-foot"' in INDEX
    assert 'id="proof-stat"' not in INDEX and "proofStat" not in MAIN, \
        "the floating chapter line is back"
    assert EN["proof.blocks"] and EN["proof.rail.size"]


def test_the_density_bar_is_relative_to_this_book_s_longest_chapter():
    """A bar drawn against a fixed maximum says nothing on a book of forty even
    chapters and nothing again on one with a single 168-paragraph bibliography.
    The floor is not cosmetic either: proportional all the way down draws a
    two-paragraph chapter as nothing, and "this one is very short" is exactly
    what a reader is hunting for in a converted book."""
    rail = PROOF[PROOF.index("function proofRenderRail("):]
    rail = rail[: rail.index("\n}\n")]
    assert "longest" in rail and "Math.max" in rail
    assert "PROOF_BAR_MIN" in rail and "PROOF_BAR_MAX" in rail
    assert "const PROOF_BAR_MIN = 8;" in PROOF


def test_the_word_count_is_segmented_and_not_split_on_spaces():
    """A whitespace split reports a Chinese chapter as one word per paragraph.
    The comparison view already owns an `Intl.Segmenter` for exactly this, and
    the count rides the seam scan — the one pass that already parses every
    chapter, at the two moments the number can change."""
    body = PROOF[PROOF.index("function proofBlocksOf("):]
    body = body[: body.index("\n}\n")]
    assert "compareWordTokens(el).length" in body
    scan = PROOF[PROOF.index("function proofSeamScan("):]
    scan = scan[: scan.index("\n}\n")]
    assert "proofWords" in scan, "nothing counts the words any more"


# ── the header, as one band ──────────────────────────────────────────────────


def test_the_header_is_one_row_and_the_rows_it_cost_went_back_to_the_book():
    """Three stacked rows for one row's worth of information — and the height
    they took came out of the text. The pieces sit on one baseline now."""
    header = INDEX[INDEX.index('<header class="modal-header compare-header proof-header">'):]
    header = header[: header.index("</header>")]
    assert "compare-headings" not in header, "the stacked wrapper is back"
    for piece in ('id="proof-title"', 'id="proof-sub"', 'id="proof-counts"',
                  'class="proof-free"', 'class="proof-headhint"', 'id="proof-close"'):
        assert piece in header, piece
    assert "align-items: baseline" in _css_block(".proof-header")


def test_the_standing_hint_keeps_the_half_that_has_to_be_standing():
    """What happens to the book while you work stays on screen. That this is the
    text as it was imported is a thing you read once, so it waits in the
    tooltip — but it is still THERE, and still translated."""
    assert '[title]proof.hint"' in INDEX, "the full explanation is gone, not moved"
    assert EN["proof.hint.short"] and EN["proof.hint"]
    assert EN["proof.hint.short"] in EN["proof.hint"], \
        "the short hint is no longer a sentence of the long one — two texts " \
        "saying almost the same thing is how they start disagreeing"


def test_costs_nothing_stopped_being_a_badge():
    """A pill says "this book is in a state". This is not a state, it is a fact
    about the screen — and on a baseline with four other things, the badge was
    the loudest of them."""
    block = _css_block(".proof-free")
    assert "border-radius" not in block and "background" not in block, \
        "the chip is a pill again"
    assert "var(--ok)" in block, "it stopped being the colour that means free"


def test_the_counts_separator_is_a_rule_and_not_a_character():
    """A leading "·" on a book whose counts have not arrived yet is punctuation
    reporting a fact nobody stated."""
    body = PROOF[PROOF.index("function proofRenderHeadCounts("):]
    body = body[: body.index("\n}\n")]
    assert 'classList.toggle("has-counts"' in body
    assert ".proof-headmeta.has-counts .proof-free::before" in CSS
    assert EN["proof.head.counts"] and EN["proof.head.countsOne"]


# ── the spotlight ────────────────────────────────────────────────────────────


def test_focus_is_never_remembered():
    """It is a way of reading a difficult page, not a setting about the book. A
    reader who left it on last week would open the next book to find most of it
    greyed out for no reason they can see — so it is reset on every open and
    written nowhere."""
    body = PROOF[PROOF.index("function proofSetFocus("):]
    body = body[: body.index("\n}\n")]
    assert "ui_flag_set" not in body and "localStorage" not in body
    opener = PROOF[PROOF.index("async function openProofView("):]
    opener = opener[: opener.index("\n}\n")]
    assert "proofSetFocus(false);" in opener
    assert EN["proof.focus"] and EN["proof.focus.title"]


def test_the_spotlight_is_never_left_with_nothing_under_it():
    """A spotlight with no caret dims the whole chapter, which reads as a broken
    screen rather than as a mode. Turning it on with nothing in hand puts the
    caret in the first paragraph — where a reader turning it on is about to
    start anyway."""
    body = PROOF[PROOF.index("function proofApplyFocus("):]
    body = body[: body.index("\n}\n")]
    assert 'querySelector(".proof-caret")' in body
    assert "focus({ preventScroll: true })" in body, \
        "lighting the first paragraph scrolls the chapter out from under the reader"


def test_the_spotlight_dims_and_never_recolours():
    """Opacity, so every mark on a dimmed row — the flag bar, the mended bar, a
    search hit — dims WITH it and stays legible against it. A recoloured text
    would put those marks on a ground they were not chosen for."""
    assert ".proof-spotlight [data-cmp-block]:not(.proof-caret)" in CSS
    block = CSS[CSS.index(".proof-spotlight [data-cmp-block]:not(.proof-caret),"):]
    block = block[: block.index("}")]
    assert "opacity" in block and "color" not in block


def test_a_search_landing_moves_the_spotlight_but_not_the_caret():
    """The reader is still typing in the find field, and taking the focus out of
    it would end the search — but landing on a hit dimmed to 42% while the
    paragraph they left stays lit is the search pointing at the wrong place."""
    body = PROOF[PROOF.index("async function proofFindGo("):]
    body = body[: body.index("\n}\n")]
    assert "proofMarkCaret(row)" in body
    assert ".focus(" not in body, "the find jump steals the caret out of the field"


def test_the_caret_class_can_never_reach_the_book():
    """Everything a correction sends is a row's own `innerHTML`; a class on the
    row itself is outside it. Pinned because the opposite — marking the
    spotlight by wrapping the text — would write the view's furniture into the
    EPUB (D-408)."""
    body = PROOF[PROOF.index("function proofMarkCaret("):]
    body = body[: body.index("\n}\n")]
    assert "classList" in body
    for forbidden in ("innerHTML", "appendChild", "createElement"):
        assert forbidden not in body, f"the spotlight builds {forbidden} into the row"
