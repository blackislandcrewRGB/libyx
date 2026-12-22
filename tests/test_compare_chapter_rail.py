"""The chapter rail is a map of the book, and it must not become a second truth.

Before it, the only overview of a 23-chapter book was a `<select>` whose option
strings carried the status ("1. Crows Discover Fire · translated · 6 unchanged"):
to find the one chapter with gaps you opened a dropdown and read every string.

Two things can go wrong with a map, and both are pinned here:

  * **Two controls, two selections.** The rail and the `<select>` both navigate.
    They must write the SAME state — `compareSelect.value` — or the stepper, the
    arrow keys and the rail drift apart.
  * **Two measurements of one fact.** The rail's per-chapter echo count and the
    book summary's total are the same measurement at two scopes. The summary used
    to compute them inline and throw the per-chapter split away; a rail that
    recomputed it would be a second implementation, which is the D-331 shape.
    One producer (`compareCrossStatsAll`), two readers.
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX_HTML = (REPO / "index.html").read_text(encoding="utf-8")
STYLES = (REPO / "src/styles.css").read_text(encoding="utf-8")
EN_JSON = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))


def _fn_body(src: str, header: str) -> str:
    start = src.index(header)
    i = re.search(r"\{[ \t]*\r?\n", src[start:]).start() + start
    depth, j = 0, i
    while j < len(src):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return src[i:j]


def test_every_way_into_a_chapter_goes_through_one_function():
    """One selection, three ways in (rail click, stepper, arrow keys). A rail
    that kept its own index would disagree with the position readout the moment
    either was used.

    This used to assert that the rail wrote `compareSelect.value` itself. It no
    longer does, and that is the point: the editor made a second thing true of
    every chapter change — pending edits have to be flushed before the columns
    are rebuilt — and a route that skipped it would silently discard what the
    user had just typed. So all three now funnel through `compareGoToChapter`,
    which is a stronger version of the same invariant than the literal was.
    """
    rail = _fn_body(MAIN_TS, "function compareRenderRail(")
    assert "compareGoToChapter(" in rail, \
        "the rail no longer routes through the shared chapter-change path"
    assert "compareSelect.value = String" not in rail, \
        "the rail sets the selection itself again, bypassing the edit flush"

    stepper = _fn_body(MAIN_TS, "function compareStepChapter(")
    assert "compareGoToChapter(" in stepper, \
        "the stepper no longer routes through the shared chapter-change path"

    goto = _fn_body(MAIN_TS, "function compareGoToChapter(")
    assert "compareSelect.value" in goto, \
        "the shared path no longer writes the shared selection"
    assert "compareRenderChapter()" in goto, "changing chapter renders nothing"
    # `compareGuardExit` is the flush plus a refusal to proceed when it failed;
    # see tests/test_compare_editor_wiring.py for the chain it stands for.
    assert "compareGuardExit(" in goto, \
        "changing chapter no longer flushes pending edits — they would be lost"


def test_the_rail_and_the_summary_read_one_producer():
    """The echo count per chapter and the echo count for the book are the same
    measurement. Two implementations of it will disagree — on population scoping
    if nothing else, which is the D-232 trap that made The Reckoning read 45%."""
    summary = _fn_body(MAIN_TS, "function compareRenderCrossSummary(")
    figure = _fn_body(MAIN_TS, "function compareRailFigure(")
    assert "compareCrossStatsAll()" in summary, \
        "the book summary no longer reads the shared per-chapter stats"
    assert "compareCrossStatsAll()" in figure, \
        "the rail computes its own echo counts instead of reading the shared ones"
    # And the producer keeps the scoping the summary used to own inline.
    producer = _fn_body(MAIN_TS, "function compareCrossStatsAll(")
    assert 'ch.state === "translated" || ch.state === "gaps"' in producer, \
        "the scored population is no longer 'chapters the run translated' (D-232)"


def test_the_producer_is_memoized_per_pairing():
    """source⇄translation and source⇄polished score different right-hand texts,
    so one cache for both would show the wrong book. And it is expensive enough
    to matter: it parses both texts of every chapter."""
    producer = _fn_body(MAIN_TS, "function compareCrossStatsAll(")
    assert "compareCrossStats.pairing === comparePairing" in producer, \
        "the cache is not keyed by pairing"
    opened = _fn_body(MAIN_TS, "async function openCompareDialog(")
    assert "compareCrossStats = null;" in opened, \
        "the cache survives into the next book"


def test_the_dot_warns_on_exactly_what_the_pill_warns_on():
    """The rail must not invent a judgement the app has already declined to make:
    D-232 measured 4 true positives in 85 'unchanged' flags, so unchanged stays
    neutral and only a real fault takes a warning hue — the same rule the chapter
    pill already applies."""
    dot = _fn_body(MAIN_TS, "function compareRailDotClass(")
    fault = re.search(r'if \((.*?)\) return "cmp-dot-fault";', dot, re.S)
    assert fault, "the rail dot has no fault branch"
    # The whole condition, not a substring of it: an ADDED `|| state ===
    # "unchanged_selected"` leaves any substring check green while the rail
    # starts accusing chapters the app has declined to judge.
    assert fault.group(1).strip() == 'state === "gaps" || state === "missing"', \
        f"the rail dot warns on more than gaps and missing: {fault.group(1).strip()}"
    # The premise: that IS the pill's rule.
    chapter = _fn_body(MAIN_TS, "function compareRenderChapter(")
    assert 'ch.state === "gaps" || ch.state === "missing"' in chapter, \
        "the pill's warn rule moved — the dot is now mirroring something else"


def test_a_wholly_unchanged_chapter_shows_no_echo_count():
    """Every row of it is identical by definition. The number would be the
    chapter's own length dressed as a finding — the same suppression the row
    markers already apply."""
    figure = _fn_body(MAIN_TS, "function compareRailFigure(")
    assert "isUnchangedState(ch.state as ChapterEntry[\"prior_state\"])" in figure, \
        "the rail figure no longer suppresses wholly-unchanged chapters"


def test_the_select_survives_for_narrow_windows():
    """The rail costs reading width. Below its breakpoint it hides and the
    <select> is the control again — so the element has to stay in the DOM, and
    exactly one of the two can be visible at a time."""
    assert 'id="compare-chapter-field"' in INDEX_HTML, \
        "the chapter select was removed rather than hidden"
    assert "#compare-chapter-field {\n  display: none;\n}" in STYLES, \
        "the select is visible alongside the rail — two controls, one selection"
    narrow = STYLES[STYLES.index("@media (max-width: 900px)"):]
    narrow = narrow[:narrow.index("\n}\n") + 3]
    assert ".compare-rail { display: none; }" in narrow
    assert "#compare-chapter-field { display: flex; }" in narrow, \
        "below the breakpoint there is no chapter control at all"


def test_the_rail_cannot_crush_itself():
    """A grid child defaults to min-content, so an overflowing list pushes the
    frame past the dialog instead of scrolling — the flex/overflow interplay that
    crushed the glossary panel to 2px (D-328)."""
    for selector in (".compare-body {", ".compare-rail {", ".compare-rail-list {"):
        block = STYLES[STYLES.index(selector):]
        block = block[:block.index("}")]
        assert "min-height: 0" in block, f"{selector} can be pushed past its frame"
    lst = STYLES[STYLES.index(".compare-rail-list {"):]
    lst = lst[:lst.index("}")]
    assert "overflow-y: auto" in lst, "the rail list does not scroll"


def test_stepping_does_not_rebuild_every_figure():
    """The cross-language figures parse both texts of every chapter. Rebuilding
    the rail on every ←/→ would re-measure the whole book to move a highlight."""
    chapter = _fn_body(MAIN_TS, "function compareRenderChapter(")
    assert "compareRailMarkCurrent()" in chapter, "the rail highlight never moves"
    assert "compareRenderRail()" not in chapter, \
        "stepping a chapter rebuilds the whole rail"
    applying = _fn_body(MAIN_TS, "function compareApplyPairing(")
    assert "compareRenderRail()" in applying, \
        "changing the pairing leaves stale figures in the rail"


def test_the_rail_strings_are_translatable():
    # `compare.rail.echoed` was "{{count}} ≡" — a string that carried the glyph
    # AND the number. The glyph became a shared mark (compareMark("echo")), so
    # what is left to translate is the sentence explaining it.
    for key in ("compare.chapters", "compare.rail.echoed.title", "compare.rail.gaps"):
        assert key in EN_JSON, f"{key} is missing"
    assert "{{count}}" in EN_JSON["compare.rail.echoed.title"]


STYLES = (REPO / "src/styles.css").read_text(encoding="utf-8")


def test_the_selected_but_untranslated_dot_differs_by_shape_not_by_colour():
    """A chapter the user SELECTED and got back unchanged is the one "unchanged"
    worth telling apart — it is the only one the app knows was asked for. Telling
    it apart with a fault hue is the claim D-232 forbids: nothing here separates
    a correctly untouched bibliography from an echoed preface (4 true positives
    in 85 flags). A broken ring says "this one is different" and stops there."""
    body = _fn_body(MAIN_TS, "function compareRailDotClass(")
    assert 'state === "unchanged_selected"' in body
    assert "cmp-dot-selected" in body
    rule = STYLES.split(".compare-rail-dot.cmp-dot-selected {", 1)[1].split("}", 1)[0]
    assert "border-style: dashed" in rule, "the distinction is no longer a shape"
    assert "--problem" not in rule and "--danger" not in rule, \
        "an unchanged chapter took a fault colour"


def test_only_a_genuine_fault_keeps_the_fault_dot():
    body = _fn_body(MAIN_TS, "function compareRailDotClass(")
    assert 'state === "gaps" || state === "missing"' in body
    assert "cmp-dot-fault" in body


def test_the_density_strip_reads_counts_the_view_already_has():
    """It answers "how much of this chapter", which is the question after "what
    happened to it". Derived from the memoized per-chapter stats and the edit
    overlay — a division, not a pass over the book."""
    body = _fn_body(MAIN_TS, "function compareRailDensity(")
    assert "compareCrossStatsAll()" in body and "compareStatsAll()" in body
    assert "compareEdits[compareEditPass()]" in body, \
        "the strip no longer counts the paragraphs the reader rewrote"
    assert "Math.min(1," in body, "the fill can exceed the track"


def test_the_density_strip_does_not_report_polish_as_damage():
    """A polish that rewrote half a chapter did its job. A bar that filled up for
    it would be reporting work as damage — only things a reader might want to go
    and look at count."""
    body = _fn_body(MAIN_TS, "function compareRailDensity(")
    polish = body.split("if (compareIsCrossLang())", 1)[1].split("}", 1)[1]
    assert "blocksChanged" not in polish, \
        "the strip counts polished paragraphs as findings again"


def test_a_wholly_unchanged_chapter_gets_no_density_bar():
    """Every row of it is identical by definition; a full bar would restate the
    dot in a louder voice — the same suppression the rail figure applies."""
    body = _fn_body(MAIN_TS, "function compareRailDensity(")
    assert "isUnchangedState(ch.state as ChapterEntry[\"prior_state\"])" in body


def test_the_pencil_badge_opens_its_chapter_with_the_edited_filter():
    """A badge is a shortcut, not a label. Handled on the row rather than as its
    own <button>: the row IS a button, and the DOM does not keep a button inside
    a button."""
    rail = _fn_body(MAIN_TS, "function compareRenderRail(")
    assert 'closest?.(".compare-rail-edited")' in rail
    assert "compareSetEditedFilter(true)" in rail
    # …and it still goes through the shared path, so the flush is not skipped.
    assert "compareGoToChapter(i, badge" in rail


# ── the rail's tooltips (refinement brief, phase 3) ─────────────────────────

def test_the_rail_says_it_in_one_flyout_and_never_in_a_native_title():
    """A native tooltip is placed by the OS AT THE POINTER, which in a 220px
    list of 24px rows lands on the two rows below — including their badges,
    which is what the reader was comparing when they stopped to ask. Neither
    its position nor its delay is ours to set, and five titles on nested
    elements also means the row's own flickers in as the pointer crosses
    between its children."""
    rail = _fn_body(MAIN_TS, "function compareRenderRail(")
    assert ".title =" not in rail, \
        "a native title is back on a rail element and races the flyout"
    for owner in ("dot", "fig", "row", "pen", "bar"):
        assert f"{owner}.dataset.cmpTip" in rail, \
            f"the rail's {owner} lost its tooltip in the move off title="


def test_the_flyout_is_placed_from_the_rail_edge_and_lives_in_the_dialog():
    """Two things it cannot do. It cannot be drawn inside a row — the rail's
    list is `overflow-y: auto`, so the app's own `[data-tooltip]` ::after would
    be clipped by the list it describes. And it cannot hang off <body> — the
    dialog is in the top layer, so a node outside it paints underneath at any
    z-index."""
    show = _fn_body(MAIN_TS, "function compareShowTip(")
    assert "compareDialog.appendChild(tip)" in show, \
        "the bubble left the dialog and now paints under it"
    assert "rail.right + margin" in show, \
        "the bubble is placed from something other than the rail's right edge"
    # Measured after the text is in, or a bubble whose height was guessed lands
    # half off the bottom on the rail's last chapter.
    assert show.index("tip.textContent = text") < show.index("tip.getBoundingClientRect()")
    assert "Math.max(margin, Math.min(wanted, limit))" in show, \
        "the bubble is no longer clamped into the viewport"
    css = STYLES[STYLES.index(".compare-railtip {"):]
    css = css[:css.index("}")]
    assert "position: fixed" in css
    assert "pointer-events: none" in css, \
        "the bubble can now swallow the click meant for the row under it"


def test_the_flyout_opens_on_a_delay_by_pointer_and_at_once_by_keyboard():
    """A bubble with no delay flashes on every row the pointer merely crosses.
    Arrowing to a row, by contrast, IS the request — waiting 300ms there just
    makes the keyboard feel broken."""
    init = _fn_body(MAIN_TS, "function compareInitRailTips(")
    assert "open(el, 300)" in init, "the pointer delay is gone"
    assert "open(el, 0)" in init, "the keyboard now waits for a pointer delay"
    assert "compareTipFor === el" in init, \
        "the timer fires for a row the pointer left three rows ago"
    for ev in ("pointerleave", "focusout", "scroll", "click"):
        assert f'"{ev}"' in init, f"the bubble outlives {ev}"


def test_the_rail_rebuild_takes_its_bubble_with_it():
    """Positioned from a row's rect — so a bubble left behind when the list is
    replaced stays exactly where the row it described used to be."""
    rail = _fn_body(MAIN_TS, "function compareRenderRail(")
    assert rail.index("compareHideTip()") < rail.index("replaceChildren()")
