"""Book-level facts as figures, and a filter that explains itself.

The dialog opened with three stacked sentences of counted nouns — the book
summary, the glossary strip, the chapter line — two of them using the word
"paragraphs" at different scopes. The reader had to parse prose to learn what a
glance should give.

What is pinned here is not the styling but the two things that make the change
honest:

  * **A chip keeps its sentence.** Every measured wording (D-232's "whose choice
    was this", D-328's "come out differently" vs "one word of their own") stays
    reachable as the chip's tooltip. Shortening a label must never delete a
    finding.
  * **One filter, one state.** The chips, the segmented control and the old
    checkbox all move `compareOnlyChanges` and let ITS change event render. A
    second variable would let the button say one thing and the columns show
    another.
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX_HTML = (REPO / "index.html").read_text(encoding="utf-8")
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


def test_the_filter_has_exactly_one_piece_of_state():
    """Three ways in — a chip, a segment, the checkbox itself — and all of them
    write the checkbox and dispatch its change event. Setting `.checked` in
    script fires no event, so a path that skipped the dispatch would leave the
    columns showing the opposite of what the button claims."""
    setter = _fn_body(MAIN_TS, "function compareSetFilter(")
    assert "compareOnlyChanges.checked = on;" in setter
    assert 'compareOnlyChanges.dispatchEvent(new Event("change"));' in setter, \
        "the filter changes without telling the renderer"
    # The checkbox survives as the state, hidden rather than deleted.
    assert 'id="compare-only-changes" hidden' in INDEX_HTML, \
        "the filter state element was removed — every reader of it now breaks"


def test_the_filter_count_comes_from_the_build_that_drew_the_chapter():
    """The number on the button must be the number of rows the button would
    leave standing. Any second count is a chance to disagree with the screen."""
    body = _fn_body(MAIN_TS, "function compareRenderChapter(")
    assert "compareSetFilterCount(aligned ? (wholly ? 0 : changed) : -1);" in body, \
        "the filter count is no longer taken from the chapter's own build"
    setter = _fn_body(MAIN_TS, "function compareSetFilterCount(")
    assert "compareFilterMarked.disabled = marked === 0;" in setter, \
        "a filter that would show nothing is still offered"
    assert "if (marked === 0 && compareOnlyChanges.checked) compareSetFilter(false);" in setter, \
        "a disabled segment can be left holding the selection"


def test_every_chip_keeps_its_measured_sentence():
    """The sentences are findings, not decoration: D-232 wrote them to name whose
    decision each untranslated chapter was. A chip may rank them lower; it may
    not delete them."""
    cross = _fn_body(MAIN_TS, "function compareRenderCrossSummary(")
    for key in ("compare.cross.unchangedSelected", "compare.cross.skipped",
                "compare.cross.unchangedUnknown", "compare.cross.gaps",
                "compare.cross.missing", "compare.cross.identicalRows",
                "compare.cross.allTranslated"):
        assert key in cross, f"{key} — a measured sentence disappeared with its chip"
    polish = _fn_body(MAIN_TS, "function compareRenderSummary(")
    for key in ("compare.paragraphsTouched", "compare.unmeasured",
                "compare.chaptersNotAligned", "compare.chaptersNotPolished"):
        assert key in polish, f"{key} — a measured sentence disappeared with its chip"
    # And they are carried as titles, which is what "kept" has to mean here.
    chip = _fn_body(MAIN_TS, "function compareChip(")
    assert "el.title = opts.title" in chip, "a chip cannot carry its sentence at all"


def test_the_echo_chip_is_the_control_that_proves_it():
    """The count and the filter that isolates those rows are the same fact, so
    they are the same thing to press.

    The echo chip now focuses the SIGNAL rather than setting the filter itself:
    that still turns the filter on (see compareSetSignal) and additionally makes
    the count walkable — a superset of what this pinned before."""
    cross = _fn_body(MAIN_TS, "function compareRenderCrossSummary(")
    assert 'onClick: identical > 0 ? () => compareSetSignal("echo") : undefined,' in cross, \
        "the echo chip no longer acts on the rows it counts"
    focus = _fn_body(MAIN_TS, "function compareSetSignal(")
    assert 'if (next === "echo") compareSetFilter(true)' in focus, \
        "focusing the echoes no longer filters to them"
    polish = _fn_body(MAIN_TS, "function compareRenderSummary(")
    assert "onClick: bBlocksC > 0 ? () => compareSetFilter(true) : undefined," in polish


def test_a_zero_echo_count_is_shown_not_hidden():
    """"0 rows echo the original" is the answer to "did my money buy a real
    translation" — the good news is the finding."""
    cross = _fn_body(MAIN_TS, "function compareRenderCrossSummary(")
    # The exact argument, not a substring of it: wrapping the same template in a
    # ternary (`identical > 0 ? … : ""`) keeps a substring check green while
    # putting the zero back in hiding.
    value = re.search(r"compareSummary\.appendChild\(compareChip\(\s*\n\s*(.+?),\s*t\(", cross, re.S)
    assert value, "the echo chip's value argument moved"
    assert value.group(1).strip() == "`${identical} / ${rows}`", \
        f"the echo figure is conditional again: {value.group(1).strip()}"


def test_the_glossary_strip_keeps_its_wording():
    """Restyling it into segments is a reading-rhythm change. Every phrase in it
    is a measured distinction (D-328) and none may be reworded into a value+label
    pair for symmetry."""
    body = _fn_body(MAIN_TS, "function compareRenderGlossaryPanel(")
    assert 'seg.className = "compare-gloss-seg"' in body, \
        "the glossary strip is not rendered as segments"
    for key in ("compare.gloss.steadyOf", "compare.gloss.imperfect",
                "compare.gloss.rate", "compare.gloss.untold"):
        assert key in body, f"{key} — a measured glossary phrase was dropped"


def test_the_filter_label_is_a_noun_with_a_count():
    """"Only lines identical to the original" is a sentence about a mechanism.
    "Identical (32)" is a control that teaches its own meaning."""
    assert EN_JSON["compare.onlyIdentical"] == "Identical"
    assert EN_JSON["compare.onlyChanges"] == "Changed"
    assert "{{count}}" in EN_JSON["compare.filterWithCount"]
    assert "compare.allRows" in EN_JSON


def test_the_echo_positions_come_from_the_loop_that_counts_them():
    """The chip's figure and the rows the stepper walks have to be the same
    finding. A second implementation of "is this row an echo" is exactly how a
    chip comes to claim 14 while its stepper finds 11."""
    body = _fn_body(MAIN_TS, "function compareCrossStatsAll(")
    assert "identicalBlocks.push(i)" in body, \
        "the echo positions are no longer recorded where they are counted"
    assert "identical: identicalBlocks.length" in body, \
        "the count is computed apart from the positions it should agree with"
    walk = _fn_body(MAIN_TS, "function compareSignalList(")
    assert "compareCrossStatsAll()" in walk, \
        "the stepper builds its own opinion of which rows are echoes"


def test_the_two_signals_keep_their_different_shapes():
    """Echoes are rows. "Selected but not translated" is a CHAPTER state (D-232:
    only production_summary.json knows a skip was deliberate), so there is no row
    to point at and stepping has to move whole chapters."""
    walk = _fn_body(MAIN_TS, "function compareSignalList(")
    assert 'ch.state === "unchanged_selected"' in walk
    assert "block: null" in walk, \
        "a chapter-level finding is given a row index it does not have"
    step = _fn_body(MAIN_TS, "function compareStepSignal(")
    assert "hit.block === null" in step and "compareGoToChapter(hit.chapter)" in step, \
        "the chapter-level signal is stepped as though it named a paragraph"


def test_only_the_walkable_note_chip_is_a_button():
    """The other four count chapters this pairing has nothing to show for. A
    button that lands on an empty column is a worse answer than a number."""
    cross = _fn_body(MAIN_TS, "function compareRenderCrossSummary(")
    assert 'const walkable = labelKey === "compare.chip.unchangedSelected"' in cross
    assert "onClick: walkable ?" in cross


def test_pressing_a_focused_chip_lets_go_of_it():
    """The chip is the switch, so it has to work both ways — otherwise focusing
    a finding is a one-way door out of the whole book."""
    body = _fn_body(MAIN_TS, "function compareSetSignal(")
    assert "kind === compareSignal ? null : kind" in body, \
        "pressing the focused chip again no longer clears it"
    assert "compareSetFilter(false)" in body, \
        "letting go of the echoes leaves the book filtered to them"


def test_the_focused_signal_does_not_survive_a_pairing_change():
    """Its hits index into the chapters of the pairing that built them, and the
    echo list is scored against a different right-hand text on the other."""
    body = _fn_body(MAIN_TS, "function compareApplyPairing(")
    assert "compareSignal = null" in body
    opened = _fn_body(MAIN_TS, "async function openCompareDialog(")
    assert "compareSignal = null" in opened, \
        "a focused finding survives into the next book"


# ── the semantic palette and the marks ──────────────────────────────────────

STYLES = (REPO / "src/styles.css").read_text(encoding="utf-8")


def test_the_attention_colour_is_a_token_and_not_two_literals():
    """`var(--warn, …)` appeared at 21 places with `--warn` defined NOWHERE, so
    every one fell back to a literal — and to two different ones (#b06a00
    seventeen times, #b8860b four). The de-facto amber is now a token, which is
    also the only way it can lift in dark mode."""
    assert re.search(r"^\s*--attention:", STYLES, re.M), "the token is gone again"
    # Declarations only. The comment above the token records both the old name
    # and the two literals it replaced, and that record is the point of it.
    decls = re.sub(r"/\*.*?\*/", "", STYLES, flags=re.S)
    assert not re.search(r"var\(--warn[,)]", decls), \
        "something is reading an undefined token again"
    # …outside the token's own declaration, which is where the value belongs.
    elsewhere = re.sub(r"--attention:[^;]+;", "", decls)
    assert not re.search(r"#b06a00|#b8860b", elsewhere, re.I), \
        "an amber literal is back beside the token"


def test_attention_and_edited_stay_tellable_apart_in_the_dark():
    """They sit side by side in the same bar. The old `--warning` alias resolves
    to the dark accent, which is exactly the collision to avoid here."""
    dark = STYLES[STYLES.index("@media (prefers-color-scheme: dark)"):]
    dark = dark[:dark.index("\n}")]
    att = re.search(r"--attention:\s*(#[0-9a-fA-F]{6})", dark)
    acc = re.search(r"--accent:\s*(#[0-9a-fA-F]{6})", dark)
    assert att and acc, "one of the two is no longer set for dark"
    assert att.group(1).lower() != acc.group(1).lower(), \
        "attention and edited are the same colour at night"


def test_problem_and_edited_are_references_not_copies():
    """They ARE the danger and accent colours; a copy is a thing that drifts,
    and custom properties resolve at use so a reference follows the dark block
    for free."""
    root = STYLES[STYLES.index(":root {"):]
    root = root[:root.index("\n}")]
    assert re.search(r"--problem:\s*var\(--danger\)", root)
    assert re.search(r"--edited:\s*var\(--accent\)", root)


def test_one_mark_per_concept():
    """The same idea was drawn three ways depending on where you met it: an echo
    was `≡` in the rail, "≡ source" in the row and the word "echo" in the chip.
    Each was legible alone and none taught the next."""
    for kind in ("edited", "echo", "untranslated", "skipped", "glossary", "fault"):
        assert f"{kind}:" in MAIN_TS[MAIN_TS.index("COMPARE_MARK_PATHS"):][:1600], \
            f"the {kind} mark has no drawing"
    # Built through the DOM, never innerHTML: the app runs under a CSP.
    body = _fn_body(MAIN_TS, "function compareMark(")
    assert "createElementNS" in body and "innerHTML" not in body
    # currentColor throughout, so a mark takes its container's semantic tone
    # rather than carrying a colour of its own.
    assert 'setAttribute("stroke", "currentColor")' in body


def test_the_literal_glyphs_are_gone_from_the_rail_and_the_badge():
    """A literal ≡ in a translated string is a drawing no locale can change and
    no legend can explain."""
    assert "{{count}} ≡" not in json.dumps(EN_JSON, ensure_ascii=False)
    assert EN_JSON["compare.echoBadge"] == "source"
    rail = _fn_body(MAIN_TS, "function compareRenderRail(")
    assert "✎" not in rail, "the rail draws a literal pencil again"


def test_only_a_genuine_fault_takes_the_problem_tone():
    """D-232: nothing the app can run separates a correctly untouched
    bibliography from an echoed preface (4 true positives in 85 flags). Every
    flavour of "unchanged" stays neutral and is distinguished by its MARK, which
    costs nothing and claims nothing."""
    cross = _fn_body(MAIN_TS, "function compareRenderCrossSummary(")
    rows = re.findall(r'\[\w+,\s+"compare\.chip\.(\w+)".+?"(\w+)",\s+(undefined|"problem")\]', cross)
    tones = dict((name, tone) for name, _t, tone in
                 [(m[0], m[1], m[2]) for m in rows])
    assert tones, "the note-chip table moved"
    for state in ("unchangedSelected", "skipped", "unchangedUnknown"):
        assert tones[state] == "undefined", f"{state} took a severity colour"
    for state in ("gaps", "missing"):
        assert tones[state] == '"problem"', f"{state} lost its fault colour"


def test_the_dead_dot_rule_is_gone_and_the_live_one_has_a_rule():
    """Two mirror-image defects: `.cmp-dot-warn` was a CSS rule no code could
    produce, and `.cmp-gloss-broken` was a class the code sets that no rule ever
    answered — a state that existed in the DOM and nowhere on screen."""
    assert ".compare-rail-dot.cmp-dot-warn" not in STYLES, \
        "a dot state that cannot occur is back"
    assert "cmp-gloss-broken" in MAIN_TS
    assert "[data-cmp-block].cmp-gloss-broken" in STYLES, \
        "the dropped-glossary row still draws nothing"


def test_the_row_tag_collapses_its_list_and_keeps_it_in_the_tooltip():
    """A sweep ("fix it everywhere") rewrites every paragraph carrying the term,
    so several dropped forms on one row is ordinary rather than exotic — and the
    tag naming all of them lands on dozens of rows at once. It collapses to a
    count, and the full list stays reachable, which is this file's standing rule:
    shortening a label must never delete a finding."""
    body = _fn_body(MAIN_TS, "function compareUpdateGlossWarnings(")
    assert "dropped.length === 1" in body, "the tag spells out every dropped form again"
    assert 'compare.gloss.editDropped.count' in body
    assert 'editDropped.title", { terms: dropped.join(", ") }' in body, \
        "the collapsed tag drops the forms instead of moving them to the tooltip"
    assert "{{terms}}" in EN_JSON["compare.gloss.editDropped.title"], \
        "the tooltip no longer names what was dropped"
    # One tag per row, always: the badge is removed and rebuilt on every pass.
    assert '.cmp-gloss-warn")?.remove()' in body


def test_the_row_tag_is_quieter_than_the_bar_chip_it_copied():
    """Same shape at both scales was the mistake: on the bar a chip is one of six
    findings on a strip of interface, in the column it repeats down a reading
    surface. The box goes.

    The measured half: dimming the amber was tried and rejected. `--attention`
    on the right column is 4.03:1 — the shipped tag was ALREADY under AA for
    9.8px type — and a 0.78 opacity veil took it to 2.87:1. `--muted` reads
    7.68:1 light / 6.50:1 dark, so the label got quieter and more legible at
    once. Colour keeps doing semantic work where it is not also body text: the
    mark, the row's left edge, the gutter."""
    rule = STYLES[STYLES.index(".cmp-gloss-warn {"):]
    # Declarations only — the comment inside this one records the measurement
    # that rejected the opacity veil, and that record is the point of it.
    rule = re.sub(r"/\*.*?\*/", "", rule[:rule.index("}")], flags=re.S)
    assert "border:" not in rule and "background" not in rule, \
        "the row tag is a filled, bordered pill again"
    assert "color: var(--text-muted)" in rule, \
        "the tag's label is back on a colour that fails AA at this size"
    assert "opacity" not in rule, \
        "an opacity veil is back on a tag that was already under AA without one"
    assert ".cmp-gloss-warn .cmp-mark { color: var(--attention); }" in STYLES, \
        "the mark lost the semantic colour the label handed it"


# ── the consolidated bar ────────────────────────────────────────────────────

def test_the_findings_share_one_bar_and_one_drawer():
    """Four strips — chips, stepper, glossary banner, an edit sentence stranded
    among the chapter's own facts — pushed the columns a fifth of the way down
    the screen. One bar, one drawer, one shape per finding."""
    html = INDEX_HTML
    bar = html.index('id="compare-quality"')
    panel = html.index('id="compare-quality-panel"')
    for el in ('id="compare-summary"', 'id="compare-signal-nav"'):
        assert bar < html.index(el) < panel, f"{el} left the quality bar"
    for el in ('id="compare-glossary-body"', 'id="compare-edit-panel"'):
        assert html.index(el) > panel, f"{el} is not in the shared drawer"


def test_the_drawer_is_an_accordion():
    """Two independent drawers would let both stand open at once, and they are
    alternative readings of the same book — the only thing that buys is less
    room for the columns."""
    body = _fn_body(MAIN_TS, "function compareTogglePanel(")
    assert "compareOpenPanel === which ? null : which" in body, \
        "pressing the open chip again no longer closes it"
    render = _fn_body(MAIN_TS, "function compareRenderQualityPanel(")
    assert 'open !== "glossary"' in render and 'open !== "edits"' in render, \
        "the drawer can show two panels at once"


def test_the_chapter_bar_is_not_swallowed_by_the_quality_bar():
    """The quality bar is about the BOOK. The pill and the chapter stat are about
    the chapter on screen, and D-403 moved that pill out of the control row
    precisely so it would sit beside what it describes."""
    html = INDEX_HTML
    assert html.index('class="compare-chapterbar"') > html.index('id="compare-quality-panel"')
    bar_start = html.index('id="compare-quality"')
    bar_end = html.index('id="compare-quality-panel"')
    assert 'id="compare-chapter-state"' not in html[bar_start:bar_end]


def test_the_undo_links_sit_with_the_count_they_act_on():
    """They were at the far end of the chapter bar, two rows from the sentence
    saying how much there was to undo."""
    panel = INDEX_HTML.split('id="compare-edit-panel"', 1)[1].split("</div>", 1)[0]
    assert 'id="compare-revert"' in panel and 'id="compare-revert-all"' in panel


def test_the_glossary_chip_keeps_the_measured_sentence_in_its_drawer():
    """D-328's wording is a finding, not a caption. Shortening the banner to a
    chip may not delete it — it becomes the drawer's first line."""
    body = _fn_body(MAIN_TS, "function compareRenderGlossaryPanel(")
    assert 'head.className = "compare-gloss-head"' in body, \
        "the measured sentence lost its home in the drawer"
    assert "compare-gloss-seg" in body, "the segments were rewritten away"
    # …and the chip itself carries the flagged count, which is the measured one.
    assert "`${off} / ${n}`" in body


def test_the_most_changed_jump_goes_through_the_shared_path():
    """Assigning a <select>'s value in script fires no change event, so this was
    the one route into a chapter that skipped the flush and the exit guard —
    whatever was typed went with the old DOM."""
    body = _fn_body(MAIN_TS, "function compareRenderSummary(")
    jump = body[body.index("compare-jump"):]
    assert "compareGoToChapter(mostIdx)" in jump, \
        "the most-changed jump sets the selection directly again"
    assert "compareSelect.value = String(mostIdx)" not in jump


def test_the_edit_chip_disappears_with_the_last_edit():
    """Undoing everything leaves the drawer open on a chip that no longer
    exists."""
    body = _fn_body(MAIN_TS, "function compareAppendSharedChips(")
    assert 'compareOpenPanel === "edits"' in body and "compareOpenPanel = null" in body


def test_the_legend_is_built_from_the_table_that_draws_the_marks():
    """A legend maintained by hand comes to describe a mark the app no longer
    uses, which is worse than no legend."""
    body = _fn_body(MAIN_TS, "function compareFillLegend(")
    assert "compareMark(kind)" in body, "the legend draws its own icons"
    for kind in ("edited", "echo", "glossary", "untranslated", "skipped", "fault"):
        assert f'"{kind}"' in body, f"the {kind} mark has no legend entry"
    # Built once, and through the app's own popover pattern — one open at a
    # time, closed by Escape and by a click outside, like every other `?`.
    assert "if (!list || list.childElementCount) return" in body
    assert "registerInfoPopover(legendBtn, legendPop, legendClose)" in MAIN_TS


def test_every_mark_has_a_legend_string():
    """The drawing is guessable at best; the sentence is the part that teaches."""
    for kind in ("edited", "echo", "glossary", "untranslated", "skipped", "fault"):
        assert f"compare.legend.{kind}" in EN_JSON, \
            f"the {kind} mark is in the legend with nothing to say"


def test_a_zero_count_chip_is_hidden_except_where_the_zero_is_the_finding():
    """One convention, applied everywhere: a count of nothing is not a finding
    and does not take a chip. The echo chip is the exception and stays — "0 rows
    echo the original" is the answer to "did my money buy a real translation",
    and it is pinned separately."""
    cross = _fn_body(MAIN_TS, "function compareRenderCrossSummary(")
    assert "if (!count) continue;" in cross, "zero-count note chips are drawn again"
    shared = _fn_body(MAIN_TS, "function compareAppendSharedChips(")
    assert "if (book > 0)" in shared, "an edit chip is drawn for a book with no edits"
