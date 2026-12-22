"""Every bar table can be turned round, and the count tables were in no order.

The ask was a sort control. What the ask uncovered is that `by_language`,
`by_provider`, `by_model`, `by_mode` and `by_intensity` arrived from Rust in
BTreeMap order — alphabetical by RAW KEY, so "By model" was ordered by strings
like `openrouter/qwen/qwen3-8b` that the reader never sees. Not by size, and not
even alphabetical by the labels on screen. Those now lead with the biggest bar.

The two cost tables keep leading with the CHEAPEST, because that is the question
they were built to answer; the toggle is there because the other question —
where the money actually went — is the same table read the other way round.
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src/styles.css").read_text(encoding="utf-8")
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


STATS = _fn_body(MAIN_TS, "function renderStats(")
ROWS = _fn_body(MAIN_TS, "function renderStatsRows(")


def test_the_sort_key_is_the_bar_itself():
    """Which is what lets the control be an icon of three bars and no words:
    "descending" and "longest first" are the same sentence."""
    assert "desc ? b.value - a.value : a.value - b.value" in ROWS, \
        "the sort no longer orders by the value the bar is drawn from"


def test_every_bar_table_can_be_turned_round():
    for sec in ("cost_by_model", "polish_cost_by_model",
                "by_model", "by_provider", "by_language", "by_mode", "by_intensity",
                "time_by_mode", "polish_time_by_mode",
                "estimate_error", "polish_estimate_error"):
        block = STATS[STATS.index(f'id: "{sec}"'):][:260]
        assert "sortable: true" in block, f"{sec} has no direction toggle"


def test_the_cost_tables_still_open_on_the_cheapest():
    """The one deliberate exception, and it predates this control: the table is
    the model-choice signal, and that answer is at the top of an ascending
    list."""
    for sec in ("cost_by_model", "polish_cost_by_model"):
        block = STATS[STATS.index(f'id: "{sec}"'):][:260]
        assert "defaultDesc: false" in block, f"{sec} no longer leads with the cheapest"
    # Everything else leads with the biggest bar, via the default.
    assert "opts.defaultDesc ?? true" in ROWS


def test_the_toggle_is_its_own_button_not_a_nested_one():
    """A button inside a button is invalid HTML, and in a browser that renders
    it anyway the inner click also folds the section."""
    shell = _fn_body(MAIN_TS, "function statsSectionShell(")
    assert 'head.className = "stats-section-heading"' in shell
    assert 'document.createElement("div")' in shell[:shell.index("stats-section-heading")] or \
        'const head = document.createElement("div")' in shell
    assert 'fold.className = "stats-section-fold"' in shell
    assert "fold.addEventListener" in shell, "the fold handler is not on the fold button"
    assert 'btn.className = "stats-section-sort"' in ROWS


def test_the_control_is_quiet_but_never_hidden():
    """A control that appears on hover is a control nobody finds — and this one
    exists because the order was asked for."""
    block = CSS[CSS.index(".stats-section-sort { opacity"):]
    block = block[:block.index("}")]
    m = re.search(r"opacity: ([\d.]+)", block)
    assert m and float(m.group(1)) > 0, f"the sort toggle is invisible at rest: {block}"


def test_the_direction_survives_a_restart():
    assert 'const STATS_SORT_PREFIX     = "statsSort.";' in MAIN_TS
    hydrate = _fn_body(MAIN_TS, "async function _statsHydrateFlags(")
    assert "STATS_SORT_PREFIX + id" in hydrate, \
        "the direction flag is written but never hydrated — it would forget every restart"
    assert "_statsFlagSet(sortFlag, desc, defaultDesc)" in ROWS


def test_the_tooltip_says_what_the_click_will_do():
    """An icon showing the CURRENT order and a tooltip naming the NEXT one is
    the pair that makes a two-state control readable."""
    assert 'statsIcon(desc ? "sortDesc" : "sortAsc")' in ROWS
    assert 't(desc ? "stats.sort.longestFirst" : "stats.sort.shortestFirst")' in ROWS
    for key in ("stats.sort.longestFirst", "stats.sort.shortestFirst"):
        assert "click" in EN_JSON[key].lower(), EN_JSON[key]
    assert EN_JSON["stats.sort.longestFirst"] != EN_JSON["stats.sort.shortestFirst"]
