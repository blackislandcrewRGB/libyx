"""Section structure: an order that follows a question, and state that survives.

Three things this pins, all of which look like taste until they break:

  * the order. It used to be an emergent property of fourteen `appendChild`
    calls scattered through a 200-line function, which is the same as saying
    nobody chose it. It is now one list.
  * the durable state. Collapse and show-all are booleans, one per section, in
    `ui_flags.json` — the store D-412 forbids loosening to hold numbers, which
    is exactly why neither of these was allowed to become one.
  * the section ids. A section can carry durable state only if its id is in
    `STATS_SECTION_IDS`, because that list is what hydration walks. An id used
    but not listed would work for one session and forget by the next.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")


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


def test_the_reading_order_is_stated_once():
    """Cards, then spend over time, then the model tables, then what was
    actually run, then the clocks, then the quote's error, then the extremes."""
    order = STATS[STATS.index("for (const sec of ["):]
    order = order[:order.index("]")]
    got = [tok.strip() for tok in order.replace("for (const sec of [", "").split(",")]
    got = [g for g in got if g]
    assert got == [
        "monthSec",
        "costSec", "polishCostSec", "modelSec",
        "providerSec", "langSec", "modeSec", "intensitySec",
        "timeSec", "polishTimeSec",
        "errSec", "polishErrSec",
        "rangeSec",
    ], got
    # Quality is appended after that list, on its own gate — it is the only
    # section about the OUTPUT rather than the bill, and the only one that can
    # be empty while everything above it is full.
    assert STATS.index("for (const sec of [") < \
        STATS.index("if (s.books_rated < STATS_QUALITY_MIN_RATED)")


def test_every_durable_section_id_is_one_hydration_knows_about():
    """An id used but not listed reads as `false` forever: hydration only walks
    the list, so the user's choice would be written and never read back."""
    listed = set(re.findall(r'"([a-z_]+)",', MAIN_TS[
        MAIN_TS.index("const STATS_SECTION_IDS = ["):
        MAIN_TS.index("] as const;", MAIN_TS.index("const STATS_SECTION_IDS = ["))]))
    used = set(re.findall(r'\{ id: "([a-z_]+)"', STATS)) | \
        set(re.findall(r'^\s+id: "([a-z_]+)",', STATS, re.M))
    assert used, "no section declares a durable id at all"
    assert used <= listed, f"used but never hydrated: {sorted(used - listed)}"


def test_collapse_is_a_boolean_in_the_boolean_store():
    """D-412: `ui_flags.json` must not be loosened to hold numbers. Collapse and
    show-all are booleans, so they fit as-is — and must keep fitting."""
    shell = _fn_body(MAIN_TS, "function statsSectionShell(")
    assert "_statsFlagSet(flag, next, defaultCollapsed)" in shell
    setter = _fn_body(MAIN_TS, "async function _statsFlagSet(")
    assert 'invoke("ui_flag_set", { name, value: deviates })' in setter
    assert "value: boolean" in MAIN_TS[
        MAIN_TS.index("async function _statsFlagSet("):
        MAIN_TS.index("async function _statsFlagSet(") + 160]


def test_what_is_stored_is_the_deviation_not_the_state():
    """`ui_flag_get` answers `false` both for "the user said no" and for
    "nothing was ever written". A flag holding STATE is therefore unrecoverable
    for anything whose default is `true` — a sparse quality section the user
    expanded, or a distribution flipped to smallest-first, would snap back to
    the default the moment the localStorage mirror was gone. Storing the
    deviation makes absent and false mean the same thing, which is the only
    thing this store can say."""
    hydrate = _fn_body(MAIN_TS, "async function _statsHydrateFlags(")
    assert "if (v) {" in hydrate, \
        "a false answer from ui_flag_get is being cached as a user decision"
    reader = _fn_body(MAIN_TS, "function _statsFlag(")
    assert "=== true ? !fallback : fallback" in reader, \
        "the flag is being read as state again"
    setter = _fn_body(MAIN_TS, "async function _statsFlagSet(")
    assert "const deviates = value !== fallback;" in setter, \
        "the flag is being written as state again"
    # Reader and writer are two halves of one encoding: every call site has to
    # hand both the same default or the round trip inverts.
    for call in re.findall(r"_statsFlagSet\((\w+), [^,]+, ([\w.? ]+)\)", MAIN_TS):
        assert call[1], call


def test_the_flags_are_ready_before_the_first_paint():
    """A section that expands a beat after it appears is worse than one that
    waits: `renderStats` is synchronous, so the await belongs above it."""
    body = _fn_body(MAIN_TS, "async function loadStats(")
    assert body.index("await _statsHydrateFlags()") < body.index("renderStats(s)")


def test_long_lists_are_capped_and_the_header_admits_it():
    """Nothing may be hidden that the section's own count does not confess."""
    assert "const STATS_ROW_CAP = 8;" in MAIN_TS
    rows = _fn_body(MAIN_TS, "function renderStatsRows(")
    # The cap applies to the SORTED rows, not the incoming ones: with a
    # direction toggle, "the top eight" has to mean the top eight of what is
    # actually on screen.
    assert "sorted.slice(0, cap)" in rows
    assert 't("stats.showAll", { count: rows.length })' in rows, \
        "the expander no longer says how many rows there are in total"
    shell = _fn_body(MAIN_TS, "function statsSectionShell(")
    assert "stats-section-meta" in shell, "the header lost its count"
    # The sections that can actually exceed eight on a real library.
    for sec in ("cost_by_model", "polish_cost_by_model", "by_model",
                "by_language", "estimate_error"):
        block = STATS[STATS.index(f'id: "{sec}"'):][:200]
        assert "STATS_ROW_CAP" in block, f"{sec} is uncapped"


def test_sparse_quality_subsections_start_folded():
    """A two-row quality table is a note, not a chart, and should not take the
    room of one."""
    assert "defaultCollapsed: s.translate_quality.length < 3" in STATS
    assert "defaultCollapsed: s.polish_quality.length < 3" in STATS
