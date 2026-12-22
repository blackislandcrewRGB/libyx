"""Mark the evidence where it stands, and say where the rest of it is.

Two gaps this closes, both about a marker that only exists while you are looking
at it:

  * The identical-row cue was a dashed left edge whose meaning lived in a legend
    — and `compareApplyPairing` HIDES that legend for exactly the cross-language
    pairings that draw the cue. The one reader who needed the key was the only
    one who could never be shown it.
  * In a 600-paragraph chapter, a cue you have scrolled past says nothing about
    whether there are twelve more below. The strip answers that, and it costs
    nothing to compute: `compareMeasureGeom` has already measured every row's
    scroll-space top for the column sync.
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


def test_the_echo_marker_carries_its_own_label():
    """The legend is hidden for these pairings (compareApplyPairing sets
    `compareLegend.hidden = crossLang`), so a bare dashed edge was a key with no
    lock. The badge says it at the row."""
    build = _fn_body(MAIN_TS, "function compareBuildColumns(")
    assert 'badge.className = "cmp-echo-badge"' in build, \
        "the identical row no longer carries a labelled badge"
    assert 't("compare.echoBadge")' in build
    # The premise this test rests on.
    applying = _fn_body(MAIN_TS, "function compareApplyPairing(")
    assert "compareLegend.hidden = crossLang" in applying, \
        "the legend rule changed — revisit whether the badge is still needed"


def test_the_badge_is_not_measured_as_content():
    """The comparison runs on the PARSED ORIGINALS and the badge goes into the
    CLONE. Compare against a clone instead and every marked row would differ
    from its source the moment it was marked — the marker erasing its own
    finding, and the echo count collapsing to zero on the second render."""
    build = _fn_body(MAIN_TS, "function compareBuildColumns(")
    call = re.search(r"compareRowsIdentical\(([^)]*)\)", build)
    assert call, "the identity test moved"
    assert [a.strip() for a in call.group(1).split(",")] == ["l", "r"], \
        f"rows are compared against something other than the parsed originals: {call.group(1)}"
    assert "rEl.insertBefore(badge, rEl.firstChild);" in build, \
        "the badge is no longer confined to the rendered clone"


def test_the_badge_says_what_it_means_including_that_it_is_often_correct():
    """20.6% of rows in the reference library are identical and most correctly so
    (D-232). A marker that reads as an accusation would make the dialog lie."""
    title = EN_JSON["compare.echoBadge.title"]
    assert "Often correct" in title, \
        "the badge tooltip no longer says that an identical paragraph is usually fine"


def test_the_strip_reuses_the_geometry_the_sync_already_measured():
    """Re-measuring per row would force layout on every render for numbers that
    are already sitting in `compareGeom`."""
    body = _fn_body(MAIN_TS, "function compareRenderStrip(")
    assert "const g = compareGeom;" in body, "the strip measures its own positions"
    assert "g.right[i]" in body, "the strip is not plotted from the right column"
    assert "compareScrollToBlock(blockIdx)" in body, \
        "a strip mark no longer jumps by block index"


def test_the_strip_hides_when_rows_cannot_be_paired():
    """Same rule the scroll sync follows: with no geometry there is no honest
    position to plot, so the strip says nothing rather than guessing."""
    body = _fn_body(MAIN_TS, "function compareRenderStrip(")
    assert "if (!g) { collapse(true); return; }" in body, \
        "the strip renders marks without geometry"
    assert "compareColumns.classList.toggle(\"cmp-no-strip\", off);" in body, \
        "an empty strip still holds its column open"
    assert ".compare-columns.cmp-no-strip {" in STYLES
    assert 'id="compare-strip"' in INDEX_HTML


def test_the_strip_is_redrawn_when_the_rows_move():
    """A width change re-wraps every paragraph, so every measured top — and
    every mark plotted from one — is stale."""
    opened = _fn_body(MAIN_TS, "async function openCompareDialog(")
    resize = opened[opened.index('window.addEventListener("resize"'):]
    resize = resize[:resize.index("});")]
    assert "compareMeasureGeom();" in resize and "compareRenderStrip();" in resize, \
        "a resize re-measures the sync but leaves the strip plotted on stale tops"
    chapter = _fn_body(MAIN_TS, "function compareRenderChapter(")
    assert chapter.count("compareRenderStrip();") == 2, \
        "the strip is not redrawn on both chapter paths (paired and one-sided)"


def test_the_strip_is_dropped_when_the_columns_stack():
    """Below 640px the two texts stack, so a vertical strip beside them would
    plot one text against the height of both."""
    narrow = STYLES[STYLES.index("@media (max-width: 640px)"):]
    narrow = narrow[:narrow.index("\n}\n") + 3]
    assert ".compare-strip { display: none; }" in narrow
