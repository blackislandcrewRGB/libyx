"""Two sections that can look confident on almost no evidence.

The quality bars are drawn from user grades, and the reference library has two
of them across seventy-one books. Rendered as bars, one model at 3.0 and one at
1.0 is a picture of a preference — while the data is a picture of two evenings.

The estimate-vs-actual table has the same shape of problem from the other end:
its figure is a MEDIAN, and a median over one run is that run. The number was
right; nothing on the row said how much of it there was.

Neither is fixed by hiding the section. A section that appears only once you
have found the feature cannot teach you the feature exists — so both say what
they have, and the shape of the thing on screen changes with the evidence.
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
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


def test_too_few_ratings_gets_a_note_not_a_chart():
    assert "const STATS_QUALITY_MIN_RATED = 5;" in MAIN_TS
    assert "if (s.books_rated < STATS_QUALITY_MIN_RATED) {" in STATS, \
        "the quality bars are drawn again regardless of how many grades exist"
    assert 't("stats.quality.sparse"' in STATS
    # The note has to name BOTH numbers — "2 rated" without "of 71" is a
    # different, much more flattering sentence.
    for token in ("{{rated}}", "{{total}}"):
        assert token in EN_JSON["stats.quality.sparse"], token


def test_the_note_points_at_where_a_rating_is_actually_given():
    """There is exactly one rating control in the app — `renderRatingControl`,
    rendered into a book's Details panel, which is reached from its Library
    card. No new storage and no second control: the link goes to the shelf."""
    assert "function renderRatingControl(" in MAIN_TS
    assert MAIN_TS.count("renderRatingControl(") == 3, (
        "a second rating surface appeared — the Stats note links to the Library "
        "because the Details panel was the only place a grade could be set"
    )
    sparse = STATS[STATS.index('t("stats.quality.sparse"'):][:900]
    assert 'switchTab("library")' in sparse, "the empty state's CTA goes nowhere"
    assert "stats.quality.sparseCta" in sparse


def test_zero_ratings_still_renders_the_section():
    """`books_rated > 0` used to gate the whole thing, so the tab was silent
    about a feature precisely for the users who had not found it."""
    assert "if (s.books_rated > 0)" not in STATS, \
        "the quality section is hidden again when nothing is rated"


def test_an_estimate_row_says_how_many_runs_are_behind_it():
    """A median over one run is that run."""
    err = STATS[STATS.index("const errRowsFor"):]
    err = err[:err.index("const errSec")]
    assert 't("stats.label.runs", { count: m.books })' in err, \
        "the run count is no longer on the row"
    assert "dim: m.books < 3" in err, \
        "a one-run row renders as solidly as a nine-run one"
    assert 't("stats.tip.estimateError"' in err
    # Plural forms, because "1 runs" is how a reader learns a number is
    # generated rather than considered.
    assert EN_JSON["stats.label.runs_one"] != EN_JSON["stats.label.runs_other"]
    # And the tooltip must explain WHAT is being compared — the bill against the
    # pre-run quote — not just restate the percentage.
    for key in ("stats.tip.estimateError_one", "stats.tip.estimateError_other"):
        assert "quoted" in EN_JSON[key], EN_JSON[key]


def test_the_dim_rule_is_a_style_not_a_hiding():
    """Dimming says "this is provisional"; dropping the row would say "this did
    not happen". The user paid for that run either way."""
    row = _fn_body(MAIN_TS, "function statsBarRow(")
    assert 'if (r.dim) row.classList.add("stats-row-dim")' in row
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    block = css[css.index(".stats-row-dim {"):]
    block = block[:block.index("}")]
    assert "opacity" in block and "display: none" not in block


def test_a_gap_month_is_drawn_as_a_gap():
    """`cost_by_month` only carries months that have books. Three months in a
    row and three months spread over a year would otherwise draw the same
    picture."""
    dense = _fn_body(MAIN_TS, "function _statsDenseMonths(")
    assert "cost_usd: 0, books: 0" in dense, "empty months are not filled in"
    # …but not invented where the axis cannot place them: "unknown" is a real
    # bucket key from the backend for a summary with no usable timestamp.
    assert "if (first === null || last === null || last < first) return sorted;" in dense
