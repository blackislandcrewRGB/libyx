"""A Stats bar you can press, landing on exactly the books it counted.

The Library had no filter to open with: `applyLibraryControls` reads three DOM
controls, and its search is a SUBSTRING match over nine fields — so
"gpt-5.4" would also bring back gpt-5.4-mini's books, and "provider" could not
be expressed at all, there being no such field. A drill-down whose result does
not match the number that was clicked teaches the reader to distrust both, so
the filter is an exact match on the same field the backend counted.

Which makes `providerFromModel` a port, and a port is a thing that drifts: the
bars are counted by `db::provider_from_model` in Rust and drilled into by the
TypeScript copy. The pairing tests below are what keep the two the same rule.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
DB_RS = (REPO / "src-tauri/src/db.rs").read_text(encoding="utf-8")
INDEX_HTML = (REPO / "index.html").read_text(encoding="utf-8")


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


def test_the_provider_rule_is_the_same_rule_on_both_sides():
    """Every branch of the Rust original has to exist in the port, or a bar
    would count one set of books and open another."""
    rs = _fn_body(DB_RS, "pub fn provider_from_model(")
    ts = _fn_body(MAIN_TS, "function providerFromModel(")

    # The vendor-prefix branch, including the one alias that is not identity.
    for side in (rs, ts):
        assert '"gemini"' in side and '"google"' in side, side[:200]
    # The prefix-less families.
    for token in ('"anthropic"', '"openai"', '"other"'):
        assert token in rs and token in ts, token
    for stem in ("claude", "anthropic", "gpt"):
        assert stem in rs and stem in ts, stem
    # The o-series rule: an "o" followed by a digit is OpenAI, "opus" is not.
    assert "is_ascii_digit" in rs
    assert "/[0-9]/.test(m.charAt(1))" in ts, \
        "the o3/o4-mini rule is gone or no longer looks at the second character"


def test_drilldown_matches_the_field_the_backend_counted():
    """`translate_model` IS `production_summary.model` (db.rs) — the same field
    `by_model` keys on. Matching anything else would be a different question."""
    assert 'translate_model: js(prod.as_ref(), "model")' in DB_RS, (
        "LibraryEntry.translate_model no longer mirrors production_summary.model "
        "— the model drill-down is now matching a different field than the bar"
    )
    body = _fn_body(MAIN_TS, "function _libraryDrilldownMatches(")
    assert "b.translate_model ?? b.model" in body
    assert "=== d.value" in body, "the match went fuzzy"
    assert "includes(" not in body, "the drill-down is doing a substring match"


def test_language_drills_on_the_same_string_the_bar_counted():
    """Both sides read `meta.json`'s `target_language` verbatim."""
    assert 'meta\n            .get("target_language")' in DB_RS or \
        '.get("target_language")' in DB_RS
    body = _fn_body(MAIN_TS, "function _libraryDrilldownMatches(")
    assert "b.target_language ?? \"\") === d.value" in body


def test_only_the_rows_that_navigate_look_like_it():
    """A pointer over a row that does nothing is a promise the tab cannot keep.
    Mode and polish intensity have no field on a Library card to match on, so
    they get a tooltip and no cursor."""
    row = _fn_body(MAIN_TS, "function statsBarRow(")
    assert "if (r.onClick)" in row, "click affordances are no longer conditional"
    click_block = row[row.index("if (r.onClick)"):]
    for token in ('classList.add("stats-row-click")', 'setAttribute("role", "button")',
                  "tabIndex = 0"):
        assert token in click_block, f"{token} moved out of the conditional"

    stats = _fn_body(MAIN_TS, "function renderStats(")
    # The two sections that must NOT offer one.
    mode_call = stats[stats.index('t("stats.section.by_mode")'):]
    mode_call = mode_call[:mode_call.index("renderStatsSection(t(\"stats.section.by_polish_intensity\")")]
    assert "clickFor" not in mode_call, (
        "the by-mode rows offer a drill-down — LibraryEntry carries no mode, so "
        "the filter would silently mean something else"
    )
    intensity = stats[stats.index('t("stats.section.by_polish_intensity")'):][:400]
    assert "clickFor" not in intensity, "the polish-intensity rows offer a drill-down"


def test_the_shelf_says_why_it_is_short():
    """A filtered Library that looks unfiltered is how a user concludes their
    books are gone."""
    assert 'id="library-drilldown"' in INDEX_HTML
    body = _fn_body(MAIN_TS, "function applyLibraryControls(")
    assert "renderLibraryDrilldownChip()" in body
    # And the controls bar cannot hide on a shelf a drill-down just shortened,
    # or the chip would be the only way out of the filter.
    assert "|| drill !== null" in body, \
        "a drill-down no longer counts as filtering for the controls bar"
    chip = _fn_body(MAIN_TS, "function renderLibraryDrilldownChip(")
    assert "_libraryDrilldown = null" in chip, "the chip cannot be cleared"


def test_every_navigating_row_says_so_in_its_tooltip():
    """The cursor only speaks once the pointer is already on the row."""
    tip = _fn_body(MAIN_TS, "function _statsTip(")
    assert '"stats.tip.openLibrary"' in tip and '"stats.tip.openLibraryBook"' in tip
    assert "if (!navigates) return fact;" in tip, \
        "a non-navigating row can be given the click hint"
