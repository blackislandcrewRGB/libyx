"""The Stats tab times both passes, and never one as the other.

The tab measured translate wall-clock from the day it shipped and polish
wall-clock never — `polish_summary.json` carried `started_at`/`finished_at` the
whole time (the same `_build_run_stats` writes both), so the data was on disk
and simply unread. On the reference library that is 33 books and four cells
worth having apart: translate-batch 27 min/book against polish-batch 20,
translate-realtime 32 against polish-realtime 41.

What has to stay true is the SPLIT. Two vectors of the same `ModeTime` shape,
one per pass, is a copy-paste away from a section that renders the translate
numbers under a polish heading — the failure the cost pair already guards
against (a model billed for work it never did, D-'s blended table). These tests
pin the bridge on both sides and the wiring in between; the arithmetic itself is
pinned in Rust (`compute_stats_times_the_polish_pass_by_its_own_mode`).
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
DB_RS = (REPO / "src-tauri/src/db.rs").read_text(encoding="utf-8")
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


def test_the_polish_timing_field_crosses_the_bridge():
    """Same field name on both sides, same shape — the `model_labels` pattern.
    A Rust field the TypeScript interface doesn't declare is invisible to the
    renderer, and the compiler has nothing to say about it."""
    assert "pub polish_time_by_mode: Vec<ModeTime>," in DB_RS
    assert "pub total_polish_seconds: f64," in DB_RS
    assert "polish_time_by_mode: ModeTime[];" in MAIN_TS
    assert "total_polish_seconds: number;" in MAIN_TS


def test_polish_time_is_measured_from_the_polish_summary():
    """`production_summary.json` is the translate record and `polish_summary.json`
    the polish one. Timing the polish off the wrong file is exactly the anomaly
    the translate side already carries a read-guard for — one book on the
    reference library has a production summary describing a polish-batch.

    Scoped to the polish block itself (`polish.as_ref()` → the accumulate), not
    to the whole function: `prod.get("started_at")` appears legitimately in the
    translate block above, so a laxer window would pass no matter which blob the
    polish read from."""
    body = _fn_body(DB_RS, "pub fn compute_stats(")
    start = body.index("if let Some(p) = polish.as_ref() {")
    block = body[start:body.index("s.total_polish_seconds", start)]
    assert 'p.get("started_at")' in block and 'p.get("finished_at")' in block, \
        "the polish duration is not read from the polish_summary blob"
    assert "prod.get(" not in block, \
        "the polish bucket is reading the translate summary inside its own block"


def test_a_polish_summary_that_is_not_a_polish_is_not_timed():
    """Mirror of the `describes_a_polish` guard, pointed the other way. A summary
    with no mode at all is a different case and stays, under "unknown" — dropping
    it would shrink the book count with nothing on screen to say so."""
    body = _fn_body(DB_RS, "pub fn compute_stats(")
    assert "describes_a_polish_run" in body, \
        "the polish-mode guard is gone; a translate-moded summary would be timed"
    assert 'is_none_or(|m| m.starts_with("polish"))' in body, \
        "the guard no longer lets a mode-less polish summary through"
    assert 'polish_mode.unwrap_or("unknown")' in body, \
        "a mode-less polish is being dropped instead of bucketed as unknown"


def test_each_time_section_renders_its_own_pass():
    """The one failure worth a test: both sections calling the same builder is
    the point (one duration format, one sort), and passing the same vector twice
    is what that costs. `renderStatsValueSection` would render it happily."""
    body = _fn_body(MAIN_TS, "function renderStats(")
    translate_call = re.search(
        r't\("stats\.section\.time_per_book_by_mode"\),\s*timeRowsFor\((s\.\w+)\)', body)
    polish_call = re.search(
        r't\("stats\.section\.polish_time_per_book_by_mode"\),\s*timeRowsFor\((s\.\w+)\)', body)
    assert translate_call, "the translate time section no longer renders through timeRowsFor"
    assert polish_call, "the polish time section is missing or renders another way"
    assert translate_call.group(1) == "s.time_by_mode", translate_call.group(1)
    assert polish_call.group(1) == "s.polish_time_by_mode", polish_call.group(1)


def test_both_time_headings_name_their_pass():
    """"Time per book, by mode" was unambiguous while it was the only clock on
    the page. Beside a second one it is a heading the reader has to guess at —
    the same reason the cost pair says "Translation cost" and "Polish cost"."""
    translate = EN_JSON["stats.section.time_per_book_by_mode"]
    polish = EN_JSON["stats.section.polish_time_per_book_by_mode"]
    assert "Translation" in translate, translate
    assert "Polish" in polish, polish
    assert translate != polish
    # And the headline card, which is translate-only and did not say so.
    assert "stats.card.total_time.title" in EN_JSON
    assert "polish" in EN_JSON["stats.card.total_time.title"].lower()


def test_the_polish_card_tooltip_is_actually_attached():
    """A tooltip key that exists in the catalogue but is never passed to `card()`
    is a fix that only happened in the translation file."""
    body = _fn_body(MAIN_TS, "function renderStats(")
    assert 't("stats.card.total_time.title")' in body, \
        "the total-time card no longer carries its translate-only tooltip"
