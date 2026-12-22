"""The end-of-run debrief on the completed and failed screens.

docs/RUN_DEBRIEF_INVESTIGATION.md, stage A. The completed screen showed four
things — "done", a total, a path and a warning — while the run's own record held
the quote it was measured against, its duration, its coverage and every anomaly
it hit. All of it was already on disk and already rendered, but only in the
Library's Details modal: a different tab, two clicks from the moment the
questions are actually asked.

What is pinned here is mostly about NOT duplicating:

* the completed receipt renders through `_renderSummarySection`, the same
  component the Details modal uses, from the same files — a second renderer
  would be a second thing to drift, and the two would disagree about money;
* a polish run's receipt is polish_summary.json, never the translate's (the
  D-379 family: showing a polish run the numbers of the translate before it);
* the whole thing is best-effort — a run that finished must never be turned
  into an error by its own postscript.
"""
from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
RS = (REPO / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _fn_body(sig: str) -> str:
    i = TS.index(sig)
    depth, started = 0, False
    for k in range(i, len(TS)):
        if TS[k] == "{":
            depth += 1
            started = True
        elif TS[k] == "}":
            depth -= 1
            if started and depth == 0:
                return TS[i:k + 1]
    raise AssertionError(f"unterminated function: {sig}")


def _case_body(name: str) -> str:
    """One `case "<name>": { … }` arm of the render switch."""
    i = TS.index(f'case "{name}": {{')
    depth, started = 0, False
    for k in range(i, len(TS)):
        if TS[k] == "{":
            depth += 1
            started = True
        elif TS[k] == "}":
            depth -= 1
            if started and depth == 0:
                return TS[i:k + 1]
    raise AssertionError(f"unterminated case: {name}")


# ── The data path ───────────────────────────────────────────────────────────

def test_rust_serves_the_failure_receipt() -> None:
    """Stage E writes run_failure.json; without this the frontend cannot see
    it, and the failed screen stays exactly as blank as before."""
    assert "run_failure: Option<serde_json::Value>" in RS, (
        "BookDetails no longer carries run_failure — the failure debrief has "
        "no data source"
    )
    assert 'read_json("run_failure.json")' in RS


def test_the_frontend_type_matches() -> None:
    assert re.search(r"run_failure: Record<string, unknown> \| null;", TS), (
        "the BookDetails interface lost run_failure"
    )


# ── Reuse, not duplication ──────────────────────────────────────────────────

def test_the_completed_receipt_reuses_the_details_renderer() -> None:
    """Same component, same files, so the completed screen and the Library's
    Details panel cannot disagree about what a run cost."""
    body = _fn_body("async function renderRunDebrief(")
    assert "_renderSummarySection(" in body, (
        "the completed receipt no longer goes through _renderSummarySection — "
        "it is now a second renderer of the same files and will drift from the "
        "Details panel"
    )
    assert "get_book_details" in body, (
        "the debrief reads its numbers from somewhere other than the command "
        "the Details panel reads"
    )


def test_a_polish_run_gets_the_polish_summary() -> None:
    """Reading `translate` for a polish job would show it the numbers of the
    translate that preceded it — the D-379 family of mistake."""
    body = _fn_body("async function renderRunDebrief(")
    assert 'jobKindNow === "polish" ? d.polish : d.translate' in body, (
        "the debrief no longer picks the summary by job kind"
    )


# ── Wiring ──────────────────────────────────────────────────────────────────

def test_both_terminal_screens_render_a_debrief() -> None:
    for state in ("completed", "failed"):
        body = _case_body(state)
        assert "renderRunDebrief(" in body, (
            f'the "{state}" screen no longer renders a debrief'
        )
    assert 'renderRunDebrief(lastEpubId, "failed"' in TS
    assert 'renderRunDebrief(lastEpubId, "completed"' in TS


def test_the_box_exists_in_the_markup() -> None:
    assert 'id="run-debrief"' in HTML


def test_the_debrief_is_cleared_on_both_reset_paths() -> None:
    """It is filled asynchronously, so a screen left up after a retry would
    otherwise carry the previous book's total, duration and chapter count."""
    assert TS.count("clearRunDebrief();") >= 2, (
        "the debrief is cleared on fewer than both reset paths — a stale "
        "receipt survives a retry"
    )
    # Cleared everywhere the voice-profile panel beside it is, and for the same
    # reason. If that panel gains a third reset site, this must follow.
    assert TS.count("voiceProfileDetails.hidden = true;") == TS.count("clearRunDebrief();"), (
        "the debrief and the voice-profile panel are reset in a different "
        "number of places; one of them now outlives its screen"
    )


# ── Never make a finished run look broken ───────────────────────────────────

def test_rendering_is_best_effort() -> None:
    """A postscript to a run that already ended must not be able to turn a
    finished translation into an error."""
    body = _fn_body("async function renderRunDebrief(")
    assert "try {" in body and "catch" in body, (
        "renderRunDebrief can throw — a book whose summary is unreadable would "
        "break the completed screen"
    )
    assert 'void renderRunDebrief(' in TS, (
        "the debrief is awaited on the render path; a slow disk read would "
        "hold up the completed screen"
    )


def test_a_missing_receipt_renders_nothing_rather_than_an_empty_box() -> None:
    body = _fn_body("async function renderRunDebrief(")
    assert "if (!sec) return;" in body, (
        "a book with no summary yields an empty bordered box"
    )
    assert "box.hidden = true;" in body


# ── The failure receipt's own rows ──────────────────────────────────────────

def test_the_failure_debrief_leads_with_what_survived() -> None:
    """The fact the failure screen has never stated: those chapters are
    finished and already paid for."""
    body = _fn_body("function _renderFailureDebrief(")
    assert "chapters_written" in body
    assert body.index("chapters_written") < body.index("cost_usd"), (
        "money is reported before what survived — a frightened user reads the "
        "first line, and it should be the reassuring one"
    )
    assert "already paid for" in EN["debrief.value.chaptersKept"], (
        "the chapters line no longer says the work is paid for, which is the "
        "whole reason it leads"
    )


def test_an_unpriceable_failure_shows_no_cost_row() -> None:
    """build_failure_receipt stores null rather than 0.0 (D-230); the renderer
    has to honour that instead of printing $0.00."""
    body = _fn_body("function _renderFailureDebrief(")
    assert 'typeof f.cost_usd === "number" ? f.cost_usd : null' in body
    assert "if (spent !== null)" in body, (
        "an unpriceable failed run would render a cost row, and a $0.00 there "
        "reads as 'this failure was free'"
    )


def test_the_failure_debrief_says_nothing_about_a_clean_run() -> None:
    """Same '> 0 or stay silent' rule the completed receipt uses — a failed run
    should not boast zeroes at someone already having a bad afternoon."""
    body = _fn_body("function _renderFailureDebrief(")
    assert "f.wrong_language_chapters > 0" in body
    assert "f.critic_failed > 0" in body


def test_every_debrief_string_exists() -> None:
    for key in ("debrief.section.failedRun", "debrief.field.gotThrough",
                "debrief.field.gotThrough.title", "debrief.value.chaptersKept",
                "debrief.value.chaptersKeptNoTotal",
                "debrief.field.spentBeforeStopping",
                "debrief.field.spentBeforeStopping.title",
                "debrief.value.spentOfQuote", "debrief.field.criticFailed"):
        assert key in EN, f"{key} is missing from en.json"


def test_the_receipt_reuses_the_existing_details_strings() -> None:
    """Every row the completed receipt shows was already translated for the
    Details panel — the debrief must not re-coin them."""
    body = _fn_body("async function renderRunDebrief(")
    assert 't("bookdetails.section.translation")' in body
    assert 't("bookdetails.section.polish")' in body
