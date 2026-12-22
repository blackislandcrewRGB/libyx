"""DeepSeek-with-reasoning is quoted as a RANGE, not a point (D-534).

THE DEFECT. `DEEPSEEK_THINKING_OUTPUT_MULT = 4.3` was fitted to one book at a
76.5% reasoning share. Measured over every run in a real library that had
reasoning on and left a usage log — translate pass only, priced call by call in
its own rate window, glossary excluded — the multiplier each run would have
NEEDED runs 3.5 to 7.7 (n=7, median 4.6).

So 4.3 is a fine point and a dishonest single answer, and those are separate
findings. The point stays (4.6 against 4.3 is one decimal, which n=7 cannot
resolve). What changes is the pretence: three of seven runs are quoted below
0.8x of what they cost, and pushing the constant up to 6.2 fixes that only by
over-quoting two runs past 1.7x.

WHY THE RANGE IS NOT SYMMETRIC AROUND THE POINT, and must not be "tidied" into
being: the endpoints are two measurements, not a margin. 4.3 sits low in
[3.5, 7.7] because that is where the observed multipliers actually cluster.

WHY THE SAFETY READINGS TAKE THE CEILING. "What is left on the account" and "has
this run overrun its quote" are both wrong when answered from the middle of a
2.2x spread — the first runs the user out of credit, the second cries wolf on a
run behaving exactly as measured.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")

# The seven runs the endpoints were taken from — the multiplier each NEEDED.
NEEDED = [3.46, 3.79, 4.35, 4.60, 5.85, 7.35, 7.73]
# Rounded OUTWARD from min/max. Rounding to the nearest (3.5 / 7.7) was tried
# and puts the two runs that define the endpoints outside their own range.
EXPECTED_LOW, EXPECTED_HIGH = 3.4, 7.8

_DRIVER = r"""
const fs = require("fs");
const path = require("path");
const ts = require(path.join(process.argv[2], "node_modules", "typescript"));
const src = fs.readFileSync(path.join(process.argv[2], "src/main.ts"), "utf8")
  .split(String.fromCharCode(13)).join("");  // CRLF checkout on Windows

const i = src.indexOf("function thinkingOutputMult(");
const j = src.indexOf("\n}", i);
if (i < 0 || j < 0) {
  console.log(JSON.stringify({ error: "thinkingOutputMult not found" }));
  process.exit(0);
}
const fn = src.slice(i, j + 2);
const decl = src.slice(src.indexOf("const THINKING_OUTPUT_MULT"),
                      src.indexOf("/** The output-token multiplier"));

const HARNESS = `
const OUT: any = {};
const DS = "deepseek/deepseek-v4-pro";
OUT.point = thinkingOutputMult(DS, true, "point");
OUT.low   = thinkingOutputMult(DS, true, "low");
OUT.high  = thinkingOutputMult(DS, true, "high");
OUT.default_is_point = thinkingOutputMult(DS, true);
// Reasoning OFF has no range: the bound must not resurrect a multiplier for a
// run that does not reason.
OUT.off_low  = thinkingOutputMult(DS, false, "low");
OUT.off_high = thinkingOutputMult(DS, false, "high");
// Gemini's 1.9 is one book with no measured spread. Asking for a bound must
// return the point, not a fabricated band around a single sample.
OUT.gemini_low  = thinkingOutputMult("gemini/gemini-3.1-pro-preview", true, "low");
OUT.gemini_high = thinkingOutputMult("gemini/gemini-3.1-pro-preview", true, "high");
// An OpenRouter-hosted DeepSeek never sees the setting (D-389).
OUT.or_high = thinkingOutputMult("openrouter/deepseek/deepseek-v4-pro", true, "high");
console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule([decl, fn, HARNESS].join("\n"), {
  compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.None },
  reportDiagnostics: true,
});
if (out.diagnostics && out.diagnostics.length) {
  console.log(JSON.stringify({ error: "transpile: " +
    out.diagnostics.map(d => ts.flattenDiagnosticMessageText(d.messageText, " ")).join(" | ") }));
  process.exit(0);
}
try { eval(out.outputText); }
catch (e) { console.log(JSON.stringify({ error: String(e) })); }
"""


@pytest.fixture(scope="module")
def mult(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("rangedrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_the_range_brackets_the_point(mult) -> None:
    assert mult["low"] < mult["point"] < mult["high"]
    assert mult["default_is_point"] == mult["point"], (
        "the default bound moved — every existing caller of thinkingOutputMult "
        "silently changed what it quotes"
    )


def test_the_endpoints_are_the_measured_span_rounded_outward(mult) -> None:
    """Not round numbers, and not a margin around the point: they are the
    smallest and largest multiplier seven real runs actually needed, rounded
    OUTWARD. If either is edited, this fails unless the measurement was redone.

    The direction of the rounding is the test. To the nearest decimal the
    endpoints are 3.5 and 7.7, and that interval excludes the very two runs it
    was derived from — an interval fitted to a sample that does not contain the
    sample is not a measurement, it is a typo with a comment.
    """
    assert mult["low"] == EXPECTED_LOW, f"low is {mult['low']}, expected {EXPECTED_LOW}"
    assert mult["high"] == EXPECTED_HIGH, f"high is {mult['high']}, expected {EXPECTED_HIGH}"
    assert mult["low"] <= min(NEEDED), (
        f"low {mult['low']} was rounded INWARD past the run that needed "
        f"{min(NEEDED)} — that run's actual cost now falls below its own quote"
    )
    assert mult["high"] >= max(NEEDED), (
        f"high {mult['high']} was rounded INWARD past the run that needed "
        f"{max(NEEDED)} — that run's actual cost now falls above its own quote"
    )


def test_the_range_contains_every_run_it_was_measured_from(mult) -> None:
    """By construction — and stated as a test so that a later narrowing has to
    argue with the runs rather than with a comment."""
    outside = [m for m in NEEDED if not (mult["low"] <= m <= mult["high"])]
    assert not outside, f"runs needing {outside} fall outside the quoted range"


def test_the_point_is_not_the_middle_and_must_not_be_tidied_into_it(mult) -> None:
    """A reader who 'centres' the point would move the quote for every DeepSeek
    user without measuring anything. The asymmetry is where the data sits."""
    midpoint = (mult["low"] + mult["high"]) / 2
    assert mult["point"] < midpoint, (
        "the point has drifted to the middle of the range — that is a tidy-up, "
        "not a measurement; the observed multipliers cluster low"
    )


def test_reasoning_off_has_no_range(mult) -> None:
    """Off is the default. Asking for a bound must not inflate a run that does
    no reasoning at all."""
    assert mult["off_low"] == 1
    assert mult["off_high"] == 1


def test_a_model_with_one_sample_gets_no_band(mult) -> None:
    """Gemini's 1.9 came from one book. A range around it would be fabricated,
    which is the exact objection D-369 raised against guessing the point."""
    assert mult["gemini_low"] == 1.9
    assert mult["gemini_high"] == 1.9
    assert mult["or_high"] == 1


def test_the_estimator_prices_both_ends_rather_than_scaling_the_total() -> None:
    """Only the translate line moves with the multiplier. Scaling `total` would
    stretch the glossary, voice and review lines too and quote a range wider
    than the one that was measured."""
    i = MAIN_TS.index("const range = runHasCostRange(")
    expr = MAIN_TS[i:i + 400]
    assert 'estimateJobCostUsd(...args, "low")' in expr
    assert 'estimateJobCostUsd(...args, "high")' in expr
    assert not re.search(r"est\.total\s*\*", expr), (
        "the range is being scaled off the point instead of re-priced"
    )


def test_the_safety_readings_take_the_ceiling() -> None:
    """The balance line and the over-estimate alarm must not read the point.
    Three runs in seven exceed it while behaving exactly as measured, so a
    point-based alarm is a false alarm by construction."""
    i = MAIN_TS.index("function translateEstimateBaselineUsd")
    body = MAIN_TS[i:i + 900]
    assert "costCeilingUsd(est)" in body, (
        "the over-estimate baseline is back on the point estimate"
    )
    # Asserted over the whole file rather than a window around the amount
    # string. A character window is a proxy for "these two lines are near each
    # other", and it broke the first time the branch between them grew a
    # comment — which says nothing about the property being protected. What
    # matters is that NO reading of the balance is taken from the point.
    assert "balanceAfterSuffix(costCeilingUsd(est))" in MAIN_TS, (
        "the balance-after line is quoting from the middle of the spread"
    )
    assert "balanceIsShort(costCeilingUsd(est))" in MAIN_TS, (
        "whether the balance covers the run is decided from the point estimate"
    )
    for wrong in ("balanceAfterSuffix(est.total)", "balanceIsShort(est.total)"):
        assert wrong not in MAIN_TS, f"{wrong} reads the point, not the ceiling"


def test_the_model_card_does_not_contradict_the_start_box() -> None:
    """Two surfaces, one screen, one run. The card quoted a confident `~$1.53`
    while the box below it said `$1.23–$2.70` — the same disagreement
    `updateStartBtnState` names in its own comment ("worse than either alone,
    because the two disagreed"), in a new place.

    Reported from a real screenshot after the range shipped, which is why this
    test exists at all: the range was correct and the screen still lied.
    """
    i = MAIN_TS.index("const cardRange = runHasCostRange(")
    expr = MAIN_TS[i:i + 400]
    # The trailing `null, false, "low"` is openaiHighOverride +
    # anthropicThinkingOverride + geminiThinkingOverride (D-684) — the card
    # prices MODELS, so no reasoning setting may reach it. The part this test
    # cares about is unchanged: both ends come from cardArgs.
    assert 'estimateJobCostUsd(...cardArgs, null, "low", null, false, "low").translate' in expr
    assert 'estimateJobCostUsd(...cardArgs, null, "high", null, false, "low").translate' in expr
    assert ".total" not in expr, (
        "the card's range is built from `.total` while its point is `.translate`"
        " — that compares two different quantities across the cards"
    )
    j = MAIN_TS.index("setCardCostBadge(card, cost,")
    assert "cardRange" in MAIN_TS[j:j + 120], "the card range is computed and dropped"


def test_the_card_badge_renders_the_range_with_its_own_tooltip() -> None:
    i = MAIN_TS.index("function setCardCostBadge(")
    body = MAIN_TS[i:i + 2600]
    assert "range.low.toFixed(2)" in body and "range.high.toFixed(2)" in body
    assert 'modelCard.estimatedCostRangeTitle' in body, (
        "the range badge reuses the point's tooltip, which says the figure is "
        "'for this book' without saying why it is two numbers"
    )
    en = json.loads((REPO / "src" / "i18n" / "locales" / "en.json")
                    .read_text(encoding="utf-8"))
    assert "modelCard.estimatedCostRangeTitle" in en
    # The point tooltip must survive — every non-DeepSeek card still uses it.
    assert "modelCard.estimatedCostTitle" in en


def test_the_range_string_exists_and_carries_both_ends() -> None:
    """The keys were renamed when the chip stopped being a sentence: it now
    carries the amount alone, with "This run" as a label beside it and the
    error bar on its own line, so a string reading "This run will cost about
    $X" would be claiming something the element no longer says (D-289)."""
    en = json.loads((REPO / "src" / "i18n" / "locales" / "en.json")
                    .read_text(encoding="utf-8"))
    s = en["start.hint.amountRange"]
    assert "{{low}}" in s and "{{high}}" in s
    # The point string must survive: every non-DeepSeek run still uses it.
    assert "{{total}}" in en["start.hint.amount"]
    # …and the retired pair must be gone from EVERY catalogue, not just this
    # one. A key dropped from English and left in the other 55 is a string that
    # can still be served in translation after it has been taken back.
    for old in ("start.hint.costEstimate", "start.hint.costEstimateRange"):
        stale = [p.name for p in (REPO / "src/i18n/locales").glob("*.json")
                 if old in json.loads(p.read_text(encoding="utf-8"))]
        assert not stale, f"{old} survives in {stale[:5]}"


def test_the_note_keeps_the_measurement_and_the_correction() -> None:
    """Two things a future reader cannot re-derive: the seven needed multipliers,
    and the fact that the first pass of this measurement recommended 6.2 because
    it used a glossary-contaminated actual. Losing the second invites the same
    mistake with the same evidence."""
    i = MAIN_TS.index("const DEEPSEEK_THINKING_OUTPUT_MULT_LOW")
    note = MAIN_TS[max(0, i - 2400):i]
    assert "3.46  3.79  4.35  4.60  5.85  7.35  7.73" in note, "the seven runs are gone"
    assert "median 4.60" in note, "the median that justifies keeping 4.3 is gone"
    assert "OUTWARD" in note, "the rounding direction, and why, is gone"
    assert "cost_usd" in note and "glossary" in note, (
        "the contamination that made the first recommendation wrong is gone"
    )
    assert "75%" in note, (
        "the caveat that min/max of n=7 is not a prediction interval is gone"
    )
