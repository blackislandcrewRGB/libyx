"""The quote must include what OpenAI's `high` actually costs (D-547).

THE DEFECT, and the reason it survived a review that was looking straight at
it. D-381 shipped the level with the cost "measured to +5-8% of the translate
pass", and BOTH change handlers carried a comment saying a figure that small
had no slot in a per-model multiplier. The measurement behind it was a probe.
Run on a whole book at full batch size, gpt-5.6-luna at `high` spent 104 883 of
252 257 output tokens on hidden reasoning — a 41.6% share, so billed output is
1.71x the text produced, and the receipt is +63% rather than +5-8%.

That is the D-371 shape repeating on a second provider: DeepSeek's reasoning
also looked negligible in probes and was 4.3x in the field.

WHY 1.7 AND NOT 1.12. 1.12 is what would have made this book's quote land on
its receipt exactly, because the base already over-quotes: OUTPUT_EXPANSION x
TOKENS_PER_CHAR asks for 0.424 output tok/char against a measured ~0.32
no-thinking baseline. Calibrating a constant named for reasoning against an
unrelated bias would leave the Off quote and the High quote wrong by different
amounts and make the toggle itself lie — the bill moves +63%, the screen would
move +12%. The cushion is written down in D-547 as its own finding.

WHY A POINT AND NOT A RANGE. One book. DeepSeek earned 3.4-7.8 from seven
complete runs (D-534); Gemini's 1.9 is held to a point for exactly this reason
one block up in the same file. `runHasCostRange` therefore stays false here.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")

# The run this multiplier was fitted to (job b556b52f, 2026-09-02).
BOOK_OUTPUT_TOKENS = 252_257
BOOK_REASONING_TOKENS = 104_883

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

// Everything between the model-keyed map and the helper's doc comment: the
// DeepSeek constants, the OpenAI one, and the pure model gate they share.
const decl = src.slice(src.indexOf("const THINKING_OUTPUT_MULT"),
                       src.indexOf("/** The output-token multiplier"));

const HARNESS = `
const OUT: any = {};
const HIGH = true, OFF = false;
OUT.luna_high  = thinkingOutputMult("gpt-5.6-luna", false, "point", HIGH);
OUT.terra_high = thinkingOutputMult("gpt-5.6-terra", false, "point", HIGH);
OUT.terra_prefixed_high = thinkingOutputMult("openai/gpt-5.6-terra", false, "point", HIGH);
OUT.terra_low  = thinkingOutputMult("gpt-5.6-terra", false, "point", OFF);
OUT.luna_low   = thinkingOutputMult("gpt-5.6-luna", false, "point", OFF);
// GPT-6 (D-725): Sol at Terra's book value, Luna at the family default.
OUT.gpt6sol_high  = thinkingOutputMult("gpt-6-sol", false, "point", HIGH);
OUT.gpt6sol_prefixed_high = thinkingOutputMult("openai/gpt-6-sol", false, "point", HIGH);
OUT.gpt6luna_high = thinkingOutputMult("gpt-6-luna", false, "point", HIGH);
OUT.gpt6sol_low   = thinkingOutputMult("gpt-6-sol", false, "point", OFF);
OUT.gpt6luna_low  = thinkingOutputMult("gpt-6-luna", false, "point", OFF);
// Prefixed forms are the same model and must price the same.
OUT.prefixed_high = thinkingOutputMult("openai/gpt-5.6-sol", false, "point", HIGH);
// High is not honoured on the older families — the sidecar downgrades it to
// Low — so quoting it high would price a setting the run will not use.
OUT.gpt54_high = thinkingOutputMult("gpt-5.4", false, "point", HIGH);
OUT.gpt41_high = thinkingOutputMult("gpt-4.1-mini", false, "point", HIGH);
// One book: no range. Both bounds must return the point.
OUT.luna_high_low_bound  = thinkingOutputMult("gpt-5.6-luna", false, "low", HIGH);
OUT.luna_high_high_bound = thinkingOutputMult("gpt-5.6-luna", false, "high", HIGH);
// The other providers' behaviour must be untouched by the new argument.
OUT.deepseek_on = thinkingOutputMult("deepseek/deepseek-v4-pro", true, "point", HIGH);
OUT.gemini      = thinkingOutputMult("gemini/gemini-3.1-pro-preview", false, "point", HIGH);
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
    driver = tmp_path_factory.mktemp("openaimultdrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_high_inflates_the_quote_on_the_family_that_honours_it(mult) -> None:
    assert mult["luna_high"] > 1.5
    assert mult["terra_high"] > 1
    # Sol has never been measured and keeps the family value (D-724).
    assert mult["prefixed_high"] == mult["luna_high"]


# D-724: five complete gpt-5.6-terra books at `high`, model held fixed and the
# book changed — (output billed, of which hidden reasoning).
TERRA_BOOKS = [
    (212_923, 28_148),
    (270_935, 50_067),
    (124_865, 11_485),
    (125_130, 10_837),
    (216_565, 29_908),
]


def test_terra_is_priced_at_its_own_measured_ratio(mult) -> None:
    """Terra reasons for 1.10-1.23x; Luna for 1.71x. Quoting Terra at Luna's
    figure put five of five Terra quotes 1.73-2.04x over their receipts."""
    import statistics
    ratios = [out / (out - hidden) for out, hidden in TERRA_BOOKS]
    assert abs(mult["terra_high"] - statistics.median(ratios)) < 0.02, (
        f"Terra is quoted at {mult['terra_high']} but its five books imply "
        f"{statistics.median(ratios):.3f} — re-measure before changing it"
    )
    assert min(ratios) <= mult["terra_high"] <= max(ratios)
    # The gap between the models is what makes this a per-model constant
    # rather than a range: Terra's whole spread sits far below Luna.
    assert max(ratios) < mult["luna_high"] - 0.4
    assert mult["terra_prefixed_high"] == mult["terra_high"]
    assert mult["terra_low"] == 1


def test_the_multiplier_matches_the_run_it_was_measured_from(mult) -> None:
    """Not a round number someone liked: 1 / (1 - reasoning share) from one
    complete book. Editing the constant without re-measuring fails here."""
    visible = BOOK_OUTPUT_TOKENS - BOOK_REASONING_TOKENS
    measured = BOOK_OUTPUT_TOKENS / visible
    assert abs(mult["luna_high"] - measured) < 0.05, (
        f"the constant is {mult['luna_high']} but the measured run implies "
        f"{measured:.2f} — re-measure before changing it, or change the note too"
    )


def test_every_other_level_is_left_exactly_as_it_was(mult) -> None:
    """Low is the default and the tested setting: ~50 hidden tokens against
    ~7000 visible (D-538). Nothing here may move the quote for the users who
    never touched the control."""
    assert mult["luna_low"] == 1


def test_high_is_not_priced_where_it_is_silently_downgraded(mult) -> None:
    """The level is saved per user and rides on the JOB, so it routinely meets
    models it was not chosen for; `_openai_reasoning_effort` drops it to Low on
    anything but 5.6. Quoting it high there would price a setting that will not
    be used — the mirror of the output-ceiling gate in app/translator.py."""
    assert mult["gpt54_high"] == 1
    assert mult["gpt41_high"] == 1


def test_one_book_buys_a_point_not_a_range(mult) -> None:
    """DeepSeek's 3.4-7.8 came from seven complete runs. This came from one, so
    both bounds return the point and `runHasCostRange` stays false — the rule
    Gemini's 1.9 is already held to in the same function."""
    assert mult["luna_high_low_bound"] == mult["luna_high"]
    assert mult["luna_high_high_bound"] == mult["luna_high"]
    i = MAIN_TS.index("function runHasCostRange(")
    body = MAIN_TS[i:MAIN_TS.index("\n}", i)]
    assert "openai" not in body.lower(), (
        "runHasCostRange claims a range for OpenAI that no measurement supports"
    )


def test_the_other_providers_are_untouched(mult) -> None:
    assert mult["deepseek_on"] > 4
    assert mult["gemini"] == 1.9


def test_the_note_keeps_the_evidence_and_the_reason_for_the_number() -> None:
    """The +5-8% probe is what made this wrong for a whole release. A reader who
    deletes these numbers loses both the receipt and the reason 1.7 is not the
    1.12 that would have fitted this one book exactly."""
    # The whole note, not a fixed number of characters back from the constant:
    # a later measurement appended to it (D-577) pushed the original receipt out
    # of a 3000-char window and failed this test for growing the evidence rather
    # than for deleting it. Anchored on the note's own header instead, so the
    # assertion keeps meaning "these numbers are in the note" however long it
    # gets.
    start = MAIN_TS.index("// ── …and the same thing on OpenAI, where a probe said it was small")
    i = MAIN_TS.index("const OPENAI_REASONING_OUTPUT_MULT")
    note = MAIN_TS[start:i]
    assert "104 883" in note and "252 257" in note, "the receipt is gone"
    assert "0.3240" in note and "0.1988" in note, (
        "the billed total and its no-reasoning twin are gone — without them "
        "+63% is a claim rather than a measurement"
    )
    assert "5-8%" in note, (
        "the probe figure this replaced is gone; it is the whole reason the "
        "constant is not trusted to a probe next time"
    )
    assert "1.12" in note and "0.424" in note, (
        "the base's own cushion is gone — the next reader will 'fix' 1.7 down "
        "to the number that fitted this one receipt"
    )


def test_the_estimate_actually_passes_the_level(mult) -> None:
    """A multiplier nothing reads is a comment."""
    i = MAIN_TS.index("const outputToks = inputToks * OUTPUT_EXPANSION")
    expr = MAIN_TS[i:i + 400]
    assert "openaiReasoningEffective() === \"high\"" in expr


def test_changing_the_level_repaints_the_quote() -> None:
    """The D-539 defect, pre-empted on the control that was about to acquire it:
    the estimate now models this level, so every surface that can change it has
    to recompute — including the modal's close path, or Cancel leaves an
    abandoned edit's number on screen."""
    inline = MAIN_TS.split('openaiReasoningInlineSelect.addEventListener("change"', 1)[1]
    inline = inline.split("});", 1)[0]
    assert "updateTimeEstimate();" in inline, (
        "the inline reasoning control does not repaint the quote"
    )
    modal = MAIN_TS.split('openaiReasoningSelect?.addEventListener("change"', 1)[1]
    modal = modal.split("});", 1)[0]
    assert "updateTimeEstimate();" in modal, (
        "the modal's reasoning control does not repaint the quote"
    )
    close = MAIN_TS.split("function closeAdvancedModal(", 1)[1].split("\n  }", 1)[0]
    assert "openaiReasoningPending = null" in close and "updateTimeEstimate()" in close


def test_the_quote_follows_the_dropdown_while_the_modal_is_open() -> None:
    """The pending value is what is on screen; the committed one is what Cancel
    restores. Reading the committed value in the estimate would make the figure
    lag one click behind the control — the same defect the DeepSeek twin has an
    `Effective()` helper to avoid."""
    assert "function openaiReasoningEffective(): OpenaiReasoning" in MAIN_TS
    i = MAIN_TS.index("function openaiReasoningEffective")
    body = MAIN_TS[i:MAIN_TS.index("\n}", i)]
    assert "openaiReasoningPending ?? openaiReasoning" in body


def test_the_ui_no_longer_quotes_the_probe() -> None:
    """5-8% was measured, and measured wrong by a factor of ten. It is the one
    number a user reads before choosing to pay it."""
    en = json.loads((REPO / "src" / "i18n" / "locales" / "en.json")
                    .read_text(encoding="utf-8"))
    note = en["adv.openaiReasoning.note"]
    assert "5–8%" not in note and "5-8%" not in note
    assert "60%" in note
    html = (REPO / "index.html").read_text(encoding="utf-8")
    assert "5–8%" not in html
    # ONE copy since the inline box dropped its paragraph: the modal keeps the
    # hint because a <select> has no card to write on, while inline the same
    # sentence opens the High card. Both surfaces still carry the figure.
    assert html.count(note) == 1
    en_high = en["adv.openaiReasoning.card.high.meta"]
    assert "cannot say how much before the run" in en_high
    assert html.count(en_high) == 1


# D-725: GPT-6 Sol and Luna, measured per call before any book ran on them
# (scripts/diag/gpt6_effort_probe.py). A per-call reading is a lower bound on a
# book's, so the probe ranks the models and a person chose the constants: Sol at
# Terra's book median, Luna at the family default.
def test_gpt6_is_quoted_at_the_chosen_constants(mult) -> None:
    assert mult["gpt6sol_high"] == 1.15
    assert mult["gpt6sol_prefixed_high"] == mult["gpt6sol_high"]
    assert mult["gpt6luna_high"] == mult["luna_high"] == 1.7


def test_gpt6_sits_above_its_own_probe_reading(mult) -> None:
    """The per-call probe read Sol 1.013-1.025 and Luna 1.17-1.47 at `high`.
    A constant below the probe's own maximum would under-quote on the one
    chapter we have actually seen — the direction this estimate refuses."""
    assert mult["gpt6sol_high"] >= 1.025
    assert mult["gpt6luna_high"] >= 1.47


def test_gpt6_low_is_not_inflated(mult) -> None:
    """Low measured ~20 hidden tokens on Sol and 0 on Luna."""
    assert mult["gpt6sol_low"] == 1
    assert mult["gpt6luna_low"] == 1
