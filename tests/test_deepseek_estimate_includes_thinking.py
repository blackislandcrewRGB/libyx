"""The quote must include what DeepSeek's reasoning actually costs (D-389).

THE DEFECT. `THINKING_OUTPUT_MULT` is keyed by MODEL, and DeepSeek's reasoning
is not a property of the model — the same model reasons or does not depending on
a setting in Advanced options. So a run with reasoning on was quoted as if it
had none. Measured on one complete book: quoted ~$0.31, billed $0.9069.

Why the number is a number now and was not before. D-369 declined to price it
because DeepSeek's reasoning looked like a constant cost per REQUEST — the wrong
shape for a per-token multiplier — and because guessing would be the blind
parameter flip this codebase writes mutation tests against. D-371 then found
reasoning scales with payload after all, and the whole-book run supplied the
figure: 34 calls, 862 914 output tokens, 660 302 of them reasoning. A 76.5%
share leaves visible text at 23.5%, i.e. a 4.26x output multiplier. At 4.3 the
quote would have been ~$0.89 against a $0.9069 receipt.

Why ONE number for three levels. `low` and `max` are not measured and cannot be
from probes: two probes an hour apart returned 2 350 and 3 511 reasoning tokens
for the SAME prompt at `high`, and `max` returned 26 — below `low`. Per-level
ratios from single probes would be noise dressed as measurement. High's factor
over-quotes `low` (this file's stated preference) and may under-quote `max`,
which the UI now says out loud.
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

# The receipt this multiplier was fitted to.
BOOK_OUTPUT_TOKENS = 862_914
BOOK_REASONING_TOKENS = 660_302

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
OUT.deepseek_on  = thinkingOutputMult(DS, true);
OUT.deepseek_off = thinkingOutputMult(DS, false);
OUT.flash_on     = thinkingOutputMult("deepseek/deepseek-v4-flash", true);
// The setting cannot reach an OpenRouter-hosted DeepSeek, so its output is not
// inflated and must not be quoted as if it were.
OUT.openrouter_on = thinkingOutputMult("openrouter/deepseek/deepseek-v4-pro", true);
// The map's own entry must survive, on or off.
OUT.gemini_on  = thinkingOutputMult("gemini/gemini-3.1-pro-preview", true);
OUT.gemini_off = thinkingOutputMult("gemini/gemini-3.1-pro-preview", false);
OUT.plain_on   = thinkingOutputMult("gpt-5.6-terra", true);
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
    driver = tmp_path_factory.mktemp("multdrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_reasoning_on_inflates_the_quote(mult) -> None:
    assert mult["deepseek_on"] > 4, (
        "a DeepSeek run with reasoning on is quoted as if it had none — the "
        "error the whole-book receipt measured at ~3x"
    )
    assert mult["flash_on"] == mult["deepseek_on"]


def test_reasoning_off_is_left_exactly_as_it_was(mult) -> None:
    """Off is the default and the tested setting. Nothing about this change may
    move the quote for the users who never touched the control."""
    assert mult["deepseek_off"] == 1
    assert mult["plain_on"] == 1


def test_an_openrouter_deepseek_is_not_inflated(mult) -> None:
    """The setting never reaches it, so neither does the multiplier."""
    assert mult["openrouter_on"] == 1


def test_the_model_keyed_map_still_wins_where_it_applies(mult) -> None:
    """Gemini 3.1 Pro's 1.9 is a property of the model and is unconditional."""
    assert mult["gemini_on"] == 1.9
    assert mult["gemini_off"] == 1.9


def test_the_multiplier_matches_the_run_it_was_measured_from(mult) -> None:
    """Not a round number someone liked: it is 1 / (1 - reasoning share) from a
    complete book. If the constant is edited, this recomputes the share it
    implies and fails unless the note was re-measured with it."""
    visible = BOOK_OUTPUT_TOKENS - BOOK_REASONING_TOKENS
    measured = BOOK_OUTPUT_TOKENS / visible
    assert abs(mult["deepseek_on"] - measured) < 0.1, (
        f"the constant is {mult['deepseek_on']} but the measured run implies "
        f"{measured:.2f} — re-measure before changing it, or change the note too"
    )


def test_the_note_keeps_the_evidence_and_the_two_caveats() -> None:
    """The reason D-369 gave for NOT doing this is on the record, and so is the
    reason it became possible. A future reader who deletes the numbers loses
    both, and the next person to 'clean up' the constant has nothing to check
    it against."""
    i = MAIN_TS.index("const DEEPSEEK_THINKING_OUTPUT_MULT")
    note = MAIN_TS[max(0, i - 2200):i]
    assert "660 302" in note and "862 914" in note, "the receipt is gone"
    assert "0.9069" in note, "the billed total the constant was checked against is gone"
    assert "26" in note and "3 511" in note, (
        "the probe noise that rules out per-level numbers is gone — without it "
        "the single constant looks like laziness rather than a decision"
    )


def test_the_ui_no_longer_says_the_estimate_ignores_it() -> None:
    """That sentence was true and is now false. A stale disclaimer is worse
    than none: it tells the user to mentally add a cost that is already in the
    figure."""
    en = json.loads((REPO / "src" / "i18n" / "locales" / "en.json")
                    .read_text(encoding="utf-8"))
    risk = en["adv.deepseekThinking.risk"]
    assert "does not include it" not in risk
    assert "does account for it" in risk
    # The honest limits travel with the claim.
    assert "Low" in risk and "Max" in risk


def test_the_estimate_actually_calls_the_helper() -> None:
    """A multiplier nothing reads is a comment. The old expression indexed the
    map directly; the new one has to go through the function that knows about
    the setting."""
    i = MAIN_TS.index("const outputToks = inputToks * OUTPUT_EXPANSION")
    expr = MAIN_TS[i:i + 260]
    assert "thinkingOutputMult(" in expr
    assert re.search(r"THINKING_OUTPUT_MULT\[translateModel\]", expr) is None


def test_changing_the_reasoning_level_repaints_the_quote() -> None:
    """Reported from a real build: switching High -> Off left the old figure on
    screen until an unrelated click repainted it.

    The estimate reads `deepseekThinkingOn()` (the 3.4-7.8 range D-534 added),
    so every surface that can change that value has to recompute. It did not,
    because both handlers still carried a comment from before D-534 saying the
    quote did not model reasoning — true when written, false since.

    Three call sites, and the third is the one that is easy to miss: without a
    repaint on close, adding the live one would make CANCEL leave an abandoned
    edit's number on screen.
    """
    main_ts = MAIN_TS

    inline = main_ts.split(
        "deepseekThinkingInlineSelect.addEventListener(\"change\"", 1)[1]
    inline = inline.split("});", 1)[0]
    assert "updateTimeEstimate();" in inline, (
        "the inline reasoning control does not repaint the quote"
    )

    modal = main_ts.split('deepseekThinkingSelect?.addEventListener("change"', 1)[1]
    modal = modal.split("});", 1)[0]
    assert "updateTimeEstimate();" in modal, (
        "the modal's reasoning control does not repaint the quote"
    )

    close = main_ts.split("function closeAdvancedModal(): void {", 1)[1]
    close = close.split("\n  }", 1)[0]
    assert "updateTimeEstimate();" in close, (
        "Cancel must put the committed quote back — otherwise the live refresh "
        "above leaves the abandoned edit's figure on screen"
    )


def test_the_stale_claim_that_the_quote_ignores_reasoning_is_gone() -> None:
    """That sentence was true before D-534 and false after, and it is why the
    repaint was missing. Pinned so it cannot be reintroduced by someone copying
    the OpenAI handler, where the same sentence IS still true."""
    main_ts = MAIN_TS
    assert "it does not model DeepSeek\n    // reasoning" not in main_ts
    assert "does not model DeepSeek reasoning" not in main_ts
