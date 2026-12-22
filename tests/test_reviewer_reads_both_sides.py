"""The translation reviewer reads the source AND the translation, and the
translation is longer.

E7 from bug-hunt part 9 (`docs/FRONTEND_ESTIMATES_REVIEW_INVESTIGATION.md`).

`estimateJobCostUsd` priced the reviewer's input as `inputToks * 2` — source plus
translation, treated as equal length. They are not: the translation is
`OUTPUT_EXPANSION x relativeOutputFactor` longer, which is the same quantity the
translate line two statements above already applies to its own output. The flat
2 under-stated the reviewer by 12 % on a Latin target and by 55 % on Bengali
against an Anthropic reviewer.

This is not a density recalibration — E3 established that the densities are
compensating each other and must stay. It is an arithmetic error that was wrong
whatever the constants are, and the fix reuses the constants unchanged, so the
compensation is undisturbed.

The pass is reachable: 1 of the 29 recorded translate batches in the library ran
with `review_translation=true`.

Behavioural, like the rest of part 9's estimator tests — the block is sliced out
of `src/main.ts`, transpiled with the repo's own TypeScript and executed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

_DRIVER = r"""
const fs = require("fs");
const path = require("path");
const ts = require(path.join(process.argv[2], "node_modules", "typescript"));
const src = fs.readFileSync(path.join(process.argv[2], "src/main.ts"), "utf8")
  .split(String.fromCharCode(13)).join("");  // CRLF checkout on Windows
const a = src.indexOf("// ── Cost estimator ");
const b = src.indexOf("// ── Provider family → api_keys.json account mapping");
if (a < 0 || b < 0 || b <= a) {
  console.log(JSON.stringify({ error: "estimator markers not found" }));
  process.exit(0);
}
const STUBS = `
let lastAssessReport: any = null;
function estimateBookChars(): number { return 280_000; }
// The quote now asks whether DeepSeek reasoning is on (D-389) and whether
// OpenAI's High is on (D-547); this file is about the reviewer's own cost —
// which neither level reaches — so both are off, the defaults.
function deepseekThinkingOn(): boolean { return false; }
function anthropicThinkingOn(): boolean { return false; }
function openaiReasoningEffective(): string { return "low"; }
function geminiThinkingEffective(): string { return "low"; }
`;
const HARNESS = `
const OUT: any = {};
const CHARS = 500000;
// translate model, glossary off, voice off; only the review model varies
const r = (reviewModel: string | null, lang: string | null) =>
  (estimateJobCostUsd as any)("claude-sonnet-5", null, null, false, false,
                              CHARS, reviewModel, lang, false, true).review;

OUT.none            = r(null, "Swedish");
OUT.haikuSwedish    = r("claude-haiku-4-5-20251001", "Swedish");
OUT.haikuBengali    = r("claude-haiku-4-5-20251001", "Bengali");
OUT.geminiSwedish   = r("gemini/gemini-3.8-flash", "Swedish");
OUT.geminiBengali   = r("gemini/gemini-3.8-flash", "Bengali");
OUT.haikuNoLang     = r("claude-haiku-4-5-20251001", null);

// the pieces the assertions rebuild the expected number from, read from the
// source rather than restated here — a restated constant would let a silent
// edit rebase the test instead of failing it
OUT.tokensPerChar   = TOKENS_PER_CHAR;
OUT.outputExpansion = OUTPUT_EXPANSION;
OUT.relBengaliAnth  = relativeOutputFactor("claude-haiku-4-5-20251001", "Bengali");
OUT.relBengaliGoog  = relativeOutputFactor("gemini/gemini-3.8-flash", "Bengali");
OUT.chapters        = Math.max(1, Math.round(CHARS / 22000));
OUT.rateHaiku       = RATES["claude-haiku-4-5-20251001"];

console.log(JSON.stringify(OUT));
`;
const out = ts.transpileModule(STUBS + src.slice(a, b) + HARNESS, {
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

CHARS = 500_000


@pytest.fixture(scope="module")
def est(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("revdrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def _expected(est: dict, factor: float) -> float:
    """The reviewer line, rebuilt from the constants the harness reported."""
    in_toks = CHARS * est["tokensPerChar"]
    read = in_toks * (1 + est["outputExpansion"] * factor)
    out = est["chapters"] * 300
    r = est["rateHaiku"]
    return (read * r["input"] + out * r["output"]) / 1_000_000


def test_no_reviewer_costs_nothing(est: dict) -> None:
    assert est["none"] == 0


def test_a_latin_target_reads_source_plus_the_expanded_translation(est: dict) -> None:
    """1 + 1.284, not 2. The 12 % the flat multiplier was missing."""
    assert est["haikuSwedish"] == pytest.approx(_expected(est, 1.0), rel=1e-9)


def test_a_dense_script_scales_by_the_reviewers_own_family(est: dict) -> None:
    """Bengali is 2.70x on Anthropic and 0.88x on Gemini. The reviewer is the
    model doing the reading, so its family picks the row — using the translate
    model's family here would be a different and wrong answer."""
    assert est["relBengaliAnth"] == pytest.approx(2.70)
    assert est["relBengaliGoog"] == pytest.approx(0.88)
    assert est["haikuBengali"] == pytest.approx(_expected(est, 2.70), rel=1e-9)
    # and the Gemini reviewer goes DOWN on the same book, which a flat
    # "dense script costs more" fudge would get backwards
    assert est["geminiBengali"] < est["geminiSwedish"]


@pytest.mark.parametrize("key,factor", [
    ("haikuSwedish", 1.0),
    ("haikuBengali", 2.70),
])
def test_the_old_flat_multiplier_is_gone(est: dict, key: str, factor: float) -> None:
    """The difference from the old `x 2` must be exactly the extra source-plus-
    translation tokens at the reviewer's input rate — not merely "bigger",
    which a fudge would also satisfy. The output term (a short verdict per
    chapter) is unchanged, which is why the totals move by less than the input
    terms do."""
    in_toks = CHARS * est["tokensPerChar"]
    extra = in_toks * ((1 + est["outputExpansion"] * factor) - 2.0)
    delta = extra * est["rateHaiku"]["input"] / 1_000_000
    flat = _expected(est, (2.0 - 1.0) / est["outputExpansion"])
    assert est[key] - flat == pytest.approx(delta, rel=1e-9)
    assert est[key] > flat, "the reviewer is still quoted at the flat 2x or less"


def test_a_missing_target_language_is_the_latin_baseline(est: dict) -> None:
    """Null is what every caller may pass before a language is chosen; it must
    not become the densest-row fallback, which is only for unknown FAMILIES."""
    assert est["haikuNoLang"] == pytest.approx(est["haikuSwedish"], rel=1e-9)
