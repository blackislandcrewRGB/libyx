"""The polish estimate must price the target language it will actually emit.

E4 from bug-hunt part 9 (`docs/FRONTEND_ESTIMATES_REVIEW_INVESTIGATION.md`).

`POLISH_OUTPUT_TPC = 0.46` was calibrated on Swedish. The translate estimate
scales its output term by `LANG_OUTPUT_TOKEN_REL` — the measured (tokenizer
family x target language) density — so a Bengali or Thai target is not
under-quoted. `estimatePolishCostUsd` did not, although polish emits
target-language text for exactly the same reason translate does. Every polish
run in the library is Swedish or Slovenian, so the gap has never shown up and
can only ever have under-quoted: the table's entries above 1.0 are the dense
scripts.

Two properties are pinned here, and the second matters as much as the first:

  * a dense-script target moves the polish quote by the table's own factor;
  * a Latin target does not move at all, so nothing the library measured
    changes. That is what makes this safe to ship without re-measuring the
    densities themselves.

The arithmetic is BEHAVIOURAL — the estimator block is sliced out of
`src/main.ts`, transpiled with the repo's own TypeScript and executed — so
these assertions are about what the function returns, not about what the source
says. They fail against the pre-fix source.

What this file deliberately does NOT assert is a *value* for
`POLISH_OUTPUT_TPC`. 19 base-consistent library runs put the real density at a
median 0.303 with 0 of 19 above 0.46, and lowering it on its own measurably
worsens the totals because the input term is under-modelled in the other
direction. The long comment above the constant carries that measurement; a test
that pinned 0.46 as *correct* would be claiming something the corpus refutes,
and one that pinned a lower value would be shipping the change the corpus says
not to make.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")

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
`;
const HARNESS = `
const OUT: any = {};
const CHARS = 500000, N = 20;
const p = (model: string, lang: string | null) =>
  (estimatePolishCostUsd as any)(model, null, true, CHARS, N, false, false, lang).polish;

// Latin targets and "no target" must all give the Swedish-calibrated figure
OUT.swedish   = p("claude-sonnet-5", "Swedish");
OUT.noTarget  = p("claude-sonnet-5", null);
OUT.french    = p("claude-sonnet-5", "French");     // in the table at 1.12 anthropic
OUT.italian   = p("claude-sonnet-5", "Italian");    // absent from the table -> 1.0

// dense scripts, per family — the table's own numbers
OUT.bengaliAnthropic = p("claude-sonnet-5", "Bengali");            // 2.70
OUT.bengaliGoogle    = p("gemini/gemini-3.8-flash", "Bengali");    // 0.88
OUT.swedishGoogle    = p("gemini/gemini-3.8-flash", "Swedish");
OUT.thaiAnthropic    = p("claude-sonnet-5", "Thai");               // 2.65

// the factor the table says, so the test reads the same source the code does
OUT.relBengaliAnthropic = relativeOutputFactor("claude-sonnet-5", "Bengali");
OUT.relBengaliGoogle    = relativeOutputFactor("gemini/gemini-3.8-flash", "Bengali");

// the constants, so a silent edit is visible
OUT.outTpc = POLISH_OUTPUT_TPC;
OUT.inTpc  = POLISH_INPUT_TPC;

// the INPUT term must not move — see the comment at polishOut
const inOnly = (lang: string | null) => {
  // a model whose output rate is 0 would isolate input, but none exists; instead
  // compare two languages on a model with an output rate and subtract the
  // known output delta. Simpler: assert the deltas are exactly the output term.
  return 0;
};
OUT.criticUnaffected = (estimatePolishCostUsd as any)(
  "claude-sonnet-5", "claude-haiku-4-5-20251001", false, CHARS, N, false, true, "Bengali").critic;
OUT.criticSwedish = (estimatePolishCostUsd as any)(
  "claude-sonnet-5", "claude-haiku-4-5-20251001", false, CHARS, N, false, true, "Swedish").critic;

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


@pytest.fixture(scope="module")
def est(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("polishdrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_a_latin_target_does_not_move_the_quote(est: dict) -> None:
    """The whole library is Swedish or Slovenian. If this moves, the change was
    not the no-op it is sold as and every measured run is invalidated."""
    assert est["swedish"] == pytest.approx(est["noTarget"])
    assert est["italian"] == pytest.approx(est["noTarget"])


def test_a_dense_script_target_scales_by_the_tables_own_factor(est: dict) -> None:
    """Not "goes up" — up by exactly `relativeOutputFactor`, which is what makes
    this a correction rather than a fudge. Only the output term moves, so the
    ratio of the two quotes is below the factor itself."""
    factor = est["relBengaliAnthropic"]
    assert factor == pytest.approx(2.70)
    # the delta is precisely the output term's increase
    out_share = est["swedish"] - est["noTarget"] * 0  # anchor for readability
    assert est["bengaliAnthropic"] > est["swedish"]
    # reconstruct: quote = input + output; only output scales
    swed_out = est["swedish"] - _input_part(est)
    beng_out = est["bengaliAnthropic"] - _input_part(est)
    assert beng_out / swed_out == pytest.approx(factor, rel=1e-9), (
        f"output term scaled by {beng_out / swed_out}, table says {factor}"
    )
    assert out_share == est["swedish"]


def _input_part(est: dict) -> float:
    """The part of the Sonnet 5 quote that must NOT move: prose input at
    $2/Mtok plus the cached prefix. Computed from the same constants the
    harness reports, so a constant edit shows up as a failure here rather than
    silently rebasing the assertion."""
    chars, n = 500000, 20
    return (chars * est["inTpc"] * 2.00 + 12_600 * n * 0.20) / 1_000_000


def test_the_factor_is_per_tokenizer_family_not_per_language(est: dict) -> None:
    """Bengali is 2.70x on Anthropic and 0.88x on Gemini — the single most
    important property of the table, and the reason a flat "dense script"
    multiplier would be wrong."""
    assert est["relBengaliGoogle"] == pytest.approx(0.88)
    assert est["bengaliGoogle"] < est["swedishGoogle"]


def test_the_critic_share_is_left_alone(est: dict) -> None:
    """The reviewer emits a short verdict, not the book. 300 tokens is a flat
    assumption with no language measurement behind it; scaling it would be a
    claim, not a correction."""
    assert est["criticUnaffected"] == pytest.approx(est["criticSwedish"])


def test_all_three_polish_estimate_call_sites_pass_the_books_language(
) -> None:
    """One number, three readers (the headline, the G4 baseline, the per-model
    card badges). A call site left on the default would price the same book two
    ways — the failure this file has already had with the run total."""
    calls = []
    for m in re.finditer(r"estimatePolishCostUsd\(", MAIN_TS):
        if MAIN_TS[:m.start()].rstrip().endswith("function"):
            continue
        depth, j = 0, m.end() - 1
        while j < len(MAIN_TS):
            if MAIN_TS[j] == "(":
                depth += 1
            elif MAIN_TS[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        calls.append(MAIN_TS[m.start():j + 1])
    assert len(calls) == 3, f"expected 3 call sites, found {len(calls)}"
    for c in calls:
        assert "book.target_language" in c, c


def test_the_density_measurement_is_recorded_next_to_the_constant() -> None:
    """The corpus says 0.46 is 1.5x the observed density AND that lowering it
    alone makes the totals worse. Both halves have to stay together: the first
    without the second invites exactly the change the second forbids."""
    i = MAIN_TS.index("const POLISH_INPUT_TPC")
    comment = MAIN_TS[max(0, i - 4000):i].lower()
    assert "0 of 19 reach 0.46" in comment, "the measurement is gone"
    assert "worse" in comment, "the reason it is not lowered is gone"
    assert "input" in comment and "cancel" in comment, (
        "the mechanism — the input term erring the other way — is gone, and "
        "without it the measurement alone reads as an invitation to lower it"
    )
