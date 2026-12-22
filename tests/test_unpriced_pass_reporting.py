"""The estimate must not quote a total with a billed pass missing from it.

E1 from bug-hunt part 9 (`docs/FRONTEND_ESTIMATES_REVIEW_INVESTIGATION.md`).

`estimateUsd` returns 0 for a model with no `RATES` entry. That zero is
indistinguishable from "this option is off", and `estimateTotalUsd` /
`updatePolishEstimate` only null-checked the PRIMARY model — while four other
model selects (extraction, voice & style, reviewer, polish reviewer) each carry
an OpenRouter optgroup whose ids are unpriced by construction and whose contents
the user can extend. Picking one left the Start row printing a confident "This
run will cost about $X" with a whole billed pass silently zeroed, which is the
exact claim the code's own comment says the app cannot make.

The arithmetic half of this file is BEHAVIOURAL, not a string match: the pure
estimator block is sliced out of `src/main.ts`, transpiled with the repo's own
TypeScript and executed. Every assertion in it fails against the pre-fix source
(`unpriced` is simply absent), which a source-parsing test could only have
claimed.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX_HTML = (REPO / "index.html").read_text(encoding="utf-8")

# A priced model and an unpriced one, both real values of real <option>s.
PRICED = "claude-sonnet-5"
UNPRICED = "openrouter/deepseek/deepseek-v4-flash"

_DRIVER = r"""
const fs = require("fs");
const path = require("path");
const ts = require(path.join(process.argv[2], "node_modules", "typescript"));

const src = fs.readFileSync(path.join(process.argv[2], "src/main.ts"), "utf8")
  .split(String.fromCharCode(13)).join("");  // CRLF checkout on Windows
const START = "// ── Cost estimator ";
const END = "// ── Provider family → api_keys.json account mapping";
const a = src.indexOf(START), b = src.indexOf(END);
if (a < 0 || b < 0 || b <= a) {
  console.log(JSON.stringify({ error: `estimator markers not found (a=${a} b=${b})` }));
  process.exit(0);
}

// termPassSliceCount is inside the slice and reaches for two module-level
// things; nothing else in the block leaves it.
const STUBS = `
let lastAssessReport: any = null;
function estimateBookChars(): number { return 280_000; }
// The quote now asks whether DeepSeek reasoning is on (D-389), whether
// OpenAI's High is on (D-547) and whether Anthropic thinking is on; these
// cases are all about WHICH PASSES are priced, so all three are off — the
// defaults. A stub going missing shows up as a ReferenceError from the
// transpiled slice, not as a wrong number.
function deepseekThinkingOn(): boolean { return false; }
function openaiReasoningEffective(): string { return "low"; }
function anthropicThinkingOn(): boolean { return false; }
function geminiThinkingEffective(): string { return "low"; }
`;

const HARNESS = `
const OUT: any = {};
const P = "PRICED_ID";
const U = "UNPRICED_ID";
const CHARS = 500000;
const j = (...args: any[]) => (estimateJobCostUsd as any)(...args);

OUT.unpricedIsAbsentFromRates = RATES[U] == null;

// which pass is reported, one at a time
OUT.glossary  = j(P, U, null, false, false, CHARS, null, "Swedish", true, true).unpriced;
OUT.voice     = j(P, P, U, true, false, CHARS, null, "Swedish", true, true).unpriced;
OUT.review    = j(P, P, null, false, false, CHARS, U, "Swedish", false, true).unpriced;
OUT.translate = j(U, P, null, false, false, CHARS, null, "Swedish", false, true).unpriced;
OUT.allPriced = j(P, P, P, true, false, CHARS, P, "Swedish", true, true).unpriced;
// Pass 1a skipped AND term pass off: no call is made, so the 0 is the truth
OUT.noCallMade = j(P, U, null, false, false, CHARS, null, "Swedish", false, false).unpriced;

// the omission is real money, not a rounding artefact
OUT.glossaryZeroed = j(P, U, null, false, false, CHARS, null, "Swedish", true, true).glossary;
OUT.glossaryPriced = j(P, P, null, false, false, CHARS, null, "Swedish", true, true).glossary;

// polish
OUT.polishCritic   = estimatePolishCostUsd(P, U, false, CHARS, 20, false).unpriced;
OUT.polishModel    = estimatePolishCostUsd(U, P, false, CHARS, 20, false).unpriced;
OUT.polishAll      = estimatePolishCostUsd(P, P, false, CHARS, 20, false).unpriced;
OUT.polishDisabled = estimatePolishCostUsd(P, U, true, CHARS, 20, false).unpriced;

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
    """Run the real estimator and return its answers."""
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("estdrv") / "driver.cjs"
    driver.write_text(
        _DRIVER.replace("PRICED_ID", PRICED).replace("UNPRICED_ID", UNPRICED),
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


# ── the premise: every OpenRouter option is unpriced ────────────────────────

def _rates_ids() -> set[str]:
    block = re.search(r"const RATES:[^=]*=\s*\{(.*?)\n\};", MAIN_TS, re.S)
    assert block, "RATES literal not found"
    return set(re.findall(r'"([^"]+)"\s*:\s*\{', block.group(1)))


def test_every_openrouter_option_is_unpriced_by_construction() -> None:
    """The finding's premise, asserted rather than assumed.

    `RATES ⊆ MODELS` (test_rates_pricing_sync) and MODELS has no `openrouter/`
    ids, so this can only ever hold — which is exactly why the surfaces have to
    handle it rather than hope a rate turns up.
    """
    offered = set(re.findall(r'<option value="(openrouter/[^"]+)"', INDEX_HTML))
    assert offered, "no OpenRouter options in index.html — has the markup moved?"
    assert not (offered & _rates_ids()), "an OpenRouter id has a RATES entry"
    assert UNPRICED in offered, f"{UNPRICED} is no longer an offered option"


def test_the_four_optional_pass_selects_offer_openrouter() -> None:
    """Which selects make E1 reachable. If one loses its optgroup the finding
    narrows, and this test should be narrowed with it — not deleted."""
    for select_id in ("glossary-fast-model-select", "glossary-style-model-select",
                      "review-model-select", "critic-model-select"):
        i = INDEX_HTML.index(f'id="{select_id}"')
        body = INDEX_HTML[i:INDEX_HTML.index("</select>", i)]
        assert "openrouter/" in body, f"#{select_id} no longer offers OpenRouter"


# ── E1: the estimator reports which passes it cannot price ─────────────────

@pytest.mark.parametrize("key,expected", [
    ("glossary",  ["glossary"]),
    ("voice",     ["voice"]),
    ("review",    ["review"]),
    ("translate", ["translate"]),
])
def test_an_unpriced_pass_is_reported(est: dict, key: str, expected: list) -> None:
    assert est[key] == expected


def test_a_fully_priced_run_reports_nothing(est: dict) -> None:
    assert est["allPriced"] == []


def test_a_pass_that_makes_no_call_is_not_unpriced(est: dict) -> None:
    """With Pass 1a skipped and the term pass off, the glossary line's 0 is the
    truth. Flagging it would turn every terms-off run into "cost varies by
    model" and hide a figure the app genuinely has."""
    assert est["noCallMade"] == []


def test_the_zeroed_pass_is_real_money(est: dict) -> None:
    """Guards against a fix that reports `unpriced` while the amount was
    negligible anyway — the whole point is that a real charge vanishes."""
    assert est["glossaryZeroed"] == 0
    assert est["glossaryPriced"] > 0.4, est["glossaryPriced"]


@pytest.mark.parametrize("key,expected", [
    ("polishCritic",   ["critic"]),
    ("polishModel",    ["polish"]),
    ("polishAll",      []),
    ("polishDisabled", []),   # a disabled critic makes no call
])
def test_polish_reports_its_unpriced_passes(est: dict, key: str, expected: list) -> None:
    assert est[key] == expected


# ── wiring: the surfaces that write a figure ───────────────────────────────

def _fn_body(header: str) -> str:
    """Body of a `function name(` declaration, by brace matching. Same trick as
    test_cost_surfaces_stay_in_lockstep — the first brace that ENDS a line, so a
    wrapped return-type annotation isn't mistaken for the body."""
    start = MAIN_TS.index(header)
    i = re.search(r"\{[ \t]*\r?\n", MAIN_TS[start:]).start() + start
    depth, j = 0, i
    while j < len(MAIN_TS):
        if MAIN_TS[j] == "{":
            depth += 1
        elif MAIN_TS[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return MAIN_TS[i:j]


def test_start_hint_quotes_a_figure_only_when_every_pass_is_priced() -> None:
    body = _fn_body("function updateStartBtnState(")
    assert "est.unpriced.length === 0" in body, (
        "the Start-row cost figure is not gated on a fully priced estimate — "
        "it prints a total with a billed pass missing from it"
    )
    # …and the fall-through still says something rather than going quiet.
    # Written through renderStartHint, the single owner of that chip (it also
    # holds the "?" button, which a direct textContent write would delete).
    #
    # Matched without its closing paren: the branch now hands the writer the two
    # notes as well, and this assertion is about WHICH text reaches the chip,
    # not about how many arguments went with it.
    assert 'renderStartHint(t("estimate.costVariesByModel")' in body
    # The notes are the point of that branch existing at all: with no figure to
    # quote, how long the run takes and what a stop keeps are the only two
    # things the commit point can still tell the reader.
    tail = body[body.index('renderStartHint(t("estimate.costVariesByModel")'):]
    assert "commitForecastNote(" in tail and "commitSafetyNote(" in tail, (
        "the unpriced branch quotes no figure AND says nothing else"
    )


def test_polish_estimate_gates_on_the_passes_not_on_the_model_rate() -> None:
    body = _fn_body("function updatePolishEstimate(")
    assert "est.unpriced.length === 0" in body
    assert "RATES[model] != null" not in body, (
        "updatePolishEstimate still gates on the polish model's rate alone, so "
        "an unpriced reviewer quotes a total with the reviewer's share zeroed "
        "and its \"+ $Y review\" suffix silently dropped"
    )


def test_preview_badge_hides_when_a_pass_it_sums_is_unpriced() -> None:
    body = _fn_body("function renderPreviewCostBadge(")
    for pass_name in ("translate", "glossary", "voice"):
        assert f'est.unpriced.includes("{pass_name}")' in body, pass_name
    assert 'est.unpriced.includes("review")' not in body, (
        "the reviewer is not part of this badge's sum — hiding for it would "
        "withhold a figure the badge can state"
    )


def test_build_glossary_cost_hides_when_a_pass_it_sums_is_unpriced() -> None:
    body = _fn_body("function renderOptionCostBadges(")
    assert 'est.unpriced.includes("glossary")' in body
    assert 'est.unpriced.includes("voice")' in body


def test_chapter_modal_subtitle_says_it_cannot_price_the_run() -> None:
    body = _fn_body("function setChapterModalSubtitle(")
    assert "est.unpriced.length" in body
    assert 'estimate.costVariesByModel' in body


def test_the_over_estimate_baselines_refuse_a_partial_total() -> None:
    """G4 compares live spend against the pre-run quote. A quote missing a pass
    is a guaranteed false alarm, so both baselines must go through a guard."""
    assert "runCostEstimateUsd = estimateTotalUsd()?.total" not in MAIN_TS, (
        "a translate baseline still takes the raw total"
    )
    assert MAIN_TS.count("runCostEstimateUsd = translateEstimateBaselineUsd()") == 2
    for header in ("function translateEstimateBaselineUsd(",
                   "function polishEstimateTotalUsd("):
        assert "unpriced.length" in _fn_body(header), header


def test_polish_model_cards_keep_the_tier_glyph_when_the_total_is_partial() -> None:
    """These badges are a TOTAL (polish + reviewer), unlike the translate cards
    which price the translate pass alone — so an unpriced reviewer would put a
    partial figure on every card at once."""
    body = _fn_body("function annotatePolishModelCards(")
    assert "polishEst.unpriced.length" in body
    # the truncation ⚠ is a separate fact and must survive the guard
    assert "riskyCount++" in body


