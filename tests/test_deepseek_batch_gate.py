"""The Batch radio must be greyed out for DeepSeek — BEHAVIOURALLY, not by
grepping the source.

DeepSeek's first-party API has no batch endpoint. `batch_providers.supports_batch`
is the authoritative refusal, but it fires inside the job, after the user has
pressed Start; `batchBlockReasonFor` is what turns that into a disabled radio
beforehand.

WHY THIS FILE EXISTS RATHER THAN A STRING ASSERTION. Two functions have to agree
and neither one alone is enough:

  * `providerOfModel` maps a model id to a family, and its fallback is
    `return "openai"`. A DeepSeek id with no branch there answers "openai" — a
    provider that CAN batch — so `batchBlockReasonFor` is asked the wrong
    question and answers null. The radio stays enabled and the user gets a
    failed job instead of a grey button.
  * `batchBlockReasonFor` is the single source of truth for three call sites
    that had already drifted once (see its comment in src/main.ts).

A test that greps for `"deepseek"` in the file passes on a version where the
branch exists but sits below the fallback, or where the two functions disagree.
So both are sliced out of `src/main.ts`, transpiled with the repo's own
TypeScript and executed together — the same pattern as
tests/test_realtime_eta_resume.py.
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

function slice(startMarker, endMarker) {
  const a = src.indexOf(startMarker);
  if (a < 0) return null;
  const b = src.indexOf(endMarker, a);
  if (b < 0) return null;
  return src.slice(a, b);
}

// Prefixed names: these hold SOURCE TEXT, and the text they hold declares
// `providerOfModel`. Same identifier in the same eval scope = SyntaxError.
const srcProviderOfModel = slice("function providerOfModel(", "\nfunction applyModelGrouping");
const srcBlockReason = slice("function batchBlockReasonFor(", "\nfunction applyTranslateBatchAvailability");
if (!srcProviderOfModel || !srcBlockReason) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

// geminiTier is module state batchBlockReasonFor reads; declare it so the slice
// compiles standalone. Each case sets it explicitly.
const PRELUDE = "let geminiTier: string | null = null;\n";

const HARNESS = `
const OUT: any = {};
const ask = (id: string, tier: string | null) => {
  geminiTier = tier;
  return batchBlockReasonFor(providerOfModel(id), "batch.notSupportedOpenRouterSwitch");
};

OUT.deepseekFlash = ask("deepseek/deepseek-v4-flash", null);
OUT.deepseekPro   = ask("deepseek/deepseek-v4-pro", null);
OUT.familyOfFlash = providerOfModel("deepseek/deepseek-v4-flash");
OUT.familyOfPro   = providerOfModel("deepseek/deepseek-v4-pro");

// The providers that CAN batch must be untouched by this change.
OUT.sonnet  = ask("claude-sonnet-4-6", null);
OUT.gpt     = ask("gpt-5.4", null);
OUT.mistral = ask("mistral/mistral-large-latest", null);
OUT.geminiPaid = ask("gemini/gemini-3.6-flash", "paid");
// ...and the ones that cannot, still cannot.
OUT.geminiFree = ask("gemini/gemini-3.6-flash", "free");
OUT.openrouter = ask("openrouter/deepseek/deepseek-v4-flash", null);

console.log(JSON.stringify(OUT));
`;

// Joined with newlines, not concatenated: each slice ends on the line BEFORE
// the next declaration, and that line is usually a `//` comment — glued
// directly to the next slice it swallows the function that follows it.
const SOURCE = [PRELUDE, srcProviderOfModel, srcBlockReason, HARNESS].join("\n");

const out = ts.transpileModule(SOURCE, {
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
def gate(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("gatedrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_a_deepseek_model_resolves_to_the_deepseek_family(gate):
    """The half that the "openai" fallback silently breaks."""
    assert gate["familyOfFlash"] == "deepseek"
    assert gate["familyOfPro"] == "deepseek"


def test_batch_is_blocked_for_both_deepseek_models(gate):
    """A reason string, not null — null is what leaves the radio enabled."""
    assert gate["deepseekFlash"] == "batch.notSupportedDeepSeek"
    assert gate["deepseekPro"] == "batch.notSupportedDeepSeek"


def test_the_reason_string_exists_in_en_json(gate):
    """A key with no string renders the key itself into the tooltip."""
    en = json.loads(
        (REPO / "src" / "i18n" / "locales" / "en.json").read_text("utf-8"))
    assert gate["deepseekFlash"] in en


def test_the_batch_capable_providers_are_unaffected(gate):
    """This change must not grey out Batch for anyone who can still use it."""
    assert gate["sonnet"] is None
    assert gate["gpt"] is None
    assert gate["mistral"] is None
    assert gate["geminiPaid"] is None


def test_the_other_blocked_cases_still_block(gate):
    """Free-tier Google and OpenRouter kept their reasons."""
    assert gate["geminiFree"] == "batch.notSupportedGoogleFreeTier"
    assert gate["openrouter"] == "batch.notSupportedOpenRouterSwitch"


def test_the_frontend_gate_agrees_with_the_backend(gate):
    """The cosmetic gate and the authoritative one must not disagree: a model
    the UI offers Batch for and the job then refuses is a wasted Start."""
    from app.batch_providers import supports_batch
    from app.models import MODELS, _provider_of_model

    for m in MODELS:
        family = _provider_of_model(m.id)
        # The two vocabularies differ for Google only (google vs gemini); the
        # frontend function is keyed on the family names the tabs use, which is
        # what _provider_of_model returns.
        blocked_by_ui = family == "deepseek"
        if blocked_by_ui:
            assert not supports_batch(family), (
                f"{m.id}: the UI greys out Batch but the backend would accept it"
            )
        else:
            assert supports_batch(family), (
                f"{m.id}: the backend refuses Batch for {family!r} but the UI "
                f"does not grey it out — the user would get a failed job"
            )
