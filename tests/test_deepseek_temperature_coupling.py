"""Turning DeepSeek's reasoning on must make the temperature slider inert.

THE DEFECT THIS PREVENTS. DeepSeek ignores `temperature` and `top_p` whenever
thinking is on — and does NOT error, by documented design ("setting these
parameters will not trigger an error but will also have no effect"). Measured
2026-08-11 at temperature 0.0: thinking off gives 1/3 distinct completions,
thinking on gives 3/3. So nothing in the pipeline can detect the mismatch. If
the slider stays live while reasoning is on, it promises a knob that does
nothing, forever, silently — the exact class D-179 and
`_normalize_openai_reasoning_kwargs` exist to close.

`temperatureInert` was a pure function of the model id, which is true of the
other two cases it covers (o3 never accepts a temperature). DeepSeek is the
first DYNAMIC one: same model, same request, decided by a control elsewhere in
Advanced. This is the test that keeps the two coupled.

Behavioural, not a string match: the real function is sliced out of
`src/main.ts`, transpiled with the repo's own TypeScript and executed — the same
pattern as tests/test_realtime_eta_resume.py. A grep for "deepseek" would pass
on a version where the branch exists but sits below the `isReasoningModel`
return, or reads a stale variable.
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

function slice(a, b) {
  const i = src.indexOf(a);
  if (i < 0) return null;
  const j = src.indexOf(b, i);
  return j < 0 ? null : src.slice(i, j);
}

// Prefixed names: these hold SOURCE TEXT that declares the same identifiers.
const srcIsReasoning = slice("function isReasoningModel(", "\nfunction temperatureInert");
const srcInert       = slice("function temperatureInert(", "\nfunction thinkingBadgeLevel");
if (!srcIsReasoning || !srcInert) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

// The module state the sliced code reads. `deepseekThinkingOn` is the real
// coupling point; declaring it here rather than slicing it keeps the test about
// temperatureInert's BRANCHING, with the level fed in directly.
const PRELUDE = `
let __level: string = "off";
function deepseekThinkingOn(): boolean { return __level !== "off"; }
`;

const HARNESS = `
const OUT: any = {};
const inert = (id: string, level: string) => { __level = level; return temperatureInert(id); };

for (const lvl of ["off", "low", "high", "max"]) {
  OUT["flash_" + lvl] = inert("deepseek/deepseek-v4-flash", lvl);
  OUT["pro_" + lvl]   = inert("deepseek/deepseek-v4-pro", lvl);
  // Every other provider must be unaffected by the level.
  OUT["sonnet_" + lvl]  = inert("claude-sonnet-4-6", lvl);
  OUT["opus_" + lvl]    = inert("claude-opus-4-8", lvl);
  OUT["o3_" + lvl]      = inert("o3", lvl);
  OUT["gpt41_" + lvl]   = inert("gpt-4.1", lvl);
  OUT["mistral_" + lvl] = inert("mistral/mistral-large-latest", lvl);
}
// Routed ids (D-687): the section is hidden on these, so they must classify
// like the model they reach.
__level = "off";
OUT.routed = {
  orGpt56:   temperatureInert("openrouter/openai/gpt-5.6-sol"),
  openaiGpt: temperatureInert("openai/gpt-5.4"),
  orSonnet5: temperatureInert("openrouter/anthropic/claude-sonnet-5"),
  orHaiku:   temperatureInert("openrouter/anthropic/claude-haiku-4-5-20251001"),
  orGemini:  temperatureInert("openrouter/google/gemini-3.8-flash"),
  orGpt41:   temperatureInert("openrouter/openai/gpt-4.1"),
  customGpt: temperatureInert("custom/gpt-5.6-sol"),
};
console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule([PRELUDE, srcIsReasoning, srcInert, HARNESS].join("\n"), {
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
def inert(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("tempdrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


@pytest.mark.parametrize("model", ["flash", "pro"])
def test_temperature_is_live_while_reasoning_is_off(inert, model: str) -> None:
    """Off is the default, and there the slider is a real control — DeepSeek
    honours temperature in non-thinking mode (measured: deterministic at 0.0)."""
    assert inert[f"{model}_off"] is False


@pytest.mark.parametrize("model", ["flash", "pro"])
@pytest.mark.parametrize("level", ["low", "high", "max"])
def test_temperature_goes_inert_at_every_reasoning_level(
    inert, model: str, level: str,
) -> None:
    """Any level above off makes the parameter a no-op at the provider, so the
    slider must say so. This is the assertion that fails if the DeepSeek branch
    is dropped from temperatureInert."""
    assert inert[f"{model}_{level}"] is True, (
        f"{model} at reasoning={level}: the temperature slider would stay live "
        f"while DeepSeek ignores it — a knob that promises what it cannot do"
    )


@pytest.mark.parametrize("level", ["off", "low", "high", "max"])
def test_the_reasoning_level_does_not_leak_into_other_providers(
    inert, level: str,
) -> None:
    """The level is DeepSeek's alone. Every other model keeps the inertness its
    own API dictates, at every level of a setting that has nothing to do with
    it — o3 and Opus 4.8 always inert, GPT-4.1 / Sonnet / Mistral never."""
    assert inert[f"o3_{level}"] is True
    assert inert[f"opus_{level}"] is True
    assert inert[f"sonnet_{level}"] is False
    assert inert[f"gpt41_{level}"] is False
    assert inert[f"mistral_{level}"] is False


def test_a_routed_id_classifies_like_the_model_it_reaches(inert) -> None:
    """Since D-687 inertness HIDES the section, so a routed GPT-5.x or Sonnet 5
    left classified as live would show a slider the provider refuses. The
    backend strips `openrouter/openai/` for exactly this reason. A `custom/` id
    stays live: a user's own server may accept the value."""
    r = inert["routed"]
    assert r["orGpt56"] is True and r["openaiGpt"] is True
    assert r["orSonnet5"] is True
    assert r["orHaiku"] is False and r["orGemini"] is False and r["orGpt41"] is False
    assert r["customGpt"] is False


def test_the_ui_explains_why_the_slider_died(inert) -> None:
    """A temperature section that vanishes the moment reasoning is picked reads
    as a bug without a sentence saying why (D-687 hides it rather than greying
    it). The note is hidden/shown by the same value that drives the inertness,
    in both places the level can be set."""
    html = (REPO / "index.html").read_text(encoding="utf-8")
    assert 'id="deepseek-thinking-temp-note"' in html
    assert 'id="deepseek-thinking-inline-temp-note"' in html
    assert html.count('data-i18n="adv.deepseekThinking.tempHiddenNote"') == 2
    en = json.loads(
        (REPO / "src" / "i18n" / "locales" / "en.json").read_text("utf-8"))
    note = en["adv.deepseekThinking.tempHiddenNote"].lower()
    assert "temperature" in note and "ignore" in note and "hidden" in note

    ts = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
    # The note's visibility must be derived, not set once at open.
    assert ts.count("deepseekThinkingTempNote.hidden = !deepseekThinkingOn()") >= 2
