"""Gemini keeps its own temperature, defaulting to Google's 1.0 (D-685).

Google "strongly recommends" temperature 1.0 for every Gemini 3 model and
warns that lower values can loop or degrade output; Libyx's shared default is
0.3. The rule the maintainer asked for: a Gemini run uses 1.0 unless the user
moved the slider WHILE a Gemini model was selected, and a change made on any
other provider never reaches Gemini (nor the reverse).

Behavioural where it can be: the two storage blocks are sliced out of
`src/main.ts`, transpiled with the repo's own TypeScript and run against an
in-memory localStorage. Source assertions cover the call sites, which are too
entangled with the DOM to execute.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text("utf-8")

_DRIVER = r"""
const fs = require("fs");
const path = require("path");
const ts = require(path.join(process.argv[1], "node_modules", "typescript"));
const src = fs.readFileSync(path.join(process.argv[1], "src/main.ts"), "utf8")
  .split(String.fromCharCode(13)).join("");
const slice = (a, b) => {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  if (i < 0 || j < 0) throw new Error("marker not found: " + a);
  return src.slice(i, j);
};
const translate = slice("// Persistent settings — survive app restarts.",
                        "// ── end Gemini translate temperature ──");
const polish = slice("const LS_KEY_POLISH_TEMPERATURE =",
                     "// ── end Gemini polish temperature ──");
const STORAGE = `
const store: Record<string, string> = JSON.parse(process.argv[2]);
const localStorage = {
  getItem: (k: string) => (k in store ? store[k] : null),
  setItem: (k: string, v: string) => { store[k] = String(v); },
};
`;
const HARNESS = `
const OUT: any = {};
const G = "gemini/gemini-3.8-flash", C = "claude-sonnet-5";
OUT.fresh = { gemini: translateTemperatureFor(G), claude: translateTemperatureFor(C),
              polishGemini: polishTemperatureFor(G), polishClaude: polishTemperatureFor(C),
              resetGemini: defaultTranslateTemperatureFor(G), resetClaude: defaultTranslateTemperatureFor(C),
              openrouterGemini: translateTemperatureFor("openrouter/google/gemini-3.8-flash") };
commitTranslateTemperature(C, 0.7);
commitPolishTemperature(C, 0.6);
OUT.afterClaude = { gemini: translateTemperatureFor(G), claude: translateTemperatureFor(C),
                    polishGemini: polishTemperatureFor(G), polishClaude: polishTemperatureFor(C) };
commitTranslateTemperature(G, 0.5);
commitPolishTemperature(G, 1.2);
OUT.afterGemini = { gemini: translateTemperatureFor(G), claude: translateTemperatureFor(C),
                    polishGemini: polishTemperatureFor(G), polishClaude: polishTemperatureFor(C) };
OUT.store = store;
console.log(JSON.stringify(OUT));
`;
const js = ts.transpileModule(STORAGE + translate + polish + HARNESS,
  { compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS } }).outputText;
new Function("process", "require", js)(process, require);
"""


def _run(store: dict[str, str]) -> dict:
    if not shutil.which("node") or not (REPO / "node_modules/typescript").is_dir():
        pytest.skip("node + the repo's typescript are needed to execute the slice")
    proc = subprocess.run(["node", "-e", _DRIVER, str(REPO), json.dumps(store)],
                          capture_output=True, text=True, encoding="utf-8",
                          timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_a_fresh_install_runs_gemini_at_1_and_everyone_else_at_their_default():
    out = _run({})["fresh"]
    assert out["gemini"] == 1.0 and out["polishGemini"] == 1.0
    assert out["claude"] == 0.3 and out["polishClaude"] == 0.5
    assert out["resetGemini"] == 1.0 and out["resetClaude"] == 0.3
    # Same predicate as tempGuidance: an OpenRouter-hosted Gemini 3 is Gemini.
    assert out["openrouterGemini"] == 1.0


def test_a_change_on_another_provider_never_reaches_gemini():
    out = _run({})["afterClaude"]
    assert out["claude"] == 0.7 and out["polishClaude"] == 0.6
    assert out["gemini"] == 1.0 and out["polishGemini"] == 1.0


def test_a_change_on_gemini_stays_on_gemini_and_persists():
    res = _run({})
    out = res["afterGemini"]
    assert out["gemini"] == 0.5 and out["polishGemini"] == 1.2
    assert out["claude"] == 0.7 and out["polishClaude"] == 0.6
    store = res["store"]
    assert store["libyx.translateTemperature.gemini"] == "0.5"
    assert store["libyx.polishTemperature.gemini"] == "1.2"
    assert store["libyx.translateTemperature"] == "0.7"


def test_a_value_saved_before_d685_does_not_count_as_a_gemini_choice():
    """The shared key predates the split, so it was never a choice made on
    Gemini — and a relaunch reads Gemini's own key back."""
    out = _run({"libyx.translateTemperature": "0.2",
                "libyx.translateTemperature.gemini": "0.9"})["fresh"]
    assert out["claude"] == 0.2
    assert out["gemini"] == 0.9
    assert _run({"libyx.translateTemperature": "0.2"})["fresh"]["gemini"] == 1.0


@pytest.mark.parametrize("bad", ["abc", "-1", "9"])
def test_a_corrupt_gemini_value_falls_back_to_1(bad: str):
    assert _run({"libyx.translateTemperature.gemini": bad})["fresh"]["gemini"] == 1.0


# ── the call sites ──────────────────────────────────────────────────────────
def test_every_run_payload_asks_for_the_models_own_bucket():
    assert "effectiveTemperature(translateTemperature," not in MAIN_TS
    assert "effectiveTemperature(polishTemperature," not in MAIN_TS
    assert MAIN_TS.count("effectiveTemperature(translateTemperatureFor(model), model)") >= 2
    assert "effectiveTemperature(translateTemperatureFor(previewModel), previewModel)" in MAIN_TS
    assert MAIN_TS.count("effectiveTemperature(polishTemperatureFor(model), model)") >= 3
    assert "temperatureSummaryValue(translateTemperatureFor(model), model)" in MAIN_TS
    assert "temperatureSummaryValue(polishTemperatureFor(model), model)" in MAIN_TS


def test_the_sliders_commit_into_the_bucket_of_the_selected_model():
    assert "commitTranslateTemperature(saveModel, effectiveTemperature(v, saveModel))" in MAIN_TS
    assert "commitPolishTemperature(getEffectivePolishModel(), v)" in MAIN_TS
    sync = MAIN_TS[MAIN_TS.index("function syncPolishTemperatureAvailability"):]
    sync = sync[: sync.index("\n}\n")]
    assert "polishTemperatureFor(model)" in sync, "the polish slider must show the model's bucket"
    assert "savePolishTemperature(" not in sync
    # The Translate slider left the Advanced modal (D-687): the section's sync
    # shows the model's bucket, and its own reset button restores that bucket's
    # default.
    tsync = MAIN_TS[MAIN_TS.index("function syncTranslateTemperatureControl"):]
    tsync = tsync[: tsync.index("\n}\n")]
    assert "translateTemperatureFor(model)" in tsync, "the translate slider must show the model's bucket"
    reset = MAIN_TS[MAIN_TS.index("translateTemperatureResetBtn.addEventListener"):]
    assert "defaultTranslateTemperatureFor(resetModel)" in reset[:800]


def test_the_recommended_band_matches_the_default_on_both_passes():
    m = re.search(r"if \(/gemini-3/\.test\(id\)\) return \{([^}]*)\}", MAIN_TS)
    assert m, "tempGuidance's Gemini branch moved"
    assert "translateRec: [0.8, 1.0]" in m.group(1)
    assert "polishRec: [0.8, 1.0]" in m.group(1)
    assert "const DEFAULT_GEMINI_TEMPERATURE = 1.0;" in MAIN_TS
