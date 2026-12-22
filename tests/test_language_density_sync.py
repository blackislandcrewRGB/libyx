"""Drift-guard: the frontend's language-density table must match the Python one.

E5 from bug-hunt part 9 (`docs/FRONTEND_ESTIMATES_REVIEW_INVESTIGATION.md`).

`src/main.ts::LANG_OUTPUT_TOKEN_REL` is a hand-copied mirror of
`app/language_density.py::_REL` — 34 languages x 4 tokenizer families, **136
numbers**, and it scales the output-token term of every cost estimate the app
shows. It carried "Keep in sync with the Python table" and no test.
`tests/test_language_density.py` names `main.ts` in its docstring but never
opens the file.

It is the one mirror where a single mistyped digit is invisible to review, and
the way it is produced invites exactly that: `scripts/calibrate_output_expansion.py
calibrate --exact` *prints* the table and an operator hand-copies it into both
files. `RATES` drifted once and got `test_rates_pricing_sync.py`;
`BATCH_MAX_TOKENS` is guarded in `test_model_registry_completeness.py`;
`TERM_PASS_*` in `test_deep_terms_wiring.py`; `PREVIEW_WORD_THRESHOLD` in
`test_start_row_receipt.py`. This closes the last one.

Two layers, because a matching table with a diverging *resolver* is still a
silent wrong answer:

  1. the literals, compared key by key and value by value;
  2. the two implementations' ANSWERS, over every language in the table crossed
     with every provider family plus the edge cases — run by executing the real
     TypeScript, not by reading it.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app.language_density import _REL as PY_REL, relative_output_factor

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")

# One id per family, plus the two that must fall through to "other".
PROBE_MODELS = [
    "claude-sonnet-5",
    "claude-haiku-4-5-20251001",
    "gpt-5.6-sol",
    "o3",
    "gemini/gemini-3.6-flash",
    "mistral/mistral-large-latest",
    "openrouter/deepseek/deepseek-v4-flash",
    "custom/my-local-model",
]
# Languages the picker offers that are deliberately ABSENT from the table
# (Latin, factor 1.0), plus the null case every caller can pass.
ABSENT_LANGUAGES = ["Swedish", "English", "Spanish", "Italian", "Danish",
                    "Dutch", "Norwegian", "Galician", "Portuguese (Brazil)"]


def _ts_table() -> dict[str, dict[str, float]]:
    block = re.search(
        r"const LANG_OUTPUT_TOKEN_REL: Record<string, Record<string, number>> = \{(.*?)\n\};",
        MAIN_TS, re.S)
    assert block, "LANG_OUTPUT_TOKEN_REL object literal not found in src/main.ts"
    out: dict[str, dict[str, float]] = {}
    for m in re.finditer(r'"([^"]+)":\s*\{([^}]*)\}', block.group(1)):
        out[m.group(1)] = {k: float(v) for k, v in
                           re.findall(r"(\w+):\s*([0-9.]+)", m.group(2))}
    return out


TS_REL = _ts_table()


# ── layer 1: the literals ──────────────────────────────────────────────────

def test_the_same_languages_are_listed() -> None:
    assert set(TS_REL) == set(PY_REL), (
        f"only in main.ts: {sorted(set(TS_REL) - set(PY_REL))}; "
        f"only in app/language_density.py: {sorted(set(PY_REL) - set(TS_REL))}"
    )


@pytest.mark.parametrize("language", sorted(PY_REL))
def test_every_row_matches(language: str) -> None:
    assert language in TS_REL, f"{language} is missing from the frontend table"
    assert TS_REL[language] == dict(PY_REL[language]), (
        f"{language} drift: main.ts has {TS_REL[language]}, "
        f"app/language_density.py has {dict(PY_REL[language])}"
    )


def test_the_table_is_not_silently_empty() -> None:
    """A regex that stops matching returns {} and every other assertion here
    passes vacuously — the failure mode that made a mutation sweep report a
    clean 37/37 in D-337."""
    assert len(TS_REL) >= 30, f"parsed only {len(TS_REL)} rows — has the literal moved?"
    assert sum(len(v) for v in TS_REL.values()) >= 120


# ── layer 2: the answers ───────────────────────────────────────────────────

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
const CASES = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const HARNESS = `
const CASES: any[] = ` + JSON.stringify(CASES) + `;
const OUT = CASES.map(([m, lang]: any) => relativeOutputFactor(m, lang));
console.log(JSON.stringify({ factors: OUT }));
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


def _cases() -> list[tuple[str, str | None]]:
    langs = sorted(PY_REL) + ABSENT_LANGUAGES + ["Klingon"]
    out: list[tuple[str, str | None]] = [(m, l) for m in PROBE_MODELS for l in langs]
    out += [(m, None) for m in PROBE_MODELS]
    return out


@pytest.fixture(scope="module")
def ts_factors(tmp_path_factory) -> list[float]:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    d = tmp_path_factory.mktemp("langdrv")
    cases = d / "cases.json"
    cases.write_text(json.dumps(_cases()), encoding="utf-8")
    driver = d / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO), str(cases)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data["factors"]


def test_both_implementations_answer_identically(ts_factors: list[float]) -> None:
    """The table and the family resolver, checked as one thing — because that
    is how a caller experiences them. Every language in the table crossed with
    every provider family, plus the Latin languages the table deliberately
    omits, an unknown language, and the null every caller may pass."""
    cases = _cases()
    assert len(ts_factors) == len(cases)
    bad = [(m, l, py, t) for (m, l), t in zip(cases, ts_factors)
           if (py := relative_output_factor(m, l)) != pytest.approx(t)]
    assert not bad, (
        f"{len(bad)} of {len(cases)} (model, language) pairs disagree; first few: "
        + "; ".join(f"{m} + {l}: python {py} vs main.ts {t}" for m, l, py, t in bad[:5])
    )


def test_an_unknown_family_takes_the_densest_row(ts_factors: list[float]) -> None:
    """OpenRouter and custom endpoints have no tokenizer family. Both sides fall
    back to the row's MAXIMUM — the conservative choice — and if one of them
    ever stops, this catches it even though the tables still match."""
    cases = _cases()
    got = dict(zip([(m, l) for m, l in cases], ts_factors))
    for model in ("openrouter/deepseek/deepseek-v4-flash", "custom/my-local-model"):
        assert got[(model, "Bengali")] == pytest.approx(max(PY_REL["Bengali"].values()))
        assert got[(model, "Thai")] == pytest.approx(max(PY_REL["Thai"].values()))


def test_a_latin_target_is_exactly_one(ts_factors: list[float]) -> None:
    """The anchor the densities are calibrated on. If this stops being 1.0 every
    estimate in the app moves, including the ones the library measured."""
    cases = _cases()
    got = dict(zip([(m, l) for m, l in cases], ts_factors))
    for model in PROBE_MODELS:
        for lang in ABSENT_LANGUAGES + ["Klingon"]:
            assert got[(model, lang)] == 1.0, f"{model} + {lang}"
