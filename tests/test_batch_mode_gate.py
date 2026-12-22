"""A batch-blocked provider must not end up in batch mode, whoever asks.

THE DEFECT THIS PREVENTS. `applyTranslateBatchAvailability` disables the Batch
card for every family with no batch endpoint (DeepSeek, OpenRouter, a custom
endpoint, free-tier Google) and switches `mode` to realtime. Init then called
`applyMode("batch")` unconditionally, AFTER that gate had already settled — and
applyMode never touched the radios. The result was three answers to one
question: the radio said Realtime, the button said "Submit batch", and `mode`
said batch. `startTranslation` dispatches on `mode`, so the run was submitted as
a batch the provider cannot take and died in `batch_providers.supports_batch`.

Observed on a real build (session 258): a returning DeepSeek user paid $0.0996
for the glossary, then the translate job failed at once with "Batch mode
unsupported for provider 'deepseek'". Nothing could be clicked to fix it — the
Batch card was disabled, and re-clicking the already-checked Realtime radio
fires no `change` event.

Behavioural, not a string match: the real functions are sliced out of
`src/main.ts`, transpiled with the repo's own TypeScript and executed — the same
pattern as tests/test_deepseek_temperature_coupling.py. A grep for the guard
would pass on a version where it sits below the assignment to `mode`.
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
const srcApplyMode   = slice("function applyMode(", "\nfunction updateModelKnownIssues");
const srcApplyPolish = slice("function applyPolishMode(", "\n// ── Actions");
if (!srcApplyMode || !srcApplyPolish) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

// The module state and DOM the sliced code reads. Stubbed rather than sliced so
// the test stays about the MODE DECISION — the radios and the button label are
// the two surfaces that disagreed in the field, so both are recorded.
const PRELUDE = `
let mode: "realtime" | "batch" = "batch";
let polishMode: "realtime" | "batch" = "batch";
const modeRealtime = { checked: false, disabled: false };
const modeBatch    = { checked: false, disabled: false };
const polishModeRealtime = { checked: false, disabled: false };
const polishModeBatch    = { checked: false, disabled: false };
const polishSection  = { style: { display: "" } };
const startBtn       = { textContent: "" };
const polishStartBtn = { textContent: "" };
const glossaryToggle = { checked: false };
const document = { querySelectorAll(_sel: string): any[] { return []; } };
function t(k: string): string { return k; }
function setPolishControlsEnabled(_on: boolean): void {}
function updateTimeEstimate(): void {}
// applyMode repaints the inline provider-options box, because chapters-at-once
// is realtime-only and has to disappear when the mode changes and not merely
// when the model does. Stubbed like the rest: this test is about the MODE
// DECISION, and the box has its own tests.
function applyInlineProviderOptions(): void {}
function syncReviewerControls(): void {}
function updatePolishEstimate(): void {}
`;

const HARNESS = `
const OUT: any = {};

const snap = () => ({
  mode, label: startBtn.textContent,
  realtimeChecked: modeRealtime.checked, batchChecked: modeBatch.checked,
});

// 1. A provider that CAN batch keeps the batch default untouched.
modeBatch.disabled = false;
applyMode("batch");
OUT.capable_batch = snap();
applyMode("realtime");
OUT.capable_realtime = snap();

// 2. A provider that cannot batch is coerced, however loudly it is asked.
modeBatch.disabled = true;
applyMode("batch");
OUT.blocked_batch = snap();

// 3. THE FIELD SEQUENCE. The gate settles on realtime for the restored
//    DeepSeek model, then init's unconditional applyMode("batch") runs last.
mode = "batch";                 // the module's initial value at boot
modeBatch.disabled = false;     // before any family is known
applyMode("batch");             // HTML default
modeBatch.disabled = true;      // applyTranslateBatchAvailability("deepseek")
modeRealtime.checked = true;
applyMode("realtime");          // …the gate's own correction
applyMode("batch");             // init line, unconditional — must NOT stick
OUT.init_sequence = snap();

// 4. Polish carries the same guard.
polishModeBatch.disabled = false;
applyPolishMode("batch");
OUT.polish_capable = { mode: polishMode, label: polishStartBtn.textContent,
                       batchChecked: polishModeBatch.checked };
polishModeBatch.disabled = true;
applyPolishMode("batch");
OUT.polish_blocked = { mode: polishMode, label: polishStartBtn.textContent,
                       batchChecked: polishModeBatch.checked };

console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule([PRELUDE, srcApplyMode, srcApplyPolish, HARNESS].join("\n"), {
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
def modes(tmp_path_factory) -> dict:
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


def test_batch_still_works_where_the_provider_supports_it(modes) -> None:
    """The coercion must not cost the batch discount its default. This is the
    assertion that fails if the guard is widened into "never batch"."""
    assert modes["capable_batch"]["mode"] == "batch"
    assert modes["capable_batch"]["label"] == "common.submitBatch"
    assert modes["capable_batch"]["batchChecked"] is True


def test_realtime_is_honoured_where_batch_is_available(modes) -> None:
    assert modes["capable_realtime"]["mode"] == "realtime"
    assert modes["capable_realtime"]["label"] == "translate.startButton"
    assert modes["capable_realtime"]["realtimeChecked"] is True


def test_a_blocked_provider_cannot_be_put_into_batch(modes) -> None:
    """The disabled Batch card is the gate's answer; applyMode must ask it."""
    assert modes["blocked_batch"]["mode"] == "realtime", (
        "a provider with no batch endpoint reached batch mode — the run would be "
        "submitted as a batch and refused in batch_providers.supports_batch"
    )


def test_the_init_sequence_cannot_re_arm_batch(modes) -> None:
    """The exact order that failed in the field: gate settles on realtime, then
    init's unconditional applyMode("batch") runs. Everything the user can see
    and everything the dispatch reads must agree afterwards."""
    got = modes["init_sequence"]
    assert got["mode"] == "realtime", (
        "init re-armed batch for a provider that cannot batch — this is the "
        "defect that cost a paid glossary and then failed the translation"
    )
    assert got["label"] == "translate.startButton", (
        'the button read "Submit batch" while the radio said Realtime — the '
        "disagreement the user reported"
    )
    assert got["realtimeChecked"] is True
    assert got["batchChecked"] is False


def test_polish_carries_the_same_guard(modes) -> None:
    """Same shape, same init line, one function further down."""
    assert modes["polish_capable"]["mode"] == "batch"
    assert modes["polish_capable"]["label"] == "common.submitBatch"
    assert modes["polish_blocked"]["mode"] == "realtime"
    assert modes["polish_blocked"]["label"] == "polish.startButton"
    assert modes["polish_blocked"]["batchChecked"] is False
