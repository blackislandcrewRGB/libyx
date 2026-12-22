"""The watchdog's synthetic progress event must carry the live view's spine.

THE DEFECT THIS PREVENTS. Progress reaches the screen two ways: real channel
events from the engine, which fire on a CHAPTER BOUNDARY, and the watchdog's own
snapshot, rebuilt from the job row every 4 s. Both go through
`handleProgressEvent`, which latches `lastProgressEvent` — and "Watch it
translate" seeds from that latch when it opens, and replays it when "Follow the
run" is toggled.

The watchdog left `chapter_sids` / `chapter_labels` / `skipped_indices` null on
purpose: the chapter GRID caches labels after the first real event, so nulls
cost it nothing. The live view caches nothing — it rebuilds its list from
whatever event it is handed, and `liveRebuildChapters` bails when the spine is
absent. So the 4 s watchdog tick overwrote the one event the dialog could have
used, and the view could only fill during the seconds right after a chapter
boundary. Observed on a DeepSeek run at ~5 min/chapter: permanently empty, and
"Follow the run" could not rescue it because it replays the same latched event
(session 258).

The three fields are already in the job row's `extra` — the channel path builds
them from that same blob — so this is a read the watchdog was simply not doing.

Behavioural: `startWatchdog` and `liveRebuildChapters` are sliced out of
`src/main.ts`, transpiled with the repo's own TypeScript and executed against a
stub job row. A grep for "chapter_sids" would pass on a version that reads the
field and then forgets to put it in the event.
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
const srcWatchdog = slice("function startWatchdog(", "\nfunction stopWatchdog");
const srcRebuild  = slice("function liveRebuildChapters(", "\n/** Which chapter");
if (!srcWatchdog || !srcRebuild) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

// Everything the sliced watchdog reaches for. `setInterval` is captured rather
// than run so one tick can be driven deterministically.
const PRELUDE = `
let watchdogTimer: any = null;
let currentJobIsBatch = false;
let cancellingAt: number | null = null;
const state: any = { kind: "translating", current: 2, total: 3 };
let liveChapters: any[] = [];
// The grid's latched done-set; liveRebuildChapters reads it when an event
// carries no done_indices. Null here = no set ever published = pointer rule.
let doneIndicesCache: any = null;
let runReadPinned: number | null = null;
let CAPTURED: any = null;
let TICK: any = null;
let ROW: any = null;
function log(_m: string): void {}
function render(_s: any): void {}
function stopWatchdog(): void {}
function handleProgressEvent(e: any): void { CAPTURED = e; }
async function invoke<T>(_cmd: string, _args?: any): Promise<T> { return ROW as any; }
function setInterval(fn: any, _ms: number): any { TICK = fn; return 1; }
`;

const HARNESS = `
const OUT: any = {};

const SPINE = {
  chapter_sids: ["ch_a1", "ch_b2", "ch_c3"],
  chapter_labels: ["One", "Two", "Three"],
  skipped_indices: [0],
};
const baseRow = {
  status: "running", phase: "translating", phase_label: "Translating chapters…",
  current_chapter: 2, total_chapters: 3, error: null,
  output_path: null, epub_id: "abc123", cost_usd: 0.01, extra: null as any,
};

async function tickWith(extra: any) {
  ROW = { ...baseRow, extra };
  CAPTURED = null;
  startWatchdog("job-1");
  await TICK();
  return CAPTURED;
}

(async () => {
  // 1. The spine is in extra -> the watchdog's event must carry it.
  const withSpine = await tickWith(JSON.stringify(SPINE));
  OUT.with_spine = {
    sids: withSpine?.chapter_sids ?? null,
    labels: withSpine?.chapter_labels ?? null,
    skipped: withSpine?.skipped_indices ?? null,
  };

  // 2. A row without it must not invent one, and must not throw.
  const without = await tickWith(JSON.stringify({ recoverable: true }));
  OUT.without_spine = {
    sids: without?.chapter_sids ?? null,
    labels: without?.chapter_labels ?? null,
    skipped: without?.skipped_indices ?? null,
    recoverable: without?.recoverable ?? null,
  };

  // 3. A malformed blob must degrade, not crash the tick.
  const bad = await tickWith("{not json");
  OUT.malformed_extra_still_emits = bad !== null;

  // 4. THE CONSEQUENCE. Feed both events to the live view's own rebuild: this
  //    is the function whose false return painted "Nothing to show yet".
  liveChapters = [];
  OUT.rebuild_with_spine = liveRebuildChapters(withSpine);
  OUT.rebuilt_count = liveChapters.length;
  OUT.rebuilt_states = liveChapters.map((c: any) => c.state);
  liveChapters = [];
  OUT.rebuild_without_spine = liveRebuildChapters(without);

  console.log(JSON.stringify(OUT));
})();
`;

const out = ts.transpileModule([PRELUDE, srcWatchdog, srcRebuild, HARNESS].join("\n"), {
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
def wd(tmp_path_factory) -> dict:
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


def test_watchdog_event_carries_the_spine(wd) -> None:
    """The read the watchdog was not doing. Without it the 4 s tick overwrites
    the only event "Watch it translate" could have opened with."""
    got = wd["with_spine"]
    assert got["sids"] == ["ch_a1", "ch_b2", "ch_c3"], (
        "the watchdog dropped chapter_sids — the live view would seed from this "
        "event and find no spine, exactly as reported"
    )
    assert got["labels"] == ["One", "Two", "Three"]
    assert got["skipped"] == [0]


def test_a_row_without_a_spine_does_not_get_one_invented(wd) -> None:
    """Null means "no news" everywhere else in this event; keep it that way."""
    got = wd["without_spine"]
    assert got["sids"] is None
    assert got["labels"] is None
    assert got["skipped"] is None
    # The fields that were already read from `extra` must still work.
    assert got["recoverable"] is True


def test_malformed_extra_still_emits_an_event(wd) -> None:
    """A parse failure must degrade to nulls, not kill the reconcile — the
    watchdog is what renders the failure screen when the channel dies."""
    assert wd["malformed_extra_still_emits"] is True


def test_the_live_view_can_rebuild_from_the_watchdog_event(wd) -> None:
    """The end-to-end point: this rebuild returning false is what painted
    "Nothing to show yet — the first chapter appears here once it is done."."""
    assert wd["rebuild_with_spine"] is True, (
        "liveRebuildChapters still bailed on the watchdog's event — the dialog "
        "would stay empty between chapter boundaries"
    )
    assert wd["rebuilt_count"] == 3
    # current_chapter=2 -> 0-based index 1 is running; index 0 is skipped by
    # skipped_indices; index 2 has not been reached.
    assert wd["rebuilt_states"] == ["skipped", "running", "pending"]


def test_an_event_without_a_spine_still_bails(wd) -> None:
    """The guard itself is not what was wrong — it must keep bailing on a
    genuinely spine-less event rather than rendering an empty rail."""
    assert wd["rebuild_without_spine"] is False
