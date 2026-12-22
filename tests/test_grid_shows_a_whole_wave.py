"""The chapter grid must not call a chapter finished before its file exists.

THE DEFECT THIS PREVENTS, observed live on 2026-08-13 with 8 chapters at once.
The grid derived every tile's state from ONE number:

    if (n < cur) done; else n === cur ? running : pending

`cur` is `current_chapter`, which means the chapter DISPATCHED (app/jobs.py:
"`current_chapter` is the chapter DISPATCHED … with a wave in flight it leads
the finished count by up to `concurrency` chapters"). So a wave of 8 painted up
to 7 tiles green the moment it was sent — before a single reply came back.
Measured against the files on disk, three tiles in one screenshot were green
1, 2 and 4 minutes before their chapters were written.

The same rule has a second half: only ONE tile can ever be "running", so seven
chapters that are being translated right now render as "pending" — visually
identical to chapters nobody has touched.

And a third consequence, which is why this is not merely cosmetic: a green tile
is CLICKABLE (`gridTileOpenable` gates on `status === "done"`), so a premature
green invites a click that opens the reader on a chapter with no file.

The fix is a set, not a pointer: the engine publishes `done_indices` the same
way it already publishes `skipped_indices` and `failed_indices`. A job that
publishes none — polish, batch, or any run that predates the field — keeps the
positional rule, which is correct for one-at-a-time work.

Behavioural: `updateChapterGrid` is sliced out of `src/main.ts`, transpiled with
the repo's own TypeScript, and driven against stub state. A grep for
"done_indices" would pass on a version that reads the field and never uses it.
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

const srcGrid = slice("function updateChapterGrid(", "\nfunction initPreviewGrid(");
const srcSetBox = slice("function setBoxStatus(", "\nlet coverLoaded");
if (!srcGrid || !srcSetBox) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

// Everything the sliced function reaches for. The two render calls are stubbed
// because the assertion is about the MODEL (`gridChapters`), not the DOM — the
// tile classes are a pure function of the status this code assigns.
const PRELUDE = `
let gridElement: any = {};
let gridActionsEl: any = null;
let gridJourney = false;
let gridIsPreview = false;
let gridShowChapters = true;
let gridFurthestStation = -1;
let gridPreBoxes: any[] = [];
let gridPostBoxes: any[] = [];
let gridChapters: any[] = [];
let chapterLabelsCache: any = null;
let skippedIndicesCache: any = null;
let doneIndicesCache: any = null;
let wrongLanguageDetailCache: any = null;
let chapterCurrentLabel: any = null;
let liveChapters: any[] = [];
function t(k: string, _p?: any): string { return k; }
function renderChapterGrid(): void {}
function applyGridDom(): void {}
// §1a: updateChapterGrid now also paints the grid's status line, which
// this harness has no DOM for — the assertion is about gridChapters.
function paintGridStatus(): void {}
function refreshGlossaryActions(): void {}
`;

const HARNESS = `
const OUT: any = {};

// 34 chapters, 8 at once: chapters 1-10 finished, 11-18 dispatched together and
// still in flight, so current_chapter (the DISPATCHED one) is 18.
function reset() {
  gridChapters = [];
  chapterLabelsCache = null;
  skippedIndicesCache = null;
  doneIndicesCache = null;
  gridFurthestStation = -1;
}
const DONE_10 = [0,1,2,3,4,5,6,7,8,9];

function run(done: any) {
  updateChapterGrid("translating", "running", 18, 34, null, null, null,
                    null, null, null, null, null, done);
  return gridChapters.map((b: any) => b.status);
}

// 1. THE BUG. With the done-set, only the 10 that are written are green and all
//    eight in the wave read as running.
reset();
const withSet = run(DONE_10);
OUT.with_set = {
  done: withSet.filter((s: string) => s === "done").length,
  running: withSet.filter((s: string) => s === "running").length,
  pending: withSet.filter((s: string) => s === "pending").length,
  first_wave_tile: withSet[10],
  last_wave_tile: withSet[17],
  after_wave: withSet[18],
};

// 2. The old rule, still in force for a job that publishes nothing (polish,
//    batch, or a run older than the field).
reset();
const noSet = run(null);
OUT.without_set = {
  done: noSet.filter((s: string) => s === "done").length,
  running: noSet.filter((s: string) => s === "running").length,
  first_wave_tile: noSet[10],
  last_wave_tile: noSet[17],
};

// 3. The set GROWS. A later event carrying no news must not empty it — the 4 s
//    watchdog and the channel take turns, and one of them can arrive with null.
reset();
run(DONE_10);
const afterNull = run(null);
OUT.null_event_keeps_the_set =
  afterNull.filter((s: string) => s === "done").length;

// 4. A skipped chapter stays skipped even if it lands in the done set, and a
//    failed one stays failed — both outrank "finished" and always have.
reset();
skippedIndicesCache = new Set([3]);
gridChapters = [];
updateChapterGrid("translating", "running", 18, 34, null, null, [3],
                  null, null, [5], null, null, DONE_10);
OUT.skipped_survives = gridChapters[3].status;
OUT.failed_survives = gridChapters[5].status;

// 5. N=1 through the same code, as it actually arrives: every chapter below
//    the pointer has already been folded into the done set, so exactly one is
//    in flight. This is the default setting and must not have gained a crowd
//    of running tiles.
reset();
const solo = run([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]);
OUT.solo = {
  running: solo.filter((s: string) => s === "running").length,
  done: solo.filter((s: string) => s === "done").length,
  the_running_one: solo.indexOf("running"),
};

console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule([PRELUDE, srcSetBox, srcGrid, HARNESS].join("\n"), {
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
def grid(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("griddrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_a_wave_in_flight_is_not_reported_as_finished(grid) -> None:
    """The measured defect: 10 chapters are written, 8 are in flight, and the
    old rule called 17 of them done."""
    got = grid["with_set"]
    assert got["done"] == 10, (
        f"{got['done']} tiles green with only 10 chapters on disk — a tile is "
        "claiming a file that does not exist yet"
    )
    assert got["first_wave_tile"] == "running"
    assert got["last_wave_tile"] == "running"


def test_every_chapter_in_the_wave_shows_as_running(grid) -> None:
    """The other half. One pointer can mark exactly one tile, so seven chapters
    burning tokens right now looked identical to chapters nobody had started."""
    assert grid["with_set"]["running"] == 8, (
        f"{grid['with_set']['running']} tiles running with 8 chapters in flight"
    )
    assert grid["with_set"]["after_wave"] == "pending"


def test_a_job_that_publishes_nothing_keeps_the_old_rule(grid) -> None:
    """Polish, batch, and any job that started before the field existed. All
    one-chapter-at-a-time, which is the case the positional rule describes
    correctly — changing it for them would be a regression, not a fix."""
    got = grid["without_set"]
    assert got["running"] == 1
    assert got["done"] == 17          # everything below the pointer
    assert got["first_wave_tile"] == "done"
    assert got["last_wave_tile"] == "running"


def test_an_event_with_no_news_does_not_unfinish_anything(grid) -> None:
    """Progress arrives on two paths — the engine's channel and the 4 s
    watchdog — and either can carry a null. Treating null as "nothing is done"
    would flicker every finished tile back to running twice a minute."""
    assert grid["null_event_keeps_the_set"] == 10


def test_skipped_and_failed_still_outrank_finished(grid) -> None:
    """Both were already immune to the positional rule; they must stay immune
    to the set. A failed chapter drawn green is D-384's bug returning."""
    assert grid["skipped_survives"] == "skipped"
    assert grid["failed_survives"] == "failed"


def test_one_chapter_at_a_time_still_shows_one_chapter(grid) -> None:
    """N=1 is the default and goes through this same branch. Its done set holds
    everything below the pointer, so the crowd of running tiles that a wave
    legitimately produces must not appear here."""
    assert grid["solo"]["running"] == 1
    assert grid["solo"]["done"] == 17
    assert grid["solo"]["the_running_one"] == 17   # 0-based: chapter 18
