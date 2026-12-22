"""The run screen's four counters must agree with the grid about what is done.

THE DEFECT, from a screenshot of a live 19-section run with 7 chapters at once
(2026-09-02): the grid showed ONE green tile and seven in flight — correct,
it reads `done_indices` (D-388). Beside it, on the same screen:

    progress bar        ~95 % full          (current / total = 18 / 19)
    "Sections"          18 of 19            (current - 1)
    reading panel       "Section 15 of 19 · Chapter 7 …"   as the heading
                        "The first finished chapter appears here"   as the body

All three read `current_chapter`, which is the chapter DISPATCHED
(app/jobs.py: "with a wave in flight it leads the finished count by up to
`concurrency` chapters"). The ETA priced the run on the same pointer, so it was
optimistic by exactly the width of the wave.

The fix is one reading — `finishedChapterCount` — that every consumer takes:
the set when the run has published it, the pointer when it never has (the
one-at-a-time jobs that predate the field). `liveRebuildChapters` applies the
same two rules the grid does, so `runReadTarget` can only pick a chapter that
has a file.

Behavioural: the ETA block and the live-spine functions are sliced out of
`src/main.ts`, transpiled with the repo's own TypeScript and driven with the
screenshot's numbers. A grep for "done_indices" passes on a version that reads
the field and ignores it.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MIN = 60_000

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
const srcEta     = slice("// ── Realtime ETA arithmetic ", "// Paint \"Elapsed 12m");
const srcRebuild = slice("function liveRebuildChapters(", "\n/** Which chapter");
const srcTarget  = slice("function runReadTarget(", "\nfunction runReadIsPolish(");
// The bar's numerator, as render() computes it — sliced, not re-typed here, so
// a render() that goes back to the pointer fails this file.
const srcBarNum  = slice("        const num = next.done", ";");
if (!srcEta || !srcRebuild || !srcTarget || !srcBarNum) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

const PRELUDE = `
let liveChapters: any[] = [];
let doneIndicesCache: any = null;
// §1c: runReadTarget honours a pinned chapter before it follows the run.
let runReadPinned: number | null = null;
`;

const HARNESS = `
const OUT: any = {};

// The screenshot: 19 sections, chapter 7 (0-based 6) is the only file on
// disk, chapters 1-6 and 8-16 were dispatched and are in flight, so the
// pointer sits at 16.
const SHOT = { current_chapter: 16, total_chapters: 19, done_indices: [6],
               chapter_sids: Array.from({ length: 19 }, (_, i) => "s" + i),
               chapter_labels: null, skipped_indices: null };

// ── finishedChapterCount ──
OUT.count_from_set      = finishedChapterCount([6], 16, null);
OUT.count_pointer_only  = finishedChapterCount(null, 16, null);      // never published
OUT.count_null_latched  = finishedChapterCount(null, 16, 1);         // no news this event
OUT.count_empty_set     = finishedChapterCount([], 7, null);         // published, none done

// ── the bar's numerator, as the render path computes it ──
const num = (next: any) => { BAR_NUM; return num; };
OUT.bar_pct_fixed = Math.round((num({ current: 16, total: 19, done: 1 }) / 19) * 100);
OUT.bar_pct_legacy = Math.round((num({ current: 16, total: 19, done: null }) / 19) * 100);

// ── ETA prices finished chapters, not dispatched ones ──
const T0 = 1_000_000, MIN = 60_000;
// One chapter finished 12 min in, 18 left → 12 min each → 216 min.
OUT.eta_one_done = remainingEtaMs({ done: 1, tot: 19, at: T0 + 12 * MIN }, T0, 0, T0 + 12 * MIN);
// Nothing finished yet → no figure, however far the pointer has run.
OUT.eta_none_done = remainingEtaMs({ done: 0, tot: 19, at: T0 }, T0, 0, T0 + 12 * MIN);

// ── the live spine + the reading panel's pick ──
liveRebuildChapters(SHOT as any);
const states = liveChapters.map((c: any) => c.state);
OUT.spine = {
  done: states.filter((s: string) => s === "done").length,
  running: states.filter((s: string) => s === "running").length,
  pending: states.filter((s: string) => s === "pending").length,
  chapter7: states[6],
  chapter15: states[14],
  chapter16: states[15],
  chapter17: states[16],
};
OUT.panel_pick = runReadTarget();

// A later event with no news (watchdog snapshot: done_indices null) must not
// unfinish anything — the grid's latched copy stands in.
doneIndicesCache = new Set([6]);
liveRebuildChapters({ ...SHOT, done_indices: null } as any);
OUT.null_event = {
  done: liveChapters.filter((c: any) => c.state === "done").length,
  pick: runReadTarget(),
};

// A run that never publishes the set keeps the pointer rule: everything
// below the pointer is done, exactly one running.
doneIndicesCache = null;
liveChapters = [];
liveRebuildChapters({ ...SHOT, done_indices: null } as any);
OUT.pointer_rule = {
  done: liveChapters.filter((c: any) => c.state === "done").length,
  running: liveChapters.filter((c: any) => c.state === "running").length,
  pick: runReadTarget(),
};

console.log(JSON.stringify(OUT));
`;

const harness = HARNESS.replace("BAR_NUM", srcBarNum.trim() + ";");
const out = ts.transpileModule([PRELUDE, srcEta, srcRebuild, srcTarget, harness].join("\n"), {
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
def run(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("runviewdrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_one_reading_of_finished(run) -> None:
    """The set when published, the latch when the event is silent, the pointer
    only when the run has never said. An empty set is a real answer: zero."""
    assert run["count_from_set"] == 1
    assert run["count_null_latched"] == 1
    assert run["count_pointer_only"] == 15
    assert run["count_empty_set"] == 0


def test_the_bar_is_five_percent_not_ninety_five(run) -> None:
    """The screenshot's bar. One of nineteen is 5 %; the pointer said 84–95."""
    assert run["bar_pct_fixed"] == 5
    assert run["bar_pct_legacy"] == 84       # what a set-less job still shows


def test_the_eta_prices_files_not_dispatches(run) -> None:
    """One chapter in 12 minutes → 18 left at that pace. And with nothing on
    disk there is no honest figure, however many chapters were sent."""
    assert run["eta_one_done"] == pytest.approx(18 * 12 * MIN, rel=0.01)
    assert run["eta_none_done"] is None


def test_the_reading_panel_can_only_pick_a_chapter_with_a_file(run) -> None:
    """The heading said "Section 15"; section 15 had no file. Now the spine
    marks the wave as running and the pick is the one green chapter."""
    got = run["spine"]
    assert got["done"] == 1
    assert got["running"] == 15, got     # 16 dispatched (0..15) minus the 1 finished
    assert got["pending"] == 3
    assert got["chapter7"] == "done"
    assert got["chapter15"] == "running"
    assert got["chapter16"] == "running"
    assert got["chapter17"] == "pending"
    assert run["panel_pick"] == 6


def test_an_event_with_no_news_does_not_unfinish_the_spine(run) -> None:
    """The watchdog's slim snapshot carries null; the grid's latched set stands
    in, so the panel keeps showing the chapter it was showing."""
    assert run["null_event"] == {"done": 1, "pick": 6}


def test_a_job_that_never_publishes_keeps_the_pointer_rule(run) -> None:
    """One chapter at a time, no set: everything below the pointer is on disk,
    which is what the old rule always said and what it still says."""
    assert run["pointer_rule"] == {"done": 15, "running": 1, "pick": 14}
