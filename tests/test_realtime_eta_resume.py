"""F6 — the realtime "roughly N left" line must not credit an earlier run's
chapters to this run's clock.

`realtimeStartedAt` is stamped at the first progress event of the CURRENT run,
while `current_chapter` is the book's ABSOLUTE chapter number.
(The harness still speaks in `cur` — the dispatched chapter — and converts to
the finished count the function takes since it stopped reading the pointer;
see test_run_view_counts_finished_chapters.py for why.) Dividing one by
the other means that on a Resume the numerator is a few seconds and the
denominator is every chapter the book has ever finished.

FIELD REPORT (2026-08-11): a 238-chapter book resumed at chapter 27. One
chapter into the resume the line would have promised ~2.6 hours when the honest
figure was ~70 — off by a factor of ~27, and always in the encouraging
direction. The user's "in 15 minutes it hasn't finished a single chapter" was
measured against exactly that promise.

BEHAVIOURAL, not a string match: `remainingEtaMs` is sliced out of
`src/main.ts`, transpiled with the repo's own TypeScript and executed. Same
pattern as test_unpriced_pass_reporting.py.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

MIN = 60_000
HOUR = 60 * MIN

_DRIVER = r"""
const fs = require("fs");
const path = require("path");
const ts = require(path.join(process.argv[2], "node_modules", "typescript"));

const src = fs.readFileSync(path.join(process.argv[2], "src/main.ts"), "utf8")
  .split(String.fromCharCode(13)).join("");  // CRLF checkout on Windows
const START = "// ── Realtime ETA arithmetic ";
const END = "// Paint \"Elapsed 12m";
const a = src.indexOf(START), b = src.indexOf(END);
if (a < 0 || b < 0 || b <= a) {
  console.log(JSON.stringify({ error: `ETA markers not found (a=${a} b=${b})` }));
  process.exit(0);
}

const HARNESS = `
const OUT: any = {};
const T0 = 1_000_000;             // this run's clock start
const MIN = 60_000;
const eta = (cur: number, tot: number, atMs: number, baseline: number | null,
             nowMs: number) =>
  remainingEtaMs({ done: Math.max(0, cur - 1), tot, at: T0 + atMs }, T0, baseline, T0 + nowMs);

// THE REGRESSION. Resume at chapter 27 of 238; chapter 28 lands 20 min in.
// 26 chapters were finished by earlier runs.
OUT.resumeCorrect = eta(28, 238, 20 * MIN, 26, 20 * MIN);
// What the old arithmetic produced (baseline treated as absent).
OUT.resumeOld     = eta(28, 238, 20 * MIN, 0,  20 * MIN);

// A fresh run is unaffected: baseline 0 is the same as no baseline.
OUT.freshRun      = eta(3, 5, 20 * MIN, 0, 20 * MIN);
OUT.freshRunNull  = eta(3, 5, 20 * MIN, null, 20 * MIN);

// First event of a resume: nothing finished in THIS run yet → no figure.
OUT.resumeFirstEvent = eta(27, 238, 0, 26, 30_000);
// Second event, one chapter in → a figure appears.
OUT.resumeSecondEvent = eta(28, 238, 20 * MIN, 26, 20 * MIN);

// The estimate counts down between chapter events instead of standing still.
OUT.countsDown = eta(28, 238, 20 * MIN, 26, 25 * MIN);

// Overrun drops the line rather than pinning it at zero.
OUT.overrun = eta(4, 5, 10 * MIN, 0, 10 * HOUR_MS);

// Last chapter IN FLIGHT still has work left — that chapter. 4 done in 40 min
// → 10 min each, 1 left, nothing elapsed since → 10 min.
OUT.lastChapterInFlight = eta(5, 5, 40 * MIN, 0, 40 * MIN);
// Everything done (cur has run past tot) → nothing to promise.
OUT.allDone = eta(6, 5, 40 * MIN, 0, 40 * MIN);
// Degenerate: no chapters at all.
OUT.zeroTotals = eta(0, 0, 0, null, 0);

console.log(JSON.stringify(OUT));
`.replace(/HOUR_MS/g, String(60 * 60 * 1000));

const out = ts.transpileModule(src.slice(a, b) + HARNESS, {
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
def eta(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("etadrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_a_resumed_run_is_priced_over_the_chapters_this_run_did(eta):
    """210 chapters left at the 20 min/chapter this run actually measured =
    ~70 h. Anything near 3 h means the earlier runs' chapters are back in the
    denominator."""
    assert eta["resumeCorrect"] == pytest.approx(210 * 20 * MIN, rel=0.02)
    assert eta["resumeCorrect"] > 60 * HOUR


def test_the_old_arithmetic_really_was_an_order_of_magnitude_out(eta):
    """Pins the size of the bug, so a future 'simplification' that reinstates
    it cannot pass by being merely close."""
    assert eta["resumeOld"] < 4 * HOUR
    assert eta["resumeCorrect"] / eta["resumeOld"] > 10


def test_a_fresh_run_is_unchanged(eta):
    """Baseline 0 and baseline null must both behave exactly as before — this
    fix may not move the number for the common case."""
    assert eta["freshRun"] == eta["freshRunNull"]
    # 2 done in 20 min → 10 min each; 3 left → 30 min, minus 0 elapsed since.
    assert eta["freshRun"] == pytest.approx(30 * MIN, rel=0.02)


def test_no_figure_is_offered_until_this_run_has_finished_one_chapter(eta):
    """The first event of a resume knows only where it resumed from. Guessing
    there is what produced the wrong number; silence is the honest output."""
    assert eta["resumeFirstEvent"] is None
    assert eta["resumeSecondEvent"] is not None


def test_the_line_counts_down_between_chapter_events(eta):
    """Chapter milestones can be tens of minutes apart; a static number reads
    as a frozen app."""
    assert eta["countsDown"] < eta["resumeCorrect"]
    assert eta["resumeCorrect"] - eta["countsDown"] == pytest.approx(5 * MIN, rel=0.02)


def test_an_overrun_estimate_is_dropped_not_pinned_at_zero(eta):
    assert eta["overrun"] is None


def test_the_chapter_in_flight_is_counted_as_work_left(eta):
    """`left` includes the chapter that has started but not finished — at
    chapter 5 of 5 the run is not over, it has one chapter to go. Pinned
    because the natural-looking `left = tot - cur` is the off-by-one that was
    already fixed here once."""
    assert eta["lastChapterInFlight"] == pytest.approx(10 * MIN, rel=0.02)


def test_nothing_is_promised_when_there_is_nothing_left(eta):
    assert eta["allDone"] is None
    assert eta["zeroTotals"] is None


def test_the_baseline_is_stamped_once_per_run(eta):
    """The arithmetic is only right if the caller stamps the baseline at the
    run's FIRST progress event and clears it between runs. Both halves live in
    main.ts and neither is reachable from the transpiled slice."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert "if (realtimeChapterBaseline == null) {" in src, (
        "the baseline is no longer stamped once — a later event would re-stamp "
        "it and zero out the correction")
    assert "realtimeChapterBaseline = null;" in src, (
        "the baseline is never cleared — the next run would inherit this one's")
