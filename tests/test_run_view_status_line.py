"""The grid's own words: §1a, §3b, §1c and §2a of the run-view redesign.

WHY THE LINE EXISTS. The chapter grid is the only surface on the progress
screen that was always right about the run (D-388), and it had no words. The
count beside it lived in the stats strip, read from a different source, and on
2026-09-02 said "18 of 19" next to a grid showing one green tile. A number the
user cannot check against something they can see is a number they have to take
on faith — so the count now comes from `gridChapters` itself, the same array
the tiles are drawn from, in the same colours.

Four behaviours are pinned here:

  §1a  the counts come from the tiles, and a state with none of them
       contributes no segment (a legend of zeroes is furniture).
  §3b  the chapters in flight are NAMED, in full width — the identity column
       could hold one 17-character name, and a wave has up to eight.
  §1c  a chapter the user picked outranks following the run, and picking it
       again releases it.
  §2a  with nothing finished yet, the panel targets the chapter being
       translated so it can show the original instead of an empty box.

Behavioural: the functions are sliced out of `src/main.ts`, transpiled with the
repo's own TypeScript and driven against stub DOM.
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
const srcPaint  = slice("function paintGridStatus(", "\nfunction runStatCell(");
const srcTarget = slice("function runReadTarget(", "\nfunction runReadIsPolish(");
if (!srcPaint || !srcTarget) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

const STRINGS = JSON.parse(fs.readFileSync(
  path.join(process.argv[2], "src/i18n/locales/en.json"), "utf8"));

const PRELUDE = `
class El {
  kids: any[] = [];
  className = "";
  textContent = "";
  hidden = true;
  replaceChildren(): void { this.kids = []; }
  appendChild(x: any): void { this.kids.push(x); }
  get text(): string { return this.kids.map((k: any) => k.textContent).join(" "); }
}
const gridStatusEl: any = new El();
const gridNowEl: any = new El();
const document: any = { createElement: () => new El() };
let gridShowChapters = true;
let gridJourney = false;
let gridChapters: any[] = [];
let liveChapters: any[] = [];
let runReadPinned: number | null = null;
// The real catalogue: a missing plural key would otherwise pass as its own name.
const STR: any = STRINGS;
function t(k: string, p?: any): string {
  const key = p && typeof p.count === "number"
    ? (STR[k + "_" + (p.count === 1 ? "one" : "other")] !== undefined
        ? k + "_" + (p.count === 1 ? "one" : "other") : k)
    : k;
  let s = STR[key];
  if (s === undefined) return "MISSING:" + k;
  for (const [pk, pv] of Object.entries(p ?? {})) s = s.split("{{" + pk + "}}").join(String(pv));
  return s;
}
`;

const HARNESS = `
const OUT: any = {};
const ch = (status: string, label?: string) => ({ kind: "chapter", status, label: label ?? "" });

function paint(chapters: any[]) {
  gridChapters = chapters;
  paintGridStatus();
  return {
    hidden: gridStatusEl.hidden,
    text: gridStatusEl.text,
    classes: gridStatusEl.kids.map((k: any) => k.className).filter((c: string) => c.startsWith("grid-status-seg")),
    now_hidden: gridNowEl.hidden,
    now: gridNowEl.textContent,
  };
}

// The screenshot's run: 19 sections, 1 written, 7 in flight, 11 kept as-is.
OUT.wave = paint([
  ch("done", "Chapter 7"),
  ...Array.from({ length: 7 }, (_, i) => ch("running", "Chapter " + (8 + i))),
  ...Array.from({ length: 11 }, () => ch("skipped")),
]);

// A clean run in progress: no skipped, no failed — and therefore no segments
// for them.
OUT.clean = paint([ch("done"), ch("running"), ch("pending"), ch("pending")]);

// A run with a casualty names it.
OUT.with_failure = paint([ch("done"), ch("failed"), ch("pending")]);

// No chapter tiles at all (batch, preview): the line describes a grid that is
// not there, so it must not be there either.
gridShowChapters = false;
OUT.no_chapters = paint([ch("done")]);
gridShowChapters = true;
OUT.empty_grid = paint([]);

// §3b: one name, two names, and a wave that counts the rest.
OUT.now_one = paint([ch("running", "Abenomics")]).now;
OUT.now_two = paint([ch("running", "Abenomics"), ch("running", "Deflation")]).now;
OUT.now_many = paint([
  ch("running", "Abenomics"), ch("running", "Deflation"),
  ch("running", "Endgame"), ch("running", "Fallout"),
]).now;
// An unnamed chapter contributes nothing rather than a made-up label.
OUT.now_unnamed = paint([ch("running"), ch("running")]).now_hidden;

// ── §1c / §2a: which chapter the reading panel targets ──
liveChapters = [
  { index: 0, state: "done" }, { index: 1, state: "done" },
  { index: 2, state: "running" }, { index: 3, state: "pending" },
];
runReadPinned = null;
OUT.follows_newest_done = runReadTarget();
runReadPinned = 0;
OUT.pinned_wins = runReadTarget();
runReadPinned = 99;                       // a chapter this run does not have
OUT.stale_pin_falls_back = runReadTarget();
runReadPinned = null;

// Nothing finished yet: nothing to follow, but there IS something to show.
liveChapters = [
  { index: 0, state: "running" }, { index: 1, state: "running" },
  { index: 2, state: "pending" },
];
OUT.nothing_done = runReadTarget();
OUT.source_target = runReadSourceTarget();

// A skipped chapter is deliberately left in the source language, so it is not
// something the panel may present as a translation.
liveChapters = [{ index: 0, state: "skipped" }, { index: 1, state: "running" }];
OUT.skipped_is_not_a_target = runReadTarget();

console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule([PRELUDE, srcPaint, srcTarget, HARNESS].join("\n"), {
  compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.None },
  reportDiagnostics: true,
});
if (out.diagnostics && out.diagnostics.length) {
  console.log(JSON.stringify({ error: "transpile: " +
    out.diagnostics.map(d => ts.flattenDiagnosticMessageText(d.messageText, " ")).join(" | ") }));
  process.exit(0);
}
try { eval(out.outputText.replace("STRINGS", "STRINGS")); }
catch (e) { console.log(JSON.stringify({ error: String(e) })); }
"""


@pytest.fixture(scope="module")
def grid(tmp_path_factory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    driver = tmp_path_factory.mktemp("statusdrv") / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(["node", str(driver), str(REPO)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


def test_the_line_counts_the_tiles_it_sits_under(grid) -> None:
    """The screenshot's run. The strip said "18 of 19"; the tiles said one."""
    got = grid["wave"]
    assert got["hidden"] is False
    assert "1 finished" in got["text"]
    assert "7 translating now" in got["text"]
    assert "11 kept as-is" in got["text"]
    assert "MISSING:" not in got["text"], "an i18n key is not in en.json"


def test_each_segment_wears_the_state_it_counts(grid) -> None:
    """The line is the grid's legend as much as its counter: it teaches the
    colour code by using it. A segment in the wrong colour teaches the wrong
    code, which is worse than no legend."""
    assert grid["wave"]["classes"][0].endswith("is-done")
    assert grid["wave"]["classes"][1].endswith("is-running")


def test_states_with_nothing_in_them_get_no_segment(grid) -> None:
    """A clean run must not carry "0 failed · 0 kept as-is". A legend that is
    always the same length stops being read."""
    text = grid["clean"]["text"]
    assert "failed" not in text
    assert "kept as-is" not in text
    assert "1 finished" in text and "2 waiting" in text


def test_a_failure_is_named_when_there_is_one(grid) -> None:
    assert "1 failed" in grid["with_failure"]["text"]


def test_no_grid_means_no_line(grid) -> None:
    """Batch runs and both previews. The line describes tiles; with no tiles it
    would be describing nothing."""
    assert grid["no_chapters"]["hidden"] is True
    assert grid["empty_grid"]["hidden"] is True


def test_the_chapters_in_flight_are_named_not_counted(grid) -> None:
    """§3b. The identity column could hold one name and clipped it at ~17
    characters; a wave has up to eight. Two names and a count is a sentence."""
    assert grid["now_one"] == "Translating now: “Abenomics”"
    assert grid["now_two"] == "Translating now: “Abenomics”, “Deflation”"
    assert grid["now_many"] == "Translating now: “Abenomics”, “Deflation” and 2 more"


def test_an_unnamed_chapter_is_not_given_a_made_up_name(grid) -> None:
    """The grid already carries the number; inventing "Chapter 12" here would
    be a second, competing name for the same tile."""
    assert grid["now_unnamed"] is True


def test_the_panel_follows_the_newest_finished_chapter(grid) -> None:
    assert grid["follows_newest_done"] == 1


def test_a_chapter_the_user_picked_outranks_following(grid) -> None:
    """§1c. Without this the next chapter to land yanks the text out from
    under someone who is reading."""
    assert grid["pinned_wins"] == 0


def test_a_pin_from_another_run_is_ignored(grid) -> None:
    """A resumed run rebuilds the spine, and a pinned index can outlive the
    chapters it referred to."""
    assert grid["stale_pin_falls_back"] == 1


def test_with_nothing_finished_there_is_still_something_to_show(grid) -> None:
    """§2a. Following has no target — but a chapter is being translated, and
    its original is already on disk (stash_source_chapter runs before the call
    goes out). The panel's largest state was twelve minutes of one sentence."""
    assert grid["nothing_done"] == -1
    assert grid["source_target"] == 0


def test_a_skipped_chapter_is_never_the_panels_target(grid) -> None:
    """It is deliberately left in the source language, so putting it under a
    heading that says "translation" is a lie the reader cannot detect."""
    assert grid["skipped_is_not_a_target"] == -1
