"""The run screen's two new live surfaces must not lie or offer dead controls.

WHAT THIS PROTECTS. The realtime progress screen gained a clickable chapter grid
and an inline reading panel that shows the newest finished chapter. Both read the
same spine (`liveChapters`), and both have a way of being wrong that no type
catches:

1. A tile that OPENS something must have something to open. The live view is
   translate-only (a polish run's two sides are the same language), batch
   publishes no per-chapter spine until it starts applying, an unfinished chapter
   has no file on disk, and a spine from the PREVIOUS book would open the wrong
   text entirely. Each is a separate gate in `gridTileOpenable`; drop any one and
   the click lands on nothing — or worse, on someone else's chapter.

2. The reading panel must not show a SKIPPED chapter. Skipped chapters (cover,
   toc, notes) are deliberately kept in the source language, so presenting one
   under a heading that says "this is the translation" is a lie the reader cannot
   detect: the words are the original's, and they are supposed to be. The live
   dialog's `liveFollowTarget` accepts skipped chapters because it shows both
   columns and labels them; the panel shows one column and must not.

3. The "page came off the press" stamp fires on the pending→done TRANSITION, not
   on the state. A CSS animation keyed on `.done` cannot make that distinction —
   re-assigning an identical className restarts nothing, and a full re-render
   would set every finished tile off at once. `applyGridDom` therefore reads the
   old class before writing the new one, which is precisely the kind of ordering
   a later tidy-up silently reverses.

Behavioural, not a string match: the real functions are sliced out of
`src/main.ts`, transpiled with the repo's own TypeScript and executed against a
minimal element stub — the same pattern as tests/test_batch_mode_gate.py.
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

const srcOpenable = slice("function gridTileOpenable(", "\nfunction decorateGridBox(");
const srcDecorate = slice("function decorateGridBox(", "\nfunction renderChapterGrid(");
const srcApply    = slice("function applyGridDom(", "\n// ── Batch journey");
const srcTarget   = slice("function runReadTarget(", "\nfunction runReadIsPolish(");
// runReadIsPolish + runReadApply in one slice: the eligibility guard is the
// contract being tested and it must be the REAL expression, not a copy of it
// written here — a transcription passes on a version where the guard has been
// narrowed back to translate-only, which is precisely the regression to catch.
const srcApplyPanel = slice("function runReadIsPolish(", "\nfunction runReadPaintHead(");
const srcRebuild  = slice("function liveRebuildChapters(", "\n/** Which chapter");
if (!srcOpenable || !srcDecorate || !srcApply || !srcTarget || !srcApplyPanel || !srcRebuild) {
  console.log(JSON.stringify({ error: "markers not found in src/main.ts" }));
  process.exit(0);
}

// Enough of an element for the three things the sliced code does to one: swap
// its class list, set attributes, and register a one-shot animation listener.
// `className` is a real setter so `classList.contains` after a write agrees with
// it — the exact interaction the just-done detection depends on.
const PRELUDE = `
interface GridBox {
  kind: "step" | "chapter";
  id: string;
  label: string;
  status: "pending" | "running" | "done" | "failed" | "skipped";
  phases?: string[];
  chapterNum?: number;
  omission?: boolean;
  wrongLanguage?: boolean;
  drift?: boolean;
  doneAt?: number;
}
interface LiveChapter {
  index: number; label: string; sid: string;
  state: "done" | "running" | "pending" | "skipped";
}
// Only the fields liveRebuildChapters reads.
interface ProgressEvent {
  chapter_sids?: string[] | null;
  chapter_labels: string[] | null;
  skipped_indices: number[] | null;
  current_chapter: number | null;
}

class El {
  set: Set<string> = new Set();
  attrs: Record<string, string> = {};
  title = "";
  dataset: Record<string, string> = {};
  listeners: string[] = [];
  get className(): string { return [...this.set].join(" "); }
  set className(v: string) { this.set = new Set(v.split(" ").filter(Boolean)); }
  classList = {
    contains: (c: string): boolean => this.set.has(c),
    add: (c: string): void => { this.set.add(c); },
    remove: (c: string): void => { this.set.delete(c); },
    // decorateGridBox marks the tile the reading panel is showing (§1c).
    toggle: (c: string, on: boolean): void => { on ? this.set.add(c) : this.set.delete(c); },
  };
  setAttribute(k: string, v: string): void { this.attrs[k] = v; }
  removeAttribute(k: string): void { delete this.attrs[k]; }
  addEventListener(ev: string): void { this.listeners.push(ev); }
}

let gridJourney = false;
let gridIsPreview = false;
let gridShowChapters = true;
let gridJobKind: "translate" | "polish" = "translate";
let currentJobIsBatch = false;
let runReadIndex = -1;
let runReadKey = "";
let runReadDetail: string | null = null;
const runReadEl: any = { hidden: true };
let runReadResets = 0;
// Everything runReadApply calls once it has DECIDED. Stubbed, because the
// decision is what this tests — the painting and the polling have their own
// reasons to exist and their own failure modes.
function runReadReset(): void { runReadResets++; runReadEl.hidden = true; }
function runReadPaintHead(): void {}
function runReadLoad(): Promise<void> { return Promise.resolve(); }
function runReadStartTimer(): void {}
let liveChapters: LiveChapter[] = [];
// The grid's latched done-set; liveRebuildChapters reads it when an event
// carries no done_indices. Null here = no set ever published = pointer rule.
let doneIndicesCache: any = null;
// §1c/§2a: the reading panel's chosen chapter and source mode.
let runReadPinned: number | null = null;
let runReadIsSource = false;
let gridPreBoxes: GridBox[] = [];
let gridPostBoxes: GridBox[] = [];
let gridChapters: GridBox[] = [];
let gridElement: any = null;
function t(k: string): string { return k; }
function chapterBoxTitle(box: GridBox): string { return box.label || "ch" + box.chapterNum; }
function applyJourneyDom(): void {}
function refreshGlossaryActions(): void {}
let renderCalls = 0;
function renderChapterGrid(): void { renderCalls++; }
function gridBoxClass(box: GridBox): string {
  return \`grid-box grid-box-\${box.kind} \${box.status}\`
    + (gridTileOpenable(box) ? " is-openable" : "");
}
function markTileJustDone(el: any): void {
  el.classList.add("just-done");
  el.addEventListener("animationend");
}
`;

const HARNESS = `
const OUT: any = {};

const chapter = (n: number, status: GridBox["status"]): GridBox =>
  ({ kind: "chapter", id: "ch-" + n, label: "", status, chapterNum: n });

const spine = (n: number): LiveChapter[] =>
  Array.from({ length: n }, (_, i) =>
    ({ index: i, label: "", sid: "s" + i, state: "done" as const }));

// ── 1. gridTileOpenable: every gate, one at a time ────────────────────────
liveChapters = spine(26);
const done = chapter(7, "done");
OUT.openable_baseline = gridTileOpenable(done);

gridJobKind = "polish";      OUT.openable_polish   = gridTileOpenable(done);
gridJobKind = "translate";
currentJobIsBatch = true;    OUT.openable_batch    = gridTileOpenable(done);
currentJobIsBatch = false;
gridIsPreview = true;        OUT.openable_preview  = gridTileOpenable(done);
gridIsPreview = false;
gridJourney = true;          OUT.openable_journey  = gridTileOpenable(done);
gridJourney = false;

OUT.openable_pending = gridTileOpenable(chapter(7, "pending"));
OUT.openable_running = gridTileOpenable(chapter(7, "running"));
OUT.openable_skipped = gridTileOpenable(chapter(7, "skipped"));
OUT.openable_failed  = gridTileOpenable(chapter(7, "failed"));
OUT.openable_step    = gridTileOpenable(
  { kind: "step", id: "done", label: "Done", status: "done" });

// A spine from the previous book is shorter than this book's chapter list — the
// tail must not be clickable, or the click opens the wrong book's chapter.
liveChapters = spine(3);
OUT.openable_beyond_spine = gridTileOpenable(done);
OUT.openable_within_spine = gridTileOpenable(chapter(2, "done"));
liveChapters = [];
OUT.openable_no_spine = gridTileOpenable(done);

// ── 2. decorateGridBox: the button-ness follows the gate both ways ────────
liveChapters = spine(26);
const el = new El();
decorateGridBox(el as any, done);
OUT.deco_open = { role: el.attrs["role"] ?? null, tabindex: el.attrs["tabindex"] ?? null,
                  cls: el.className, title: el.title };
// …and is REMOVED when the same element is later decorated as not-openable.
// (A tile keeping role="button" from a state it has left is a control that
// announces itself to a screen reader and then does nothing.)
gridJobKind = "polish";
decorateGridBox(el as any, done);
OUT.deco_closed = { role: el.attrs["role"] ?? null, tabindex: el.attrs["tabindex"] ?? null,
                    cls: el.className };
gridJobKind = "translate";

// ── 3. applyGridDom: the stamp fires on the transition only ───────────────
const mkTile = (status: GridBox["status"]) => {
  const e = new El();
  e.className = "grid-box grid-box-chapter " + status;
  return e;
};
gridPreBoxes = []; gridPostBoxes = [];

// pending → done: stamped.
let tile = mkTile("pending");
gridChapters = [chapter(1, "done")];
gridElement = { children: [tile] };
applyGridDom();
OUT.stamp_on_transition = tile.classList.contains("just-done");

// done → done (an ordinary repaint of a finished tile): NOT stamped.
tile = mkTile("done");
gridChapters = [chapter(1, "done")];
gridElement = { children: [tile] };
applyGridDom();
OUT.stamp_on_repaint = tile.classList.contains("just-done");

// running → done: stamped (the common case — a chapter finishing).
tile = mkTile("running");
gridChapters = [chapter(1, "done")];
gridElement = { children: [tile] };
applyGridDom();
OUT.stamp_from_running = tile.classList.contains("just-done");
OUT.stamp_listener = tile.listeners.join(",");

// A step pill reaching done is not a page coming off a press.
const pill = new El();
pill.className = "grid-box grid-box-step running";
gridChapters = [];
gridPostBoxes = [{ kind: "step", id: "done", label: "Done", status: "done" }];
gridElement = { children: [pill] };
applyGridDom();
OUT.stamp_on_step = pill.classList.contains("just-done");
gridPostBoxes = [];

// A count mismatch rebuilds instead of pairing box N with element M.
renderCalls = 0;
gridChapters = [chapter(1, "done"), chapter(2, "done")];
gridElement = { children: [mkTile("done")] };
applyGridDom();
OUT.rebuilt_on_mismatch = renderCalls;

// ── 4. runReadTarget: newest DONE, never a skipped chapter ────────────────
const st = (...states: LiveChapter["state"][]): LiveChapter[] =>
  states.map((s, i) => ({ index: i, label: "", sid: "s" + i, state: s }));

liveChapters = st("done", "done", "running", "pending");
OUT.target_newest_done = runReadTarget();

// The tail is apparatus kept in the source language; the newest READABLE
// translation is chapter 2 (index 1), not the skipped chapter after it.
liveChapters = st("done", "done", "skipped", "running");
OUT.target_skips_skipped = runReadTarget();

liveChapters = st("skipped", "running", "pending");
OUT.target_none_yet = runReadTarget();

liveChapters = [];
OUT.target_empty = runReadTarget();

// ── 5. Which runs get a panel — the REAL runReadApply ─────────────────────
const EVT: ProgressEvent = {
  chapter_sids: ["s0", "s1", "s2"],
  chapter_labels: ["A", "B", "C"],
  skipped_indices: [],
  current_chapter: 3,
};
// "Did the panel appear?" — the observable the guard controls.
const shown = (evt: ProgressEvent = EVT): boolean => {
  runReadEl.hidden = true;
  liveChapters = [];
  runReadIndex = -1;
  runReadApply(evt);
  return !runReadEl.hidden;
};

gridShowChapters = true; currentJobIsBatch = false; gridJourney = false;
gridJobKind = "translate"; OUT.elig_translate = shown();
gridJobKind = "polish";    OUT.elig_polish    = shown();
currentJobIsBatch = true;  OUT.elig_batch     = shown();
currentJobIsBatch = false;
// Both previews reach the run screen with showChapters false — the translate
// preview and the polish preview's three-step stepper.
gridShowChapters = false;  OUT.elig_preview   = shown();
gridShowChapters = true;
// A run that has published no spine yet: eligible, but with nothing to address.
gridJobKind = "translate";
OUT.elig_no_spine = shown({ chapter_sids: null, chapter_labels: null,
                            skipped_indices: null, current_chapter: 0 });

OUT.isPolish_polish = (gridJobKind = "polish", runReadIsPolish());
OUT.isPolish_translate = (gridJobKind = "translate", runReadIsPolish());

console.log(JSON.stringify(OUT));
`;

const out = ts.transpileModule(
  [PRELUDE, srcOpenable, srcDecorate, srcApply, srcRebuild, srcTarget,
   srcApplyPanel, HARNESS].join("\n"), {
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
def surf(tmp_path_factory) -> dict:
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


# ── 1. The tile only opens what exists ──────────────────────────────────────

def test_a_finished_chapter_on_a_realtime_translate_is_clickable(surf) -> None:
    """The whole point of the feature — assert it before asserting the gates,
    so a gate widened into "never openable" fails here rather than passing
    every negative test below."""
    assert surf["openable_baseline"] is True


def test_polish_and_batch_offer_no_tile_click(surf) -> None:
    """Both are gates the live view itself has: polish's two sides are the same
    language, and batch has no per-chapter spine until it starts applying."""
    assert surf["openable_polish"] is False
    assert surf["openable_batch"] is False


def test_preview_and_journey_offer_no_tile_click(surf) -> None:
    assert surf["openable_preview"] is False
    assert surf["openable_journey"] is False


def test_an_unfinished_chapter_is_not_clickable(surf) -> None:
    """No file on disk yet. A click would open two empty columns and read as a
    broken feature rather than as a chapter that hasn't happened."""
    assert surf["openable_pending"] is False
    assert surf["openable_running"] is False


def test_skipped_and_failed_tiles_are_not_clickable(surf) -> None:
    assert surf["openable_skipped"] is False
    assert surf["openable_failed"] is False


def test_step_pills_are_never_tiles(surf) -> None:
    assert surf["openable_step"] is False


def test_a_stale_spine_cannot_open_another_books_chapter(surf) -> None:
    """initJobProgress clears `liveChapters` for exactly this reason. If it ever
    stops doing so, this is the assertion that catches it: chapter 7 of the new
    book indexing into a 3-chapter spine left behind by the last one."""
    assert surf["openable_beyond_spine"] is False
    assert surf["openable_within_spine"] is True
    assert surf["openable_no_spine"] is False


# ── 2. The affordance is applied and, crucially, withdrawn ──────────────────

def test_an_openable_tile_is_announced_as_a_button(surf) -> None:
    got = surf["deco_open"]
    assert got["role"] == "button"
    assert got["tabindex"] == "0"
    assert "is-openable" in got["cls"]
    assert "job.read.openChapter" in got["title"]


def test_a_tile_that_stops_being_openable_stops_being_a_button(surf) -> None:
    """Re-decoration must clear what it set. A leftover role="button" is a
    control a screen reader offers and nothing answers."""
    got = surf["deco_closed"]
    assert got["role"] is None
    assert got["tabindex"] is None
    assert "is-openable" not in got["cls"]


# ── 3. The stamp marks an event, not a state ────────────────────────────────

def test_a_chapter_arriving_is_stamped(surf) -> None:
    assert surf["stamp_on_transition"] is True
    assert surf["stamp_from_running"] is True
    assert surf["stamp_listener"] == "animationend", (
        "the one-shot class is never removed — every finished tile would keep "
        "it and the animation would replay on the next reflow"
    )


def test_repainting_a_finished_tile_does_not_re_stamp(surf) -> None:
    """applyGridDom runs on every progress event. If the stamp keyed on the
    state rather than the transition, all 26 tiles would jump every tick."""
    assert surf["stamp_on_repaint"] is False


def test_step_pills_are_not_stamped(surf) -> None:
    assert surf["stamp_on_step"] is False


def test_a_count_mismatch_still_rebuilds(surf) -> None:
    """The pre-existing guard: pairing box N with element M silently mislabels
    the whole grid. Asserted here because the stamp logic sits right on top of
    the early return that does it."""
    assert surf["rebuilt_on_mismatch"] == 1


# ── 4. The reading panel shows a translation, or nothing ────────────────────

def test_the_panel_follows_the_newest_finished_chapter(surf) -> None:
    assert surf["target_newest_done"] == 1


def test_the_panel_never_shows_a_skipped_chapter(surf) -> None:
    """A skipped chapter is deliberately kept in the SOURCE language. Under a
    heading that says "the translation", its untranslated words are a claim the
    reader has no way to check."""
    assert surf["target_skips_skipped"] == 1, (
        "the panel selected a chapter that was never translated — it would "
        "present the original text as the translation"
    )


def test_the_panel_reports_nothing_to_show_before_the_first_chapter(surf) -> None:
    assert surf["target_none_yet"] == -1
    assert surf["target_empty"] == -1


# ── 5. Which runs get a panel at all ────────────────────────────────────────

def test_both_realtime_kinds_get_the_panel(surf) -> None:
    """Translate shows the finished chapter; polish shows what the pass changed
    in it. Different files, different words, same surface."""
    assert surf["elig_translate"] is True
    assert surf["elig_polish"] is True


def test_batch_gets_no_panel(surf) -> None:
    """A batch run has the journey timeline in that column, and publishes no
    per-chapter spine until it starts applying."""
    assert surf["elig_batch"] is False


def test_neither_preview_gets_a_panel(surf) -> None:
    """`gridShowChapters` is false for both — the translate preview and the
    polish preview's little stepper. Gating on it rather than on a hand-listed
    set of screens is what stops the next preview-shaped screen from inheriting
    a panel nobody meant it to have."""
    assert surf["elig_preview"] is False


def test_the_polish_branch_is_keyed_on_the_job_kind(surf) -> None:
    assert surf["isPolish_polish"] is True
    assert surf["isPolish_translate"] is False


def test_a_run_with_no_spine_yet_shows_no_panel(surf) -> None:
    """Eligible but unaddressable. A recover run, or any job before its first
    spine write, must not get a panel promising a chapter that is not coming."""
    assert surf["elig_no_spine"] is False


# ── 4. "Watch it translate" must not open on nothing ────────────────────────
#
# The button was gated on `jobKind !== "translate"` alone, so a batch run
# offered it from the first tick — while the work sits with the provider and
# not one chapter pair exists on disk. Reported from the app: a run 87% done on
# OpenAI's side, with the button right there.
#
# The gate is `liveSpinePublished`, latched from `chapter_sids` on the progress
# channel, because that is the same evidence the view acts on:
# `liveRebuildChapters` returns false until the spine arrives, and a batch job
# publishes it only when it starts applying results. A list of phase names would
# say the same thing today and quietly stop being true the next time a phase is
# added.

def test_the_live_button_waits_for_the_spine_on_a_batch_run():
    src = (Path(__file__).resolve().parent.parent / "src/main.ts").read_text(
        encoding="utf-8")
    # The gate gained a clause when the button became batch-only (§4a): on a
    # realtime run the reading panel's own "Open full view →" opens the same
    # dialog, so the footer button was the same call twice. What must not
    # change is that a batch run does not offer it until chapters exist.
    assert "!currentJobIsBatch || !liveSpinePublished" in src, (
        "the live-view button no longer waits for the run to publish chapters"
    )


def test_the_spine_latch_is_set_from_the_progress_channel_and_reset_per_job():
    src = (Path(__file__).resolve().parent.parent / "src/main.ts").read_text(
        encoding="utf-8")
    assert "if (evt.chapter_sids && evt.chapter_sids.length > 0) liveSpinePublished = true;" in src
    assert "liveSpinePublished = false;         // this job has published no chapters yet" in src, (
        "without the per-job reset the button stays offered from the previous run"
    )


def test_the_button_is_not_simply_hidden_for_batch():
    """From "Applying" onward a batch run's chapters land one at a time exactly
    as a realtime run's do, and reading the book as it comes back is the only
    thing there is to do on that half of the run."""
    src = (Path(__file__).resolve().parent.parent / "src/main.ts").read_text(
        encoding="utf-8")
    gate = src[src.index("if (liveViewBtn) {"):]
    gate = gate[: gate.index("\n      }")]
    assert "liveSpinePublished" in gate
    assert "currentJobIsBatch;" not in gate, "batch is refused outright"
