// Entry point for the browser harness. Kept separate from `harness.ts` so the
// inline guard in index.html has exactly one thing to import, and so the
// install order is readable: the internals go in at `harness.ts` evaluation
// time, before `src/main.ts` is evaluated at all.
import {
  currentScenario, liveChannels, pushToChannels,
  setScenario, setTimer, stopTimer,
} from "./harness.ts";
import { progressAt, scenarios, setBatchStage } from "./fixtures/index.ts";
import { BATCH_STAGES, batchStageAt, failedJob } from "./fixtures/jobs.ts";

const SCENARIO_KEY = "libyx.harness.scenario";

/** The console API. Small on purpose — every method is documented in
 *  dev/README.md, and anything that needs more than one line of explanation
 *  probably belongs in a scenario instead. */
const api = {
  /** Names of every scenario, with its one-line description. */
  scenarios(): Record<string, string> {
    return Object.fromEntries(
      Object.values(scenarios).map(s => [s.name, s.description]),
    );
  },

  /** Which scenario is active. */
  current(): string { return currentScenario().name; },

  /** Switch scenario and reload, so the app re-reads everything from boot.
   *  Pass `{ reload: false }` to swap the answers under a live page instead —
   *  useful for watching one view re-render, misleading for anything that
   *  cached a value at boot. */
  use(name: string, opts: { reload?: boolean } = {}): string {
    const next = scenarios[name];
    if (!next) {
      const known = Object.keys(scenarios).join(", ");
      console.error(`[harness] no scenario "${name}". Known: ${known}`);
      return currentScenario().name;
    }
    stopTimer();
    setScenario(next);
    sessionStorage.setItem(SCENARIO_KEY, name);
    if (opts.reload === false) {
      console.info(`[harness] scenario → ${name} (no reload; boot-time reads keep their old values)`);
      return name;
    }
    location.reload();
    return name;
  },

  /** Push one progress message for chapter N into every open channel. */
  progress(n: number, total = 12): number {
    return pushToChannels(progressAt(n, total));
  },

  /** Push a failure. Defaults to the fixture's provider rate-limit. */
  fail(overrides: Record<string, unknown> = {}): number {
    return pushToChannels({ ...failedJob, ...overrides });
  },

  /** Advance a BATCH run to one station, by name or by index.
   *
   *  Batch is the layout with no chapter tiles: its timeline is driven by the
   *  phase alone, so `progress(n)` — which only ever sends the translating
   *  phase — cannot move it. This sends the phase each station is actually
   *  listening for, and walks the provider's finished-section count with it so
   *  the batch box has something to draw. */
  stage(which: string | number): number {
    const i = typeof which === "number"
      ? which
      : BATCH_STAGES.findIndex(s => s.phase === which);
    if (i < 0 || i >= BATCH_STAGES.length) {
      console.error(
        `[harness] no batch stage "${which}". Known: `
        + BATCH_STAGES.map(s => s.phase).join(", "));
      return 0;
    }
    // The box is polled, not pushed, so the position has to be told to the
    // fixture as well as to the channel — see `batchProgress`.
    setBatchStage(i);
    return pushToChannels(batchStageAt(i));
  },

  /** Walk the whole batch journey, one station every `everyMs`. */
  batch({ everyMs = 900 } = {}): string {
    stopTimer();
    let i = 0;
    const t = setInterval(() => {
      if (i >= BATCH_STAGES.length) { stopTimer(); console.info("[harness] batch finished"); return; }
      api.stage(i);
      i++;
    }, everyMs);
    setTimer(t);
    return `[harness] walking ${BATCH_STAGES.length} batch stations every ${everyMs}ms`;
  },

  /** Pick the scenario's book and press Start, so the RUNNING screen is
   *  reachable without a hand-driven click sequence.
   *
   *  Realtime is the layout this exists for. A batch run is restored at boot
   *  from `get_active_batch_job` (the `running` scenario does exactly that), but
   *  nothing restores a realtime run — it only exists as the consequence of
   *  pressing Start, so reaching `is-runlive` means going through the form.
   *
   *  Two waits, both for real conditions rather than a fixed sleep: the
   *  assessment has to land before the estimate exists, and `get_key_statuses`
   *  arrives after boot, so Start is briefly disabled with "Add an API key" on
   *  a scenario that has every key. */
  async start({ mode = "realtime" as "realtime" | "batch" } = {}): Promise<string> {
    const $ = (id: string) => document.getElementById(id) as HTMLButtonElement | null;
    const pick = $("pick-btn");
    if (!pick) return "[harness] no pick button — is the Translate tab open?";
    // A WALL-CLOCK deadline, not a count of 100ms sleeps. A background or
    // hidden tab clamps `setTimeout` to one second, so counting iterations
    // turned an 8-second wait into 80 and timed the caller out instead.
    const until = async (ok: () => boolean, ms = 8000): Promise<boolean> => {
      const deadline = Date.now() + ms;
      while (Date.now() < deadline) {
        if (ok()) return true;
        await new Promise(r => setTimeout(r, 100));
      }
      return ok();
    };
    pick.click();
    if (!await until(() => !document.getElementById("s-file-ready")?.hidden)) {
      return "[harness] the file dialog answered null — this scenario has no `plugin:dialog|open`";
    }
    (document.getElementById(mode === "batch" ? "mode-batch" : "mode-realtime") as HTMLInputElement)?.click();
    // "Review glossary before translating" is OPT-OUT, so a run with any
    // glossary pass on stops in the editor rather than reaching a progress
    // screen at all. That pause is a different screen with its own states; this
    // helper's whole contract is "get me to a running job", so it takes the
    // other branch and says that it did.
    const review = document.getElementById("review-before-translate-toggle") as HTMLInputElement | null;
    let skippedPause = false;
    if (review && review.checked && !review.disabled) { review.click(); skippedPause = true; }
    if (!await until(() => $("start-btn")?.disabled === false)) {
      const why = $("start-btn")?.title || "unknown";
      return `[harness] Start stayed disabled: ${why}`;
    }
    // Set BEFORE the click, and only because it cannot be set after: submitting
    // a batch calls `startBatchMetaTimer`, which ticks the box once
    // immediately, and a stage still at -1 answers null and hides it for the
    // next thirty seconds. (Thirty is the app's real cadence —
    // `startBatchMetaTimer` re-reads the provider every thirtieth beat — and
    // the harness cannot honestly make a polled surface repaint sooner than the
    // app polls it.)
    if (mode === "batch") setBatchStage(BATCH_STAGES.findIndex(s => s.phase === "batch_submitted"));
    $("start-btn")!.click();
    if (!await until(() => !document.getElementById("s-progress")?.hidden)) {
      const where = ["s-glossary-review", "s-result", "translate-layout"]
        .find(id => !document.getElementById(id)?.hidden) ?? "nowhere recognisable";
      return `[harness] Start did not reach the progress screen — the page is on #${where}`;
    }
    return `[harness] ${mode} run started — drive it with progress(n)`
      + (mode === "batch" ? " or stage(name); the box repaints on the app's 30s poll" : "")
      + (skippedPause ? " (review-before-translating was unticked to get here)" : "");
  },

  /** Walk chapters `from`..`to` at `everyMs`, so cost accumulates on screen at
   *  a watchable speed. Returns immediately; call `stop()` to interrupt. */
  run({ from = 1, to = 12, everyMs = 900 } = {}): string {
    stopTimer();
    let n = from;
    const t = setInterval(() => {
      if (n > to) { stopTimer(); console.info("[harness] run finished"); return; }
      pushToChannels(progressAt(n, to));
      n++;
    }, everyMs);
    setTimer(t);
    return `[harness] running ${from}→${to} every ${everyMs}ms — __libyxHarness.stop() to interrupt`;
  },

  /** Stop a `run()` in progress. */
  stop(): string { stopTimer(); return "[harness] stopped"; },

  /** Back to the boot state of the current scenario. */
  reset(): void {
    stopTimer();
    sessionStorage.removeItem(SCENARIO_KEY);
    location.reload();
  },

  /** How many channels the app currently has open. Zero means no run view is
   *  live, and `progress()` has nowhere to push. */
  channels(): number { return liveChannels.length; },

  help(): string {
    return [
      "__libyxHarness",
      "  .scenarios()          every scenario and what it is",
      "  .current()            the active one",
      "  .use(name)            switch and reload; .use(name,{reload:false}) to swap live",
      "  .progress(n[,total])  push one progress message for chapter n",
      "  .stage(name|index)    advance a BATCH run one station (progress() cannot)",
      "  .batch({everyMs})     walk the whole batch journey",
      "  .start({mode})        pick the book and press Start — the only way to a realtime run",
      "  .fail([overrides])    push a job-failed message",
      "  .run({from,to,everyMs}) walk the chapters so cost accumulates on screen",
      "  .stop()               interrupt a run()",
      "  .reset()              back to the scenario's boot state",
      "  .channels()           how many progress channels are open",
    ].join("\n");
  },
};

// A scenario chosen before a reload has to survive it, or `use()` would reload
// straight back into the default and look broken.
const saved = sessionStorage.getItem(SCENARIO_KEY);
if (saved && scenarios[saved]) setScenario(scenarios[saved]);

(window as unknown as Record<string, unknown>).__libyxHarness = api;

// Announced here rather than at install time: the saved scenario is restored
// just above, so this is the first moment the banner can name the right one.
console.info(
  `%c[harness]%c browser mode — Tauri IPC is served from fixtures.\n` +
  `Scenario: ${currentScenario().name}. Try __libyxHarness.help()`,
  "font-weight:700", "font-weight:400",
);

export type LibyxHarness = typeof api;
