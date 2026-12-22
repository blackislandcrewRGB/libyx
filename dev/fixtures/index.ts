// Scenario registry for the browser harness.
//
// A scenario is a whole world: what every command answers, plus the durable UI
// flags that decide which sections are folded. Switch between them with
// `window.__libyxHarness.use("<name>")`.
import type { EpubStats, KeyStatusesResult, Scenario } from "./types.ts";
import {
  activeRun, coverDataUrl, emptyLibrary, legacyEurBook, mostlyFailedBooks,
  runningShelf, threeHundredBooks, twelveBooks,
} from "./library.ts";
import {
  batchProgress, completedBookDetails, completedJob, failedBookDetails,
  failedJob, runningJob,
} from "./jobs.ts";
import { emptyGlossaryDoc, glossaryDoc } from "./glossary.ts";
import {
  scorecardBig, scorecardError, scorecardGreen, scorecardLong, scorecardYellow,
} from "./assess.ts";
import { kindOverrides, proofBook, tidyReceipt } from "./proof.ts";
import {
  bigStats, emptyStats, failedHeavyStats, longTitleStats, oneBookStats, stats,
} from "./stats.ts";

export * from "./types.ts";
export { progressAt, chapterLabels } from "./jobs.ts";

/** The fifteen Stats sections, whose fold flags are written as
 *  `statsFold.<id>` (`main.ts:29304`, `29313`). Folding all of them is one of
 *  the two states the brief asks a scenario to exercise. */
const STATS_SECTIONS = [
  "over_time", "cost_by_model", "polish_cost_by_model", "by_model",
  "by_provider", "by_language", "by_mode", "by_intensity",
  "time_by_mode", "polish_time_by_mode",
  "estimate_error", "polish_estimate_error", "cost_range",
  "translate_quality", "polish_quality",
];

const foldAllStats = (): Record<string, boolean> =>
  Object.fromEntries(STATS_SECTIONS.map(id => [`statsFold.${id}`, true]));

/** The gates a returning user has already passed. Without these every scenario
 *  boots into the terms dialog and you never reach the app. */
const seenGates: Record<string, boolean> = {
  termsAcceptedV1: true,
  whatsNewV1Seen: true,
  libraryIntroSeen: true,
  geminiFreeTierNoticeSeen: true,
  compareKeysSeen: true,
  proofKeysSeen: true,
};

/** Which batch station the run has reached, for `get_batch_progress`.
 *
 *  Mutable module state rather than a scenario field, because it is the one
 *  answer that has to MOVE while the page is live: the batch box is repainted
 *  by a POLL, not by a progress event, so a static answer draws a run that is
 *  permanently at the same percentage.
 *
 *  It holds the station rather than a section count so that one variable
 *  answers both of the box's questions — how far along, and whether the
 *  provider is still holding the book at all. Derived separately, the two could
 *  say "12 of 12 complete" inside a box that is still open because nothing had
 *  told it the run had moved on.
 *
 *  Reset whenever a scenario is (re)selected — a position left over from the
 *  last visit would open the box mid-run on a run that has sent nothing. */
let batchStage = -1;
/** Whether `proof-tidy`'s book has been through the structure pass. */
let tidied = false;
export function setBatchStage(i: number): void { batchStage = i; }
export function currentBatchStage(): number { return batchStage; }

/** The dialog answers a run needs before it can start.
 *
 *  Both file dialogs return null in the base harness, which is the honest
 *  default ("the user cancelled") and is why the configuration screen was
 *  unreachable for two sessions. A scenario that is FOR the configuration or
 *  running screens has to answer them, and answering them is enough: the pick
 *  path is ordinary app code from there on (`acceptEpubPath`), and the assess
 *  fixture supplies the book. */
const runnableDialogs: Scenario["commands"] = {
  "plugin:dialog|open": "/Users/you/Books/The Quiet Hours.epub",
  "plugin:dialog|save": "/Users/you/Books/The Quiet Hours (Swedish).epub",
  start_translation: "job-rt-1",
  start_batch_translation: "job-bt-1",
  subscribe_progress: null,
  // Both reads `acceptEpubPath` fires. They were left unfixtured on the theory
  // that `Promise.allSettled` would treat the resulting null as "unknown" and
  // fall back to summing the assessed chapters. It does not: the promise is
  // FULFILLED with null, so `currentEpubStats.chapter_count` on the next line
  // throws, and the pick ends there — an unhandled rejection on every drop, in
  // the middle of the one function every new book goes through. `invoke` is
  // typed `EpubStats`, not `EpubStats | null`, so null was never an answer the
  // command could give; only the harness could.
  //
  // The counts are the assess fixture's twelve chapters summed, so the two
  // cannot quote different books at each other.
  read_epub_language: "English",
  read_epub_stats: { chapter_count: 12, total_chapter_chars: 279_849 } satisfies EpubStats,
};

/** What `get_key_statuses` answers: the map INSIDE `statuses`, never the map.
 *
 *  Every reader takes `res.statuses` (`main.ts` boot, `refreshKeyStatuses`, the
 *  tab painter). This fixture answered the bare map, so `keyStatuses` was
 *  assigned `undefined` in every scenario — and the first `keyStatuses[provider]`
 *  after a file pick threw inside `updateStartBtnState`. The throw landed as an
 *  unhandled rejection partway through `acceptEpubPath`, so `read_epub_stats`
 *  and the assess call never fired: Start stayed disabled, the commit bar stayed
 *  blank, and nothing on screen said why. Every runnable scenario, every pick,
 *  from the day D-586 gave the command a wrapper.
 *
 *  Typed now, which is the actual fix — the comment on the map below already
 *  said "there is no interface for `tsc` to check against", and the shape one
 *  level up was the part that mattered. `unreadable` is a REASON or null, not a
 *  boolean: null is "the store read fine".
 */
const keyStatuses = (set: Record<string, boolean>): KeyStatusesResult =>
  ({ statuses: set, unreadable: null });

/** What `translate-custom` has saved for the user's own endpoint, in the store's
 *  snake_case. `save_custom_endpoint` writes here, so the next
 *  `get_custom_endpoint` reads the change back — the round trip the Translate
 *  page's advanced section (D-695) saves through. Lives as long as the page. */
let customEndpointStore: Record<string, string> = {
  base_url: "https://gateway.example/v1", mode: "cloud",
  timeout_s: "", parallel: "2", max_blocks: "", retries: "", min_wait_s: "", stream: "on",
  // D-697: a long answer with the wait left on Automatic, so the section's
  // warning line is on screen from the start.
  max_tokens: "64000", reasoning: "high",
};

/** What `translate-custom`'s model log holds (D-698): the three shapes the
 *  pop-up has to draw — a normal answer, one that thought through its whole
 *  limit and wrote nothing, and a provider error with its message. Stamped a
 *  few seconds before each read, so a run started with `.start()` counts them
 *  as its own — the pop-up hides rows older than the run. */
function sampleExchangeRows(): Record<string, unknown>[] {
  const now = Date.now() / 1000;
  const base = { model: "custom/qwen/qwen3.8-max-0902", thinking: "high", prompt_chars: 17381 };
  return [
    { ...base, ts: now - 3, caller: "_call_json_schema", attempt: 1, max_tokens: 12000,
      seconds: 41.2, outcome: "answered", finish_reason: "stop", prompt_tokens: 38211,
      completion_tokens: 5120, reasoning_tokens: 3904, answer_chars: 4410 },
    { ...base, ts: now - 2, caller: "_request_translations", attempt: 1, max_tokens: 12000,
      seconds: 262.1, outcome: "answered", finish_reason: "length", prompt_tokens: 4193,
      completion_tokens: 12000, reasoning_tokens: 12000, answer_chars: 0 },
    { ...base, ts: now - 1, caller: "_request_translations", attempt: 2, max_tokens: 64000,
      seconds: 30.4, outcome: "error", error: "ServiceUnavailableError", status: 503,
      message: "litellm.ServiceUnavailableError: OpenAIException - upstream connect error or disconnect/reset before headers" },
  ];
}

/** Commands every scenario answers the same way. A scenario's own `commands`
 *  are merged over this. */
const commonCommands: Scenario["commands"] = {
  ensure_gemini_tier: null,
  get_gemini_tier: null,
  get_custom_endpoint: null,
  // Keyed on the KEYCHAIN ACCOUNT names, which is what the real command
  // returns (`keychain::PROVIDERS`) — and Google's account is "gemini", not
  // "google". This fixture said "google" from the day it was written, so the
  // app read "no Gemini key", greyed the Google tab in every scenario and
  // refused to start any run on a Gemini model. Nothing caught it: the command
  // answers a map, so there is no interface for `tsc` to check a key name
  // against. `FAMILY_TO_PROVIDER` is where the app does the same translation.
  get_key_statuses: keyStatuses({
    anthropic: true, openai: true, gemini: true,
    deepseek: false, mistral: false, openrouter: false, custom: false,
  }),
  get_account_balance: null,
  get_manual_balance: null,
  get_finalized_batches: [],
  get_interrupted_jobs: [],
  // Polled by every batch run, so it belongs to every scenario rather than to
  // the one that boots into a batch: without it the box hid itself on each
  // poll, and the hours the provider holds the book — the whole reason the
  // batch layout exists — had no surface in the harness at all. The answer is
  // null until a batch is actually in flight, which is what the real command
  // returns for a job with no row at the provider.
  get_batch_progress: () => batchProgress(currentBatchStage()),
  list_active_runs: [],
  get_active_batch_job: null,
  get_active_glossary_chain: null,
  set_quit_prompt: null,
  calibre_books: [],
  fetch_news: [],
  // Provider status. Shaped exactly as `provider_status.rs` forwards it, and
  // deliberately not all-green: the interesting rows are the ones the real
  // world produces — a vendor with one component covering both modes
  // (anthropic), one with no batch path at all (openrouter), and Google, which
  // publishes nothing a program can read.
  fetch_provider_status: {
    generated_at: new Date(Date.now() - 4 * 60_000).toISOString(),
    from_cache: false,
    fetched_at: Date.now() / 1000,
    providers: [
      ["anthropic", { checked_at: "", source: "https://status.claude.com",
                      realtime: "operational", batch: "operational", combined: true }],
      ["gemini", { checked_at: "", source: "https://aistudio.google.com/status",
                   realtime: "unknown", batch: "unknown", readable: false }],
      ["openai", { checked_at: "", source: "https://status.openai.com",
                   realtime: "operational", batch: "outage" }],
      ["openrouter", { checked_at: "", source: "https://status.openrouter.ai",
                       realtime: "degraded", batch: null }],
    ],
  },
  // `pile` answers a RESULT ENVELOPE, not a list: main.ts:27094 reads
  // `result.ok` and falls into the error branch for anything falsy. Answering
  // a bare array made every scenario render "unknown error" in the Collect
  // view — including first-run, on a view that had done nothing.
  pile: { ok: true, pile: [] },
  get_book_cover: (args: Record<string, unknown>) =>
    String(args.epubId ?? "").includes("nocover") ? null : coverDataUrl,
  // Returned as a JSON string, exactly as the real command does.
  get_glossary: () => JSON.stringify(glossaryDoc),
  get_preview_glossary: () => JSON.stringify(glossaryDoc),
  ui_pref_get_num: null,
  // Send to e-reader: the LAN listener lives in Rust and cannot run here, so
  // the fixture answers what it would — an address, then "waiting". The
  // Settings switch itself is a flag (`sendToEreaderEnabled`), which the
  // `library` scenario turns on so the pane shows the button.
  kepub_convert: (args: Record<string, unknown>) =>
    String(args.epubPath ?? "").replace(/\.epub$/i, ".kepub.epub"),
  start_ereader_send: (args: Record<string, unknown>) => ({
    url: "http://192.168.1.23:8123",
    port: 8123,
    filename: String(args.path ?? "").split("/").pop() ?? "book.epub",
    size_bytes: 1_842_307,
  }),
  stop_ereader_send: null,
  ereader_send_status: { active: true, fetched: false, fetch_count: 0,
                         url: "http://192.168.1.23:8123", filename: "book.epub" },
  "plugin:app|version": "0.3.6-harness",
  "plugin:event|listen": 0,
  // The updater probes on boot. Answering null is "no update available",
  // which is the quiet case and keeps the console clean.
  "plugin:updater|check": null,
};

export const scenarios: Record<string, Scenario> = {
  /** Nothing has ever been done. No books, no stats, and — the point of this
   *  one — no flag has ever been written, so every section sits at its own
   *  default rather than at a remembered state. */
  "first-run": {
    name: "first-run",
    description: "Empty library, empty stats, and no UI flag ever written.",
    // Deliberately NO `flags` key. Everything falls through to null, which is
    // what `ui_flag_get` answers for a name it has never seen. That includes
    // the terms gate, so this scenario boots into the terms dialog — which is
    // the honest first-run experience and worth being able to look at.
    commands: {
      ...commonCommands,
      list_library: emptyLibrary,
      get_stats: emptyStats,
      get_job_status: null,
      assess_book: scorecardGreen,
      assess_epub: scorecardGreen,
    },
  },

  /** The ordinary working state: a shelf with twelve books, real numbers in
   *  Stats, nothing running. */
  library: {
    name: "library",
    description: "Twelve books, populated stats, no job running.",
    flags: { ...seenGates, sendToEreaderEnabled: true },
    commands: {
      ...commonCommands,
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** Proof & Fix on a book never run, with the structure pass wired. Open the
   *  "draft" book in the library, switch to Structure, and press the first
   *  card. The pass answers after two seconds; DeepSeek has no key, so its
   *  rows show the locked state. */
  "proof-tidy": {
    name: "proof-tidy",
    description: "Proof & Fix with the AI structure pass: model and chapter picker.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      get_polish_comparison: () => proofBook(tidied),
      edit_source: (args: Record<string, unknown>) => {
        if (String(args.opsJson ?? "").includes("undo_structure")) tidied = false;
        for (const op of (JSON.parse(String(args.opsJson ?? "{}")).ops ?? []) as Array<Record<string, string>>) {
          if (op.op === "set_kind") kindOverrides.set(op.was, op.kind);
        }
        return { ...proofBook(tidied), edit_applied: 1, edit_failed: 0, edit_detail: [] };
      },
      structure_pass: (args: Record<string, unknown>) => new Promise((resolve) => {
        const channel = args.channel as { onmessage?: (t: unknown) => void } | undefined;
        let done = 0;
        const total = 8;
        const step = setInterval(() => {
          done += 1;
          channel?.onmessage?.({ phase: "reading", done, total });
          if (done >= total) {
            clearInterval(step);
            tidied = true;
            resolve({ ...proofBook(true), structure: tidyReceipt });
          }
        }, 250);
      }),
    },
  },

  /** Same data, every foldable section closed. This is where layout actually
   *  breaks: an all-expanded default hides every collapsed-state bug. */
  collapsed: {
    name: "collapsed",
    description: "Twelve books and full stats, with every foldable section closed.",
    flags: {
      ...seenGates,
      ...foldAllStats(),
      compareQualityCollapsed: true,
      balanceStripVisible: false,
      libraryShelfView: false,
    },
    commands: {
      ...commonCommands,
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** A run in flight: six of twelve chapters, three at once. Drive it further
   *  with `__libyxHarness.progress(n)` or `__libyxHarness.run()`. */
  running: {
    name: "running",
    description: "A translate job mid-run, chapter 6 of 12, concurrency 3.",
    flags: { ...seenGates },
    // A restored batch already has a row at the provider — that is what
    // `get_active_batch_job` answering means — so the box has something to
    // report from the first poll rather than after the next thirty seconds.
    batchStage: 7,
    commands: {
      ...commonCommands,
      // The book this scenario is RUNNING, with the status that says so. It
      // answered `list_active_runs` for bk-01 while bk-01 stayed `completed`,
      // and the card's progress line needs both — so the one row the scenario
      // exists to show had never rendered.
      list_library: runningShelf,
      get_stats: stats,
      get_job_status: runningJob,
      get_recent_job_id: runningJob.job_id,
      // Boot only subscribes to a channel if it believes a run survived the
      // last close (`restoreActiveBatchUI`, main.ts:18467). Without this row
      // the harness has nowhere to push progress into, and `progress()` warns
      // that no channel is open — which is correct, and useless.
      get_active_batch_job: {
        epub_id: "bk-01",
        job_id: runningJob.job_id,
        // Must match `batchProgress`'s provider — the box names one and the
        // boot restore the other, and a disagreement reads as a bug in the app.
        provider: "openai",
        // Relative to now, not a fixed epoch: the batch box and the prep box
        // both render an ELAPSED time from it, and a frozen timestamp made a
        // fresh run report that the provider had held the book for 87 hours.
        submitted_at: Math.floor(Date.now() / 1000) - 40 * 60,
        output_path: null,
        kind: "translate",
      },
      list_active_runs: [{
        job_id: runningJob.job_id,
        epub_id: "bk-01",
        title: "The Quiet Hours",
        job_kind: "translate",
        batch: true,
        phase: runningJob.phase,
        phase_label: runningJob.phase_label,
        phase_label_key: runningJob.phase_label_key ?? null,
        current_chapter: runningJob.current_chapter,
        total_chapters: runningJob.total_chapters,
        percent: 50,
        cost_usd: runningJob.cost_usd,
        started_at: Math.floor(Date.now() / 1000) - 40 * 60,
        target_language: "Swedish",
        model: "claude-sonnet-5",
      }],
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** A finished run, with the output path and final cost the result screen
   *  reads. */
  completed: {
    name: "completed",
    description: "A finished job with its output path, cost and chapter states.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: completedJob,
      get_recent_job_id: completedJob.job_id,
      subscribe_progress: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** A provider refusal seven chapters in, with the paid chapters intact. */
  failed: {
    name: "failed",
    description: "A job stopped by a provider rate-limit, mid-book.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: failedJob,
      get_recent_job_id: failedJob.job_id,
      subscribe_progress: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** A book with nothing to say for itself: no glossary, and an assess call
   *  that could not read the file. The error paths, in one place. */
  broken: {
    name: "broken",
    description: "Unreadable EPUB and an empty glossary — the error paths.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      get_glossary: () => JSON.stringify(emptyGlossaryDoc),
      get_preview_glossary: () => JSON.stringify(emptyGlossaryDoc),
      assess_book: scorecardError,
      assess_epub: scorecardError,
    },
  },

  // ── Stats-specific states ─────────────────────────────────────────────────
  //
  // A read-only view tested only with pleasant data is untested. These six
  // share `library`'s world and differ only in what `get_stats` answers (and,
  // for the failed shelf, what `list_library` does), so each costs one object.
  // Specified in docs/investigations/stats-redesign.md §0.3.

  /** The empty state on its own, without the terms and onboarding dialogs
   *  `first-run` boots into over it. */
  "stats-empty": {
    name: "stats-empty",
    description: "Nothing translated yet, gates already passed — the bare empty state.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: emptyLibrary,
      get_stats: emptyStats,
      get_job_status: null,
      assess_book: scorecardGreen,
      assess_epub: scorecardGreen,
    },
  },

  /** One book, ever: one row per section, one column on the chart, and the
   *  cheapest book is the priciest book. */
  "stats-one": {
    name: "stats-one",
    description: "A single translated book — every distribution is one row.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: twelveBooks.slice(0, 1),
      get_stats: oneBookStats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** A hundred books, a five-figure bill, thirty models, a billion tokens. */
  "stats-big": {
    name: "stats-big",
    description: "100 books and $12 345.67 — digit width, capped lists, 14 months.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: twelveBooks,
      get_stats: bigStats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** Every label at its longest. */
  "stats-long": {
    name: "stats-long",
    description: "A 200-character book title, an unnameable model id, the widest language label.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: twelveBooks,
      get_stats: longTitleStats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** Twelve books on the shelf, nine of them gone wrong — and a Stats view that
   *  can only count the two that finished. */
  "stats-failed": {
    name: "stats-failed",
    description: "A mostly-failed shelf; Stats sees two books, caching in the red, a quote 140 % under.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: mostlyFailedBooks,
      get_stats: failedHeavyStats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  // ── Library-specific states ───────────────────────────────────────────────
  //
  // The view is a COLLECTION, so its states are sizes as much as they are
  // shapes: it has to hold at zero, at twelve and at three hundred, and the
  // only one of those the harness could reach was twelve. Specified in
  // docs/investigations/library-redesign.md §0.5.

  /** Nothing on the shelf, and no dialog over it. `stats-empty` answers the
   *  same world; this one is named for the view whose empty state is being
   *  looked at, so a shot list reads honestly. */
  "library-empty": {
    name: "library-empty",
    description: "No books at all — the Library's empty state, with the gates already passed.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: emptyLibrary,
      get_stats: emptyStats,
      get_job_status: null,
      assess_book: scorecardGreen,
      assess_epub: scorecardGreen,
    },
  },

  /** Three hundred books. The size the view has to survive: 24 months of
   *  headings, every status, the eleven-chip maximum, 15 % without a jacket,
   *  a 123-character title and one 44-character word. */
  "library-big": {
    name: "library-big",
    description: "300 books — the scale case: months, statuses, long titles, missing jackets.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: [legacyEurBook, ...threeHundredBooks],
      get_stats: bigStats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** A realtime run in flight, and the shelf knowing it: the progress bar, the
   *  elapsed/spent line and "Show run" all need a book whose status is
   *  `in_progress` AND a matching active-runs row. */
  "library-running": {
    name: "library-running",
    description: "One book mid-run — the progress line, live, on the shelf and in the pane.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: runningShelf,
      list_active_runs: activeRun(false),
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** The same, as a BATCH: no numerator, so the bar is indeterminate and the
   *  chip reads "Batch running" instead of "In progress". */
  "library-batch": {
    name: "library-batch",
    description: "A batch the provider is holding — indeterminate bar, no percentage.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: runningShelf,
      list_active_runs: activeRun(true),
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** A shelf that takes two and a half seconds to arrive.
   *
   *  The only way to see what the view looks like between the click and the
   *  paint, which is a state the app had no answer for at all until this
   *  change: `list_library` reads three JSON files per book, and every fixture
   *  answers in the same tick, so the placeholders could not be photographed
   *  and the dimmed reload could not be seen. */
  "library-slow": {
    name: "library-slow",
    description: "The shelf, two and a half seconds late — the loading state, photographable.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: () => new Promise(resolve => setTimeout(() => resolve(twelveBooks), 6000)),
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** Jackets that take their time. Every cover answers after 0.8–2 s, which is
   *  the only way to photograph the between-state — and the only way to see a
   *  lazy sweep actually working rather than merely not crashing. */
  "library-slow-covers": {
    name: "library-slow-covers",
    description: "Covers that arrive after a second or two — the loading state, photographable.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: [legacyEurBook, ...threeHundredBooks],
      get_stats: bigStats,
      get_book_cover: (args: Record<string, unknown>) => {
        const id = String(args.epubId ?? "");
        if (id.includes("nocover")) return null;
        // A spread, not a constant: covers arriving in one wave is the one
        // thing a real disk never does.
        const ms = 800 + (id.charCodeAt(id.length - 1) % 12) * 100;
        return new Promise(resolve => setTimeout(() => resolve(coverDataUrl), ms));
      },
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  // ── Translate-specific states ─────────────────────────────────────────────
  //
  // The configuration screen and the realtime running screen were both
  // unreachable until these existed: the first needs a file dialog that
  // answers, the second needs that plus a save dialog and a start command, and
  // then the ordinary app code does the rest. Specified in
  // docs/investigations/translate-redesign.md §0.4.

  /** A book in hand, ready to commit. The state every money surface on the view
   *  is written for, and the one the harness could not reach. */
  "translate-ready": {
    name: "translate-ready",
    description: "A book picked and assessed — the commit screen with real figures.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      ...runnableDialogs,
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
      // This is the scenario a run is STARTED from, so it is the one that has
      // to answer the command the end-of-run debrief reads. Without it the
      // completed screen is three lines and a path — which is exactly how it
      // was read as a defect.
      get_book_details: completedBookDetails,
    },
  },

  /** The commit screen with "Review glossary before translating" left on, so
   *  Start stops in the glossary editor instead of reaching a run. The glossary
   *  job registers the book under a NEW epub_id, and the editor's Translate
   *  resumes by that id — a second assessment of the same book, by id this
   *  time, which once wiped the chapter selection (see
   *  docs/CHAPTER_SELECTION_LOST_INVESTIGATION.md). Finish the glossary job from
   *  the console with `fail({status: "complete", error: null, error_key: null,
   *  job_id: "job-gl-1", epub_id: "bk-review"})`.
   *
   *  The save dialog answers after 800 ms, not at once: the real one waits for
   *  a person, and the assessment landing WHILE it is open is the whole bug. An
   *  instant answer would let the payload go out first and hide it. */
  "translate-review": {
    name: "translate-review",
    description: "Start pauses in the glossary editor; its Translate resumes by epub_id.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      ...runnableDialogs,
      "plugin:dialog|save": () => new Promise(resolve => setTimeout(
        () => resolve("/Users/you/Books/The Quiet Hours (Swedish).epub"), 800)),
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
      start_glossary: "job-gl-1",
      save_glossary: { ok: true },
    },
  },

  /** A saved endpoint of the user's own, two of its six overrides set. Choose
   *  "Your own" to reach the Translate page's advanced section (D-695), which no
   *  other scenario can show: it exists only with an endpoint saved. */
  "translate-custom": {
    name: "translate-custom",
    description: "Your own endpoint saved, two overrides set — the advanced section under Your own.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      ...runnableDialogs,
      get_key_statuses: keyStatuses({
        anthropic: true, openai: true, gemini: true,
        deepseek: false, mistral: false, openrouter: false, custom: true,
      }),
      get_custom_endpoint: () => ({ ...customEndpointStore }),
      save_custom_endpoint: (args: Record<string, unknown>) => {
        const s = (k: string): string => String(args[k] ?? "");
        customEndpointStore = {
          base_url: s("baseUrl"), mode: s("mode"), timeout_s: s("timeoutS"),
          parallel: s("parallel"), max_blocks: s("maxBlocks"), retries: s("retries"),
          min_wait_s: s("minWaitS"), stream: s("stream"),
          max_tokens: s("maxTokens"), reasoning: s("reasoning"),
        };
        return { saved: true, restarted: true, job_running: false };
      },
      get_exchange_log: () => sampleExchangeRows(),
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** 200 sections. Past the chapter strip's cap, past one row of grid tiles,
   *  and into a chapter counter that has to fit "Section 140 of 200". */
  "translate-long": {
    name: "translate-long",
    description: "A 200-section book — the strip's cap, and a grid six rows deep.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      ...runnableDialogs,
      // A filename at the length the Library fixture already carries, because
      // the name reaches four surfaces of its own: the file row, the 148px
      // identity column, the result path and the notification body.
      "plugin:dialog|open":
        "/Users/you/Books/The Ice Rebuilt, or, A Full and Particular Account of "
        + "the Northern Expedition and Its Winter Quarters, Volume the Second.epub",
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardLong,
      assess_epub: scorecardLong,
    },
  },

  /** 5.2M characters on a frontier model: a three-figure quote, and a balance
   *  that cannot cover it. Every money figure on the view at its widest. */
  "translate-big": {
    name: "translate-big",
    description: "A 5.2M-character book — three-figure quotes and a short balance.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      ...runnableDialogs,
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      // The balance line's second branch ("that is more than the $X your
      // account has left"), which no scenario reached: `get_manual_balance`
      // answers null everywhere else, so the suffix was always empty.
      get_manual_balance: { provider: "anthropic", remaining: 12.4 },
      assess_book: scorecardBig,
      assess_epub: scorecardBig,
    },
  },

  /** No key for anything. The blocker branch of the commit chip — the one
   *  branch that quotes no figure and offers no breakdown. */
  "translate-blocked": {
    name: "translate-blocked",
    description: "A book in hand and no API key anywhere — Start's blocker line.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      ...runnableDialogs,
      get_key_statuses: keyStatuses({
        anthropic: false, openai: false, gemini: false,
        deepseek: false, mistral: false, openrouter: false, custom: false,
      }),
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** Every key present and Google on the free tier, so the two branches that
   *  quote no dollar figure are both reachable: pick a Gemini model for "free
   *  on your Google plan", an OpenRouter one for "cost varies by model".
   *
   *  Which model is selected is localStorage, not IPC (`libyx.translateModel`),
   *  so the choice belongs to whoever drives the page — `dev/shoot-translate.mjs`
   *  writes it per shot. The scenario's job is only to make both selectable. */
  "translate-quotes": {
    name: "translate-quotes",
    description: "All keys, Google on the free tier — the free and unpriced cost branches.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      ...runnableDialogs,
      get_key_statuses: keyStatuses({
        anthropic: true, openai: true, gemini: true,
        deepseek: true, mistral: true, openrouter: true, custom: true,
      }),
      // BOTH, because boot reads the first and only later refreshes read the
      // second (`main.ts:37465` and `:34508`). Answering only `get_gemini_tier`
      // left `geminiTier` null for the whole session, so the free-tier branch —
      // the one this scenario exists for — never fired.
      ensure_gemini_tier: "free",
      get_gemini_tier: "free",
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },

  /** A run that died partway, with the receipt on disk that says what survived.
   *
   *  `get_book_details` is what the failure debrief reads, and nothing answered
   *  it — so the one surface that tells a user their paid chapters are safe has
   *  never rendered in the harness. Reached with `__libyxHarness.start()` then
   *  `.fail()`. */
  "translate-failed": {
    name: "translate-failed",
    description: "A realtime run that can be started and then failed, with its receipt on disk.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      ...runnableDialogs,
      list_library: twelveBooks,
      get_stats: stats,
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
      // Typed and shared with `completedBookDetails` (jobs.ts) so the shape
      // `build_failure_receipt` writes is checked by tsc rather than by eye.
      get_book_details: failedBookDetails,
    },
  },

  /** `get_stats` itself fails. The only way to see `stats.load_error`. */
  "stats-error": {
    name: "stats-error",
    description: "get_stats throws — the load-error state.",
    flags: { ...seenGates },
    commands: {
      ...commonCommands,
      list_library: twelveBooks,
      get_stats: () => { throw new Error("state.db is locked by another process"); },
      get_job_status: null,
      assess_book: scorecardYellow,
      assess_epub: scorecardYellow,
    },
  },
};

export const DEFAULT_SCENARIO = "library";
