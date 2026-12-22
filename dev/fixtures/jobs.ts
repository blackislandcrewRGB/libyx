// Job fixtures: one finished, one in flight, one that failed on the provider.
//
// A note on the brief's "per-chapter costs": no such surface exists. Cost in
// this app is per JOB (`cost_usd` on the row and on every progress message) and
// per BOOK (`translate_cost_usd` / `glossary_cost_usd` in the Library). The
// per-chapter dimension the UI does carry is STATE — the index arrays below,
// which colour the chapter grid. Inventing a `chapter_costs` field would give
// these fixtures a shape no code reads, which is the one thing typing them
// against the real interface is meant to prevent.
import type { BookDetails, ProgressEvent } from "./types.ts";

const CHAPTERS = [
  "Cover", "Title Page", "Contents", "Preface",
  "1. The Landing", "2. Winter Quarters", "3. The Sledge Party",
  "4. Open Water", "5. The Return", "6. Reckoning",
  "Appendix A", "Colophon",
];

const SIDS = CHAPTERS.map((_, i) => `ch${String(i).padStart(3, "0")}`);

/** Everything null, which is what a real message looks like before the run has
 *  anything to say. Spread and override. */
const idle: ProgressEvent = {
  job_id: "job-fixture",
  status: null,
  phase: null,
  phase_label: null,
  current_chapter: null,
  total_chapters: null,
  error: null,
  output_path: null,
  epub_id: "bk-01",
  cost_usd: null,
  current_chapter_label: null,
  chapter_labels: null,
  skipped_indices: null,
  done_indices: null,
  omission_indices: null,
  drift_indices: null,
  wrong_language_indices: null,
  wrong_language_detail: null,
  failed_indices: null,
  rescue_active: null,
  rescue_chapters_total: null,
  rescue_blocks_total: null,
  rescue_blocks_done: null,
  rescue_failed: null,
  polish_skipped_by_critic: null,
  polish_triggered_by_critic: null,
  critic_done: null,
  critic_total: null,
  skipped_chapter_names: null,
  voice_degraded: null,
};

/** A run that finished cleanly. Two chapters were skipped as front matter, one
 *  came back with an omission flag — advisory, not a fault. */
export const completedJob: ProgressEvent = {
  ...idle,
  job_id: "job-complete",
  status: "complete",
  phase: "done",
  phase_label: "Finished",
  current_chapter: 12,
  total_chapters: 12,
  output_path: "/fixtures/out/the-quiet-hours.sv.epub",
  cost_usd: 1.42,
  chapter_labels: CHAPTERS,
  chapter_sids: SIDS,
  done_indices: [3, 4, 5, 6, 7, 8, 9, 10],
  skipped_indices: [0, 1, 2, 11],
  skipped_chapter_names: ["Cover", "Title Page", "Contents", "Colophon"],
  omission_indices: [7],
};

/** Mid-run: five chapters done, the sixth in flight, three at once. This is the
 *  state the chapter grid is actually designed around.
 *
 *  The phase is `translating`, which is what `app/jobs.py:2509` and `:2995`
 *  actually set — not `translate`, which this fixture said for two sessions and
 *  which matches no station in `buildGridPostBoxes` and no id in
 *  `PHASE_LABELS`. The consequence was invisible in realtime (the grid is
 *  driven by chapter numbers there) and total in batch: the journey never
 *  advanced, so the `running` scenario showed seven pending stations however
 *  far it was driven.
 *
 *  The label pair is the real one too. The engine emits "Translating chapters…"
 *  ONCE, at the top of the loop, and `_PHASE_LABEL_KEYS` attaches
 *  `phase.translatingChapters`; there is no per-chapter parametric label, and
 *  the key this fixture used to name (`progress.translatingChapter`) does not
 *  exist in any catalogue. The chapter's own name travels in
 *  `current_chapter_label`, which is the field the UI reads for it. */
export const runningJob: ProgressEvent = {
  ...idle,
  job_id: "job-running",
  status: "running",
  phase: "translating",
  phase_label: "Translating chapters…",
  phase_label_key: "phase.translatingChapters",
  current_chapter: 6,
  total_chapters: 12,
  cost_usd: 0.61,
  current_chapter_label: "2. Winter Quarters",
  current_chapter_sid: SIDS[5],
  chapter_labels: CHAPTERS,
  chapter_sids: SIDS,
  done_indices: [3, 4],
  skipped_indices: [0, 1, 2],
  chapter_concurrency: 3,
};

/** A provider refusal mid-run. `error_key` carries the i18n key and `error` is
 *  the English fallback — both, because that is what the real engine sends. */
export const failedJob: ProgressEvent = {
  ...idle,
  job_id: "job-failed",
  status: "failed",
  phase: "translating",
  phase_label: "Stopped",
  current_chapter: 7,
  total_chapters: 12,
  cost_usd: 0.74,
  error: "Anthropic returned 429 (rate_limit_error) six times; giving up on chapter 7.",
  error_key: "error.providerRateLimit",
  error_params: { provider: "Anthropic", chapter: 7, attempts: 6 },
  chapter_labels: CHAPTERS,
  chapter_sids: SIDS,
  done_indices: [3, 4, 5],
  skipped_indices: [0, 1, 2],
  failed_indices: [6],
};

/** Build one progress message for an arbitrary chapter — what the harness's
 *  `progress(n)` hands to a live channel. Cost climbs with the chapter so the
 *  running total visibly moves. */
export function progressAt(n: number, total = 12): ProgressEvent {
  const clamped = Math.max(1, Math.min(total, Math.round(n)));
  const done: number[] = [];
  for (let i = 3; i < clamped - 1; i++) done.push(i);
  return {
    ...runningJob,
    current_chapter: clamped,
    total_chapters: total,
    current_chapter_label: CHAPTERS[clamped - 1] ?? `Chapter ${clamped}`,
    current_chapter_sid: SIDS[clamped - 1] ?? `ch${clamped}`,
    cost_usd: Number((clamped * 0.118).toFixed(4)),
    done_indices: done,
  };
}

/** A recoverable abort: the batch came back with sections the run could not
 *  finish, so the book is completable from the Library without re-paying for
 *  what landed. `recoverable` is the FLAG the engine sets; the frontend prefers
 *  it over sniffing the message (`render`'s failed branch), and this is the only
 *  fixture that exercises the "Recover in Library →" button. */
export const recoverableFailedJob: ProgressEvent = {
  ...failedJob,
  job_id: "job-recoverable",
  recoverable: true,
  error_key: null,
  error_params: null,
  error:
    "Some chapters couldn't be finished in this batch: OpenAI returned 3 " +
    "failed requests after the retry budget. Your work so far is saved.",
};

// ── The batch journey ──────────────────────────────────────────────────────
//
// A batch run's only status surface is its timeline, and the timeline is driven
// by `phase` alone (`updateChapterGrid` matches each event's phase against the
// stations' `phases` arrays). Walking it therefore needs one event per phase, in
// the order the engine emits them — which is what this list is.
//
// Every id here is a phase the sidecar actually sets: `starting`
// (cli/sidecar.py, on the fresh row), `glossary_fast` (app/jobs.py:6087),
// `ranking_glossary` (:4288), `reading_epub` (:8180), `extracting_markers`,
// `submitting_batch` (:8382), `batch_submitted` (:8156), `batch_polling`,
// `batch_completed`, `fetching_results`, `reinserting`, `rebuilding_epub`.
// The three that map to one station each are kept, because a station that
// covers three phases is exactly the thing a fixture that emits only one of
// them cannot check.

/** One step of a batch run, as `{ phase, label }` — the label is the English
 *  fallback the engine sends alongside the auto-attached i18n key. */
export const BATCH_STAGES: ReadonlyArray<{ phase: string; label: string }> = [
  { phase: "starting",           label: "Starting…" },
  { phase: "glossary_fast",      label: "Extracting names and terms…" },
  { phase: "ranking_glossary",   label: "Preparing the glossary…" },
  { phase: "reading_epub",       label: "Reading book…" },
  { phase: "extracting_markers", label: "Extracting markers…" },
  { phase: "submitting_batch",   label: "Submitting to provider…" },
  { phase: "batch_submitted",    label: "Batch submitted…" },
  { phase: "batch_polling",      label: "Waiting for provider…" },
  { phase: "batch_completed",    label: "Processing results…" },
  { phase: "fetching_results",   label: "Downloading results…" },
  { phase: "reinserting",        label: "Applying translations…" },
  { phase: "rebuilding_epub",    label: "Building output…" },
];

/** One batch event, by index into `BATCH_STAGES`.
 *
 *  No `phase_label_key`: `resolvePhaseLabel` falls through to `PHASE_LABELS`
 *  keyed on the phase id, which is the path a real batch event takes for every
 *  phase whose label is in `_PHASE_LABEL_KEYS` — and sending a key here would
 *  test the frontend's key branch instead of the map it actually relies on.
 *
 *  Cost climbs only once the provider is holding the book: before `sending`
 *  nothing has been billed, and a spend line moving during "Preparing" would
 *  tell the user the opposite of what the station's own blurb promises. */
export function batchStageAt(index: number): ProgressEvent {
  const i = Math.max(0, Math.min(BATCH_STAGES.length - 1, Math.round(index)));
  const stage = BATCH_STAGES[i]!;
  const billing = i >= BATCH_STAGES.findIndex(s => s.phase === "batch_polling");
  return {
    ...runningJob,
    phase: stage.phase,
    phase_label: stage.label,
    phase_label_key: null,
    phase_label_params: null,
    current_chapter: billing ? 12 : 0,
    current_chapter_label: null,
    current_chapter_sid: null,
    // Deliberately UNDER what this book quotes, so the ordinary batch run looks
    // ordinary. A figure over the quote turns on the over-estimate warning, and
    // a screenshot set where every batch run is in amber cannot show what the
    // amber means.
    cost_usd: billing ? 0.61 : null,
    done_indices: null,
  };
}

/** What `get_batch_progress` answers, for a run at `stage` (an index into
 *  `BATCH_STAGES`; -1 before it has started).
 *
 *  Null outside the window in which a batch row exists at the provider. That
 *  null is the answer that HIDES the box, and it has to come from the same
 *  place the counts do: derived apart, the two disagree, and the box sits open
 *  reporting the provider's queue over a run that came home twenty minutes ago.
 *
 *  `started` is the field that tells "queued, nothing begun" from "running and
 *  producing nothing" — two situations with different answers, which the box
 *  said the same thing about until the provider's own state came through.
 *
 *  The provider is OpenAI and has to be one whose counts actually MOVE. This
 *  fixture walks `completed` up a quarter of the book per station, which is
 *  something Anthropic cannot do — it holds every count but `processing` at
 *  zero until the batch has ENDED, and the box has a branch of its own for
 *  that (`FROZEN_COUNT_PROVIDERS`). Naming Anthropic here modelled a provider
 *  that does not exist and hid the branch most real runs take; flip it back to
 *  "anthropic" (here and in `get_active_batch_job`) to see that copy. */
export function batchProgress(stage: number, total = 12) {
  const at = (phase: string) => BATCH_STAGES.findIndex(s => s.phase === phase);
  const submitted = at("batch_submitted");
  const fetched = at("fetching_results");
  if (stage < submitted || stage > fetched) return null;
  // One quarter of the book per station from the moment the provider starts
  // working, so the bar has somewhere to go across the three stations the box
  // is visible for.
  const polling = at("batch_polling");
  const completed = stage < polling ? 0 : Math.min(total, (stage - polling + 1) * 4);
  return {
    status: "polling",
    provider: "openai",
    kind: "translate",
    // The chapter count, which is NOT the request count — a chapter over the
    // sub-batch character budget is split, so the two disagree on real books.
    total_chapters: total,
    last_provider_status: "pending",
    // The box names the model as well as the provider; a fixture without it
    // hides that clause. Matches the anthropic/openai pair above being one
    // provider whose counts actually move.
    model: "gpt-5.6-luna",
    // The one string that finds this run in the provider's console. Shaped like
    // a real OpenAI batch id so the box's wrapping is exercised.
    provider_batch_id: "batch_00112233445566778899aabbccddeeff",
    next_check_at: Math.floor(Date.now() / 1000) + 137,
    counts: {
      total,
      completed,
      // `succeeded` is not optional in the Rust type (BatchCounts, db.rs), so a
      // real payload always carries it — and the bar reads THIS, not
      // `completed`, so that failures do not fill it.
      succeeded: completed,
      failed: 0,
      started: completed > 0,
      checked_at: Math.floor(Date.now() / 1000) - 40,
    },
  };
}

export const chapterLabels = CHAPTERS;

/** `get_book_details` for the book every runnable scenario translates.
 *
 *  The completed and failed screens both end with `renderRunDebrief`, which is
 *  the only surface that tells a reader what a run got through and what it
 *  spent — and it reads THIS command. No scenario `.start()` runs from answered
 *  it, so the debrief silently rendered nothing (its whole failure mode is
 *  silence: a book whose summary cannot be read must not turn a finished
 *  translation into an error). A UX sweep of session 354 read that silence as
 *  a product defect and filed the completion and failure screens as saying
 *  nothing about money. They say plenty; the harness was mute.
 *
 *  `run_failure` is null here on purpose. A book carries both receipts happily
 *  — the field records what once went wrong, not a claim about now — but
 *  `translate-failed` exists for the failure debrief and gives it the shape
 *  `build_failure_receipt` writes. This one is the completed half.
 */
export const completedBookDetails: BookDetails = {
  title: "The Quiet Hours",
  author: "M. Alvarez",
  language: "en",
  // The shape `_save_translate_summary` writes. `translatable_chapters` is the
  // count the run actually paid for, which is why it sits below
  // `total_chapters` on a book with front matter — the same 8-of-12 the
  // chapter grid draws.
  translate: {
    model: "claude-sonnet-4-6",
    mode: "realtime",
    glossary_mode: "off",
    translatable_chapters: 8,
    total_chapters: 12,
    started_at: "2026-08-01T09:12:00Z",
    finished_at: "2026-08-01T09:53:00Z",
    cost_usd: 1.42,
    glossary_cost_usd: 0,
    cache_savings_usd: 0.31,
    untranslated_blocks: 0,
  },
  polish: null,
  glossary: null,
  polish_versions: [],
  polish_cap_log: null,
  run_failure: null,
  fidelity: null,
};

/** The same book after a run that died — `run_failure.json` as
 *  `build_failure_receipt` writes it. `chapters_written` is counted from disk,
 *  not read off the pointer, which is why it can sit below `current_chapter`
 *  on a run that had a wave in flight. */
export const failedBookDetails: BookDetails = {
  title: "The Quiet Hours",
  author: "H. Sørensen",
  language: "en",
  translate: null,
  polish: null,
  glossary: null,
  polish_versions: [],
  polish_cap_log: null,
  run_failure: {
    model: "claude-sonnet-4-6",
    chapters_written: 6,
    total_chapters: 12,
    cost_usd: 0.74,
    cost_estimate_usd: 1.08,
    rate_limit_waits: 6,
    error: "Anthropic returned 429 (rate_limit_error) six times; giving up on chapter 7.",
    error_key: "error.providerRateLimit",
  },
  fidelity: null,
};
