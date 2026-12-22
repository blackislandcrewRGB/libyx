use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use directories::BaseDirs;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::{Deserialize, Serialize};

/// Open a read-only connection with a 5-second busy timeout.
///
/// The timeout mirrors the write connections (`mark_batch_seen`,
/// `dismiss_interrupted_job`) and avoids `SQLITE_BUSY` when the Python sidecar
/// holds the DELETE-mode exclusive write lock during a commit.  Without it, a
/// read arriving in the ~10 ms commit window returns an immediate error rather
/// than waiting — causing spurious `false` from `is_job_running` and dropped
/// progress polls.
///
/// Journal mode is `DELETE` (set by Python's `PRAGMA journal_mode=DELETE` in
/// `app/job_runner.py`).  With WAL the shared lock is nearly never blocked; with
/// DELETE it can be held exclusively for the duration of each commit.
fn open_readonly(db_path: &Path) -> Result<Connection, rusqlite::Error> {
    let conn = Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    conn.busy_timeout(std::time::Duration::from_millis(5000))?;
    Ok(conn)
}

/// Providers whose per-request batch counts MOVE while the batch is running.
///
/// Mirrors `_LIVE_PROGRESS_PROVIDERS` in `app/batch_providers.py` by hand —
/// two languages, one fact — and `tests/test_live_progress_providers_mirror.py`
/// fails if the two drift apart.
///
/// The distinction is not "reports counts" but "reports them in time to mean
/// anything". Anthropic reports counts and holds every one but `processing` at
/// zero until the whole batch has ended; Google reports none. On those two, a
/// zero is silence, not an answer.
pub const LIVE_PROGRESS_PROVIDERS: [&str; 2] = ["openai", "mistral"];

/// True iff this provider's batch counts move before the batch ends.
///
/// An unknown or absent provider answers `false` — the reading that keeps
/// watching rather than the one that discards.
pub fn reports_live_progress(provider: Option<&str>) -> bool {
    provider.is_some_and(|p| LIVE_PROGRESS_PROVIDERS.contains(&p))
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// Progress snapshot for a translation job.
///
/// Fields map 1-to-1 to `job_state` columns written by `app/job_runner.py`.
/// JSON blob columns (`usage_by_model`, `extra`) are kept as raw strings and
/// not parsed here — the UI can decode them if needed.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct JobStatus {
    pub job_id: String,
    pub status: Option<String>,
    pub phase: Option<String>,
    pub phase_label: Option<String>,
    pub epub_id: Option<String>,
    pub job_kind: Option<String>,
    pub target_language: Option<String>,
    pub model: Option<String>,
    /// NOT NULL DEFAULT 0 in schema — 1 if cancelled, 0 otherwise.
    pub cancelled: i64,
    pub current_chapter: Option<i64>,
    pub total_chapters: Option<i64>,
    pub error: Option<String>,
    pub output_path: Option<String>,
    pub submitted_at: Option<f64>,
    pub finished_at: Option<f64>,
    /// NOT NULL in schema.
    pub updated_at: f64,
    /// Raw JSON string written by Python's usage_aggregator.
    pub usage_by_model: Option<String>,
    pub glossary_cost_usd: Option<f64>,
    pub cost_usd: Option<f64>,
    /// Raw JSON blob — callers parse fields out of it as needed.
    pub extra: Option<String>,
}

/// Resolve the path to the SQLite state DB.
///
/// Priority:
/// 1. `LIBYX_STATE_DB` env var — for tests and CI.
///    `EPYX_STATE_DB` is accepted as a deprecated fallback (see D-077).
/// 2. `<user_data_dir>/Libyx/state.db`, matching Python's
///    `platformdirs.user_data_dir("Libyx", appauthor=False)`.
///
/// ## Why `BaseDirs` instead of `ProjectDirs`
///
/// `ProjectDirs::data_local_dir()` appends a `data` segment on Windows
/// (`%LOCALAPPDATA%\Libyx\data\state.db`), while Python's `platformdirs`
/// does not (`%LOCALAPPDATA%\Libyx\state.db`).  The mismatch caused Rust
/// to read a non-existent file, so every `get_job_status` call returned
/// `SQLITE_CANTOPEN` silently and no progress events reached the frontend.
///
/// `BaseDirs::data_local_dir()` returns the raw platform base directory
/// without any application-specific suffix:
/// - Windows: `%LOCALAPPDATA%`  → join "Libyx" → `%LOCALAPPDATA%\Libyx`
/// - macOS:   `~/Library/Application Support` → join "Libyx" → matches Python
/// - Linux:   `$XDG_DATA_HOME` (or `~/.local/share`) → join "Libyx"
pub fn state_db_path() -> PathBuf {
    if let Ok(p) = std::env::var("LIBYX_STATE_DB") {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::var("EPYX_STATE_DB") {
        eprintln!(
            "warning: EPYX_STATE_DB is deprecated; use LIBYX_STATE_DB instead. \
             Will be removed in a future release."
        );
        return PathBuf::from(p);
    }
    BaseDirs::new()
        .expect("cannot resolve base dirs")
        .data_local_dir()
        .join("Libyx")
        .join("state.db")
}

/// Return `true` if any job currently has `status = 'running'` in the state DB.
///
/// Returns `false` — not an error — when the DB file does not yet exist (first
/// app launch, no job has ever been started) or when the file is temporarily
/// inaccessible.  Callers must not treat a missing DB as an error condition.
pub fn is_job_running(db_path: &Path) -> bool {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return false,
    };
    conn.query_row(
        "SELECT 1 FROM job_state WHERE status = 'running' LIMIT 1",
        [],
        |_| Ok(()),
    )
    .optional()
    .unwrap_or(None)
    .is_some()
}

/// Read the current status of a job from the SQLite state DB.
///
/// Opens a read-only connection per call — Rust is a polling reader only.
/// Python's `JobRunner` owns the write connection via `aiosqlite`.
/// Returns `Ok(None)` if `job_id` is not found; `Err` if the DB cannot be
/// opened or the query fails.
pub fn get_job_status(
    db_path: &Path,
    job_id: &str,
) -> Result<Option<JobStatus>, rusqlite::Error> {
    let conn = open_readonly(db_path)?;

    let result = conn
        .query_row(
            "SELECT job_id, status, phase, phase_label, epub_id, job_kind,
                    target_language, model, cancelled, current_chapter,
                    total_chapters, error, output_path, submitted_at,
                    finished_at, updated_at, usage_by_model, glossary_cost_usd,
                    cost_usd, extra
             FROM job_state WHERE job_id = ?1",
            params![job_id],
            |row| {
                Ok(JobStatus {
                    job_id:            row.get(0)?,
                    status:            row.get(1)?,
                    phase:             row.get(2)?,
                    phase_label:       row.get(3)?,
                    epub_id:           row.get(4)?,
                    job_kind:          row.get(5)?,
                    target_language:   row.get(6)?,
                    model:             row.get(7)?,
                    cancelled:         row.get(8)?,
                    current_chapter:   row.get(9)?,
                    total_chapters:    row.get(10)?,
                    error:             row.get(11)?,
                    output_path:       row.get(12)?,
                    submitted_at:      row.get(13)?,
                    finished_at:       row.get(14)?,
                    updated_at:        row.get(15)?,
                    usage_by_model:    row.get(16)?,
                    glossary_cost_usd: row.get(17)?,
                    cost_usd:          row.get(18)?,
                    extra:             row.get(19)?,
                })
            },
        )
        .optional()?;

    Ok(result)
}

/// A finalized batch job not yet dismissed by the user (`seen_at IS NULL`).
///
/// Returned by `get_finalized_batches` and serialized to the frontend as
/// the data source for the `#batch-banners` container.
#[derive(Debug, Serialize)]
pub struct BatchSummary {
    pub epub_id:      String,
    pub job_id:       Option<String>,
    pub output_path:  Option<String>,
    pub finalized_at: Option<f64>,
    pub provider:     Option<String>,
}

/// Return all `batch_state` rows where `status = 'finalized' AND seen_at IS NULL`.
///
/// Opens a read-only connection per call.  Returns an empty Vec when the
/// `batch_state` table does not exist yet (no batch ever submitted on this
/// installation) — callers must not treat an empty result as an error.
pub fn get_finalized_batches(db_path: &Path) -> Result<Vec<BatchSummary>, rusqlite::Error> {
    let conn = open_readonly(db_path)?;

    let table_exists: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='batch_state'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);

    if !table_exists {
        return Ok(vec![]);
    }

    let mut stmt = conn.prepare(
        "SELECT epub_id, job_id, output_path, finalized_at, provider
         FROM batch_state
         WHERE status = 'finalized' AND seen_at IS NULL
         ORDER BY finalized_at DESC",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(BatchSummary {
            epub_id:      row.get(0)?,
            job_id:       row.get(1)?,
            output_path:  row.get(2)?,
            finalized_at: row.get(3)?,
            provider:     row.get(4)?,
        })
    })?;
    rows.collect()
}

/// A non-terminal batch job that was in flight when the window was last closed.
///
/// Returned by `get_active_batch` so the frontend can restore polling UI state
/// on `DOMContentLoaded` without requiring the user to re-submit.
#[derive(Debug, Serialize)]
pub struct ActiveBatch {
    pub epub_id:      String,
    pub job_id:       Option<String>,
    pub provider:     Option<String>,
    /// Unix timestamp in seconds (Python `time.time()` origin).
    pub submitted_at: Option<f64>,
    pub output_path:  Option<String>,
    /// "translate" | "polish" — so a reopen-restore renders the right journey
    /// (the live batch box already reads this; the surrounding UI didn't).
    pub kind:         Option<String>,
}

/// Return the most recent `batch_state` row whose work is still at the
/// provider, or `None` if no such row exists.
///
/// **The status set is `app/job_runner.py::_ACTIVE_BATCH_STATUSES`, spelled in
/// SQL.** It has to be spelled twice — this is the one question Python cannot
/// answer, because the answer decides whether Python is started at all — so
/// `tests/test_batch_status_sets_mirror_across_the_seam.py` asserts the two
/// spellings equal and refuses to let a new one appear unclassified (D-590).
///
/// `cancelling` is in the set, and its absence was the bug. A cancel is not
/// instant at the provider; everything that finished before it is published
/// only when the batch settles (measured: 35 minutes on OpenAI, and on
/// Anthropic and Google the counts are unreadable, so `_handle_cancel` writes
/// `cancelling` on *every* cancel there). Quitting inside that window used to
/// leave a row that matched no startup predicate — not this one, not
/// `get_active_glossary_chain`, and not `get_stale_running_job`, whose job row
/// says `cancelled` rather than `running`. The sidecar was therefore never
/// spawned, the poller never ran, the card sat at "Stopping" forever, and the
/// billed chapters the status exists to rescue were reachable only by starting
/// an unrelated job (R6).
///
/// The other four SQL readers of this set — `get_stale_running_job`,
/// `get_interrupted_jobs`, `list_active_runs` and `running_job_lost_on_quit` —
/// subtract provider-held work rather than claim it, and hold the same set for
/// the same reason: a settling cancel survives a quit and is resumed at the
/// next boot, so none of them may treat it as abandoned. `list_library` is the
/// deliberate exception: its `in_progress` answers "what does the card say",
/// not "is this at the provider", and `cancelling` has a card of its own there.
///
/// Opens a read-only connection per call.  Returns `Ok(None)` — never `Err`
/// — when the `batch_state` table does not yet exist (fresh install).
pub fn get_active_batch(db_path: &Path) -> Result<Option<ActiveBatch>, rusqlite::Error> {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };

    let table_exists: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='batch_state'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);

    if !table_exists {
        return Ok(None);
    }

    conn.query_row(
        "SELECT epub_id, job_id, provider, submitted_at, output_path, kind
         FROM batch_state
         WHERE status IN ('submitted','polling','ready_to_finalize','cancelling')
         ORDER BY submitted_at DESC
         LIMIT 1",
        [],
        |row| {
            Ok(ActiveBatch {
                epub_id:      row.get(0)?,
                job_id:       row.get(1)?,
                provider:     row.get(2)?,
                submitted_at: row.get(3)?,
                output_path:  row.get(4)?,
                kind:         row.get(5)?,
            })
        },
    )
    .optional()
}

/// One book in the Library view: its registered metadata joined with the
/// latest translate/polish state. Source of truth for the `#library` list.
#[derive(Debug, Serialize)]
pub struct LibraryEntry {
    pub epub_id: String,
    pub title: Option<String>,
    pub author: Option<String>,
    pub language: Option<String>,
    pub uploaded_at: Option<String>,
    /// Coarse, actionable status: "completed" | "failed" | "cancelled" |
    /// "interrupted" | "in_progress" | "draft" | "preview" | "glossary" (the
    /// last two are continuable: reuse the epub_id).
    pub status: String,
    /// True when a recover_batch run can still finish this book (a failed batch).
    pub recoverable: bool,
    /// The book's TRANSLATED output, and only when the file is still on disk —
    /// `Some` means "there is something to reveal", which is exactly the question
    /// the card's Reveal button asks. Never a `(Polished)` file (that is
    /// `polish_output_path`, and `batch_state` is a per-book slot that a polish
    /// run overwrites), never a stale path. See the resolution in `list_library`
    /// for both halves and the numbers behind them.
    pub output_path: Option<String>,
    pub target_language: Option<String>,
    pub error: Option<String>,
    /// Original batch provider + model (for the recover dialog's model picker).
    pub provider: Option<String>,
    pub model: Option<String>,
    /// Polish state, derived from `*(Polished)*.epub` files in the work-dir.
    /// `polished` = at least one exists; `polish_count` covers multiple
    /// intensities (Standard / Strong / …); `polish_output_path` is the newest.
    pub polished: bool,
    pub polish_count: u32,
    pub polish_output_path: Option<String>,
    /// For a recoverable batch only: chapters already translated (reused for
    /// free) and the batch's total chapter count. `None` otherwise. Lets the
    /// recover dialog show "X of Y chapters reused; Z re-translated live".
    pub reusable_chapters: Option<u32>,
    pub total_chapters: Option<u32>,
    /// For a recoverable batch only: which kind of recovery the Recover button
    /// runs — "translate" (reuse-count dialog + re-translation model picker) or
    /// "polish" (re-fetches the paid results from the provider; no model picker).
    /// `None` when not recoverable.
    pub recover_kind: Option<String>,
    /// For a `cancelled` / `interrupted` status only: the `job_kind` of the run
    /// that stopped — i.e. what a Resume would actually be resuming. `None` for
    /// every other status.
    ///
    /// `job_map` is last-writer-wins, so on a book that was translated and then
    /// polished, the POLISH row owns the slot and drives the status. Without
    /// this field the card could only read that status, and offered "Resume
    /// translation" for a polish that stopped — the wrong verb on the wrong
    /// screen for a book whose translation had finished long before.
    pub continue_kind: Option<String>,
    /// Whether a promoted `glossary.json` exists, and whether it carries voice &
    /// style (Pass 1b). Populated for `preview` entries so the Library can show
    /// what a "Continue full translation" would reuse. False otherwise.
    pub has_glossary: bool,
    pub glossary_voice_style: bool,
    /// Whether that glossary actually holds terminology (names / terms /
    /// idiomatic phrases). Separate from `has_glossary` on purpose — see
    /// `glossary_flags`: a voice-only run leaves a real, reusable glossary.json
    /// with empty lists, and calling that "Glossary" on the card was a claim
    /// about content that is not there.
    pub glossary_terms: bool,
    /// Letter-bearing blocks left in the source language with an
    /// EPYX-UNTRANSLATED stamp, from `production_summary.json`. `None` for a
    /// book with no summary (never translated) or one written before the field
    /// existed — which is NOT the same as 0, so the UI must not render a
    /// confident "no gaps" for it.
    ///
    /// The status field only ever carried this as a boolean
    /// (`completed_with_gaps`), and only for batch. Surfacing the number lets a
    /// card say how much is missing, and covers realtime books too — they have
    /// no batch row, so their gaps were invisible entirely.
    pub untranslated_blocks: Option<i64>,
    /// What the book cost and which model spent it — the Library card's money
    /// line. Read from the SAME canonical summary files the Details panel and
    /// the Stats view read (`production_summary.json` / `polish_summary.json`),
    /// so the three surfaces cannot quote different figures for one book.
    ///
    /// Deliberately raw fields rather than a pre-summed total: `cost_usd` in a
    /// production summary is the TRANSLATION alone and the glossary pass sits
    /// beside it as `glossary_cost_usd` (`jobs._attach_glossary_stats`), so the
    /// visible total is their sum. That summing rule lives in ONE place on the
    /// frontend (`summaryTotalCost`), shared with the Details panel — mirroring
    /// it here would be a second owner of the same rule, which is the shape
    /// D-331 was written about.
    ///
    /// `*_cost_eur` is the pre-rename key. A handful of legacy summaries carry
    /// it, and most of those carry BOTH with divergent values, so USD wins
    /// wherever it exists (same precedence as the Details panel).
    pub translate_cost_usd: Option<f64>,
    pub translate_cost_eur: Option<f64>,
    pub glossary_cost_usd: Option<f64>,
    pub translate_model: Option<String>,
    pub translate_model_label: Option<String>,
    /// Newest polish pass only — `polish_summary.json` is overwritten per run,
    /// so a book polished three times reports the third. `polish_count` above
    /// is what lets the card say so rather than imply this is the whole spend.
    pub polish_cost_usd: Option<f64>,
    pub polish_cost_eur: Option<f64>,
    pub polish_model: Option<String>,
    pub polish_model_label: Option<String>,
    /// Glossary spend for a book that has no `production_summary.json` — i.e. a
    /// glossary-only card, where money was spent and nothing else on disk
    /// carries the number. `None` for every translated book: there the glossary
    /// is already folded into `glossary_cost_usd` above, and a second line
    /// would read as extra spend.
    pub glossary_only_cost_usd: Option<f64>,
    pub glossary_only_model: Option<String>,
    /// Max of the batch/job updated_at timestamps; 0 for never-run drafts.
    pub updated_at: f64,
    /// User-assigned translation grade ("bad" | "good" | "very_good"), or None.
    /// Drives the Library card badge. Read from ratings.json (crate::ratings).
    pub rating: Option<String>,
    /// User-assigned polish grade, or None. Surfaced so the Details panel can
    /// show the current polish rating without a second IPC call.
    pub polish_rating: Option<String>,
}

/// Read a book's promoted `glossary.json`: returns `(has_glossary, voice_style,
/// has_terminology, extract_model)`.
///
/// Mirrors the voice_style derivation in `get_book_details` (lib.rs) so the
/// Library badge matches the Details panel — including `extract_model`, which
/// is the same `extracted_by.names || extracted_by.terms` the Details panel
/// shows as "Glossary model". Missing/invalid file → all false / None.
///
/// `has_glossary` means "there is a file worth reusing and editing", NOT "there
/// is terminology in it". Those are different facts and the card conflated them
/// (D-349): a Voice & style run with Auto-glossary OFF writes a glossary.json
/// holding a voice profile and empty lists, so the badge read "Glossary + voice
/// & style" for a book with no glossary at all. `has_terminology` is the third
/// fact the label needs. `has_glossary` deliberately stays true for the
/// voice-only case — the profile IS reused free and IS editable (the editor has
/// had a voice-only heading since D-282), so making it false would take away
/// the Edit glossary button and the reuse it advertises.
fn glossary_flags(book_dir: &Path) -> (bool, bool, bool, Option<String>) {
    let raw = match fs::read_to_string(book_dir.join("glossary.json")) {
        Ok(s) => s,
        Err(_) => return (false, false, false, None),
    };
    let g: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(_) => return (false, false, false, None),
    };
    let obj_nonempty =
        |k: &str| g.get(k).and_then(|v| v.as_object()).map(|o| !o.is_empty()).unwrap_or(false);
    let arr_nonempty =
        |k: &str| g.get(k).and_then(|v| v.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
    let voice_style = obj_nonempty("voice_profile")
        || arr_nonempty("character_voices")
        || arr_nonempty("style_examples");
    // The three fields Pass 1a produces. `cultural_notes` is deliberately NOT
    // here: `_upgrade_glossary_voice_style` merges it in with the voice pass, so
    // counting it would call a voice-only glossary "terminology" again.
    let has_terminology =
        arr_nonempty("names") || arr_nonempty("terms") || arr_nonempty("idiomatic_phrases");
    let eb = g.get("extracted_by");
    let eb_str = |k: &str| {
        eb.and_then(|v| v.get(k))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    (true, voice_style, has_terminology, eb_str("names").or_else(|| eb_str("terms")))
}

/// Job kinds whose calibration records are glossary spend. Mirrors the literal
/// set in `jobs._glossary_calibration_records`; a third kind added there and
/// not here reads as "the glossary was free".
const GLOSSARY_JOB_KINDS: [&str; 2] = ["glossary", "glossary_two_pass"];

/// Total glossary spend for a book from its calibration records, or `None` when
/// the book has no glossary record at all.
///
/// Mirrors `jobs._glossary_calibration_totals`, and the two properties that
/// docstring argues for are the whole reason this isn't a "read the newest
/// file" one-liner:
///   - a SUM over every record, because a batched chain writes one per stage
///     (D-323) and a book can owe a second, separately-charged pass;
///   - BOTH locations — the per-book corpus dir `<work>/calibration/<epub_id>/`
///     and the legacy in-book `calibration_*.json` files, which were never
///     migrated. Books on this machine still use each.
/// An unpriced record contributes 0.0 rather than poisoning the sum (D-230), so
/// a book whose only pass was unpriced totals 0.0 — present, and honestly zero.
///
/// Used only for a book with no `production_summary.json`: once a translate has
/// run, Python has already folded this same number into the summary as
/// `glossary_cost_usd`, and that is the copy every other surface reads.
fn glossary_calibration_total_usd(
    work_dir: &Path,
    epub_id: &str,
    book_dir: &Path,
) -> Option<f64> {
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut collect = |dir: PathBuf, legacy_prefix: bool| {
        if let Ok(rd) = fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) != Some("json") {
                    continue;
                }
                if legacy_prefix {
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if !name.starts_with("calibration_") {
                        continue;
                    }
                }
                paths.push(p);
            }
        }
    };
    collect(work_dir.join("calibration").join(epub_id), false);
    collect(book_dir.to_path_buf(), true);

    let mut total: Option<f64> = None;
    for p in paths {
        let rec: serde_json::Value = match fs::read_to_string(&p)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
        {
            Some(v) => v,
            None => continue,
        };
        let kind = rec.get("job_kind").and_then(|v| v.as_str()).unwrap_or("");
        if !GLOSSARY_JOB_KINDS.contains(&kind) {
            continue;
        }
        let cost = rec
            .get("total_cost_usd")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        total = Some(total.unwrap_or(0.0) + cost);
    }
    total
}

/// Scan a book's work-dir for polished-output EPUBs. The polish pipeline writes
/// `{Title} (Polished)[ (Intensity)].epub` into the dir (NOT a fixed
/// "polish_output.epub"), and different intensities coexist — so we count the
/// matches and return the newest path for "Show polished". Returns
/// (count, newest_path).
pub fn scan_polish_outputs(book_dir: &Path) -> (u32, Option<String>) {
    let rd = match fs::read_dir(book_dir) {
        Ok(r) => r,
        Err(_) => return (0, None),
    };
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    let mut count: u32 = 0;
    for e in rd.flatten() {
        let p = e.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.ends_with(".epub") && name.contains("(Polished)") {
            count += 1;
            if let Ok(mt) = e.metadata().and_then(|m| m.modified()) {
                if newest.as_ref().map_or(true, |(t, _)| mt > *t) {
                    newest = Some((mt, p));
                }
            }
        }
    }
    (count, newest.map(|(_, p)| p.to_string_lossy().to_string()))
}

/// True when `path` names a POLISH output rather than a translation.
///
/// Mirrors `scan_polish_outputs`' predicate, which is the codebase's existing
/// authority on the question — the polish pipeline writes
/// `{Title} (Polished)[ (Intensity)].epub` and every surface that has to
/// recognise one keys on that substring.
fn looks_like_polish_output(path: &str) -> bool {
    path.ends_with(".epub") && path.contains("(Polished)")
}

struct _BatchRow {
    status: Option<String>,
    kind: Option<String>,
    output_path: Option<String>,
    last_check_error: Option<String>,
    provider: Option<String>,
    /// Set once the batch is submitted to the provider. Gates polish-batch
    /// recoverability: a failed polish batch is only worth re-finalizing if it
    /// was actually submitted (results to re-fetch).
    provider_batch_id: Option<String>,
    model: Option<String>,
    /// custom_id → chapter_id, from the persisted batch_state.extra blob. Used
    /// to regroup the batch_raw snapshot back to chapter granularity for the
    /// recover dialog's reuse/re-translate counts. Empty when absent.
    custom_id_map: HashMap<String, String>,
    /// EPYX-UNTRANSLATED gaps left in the finished book, recorded by
    /// finalize_batch_job. A finalized batch with >0 stays recoverable so the
    /// user can re-Recover to retry just those blocks (salvage re-attempts
    /// them — the freeze-trap fix). 0/absent → a plain "Done".
    untranslated_blocks: i64,
    /// How many of the batch's requests the PROVIDER says finished, off
    /// `extra.batch_progress.completed`. The recoverability gate needs it
    /// because a batch that never reached finalize has its paid work at the
    /// provider and nothing on disk — the local snapshot count cannot see it.
    /// 0 when the row predates the field or no poll ever answered.
    provider_completed: i64,
    updated_at: f64,
}

struct _JobRow {
    status: Option<String>,
    kind: Option<String>,
    output_path: Option<String>,
    target_language: Option<String>,
    error: Option<String>,
    updated_at: f64,
}

/// custom_ids with non-empty translated text in the newest batch_raw/*.json
/// snapshot for a book. The snapshot is permanent on disk, so recoverability
/// never depends on the provider's retention window. Empty set when no readable
/// snapshot exists (a 19/19-missing batch persists an empty snapshot).
fn snapshot_present_custom_ids(book_dir: &Path) -> std::collections::HashSet<String> {
    let mut present: std::collections::HashSet<String> = std::collections::HashSet::new();
    let raw_dir = book_dir.join("batch_raw");
    let rd = match fs::read_dir(&raw_dir) {
        Ok(r) => r,
        Err(_) => return present,
    };
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("json") {
            continue;
        }
        if let Ok(mt) = e.metadata().and_then(|m| m.modified()) {
            if newest.as_ref().map_or(true, |(t, _)| mt > *t) {
                newest = Some((mt, p));
            }
        }
    }
    let path = match newest {
        Some((_, p)) => p,
        None => return present,
    };
    let parsed: Option<serde_json::Value> = fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    if let Some(obj) = parsed
        .as_ref()
        .and_then(|v| v.get("text_by_custom_id"))
        .and_then(|m| m.as_object())
    {
        for (cid, text) in obj {
            // "present" mirrors finalize_batch_job's `if text:` truthiness — a
            // non-empty translated string. An empty/whitespace value is a miss.
            if text.as_str().map_or(false, |s| !s.trim().is_empty()) {
                present.insert(cid.clone());
            }
        }
    }
    present
}

/// `(reusable_chapters, total_chapters)` for a recoverable translate batch.
///
/// Regroups the snapshot's custom_ids back to chapter_ids via `custom_id_map`
/// — exactly as finalize_batch_job's by_chapter grouping does (jobs.py ~6197) —
/// so a chapter split into N sub-batches counts once, not N times. `total` is
/// the distinct chapter count the batch was responsible for; `reusable` is how
/// many of those have ≥1 returned (non-empty) sub-batch and so are reused free.
///
/// Falls back to the raw snapshot entry count (`total == reusable`) when
/// `custom_id_map` is unavailable (pre-D-148 books / disk-mirror-only state),
/// which still yields a correct `> 0` recoverable signal.
fn recover_chapter_counts(
    book_dir: &Path,
    custom_id_map: &HashMap<String, String>,
) -> (u32, u32) {
    let present = snapshot_present_custom_ids(book_dir);
    if custom_id_map.is_empty() {
        let n = present.len() as u32;
        return (n, n);
    }
    let total: std::collections::HashSet<&String> = custom_id_map.values().collect();
    let reusable: std::collections::HashSet<&String> = custom_id_map
        .iter()
        .filter(|(cid, _)| present.contains(*cid))
        .map(|(_, chapter_id)| chapter_id)
        .collect();
    (reusable.len() as u32, total.len() as u32)
}

/// List every registered book (a work-dir with a meta.json) joined with its
/// latest batch/job state, for the Library view.
///
/// Source of truth for "which books exist" is the work-dir scan, so books that
/// were picked but never run still appear (status "draft"). DB rows are joined
/// in for status/output. Read-only + fail-open: a missing DB or unreadable
/// meta.json degrades gracefully rather than erroring the whole list.
pub fn list_library(db_path: &Path) -> Result<Vec<LibraryEntry>, rusqlite::Error> {
    let work_dir = match db_path.parent() {
        Some(p) => p.to_path_buf(),
        None => return Ok(vec![]),
    };

    let mut batch_map: HashMap<String, _BatchRow> = HashMap::new();
    let mut job_map: HashMap<String, _JobRow> = HashMap::new();

    if let Ok(conn) = open_readonly(db_path) {
        let has_batch: bool = conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='batch_state'",
                [],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        if has_batch {
            let mut stmt = conn.prepare(
                "SELECT epub_id, status, output_path, last_check_error, updated_at,
                        provider, extra, kind, provider_batch_id
                 FROM batch_state",
            )?;
            let rows = stmt.query_map([], |row| {
                // `model` + `custom_id_map` live inside the JSON `extra` blob,
                // not as columns. Parse the blob once.
                let extra: Option<String> = row.get(6)?;
                let extra_json = extra
                    .as_deref()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
                let model = extra_json
                    .as_ref()
                    .and_then(|v| v.get("model"))
                    .and_then(|m| m.as_str())
                    .map(|s| s.to_string());
                let custom_id_map = extra_json
                    .as_ref()
                    .and_then(|v| v.get("custom_id_map"))
                    .and_then(|m| m.as_object())
                    .map(|obj| {
                        obj.iter()
                            .filter_map(|(k, v)| {
                                v.as_str().map(|s| (k.clone(), s.to_string()))
                            })
                            .collect::<HashMap<String, String>>()
                    })
                    .unwrap_or_default();
                let untranslated_blocks = extra_json
                    .as_ref()
                    .and_then(|v| v.get("untranslated_blocks"))
                    .and_then(|n| n.as_i64())
                    .unwrap_or(0);
                let provider_completed = extra_json
                    .as_ref()
                    .and_then(|v| v.get("batch_progress"))
                    .and_then(|p| p.get("completed"))
                    .and_then(|n| n.as_i64())
                    .unwrap_or(0);
                Ok((
                    row.get::<_, String>(0)?,
                    _BatchRow {
                        status: row.get(1)?,
                        kind: row.get(7)?,
                        output_path: row.get(2)?,
                        last_check_error: row.get(3)?,
                        updated_at: row.get::<_, Option<f64>>(4)?.unwrap_or(0.0),
                        provider: row.get(5)?,
                        provider_batch_id: row.get(8)?,
                        model,
                        custom_id_map,
                        untranslated_blocks,
                        provider_completed,
                    },
                ))
            })?;
            for r in rows {
                let (k, v) = r?;
                batch_map.insert(k, v);
            }
        }

        let has_job: bool = conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_state'",
                [],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        if has_job {
            let mut stmt = conn.prepare(
                "SELECT epub_id, status, output_path, target_language, error,
                        updated_at, job_kind
                 FROM job_state WHERE epub_id IS NOT NULL
                 ORDER BY updated_at ASC",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, Option<String>>(0)?,
                    _JobRow {
                        status: row.get(1)?,
                        output_path: row.get(2)?,
                        target_language: row.get(3)?,
                        error: row.get(4)?,
                        updated_at: row.get::<_, Option<f64>>(5)?.unwrap_or(0.0),
                        kind: row.get(6)?,
                    },
                ))
            })?;
            // ORDER BY updated_at ASC → the last insert per epub_id wins (latest).
            for r in rows {
                let (epub_opt, v) = r?;
                // A polish-preview is a scratch run on top of an already-"Done"
                // book (one-chapter before/after sample). Its job_state row is
                // the newest for the epub_id, so without this guard it would win
                // the `job_map` slot and mislabel the finished book (a
                // "polish_preview"/complete row with no output_path). Skip it
                // entirely — the book keeps its real translate/polish job row.
                if v.kind.as_deref() == Some("polish_preview") {
                    continue;
                }
                if let Some(epub) = epub_opt {
                    job_map.insert(epub, v);
                }
            }
        }
    }

    let read_dir = match fs::read_dir(&work_dir) {
        Ok(rd) => rd,
        Err(_) => return Ok(vec![]),
    };

    // User quality grades (epub_id -> rating), read once for the badge.
    let ratings_map = crate::ratings::read_all_at(&work_dir.join("ratings.json"));

    let mut entries: Vec<LibraryEntry> = Vec::new();
    for dirent in read_dir.flatten() {
        let path = dirent.path();
        if !path.is_dir() {
            continue;
        }
        let meta_path = path.join("meta.json");
        if !meta_path.exists() {
            continue;
        }
        let epub_id = match path.file_name().and_then(|n| n.to_str()) {
            Some(n) => n.to_string(),
            None => continue,
        };
        let meta: serde_json::Value = fs::read_to_string(&meta_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));
        let mstr = |k: &str| meta.get(k).and_then(|v| v.as_str()).map(|s| s.to_string());

        let (polish_count, polish_output_path) = scan_polish_outputs(&path);
        let polished = polish_count > 0;

        let b = batch_map.get(&epub_id);
        let j = job_map.get(&epub_id);
        let bstatus = b.and_then(|r| r.status.as_deref());
        let jstatus = j.and_then(|r| r.status.as_deref());

        // Preview-only books: a "Preview chapter" run registers a meta.json
        // folder + a job_state row (job_kind='preview') with no batch. A
        // *completed* preview is a first-class, continuable library state — the
        // frontend offers "Continue full translation", which reuses this epub_id
        // and its promoted glossary (H12). A preview that failed/cancelled left
        // nothing to continue, so it stays hidden. The one-chapter preview.epub
        // is a sample, never surfaced as the book's output_path.
        let is_preview_only =
            b.is_none() && j.and_then(|r| r.kind.as_deref()) == Some("preview");
        if is_preview_only && jstatus != Some("complete") {
            continue;
        }

        // Glossary-only books: the "Generate glossary" editor flow registers a
        // meta.json folder + a job_state row (job_kind='glossary', status='complete')
        // with no batch and no translated output. Like a completed preview, this is
        // a first-class continuable state — the frontend offers "Continue
        // translation", which reuses this epub_id and its glossary.json (including
        // any hand-edits saved in the Review-glossary editor). Without this guard
        // the generic `jstatus=="complete"` rule below would mislabel it as a
        // finished "Done" book with no output file. A failed/cancelled glossary run
        // left nothing to continue, so it stays hidden.
        //
        // A RUNNING one is shown, and that is the change: a batched glossary
        // chain can take hours, and while it ran the book appeared nowhere —
        // not here, and not on any progress screen once the window was closed.
        // It falls through to the `in_progress` arm below, which is the state it
        // is actually in; the `is_glossary_only` arm must not claim it, because
        // that arm's whole meaning is "finished, ready to continue from".
        let is_glossary_only =
            b.is_none() && j.and_then(|r| r.kind.as_deref()) == Some("glossary");
        if is_glossary_only
            && jstatus != Some("complete")
            && jstatus != Some("running")
        {
            continue;
        }

        // A finalize that FAILED leaves the batch row at ready_to_finalize on
        // purpose — startup-resume retries it (attempt n/3) — while the job row
        // says failed. Nothing is running, so the card must not say "In
        // progress" (field report 2026-10-28: a 74-chapter batch whose results
        // could not be read sat as "In progress" with no way to act on it). It
        // is a failure whose paid results still sit at the provider, i.e. the
        // recoverable-failed arm below.
        let finalize_failed =
            bstatus == Some("ready_to_finalize") && jstatus == Some("failed");
        let in_progress = !finalize_failed
            && (matches!(
                bstatus,
                Some("submitted") | Some("polling") | Some("ready_to_finalize")
            ) || matches!(jstatus, Some("running")));

        // Gap count. production_summary.json is the cross-mode source (realtime
        // writes it too, and it is the same file get_book_details and the Stats
        // scan already read); the batch row is the fallback for books finalized
        // before Python started recording it there.
        //
        // Computed HERE, above the status match, because the "completed_with_gaps
        // + recoverable" gate below must use the SAME number the card displays.
        // It used to read `b.untranslated_blocks` (the batch row) directly while
        // the display read production_summary, so the two could disagree: after a
        // targeted re-translate fixes the gaps, Python rewrites the summary to 0
        // but never touches the batch row, leaving a card that says "Done · gaps"
        // and offers a Recover that has nothing left to recover — a dead button,
        // which D-201 rule 1 forbids. One number, one source, both consumers.
        //
        // Parsed into a binding rather than consumed inline: the card's money
        // line reads cost + model out of this same blob, and re-reading the file
        // a second time would be a second chance for the two to disagree.
        let prod: Option<serde_json::Value> =
            fs::read_to_string(path.join("production_summary.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        let untranslated_blocks = prod
            .as_ref()
            .and_then(|p| {
                p.get("untranslated_blocks")
                    .and_then(serde_json::Value::as_i64)
            })
            .or_else(|| b.map(|r| r.untranslated_blocks));

        // Order matters: a recoverable failed batch is the most actionable
        // state, so it wins even if an older job row says "complete". Both batch
        // kinds are recoverable, by different criteria:
        //   - translate: its local snapshot must hold chapters to reuse (an
        //     all-missing batch persists an empty snapshot → a plain failure);
        //     the reuse/total counts drive the dialog's "X of Y reused" copy.
        //   - polish: the paid results live at the provider (~29 days) and are
        //     re-fetched + re-applied by finalize_polish_batch_job, so there's
        //     no local snapshot-reuse-count analog — recoverable as long as the
        //     batch was actually submitted (has a provider_batch_id to re-fetch).
        // recover_batch dispatches by kind (D-… session 135); `recover_kind`
        // tells the frontend which Recover dialog + journey to render.
        let batch_kind = b.and_then(|r| r.kind.as_deref()).unwrap_or("translate");
        // `&& !in_progress`: while a recover (or any job) runs for this book it
        // sets job_state status='running' (claimed in _handle_recover_batch), so
        // an in-flight recovery surfaces as "in_progress" rather than re-offering
        // "Recover" — which closes the double-recover vector and the confusing
        // "still recoverable while already recovering" state.
        // Work the PROVIDER is holding that Libyx has never fetched. A batch
        // that stopped before finalize — cancelled by the user, or failed —
        // leaves nothing on disk, so `recover_chapter_counts` answers 0 and the
        // card offered no Recover at all. The results are not gone: they sit at
        // the provider, and salvage-mode finalize re-fetches them.
        //
        // Reported from the app. A 30-request batch stood at 29 completed, 0
        // failed, when the user pressed Cancel to finish the last chapter in
        // realtime instead. Every one of those 29 was paid for, and the only
        // thing on disk was ten pages of front matter written through
        // untranslated at submit time. The card offered Resume — a fresh, fully
        // re-paid run — and nothing else.
        //
        // This is the criterion polish has always used: recoverable because
        // there is something to re-fetch, not because of what happens to be
        // cached locally. It stays narrow — a `provider_batch_id` to ask, and
        // the provider's own count saying at least one request finished, so a
        // batch cancelled while still queued is not offered a recovery that
        // would come back empty.
        //
        // …except that "at least one finished" is a question only two providers
        // answer while the batch runs. Anthropic reports every count but
        // `processing` as zero until the whole batch ends, and Google reports no
        // counts at all, so `provider_completed == 0` on those two means "not
        // readable" — and reading it as "empty" denied Recover to exactly the
        // runs that needed it. `reports_live_progress` mirrors
        // `_LIVE_PROGRESS_PROVIDERS` in app/batch_providers.py; the pair is
        // gated by tests/test_live_progress_providers_mirror.py.
        let provider_holds_results = b
            .map(|r| {
                r.provider_batch_id.is_some()
                    && (r.provider_completed > 0
                        || !reports_live_progress(r.provider.as_deref()))
            })
            .unwrap_or(false);
        let (status, recoverable, reusable_chapters, total_chapters, recover_kind) =
            if is_preview_only {
                // Completed preview (failed/cancelled already skipped above).
                ("preview".to_string(), false, None, None, None)
            } else if is_glossary_only && !in_progress {
                // Completed glossary-only run (failed/cancelled already skipped).
                //
                // `&& !in_progress` because a chain still running is admitted
                // above now. Without it this arm would label it "glossary" and
                // offer "Continue translation →" on a book whose glossary is
                // half-built — a control that acts on an artefact that is still
                // being written, which is worse than the card being absent.
                ("glossary".to_string(), false, None, None, None)
            } else if (bstatus == Some("failed") || finalize_failed) && !in_progress {
                if batch_kind == "polish" {
                    let submitted =
                        b.and_then(|r| r.provider_batch_id.as_deref()).is_some();
                    if submitted {
                        ("failed".to_string(), true, None, None, Some("polish".to_string()))
                    } else {
                        ("failed".to_string(), false, None, None, None)
                    }
                } else {
                    let (reusable, total) = b
                        .map(|r| recover_chapter_counts(&path, &r.custom_id_map))
                        .unwrap_or((0, 0));
                    if reusable > 0 {
                        ("failed".to_string(), true, Some(reusable), Some(total),
                         Some("translate".to_string()))
                    } else if provider_holds_results {
                        // Counts deliberately absent: `recover_chapter_counts`
                        // speaks in CHAPTERS and the provider's figure counts
                        // REQUESTS, which are not the same number the moment a
                        // long chapter is split across two of them. The dialog
                        // falls back to its uncounted copy, which is true of
                        // this case as it stands.
                        ("failed".to_string(), true, None, None,
                         Some("translate".to_string()))
                    } else {
                        ("failed".to_string(), false, None, None, None)
                    }
                }
            } else if in_progress {
                ("in_progress".to_string(), false, None, None, None)
            } else if bstatus == Some("finalized") || jstatus == Some("complete") {
                // A finished book that still carries EPYX-UNTRANSLATED gaps stays
                // recoverable: the user can re-Recover to retry just those blocks
                // (salvage re-attempts them — the freeze-trap fix). Translate
                // batches only; needs the local snapshot to reuse. Falls back to
                // a plain "Done" when the count is 0/absent or there's nothing to
                // reuse.
                let gaps = untranslated_blocks.unwrap_or(0);
                let batch_is_translate = b
                    .and_then(|r| r.kind.as_deref())
                    .map(|k| k != "polish")
                    .unwrap_or(true);
                let (reusable, total) = if gaps > 0 && batch_is_translate {
                    b.map(|r| recover_chapter_counts(&path, &r.custom_id_map))
                        .unwrap_or((0, 0))
                } else {
                    (0, 0)
                };
                if gaps > 0 && batch_is_translate && reusable > 0 {
                    ("completed_with_gaps".to_string(), true, Some(reusable),
                     Some(total), Some("translate".to_string()))
                } else {
                    ("completed".to_string(), false, None, None, None)
                }
            } else if bstatus == Some("cancelling") {
                // The provider has accepted the cancel and has not finished
                // acting on it. Whatever completed before the stop is billed and
                // is published only when the batch settles, so the poll loop
                // keeps the row (jobs.py, the STATUS_CANCELLING branch) and
                // writes `cancelled` when it lands — which is when Recover
                // appears.
                //
                // This status had NO arm here at all, and is not in
                // `in_progress` either, so the row fell through to
                // `jstatus == "cancelled"` and drew a plain Cancelled card with
                // no Recover — and then, up to half an hour later (measured: 35
                // minutes on OpenAI), the card silently grew a Recover button
                // with nothing having told anyone. D-566 made this the normal
                // path on Anthropic rather than a rare one, which turned a
                // corner case into the ordinary experience of pressing Cancel.
                //
                // Not recoverable YET, deliberately: there is nothing to
                // re-fetch until the provider settles. The card's job here is
                // to say that something is still coming.
                ("stopping".to_string(), false, None, None, None)
            } else if bstatus == Some("cancelled")
                && !in_progress
                && batch_kind != "polish"
            {
                // A translate batch cancelled DURING finalize (the user pressed
                // Cancel mid-rescue) still has its paid results in the local
                // batch_raw snapshot, plus every chapter finalize already wrote.
                // Cancelling must not strand them: offer the same one-click
                // Recover as a failed batch — but keep the neutral "Cancelled"
                // status (a user-initiated stop, not an error). Without this,
                // Cancel was strictly worse than letting the rescue fail on its
                // own: "failed" got Recover (finish ~free from the snapshot)
                // while "cancelled" only got Resume (re-translate at new cost).
                // A cancel from BEFORE any results were fetched has no
                // snapshot → reusable == 0 → and then `provider_holds_results`
                // decides: work finished at the provider is offered a Recover
                // that re-fetches it, and a batch cancelled while still queued
                // stays a plain continuable cancelled card.
                // Polish keeps today's behavior: it has no local-snapshot gate,
                // so a provider-side-cancelled polish batch could offer a
                // Recover that re-polishes everything at realtime rates.
                let (reusable, total) = b
                    .map(|r| recover_chapter_counts(&path, &r.custom_id_map))
                    .unwrap_or((0, 0));
                if reusable > 0 {
                    ("cancelled".to_string(), true, Some(reusable), Some(total),
                     Some("translate".to_string()))
                } else if provider_holds_results {
                    // The case the comment above used to hand-wave as "no
                    // snapshot → a plain continuable cancelled card". It is not
                    // plain: the provider is holding finished, paid work, and
                    // the card was sending the user to buy it a second time.
                    ("cancelled".to_string(), true, None, None,
                     Some("translate".to_string()))
                } else {
                    ("cancelled".to_string(), false, None, None, None)
                }
            } else if jstatus == Some("cancelled") {
                // User-initiated stop — a neutral "Cancelled" chip, not a red
                // error. Distinct from interrupted (app/quit kill) and failed.
                ("cancelled".to_string(), false, None, None, None)
            } else if jstatus == Some("interrupted") || jstatus == Some("dismissed") {
                // 'dismissed' is 'interrupted' with the boot banner hidden, and
                // nothing but `dismiss_interrupted_job` (this file) ever writes
                // it — Python has no such status. It had no arm here, so the row
                // fell through every one of them to "draft" below, and "draft" is
                // in the frontend's CHAPTERS_HIDDEN set: the Chapters button is
                // the only control on a card that calls
                // continueTranslationFromLibrary, so hiding the banner took away
                // the last door to the chapters the run had already paid for
                // (and re-dropping the EPUB cannot recover them — `new_book`
                // mints a fresh epub_id).
                //
                // The banner's own contract says this is not what it means:
                // "Dismiss — marks the job 'dismissed' in the DB so it won't
                // reappear. Discard — deletes the work directory." Hide the
                // nag, keep the work. The banner stays hidden either way —
                // `get_interrupted_jobs` selects status='interrupted' only.
                ("interrupted".to_string(), false, None, None, None)
            } else if jstatus == Some("failed") {
                ("failed".to_string(), false, None, None, None)
            } else {
                ("draft".to_string(), false, None, None, None)
            };

        // Preview entries never surface preview.epub as the book output — it's a
        // one-chapter sample, and the file is discarded when the run starts.
        //
        // A POLISH output is not this field's answer either, and that is not a
        // nicety. `batch_state.epub_id` is the PRIMARY KEY, so the row is a
        // mutable per-book slot rather than a per-run record: a polish batch
        // overwrites the translate batch's `kind` and `output_path` (the tell in
        // the stored data is that every such row carries a `finalized_at`
        // EARLIER than its own `submitted_at`, left over from the translate).
        // `job_map` is last-writer-wins, so the polish job's row buries the
        // translate's path too. On the reference library that put a
        // `(Polished)` path in this field for 25 of 64 completed books, and the
        // frontend's own dedupe (`b.output_path !== b.polish_output_path`,
        // main.ts) could not fire on 23 of them because the two are different
        // files by construction: this one is the user's SAVE-DIALOG destination,
        // `polish_output_path` is `scan_polish_outputs`' work-dir copy with a
        // sanitized filename. So the card drew a "Show in Finder" button next to
        // "Show polished", both revealing the polish, the first labelled as
        // though it were the translation.
        //
        // Answering None rather than digging the translate path out of an older
        // job row, and the measurement is the whole argument: of those 25 books
        // the translate output is gone from disk on 24 (the user keeps the
        // polished file and clears the intermediate), so recovering it would
        // trade a mislabelled button for a dead one — D-201 rule 1. The
        // user-destination polish copy is missing on 21 of 25 for the same
        // reason, while `scan_polish_outputs`' work-dir copy is present on 30 of
        // 30 polished books. One button, pointing at a file that exists.
        // Two facts make a path a polish output, and both are needed: the batch
        // row SAYS it is one (authoritative, and the only signal that survives
        // the user renaming the file in the save dialog), or the filename says so
        // (the only signal available for a realtime polish, which leaves no batch
        // row at all). One filter applies both, so neither the batch path nor the
        // job path can slip past on the half the other covers.
        let polish_dest = b
            .filter(|r| r.kind.as_deref() == Some("polish"))
            .and_then(|r| r.output_path.as_deref());
        //
        // And it has to still be there. The stored path is where the file was
        // WRITTEN, months ago; the frontend renders a "Show in Finder" button
        // from its mere presence and swallows `reveal_in_finder`'s failure in a
        // bare `catch {}`, so a moved or deleted file leaves a button that does
        // nothing at all, with no feedback — the dead control D-201 rule 1
        // forbids. Measured on the reference library: 29 of 88 entries pointed at
        // a file that no longer existed, leaving 7 working Reveal buttons of the
        // 36 offered. These are the plain translations, cleared away once the
        // polished version existed — the same user behaviour that made
        // "recover the translate path" the wrong answer above.
        //
        // One `stat` per book, beside the several file reads this loop already
        // does (both summaries, the polish-output scan, sometimes glossary.json).
        // `polish_output_path` needs no such check: it comes from a work-dir
        // read_dir, so it existed a microsecond ago by construction.
        let output_path = if is_preview_only || is_glossary_only {
            None
        } else {
            b.and_then(|r| r.output_path.clone())
                .or_else(|| j.and_then(|r| r.output_path.clone()))
                .filter(|p| {
                    !looks_like_polish_output(p) && Some(p.as_str()) != polish_dest
                })
                .filter(|p| Path::new(p).is_file())
        };
        let error = if bstatus == Some("failed") {
            b.and_then(|r| r.last_check_error.clone())
        } else {
            j.and_then(|r| r.error.clone())
        };
        let updated_at = b
            .map(|r| r.updated_at)
            .unwrap_or(0.0)
            .max(j.map(|r| r.updated_at).unwrap_or(0.0));

        // Preview, glossary-only, and user-cancelled cards render the glossary
        // badge (what a "Continue"/"Resume" run reuses) — skip the file read for
        // every other state. A cancelled translate keeps its on-disk glossary.json
        // (the glossary pass finished before the user stopped the run) plus any
        // chapters already translated, so it's continuable exactly like a preview:
        // Continue reuses the glossary and the translate loop's per-chapter
        // resume-skip picks up where it left off. Without this flag a cancelled run
        // was a Library dead end (Details + Delete only, no Continue/Edit glossary).
        //
        // `!in_progress` on the glossary arm, and it is load-bearing rather than
        // tidy. The frontend offers "Edit glossary" on
        // `has_glossary || status !== "in_progress"`, whose own comment says the
        // button is "not offered while a job is running: the editor writes
        // glossary.json, which that job may be reading". That held only because
        // no in-progress book ever reached `glossary_flags` — every other arm
        // here excludes them. Admitting a running chain above would have broken
        // it silently: Pass 1a writes a glossary a minute in, the flag flips
        // true, and the editor is offered on top of a file three more stages are
        // still writing.
        let (has_glossary, glossary_voice_style, glossary_terms, glossary_extract_model) =
            if is_preview_only
                || (is_glossary_only && !in_progress)
                || status == "cancelled"
            {
                glossary_flags(&path)
            } else {
                (false, false, false, None)
            };

        // Money line. `jf`/`js` pull a number / a non-blank string out of a
        // summary blob; both summaries use the same key names, so one pair of
        // readers serves both.
        let jf = |v: Option<&serde_json::Value>, k: &str| {
            v.and_then(|p| p.get(k)).and_then(serde_json::Value::as_f64)
        };
        let js = |v: Option<&serde_json::Value>, k: &str| {
            v.and_then(|p| p.get(k))
                .and_then(|x| x.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        // Read unconditionally, exactly as `get_book_details` and `compute_stats`
        // read it. Gating on `polished` (a scan for "(Polished)" EPUBs) looked
        // like a free optimisation and was a disagreement: delete the polished
        // file from Finder and the summary stays, so the Details panel would go
        // on showing a Polish section while the card had dropped its line. A
        // missing file is one failed open, which is what the Stats scan already
        // pays for every book.
        let polish_sum: Option<serde_json::Value> =
            fs::read_to_string(path.join("polish_summary.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        // Glossary spend has exactly one source per book, chosen by whether a
        // translate has run: the summary's folded copy if it has, the raw
        // calibration records if it hasn't. Never both — that would bill the
        // same passes twice on one card.
        let (glossary_only_cost_usd, glossary_only_model) = if prod.is_none() {
            (
                glossary_calibration_total_usd(&work_dir, &epub_id, &path),
                glossary_extract_model.clone(),
            )
        } else {
            (None, None)
        };

        // What a Resume on this card would be resuming. Derived after the status
        // match rather than threaded through all nine of its arms: only the two
        // stopped states can be continued, and for every other status the answer
        // is "nothing", which is exactly what None says.
        let continue_kind = match status.as_str() {
            "cancelled" | "interrupted" => {
                j.and_then(|r| r.kind.as_deref()).map(|k| k.to_string())
            }
            _ => None,
        };

        let rating = ratings_map
            .get(&epub_id)
            .and_then(|br| br.translate.as_ref())
            .map(|r| r.rating.clone());
        let polish_rating = ratings_map
            .get(&epub_id)
            .and_then(|br| br.polish.as_ref())
            .map(|r| r.rating.clone());
        entries.push(LibraryEntry {
            epub_id,
            title: mstr("title"),
            author: mstr("author"),
            language: mstr("language"),
            uploaded_at: mstr("uploaded_at"),
            status,
            recoverable,
            output_path,
            target_language: j.and_then(|r| r.target_language.clone()),
            error,
            provider: b.and_then(|r| r.provider.clone()),
            model: b.and_then(|r| r.model.clone()),
            polished,
            polish_count,
            polish_output_path,
            reusable_chapters,
            total_chapters,
            recover_kind,
            continue_kind,
            has_glossary,
            glossary_voice_style,
            glossary_terms,
            translate_cost_usd: jf(prod.as_ref(), "cost_usd"),
            translate_cost_eur: jf(prod.as_ref(), "cost_eur"),
            glossary_cost_usd: jf(prod.as_ref(), "glossary_cost_usd"),
            translate_model: js(prod.as_ref(), "model"),
            translate_model_label: js(prod.as_ref(), "model_label"),
            polish_cost_usd: jf(polish_sum.as_ref(), "cost_usd"),
            polish_cost_eur: jf(polish_sum.as_ref(), "cost_eur"),
            polish_model: js(polish_sum.as_ref(), "model"),
            polish_model_label: js(polish_sum.as_ref(), "model_label"),
            glossary_only_cost_usd,
            glossary_only_model,
            untranslated_blocks,
            updated_at,
            rating,
            polish_rating,
        });
    }

    entries.sort_by(|a, b| {
        b.updated_at
            .partial_cmp(&a.updated_at)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(entries)
}

/// Per-request batch counts for the in-app progress box.
///
/// `Some` only for providers that expose per-request counts (Anthropic,
/// OpenAI, Mistral). Parsed from `batch_state.extra.batch_progress`, written by
/// the Python poll loop on each pending check.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct BatchCounts {
    pub total:     i64,
    pub completed: i64,
    pub succeeded: i64,
    pub failed:    i64,
    /// Unix seconds when the provider was last probed for these counts.
    pub checked_at: Option<f64>,
    /// Has the provider actually begun, as distinct from having accepted the
    /// work? `check_batch_status` folds QUEUED and RUNNING into one `pending`
    /// because the poller treats them alike; a user does not. `None` means this
    /// provider gives no such signal (Anthropic, Google) — the UI must then keep
    /// its vaguer wording rather than guess. See `_mistral_started` in
    /// app/batch_providers.py for the incident that motivated it.
    #[serde(default)]
    pub started: Option<bool>,
}

/// What one tiny realtime call to the batch's model answered on the last health
/// check — Gemini only (D-686). Google's batch service retries a 503 inside the
/// job and reports nothing about it while the job runs, so this is the one sign
/// the screen can give that the model is overloaded. It describes the model on
/// this key, not this batch; parsed from `batch_state.extra.provider_health`.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct ProviderHealth {
    /// `ok` | `overloaded` | `unknown`.
    pub state: String,
    #[serde(default)]
    pub code: Option<i64>,
    #[serde(default)]
    pub checked_at: Option<f64>,
}

/// Progress snapshot for a running batch, keyed by `epub_id`.
///
/// `counts` is `None` for Google Gemini (its batch API reports no per-request
/// counts) — the UI then shows the coarse `last_provider_status` instead.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct BatchProgress {
    pub epub_id:              String,
    pub provider:             Option<String>,
    /// `batch_state.kind`: translate | polish — drives the box's verb.
    pub kind:                 Option<String>,
    /// The model actually running, from `batch_state.extra.model`. The box has
    /// always named the provider and never the model — on a run where the model
    /// IS the cost lever, and the wait can be hours, that is the one fact the
    /// screen was missing about what it is doing.
    pub model:                Option<String>,
    /// The provider's own id for this batch. The one string a user can take to
    /// the provider's console to see what Libyx cannot show them — and until
    /// now it existed only inside Save diagnostics.
    pub provider_batch_id:    Option<String>,
    /// `batch_state.status`: submitted | polling | ready_to_finalize | …
    pub status:               Option<String>,
    /// Coarse provider state: pending | completed | failed.
    pub last_provider_status: Option<String>,
    /// Why the most recent poll did not reach the provider — `no_api_key`, a
    /// 5xx, a timeout (`app/jobs.py`, the two writers around the check) — or
    /// `None` when the last one landed, which the poll's success branch now
    /// writes explicitly.
    ///
    /// The glossary chain's sibling reader has forwarded this since it was
    /// built and this one did not, so a translate run whose polls were failing
    /// looked exactly like one being watched: "Last checked 12m ago · next
    /// check in 4m", with nothing saying the last four checks never arrived.
    pub last_check_error:     Option<String>,
    /// Chapter count submitted to the batch (user-facing denominator).
    pub total_chapters:       Option<i64>,
    pub updated_at:           Option<f64>,
    /// Unix ts of the next scheduled provider poll (`batch_state.next_check_at`).
    /// Lets the UI say "next check in ~1m" instead of a vague "every few minutes".
    pub next_check_at:        Option<f64>,
    pub counts:               Option<BatchCounts>,
    /// The last Gemini model health check, or `None` where none has run.
    pub provider_health:      Option<ProviderHealth>,
}

/// Read batch progress for a running job (`job_id`) from `batch_state`.
///
/// Keyed by `job_id` (a `batch_state` column) so callers can reuse the same id
/// they pass to `get_job_status`. Opens a read-only connection per call.
/// Returns `Ok(None)` — never `Err` — when the `batch_state` table does not
/// exist yet or no row matches.
pub fn read_batch_progress(
    db_path: &Path,
    job_id: &str,
) -> Result<Option<BatchProgress>, rusqlite::Error> {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };

    let table_exists: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='batch_state'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if !table_exists {
        return Ok(None);
    }

    conn.query_row(
        "SELECT epub_id, provider, kind, status, last_provider_status,
                total_chapters, updated_at, next_check_at, extra,
                last_check_error, provider_batch_id
         FROM batch_state WHERE job_id = ?1
         ORDER BY updated_at DESC LIMIT 1",
        params![job_id],
        |row| {
            // Counts and the model both live in `extra` (JSON). Any parse
            // failure or absent key degrades to None — never an error.
            let extra: Option<String> = row.get(8)?;
            let extra_json = extra
                .as_deref()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
            let counts = extra_json
                .as_ref()
                .and_then(|v| v.get("batch_progress").cloned())
                .and_then(|bp| serde_json::from_value::<BatchCounts>(bp).ok());
            let model = extra_json
                .as_ref()
                .and_then(|v| v.get("model"))
                .and_then(|m| m.as_str())
                .map(|s| s.to_string());
            let provider_health = extra_json
                .as_ref()
                .and_then(|v| v.get("provider_health").cloned())
                .and_then(|h| serde_json::from_value::<ProviderHealth>(h).ok());
            Ok(BatchProgress {
                epub_id:              row.get(0)?,
                provider:             row.get(1)?,
                kind:                 row.get(2)?,
                model,
                provider_batch_id:    row.get(10)?,
                status:               row.get(3)?,
                last_provider_status: row.get(4)?,
                last_check_error:     row.get(9)?,
                total_chapters:       row.get(5)?,
                updated_at:           row.get(6)?,
                next_check_at:        row.get(7)?,
                counts,
                provider_health,
            })
        },
    )
    .optional()
}

/// Progress snapshot for a running *glossary chain*, keyed by `job_id`.
///
/// The glossary chain is not one batch but a sequence of them — Pass 1a →
/// candidates → term slices → top-ups → Pass 1b — and its rows live in
/// `glossary_batch_state`, a different table from translate's `batch_state` (see
/// the long note at `job_runner._GLOSSARY_BATCH_STATE_DDL` for why). So this is a
/// sibling of `read_batch_progress` rather than a parameter on it: same shape of
/// answer, different table, and two extra facts a chain has that a single batch
/// does not — which stage it is on, and what the chain has spent so far.
///
/// Every field here was already being written on every submit and every poll.
/// Nothing in the app read them until this existed, which is why a batched
/// glossary showed one unchanging sentence for the whole run.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct GlossaryChainProgress {
    pub epub_id: String,
    /// `submitted | polling | ready_to_collect | failed | cancelled`.
    pub status: Option<String>,
    /// The stage this row is on: `pass1a | candidates | terms | topups | pass1b`.
    pub stage: Option<String>,
    /// 1-based position of `stage` within `stage_plan`.
    pub stage_index: Option<i64>,
    pub stage_total: Option<i64>,
    /// The stages this run owes, in submission order — from `extra.stage_plan`.
    ///
    /// The UI draws its stations from THIS and not from a hardcoded five: the
    /// plan varies with the user's field selection (`plan_for`), and a screen
    /// that assumed the full chain would promise a term pass a names-only run
    /// never buys. Same lesson as D-324's third bug.
    pub stage_plan: Option<Vec<String>>,
    pub provider: Option<String>,
    pub model: Option<String>,
    /// How many requests this stage submitted. 1 for every stage except the term
    /// pass, which slices the whole book into up to twelve.
    pub request_count: Option<i64>,
    /// When THIS stage was submitted (not when the chain started) — the honest
    /// denominator for "the provider has had this for N minutes".
    pub submitted_at: Option<f64>,
    pub next_check_at: Option<f64>,
    pub last_provider_status: Option<String>,
    pub last_check_error: Option<String>,
    pub updated_at: Option<f64>,
    /// Per-request counts from `extra.batch_progress`, same shape and same
    /// origin as a translate batch's. `None` on providers that report none.
    pub counts: Option<BatchCounts>,
    /// What the chain has spent so far, in USD, summed across collected stages.
    /// `None` means "no figure" — an unpriced bucket or nothing collected yet —
    /// never "free" (D-230). Priced in Python (`_record_stage_spend`) because
    /// the discount rules live there.
    pub chain_cost_usd: Option<f64>,
}

/// The book a glossary chain is currently running for, if any.
///
/// `get_active_batch`'s sibling, and the boot-time entry point that
/// `read_glossary_chain_progress` cannot be: a reopened window knows no job id.
/// Without this, a chain in flight was restorable in principle and unreachable
/// in practice — the sidecar picked it up and finished it correctly, while the
/// app showed no sign that anything was running.
///
/// `ready_to_collect` is in the set. Those results are paid for and sitting at
/// the provider, and the startup sweep dispatches a collect for them, so the
/// screen should be up while that happens.
pub fn get_active_glossary_chain(
    db_path: &Path,
) -> Result<Option<ActiveGlossaryChain>, rusqlite::Error> {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };

    let table_exists: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master
             WHERE type='table' AND name='glossary_batch_state'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if !table_exists {
        return Ok(None);
    }

    conn.query_row(
        "SELECT epub_id, job_id, provider, submitted_at, stage
         FROM glossary_batch_state
         WHERE status IN ('submitted','polling','ready_to_collect')
           AND job_id IS NOT NULL
         ORDER BY updated_at DESC
         LIMIT 1",
        [],
        |row| {
            Ok(ActiveGlossaryChain {
                epub_id: row.get(0)?,
                job_id: row.get(1)?,
                provider: row.get(2)?,
                submitted_at: row.get(3)?,
                stage: row.get(4)?,
            })
        },
    )
    .optional()
}

/// A glossary chain that is still running, for the boot-time restore.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct ActiveGlossaryChain {
    pub epub_id: String,
    pub job_id: Option<String>,
    pub provider: Option<String>,
    /// Unix seconds, this STAGE's submit time (Python `time.time()` origin).
    pub submitted_at: Option<f64>,
    pub stage: Option<String>,
}

/// Read glossary-chain progress for a running job (`job_id`).
///
/// Keyed by `job_id` like `read_batch_progress`, though the table's primary key
/// is `epub_id` — the caller has the job id and one chain runs per job.
/// Returns `Ok(None)` — never `Err` — when the table is absent or no row
/// matches, which is also the signal that this run is NOT in the queue.
pub fn read_glossary_chain_progress(
    db_path: &Path,
    job_id: &str,
) -> Result<Option<GlossaryChainProgress>, rusqlite::Error> {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };

    let table_exists: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master
             WHERE type='table' AND name='glossary_batch_state'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if !table_exists {
        return Ok(None);
    }

    conn.query_row(
        "SELECT epub_id, status, stage, stage_index, stage_total, provider,
                model, request_count, submitted_at, next_check_at,
                last_provider_status, last_check_error, updated_at, extra
         FROM glossary_batch_state WHERE job_id = ?1
         ORDER BY updated_at DESC LIMIT 1",
        params![job_id],
        |row| {
            // stage_plan, batch_progress and chain_cost_usd all live in the
            // extra blob. Any parse failure degrades each to None — never an
            // error, matching read_batch_progress.
            let extra: Option<serde_json::Value> = row
                .get::<_, Option<String>>(13)?
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok());
            let stage_plan = extra.as_ref().and_then(|v| {
                v.get("stage_plan").and_then(|a| a.as_array()).map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_owned))
                        .collect()
                })
            });
            let counts = extra
                .as_ref()
                .and_then(|v| v.get("batch_progress").cloned())
                .and_then(|bp| serde_json::from_value::<BatchCounts>(bp).ok());
            let chain_cost_usd = extra
                .as_ref()
                .and_then(|v| v.get("chain_cost_usd"))
                .and_then(serde_json::Value::as_f64);
            Ok(GlossaryChainProgress {
                epub_id: row.get(0)?,
                status: row.get(1)?,
                stage: row.get(2)?,
                stage_index: row.get(3)?,
                stage_total: row.get(4)?,
                stage_plan,
                provider: row.get(5)?,
                model: row.get(6)?,
                request_count: row.get(7)?,
                submitted_at: row.get(8)?,
                next_check_at: row.get(9)?,
                last_provider_status: row.get(10)?,
                last_check_error: row.get(11)?,
                updated_at: row.get(12)?,
                counts,
                chain_cost_usd,
            })
        },
    )
    .optional()
}

/// Mark a finalized batch as seen (dismissed) by setting `seen_at = now`.
///
/// Opens a read-write connection.  `busy_timeout` is set to 5 s so a
/// transient write lock held by the Python sidecar does not cause an
/// immediate error.  The operation is a no-op if `epub_id` is not found.
pub fn mark_batch_seen(db_path: &Path, epub_id: &str) -> Result<(), rusqlite::Error> {
    let conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_millis(5000))?;
    conn.execute(
        "UPDATE batch_state SET seen_at = ?1 WHERE epub_id = ?2",
        params![now_secs(), epub_id],
    )?;
    Ok(())
}

// ── Interrupted job banners ────────────────────────────────────────────────────

/// A realtime job that was killed mid-run and whose work directory still exists.
///
/// Returned by `get_interrupted_jobs` and shown as dismissable banners at boot
/// so the user knows their work was interrupted and can choose to discard it.
#[derive(Debug, Serialize)]
pub struct InterruptedJob {
    pub job_id:          String,
    pub epub_id:         Option<String>,
    pub job_kind:        Option<String>,
    pub target_language: Option<String>,
    pub phase_label:     Option<String>,
    pub current_chapter: Option<i64>,
    pub total_chapters:  Option<i64>,
    pub updated_at:      Option<f64>,
    /// Display title from `<work_dir>/<epub_id>/meta.json`, if readable.
    pub title:           Option<String>,
    /// Why the app stopped this run, when it stopped itself (provider outage).
    /// NULL for a run the user cancelled, and for every row written before the
    /// realtime abort learned to say why — the banner simply omits the line.
    ///
    /// The result screen is the other place this surfaces, but it only exists
    /// while the app stays open on that job. A user who closes Libyx and comes
    /// back — which is exactly what someone does when a run "hangs" — sees
    /// ONLY this banner, so leaving the cause out here would have left the
    /// field bug half-fixed. See OPENROUTER_PRESET_FIELD_REPORT_INVESTIGATION F2.
    pub error:           Option<String>,
}

/// The epub_id of a job left at `status='running'` with nothing running it.
///
/// AT APP STARTUP THIS IS ALWAYS STALE, and that is the whole premise: the
/// sidecar dies with the app, and `tauri_plugin_single_instance` guarantees no
/// second Libyx is driving one. So a row still claiming to run is a run that was
/// killed — by a quit, a crash, or a force-quit.
///
/// It exists because such a row was previously reachable from NOWHERE. The
/// interrupted-job banner selects `status='interrupted'` (see
/// `get_interrupted_jobs`), and the only thing that rewrites 'running' to
/// 'interrupted' is the sidecar's own start sweep — but the sidecar was spawned
/// at boot only for work queued at a PROVIDER (a batch or a glossary chain). A
/// realtime translate is neither, so its row stayed 'running' forever, the
/// Library rendered it as `in_progress` (which offers no continue action), and
/// the chapters the user had already paid for could not be resumed from any
/// surface. Reported from a real build: a DeepSeek run stopped at chapter 10 of
/// 26 with $0.11 spent and no way back in (session 258).
///
/// Callers use this to decide whether to spawn the sidecar at startup, so the
/// sweep that already exists runs — deliberately NOT to rewrite the row here.
/// A second implementation of "what interrupted means" is how mirrors drift.
///
/// Batch rows are excluded: an in-flight batch legitimately outlives the app,
/// and `get_active_batch` claims it first at the one call site.
pub fn get_stale_running_job(db_path: &Path) -> Result<Option<String>, rusqlite::Error> {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };
    conn.query_row(
        "SELECT epub_id
           FROM job_state
          WHERE status = 'running'
            AND epub_id IS NOT NULL
            AND job_id NOT IN (
                SELECT job_id FROM batch_state
                 WHERE status IN ('submitted','polling','ready_to_finalize','cancelling')
                   AND job_id IS NOT NULL
            )
          ORDER BY updated_at DESC
          LIMIT 1",
        [],
        |row| row.get(0),
    )
    .optional()
}

/// Return all `job_state` rows with `status = 'interrupted'`, newest first.
///
/// **Both provider queues are subtracted, and that is the fix.** A row here is
/// offered to the user as a wreck: the banner's buttons are Resume, Hide and
/// "Delete book…", and Delete removes `source.epub`, `chapters/` and
/// `glossary.json`. This subtracted `batch_state` only, so a glossary chain —
/// whose batches live in their own table by deliberate design (see the comment
/// on `_ACTIVE_GLOSSARY_BATCH_STATUSES`) — was offered for deletion while its
/// paid work was still in flight at the provider. The results then land nowhere
/// and the book is gone (R9).
///
/// Timing cannot rescue it. The sidecar's own `JobRunner.start()` re-promotes
/// such a row to `running`, but that runs inside a Python cold start, while
/// `loadInterruptedJobBanners()` fires unawaited at DOMContentLoaded and never
/// looks again. The window is not narrow; it is the normal case.
///
/// Enriches each row with `title` from the book's `meta.json` when possible.
/// Opens a read-only connection per call.
pub fn get_interrupted_jobs(
    db_path: &Path,
    work_dir: &Path,
) -> Result<Vec<InterruptedJob>, rusqlite::Error> {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return Ok(vec![]),
    };

    // Each subtraction is guarded on its table existing, exactly as in
    // `running_job_lost_on_quit`: a `NOT IN (SELECT … FROM missing_table)` is an
    // error, not an empty set, and a DB written by an older build has no
    // `glossary_batch_state`. An error here would empty the banner entirely.
    let has = |name: &str| -> bool {
        conn.query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1",
            params![name],
            |_| Ok(true),
        )
        .optional()
        .unwrap_or(None)
        .unwrap_or(false)
    };

    let mut sql = String::from(
        "SELECT job_id, epub_id, job_kind, target_language, phase_label,
                current_chapter, total_chapters, updated_at, error
         FROM job_state
         WHERE status = 'interrupted'
           -- A polish_preview is a scratch, one-chapter run on top of an
           -- already-complete book. Its interrupted row must NEVER surface the
           -- interrupted-job banner, whose Discard calls delete_book and would
           -- wipe the whole (real) book — catastrophic data loss for what is
           -- only a throwaway sample. Mirrors the list_library polish_preview
           -- guard. There is nothing to resume or discard for a preview.
           AND (job_kind IS NULL OR job_kind != 'polish_preview')",
    );
    if has("batch_state") {
        sql.push_str(
            " AND job_id NOT IN (SELECT job_id FROM batch_state
                                  WHERE status IN ('submitted','polling','ready_to_finalize','cancelling')
                                    AND job_id IS NOT NULL)",
        );
    }
    if has("glossary_batch_state") {
        sql.push_str(
            " AND job_id NOT IN (SELECT job_id FROM glossary_batch_state
                                  WHERE status IN ('submitted','polling','ready_to_collect')
                                    AND job_id IS NOT NULL)",
        );
    }
    sql.push_str(" ORDER BY updated_at DESC");

    let mut stmt = conn.prepare(&sql)?;

    let rows = stmt.query_map([], |row| {
        Ok(InterruptedJob {
            job_id:          row.get(0)?,
            epub_id:         row.get(1)?,
            job_kind:        row.get(2)?,
            target_language: row.get(3)?,
            phase_label:     row.get(4)?,
            current_chapter: row.get(5)?,
            total_chapters:  row.get(6)?,
            updated_at:      row.get(7)?,
            title:           None,
            error:           row.get(8)?,
        })
    })?;

    let mut jobs: Vec<InterruptedJob> = rows.collect::<Result<_, _>>()?;

    // Enrich with title from meta.json (best-effort, never fatal).
    for job in &mut jobs {
        if let Some(epub_id) = &job.epub_id {
            let meta_path = work_dir.join(epub_id).join("meta.json");
            if let Ok(text) = std::fs::read_to_string(&meta_path) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                    job.title = v.get("title").and_then(|t| t.as_str()).map(str::to_string);
                }
            }
        }
    }

    Ok(jobs)
}

// ── Active runs ────────────────────────────────────────────────────────────

/// One job the sidecar is working on right now, with everything a Library card
/// or the running-job strip needs to describe it WITHOUT opening it.
///
/// A separate command from `list_library` on purpose. `list_library` reads
/// three JSON files off disk per book (production/polish summaries + glossary)
/// for every one of the user's books; this is polled every few seconds while a
/// run is live, and doing that through `list_library` would mean ~350 file
/// reads a tick to learn two integers. The Library keeps its own load for the
/// shelf and merges this in by `epub_id`.
///
/// Plural from the start although the frontend allows one run at a time — the
/// backend invariant has always been one job per BOOK rather than one job total
/// (`_refuse_if_book_busy`, cli/sidecar.py), so a query shaped for one would
/// have to be rewritten the moment that frontend limit lifts.
#[derive(Debug, Serialize, PartialEq)]
pub struct ActiveRun {
    pub job_id:          String,
    pub epub_id:         Option<String>,
    /// From the book's `meta.json`, best-effort. `None` for a row whose folder
    /// has gone; the caller falls back to the epub_id.
    pub title:           Option<String>,
    /// `job_state.job_kind`: translate | polish | glossary | preview | …
    pub job_kind:        Option<String>,
    /// True when a live `batch_state` row backs this job — i.e. the work is
    /// sitting at a provider rather than being done here.
    pub batch:           bool,
    pub phase:           Option<String>,
    pub phase_label:     Option<String>,
    /// The i18n key the sidecar attached to `phase_label` (`extra.phase_label_key`).
    /// The frontend prefers it and falls back to the English label, exactly as
    /// the progress channel does.
    pub phase_label_key: Option<String>,
    pub current_chapter: Option<i64>,
    pub total_chapters:  Option<i64>,
    /// 0-100, or `None` when nothing on this row can honestly produce one — a
    /// batch still queued at the provider has no numerator, and rendering that
    /// as 0 % would read as "stuck" rather than "waiting".
    pub percent:         Option<f64>,
    /// Spend recorded so far. Live during the run: the translate loop pulses
    /// `cost_usd` on the job row as chapters land.
    pub cost_usd:        Option<f64>,
    /// Unix seconds when the run started (`job_state.submitted_at`) — the
    /// elapsed clock. Not `updated_at`: that moves with every write.
    pub started_at:      Option<f64>,
    pub target_language: Option<String>,
    pub model:           Option<String>,
}

/// Every job currently at `status='running'`, newest first.
///
/// `polish_preview` is excluded for the same reason `list_library` and
/// `get_interrupted_jobs` exclude it: it is a scratch one-chapter sample on top
/// of a finished book, and surfacing it as "this book is being worked on" would
/// put a progress bar on a book that is done.
///
/// Returns `Ok(vec![])` — never `Err` — when the DB or the table is missing.
pub fn list_active_runs(
    db_path: &Path,
    work_dir: &Path,
) -> Result<Vec<ActiveRun>, rusqlite::Error> {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return Ok(vec![]),
    };
    let has_job: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_state'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if !has_job {
        return Ok(vec![]);
    }

    // Batch counts, keyed by job_id, for the rows whose work is at a provider.
    // One pass over batch_state rather than a per-run lookup: there are at most
    // a handful of rows and the alternative is N queries inside the loop.
    let mut batch_by_job: HashMap<String, (Option<BatchCounts>, Option<i64>)> = HashMap::new();
    let has_batch: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='batch_state'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if has_batch {
        let mut stmt = conn.prepare(
            "SELECT job_id, total_chapters, extra FROM batch_state
              WHERE job_id IS NOT NULL
                AND status IN ('submitted','polling','ready_to_finalize','cancelling')",
        )?;
        let rows = stmt.query_map([], |row| {
            let job_id: String = row.get(0)?;
            let total: Option<i64> = row.get(1)?;
            let extra: Option<String> = row.get(2)?;
            let counts = extra
                .as_deref()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                .and_then(|v| v.get("batch_progress").cloned())
                .and_then(|bp| serde_json::from_value::<BatchCounts>(bp).ok());
            Ok((job_id, (counts, total)))
        })?;
        for r in rows {
            let (k, v) = r?;
            batch_by_job.insert(k, v);
        }
    }

    let mut stmt = conn.prepare(
        "SELECT job_id, epub_id, job_kind, phase, phase_label, current_chapter,
                total_chapters, cost_usd, submitted_at, target_language, model, extra
           FROM job_state
          WHERE status = 'running'
            AND (job_kind IS NULL OR job_kind != 'polish_preview')
          ORDER BY updated_at DESC",
    )?;

    let rows = stmt.query_map([], |row| {
        let job_id: String = row.get(0)?;
        let extra: Option<String> = row.get(11)?;
        let extra_json = extra
            .as_deref()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
        let phase_label_key = extra_json.as_ref().and_then(|v| {
            v.get("phase_label_key")
                .and_then(|k| k.as_str())
                .map(str::to_string)
        });
        // How many chapters are FINISHED. `current_chapter` cannot answer that
        // and never could: the realtime loop overwrites it with the chapter
        // DISPATCHED (app/jobs.py, "current_chapter is the chapter DISPATCHED
        // … it leads the finished count by up to `concurrency` chapters"), so
        // with DeepSeek running eight at once the pointer reaches the total
        // while several chapters are still in the air — and this card read that
        // as 100 % done. Reported from the app: a card at "100% done · running
        // 4m" over a run the strip correctly called section 6 of 7, with the
        // longest chapter of the book still missing from disk.
        let chapters_done: Option<i64> = extra_json
            .as_ref()
            .and_then(|v| v.get("chapters_done"))
            .and_then(serde_json::Value::as_i64);
        let current_chapter: Option<i64> = row.get(5)?;
        let total_chapters: Option<i64> = row.get(6)?;
        let batch = batch_by_job.get(&job_id);

        // Which denominator tells the truth depends on where the work is.
        // While the provider holds it, the job row's chapter pointer is unset
        // or stale — the honest numbers are the provider's own counts. Once the
        // results come back and Libyx is applying them, the job row's pointer
        // takes over, which is why the batch arm is tried first and falls
        // through rather than short-circuiting to None.
        let percent = batch
            .and_then(|(counts, total)| {
                let c = counts.as_ref()?;
                let denom = if c.total > 0 { c.total } else { (*total)? };
                if denom <= 0 {
                    return None;
                }
                Some((c.completed as f64 / denom as f64) * 100.0)
            })
            // `chapters_done` first, `current_chapter` only for a row that does
            // not carry it — a polish run (whose loop writes the finished count
            // into the pointer and never the dispatched one), a batch applying
            // its results one at a time, or a job started by an older build.
            // The fallback is the old behaviour exactly, so nothing that was
            // right before becomes wrong now.
            .or_else(|| match (chapters_done.or(current_chapter), total_chapters) {
                (Some(cur), Some(tot)) if tot > 0 => Some((cur as f64 / tot as f64) * 100.0),
                _ => None,
            })
            .map(|p| p.clamp(0.0, 100.0));

        Ok(ActiveRun {
            job_id,
            epub_id: row.get(1)?,
            title: None,
            job_kind: row.get(2)?,
            batch: batch.is_some(),
            phase: row.get(3)?,
            phase_label: row.get(4)?,
            phase_label_key,
            current_chapter,
            total_chapters,
            percent,
            cost_usd: row.get(7)?,
            started_at: row.get(8)?,
            target_language: row.get(9)?,
            model: row.get(10)?,
        })
    })?;

    let mut runs: Vec<ActiveRun> = rows.collect::<Result<_, _>>()?;
    for run in &mut runs {
        if let Some(epub_id) = &run.epub_id {
            if let Ok(text) = fs::read_to_string(work_dir.join(epub_id).join("meta.json")) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                    run.title = v.get("title").and_then(|t| t.as_str()).map(str::to_string);
                }
            }
        }
    }
    Ok(runs)
}

/// The `epub_id` of a running job that would NOT survive this process — or
/// `None` when everything in flight is safe to walk away from.
///
/// The distinction the quit prompt turns on. A batch and a glossary chain are
/// held by the PROVIDER: quitting loses nothing, the boot sweep picks them back
/// up, and warning about them would be a prompt with no consequence behind it.
/// A realtime run is an `asyncio.Task` inside the sidecar, and the sidecar dies
/// with the app — so quitting stops it where it stands. The chapters already
/// written stay on disk and a Resume reuses them, so this is not data loss; it
/// is the run stopping without being asked to, which only became easy to do by
/// accident once a run could be left going in the background.
///
/// Deliberately NOT `get_stale_running_job`: that one answers the same question
/// AT STARTUP, where every running row is by definition dead, and it excludes
/// only `batch_state`. Here the process is alive and a glossary chain's rows
/// live in a different table, so both queues have to be subtracted.
///
/// Returns `Ok(None)` — never `Err` — when the DB or the tables are missing.
pub fn running_job_lost_on_quit(db_path: &Path) -> Result<Option<String>, rusqlite::Error> {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };
    let has = |name: &str| -> bool {
        conn.query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1",
            params![name],
            |_| Ok(true),
        )
        .optional()
        .unwrap_or(None)
        .unwrap_or(false)
    };
    if !has("job_state") {
        return Ok(None);
    }
    // Each subtraction is guarded on its table existing: a fresh install has
    // job_state (the sidecar creates all three at start) but a DB written by an
    // older build may not have glossary_batch_state, and a `NOT IN (SELECT …)`
    // against a missing table is an error, not an empty set.
    let mut sql = String::from("SELECT epub_id FROM job_state WHERE epub_id IS NOT NULL AND ");
    sql.push_str(&orphaned_running_predicate(&conn));
    sql.push_str(" ORDER BY updated_at DESC LIMIT 1");
    conn.query_row(&sql, [], |row| row.get(0)).optional()
}

/// The WHERE body for "a `job_state` row claiming to run that nothing is
/// running": status `running`, not a scratch polish preview, and not backed by
/// work sitting at a provider in either queue.
///
/// Shared between the reader (`running_job_lost_on_quit`, which asks it to warn
/// before a quit) and the writer (`interrupt_orphaned_running_jobs`, which acts
/// on it when the sidecar dies) so the two cannot disagree about which rows are
/// orphaned. Two spellings of one rule is the mistake R6 was, and this pair sits
/// closer together than that one did.
///
/// Each subtraction is guarded on its table existing: a fresh install has
/// `job_state` but a DB written by an older build may not have
/// `glossary_batch_state`, and a `NOT IN (SELECT …)` against a missing table is
/// an error, not an empty set.
fn orphaned_running_predicate(conn: &Connection) -> String {
    let has = |name: &str| -> bool {
        conn.query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1",
            params![name],
            |_| Ok(true),
        )
        .optional()
        .unwrap_or(None)
        .unwrap_or(false)
    };
    let mut sql = String::from(
        "status = 'running'
           AND (job_kind IS NULL OR job_kind != 'polish_preview')",
    );
    if has("batch_state") {
        sql.push_str(
            " AND job_id NOT IN (SELECT job_id FROM batch_state
                                  WHERE status IN ('submitted','polling','ready_to_finalize','cancelling')
                                    AND job_id IS NOT NULL)",
        );
    }
    if has("glossary_batch_state") {
        sql.push_str(
            " AND job_id NOT IN (SELECT job_id FROM glossary_batch_state
                                  WHERE status IN ('submitted','polling','ready_to_collect')
                                    AND job_id IS NOT NULL)",
        );
    }
    sql
}

/// Flip every orphaned `running` row to `interrupted`. Returns how many moved.
///
/// Called when the sidecar dies inside a live session, which was until now
/// completely silent: the drain task logged a line, dropped the child handle,
/// and reconciled nothing. `job_state` went on saying `running`, and both
/// consumers believe it — `subscribe_progress` counts toward its 30 s give-up
/// only on a *missing* row, so a stale-but-present one resets the counter and it
/// polls a frozen row forever, and the frontend watchdog exists precisely to
/// converge on the DB. The user watched "chapter 14 of 40" that would never
/// move: no error, no Resume, no banner (R8).
///
/// Writing the row rather than emitting an event is deliberate. The row is what
/// unfreezes the progress screen AND what makes the interrupted-job banner and
/// the Library's resume action reachable; an event would do only the first, and
/// would be missed entirely when the window is closed.
///
/// `interrupted` and not `failed`: it is the same state, for the same reason,
/// that the sidecar's own start sweep would have written at the next launch —
/// this only stops the user having to relaunch to get it.
pub fn interrupt_orphaned_running_jobs(db_path: &Path) -> Result<usize, rusqlite::Error> {
    let conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_millis(5000))?;
    let has_job: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_state'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if !has_job {
        return Ok(0);
    }
    let sql = format!(
        "UPDATE job_state SET status = 'interrupted', updated_at = ?1 WHERE {}",
        orphaned_running_predicate(&conn),
    );
    conn.execute(&sql, params![now_secs()])
}

/// Flag a job cancelled, creating its row if the engine has not written one.
///
/// The mirror of `JobRunner.cancel`, and it exists for the same reason that one
/// creates the row: the start command is written into the sidecar's stdin pipe
/// before Python is ready to read it, so a job can be declared dead before it
/// has any row at all. Setting only the flag — not a status — leaves the row for
/// the engine to fill in normally if it turns out to be alive after all; what
/// matters is that `_dispatch` refuses to begin paid work for a flagged job.
///
/// Used by `subscribe_progress` when it gives up waiting for a first row. Giving
/// up while leaving the queued command armed is how a failure screen ends up
/// with a full paid translation running behind it (D-591).
pub fn cancel_job(db_path: &Path, job_id: &str) -> Result<(), rusqlite::Error> {
    let conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_millis(5000))?;
    let has_job: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_state'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if !has_job {
        // No table means the sidecar never got far enough to create one, so
        // there is no engine to stop and nothing queued that could spend.
        return Ok(());
    }
    conn.execute(
        "INSERT INTO job_state (job_id, cancelled, updated_at) VALUES (?1, 1, ?2)
         ON CONFLICT(job_id) DO UPDATE SET cancelled = 1, updated_at = ?2",
        params![job_id, now_secs()],
    )?;
    Ok(())
}

/// Mark an interrupted job as dismissed so it no longer appears in banners.
///
/// Sets `status = 'dismissed'` in `job_state`. The TEXT column has no CHECK
/// constraint so this value is safe. No-op if the job_id is not found.
///
/// **Only from `interrupted`, never from whatever the row happens to say.**
/// This is called by Hide *and* by Resume, from a banner rendered at boot and
/// never re-read — so by the time the click lands the row may well have been
/// re-promoted to `running` by the sidecar's start sweep. Writing `dismissed`
/// over that is a one-way door: the sweep only ever matches `interrupted`, so
/// the row never comes back. The book leaves the Library, and the per-book
/// guard that stops a second chain from overwriting `provider_batch_id` stops
/// protecting it — which is how the same glossary is paid for twice (R9).
pub fn dismiss_interrupted_job(db_path: &Path, job_id: &str) -> Result<(), rusqlite::Error> {
    let conn = Connection::open(db_path)?;
    conn.busy_timeout(std::time::Duration::from_millis(5000))?;
    conn.execute(
        "UPDATE job_state SET status = 'dismissed'
          WHERE job_id = ?1 AND status = 'interrupted'",
        params![job_id],
    )?;
    Ok(())
}

// ── Error report query ─────────────────────────────────────────────────────────

/// Fields needed to build a bug-report JSON for a job (failed OR stuck).
#[derive(Debug)]
pub struct JobReportData {
    pub epub_id:           Option<String>,
    pub target_language:   Option<String>,
    pub model:             Option<String>,
    pub mode:              Option<String>,
    pub glossary_mode:     Option<String>,
    pub provider:          Option<String>,
    pub error:             Option<String>,
    /// Raw JSON blob from the `extra` column — caller parses `error_traceback` out of it.
    pub extra:             Option<String>,
    // ── Progress/lifecycle fields — the diagnostic core for a *stuck* job
    //    (no error, just not advancing). All already in job_state. ──────────
    pub status:            Option<String>,
    pub phase:             Option<String>,
    pub phase_label:       Option<String>,
    pub provider_batch_id: Option<String>,
    pub submitted_at:      Option<f64>,
    pub finished_at:       Option<f64>,
    pub total_chapters:    Option<i64>,
    pub current_chapter:   Option<i64>,
    pub cost_usd:          Option<f64>,
}

/// Read the subset of `job_state` needed for `get_job_report`.
///
/// Opens a read-only connection per call. Returns `Ok(None)` when the job is
/// not found; `Err` only on genuine DB errors.
pub fn get_job_report_data(
    db_path: &Path,
    job_id: &str,
) -> Result<Option<JobReportData>, rusqlite::Error> {
    let conn = open_readonly(db_path)?;
    conn.query_row(
        "SELECT epub_id, target_language, model, mode, glossary_mode, provider, error, extra,
                status, phase, phase_label, provider_batch_id, submitted_at, finished_at,
                total_chapters, current_chapter, cost_usd
         FROM job_state WHERE job_id = ?1",
        params![job_id],
        |row| {
            Ok(JobReportData {
                epub_id:           row.get(0)?,
                target_language:   row.get(1)?,
                model:             row.get(2)?,
                mode:              row.get(3)?,
                glossary_mode:     row.get(4)?,
                provider:          row.get(5)?,
                error:             row.get(6)?,
                extra:             row.get(7)?,
                status:            row.get(8)?,
                phase:             row.get(9)?,
                phase_label:       row.get(10)?,
                provider_batch_id: row.get(11)?,
                submitted_at:      row.get(12)?,
                finished_at:       row.get(13)?,
                total_chapters:    row.get(14)?,
                current_chapter:   row.get(15)?,
                cost_usd:          row.get(16)?,
            })
        },
    )
    .optional()
}

/// The job_id of the most recently updated job, or None when there are none.
///
/// Lets the Settings bug-report auto-attach the latest job's diagnostics even
/// when the UI has no active job in memory (e.g. after a restart, or once a job
/// finished/failed and `currentJobId` was cleared). Read-only; never errors out
/// on a missing DB (the report must always succeed).
pub fn get_recent_job_id(db_path: &Path) -> Result<Option<String>, rusqlite::Error> {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };
    conn.query_row(
        "SELECT job_id FROM job_state ORDER BY updated_at DESC LIMIT 1",
        [],
        |row| row.get::<_, String>(0),
    )
    .optional()
}

// ── Local statistics (Stats view) ──────────────────────────────────────────

/// One label→count bucket in a distribution. Serialised as `{key, count}`.
#[derive(Debug, Serialize, PartialEq)]
pub struct StatCount {
    pub key: String,
    pub count: u32,
}

/// One book's title + cost, used for the cheapest / priciest headline.
#[derive(Debug, Serialize, PartialEq, Clone)]
pub struct BookCost {
    pub title: String,
    pub cost_usd: f64,
}

/// Per-model cost efficiency: how many priced books ran on `model` and what they
/// cost in aggregate / on average. Only priced books contribute (a null-cost
/// book — e.g. a custom OpenRouter id — is excluded so the average stays honest).
///
/// Reported for ONE pass at a time — see `cost_by_model` (translate + the
/// glossary that fed it) and `polish_cost_by_model`. Blending the two was the
/// original defect: the per-book total was keyed by the TRANSLATE model, so a
/// book Mistral translated for $0.14 and Opus polished for $7.10 filed all
/// $7.24 under "Mistral Large". Five models on the reference library were
/// 1.5–3.0× overstated, in the one section whose comment calls it "the
/// model-choice signal".
#[derive(Debug, Serialize, PartialEq)]
pub struct ModelCost {
    pub model: String,
    pub books: u32,
    pub total_usd: f64,
    pub avg_usd: f64,
}

/// How far this model's runs landed from what they were quoted, as a signed
/// percentage: +18 means the bill came in 18 % above the estimate.
///
/// One pass at a time, for the reason [`ModelCost`] gives — see
/// `estimate_error_by_model` (translate + its glossary) and
/// `polish_estimate_error_by_model`.
///
/// MEDIAN, not mean. A single run that hit a rescue loop or a retry storm can
/// land at several hundred percent, and a mean would carry that one book
/// forever — the question this answers is "what does a typical run on this model
/// do", which is exactly what a median asks and a mean does not.
///
/// `books` is the sample size and belongs beside the number: a median over two
/// books is a coin toss, and the reader has to be able to see that it is.
#[derive(Debug, Serialize, PartialEq)]
pub struct ModelEstimateError {
    pub model: String,
    pub books: u32,
    pub median_pct: f64,
}

/// Median of a non-empty slice. Sorts in place; even lengths take the mean of
/// the two middle values. Returns None for an empty slice rather than 0.0 —
/// "no data" and "dead on the estimate" are the two readings that must not be
/// allowed to collapse into each other.
fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    // Costs and ratios derived from them are always finite here (the callers
    // filter), so a total order by partial_cmp cannot see a NaN.
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    Some(if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    })
}

/// Per-mode wall-clock timing. Realtime durations are active work time; batch
/// durations include the provider queue wait (a batch book's elapsed time is
/// submit→finalize), so the two are reported separately rather than blended
/// into one meaningless average.
///
/// Used for BOTH passes — `time_by_mode` keys on the translate modes
/// ("standard", "batch") and `polish_time_by_mode` on the polish ones
/// ("polish-source-aware", "polish-batch"). Same shape, same rule; the pass a
/// row belongs to is which vector it is in, never something the reader has to
/// infer from the mode string.
#[derive(Debug, Serialize, PartialEq)]
pub struct ModeTime {
    pub mode: String,
    pub books: u32,
    pub total_seconds: f64,
    pub avg_seconds: f64,
}

/// One "YYYY-MM" bucket and a money figure for it.
#[derive(Debug, Serialize, PartialEq)]
pub struct MonthCost {
    pub month: String,
    pub cost_usd: f64,
    pub books: u32,
}

/// A model id and the friendly name its own run recorded for it.
///
/// The frontend's `_modelLabel` resolves an id through the model MENUS, which
/// only carry models the app currently offers — so a model rotated out of the
/// menus falls back to its raw id, and two long ids that share a prefix become
/// indistinguishable once the label column truncates them ("gemini/gemini-2.5…"
/// appearing twice, at $0.09 and $0.29, was gemini-2.5-pro and -flash).
///
/// Every summary already stores the answer: 61 of 61 production summaries on
/// the reference library carry `model_label` beside `model`. Shipping the pairs
/// the scan already read makes the historical record — not the current menu —
/// the authority for naming a historical run.
#[derive(Debug, Serialize, PartialEq)]
pub struct ModelLabel {
    pub model: String,
    pub label: String,
}

/// Quality-grade breakdown for one (model, target language) pair. `avg` is the
/// mean grade on a 1 (bad) – 3 (very_good) scale over `rated` books.
#[derive(Debug, Serialize, PartialEq)]
pub struct QualityStat {
    pub model: String,
    pub language: String,
    pub bad: u32,
    pub good: u32,
    pub very_good: u32,
    pub rated: u32,
    pub avg: f64,
}

/// One book offered as a "continue from" seed in the series picker.
#[derive(Debug, Serialize, PartialEq)]
pub struct SeriesSeed {
    pub epub_id: String,
    pub title: Option<String>,
    pub author: Option<String>,
    /// Language this book was translated into, from `meta.json`. `None` for a
    /// book translated before the field existed — the picker warns rather than
    /// hiding it, since refusing would lock those books out of the feature.
    pub target_language: Option<String>,
    pub uploaded_at: Option<String>,
    /// Counts shown on the row so the choice can be made without opening
    /// anything. `names` is the list length, not the 60 the prompt renders.
    pub names: u32,
    pub terms: u32,
    pub character_voices: u32,
    /// Whether the glossary carries voice & style (Pass 1b). A seed without it
    /// carries terminology only — worth saying, since inheriting the voice is
    /// half of what the feature promises.
    pub voice_style: bool,
}

/// Every book whose glossary could seed another volume's translation.
///
/// Pure work-dir scan — a readable `meta.json` plus a `glossary.json` that
/// parses. Deliberately NOT gated on a completed translation: a glossary-only
/// book (built, reviewed, never translated) is a perfectly good seed, and
/// `target_language` is only written once a translation runs, which is exactly
/// why a `None` there has to be tolerated rather than filtered out.
///
/// Fail-open per book: an unreadable directory is skipped, never an error for
/// the whole list. Newest first, matching the Library.
pub fn list_series_seeds(db_path: &Path) -> Vec<SeriesSeed> {
    let work_dir = match db_path.parent() {
        Some(p) => p.to_path_buf(),
        None => return vec![],
    };
    let read_dir = match fs::read_dir(&work_dir) {
        Ok(rd) => rd,
        Err(_) => return vec![],
    };

    let mut out: Vec<SeriesSeed> = Vec::new();
    for dirent in read_dir.flatten() {
        let path = dirent.path();
        if !path.is_dir() {
            continue;
        }
        let meta: serde_json::Value = match fs::read_to_string(path.join("meta.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
        {
            Some(v) => v,
            None => continue,
        };
        let glossary: serde_json::Value = match fs::read_to_string(path.join("glossary.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
        {
            Some(v) => v,
            None => continue,
        };

        let epub_id = match path.file_name().and_then(|s| s.to_str()) {
            Some(s) => s.to_string(),
            None => continue,
        };
        let text = |v: &serde_json::Value, k: &str| -> Option<String> {
            v.get(k)
                .and_then(|x| x.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
        };
        let count = |k: &str| -> u32 {
            glossary
                .get(k)
                .and_then(|v| v.as_array())
                .map(|a| a.len() as u32)
                .unwrap_or(0)
        };
        let voice_style = glossary
            .get("voice_profile")
            .and_then(|v| v.as_object())
            .map(|o| !o.is_empty())
            .unwrap_or(false)
            || count("character_voices") > 0
            || count("style_examples") > 0;

        // A glossary with nothing in it is not a seed — offering it would be a
        // row that promises carry-over and delivers none.
        if count("names") == 0 && count("terms") == 0 && !voice_style {
            continue;
        }

        out.push(SeriesSeed {
            epub_id,
            title: text(&meta, "title"),
            author: text(&meta, "author"),
            target_language: text(&meta, "target_language"),
            uploaded_at: text(&meta, "uploaded_at"),
            names: count("names"),
            terms: count("terms"),
            character_voices: count("character_voices"),
            voice_style,
        });
    }

    out.sort_by(|a, b| b.uploaded_at.cmp(&a.uploaded_at));
    out
}

/// Aggregate, fully-local translation statistics for the Stats view.
///
/// Built purely by scanning each book work-dir's `meta.json` /
/// `production_summary.json` / `polish_summary.json` — the same canonical files
/// the Library "Details" panel reads (`get_book_details`). No `job_state` query:
/// `production_summary.json` exists iff a translate pass completed, so its
/// presence is the "this book was translated" marker, and its `cost_usd` is the
/// canonical per-book figure. Reading cost from the summary files sidesteps the
/// `job_state` cost-folding ambiguity (an inline translate→polish row carries a
/// cumulative cost while a standalone polish row carries polish-only — neither
/// SUM nor MAX over rows is correct). Read-only and fail-open: an unreadable or
/// never-translated book is skipped, never errors the whole view.
#[derive(Debug, Serialize, Default, PartialEq)]
pub struct StatsSummary {
    /// Books with a completed translate (`production_summary.json` present).
    pub books_translated: u32,
    /// Sum of per-book (translate + polish) cost over books with a priced cost.
    pub total_cost_usd: f64,
    /// Books whose translate `cost_usd` was null/unpriced (e.g. custom
    /// OpenRouter ids) and which contributed nothing at all — surfaced so the
    /// headline total is honest rather than silently under-counting.
    pub books_unpriced: u32,
    /// Books whose translate was unpriced but whose POLISH was priced, so part
    /// of their spend IS in the total. Counted apart from `books_unpriced`
    /// because the two need different words: one book is missing from the
    /// figure entirely, the other is in it by half.
    pub books_partly_unpriced: u32,
    /// Mean per-book cost over priced books (`total_cost_usd / priced books`).
    /// 0.0 when no book is priced.
    pub avg_cost_usd: f64,
    /// Cheapest / priciest priced book (title + total per-book cost). None when
    /// no book is priced.
    pub cheapest_book: Option<BookCost>,
    pub priciest_book: Option<BookCost>,
    /// Total prompt-cache savings (translate + polish) across all books, in USD.
    pub total_cache_savings_usd: f64,
    /// Translation cost per model — the translate pass plus the glossary that
    /// fed it, keyed by the model that ran the translation. See [`ModelCost`].
    pub cost_by_model: Vec<ModelCost>,
    /// Polish cost per model, keyed by the model that ran the POLISH — read
    /// from `polish_summary.json`, which records it separately precisely
    /// because it is often a different (and pricier) model than the translate.
    pub polish_cost_by_model: Vec<ModelCost>,
    /// How far the pre-run quote landed from the bill, per translate model.
    ///
    /// The estimator's systematic error is the one number a BYOK user cannot get
    /// anywhere else, and it is what makes the NEXT quote worth reading — one
    /// book's overrun is noise, nine books consistently 18 % over is a
    /// correction. Both halves have been on disk per book since the estimate
    /// started being persisted; this is the only place they are compared across
    /// runs.
    ///
    /// Only books carrying BOTH figures count. `cost_estimate_usd` is absent for
    /// every run where a comparison would lie — a resume, a preview, an unpriced
    /// pass, a free-tier key — and absent entirely for books finished before the
    /// estimate was persisted, which is most of the library on the day this
    /// shipped. An empty vector is the normal early state, not a fault.
    pub estimate_error_by_model: Vec<ModelEstimateError>,
    /// The polish twin, keyed on the model that ran the polish. Kept apart from
    /// its translate sibling for the reason `polish_cost_by_model` is: a polish
    /// is quoted separately, usually on another model, and blending the two
    /// errors would describe neither.
    pub polish_estimate_error_by_model: Vec<ModelEstimateError>,
    /// Friendly names for every model id in this summary, from the runs' own
    /// records rather than the current model menus. See [`ModelLabel`].
    pub model_labels: Vec<ModelLabel>,
    /// Translate spend on books that went through a provider's batch queue.
    ///
    /// Every provider's batch discount is 50 %, so this figure is BOTH what
    /// those books cost and — under the one assumption worth stating, that the
    /// same work at realtime rates would have used the same tokens — what
    /// choosing batch saved. On the reference library it is $37.31 across 47 of
    /// 61 books, which is 54× the prompt-cache figure the tab already shows.
    ///
    /// Translate cost only: the glossary chain is queued separately and its own
    /// discount is not evidence about the translate choice this card describes.
    pub batch_translate_cost_usd: f64,
    /// Books whose translate ran in batch mode — the card's denominator.
    pub batch_books: u32,
    /// Spend per calendar month of translate completion. `by_month` carries the
    /// same buckets as COUNTS; this is what they cost, which is the question a
    /// BYOK user actually has about a habit.
    pub cost_by_month: Vec<MonthCost>,
    /// Glossary spend across every book, kept apart from the headline it is
    /// already inside. The pair `_attach_glossary_stats` writes is otherwise
    /// blended away here — and on the reference library the glossary was the
    /// LARGER half of one book's bill.
    pub total_glossary_cost_usd: f64,
    /// Chapters actually translated, summed over every book
    /// (`translatable_chapters`; front matter and other skipped items excluded).
    pub total_chapters: u64,
    /// Tokens across every pass the summaries record — translate, its glossary,
    /// and polish. Deliberately TOTALS and not a per-model split:
    /// `usage_by_model`'s keys are the provider-resolved ids
    /// ("mistral-large-latest", "gpt-4.1-2025-04-14"), a third model vocabulary
    /// that matches neither the summary's `model` nor the menus' — bridging it
    /// is the D-331 trap, and a total needs no bridge.
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    /// Total wall-clock translation time across all books with a measurable
    /// duration, in seconds (realtime + batch summed). Batch durations include
    /// the provider queue wait — see [`ModeTime`].
    pub total_translate_seconds: f64,
    /// Per-mode timing breakdown (realtime vs batch) so the averages aren't
    /// blended across two very different time scales. See [`ModeTime`].
    pub time_by_mode: Vec<ModeTime>,
    /// Total wall-clock POLISH time, in seconds, read from
    /// `polish_summary.json` — the pass's own record, written by the same
    /// `_build_run_stats` that stamps the translate one, so the timestamps mean
    /// the same thing on both sides.
    pub total_polish_seconds: f64,
    /// Per-mode POLISH timing, the twin of `time_by_mode`. Kept apart from it
    /// for the same reason `polish_cost_by_model` is kept apart from
    /// `cost_by_model`: a polish and a translation are separate purchases of
    /// separate work, and one average over both answers no question anybody
    /// asks. On the reference library the four cells are genuinely different
    /// — translate-batch 27 min/book against polish-batch 20, translate-realtime
    /// 32 against polish-realtime 41 — which is exactly the comparison a blend
    /// would erase.
    pub polish_time_by_mode: Vec<ModeTime>,
    /// Books with at least one "(Polished)" EPUB.
    pub books_polished: u32,
    pub by_language: Vec<StatCount>,
    pub by_model: Vec<StatCount>,
    pub by_provider: Vec<StatCount>,
    pub by_mode: Vec<StatCount>,
    /// Polish intensity (light/standard/strong), lower-cased; books polished
    /// without a recorded intensity bucket under "unknown".
    pub by_intensity: Vec<StatCount>,
    /// Books per calendar month of translate completion, key "YYYY-MM".
    pub by_month: Vec<StatCount>,
    /// User quality grades aggregated by (model × target language). Two phases:
    /// `translate_quality` grades the translation, `polish_quality` the polish
    /// pass. Aggregated on the model/language PINNED in each rating record
    /// (falls back to the book's current model/language when absent).
    pub translate_quality: Vec<QualityStat>,
    pub polish_quality: Vec<QualityStat>,
    /// Books with at least one grade (any phase) — denominator context.
    pub books_rated: u32,
}

/// The book's translatable-chapter count from a `production_summary.json`,
/// bounded by the book's own `total_chapters`.
///
/// `translatable_chapters` is meant to be a subset of `total_chapters` — the
/// chapters the run actually translated, front matter excluded — and Python's
/// writer increments it once per chapter, outside the sub-batch loop
/// (`jobs.py` ~8395). On runs written before that was true it counted SUB-BATCHES
/// instead (D-172, the defect D-356's E2 was withdrawn over), which makes the
/// stored number impossible: a subset cannot exceed its superset.
///
/// So the clamp is not a guess about which number is right, it is the one
/// arithmetic fact available for free — `total_chapters` sits in the same blob,
/// and on all seven affected books of the reference library's 64 it equals the
/// on-disk file count exactly. Measured there: 7 books over the bound, the worst
/// claiming 113 chapters for a 22-chapter book, and the Stats "chapters"
/// headline overstating by 145 of 2 325 (6.2 %).
///
/// A read-side guard rather than a rewrite of the stored files, for the same
/// reason `compute_stats`' polish-summary guard is one: the file is the run's own
/// record and only has to stop answering a question it cannot answer.
/// `total_chapters` absent (older summaries) → nothing to bound against, so the
/// stored value is used unchanged.
pub fn translatable_chapters(prod: &serde_json::Value) -> u64 {
    let stored = prod
        .get("translatable_chapters")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    match prod.get("total_chapters").and_then(serde_json::Value::as_u64) {
        Some(total) => stored.min(total),
        None => stored,
    }
}

/// Map a model id to its provider family, mirroring `app/models.py` grouping.
/// Used for the by-provider distribution: `production_summary.json` always
/// carries the model id, while a per-provider field isn't reliably persisted
/// for realtime books. Also used by the `set_book_rating` command to pin the
/// provider into a rating record.
pub fn provider_from_model(model: &str) -> String {
    let m = model.trim().to_lowercase();
    if let Some((prefix, _)) = m.split_once('/') {
        // "mistral/…", "gemini/…", "google/…", "openrouter/…"
        return match prefix {
            "gemini" | "google" => "google",
            other => other,
        }
        .to_string();
    }
    if m.starts_with("claude") || m.starts_with("anthropic") {
        "anthropic".to_string()
    } else if m.starts_with("gpt")
        || (m.starts_with('o') && m.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
    {
        // gpt-*, o3, o1, o4-mini
        "openai".to_string()
    } else {
        "other".to_string()
    }
}

/// Convert a Unix epoch (seconds, UTC) to a "YYYY-MM" string. Pure integer
/// civil-date math (Howard Hinnant's `civil_from_days`) so no chrono/time
/// dependency. Returns "unknown" for non-finite / non-positive input.
fn epoch_to_year_month(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "unknown".to_string();
    }
    let days = (secs as i64).div_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}")
}

/// What Libyx itself has spent on `provider` since `since` (Unix seconds).
///
/// Powers the manual-balance readout: four of six providers will not tell an
/// inference key what is left on the account, so the user types the number in
/// and this keeps it moving instead of letting it rot from the moment it was
/// entered.
///
/// Attribution is by `model`, not by the `provider` column — that column is
/// NULL on every completed row in the author's library (169 jobs), while
/// `model` is set on all but 7. The clock is `updated_at`, not `finished_at`,
/// for the same reason: `finished_at` is NULL on 138 of 169.
///
/// Returns `(spent, counted_jobs, skipped_jobs)`. `skipped_jobs` counts rows in
/// the window that could not be attributed — a null model, or a finished run
/// that recorded no cost — because a spend figure that silently under-counts is
/// worse than one that admits a gap, and the UI says so.
///
/// **Every status counts, and that is the fix.** This asked for
/// `status = 'complete'`, so a run that failed at chapter 30 of 40, or that the
/// user cancelled, or that a quit interrupted, spent real money that the balance
/// never saw. `cost_usd` is a hot column written every few chapters while the
/// run is in flight (`jobs.py::_running_cost_kwargs`), so those rows carry a
/// real figure — the filter was throwing away numbers that were right there.
/// A live `running` row counts too: its spend has already happened, and the
/// readout exists precisely to keep the typed-in balance moving rather than let
/// it rot.
///
/// No allow-list of "statuses that count", deliberately. Such a list is a second
/// spelling of a rule that lives elsewhere, and it goes stale the day a status
/// is added — which is how `cancelling` came to mean two different things
/// (D-590). The rule here is simply: a recorded cost was spent.
pub fn spend_since(db_path: &Path, provider: &str, since: f64) -> (f64, u32, u32) {
    let conn = match open_readonly(db_path) {
        Ok(c) => c,
        Err(_) => return (0.0, 0, 0),
    };
    let mut stmt = match conn.prepare(
        "SELECT model, cost_usd, status FROM job_state WHERE updated_at >= ?1",
    ) {
        Ok(s) => s,
        Err(_) => return (0.0, 0, 0),
    };
    let rows = stmt.query_map([since], |r| {
        Ok((
            r.get::<_, Option<String>>(0)?,
            r.get::<_, Option<f64>>(1)?,
            r.get::<_, Option<String>>(2)?,
        ))
    });
    let Ok(rows) = rows else {
        return (0.0, 0, 0);
    };

    let (mut spent, mut counted, mut skipped) = (0.0_f64, 0_u32, 0_u32);
    for (model, cost, status) in rows.flatten() {
        match (model, cost) {
            (Some(model), Some(cost)) if cost.is_finite() => {
                if provider_from_model(&model) == provider {
                    spent += cost;
                    counted += 1;
                }
            }
            // Unattributable INSIDE the window. Not counted as this provider's
            // spend — but not silently dropped either: it could have been.
            //
            // A row still `running` with no cost yet is the exception: it has
            // not spent anything measurable, and calling it a gap would cry
            // wolf on every job in its first seconds, which is how an honesty
            // note stops meaning anything. A FINISHED row with no cost stays a
            // gap — it did work and recorded nothing.
            _ => {
                if status.as_deref() != Some("running") {
                    skipped += 1;
                }
            }
        }
    }
    (spent, counted, skipped)
}

/// Compute fully-local translation statistics. `db_path`'s parent is the
/// work-dir whose immediate subdirectories (those with a `meta.json`) are the
/// registered books. See [`StatsSummary`] for the data-source rationale.
pub fn compute_stats(db_path: &Path) -> StatsSummary {
    let work_dir = match db_path.parent() {
        Some(p) => p.to_path_buf(),
        None => return StatsSummary::default(),
    };
    let read_dir = match fs::read_dir(&work_dir) {
        Ok(rd) => rd,
        Err(_) => return StatsSummary::default(),
    };

    let mut s = StatsSummary::default();
    let mut lang: BTreeMap<String, u32> = BTreeMap::new();
    let mut model: BTreeMap<String, u32> = BTreeMap::new();
    let mut provider: BTreeMap<String, u32> = BTreeMap::new();
    let mut mode: BTreeMap<String, u32> = BTreeMap::new();
    let mut intensity: BTreeMap<String, u32> = BTreeMap::new();
    let mut month: BTreeMap<String, u32> = BTreeMap::new();
    // Spend per month, keyed identically to `month` so the two line up.
    let mut month_cost: BTreeMap<String, f64> = BTreeMap::new();
    // Cost efficiency by model: (total_usd, book count) per model, priced books
    // only. Two maps, one per pass — a translate model is credited with the
    // translation (and its glossary), a polish model with the polish, and
    // neither is charged for the other's work.
    let mut cost_model: BTreeMap<String, (f64, u32)> = BTreeMap::new();
    let mut polish_cost_model: BTreeMap<String, (f64, u32)> = BTreeMap::new();
    // Every book's signed quote-vs-bill percentage, kept as a list per model
    // rather than a running sum: the summary is a median, and a median cannot be
    // accumulated incrementally. One list per pass, same split as the cost maps.
    let mut estimate_err: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut polish_estimate_err: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    // model id → the label its own run recorded. Both passes contribute, since
    // a polish model may never appear on the translate side.
    let mut model_label_map: BTreeMap<String, String> = BTreeMap::new();
    // Timing by mode: (total_seconds, book count), realtime + batch kept apart.
    // Two maps, one per pass — same split as the cost maps above, and for the
    // same reason: a polish is not a translation and the averages are not
    // interchangeable.
    let mut time_mode: BTreeMap<String, (f64, u32)> = BTreeMap::new();
    let mut polish_time_mode: BTreeMap<String, (f64, u32)> = BTreeMap::new();
    let mut cheapest: Option<BookCost> = None;
    let mut priciest: Option<BookCost> = None;
    // Quality grades, accumulated as [bad, good, very_good] per (model, language),
    // split by phase (translation vs polish).
    let mut qual_translate: BTreeMap<(String, String), [u32; 3]> = BTreeMap::new();
    let mut qual_polish: BTreeMap<(String, String), [u32; 3]> = BTreeMap::new();
    let ratings_map = crate::ratings::read_all_at(&work_dir.join("ratings.json"));

    // Quote vs. bill for one pass of one book, signed, in percent. Both figures
    // have to be real, and the quote has to be above zero: a percentage of
    // nothing is not a number, and zero is exactly what a run with an unpriced
    // pass or a free key would carry if one ever reached here.
    let estimate_error_pct =
        |blob: Option<&serde_json::Value>, actual: f64| -> Option<f64> {
            let est = blob?.get("cost_estimate_usd")?.as_f64()?;
            if !est.is_finite() || est <= 0.0 || !actual.is_finite() {
                return None;
            }
            Some(((actual - est) / est) * 100.0)
        };

    let read_json = |p: PathBuf| -> Option<serde_json::Value> {
        fs::read_to_string(p)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
    };

    for dirent in read_dir.flatten() {
        let path = dirent.path();
        if !path.is_dir() || !path.join("meta.json").exists() {
            continue;
        }
        // production_summary.json present ⇔ a translate pass completed.
        // A registered-but-never-translated book (draft/glossary-only) has none
        // and is not counted as a translated book.
        let prod = match read_json(path.join("production_summary.json")) {
            Some(v) => v,
            None => continue,
        };
        s.books_translated += 1;

        // A production summary that describes a POLISH run is a data anomaly,
        // and one book on the reference library has one: `238bce40569a` carries
        // mode "polish-batch", model gpt-4.1 and the polish's own cost, written
        // by a June-2026 polish-batch finalize that has since been fixed (the
        // current `finalize_polish_batch_job` calls `_save_polish_summary` and
        // never `_save_production_summary`). Its real Mistral translate
        // accounting is gone and cannot be recovered.
        //
        // Read-side guard rather than a rewrite: the file is the only surviving
        // record of that spend. What it must not do is answer TRANSLATE
        // questions — untouched it minted a "Polish-batch avg · 1" row in "time
        // per book" (a translate table), a polish-batch entry in "by mode", and
        // credited gpt-4.1 with a translation it never performed. So: it counts
        // as a translated book (it is one — the chapters exist), its cost is
        // real money and stays in the total, but its model, provider, mode and
        // timing are not evidence about translation and are left out.
        let summary_mode = prod
            .get("mode")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let describes_a_polish = summary_mode.is_some_and(|m| m.starts_with("polish"));

        // Target language ← meta.json (persist_book_target_language, all flows).
        let meta = read_json(path.join("meta.json")).unwrap_or(serde_json::Value::Null);
        let tl = meta
            .get("target_language")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Unknown")
            .to_string();
        *lang.entry(tl.clone()).or_default() += 1;

        // Model (canonical translate model) + derived provider. `None` for a
        // summary that describes a polish — its model translated nothing.
        let book_model = prod
            .get("model")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter(|_| !describes_a_polish)
            .map(str::to_string);
        let book_provider = book_model.as_deref().map(provider_from_model);
        if let Some(mdl) = book_model.as_deref() {
            *model.entry(mdl.to_string()).or_default() += 1;
            *provider.entry(book_provider.clone().unwrap()).or_default() += 1;
        }

        // User quality grades → aggregate by (model × target language), per
        // phase. Model + language come from the PINNED values in the rating
        // record (the output the user judged), falling back to the book's
        // current translate model / language when a grade predates pinning.
        let epub_id = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if let Some(br) = ratings_map.get(epub_id) {
            let grade_idx = |g: &str| match g {
                "bad" => Some(0usize),
                "good" => Some(1usize),
                "very_good" => Some(2usize),
                _ => None,
            };
            let mut counted = false;
            for (slot, acc) in [
                (&br.translate, &mut qual_translate),
                (&br.polish, &mut qual_polish),
            ] {
                let Some(r) = slot else { continue };
                let Some(idx) = grade_idx(&r.rating) else { continue };
                counted = true;
                let model = r
                    .model
                    .clone()
                    .or_else(|| book_model.clone())
                    .unwrap_or_else(|| "unknown".to_string());
                let language = r.target_language.clone().unwrap_or_else(|| tl.clone());
                acc.entry((model, language)).or_insert([0; 3])[idx] += 1;
            }
            if counted {
                s.books_rated += 1;
            }
        }
        if let Some(md) = summary_mode.filter(|_| !describes_a_polish) {
            *mode.entry(md.to_string()).or_default() += 1;
        }
        let finished_month = prod
            .get("finished_at")
            .and_then(|v| v.as_f64())
            .map(epoch_to_year_month);
        if let Some(ym) = finished_month.as_deref() {
            *month.entry(ym.to_string()).or_default() += 1;
        }

        // Cost: translate (canonical) + its glossary pass + newest polish; null
        // translate cost → unpriced (excluded from the total, counted for
        // transparency).
        //
        // The glossary term was missing here while every other consumer had it.
        // `cost_usd` in a production summary is the TRANSLATION alone; the
        // glossary pass sits beside it as `glossary_cost_usd`, and
        // `_attach_glossary_stats`' own docstring says consumers sum the two
        // ("the glossary pass is part of producing the translation, so it
        // belongs in the visible total"). The colophon sums it, the completed
        // screen's job_state.cost_usd sums it (`_job_completion_cost_usd`,
        // include_glossary=True), the Details panel sums it — Stats did not, so
        // on the reference library it under-reported the lifetime total by
        // $2.13 and quoted $0.63 for a book that billed $2.19, with the glossary
        // as the LARGER half. Four of 61 books carry the field; on those it is
        // 3–71 % of the book.
        //
        // Folded into `book_cost` — the per-book total, which is what the
        // cheapest/priciest pair and the lifetime headline are about. It is NOT
        // what the per-model tables get: those are split by pass below, so a
        // model is only ever charged for work it actually did.
        let polish = read_json(path.join("polish_summary.json"));
        let polish_cost = polish
            .as_ref()
            .and_then(|p| p.get("cost_usd"))
            .and_then(|v| v.as_f64());
        let polish_model = polish
            .as_ref()
            .and_then(|p| p.get("model"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let glossary_cost = prod
            .get("glossary_cost_usd")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        s.total_glossary_cost_usd += glossary_cost;

        // Friendly names, from each run's own record. Read from BOTH summaries
        // and keyed by the raw id, so the label survives the model leaving the
        // menus. First writer wins — identical ids carry identical labels.
        for (blob, id_key) in [(Some(&prod), "model"), (polish.as_ref(), "model")] {
            let Some(b) = blob else { continue };
            let (Some(id), Some(lbl)) = (
                b.get(id_key).and_then(|v| v.as_str()).map(str::trim)
                    .filter(|s| !s.is_empty()),
                b.get("model_label").and_then(|v| v.as_str()).map(str::trim)
                    .filter(|s| !s.is_empty()),
            ) else { continue };
            model_label_map.entry(id.to_string()).or_insert_with(|| lbl.to_string());
        }

        // The polish pass is credited to the model that RAN it, independently of
        // whether the translate half was priceable — the two are separate
        // purchases and one being unpriceable says nothing about the other.
        if let (Some(pm), Some(pc)) = (polish_model.as_deref(), polish_cost) {
            let e = polish_cost_model.entry(pm.to_string()).or_insert((0.0, 0));
            e.0 += pc;
            e.1 += 1;
            // The polish quote covers the polish pass and its reviewer, which is
            // exactly what `pc` bills — the two aggregators are shared, so no
            // glossary rides along the way it does on the translate side.
            if let Some(pct) = estimate_error_pct(polish.as_ref(), pc) {
                polish_estimate_err.entry(pm.to_string()).or_default().push(pct);
            }
        }
        // The anomalous polish-mode production summary stands in for the polish
        // summary it should have been: its model and cost DO describe a polish,
        // so they answer the polish question rather than being discarded.
        // Guarded on there being no real polish summary, which is the only shape
        // that could bill the same pass twice.
        if describes_a_polish && polish_cost.is_none() {
            if let (Some(pm), Some(pc)) = (
                prod.get("model").and_then(|v| v.as_str()).map(str::trim)
                    .filter(|s| !s.is_empty()),
                prod.get("cost_usd").and_then(|v| v.as_f64()),
            ) {
                let e = polish_cost_model.entry(pm.to_string()).or_insert((0.0, 0));
                e.0 += pc;
                e.1 += 1;
            }
        }

        let priced_translate = prod.get("cost_usd").and_then(|v| v.as_f64());

        // What this book contributes to the lifetime figure. Computed ONCE and
        // then added to both totals, because the monthly chart is the same
        // question asked per calendar month and the two must add up the same
        // book.
        //
        // They did not. The partly-unpriced arm below (an unpriced translate
        // with a priced polish) reached `total_cost_usd` and
        // `polish_cost_by_model` but not `month_cost`, whose only write lived
        // inside the priced-translate branch — so on the reference library the
        // bar chart summed to $71.14 under a headline of $73.24, missing the
        // $2.11 polish of the one book in that state (`8d031ced55c7`, finished
        // 2026-05). The book was in the month's BOOK count either way, since
        // that write was never conditional on price: 19 books, 17.79 dollars,
        // for a May that spent 19.89.
        let book_spend = match priced_translate {
            Some(c) => c + glossary_cost + polish_cost.unwrap_or(0.0),
            // An unpriced translate says nothing about the polish — see the
            // `None` arm below. `unwrap_or(0.0)` covers the both-unpriced book,
            // which contributes nothing to either total.
            None => polish_cost.unwrap_or(0.0),
        };
        s.total_cost_usd += book_spend;
        if let Some(ym) = finished_month.as_deref() {
            *month_cost.entry(ym.to_string()).or_default() += book_spend;
        }

        match priced_translate {
            Some(c) => {
                let book_cost = book_spend;
                // What the batch queue was chosen for. Translate only — the
                // glossary chain is queued on its own and says nothing about
                // this decision.
                if summary_mode == Some("batch") {
                    s.batch_translate_cost_usd += c;
                    s.batch_books += 1;
                }
                // Translation cost per model: the translate pass and the
                // glossary that fed it, and nothing else. The glossary is
                // attributed to the translate model even when it ran on another
                // one — it is bought to serve this translation, and it travels
                // with it on every other surface (`_attach_glossary_stats`).
                if let Some(mdl) = book_model.as_deref() {
                    let e = cost_model.entry(mdl.to_string()).or_insert((0.0, 0));
                    e.0 += c + glossary_cost;
                    e.1 += 1;
                    // Against the SAME total the entry above accumulates. The
                    // translate quote covers the glossary and voice passes too
                    // (they are bought to serve this translation), so comparing
                    // it against `c` alone would report every book with a
                    // glossary as far under budget. Polish is excluded from both
                    // sides: it is quoted separately and lands in the polish
                    // vector.
                    if let Some(pct) = estimate_error_pct(Some(&prod), c + glossary_cost) {
                        estimate_err.entry(mdl.to_string()).or_default().push(pct);
                    }
                }
                // Cheapest / priciest priced book (title from meta, else epub_id).
                let title = meta
                    .get("title")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(epub_id)
                    .to_string();
                let bc = BookCost { title, cost_usd: book_cost };
                // A free model being free is not an achievement, and two books
                // on the reference library cost exactly $0.00 (OpenRouter's free
                // qwen3-8b and gemini-3-flash), so "Cheapest — X  0.00" was a
                // permanent, uninformative winner. Zero-cost books stay in every
                // total; they just don't win a race about spending less.
                if bc.cost_usd > 0.0
                    && cheapest.as_ref().is_none_or(|c| bc.cost_usd < c.cost_usd)
                {
                    cheapest = Some(bc.clone());
                }
                if priciest.as_ref().is_none_or(|c| bc.cost_usd > c.cost_usd) {
                    priciest = Some(bc);
                }
            }
            // An unpriced translate says nothing about the polish. One book on
            // the reference library was translated on an unpriced llama and
            // then polished on gemini-3-pro for a real, priced $2.11 — and
            // because the whole cost arm hung off the translate's pricedness,
            // that $2.11 fell out of the lifetime total while the footnote
            // called the book merely "excluded". Its polish is in the total and
            // in the polish-by-model table (attributed above, outside this
            // match, for exactly this reason); only its translate is missing.
            //
            // The money itself is added above, with the priced case, so this arm
            // only has to say which KIND of unpriced book this is.
            None => match polish_cost {
                Some(_) => s.books_partly_unpriced += 1,
                None => s.books_unpriced += 1,
            },
        }

        // Prompt-cache savings: translate + its glossary pass + polish, summed
        // across all books. The glossary term was missing for the same reason
        // the cost one was — `_attach_glossary_stats` writes the pair
        // (`glossary_cost_usd`, `glossary_cache_savings_usd`) and the colophon
        // reads both; this read one of four. Small on the reference library
        // ($0.015), but it is the same rule, and leaving half of it fixed is how
        // the two drift apart again.
        s.total_cache_savings_usd += prod
            .get("cache_savings_usd")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        s.total_cache_savings_usd += prod
            .get("glossary_cache_savings_usd")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        s.total_cache_savings_usd += polish
            .as_ref()
            .and_then(|p| p.get("cache_savings_usd"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        // Scale: chapters and tokens. Chapters come from the count the run
        // itself decided to translate, so front matter and other skipped items
        // are not claimed as work. Tokens are summed across every usage bucket
        // the summaries carry — translate, glossary and polish — as totals only
        // (see `total_prompt_tokens` for why there is no per-model split).
        s.total_chapters += translatable_chapters(&prod);
        let mut add_usage = |blob: Option<&serde_json::Value>, key: &str| {
            let Some(map) = blob.and_then(|b| b.get(key)).and_then(|v| v.as_object()) else {
                return;
            };
            for bucket in map.values() {
                s.total_prompt_tokens += bucket
                    .get("prompt_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0);
                s.total_completion_tokens += bucket
                    .get("completion_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0);
            }
        };
        add_usage(Some(&prod), "usage_by_model");
        add_usage(Some(&prod), "glossary_usage_by_model");
        add_usage(polish.as_ref(), "usage_by_model");

        // Wall-clock duration: finished_at − started_at from production_summary.
        // Batch durations include the provider queue wait (submit→finalize) — the
        // user opted into that; realtime/batch are kept in separate buckets so the
        // averages don't blend seconds with hours.
        //
        // Skipped for a polish-mode summary: this is time-per-book for a
        // TRANSLATION, and that record times a polish. Untouched it produced the
        // "Polish-batch avg · 1" row visible in the tab.
        let started = prod.get("started_at").and_then(|v| v.as_f64());
        let finished = prod.get("finished_at").and_then(|v| v.as_f64());
        if let (Some(st), Some(fi)) = (started, finished) {
            let dur = fi - st;
            if st > 0.0 && dur.is_finite() && dur > 0.0 && !describes_a_polish {
                let mode_key = summary_mode.unwrap_or("unknown").to_string();
                s.total_translate_seconds += dur;
                let e = time_mode.entry(mode_key).or_insert((0.0, 0));
                e.0 += dur;
                e.1 += 1;
            }
        }

        // The same measurement one file over, for the polish pass.
        // `polish_summary.json` carries `started_at`/`finished_at` from the same
        // `_build_run_stats` that writes the translate summary's, and a batch
        // polish finalizes under the SUBMIT job's row (poll and recover both
        // reuse `job_id`), so `submitted_at` survives and a `polish-batch`
        // duration spans submit→finalize with the queue inside it — the same
        // semantics the translate batch bucket has, which is what makes the two
        // tables comparable row for row.
        //
        // Mirror of the `describes_a_polish` guard above, pointed the other way:
        // a polish summary whose mode does NOT name a polish is the same kind of
        // anomaly and is left out rather than filed under a pass it cannot
        // vouch for. A summary with no mode at all is different — it is a real
        // polish that really ran, only mute about how, so it is kept under
        // "unknown" where it stays visible instead of quietly shrinking a count.
        if let Some(p) = polish.as_ref() {
            let polish_mode = p
                .get("mode")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let describes_a_polish_run =
                polish_mode.is_none_or(|m| m.starts_with("polish"));
            let p_started = p.get("started_at").and_then(|v| v.as_f64());
            let p_finished = p.get("finished_at").and_then(|v| v.as_f64());
            if let (Some(st), Some(fi)) = (p_started, p_finished) {
                let dur = fi - st;
                if st > 0.0 && dur.is_finite() && dur > 0.0 && describes_a_polish_run {
                    let mode_key = polish_mode.unwrap_or("unknown").to_string();
                    s.total_polish_seconds += dur;
                    let e = polish_time_mode.entry(mode_key).or_insert((0.0, 0));
                    e.0 += dur;
                    e.1 += 1;
                }
            }
        }

        // Polish presence (file scan) + intensity (polish_summary, else unknown).
        let (polish_count, _newest) = scan_polish_outputs(&path);
        if polish_count > 0 {
            s.books_polished += 1;
            let inten = polish
                .as_ref()
                .and_then(|p| p.get("intensity"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_lowercase())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "unknown".to_string());
            *intensity.entry(inten).or_default() += 1;
        }
    }

    let to_vec = |m: BTreeMap<String, u32>| {
        m.into_iter()
            .map(|(key, count)| StatCount { key, count })
            .collect::<Vec<_>>()
    };
    s.by_language = to_vec(lang);
    s.by_model = to_vec(model);
    s.by_provider = to_vec(provider);
    s.by_mode = to_vec(mode);
    s.by_intensity = to_vec(intensity);
    s.by_month = to_vec(month);
    s.cost_by_month = s
        .by_month
        .iter()
        .map(|c| MonthCost {
            month: c.key.clone(),
            cost_usd: month_cost.get(&c.key).copied().unwrap_or(0.0),
            books: c.count,
        })
        .collect();

    // Cost efficiency: average over priced books, and per-model rollups.
    //
    // A partly-unpriced book stays in the denominator: it contributed real
    // money to the numerator (its polish), so dropping it would divide spend
    // from N books by N−1. Its average is understated by its missing translate,
    // which is the honest direction — the alternative is discarding the spend.
    let priced_books = s.books_translated.saturating_sub(s.books_unpriced);
    s.avg_cost_usd = if priced_books > 0 {
        s.total_cost_usd / priced_books as f64
    } else {
        0.0
    };
    s.cheapest_book = cheapest;
    s.priciest_book = priciest;
    let to_model_cost = |m: BTreeMap<String, (f64, u32)>| {
        m.into_iter()
            .map(|(model, (total_usd, books))| ModelCost {
                model,
                books,
                total_usd,
                avg_usd: if books > 0 { total_usd / books as f64 } else { 0.0 },
            })
            .collect::<Vec<_>>()
    };
    s.cost_by_model = to_model_cost(cost_model);
    s.polish_cost_by_model = to_model_cost(polish_cost_model);
    let to_estimate_error = |m: BTreeMap<String, Vec<f64>>| {
        m.into_iter()
            .filter_map(|(model, mut pcts)| {
                let books = pcts.len() as u32;
                median(&mut pcts).map(|median_pct| ModelEstimateError {
                    model,
                    books,
                    median_pct,
                })
            })
            .collect::<Vec<_>>()
    };
    s.estimate_error_by_model = to_estimate_error(estimate_err);
    s.polish_estimate_error_by_model = to_estimate_error(polish_estimate_err);
    s.model_labels = model_label_map
        .into_iter()
        .map(|(model, label)| ModelLabel { model, label })
        .collect();
    let to_mode_time = |m: BTreeMap<String, (f64, u32)>| {
        m.into_iter()
            .map(|(mode, (total_seconds, books))| ModeTime {
                mode,
                books,
                total_seconds,
                avg_seconds: if books > 0 { total_seconds / books as f64 } else { 0.0 },
            })
            .collect::<Vec<_>>()
    };
    s.time_by_mode = to_mode_time(time_mode);
    s.polish_time_by_mode = to_mode_time(polish_time_mode);

    let to_quality = |m: BTreeMap<(String, String), [u32; 3]>| {
        m.into_iter()
            .map(|((model, language), [bad, good, very_good])| {
                let rated = bad + good + very_good;
                let avg = if rated > 0 {
                    (bad + good * 2 + very_good * 3) as f64 / rated as f64
                } else {
                    0.0
                };
                QualityStat { model, language, bad, good, very_good, rated, avg }
            })
            .collect::<Vec<_>>()
    };
    s.translate_quality = to_quality(qual_translate);
    s.polish_quality = to_quality(qual_polish);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    // Creates a temp file DB with the production job_state schema.
    // Returns (NamedTempFile, write Connection) — caller must keep the file
    // alive for the duration of the test.
    fn temp_db() -> (tempfile::NamedTempFile, Connection) {
        let f = tempfile::NamedTempFile::new().unwrap();
        let conn = Connection::open(f.path()).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id            TEXT PRIMARY KEY,
                status            TEXT,
                phase             TEXT,
                phase_label       TEXT,
                epub_id           TEXT,
                job_kind          TEXT,
                target_language   TEXT,
                model             TEXT,
                mode              TEXT,
                glossary_mode     TEXT,
                provider          TEXT,
                provider_batch_id TEXT,
                submitted_at      REAL,
                finished_at       REAL,
                cancelled         INTEGER NOT NULL DEFAULT 0,
                current_chapter   INTEGER,
                total_chapters    INTEGER,
                error             TEXT,
                output_path       TEXT,
                usage_by_model    TEXT,
                glossary_cost_usd REAL,
                cost_usd          REAL,
                extra             TEXT NOT NULL DEFAULT '{}',
                updated_at        REAL NOT NULL
            )",
        )
        .unwrap();
        (f, conn)
    }

    /// The watchdog reconciles a job's UI from `get_job_status` when the Rust
    /// progress channel dies, and it now reads the wrong-language flag out of
    /// `extra` — which only works because this query has always selected the
    /// column. Pinned because dropping `extra` from the SELECT would compile
    /// fine and silently return the guard to invisible.
    #[test]
    fn get_job_status_returns_the_extra_blob() {
        let (file, conn) = temp_db();
        let t = now_secs();
        conn.execute(
            "INSERT INTO job_state (job_id, status, extra, updated_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![
                "wl-job",
                "running",
                r#"{"wrong_language_indices":[0,2],
                    "wrong_language_detail":{"expected":"Swedish","detected":"English"}}"#,
                t
            ],
        )
        .unwrap();

        let got = get_job_status(file.path(), "wl-job").unwrap().unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(got.extra.as_deref().unwrap()).unwrap();
        assert_eq!(parsed["wrong_language_indices"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["wrong_language_detail"]["detected"], "English");
    }

    #[test]
    fn known_row_returned_correctly() {
        let (file, conn) = temp_db();
        let t = now_secs();
        conn.execute(
            "INSERT INTO job_state
             (job_id, status, phase, phase_label, epub_id, job_kind,
              target_language, model, cancelled, current_chapter,
              total_chapters, submitted_at, updated_at)
             VALUES (?1,'running','translate','Translating','epub-abc',
                    'translate','Swedish','mistral/mistral-small-latest',
                    0, 3, 10, ?2, ?3)",
            params!["job-abc", t - 5.0, t],
        )
        .unwrap();

        let s = get_job_status(file.path(), "job-abc").unwrap().unwrap();
        assert_eq!(s.job_id, "job-abc");
        assert_eq!(s.status.as_deref(), Some("running"));
        assert_eq!(s.phase.as_deref(), Some("translate"));
        assert_eq!(s.phase_label.as_deref(), Some("Translating"));
        assert_eq!(s.epub_id.as_deref(), Some("epub-abc"));
        assert_eq!(s.target_language.as_deref(), Some("Swedish"));
        assert_eq!(s.current_chapter, Some(3));
        assert_eq!(s.total_chapters, Some(10));
        assert_eq!(s.cancelled, 0);
        assert!(s.error.is_none());
        assert!(s.output_path.is_none());
    }

    #[test]
    fn list_library_surfaces_completed_preview_hides_dead_preview() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();

        // Three book folders, each with a meta.json so list_library enumerates them.
        for eid in ["prevdone00001", "prevdead00001", "realbook00001"] {
            let bd = dir.path().join(eid);
            fs::create_dir_all(&bd).unwrap();
            fs::write(
                bd.join("meta.json"),
                format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
            )
            .unwrap();
        }
        // The completed preview promoted a glossary WITH voice & style (Pass 1b),
        // so the Library badge should report both.
        fs::write(
            dir.path().join("prevdone00001").join("glossary.json"),
            "{\"names\":{},\"voice_profile\":{\"tone\":\"dry\"}}",
        )
        .unwrap();

        // A completed preview → continuable library state, status="preview",
        // and its preview.epub is NOT surfaced as output_path.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, output_path, updated_at)
             VALUES ('jp','complete','prevdone00001','preview','/x/preview/preview.epub',?1)",
            params![t],
        )
        .unwrap();
        // A failed preview → nothing to continue, stays hidden.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jf','failed','prevdead00001','preview',?1)",
            params![t],
        )
        .unwrap();
        // A completed real translation → status="completed".
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, output_path, updated_at)
             VALUES ('jt','complete','realbook00001','translate','/x/out.epub',?1)",
            params![t],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let find = |id: &str| entries.iter().find(|e| e.epub_id == id);

        let prev = find("prevdone00001").expect("completed preview must be listed");
        assert_eq!(prev.status, "preview");
        assert!(prev.output_path.is_none(), "preview.epub must not be surfaced");
        assert!(prev.has_glossary, "promoted glossary must be flagged");
        assert!(prev.glossary_voice_style, "voice & style must be flagged");

        assert!(find("prevdead00001").is_none(), "failed preview must stay hidden");

        let real = find("realbook00001").expect("real translation must be listed");
        assert_eq!(real.status, "completed");
    }

    #[test]
    fn list_library_surfaces_recoverable_polish_batch() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        // Minimal job_state + the batch_state columns list_library reads.
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            );
             CREATE TABLE batch_state (
                epub_id           TEXT PRIMARY KEY,
                status            TEXT,
                kind              TEXT,
                output_path       TEXT,
                last_check_error  TEXT,
                provider          TEXT,
                provider_batch_id TEXT,
                extra             TEXT NOT NULL DEFAULT '{}',
                updated_at        REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();

        for eid in ["polishfail0001", "polishnosub001"] {
            let bd = dir.path().join(eid);
            fs::create_dir_all(&bd).unwrap();
            fs::write(
                bd.join("meta.json"),
                format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
            )
            .unwrap();
        }

        // A failed polish batch that WAS submitted (has provider_batch_id) →
        // recoverable, recover_kind="polish", no reuse-count.
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, status, kind, provider, provider_batch_id, extra, updated_at)
             VALUES ('polishfail0001','failed','polish','anthropic',
                     'msgbatch_x','{}',?1)",
            params![t],
        )
        .unwrap();
        // A failed polish batch that never reached the provider (no
        // provider_batch_id) → not recoverable (nothing to re-fetch).
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, status, kind, provider, extra, updated_at)
             VALUES ('polishnosub001','failed','polish','anthropic','{}',?1)",
            params![t],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let find = |id: &str| entries.iter().find(|e| e.epub_id == id);

        let rec = find("polishfail0001").expect("submitted failed polish must be listed");
        assert_eq!(rec.status, "failed");
        assert!(rec.recoverable, "a submitted failed polish batch must be recoverable");
        assert_eq!(rec.recover_kind.as_deref(), Some("polish"));
        assert!(rec.reusable_chapters.is_none(), "polish recovery has no reuse-count");

        let nosub = find("polishnosub001").expect("unsubmitted failed polish must be listed");
        assert_eq!(nosub.status, "failed");
        assert!(!nosub.recoverable, "an unsubmitted polish batch has nothing to recover");
        assert!(nosub.recover_kind.is_none());
    }

    #[test]
    fn list_library_a_failed_finalize_is_failed_and_recoverable_not_in_progress() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            );
             CREATE TABLE batch_state (
                epub_id           TEXT PRIMARY KEY,
                status            TEXT,
                kind              TEXT,
                output_path       TEXT,
                last_check_error  TEXT,
                provider          TEXT,
                provider_batch_id TEXT,
                extra             TEXT NOT NULL DEFAULT '{}',
                updated_at        REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();
        for eid in ["finfail000001", "finwait000001"] {
            let bd = dir.path().join(eid);
            fs::create_dir_all(&bd).unwrap();
            fs::write(bd.join("meta.json"),
                      format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}")).unwrap();
            conn.execute(
                "INSERT INTO batch_state
                 (epub_id, status, kind, provider, provider_batch_id, extra, updated_at)
                 VALUES (?1,'ready_to_finalize','translate','anthropic','msgbatch_x','{}',?2)",
                params![eid, t],
            ).unwrap();
        }
        // Finalize raised: the job row says failed, the batch row waits for a retry.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jf','failed','finfail000001','translate','Swedish',?1)",
            params![t],
        ).unwrap();
        // Results ready, finalize simply not run yet: still in progress.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jw','running','finwait000001','translate','Swedish',?1)",
            params![t],
        ).unwrap();

        let entries = list_library(&db_path).unwrap();
        let find = |id: &str| entries.iter().find(|e| e.epub_id == id).unwrap();
        let failed = find("finfail000001");
        assert_eq!(failed.status, "failed");
        assert!(failed.recoverable, "the paid results sit at the provider");
        assert_eq!(failed.recover_kind.as_deref(), Some("translate"));
        assert_eq!(find("finwait000001").status, "in_progress");
    }

    #[test]
    fn list_library_surfaces_glossary_only_book_hides_dead_one() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();

        for eid in ["glosdone00001", "glosdead00001"] {
            let bd = dir.path().join(eid);
            fs::create_dir_all(&bd).unwrap();
            fs::write(
                bd.join("meta.json"),
                format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
            )
            .unwrap();
        }
        // This run produced a voice profile and NO terminology — the shape a
        // "Voice & style, Auto-glossary off" run leaves behind.
        fs::write(
            dir.path().join("glosdone00001").join("glossary.json"),
            "{\"names\":[],\"terms\":[],\"voice_profile\":{\"tone\":\"wry\"}}",
        )
        .unwrap();

        // A completed glossary-only run → continuable, status="glossary", and its
        // (non-existent) output is never surfaced.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jg','complete','glosdone00001','glossary','Swedish',?1)",
            params![t],
        )
        .unwrap();
        // A failed glossary run → nothing to continue, stays hidden.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jgf','failed','glosdead00001','glossary',?1)",
            params![t],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let find = |id: &str| entries.iter().find(|e| e.epub_id == id);

        let g = find("glosdone00001").expect("completed glossary run must be listed");
        assert_eq!(g.status, "glossary");
        assert!(g.output_path.is_none(), "a glossary-only book has no translated output");
        assert!(g.has_glossary, "the generated glossary must be flagged");
        assert!(g.glossary_voice_style, "voice & style must be flagged");
        // …and this fixture is EXACTLY the reported case (D-349): empty names
        // and terms beside a voice profile. The card read the file's existence
        // as "Glossary + voice & style" for a run that built no glossary.
        assert!(
            !g.glossary_terms,
            "a voice-only glossary must not claim terminology — that is the badge bug"
        );
        assert_eq!(g.target_language.as_deref(), Some("Swedish"));

        assert!(find("glosdead00001").is_none(), "failed glossary run must stay hidden");
    }

    #[test]
    fn glossary_flags_separates_terminology_from_the_file_existing() {
        // D-349. `has_glossary` answers "is there something to reuse and edit";
        // `glossary_terms` answers "is there terminology in it". Reading the
        // first as the second is what put "Glossary + voice & style" on a book
        // whose owner had run Voice & style alone.
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let case = |name: &str, json: &str| {
            let bd = dir.path().join(name);
            fs::create_dir_all(&bd).unwrap();
            fs::write(bd.join("glossary.json"), json).unwrap();
            glossary_flags(&bd)
        };

        let (has, voice, terms, _) =
            case("voice_only", r#"{"names":[],"terms":[],"voice_profile":{"tone":"wry"}}"#);
        assert!(has, "a voice-only glossary is still reusable and editable");
        assert!(voice);
        assert!(!terms, "no names, no terms — the card must not say Glossary");

        let (_, voice, terms, _) =
            case("terms_only", r#"{"names":["Ahab"],"terms":[],"voice_profile":{}}"#);
        assert!(!voice);
        assert!(terms);

        let (_, voice, terms, _) = case(
            "both",
            r#"{"names":["Ahab"],"terms":[{"term":"gam"}],"voice_profile":{"tone":"wry"}}"#,
        );
        assert!(voice && terms);

        // Phrases alone count: they reach the translate prompt on every chapter
        // and are the one field exempt from the occurrence filter.
        let (_, _, terms, _) =
            case("phrases", r#"{"names":[],"terms":[],"idiomatic_phrases":[{"phrase":"x"}]}"#);
        assert!(terms);

        // Cultural notes do NOT: `_upgrade_glossary_voice_style` merges them in
        // with the voice pass, so counting them would relabel a voice-only
        // glossary as terminology — the bug, one field to the left.
        let (_, _, terms, _) = case(
            "cultural",
            r#"{"names":[],"terms":[],"cultural_notes":[{"reference":"x"}],
                "voice_profile":{"tone":"wry"}}"#,
        );
        assert!(!terms, "cultural notes arrive with the voice pass, not with Pass 1a");

        let missing = dir.path().join("nothing");
        fs::create_dir_all(&missing).unwrap();
        let (has, voice, terms, _) = glossary_flags(&missing);
        assert!(!has && !voice && !terms, "no file at all");
    }

    #[test]
    fn list_library_shows_a_running_glossary_chain_as_in_progress() {
        // A batched glossary chain can run for hours, and while it did the book
        // appeared NOWHERE: skipped here, and (before the reopen-restore) absent
        // from every progress screen once the window was closed. A paid,
        // in-flight run with no evidence anywhere in the app.
        //
        // It must come back as `in_progress` and NOT as `glossary` — that status
        // means "finished, continue from it", and its card offers "Continue
        // translation →" on a glossary three stages are still writing.
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();
        let eid = "glosrun000001";
        let bd = dir.path().join(eid);
        fs::create_dir_all(&bd).unwrap();
        fs::write(
            bd.join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        // Pass 1a has landed — a partial glossary is on disk while later stages
        // are still running. This is the mid-chain state, not a finished one.
        fs::write(
            bd.join("glossary.json"),
            "{\"names\":[\"Vergil\"],\"terms\":[]}",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jgr','running',?1,'glossary','Swedish',?2)",
            params![eid, t],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let g = entries
            .iter()
            .find(|e| e.epub_id == eid)
            .expect("a running glossary chain must be visible");
        assert_eq!(g.status, "in_progress");
        assert!(!g.recoverable);
        assert!(g.output_path.is_none());
        // The flag the frontend's "Edit glossary" button reads. False while the
        // chain runs, or the editor is offered on a file three more stages are
        // still writing — the frontend's own guard is
        // `has_glossary || status !== "in_progress"`, which only ever held
        // because no in-progress book reached `glossary_flags`.
        assert!(
            !g.has_glossary,
            "a half-built glossary must not offer the editor mid-chain"
        );
    }

    #[test]
    fn get_active_glossary_chain_finds_a_live_chain_and_ignores_dead_ones() {
        // The boot-time entry point: a reopened window knows no job id, so
        // read_glossary_chain_progress cannot be what finds a chain again.
        let (file, conn) = temp_glossary_chain_db();
        let t = now_secs();
        conn.execute(
            "INSERT INTO glossary_batch_state
             (epub_id, job_id, status, stage, provider, submitted_at, updated_at)
             VALUES ('dead','jd','failed','pass1a','anthropic',?1,?1)",
            params![t],
        )
        .unwrap();
        assert!(
            get_active_glossary_chain(file.path()).unwrap().is_none(),
            "a failed chain is not restorable"
        );

        conn.execute(
            "INSERT INTO glossary_batch_state
             (epub_id, job_id, status, stage, provider, submitted_at, updated_at)
             VALUES ('live','jl','ready_to_collect','terms','anthropic',?1,?2)",
            params![t, t + 1.0],
        )
        .unwrap();
        let c = get_active_glossary_chain(file.path()).unwrap().unwrap();
        assert_eq!(c.epub_id, "live");
        assert_eq!(c.job_id.as_deref(), Some("jl"));
        assert_eq!(c.stage.as_deref(), Some("terms"));
        assert_eq!(
            c.provider.as_deref(),
            Some("anthropic"),
            "ready_to_collect is restorable: the results are paid for and the \
             startup sweep is collecting them"
        );
    }

    #[test]
    fn get_active_glossary_chain_skips_a_row_with_no_job() {
        // A row written but not yet submitted has no job to subscribe to.
        let (file, conn) = temp_glossary_chain_db();
        conn.execute(
            "INSERT INTO glossary_batch_state (epub_id, status, updated_at)
             VALUES ('orphan','polling',?1)",
            params![now_secs()],
        )
        .unwrap();
        assert!(get_active_glossary_chain(file.path()).unwrap().is_none());
    }

    #[test]
    fn list_library_surfaces_cancelled_translate_as_continuable() {
        // A user-cancelled realtime translate (no batch row, job_kind='translate',
        // status='cancelled') keeps its on-disk glossary.json and any chapters it
        // finished. It must be continuable — status="cancelled", has_glossary set,
        // not recoverable (that's the batch-Recover path) — so the Library can offer
        // "Resume translation" + "Edit glossary" instead of a Details/Delete dead end.
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();

        let eid = "canceltx00001";
        let bd = dir.path().join(eid);
        fs::create_dir_all(&bd).unwrap();
        fs::write(
            bd.join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        // Glossary pass finished before the stop → glossary.json on disk, with
        // voice & style (Pass 1b), so both badge flags must light up.
        fs::write(
            bd.join("glossary.json"),
            "{\"names\":[],\"terms\":[],\"character_voices\":[{\"name\":\"A\"}]}",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jc','cancelled','canceltx00001','translate','German',?1)",
            params![t],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let c = entries
            .iter()
            .find(|e| e.epub_id == eid)
            .expect("cancelled translate must be listed");
        assert_eq!(c.status, "cancelled");
        assert!(c.has_glossary, "cancelled book's on-disk glossary must be flagged");
        assert!(c.glossary_voice_style, "voice & style must be flagged");
        assert!(!c.recoverable, "cancelled is continuable via Resume, not batch-Recover");
        assert_eq!(c.target_language.as_deref(), Some("German"));
        assert_eq!(
            c.continue_kind.as_deref(),
            Some("translate"),
            "a stopped translate must keep the translate route"
        );
    }

    /// A book translated in full and then stopped mid-POLISH must say so.
    ///
    /// `job_map` is last-writer-wins, so the polish row buries the completed
    /// translate row and the book's status becomes `interrupted`. Reading that
    /// status alone, the card offered "Resume translation" and opened the
    /// translate config screen — the wrong pass entirely, on a book whose
    /// translation had finished. `continue_kind` is what lets the frontend send
    /// the user to the polish options instead.
    #[test]
    fn list_library_names_the_pass_that_stopped() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();

        let eid = "polishstop001";
        let bd = dir.path().join(eid);
        fs::create_dir_all(&bd).unwrap();
        fs::write(
            bd.join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        // The translate finished first; the polish row is newer and wins the slot.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jt','complete','polishstop001','translate','German',?1)",
            params![t - 100.0],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jp','interrupted','polishstop001','polish','German',?1)",
            params![t],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let e = entries
            .iter()
            .find(|e| e.epub_id == eid)
            .expect("a book with a stopped polish must be listed");
        assert_eq!(e.status, "interrupted");
        assert_eq!(
            e.continue_kind.as_deref(),
            Some("polish"),
            "the card cannot tell which pass stopped, so Resume opens the \
             translate screen for a translation that already finished"
        );
    }

    /// …and a status with nothing to continue says nothing about a pass.
    #[test]
    fn list_library_leaves_continue_kind_empty_where_there_is_no_resume() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();
        let eid = "polishdone001";
        let bd = dir.path().join(eid);
        fs::create_dir_all(&bd).unwrap();
        fs::write(
            bd.join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jd','complete','polishdone001','polish','German',?1)",
            params![t],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let e = entries.iter().find(|e| e.epub_id == eid).unwrap();
        assert_eq!(e.status, "completed");
        assert!(
            e.continue_kind.is_none(),
            "a finished book named a pass to resume — the card would draw a \
             Resume button for a run that is not stopped"
        );
    }

    #[test]
    fn list_library_surfaces_cancelled_batch_translate_as_continuable() {
        // The other cancelled shape seen in real data: a *batch* translate the user
        // stopped leaves a batch_state row (status='cancelled') alongside the
        // cancelled job row. A cancelled (not finalized) batch must still reach the
        // cancelled branch — not Recover, not "completed" — and surface its on-disk
        // glossary so it's continuable. (A *finalized* batch is a done book instead,
        // covered by the finalized/complete branch — verified separately.)
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            );
             CREATE TABLE batch_state (
                epub_id           TEXT,
                status            TEXT,
                output_path       TEXT,
                last_check_error  TEXT,
                updated_at        REAL,
                provider          TEXT,
                extra             TEXT,
                kind              TEXT,
                provider_batch_id TEXT
            )",
        )
        .unwrap();
        let t = now_secs();

        let eid = "cancelbat0001";
        let bd = dir.path().join(eid);
        fs::create_dir_all(&bd).unwrap();
        fs::write(
            bd.join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        fs::write(
            bd.join("glossary.json"),
            "{\"names\":[],\"terms\":[],\"voice_profile\":{\"tone\":\"dry\"}}",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jcb','cancelled','cancelbat0001','translate','Russian',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, kind, updated_at)
             VALUES ('cancelbat0001','cancelled','translate',?1)",
            params![t],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let c = entries
            .iter()
            .find(|e| e.epub_id == eid)
            .expect("cancelled batch translate must be listed");
        assert_eq!(c.status, "cancelled", "a cancelled (non-finalized) batch is not a done book");
        assert!(c.has_glossary, "cancelled batch book's on-disk glossary must be flagged");
        // No batch_raw snapshot on disk in this fixture → nothing to recover
        // from; the card stays Resume-only.
        assert!(!c.recoverable, "a cancelled batch with no snapshot has nothing to Recover");
    }

    #[test]
    fn list_library_offers_recover_on_cancelled_batch_with_snapshot() {
        // A translate batch the user cancelled DURING finalize (mid-rescue) has
        // already fetched + persisted the paid results (batch_raw snapshot) and
        // typically written some chapters. Cancel must not strand that: the
        // card keeps the neutral "cancelled" status but gains the same
        // one-click Recover as a failed batch, with the reuse counts for the
        // dialog. (Before this, Cancel was strictly worse than letting the
        // rescue fail: "failed" → Recover ~free; "cancelled" → re-pay via
        // Resume.)
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            );
             CREATE TABLE batch_state (
                epub_id           TEXT,
                status            TEXT,
                output_path       TEXT,
                last_check_error  TEXT,
                updated_at        REAL,
                provider          TEXT,
                extra             TEXT,
                kind              TEXT,
                provider_batch_id TEXT
            )",
        )
        .unwrap();
        let t = now_secs();

        let eid = "cancelsnap001";
        let bd = dir.path().join(eid);
        fs::create_dir_all(bd.join("batch_raw")).unwrap();
        fs::write(
            bd.join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        // Snapshot holds one of the two submitted chapters → 1 of 2 reusable.
        fs::write(
            bd.join("batch_raw").join("snap.json"),
            "{\"text_by_custom_id\":{\"c1\":\"översatt text\",\"c2\":\"\"}}",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jcs','cancelled','cancelsnap001','translate','Slovenian',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, kind, extra, updated_at)
             VALUES ('cancelsnap001','cancelled','translate',
                     '{\"custom_id_map\":{\"c1\":\"chap1\",\"c2\":\"chap2\"}}',?1)",
            params![t],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let c = entries
            .iter()
            .find(|e| e.epub_id == eid)
            .expect("cancelled batch with snapshot must be listed");
        assert_eq!(c.status, "cancelled", "keeps the neutral cancelled chip, not 'failed'");
        assert!(c.recoverable, "paid snapshot on disk → Recover must be offered");
        assert_eq!(c.reusable_chapters, Some(1), "c1 has text, c2 is empty");
        assert_eq!(c.total_chapters, Some(2));
        assert_eq!(c.recover_kind.as_deref(), Some("translate"));
    }

    fn provider_side_db(dir: &Path) -> PathBuf {
        let db_path = dir.join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            );
             CREATE TABLE batch_state (
                epub_id           TEXT,
                status            TEXT,
                output_path       TEXT,
                last_check_error  TEXT,
                updated_at        REAL,
                provider          TEXT,
                extra             TEXT,
                kind              TEXT,
                provider_batch_id TEXT
            )",
        )
        .unwrap();
        db_path
    }

    /// A translate batch cancelled BEFORE anything was fetched leaves nothing on
    /// disk — and its paid results are sitting at the provider.
    ///
    /// Reported from the app: a 30-request batch at 29 completed, 0 failed, when
    /// the user pressed Cancel to finish the last chapter in realtime instead.
    /// The card offered Resume — a fully re-paid run — and no Recover at all,
    /// because the gate asked only what was cached locally.
    #[test]
    fn list_library_offers_recover_when_the_provider_holds_the_results() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = provider_side_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        let eid = "providerheld01";
        fs::create_dir_all(dir.path().join(eid)).unwrap();
        fs::write(
            dir.path().join(eid).join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        // No batch_raw directory at all: nothing was ever fetched.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jph','cancelled','providerheld01','translate','Swedish',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, kind, provider, provider_batch_id,
                                      extra, updated_at)
             VALUES ('providerheld01','cancelled','translate','openai','batch_abc',
                     '{\"batch_progress\":{\"total\":30,\"completed\":29,\"failed\":0}}',?1)",
            params![t],
        )
        .unwrap();

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == eid)
            .expect("the book must be listed");
        assert_eq!(e.status, "cancelled", "a user-initiated stop is not a failure");
        assert!(e.recoverable, "29 paid results at the provider must be offered");
        assert_eq!(e.recover_kind.as_deref(), Some("translate"));
        assert_eq!(
            e.reusable_chapters, None,
            "the provider counts REQUESTS and the dialog counts CHAPTERS — no \
             number is better than the wrong unit"
        );
    }

    /// …and a batch cancelled while it was still QUEUED is not, because a
    /// recovery there would come back empty. The gate must read the provider's
    /// own count and not merely the existence of a batch id.
    #[test]
    fn list_library_offers_no_recover_when_the_provider_finished_nothing() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = provider_side_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        let eid = "providerheld02";
        fs::create_dir_all(dir.path().join(eid)).unwrap();
        fs::write(
            dir.path().join(eid).join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jph2','cancelled','providerheld02','translate','Swedish',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, kind, provider, provider_batch_id,
                                      extra, updated_at)
             VALUES ('providerheld02','cancelled','translate','openai','batch_def',
                     '{\"batch_progress\":{\"total\":30,\"completed\":0,\"failed\":0}}',?1)",
            params![t],
        )
        .unwrap();

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == eid)
            .expect("the book must be listed");
        assert!(!e.recoverable, "nothing finished — a Recover would fetch nothing");
    }

    /// …but "finished nothing" is a reading only two providers can support.
    ///
    /// Anthropic holds every request count but `processing` at zero until the
    /// whole batch has ended, so `completed: 0` is what its snapshot says for
    /// the entire run — including the moment before it finishes. Reading that
    /// as an empty batch denied Recover to every cancelled Anthropic run, which
    /// is the same forfeit the criterion was written to prevent, arriving by the
    /// other door.
    #[test]
    fn list_library_offers_recover_when_the_providers_count_is_unreadable() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = provider_side_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        let eid = "providerheld03";
        fs::create_dir_all(dir.path().join(eid)).unwrap();
        fs::write(
            dir.path().join(eid).join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jph3','cancelled','providerheld03','translate','Swedish',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, kind, provider, provider_batch_id,
                                      extra, updated_at)
             VALUES ('providerheld03','cancelled','translate','anthropic','batch_ghi',
                     '{\"batch_progress\":{\"total\":30,\"completed\":0,\"failed\":0}}',?1)",
            params![t],
        )
        .unwrap();

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == eid)
            .expect("the book must be listed");
        assert!(
            e.recoverable,
            "Anthropic's zero is silence, not an answer — the worst case of \
             offering Recover here is a wasted click, and the worst case of \
             withholding it is paid work the user can never reach"
        );
    }

    /// Google reports no counts at all, so there is no snapshot to misread —
    /// the absent blob reached the same `unwrap_or(0)` and the same refusal.
    #[test]
    fn list_library_offers_recover_when_the_provider_reports_no_counts() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = provider_side_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        let eid = "providerheld04";
        fs::create_dir_all(dir.path().join(eid)).unwrap();
        fs::write(
            dir.path().join(eid).join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jph4','cancelled','providerheld04','translate','Swedish',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, kind, provider, provider_batch_id,
                                      extra, updated_at)
             VALUES ('providerheld04','cancelled','translate','google','batch_jkl','{}',?1)",
            params![t],
        )
        .unwrap();

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == eid)
            .expect("the book must be listed");
        assert!(e.recoverable);
    }

    /// The settle window has a card of its own, and did not use to.
    ///
    /// `cancelling` matched no arm here and is not in `in_progress`, so the row
    /// fell through to a plain Cancelled card with no Recover — and then, when
    /// the poll loop wrote `cancelled` up to half an hour later, the card
    /// silently grew a Recover button. D-566 made this the normal path on
    /// Anthropic rather than a rare one.
    #[test]
    fn list_library_shows_a_settling_cancel_as_stopping() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = provider_side_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        let eid = "settling01";
        fs::create_dir_all(dir.path().join(eid)).unwrap();
        fs::write(
            dir.path().join(eid).join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jset','cancelled','settling01','translate','Swedish',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, kind, provider, provider_batch_id,
                                      extra, updated_at)
             VALUES ('settling01','cancelling','translate','anthropic','batch_set','{}',?1)",
            params![t],
        )
        .unwrap();

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == eid)
            .expect("the book must be listed");
        assert_eq!(e.status, "stopping", "not a plain Cancelled card");
        assert!(
            !e.recoverable,
            "there is nothing to re-fetch until the provider settles; the poll \
             loop writes `cancelled` when there is, and that is the state \
             Recover belongs on"
        );
    }

    /// A cancelled batch with no id at the provider has nothing to re-fetch on
    /// ANY provider — the unreadable-count rule must not widen that far.
    #[test]
    fn list_library_offers_no_recover_without_a_provider_batch_id() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = provider_side_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        let eid = "providerheld05";
        fs::create_dir_all(dir.path().join(eid)).unwrap();
        fs::write(
            dir.path().join(eid).join("meta.json"),
            format!("{{\"epub_id\":\"{eid}\",\"title\":\"{eid}\"}}"),
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, target_language, updated_at)
             VALUES ('jph5','cancelled','providerheld05','translate','Swedish',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, kind, provider, extra, updated_at)
             VALUES ('providerheld05','cancelled','translate','anthropic','{}',?1)",
            params![t],
        )
        .unwrap();

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == eid)
            .expect("the book must be listed");
        assert!(!e.recoverable);
    }

    /// The predicate itself. Its complement is `_LIVE_PROGRESS_PROVIDERS` in
    /// app/batch_providers.py, and tests/test_live_progress_providers_mirror.py
    /// fails if the two drift.
    #[test]
    fn only_the_providers_whose_counts_move_report_live_progress() {
        assert!(reports_live_progress(Some("openai")));
        assert!(reports_live_progress(Some("mistral")));
        assert!(!reports_live_progress(Some("anthropic")));
        assert!(!reports_live_progress(Some("google")));
        // Unknown and absent answer false — the reading that keeps watching.
        assert!(!reports_live_progress(Some("openrouter")));
        assert!(!reports_live_progress(Some("")));
        assert!(!reports_live_progress(None));
    }

    /// Hiding an interrupted-job banner must not take the work away.
    ///
    /// `dismiss_interrupted_job` writes `status='dismissed'` — a value only Rust
    /// ever writes — and `list_library` had no arm for it, so the row fell
    /// through to "draft". "draft" is in the frontend's CHAPTERS_HIDDEN set, and
    /// the Chapters button is the only control that reaches
    /// continueTranslationFromLibrary, so the already-paid chapters became
    /// unreachable from a button labelled "Hide". Pre-fix this asserts
    /// "interrupted" against an actual "draft".
    #[test]
    fn list_library_keeps_a_hidden_interrupted_job_resumable() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                phase_label     TEXT,
                current_chapter INTEGER,
                total_chapters  INTEGER,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            );
            CREATE TABLE batch_state (
                epub_id TEXT PRIMARY KEY, job_id TEXT, status TEXT, kind TEXT,
                output_path TEXT, last_check_error TEXT, provider TEXT,
                provider_batch_id TEXT, extra TEXT NOT NULL DEFAULT '{}',
                updated_at REAL NOT NULL
            )",
        )
        .unwrap();
        let bd = dir.path().join("halfrun00001");
        fs::create_dir_all(bd.join("chapters")).unwrap();
        fs::write(bd.join("meta.json"), "{\"epub_id\":\"halfrun00001\"}").unwrap();
        // Seven chapters already translated and paid for.
        for i in 0..7 {
            fs::write(bd.join("chapters").join(format!("c{i}.xhtml")), "<p>x</p>").unwrap();
        }
        conn.execute(
            "INSERT INTO job_state (job_id,status,epub_id,job_kind,current_chapter,
                                    total_chapters,updated_at)
             VALUES ('jint','interrupted','halfrun00001','translate',7,20,?1)",
            params![now_secs()],
        )
        .unwrap();

        let before = list_library(&db_path).unwrap();
        assert_eq!(before[0].status, "interrupted");
        assert_eq!(
            get_interrupted_jobs(&db_path, dir.path()).unwrap().len(),
            1,
            "the banner is what Hide is about"
        );

        dismiss_interrupted_job(&db_path, "jint").unwrap();

        let after = list_library(&db_path).unwrap();
        assert_eq!(
            after[0].status, "interrupted",
            "hiding the banner must not turn the card into a draft — draft has no \
             Chapters button, which is the only door back to the paid chapters"
        );
        assert_eq!(
            get_interrupted_jobs(&db_path, dir.path()).unwrap().len(),
            0,
            "…while the banner itself stays hidden, which is what was asked for"
        );
    }

    /// A realtime run killed by quitting the app must be findable at startup.
    ///
    /// Its row stays at `status='running'` — the sidecar died with the app and
    /// never ran the sweep that rewrites it to 'interrupted'. Before this
    /// existed, the sidecar was spawned at boot only for work queued at a
    /// PROVIDER, so a realtime translate never triggered it: the row stayed
    /// 'running' forever, `list_library` rendered `in_progress` (no continue
    /// action), the banner query found nothing, and chapters the user had paid
    /// for were resumable from no surface. Reported from a real build — a
    /// DeepSeek run stopped at chapter 10 of 26 with $0.11 spent (session 258).
    #[test]
    fn get_stale_running_job_finds_a_run_the_app_took_down() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id TEXT PRIMARY KEY, status TEXT, epub_id TEXT, job_kind TEXT,
                target_language TEXT, phase_label TEXT, current_chapter INTEGER,
                total_chapters INTEGER, error TEXT, output_path TEXT,
                updated_at REAL NOT NULL
            );
            CREATE TABLE batch_state (
                epub_id TEXT PRIMARY KEY, job_id TEXT, status TEXT, kind TEXT,
                output_path TEXT, last_check_error TEXT, provider TEXT,
                provider_batch_id TEXT, extra TEXT NOT NULL DEFAULT '{}',
                updated_at REAL NOT NULL
            )",
        )
        .unwrap();

        // Nothing at all: nothing to resume.
        assert_eq!(get_stale_running_job(&db_path).unwrap(), None);

        // A run the app took down.
        conn.execute(
            "INSERT INTO job_state (job_id,status,epub_id,current_chapter,
                                    total_chapters,updated_at)
             VALUES ('jrun','running','halfrun00001',10,26,?1)",
            params![now_secs()],
        )
        .unwrap();
        assert_eq!(
            get_stale_running_job(&db_path).unwrap(),
            Some("halfrun00001".to_string()),
            "a row still claiming to run at startup is a run that was killed — \
             spawning the sidecar is what sweeps it to 'interrupted'"
        );

        // Already swept: not this function's business any more.
        conn.execute("UPDATE job_state SET status='interrupted'", [])
            .unwrap();
        assert_eq!(get_stale_running_job(&db_path).unwrap(), None);
    }

    /// An in-flight batch legitimately outlives the app — it is not "stale".
    ///
    /// Its job row also reads 'running', so without the batch_state exclusion
    /// this would claim every queued batch as an interrupted realtime run.
    #[test]
    fn get_stale_running_job_ignores_a_batch_still_queued_at_the_provider() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id TEXT PRIMARY KEY, status TEXT, epub_id TEXT, job_kind TEXT,
                target_language TEXT, phase_label TEXT, current_chapter INTEGER,
                total_chapters INTEGER, error TEXT, output_path TEXT,
                updated_at REAL NOT NULL
            );
            CREATE TABLE batch_state (
                epub_id TEXT PRIMARY KEY, job_id TEXT, status TEXT, kind TEXT,
                output_path TEXT, last_check_error TEXT, provider TEXT,
                provider_batch_id TEXT, extra TEXT NOT NULL DEFAULT '{}',
                updated_at REAL NOT NULL
            )",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id,status,epub_id,updated_at)
             VALUES ('jb','running','batchbook0001',?1)",
            params![now_secs()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id,job_id,status,updated_at)
             VALUES ('batchbook0001','jb','polling',?1)",
            params![now_secs()],
        )
        .unwrap();

        assert_eq!(
            get_stale_running_job(&db_path).unwrap(),
            None,
            "a queued batch is claimed by get_active_batch, not by this"
        );

        // Once the batch is done, the same row IS stale.
        conn.execute("UPDATE batch_state SET status='done'", []).unwrap();
        assert_eq!(
            get_stale_running_job(&db_path).unwrap(),
            Some("batchbook0001".to_string())
        );
    }

    /// A polish output is never the book's own `output_path`.
    ///
    /// `batch_state` is one mutable row per book, so a polish batch overwrites
    /// the translate batch's kind and path, and `job_map`'s last-writer-wins
    /// buries the translate job's path too. The frontend's dedupe cannot catch it
    /// (its `polish_output_path` is the work-dir copy, this is the user's
    /// save-dialog destination), so the card drew a second "Show in Finder"
    /// button that revealed the polish — dead on 21 of 25 real books, because the
    /// user-destination copy is usually cleared away.
    #[test]
    fn list_library_does_not_pass_a_polish_output_off_as_the_translation() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id TEXT PRIMARY KEY, status TEXT, epub_id TEXT, job_kind TEXT,
                target_language TEXT, error TEXT, output_path TEXT,
                updated_at REAL NOT NULL
            );
            CREATE TABLE batch_state (
                epub_id TEXT PRIMARY KEY, job_id TEXT, status TEXT, kind TEXT,
                output_path TEXT, last_check_error TEXT, provider TEXT,
                provider_batch_id TEXT, extra TEXT NOT NULL DEFAULT '{}',
                updated_at REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();

        // Book A: batch translate, then batch polish → the polish overwrote the row.
        let a = dir.path().join("batchpolish01");
        fs::create_dir_all(&a).unwrap();
        fs::write(a.join("meta.json"), "{\"epub_id\":\"batchpolish01\"}").unwrap();
        fs::write(a.join("Title (Swedish) (Polished).epub"), b"x").unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id,status,epub_id,output_path,updated_at)
             VALUES ('ja1','complete','batchpolish01','/dl/Title (Swedish).epub',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id,status,epub_id,output_path,updated_at)
             VALUES ('ja2','complete','batchpolish01','/dl/Title (Polished).epub',?1)",
            params![t + 10.0],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id,status,kind,output_path,updated_at)
             VALUES ('batchpolish01','finalized','polish','/dl/Title (Polished).epub',?1)",
            params![t + 10.0],
        )
        .unwrap();

        // Book B: realtime translate then realtime polish — no batch row at all,
        // so the guard has to hold on the job-row fallback too.
        let b = dir.path().join("rtpolish0001");
        fs::create_dir_all(&b).unwrap();
        fs::write(b.join("meta.json"), "{\"epub_id\":\"rtpolish0001\"}").unwrap();
        fs::write(b.join("B (Swedish) (Polished).epub"), b"x").unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id,status,epub_id,output_path,updated_at)
             VALUES ('jb1','complete','rtpolish0001','/dl/B (Polished).epub',?1)",
            params![t],
        )
        .unwrap();

        // Book D: batch polish whose destination the user RENAMED in the save
        // dialog, so the filename no longer says "(Polished)". Only the batch
        // row's own `kind` knows what that file is.
        let d = dir.path().join("renamedpol01");
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("meta.json"), "{\"epub_id\":\"renamedpol01\"}").unwrap();
        fs::write(d.join("D (Swedish) (Polished).epub"), b"x").unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id,status,epub_id,output_path,updated_at)
             VALUES ('jd1','complete','renamedpol01','/dl/D (Swedish).epub',?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id,status,epub_id,output_path,updated_at)
             VALUES ('jd2','complete','renamedpol01','/dl/D final version.epub',?1)",
            params![t + 10.0],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id,status,kind,output_path,updated_at)
             VALUES ('renamedpol01','finalized','polish','/dl/D final version.epub',?1)",
            params![t + 10.0],
        )
        .unwrap();

        // Book C: translated, never polished — its path must survive untouched.
        // The file has to really exist, since the reader now checks (H11).
        let c = dir.path().join("plaintrans01");
        fs::create_dir_all(&c).unwrap();
        fs::write(c.join("meta.json"), "{\"epub_id\":\"plaintrans01\"}").unwrap();
        let c_out = dir.path().join("C (Swedish).epub");
        fs::write(&c_out, b"x").unwrap();
        let c_out = c_out.to_string_lossy().into_owned();
        conn.execute(
            "INSERT INTO job_state (job_id,status,epub_id,output_path,updated_at)
             VALUES ('jc1','complete','plaintrans01',?2,?1)",
            params![t, c_out],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id,status,kind,output_path,updated_at)
             VALUES ('plaintrans01','finalized','translate',?2,?1)",
            params![t, c_out],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let get = |id: &str| entries.iter().find(|e| e.epub_id == id).unwrap();

        let a = get("batchpolish01");
        assert_eq!(a.status, "completed");
        assert_eq!(
            a.output_path, None,
            "the polish batch's destination is not the book's translation"
        );
        assert!(a.polished && a.polish_output_path.is_some(), "Show polished still stands");

        let b = get("rtpolish0001");
        assert_eq!(
            b.output_path, None,
            "same rule on the job-row fallback — a realtime polish leaves no batch row"
        );
        assert!(b.polished);

        let d = get("renamedpol01");
        assert_eq!(
            d.output_path, None,
            "a renamed polish destination is still a polish output — the batch \
             row's kind is the only signal left once the filename stops saying so"
        );

        let c = get("plaintrans01");
        assert_eq!(
            c.output_path.as_deref(),
            Some(c_out.as_str()),
            "an unpolished book must keep its Reveal button"
        );
    }

    /// A path is only worth a button while the file is there.
    ///
    /// The frontend renders "Show in Finder" from the mere presence of
    /// `output_path` and swallows `reveal_in_finder`'s failure in a bare
    /// `catch {}`, so a moved or deleted output left a control that did nothing
    /// and said nothing. Measured on the reference library: 29 of 88 entries
    /// pointed at a file that was gone, leaving 7 live buttons of 36 offered.
    #[test]
    fn list_library_drops_an_output_path_whose_file_is_gone() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id TEXT PRIMARY KEY, status TEXT, epub_id TEXT, job_kind TEXT,
                target_language TEXT, error TEXT, output_path TEXT,
                updated_at REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();

        for (eid, keep) in [("stillthere01", true), ("movedaway001", false)] {
            let bd = dir.path().join(eid);
            fs::create_dir_all(&bd).unwrap();
            fs::write(bd.join("meta.json"), format!("{{\"epub_id\":\"{eid}\"}}")).unwrap();
            let out = dir.path().join(format!("{eid}.epub"));
            if keep {
                fs::write(&out, b"x").unwrap();
            }
            conn.execute(
                "INSERT INTO job_state (job_id,status,epub_id,output_path,updated_at)
                 VALUES (?1,'complete',?2,?3,?4)",
                params![eid, eid, out.to_string_lossy(), t],
            )
            .unwrap();
        }

        let entries = list_library(&db_path).unwrap();
        let get = |id: &str| entries.iter().find(|e| e.epub_id == id).unwrap();
        assert!(
            get("stillthere01").output_path.is_some(),
            "a file that is there keeps its button"
        );
        assert_eq!(
            get("movedaway001").output_path, None,
            "a file that is gone must not leave a button that silently does nothing"
        );
        // The book itself is still a finished translation either way — the missing
        // file says nothing about the run.
        assert_eq!(get("movedaway001").status, "completed");
    }

    #[test]
    fn list_library_polish_preview_row_does_not_downgrade_done_book() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();

        let bd = dir.path().join("donebook00001");
        fs::create_dir_all(&bd).unwrap();
        fs::write(
            bd.join("meta.json"),
            "{\"epub_id\":\"donebook00001\",\"title\":\"donebook00001\"}",
        )
        .unwrap();
        // The output has to really be on disk — the reader checks (H11).
        let real_out = dir.path().join("out.epub");
        fs::write(&real_out, b"x").unwrap();
        let real_out = real_out.to_string_lossy().into_owned();

        // A completed real translation.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, output_path, updated_at)
             VALUES ('jt','complete','donebook00001','translate',?2,?1)",
            params![t, real_out],
        )
        .unwrap();
        // A LATER polish-preview scratch run on the same book — higher updated_at.
        // Without the guard it would win the job_map slot and mislabel the book
        // (a complete/polish_preview row with no output_path).
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jpp','complete','donebook00001','polish_preview',?1)",
            params![t + 10.0],
        )
        .unwrap();

        let entries = list_library(&db_path).unwrap();
        let book = entries
            .iter()
            .find(|e| e.epub_id == "donebook00001")
            .expect("the translated book must still be listed");
        assert_eq!(book.status, "completed", "polish_preview must not downgrade status");
        assert_eq!(book.output_path.as_deref(), Some(real_out.as_str()),
                   "the real translation's output must be preserved");
    }

    /// A REALTIME book has no batch row, so its gaps used to be invisible:
    /// `untranslated_blocks` lived only in `batch_state.extra`. It is now read
    /// from production_summary.json, which both modes write.
    #[test]
    fn list_library_reports_gap_count_for_a_realtime_book() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();

        // Two realtime books: one with gaps, one clean, one with no summary.
        for (id, summary) in [
            ("gapbook00001", Some(r#"{"cost_usd":1.0,"untranslated_blocks":7}"#)),
            ("clnbook00002", Some(r#"{"cost_usd":1.0,"untranslated_blocks":0}"#)),
            ("oldbook00003", None),
        ] {
            let bd = dir.path().join(id);
            fs::create_dir_all(&bd).unwrap();
            fs::write(
                bd.join("meta.json"),
                format!("{{\"epub_id\":\"{id}\",\"title\":\"{id}\"}}"),
            )
            .unwrap();
            if let Some(s) = summary {
                fs::write(bd.join("production_summary.json"), s).unwrap();
            }
            conn.execute(
                "INSERT INTO job_state (job_id, status, epub_id, job_kind, output_path, updated_at)
                 VALUES (?1, 'complete', ?2, 'translate', '/x/out.epub', ?3)",
                params![format!("j-{id}"), id, t],
            )
            .unwrap();
        }

        let entries = list_library(&db_path).unwrap();
        let get = |id: &str| {
            entries.iter().find(|e| e.epub_id == id).expect("book must be listed")
        };

        assert_eq!(get("gapbook00001").untranslated_blocks, Some(7));
        // 0 is a real observation ("we looked, found none")...
        assert_eq!(get("clnbook00002").untranslated_blocks, Some(0));
        // ...and must stay distinct from "we have no idea" on an older summary,
        // so the UI never renders a reassuring zero it cannot back up.
        assert_eq!(get("oldbook00003").untranslated_blocks, None);
    }

    #[test]
    fn get_interrupted_jobs_excludes_polish_preview() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                phase_label     TEXT,
                current_chapter INTEGER,
                total_chapters  INTEGER,
                provider_batch_id TEXT,
                error           TEXT,
                updated_at      REAL NOT NULL
            );
             CREATE TABLE batch_state (job_id TEXT, status TEXT);",
        )
        .unwrap();
        let t = now_secs();

        // An interrupted real translate job → should surface (resumable/discardable).
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jt','interrupted','realbook00001','translate',?1)",
            params![t],
        )
        .unwrap();
        // An interrupted polish_preview on the SAME (real) book → must be excluded,
        // or its banner's Discard would delete_book the whole translated book.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jpp','interrupted','realbook00001','polish_preview',?1)",
            params![t + 5.0],
        )
        .unwrap();

        // A row the APP stopped itself, carrying its cause. The banner is the
        // only surface a user who closed and reopened Libyx ever sees, so the
        // reason has to reach it (F2).
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, error, updated_at)
             VALUES ('jo','interrupted','outagebook001','translate',
                     'Translation paused at chapter 27/238 — the provider was busy.',?1)",
            params![t - 5.0],
        )
        .unwrap();

        let jobs = get_interrupted_jobs(&db_path, dir.path()).unwrap();
        assert_eq!(jobs.len(), 2, "only the real translate jobs should surface");
        assert_eq!(jobs[0].job_id, "jt");
        // A user-cancelled row has no cause to give, and must not invent one.
        assert_eq!(jobs[0].error, None);
        let outage = jobs.iter().find(|j| j.job_id == "jo").unwrap();
        assert!(
            outage.error.as_deref().unwrap_or("").contains("provider was busy"),
            "a self-stopped run must carry its cause to the banner"
        );
        assert!(
            jobs.iter().all(|j| j.job_kind.as_deref() != Some("polish_preview")),
            "polish_preview must never appear in the interrupted-job banner"
        );
    }

    /// A glossary chain still at the provider must not be offered as a wreck.
    ///
    /// R9, and the worst outcome in the sweep. The chain's batches live in
    /// `glossary_batch_state`, and this query subtracted `batch_state` only —
    /// so after a quit (whose sweep writes `interrupted`) the banner offered
    /// the book with a "Delete book…" button, which removes `source.epub`,
    /// `chapters/` and `glossary.json` while the paid batch is still in flight.
    /// The results then land nowhere and the book is gone.
    ///
    /// The banner is read in the seconds before the sidecar's own
    /// re-promotion sweep (`JobRunner.start`) can flip the row back to
    /// `running`, and `loadInterruptedJobBanners()` never looks again — so
    /// there is no version of this the timing rescues. The query has to be
    /// right.
    #[test]
    fn get_interrupted_jobs_excludes_a_live_glossary_chain() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                phase_label     TEXT,
                current_chapter INTEGER,
                total_chapters  INTEGER,
                provider_batch_id TEXT,
                error           TEXT,
                updated_at      REAL NOT NULL
            );
             CREATE TABLE batch_state (job_id TEXT, status TEXT);
             CREATE TABLE glossary_batch_state (job_id TEXT, status TEXT);",
        )
        .unwrap();
        let t = now_secs();

        // A genuinely abandoned realtime run → must still surface.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jdead','interrupted','deadbook00001','translate',?1)",
            params![t],
        )
        .unwrap();

        // A chain whose work is sitting at the provider, paid for. Every stage
        // status counts, `ready_to_collect` most of all: the collector is the
        // one thing that can still put those results on disk.
        for (i, status) in ["submitted", "polling", "ready_to_collect"]
            .iter()
            .enumerate()
        {
            let job = format!("jg{i}");
            conn.execute(
                "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
                 VALUES (?1,'interrupted',?2,'glossary',?3)",
                params![job, format!("livebook0000{i}"), t + i as f64],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO glossary_batch_state (job_id, status) VALUES (?1, ?2)",
                params![job, status],
            )
            .unwrap();
        }

        let jobs = get_interrupted_jobs(&db_path, dir.path()).unwrap();
        let ids: Vec<&str> = jobs.iter().map(|j| j.job_id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["jdead"],
            "only the run with nothing left at a provider may be offered for \
             Resume or Delete; got {ids:?}"
        );
    }

    /// Dismiss is reachable from Hide AND from Resume, and it used to fire on
    /// any row at all.
    ///
    /// The re-promotion sweep matches `status='interrupted'`, so a row written
    /// to `dismissed` from some other state never comes back: the book leaves
    /// the Library, and the per-book guard that stops a second chain from
    /// overwriting `provider_batch_id` stops protecting it — which is how the
    /// same glossary gets paid for twice.
    #[test]
    fn dismiss_interrupted_job_only_touches_an_interrupted_row() {
        let (file, conn) = temp_db();
        let t = now_secs();
        for (job, status) in [("jrun", "running"), ("jint", "interrupted")] {
            conn.execute(
                "INSERT INTO job_state (job_id, status, updated_at) VALUES (?1, ?2, ?3)",
                params![job, status, t],
            )
            .unwrap();
        }

        dismiss_interrupted_job(file.path(), "jrun").unwrap();
        dismiss_interrupted_job(file.path(), "jint").unwrap();

        let status = |job: &str| -> String {
            conn.query_row(
                "SELECT status FROM job_state WHERE job_id = ?1",
                params![job],
                |r| r.get(0),
            )
            .unwrap()
        };
        assert_eq!(
            status("jrun"),
            "running",
            "a live row must survive a dismiss aimed at a stale banner"
        );
        assert_eq!(status("jint"), "dismissed", "the interrupted row still dismisses");
    }

    #[test]
    fn missing_job_returns_none() {
        let (file, _conn) = temp_db();
        let result = get_job_status(file.path(), "does-not-exist").unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn db_not_exist_returns_error() {
        let path = PathBuf::from("/nonexistent/path/to/state.db");
        assert!(get_job_status(&path, "any").is_err());
    }

    #[test]
    fn cancelled_job_reflects_field() {
        let (file, conn) = temp_db();
        let t = now_secs();
        conn.execute(
            "INSERT INTO job_state (job_id, status, cancelled, updated_at)
             VALUES ('job-cancelled', 'cancelled', 1, ?1)",
            params![t],
        )
        .unwrap();

        let s = get_job_status(file.path(), "job-cancelled").unwrap().unwrap();
        assert_eq!(s.cancelled, 1);
        assert_eq!(s.status.as_deref(), Some("cancelled"));
    }

    #[test]
    fn complete_job_has_output_path() {
        let (file, conn) = temp_db();
        let t = now_secs();
        conn.execute(
            "INSERT INTO job_state
             (job_id, status, cancelled, output_path, finished_at, updated_at)
             VALUES ('job-done','complete',0,'/tmp/out.epub',?1,?2)",
            params![t - 1.0, t],
        )
        .unwrap();

        let s = get_job_status(file.path(), "job-done").unwrap().unwrap();
        assert_eq!(s.status.as_deref(), Some("complete"));
        assert_eq!(s.output_path.as_deref(), Some("/tmp/out.epub"));
        assert!(s.finished_at.is_some());
    }

    #[test]
    fn open_readonly_succeeds_and_has_busy_timeout() {
        // Verify that open_readonly returns a usable connection and that
        // busy_timeout is accepted without error (i.e. the underlying SQLite
        // supports the call — which is always true for rusqlite >= 0.28).
        let (file, _conn) = temp_db();
        let ro = open_readonly(file.path());
        assert!(ro.is_ok(), "open_readonly must succeed for a valid DB path");
        // Read through the read-only connection to confirm it works.
        let ro = ro.unwrap();
        let count: i64 = ro
            .query_row("SELECT COUNT(*) FROM job_state", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn state_db_path_default_resolves_to_libyx() {
        // Neither LIBYX_STATE_DB nor EPYX_STATE_DB must be set for this test to
        // exercise the default path. If either is set, the override wins — that's
        // correct behavior, so we skip rather than assert on the env.
        if std::env::var("LIBYX_STATE_DB").is_ok() || std::env::var("EPYX_STATE_DB").is_ok() {
            return;
        }
        let path = state_db_path();
        let s = path.to_string_lossy();
        assert!(
            s.contains("Libyx"),
            "default path should contain 'Libyx', got: {s}"
        );
        assert_eq!(path.file_name().unwrap().to_str().unwrap(), "state.db");
        // The parent must be the Libyx dir itself — not a 'data' subdirectory.
        // ProjectDirs::data_local_dir() appends '\data' on Windows, which does
        // not match Python's platformdirs.user_data_dir("Libyx", appauthor=False).
        let parent = path.parent().unwrap().to_string_lossy();
        assert!(
            !parent.ends_with("data"),
            "path must not have a trailing 'data' component (Windows ProjectDirs bug), got: {s}"
        );
    }

    // ── Helper: temp DB with batch_state table (includes seen_at) ──────────

    fn temp_batch_db() -> (tempfile::NamedTempFile, Connection) {
        let f = tempfile::NamedTempFile::new().unwrap();
        let conn = Connection::open(f.path()).unwrap();
        conn.execute_batch(
            "CREATE TABLE batch_state (
                epub_id       TEXT PRIMARY KEY,
                job_id        TEXT,
                status        TEXT,
                kind          TEXT,
                provider      TEXT,
                output_path   TEXT,
                submitted_at  REAL,
                finalized_at  REAL,
                seen_at       REAL,
                updated_at    REAL NOT NULL
            )",
        )
        .unwrap();
        (f, conn)
    }

    #[test]
    fn get_finalized_batches_returns_unseen_only() {
        let (file, conn) = temp_batch_db();
        let t = now_secs();
        // Unseen finalized row — should appear.
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, job_id, status, provider, output_path, finalized_at, updated_at)
             VALUES ('epub-a', 'job-a', 'finalized', 'anthropic', '/tmp/out.epub', ?1, ?2)",
            params![t - 100.0, t],
        )
        .unwrap();
        // Seen finalized row — must be filtered out.
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, job_id, status, finalized_at, seen_at, updated_at)
             VALUES ('epub-b', 'job-b', 'finalized', ?1, ?2, ?3)",
            params![t - 200.0, t - 50.0, t],
        )
        .unwrap();
        // Still-polling row — must be filtered out.
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, updated_at)
             VALUES ('epub-c', 'polling', ?1)",
            params![t],
        )
        .unwrap();

        let results = get_finalized_batches(file.path()).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].epub_id, "epub-a");
        assert_eq!(results[0].provider.as_deref(), Some("anthropic"));
        assert_eq!(results[0].output_path.as_deref(), Some("/tmp/out.epub"));
    }

    #[test]
    fn get_finalized_batches_returns_empty_when_no_table() {
        // DB with only job_state (no batch_state) — should not error.
        let (file, _conn) = temp_db();
        let results = get_finalized_batches(file.path()).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn mark_batch_seen_sets_seen_at() {
        let (file, conn) = temp_batch_db();
        let t = now_secs();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, updated_at)
             VALUES ('epub-x', 'finalized', ?1)",
            params![t],
        )
        .unwrap();

        mark_batch_seen(file.path(), "epub-x").unwrap();

        let seen_at: Option<f64> = conn
            .query_row(
                "SELECT seen_at FROM batch_state WHERE epub_id = 'epub-x'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(seen_at.is_some(), "seen_at must be set after mark_batch_seen");
        assert!(seen_at.unwrap() >= t);
    }

    #[test]
    fn mark_batch_seen_noop_for_unknown_epub_id() {
        let (file, _conn) = temp_batch_db();
        // Must not error on unknown epub_id.
        mark_batch_seen(file.path(), "no-such-epub").unwrap();
    }

    // ── read_batch_progress tests ──────────────────────────────────────────

    /// Temp DB with the columns read_batch_progress queries (incl. extra).
    fn temp_progress_db() -> (tempfile::NamedTempFile, Connection) {
        let f = tempfile::NamedTempFile::new().unwrap();
        let conn = Connection::open(f.path()).unwrap();
        conn.execute_batch(
            // EVERY column `_BATCH_STATE_DDL` (app/job_runner.py) declares, in
            // its order. Twice today a partial copy of this table sent a
            // perfectly good SELECT red with "no such column" the moment
            // `read_batch_progress` reached for a field it had never needed
            // before — a failure that says nothing about the code under test.
            // `tests/test_batch_state_schema_mirror.py` compares the two.
            "CREATE TABLE batch_state (
                epub_id              TEXT PRIMARY KEY,
                job_id               TEXT,
                status               TEXT,
                kind                 TEXT,
                provider             TEXT,
                provider_batch_id    TEXT,
                next_check_at        REAL,
                poll_step            INTEGER,
                submitted_at         REAL,
                completed_at         REAL,
                failed_at            REAL,
                finalized_at         REAL,
                total_chapters       INTEGER,
                output_path          TEXT,
                seen_at              REAL,
                last_provider_status TEXT,
                last_check_error     TEXT,
                extra                TEXT NOT NULL DEFAULT '{}',
                updated_at           REAL NOT NULL
            )",
        )
        .unwrap();
        (f, conn)
    }

    #[test]
    fn read_batch_progress_parses_counts_from_extra() {
        let (file, conn) = temp_progress_db();
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, job_id, kind, status, provider, last_provider_status,
              total_chapters, updated_at, extra)
             VALUES ('epub-a','job-a','translate','polling','mistral','pending',130,?1,?2)",
            params![
                now_secs(),
                r#"{"model":"x","batch_progress":{"total":130,"completed":112,"succeeded":110,"failed":2,"checked_at":1.5}}"#
            ],
        )
        .unwrap();

        let p = read_batch_progress(file.path(), "job-a").unwrap().unwrap();
        assert_eq!(p.epub_id, "epub-a");
        assert_eq!(p.provider.as_deref(), Some("mistral"));
        assert_eq!(p.kind.as_deref(), Some("translate"));
        assert_eq!(p.total_chapters, Some(130));
        // next_check_at column reads back (NULL here → None; the SELECT must
        // include the column or this query would error — fix 6 guard).
        assert!(p.next_check_at.is_none());
        let c = p.counts.expect("counts must parse");
        assert_eq!(c.total, 130);
        assert_eq!(c.completed, 112);
        assert_eq!(c.failed, 2);
        assert_eq!(c.checked_at, Some(1.5));
        // No health check ran on this row, so the field is absent, not a default.
        assert!(p.provider_health.is_none());
    }

    /// D-686: Google's batch service retries 503s inside the job and reports
    /// nothing while it runs, so the sidecar asks the model directly and writes
    /// the answer beside the counts. It has to survive the trip to the UI.
    #[test]
    fn read_batch_progress_forwards_gemini_model_health() {
        let (file, conn) = temp_progress_db();
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, job_id, kind, status, provider, last_provider_status,
              total_chapters, updated_at, extra)
             VALUES ('epub-h','job-h','translate','polling','google','pending',20,?1,?2)",
            params![
                now_secs(),
                r#"{"model":"gemini/gemini-3.8-flash","provider_health":{"state":"overloaded","code":503,"checked_at":42.5}}"#
            ],
        )
        .unwrap();

        let p = read_batch_progress(file.path(), "job-h").unwrap().unwrap();
        assert!(p.counts.is_none(), "Gemini still reports no live counts");
        let h = p.provider_health.expect("provider_health must parse");
        assert_eq!(h.state, "overloaded");
        assert_eq!(h.code, Some(503));
        assert_eq!(h.checked_at, Some(42.5));
    }

    /// The field the glossary chain's sibling reader has forwarded since it was
    /// built and this one dropped. Without it a run whose polls are failing —
    /// no key, a 5xx, a timeout — looks exactly like one being watched.
    #[test]
    fn read_batch_progress_forwards_a_failing_poll() {
        let (file, conn) = temp_progress_db();
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, job_id, kind, status, provider, last_provider_status,
              last_check_error, total_chapters, updated_at, extra)
             VALUES ('epub-e','job-e','translate','polling','anthropic','pending',
                     'APIConnectionError: Connection error.',12,?1,'{}')",
            params![now_secs()],
        )
        .unwrap();

        let p = read_batch_progress(file.path(), "job-e").unwrap().unwrap();
        assert_eq!(
            p.last_check_error.as_deref(),
            Some("APIConnectionError: Connection error.")
        );
    }

    /// …and a row whose last poll landed carries nothing. The Python side
    /// clears the column on every successful poll precisely so that a value
    /// here means "the MOST RECENT attempt failed" and not "one ever did".
    #[test]
    fn read_batch_progress_has_no_error_when_the_last_poll_landed() {
        let (file, conn) = temp_progress_db();
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, job_id, kind, status, provider, last_provider_status,
              total_chapters, updated_at, extra)
             VALUES ('epub-f','job-f','translate','polling','openai','pending',12,?1,'{}')",
            params![now_secs()],
        )
        .unwrap();

        let p = read_batch_progress(file.path(), "job-f").unwrap().unwrap();
        assert!(p.last_check_error.is_none());
    }

    #[test]
    fn read_batch_progress_counts_none_when_absent() {
        // Gemini polish case: extra has no batch_progress key → counts is None,
        // but the coarse state and kind still come back.
        let (file, conn) = temp_progress_db();
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, job_id, kind, status, provider, last_provider_status,
              total_chapters, updated_at, extra)
             VALUES ('epub-g','job-g','polish','polling','google','pending',42,?1,?2)",
            params![now_secs(), r#"{"model":"gemini/x"}"#],
        )
        .unwrap();

        let p = read_batch_progress(file.path(), "job-g").unwrap().unwrap();
        assert_eq!(p.provider.as_deref(), Some("google"));
        assert_eq!(p.kind.as_deref(), Some("polish"));
        assert_eq!(p.last_provider_status.as_deref(), Some("pending"));
        assert_eq!(p.total_chapters, Some(42));
        assert!(p.counts.is_none(), "Gemini exposes no counts");
    }

    #[test]
    fn read_batch_progress_none_for_unknown_job_and_missing_table() {
        let (file, _conn) = temp_progress_db();
        assert!(read_batch_progress(file.path(), "no-such-job").unwrap().is_none());
        // No batch_state table at all → Ok(None), never Err.
        let (jobonly, _c) = temp_db();
        assert!(read_batch_progress(jobonly.path(), "job-a").unwrap().is_none());
    }

    // ── read_glossary_chain_progress tests ─────────────────────────────────

    /// Temp DB with the columns read_glossary_chain_progress queries. Mirrors
    /// `job_runner._GLOSSARY_BATCH_STATE_DDL`; if a column is renamed there this
    /// test keeps compiling but the real query would error, so the assertions
    /// below read every column the SELECT names.
    fn temp_glossary_chain_db() -> (tempfile::NamedTempFile, Connection) {
        let f = tempfile::NamedTempFile::new().unwrap();
        let conn = Connection::open(f.path()).unwrap();
        conn.execute_batch(
            "CREATE TABLE glossary_batch_state (
                epub_id              TEXT PRIMARY KEY,
                job_id               TEXT,
                status               TEXT,
                stage                TEXT,
                stage_index          INTEGER,
                stage_total          INTEGER,
                provider             TEXT,
                model                TEXT,
                provider_batch_id    TEXT,
                request_count        INTEGER,
                next_check_at        REAL,
                poll_step            INTEGER,
                submitted_at         REAL,
                completed_at         REAL,
                failed_at            REAL,
                collected_at         REAL,
                last_provider_status TEXT,
                last_check_error     TEXT,
                extra                TEXT,
                updated_at           REAL
            )",
        )
        .unwrap();
        (f, conn)
    }

    #[test]
    fn read_glossary_chain_progress_reads_stage_plan_counts_and_cost() {
        // The term pass mid-flight: the one stage that fans out, and therefore
        // the one where per-request counts are worth a bar rather than a spinner.
        let (file, conn) = temp_glossary_chain_db();
        conn.execute(
            "INSERT INTO glossary_batch_state
             (epub_id, job_id, status, stage, stage_index, stage_total, provider,
              model, request_count, next_check_at, submitted_at,
              last_provider_status, updated_at, extra)
             VALUES ('epub-c','job-c','polling','terms',3,5,'anthropic',
                     'claude-haiku-4-5',12,?1,?2,'pending',?3,?4)",
            params![
                2_000.0_f64,
                1_000.0_f64,
                now_secs(),
                r#"{"stage_plan":["pass1a","candidates","terms","topups","pass1b"],
                    "batch_progress":{"total":12,"completed":6,"succeeded":6,"failed":0,"checked_at":9.5},
                    "chain_cost_usd":0.0211}"#
            ],
        )
        .unwrap();

        let p = read_glossary_chain_progress(file.path(), "job-c")
            .unwrap()
            .unwrap();
        assert_eq!(p.epub_id, "epub-c");
        assert_eq!(p.status.as_deref(), Some("polling"));
        assert_eq!(p.stage.as_deref(), Some("terms"));
        assert_eq!(p.stage_index, Some(3));
        assert_eq!(p.stage_total, Some(5));
        assert_eq!(p.provider.as_deref(), Some("anthropic"));
        assert_eq!(p.request_count, Some(12));
        assert_eq!(p.submitted_at, Some(1_000.0));
        assert_eq!(p.next_check_at, Some(2_000.0));
        assert_eq!(p.last_provider_status.as_deref(), Some("pending"));
        assert_eq!(
            p.stage_plan.as_deref(),
            Some(
                &["pass1a", "candidates", "terms", "topups", "pass1b"]
                    .map(str::to_owned)[..]
            )
        );
        let c = p.counts.expect("the term pass reports per-request counts");
        assert_eq!((c.total, c.completed), (12, 6));
        assert_eq!(p.chain_cost_usd, Some(0.0211));
    }

    #[test]
    fn read_glossary_chain_progress_degrades_field_by_field() {
        // First poll of a one-request stage: no counts yet, nothing collected so
        // nothing priced, and a plan is always present. Each absent key must
        // degrade to None on its own rather than dropping the whole row — the
        // screen still has a stage to name.
        let (file, conn) = temp_glossary_chain_db();
        conn.execute(
            "INSERT INTO glossary_batch_state
             (epub_id, job_id, status, stage, stage_index, stage_total, provider,
              request_count, updated_at, extra)
             VALUES ('epub-v','job-v','submitted','pass1b',1,1,'anthropic',1,?1,?2)",
            params![now_secs(), r#"{"stage_plan":["pass1b"]}"#],
        )
        .unwrap();

        let p = read_glossary_chain_progress(file.path(), "job-v")
            .unwrap()
            .unwrap();
        assert_eq!(p.stage.as_deref(), Some("pass1b"));
        assert_eq!(p.stage_total, Some(1), "a voice-only run is a one-stage plan");
        assert!(p.counts.is_none(), "nothing polled yet");
        assert!(
            p.chain_cost_usd.is_none(),
            "None reads as 'no figure'; 0.0 would read as free (D-230)"
        );
    }

    #[test]
    fn read_glossary_chain_progress_none_for_unknown_job_and_missing_table() {
        // No row for this job is the signal the frontend reads as "this run is
        // not in the queue" — it must be Ok(None), never Err.
        let (file, _conn) = temp_glossary_chain_db();
        assert!(read_glossary_chain_progress(file.path(), "no-such-job")
            .unwrap()
            .is_none());
        // A DB with no glossary_batch_state table at all (an older install).
        let (jobonly, _c) = temp_db();
        assert!(read_glossary_chain_progress(jobonly.path(), "job-c")
            .unwrap()
            .is_none());
    }

    // ── get_active_batch tests ─────────────────────────────────────────────

    #[test]
    fn get_active_batch_returns_none_when_no_active_rows() {
        let (file, conn) = temp_batch_db();
        let t = now_secs();
        // Only finalized and cancelled rows — neither is active.
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, updated_at)
             VALUES ('epub-fin', 'finalized', ?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, updated_at)
             VALUES ('epub-can', 'cancelled', ?1)",
            params![t],
        )
        .unwrap();

        let result = get_active_batch(file.path()).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn get_active_batch_returns_polling_row() {
        let (file, conn) = temp_batch_db();
        let t = now_secs();
        conn.execute(
            "INSERT INTO batch_state
             (epub_id, job_id, status, kind, provider, output_path, submitted_at, updated_at)
             VALUES ('epub-poll', 'job-poll', 'polling', 'polish', 'anthropic',
                     '/tmp/Book (Swedish).epub', ?1, ?2)",
            params![t - 300.0, t],
        )
        .unwrap();
        // A finalized row that must NOT be returned.
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, updated_at)
             VALUES ('epub-fin', 'finalized', ?1)",
            params![t],
        )
        .unwrap();

        let batch = get_active_batch(file.path()).unwrap().unwrap();
        assert_eq!(batch.epub_id, "epub-poll");
        assert_eq!(batch.job_id.as_deref(), Some("job-poll"));
        assert_eq!(batch.provider.as_deref(), Some("anthropic"));
        assert_eq!(batch.output_path.as_deref(), Some("/tmp/Book (Swedish).epub"));
        assert!(batch.submitted_at.is_some());
        // The restore path needs the kind to render the right journey (#8).
        assert_eq!(batch.kind.as_deref(), Some("polish"));
    }

    #[test]
    fn get_active_batch_returns_most_recent_when_multiple_active() {
        let (file, conn) = temp_batch_db();
        let t = now_secs();
        // Older submitted row.
        conn.execute(
            "INSERT INTO batch_state (epub_id, job_id, status, submitted_at, updated_at)
             VALUES ('epub-old', 'job-old', 'submitted', ?1, ?2)",
            params![t - 3600.0, t],
        )
        .unwrap();
        // Newer polling row — should win.
        conn.execute(
            "INSERT INTO batch_state (epub_id, job_id, status, submitted_at, updated_at)
             VALUES ('epub-new', 'job-new', 'polling', ?1, ?2)",
            params![t - 60.0, t],
        )
        .unwrap();

        let batch = get_active_batch(file.path()).unwrap().unwrap();
        assert_eq!(batch.epub_id, "epub-new");
    }

    // ── compute_stats (Stats view) ─────────────────────────────────────────

    #[test]
    fn provider_from_model_maps_families() {
        assert_eq!(provider_from_model("claude-opus-4-8"), "anthropic");
        assert_eq!(provider_from_model("mistral/mistral-large-latest"), "mistral");
        assert_eq!(provider_from_model("gemini/gemini-2.5-pro"), "google");
        assert_eq!(provider_from_model("gpt-5.4"), "openai");
        assert_eq!(provider_from_model("o3"), "openai");
        assert_eq!(provider_from_model("openrouter/some-model"), "openrouter");
        assert_eq!(provider_from_model("totally-unknown"), "other");
    }

    #[test]
    fn epoch_to_year_month_known_dates() {
        assert_eq!(epoch_to_year_month(86_400.0), "1970-01"); // 1970-01-02 UTC
        assert_eq!(epoch_to_year_month(1_609_459_200.0), "2021-01"); // 2021-01-01 UTC
        assert_eq!(epoch_to_year_month(1_700_000_000.0), "2023-11"); // 2023-11-14 UTC
        // 0 / negative / non-finite are treated as a missing-timestamp sentinel,
        // not 1970 — a real finished_at is always a recent epoch.
        assert_eq!(epoch_to_year_month(0.0), "unknown");
        assert_eq!(epoch_to_year_month(-5.0), "unknown");
        assert_eq!(epoch_to_year_month(f64::NAN), "unknown");
    }

    /// Write a registered book dir with meta + (optionally) a translate summary,
    /// a polish summary, and a polished EPUB file. `prod` / `polish` are raw JSON
    /// objects (or None to omit the file).
    fn write_book(
        root: &Path,
        epub_id: &str,
        target_language: &str,
        prod: Option<&str>,
        polish: Option<&str>,
        polished_epub: bool,
    ) {
        let bd = root.join(epub_id);
        fs::create_dir_all(&bd).unwrap();
        fs::write(
            bd.join("meta.json"),
            format!("{{\"epub_id\":\"{epub_id}\",\"target_language\":\"{target_language}\"}}"),
        )
        .unwrap();
        if let Some(p) = prod {
            fs::write(bd.join("production_summary.json"), p).unwrap();
        }
        if let Some(p) = polish {
            fs::write(bd.join("polish_summary.json"), p).unwrap();
        }
        if polished_epub {
            fs::write(bd.join("Title (Polished) (Strong).epub"), b"x").unwrap();
        }
    }

    fn count_for<'a>(v: &'a [StatCount], key: &str) -> Option<u32> {
        v.iter().find(|c| c.key == key).map(|c| c.count)
    }

    #[test]
    fn compute_stats_aggregates_canonical_files() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let root = dir.path();

        // Translated, Swedish, Mistral batch, polished Strong, with polish cost.
        write_book(
            root,
            "book00000001",
            "Swedish",
            Some(r#"{"model":"mistral/mistral-large-latest","mode":"batch","cost_usd":0.50,"finished_at":1700000000.0}"#),
            Some(r#"{"intensity":"strong","cost_usd":0.10}"#),
            true,
        );
        // Translated, Swedish, Anthropic realtime, no polish, different month.
        write_book(
            root,
            "book00000002",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":1.25,"finished_at":1609459200.0}"#),
            None,
            false,
        );
        // Translated, German, OpenAI, unpriced (null cost) → excluded from total.
        write_book(
            root,
            "book00000003",
            "German",
            Some(r#"{"model":"gpt-5.4","mode":"realtime","cost_usd":null,"finished_at":1700000000.0}"#),
            None,
            false,
        );
        // Registered but never translated (no production_summary) → not counted.
        write_book(root, "book00000004", "French", None, None, false);

        let s = compute_stats(&db_path);

        assert_eq!(s.books_translated, 3, "draft without summary must not count");
        assert_eq!(s.books_unpriced, 1);
        assert_eq!(s.books_polished, 1);
        // 0.50 + 0.10 (polish) + 1.25; the unpriced book contributes nothing.
        assert!((s.total_cost_usd - 1.85).abs() < 1e-9, "got {}", s.total_cost_usd);

        assert_eq!(count_for(&s.by_language, "Swedish"), Some(2));
        assert_eq!(count_for(&s.by_language, "German"), Some(1));
        assert_eq!(count_for(&s.by_provider, "mistral"), Some(1));
        assert_eq!(count_for(&s.by_provider, "anthropic"), Some(1));
        assert_eq!(count_for(&s.by_provider, "openai"), Some(1));
        assert_eq!(count_for(&s.by_mode, "batch"), Some(1));
        assert_eq!(count_for(&s.by_mode, "realtime"), Some(2));
        assert_eq!(count_for(&s.by_intensity, "strong"), Some(1));
        assert_eq!(count_for(&s.by_month, "2023-11"), Some(2));
        assert_eq!(count_for(&s.by_month, "2021-01"), Some(1));
    }

    fn model_cost_for<'a>(v: &'a [ModelCost], model: &str) -> Option<&'a ModelCost> {
        v.iter().find(|c| c.model == model)
    }

    fn mode_time_for<'a>(v: &'a [ModeTime], mode: &str) -> Option<&'a ModeTime> {
        v.iter().find(|t| t.mode == mode)
    }

    #[test]
    fn compute_stats_cost_efficiency_and_timing() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let root = dir.path();

        // Book A: Mistral batch, 1h elapsed (queue included), translate+polish cost & cache savings.
        write_book(
            root,
            "costbook00001",
            "Swedish",
            Some(r#"{"model":"mistral/mistral-large-latest","mode":"batch","cost_usd":0.50,"cache_savings_usd":0.20,"started_at":1700000000.0,"finished_at":1700003600.0}"#),
            Some(r#"{"intensity":"strong","cost_usd":0.10,"cache_savings_usd":0.05}"#),
            true,
        );
        // Book B: Opus realtime, 300s, priciest.
        write_book(
            root,
            "costbook00002",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":2.00,"cache_savings_usd":0.30,"started_at":1700000000.0,"finished_at":1700000300.0}"#),
            None,
            false,
        );
        // Book C: Opus realtime, 200s.
        write_book(
            root,
            "costbook00003",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":1.00,"cache_savings_usd":0.10,"started_at":1700000000.0,"finished_at":1700000200.0}"#),
            None,
            false,
        );

        let s = compute_stats(&db_path);

        // Per-book costs: A=0.60, B=2.00, C=1.00. Total 3.60 over 3 priced books.
        assert!((s.total_cost_usd - 3.60).abs() < 1e-9, "total {}", s.total_cost_usd);
        assert!((s.avg_cost_usd - 1.20).abs() < 1e-9, "avg {}", s.avg_cost_usd);
        assert_eq!(s.cheapest_book.as_ref().map(|b| b.title.as_str()), Some("costbook00001"));
        assert!((s.cheapest_book.as_ref().unwrap().cost_usd - 0.60).abs() < 1e-9);
        assert_eq!(s.priciest_book.as_ref().map(|b| b.title.as_str()), Some("costbook00002"));
        assert!((s.priciest_book.as_ref().unwrap().cost_usd - 2.00).abs() < 1e-9);

        // Cache savings: 0.20+0.05 + 0.30 + 0.10 = 0.65.
        assert!((s.total_cache_savings_usd - 0.65).abs() < 1e-9, "savings {}", s.total_cache_savings_usd);

        // Cost by model is per PASS: Mistral is charged its own $0.50
        // translation, not the $0.60 book total that includes book A's polish.
        // (Book A's polish summary names no model, so its $0.10 can be
        // attributed to nobody and appears in no per-model table — it still
        // counts in the book total and the headline above.)
        let m = model_cost_for(&s.cost_by_model, "mistral/mistral-large-latest").unwrap();
        assert_eq!(m.books, 1);
        assert!((m.avg_usd - 0.50).abs() < 1e-9, "translate-only avg {}", m.avg_usd);
        assert!(s.polish_cost_by_model.is_empty(), "no polish summary names a model");
        let o = model_cost_for(&s.cost_by_model, "claude-opus-4-8").unwrap();
        assert_eq!(o.books, 2);
        assert!((o.total_usd - 3.00).abs() < 1e-9);
        assert!((o.avg_usd - 1.50).abs() < 1e-9);

        // Timing: total 3600+300+200 = 4100. Batch avg 3600; realtime avg 250.
        assert!((s.total_translate_seconds - 4100.0).abs() < 1e-9, "secs {}", s.total_translate_seconds);
        let bt = mode_time_for(&s.time_by_mode, "batch").unwrap();
        assert_eq!(bt.books, 1);
        assert!((bt.avg_seconds - 3600.0).abs() < 1e-9);
        let rt = mode_time_for(&s.time_by_mode, "realtime").unwrap();
        assert_eq!(rt.books, 2);
        assert!((rt.avg_seconds - 250.0).abs() < 1e-9);
    }

    fn estimate_error_for<'a>(
        v: &'a [ModelEstimateError],
        model: &str,
    ) -> Option<&'a ModelEstimateError> {
        v.iter().find(|e| e.model == model)
    }

    #[test]
    fn compute_stats_medians_the_estimate_error_per_model_and_pass() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let root = dir.path();

        // Three Opus books quoted $1.00. Bills of 1.10 / 1.20 / 5.00 — the last
        // is the runaway a mean would carry forever (mean +143 %, median +20 %).
        // The middle book also carries a $0.50 glossary and is quoted $1.50 for
        // it, so it only lands on +20 % if the glossary is on BOTH sides.
        write_book(root, "esti0000001a", "Swedish", Some(
            r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":1.10,"cost_estimate_usd":1.00}"#,
        ), None, false);
        write_book(root, "esti0000001b", "Swedish", Some(
            r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":1.30,"glossary_cost_usd":0.50,"cost_estimate_usd":1.50}"#,
        ), None, false);
        write_book(root, "esti0000001c", "Swedish", Some(
            r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":5.00,"cost_estimate_usd":1.00}"#,
        ), None, false);
        // A book with no quote at all — every book finished before the estimate
        // was persisted looks like this, and it must not be read as 0 % error.
        write_book(root, "esti0000002a", "Swedish", Some(
            r#"{"model":"mistral/mistral-large-latest","mode":"realtime","cost_usd":0.40}"#,
        ), None, false);
        // A quote of zero: no percentage of it exists. Dropped, not divided by.
        write_book(root, "esti0000002b", "Swedish", Some(
            r#"{"model":"mistral/mistral-large-latest","mode":"realtime","cost_usd":0.40,"cost_estimate_usd":0.0}"#,
        ), None, false);
        // Polish is its own purchase on its own model: quoted $2.00, billed
        // $1.60, i.e. 20 % UNDER. It must not blend into the translate figure.
        write_book(root, "esti0000003a", "Swedish", Some(
            r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":1.00,"cost_estimate_usd":1.00}"#,
        ), Some(
            r#"{"model":"claude-sonnet-4-6","mode":"polish-batch","cost_usd":1.60,"cost_estimate_usd":2.00}"#,
        ), true);

        let s = compute_stats(&db_path);

        // Opus translate: 10, 20, 400 and the fourth book's 0 → median of
        // [0, 10, 20, 400] = 15.
        let o = estimate_error_for(&s.estimate_error_by_model, "claude-opus-4-8").unwrap();
        assert_eq!(o.books, 4);
        assert!((o.median_pct - 15.0).abs() < 1e-9, "median {}", o.median_pct);

        // Mistral contributed no usable pair, so it has no row — rather than a
        // row reading 0 %, which would claim a precision that was never measured.
        assert!(
            estimate_error_for(&s.estimate_error_by_model, "mistral/mistral-large-latest")
                .is_none(),
            "a book with no quote must not become a 0 % datapoint",
        );

        // The polish error is keyed on the POLISH model and is negative.
        let p = estimate_error_for(&s.polish_estimate_error_by_model, "claude-sonnet-4-6")
            .unwrap();
        assert_eq!(p.books, 1);
        assert!((p.median_pct + 20.0).abs() < 1e-9, "polish median {}", p.median_pct);
        assert!(
            estimate_error_for(&s.polish_estimate_error_by_model, "claude-opus-4-8").is_none(),
            "the translate model must not appear in the polish table",
        );
    }

    #[test]
    fn median_of_an_even_sample_averages_the_middle_pair() {
        assert_eq!(median(&mut []), None);
        assert_eq!(median(&mut [4.0]), Some(4.0));
        assert_eq!(median(&mut [3.0, 1.0]), Some(2.0));
        assert_eq!(median(&mut [9.0, 1.0, 5.0]), Some(5.0));
        assert_eq!(median(&mut [-10.0, 10.0, 2.0, 0.0]), Some(1.0));
    }

    #[test]
    fn compute_stats_times_the_polish_pass_by_its_own_mode() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let root = dir.path();

        // Book A: 10-minute realtime translate, 1-hour batch polish. The two
        // durations are deliberately far apart — a blended average would land
        // between them and be true of neither.
        write_book(
            root,
            "polishtime001",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","mode":"standard","cost_usd":1.0,"started_at":1700000000.0,"finished_at":1700000600.0}"#),
            Some(r#"{"model":"claude-opus-4-8","mode":"polish-batch","cost_usd":0.5,"started_at":1700010000.0,"finished_at":1700013600.0}"#),
            true,
        );
        // Book B: second batch polish, 20 minutes — gives the batch bucket two
        // books so its average is an average and not a passthrough.
        write_book(
            root,
            "polishtime002",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","mode":"standard","cost_usd":1.0,"started_at":1700000000.0,"finished_at":1700000600.0}"#),
            Some(r#"{"model":"claude-opus-4-8","mode":"polish-batch","cost_usd":0.5,"started_at":1700010000.0,"finished_at":1700011200.0}"#),
            true,
        );
        // Book C: source-aware (realtime) polish, 5 minutes.
        write_book(
            root,
            "polishtime003",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","mode":"standard","cost_usd":1.0,"started_at":1700000000.0,"finished_at":1700000600.0}"#),
            Some(r#"{"model":"claude-opus-4-8","mode":"polish-source-aware","cost_usd":0.5,"started_at":1700010000.0,"finished_at":1700010300.0}"#),
            true,
        );

        let s = compute_stats(&db_path);

        // 3600 + 1200 + 300 = 5100, and NOT the 1800 of translate time beside it.
        assert!(
            (s.total_polish_seconds - 5100.0).abs() < 1e-9,
            "polish secs {}", s.total_polish_seconds,
        );
        assert!(
            (s.total_translate_seconds - 1800.0).abs() < 1e-9,
            "translate secs {}", s.total_translate_seconds,
        );

        let pb = mode_time_for(&s.polish_time_by_mode, "polish-batch").unwrap();
        assert_eq!(pb.books, 2);
        assert!((pb.avg_seconds - 2400.0).abs() < 1e-9, "batch avg {}", pb.avg_seconds);
        let pr = mode_time_for(&s.polish_time_by_mode, "polish-source-aware").unwrap();
        assert_eq!(pr.books, 1);
        assert!((pr.avg_seconds - 300.0).abs() < 1e-9, "realtime avg {}", pr.avg_seconds);

        // The polish modes stay OUT of the translate table and vice versa —
        // this is the whole point of two vectors rather than one.
        assert!(mode_time_for(&s.time_by_mode, "polish-batch").is_none());
        assert!(mode_time_for(&s.time_by_mode, "polish-source-aware").is_none());
        assert!(mode_time_for(&s.polish_time_by_mode, "standard").is_none());
        let t = mode_time_for(&s.time_by_mode, "standard").unwrap();
        assert_eq!(t.books, 3);
        assert!((t.avg_seconds - 600.0).abs() < 1e-9);
    }

    #[test]
    fn compute_stats_polish_timing_skips_a_summary_that_is_not_a_polish() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let root = dir.path();

        // A polish summary whose mode names a TRANSLATE mode is the mirror of
        // the production-summary anomaly the translate guard exists for: it
        // cannot answer "how long does a polish take", so it is left out.
        write_book(
            root,
            "polishguard001",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","mode":"standard","cost_usd":1.0,"started_at":1700000000.0,"finished_at":1700000600.0}"#),
            Some(r#"{"model":"claude-opus-4-8","mode":"batch","cost_usd":0.5,"started_at":1700010000.0,"finished_at":1700013600.0}"#),
            true,
        );
        // A polish summary with NO mode is a different case — a real polish
        // that ran, only mute about how. Kept, under "unknown", so the count
        // stays honest instead of silently shrinking.
        write_book(
            root,
            "polishguard002",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","mode":"standard","cost_usd":1.0,"started_at":1700000000.0,"finished_at":1700000600.0}"#),
            Some(r#"{"model":"claude-opus-4-8","cost_usd":0.5,"started_at":1700010000.0,"finished_at":1700010900.0}"#),
            true,
        );

        let s = compute_stats(&db_path);

        assert!(mode_time_for(&s.polish_time_by_mode, "batch").is_none());
        let u = mode_time_for(&s.polish_time_by_mode, "unknown").unwrap();
        assert_eq!(u.books, 1);
        assert!((u.avg_seconds - 900.0).abs() < 1e-9);
        // Only the mode-less book's 900s — the mis-moded one contributed nothing.
        assert!(
            (s.total_polish_seconds - 900.0).abs() < 1e-9,
            "polish secs {}", s.total_polish_seconds,
        );
    }

    fn qual_for<'a>(v: &'a [QualityStat], model: &str, lang: &str) -> Option<&'a QualityStat> {
        v.iter().find(|q| q.model == model && q.language == lang)
    }

    #[test]
    fn compute_stats_aggregates_ratings_by_model_language_and_phase() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let root = dir.path();

        for (eid, model, lang) in [
            ("ratebook00001", "claude-opus-4-8", "Swedish"),
            ("ratebook00002", "claude-opus-4-8", "German"),
            ("ratebook00003", "gpt-5.4", "Swedish"),
        ] {
            write_book(
                root,
                eid,
                lang,
                Some(&format!(
                    r#"{{"model":"{model}","mode":"realtime","cost_usd":0.5,"finished_at":1700000000.0}}"#
                )),
                None,
                false,
            );
        }
        // book1: translate very_good (Opus→Swedish) + polish good (Sonnet→Swedish).
        // book2: translate bad (Opus→German).
        // book3: translate rating WITHOUT pinned model/language → falls back to
        //        the book's production model (gpt-5.4) and meta language (Swedish).
        std::fs::write(
            root.join("ratings.json"),
            r#"{
              "ratebook00001": {
                "translate":{"rating":"very_good","rated_at":1.0,"model":"claude-opus-4-8","target_language":"Swedish"},
                "polish":{"rating":"good","rated_at":1.0,"model":"claude-sonnet-4-6","target_language":"Swedish"}
              },
              "ratebook00002": {"translate":{"rating":"bad","rated_at":1.0,"model":"claude-opus-4-8","target_language":"German"}},
              "ratebook00003": {"translate":{"rating":"good","rated_at":1.0}}
            }"#,
        )
        .unwrap();

        let s = compute_stats(&db_path);
        assert_eq!(s.books_rated, 3);

        // Same model, different language → distinct rows.
        let opus_sv = qual_for(&s.translate_quality, "claude-opus-4-8", "Swedish").unwrap();
        assert_eq!((opus_sv.very_good, opus_sv.rated), (1, 1));
        assert!((opus_sv.avg - 3.0).abs() < 1e-9);
        let opus_de = qual_for(&s.translate_quality, "claude-opus-4-8", "German").unwrap();
        assert_eq!((opus_de.bad, opus_de.rated), (1, 1));

        // Polish phase tracked separately, pinned to the polish model.
        let polish = qual_for(&s.polish_quality, "claude-sonnet-4-6", "Swedish").unwrap();
        assert_eq!((polish.good, polish.rated), (1, 1));

        // Fallback: unpinned rating → book's model + meta language.
        assert!(qual_for(&s.translate_quality, "gpt-5.4", "Swedish").is_some());
        assert!(s.polish_quality.iter().all(|q| q.model != "gpt-5.4"));
    }

    #[test]
    fn compute_stats_empty_and_missing_workdir() {
        // Empty work-dir → all-zero summary, no panic.
        let dir = tempfile::tempdir().unwrap();
        let s = compute_stats(&dir.path().join("state.db"));
        assert_eq!(s, StatsSummary::default());

        // Non-existent work-dir → fail-open default.
        let s2 = compute_stats(Path::new("/nonexistent/dir/state.db"));
        assert_eq!(s2, StatsSummary::default());
    }

    /// The glossary pass is part of producing the translation, so every surface
    /// that quotes a book's cost must include it. Stats did not, and on the
    /// reference library the miss reached 71 % of one book.
    #[test]
    fn compute_stats_counts_the_glossary_pass_in_a_books_cost() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let root = dir.path();

        // The shape that exposed it: a book whose glossary cost MORE than its
        // translation (0.63 + 1.56 = 2.19, the D-288 book).
        write_book(
            root,
            "glosheavy0001",
            "Swedish",
            Some(
                r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":0.63,
                    "glossary_cost_usd":1.56,"cache_savings_usd":0.10,
                    "glossary_cache_savings_usd":0.04}"#,
            ),
            None,
            false,
        );
        // A book with no glossary record at all must be unchanged by the fix.
        write_book(
            root,
            "nogloss000001",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":1.00}"#),
            None,
            false,
        );

        let s = compute_stats(&db_path);

        assert!(
            (s.total_cost_usd - 3.19).abs() < 1e-9,
            "glossary spend missing from the lifetime total: {}",
            s.total_cost_usd
        );
        // It must reach the derived figures too, not just the headline — the
        // priciest book is the one whose glossary was the larger half.
        assert_eq!(
            s.priciest_book.as_ref().map(|b| b.title.as_str()),
            Some("glosheavy0001"),
            "a book is ranked by what it cost, glossary included"
        );
        assert!((s.priciest_book.as_ref().unwrap().cost_usd - 2.19).abs() < 1e-9);
        let m = model_cost_for(&s.cost_by_model, "claude-opus-4-8").unwrap();
        assert_eq!(m.books, 2);
        assert!((m.total_usd - 3.19).abs() < 1e-9, "cost-by-model {}", m.total_usd);
        // Same rule, other half of the pair `_attach_glossary_stats` writes.
        assert!(
            (s.total_cache_savings_usd - 0.14).abs() < 1e-9,
            "glossary cache savings missing: {}",
            s.total_cache_savings_usd
        );
    }

    /// A model is charged for the pass it ran, and no other. The blended table
    /// keyed the per-book TOTAL by the translate model, so the cheap model that
    /// translated a book wore the expensive model's polish bill — and that
    /// section is sorted and labelled as the model-choice signal.
    #[test]
    fn compute_stats_charges_each_model_only_for_its_own_pass() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");

        // The measured worst case: Mistral translates for $0.14, Opus polishes
        // for $7.10. Blended, "Mistral Large" showed $7.24 per book.
        write_book(
            dir.path(),
            "splitcost0001",
            "Swedish",
            Some(r#"{"model":"mistral/mistral-large-latest","mode":"batch","cost_usd":0.14}"#),
            Some(r#"{"model":"claude-opus-4-7","cost_usd":7.10}"#),
            true,
        );

        let s = compute_stats(&db_path);

        let t = model_cost_for(&s.cost_by_model, "mistral/mistral-large-latest")
            .expect("the translate model must appear in the translation table");
        assert!(
            (t.avg_usd - 0.14).abs() < 1e-9,
            "the translate model is still wearing the polish bill: {}",
            t.avg_usd
        );
        assert!(
            model_cost_for(&s.cost_by_model, "claude-opus-4-7").is_none(),
            "a polish-only model must not appear in the translation table"
        );

        let p = model_cost_for(&s.polish_cost_by_model, "claude-opus-4-7")
            .expect("the polish model must appear in the polish table");
        assert!((p.avg_usd - 7.10).abs() < 1e-9, "polish avg {}", p.avg_usd);
        assert!(
            model_cost_for(&s.polish_cost_by_model, "mistral/mistral-large-latest").is_none(),
            "the translate model must not appear in the polish table"
        );

        // The book's own total is unchanged — splitting the per-model tables is
        // not a change to what the book cost.
        assert!((s.total_cost_usd - 7.24).abs() < 1e-9, "total {}", s.total_cost_usd);
    }

    /// Scale figures, summed across every pass a book paid for.
    #[test]
    fn compute_stats_totals_chapters_tokens_and_glossary_spend() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        write_book(
            dir.path(),
            "scalebook0001",
            "Swedish",
            Some(
                r#"{"model":"m","mode":"batch","cost_usd":1.00,"glossary_cost_usd":0.25,
                    "total_chapters":40,"translatable_chapters":30,
                    "usage_by_model":{"mistral-large-latest":{"prompt_tokens":1000,"completion_tokens":400}},
                    "glossary_usage_by_model":{"claude-haiku-4-5":{"prompt_tokens":200,"completion_tokens":50}}}"#,
            ),
            Some(
                r#"{"model":"p","cost_usd":0.50,
                    "usage_by_model":{"gpt-4.1":{"prompt_tokens":300,"completion_tokens":100}}}"#,
            ),
            true,
        );

        let s = compute_stats(&db_path);

        // The chapters the run decided to translate — not the book's 40 items,
        // which include front matter it deliberately skipped.
        assert_eq!(s.total_chapters, 30);
        assert_eq!(s.total_prompt_tokens, 1500, "translate + glossary + polish prompt");
        assert_eq!(s.total_completion_tokens, 550);
        // Kept beside the total it is already inside, not added on top of it.
        assert!((s.total_glossary_cost_usd - 0.25).abs() < 1e-9);
        assert!((s.total_cost_usd - 1.75).abs() < 1e-9, "total {}", s.total_cost_usd);
    }

    /// Batch savings and spend-per-month: two figures the scan could always
    /// have produced and never did.
    #[test]
    fn compute_stats_reports_batch_spend_and_monthly_cost() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        // Two batch books in the same month, one realtime book in the next.
        // 1781067106 → 2026-06, 1783700000 → 2026-07.
        write_book(
            dir.path(),
            "batchmonth001",
            "Swedish",
            Some(
                r#"{"model":"m","mode":"batch","cost_usd":1.00,"glossary_cost_usd":0.25,
                    "finished_at":1781067106.0}"#,
            ),
            Some(r#"{"model":"p","cost_usd":0.50}"#),
            true,
        );
        write_book(
            dir.path(),
            "batchmonth002",
            "Swedish",
            Some(r#"{"model":"m","mode":"batch","cost_usd":2.00,"finished_at":1781067200.0}"#),
            None,
            false,
        );
        write_book(
            dir.path(),
            "realtimemon01",
            "Swedish",
            Some(r#"{"model":"m","mode":"standard","cost_usd":4.00,"finished_at":1783700000.0}"#),
            None,
            false,
        );

        let s = compute_stats(&db_path);

        // Batch: translate cost only — not the glossary that rode along, and
        // not the polish, neither of which is evidence about this choice.
        assert_eq!(s.batch_books, 2);
        assert!(
            (s.batch_translate_cost_usd - 3.00).abs() < 1e-9,
            "batch spend {}",
            s.batch_translate_cost_usd
        );

        // Months carry the full per-book cost, and line up with the counts.
        let m = |ym: &str| s.cost_by_month.iter().find(|c| c.month == ym);
        let june = m("2026-06").expect("June bucket");
        assert_eq!(june.books, 2);
        assert!((june.cost_usd - 3.75).abs() < 1e-9, "June {}", june.cost_usd);
        let july = m("2026-07").expect("July bucket");
        assert_eq!(july.books, 1);
        assert!((july.cost_usd - 4.00).abs() < 1e-9, "July {}", july.cost_usd);
        assert_eq!(
            s.cost_by_month.len(),
            s.by_month.len(),
            "the money buckets and the count buckets must be the same buckets"
        );
    }

    /// Naming a historical run is the record's job, not the current menu's —
    /// and a free model winning "cheapest" forever is not a finding.
    #[test]
    fn compute_stats_names_models_from_their_own_records_and_skips_free_cheapest() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        // A retired model: the menus can no longer name it, its summary can.
        write_book(
            dir.path(),
            "retiredmdl001",
            "Swedish",
            Some(
                r#"{"model":"gemini/gemini-2.5-pro","model_label":"Gemini 2.5 Pro",
                    "mode":"batch","cost_usd":0.09}"#,
            ),
            None,
            false,
        );
        // A free model — real, counted, but not the "cheapest book".
        write_book(
            dir.path(),
            "freemodel0001",
            "Swedish",
            Some(r#"{"model":"openrouter/qwen/qwen3-8b","mode":"batch","cost_usd":0.0}"#),
            None,
            false,
        );
        // A polish model that appears on no translate summary still needs a name.
        write_book(
            dir.path(),
            "polishonly001",
            "Swedish",
            Some(r#"{"model":"gemini/gemini-2.5-pro","mode":"batch","cost_usd":0.20}"#),
            Some(r#"{"model":"claude-opus-4-7","model_label":"Opus 4.7","cost_usd":1.00}"#),
            true,
        );

        let s = compute_stats(&db_path);

        let label_for =
            |id: &str| s.model_labels.iter().find(|m| m.model == id).map(|m| m.label.as_str());
        assert_eq!(label_for("gemini/gemini-2.5-pro"), Some("Gemini 2.5 Pro"));
        assert_eq!(label_for("claude-opus-4-7"), Some("Opus 4.7"),
            "a polish-only model must be nameable too");
        assert_eq!(label_for("openrouter/qwen/qwen3-8b"), None,
            "a summary with no model_label contributes no name (the id shows)");

        assert_eq!(
            s.cheapest_book.as_ref().map(|b| b.title.as_str()),
            Some("retiredmdl001"),
            "the free book must not win a race about spending less"
        );
        // …but its zero is still part of the picture.
        assert_eq!(s.books_translated, 3);
    }

    /// An unpriced translate must not swallow a priced polish. The whole cost
    /// arm hung off the translate's pricedness, so a book translated on an
    /// unpriced model and polished on a priced one lost its polish spend from
    /// the lifetime total while the footnote called it merely "excluded".
    #[test]
    fn compute_stats_keeps_priced_polish_when_the_translate_is_unpriced() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        // The measured book: unpriced llama translate, $2.11 gemini polish.
        write_book(
            dir.path(),
            "halfpriced001",
            "Swedish",
            Some(r#"{"model":"openrouter/meta/llama-4-maverick","mode":"batch","cost_usd":null}"#),
            Some(r#"{"model":"gemini/gemini-3-pro-preview","cost_usd":2.11}"#),
            true,
        );
        // A book with neither half priced stays fully excluded.
        write_book(
            dir.path(),
            "nopriceatall1",
            "Swedish",
            Some(r#"{"model":"custom/whatever","mode":"batch","cost_usd":null}"#),
            None,
            false,
        );

        let s = compute_stats(&db_path);
        assert!(
            (s.total_cost_usd - 2.11).abs() < 1e-9,
            "the priced polish is missing from the total: {}",
            s.total_cost_usd
        );
        assert_eq!(s.books_partly_unpriced, 1, "one book is in the figure by half");
        assert_eq!(s.books_unpriced, 1, "one book is missing from it entirely");
        // It is credited to the model that ran it, like any other polish.
        let p = model_cost_for(&s.polish_cost_by_model, "gemini/gemini-3-pro-preview").unwrap();
        assert!((p.total_usd - 2.11).abs() < 1e-9);
        // …and the partly-priced book stays in the average's denominator: it
        // contributed real money, so 2.11 / 1 book, not 2.11 / 0.
        assert!((s.avg_cost_usd - 2.11).abs() < 1e-9, "avg {}", s.avg_cost_usd);
    }

    /// The monthly chart and the lifetime headline must add up the same books.
    ///
    /// They did not: the `month_cost` write lived inside the priced-translate
    /// branch, so the partly-unpriced book's real polish spend reached
    /// `total_cost_usd` and `polish_cost_by_model` and never the bar chart. On the
    /// reference library that was $71.14 of bars under a $73.24 headline — while
    /// the book WAS in the month's book count, since that write was never
    /// conditional on price.
    ///
    /// Asserted as an invariant over a deliberately mixed set rather than as one
    /// number, because the failure mode is a fourth consumer being added and
    /// missed the same way.
    #[test]
    fn compute_stats_monthly_spend_sums_to_the_lifetime_total() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let may = 1746000000.0_f64; // 2025-04-30T08:00Z — one bucket
        let jun = 1748700000.0_f64; // 2025-05-31T13:20Z — another

        // Both halves priced, with a glossary pass: the ordinary book.
        write_book(dir.path(), "bothpriced001", "Swedish",
            Some(&format!(r#"{{"model":"m1","mode":"batch","cost_usd":1.00,
                 "glossary_cost_usd":0.25,"finished_at":{may}}}"#)),
            Some(r#"{"model":"p1","cost_usd":0.50}"#), true);
        // Unpriced translate, PRICED polish — the shape that was missing.
        write_book(dir.path(), "halfpriced002", "Swedish",
            Some(&format!(r#"{{"model":"openrouter/x","mode":"batch","cost_usd":null,
                 "finished_at":{may}}}"#)),
            Some(r#"{"model":"gemini/gemini-3-pro-preview","cost_usd":2.11}"#), true);
        // Neither half priced: contributes nothing, must not distort either side.
        write_book(dir.path(), "nopriced0002", "Swedish",
            Some(&format!(r#"{{"model":"openrouter/y","mode":"batch","cost_usd":null,
                 "finished_at":{jun}}}"#)), None, false);
        // No finished_at at all → no bucket to land in; the total still holds it.
        write_book(dir.path(), "nomonth000001", "Swedish",
            Some(r#"{"model":"m1","mode":"batch","cost_usd":0.75}"#), None, false);

        let s = compute_stats(&db_path);

        let bars: f64 = s.cost_by_month.iter().map(|m| m.cost_usd).sum();
        let dated = 1.00 + 0.25 + 0.50 + 2.11; // everything but the undated book
        assert!(
            (bars - dated).abs() < 1e-9,
            "monthly bars {bars} should hold every dated dollar ({dated})"
        );
        assert!(
            (s.total_cost_usd - (dated + 0.75)).abs() < 1e-9,
            "lifetime total {}", s.total_cost_usd
        );
        // The month that carries the partly-unpriced book: two books, and the
        // polish money is in the bar rather than only in the count.
        let m = s.cost_by_month.iter().find(|m| m.books == 2).expect("a two-book month");
        assert!((m.cost_usd - (1.00 + 0.25 + 0.50 + 2.11)).abs() < 1e-9,
            "the partly-unpriced book's polish is missing from its month: {}", m.cost_usd);
        // And a month whose only book was wholly unpriced reads an honest zero
        // rather than being absent (the book count is still the truth).
        let z = s.cost_by_month.iter().find(|m| m.month != s.cost_by_month[0].month.clone()
            && m.books == 1).map(|m| m.cost_usd);
        assert_eq!(z, Some(0.0), "an all-unpriced month is 0, not missing");
    }

    /// `translatable_chapters` is a subset of `total_chapters`, so a stored value
    /// above it is impossible — on such runs it counted SUB-BATCHES (D-172, the
    /// defect D-356's E2 was withdrawn over). Seven of the reference library's 64
    /// books are over the bound, the worst claiming 113 chapters for a 22-chapter
    /// book, inflating the Stats "chapters" headline by 145 of 2 325.
    #[test]
    fn compute_stats_bounds_translatable_chapters_by_the_books_own_total() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");

        // The measured worst case (`677eae61d74b`): 113 claimed, 22 real.
        write_book(dir.path(), "subbatched001", "Swedish",
            Some(r#"{"model":"m","mode":"batch","cost_usd":1.0,
                 "translatable_chapters":113,"total_chapters":22}"#), None, false);
        // An ordinary book: a genuine subset passes through untouched.
        write_book(dir.path(), "ordinary00001", "Swedish",
            Some(r#"{"model":"m","mode":"batch","cost_usd":1.0,
                 "translatable_chapters":18,"total_chapters":24}"#), None, false);
        // No `total_chapters` (older summary) → nothing to bound against.
        write_book(dir.path(), "unbounded0001", "Swedish",
            Some(r#"{"model":"m","mode":"batch","cost_usd":1.0,
                 "translatable_chapters":9}"#), None, false);

        let s = compute_stats(&db_path);
        assert_eq!(
            s.total_chapters, 22 + 18 + 9,
            "an impossible chapter count must be clamped to the book's own total"
        );
    }

    #[test]
    fn translatable_chapters_clamps_only_the_impossible() {
        let j = |t: &str| serde_json::from_str::<serde_json::Value>(t).unwrap();
        assert_eq!(
            translatable_chapters(&j(r#"{"translatable_chapters":113,"total_chapters":22}"#)),
            22
        );
        assert_eq!(
            translatable_chapters(&j(r#"{"translatable_chapters":18,"total_chapters":24}"#)),
            18
        );
        // Equal is the common, legitimate case: Python falls back to
        // `total_chapters` when the run recorded no translatable count.
        assert_eq!(
            translatable_chapters(&j(r#"{"translatable_chapters":64,"total_chapters":64}"#)),
            64
        );
        assert_eq!(translatable_chapters(&j(r#"{"translatable_chapters":9}"#)), 9);
        assert_eq!(translatable_chapters(&j(r#"{"total_chapters":9}"#)), 0);
        assert_eq!(translatable_chapters(&j("{}")), 0);
    }

    /// A production summary that describes a POLISH must not answer translate
    /// questions. One book on the reference library carries mode "polish-batch"
    /// from a June-2026 finalize bug — it minted a "Polish-batch avg" row in the
    /// translate timing table and credited gpt-4.1 with a translation.
    #[test]
    fn compute_stats_does_not_read_a_polish_summary_as_a_translation() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        write_book(
            dir.path(),
            "legacypol0001",
            "Swedish",
            Some(
                r#"{"model":"gpt-4.1","mode":"polish-batch","cost_usd":0.84,
                    "started_at":1781067106.0,"finished_at":1781068403.0}"#,
            ),
            None, // the polish summary it should have written does not exist
            true,
        );
        // A normal batch book, so the translate-side tables are not empty for
        // reasons unrelated to the guard.
        write_book(
            dir.path(),
            "normalbook001",
            "Swedish",
            Some(
                r#"{"model":"mistral/mistral-large-latest","mode":"batch","cost_usd":0.50,
                    "started_at":1700000000.0,"finished_at":1700003600.0}"#,
            ),
            None,
            false,
        );

        let s = compute_stats(&db_path);

        assert_eq!(count_for(&s.by_mode, "polish-batch"), None,
            "a polish mode must not appear among translation modes");
        assert_eq!(count_for(&s.by_mode, "batch"), Some(1));
        assert_eq!(count_for(&s.by_model, "gpt-4.1"), None,
            "gpt-4.1 translated nothing here");
        assert!(mode_time_for(&s.time_by_mode, "polish-batch").is_none(),
            "the polish run must not appear in time-per-book for translations");
        assert!(model_cost_for(&s.cost_by_model, "gpt-4.1").is_none(),
            "the polish spend must not sit in the translation cost table");

        // Its money is real and stays counted — as a polish, which is what the
        // record actually describes.
        assert!((s.total_cost_usd - 1.34).abs() < 1e-9, "total {}", s.total_cost_usd);
        let p = model_cost_for(&s.polish_cost_by_model, "gpt-4.1")
            .expect("the record describes a polish gpt-4.1 really ran");
        assert!((p.total_usd - 0.84).abs() < 1e-9);
        // It is still one of the user's books.
        assert_eq!(s.books_translated, 2);
    }

    /// The glossary travels with the translation it was bought for, on this
    /// surface as on every other — so the translate table carries it.
    #[test]
    fn compute_stats_puts_the_glossary_with_the_translation_it_served() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        write_book(
            dir.path(),
            "glossplit0001",
            "Swedish",
            Some(
                r#"{"model":"claude-opus-4-8","mode":"realtime","cost_usd":0.63,
                    "glossary_cost_usd":1.56}"#,
            ),
            Some(r#"{"model":"claude-haiku-4-5-20251001","cost_usd":0.08}"#),
            true,
        );
        let s = compute_stats(&db_path);
        let t = model_cost_for(&s.cost_by_model, "claude-opus-4-8").unwrap();
        assert!((t.avg_usd - 2.19).abs() < 1e-9, "translate+glossary {}", t.avg_usd);
        let p = model_cost_for(&s.polish_cost_by_model, "claude-haiku-4-5-20251001").unwrap();
        assert!((p.avg_usd - 0.08).abs() < 1e-9, "polish alone {}", p.avg_usd);
    }

    /// The Library card's money line reads the same summary files the Details
    /// panel does — raw, so the frontend keeps a single owner for the sum.
    #[test]
    fn list_library_carries_cost_and_model_for_the_card() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();
        let root = dir.path();

        write_book(
            root,
            "moneybook0001",
            "Swedish",
            Some(
                r#"{"model":"claude-opus-4-8","model_label":"Opus 4.8","cost_usd":0.63,
                    "glossary_cost_usd":1.56}"#,
            ),
            Some(r#"{"model":"gemini/gemini-2.5-flash","model_label":"Gemini Flash","cost_usd":0.66}"#),
            true,
        );
        // The glossary this book paid for still has its raw calibration record on
        // disk — which is the point: the summary's folded copy is the one the
        // card must read, and the raw record must NOT become a second segment.
        let cal = root.join("calibration").join("moneybook0001");
        std::fs::create_dir_all(&cal).unwrap();
        std::fs::write(
            cal.join("pass.json"),
            r#"{"job_kind":"glossary","total_cost_usd":1.56}"#,
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, output_path, updated_at)
             VALUES ('j1','complete','moneybook0001','translate','/out.epub',?1)",
            params![t],
        )
        .unwrap();

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == "moneybook0001")
            .expect("book must be listed");

        // Raw and unsummed on purpose: 0.63 + 1.56 is the frontend's job, and it
        // is the same helper the Details panel sums with.
        assert_eq!(e.translate_cost_usd, Some(0.63));
        assert_eq!(e.glossary_cost_usd, Some(1.56));
        assert_eq!(e.translate_model.as_deref(), Some("claude-opus-4-8"));
        assert_eq!(e.translate_model_label.as_deref(), Some("Opus 4.8"));
        assert_eq!(e.polish_cost_usd, Some(0.66));
        assert_eq!(e.polish_model_label.as_deref(), Some("Gemini Flash"));
        // A translated book never carries the glossary-only figure, even with a
        // calibration record sitting right there: that spend is already inside
        // glossary_cost_usd, and a second segment would read as extra money.
        assert_eq!(e.glossary_only_cost_usd, None);
        assert_eq!(e.glossary_only_model, None);
    }

    /// A glossary-only book has no production summary, so its calibration
    /// records are the only place its spend exists. A batched chain writes one
    /// record per stage (D-323) — "newest wins" would quote a fifth of the bill.
    #[test]
    fn list_library_sums_every_glossary_record_for_a_glossary_only_book() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                target_language TEXT,
                error           TEXT,
                output_path     TEXT,
                updated_at      REAL NOT NULL
            )",
        )
        .unwrap();
        let t = now_secs();
        let root = dir.path();
        let bd = root.join("chainbook0001");
        fs::create_dir_all(&bd).unwrap();
        fs::write(bd.join("meta.json"), r#"{"epub_id":"chainbook0001"}"#).unwrap();
        fs::write(
            bd.join("glossary.json"),
            r#"{"names":[],"terms":[],"extracted_by":{"names":"claude-haiku-4-5-20251001"}}"#,
        )
        .unwrap();

        // Three stages in the corpus dir …
        let cal = root.join("calibration").join("chainbook0001");
        fs::create_dir_all(&cal).unwrap();
        for (i, cost) in [0.10_f64, 0.05, 0.20].iter().enumerate() {
            fs::write(
                cal.join(format!("stage{i}.json")),
                format!(r#"{{"job_kind":"glossary","total_cost_usd":{cost}}}"#),
            )
            .unwrap();
        }
        // … a fourth in the legacy in-book location, never migrated …
        fs::write(
            bd.join("calibration_legacy.json"),
            r#"{"job_kind":"glossary_two_pass","total_cost_usd":0.03}"#,
        )
        .unwrap();
        // … and a translate record, which is not glossary spend.
        fs::write(
            cal.join("translate.json"),
            r#"{"job_kind":"translate","total_cost_usd":9.99}"#,
        )
        .unwrap();

        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jg','complete','chainbook0001','glossary',?1)",
            params![t],
        )
        .unwrap();

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == "chainbook0001")
            .expect("glossary-only book must be listed");
        assert_eq!(e.status, "glossary");
        let total = e.glossary_only_cost_usd.expect("chain spend must be reported");
        assert!((total - 0.38).abs() < 1e-9, "summed {total}, expected 0.38");
        assert_eq!(
            e.glossary_only_model.as_deref(),
            Some("claude-haiku-4-5-20251001"),
            "the extraction model is the one the Details panel names"
        );
    }

    /// The polish figure follows the SUMMARY, not the polished EPUB. Deleting
    /// the polished file from Finder leaves the summary — and the Details panel
    /// goes on showing its Polish section from that same file, so a card gated
    /// on the EPUB would quietly drop a line the panel still shows.
    #[test]
    fn list_library_reports_polish_spend_without_a_polished_epub() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        write_book(
            dir.path(),
            "orphanpol001",
            "Swedish",
            Some(r#"{"model":"claude-opus-4-8","cost_usd":1.00}"#),
            Some(r#"{"model":"claude-haiku-4-5-20251001","cost_usd":0.08}"#),
            false, // the "(Polished)" EPUB is gone
        );

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == "orphanpol001")
            .expect("book must be listed");
        assert!(!e.polished, "no polished EPUB on disk");
        assert_eq!(
            e.polish_cost_usd,
            Some(0.08),
            "the polish pass was paid for and its summary is right there"
        );
    }

    /// A book that has never run must report no money at all — a $0.00 beside a
    /// model name is a claim about spend, not an absence of one (D-230).
    #[test]
    fn list_library_reports_no_money_for_a_book_that_never_ran() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let bd = dir.path().join("draftbook0001");
        fs::create_dir_all(&bd).unwrap();
        fs::write(bd.join("meta.json"), r#"{"epub_id":"draftbook0001"}"#).unwrap();

        let e = list_library(&db_path)
            .unwrap()
            .into_iter()
            .find(|e| e.epub_id == "draftbook0001")
            .expect("draft must be listed");
        assert_eq!(e.status, "draft");
        assert_eq!(e.translate_cost_usd, None);
        assert_eq!(e.translate_model, None);
        assert_eq!(e.polish_cost_usd, None);
        assert_eq!(e.glossary_only_cost_usd, None);
    }

    // ── spend_since (manual-balance ageing) ────────────────────────────────

    fn spend_db(rows: &[(&str, Option<&str>, Option<f64>, f64)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let conn = Connection::open(dir.path().join("state.db")).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id     TEXT PRIMARY KEY,
                status     TEXT,
                model      TEXT,
                cost_usd   REAL,
                updated_at REAL NOT NULL
            )",
        )
        .unwrap();
        for (i, (status, model, cost, at)) in rows.iter().enumerate() {
            conn.execute(
                "INSERT INTO job_state (job_id, status, model, cost_usd, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                rusqlite::params![format!("j{i}"), status, model, cost, at],
            )
            .unwrap();
        }
        dir
    }

    #[test]
    fn spend_since_counts_only_this_provider_after_the_cutoff() {
        let d = spend_db(&[
            ("complete", Some("claude-sonnet-5"), Some(1.00), 200.0), // in
            ("complete", Some("claude-opus-4-8"), Some(0.50), 300.0), // in
            ("complete", Some("claude-sonnet-5"), Some(9.99), 50.0),  // before cutoff
            ("complete", Some("mistral/mistral-large-latest"), Some(4.0), 250.0), // other
        ]);
        let (spent, counted, skipped) =
            spend_since(&d.path().join("state.db"), "anthropic", 100.0);
        assert!((spent - 1.50).abs() < 1e-9, "spent={spent}");
        assert_eq!(counted, 2);
        assert_eq!(skipped, 0);
    }

    /// Money burned by a run that did not finish is money burned.
    ///
    /// This counted `status='complete'` only, so a job that failed at chapter
    /// 30 of 40, or that the user cancelled, was invisible to the balance —
    /// even though `cost_usd` is a hot column written every few chapters while
    /// the run is in flight (`jobs.py::_running_cost_kwargs`), so those rows
    /// carry a real figure. The readout exists because four of six providers
    /// will not tell an inference key what is left on the account; a readout
    /// that under-counts is worse than no readout, because the user trusts it.
    #[test]
    fn spend_since_counts_money_burned_by_runs_that_did_not_finish() {
        let d = spend_db(&[
            ("complete", Some("claude-sonnet-5"), Some(1.00), 200.0),
            ("failed", Some("claude-sonnet-5"), Some(2.00), 210.0),
            ("cancelled", Some("claude-sonnet-5"), Some(4.00), 220.0),
            ("interrupted", Some("claude-sonnet-5"), Some(8.00), 230.0),
            // A dismissed banner does not refund the run behind it.
            ("dismissed", Some("claude-sonnet-5"), Some(16.00), 240.0),
            // Still in flight, and already billed for what it has done.
            ("running", Some("claude-sonnet-5"), Some(32.00), 250.0),
        ]);
        let (spent, counted, skipped) =
            spend_since(&d.path().join("state.db"), "anthropic", 100.0);
        assert!(
            (spent - 63.00).abs() < 1e-9,
            "every recorded cost counts regardless of how the run ended; \
             spent={spent}"
        );
        assert_eq!(counted, 6);
        assert_eq!(skipped, 0);
    }

    /// A live row that has not priced anything yet is not a gap.
    ///
    /// Widening past `complete` must not turn every just-started job into a
    /// reported hole in the figure — that would make the UI's honesty note
    /// meaningless by crying wolf on rows that have simply not spent yet. A
    /// FINISHED row with no cost is still a gap: it did work and recorded
    /// nothing.
    #[test]
    fn spend_since_does_not_call_a_just_started_run_a_gap() {
        let d = spend_db(&[
            ("running", Some("claude-sonnet-5"), None, 200.0),
            ("failed", Some("claude-sonnet-5"), None, 210.0),
        ]);
        let (spent, counted, skipped) =
            spend_since(&d.path().join("state.db"), "anthropic", 100.0);
        assert_eq!(spent, 0.0);
        assert_eq!(counted, 0);
        assert_eq!(skipped, 1, "only the finished run is a gap");
    }

    #[test]
    fn spend_since_reports_rows_it_could_not_attribute() {
        // A null model or a null cost inside the window is a GAP, not a zero.
        // The manual balance would otherwise drift down too slowly and the user
        // would never learn why. In this library 80 of 169 completed rows carry
        // no cost, so this is the common case, not a corner.
        let d = spend_db(&[
            ("complete", Some("claude-sonnet-5"), Some(1.00), 200.0),
            ("complete", None, Some(3.00), 210.0),
            ("complete", Some("claude-sonnet-5"), None, 220.0),
        ]);
        let (spent, counted, skipped) =
            spend_since(&d.path().join("state.db"), "anthropic", 100.0);
        assert!((spent - 1.00).abs() < 1e-9);
        assert_eq!(counted, 1);
        assert_eq!(skipped, 2);
    }

    #[test]
    fn spend_since_maps_prefixed_ids_to_their_provider() {
        let d = spend_db(&[
            ("complete", Some("gemini/gemini-3.6-flash"), Some(2.0), 200.0),
            ("complete", Some("google/gemini-3.1-pro"), Some(1.0), 210.0),
        ]);
        // Both "gemini/" and "google/" resolve to the "google" account name.
        let (spent, counted, _) =
            spend_since(&d.path().join("state.db"), "google", 100.0);
        assert!((spent - 3.0).abs() < 1e-9, "spent={spent}");
        assert_eq!(counted, 2);
    }

    #[test]
    fn spend_since_on_a_missing_database_is_zero_not_a_panic() {
        let (spent, counted, skipped) =
            spend_since(Path::new("/nonexistent/state.db"), "anthropic", 0.0);
        assert_eq!((spent, counted, skipped), (0.0, 0, 0));
    }

    // ── list_active_runs / running_job_lost_on_quit tests ───────────────────

    /// Schema for the three tables the two functions read. Written out rather
    /// than shared with the other fixtures because these two are the only
    /// readers that need `submitted_at`, `cost_usd` and `phase` on job_state.
    fn active_runs_db(dir: &Path) -> PathBuf {
        let db_path = dir.join("state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id          TEXT PRIMARY KEY,
                status          TEXT,
                epub_id         TEXT,
                job_kind        TEXT,
                phase           TEXT,
                phase_label     TEXT,
                current_chapter INTEGER,
                total_chapters  INTEGER,
                cost_usd        REAL,
                submitted_at    REAL,
                target_language TEXT,
                model           TEXT,
                extra           TEXT,
                updated_at      REAL NOT NULL
             );
             CREATE TABLE batch_state (
                epub_id           TEXT PRIMARY KEY,
                job_id            TEXT,
                status            TEXT,
                total_chapters    INTEGER,
                extra             TEXT,
                updated_at        REAL NOT NULL
             );
             CREATE TABLE glossary_batch_state (
                epub_id           TEXT PRIMARY KEY,
                job_id            TEXT,
                status            TEXT,
                updated_at        REAL NOT NULL
             );",
        )
        .unwrap();
        db_path
    }

    /// A realtime run with no `chapters_done` on its row — an older build, or a
    /// polish run whose loop writes the finished count into the pointer — still
    /// reads off `current_chapter`. The fallback must keep behaving exactly as
    /// it did.
    #[test]
    fn list_active_runs_reads_a_realtime_run() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = active_runs_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        fs::create_dir_all(dir.path().join("book00000001")).unwrap();
        fs::write(
            dir.path().join("book00000001").join("meta.json"),
            r#"{"title":"The Book"}"#,
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, phase, phase_label,
                                    current_chapter, total_chapters, cost_usd, submitted_at,
                                    target_language, model, extra, updated_at)
             VALUES ('j1','running','book00000001','translate','translating',
                     'Translating chapters…', 5, 20, 0.42, ?1, 'Swedish', 'gpt-x',
                     '{\"phase_label_key\":\"phase.translatingChapters\"}', ?1)",
            params![t],
        )
        .unwrap();

        let runs = list_active_runs(&db_path, dir.path()).unwrap();
        assert_eq!(runs.len(), 1);
        let r = &runs[0];
        assert_eq!(r.job_id, "j1");
        assert_eq!(r.title.as_deref(), Some("The Book"));
        assert_eq!(r.percent, Some(25.0));
        assert_eq!(r.cost_usd, Some(0.42));
        assert_eq!(r.started_at, Some(t));
        assert!(!r.batch, "no batch row backs this job");
        assert_eq!(r.phase_label_key.as_deref(), Some("phase.translatingChapters"));
    }

    /// The defect: `current_chapter` is the chapter DISPATCHED, and with
    /// chapter concurrency it reaches the total while chapters are still in
    /// the air. A card that divided it by the total drew "100% done" over a
    /// run with its longest chapter still missing from disk.
    #[test]
    fn list_active_runs_counts_finished_chapters_not_dispatched_ones() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = active_runs_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        fs::create_dir_all(dir.path().join("book00000002")).unwrap();
        fs::write(
            dir.path().join("book00000002").join("meta.json"),
            r#"{"title":"Augusti"}"#,
        )
        .unwrap();
        // The pointer says 7 of 7. Five are actually finished.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, phase, phase_label,
                                    current_chapter, total_chapters, cost_usd, submitted_at,
                                    target_language, model, extra, updated_at)
             VALUES ('j2','running','book00000002','translate','translating',
                     'Translating chapters…', 7, 7, 0.05, ?1, 'Swedish', 'deepseek',
                     '{\"chapters_done\":5}', ?1)",
            params![t],
        )
        .unwrap();

        let runs = list_active_runs(&db_path, dir.path()).unwrap();
        let r = runs.iter().find(|r| r.job_id == "j2").unwrap();
        assert_eq!(
            r.percent,
            Some(5.0 / 7.0 * 100.0),
            "the card must count finished chapters, not dispatched ones"
        );
    }

    /// Zero finished is a real answer and must not fall through to the pointer:
    /// a run that has dispatched a wave and finished none of it is at 0%, and
    /// reading the pointer there would open the card at "14% done" before a
    /// single chapter existed.
    #[test]
    fn list_active_runs_treats_zero_finished_as_zero_and_not_as_missing() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = active_runs_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        fs::create_dir_all(dir.path().join("book00000003")).unwrap();
        fs::write(
            dir.path().join("book00000003").join("meta.json"),
            r#"{"title":"Nothing yet"}"#,
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, phase, phase_label,
                                    current_chapter, total_chapters, cost_usd, submitted_at,
                                    target_language, model, extra, updated_at)
             VALUES ('j3','running','book00000003','translate','translating',
                     'Translating chapters…', 1, 7, 0.0, ?1, 'Swedish', 'deepseek',
                     '{\"chapters_done\":0}', ?1)",
            params![t],
        )
        .unwrap();

        let runs = list_active_runs(&db_path, dir.path()).unwrap();
        let r = runs.iter().find(|r| r.job_id == "j3").unwrap();
        assert_eq!(r.percent, Some(0.0));
    }

    /// Several books at once is the point of stage 2, and this query is what
    /// every surface that shows them reads. A translate run and a polish run on
    /// two different books must both come back, newest first, each carrying its
    /// own kind — the strip draws one row per entry and the Library card looks
    /// itself up by `epub_id`, so a query that collapsed them would silently
    /// leave the second book with no way back into its own run.
    #[test]
    fn list_active_runs_returns_every_running_book_not_just_one() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let db_path = active_runs_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        for (id, title) in [("book00000001", "First"), ("book00000002", "Second")] {
            fs::create_dir_all(dir.path().join(id)).unwrap();
            fs::write(
                dir.path().join(id).join("meta.json"),
                format!(r#"{{"title":"{title}"}}"#),
            )
            .unwrap();
        }
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, phase,
                                    current_chapter, total_chapters, submitted_at,
                                    model, updated_at)
             VALUES ('j1','running','book00000001','translate','translating',
                     5, 20, ?1, 'gpt-x', ?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, phase,
                                    current_chapter, total_chapters, submitted_at,
                                    model, updated_at)
             VALUES ('j2','running','book00000002','polish','polishing',
                     1, 4, ?1, 'claude-y', ?2)",
            params![t, t + 1.0],
        )
        .unwrap();

        let runs = list_active_runs(&db_path, dir.path()).unwrap();
        assert_eq!(runs.len(), 2, "a second running book disappeared");
        // ORDER BY updated_at DESC — the one that moved most recently leads.
        assert_eq!(runs[0].job_id, "j2");
        assert_eq!(runs[0].job_kind.as_deref(), Some("polish"));
        assert_eq!(runs[0].title.as_deref(), Some("Second"));
        assert_eq!(runs[0].percent, Some(25.0));
        assert_eq!(runs[1].job_id, "j1");
        assert_eq!(runs[1].job_kind.as_deref(), Some("translate"));
        assert_eq!(runs[1].title.as_deref(), Some("First"));
    }

    /// The quit prompt fires on "is any run ours to lose", and with several
    /// books running that has to stay true when only SOME of them are held by a
    /// provider. A batch survives the quit; the realtime run beside it does not.
    #[test]
    fn running_job_lost_on_quit_sees_past_a_batch_that_would_survive() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = active_runs_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, submitted_at, updated_at)
             VALUES ('j-batch','running','book00000001','translate', ?1, ?2)",
            params![t, t + 1.0],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, submitted_at, updated_at)
             VALUES ('j-live','running','book00000002','translate', ?1, ?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, job_id, status, updated_at)
             VALUES ('book00000001','j-batch','polling', ?1)",
            params![t],
        )
        .unwrap();

        // The batch is the most recently updated row, so a query that stopped at
        // the newest running job would answer "nothing to lose" while a live
        // realtime run was one row behind it.
        assert_eq!(
            running_job_lost_on_quit(&db_path).unwrap().as_deref(),
            Some("book00000002"),
        );
    }

    /// While the provider holds the work, the job row's chapter pointer is not
    /// the truth — the batch's own counts are. Reading the job row there would
    /// report a book as 0 % for the hours the queue takes.
    #[test]
    fn list_active_runs_prefers_batch_counts_while_the_provider_holds_the_work() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = active_runs_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, phase,
                                    current_chapter, total_chapters, updated_at)
             VALUES ('j2','running','bookbatch0001','translate','batch_polling', 1, 40, ?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, job_id, status, total_chapters, extra, updated_at)
             VALUES ('bookbatch0001','j2','polling', 40,
                     '{\"batch_progress\":{\"total\":40,\"completed\":10,\"succeeded\":10,\"failed\":0}}', ?1)",
            params![t],
        )
        .unwrap();

        let runs = list_active_runs(&db_path, dir.path()).unwrap();
        assert_eq!(runs.len(), 1);
        assert!(runs[0].batch);
        assert_eq!(runs[0].percent, Some(25.0),
                   "10 of 40 at the provider, not 1 of 40 on the job row");
    }

    /// A provider that reports no counts yet leaves no honest numerator. `None`
    /// is the answer the card needs — it draws an indeterminate bar; a 0 there
    /// would read as "stuck" rather than "waiting".
    #[test]
    fn list_active_runs_has_no_percent_for_a_queued_batch_with_no_counts() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = active_runs_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, phase, updated_at)
             VALUES ('j3','running','bookqueued001','translate','batch_polling', ?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, job_id, status, total_chapters, extra, updated_at)
             VALUES ('bookqueued001','j3','submitted', 40, '{}', ?1)",
            params![t],
        )
        .unwrap();

        let runs = list_active_runs(&db_path, dir.path()).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].percent, None);
    }

    /// The same exclusion list_library and get_interrupted_jobs carry: a
    /// polish_preview is a scratch sample on a finished book, and reporting it
    /// as an active run would put a progress bar on a book that is done.
    #[test]
    fn list_active_runs_excludes_polish_preview_and_non_running_rows() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = active_runs_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        for (jid, status, kind) in [
            ("jpp", "running", "polish_preview"),
            ("jdone", "complete", "translate"),
            ("jint", "interrupted", "translate"),
        ] {
            conn.execute(
                "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
                 VALUES (?1, ?2, 'anybook000001', ?3, ?4)",
                params![jid, status, kind, t],
            )
            .unwrap();
        }
        assert!(list_active_runs(&db_path, dir.path()).unwrap().is_empty());
    }

    #[test]
    fn list_active_runs_is_empty_without_a_db_or_a_table() {
        let dir = tempfile::tempdir().unwrap();
        assert!(list_active_runs(Path::new("/nonexistent/state.db"), dir.path())
            .unwrap()
            .is_empty());
        let empty = dir.path().join("empty.db");
        Connection::open(&empty).unwrap();
        assert!(list_active_runs(&empty, dir.path()).unwrap().is_empty());
    }

    /// The quit prompt's predicate. A realtime run dies with the sidecar and is
    /// worth asking about; work parked at a provider survives and is not.
    #[test]
    fn running_job_lost_on_quit_ignores_work_held_at_a_provider() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = active_runs_db(dir.path());
        let conn = Connection::open(&db_path).unwrap();
        let t = now_secs();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jb','running','bookbatch0001','translate', ?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, job_id, status, updated_at)
             VALUES ('bookbatch0001','jb','polling', ?1)",
            params![t],
        )
        .unwrap();
        assert_eq!(running_job_lost_on_quit(&db_path).unwrap(), None,
                   "a batch is held by the provider — quitting loses nothing");

        // A glossary chain lives in its OWN table, and subtracting only
        // batch_state was the bug this half exists to stop: the chain is just
        // as safe, so prompting for it would be a warning with no consequence.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jg','running','bookgloss0001','glossary', ?1)",
            params![t],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO glossary_batch_state (epub_id, job_id, status, updated_at)
             VALUES ('bookgloss0001','jg','polling', ?1)",
            params![t],
        )
        .unwrap();
        assert_eq!(running_job_lost_on_quit(&db_path).unwrap(), None);

        // …and a realtime run, backed by neither, is the one to ask about.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('jr','running','bookreal000001','translate', ?1)",
            params![t + 1.0],
        )
        .unwrap();
        assert_eq!(
            running_job_lost_on_quit(&db_path).unwrap().as_deref(),
            Some("bookreal000001"),
        );
    }

    /// A DB written before `glossary_batch_state` existed must not make the
    /// predicate throw — a `NOT IN (SELECT … )` against a missing table is an
    /// error, not an empty set, which would have made the app unquittable-
    /// looking (the prompt would never appear) or noisy in the log.
    #[test]
    fn running_job_lost_on_quit_survives_a_db_without_the_batch_tables() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("old.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id TEXT PRIMARY KEY, status TEXT, epub_id TEXT,
                job_kind TEXT, updated_at REAL NOT NULL)",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, job_kind, updated_at)
             VALUES ('j','running','bookold000001','translate', 1.0)",
            [],
        )
        .unwrap();
        assert_eq!(
            running_job_lost_on_quit(&db_path).unwrap().as_deref(),
            Some("bookold000001"),
        );
        assert_eq!(
            running_job_lost_on_quit(Path::new("/nonexistent/state.db")).unwrap(),
            None,
        );
    }
}
