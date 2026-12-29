pub mod db;
pub mod ereader_send;
pub mod keychain;
pub mod net_cache;
pub mod news;
pub mod provider_status;
pub mod ratings;
pub mod sidecar;
pub mod ui_flags;
pub mod ui_prefs;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use regex::Regex;
use serde::{Deserialize, Serialize};
use sidecar::{SidecarCommand, SidecarState, respawn_sidecar, spawn_sidecar, write_stdin_command};
use tauri::{Manager, State};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons};
use uuid::Uuid;

// ── Polishable book list ───────────────────────────────────────────────────────

/// One entry in the polishable-books list returned by `get_polishable_books`.
#[derive(Debug, Clone, Serialize)]
pub struct PolishableBook {
    pub epub_id: String,
    pub title: String,
    pub author: String,
    pub has_cover: bool,
    /// Absolute path to the cover image file (e.g. cover.jpg in the epub_id dir).
    pub cover_path: Option<String>,
    pub polish_output_exists: bool,
    pub uploaded_at: Option<String>,
    /// Language the book was translated INTO, from meta.json. Drives the polish
    /// view's language chip and the value passed to the polish job. None for
    /// books translated before this field was persisted (the polish job then
    /// recovers it server-side via resolve_polish_target_language).
    pub target_language: Option<String>,
    /// Translatable chapter count from production_summary.json; 0 if unavailable.
    pub chapter_count: u32,
    /// Sum of .xhtml byte sizes in chapters/ — proxy for character count.
    pub total_chapter_chars: u64,
    // ── Production metadata, read from production_summary.json. All optional:
    //    older runs predate some keys, so the UI must tolerate None. ──────────
    /// "translate" | "polish" — which pass produced the canonical summary.
    pub kind: Option<String>,
    /// Raw model id (e.g. "claude-opus-4-8") and its human label ("Opus 4.8").
    pub model: Option<String>,
    pub model_label: Option<String>,
    /// Speed mode: "standard" (realtime) | "batch" | "polish" | … + label.
    pub mode: Option<String>,
    pub mode_label: Option<String>,
    /// Glossary strategy: "single" | "deep" | "freeze-list" | "reused" | "none".
    /// "deep" implies Voice & style analysis ran.
    pub glossary_mode: Option<String>,
    pub glossary_label: Option<String>,
    /// Run timing (unix seconds); duration = finished_at - started_at.
    pub started_at: Option<f64>,
    pub finished_at: Option<f64>,
    /// Pre-computed dollar cost of the run.
    pub cost_usd: Option<f64>,
    /// Sampling temperature the translate pass ran at. None for older runs whose
    /// summary predates the key, or models that ignore it (run at provider default).
    pub translate_temperature: Option<f64>,
    /// Output toggles. None for runs whose summary predates these keys.
    pub include_colophon: Option<bool>,
    pub bilingual: Option<bool>,
}

/// True iff `s` is a 12-character lowercase hex string (epub_id format).
fn is_epub_id(s: &str) -> bool {
    s.len() == 12 && s.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'))
}

/// A chapter file stem as `app/storage.py::safe_id` produces them: every
/// character outside `[A-Za-z0-9_-]` is replaced before an MD5 slice is appended
/// (storage.py:482), so the output alphabet is closed and anything outside it is
/// not a stem this app wrote.
///
/// Whitelisting the alphabet rather than blacklisting `..` and separators: this
/// value arrives from the frontend and is joined onto a filesystem path, and one
/// closed class is easier to keep correct than a list of what to exclude. The
/// length cap is belt-and-braces against a path-length denial on Windows — a
/// real stem is the sanitized id plus seven characters.
fn is_chapter_sid(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 300
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn scan_polishable_books(work_dir: &Path) -> Result<Vec<PolishableBook>, String> {
    if !work_dir.exists() {
        return Ok(vec![]);
    }
    let mut books: Vec<(String, PolishableBook)> = Vec::new();

    let entries = std::fs::read_dir(work_dir).map_err(|e| e.to_string())?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();

        if !is_epub_id(&name) { continue; }
        if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) { continue; }

        let dir = entry.path();

        // Two required artifacts: the source, and translated chapters to polish.
        //
        // glossary.json is deliberately NOT one of them. A book translated with
        // Auto-glossary off never has one, and that book was silently missing
        // from this list — no card, no explanation — while the glossary help
        // recommends switching Auto-glossary off for a memoir or an essay
        // collection. Polish itself handles a missing glossary (the freeze list
        // has a no-glossary branch); the exclusion happened here, before any of
        // that code could run.
        if !dir.join("source.epub").exists() { continue; }
        let chapters_dir = dir.join("chapters");
        if !chapters_dir.exists() { continue; }
        let has_xhtml = std::fs::read_dir(&chapters_dir)
            .ok()
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .any(|e| e.path().extension().map(|x| x == "xhtml").unwrap_or(false))
            })
            .unwrap_or(false);
        if !has_xhtml { continue; }
        // Only show books whose translation actually completed.
        if !dir.join("production_summary.json").exists() { continue; }

        // Read meta.json for title/author/cover
        let meta: serde_json::Value = dir.join("meta.json")
            .to_str()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));

        let epub_id = name.to_string();
        let title = meta.get("title").and_then(|v| v.as_str())
            .unwrap_or(&epub_id).to_string();
        let author = meta.get("author").and_then(|v| v.as_str())
            .unwrap_or("").to_string();
        let cover_filename = meta.get("cover").and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let cover_path = cover_filename.as_ref()
            .map(|f| dir.join(f).to_string_lossy().to_string());
        let has_cover = cover_path.is_some();
        let uploaded_at = meta.get("uploaded_at").and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let target_language = meta.get("target_language").and_then(|v| v.as_str())
            .map(|s| s.to_string());
        // The polish pipeline writes "{Title} (Polished)[ (Intensity)].epub"
        // into the work-dir, NOT a fixed "polish_output.epub" — scan for the
        // real pattern so the "already polished" signal isn't always false.
        let polish_output_exists = db::scan_polish_outputs(&dir).0 > 0;

        // chapter_count: read from production_summary.json (translatable_chapters
        // field), bounded by the book's own total_chapters — see
        // `db::translatable_chapters` for why the stored value can be impossible.
        // This is the polish estimate's per-chapter multiplier (critic call,
        // critic verdict, cached system prefix), so an inflated count over-quotes;
        // measured at +2 % / $0.37 across the seven affected books, which is small
        // because the char-driven terms dominate — the number is fixed here
        // because it is the same field and the same clamp, not because of the money.
        let summary: serde_json::Value = dir.join("production_summary.json")
            .to_str()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));
        // Precedence is unchanged — `translatable_chapters` when the KEY is
        // present, else `total_chapters` — so a run that genuinely found nothing
        // translatable still reports 0 rather than borrowing the book's total.
        let chapter_count = if summary.get("translatable_chapters").is_some() {
            db::translatable_chapters(&summary)
        } else {
            summary.get("total_chapters").and_then(|v| v.as_u64()).unwrap_or(0)
        } as u32;

        // Production metadata for the in-app translation-info line.
        let s_str = |k: &str| summary.get(k).and_then(|v| v.as_str()).map(str::to_string);
        let s_f64 = |k: &str| summary.get(k).and_then(serde_json::Value::as_f64);
        let s_bool = |k: &str| summary.get(k).and_then(serde_json::Value::as_bool);
        let meta_kind = s_str("kind");
        let model = s_str("model");
        let model_label = s_str("model_label");
        let mode = s_str("mode");
        let mode_label = s_str("mode_label");
        let glossary_mode = s_str("glossary_mode");
        let glossary_label = s_str("glossary_label");
        let started_at = s_f64("started_at");
        let finished_at = s_f64("finished_at");
        let cost_usd = s_f64("cost_usd");
        let translate_temperature = s_f64("translate_temperature");
        let include_colophon = s_bool("include_colophon");
        let bilingual = s_bool("bilingual");

        // total_chapter_chars: sum .xhtml byte sizes in chapters/ as a char proxy.
        let total_chapter_chars = std::fs::read_dir(&chapters_dir)
            .ok()
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().map(|x| x == "xhtml").unwrap_or(false))
                    .filter_map(|e| e.metadata().ok())
                    .map(|m| m.len())
                    .sum::<u64>()
            })
            .unwrap_or(0);

        // Sort key: uploaded_at ISO string (lexicographically correct), or mtime fallback.
        let sort_key = uploaded_at.clone().unwrap_or_else(|| {
            dir.join("source.epub")
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs().to_string())
                .unwrap_or_default()
        });

        books.push((sort_key, PolishableBook {
            epub_id, title, author, has_cover, cover_path, polish_output_exists, uploaded_at,
            target_language,
            chapter_count, total_chapter_chars,
            kind: meta_kind, model, model_label, mode, mode_label,
            glossary_mode, glossary_label, started_at, finished_at, cost_usd,
            translate_temperature, include_colophon, bilingual,
        }));
    }

    books.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(books.into_iter().map(|(_, b)| b).collect())
}

// ── Progress event ─────────────────────────────────────────────────────────────

/// The marker `cli/sidecar.py::CONVERT_PROGRESS_PREFIX` writes in front of each
/// progress line. Duplicated here rather than shared because the two ends are
/// two languages; `tests/test_convert_progress.py` pins them to each other.
const CONVERT_PROGRESS_PREFIX: &str = "LIBYX-PROGRESS ";

/// Pull the progress ticks out of one chunk of the sidecar's stderr.
///
/// A free function so it can be tested without a process: the alternative is a
/// bar whose only proof is watching one move, and the failure it has to survive
/// — a prefixed line arriving glued to a pdfminer warning, or split across two
/// reads — is exactly the kind that shows up on the one book nobody tried.
/// A line that does not parse is dropped rather than guessed at; the next tick
/// is at most one percent away.
fn parse_progress_ticks(chunk: &str) -> Vec<PdfConvertProgress> {
    chunk
        .lines()
        .filter_map(|line| line.trim().strip_prefix(CONVERT_PROGRESS_PREFIX))
        .filter_map(|json| serde_json::from_str::<PdfConvertProgress>(json).ok())
        .collect()
}

/// One page-progress tick from a running PDF conversion.
///
/// Its own type rather than a reuse of `ProgressEvent`: a conversion has no
/// `job_id`, no chapters and no cost, and the forty fields it would have to
/// send as `None` are forty chances to imply something that is not true.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PdfConvertProgress {
    /// Which step is reporting. `"reading"` is the only one the Python side
    /// emits today — it is 90–97% of the wall clock — but the field is on the
    /// wire so a second step does not need a second event shape.
    pub phase: String,
    pub done: i64,
    pub total: i64,
}

/// Subset of JobStatus fields emitted over the Channel on each relevant change.
#[derive(Debug, Clone, Serialize)]
pub struct ProgressEvent {
    pub job_id: String,
    pub status: Option<String>,
    pub phase: Option<String>,
    pub phase_label: Option<String>,
    /// D-216: i18n key + params for the live-progress label, so the frontend can
    /// localize it (falling back to the English `phase_label`). Parsed from extra.
    pub phase_label_key: Option<String>,
    pub phase_label_params: Option<serde_json::Value>,
    pub current_chapter: Option<i64>,
    pub total_chapters: Option<i64>,
    pub error: Option<String>,
    /// D-216: i18n key + params for the failure message; frontend localizes the
    /// wrapper and keeps the raw detail (so error categorization still matches).
    pub error_key: Option<String>,
    pub error_params: Option<serde_json::Value>,
    pub output_path: Option<String>,
    /// Book work-dir identifier, set once when the job is created.
    /// `None` until the sidecar has written the first DB row for this job.
    pub epub_id: Option<String>,
    /// Actual job cost in USD, populated at job completion.
    pub cost_usd: Option<f64>,
    /// TOC title for the chapter currently being translated.
    /// Derived from `extra.chapter_labels[current_chapter - 1]` if available.
    pub current_chapter_label: Option<String>,
    /// Full ordered list of TOC titles for all spine chapters.
    /// Written once at job start; used by the frontend to populate tile tooltips.
    pub chapter_labels: Option<Vec<String>>,
    /// Spine-aligned file stems (`app/storage.py::safe_id`), so the live
    /// side-by-side view can address any chapter by position. Written once at
    /// job start, alongside `chapter_labels` and from the same walk — which is
    /// what lets a view opened at chapter 40 reach back to chapter 1 rather
    /// than only knowing the stems that streamed past while it was open.
    pub chapter_sids: Option<Vec<String>>,
    /// The stem of the chapter being worked on right now. Sent by the engine
    /// rather than derived here: `safe_id` is a regex plus an MD5 slice, and a
    /// second implementation of it on this side is a divergence waiting for the
    /// first chapter id with punctuation in it.
    pub current_chapter_sid: Option<String>,
    /// 0-based indices of chapters pre-classified as non-translatable (cover,
    /// toc, endnotes, etc.). Written once at job start so the UI can mark
    /// those tiles amber/skipped before the loop reaches them.
    pub skipped_indices: Option<Vec<i64>>,
    /// 0-based indices of chapters that are FINISHED — translated this run or
    /// reused from a previous one. Grows during the run. The grid used to
    /// derive this from position (everything below `current_chapter` was
    /// green), which only tells the truth one chapter at a time: with a wave of
    /// N in flight `current_chapter` is what was DISPATCHED, so up to N-1 tiles
    /// claimed to be finished before their files existed. `None` on a job that
    /// predates the field, and the UI falls back to the positional rule there.
    pub done_indices: Option<Vec<i64>>,
    /// 0-based indices of chapters where the omission guard escalated — the
    /// translation came back suspiciously short even after a rescue retry.
    /// Grows during the run; the UI badges those chapter tiles.
    pub omission_indices: Option<Vec<i64>>,
    /// 0-based indices of chapters whose translate response looks renumbered
    /// (paragraphs possibly placed against the wrong ids). Report only — the
    /// chapter is written and kept; nothing is re-indexed or re-billed,
    /// because at the shipped threshold most flags are false. Deliberately
    /// separate from omission_indices: different failure, different fix.
    pub drift_indices: Option<Vec<i64>>,
    /// 0-based indices of chapters whose realtime translation raised and were
    /// left in the SOURCE language. Grows during the run; the UI badges those
    /// tiles red so a failed chapter isn't shown as a green ✓.
    pub failed_indices: Option<Vec<i64>>,
    /// 0-based indices of chapters the wrong-language guard flagged — the text
    /// reads as the SOURCE language rather than the target. Custom endpoints
    /// only, advisory: the chapter is still written and still downloadable.
    /// Grows during the run; the UI dots those tiles.
    pub wrong_language_indices: Option<Vec<i64>>,
    /// `{expected, detected}` language names for the flag above, so the tooltip
    /// can name both instead of saying "wrong language". One object per run —
    /// the check is binary against a known pair, so `detected` is always the
    /// source language.
    pub wrong_language_detail: Option<serde_json::Value>,
    /// True while the batch finalizer is redoing incomplete sections with
    /// realtime calls (a chapter the provider returned unparseable or dropped).
    /// Drives the extra "Applying" detail line. Parsed from `extra.rescue_active`.
    pub rescue_active: Option<bool>,
    /// How many sections came back incomplete and are being redone directly.
    pub rescue_chapters_total: Option<i64>,
    /// Total paragraphs to redo, when known upfront (polish). 0/None = unknown
    /// (translate discovers as it goes) — the UI shows a running tally instead.
    pub rescue_blocks_total: Option<i64>,
    /// Paragraphs redone so far across all rescued sections (global, cumulative).
    pub rescue_blocks_done: Option<i64>,
    /// Paragraphs a rescue couldn't fix (stamped for a later Recover). Lets the
    /// rescue box warn "N couldn't be fixed" instead of surprising at job-end.
    pub rescue_failed: Option<i64>,
    /// How many chapters the run is ACTUALLY translating at once, which is not
    /// always what the user asked for: `resolve_chapter_concurrency` degrades
    /// the request when the provider is unadmitted, when the semaphore is
    /// smaller, or when the model's own per-minute token ceiling cannot carry
    /// a second reply. Sent so the screen can say so instead of just running
    /// slower than the picker implied.
    pub chapter_concurrency: Option<i64>,
    /// Live reviewer tallies during a polish run — chapters the critic judged
    /// good enough to skip vs. chapters it sent to polish. Explain why a polish
    /// run is faster/cheaper than the estimate.
    pub polish_skipped_by_critic: Option<i64>,
    pub polish_triggered_by_critic: Option<i64>,
    /// Progress through the critic phase: chapters reviewed / chapters to
    /// review. One LLM call each, and until these existed the whole phase was a
    /// single unchanging line — the only per-item work in the app outside a
    /// chapter loop. A COUNT, not a position: the reviews complete out of order.
    pub critic_done: Option<i64>,
    pub critic_total: Option<i64>,
    /// Chapters the polish run will not send to a model: the critic judged them
    /// good enough, or they are apparatus. Written at submit
    /// (`polish_book_batch_job`) and the honest explanation for a bill coming in
    /// under the estimate.
    pub skipped_chapter_names: Option<Vec<String>>,
    /// True when Pass 1b (voice & style) failed and the run fell back to a
    /// names-&-terms-only glossary — a silent quality downgrade the user paid
    /// for; the UI surfaces a persistent banner.
    pub voice_degraded: Option<bool>,
    /// True when this job failed but the book's paid chapters are still on disk
    /// and the Library offers Recover. Set by Python on every recoverable abort
    /// (`extra.recoverable`); the result screen shows "Recover in Library →"
    /// from it. Structural on purpose — the frontend used to infer this by
    /// matching one literal substring of the error text, which silently missed
    /// the most common recoverable abort of all (session 216).
    pub recoverable: Option<bool>,
    /// Live rate-limit readout for the provider currently being called:
    /// `{provider, tightest, requests?, tokens?, reset_in_seconds?,
    /// waiting_seconds?, waiting_is_rate_limit?}`. Written by the spend pulse
    /// from headers Libyx already receives on every response — no extra API
    /// call produces it.
    ///
    /// Passed through as an opaque object rather than flattened into columns
    /// because the shape is provider-dependent: OpenAI reports both axes,
    /// OpenRouter only requests, and DeepSeek/Gemini report nothing at all and
    /// can still carry a `waiting_seconds`. The frontend is the only layer that
    /// needs to know which of those it got.
    ///
    /// `None` means "show nothing" — Python clears the key explicitly when the
    /// condition ends, and a JSON null is normalised to None here so the
    /// renderer never has to tell the two apart.
    pub rate_limit: Option<serde_json::Value>,
    /// `{status, charged_usd, computed_usd, difference_usd?, currency}` — what
    /// the provider's own balance says this run cost, against what Libyx
    /// computed from its price table. Present only on DeepSeek and OpenRouter
    /// runs, and only when the two figures are honestly comparable (Python's
    /// `account_balance.reconcile` returns nothing otherwise).
    ///
    /// The point is that the computed number has never been checked against
    /// anything, and the price table has gone stale twice in two sessions.
    pub cost_reconciliation: Option<serde_json::Value>,
}

/// True when `status` is one of the values Python writes at job completion.
fn is_terminal(status: Option<&str>) -> bool {
    matches!(
        status,
        Some("complete") | Some("failed") | Some("cancelled") | Some("interrupted")
    )
}

/// True when any frontend-visible field differs from the previous event.
/// Pure function — no I/O, no DB. Tested independently.
fn progress_changed(prev: Option<&ProgressEvent>, curr: &ProgressEvent) -> bool {
    match prev {
        None => true,
        Some(p) => {
            p.status != curr.status
                || p.phase != curr.phase
                || p.phase_label != curr.phase_label
                || p.phase_label_key != curr.phase_label_key
                || p.current_chapter != curr.current_chapter
                || p.total_chapters != curr.total_chapters
                || p.error != curr.error
                || p.error_key != curr.error_key
                || p.output_path != curr.output_path
                || p.current_chapter_label != curr.current_chapter_label
                || p.omission_indices != curr.omission_indices
                || p.drift_indices != curr.drift_indices
                || p.failed_indices != curr.failed_indices
                || p.wrong_language_indices != curr.wrong_language_indices
                || p.cost_usd != curr.cost_usd
                || p.rescue_active != curr.rescue_active
                || p.rescue_chapters_total != curr.rescue_chapters_total
                || p.rescue_blocks_total != curr.rescue_blocks_total
                || p.rescue_blocks_done != curr.rescue_blocks_done
                || p.rescue_failed != curr.rescue_failed
                || p.chapter_concurrency != curr.chapter_concurrency
                || p.polish_skipped_by_critic != curr.polish_skipped_by_critic
                || p.polish_triggered_by_critic != curr.polish_triggered_by_critic
                // Without these three the fields are written to SQLite and never
                // delivered: this list is the whole gate on the progress channel,
                // and a field missing from it makes its writer look broken.
                || p.critic_done != curr.critic_done
                || p.critic_total != curr.critic_total
                || p.skipped_chapter_names != curr.skipped_chapter_names
                || p.voice_degraded != curr.voice_degraded
                || p.recoverable != curr.recoverable
                // Counts as a change on purpose, even though the countdown
                // inside it moves on most ticks: a readout that exists to
                // prove the app is alive during a stall is worth an event.
                || p.rate_limit != curr.rate_limit
                || p.cost_reconciliation != curr.cost_reconciliation
        }
    }
}

// ── Path validation ────────────────────────────────────────────────────────────

/// Validate a user-supplied output path against a small allow-list of
/// user-writable roots: Downloads, Documents, Desktop, and the home directory.
/// Defence-in-depth against a compromised frontend supplying paths outside
/// the user's normal save areas — the Save dialog already constrains paths
/// in the happy case, but we never blindly forward an IPC string to the sidecar.
///
/// The per-user app data directory is *not* on the allow-list even though it
/// is technically writable: it stores internal state (api_keys.json, state.db,
/// chapter files, glossaries) and accepting it as an output target would let
/// a compromised frontend trick the sidecar into overwriting those files
/// with EPUB binary content. Output EPUBs belong in user-facing dirs.
///
/// Canonicalises the parent dir (resolves `..` and symlinks) and rejects
/// any path whose parent doesn't fall under one of the allowed roots.
/// Returns the cleaned absolute path (canonical parent + original filename).
fn validate_output_path(path_str: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(path_str);
    if !path.is_absolute() {
        return Err(format!("output_path must be absolute: {}", path_str));
    }
    let parent = path
        .parent()
        .ok_or_else(|| format!("output_path has no parent dir: {}", path_str))?;
    let canonical_parent = std::fs::canonicalize(parent).map_err(|e| {
        format!(
            "output_path parent dir not accessible ({}): {}",
            parent.display(),
            e
        )
    })?;
    let filename = path
        .file_name()
        .ok_or_else(|| format!("output_path has no filename: {}", path_str))?;

    let user_dirs = directories::UserDirs::new()
        .ok_or_else(|| "Could not resolve user directories".to_string())?;
    let base_dirs = directories::BaseDirs::new()
        .ok_or_else(|| "Could not resolve base directories".to_string())?;

    // Deny-list comes first: app data dir is a subdirectory of home_dir on
    // every platform (macOS ~/Library/Application Support, Linux ~/.local/share,
    // Windows ~/AppData/Local), so the allow-list alone would otherwise let
    // a compromised frontend target internal state files (api_keys.json,
    // state.db, glossaries, chapter files). canonicalize-failure is fail-open:
    // if the dir doesn't exist on disk yet there's nothing to attack inside it,
    // and the parent-canonicalize check above would already have rejected any
    // target whose parent dir doesn't exist.
    if let Ok(canonical_app_data) = std::fs::canonicalize(base_dirs.data_local_dir()) {
        if canonical_parent.starts_with(&canonical_app_data) {
            return Err(format!(
                "output_path must not be inside the app data directory \
                 (that's internal state, not user output): {}",
                path_str
            ));
        }
    }

    let allowed_roots: Vec<PathBuf> = [
        user_dirs.download_dir(),
        user_dirs.document_dir(),
        user_dirs.desktop_dir(),
        Some(user_dirs.home_dir()),
    ]
    .into_iter()
    .flatten()
    .filter_map(|p| std::fs::canonicalize(p).ok())
    .collect();

    let permitted = allowed_roots
        .iter()
        .any(|root| canonical_parent.starts_with(root));
    if !permitted {
        return Err(format!(
            "output_path must live under Downloads, Documents, Desktop, or \
             the home directory: {}",
            path_str
        ));
    }

    Ok(canonical_parent.join(filename))
}

/// Wrapper for the `Option<String>` callsites — passes None through unchanged.
fn validate_optional_output_path(path: Option<String>) -> Result<Option<String>, String> {
    match path {
        None => Ok(None),
        Some(p) => validate_output_path(&p).map(|pb| Some(pb.to_string_lossy().into_owned())),
    }
}

// ── Tauri commands ─────────────────────────────────────────────────────────────

/// Spawn the sidecar (once per app session) and kick off a translation job.
///
/// Returns the `job_id` that the caller uses to poll `get_job_status` or
/// subscribe via `subscribe_progress`.
/// The sidecar is reused on subsequent calls — spawning happens only when
/// `state.child` is `None`.
#[tauri::command]
async fn start_translation(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    epub_path: Option<String>,
    epub_id: Option<String>,
    target: String,
    model: String,
    glossary_mode: String,
    polish_mode: String,
    polish_intensity: String,
    polish_custom_instructions: String,
    translate_custom_instructions: String,
    output_path: Option<String>,
    polish_model: Option<String>,
    glossary_fast_model: Option<String>,
    glossary_style_model: Option<String>,
    name_policy: Option<String>,
    deep_analysis: Option<bool>,
    deep_terms: Option<bool>,
    series_seed_epub_id: Option<String>,
    bilingual_mode: Option<bool>,
    bilingual_order: Option<String>,
    translate_temperature: Option<f64>,
    polish_temperature: Option<f64>,
    deepseek_thinking: Option<String>,
    openai_reasoning: Option<String>,
    anthropic_thinking: Option<String>,
    gemini_thinking: Option<String>,
    chapter_concurrency: Option<u32>,
    skip_boilerplate: Option<bool>,
    include_colophon: Option<bool>,
    review_translation: Option<bool>,
    review_model: Option<String>,
    chapter_overrides: Option<HashMap<String, bool>>,
    retranslate_chapter_ids: Option<Vec<String>>,
    glossary_scope: Option<bool>,
    resplit_boundaries: Option<Vec<serde_json::Value>>,
    collect_fields: Option<Vec<String>>,
    cost_estimate_usd: Option<f64>,
) -> Result<String, String> {
    let job_id = Uuid::new_v4().to_string();
    let output_path = validate_optional_output_path(output_path)?;

    // Scope the lock so it's not held across any potential await.
    {
        let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
        if guard.respawning {
            return Err(sidecar::RESPAWN_IN_PROGRESS_ERR.to_string());
        }
        if guard.child.is_none() {
            guard.child = Some(spawn_sidecar(&app, state.inner.clone(), guard.terminated.clone())?);
        }
        let child = guard.child.as_mut().unwrap();
        write_stdin_command(
            child,
            &SidecarCommand::Start {
                job_id: job_id.clone(),
                epub_path,
                epub_id,
                target,
                model,
                glossary_mode,
                polish_mode,
                polish_intensity,
                polish_custom_instructions,
                translate_custom_instructions,
                output_path,
                polish_model,
                glossary_fast_model,
                glossary_style_model,
                name_policy,
                deep_analysis,
                deep_terms,
                series_seed_epub_id,
                bilingual_mode,
                bilingual_order,
                translate_temperature,
                polish_temperature,
                deepseek_thinking,
                openai_reasoning,
                anthropic_thinking,
                gemini_thinking,
                chapter_concurrency,
                skip_boilerplate,
                include_colophon,
                review_translation,
                review_model,
                chapter_overrides,
                retranslate_chapter_ids,
                glossary_scope,
                resplit_boundaries,
                collect_fields,
                cost_estimate_usd,
            },
        )?;
    }

    Ok(job_id)
}

/// Spawn the sidecar (once per app session) and submit a batch translation job.
///
/// Identical lazy-spawn logic to `start_translation`.  Returns the `job_id` UUID.
/// The sidecar submits the batch to the provider and returns immediately; progress
/// is tracked via `subscribe_progress` / `get_job_status` as the poll loop fires.
/// `output_path` is required — the save dialog must be shown before the submit
/// since the user may not be present when finalization completes.
#[tauri::command]
async fn start_batch_translation(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    epub_path: Option<String>,
    epub_id: Option<String>,
    target: String,
    model: String,
    glossary_mode: String,
    output_path: String,
    deep_analysis: Option<bool>,
    series_seed_epub_id: Option<String>,
    glossary_fast_model: Option<String>,
    glossary_style_model: Option<String>,
    name_policy: Option<String>,
    deep_terms: Option<bool>,
    bilingual_mode: Option<bool>,
    bilingual_order: Option<String>,
    translate_temperature: Option<f64>,
    deepseek_thinking: Option<String>,
    openai_reasoning: Option<String>,
    anthropic_thinking: Option<String>,
    gemini_thinking: Option<String>,
    skip_boilerplate: Option<bool>,
    include_colophon: Option<bool>,
    translate_custom_instructions: Option<String>,
    review_translation: Option<bool>,
    review_model: Option<String>,
    chapter_overrides: Option<HashMap<String, bool>>,
    retranslate_chapter_ids: Option<Vec<String>>,
    glossary_scope: Option<bool>,
    resplit_boundaries: Option<Vec<serde_json::Value>>,
    collect_fields: Option<Vec<String>>,
    cost_estimate_usd: Option<f64>,
) -> Result<String, String> {
    let job_id = Uuid::new_v4().to_string();
    let output_path = validate_output_path(&output_path)?
        .to_string_lossy()
        .into_owned();

    {
        let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
        if guard.respawning {
            return Err(sidecar::RESPAWN_IN_PROGRESS_ERR.to_string());
        }
        if guard.child.is_none() {
            guard.child = Some(spawn_sidecar(&app, state.inner.clone(), guard.terminated.clone())?);
        }
        let child = guard.child.as_mut().unwrap();
        write_stdin_command(
            child,
            &SidecarCommand::StartBatch {
                job_id: job_id.clone(),
                epub_path,
                epub_id,
                target,
                model,
                glossary_mode,
                output_path,
                deep_analysis,
                series_seed_epub_id,
                glossary_fast_model,
                glossary_style_model,
                name_policy,
                deep_terms,
                bilingual_mode,
                bilingual_order,
                translate_temperature,
                deepseek_thinking,
                openai_reasoning,
                anthropic_thinking,
                gemini_thinking,
                skip_boilerplate,
                include_colophon,
                translate_custom_instructions,
                review_translation,
                review_model,
                chapter_overrides,
                retranslate_chapter_ids,
                glossary_scope,
                resplit_boundaries,
                collect_fields,
                cost_estimate_usd,
            },
        )?;
    }

    Ok(job_id)
}

/// Write a `cancel` command to the sidecar stdin for the given job.
///
/// The Python chapter loop checks `is_cancelled()` between chapters and drains
/// gracefully — the job reaches `status="cancelled"` within one chapter.
#[tauri::command]
async fn cancel_job(
    state: State<'_, SidecarState>,
    job_id: String,
) -> Result<(), String> {
    let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
    let child = guard
        .child
        .as_mut()
        .ok_or_else(|| "sidecar is not running".to_string())?;
    write_stdin_command(child, &SidecarCommand::Cancel { job_id })
}

/// Read the current job status from the SQLite state DB (one-shot read).
///
/// Returns `None` if the job_id is not in the DB yet.  The DB is written by
/// the Python sidecar via `app/job_runner.py`; Rust opens it read-only.
#[tauri::command]
async fn get_job_status(job_id: String) -> Result<Option<db::JobStatus>, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || {
        db::get_job_status(&db_path, &job_id).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Read per-request progress for a running batch, keyed by `job_id`.
///
/// Powers the auto-updating progress box on the batch screen. Returns `None`
/// if no batch row matches the job. `counts` inside is `None` for Gemini
/// (no per-request counts) — the frontend falls back to the coarse state.
#[tauri::command]
async fn get_batch_progress(job_id: String) -> Result<Option<db::BatchProgress>, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || {
        db::read_batch_progress(&db_path, &job_id).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Read glossary-chain progress for a running job, keyed by `job_id`.
///
/// The glossary analogue of `get_batch_progress`, and a separate command for the
/// same reason it is a separate table: a chain is a SEQUENCE of batches, so the
/// answer carries a stage and a plan that a single batch has no room for.
///
/// `None` means this job has no chain row — which the frontend reads as "this
/// run is not in the provider's queue", the one honest way to tell a queued run
/// from one that fell back to realtime.
#[tauri::command]
async fn get_glossary_chain_progress(
    job_id: String,
) -> Result<Option<db::GlossaryChainProgress>, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || {
        db::read_glossary_chain_progress(&db_path, &job_id).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Subscribe to progress events for a running job via a Tauri Channel.
///
/// Spawns a background task that polls the SQLite state DB every 500 ms and
/// sends a `ProgressEvent` only when a frontend-visible field changes.
/// The task exits automatically when the job reaches a terminal status
/// (`complete`, `failed`, `cancelled`, `interrupted`) or when the channel
/// is closed by the frontend.  Callers need not unsubscribe explicitly.
///
/// If the DB is temporarily unavailable (e.g. sidecar still starting),
/// the task retries silently — it never breaks on a transient open error.
/// What to do when no `job_state` row has appeared yet.
#[derive(Debug, PartialEq)]
enum NoRowVerdict {
    /// The engine is running; it simply has not written its first row.
    KeepWaiting,
    /// Nothing is running. Whatever was queued cannot start.
    EngineNotRunning,
    /// A live sidecar that has been silent far past any plausible boot.
    EngineAliveButSilent,
}

/// Ticks of silence tolerated from a sidecar we can see is alive.
///
/// A backstop, not the decision — see `no_row_verdict`. Deliberately far longer
/// than any measured boot so it can only fire on a genuine hang.
const SILENT_SIDECAR_BACKSTOP_TICKS: u32 = 1200; // 1200 × 500 ms = 10 min

/// Whether to keep waiting for a first `job_state` row, and why not.
///
/// **The signal is liveness, not elapsed time (D-591).** This clock used to run
/// from the `subscribe_progress` invoke and give up after 30 s, which measures
/// the wrong thing: `start_translation` spawns the sidecar and writes the start
/// command into its stdin pipe before Python can read it, so the 30 s covered
/// the whole cold boot — PyInstaller start-up, imports, and the litellm provider
/// warm-up that runs before the stdin loop. When it fired it fabricated "the
/// translation engine did not start" for an engine that was starting perfectly
/// well, and the queued command then began a full paid translation behind that
/// screen with both reconciliation paths already torn down.
///
/// Measured on an M4 (session 351): spawn to first row is 0.99 s warm, 5.15 s
/// pinned to efficiency cores. The race is not reachable on this machine and
/// probably not on the oldest supported one, and the rule is still wrong: the
/// one amplifier nobody could time is Gatekeeper's assessment of a freshly
/// installed 125 MB bundle on the first launch after an update. A threshold
/// chosen against unmeasurable latency is a guess; liveness is a fact.
///
/// `sidecar_alive` is `child.is_some()`, which the drain task nulls on
/// `CommandEvent::Terminated`. If that link ever breaks — a terminated child
/// left in place — this returns `KeepWaiting` forever, which is why the
/// backstop exists and reports a *different* cause rather than the same
/// "did not start" message.
fn no_row_verdict(sidecar_alive: bool, ticks: u32) -> NoRowVerdict {
    if !sidecar_alive {
        // Immediately, and more accurately than any timeout: there is no
        // process to write the row and none to read the queued command.
        return NoRowVerdict::EngineNotRunning;
    }
    if ticks >= SILENT_SIDECAR_BACKSTOP_TICKS {
        return NoRowVerdict::EngineAliveButSilent;
    }
    NoRowVerdict::KeepWaiting
}

#[tauri::command]
async fn subscribe_progress(
    job_id: String,
    channel: tauri::ipc::Channel<ProgressEvent>,
    state: tauri::State<'_, SidecarState>,
) -> Result<(), String> {
    let db_path = db::state_db_path();
    // The sidecar handle, not a clock: see `no_row_verdict`.
    let inner = state.inner.clone();

    tokio::spawn(async move {
        let mut prev: Option<ProgressEvent> = None;
        let mut consecutive_none: u32 = 0;

        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;

            let id = job_id.clone();
            let path = db_path.clone();
            let result = tokio::task::spawn_blocking(move || db::get_job_status(&path, &id))
                .await;

            let job = match result {
                Ok(Ok(Some(s))) => {
                    consecutive_none = 0;
                    s
                }
                // DB not accessible yet or row not written yet — retry next tick,
                // but don't spin forever if the row never shows up.
                Ok(Ok(None)) | Ok(Err(_)) => {
                    consecutive_none += 1;
                    let alive = inner
                        .lock()
                        .map(|g| g.child.is_some())
                        .unwrap_or(false);
                    let verdict = no_row_verdict(alive, consecutive_none);
                    if verdict != NoRowVerdict::KeepWaiting {
                        // Declaring the job dead and leaving its start command
                        // queued is how a failure screen ends up with a paid
                        // translation running behind it. The dispatcher refuses
                        // a cancelled job before any handler can spend.
                        let path = db_path.clone();
                        let id = job_id.clone();
                        let _ = tokio::task::spawn_blocking(move || {
                            db::cancel_job(&path, &id)
                        })
                        .await;
                        let _ = channel.send(ProgressEvent {
                            job_id: job_id.clone(),
                            status: Some("failed".to_string()),
                            phase: Some("failed".to_string()),
                            phase_label: None,
                            phase_label_key: None,
                            phase_label_params: None,
                            current_chapter: None,
                            total_chapters: None,
                            // Same key for both, because the advice is the same
                            // and a string shipped in 56 languages is not worth
                            // spending on a case that should never happen. The
                            // English text differs so a bug report can tell them
                            // apart.
                            error: Some(match verdict {
                                NoRowVerdict::EngineAliveButSilent => {
                                    "The translation engine is running but never \
                                     reported any state. Quit Libyx, open it \
                                     again, then start the run."
                                        .to_string()
                                }
                                _ => "The translation engine did not start (the \
                                      engine process is not running). It may have \
                                      failed to launch — please try again."
                                    .to_string(),
                            }),
                            // D-216: frontend localizes via this key (English above is fallback).
                            error_key: Some("error.engineDidNotStart".to_string()),
                            error_params: None,
                            output_path: None,
                            epub_id: None,
                            cost_usd: None,
                            current_chapter_label: None,
                            chapter_labels: None,
                            chapter_sids: None,
                            current_chapter_sid: None,
                            skipped_indices: None,
                            done_indices: None,
                            omission_indices: None,
                            drift_indices: None,
                            wrong_language_indices: None,
                            wrong_language_detail: None,
                            failed_indices: None,
                            rescue_active: None,
                            rescue_chapters_total: None,
                            rescue_blocks_total: None,
                            rescue_blocks_done: None,
                            rescue_failed: None,
                            chapter_concurrency: None,
                            rate_limit: None,
                            cost_reconciliation: None,
                            critic_done: None,
                            critic_total: None,
                            skipped_chapter_names: None,
                            polish_skipped_by_critic: None,
                            polish_triggered_by_critic: None,
                            voice_degraded: None,
                            // The engine never started — nothing was paid, so
                            // there is nothing to recover.
                            recoverable: None,
                        });
                        break;
                    }
                    continue;
                }
                // spawn_blocking task panicked — stop the poller.
                Err(_) => break,
            };

            // Parse chapter_labels from extra JSON (written once at job start).
            let chapter_labels: Option<Vec<String>> = job.extra.as_deref().and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(raw).ok().and_then(|v| {
                    v.get("chapter_labels").and_then(|arr| {
                        arr.as_array().map(|a| {
                            a.iter()
                                .filter_map(|s| s.as_str().map(|s| s.to_owned()))
                                .collect()
                        })
                    })
                })
            });
            let mut current_chapter_label = job.current_chapter.and_then(|idx| {
                chapter_labels.as_ref().and_then(|v| {
                    v.get((idx - 1).max(0) as usize).cloned()
                })
            });
            // Preview runs have no chapter_labels list — surface the picked
            // chapter's name (+ word count) so the user sees WHAT is being
            // translated during the wait, not only on the result screen (fix 9).
            if current_chapter_label.is_none() {
                if let Some(v) = job
                    .extra
                    .as_deref()
                    .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
                {
                    if let Some(name) = v.get("preview_chapter_name").and_then(|s| s.as_str()) {
                        let words = v.get("preview_word_count").and_then(|n| n.as_i64());
                        current_chapter_label = Some(match words {
                            Some(w) if w > 0 => format!("{name} ({w} words)"),
                            _ => name.to_string(),
                        });
                    }
                }
            }
            let skipped_indices: Option<Vec<i64>> = job.extra.as_deref().and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(raw).ok().and_then(|v| {
                    v.get("skipped_indices").and_then(|arr| {
                        arr.as_array().map(|a| {
                            a.iter().filter_map(|n| n.as_i64()).collect()
                        })
                    })
                })
            });
            // The live view's two addressing fields: the whole spine's stems
            // (written once at job start) and the one being worked on now.
            let chapter_sids: Option<Vec<String>> = job.extra.as_deref().and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(raw).ok().and_then(|v| {
                    v.get("chapter_sids").and_then(|arr| {
                        arr.as_array().map(|a| {
                            a.iter()
                                .filter_map(|s| s.as_str().map(|s| s.to_owned()))
                                .collect()
                        })
                    })
                })
            });
            let current_chapter_sid: Option<String> = job.extra.as_deref().and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(raw).ok().and_then(|v| {
                    v.get("current_chapter_sid")
                        .and_then(|s| s.as_str().map(|s| s.to_owned()))
                })
            });
            // done_indices grows as chapters land on disk. Read here, in the
            // watchdog's own path, for the same reason D-375 had to add the
            // live-view fields here: a poll that leaves a field null is a poll
            // that repaints the grid with less than the channel just gave it.
            let done_indices: Option<Vec<i64>> = job.extra.as_deref().and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(raw).ok().and_then(|v| {
                    v.get("done_indices").and_then(|arr| {
                        arr.as_array().map(|a| {
                            a.iter().filter_map(|n| n.as_i64()).collect()
                        })
                    })
                })
            });
            // omission_indices grows during the run as chapters escalate.
            let omission_indices: Option<Vec<i64>> = job.extra.as_deref().and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(raw).ok().and_then(|v| {
                    v.get("omission_indices").and_then(|arr| {
                        arr.as_array().map(|a| {
                            a.iter().filter_map(|n| n.as_i64()).collect()
                        })
                    })
                })
            });
            // drift_indices grows as chapters trip the renumbered-response check.
            let drift_indices: Option<Vec<i64>> = job.extra.as_deref().and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(raw).ok().and_then(|v| {
                    v.get("drift_indices").and_then(|arr| {
                        arr.as_array().map(|a| {
                            a.iter().filter_map(|n| n.as_i64()).collect()
                        })
                    })
                })
            });
            // failed_indices grows as realtime chapters raise (left in source).
            let failed_indices: Option<Vec<i64>> = job.extra.as_deref().and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(raw).ok().and_then(|v| {
                    v.get("failed_indices").and_then(|arr| {
                        arr.as_array().map(|a| {
                            a.iter().filter_map(|n| n.as_i64()).collect()
                        })
                    })
                })
            });
            // wrong_language_indices + its detail — same blob, parsed together
            // so the tooltip can never render a count without the languages it
            // is supposed to name.
            let (wrong_language_indices, wrong_language_detail) = job
                .extra
                .as_deref()
                .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
                .map(|v| {
                    let idx = v.get("wrong_language_indices").and_then(|arr| {
                        arr.as_array()
                            .map(|a| a.iter().filter_map(|n| n.as_i64()).collect::<Vec<i64>>())
                    });
                    let detail = v.get("wrong_language_detail").cloned();
                    (idx, detail)
                })
                .unwrap_or((None, None));

            // Batch-finalize realtime-rescue progress (see finalize_batch_job /
            // finalize_polish_batch_job). All four live in the extra JSON blob.
            let extra_val: Option<serde_json::Value> = job
                .extra
                .as_deref()
                .and_then(|raw| serde_json::from_str(raw).ok());
            let rescue_active = extra_val
                .as_ref()
                .and_then(|v| v.get("rescue_active"))
                .and_then(|b| b.as_bool());
            let rescue_chapters_total = extra_val
                .as_ref()
                .and_then(|v| v.get("rescue_chapters_total"))
                .and_then(|n| n.as_i64());
            let rescue_blocks_total = extra_val
                .as_ref()
                .and_then(|v| v.get("rescue_blocks_total"))
                .and_then(|n| n.as_i64());
            let rescue_blocks_done = extra_val
                .as_ref()
                .and_then(|v| v.get("rescue_blocks_done"))
                .and_then(|n| n.as_i64());
            let rescue_failed = extra_val
                .as_ref()
                .and_then(|v| v.get("rescue_failed"))
                .and_then(|n| n.as_i64());
            let chapter_concurrency = extra_val
                .as_ref()
                .and_then(|v| v.get("chapter_concurrency"))
                .and_then(|n| n.as_i64());
            // Explicit null (Python's clear) collapses to None, so "the
            // condition ended" and "there was never a readout" arrive at the
            // frontend as the same absence.
            let rate_limit = extra_val
                .as_ref()
                .and_then(|v| v.get("rate_limit"))
                .filter(|v| !v.is_null())
                .cloned();
            let cost_reconciliation = extra_val
                .as_ref()
                .and_then(|v| v.get("cost_reconciliation"))
                .filter(|v| !v.is_null())
                .cloned();
            let polish_skipped_by_critic = extra_val
                .as_ref()
                .and_then(|v| v.get("polish_skipped_by_critic"))
                .and_then(|n| n.as_i64());
            let polish_triggered_by_critic = extra_val
                .as_ref()
                .and_then(|v| v.get("polish_triggered_by_critic"))
                .and_then(|n| n.as_i64());
            let critic_done = extra_val
                .as_ref()
                .and_then(|v| v.get("critic_done"))
                .and_then(|n| n.as_i64());
            let critic_total = extra_val
                .as_ref()
                .and_then(|v| v.get("critic_total"))
                .and_then(|n| n.as_i64());
            let skipped_chapter_names: Option<Vec<String>> = extra_val
                .as_ref()
                .and_then(|v| v.get("skipped_chapter_names"))
                .and_then(|arr| arr.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(|s| s.to_owned()))
                        .collect()
                });
            let voice_degraded = extra_val
                .as_ref()
                .and_then(|v| v.get("voice_degraded"))
                .and_then(|b| b.as_bool());
            let recoverable = extra_val
                .as_ref()
                .and_then(|v| v.get("recoverable"))
                .and_then(|b| b.as_bool());
            // D-216: localization key + params for the live-progress label and
            // failure message (frontend renders them, English fields are fallback).
            let phase_label_key = extra_val
                .as_ref()
                .and_then(|v| v.get("phase_label_key"))
                .and_then(|s| s.as_str())
                .map(|s| s.to_owned());
            let phase_label_params = extra_val
                .as_ref()
                .and_then(|v| v.get("phase_label_params"))
                .filter(|v| v.is_object())
                .cloned();
            let error_key = extra_val
                .as_ref()
                .and_then(|v| v.get("error_key"))
                .and_then(|s| s.as_str())
                .map(|s| s.to_owned());
            let error_params = extra_val
                .as_ref()
                .and_then(|v| v.get("error_params"))
                .filter(|v| v.is_object())
                .cloned();

            let event = ProgressEvent {
                job_id: job_id.clone(),
                status: job.status.clone(),
                phase: job.phase.clone(),
                phase_label: job.phase_label.clone(),
                phase_label_key,
                phase_label_params,
                current_chapter: job.current_chapter,
                total_chapters: job.total_chapters,
                error: job.error.clone(),
                error_key,
                error_params,
                output_path: job.output_path.clone(),
                epub_id: job.epub_id.clone(),
                cost_usd: job.cost_usd,
                current_chapter_label,
                chapter_labels,
                chapter_sids,
                current_chapter_sid,
                skipped_indices,
                done_indices,
                omission_indices,
                drift_indices,
                failed_indices,
                wrong_language_indices,
                wrong_language_detail,
                rescue_active,
                rescue_chapters_total,
                rescue_blocks_total,
                rescue_blocks_done,
                rescue_failed,
                chapter_concurrency,
                rate_limit,
                cost_reconciliation,
                polish_skipped_by_critic,
                polish_triggered_by_critic,
                critic_done,
                critic_total,
                skipped_chapter_names,
                voice_degraded,
                recoverable,
            };

            if progress_changed(prev.as_ref(), &event) {
                let terminal = is_terminal(event.status.as_deref());
                if channel.send(event.clone()).is_err() {
                    break;
                }
                prev = Some(event);
                if terminal {
                    break;
                }
            }
        }
    });

    Ok(())
}

// ── Glossary commands ──────────────────────────────────────────────────────────

/// Spawn the sidecar (once per session) and generate a glossary ONLY — step 1
/// of the glossary-editor flow.
///
/// Returns the `job_id`. Poll `subscribe_progress`: on completion the job state
/// carries `epub_id` (and `glossary_generated`), which the frontend uses to
/// `get_glossary` → edit → `save_glossary` → `start_translation { epub_id }`.
///
/// This command REGISTERS the book, so it must carry `resplit_boundaries` for
/// the same reason `start_translation` does — the chain it starts never
/// registers again (the editor resumes by `epub_id`), so a split dropped here
/// cannot be re-applied later.
#[tauri::command]
async fn start_glossary(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    epub_path: String,
    target: String,
    glossary_fast_model: Option<String>,
    glossary_style_model: Option<String>,
    name_policy: Option<String>,
    deep_analysis: Option<bool>,
    deep_terms: Option<bool>,
    deepseek_thinking: Option<String>,
    openai_reasoning: Option<String>,
    anthropic_thinking: Option<String>,
    gemini_thinking: Option<String>,
    series_seed_epub_id: Option<String>,
    auto_glossary: Option<bool>,
    resplit_boundaries: Option<Vec<serde_json::Value>>,
    collect_fields: Option<Vec<String>>,
    batch: Option<bool>,
    chapter_overrides: Option<HashMap<String, bool>>,
    glossary_scope: Option<bool>,
) -> Result<String, String> {
    let job_id = Uuid::new_v4().to_string();

    {
        let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
        if guard.respawning {
            return Err(sidecar::RESPAWN_IN_PROGRESS_ERR.to_string());
        }
        if guard.child.is_none() {
            guard.child = Some(spawn_sidecar(&app, state.inner.clone(), guard.terminated.clone())?);
        }
        let child = guard.child.as_mut().unwrap();
        write_stdin_command(
            child,
            &SidecarCommand::StartGlossary {
                job_id: job_id.clone(),
                epub_path,
                target,
                glossary_fast_model,
                glossary_style_model,
                name_policy,
                deep_analysis,
                deep_terms,
                series_seed_epub_id,
                auto_glossary,
                resplit_boundaries,
                collect_fields,
                batch,
                chapter_overrides,
                glossary_scope,
                deepseek_thinking,
                openai_reasoning,
                anthropic_thinking,
                gemini_thinking,
            },
        )?;
    }

    Ok(job_id)
}

/// Read the glossary JSON for the given `epub_id` and return it as a UTF-8 string.
///
/// The glossary lives at `<work_dir>/<epub_id>/glossary.json`, where `work_dir`
/// is the parent of `state_db_path()` — matching Python's `platformdirs` resolution.
/// The TS layer can `JSON.parse` the returned string to access `voice_profile` and
/// the terminology freeze list.  Returns `Err` if the file is missing or unreadable.
#[tauri::command]
async fn get_glossary(epub_id: String) -> Result<String, String> {
    let path = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .join(&epub_id)
        .join("glossary.json");
    tokio::task::spawn_blocking(move || {
        std::fs::read_to_string(&path)
            .map_err(|e| format!("glossary not found for {epub_id}: {e}"))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Per-entry occurrence counts for `epub_id`'s glossary
/// (`work/{epub_id}/glossary_occurrences.json`), written by the glossary phase.
///
/// Feeds the review editor, which without it shows every entry unsorted — a
/// median 64 names and 18 terms per book, and up to 405 terms. `None` when the
/// file is absent, which is the normal state for any glossary built before this
/// shipped; the editor then falls back to the flat list it always showed.
#[tauri::command]
async fn get_glossary_occurrences(epub_id: String) -> Result<Option<String>, String> {
    let path = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .join(&epub_id)
        .join("glossary_occurrences.json");
    tokio::task::spawn_blocking(move || match std::fs::read_to_string(&path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("glossary occurrences unreadable: {e}")),
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Read the recorded translate system prompt for `epub_id`
/// (`work/{epub_id}/translate_prompt.json`), written best-effort at batch
/// submit by `app/prompt_record.py`.
///
/// Returns the raw JSON string for the frontend to parse, or `None` when no
/// batch has been submitted for this book yet (file absent) — that's a normal
/// state, not an error, so the "Show the prompt" button can show a friendly
/// "preparing…" message instead of failing.
#[tauri::command]
async fn get_translate_prompt(epub_id: String) -> Result<Option<String>, String> {
    let path = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .join(&epub_id)
        .join("translate_prompt.json");
    tokio::task::spawn_blocking(move || match std::fs::read_to_string(&path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("could not read translate prompt for {epub_id}: {e}")),
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Read the recorded polish system prompt for the in-app "Show the prompt"
/// panel. Companion to `get_translate_prompt`; `None` (file absent) is the
/// normal "no record yet" state, not an error.
#[tauri::command]
async fn get_polish_prompt(epub_id: String) -> Result<Option<String>, String> {
    let path = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .join(&epub_id)
        .join("polish_prompt.json");
    tokio::task::spawn_blocking(move || match std::fs::read_to_string(&path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("could not read polish prompt for {epub_id}: {e}")),
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The book's model log (D-698): `work/{epub_id}/exchange_log.jsonl`, one JSON
/// object per request, oldest first; the newest `EXCHANGE_LOG_ROWS` are returned.
///
/// Written by `app/exchange_log.py` with numbers and outcomes only — no key, no
/// prompt, no reply text. The provider's error message still goes through
/// `redact_report`: a provider can echo anything, and this lands on screen. An
/// absent file is an empty log, not an error.
#[tauri::command]
async fn get_exchange_log(epub_id: String) -> Result<Vec<serde_json::Value>, String> {
    // An id is a folder name under the work dir; nothing else may name a path.
    if epub_id.is_empty()
        || !epub_id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("invalid book id".to_string());
    }
    let path = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .join(&epub_id)
        .join("exchange_log.jsonl");
    tokio::task::spawn_blocking(move || read_exchange_log(&path))
        .await
        .map_err(|e| e.to_string())?
}

/// Rows the model log returns — `CAP` in app/exchange_log.py.
const EXCHANGE_LOG_ROWS: usize = 200;

fn read_exchange_log(path: &Path) -> Result<Vec<serde_json::Value>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("could not read the model log: {e}")),
    };
    // A line cut short by a crash mid-append is skipped, not fatal.
    let mut rows: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|row| row.is_object())
        .collect();
    let skip = rows.len().saturating_sub(EXCHANGE_LOG_ROWS);
    rows.drain(..skip);
    for row in rows.iter_mut() {
        if let Some(serde_json::Value::String(message)) = row.get_mut("message") {
            *message = redact_report(message);
        }
    }
    Ok(rows)
}

#[tauri::command]
async fn get_preview_glossary(epub_id: String) -> Result<String, String> {
    let path = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .join(&epub_id)
        .join("preview")
        .join("glossary.json");
    tokio::task::spawn_blocking(move || {
        std::fs::read_to_string(&path)
            .map_err(|e| format!("preview glossary not found for {epub_id}: {e}"))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Persist a user-edited glossary for `epub_id` (step 3 of the glossary-editor
/// flow). Validates through the Python `Glossary` schema before writing, so a
/// malformed edit is rejected with a clear error instead of being silently
/// dropped at translate-time.
///
/// Spawns the sidecar one-shot `save-glossary <epub_id> <tmp_path>` (same
/// contract as `assess_epub`). The edited JSON is staged to a temp file rather
/// than passed via argv so large glossaries can't hit argv length limits.
/// Returns the `{"ok": bool, ...}` payload verbatim for the frontend.
#[tauri::command]
async fn save_glossary(
    app: tauri::AppHandle,
    epub_id: String,
    glossary_json: String,
) -> Result<serde_json::Value, String> {

    let tmp_path = std::env::temp_dir().join(format!("libyx-glossary-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, glossary_json.as_bytes())
        .map_err(|e| format!("could not stage edited glossary: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let result = sidecar::sidecar_command(&app)?
        .args(vec!["save-glossary".to_string(), epub_id, tmp_str])
        .output()
        .await
        .map_err(|e| format!("save-glossary spawn failed: {e}"));

    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    let output = result?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("save-glossary returned invalid JSON: {e}"))
}

// ── Bug report command ────────────────────────────────────────────────────────

const LOG_TAIL_MAX_LINES: usize = 2000;
const LOG_TAIL_MAX_BYTES: usize = 500 * 1024;
const REDACTED: &str = "<REDACTED>";

/// Job-specific block of the bug report — present only when job_id is supplied.
#[derive(Debug, Serialize)]
struct JobBlock {
    job_id:            String,
    epub_title:        Option<String>,
    epub_author:       Option<String>,
    epub_filename:     Option<String>,
    target_language:   Option<String>,
    model:             Option<String>,
    mode:              Option<String>,
    glossary_mode:     Option<String>,
    provider:          Option<String>,
    // Lifecycle/progress — the core signal for a stuck job.
    status:            Option<String>,
    phase:             Option<String>,
    phase_label:       Option<String>,
    provider_batch_id: Option<String>,
    submitted_at:      Option<f64>,
    finished_at:       Option<f64>,
    total_chapters:    Option<i64>,
    current_chapter:   Option<i64>,
    cost_usd:          Option<f64>,
    error:             Option<String>,
    error_traceback:   Option<String>,
}

/// Full bug-report payload — assembled once, rendered to either markdown
/// or plaintext for the user to paste into an issue tracker / email.
#[derive(Debug, Serialize)]
struct BugReport {
    libyx_version:  &'static str,
    os:             String,
    timestamp_unix: u64,
    app_state:      serde_json::Value,
    job:            Option<JobBlock>,
    /// Sanitized `batch_metadata.json` for the job's book — the polling
    /// diagnostics for a stuck batch (provider status, last check error, next
    /// check time). None for realtime jobs or when the file is absent.
    batch:          Option<serde_json::Value>,
    log_tail:       String,
}

/// Per-OS string for the bug-report `os` field.
fn os_string() -> String {
    #[cfg(target_os = "macos")]
    {
        let v = std::process::Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if v.is_empty() {
            format!("{} {}", std::env::consts::OS, std::env::consts::ARCH)
        } else {
            format!("macOS {} ({})", v, std::env::consts::ARCH)
        }
    }
    #[cfg(target_os = "windows")]
    {
        let info = os_info::get();
        format!(
            "Windows {} {} ({})",
            info.version(),
            info.edition().unwrap_or(""),
            std::env::consts::ARCH,
        )
        .replace("  ", " ")
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        format!("{} {}", std::env::consts::OS, std::env::consts::ARCH)
    }
}

/// Everything the bug report must not carry: paths, then keys.
///
/// The Settings copy has promised since it was written that "API keys, book
/// titles, and personal paths are automatically removed", and the onboarding
/// copy that "logs do not contain API keys". Until session 359 only the paths
/// half was implemented (F6). No route by which a key reaches the log was
/// found — the one line that prints litellm's `_hidden_params`
/// (`app/translator.py`) carries RESPONSE headers, which never hold the
/// request's Authorization — so this is the promise being made true rather
/// than a leak being closed. That is the right order: a redactor written after
/// the leak arrives is a redactor written in a hurry.
fn redact_report(text: &str) -> String {
    redact_secrets(&redact_paths(text))
}

/// Mask anything that looks like, or IS, one of the user's API keys.
///
/// Two passes, because they fail in different directions.
///
/// The first is exact: the keys actually in `api_keys.json` are read and any
/// literal occurrence is replaced. That cannot miss a shape — a custom
/// endpoint's key can be any string its server likes — and it cannot produce a
/// false positive either, because the needle is the secret itself.
///
/// The second is by shape, for a key that was never saved: one just typed into
/// the field and rejected still reaches an error message. Prefix-anchored, and
/// deliberately not "any long base64-ish run", which would eat job ids, model
/// ids and hashes and would train the reader to ignore the mask.
fn redact_secrets(text: &str) -> String {
    use std::sync::OnceLock;
    let mut out = text.to_string();

    for key in keychain::stored_secret_values() {
        // Guard against a key that is somehow empty or trivially short: a
        // one-character needle would blank the whole report.
        if key.len() >= 8 {
            out = out.replace(&key, "<API-KEY>");
        }
    }

    static SHAPES: OnceLock<Vec<Regex>> = OnceLock::new();
    let shapes = SHAPES.get_or_init(|| {
        [
            // OpenAI, Anthropic, DeepSeek, OpenRouter — all `sk-`-prefixed.
            r"\bsk-[A-Za-z0-9_\-]{16,}",
            // Google AI Studio.
            r"\bAIza[A-Za-z0-9_\-]{30,}",
            // GitHub, in case a token is pasted into a report by hand.
            r"\bgh[pousr]_[A-Za-z0-9]{20,}",
            // Whatever a bearer header carries, whoever issued it.
            r"(?i)\b(authorization\s*[:=]\s*)(bearer\s+)?\S{12,}",
            // `api_key=…` / `"api_key": "…"` in a kwarg dump or a JSON blob.
            r#"(?i)("?api[_-]?key"?\s*[:=]\s*"?)[A-Za-z0-9_\-\.]{12,}"#,
        ]
        .iter()
        .map(|p| Regex::new(p).unwrap())
        .collect()
    });
    for (i, re) in shapes.iter().enumerate() {
        out = if i >= 3 {
            // These two keep their label so the line still reads as a header
            // or a field; only the value goes.
            re.replace_all(&out, "${1}<API-KEY>").into_owned()
        } else {
            re.replace_all(&out, "<API-KEY>").into_owned()
        };
    }
    out
}

/// Mirror of `app.path_redact.redact_paths` — same four regex patterns
/// (modulo the `(?i)` / `re.IGNORECASE` spelling), applied in Rust so we don't
/// shell out to Python. Strips user-home prefixes from any text before it
/// leaves the bug-report command.
///
/// This is the copy that actually runs; the Python one is the canonical
/// spelling and has no production caller. The two drifted once — the Windows
/// patterns here were widened to any drive letter while Python stayed pinned to
/// `C:`, and both suites stayed green — so
/// `tests/test_path_redact.py::test_the_rust_mirror_uses_the_same_patterns`
/// parses the four literals below and compares them. Edit both or neither.
///
/// `[^/\s]+(?: [^/\s]+)*` is one path segment allowing **single internal
/// spaces**, so `C:\Users\John Smith\` is masked — the default profile-folder
/// shape for an account named "First Last". A segment cannot start with a
/// space, which is what keeps prose like `see /Users/ and other dirs/foo`
/// intact; a doubled space is deliberately not matched.
fn redact_paths(text: &str) -> String {
    use std::sync::OnceLock;
    static MACOS:  OnceLock<Regex> = OnceLock::new();
    static LINUX:  OnceLock<Regex> = OnceLock::new();
    static WIN_BS: OnceLock<Regex> = OnceLock::new();
    static WIN_FS: OnceLock<Regex> = OnceLock::new();
    let macos  = MACOS.get_or_init(|| Regex::new(r"(/Users/)[^/\s]+(?: [^/\s]+)*(/)").unwrap());
    let linux  = LINUX.get_or_init(|| Regex::new(r"(/home/)[^/\s]+(?: [^/\s]+)*(/)").unwrap());
    let win_bs = WIN_BS.get_or_init(|| Regex::new(r"(?i)([A-Za-z]:\\Users\\)[^\\\s]+(?: [^\\\s]+)*(\\)").unwrap());
    let win_fs = WIN_FS.get_or_init(|| Regex::new(r"(?i)([A-Za-z]:/Users/)[^/\s]+(?: [^/\s]+)*(/)").unwrap());
    let s = macos.replace_all(text, "$1<USER>$2");
    let s = linux.replace_all(&s, "$1<USER>$2");
    let s = win_bs.replace_all(&s, "$1<USER>$2");
    let s = win_fs.replace_all(&s, "$1<USER>$2");
    s.into_owned()
}

/// Read the tail of a log file. Returns at most `max_lines` lines AND at
/// most `max_bytes` bytes — whichever ends up the smaller cap in practice.
///
/// Implementation: seek to `len - max_bytes`, read forward, drop a leading
/// partial line when seek_from > 0, then cap at `max_lines`. Avoids loading
/// the whole file when sidecar.log has rotated near its 2 MB cap.
///
/// Missing / unreadable files return an empty string — never errors out,
/// because the bug-report command itself must always succeed.
fn read_log_tail(path: &Path, max_lines: usize, max_bytes: usize) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let file_size = match std::fs::metadata(path) {
        Ok(m) => m.len() as usize,
        Err(_) => return String::new(),
    };
    if file_size == 0 {
        return String::new();
    }
    let read_size = std::cmp::min(file_size, max_bytes);
    let seek_from = (file_size - read_size) as u64;

    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return String::new(),
    };
    if file.seek(SeekFrom::Start(seek_from)).is_err() {
        return String::new();
    }
    let mut buf = vec![0u8; read_size];
    if file.read_exact(&mut buf).is_err() {
        return String::new();
    }

    let text = String::from_utf8_lossy(&buf).into_owned();
    let trimmed: &str = if seek_from > 0 {
        match text.find('\n') {
            Some(i) => &text[i + 1 ..],
            None    => "",
        }
    } else {
        text.as_str()
    };
    let lines: Vec<&str> = trimmed.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

/// Read the most-recent `max_lines`/`max_bytes` of log across the rotated set.
///
/// `RotatingFileHandler(backupCount=3)` writes `sidecar.log` (newest) plus
/// `sidecar.log.1` .. `.3` (older backups). A multi-hour stuck batch's poll
/// lines may have rotated out of the current file, so we walk newest→oldest,
/// taking each file's tail until the budget is spent, then join oldest→newest.
fn read_rotated_log_tail(base: &Path, max_lines: usize, max_bytes: usize) -> String {
    let base_name = base.file_name().map(|n| n.to_string_lossy().into_owned());
    // Newest first: base, base.1, base.2, base.3.
    let mut paths = vec![base.to_path_buf()];
    if let Some(name) = base_name {
        for i in 1..=3 {
            paths.push(base.with_file_name(format!("{name}.{i}")));
        }
    }

    let mut chunks: Vec<String> = Vec::new(); // newest first; reversed below
    let mut bytes_left = max_bytes;
    let mut lines_left = max_lines;
    for p in &paths {
        if bytes_left == 0 || lines_left == 0 {
            break;
        }
        let t = read_log_tail(p, lines_left, bytes_left);
        if t.is_empty() {
            continue;
        }
        bytes_left = bytes_left.saturating_sub(t.len());
        lines_left = lines_left.saturating_sub(t.lines().count());
        chunks.push(t);
    }
    chunks.reverse();
    chunks.join("\n")
}

/// Sanitize a `batch_metadata.json` value for inclusion in a bug report.
///
/// Drops the bulky, non-diagnostic maps (`custom_id_map`, `chapter_targets`)
/// and path-redacts the string fields that can carry a user's home directory
/// (`output_path`, `last_check_error`, `error`). Everything else — provider,
/// `provider_batch_id`, `status`, `submitted_at`, `next_check_at`, `poll_step`,
/// `last_provider_status` — is the polling diagnostic we want to see.
fn sanitize_batch_meta(mut v: serde_json::Value) -> serde_json::Value {
    if let Some(obj) = v.as_object_mut() {
        obj.remove("custom_id_map");
        obj.remove("chapter_targets");
        for key in ["output_path", "last_check_error", "error"] {
            if let Some(s) = obj.get(key).and_then(|x| x.as_str()) {
                let red = redact_report(s);
                obj.insert(key.to_string(), serde_json::Value::String(red));
            }
        }
    }
    v
}

/// Build the bug-report payload. Sync — does file I/O + DB read. Must be
/// wrapped in `spawn_blocking` from the async command.
fn build_base_report(
    job_id: Option<&str>,
    app_state: serde_json::Value,
) -> Result<BugReport, String> {
    let db_path = db::state_db_path();
    let work_dir = db_path.parent().map(|p| p.to_path_buf()).unwrap_or_default();

    let mut batch: Option<serde_json::Value> = None;
    let job = match job_id {
        None => None,
        Some(jid) => {
            let data = db::get_job_report_data(&db_path, jid)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| format!("job not found: {jid}"))?;

            // meta.json fields — read, then immediately redact. We keep
            // the Option semantics so receivers can distinguish "field
            // existed but was redacted" from "field was never present".
            let meta: Option<serde_json::Value> = data.epub_id.as_deref()
                .and_then(|id| std::fs::read_to_string(work_dir.join(id).join("meta.json")).ok())
                .and_then(|t| serde_json::from_str(&t).ok());

            let redact_if_present = |key: &str| -> Option<String> {
                meta.as_ref()
                    .and_then(|m| m[key].as_str())
                    .map(|_| REDACTED.to_string())
            };

            // Batch polling state — the smoking gun for a stuck "Processing"
            // job. Read from the same book dir, sanitized.
            batch = data.epub_id.as_deref()
                .and_then(|id| std::fs::read_to_string(
                    work_dir.join(id).join("batch_metadata.json")).ok())
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .map(sanitize_batch_meta);

            let error_traceback = data.extra.as_deref()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                .and_then(|v| v["error_traceback"].as_str().map(str::to_string))
                .map(|s| redact_report(&s));

            Some(JobBlock {
                job_id:            jid.to_string(),
                epub_title:        redact_if_present("title"),
                epub_author:       redact_if_present("author"),
                epub_filename:     redact_if_present("filename"),
                target_language:   data.target_language,
                model:             data.model,
                mode:              data.mode,
                glossary_mode:     data.glossary_mode,
                provider:          data.provider,
                status:            data.status,
                phase:             data.phase,
                phase_label:       data.phase_label,
                provider_batch_id: data.provider_batch_id,
                submitted_at:      data.submitted_at,
                finished_at:       data.finished_at,
                total_chapters:    data.total_chapters,
                current_chapter:   data.current_chapter,
                cost_usd:          data.cost_usd,
                error:             data.error.map(|s| redact_report(&s)),
                error_traceback,
            })
        }
    };

    let log_path = work_dir.join("sidecar.log");
    let log_tail = redact_report(&read_rotated_log_tail(&log_path, LOG_TAIL_MAX_LINES, LOG_TAIL_MAX_BYTES));

    let timestamp_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    Ok(BugReport {
        libyx_version: env!("CARGO_PKG_VERSION"),
        os:            os_string(),
        timestamp_unix,
        app_state,
        job,
        batch,
        log_tail,
    })
}

/// Unix-seconds float → integer string (drops the noisy `.0`), or None.
fn fmt_unix(v: Option<f64>) -> Option<String> {
    v.map(|n| (n as i64).to_string())
}

/// "cur / tot" progress, or None when neither is known.
fn fmt_progress(cur: Option<i64>, tot: Option<i64>) -> Option<String> {
    match (cur, tot) {
        (None, None) => None,
        _ => Some(format!(
            "{} / {}",
            cur.map(|x| x.to_string()).unwrap_or_else(|| "?".into()),
            tot.map(|x| x.to_string()).unwrap_or_else(|| "?".into()),
        )),
    }
}

/// Render the bug report as GitHub-flavoured markdown (default).
fn format_markdown(r: &BugReport) -> String {
    let mut out = String::new();
    out.push_str("# Libyx bug report\n\n");
    out.push_str(&format!("- **Libyx version:** `{}`\n", r.libyx_version));
    out.push_str(&format!("- **OS:** `{}`\n", r.os));
    out.push_str(&format!("- **Timestamp (unix):** {}\n\n", r.timestamp_unix));

    out.push_str("## App state\n\n```json\n");
    out.push_str(&serde_json::to_string_pretty(&r.app_state).unwrap_or_default());
    out.push_str("\n```\n\n");

    if let Some(j) = &r.job {
        out.push_str("## Job\n\n");
        out.push_str(&format!("- **Job ID:** `{}`\n", j.job_id));
        let kv = |k: &str, v: &Option<String>| -> String {
            match v {
                Some(s) => format!("- **{}:** `{}`\n", k, s),
                None    => format!("- **{}:** _(none)_\n", k),
            }
        };
        out.push_str(&kv("Title",           &j.epub_title));
        out.push_str(&kv("Author",          &j.epub_author));
        out.push_str(&kv("Filename",        &j.epub_filename));
        out.push_str(&kv("Target language", &j.target_language));
        out.push_str(&kv("Model",           &j.model));
        out.push_str(&kv("Mode",            &j.mode));
        out.push_str(&kv("Glossary mode",   &j.glossary_mode));
        out.push_str(&kv("Provider",        &j.provider));
        out.push_str(&kv("Status",            &j.status));
        out.push_str(&kv("Phase",             &j.phase));
        out.push_str(&kv("Phase label",       &j.phase_label));
        out.push_str(&kv("Provider batch id", &j.provider_batch_id));
        out.push_str(&kv("Submitted at (unix)", &fmt_unix(j.submitted_at)));
        out.push_str(&kv("Finished at (unix)",  &fmt_unix(j.finished_at)));
        out.push_str(&kv("Chapters (current/total)", &fmt_progress(j.current_chapter, j.total_chapters)));
        out.push_str(&kv("Cost (USD)", &j.cost_usd.map(|c| format!("{:.4}", c))));
        if let Some(e) = &j.error {
            out.push_str(&format!("\n### Error\n\n```\n{}\n```\n", e));
        }
        if let Some(tb) = &j.error_traceback {
            out.push_str(&format!("\n### Traceback\n\n```\n{}\n```\n", tb));
        }
        out.push('\n');
    }

    if let Some(b) = &r.batch {
        out.push_str("## Batch state (`batch_metadata.json`)\n\n```json\n");
        out.push_str(&serde_json::to_string_pretty(b).unwrap_or_default());
        out.push_str("\n```\n\n");
    }

    out.push_str("## Log tail (most recent 2000 lines / 500 KB, across rotated logs)\n\n```\n");
    out.push_str(&r.log_tail);
    out.push_str("\n```\n");
    out
}

/// Render the bug report as plain text (no markdown markers).
fn format_plaintext(r: &BugReport) -> String {
    let mut out = String::new();
    out.push_str("LIBYX BUG REPORT\n");
    out.push_str("================\n\n");
    out.push_str(&format!("Libyx version:    {}\n", r.libyx_version));
    out.push_str(&format!("OS:               {}\n", r.os));
    out.push_str(&format!("Timestamp (unix): {}\n\n", r.timestamp_unix));

    out.push_str("APP STATE\n---------\n");
    out.push_str(&serde_json::to_string_pretty(&r.app_state).unwrap_or_default());
    out.push_str("\n\n");

    if let Some(j) = &r.job {
        out.push_str("JOB\n---\n");
        out.push_str(&format!("Job ID:          {}\n", j.job_id));
        let kv = |k: &str, v: &Option<String>| -> String {
            match v {
                Some(s) => format!("{:<17}{}\n", format!("{}:", k), s),
                None    => format!("{:<17}(none)\n", format!("{}:", k)),
            }
        };
        out.push_str(&kv("Title",           &j.epub_title));
        out.push_str(&kv("Author",          &j.epub_author));
        out.push_str(&kv("Filename",        &j.epub_filename));
        out.push_str(&kv("Target language", &j.target_language));
        out.push_str(&kv("Model",           &j.model));
        out.push_str(&kv("Mode",            &j.mode));
        out.push_str(&kv("Glossary mode",   &j.glossary_mode));
        out.push_str(&kv("Provider",        &j.provider));
        out.push_str(&kv("Status",            &j.status));
        out.push_str(&kv("Phase",             &j.phase));
        out.push_str(&kv("Phase label",       &j.phase_label));
        out.push_str(&kv("Provider batch id", &j.provider_batch_id));
        out.push_str(&kv("Submitted at",    &fmt_unix(j.submitted_at)));
        out.push_str(&kv("Finished at",     &fmt_unix(j.finished_at)));
        out.push_str(&kv("Chapters",        &fmt_progress(j.current_chapter, j.total_chapters)));
        out.push_str(&kv("Cost (USD)",      &j.cost_usd.map(|c| format!("{:.4}", c))));
        if let Some(e) = &j.error {
            out.push_str(&format!("\nERROR\n-----\n{}\n", e));
        }
        if let Some(tb) = &j.error_traceback {
            out.push_str(&format!("\nTRACEBACK\n---------\n{}\n", tb));
        }
        out.push('\n');
    }

    if let Some(b) = &r.batch {
        out.push_str("BATCH STATE (batch_metadata.json)\n");
        out.push_str("---------------------------------\n");
        out.push_str(&serde_json::to_string_pretty(b).unwrap_or_default());
        out.push_str("\n\n");
    }

    out.push_str("LOG TAIL (most recent 2000 lines / 500 KB, across rotated logs)\n");
    out.push_str("---------------------------------------------------------------\n");
    out.push_str(&r.log_tail);
    out.push('\n');
    out
}

/// Build and render a bug report. `format` is `"markdown"` (default) or
/// `"plaintext"`. Returns the rendered text — frontend writes it to the
/// clipboard / paste area.
#[tauri::command]
async fn get_bug_report(
    job_id: Option<String>,
    app_state: serde_json::Value,
    format: String,
) -> Result<String, String> {
    let rendered = tokio::task::spawn_blocking(move || {
        let r = build_base_report(job_id.as_deref(), app_state)?;
        Ok::<_, String>(match format.as_str() {
            "plaintext" => format_plaintext(&r),
            _           => format_markdown(&r),
        })
    })
    .await
    .map_err(|e| e.to_string())??;
    Ok(rendered)
}

/// The most recently updated job id, so the Settings bug-report can auto-attach
/// the latest job's diagnostics even when the UI holds no active job. None when
/// there are no jobs yet.
#[tauri::command]
async fn get_recent_job_id() -> Result<Option<String>, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || db::get_recent_job_id(&db_path).map_err(|e| e.to_string()))
        .await
        .map_err(|e| e.to_string())?
}

/// Write an already-rendered bug report to a user-chosen path (from the save
/// dialog). Kept separate from `get_bug_report` so the frontend previews the
/// text first, then saves the exact content the user reviewed.
#[tauri::command]
async fn save_bug_report(
    app: tauri::AppHandle,
    contents: String,
    format: String,
) -> Result<bool, String> {
    use tauri_plugin_dialog::DialogExt;

    // The path was an argument until session 359, with the picker on the
    // frontend — which made this an arbitrary file write for anything running
    // in the webview (F4). It opens its own picker now, so the only path it
    // writes to is one a person chose in a native dialog.
    let (label, ext) = if format == "plaintext" { ("Text", "txt") } else { ("Markdown", "md") };
    let chosen = tokio::task::spawn_blocking(move || {
        app.dialog()
            .file()
            .add_filter(label, &[ext])
            .set_file_name(&format!("libyx-bug-report.{ext}"))
            .blocking_save_file()
    })
    .await
    .map_err(|e| e.to_string())?;

    let Some(dest) = chosen else { return Ok(false) };
    let dest = dest
        .into_path()
        .map_err(|e| format!("that destination cannot be written to: {e}"))?;
    tokio::task::spawn_blocking(move || {
        std::fs::write(&dest, contents.as_bytes())
            .map(|_| true)
            .map_err(|e| format!("could not write the bug report: {e}"))
    })
    .await
    .map_err(|e| e.to_string())?
}

// ── Devtools toggle command ───────────────────────────────────────────────────

/// Toggle the WebView developer tools (F12 / Ctrl+Shift+I shortcut).
///
/// Available in all builds because the Tauri `devtools` feature is enabled.
/// The JS layer catches the keyboard shortcut and calls this command.
#[tauri::command]
async fn toggle_devtools(window: tauri::WebviewWindow) {
    if window.is_devtools_open() {
        window.close_devtools();
    } else {
        window.open_devtools();
    }
}

// ── Critic log command ────────────────────────────────────────────────────────

/// One flagged issue, surfaced to the in-app quality report.
#[derive(Debug, Serialize)]
pub struct CriticIssueOut {
    pub issue_type: String,
    pub severity: String,
    pub explanation: String,
    pub span: Option<String>,
}

/// One row returned by `get_critic_log`.
#[derive(Debug, Serialize)]
pub struct CriticChapterSummary {
    pub chapter_id: String,
    pub decision: String,
    pub decision_reason: String,
    pub critic_model: String,
    pub critical: u32,
    pub moderate: u32,
    pub minor: u32,
    /// The chapter's flagged issues (span + explanation + type/severity) so the
    /// quality report can show example passages, not just counts.
    pub issues: Vec<CriticIssueOut>,
    /// Post-polish re-assessment (Phase B, D-139). `None` when no
    /// `{sid}.critic.after.json` exists for this chapter (gate mode, or a
    /// chapter polish left unchanged) — the report then shows before-only.
    pub after_critical: Option<u32>,
    pub after_moderate: Option<u32>,
    pub after_minor: Option<u32>,
    pub after_critic_model: Option<String>,
    pub after_issues: Option<Vec<CriticIssueOut>>,
}

/// Parsed fields from one `*.critic.json` payload.
struct ParsedCritic {
    chapter_id: String,
    decision: String,
    decision_reason: String,
    critic_model: String,
    critical: u32,
    moderate: u32,
    minor: u32,
    issues: Vec<CriticIssueOut>,
}

fn parse_critic_value(v: &serde_json::Value) -> ParsedCritic {
    let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    // glossary_violation was removed as a critic issue type (D-139) — it flagged
    // valid localizations (translated titles, transliterated names) as errors.
    // Filter it from the issue list here so cached pre-removal critic.json (which
    // still carry it) display cleanly without forcing a re-run.
    let issues: Vec<CriticIssueOut> = v.get("issues").and_then(|x| x.as_array()).map(|arr| {
        arr.iter().filter_map(|it| {
            let issue_type = it.get("issue_type")?.as_str()?.to_string();
            if issue_type == "glossary_violation" {
                return None;
            }
            Some(CriticIssueOut {
                issue_type,
                severity: it.get("severity")?.as_str()?.to_string(),
                explanation: it.get("explanation").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                span: it.get("span").and_then(|x| x.as_str()).map(|s| s.to_string()),
            })
        }).collect()
    }).unwrap_or_default();
    // Counts are recomputed from the FILTERED issues (issues are ground truth and
    // now exclude glossary_violation), not from the persisted severity_summary
    // which still counts the removed type in older files.
    let (mut critical, mut moderate, mut minor) = (0u32, 0u32, 0u32);
    for it in &issues {
        match it.severity.as_str() {
            "critical" => critical += 1,
            "moderate" => moderate += 1,
            "minor" => minor += 1,
            _ => {}
        }
    }
    ParsedCritic {
        chapter_id: s("chapter_id"),
        decision: s("decision"),
        decision_reason: s("decision_reason"),
        critic_model: s("critic_model"),
        critical,
        moderate,
        minor,
        issues,
    }
}

/// Return the critic decisions for every chapter in an epub_id's polish run.
///
/// Reads both `{sid}.critic.json` (pre-polish / translate-review) and
/// `{sid}.critic.after.json` (post-polish re-assessment, D-139) from
/// `<work_dir>/<epub_id>/polish_chapters/`, grouped by chapter sid, so the
/// quality report can show a before→after comparison. The before-file is the
/// primary row; after-fields are populated only when the `.after.json` exists.
/// Files that are missing or unparseable are silently skipped. Returns an empty
/// vec when the directory does not exist (job hasn't run critic yet).
#[tauri::command]
async fn get_critic_log(epub_id: String) -> Result<Vec<CriticChapterSummary>, String> {
    use std::collections::HashMap;
    let polish_chapters_dir = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent".to_string())?
        .join(&epub_id)
        .join("polish_chapters");

    tokio::task::spawn_blocking(move || {
        // sid -> (before, after). The .after.json suffix is checked first
        // because it also ends with ".critic.json"-less "json"; matching
        // ".critic.after.json" before ".critic.json" keeps them apart.
        let mut by_sid: HashMap<String, (Option<ParsedCritic>, Option<ParsedCritic>)> =
            HashMap::new();
        let dir = match std::fs::read_dir(&polish_chapters_dir) {
            Ok(d) => d,
            Err(_) => return Ok(Vec::new()),
        };
        for entry in dir.flatten() {
            let path = entry.path();
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
            let (sid, is_after) = if let Some(s) = fname.strip_suffix(".critic.after.json") {
                (s.to_string(), true)
            } else if let Some(s) = fname.strip_suffix(".critic.json") {
                (s.to_string(), false)
            } else {
                continue;
            };
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { continue };
            let parsed = parse_critic_value(&v);
            let slot = by_sid.entry(sid).or_insert((None, None));
            if is_after { slot.1 = Some(parsed); } else { slot.0 = Some(parsed); }
        }

        let mut summaries: Vec<CriticChapterSummary> = Vec::new();
        for (_sid, (before, after)) in by_sid {
            // The before-file is canonical. A chapter with only an after-file
            // (shouldn't happen — Phase A always writes before) is promoted so
            // the row still renders, with no before→after delta.
            match before {
                Some(primary) => {
                    let (ac, am, an, amodel, ais) = match after {
                        Some(a) => (
                            Some(a.critical), Some(a.moderate), Some(a.minor),
                            Some(a.critic_model), Some(a.issues),
                        ),
                        None => (None, None, None, None, None),
                    };
                    summaries.push(CriticChapterSummary {
                        chapter_id: primary.chapter_id,
                        decision: primary.decision,
                        decision_reason: primary.decision_reason,
                        critic_model: primary.critic_model,
                        critical: primary.critical,
                        moderate: primary.moderate,
                        minor: primary.minor,
                        issues: primary.issues,
                        after_critical: ac, after_moderate: am, after_minor: an,
                        after_critic_model: amodel, after_issues: ais,
                    });
                }
                None => {
                    if let Some(a) = after {
                        summaries.push(CriticChapterSummary {
                            chapter_id: a.chapter_id, decision: a.decision,
                            decision_reason: a.decision_reason, critic_model: a.critic_model,
                            critical: a.critical, moderate: a.moderate, minor: a.minor,
                            issues: a.issues,
                            after_critical: None, after_moderate: None, after_minor: None,
                            after_critic_model: None, after_issues: None,
                        });
                    }
                }
            }
        }
        // Sort by chapter_id for stable presentation.
        summaries.sort_by(|a, b| a.chapter_id.cmp(&b.chapter_id));
        Ok(summaries)
    })
    .await
    .map_err(|e| e.to_string())?
}

// ── Cover image command ────────────────────────────────────────────────────────

/// Read the cover image for an epub_id and return it as a base64 data URL.
///
/// Looks up `cover` filename in `<work_dir>/<epub_id>/meta.json`, reads the
/// image file, and returns `"data:<mime>;base64,<b64>"`.  Returns `Ok(None)`
/// when no cover is stored (fresh book or cover extraction failed).
#[tauri::command]
async fn get_book_cover(epub_id: String) -> Result<Option<String>, String> {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let work_dir = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent".to_string())?
        .to_path_buf();
    let book_dir = work_dir.join(&epub_id);

    let meta: serde_json::Value = book_dir
        .join("meta.json")
        .to_str()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    let cover_filename = match meta.get("cover").and_then(|v| v.as_str()) {
        Some(f) if !f.is_empty() => f.to_string(),
        _ => return Ok(None),
    };

    let cover_path = book_dir.join(&cover_filename);
    if !cover_path.exists() {
        return Ok(None);
    }

    let bytes = std::fs::read(&cover_path).map_err(|e| e.to_string())?;
    let ext = cover_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("jpg")
        .to_lowercase();
    let mime = match ext.as_str() {
        "png"  => "image/png",
        "gif"  => "image/gif",
        "webp" => "image/webp",
        "avif" => "image/avif",
        _      => "image/jpeg",
    };
    Ok(Some(format!("data:{};base64,{}", mime, STANDARD.encode(&bytes))))
}

/// Delete a book's work directory from disk.
///
/// Validates that `epub_id` is a 12-char lowercase hex string before touching
/// the filesystem, so callers cannot path-traverse outside the work directory.
/// Silently succeeds if the directory is already gone.
#[tauri::command]
async fn delete_book(epub_id: String) -> Result<(), String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    let work_dir = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent".to_string())?
        .to_path_buf();
    let book_dir = work_dir.join(&epub_id);
    if book_dir.exists() {
        std::fs::remove_dir_all(&book_dir).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// List every registered book with its latest status, for the Library view.
///
/// Read-only DB + work-dir scan; never spawns the sidecar. Books picked but
/// never run appear as "draft"; a failed batch appears with `recoverable=true`.
#[tauri::command]
async fn list_library() -> Result<Vec<db::LibraryEntry>, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || db::list_library(&db_path).map_err(|e| e.to_string()))
        .await
        .map_err(|e| e.to_string())?
}

/// Books whose glossary can seed another volume, for the "Part of a series"
/// picker. Work-dir scan only — see `db::list_series_seeds`.
#[tauri::command]
async fn list_series_seeds() -> Result<Vec<db::SeriesSeed>, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || db::list_series_seeds(&db_path))
        .await
        .map_err(|e| e.to_string())
}

/// What the series merge carried over and what it resolved, for the glossary
/// editor (`work/{epub_id}/series_merge.json`). `None` — the ordinary case —
/// means this book didn't continue from another one.
#[tauri::command]
async fn get_series_merge(epub_id: String) -> Result<Option<String>, String> {
    let path = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .join(&epub_id)
        .join("series_merge.json");
    tokio::task::spawn_blocking(move || match std::fs::read_to_string(&path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("could not read series merge report for {epub_id}: {e}")),
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Fully-local translation statistics for the Stats view. Scans book work-dirs
/// (meta / production_summary / polish_summary) — no network, no provider data
/// leaves the machine. See `db::compute_stats`.
#[tauri::command]
async fn get_stats() -> Result<db::StatsSummary, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || db::compute_stats(&db_path))
        .await
        .map_err(|e| e.to_string())
}

/// Set the user's quality grade for a finished book and `phase` ("translate" |
/// "polish"). Pins the model + target language that produced the judged output:
/// translate reads production_summary.json, polish reads polish_summary.json;
/// language comes from meta.json. Pinning keeps the per-model×language Stats
/// aggregation correct if the book is later re-run with a different model.
/// Local only.
#[tauri::command]
async fn set_book_rating(epub_id: String, phase: String, rating: String) -> Result<(), String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if !ratings::VALID_RATINGS.contains(&rating.as_str()) {
        return Err(format!("invalid rating: {rating}"));
    }
    if !ratings::VALID_PHASES.contains(&phase.as_str()) {
        return Err(format!("invalid phase: {phase}"));
    }
    let dir = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent".to_string())?
        .join(&epub_id);
    tokio::task::spawn_blocking(move || {
        let read_json = |name: &str| -> Option<serde_json::Value> {
            std::fs::read_to_string(dir.join(name))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
        };
        // Pin the model of the phase being graded.
        let summary = if phase == "polish" {
            "polish_summary.json"
        } else {
            "production_summary.json"
        };
        let model = read_json(summary)
            .as_ref()
            .and_then(|p| p.get("model"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string());
        let target_language = read_json("meta.json")
            .as_ref()
            .and_then(|m| m.get("target_language"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string());
        ratings::set(&epub_id, &phase, &rating, model, target_language)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Clear the user's quality grade for a book + `phase` (no-op if unrated). Local only.
#[tauri::command]
async fn clear_book_rating(epub_id: String, phase: String) -> Result<(), String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if !ratings::VALID_PHASES.contains(&phase.as_str()) {
        return Err(format!("invalid phase: {phase}"));
    }
    tokio::task::spawn_blocking(move || ratings::clear(&epub_id, &phase))
        .await
        .map_err(|e| e.to_string())?
}

/// Full translate + polish facts for one book, for the Library "Details" panel.
/// `translate`/`polish` are the raw production_summary.json / polish_summary.json
/// blobs (model, mode, glossary, timings, cost, chapters, critic, …); the
/// frontend formats them. `polish_versions` lists every "(Polished)" EPUB.
/// Glossary provenance, read from glossary.json's `extracted_by` map + the
/// presence of the voice/style sections. `extract_model` is the Pass-1a fast
/// model (names/terms); `voice_style` is true when deep analysis (Pass 1b) ran,
/// with `voice_style_model` the model it used.
#[derive(Debug, Serialize)]
struct GlossaryInfo {
    extract_model: Option<String>,
    voice_style: bool,
    voice_style_model: Option<String>,
}

#[derive(Debug, Serialize)]
struct BookDetails {
    epub_id: String,
    title: Option<String>,
    author: Option<String>,
    language: Option<String>,
    translate: Option<serde_json::Value>,
    polish: Option<serde_json::Value>,
    glossary: Option<GlossaryInfo>,
    polish_versions: Vec<String>,
    /// `polish_block_caps.json` verbatim — the chapters where a model
    /// renumbered its polish response and the block cap was halved in
    /// consequence (`app/jobs.py:record_polish_cap_halving`).
    ///
    /// Read here rather than through a command of its own because it is the
    /// same book directory, on the same blocking hop, for the same panel — and
    /// because the file is written to steer the NEXT submit, so it has no live
    /// reader to race with. Handed over raw for the same reason `translate` and
    /// `polish` are: the frontend formats, and this file has two on-disk shapes
    /// (a bare int for books polished before the record existed) that it has to
    /// tell apart anyway.
    polish_cap_log: Option<serde_json::Value>,
    /// `run_failure.json` verbatim — what the last fatally-failed run managed
    /// to do before it died (chapters on disk, tokens burned, the quote it was
    /// measured against). Written by the `on_job_failed` hook in
    /// `app/job_runner.py`; see `BookPaths.run_failure` for why it is not
    /// `production_summary.json`.
    ///
    /// Present on a book that later succeeded, deliberately: it records what
    /// once went wrong, not a claim about now. Readers gate on the book's own
    /// status before showing it.
    run_failure: Option<serde_json::Value>,
    /// `fidelity.json` verbatim — one record per pass (`translate` / `polish`)
    /// of what the source's markup did on its way into the delivered EPUB
    /// (`app/fidelity.py`).
    ///
    /// Raw for the same reason as the two above: the frontend formats, and the
    /// only thing this side could usefully do is choose a pass, which the panel
    /// already knows better. Absent for every book finalized before the receipt
    /// existed — which the frontend must read as "not measured", never as
    /// "nothing was lost".
    fidelity: Option<serde_json::Value>,
}

#[tauri::command]
async fn get_book_details(epub_id: String) -> Result<BookDetails, String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    let dir = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent".to_string())?
        .join(&epub_id);
    tokio::task::spawn_blocking(move || {
        let read_json = |name: &str| -> Option<serde_json::Value> {
            std::fs::read_to_string(dir.join(name))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
        };
        let meta = read_json("meta.json").unwrap_or(serde_json::Value::Null);
        let mstr = |k: &str| meta.get(k).and_then(|v| v.as_str()).map(|s| s.to_string());
        let mut polish_versions: Vec<String> = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.ends_with(".epub") && n.contains("(Polished)") {
                    polish_versions.push(n);
                }
            }
        }
        polish_versions.sort();
        let glossary = read_json("glossary.json").map(|g| {
            let eb = g.get("extracted_by").cloned().unwrap_or(serde_json::Value::Null);
            let eb_str = |k: &str| eb.get(k).and_then(|v| v.as_str()).map(|s| s.to_string());
            let obj_nonempty =
                |k: &str| g.get(k).and_then(|v| v.as_object()).map(|o| !o.is_empty()).unwrap_or(false);
            let arr_nonempty =
                |k: &str| g.get(k).and_then(|v| v.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
            let voice_style = obj_nonempty("voice_profile")
                || arr_nonempty("character_voices")
                || arr_nonempty("style_examples");
            GlossaryInfo {
                extract_model: eb_str("names").or_else(|| eb_str("terms")),
                voice_style,
                voice_style_model: if voice_style {
                    eb_str("voice_profile").or_else(|| eb_str("character_voices"))
                } else {
                    None
                },
            }
        });
        Ok(BookDetails {
            title: mstr("title"),
            author: mstr("author"),
            language: mstr("language"),
            translate: read_json("production_summary.json"),
            polish: read_json("polish_summary.json"),
            glossary,
            polish_versions,
            polish_cap_log: read_json("polish_block_caps.json")
                .filter(|v| v.as_object().map(|o| !o.is_empty()).unwrap_or(false)),
            run_failure: read_json("run_failure.json"),
            fidelity: read_json("fidelity.json"),
            epub_id,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Recover a previously-aborted batch (Library "Recover" action).
///
/// Spawns/reuses the sidecar and forwards a `recover_batch` command, which
/// re-runs finalize in salvage mode for an already-registered book (results are
/// re-fetched from the provider, with a local batch_raw fallback). Returns the
/// new `job_id` so the frontend can attach progress UI via `subscribe_progress`.
#[tauri::command]
async fn recover_batch(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    epub_id: String,
    model: Option<String>,
) -> Result<String, String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    let job_id = Uuid::new_v4().to_string();
    {
        let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
        if guard.respawning {
            return Err(sidecar::RESPAWN_IN_PROGRESS_ERR.to_string());
        }
        if guard.child.is_none() {
            guard.child = Some(spawn_sidecar(&app, state.inner.clone(), guard.terminated.clone())?);
        }
        let child = guard.child.as_mut().unwrap();
        write_stdin_command(
            child,
            &SidecarCommand::RecoverBatch {
                job_id: job_id.clone(),
                epub_id,
                model,
            },
        )?;
    }
    Ok(job_id)
}

// ── EPUB language detection ────────────────────────────────────────────────────

/// The licence texts of everything bundled in this build, written by
/// `scripts/collect_licenses.py` (D-737). Absent when running without a build.
#[tauri::command]
async fn third_party_licences(app: tauri::AppHandle) -> Result<String, String> {
    let path = app
        .path()
        .resource_dir()
        .map_err(|e| e.to_string())?
        .join("_internal")
        .join("THIRD_PARTY_LICENSES.txt");
    tokio::task::spawn_blocking(move || std::fs::read_to_string(path))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

/// Read `<dc:language>` from an EPUB's OPF metadata and return a display name.
///
/// EPUB is a ZIP archive.  The OPF location is declared in
/// `META-INF/container.xml` as `<rootfile full-path="…">`.  We parse the OPF
/// to extract the first `<dc:language>` value, then map common BCP-47 codes to
/// English display names matching the UI `<select>` option values.
///
/// Returns `None` (not `Err`) when the language tag is absent or unrecognised —
/// the frontend falls back to "English" in that case.  Returns `Err` only on
/// I/O failures (file unreadable, not a ZIP, etc.).
#[tauri::command]
async fn read_epub_language(epub_path: String) -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(move || read_epub_language_sync(&epub_path))
        .await
        .map_err(|e| e.to_string())?
}

fn read_epub_language_sync(epub_path: &str) -> Result<Option<String>, String> {
    use std::io::Read;

    let file = std::fs::File::open(epub_path)
        .map_err(|e| format!("cannot open EPUB: {e}"))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("not a valid ZIP/EPUB: {e}"))?;

    // Step 1: Read META-INF/container.xml to find the OPF path.
    let opf_path = {
        let mut container_file = archive
            .by_name("META-INF/container.xml")
            .map_err(|_| "META-INF/container.xml not found".to_string())?;
        let mut xml = String::new();
        container_file.read_to_string(&mut xml)
            .map_err(|e| format!("cannot read container.xml: {e}"))?;
        extract_opf_path(&xml).ok_or_else(|| "rootfile not found in container.xml".to_string())?
    };

    // Step 2: Read the OPF file and extract dc:language.
    let lang_tag = {
        let mut opf_file = archive
            .by_name(&opf_path)
            .map_err(|e| format!("cannot open OPF at {opf_path}: {e}"))?;
        let mut xml = String::new();
        opf_file.read_to_string(&mut xml)
            .map_err(|e| format!("cannot read OPF: {e}"))?;
        extract_dc_language(&xml)
    };

    Ok(lang_tag.and_then(|tag| bcp47_to_display(&tag)))
}

/// Extract `full-path` from `<rootfile … full-path="…">` in container.xml.
fn extract_opf_path(xml: &str) -> Option<String> {
    // Simple substring search — no heavy XML parser needed for this tiny file.
    let marker = "full-path=\"";
    let start = xml.find(marker)? + marker.len();
    let end = xml[start..].find('"')? + start;
    Some(xml[start..end].to_string())
}

/// Extract the value of the first `<dc:language>` element in an OPF file.
fn extract_dc_language(xml: &str) -> Option<String> {
    // Handle both `<dc:language>en</dc:language>` and `<dc:language …>en</…>`.
    let open_tag = xml.find("<dc:language")?;
    let content_start = xml[open_tag..].find('>')? + open_tag + 1;
    let content_end = xml[content_start..].find('<')? + content_start;
    let lang = xml[content_start..content_end].trim().to_string();
    if lang.is_empty() { None } else { Some(lang) }
}

/// Map a BCP-47 language tag to the display name used in the UI `<select>`.
///
/// The select uses full English names as option values (e.g. "English", "French").
/// We map the most common codes; unknown tags return `None` so the frontend
/// leaves the source-language select unchanged.
fn bcp47_to_display(tag: &str) -> Option<String> {
    // Normalise: strip region subtag, lowercase.
    let base = tag.split('-').next().unwrap_or(tag).to_lowercase();
    let display = match base.as_str() {
        "en"  => "English",
        "de"  => "German",
        "fr"  => "French",
        "it"  => "Italian",
        "es"  => "Spanish",
        "nl"  => "Dutch",
        "pt"  => "Portuguese",
        "ru"  => "Russian",
        "zh"  => "Mandarin (Simplified)",
        "ja"  => "Japanese",
        "ko"  => "Korean",
        "sv"  => "Swedish",
        "no" | "nb" | "nn" => "Norwegian",
        "da"  => "Danish",
        _     => return None,
    };
    Some(display.to_string())
}

// ── Epub stats ────────────────────────────────────────────────────────────────

#[derive(serde::Serialize)]
struct EpubStats {
    chapter_count: u32,
    total_chapter_chars: u64,
}

/// Sum uncompressed sizes of all content-document entries in the EPUB ZIP.
/// Used by the frontend cost estimator to scale from the fixed baseline to the
/// actual book size before the sidecar has unpacked anything.
///
/// `.xml` is in the list because a content document is defined by its OPF
/// media-type, not its extension, and Feedbooks-produced EPUBs name theirs
/// `OPS/main0.xml`. Without it those books measured **zero** — 7 of the 95 in
/// the user's library — and the estimate fell back to the 280 000-char
/// baseline, pricing a 20 KB short story as a 70k-word novel until the
/// assessment landed and corrected it (bug-hunt part 9, E6).
///
/// Measured against the OPF manifest — the exact definition — over all 95
/// books: with `.xml` the total is identical on all 7 previously-zero books and
/// on 87 of the other 88; the one exception is a book carrying a 7 341-byte
/// `_page_map_.xml`, +1.25 %. Parsing container.xml → OPF here would be exact,
/// and is deliberately not done: this is the pre-flight proxy that runs before
/// anything is unpacked, its consumer already re-derives the number from the
/// assessment moments later, and 1.25 % on one book does not buy an XML parser.
fn read_epub_stats_sync(epub_path: &str) -> Result<EpubStats, String> {
    let file = std::fs::File::open(epub_path)
        .map_err(|e| format!("cannot open EPUB: {e}"))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("not a valid ZIP/EPUB: {e}"))?;

    let mut total_chars: u64 = 0;
    let mut count: u32 = 0;
    for i in 0..archive.len() {
        let entry = archive.by_index(i)
            .map_err(|e| format!("ZIP read error at index {i}: {e}"))?;
        // An entry whose name cannot be decoded is no chapter; skip it, as the
        // extension test below would have.
        let Ok(name) = entry.name().map(|n| n.to_ascii_lowercase()) else { continue };
        if (name.ends_with(".xhtml") || name.ends_with(".html")
            || name.ends_with(".htm") || name.ends_with(".xml"))
            && !name.starts_with("meta-inf/")
        {
            total_chars += entry.size();
            count += 1;
        }
    }
    Ok(EpubStats { chapter_count: count, total_chapter_chars: total_chars })
}

#[tauri::command]
async fn read_epub_stats(epub_path: String) -> Result<EpubStats, String> {
    tokio::task::spawn_blocking(move || read_epub_stats_sync(&epub_path))
        .await
        .map_err(|e| e.to_string())?
}

// ── Translatability assessment ──────────────────────────────────────────────────

/// Run the drop-time translatability assessment on an EPUB.
///
/// Spawns the bundled `libyx-sidecar` in its one-shot `assess` mode — which
/// parses the book, prints a single JSON object, and exits, bypassing the
/// long-running stdin command loop. This reuses the canonical Python
/// classification logic (`chapter_is_non_translatable`, `find_large_chapters`,
/// `find_chapters_with_unreachable_prose`, …) instead of re-implementing and
/// inevitably diverging from it in Rust.
///
/// Advisory only — never blocks Start. The Python side always exits 0 with a
/// structured `{"ok": bool, "report"|"error": …}` payload, returned here
/// verbatim for the frontend to render. A spawn/JSON failure surfaces as an
/// `Err` the UI can silently ignore (the scorecard simply doesn't appear).
#[tauri::command]
async fn assess_epub(
    app: tauri::AppHandle,
    epub_path: String,
    skip_boilerplate: Option<bool>,
) -> Result<serde_json::Value, String> {
    run_assess_sidecar(&app, epub_path, skip_boilerplate).await
}

/// Assess a *registered* book by `epub_id` (its retained `source.epub`) rather
/// than a freshly-dropped local file. Powers the Library "Continue" flow, which
/// has no local path but still wants the chapter picker + translatability
/// scorecard. Resolves the same `<work_dir>/<epub_id>/source.epub` as
/// `get_glossary`, then runs the identical `assess` sidecar subcommand — so the
/// chapter ids it returns match what the reuse translate job will apply
/// `chapter_overrides` against.
#[tauri::command]
async fn assess_book(
    app: tauri::AppHandle,
    epub_id: String,
    skip_boilerplate: Option<bool>,
) -> Result<serde_json::Value, String> {
    let source = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .join(&epub_id)
        .join("source.epub");
    if !source.exists() {
        return Err(format!("source.epub not found for {epub_id}"));
    }
    run_assess_sidecar(&app, source.to_string_lossy().to_string(), skip_boilerplate).await
}

/// Spawn the one-shot `assess` sidecar subcommand for a local EPUB path and
/// return the parsed `{ok, report?}` JSON. Shared by `assess_epub` (fresh local
/// file) and `assess_book` (a registered book, by `epub_id`).
async fn run_assess_sidecar(
    app: &tauri::AppHandle,
    epub_path: String,
    skip_boilerplate: Option<bool>,
) -> Result<serde_json::Value, String> {

    let mut args: Vec<String> = vec!["assess".to_string(), epub_path];
    if skip_boilerplate == Some(false) {
        args.push("--no-skip-boilerplate".to_string());
    }

    let output = sidecar::sidecar_command(&app)?
        .args(args)
        .output()
        .await
        .map_err(|e| format!("assess spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("assess returned invalid JSON: {e}"))
}

/// Write the Kobo KEPUB twin of a finished EPUB and return its path.
///
/// For the Send-to-e-reader pane's "Kobo format" box. The file lands beside
/// the original as `<name>.kepub.epub` and is reused while it is newer than
/// its source — the conversion is a few seconds of lxml over every chapter,
/// and a second send of the same book should not pay it again. The rules are
/// `app/kepub.py` (kepubify's, ported); this side only decides the name,
/// checks the cache and runs the one-shot.
#[tauri::command]
async fn kepub_convert(app: tauri::AppHandle, epub_path: String) -> Result<String, String> {
    let src = PathBuf::from(&epub_path);
    let name = src
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "book has no filename".to_string())?;
    if name.ends_with(".kepub.epub") {
        return Ok(epub_path);
    }
    let stem = name.strip_suffix(".epub").or_else(|| name.strip_suffix(".EPUB")).unwrap_or(name);
    let dst = src.with_file_name(format!("{stem}.kepub.epub"));

    let newer_than_source = |dst: &Path| -> bool {
        match (std::fs::metadata(dst), std::fs::metadata(&src)) {
            (Ok(d), Ok(s)) => match (d.modified(), s.modified()) {
                (Ok(dm), Ok(sm)) => dm >= sm,
                _ => false,
            },
            _ => false,
        }
    };
    if newer_than_source(&dst) {
        return Ok(dst.to_string_lossy().into_owned());
    }

    let dst_s = dst.to_string_lossy().into_owned();
    let output = sidecar::sidecar_command(&app)?
        .args(["kepub".to_string(), epub_path, dst_s.clone()])
        .output()
        .await
        .map_err(|e| format!("kepub spawn failed: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let v: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("kepub returned invalid JSON: {e}"))?;
    if v.get("ok").and_then(|b| b.as_bool()) != Some(true) {
        return Err(v
            .get("error")
            .and_then(|e| e.as_str())
            .unwrap_or("kepub conversion failed")
            .to_string());
    }
    Ok(dst_s)
}

/// Convert a PDF into an EPUB Libyx can open, at drop time, before anything
/// else sees the file.
///
/// That placement is the design (see docs/PDF_TRANSLATION_INVESTIGATION.md §7):
/// once the PDF has become an EPUB, assess, glossary, translate, polish,
/// Compare, the colophon and Send all proceed without knowing a PDF was ever
/// involved — not one line below this point had to change to support the format.
///
/// `mode` is "book" or "magazine" and comes from the USER, never a heuristic.
/// A book becomes one undivided document for Detect chapters to split; a
/// magazine becomes one document per article with the furniture discarded.
/// Guessing wrong produces a plausible-looking book that is wrong throughout,
/// so it is asked rather than inferred.
///
/// Unlike `assess_epub` this is NOT advisory: its `epub_path` is what the caller
/// goes on to register. The Python side always exits 0 with a structured
/// payload, and distinguishes a refusal (`refused: true`, with a message
/// written for a reader) from a fault.
///
/// `channel` carries page progress while the PDF is read, and is why this spawns
/// and drains rather than calling `.output()` like every other one-shot here:
/// `.output()` hands back both streams once the process is already dead, which
/// is 4 to 23 seconds after the only moment the numbers were worth anything.
/// Required rather than optional because `tauri::ipc::Channel` reaches a command
/// through `CommandArg` and not through `Deserialize`, so an `Option` of one
/// does not compile — and a conversion nobody is watching is not a case this app
/// has.
#[tauri::command]
async fn convert_pdf(
    app: tauri::AppHandle,
    pdf_path: String,
    mode: Option<String>,
    repair_hyphens: Option<bool>,
    hyphen_model: Option<String>,
    channel: tauri::ipc::Channel<PdfConvertProgress>,
) -> Result<serde_json::Value, String> {
    use tauri_plugin_shell::process::CommandEvent;

    let mode = mode.unwrap_or_else(|| "book".to_string());
    if mode != "book" && mode != "article" && mode != "magazine" {
        return Err(format!(
            "unknown mode {mode:?} — expected book, article or magazine"
        ));
    }

    // The keys travel with it: the conversion makes ONE model call, to decide
    // the ~69 words per book that are broken over a line end in a way the book
    // itself cannot resolve (see app/hyphen_repair.py). Without a key the
    // sidecar keeps the rule's guess, so injection is what enables the repair
    // rather than what the conversion depends on.
    let cmd = keychain::inject_keychain_keys(
        sidecar::sidecar_command(&app)?,
    );
    // The two settings the drop dialog carries. Absent means "as before": the
    // repair runs and Libyx picks the model. Only a model the Python side lists
    // is honoured — an id from nowhere falls back there rather than being sent —
    // so this end does not need its own copy of the allowlist.
    let mut args = vec![
        "convert-pdf".to_string(),
        pdf_path,
        "--mode".to_string(),
        mode,
    ];
    if repair_hyphens == Some(false) {
        args.push("--no-hyphen-repair".to_string());
    } else if let Some(model) = hyphen_model.filter(|m| !m.trim().is_empty()) {
        args.push("--hyphen-model".to_string());
        args.push(model);
    }
    let (mut rx, _child) = cmd
        .args(args)
        .spawn()
        .map_err(|e| format!("convert-pdf spawn failed: {e}"))?;

    // The JSON payload arrives on stdout, in one write at the very end
    // (`_run_convert_pdf` holds a dup of the real fd 1 for exactly that), but
    // accumulate rather than assume: a single `Stdout` event is a promise the
    // pipe does not make.
    let mut stdout = String::new();
    while let Some(event) = rx.recv().await {
        match event {
            CommandEvent::Stdout(bytes) => {
                stdout.push_str(&String::from_utf8_lossy(&bytes));
            }
            CommandEvent::Stderr(bytes) => {
                // Everything the import chain logs comes through here — pdfminer's
                // warnings included, because Python points fd 1 at fd 2 for the
                // duration. Only the prefixed lines are ours; the rest is noise
                // this command has always discarded.
                for tick in parse_progress_ticks(&String::from_utf8_lossy(&bytes)) {
                    // A dropped tick is a bar that does not move, never a failed
                    // import: the frontend closing its channel first is normal.
                    let _ = channel.send(tick);
                }
            }
            _ => {}
        }
    }

    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("convert-pdf returned invalid JSON: {e}"))
}

/// The pile of article EPUBs waiting to be bound into one book.
///
/// One command for all seven actions (`add`, `list`, `remove`, `rename`,
/// `order`, `refresh`, `bind`) — each is a call that answers with the pile, so
/// six commands here would be six copies of these four lines. The Python side
/// owns the shapes; see `cli/sidecar.py::_run_pile`.
///
/// No keychain injection: the pile never calls a model. Binding is file work.
///
/// Always returns the sidecar's JSON verbatim, including its refusals
/// (`{"ok": false, "refused": true, "error": …}` for a file the user can do
/// something about). An `Err` here means the sidecar could not be run at all.
#[tauri::command]
async fn pile(
    app: tauri::AppHandle,
    action: String,
    args: Option<Vec<String>>,
    title: Option<String>,
    language: Option<String>,
    html: Option<String>,
    author: Option<String>,
    source_url: Option<String>,
    fetch_pictures: Option<bool>,
    // `cover` only: the picture, already re-encoded by the webview, as a
    // `data:image/jpeg;base64,…` URL. It travels as a string and lands as a
    // FILE for the same reason a paste does — a few hundred kilobytes is no
    // size for an argument vector.
    cover_data_url: Option<String>,
) -> Result<serde_json::Value, String> {

    // Checked here as well as in argparse so a typo surfaces as an error rather
    // than as a usage message on stderr and an empty stdout.
    // `add-text` takes a dropped .md/.txt path; `keep` sets the keep-as-is flag;
    // `render` turns pasted Markdown into HTML for the paste dialog without
    // touching the pile (D-683).
    const ACTIONS: [&str; 13] =
        ["add", "add-text", "compose", "render", "list", "remove", "rename",
         "order", "refresh", "keep", "cover", "uncover", "bind"];
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!("unknown pile action {action:?}"));
    }

    let mut argv = vec!["pile".to_string(), action.clone()];

    // A paste travels as a FILE, never as an argument. The measured specimen was
    // 328 KB of HTML — argv is both the wrong size of pipe and the wrong place
    // for a user's text, and a limit that only bites on long articles is a bug
    // that waits for the worst moment to appear. Pasted Markdown for `render`
    // is the same text by another name and travels the same way.
    //
    // The temp file is held until the sidecar has exited, then removed: the
    // paste is the user's own reading, and leaving it lying about in /tmp is not
    // ours to do.
    let mut paste_file: Option<std::path::PathBuf> = None;
    if action == "compose" || action == "render" {
        let body = html.unwrap_or_default();
        if body.trim().is_empty() {
            return Err("there was nothing to paste".to_string());
        }
        let ext = if action == "render" { "md" } else { "html" };
        let path = std::env::temp_dir()
            .join(format!("libyx-paste-{}.{ext}", uuid::Uuid::new_v4()));
        std::fs::write(&path, body.as_bytes())
            .map_err(|e| format!("could not hold the pasted text: {e}"))?;
        argv.push(path.to_string_lossy().to_string());
        paste_file = Some(path);
    }

    // The chosen cover, decoded here rather than in Python: the base64 is an
    // artefact of getting bytes across the IPC boundary, and it should not
    // outlive that crossing. Held until the sidecar exits, then removed.
    let mut cover_file: Option<std::path::PathBuf> = None;
    if action == "cover" {
        use base64::Engine as _;
        let url = cover_data_url.unwrap_or_default();
        let payload = url
            .split_once(",")
            .map(|(_head, tail)| tail)
            .ok_or_else(|| "that picture did not arrive as a data URL".to_string())?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(payload.trim())
            .map_err(|e| format!("that picture could not be read: {e}"))?;
        if bytes.is_empty() {
            return Err("there was no picture to use".to_string());
        }
        let path = std::env::temp_dir()
            .join(format!("libyx-cover-{}.jpg", uuid::Uuid::new_v4()));
        std::fs::write(&path, &bytes)
            .map_err(|e| format!("could not hold that picture: {e}"))?;
        argv.push(path.to_string_lossy().to_string());
        cover_file = Some(path);
    }

    argv.extend(args.unwrap_or_default());
    if let Some(text) = title.filter(|t| !t.trim().is_empty()) {
        argv.push("--title".to_string());
        argv.push(text);
    }
    if let Some(code) = language.filter(|l| !l.trim().is_empty()) {
        argv.push("--language".to_string());
        argv.push(code);
    }
    if action == "compose" {
        if let Some(name) = author.filter(|a| !a.trim().is_empty()) {
            argv.push("--author".to_string());
            argv.push(name);
        }
        if let Some(url) = source_url.filter(|u| !u.trim().is_empty()) {
            argv.push("--source-url".to_string());
            argv.push(url);
        }
    }
    // Absent means ON, matching the sidecar's own default — but the flag is
    // what PRIVACY.md describes, so it is passed explicitly when off rather
    // than left to agree by coincidence. A dropped Markdown file can point at
    // pictures too, so it obeys the same switch as a paste (D-683).
    if (action == "compose" || action == "add-text") && fetch_pictures == Some(false) {
        argv.push("--no-pictures".to_string());
    }

    let spawned = sidecar::sidecar_command(&app)?
        .args(argv)
        .output()
        .await;

    if let Some(path) = paste_file {
        let _ = std::fs::remove_file(path);
    }
    if let Some(path) = cover_file {
        let _ = std::fs::remove_file(path);
    }

    let output = spawned.map_err(|e| format!("pile spawn failed: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("pile returned invalid JSON: {e}"))
}

/// The user's Calibre library, read-only.
///
/// No keychain injection: reading a SQLite index and listing files calls no
/// model and needs no key — the same reason `pile` does without one.
///
/// `library` empty means "the one Calibre has open", which the Python side reads
/// out of Calibre's own preferences. The whole library comes back in one reply
/// because it is one query (the whole library in 7 ms on the reference machine), so the
/// picker filters in memory instead of asking again per keystroke.
#[tauri::command]
async fn calibre_books(
    app: tauri::AppHandle,
    library: Option<String>,
) -> Result<serde_json::Value, String> {

    let mut argv = vec!["calibre-list".to_string()];
    if let Some(path) = library.filter(|p| !p.trim().is_empty()) {
        argv.push("--library".to_string());
        argv.push(path);
    }

    let output = sidecar::sidecar_command(&app)?
        .args(argv)
        .output()
        .await
        .map_err(|e| format!("calibre-list spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("calibre-list returned invalid JSON: {e}"))
}

/// One Calibre cover as a base64 data URL, or `None`.
///
/// Same shape as `get_book_cover`, and separate from `calibre_books` for the
/// reason the pile gives for handing over a cover PATH rather than bytes: a
/// library of a few hundred books is as many covers, and inlining them would turn a 7 ms reply
/// into tens of megabytes of base64 that the picker mostly never scrolls to.
/// The list carries paths; the cards ask for the pictures they actually show.
///
/// **The path must sit inside the library it claims to come from.** The argument
/// arrives from the frontend, which got it from the sidecar — but a command that
/// reads any file the webview names is a command that reads any file at all, so
/// the containment check is made here rather than assumed upstream.
/// The pure half of `calibre_cover`, so the containment rule can be tested.
///
/// Returns the bytes and the media type, or a reason. Extracted rather than
/// left inline because the rule it enforces — a cover must sit inside the
/// library it claims to come from — is the whole security surface of the
/// command, and an inline rule in an async Tauri command cannot be exercised
/// by a test.
pub fn resolve_calibre_cover(
    library: &str,
    cover_path: &str,
) -> Result<Option<(Vec<u8>, &'static str)>, String> {
    // A cover is a book jacket, not a scan: anything past this is not one, and
    // reading it would only make the reply too big to be useful.
    const MAX_COVER_BYTES: u64 = 8 * 1024 * 1024;

    let root = std::path::Path::new(library);
    let file = std::path::Path::new(cover_path);
    let (root, file) = match (root.canonicalize(), file.canonicalize()) {
        (Ok(r), Ok(f)) => (r, f),
        _ => return Ok(None),
    };
    if !file.starts_with(&root) {
        return Err("that cover is not inside the library".to_string());
    }
    if !file.is_file() {
        return Ok(None);
    }
    match std::fs::metadata(&file) {
        Ok(meta) if meta.len() > MAX_COVER_BYTES => return Ok(None),
        Err(_) => return Ok(None),
        _ => {}
    }

    let bytes = std::fs::read(&file).map_err(|e| e.to_string())?;
    let mime = match file
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("jpg")
        .to_ascii_lowercase()
        .as_str()
    {
        "png" => "image/png",
        "gif" => "image/gif",
        "webp" => "image/webp",
        _ => "image/jpeg",
    };
    Ok(Some((bytes, mime)))
}

#[tauri::command]
async fn calibre_cover(
    library: String,
    cover_path: String,
) -> Result<Option<String>, String> {
    use base64::{engine::general_purpose::STANDARD, Engine as _};

    Ok(resolve_calibre_cover(&library, &cover_path)?
        .map(|(bytes, mime)| format!("data:{mime};base64,{}", STANDARD.encode(&bytes))))
}

/// Polish counterpart to `assess_epub`: spawns the sidecar in `assess-polish`
/// mode over a book's *translated* `chapters/` dir and returns the densest
/// polish sub-batch's estimated output-token need. The frontend compares this
/// against each model's per-request batch output cap (32768 for GPT-4.1, 64000
/// otherwise — polish shares translate's cap) to flag
/// truncation risk before a polish batch is submitted — the batch otherwise
/// truncates and that oversized paragraph stays unpolished (D-161: a small
/// number of truncated chapters now auto-recovers via per-block rescue instead
/// of `finalize_polish_batch_job` aborting the whole job).
///
/// Advisory, fail-open — same contract as `assess_epub`. The Python side always
/// exits 0 with `{"ok": bool, "required_output_tokens"|"error": …}`, returned
/// verbatim; a spawn/JSON failure surfaces as an `Err` the UI silently ignores.
#[tauri::command]
async fn assess_polishable_book(
    app: tauri::AppHandle,
    epub_id: String,
) -> Result<serde_json::Value, String> {

    let work_dir = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .to_path_buf();
    let chapters_dir = work_dir.join(&epub_id).join("chapters");

    let output = sidecar::sidecar_command(&app)?
        .args(vec![
            "assess-polish".to_string(),
            chapters_dir.to_string_lossy().to_string(),
        ])
        .output()
        .await
        .map_err(|e| format!("assess-polish spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("assess-polish returned invalid JSON: {e}"))
}

/// Assemble the translated-vs-polished chapter pairs for the compare viewer.
///
/// Spawns the one-shot `compare <epub_id>` sidecar subcommand, which reads the
/// source EPUB once (for spine order + chapter labels) and pairs each chapter's
/// translated XHTML with its polished XHTML from the book's work-dir. Returns the
/// verbatim `{ok, polished, title, chapters:[…]}` JSON. The heavy lifting (EPUB
/// spine parse, human chapter names) lives in Python because Rust has no EPUB
/// parser; the inline word-level highlight is computed client-side from the two
/// XHTML blobs each chapter carries.
///
/// Same fail-open contract as `assess_book`: the Python side always exits 0 with
/// a structured payload; a spawn/JSON failure surfaces as `Err` for the UI.
#[tauri::command]
async fn get_polish_comparison(
    app: tauri::AppHandle,
    epub_id: String,
) -> Result<serde_json::Value, String> {

    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }

    let output = sidecar::sidecar_command(&app)?
        .args(vec!["compare".to_string(), epub_id])
        .output()
        .await
        .map_err(|e| format!("compare spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("compare returned invalid JSON: {e}"))
}

/// The pictures one chapter references, as data URLs the webview can render.
///
/// The reading view is handed each chapter's own XHTML, and a picture in it is
/// `src="images/foo.jpg"` — a path inside the EPUB's archive, which the webview
/// has no way to open. So every book has looked picture-less in there. This
/// reads the named entries out of `source.epub` and hands them back inlined.
///
/// **Per chapter, and only when that chapter is shown**, which is the whole
/// design. Measured over the 1003-book library: the median book carries 0.27 MB
/// of pictures but the heaviest carries 102 MB across 321 of them, and the
/// reading view loads every chapter's text at once — so inlining them into that
/// payload would have made the worst book unopenable to make the median one
/// prettier.
///
/// Two caps, both set off the same measurement of 22 185 images. A single
/// picture over `MAX_ONE` is skipped: 4 of the 22 185 are that big, and a 23 MB
/// photograph helps nobody proofread. A chapter stops at `MAX_ALL`, so a
/// pathological chapter cannot fill the webview. Skipped pictures are reported
/// rather than silently missing.
///
/// Pure Rust: the `zip` and `base64` crates are already here, so this costs no
/// sidecar spawn and answers in milliseconds while the reader turns pages.
#[tauri::command]
async fn read_chapter_images(
    app: tauri::AppHandle,
    root: String,
    epub_id: String,
    hrefs: Vec<String>,
) -> Result<serde_json::Value, String> {
    let _ = &app;
    let source = if !root.is_empty() {
        let dir = std::path::Path::new(&root);
        if !is_editable_root(dir) {
            return Err("not a folder Libyx may read".to_string());
        }
        dir.join("source.epub")
    } else {
        if !is_epub_id(&epub_id) {
            return Err(format!("invalid epub_id: {epub_id}"));
        }
        let work = db::state_db_path()
            .parent()
            .ok_or_else(|| "state_db_path has no parent directory".to_string())?
            .to_path_buf();
        work.join(&epub_id).join("source.epub")
    };
    tokio::task::spawn_blocking(move || read_chapter_images_sync(&source, &hrefs))
        .await
        .map_err(|e| e.to_string())?
}

fn read_chapter_images_sync(
    source: &std::path::Path,
    hrefs: &[String],
) -> Result<serde_json::Value, String> {
    use base64::Engine as _;
    use std::io::Read;

    /// One picture this big is skipped — 4 of the library's 22 185 exceed it.
    const MAX_ONE: usize = 4 * 1024 * 1024;
    /// …and a chapter stops here however many it references.
    const MAX_ALL: usize = 32 * 1024 * 1024;

    let file = std::fs::File::open(source)
        .map_err(|e| format!("cannot open the book: {e}"))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("not a valid EPUB: {e}"))?;

    let mut out = serde_json::Map::new();
    let mut skipped = 0usize;
    let mut budget = MAX_ALL;
    for href in hrefs {
        // A zip entry name is relative by construction; anything climbing out
        // of the archive is not a picture this book owns.
        if href.contains("..") || href.starts_with('/') {
            skipped += 1;
            continue;
        }
        let Ok(mut entry) = archive.by_name(href) else {
            skipped += 1;
            continue;
        };
        let size = entry.size() as usize;
        if size == 0 || size > MAX_ONE || size > budget {
            skipped += 1;
            continue;
        }
        let mut bytes = Vec::with_capacity(size);
        if entry.read_to_end(&mut bytes).is_err() {
            skipped += 1;
            continue;
        }
        budget = budget.saturating_sub(bytes.len());
        let mime = mime_for_image(href);
        let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
        out.insert(href.clone(),
                   serde_json::Value::String(format!("data:{mime};base64,{encoded}")));
    }
    Ok(serde_json::json!({ "images": out, "skipped": skipped }))
}

/// Fetch one article from its address and hand back its readable part.
///
/// Returns the markup and the page's own metadata; it does NOT touch the pile.
/// The frontend drops what comes back into the same field a paste lands in, so
/// the user reads the article — or the refusal — before anything is stored.
///
/// This is an outbound request to a host the user named, which makes it the
/// second thing `PRIVACY.md` has to describe about Collect.
#[tauri::command]
async fn fetch_article(
    app: tauri::AppHandle,
    url: String,
) -> Result<serde_json::Value, String> {

    if url.trim().is_empty() {
        return Err("there was no address to open".to_string());
    }
    let output = sidecar::sidecar_command(&app)?
        .args(vec!["fetch-article".to_string(), url])
        .output()
        .await
        .map_err(|e| format!("fetch-article spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("fetch-article returned invalid JSON: {e}"))
}

/// One picture file off the user's disk, as a data URL.
///
/// The paste dialog's other picture path. Tauri intercepts OS drag events, so a
/// file dropped on the dialog never reaches the webview as an HTML5 drop and
/// arrives here as a PATH instead — which is why this exists rather than a
/// `FileReader` on the frontend.
///
/// Capped at the same 4 MB per picture the reading view uses
/// (`read_chapter_images`): a picture the pile accepts but the reader refuses to
/// show would be a picture that exists and cannot be seen. No network, ever —
/// this is the local half of the feature.
#[tauri::command]
async fn read_picture_data_url(path: String) -> Result<serde_json::Value, String> {
    use base64::Engine as _;

    const MAX_ONE: usize = 4 * 1024 * 1024;
    let file = std::path::PathBuf::from(&path);
    // `mime_for_image` cannot answer this question — it falls back to JPEG, so
    // every file on earth would pass. The name has to be checked on its own.
    if !is_picture_name(&path) {
        return Err("that file is not a picture".to_string());
    }
    let mime = mime_for_image(&path);
    tokio::task::spawn_blocking(move || {
        let meta = std::fs::metadata(&file)
            .map_err(|e| format!("cannot read that picture: {e}"))?;
        if meta.len() as usize > MAX_ONE {
            return Err("that picture is too large to include".to_string());
        }
        let bytes = std::fs::read(&file)
            .map_err(|e| format!("cannot read that picture: {e}"))?;
        // The name said picture; the bytes have to agree. Renaming a file is
        // free, so a check on the name alone turns any write primitive into a
        // read of anything on disk — which is exactly the chain F2 used, with
        // `api_keys.json` copied to `x.png`. This is the half of that chain
        // that can be closed without taking a real feature away: the paste
        // dialog is handed a path by the OS drag it intercepted, so the path
        // itself is legitimately arbitrary.
        if !looks_like_a_picture(&bytes) {
            return Err("that file is not a picture".to_string());
        }
        let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
        Ok(serde_json::json!({
            "data_url": format!("data:{mime};base64,{encoded}"),
            "name": file.file_name().map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default(),
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The media type for a picture, from its name.
///
/// By extension rather than by sniffing the bytes: an EPUB's manifest already
/// declares the type, and a name is what this command is given. `svg` matters —
/// browsers refuse a data URL whose type is wrong, and a mislabelled SVG is the
/// commonest way that happens.
///
/// **Unknown extensions answer `image/jpeg`**, which is right for its first
/// caller (an EPUB manifest already vouched that the entry is a picture) and
/// wrong as a test of whether a file IS one — see `is_picture_name`.
fn mime_for_image(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".png") { "image/png" }
    else if lower.ends_with(".gif") { "image/gif" }
    else if lower.ends_with(".svg") { "image/svg+xml" }
    else if lower.ends_with(".webp") { "image/webp" }
    else if lower.ends_with(".bmp") { "image/bmp" }
    else if lower.ends_with(".tif") || lower.ends_with(".tiff") { "image/tiff" }
    else { "image/jpeg" }
}

/// Does this name claim to be a picture at all?
///
/// The question `mime_for_image` deliberately does not answer. Kept beside it so
/// the two lists cannot drift apart unnoticed.
/// Do the first bytes belong to a picture format Libyx shows?
///
/// Magic numbers, plus one text case: SVG has no signature, so it is accepted
/// when the document begins with an XML declaration, a comment or `<svg` after
/// whitespace. That is deliberately narrow — it is a check that this is markup
/// claiming to be SVG, not a check that the SVG is safe, which is
/// `sanitizeHtmlFragment`'s job on the other side.
fn looks_like_a_picture(bytes: &[u8]) -> bool {
    const SIGNATURES: &[&[u8]] = &[
        b"\x89PNG\r\n\x1a\n",     // png
        b"\xff\xd8\xff",            // jpeg
        b"GIF87a", b"GIF89a",        // gif
        b"BM",                       // bmp
        b"II*\x00", b"MM\x00*",      // tiff, both byte orders
    ];
    if SIGNATURES.iter().any(|sig| bytes.starts_with(sig)) {
        return true;
    }
    // RIFF....WEBP and the ISO-BMFF family (avif/heic) put their brand at 4..12.
    if bytes.len() >= 12 {
        if bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
            return true;
        }
        if &bytes[4..8] == b"ftyp" {
            return true;
        }
    }
    let head = bytes.get(..1024).unwrap_or(bytes);
    let text = String::from_utf8_lossy(head);
    let trimmed = text.trim_start();
    trimmed.starts_with("<?xml") || trimmed.starts_with("<svg") || trimmed.starts_with("<!--")
}

fn is_picture_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [".png", ".gif", ".svg", ".webp", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".avif"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

/// Folders the reading view may open — and, in `edit_source`, WRITE to.
///
/// Two kinds, and the second is why this is a function rather than a line.
///
/// A **conversion** is only ever under the system temp directory, because that
/// is the only place `convert_pdf` writes. That was the whole rule until the
/// pile arrived.
///
/// A **clipping**, and a book bound from one, live under the work dir instead —
/// they have to survive the app closing, which a temp folder does not. So the
/// rule widens, but only to the two folders the pile owns: a clipping is a
/// direct child of `<work>/clippings` and a bound book of `<work>/bound`. NOT
/// to the work dir as a whole, which also holds every book's chapters, its
/// glossaries and the state database — and this gate guards a command that
/// writes.
///
/// Paths are compared canonicalised where the filesystem allows it, because on
/// macOS the temp dir answers as `/var/folders/…` while a path built from it
/// reads back as `/private/var/folders/…`, and the two must not disagree.
fn is_editable_root(dir: &std::path::Path) -> bool {
    if !dir.join("source.epub").is_file() {
        return false;
    }
    let Some(work) = db::state_db_path().parent().map(|p| p.to_path_buf()) else {
        return false;
    };
    root_is_allowed(dir, &std::env::temp_dir(), &work)
}

/// The path half of `is_editable_root`, with both roots passed in.
///
/// Separated so the policy can be tested without moving the process's idea of
/// where anything lives. The first attempt tested the real function against a
/// fixture built with `tempfile::tempdir()` — which sits INSIDE the system temp
/// directory, so the conversion branch answered yes to every case including the
/// three that had to be refused, and the test passed nothing it claimed to.
fn root_is_allowed(dir: &std::path::Path, temp: &std::path::Path,
                   work: &std::path::Path) -> bool {
    let real = |p: &std::path::Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    let here = real(dir);
    if here.starts_with(real(temp)) {
        return true;
    }
    let Some(parent) = here.parent() else {
        return false;
    };
    parent == real(&work.join("clippings")) || parent == real(&work.join("bound"))
}

/// The chapter texts of a conversion that is not a registered book yet.
///
/// `root` is the temp folder `convert_pdf` left behind. A book only gets an
/// epub_id when a RUN starts, so between converting a PDF and paying to
/// translate it there is nothing to ask `get_polish_comparison` about — and for
/// a PDF that is the whole window in which the text can still be checked.
///
/// Also the door to one article waiting in the pile: a clipping's folder is the
/// same shape — an EPUB plus a meta.json — so the same view corrects it before
/// the pile is bound. See `is_editable_root` for what that widened.
///
/// Spawned WITHOUT keys, like `get_polish_comparison`: this surface is
/// guaranteed free and offline.
#[tauri::command]
async fn get_source_preview(
    app: tauri::AppHandle,
    root: String,
) -> Result<serde_json::Value, String> {

    if !is_editable_root(std::path::Path::new(&root)) {
        return Err("not a folder Libyx may read".to_string());
    }

    let output = sidecar::sidecar_command(&app)?
        .args(vec!["compare-source".to_string(), root])
        .output()
        .await
        .map_err(|e| format!("compare-source spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("compare-source returned invalid JSON: {e}"))
}

/// Correct a book's SOURCE text, before anything has been translated.
///
/// The reading view's editing half. `epub_id` names a registered book that has
/// never been run; `root` names a conversion folder that is not a book at all
/// yet — exactly the two states `get_source_preview` and `get_polish_comparison`
/// open on, and the caller gives whichever it has.
///
/// Spawned WITHOUT API keys, like every other command hanging off this viewer:
/// correcting a paragraph is a local text operation and must never be able to
/// spend money. The ops travel in a temp file rather than argv — each one
/// carries the paragraph's own text as its address.
///
/// The sidecar refuses a book that already has chapters; that check lives there
/// rather than here because it is a fact about the working directory, and a
/// second copy of it in Rust would be a second thing to keep true.
#[tauri::command]
async fn edit_source(
    app: tauri::AppHandle,
    epub_id: String,
    root: String,
    ops_json: String,
) -> Result<serde_json::Value, String> {

    if epub_id.is_empty() == root.is_empty() {
        return Err("give either a book or a conversion folder".to_string());
    }
    if !epub_id.is_empty() && !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if !root.is_empty() && !is_editable_root(std::path::Path::new(&root)) {
        // The same confinement `get_source_preview` applies, and it matters
        // more here: this command WRITES.
        return Err("not a folder Libyx may edit".to_string());
    }

    let tmp_path = std::env::temp_dir().join(format!("libyx-srcedit-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, ops_json.as_bytes())
        .map_err(|e| format!("could not stage the corrections: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let result = sidecar::sidecar_command(&app)?
        .args(vec![
            "edit-source".to_string(),
            "--epub-id".to_string(),
            epub_id,
            "--root".to_string(),
            root,
            tmp_str,
        ])
        .output()
        .await
        .map_err(|e| format!("edit-source spawn failed: {e}"));

    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    let output = result?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("edit-source returned invalid JSON: {e}"))
}

/// Have a model label a book's blocks and rewrite its structure from them.
///
/// The one command reachable from Proof & Fix that SPENDS, so the one that
/// injects keys. Same two addresses and the same `is_editable_root` gate as
/// `edit_source` — it rewrites the book — and the same progress channel and
/// stderr prefix as `convert_pdf`, because it is the same kind of wait: a
/// minute or two of requests the reader should see moving.
///
/// `chapter_ids` of `None` means every document the pass may read. The model is
/// passed through untouched; the Python side holds its reasoning at none/low.
#[tauri::command]
async fn structure_pass(
    app: tauri::AppHandle,
    epub_id: String,
    root: String,
    model: String,
    chapter_ids: Option<Vec<String>>,
    channel: tauri::ipc::Channel<PdfConvertProgress>,
) -> Result<serde_json::Value, String> {
    use tauri_plugin_shell::process::CommandEvent;

    if epub_id.is_empty() == root.is_empty() {
        return Err("give either a book or a conversion folder".to_string());
    }
    if !epub_id.is_empty() && !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if !root.is_empty() && !is_editable_root(std::path::Path::new(&root)) {
        return Err("not a folder Libyx may edit".to_string());
    }
    if model.trim().is_empty() {
        return Err("no model given".to_string());
    }

    let request = serde_json::json!({ "model": model, "chapter_ids": chapter_ids });
    let tmp_path = std::env::temp_dir()
        .join(format!("libyx-structure-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, request.to_string().as_bytes())
        .map_err(|e| format!("could not stage the request: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let cmd = keychain::inject_keychain_keys(sidecar::sidecar_command(&app)?);
    let spawned = cmd
        .args(vec![
            "structure-pass".to_string(),
            "--epub-id".to_string(),
            epub_id,
            "--root".to_string(),
            root,
            tmp_str,
        ])
        .spawn();
    let (mut rx, _child) = match spawned {
        Ok(pair) => pair,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("structure-pass spawn failed: {e}"));
        }
    };

    let mut stdout = String::new();
    while let Some(event) = rx.recv().await {
        match event {
            CommandEvent::Stdout(bytes) => {
                stdout.push_str(&String::from_utf8_lossy(&bytes));
            }
            CommandEvent::Stderr(bytes) => {
                for tick in parse_progress_ticks(&String::from_utf8_lossy(&bytes)) {
                    let _ = channel.send(tick);
                }
            }
            _ => {}
        }
    }
    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("structure-pass returned invalid JSON: {e}"))
}

/// Cut a converted book at the chapter boundaries the reader confirmed.
///
/// The re-split used to happen at Start, from boundaries the frontend held in
/// memory, so everything between Detect chapters and Start described the book
/// as it was BEFORE the cut: Proof & Fix opened on one enormous chapter, the
/// scorecard kept its "No chapter divisions" and "Large chapters" signals over
/// a row reading "18 of 18", and a Proof & Fix dismissal — keyed on
/// `chapter_id` — was orphaned by the new ids the cut mints.
///
/// Confined to a folder Libyx owns and wrote, by the same `is_editable_root`
/// gate `edit_source` uses and for the same reason: this command REWRITES the
/// book. A user's own EPUB has no such folder and is never touched.
///
/// Spawned WITHOUT API keys — cutting a file at known offsets is free and
/// offline, and nothing here may spend.
#[tauri::command]
async fn resplit_book(
    app: tauri::AppHandle,
    root: String,
    boundaries_json: String,
) -> Result<serde_json::Value, String> {

    if root.is_empty() || !is_editable_root(std::path::Path::new(&root)) {
        return Err("not a folder Libyx may edit".to_string());
    }

    let tmp_path = std::env::temp_dir().join(format!("libyx-resplit-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, boundaries_json.as_bytes())
        .map_err(|e| format!("could not stage the boundaries: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let result = sidecar::sidecar_command(&app)?
        .args(vec!["resplit".to_string(), root, tmp_str])
        .output()
        .await
        .map_err(|e| format!("resplit spawn failed: {e}"));

    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    let output = result?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("resplit returned invalid JSON: {e}"))
}

/// Copy a book's working EPUB out to a path the reader picked.
///
/// A PDF import is the expensive half of getting a book in: the conversion,
/// Detect chapters, and whatever was corrected in Proof & Fix. All of it lives
/// in `source.epub` inside Libyx's own folder. This hands the reader that file,
/// so translating later — or on another machine, or with something else — does
/// not mean importing again.
///
/// Gated by `is_editable_root` like `resplit_book` and `edit_source`, though it
/// only READS: the gate's other half is what stops an arbitrary path being used
/// to fish a file out of the user's disk through a command that writes wherever
/// it is told.
///
/// Spawned WITHOUT API keys. It is a file copy; nothing here may spend.
#[tauri::command]
async fn export_source(
    app: tauri::AppHandle,
    root: String,
    out_path: String,
) -> Result<serde_json::Value, String> {
    if root.is_empty() || !is_editable_root(std::path::Path::new(&root)) {
        return Err("not a folder Libyx may export from".to_string());
    }
    if out_path.is_empty() {
        return Err("no destination given".to_string());
    }

    let output = sidecar::sidecar_command(&app)?
        .args(vec!["export-source".to_string(), root, out_path])
        .output()
        .await
        .map_err(|e| format!("export-source spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("export-source returned invalid JSON: {e}"))
}

/// Record which of Proof & Fix's import hints the reader has judged.
///
/// The review queue's other half. `edit_source` above changes the BOOK; this
/// changes only what Libyx remembers about it — which hints have been looked at
/// and found fine — so the queue can stop asking. It takes the same two
/// addresses as every other command on this view (a registered book, or a
/// conversion folder that is not a book yet) and the same temp-file transport,
/// because each answer carries the flagged paragraphs' own text as its address.
///
/// Spawned WITHOUT API keys: this surface is free and offline, and a metadata
/// write must not be the one button in it that could spend.
#[tauri::command]
async fn proof_dismiss_flags(
    app: tauri::AppHandle,
    epub_id: String,
    root: String,
    payload_json: String,
) -> Result<serde_json::Value, String> {

    if epub_id.is_empty() == root.is_empty() {
        return Err("give either a book or a conversion folder".to_string());
    }
    if !epub_id.is_empty() && !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if !root.is_empty() && !is_editable_root(std::path::Path::new(&root)) {
        return Err("not a folder Libyx may edit".to_string());
    }

    let tmp_path = std::env::temp_dir().join(format!("libyx-proofflags-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, payload_json.as_bytes())
        .map_err(|e| format!("could not stage the answers: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let result = sidecar::sidecar_command(&app)?
        .args(vec![
            "proof-flags".to_string(),
            "--epub-id".to_string(),
            epub_id,
            "--root".to_string(),
            root,
            tmp_str,
        ])
        .output()
        .await
        .map_err(|e| format!("proof-flags spawn failed: {e}"));

    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    let output = result?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("proof-flags returned invalid JSON: {e}"))
}

/// Write a two-column source/target review HTML for a book to `out_path`.
///
/// The compare viewer's export. Spawned WITHOUT API keys, exactly like
/// `get_polish_comparison` above and for the same reason: this surface is
/// guaranteed free and offline, and an export hanging off its toolbar must
/// inherit that guarantee rather than quietly become the one button in the
/// dialog that can spend money.
///
/// `out_path` goes through `validate_output_path` — the same gate every other
/// user-facing file write uses, which keeps the target under
/// Downloads/Documents/Desktop/home and out of the app data directory.
///
/// The localised column headings travel in a temp file rather than argv (the
/// `save_glossary` pattern): they are user-facing strings in any of 42
/// languages and argv has a length limit.
#[tauri::command]
async fn export_bilingual(
    app: tauri::AppHandle,
    epub_id: String,
    out_path: String,
    pairing: String,
    labels_json: String,
) -> Result<serde_json::Value, String> {

    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    let validated = validate_output_path(&out_path)?;
    let validated_str = validated.to_string_lossy().into_owned();

    let tmp_path = std::env::temp_dir().join(format!("libyx-export-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, labels_json.as_bytes())
        .map_err(|e| format!("could not stage export labels: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let result = sidecar::sidecar_command(&app)?
        .args(vec![
            "export-bilingual".to_string(),
            epub_id,
            validated_str,
            pairing,
            tmp_str,
        ])
        .output()
        .await
        .map_err(|e| format!("export-bilingual spawn failed: {e}"));

    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    let output = result?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("export-bilingual returned invalid JSON: {e}"))
}

/// Persist the human edits made to one chapter, as an overlay.
///
/// Spawned WITHOUT API keys, like `get_polish_comparison` and
/// `export_bilingual`: the editor is a local text operation and must never be
/// able to spend money. The edited blocks travel in a temp file rather than
/// argv — a chapter of rewritten prose has no length argv respects.
///
/// Never writes the machine's own chapter files; see `app/rebuild.py`.
#[tauri::command]
async fn save_chapter_edits(
    app: tauri::AppHandle,
    epub_id: String,
    pass_kind: String,
    chapter_id: String,
    edits_json: String,
) -> Result<serde_json::Value, String> {

    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if pass_kind != "translate" && pass_kind != "polish" {
        return Err(format!("invalid pass: {pass_kind}"));
    }

    let tmp_path = std::env::temp_dir().join(format!("libyx-edits-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, edits_json.as_bytes())
        .map_err(|e| format!("could not stage edits: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let result = sidecar::sidecar_command(&app)?
        .args(vec![
            "save-chapter-edits".to_string(),
            epub_id,
            pass_kind,
            chapter_id,
            tmp_str,
        ])
        .output()
        .await
        .map_err(|e| format!("save-chapter-edits spawn failed: {e}"));

    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    let output = result?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("save-chapter-edits returned invalid JSON: {e}"))
}

/// Persist human edits across many chapters in one call.
///
/// What find-and-replace commits through: replacing a term across a book touches
/// dozens of chapters, and one spawn per chapter would turn a single action into
/// tens of process starts. Spawned WITHOUT keys, like every other editor command.
#[tauri::command]
async fn save_book_edits(
    app: tauri::AppHandle,
    epub_id: String,
    pass_kind: String,
    edits_json: String,
) -> Result<serde_json::Value, String> {

    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if pass_kind != "translate" && pass_kind != "polish" {
        return Err(format!("invalid pass: {pass_kind}"));
    }

    let tmp_path = std::env::temp_dir().join(format!("libyx-bookedits-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, edits_json.as_bytes())
        .map_err(|e| format!("could not stage edits: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let result = sidecar::sidecar_command(&app)?
        .args(vec![
            "save-book-edits".to_string(),
            epub_id,
            pass_kind,
            tmp_str,
        ])
        .output()
        .await
        .map_err(|e| format!("save-book-edits spawn failed: {e}"));

    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    let output = result?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("save-book-edits returned invalid JSON: {e}"))
}

/// How many paragraphs a person has rewritten in this book, per pass.
///
/// A pre-flight check for the polish button, which is why it is not simply read
/// off `get_polish_comparison`: that command parses every chapter of both
/// versions, and this one lists a directory. Spawned without keys, like every
/// other edit command.
#[tauri::command]
async fn count_book_edits(
    app: tauri::AppHandle,
    epub_id: String,
) -> Result<serde_json::Value, String> {

    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }

    let output = sidecar::sidecar_command(&app)?
        .args(vec!["count-edits".to_string(), epub_id])
        .output()
        .await
        .map_err(|e| format!("count-edits spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("count-edits returned invalid JSON: {e}"))
}

/// Ask a model about ONE paragraph in the compare view.
///
/// **The only command spawned from that dialog WITH keys.** Everything else
/// there — `compare`, `export_bilingual`, `save_chapter_edits`, `rebuild_epub` —
/// goes out keyless and is free and offline by construction. This one is
/// separate rather than folded into any of them precisely so that stays true:
/// the guarantee is worth having only while it applies to everything it claims
/// to, and a button that costs money has to be its own path and say so.
///
/// Writes nothing. The suggestion comes back to the UI, and only an accepted one
/// becomes an edit — through the ordinary keyless save.
#[tauri::command]
async fn paragraph_action(
    app: tauri::AppHandle,
    epub_id: String,
    payload_json: String,
) -> Result<serde_json::Value, String> {

    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }

    // A paragraph reaches 3766 characters in the reference library, and the
    // action carries two of them plus the model id — past what argv should be
    // asked to hold. Same staging discipline as `save_glossary`.
    let tmp_path = std::env::temp_dir().join(format!("libyx-para-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, payload_json.as_bytes())
        .map_err(|e| format!("could not stage the paragraph: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let cmd = keychain::inject_keychain_keys(
        sidecar::sidecar_command(&app)?,
    );
    let result = cmd
        .args(vec!["paragraph-action".to_string(), epub_id, tmp_str])
        .output()
        .await
        .map_err(|e| format!("paragraph-action spawn failed: {e}"));

    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    let output = result?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("paragraph-action returned invalid JSON: {e}"))
}

/// Discard every human edit for one pass of one book.
///
/// The undo a book-wide replacement needs — per-chapter undo is the right size
/// for a typed paragraph and the wrong size for a replacement across forty
/// chapters. Only the overlay is removed; the machine's own chapter files never
/// held the edits, so there is nothing to restore.
#[tauri::command]
async fn clear_book_edits(
    app: tauri::AppHandle,
    epub_id: String,
    pass_kind: String,
) -> Result<serde_json::Value, String> {

    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if pass_kind != "translate" && pass_kind != "polish" {
        return Err(format!("invalid pass: {pass_kind}"));
    }

    let output = sidecar::sidecar_command(&app)?
        .args(vec!["clear-book-edits".to_string(), epub_id, pass_kind])
        .output()
        .await
        .map_err(|e| format!("clear-book-edits spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("clear-book-edits returned invalid JSON: {e}"))
}

/// Build the book's EPUB again from disk, with the human edits applied.
///
/// Also spawned WITHOUT keys. `app/rebuild.py` never calls the TOC translator —
/// the one step of the original build that can spend money — so this button is
/// free and offline no matter which book it is pointed at.
#[tauri::command]
async fn rebuild_epub(
    app: tauri::AppHandle,
    epub_id: String,
    pass_kind: String,
    out_path: String,
    bilingual: Option<bool>,
    bilingual_order: Option<String>,
) -> Result<serde_json::Value, String> {

    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if pass_kind != "translate" && pass_kind != "polish" {
        return Err(format!("invalid pass: {pass_kind}"));
    }
    let validated = validate_output_path(&out_path)?;

    let mut args = vec![
        "rebuild-epub".to_string(),
        epub_id,
        pass_kind,
        validated.to_string_lossy().into_owned(),
    ];
    if bilingual.unwrap_or(false) {
        args.push("--bilingual".to_string());
        if let Some(order) = bilingual_order {
            if order == "original_first" || order == "translation_first" {
                args.push("--bilingual-order".to_string());
                args.push(order);
            }
        }
    }

    let output = sidecar::sidecar_command(&app)?
        .args(args)
        .output()
        .await
        .map_err(|e| format!("rebuild-epub spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("rebuild-epub returned invalid JSON: {e}"))
}

/// Detect intra-document chapter boundaries in a monolithic EPUB (D-196).
///
/// One-shot sidecar call: reads the EPUB at `epub_path`, and if it's a monolith
/// (whole body in one document) has the LLM classify the real chapter boundaries.
/// Injects the API keys (the classification is a real LLM call, unlike `compare`).
/// Returns the sidecar's JSON verbatim: `{ok, is_monolith, boundaries, monolith_ids}`.
#[tauri::command]
async fn get_chapter_detection(
    app: tauri::AppHandle,
    epub_path: String,
    model: String,
) -> Result<serde_json::Value, String> {

    let cmd = keychain::inject_keychain_keys(
        sidecar::sidecar_command(&app)?,
    );
    let output = cmd
        .args(vec![
            "detect-chapters".to_string(),
            epub_path,
            "--model".to_string(),
            model,
        ])
        .output()
        .await
        .map_err(|e| format!("detect-chapters spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("detect-chapters returned invalid JSON: {e}"))
}

/// Backfill a book's glossary occurrence counts (the review editor's ranking).
///
/// One-shot sidecar call, **offline** — it re-reads the book already on disk and
/// counts, so no API keys are injected and nothing is billed. Needed because the
/// counts are written during a glossary BUILD, so every glossary made before
/// that shipped has none and the editor falls back to extraction order.
/// Returns the sidecar's `{"ok": bool, …}` verbatim; `ok: false` is not fatal,
/// the editor simply renders unranked as it did before.
#[tauri::command]
async fn count_glossary_occurrences(
    app: tauri::AppHandle,
    epub_id: String,
) -> Result<serde_json::Value, String> {

    let output = sidecar::sidecar_command(&app)?
        .args(vec!["count-occurrences".to_string(), epub_id])
        .output()
        .await
        .map_err(|e| format!("count-occurrences spawn failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("count-occurrences returned invalid JSON: {e}"))
}

/// Ask which of a glossary's names are real people or published works.
///
/// One-shot sidecar call behind the editor's "Remove real people & published
/// works" button. Three independent audits must agree before an entry is
/// offered (`app/glossary_audit.py`), and this command REMOVES NOTHING — the
/// verdict goes back to the editor, which shows it and waits for the user.
/// Deletion reaches disk only through the ordinary `save_glossary` path.
///
/// Names are staged to a temp file rather than passed via argv, same reason as
/// `save_glossary`: a long book's list is thousands of entries.
/// Injects the API keys — the audits are real LLM calls.
#[tauri::command]
async fn audit_glossary_names(
    app: tauri::AppHandle,
    names_json: String,
    model: String,
    book_title: String,
) -> Result<serde_json::Value, String> {

    let tmp_path = std::env::temp_dir().join(format!("libyx-audit-{}.json", Uuid::new_v4()));
    std::fs::write(&tmp_path, names_json.as_bytes())
        .map_err(|e| format!("could not stage names for audit: {e}"))?;
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let cmd = keychain::inject_keychain_keys(
        sidecar::sidecar_command(&app)?,
    );
    // `--flag=value`, not `--flag value`: the title comes from a FILENAME, and a
    // book called "-Anteckningar.epub" would otherwise be read by argparse as a
    // flag ("expected one argument") — which reaches the UI as "invalid JSON".
    let result = cmd
        .args(vec![
            "audit-glossary-names".to_string(),
            tmp_str,
            format!("--model={model}"),
            format!("--book-title={book_title}"),
        ])
        .output()
        .await
        .map_err(|e| format!("audit-glossary-names spawn failed: {e}"));

    let _ = std::fs::remove_file(&tmp_path); // best-effort cleanup

    let output = result?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .map_err(|e| format!("audit-glossary-names returned invalid JSON: {e}"))
}

// ── Batch banner commands ──────────────────────────────────────────────────────

/// Return finalized batch jobs not yet dismissed by the user (`seen_at IS NULL`).
///
/// Called at app startup and after a job reaches a terminal state so the
/// `#batch-banners` container can populate without a full page reload.
/// Returns an empty list when no batches have ever been submitted.
#[tauri::command]
async fn get_finalized_batches() -> Result<Vec<db::BatchSummary>, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || {
        db::get_finalized_batches(&db_path).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Return the most recent non-terminal `batch_state` row, or `null` if none.
///
/// Called on `DOMContentLoaded` to detect a batch job that was in flight when
/// the window was last closed.  The frontend uses the result to restore polling
/// UI state and re-subscribe to progress events without requiring the user to
/// re-submit.
#[tauri::command]
async fn get_active_batch_job() -> Result<Option<db::ActiveBatch>, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || {
        db::get_active_batch(&db_path).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The glossary chain still running, if any — for the reopen-restore.
///
/// A window that reopens knows no job id, so `get_glossary_chain_progress`
/// cannot be the entry point. This is what makes a chain in flight findable
/// again after a quit.
#[tauri::command]
async fn get_active_glossary_chain() -> Result<Option<db::ActiveGlossaryChain>, String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || {
        db::get_active_glossary_chain(&db_path).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Mark a finalized batch as seen (dismissed) by setting `seen_at = now`.
///
/// Called when the user clicks × on a banner.  On success the banner is
/// removed from the DOM by the caller; on next startup this row will not be
/// returned by `get_finalized_batches`.
#[tauri::command]
async fn mark_batch_seen(epub_id: String) -> Result<(), String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || {
        db::mark_batch_seen(&db_path, &epub_id).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Return all `job_state` rows with `status = 'interrupted'`, enriched with
/// title from `meta.json`.  Shown as dismissable banners at boot.
#[tauri::command]
async fn get_interrupted_jobs() -> Result<Vec<db::InterruptedJob>, String> {
    let db_path = db::state_db_path();
    let work_dir = db_path
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .to_path_buf();
    tokio::task::spawn_blocking(move || {
        db::get_interrupted_jobs(&db_path, &work_dir).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Every job the sidecar is running right now, with the numbers a Library card
/// or the running-job strip needs to describe it without opening it.
///
/// Deliberately cheap: two SQLite reads plus one `meta.json` per running job,
/// so the frontend can poll it every few seconds while a run is live without
/// paying `list_library`'s per-book disk scan.
#[tauri::command]
async fn list_active_runs() -> Result<Vec<db::ActiveRun>, String> {
    let db_path = db::state_db_path();
    let work_dir = db_path
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .to_path_buf();
    tokio::task::spawn_blocking(move || {
        db::list_active_runs(&db_path, &work_dir).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Mark an interrupted job as dismissed so it no longer surfaces in banners.
#[tauri::command]
async fn dismiss_interrupted_job(job_id: String) -> Result<(), String> {
    let db_path = db::state_db_path();
    tokio::task::spawn_blocking(move || {
        db::dismiss_interrupted_job(&db_path, &job_id).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Error prefix meaning "there is nothing at that path any more".
///
/// A sentinel rather than prose because the frontend branches on it to explain
/// the one case a user actually meets — a file moved, renamed or deleted
/// outside Libyx — and matching on a human sentence would break the moment the
/// sentence is reworded or translated.
pub const REVEAL_MISSING: &str = "reveal:missing";

/// Reveal the file at `path` in Finder (macOS) / Explorer (Windows).
///
/// Uses `tauri_plugin_opener::reveal_item_in_dir`, which runs `open -R` on
/// macOS (opens the containing folder and selects the file) and the
/// equivalent shell-call on Windows/Linux. Earlier this used `open_path`,
/// which on macOS just invokes the default app for the file type — for
/// `.epub` outputs that meant Apple Books launched instead of Finder.
///
/// The existence check is this command's own, deliberately, rather than left to
/// the opener: what each platform does with a path that is not there is not the
/// same answer (Explorer will happily open the folder and select nothing), so
/// without it "the file is gone" is indistinguishable from "the reveal worked".
/// That ambiguity is what let a book whose file had been overwritten by another
/// run — D-703's symptom — look like a successful reveal of someone else's
/// file. The Library renders this button from the mere presence of an
/// `output_path` (db.rs), which is a record of where a run wrote, not a promise
/// that the file is still there.
#[tauri::command]
async fn reveal_in_finder(app: tauri::AppHandle, path: String) -> Result<(), String> {
    use tauri_plugin_opener::OpenerExt;
    reveal_target_exists(&path)?;
    app.opener()
        .reveal_item_in_dir(&path)
        .map_err(|e| e.to_string())
}

/// The half of `reveal_in_finder` that can be tested without an AppHandle.
fn reveal_target_exists(path: &str) -> Result<(), String> {
    if std::path::Path::new(path).exists() {
        return Ok(());
    }
    Err(format!("{REVEAL_MISSING}: {path}"))
}

/// Post an OS notification that a job has finished.
///
/// A batch run's whole message to the user is "this takes a while, go and do
/// something else" — so the app has to be able to say when it's back. The
/// frontend decides *whether* to call this (only when the window is unfocused;
/// a visible result screen says it better than a banner), and supplies already-
/// localized text, because the 42-language catalog lives there.
///
/// Rust-side rather than via the JS plugin API: it needs no npm dependency and
/// no capability entry, and the payload never leaves the machine. Best-effort —
/// a user who denied notification permission gets no notification and no error,
/// which is the correct outcome for a courtesy signal.
#[tauri::command]
async fn notify_job_done(
    app: tauri::AppHandle,
    title: String,
    body: String,
) -> Result<(), String> {
    use tauri_plugin_notification::NotificationExt;
    if let Err(e) = app.notification().builder().title(title).body(body).show() {
        // Logged, not returned: the caller is a completion handler and must not
        // take a different path because a banner didn't appear.
        eprintln!("[notify] could not show notification: {e}");
    }
    // And the icon asks for attention until the user comes back — the dock icon
    // bounces on macOS, the window and taskbar button flash on Windows. Critical
    // rather than Informational on every ending, success included: the user
    // chose it (D-682), and a banner alone is easy to miss — notification
    // permission may be denied, and Focus modes swallow it. Unlike the banner
    // this needs no permission, and it stops by itself on focus, so it cannot
    // outlive the moment it is about. Same best-effort rule as above.
    if let Some(w) = app.get_webview_window("main") {
        if let Err(e) = w.request_user_attention(Some(tauri::UserAttentionType::Critical)) {
            eprintln!("[notify] could not request user attention: {e}");
        }
    }
    Ok(())
}

/// The dock/taskbar progress to show for what the active-runs poll reports.
///
/// Split from the command so the mapping is testable without a window. `running`
/// false hides the bar; a run with no measurable progress yet (a batch queued at
/// the provider with no counts) is Indeterminate — animated on Windows, drawn as
/// a plain bar on macOS, where tao treats it as Normal and keeps the last value.
fn dock_progress_state(running: bool, percent: Option<f64>) -> tauri::window::ProgressBarState {
    use tauri::window::{ProgressBarState, ProgressBarStatus};
    if !running {
        return ProgressBarState { status: Some(ProgressBarStatus::None), progress: None };
    }
    match percent {
        Some(p) if p.is_finite() => ProgressBarState {
            status: Some(ProgressBarStatus::Normal),
            progress: Some(p.round().clamp(0.0, 100.0) as u64),
        },
        _ => ProgressBarState { status: Some(ProgressBarStatus::Indeterminate), progress: None },
    }
}

/// Show a run's progress on the app icon — a bar on the dock icon on macOS, on
/// the taskbar button on Windows (D-682).
///
/// Driven by the frontend's active-runs poll rather than the focused run's
/// progress channel: that channel exists for ONE run, while the poll sees every
/// run and — the part that matters — notices when the last one is gone, which is
/// what guarantees the bar is taken down. On macOS the bar is app-wide anyway.
/// Rust-side for the reason `notify_job_done` is: no capability entry needed.
#[tauri::command]
fn set_dock_progress(
    app: tauri::AppHandle,
    running: bool,
    percent: Option<f64>,
) -> Result<(), String> {
    if let Some(w) = app.get_webview_window("main") {
        if let Err(e) = w.set_progress_bar(dock_progress_state(running, percent)) {
            // Logged, not returned: a missing dock bar must never surface as an
            // error from a poll that also drives the strip and the cards.
            eprintln!("[dock] could not set progress bar: {e}");
        }
    }
    Ok(())
}

/// Save a copy of one file Libyx produced, to wherever the user picks.
///
/// The preview's "Download EPUB" button. It used to be `copy_file_to(src, dst)`
/// — a bare `std::fs::copy` with both ends supplied by the caller — with the
/// picker on the frontend. That made it an arbitrary file read for anything
/// running in the webview: copy `api_keys.json` to `/tmp/x.png` and hand it
/// straight back through `read_picture_data_url`, whose check is on the NAME.
/// See docs/PUBLIC_REPO_PHASE1_INVESTIGATION.md F2.
///
/// Two changes, and the second is the one that generalises. `src` must be a
/// file under the work dir, so only Libyx's own output can be copied at all.
/// And the destination is not an argument any more: this command opens the
/// picker itself, so the only path it will ever write to is one a person chose
/// in a native dialog a moment ago. A caller cannot name it, so a caller cannot
/// abuse it.
///
/// Returns false when the user cancelled — not an error, just an answer.
#[tauri::command]
async fn save_preview_copy(app: tauri::AppHandle, src: String) -> Result<bool, String> {
    use tauri_plugin_dialog::DialogExt;

    let source = std::path::PathBuf::from(&src);
    if !is_own_output(&source) {
        return Err("that file is not Libyx's to copy".to_string());
    }
    let suggested = source
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "preview.epub".to_string());

    // `blocking_save_file` on a worker thread, which is what the plugin's own
    // documentation shows for a command — it must not run on the main thread.
    let chosen = tokio::task::spawn_blocking(move || {
        app.dialog()
            .file()
            .add_filter("EPUB", &["epub"])
            .set_file_name(&suggested)
            .blocking_save_file()
    })
    .await
    .map_err(|e| e.to_string())?;

    let Some(dest) = chosen else { return Ok(false) };
    let dest = dest
        .into_path()
        .map_err(|e| format!("that destination cannot be written to: {e}"))?;
    std::fs::copy(&source, &dest)
        .map(|_| true)
        .map_err(|e| format!("could not save the copy: {e}"))
}

/// Is this a file Libyx itself wrote, under the work dir?
///
/// Canonicalised on both sides: on macOS the work dir answers as `/Users/…`
/// while a path built from it can read back through `/private/var/…`, and a
/// comparison that misses that is a comparison that passes everything.
fn is_own_output(path: &std::path::Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Some(work) = db::state_db_path().parent().map(|p| p.to_path_buf()) else {
        return false;
    };
    path_is_under(path, &work)
}

/// The path half of `is_own_output`, with the root passed in.
///
/// Separated for the same reason `root_is_allowed` was: a test that used the
/// process's real work dir would either need to move it or would pass on a
/// technicality. `..` is what this has to stop — `<work>/../../.ssh/id_rsa`
/// starts with the work dir as a string and does not as a path — which is why
/// both sides are canonicalised rather than compared raw.
fn path_is_under(path: &std::path::Path, root: &std::path::Path) -> bool {
    let real = |p: &std::path::Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    let root = real(root);
    !root.as_os_str().is_empty() && real(path).starts_with(&root)
}

// ── Preview-chapter commands ───────────────────────────────────────────────────

/// Translate one chapter of epub_id as a quality/cost preview.
///
/// Inherits all translate settings (model, language, temperature, polish
/// params, bilingual mode) from the Translate-tab state.  Returns the job_id
/// for progress tracking via `subscribe_progress`.  The sidecar writes all
/// artifacts under `{work_dir}/{epub_id}/preview/`.
#[tauri::command]
async fn start_preview_chapter(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    epub_path: Option<String>,
    epub_id: Option<String>,
    target_language: String,
    model: String,
    enable_glossary: bool,
    enable_voice_analysis: bool,
    enable_polish: bool,
    glossary_fast_model: Option<String>,
    glossary_style_model: Option<String>,
    name_policy: Option<String>,
    deep_terms: Option<bool>,
    series_seed_epub_id: Option<String>,
    polish_model: Option<String>,
    polish_intensity: Option<String>,
    polish_custom_instructions: Option<String>,
    translate_custom_instructions: Option<String>,
    polish_critic_disable: Option<bool>,
    bilingual_mode: Option<bool>,
    bilingual_order: Option<String>,
    translate_temperature: Option<f64>,
    polish_temperature: Option<f64>,
    deepseek_thinking: Option<String>,
    openai_reasoning: Option<String>,
    anthropic_thinking: Option<String>,
    gemini_thinking: Option<String>,
    resplit_boundaries: Option<Vec<serde_json::Value>>,
    collect_fields: Option<Vec<String>>,
) -> Result<String, String> {
    let job_id = Uuid::new_v4().to_string();
    {
        let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
        if guard.respawning {
            return Err(sidecar::RESPAWN_IN_PROGRESS_ERR.to_string());
        }
        if guard.child.is_none() {
            guard.child = Some(spawn_sidecar(&app, state.inner.clone(), guard.terminated.clone())?);
        }
        let child = guard.child.as_mut().unwrap();
        write_stdin_command(
            child,
            &SidecarCommand::StartPreview {
                job_id: job_id.clone(),
                epub_path,
                epub_id,
                target_language,
                model,
                enable_glossary,
                enable_voice_analysis,
                enable_polish,
                glossary_fast_model,
                glossary_style_model,
                name_policy,
                deep_terms,
                series_seed_epub_id,
                polish_model,
                polish_intensity,
                polish_custom_instructions,
                translate_custom_instructions,
                polish_critic_disable,
                bilingual_mode,
                bilingual_order,
                translate_temperature,
                polish_temperature,
                deepseek_thinking,
                openai_reasoning,
                anthropic_thinking,
                gemini_thinking,
                resplit_boundaries,
                collect_fields,
            },
        )?;
    }
    Ok(job_id)
}

/// Delete `{work_dir}/{epub_id}/preview/` if it exists.
///
/// Fire-and-forget: no job_id, no sidecar interaction.  Validates epub_id
/// as a 12-hex-char string to prevent path traversal.
#[tauri::command]
async fn discard_preview(epub_id: String) -> Result<(), String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    tokio::task::spawn_blocking(move || {
        let work_dir = db::state_db_path()
            .parent()
            .ok_or_else(|| "state_db_path has no parent".to_string())?
            .to_path_buf();
        let preview_dir = work_dir.join(&epub_id).join("preview");
        if preview_dir.exists() {
            std::fs::remove_dir_all(&preview_dir).map_err(|e| e.to_string())?;
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Read the preview comparison content for epub_id.
///
/// Reads `preview/production_summary.json` (for chapter_sid and metadata),
/// `preview/source_chapter.xhtml` (original), and
/// `preview/chapters/{sid}.xhtml` (translated).
/// Returns the raw XHTML for both sides plus extrapolation metadata.
#[tauri::command]
async fn get_preview_content(epub_id: String) -> Result<serde_json::Value, String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    tokio::task::spawn_blocking(move || {
        let work_dir = db::state_db_path()
            .parent()
            .ok_or_else(|| "state_db_path has no parent".to_string())?
            .to_path_buf();
        let preview_dir = work_dir.join(&epub_id).join("preview");

        let summary_path = preview_dir.join("production_summary.json");
        if !summary_path.exists() {
            return Err("preview/production_summary.json not found".to_string());
        }
        let summary_raw = std::fs::read_to_string(&summary_path).map_err(|e| e.to_string())?;
        let summary: serde_json::Value =
            serde_json::from_str(&summary_raw).map_err(|e| e.to_string())?;

        let sid = summary["preview_chapter_sid"]
            .as_str()
            .ok_or_else(|| "preview_chapter_sid missing from summary".to_string())?
            .to_string();

        let source_path = preview_dir.join("source_chapter.xhtml");
        let original_html = std::fs::read_to_string(&source_path)
            .map_err(|e| format!("source_chapter.xhtml: {e}"))?;

        let translated_path = preview_dir.join("chapters").join(format!("{sid}.xhtml"));
        let translated_html = std::fs::read_to_string(&translated_path)
            .map_err(|e| format!("chapters/{sid}.xhtml: {e}"))?;

        Ok(serde_json::json!({
            "original_html":         original_html,
            "translated_html":       translated_html,
            "chapter_name":          summary["preview_chapter_name"],
            "chapter_sid":           sid,
            "selection_reason":      summary["preview_selection_reason"],
            "word_count":            summary["preview_word_count"],
            "preview_chapter_tokens": summary["preview_chapter_tokens"],
            "total_book_words":      summary["total_book_words"],
            "total_book_tokens":     summary["total_book_tokens"],
            "cost_usd":              summary["cost_usd"],
            "glossary_mode":         summary["glossary_mode"],
            "preview_toggles":       summary["preview_toggles"],
            // D-106 cost split: scale only translation by book/chapter ratio;
            // add one-time (glossary + voice) at 1×. Null on old summaries →
            // frontend falls back to the legacy full-cost × ratio formula.
            "translation_cost_usd":  summary["translation_cost_usd"],
            "one_time_cost_usd":     summary["one_time_cost_usd"],
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// One chapter's source and translation, for the live side-by-side view.
///
/// Deliberately NOT `get_polish_comparison`: that one spawns a fresh sidecar
/// process and returns every chapter in the book (measured at 1.4 MB on a
/// 340-page novel — 815 KB of source plus 599 KB of translation). Correct for a
/// dialog opened once on a finished book, ruinous for a view that repaints
/// while a job runs. This is a plain file read in the shape of
/// `get_preview_content`, and it costs what two `read_to_string` calls cost.
///
/// `sid` is the file stem the engine put in `job_state` (`current_chapter_sid`),
/// never one this side derived: `safe_id` is a regex plus an MD5 slice, and a
/// second implementation here would diverge the first time a chapter id
/// contains punctuation. Validated as a bare stem rather than trusted, because
/// it reaches the filesystem.
///
/// A missing side is reported, not raised. Every chapter spends time with a
/// source and no translation — that is precisely the state the live view exists
/// to show — and an `Err` there would make the normal case look like a fault.
#[tauri::command]
async fn get_live_chapter_pair(
    epub_id: String,
    sid: String,
) -> Result<serde_json::Value, String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if !is_chapter_sid(&sid) {
        return Err(format!("invalid chapter sid: {sid}"));
    }
    tokio::task::spawn_blocking(move || {
        let work_dir = db::state_db_path()
            .parent()
            .ok_or_else(|| "state_db_path has no parent".to_string())?
            .to_path_buf();
        let chapters = work_dir.join(&epub_id).join("chapters");

        let source_html = std::fs::read_to_string(
            chapters.join("source").join(format!("{sid}.xhtml")),
        )
        .ok();
        let translated_path = chapters.join(format!("{sid}.xhtml"));
        let translated_html = std::fs::read_to_string(&translated_path).ok();
        // When the file was written, so the reading panel can say "finished 2
        // min ago". Taken from the filesystem rather than from the moment the
        // frontend first noticed: a panel opened at chapter 40 would otherwise
        // report every earlier chapter as having just landed.
        let translated_mtime = std::fs::metadata(&translated_path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64());

        Ok(serde_json::json!({
            "sid":              sid,
            "source_html":      source_html,
            "translated_html":  translated_html,
            "translated_mtime": translated_mtime,
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// What a polish run did to one chapter, for the live panel.
///
/// The polish twin of `get_live_chapter_pair`, and the same economics: a plain
/// file read, no sidecar. It is cheaper still, because the file it reads holds
/// ONLY the blocks the pass changed — `_write_chapter_polish_diff`
/// (app/jobs.py) writes `{block_id, before, after}` per changed block and
/// nothing else, so a chapter where two paragraphs moved costs two paragraphs
/// rather than a chapter.
///
/// FOUR states, and telling them apart is the whole job. Presence of the
/// polished XHTML means the chapter is done; presence of the diff means the
/// pass changed something; the `.failed.json` stamp (F3) means the chapter was
/// written but its pass failed. So:
///
///   done=false                → not reached yet
///   done, no diff             → the reviewer left this chapter alone
///   done, diff                → here is what changed
///   done, failed              → written, but the pass failed on it
///
/// Collapsing the middle two would be the easy mistake and the worst one: a
/// chapter the reviewer passed over is not an empty screen, it is the answer to
/// "why is the bill under the estimate", which is a question this app already
/// answers elsewhere (`job.reviewerSoFar`, `skipped_chapter_names`).
///
/// A missing or unparseable diff is reported as "no changes", never as an
/// error — same reasoning as the live pair's missing side: the normal case must
/// not look like a fault.
#[tauri::command]
async fn get_live_polish_diff(
    epub_id: String,
    sid: String,
) -> Result<serde_json::Value, String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    if !is_chapter_sid(&sid) {
        return Err(format!("invalid chapter sid: {sid}"));
    }
    tokio::task::spawn_blocking(move || {
        let work_dir = db::state_db_path()
            .parent()
            .ok_or_else(|| "state_db_path has no parent".to_string())?
            .to_path_buf();
        Ok(read_polish_chapter_diff(
            &work_dir.join(&epub_id).join("polish_chapters"),
            &sid,
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The four-state read, split out from the command so it can be tested against
/// a real directory instead of the app's global work dir.
fn read_polish_chapter_diff(dir: &Path, sid: &str) -> serde_json::Value {
    let done = dir.join(format!("{sid}.xhtml")).exists();
    let failed = dir.join(format!("{sid}.failed.json")).exists();

    let diff: Option<serde_json::Value> =
        std::fs::read_to_string(dir.join(format!("{sid}.polish_diff.json")))
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok());

    let (chapter_name, changes) = match diff {
        Some(v) => (
            v.get("chapter_name").and_then(|n| n.as_str()).map(String::from),
            v.get("changes")
                .filter(|c| c.is_array())
                .cloned()
                .unwrap_or_else(|| serde_json::Value::Array(vec![])),
        ),
        None => (None, serde_json::Value::Array(vec![])),
    };

    serde_json::json!({
        "sid":          sid,
        "done":         done,
        "failed":       failed,
        "chapter_name": chapter_name,
        "changes":      changes,
    })
}

/// Read the two chapters produced by a polish-preview run for the before/after
/// two-column view: the pre-polish translated text and the post-polish text,
/// plus cost/metadata for full-book extrapolation.
#[tauri::command]
async fn get_polish_preview_content(epub_id: String) -> Result<serde_json::Value, String> {
    if !is_epub_id(&epub_id) {
        return Err(format!("invalid epub_id: {epub_id}"));
    }
    tokio::task::spawn_blocking(move || {
        let work_dir = db::state_db_path()
            .parent()
            .ok_or_else(|| "state_db_path has no parent".to_string())?
            .to_path_buf();
        let preview_dir = work_dir.join(&epub_id).join("polish_preview");

        let summary_path = preview_dir.join("production_summary.json");
        if !summary_path.exists() {
            return Err("polish_preview/production_summary.json not found".to_string());
        }
        let summary_raw = std::fs::read_to_string(&summary_path).map_err(|e| e.to_string())?;
        let summary: serde_json::Value =
            serde_json::from_str(&summary_raw).map_err(|e| e.to_string())?;

        let sid = summary["preview_chapter_sid"]
            .as_str()
            .ok_or_else(|| "preview_chapter_sid missing from summary".to_string())?
            .to_string();

        let translated_path = preview_dir.join("translated_chapter.xhtml");
        let translated_html = std::fs::read_to_string(&translated_path)
            .map_err(|e| format!("translated_chapter.xhtml: {e}"))?;

        let polished_path = preview_dir.join(format!("{sid}.xhtml"));
        let polished_html = std::fs::read_to_string(&polished_path)
            .map_err(|e| format!("{sid}.xhtml: {e}"))?;

        Ok(serde_json::json!({
            "translated_html":       translated_html,
            "polished_html":         polished_html,
            "chapter_name":          summary["preview_chapter_name"],
            "chapter_sid":           sid,
            "selection_reason":      summary["preview_selection_reason"],
            "word_count":            summary["preview_word_count"],
            "preview_chapter_tokens": summary["preview_chapter_tokens"],
            "total_book_words":      summary["total_book_words"],
            "total_book_tokens":     summary["total_book_tokens"],
            "cost_usd":              summary["cost_usd"],
            // Polish has no one-time leg — full extrapolation is per-chapter
            // cost × book/chapter ratio. Split fields let the shared cost panel
            // (D-106) reuse the same math: one_time = 0, per-chapter = full.
            "translation_cost_usd":  summary["translation_cost_usd"],
            "one_time_cost_usd":     summary["one_time_cost_usd"],
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

// ── Polish commands ────────────────────────────────────────────────────────────

/// Scan the work-dir for books that are eligible for standalone polish.
///
/// A book qualifies when all three artifacts exist:
///   - `source.epub`       — the original source-language EPUB
///   - `chapters/*.xhtml`  — translated chapters from a completed translate job
///   - `glossary.json`     — translate-pass glossary used by the polish prompt
///
/// Returns entries sorted newest-first by `uploaded_at` (ISO string), with
/// mtime fallback for books uploaded before the field was introduced.
#[tauri::command]
async fn get_polishable_books() -> Result<Vec<PolishableBook>, String> {
    let work_dir = db::state_db_path()
        .parent()
        .ok_or_else(|| "state_db_path has no parent directory".to_string())?
        .to_path_buf();
    tokio::task::spawn_blocking(move || scan_polishable_books(&work_dir))
        .await
        .map_err(|e| e.to_string())?
}

/// Spawn the sidecar (once per app session) and submit a standalone polish job.
///
/// Polish operates on existing translate-job artifacts — no file upload.
/// Returns the `job_id` UUID for progress tracking via `subscribe_progress`.
/// `output_path` is required — shown in the save dialog before submission.
#[tauri::command]
async fn start_polish(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    epub_id: String,
    target_language: String,
    model: String,
    intensity: String,
    custom_instructions: String,
    output_path: Option<String>,
    critic_model: Option<String>,
    critic_disable: Option<bool>,
    critic_guidance_only: Option<bool>,
    include_analysis: Option<bool>,
    force_fresh: Option<bool>,
    polish_temperature: Option<f64>,
    deepseek_thinking: Option<String>,
    openai_reasoning: Option<String>,
    anthropic_thinking: Option<String>,
    gemini_thinking: Option<String>,
    include_colophon: Option<bool>,
    chapter_concurrency: Option<u32>,
    cost_estimate_usd: Option<f64>,
) -> Result<String, String> {
    let job_id = Uuid::new_v4().to_string();
    let output_path = validate_optional_output_path(output_path)?;
    {
        let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
        if guard.respawning {
            return Err(sidecar::RESPAWN_IN_PROGRESS_ERR.to_string());
        }
        if guard.child.is_none() {
            guard.child = Some(spawn_sidecar(&app, state.inner.clone(), guard.terminated.clone())?);
        }
        let child = guard.child.as_mut().unwrap();
        write_stdin_command(
            child,
            &SidecarCommand::StartPolish {
                job_id: job_id.clone(),
                epub_id,
                target_language,
                model,
                intensity,
                custom_instructions,
                output_path,
                critic_model,
                critic_disable,
                critic_guidance_only,
                include_analysis,
                force_fresh,
                polish_temperature,
                deepseek_thinking,
                openai_reasoning,
                anthropic_thinking,
                gemini_thinking,
                include_colophon,
                chapter_concurrency,
                cost_estimate_usd,
            },
        )?;
    }
    Ok(job_id)
}

/// Spawn the sidecar and submit a one-chapter polish PREVIEW job.
///
/// Operates on an already-translated book (source.epub + chapters/) — no upload.
/// Polishes one representative chapter (no critic) and writes the translated +
/// polished text under <epub_id>/polish_preview/ for the before/after view.
/// Returns the `job_id` UUID for progress tracking.
#[tauri::command]
async fn start_polish_preview(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    epub_id: String,
    target_language: String,
    model: String,
    intensity: String,
    custom_instructions: String,
    polish_temperature: Option<f64>,
    deepseek_thinking: Option<String>,
    openai_reasoning: Option<String>,
    anthropic_thinking: Option<String>,
    gemini_thinking: Option<String>,
) -> Result<String, String> {
    let job_id = Uuid::new_v4().to_string();
    {
        let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
        if guard.respawning {
            return Err(sidecar::RESPAWN_IN_PROGRESS_ERR.to_string());
        }
        if guard.child.is_none() {
            guard.child = Some(spawn_sidecar(&app, state.inner.clone(), guard.terminated.clone())?);
        }
        let child = guard.child.as_mut().unwrap();
        write_stdin_command(
            child,
            &SidecarCommand::StartPolishPreview {
                job_id: job_id.clone(),
                epub_id,
                target_language,
                model,
                intensity,
                custom_instructions,
                polish_temperature,
                deepseek_thinking,
                openai_reasoning,
                anthropic_thinking,
                gemini_thinking,
            },
        )?;
    }
    Ok(job_id)
}

/// Spawn the sidecar (once per app session) and submit a batch polish job.
///
/// Mirrors `start_polish` but dispatches to `polish_book_batch_job` (Anthropic
/// Messages-Batches API) and returns immediately.  Finalization is driven by the
/// sidecar's `_poll_loop`.  `output_path` is required — the save dialog must be
/// shown before submit since the user may not be present at finalization.
#[tauri::command]
async fn start_polish_batch(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    epub_id: String,
    target_language: String,
    model: String,
    intensity: String,
    custom_instructions: String,
    output_path: String,
    critic_model: Option<String>,
    critic_disable: Option<bool>,
    critic_guidance_only: Option<bool>,
    include_analysis: Option<bool>,
    force_fresh: Option<bool>,
    polish_temperature: Option<f64>,
    deepseek_thinking: Option<String>,
    openai_reasoning: Option<String>,
    anthropic_thinking: Option<String>,
    gemini_thinking: Option<String>,
    include_colophon: Option<bool>,
    cost_estimate_usd: Option<f64>,
) -> Result<String, String> {
    let job_id = Uuid::new_v4().to_string();
    let output_path = validate_output_path(&output_path)?
        .to_string_lossy()
        .into_owned();
    {
        let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
        if guard.respawning {
            return Err(sidecar::RESPAWN_IN_PROGRESS_ERR.to_string());
        }
        if guard.child.is_none() {
            guard.child = Some(spawn_sidecar(&app, state.inner.clone(), guard.terminated.clone())?);
        }
        let child = guard.child.as_mut().unwrap();
        write_stdin_command(
            child,
            &SidecarCommand::StartPolishBatch {
                job_id: job_id.clone(),
                epub_id,
                target_language,
                model,
                intensity,
                custom_instructions,
                output_path,
                critic_model,
                critic_disable,
                critic_guidance_only,
                include_analysis,
                force_fresh,
                polish_temperature,
                deepseek_thinking,
                openai_reasoning,
                anthropic_thinking,
                gemini_thinking,
                include_colophon,
                cost_estimate_usd,
            },
        )?;
    }
    Ok(job_id)
}

// ── API key commands ────────────────────────────────────────────────────────────

/// Structured response from `save_key` — tells the frontend which branch was taken.
#[derive(Debug, Serialize)]
pub struct SaveKeyResult {
    pub saved:       bool,
    pub restarted:   bool,
    pub job_running: bool,
}

/// Download the in-app news feed and return the items this build should show.
///
/// One-way and read-only: an unauthenticated GET of a static file. Nothing
/// about the user is sent — the provider and version filters are applied
/// locally, after the download (see `news.rs`). Never fails the caller: an
/// unreachable server falls back to the on-disk cache, and no cache to an
/// empty list.
#[tauri::command]
async fn fetch_news(app: tauri::AppHandle) -> news::NewsResult {
    let version = app.package_info().version.to_string();
    let providers = keyed_providers().await;
    news::fetch(&version, &providers).await
}

/// The providers' own status, for the providers this user has keys for.
///
/// Sibling of `fetch_news` and deliberately shaped like it: the key list is
/// derived HERE, in Rust, from the key store — never sent anywhere — and the
/// whole file is downloaded before anything is filtered out of it. Called from
/// the same launch window as the news fetch and the update check, so it adds
/// no new observable timing (docs/PROVIDER_STATUS_INVESTIGATION.md §0e).
#[tauri::command]
async fn fetch_provider_status(app: tauri::AppHandle) -> provider_status::StatusResult {
    let version = app.package_info().version.to_string();
    let providers = keyed_providers().await;
    provider_status::fetch(&version, &providers).await
}

/// Provider accounts with a key set. One reader for both feeds, so they can
/// never disagree about what "the user uses this provider" means.
async fn keyed_providers() -> Vec<String> {
    tokio::task::spawn_blocking(keychain::get_key_statuses)
        .await
        .map(|m| {
            // An unreadable store yields an empty `statuses` map, so this comes
            // back empty too — "we cannot tell", reported as no providers
            // rather than as a guess. Non-destructive either way (D-586).
            m.statuses
                .into_iter()
                .filter(|(_, is_set)| *is_set)
                .map(|(account, _)| account)
                .collect()
        })
        .unwrap_or_default()
}

/// Return `{ provider_account → is_set }` for all providers, plus the reason
/// the key store could not be read when that is the answer — see
/// `keychain::KeyStatuses`, and D-586 for why those are not the same thing.
/// Runs on a blocking thread — key-file I/O must not block the async executor.
#[tauri::command]
async fn get_key_statuses() -> Result<keychain::KeyStatuses, String> {
    tokio::task::spawn_blocking(keychain::get_key_statuses)
        .await
        .map_err(|e| e.to_string())
}

/// Write `key` to the API key store for `provider`, then conditionally restart
/// the sidecar so the new key takes effect without an app restart.
///
/// Branches:
/// - Sidecar not yet spawned  → `{ saved, restarted:false, job_running:false }`.
///   Next `start_translation` will inject the key at spawn time.
/// - Job currently running    → `{ saved, restarted:false, job_running:true }`.
///   Key takes effect after the running job completes and the sidecar is next
///   restarted.
/// - Sidecar idle             → graceful restart → `{ saved, restarted:true, … }`.
#[tauri::command]
async fn save_key(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    provider: String,
    key: String,
) -> Result<SaveKeyResult, String> {
    // 1. Write to api_keys.json (blocking I/O — must not run on the async executor).
    let is_gemini = provider == "gemini";
    let probe_key = if is_gemini { Some(key.clone()) } else { None };
    tokio::task::spawn_blocking(move || keychain::save_key(&provider, &key))
        .await
        .map_err(|e| e.to_string())??;

    // 1b. Learn which Google tier this key is on, so the UI can stop offering
    // what the plan cannot run (Batch, Gemini Pro, Gemini 3.6 Flash — see
    // docs/GEMINI_FREE_TIER_CACHE_INVESTIGATION.md §13-14). One ~1s request.
    // Deliberately best-effort and never fatal: a failed probe clears the flag
    // back to "unknown", which restores today's behaviour of offering
    // everything. Awaited rather than detached so the settings screen reflects
    // it the moment the save returns — the sidecar restart below costs more.
    if let Some(k) = probe_key {
        let tier = keychain::probe_gemini_tier(&k).await;
        let _ = tokio::task::spawn_blocking(move || keychain::set_gemini_tier(tier)).await;
    }

    // 2. Check whether the sidecar is alive at all.
    let child_alive = state.inner.lock().map_err(|e| e.to_string())?.child.is_some();
    if !child_alive {
        return Ok(SaveKeyResult { saved: true, restarted: false, job_running: false });
    }

    // 3. Check whether a translation job is currently running.
    let db_path = db::state_db_path();
    let running = tokio::task::spawn_blocking(move || db::is_job_running(&db_path))
        .await
        .map_err(|e| e.to_string())?;
    if running {
        return Ok(SaveKeyResult { saved: true, restarted: false, job_running: true });
    }

    // 4. Sidecar is idle — restart it so the new key is injected at next spawn.
    respawn_sidecar(&app, &state).await?;
    Ok(SaveKeyResult { saved: true, restarted: true, job_running: false })
}

/// Delete the key-store entry for `provider` (idempotent — Ok if already absent).
#[tauri::command]
async fn clear_key(provider: String) -> Result<(), String> {
    tokio::task::spawn_blocking(move || keychain::clear_key(&provider))
        .await
        .map_err(|e| e.to_string())?
}

/// Validate `key` against the provider's live API (minimal request, 10 s timeout).
/// Returns Ok(()) on success, Err("Invalid key") on 401/403, Err("Network error: …") otherwise.
#[tauri::command]
async fn test_key(provider: String, key: String) -> Result<(), String> {
    keychain::test_key(&provider, &key).await
}

/// Which Google plan the stored key is on: "free", "paid", or null when unknown.
///
/// Not a secret — this is the one thing about a key the webview may see beyond
/// "is it set" (contrast `keychain::get_key`, which must never be exposed).
/// Null means "make no assumption": every caller must fall back to offering
/// everything, because wrongly claiming "free" would hide models a paying user
/// is entitled to.
#[tauri::command]
async fn get_gemini_tier() -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(keychain::get_gemini_tier)
        .await
        .map_err(|e| e.to_string())
}

/// Same, but probe when the answer is missing or could have rotted. Called once
/// per app start.
///
/// Without this the whole feature is inert for everyone who already had a key:
/// `save_key` is the only other place that probes, and an existing user has no
/// reason to re-save. Verified on a real install — the field was simply absent.
///
/// Re-probes a stored **"free"** every start, and that asymmetry is the point.
/// "free" is the only value whose staleness *hides* something: the user adds
/// billing, and a cached "free" would keep Batch and half the Gemini models
/// switched off for a plan they now pay for — exactly the rot that made an
/// ask-the-user setting the wrong design. Re-probing costs nothing on a free
/// key. A stale "paid" is left alone: it errs toward offering too much, which
/// degrades to the pre-feature behaviour rather than to a hidden capability.
#[tauri::command]
async fn ensure_gemini_tier() -> Result<Option<String>, String> {
    let stored = tokio::task::spawn_blocking(keychain::get_gemini_tier)
        .await
        .map_err(|e| e.to_string())?;
    if stored.as_deref() == Some(keychain::TIER_PAID) {
        return Ok(stored);
    }

    let key = tokio::task::spawn_blocking(|| keychain::get_key("gemini"))
        .await
        .map_err(|e| e.to_string())?;
    let Some(key) = key.filter(|k| !k.is_empty()) else {
        // No key: drop any stale verdict so a different key starts clean.
        let _ = tokio::task::spawn_blocking(|| keychain::set_gemini_tier(None)).await;
        return Ok(None);
    };

    let tier = keychain::probe_gemini_tier(&key).await;
    let _ = tokio::task::spawn_blocking(move || keychain::set_gemini_tier(tier)).await;
    Ok(tier.map(str::to_string))
}

/// How much money is left on a provider's stored key.
///
/// `Ok(None)` covers every "we cannot say": no key saved, a provider that does
/// not expose a balance to a plain inference key (four of six do not — see
/// docs/ACCOUNT_STATUS_INVESTIGATION.md), or any failure reaching the one that
/// does. Deliberately not an `Err`: an absent balance is information the UI
/// omits, never an error it reports. Nothing here is billed.
#[tauri::command]
async fn get_account_balance(
    provider: String,
) -> Result<Option<keychain::AccountBalance>, String> {
    let p = provider.clone();
    let key = tokio::task::spawn_blocking(move || keychain::get_key(&p))
        .await
        .map_err(|e| e.to_string())?;
    let Some(key) = key.filter(|k| !k.is_empty()) else {
        return Ok(None);
    };
    Ok(keychain::fetch_balance(&provider, &key).await)
}

// ── Manual account balance ────────────────────────────────────────────────
//
// Four of six providers will not tell an inference key what is left on the
// account (measured: docs/ACCOUNT_STATUS_INVESTIGATION.md §3.1). For those the
// user types the number in — and the number would be stale the moment it was
// entered, so Libyx subtracts what IT has spent since, from its own job rows.
//
// The subtraction is the whole point. A bare "you said $20 three weeks ago" is
// barely worth showing; "$20 on Aug 10, Libyx has spent $3.40 since, so ~$16.60
// if nothing else used this key" is. The caveat in that sentence is load-bearing
// and the UI states it: Libyx can only see its own spending.
//
// Stored in ui_prefs.json (numeric, atomic) rather than api_keys.json: a
// balance is not a secret, and that file's reader filters to string values.

/// Providers that cannot report a balance and therefore accept a manual one.
/// The complement of `keychain::fetch_balance`'s arms — pinned by
/// tests/test_manual_balance_providers.py so the two cannot both claim a
/// provider, or both disown one.
const MANUAL_BALANCE_PROVIDERS: &[&str] = &["anthropic", "openai", "gemini", "mistral"];

fn manual_balance_key(provider: &str) -> String {
    format!("balance.manual.{provider}")
}

/// Translate a keychain ACCOUNT name into the name `db::provider_from_model`
/// answers with.
///
/// They differ for exactly one provider and always have: Google's key is stored
/// under "gemini" (D-011 keeps the storage name frozen) while model ids resolve
/// to "google". Without this, a Google manual balance would match zero spend
/// and sit at its entered value forever — the failure looks like "the feature
/// works, Libyx just never spends anything", which is the worst kind.
fn account_to_model_provider(account: &str) -> &str {
    match account {
        "gemini" => "google",
        other => other,
    }
}

#[derive(serde::Serialize)]
pub struct ManualBalance {
    pub provider: String,
    /// What the user typed, in USD.
    pub amount: f64,
    /// When they typed it (Unix seconds) — without this the figure cannot age.
    pub entered_at: f64,
    /// What Libyx has spent on this provider since `entered_at`.
    pub spent_since: f64,
    /// `amount - spent_since`, floored at 0. An estimate, not a statement.
    pub remaining: f64,
    /// Completed jobs that fed `spent_since`.
    pub counted_jobs: u32,
    /// Completed jobs in the window Libyx could not attribute (no model or no
    /// price). Surfaced so a gap is visible rather than silently absorbed.
    pub unattributed_jobs: u32,
}

/// The manual balance for `provider`, aged by Libyx's own spend since entry.
///
/// `Ok(None)` when nothing has been entered, or when `provider` is one of the
/// two that report automatically — asking for a manual figure there would
/// invite a second, worse source of truth for the same number.
#[tauri::command]
async fn get_manual_balance(provider: String) -> Result<Option<ManualBalance>, String> {
    if !MANUAL_BALANCE_PROVIDERS.contains(&provider.as_str()) {
        return Ok(None);
    }
    let key = manual_balance_key(&provider);
    let amount = tokio::task::spawn_blocking({
        let key = key.clone();
        move || ui_prefs::get_num(&key, f64::NAN)
    })
    .await
    .map_err(|e| e.to_string())?;
    if !amount.is_finite() {
        return Ok(None);
    }
    let entered_at = tokio::task::spawn_blocking({
        let key = format!("{key}.at");
        move || ui_prefs::get_num(&key, 0.0)
    })
    .await
    .map_err(|e| e.to_string())?;

    let p = account_to_model_provider(&provider).to_string();
    let (spent, counted, unattributed) = tokio::task::spawn_blocking(move || {
        db::spend_since(&db::state_db_path(), &p, entered_at)
    })
    .await
    .map_err(|e| e.to_string())?;

    Ok(Some(ManualBalance {
        provider,
        amount,
        entered_at,
        spent_since: spent,
        // Floored: a negative balance is not information the user can act on,
        // and the likeliest cause is spending Libyx cannot see rather than a
        // provider extending credit.
        remaining: (amount - spent).max(0.0),
        counted_jobs: counted,
        unattributed_jobs: unattributed,
    }))
}

/// Record a manual balance, stamped with now. A negative amount is refused; an
/// empty/NaN amount clears the entry.
#[tauri::command]
async fn set_manual_balance(provider: String, amount: Option<f64>) -> Result<(), String> {
    if !MANUAL_BALANCE_PROVIDERS.contains(&provider.as_str()) {
        return Err(format!("{provider} reports its own balance"));
    }
    let key = manual_balance_key(&provider);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_secs_f64();
    match amount {
        Some(v) if v.is_finite() && v >= 0.0 => {
            tokio::task::spawn_blocking(move || {
                ui_prefs::set_num(&key, v)?;
                ui_prefs::set_num(&format!("{key}.at"), now)
            })
            .await
            .map_err(|e| e.to_string())?
        }
        Some(_) => Err("a balance cannot be negative".to_string()),
        None => tokio::task::spawn_blocking(move || {
            ui_prefs::clear_num(&key)?;
            ui_prefs::clear_num(&format!("{key}.at"))
        })
        .await
        .map_err(|e| e.to_string())?,
    }
}

// ── Custom OpenAI-compatible endpoint ─────────────────────────────────────────

/// Read the saved custom endpoint (address + mode). Empty strings when unset.
#[tauri::command]
async fn get_custom_endpoint() -> Result<keychain::CustomEndpointConfig, String> {
    tokio::task::spawn_blocking(keychain::get_custom_endpoint)
        .await
        .map_err(|e| e.to_string())
}

/// Save the custom endpoint's address and mode, then restart an idle sidecar so
/// the change takes effect without an app restart.
///
/// Mirrors `save_key`'s branches exactly, and for the same reason: the sidecar
/// reads this config from its environment, which is fixed at spawn time. An
/// empty `base_url` removes the endpoint (and its key).
#[tauri::command]
async fn save_custom_endpoint(
    app: tauri::AppHandle,
    state: State<'_, SidecarState>,
    base_url: String,
    mode: String,
    // Optional so a caller that sends only address and mode still saves; absent
    // means "the mode's default" (D-690).
    timeout_s: Option<String>,
    parallel: Option<String>,
    max_blocks: Option<String>,
    retries: Option<String>,
    min_wait_s: Option<String>,
    stream: Option<String>,
    // D-697.
    max_tokens: Option<String>,
    reasoning: Option<String>,
) -> Result<SaveKeyResult, String> {
    tokio::task::spawn_blocking(move || keychain::save_custom_endpoint(
        &base_url, &mode,
        keychain::CustomOverrides {
            timeout_s: timeout_s.as_deref().unwrap_or(""),
            parallel: parallel.as_deref().unwrap_or(""),
            max_blocks: max_blocks.as_deref().unwrap_or(""),
            retries: retries.as_deref().unwrap_or(""),
            min_wait_s: min_wait_s.as_deref().unwrap_or(""),
            stream: stream.as_deref().unwrap_or(""),
            max_tokens: max_tokens.as_deref().unwrap_or(""),
            reasoning: reasoning.as_deref().unwrap_or(""),
        },
    ))
        .await
        .map_err(|e| e.to_string())??;

    let child_alive = state.inner.lock().map_err(|e| e.to_string())?.child.is_some();
    if !child_alive {
        return Ok(SaveKeyResult { saved: true, restarted: false, job_running: false });
    }
    let db_path = db::state_db_path();
    let running = tokio::task::spawn_blocking(move || db::is_job_running(&db_path))
        .await
        .map_err(|e| e.to_string())?;
    if running {
        return Ok(SaveKeyResult { saved: true, restarted: false, job_running: true });
    }
    respawn_sidecar(&app, &state).await?;
    Ok(SaveKeyResult { saved: true, restarted: true, job_running: false })
}

/// Are these two addresses the same endpoint?
///
/// Trailing slash and case only — deliberately not a URL parse. The saved value
/// has already been through `normalize_base_url`, and the field being tested is
/// one the user is still typing; anything cleverer here would start accepting
/// pairs that merely resemble each other, which is the opposite of the point.
fn same_endpoint(saved: &str, given: &str) -> bool {
    let tidy = |s: &str| s.trim().trim_end_matches('/').to_ascii_lowercase();
    !tidy(saved).is_empty() && tidy(saved) == tidy(given)
}

/// Probe a custom endpoint and return the model ids it advertises.
///
/// Takes the address and key as arguments rather than reading the saved ones so
/// the user can test before committing — which is the only order that makes
/// sense for a field they are still typing.
#[tauri::command]
async fn test_custom_endpoint(base_url: String, api_key: String) -> Result<Vec<String>, String> {
    // An empty field means "use what is stored", not "send no key". The
    // settings card never repopulates a key field, so Test on an already-saved
    // cloud endpoint would otherwise send no Authorization header and report
    // "The server rejected the API key" about a key that is perfectly fine.
    // For a local server there is simply nothing stored, so this stays a no-op
    // and the request goes out unauthenticated as before.
    let effective = if api_key.is_empty() {
        // Only for the endpoint it was saved against. The convenience is real
        // — the settings card never repopulates a key field, so Test on a
        // saved cloud endpoint would otherwise report a rejection about a key
        // that is fine — but the address is a caller argument, and until
        // session 359 that made this command a way to post the user's stored
        // key to any host that asked (F3). Typing the key in still works for a
        // new address, which is the case where the user has it to hand anyway.
        let saved = keychain::get_custom_endpoint().base_url;
        if saved.trim().is_empty() || !same_endpoint(&saved, &base_url) {
            return Err(
                "Enter the API key to test a different address — the saved key \
                 is only ever sent to the endpoint it was saved for."
                    .to_string(),
            );
        }
        keychain::get_key("custom").unwrap_or_default()
    } else {
        api_key
    };
    keychain::test_custom_endpoint(&base_url, &effective).await
}

/// Read a durable UI flag (e.g. "libraryIntroSeen"). Absent → false.
///
/// Backs one-shot UI state that must survive a restart. WebView2 localStorage is
/// unreliable for this on Windows (an unclean exit drops its most-recent writes),
/// so the authoritative copy lives in `ui_flags.json`. See
/// `docs/WINDOWS_EXIT_LOCALSTORAGE_INVESTIGATION.md`.
#[tauri::command]
fn ui_flag_get(name: String) -> bool {
    ui_flags::get(&name)
}

/// Set a durable UI flag and persist it atomically.
#[tauri::command]
fn ui_flag_set(name: String, value: bool) -> Result<(), String> {
    ui_flags::set(&name, value)
}

/// Read a durable numeric UI preference (e.g. a dragged pane width). Absent →
/// the caller's own `fallback`, so the default lives with the layout that means
/// it rather than here.
#[tauri::command]
fn ui_pref_get_num(name: String, fallback: f64) -> f64 {
    ui_prefs::get_num(&name, fallback)
}

/// Set a durable numeric UI preference and persist it atomically.
#[tauri::command]
fn ui_pref_set_num(name: String, value: f64) -> Result<(), String> {
    ui_prefs::set_num(&name, value)
}

// ── Startup-resume helper ──────────────────────────────────────────────────────

/// Work at a provider that a reopened app has to bring the sidecar up for.
#[derive(Debug, PartialEq)]
struct ResumableWork {
    /// "batch" | "glossary chain" — names the queue in the boot log, which is
    /// the only place this is visible.
    kind: &'static str,
    epub_id: String,
}

/// Whether anything is queued at a provider that the sidecar must pick up.
///
/// Called by the `setup()` hook to decide whether to spawn the sidecar at boot.
/// Extracted as a free function so the predicate logic can be tested without a
/// live Tauri `App` instance.
///
/// **Both queues, and that is the fix.** This asked `batch_state` only, so a
/// glossary chain — which lives in its own table (`glossary_batch_state`), with
/// its own active statuses and its own reader right beside `get_active_batch` —
/// brought nothing up. The sidecar's own `resume_glossary_batches` exists
/// precisely for that case and says why ("those results are paid for and sitting
/// at the provider, so a restart that could not find them again would be
/// throwing the money away"), but it runs *inside* the sidecar: nothing started
/// it. Reopening the app with only a chain in flight froze the chain until the
/// user happened to start some other job — while the frontend, which does read
/// `get_active_glossary_chain` at boot, restored the chain screen and showed a
/// run that nothing was running.
///
/// A batch wins when both are present, for no deeper reason than that it was
/// here first; the sidecar sweeps both queues once it is up, so the choice only
/// picks the word in the log line.
///
/// Returns `None` when the DB does not exist yet (fresh install), when neither
/// queue holds anything, or when either query fails for any reason — a missing or
/// corrupt DB must not crash boot.
fn startup_resume_work(db_path: &Path) -> Option<ResumableWork> {
    if let Some(b) = db::get_active_batch(db_path).ok().flatten() {
        return Some(ResumableWork { kind: "batch", epub_id: b.epub_id });
    }
    if let Some(c) = db::get_active_glossary_chain(db_path).ok().flatten() {
        return Some(ResumableWork { kind: "glossary chain", epub_id: c.epub_id });
    }
    // Nothing is queued at a provider — but a row may still CLAIM to be running,
    // which at startup always means a run the app took down with it. Spawning
    // the sidecar is what runs its start sweep ('running' → 'interrupted'), and
    // that sweep is the only thing that makes the interrupted-job banner and the
    // Library's resume action reachable. Without this the sidecar had no reason
    // to start, the row stayed 'running', and a realtime translate stopped by
    // quitting the app was resumable from nowhere — see get_stale_running_job.
    db::get_stale_running_job(db_path)
        .ok()
        .flatten()
        .map(|epub_id| ResumableWork { kind: "interrupted run", epub_id })
}

/// The quit prompt's wording, pushed from the webview.
///
/// The dialog has to be raised from Rust — `ExitRequested` is the only place
/// Cmd+Q can be caught, and by then the webview has no say. But every string in
/// this app is translated into 42 languages and the catalogue lives in the
/// frontend, so the frontend hands the four strings over at boot (and again on
/// a language change) rather than Rust shipping an English literal it cannot
/// localize. Unset — an old frontend, or a quit inside the first moments of
/// boot — falls back to English, which is the same wording the catalogue's own
/// `en` entry carries. The app is never unquittable either way: the fallback
/// dialog still has both buttons.
#[derive(Default)]
struct QuitPromptState {
    strings: Mutex<Option<QuitPromptStrings>>,
}

#[derive(Clone, serde::Deserialize)]
struct QuitPromptStrings {
    title: String,
    body: String,
    quit: String,
    cancel: String,
}

impl QuitPromptStrings {
    fn fallback() -> Self {
        Self {
            title: "Work is still in progress".into(),
            body: "Libyx is still working on at least one book. Quitting now stops \
                   that work. Chapters already finished are kept — you can resume \
                   from the Library."
                .into(),
            quit: "Quit anyway".into(),
            cancel: "Keep running".into(),
        }
    }
}

/// Hand the quit prompt its wording in the user's interface language.
#[tauri::command]
fn set_quit_prompt(
    state: State<'_, QuitPromptState>,
    strings: QuitPromptStrings,
) -> Result<(), String> {
    *state.strings.lock().map_err(|e| e.to_string())? = Some(strings);
    Ok(())
}

// ── App entry point ────────────────────────────────────────────────────────────

#[cfg_attr(mobile, tauri::mobile_entry_point)]
/// Gracefully shut the whole app down: tell the sidecar to drain (so an
/// in-flight batch finalize can finish writing), wait up to 5 s for it to
/// exit, then exit(0). Shared by the Cmd+Q path (`ExitRequested`) and the
/// Windows tray "Quit" item.
fn graceful_quit(app: &tauri::AppHandle) {
    let terminated = {
        let state = app.state::<SidecarState>();
        let mut guard = state.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(child) = guard.child.as_mut() {
            write_stdin_command(child, &SidecarCommand::Shutdown).ok();
        }
        guard.terminated.clone()
    };

    let ah = app.clone();
    tauri::async_runtime::spawn(async move {
        let timed_out = tokio::time::timeout(Duration::from_secs(5), terminated.notified())
            .await
            .is_err();

        if timed_out {
            let state = ah.state::<SidecarState>();
            let mut guard = state.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(child) = guard.child.take() {
                child.kill().ok();
            }
        }

        ah.exit(0);
    });
}

/// Make the editor's spelling underlines appear without being asked for.
///
/// **Measured, session 275, on this exact build** (Tauri 2.11.1 / wry 0.55.1,
/// macOS 26.5.2). Spell checking in the compare editor was already working: the
/// Swedish dictionary is active (a correctly spelled Swedish word draws no
/// spelling menu, a misspelled one does), and right-click offers suggestions.
/// What was missing was the red underlines — and the cause was not the Tauri bug
/// the research brief predicted. WebKit's `WebContinuousSpellCheckingEnabled`
/// simply ships OFF. Ticking "Check Spelling While Typing" in the context menu
/// turned the underlines on immediately and wrote that key to the app's own
/// preference domain.
///
/// So the rescue is a default, not a feature: a spell checker nobody can see is
/// one nobody knows they have.
///
/// `registerDefaults` and NOT a plain write, deliberately. It seeds the
/// *registration domain*, which sits below every other layer — so a user who
/// turns spelling off keeps it off, because their choice lands in the app domain
/// and wins. We are changing what happens when nobody has decided, which is the
/// only thing an app should be changing on someone's behalf.
#[cfg(target_os = "macos")]
fn enable_spelling_underlines_by_default() {
    use objc2_foundation::{NSDictionary, NSNumber, NSString, NSUserDefaults};

    let key = NSString::from_str("WebContinuousSpellCheckingEnabled");
    let value = NSNumber::new_bool(true);
    let defaults = NSUserDefaults::standardUserDefaults();
    let registration = NSDictionary::from_slices(&[&*key], &[value.as_ref()]);
    unsafe { defaults.registerDefaults(&registration) };
}

#[cfg(not(target_os = "macos"))]
fn enable_spelling_underlines_by_default() {}

pub fn run() {
    enable_spelling_underlines_by_default();

    // Install panic hook before the Builder chain so even setup() panics are
    // captured. Apps launched via `open` have no attached stderr; without this,
    // startup crashes are only visible in the system crash reporter.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let log_dir = directories::BaseDirs::new()
            .map(|b| b.data_local_dir().join("Libyx"))
            .unwrap_or_else(std::env::temp_dir);
        let log_path = log_dir.join("panic.log");
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let thread = std::thread::current();
        let thread_name = thread.name().unwrap_or("<unnamed>");
        // force_capture: capture even when RUST_BACKTRACE is unset, so the
        // Windows tao exit panic (D-… / WINDOWS_EXIT_LOCALSTORAGE_INVESTIGATION)
        // logs its exact call site instead of "disabled backtrace".
        let backtrace = std::backtrace::Backtrace::force_capture();
        let entry = format!(
            "=== panic @ {ts} ===\nthread: {thread_name}\n{info}\n{backtrace}\n\n"
        );
        let _ = std::fs::create_dir_all(&log_dir);
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
        {
            use std::io::Write;
            let _ = f.write_all(entry.as_bytes());
        } else {
            eprintln!("[panic-log] {entry}");
        }
        prev_hook(info);
    }));

    tauri::Builder::default()
        // Must be the FIRST plugin registered. When the user relaunches Libyx
        // (e.g. from the desktop icon while the window is hidden to the tray),
        // this fires in the already-running instance instead of starting a new
        // process. A second instance would spawn a second Python sidecar that
        // contends for the same SQLite state DB, producing the silent
        // "database is locked" crash seen in the wild (bug report, session 126).
        // Here we just resurface the existing window; the second process exits.
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.show();
                let _ = w.unminimize();
                let _ = w.set_focus();
            }
        }))
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_notification::init())
        .manage(SidecarState::default())
        .manage(QuitPromptState::default())
        .manage(ereader_send::EreaderSendState::default())
        .setup(|app| {
            // Startup-resume: if anything is queued at a provider — a batch OR a
            // glossary chain — spawn the sidecar immediately so its poll loop and
            // its two resume sweeps (`_dispatch_startup_resume`,
            // `resume_glossary_batches`) pick it up. Failure is non-fatal — log
            // and continue; the user can relaunch.
            if let Some(work) = startup_resume_work(&db::state_db_path()) {
                let ResumableWork { kind, epub_id } = &work;
                let state = app.state::<SidecarState>();
                let handle = app.handle();
                let mut guard = match state.inner.lock() {
                    Ok(g) => g,
                    Err(e) => {
                        eprintln!("[startup-resume] mutex poisoned: {e}");
                        return Ok(());
                    }
                };
                if guard.child.is_none() {
                    match spawn_sidecar(handle, state.inner.clone(), guard.terminated.clone()) {
                        Ok(child) => {
                            guard.child = Some(child);
                            eprintln!(
                                "[startup-resume] spawned sidecar for active {kind} {epub_id}"
                            );
                        }
                        Err(e) => {
                            eprintln!("[startup-resume] sidecar spawn failed: {e}");
                        }
                    }
                }
            }

            // Windows has no Dock and no app menu, so the hidden window (see the
            // CloseRequested handler) would be unreachable and the app could never
            // be quit. A tray icon with Show + Quit is the Windows equivalent of
            // the macOS Dock entry. macOS keeps its Dock + Cmd+Q and gets no tray.
            #[cfg(target_os = "windows")]
            {
                use tauri::menu::{Menu, MenuItem};
                use tauri::tray::TrayIconBuilder;

                let show_item = MenuItem::with_id(app, "show", "Show Libyx", true, None::<&str>)?;
                let quit_item = MenuItem::with_id(app, "quit", "Quit Libyx", true, None::<&str>)?;
                let tray_menu = Menu::with_items(app, &[&show_item, &quit_item])?;

                TrayIconBuilder::new()
                    .icon(
                        app.default_window_icon()
                            .cloned()
                            .expect("bundled window icon missing"),
                    )
                    .tooltip("Libyx")
                    .menu(&tray_menu)
                    .on_menu_event(|app, event| match event.id.as_ref() {
                        "show" => {
                            if let Some(w) = app.get_webview_window("main") {
                                let _ = w.show();
                                let _ = w.unminimize();
                                let _ = w.set_focus();
                            }
                        }
                        "quit" => graceful_quit(app),
                        _ => {}
                    })
                    .build(app)?;
            }

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            third_party_licences,
            start_translation,
            start_batch_translation,
            start_glossary,
            start_preview_chapter,
            discard_preview,
            get_preview_content,
            get_live_chapter_pair,
            get_live_polish_diff,
            start_polish_preview,
            get_polish_preview_content,
            start_polish,
            start_polish_batch,
            cancel_job,
            get_job_status,
            get_batch_progress,
            get_glossary_chain_progress,
            subscribe_progress,
            get_glossary,
            get_glossary_occurrences,
            get_preview_glossary,
            save_glossary,
            get_polishable_books,
            get_finalized_batches,
            get_active_batch_job,
            get_active_glossary_chain,
            mark_batch_seen,
            get_interrupted_jobs,
            list_active_runs,
            set_quit_prompt,
            dismiss_interrupted_job,
            reveal_in_finder,
            notify_job_done,
            set_dock_progress,
            save_preview_copy,
            get_key_statuses,
            fetch_news,
            fetch_provider_status,
            save_key,
            clear_key,
            test_key,
            get_gemini_tier,
            ensure_gemini_tier,
            get_account_balance,
            get_manual_balance,
            set_manual_balance,
            get_custom_endpoint,
            save_custom_endpoint,
            test_custom_endpoint,
            ui_flag_get,
            ui_flag_set,
            ui_pref_get_num,
            ui_pref_set_num,
            ereader_send::start_ereader_send,
            ereader_send::stop_ereader_send,
            ereader_send::ereader_send_status,
            kepub_convert,
            read_epub_language,
            read_epub_stats,
            assess_epub,
            assess_book,
            convert_pdf,
            pile,
            calibre_books,
            calibre_cover,
            read_chapter_images,
            read_picture_data_url,
            fetch_article,
            get_source_preview,
            edit_source,
            structure_pass,
            resplit_book,
            export_source,
            proof_dismiss_flags,
            assess_polishable_book,
            get_polish_comparison,
            export_bilingual,
            save_chapter_edits,
            save_book_edits,
            clear_book_edits,
            count_book_edits,
            paragraph_action,
            rebuild_epub,
            get_chapter_detection,
            audit_glossary_names,
            count_glossary_occurrences,
            get_book_cover,
            delete_book,
            list_library,
            list_series_seeds,
            get_series_merge,
            get_stats,
            set_book_rating,
            clear_book_rating,
            recover_batch,
            get_book_details,
            get_critic_log,
            get_translate_prompt,
            get_polish_prompt,
            get_exchange_log,
            get_bug_report,
            get_recent_job_id,
            save_bug_report,
            toggle_devtools,
        ])
        .build(tauri::generate_context!())
        .expect("error building tauri application")
        .run(|app_handle, event| {
            match event {
                // Window close button: hide the window rather than closing it so
                // the sidecar (and _poll_loop) keep running while batch jobs are in
                // flight.  The app stays alive in the background, reachable via the
                // macOS Dock or the Windows tray icon; true quit is Cmd+Q (macOS)
                // or the tray's "Quit" item (Windows).
                tauri::RunEvent::WindowEvent {
                    event: tauri::WindowEvent::CloseRequested { api, .. },
                    ..
                } => {
                    api.prevent_close();
                    if let Some(w) = app_handle.get_webview_window("main") {
                        let _ = w.hide();
                    }
                }
                // User clicks the Dock icon while the window is hidden: re-show it.
                // `Reopen` is a macOS-exclusive RunEvent variant (Dock interaction).
                #[cfg(target_os = "macos")]
                tauri::RunEvent::Reopen { .. } => {
                    if let Some(w) = app_handle.get_webview_window("main") {
                        let _ = w.show();
                        let _ = w.set_focus();
                    }
                }
                // User-initiated quit (code=None): send shutdown to sidecar and
                // wait up to 5 s for it to drain before calling exit(0).
                // Programmatic exit via app_handle.exit(0) carries code=Some(0)
                // and is handled by the _ arm — not intercepted to avoid a loop.
                // User-initiated quit (code=None): ask first when a run would
                // die with us, then drain the sidecar. See
                // `db::running_job_lost_on_quit` for which runs those are — a
                // batch or a glossary chain is held by the provider and survives,
                // so it raises no prompt.
                //
                // Only became worth asking once a run could be left going in the
                // background: while the tabs were locked, quitting mid-run took
                // a deliberate walk past a screen that was showing the run.
                //
                // Neither string names a book or a number. Up to
                // MAX_CONCURRENT_RUNS books can be at work at once (stage 2),
                // the predicate below answers only "is any of them ours to
                // lose", and the run strip directly above the prompt already
                // lists them by name — so a count here would be a second,
                // staler copy of a fact the screen is already showing.
                tauri::RunEvent::ExitRequested { api, code: None, .. } => {
                    api.prevent_exit();
                    let at_risk = db::running_job_lost_on_quit(&db::state_db_path())
                        .ok()
                        .flatten()
                        .is_some();
                    if !at_risk {
                        graceful_quit(app_handle);
                        return;
                    }
                    let s = app_handle
                        .state::<QuitPromptState>()
                        .strings
                        .lock()
                        .ok()
                        .and_then(|g| g.clone())
                        .unwrap_or_else(QuitPromptStrings::fallback);
                    // Non-blocking, with a callback: a blocking dialog raised
                    // from inside the run-event loop is the documented way to
                    // deadlock the main thread on macOS.
                    let ah = app_handle.clone();
                    app_handle
                        .dialog()
                        .message(s.body)
                        .title(s.title)
                        .buttons(MessageDialogButtons::OkCancelCustom(s.quit, s.cancel))
                        .show(move |quit| {
                            if quit {
                                graceful_quit(&ah);
                            }
                        });
                }
                // Safety net: TAO on macOS fires applicationWillTerminate before
                // the async cleanup task above can complete. Kill the sidecar here
                // synchronously so it never leaks beyond the host process lifetime.
                tauri::RunEvent::Exit => {
                    let state = app_handle.state::<SidecarState>();
                    let mut guard = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(child) = guard.child.take() {
                        child.kill().ok();
                    }
                }
                _ => {}
            }
        });
}

// ── Unit tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::resolve_calibre_cover;

    /// A reveal of a file that is gone must say so, not look like it worked.
    ///
    /// The Library draws this button from the mere presence of an `output_path`
    /// (db.rs) — a record of where a run WROTE, not a promise the file is still
    /// there. Explorer opens the folder and selects nothing for a missing path,
    /// so without this check the frontend cannot tell the two apart, and the
    /// bare `.catch(() => {})` at every call site turned that into silence.
    #[test]
    fn a_reveal_of_a_vanished_file_is_an_error_the_frontend_can_read() {
        use super::{reveal_target_exists, REVEAL_MISSING};

        let dir = tempfile::tempdir().unwrap();
        let here = dir.path().join("Ax (Swedish).epub");
        std::fs::write(&here, b"epub").unwrap();
        assert!(reveal_target_exists(here.to_str().unwrap()).is_ok());

        let gone = dir.path().join("Shotgun (Swedish).epub");
        let err = reveal_target_exists(gone.to_str().unwrap()).unwrap_err();
        // The marker is what the frontend branches on; the path rides along for
        // the log and for the message the user sees.
        assert!(err.starts_with(REVEAL_MISSING), "{err}");
        assert!(err.contains("Shotgun"), "{err}");

        // …and a file removed after the run, which is the case users meet.
        std::fs::remove_file(&here).unwrap();
        assert!(reveal_target_exists(here.to_str().unwrap()).is_err());
    }

    /// A folder is a legitimate reveal target — `resolve_output_path` can name
    /// one, and the Send/Collect surfaces reveal directories.
    #[test]
    fn a_directory_is_not_treated_as_missing() {
        use super::reveal_target_exists;

        let dir = tempfile::tempdir().unwrap();
        assert!(reveal_target_exists(dir.path().to_str().unwrap()).is_ok());
    }

    /// The dock bar's three states (D-682). `ProgressBarStatus` has no
    /// PartialEq, hence `matches!`.
    #[test]
    fn dock_progress_maps_running_and_percent_to_a_bar() {
        use super::dock_progress_state;
        use tauri::window::ProgressBarStatus;

        // Nothing running: hidden, whatever percent came along.
        let s = dock_progress_state(false, Some(40.0));
        assert!(matches!(s.status, Some(ProgressBarStatus::None)));
        assert_eq!(s.progress, None);

        // A measured run: rounded, and clamped — a count that overshoots its
        // denominator must not ask the OS for 104 %.
        let s = dock_progress_state(true, Some(33.6));
        assert!(matches!(s.status, Some(ProgressBarStatus::Normal)));
        assert_eq!(s.progress, Some(34));
        assert_eq!(dock_progress_state(true, Some(104.0)).progress, Some(100));
        assert_eq!(dock_progress_state(true, Some(-3.0)).progress, Some(0));

        // Running with no number yet (a queued batch), or a nonsense one.
        for p in [None, Some(f64::NAN)] {
            let s = dock_progress_state(true, p);
            assert!(matches!(s.status, Some(ProgressBarStatus::Indeterminate)));
            assert_eq!(s.progress, None);
        }
    }

    /// A cover inside the library is read, and its media type comes off the
    /// extension rather than off trust.
    #[test]
    fn a_cover_inside_the_library_is_read() {
        let dir = std::env::temp_dir().join(format!("libyx-cov-{}", std::process::id()));
        let book = dir.join("An Author").join("A Title (1)");
        std::fs::create_dir_all(&book).unwrap();
        let cover = book.join("cover.jpg");
        std::fs::write(&cover, b"\xff\xd8\xff\xe0jpegish").unwrap();

        let got = resolve_calibre_cover(dir.to_str().unwrap(), cover.to_str().unwrap())
            .expect("a cover inside the library is not an error");
        let (bytes, mime) = got.expect("a cover that exists comes back");
        assert_eq!(mime, "image/jpeg");
        assert_eq!(bytes.len(), 11);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The whole security surface of the command: the webview names the path,
    /// so a path that escapes the library must be refused rather than read.
    #[test]
    fn a_cover_outside_the_library_is_refused() {
        let dir = std::env::temp_dir().join(format!("libyx-cov-out-{}", std::process::id()));
        let lib = dir.join("library");
        let outside = dir.join("elsewhere");
        std::fs::create_dir_all(&lib).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let secret = outside.join("secret.jpg");
        std::fs::write(&secret, b"not yours").unwrap();

        let got = resolve_calibre_cover(lib.to_str().unwrap(), secret.to_str().unwrap());
        assert!(got.is_err(), "a path outside the library must be refused");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An empty library path is what an un-probed frontend would send. It must
    /// come back as "no cover" and never as a read of the process's cwd.
    #[test]
    fn an_empty_library_is_not_a_cover() {
        assert_eq!(resolve_calibre_cover("", "/etc/hosts"), Ok(None));
    }

    /// A row whose file has gone (2 of 460 on the reference library) is a
    /// missing cover, not a fault.
    #[test]
    fn a_missing_file_is_not_a_fault() {
        let dir = std::env::temp_dir().join(format!("libyx-cov-gone-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ghost = dir.join("nope.jpg");
        assert_eq!(
            resolve_calibre_cover(dir.to_str().unwrap(), ghost.to_str().unwrap()),
            Ok(None)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    use super::*;
    use rusqlite::Connection;
    use tempfile::NamedTempFile;

    // ── parse_progress_ticks ───────────────────────────────────────────────
    // The PDF import's bar. Everything else about it needs a running sidecar;
    // this is the part that can be pinned without one.

    #[test]
    fn a_progress_line_becomes_a_tick() {
        let ticks = parse_progress_ticks(
            "LIBYX-PROGRESS {\"phase\":\"reading\",\"done\":7,\"total\":223}");
        assert_eq!(ticks.len(), 1);
        assert_eq!(ticks[0].phase, "reading");
        assert_eq!(ticks[0].done, 7);
        assert_eq!(ticks[0].total, 223);
    }

    #[test]
    fn the_import_chains_own_noise_is_not_a_tick() {
        // Python points fd 1 at fd 2 for the duration, so pdfminer's warnings
        // and every log line the conversion writes arrive on this same pipe.
        let ticks = parse_progress_ticks(
            "WARNING:pdfminer:Cannot set gray non-stroke color\n\
             CropBox missing from /Page, defaulting to MediaBox\n\
             {\"phase\":\"reading\",\"done\":9,\"total\":10}");
        assert!(ticks.is_empty(), "an unprefixed JSON line is somebody else's");
    }

    #[test]
    fn several_ticks_in_one_read_all_arrive() {
        // A chunk is whatever the pipe hands over, not a line.
        let ticks = parse_progress_ticks(
            "LIBYX-PROGRESS {\"phase\":\"reading\",\"done\":1,\"total\":3}\n\
             WARNING:pdfminer:something\n\
             LIBYX-PROGRESS {\"phase\":\"reading\",\"done\":2,\"total\":3}");
        assert_eq!(ticks.iter().map(|t| t.done).collect::<Vec<_>>(), vec![1, 2]);
    }

    #[test]
    fn a_half_written_tick_is_dropped_not_guessed() {
        // The cost of dropping one is a bar that does not move for one percent.
        // The cost of guessing is a bar that jumps backwards.
        let ticks = parse_progress_ticks(
            "LIBYX-PROGRESS {\"phase\":\"reading\",\"done\":4,\"tot");
        assert!(ticks.is_empty());
    }

    #[test]
    fn nothing_at_all_is_not_an_error() {
        assert!(parse_progress_ticks("").is_empty());
    }

    // ── is_picture_name ────────────────────────────────────────────────────
    // Separate from `mime_for_image` on purpose, and this is the pin for why:
    // that function answers "what type is this picture", falling back to JPEG,
    // so it cannot be asked "is this a picture at all" — every filename on earth
    // would pass. `read_picture_data_url` reads a file off the user's disk, so
    // it has to ask the second question.

    #[test]
    fn a_picture_name_is_recognised_whatever_its_case() {
        for name in ["a.png", "A.JPG", "b.jpeg", "c.Gif", "d.webp", "e.svg",
                     "f.tif", "g.tiff", "h.bmp", "i.avif"] {
            assert!(is_picture_name(name), "{name} should be a picture");
        }
    }

    #[test]
    fn everything_else_is_not_a_picture_even_though_mime_would_guess_jpeg() {
        for name in ["notes.txt", "book.epub", "a.pdf", "archive.zip", "noextension"] {
            assert!(!is_picture_name(name), "{name} must not pass as a picture");
            // …and this is the trap the two functions exist to keep apart.
            assert_eq!(mime_for_image(name), "image/jpeg");
        }
    }

    // ── is_editable_root ───────────────────────────────────────────────────
    // The gate on the only command that WRITES into a folder the frontend
    // names. It widened when the pile arrived, so both directions need pinning:
    // what it must now let through, and what it must still refuse.

    fn folder_with_source(dir: &std::path::Path) -> std::path::PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("source.epub"), b"PK\x03\x04").unwrap();
        dir.to_path_buf()
    }

    #[test]
    fn a_conversion_folder_under_temp_is_editable() {
        let d = tempfile::tempdir().unwrap();
        let root = folder_with_source(&d.path().join("libyx-pdf-abc"));
        assert!(is_editable_root(&root));
    }

    #[test]
    fn a_folder_without_a_source_is_not() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().join("empty");
        std::fs::create_dir_all(&root).unwrap();
        assert!(!is_editable_root(&root));
    }

    #[test]
    fn the_pile_is_editable_and_nothing_around_it_is() {
        let d = tempfile::tempdir().unwrap();
        // A temp dir of our own, kept well away from the fixtures, so the
        // conversion branch cannot be what answers for any of them.
        let elsewhere_temp = d.path().join("system-temp");
        std::fs::create_dir_all(&elsewhere_temp).unwrap();
        let work = d.path().join("home").join("Libyx");
        std::fs::create_dir_all(&work).unwrap();

        let cases = [
            ("a clipping", work.join("clippings").join("abc123abc123"), true),
            ("a bound book", work.join("bound").join("Reading pile"), true),
            // A DIRECT child, not a prefix match: nesting under a clipping is
            // not the pile saying yes.
            ("a folder nested inside a clipping",
             work.join("clippings").join("abc123abc123").join("nested"), false),
            // The work dir also holds every book's chapters, its glossaries and
            // the state database. Widening to the pile must not widen to those.
            ("a registered book's own folder", work.join("0123456789ab"), false),
            ("a folder of the user's own",
             d.path().join("home").join("Documents").join("a book"), false),
        ];
        let wrong: Vec<&str> = cases
            .iter()
            .filter(|(_, path, want)| {
                let root = folder_with_source(path);
                root_is_allowed(&root, &elsewhere_temp, &work) != *want
            })
            .map(|(name, _, _)| *name)
            .collect();
        assert!(wrong.is_empty(), "the gate answered wrongly for: {wrong:?}");
    }

    #[test]
    fn a_conversion_still_passes_wherever_the_temp_dir_is() {
        let d = tempfile::tempdir().unwrap();
        let temp = d.path().join("system-temp");
        let work = d.path().join("Libyx");
        let root = folder_with_source(&temp.join("libyx-pdf-abc"));
        assert!(root_is_allowed(&root, &temp, &work));
    }

    // ── read_polish_chapter_diff ───────────────────────────────────────────
    // Four states, and the panel says something different for each. Conflating
    // "the reviewer left this chapter alone" with "this chapter is not done"
    // is the failure that matters: the first is an answer (it is why a polish
    // bill lands under its estimate), the second is a blank screen.

    fn diff_dir() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    #[test]
    fn a_chapter_not_yet_polished_is_not_done() {
        let d = diff_dir();
        let v = read_polish_chapter_diff(d.path(), "c001_a1b2c3");
        assert_eq!(v["done"], false);
        assert_eq!(v["failed"], false);
        assert_eq!(v["changes"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn a_polished_chapter_with_no_diff_is_done_and_unchanged() {
        // The reviewer judged it good enough, so the pass wrote no diff file at
        // all (`if chapter_diffs:` in app/jobs.py). Done, zero changes — the
        // panel must be able to tell this from the state above.
        let d = diff_dir();
        std::fs::write(d.path().join("c001_a1b2c3.xhtml"), "<p/>").unwrap();
        let v = read_polish_chapter_diff(d.path(), "c001_a1b2c3");
        assert_eq!(v["done"], true);
        assert_eq!(v["failed"], false);
        assert_eq!(v["changes"].as_array().unwrap().len(), 0);
        assert!(v["chapter_name"].is_null());
    }

    #[test]
    fn a_polished_chapter_reports_what_changed() {
        let d = diff_dir();
        std::fs::write(d.path().join("c002_b2c3d4.xhtml"), "<p/>").unwrap();
        std::fs::write(
            d.path().join("c002_b2c3d4.polish_diff.json"),
            r#"{"chapter_id":"c002","chapter_name":"Chapter Two","change_count":2,
                "changes":[{"block_id":"b1","before":"<p>a</p>","after":"<p>A</p>"},
                           {"block_id":"b2","before":"<p>b</p>","after":"<p>B</p>"}]}"#,
        )
        .unwrap();
        let v = read_polish_chapter_diff(d.path(), "c002_b2c3d4");
        assert_eq!(v["done"], true);
        assert_eq!(v["chapter_name"], "Chapter Two");
        let ch = v["changes"].as_array().unwrap();
        assert_eq!(ch.len(), 2);
        assert_eq!(ch[0]["before"], "<p>a</p>");
        assert_eq!(ch[1]["after"], "<p>B</p>");
    }

    #[test]
    fn a_failed_pass_is_flagged_beside_the_chapter_it_wrote() {
        // F3: the polish loop writes the chapter file even on failure (it is
        // the resume marker), and stamps `.failed.json` next to it. Without
        // reading the stamp the panel would present a chapter that failed as
        // one the reviewer chose not to touch.
        let d = diff_dir();
        std::fs::write(d.path().join("c003_c3d4e5.xhtml"), "<p/>").unwrap();
        std::fs::write(d.path().join("c003_c3d4e5.failed.json"), r#"{"error":"boom"}"#).unwrap();
        let v = read_polish_chapter_diff(d.path(), "c003_c3d4e5");
        assert_eq!(v["done"], true);
        assert_eq!(v["failed"], true);
    }

    #[test]
    fn a_corrupt_diff_reads_as_no_changes_never_as_an_error() {
        // Same rule as the live pair's missing side: the normal case must not
        // look like a fault, and a half-written file caught mid-flush is a
        // normal thing for a surface that polls a running job to see.
        let d = diff_dir();
        std::fs::write(d.path().join("c004_d4e5f6.xhtml"), "<p/>").unwrap();
        std::fs::write(d.path().join("c004_d4e5f6.polish_diff.json"), "{not json").unwrap();
        let v = read_polish_chapter_diff(d.path(), "c004_d4e5f6");
        assert_eq!(v["done"], true);
        assert_eq!(v["changes"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn a_diff_whose_changes_is_not_an_array_still_yields_an_array() {
        // The frontend does `d.changes.length`. A JSON file that parses but
        // carries the wrong shape must not reach it as a non-array.
        let d = diff_dir();
        std::fs::write(d.path().join("c005_e5f6a7.xhtml"), "<p/>").unwrap();
        std::fs::write(
            d.path().join("c005_e5f6a7.polish_diff.json"),
            r#"{"chapter_name":"X","changes":"nope"}"#,
        )
        .unwrap();
        let v = read_polish_chapter_diff(d.path(), "c005_e5f6a7");
        assert!(v["changes"].is_array(), "changes must always be an array");
        assert_eq!(v["changes"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn one_chapters_files_never_answer_for_another() {
        let d = diff_dir();
        std::fs::write(d.path().join("c001_a1b2c3.xhtml"), "<p/>").unwrap();
        let v = read_polish_chapter_diff(d.path(), "c002_b2c3d4");
        assert_eq!(v["done"], false);
        assert_eq!(v["sid"], "c002_b2c3d4");
    }

    // ── is_chapter_sid ─────────────────────────────────────────────────────
    // The value reaches the filesystem, so what it rejects matters more than
    // what it accepts.

    #[test]
    fn accepts_stems_safe_id_actually_produces() {
        // sanitized prefix + "_" + 6 hex, per app/storage.py::safe_id.
        assert!(is_chapter_sid("chapter_1_9e107d"));
        assert!(is_chapter_sid("c033_a1b2c3"));
        // safe_id replaces every other character with "_", so a punctuation-
        // heavy id still lands inside the alphabet.
        assert!(is_chapter_sid("Text_ch01_xhtml_0f1e2d"));
        assert!(is_chapter_sid("a-b_C9"));
    }

    #[test]
    fn rejects_traversal_and_separators() {
        assert!(!is_chapter_sid(".."));
        assert!(!is_chapter_sid("../../etc/passwd"));
        assert!(!is_chapter_sid("..%2f..%2fsecret"));
        assert!(!is_chapter_sid("dir/stem"));
        assert!(!is_chapter_sid("dir\\stem"));
        assert!(!is_chapter_sid("/absolute"));
        assert!(!is_chapter_sid("C:stem"));
        // A dot is not in safe_id's output alphabet, which is what makes
        // rejecting it safe — and it is the character traversal is built from.
        assert!(!is_chapter_sid("stem.xhtml"));
        assert!(!is_chapter_sid("stem.."));
    }

    #[test]
    fn rejects_empty_overlong_and_non_ascii() {
        assert!(!is_chapter_sid(""));
        assert!(!is_chapter_sid(&"a".repeat(301)));
        assert!(is_chapter_sid(&"a".repeat(300)));
        // Multi-byte input must not be accepted byte-wise; a lone surrogate or
        // a composed character is not something safe_id emits.
        assert!(!is_chapter_sid("kapitel_ett_å"));
        assert!(!is_chapter_sid("chapter\u{0}_abc123"));
        assert!(!is_chapter_sid("chapter _abc123"));
    }

    fn evt(
        status: &str,
        phase: &str,
        current_chapter: i64,
        total_chapters: i64,
    ) -> ProgressEvent {
        ProgressEvent {
            job_id: "j1".into(),
            status: Some(status.into()),
            phase: Some(phase.into()),
            phase_label: None,
            phase_label_key: None,
            phase_label_params: None,
            current_chapter: Some(current_chapter),
            total_chapters: Some(total_chapters),
            error: None,
            error_key: None,
            error_params: None,
            output_path: None,
            epub_id: None,
            cost_usd: None,
            current_chapter_label: None,
            chapter_labels: None,
            chapter_sids: None,
            current_chapter_sid: None,
            skipped_indices: None,
            done_indices: None,
            omission_indices: None,
            drift_indices: None,
            wrong_language_indices: None,
            wrong_language_detail: None,
            failed_indices: None,
            rescue_active: None,
            rescue_chapters_total: None,
            rescue_blocks_total: None,
            rescue_blocks_done: None,
            rescue_failed: None,
            chapter_concurrency: None,
            rate_limit: None,
            cost_reconciliation: None,
            polish_skipped_by_critic: None,
            polish_triggered_by_critic: None,
            critic_done: None,
            critic_total: None,
            skipped_chapter_names: None,
            voice_degraded: None,
            recoverable: None,
        }
    }

    #[test]
    fn first_event_always_emitted() {
        assert!(progress_changed(None, &evt("running", "translate", 1, 10)));
    }

    #[test]
    fn identical_event_suppressed() {
        let e = evt("running", "translate", 1, 10);
        assert!(!progress_changed(Some(&e.clone()), &e));
    }

    #[test]
    fn status_change_emitted() {
        let prev = evt("running", "translate", 2, 10);
        let curr = evt("complete", "done", 2, 10);
        assert!(progress_changed(Some(&prev), &curr));
    }

    #[test]
    fn chapter_advance_emitted() {
        assert!(progress_changed(
            Some(&evt("running", "translate", 1, 10)),
            &evt("running", "translate", 2, 10),
        ));
    }

    #[test]
    fn phase_change_emitted() {
        assert!(progress_changed(
            Some(&evt("running", "glossary", 0, 0)),
            &evt("running", "translate", 0, 0),
        ));
    }

    #[test]
    fn error_appearance_emitted() {
        let mut e2 = evt("running", "translate", 1, 5);
        e2.error = Some("LLM timeout".into());
        assert!(progress_changed(Some(&evt("running", "translate", 1, 5)), &e2));
    }

    #[test]
    fn rescue_progress_advance_emitted() {
        // Reinsertion sits on the same chapter while realtime rescue grinds
        // through paragraphs — only the rescue counter moves. That must still
        // emit, otherwise the "Applying" bar would freeze.
        let prev = evt("running", "reinserting", 5, 32);
        let mut curr = evt("running", "reinserting", 5, 32);
        curr.rescue_active = Some(true);
        curr.rescue_chapters_total = Some(6);
        curr.rescue_blocks_total = Some(396);
        curr.rescue_blocks_done = Some(40);
        assert!(progress_changed(Some(&prev), &curr));

        // A further block landing (done 40 → 45), nothing else, still emits.
        let mut later = curr.clone();
        later.rescue_blocks_done = Some(45);
        assert!(progress_changed(Some(&curr), &later));
    }

    #[test]
    fn critic_review_progress_emitted() {
        // The critic phase reviews one chapter per LLM call and stays on the
        // same phase for the whole run of them — nothing else on the event
        // moves. If this list does not watch the counter, Python writes it to
        // SQLite on every completion and the frontend never hears about it,
        // which looks exactly like a broken writer.
        let prev = evt("running", "reviewing_translation", 0, 84);
        let mut curr = evt("running", "reviewing_translation", 0, 84);
        curr.critic_total = Some(84);
        curr.critic_done = Some(1);
        assert!(progress_changed(Some(&prev), &curr));

        let mut later = curr.clone();
        later.critic_done = Some(2);
        assert!(progress_changed(Some(&curr), &later));
    }

    #[test]
    fn skipped_chapter_names_arrival_emitted() {
        // Written once, at polish submit, alongside a phase that may already
        // have been reported — so the list arriving is the only difference.
        let prev = evt("running", "batch_submitted", 0, 84);
        let mut curr = evt("running", "batch_submitted", 0, 84);
        curr.skipped_chapter_names =
            Some(vec!["Copyright".into(), "Index".into()]);
        assert!(progress_changed(Some(&prev), &curr));
    }

    #[test]
    fn rate_limit_readout_emitted_and_cleared() {
        // The readout's whole job is to prove the app is alive while a
        // throttle clears — a stall is exactly when nothing else on the event
        // moves, so if this field is not on the gate it reaches SQLite and
        // stops there, and the screen stays as silent as the bug it fixes.
        let prev = evt("running", "translating", 3, 84);
        let mut curr = evt("running", "translating", 3, 84);
        curr.rate_limit = Some(serde_json::json!({
            "provider": "anthropic",
            "requests": {"remaining": 12, "limit": 1000},
            "reset_in_seconds": 34.0
        }));
        assert!(progress_changed(Some(&prev), &curr));

        // The countdown moving is itself a change — otherwise it freezes on
        // screen at whatever value it first had.
        let mut later = curr.clone();
        later.rate_limit = Some(serde_json::json!({
            "provider": "anthropic",
            "requests": {"remaining": 12, "limit": 1000},
            "reset_in_seconds": 12.0
        }));
        assert!(progress_changed(Some(&curr), &later));

        // And going away must reach the UI too, or "waiting 30 s" stays up
        // after the wait ended.
        let mut cleared = later.clone();
        cleared.rate_limit = None;
        assert!(progress_changed(Some(&later), &cleared));
    }

    #[test]
    fn every_manual_balance_account_resolves_to_a_real_model_provider() {
        // The one that matters is Google: stored as "gemini", but model ids
        // resolve to "google". Get this wrong and the balance matches zero
        // spend and never moves — which reads as "Libyx spends nothing".
        assert_eq!(super::account_to_model_provider("gemini"), "google");
        for acct in super::MANUAL_BALANCE_PROVIDERS {
            let mapped = super::account_to_model_provider(acct);
            // A representative id for each, run through the SAME function the
            // spend query uses, must land back on the mapped name.
            let probe = match *acct {
                "anthropic" => "claude-sonnet-5",
                "openai" => "gpt-5.4",
                "gemini" => "gemini/gemini-3.8-flash",
                "mistral" => "mistral/mistral-large-latest",
                other => panic!("no probe id for account {other}"),
            };
            assert_eq!(
                crate::db::provider_from_model(probe),
                mapped,
                "account {acct} maps to {mapped}, but its model ids do not"
            );
        }
    }

    #[test]
    fn manual_and_automatic_balance_providers_do_not_overlap() {
        // A provider must have exactly one source of truth for its balance.
        for acct in super::MANUAL_BALANCE_PROVIDERS {
            assert!(
                !matches!(*acct, "deepseek" | "openrouter"),
                "{acct} reports its own balance; a manual one would be a second, \
                 worse answer to the same question"
            );
        }
    }

    #[test]
    fn terminal_statuses_recognised() {
        for s in ["complete", "failed", "cancelled", "interrupted"] {
            assert!(is_terminal(Some(s)), "{s} should be terminal");
        }
        for s in ["running", "queued", "translating"] {
            assert!(!is_terminal(Some(s)), "{s} should not be terminal");
        }
        assert!(!is_terminal(None));
    }

    /// Verify that the get_glossary path construction matches the Python layout:
    /// `<work_dir>/<epub_id>/glossary.json` where work_dir = parent of state.db.
    #[test]
    fn get_glossary_path_resolves_and_reads_correctly() {
        use std::fs;
        let tmp = tempfile::tempdir().unwrap();
        let epub_id = "abc123";
        let work_dir = tmp.path();

        // Build the same path that get_glossary computes from state_db_path().parent().
        let glossary_dir = work_dir.join(epub_id);
        fs::create_dir_all(&glossary_dir).unwrap();
        let glossary_path = glossary_dir.join("glossary.json");
        let payload = r#"{"names":["Alice"],"terms":[],"voice_profile":{"tone":"dry","register":"formal","narrator_pov":"third","sentence_rhythm":"short","signature_devices":[],"period_markers":[]}}"#;
        fs::write(&glossary_path, payload).unwrap();

        // Replicate the Rust logic: state_db_path().parent() / epub_id / "glossary.json"
        let state_db = work_dir.join("state.db");
        let resolved = state_db
            .parent()
            .unwrap()
            .join(epub_id)
            .join("glossary.json");
        let content = fs::read_to_string(&resolved).unwrap();

        // Confirm JSON round-trips with voice_profile key present.
        let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
        assert!(parsed.get("voice_profile").is_some(), "voice_profile must be present");
        assert_eq!(parsed["voice_profile"]["tone"], "dry");
    }

    // ── validate_output_path: app-data-dir deny check ─────────────────────────

    #[test]
    fn validate_output_path_rejects_app_data_dir_root() {
        // The app-data-dir itself (~/Library/Application Support on macOS) is
        // a subdir of home_dir and would otherwise pass the allow-list. The
        // explicit deny check must reject it so a compromised frontend cannot
        // overwrite internal state via the output_path IPC.
        let base_dirs = match directories::BaseDirs::new() {
            Some(b) => b,
            None => return, // platform without base dirs — skip
        };
        let app_data = base_dirs.data_local_dir();
        if !app_data.exists() {
            // Some CI environments may not have the app data dir created;
            // the canonicalize-fail path is fail-open by design, so skip.
            return;
        }
        let attack_path = app_data.join("test_output.epub");
        let result = validate_output_path(&attack_path.to_string_lossy());
        assert!(result.is_err(), "expected rejection, got Ok");
        let err = result.unwrap_err();
        assert!(
            err.contains("app data directory"),
            "expected app-data-dir rejection message, got: {}",
            err
        );
    }

    #[test]
    fn validate_output_path_rejects_libyx_api_keys_target() {
        // The exact attack vector that motivated Q-09b: a malicious frontend
        // supplying the path to api_keys.json. If the Libyx subdir doesn't
        // exist yet (fresh checkout, never-run app), the parent-canonicalize
        // step rejects it first — still an error, just a different one.
        let base_dirs = match directories::BaseDirs::new() {
            Some(b) => b,
            None => return,
        };
        let libyx_keys = base_dirs.data_local_dir().join("Libyx").join("api_keys.json");
        let result = validate_output_path(&libyx_keys.to_string_lossy());
        assert!(result.is_err(), "expected rejection, got Ok");
    }

    // ── startup-resume predicate tests ────────────────────────────────────────
    //
    // These tests exercise `startup_resume_work`, the predicate used by
    // setup() to decide whether to spawn the sidecar at boot.  Actual sidecar
    // spawning cannot be unit-tested without the binary; the predicate logic
    // (the "should we spawn?" decision) is what matters here.

    fn make_temp_batch_db_for_startup() -> (NamedTempFile, Connection) {
        let f = NamedTempFile::new().unwrap();
        let conn = Connection::open(f.path()).unwrap();
        conn.execute_batch(
            "CREATE TABLE batch_state (
                epub_id      TEXT PRIMARY KEY,
                job_id       TEXT,
                status       TEXT,
                kind         TEXT,
                provider     TEXT,
                output_path  TEXT,
                submitted_at REAL,
                updated_at   REAL NOT NULL
            );
            CREATE TABLE glossary_batch_state (
                epub_id      TEXT PRIMARY KEY,
                job_id       TEXT,
                status       TEXT,
                stage        TEXT,
                provider     TEXT,
                submitted_at REAL,
                updated_at   REAL NOT NULL
            )",
        )
        .unwrap();
        (f, conn)
    }

    #[test]
    fn startup_resume_returns_epub_id_when_polling_batch_present() {
        let (f, conn) = make_temp_batch_db_for_startup();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, updated_at)
             VALUES ('epub-poll', 'polling', 1.0)",
            [],
        )
        .unwrap();
        let result = startup_resume_work(f.path());
        assert_eq!(
            result,
            Some(ResumableWork { kind: "batch", epub_id: "epub-poll".into() }),
            "setup hook should find a polling batch and return its epub_id"
        );
    }

    #[test]
    fn startup_resume_returns_none_when_only_terminal_rows_exist() {
        let (f, conn) = make_temp_batch_db_for_startup();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, updated_at)
             VALUES ('epub-fin', 'finalized', 1.0)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, updated_at)
             VALUES ('epub-can', 'cancelled', 1.0)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO glossary_batch_state (epub_id, job_id, status, updated_at)
             VALUES ('gloss-done', 'jg', 'collected', 1.0)",
            [],
        )
        .unwrap();
        let result = startup_resume_work(f.path());
        assert!(
            result.is_none(),
            "setup hook must not spawn for terminal rows; got {result:?}"
        );
    }

    // ── The no-row give-up (D-591) ────────────────────────────────────────

    /// A dead engine is reported at once, not after a fixed wait.
    #[test]
    fn no_row_gives_up_immediately_when_no_sidecar_is_running() {
        assert_eq!(no_row_verdict(false, 1), NoRowVerdict::EngineNotRunning);
        assert_eq!(no_row_verdict(false, 0), NoRowVerdict::EngineNotRunning);
    }

    /// A live engine is waited for, however long the boot takes.
    ///
    /// The measured spawn-to-first-row on an M4 was 0.99 s warm and 5.15 s
    /// pinned to efficiency cores — the old 30 s threshold was not close. It
    /// was replaced anyway: the amplifier nobody can time is Gatekeeper's
    /// assessment of a freshly installed bundle on the first launch after an
    /// update, and a threshold picked against unmeasurable latency is a guess.
    #[test]
    fn no_row_keeps_waiting_while_the_sidecar_is_alive() {
        // Every tick the old 30 s rule would have failed on, and far past it.
        for ticks in [1u32, 60, 119, SILENT_SIDECAR_BACKSTOP_TICKS - 1] {
            assert_eq!(
                no_row_verdict(true, ticks),
                NoRowVerdict::KeepWaiting,
                "a running engine at tick {ticks} has not failed to start"
            );
        }
    }

    /// The backstop keeps a broken liveness signal from hanging forever.
    ///
    /// `sidecar_alive` is `child.is_some()`, nulled by the drain task on
    /// `CommandEvent::Terminated`. If that ever stops happening, a dead child
    /// reads as alive and the wait above would never end — so it ends here,
    /// with a DIFFERENT cause than "did not start", which is what tells a bug
    /// report which of the two links broke.
    #[test]
    fn a_silent_but_live_sidecar_eventually_fails_with_its_own_cause() {
        assert_eq!(
            no_row_verdict(true, SILENT_SIDECAR_BACKSTOP_TICKS),
            NoRowVerdict::EngineAliveButSilent
        );
        assert_ne!(
            no_row_verdict(true, SILENT_SIDECAR_BACKSTOP_TICKS),
            NoRowVerdict::EngineNotRunning,
            "the two failures must stay distinguishable"
        );
    }

    /// Liveness decides, not the clock — stated as the property directly.
    #[test]
    fn elapsed_time_alone_never_decides_the_give_up() {
        for ticks in [0u32, 30, 60, 600, SILENT_SIDECAR_BACKSTOP_TICKS - 1] {
            assert_ne!(
                no_row_verdict(true, ticks),
                no_row_verdict(false, ticks),
                "at tick {ticks} the verdict must depend on whether a sidecar \
                 is running; if these ever agree, a wall clock has become the \
                 primary signal again (D-591)"
            );
        }
    }

    /// Giving up must disarm the queued command.
    ///
    /// This is the half that protects money and it does not depend on the
    /// timing rule at all: whenever anything declares the job dead, the start
    /// command may still be sitting unread in the sidecar's stdin pipe, and
    /// `cli/sidecar.py::_dispatch` refuses a flagged job before any handler can
    /// spend. Without the flag the pipe is still armed.
    #[test]
    fn giving_up_flags_the_job_cancelled_even_with_no_row_yet() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id     TEXT PRIMARY KEY,
                status     TEXT,
                epub_id    TEXT,
                cancelled  INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
             );",
        )
        .unwrap();

        // No row: the engine never wrote one, which is the whole premise.
        db::cancel_job(&db_path, "j-queued").unwrap();
        let flagged: i64 = conn
            .query_row(
                "SELECT cancelled FROM job_state WHERE job_id = 'j-queued'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(flagged, 1, "the queued start command is still armed");

        // And on a row the engine already wrote, without destroying it.
        conn.execute(
            "INSERT INTO job_state (job_id, status, epub_id, updated_at)
             VALUES ('j-live','running','b1',1.0)",
            [],
        )
        .unwrap();
        db::cancel_job(&db_path, "j-live").unwrap();
        let (flag, status): (i64, String) = conn
            .query_row(
                "SELECT cancelled, status FROM job_state WHERE job_id = 'j-live'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(flag, 1);
        assert_eq!(status, "running", "the engine still owns the status field");
    }

    /// A DB the sidecar never created must not make the give-up itself fail.
    #[test]
    fn cancelling_a_job_before_any_table_exists_is_a_no_op() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        rusqlite::Connection::open(&db_path).unwrap();
        assert!(db::cancel_job(&db_path, "j-none").is_ok());
    }

    /// A cancel still settling at the provider must bring the sidecar up.
    ///
    /// This was R6, and it is the whole reason `cancelling` exists: the
    /// requests that finished before the cancel are billed, and the provider
    /// publishes them only when the batch reaches a terminal state. The row a
    /// real cancel leaves is `batch_state='cancelling'` with
    /// `job_state='cancelled'`, which matched none of the three predicates —
    /// not this one (wrong list), not the glossary reader (wrong table), not
    /// `get_stale_running_job` (which needs a job row still claiming to run).
    /// Nothing spawned the sidecar, so nothing polled, so the paid work never
    /// landed and the card said "Stopping" forever.
    #[test]
    fn startup_resume_spawns_for_a_cancel_still_settling_at_the_provider() {
        let (f, conn) = make_temp_batch_db_for_startup();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, updated_at)
             VALUES ('epub-settling', 'cancelling', 1.0)",
            [],
        )
        .unwrap();
        assert_eq!(
            startup_resume_work(f.path()),
            Some(ResumableWork { kind: "batch", epub_id: "epub-settling".into() }),
            "a settling cancel is work at the provider; the poller has to be \
             running to collect what was already paid for"
        );
    }

    #[test]
    fn startup_resume_returns_none_when_db_missing() {
        let result = startup_resume_work(Path::new("/nonexistent/state.db"));
        assert!(
            result.is_none(),
            "missing DB must not trigger spawn; got {result:?}"
        );
    }

    /// A queued GLOSSARY CHAIN must bring the sidecar up too.
    ///
    /// The chain lives in its own table, so a predicate that read `batch_state`
    /// alone left it frozen across a restart — while the sidecar's own
    /// `resume_glossary_batches` sat there unrun, whose comment says the
    /// uncollected stages are money already spent. Every non-terminal stage
    /// status counts, `ready_to_collect` most of all: those results are paid for
    /// and waiting at the provider.
    #[test]
    fn startup_resume_spawns_for_a_queued_glossary_chain() {
        for status in ["submitted", "polling", "ready_to_collect"] {
            let (f, conn) = make_temp_batch_db_for_startup();
            conn.execute(
                "INSERT INTO glossary_batch_state (epub_id, job_id, status, stage, updated_at)
                 VALUES ('gloss-live', 'jg1', ?1, 'pass1b', 1.0)",
                [status],
            )
            .unwrap();
            assert_eq!(
                startup_resume_work(f.path()),
                Some(ResumableWork { kind: "glossary chain", epub_id: "gloss-live".into() }),
                "a chain at '{status}' has work waiting at the provider"
            );
        }
    }

    /// Both queues at once: the batch is named in the log, and — the part that
    /// matters — something is spawned either way. Also covers the fresh-install
    /// shape where the glossary table does not exist yet, since `get_active_batch`
    /// and `get_active_glossary_chain` each check for their own table.
    #[test]
    fn startup_resume_handles_both_queues_and_a_missing_glossary_table() {
        let (f, conn) = make_temp_batch_db_for_startup();
        conn.execute(
            "INSERT INTO batch_state (epub_id, status, submitted_at, updated_at)
             VALUES ('epub-batch', 'submitted', 5.0, 5.0)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO glossary_batch_state (epub_id, job_id, status, updated_at)
             VALUES ('epub-chain', 'jg2', 'polling', 9.0)",
            [],
        )
        .unwrap();
        assert_eq!(
            startup_resume_work(f.path()).map(|w| w.kind),
            Some("batch"),
            "a batch wins the log line when both are live"
        );

        // Pre-glossary-chain installation: only batch_state exists.
        let f2 = NamedTempFile::new().unwrap();
        let conn2 = Connection::open(f2.path()).unwrap();
        conn2
            .execute_batch(
                "CREATE TABLE batch_state (
                    epub_id TEXT PRIMARY KEY, job_id TEXT, status TEXT, kind TEXT,
                    provider TEXT, output_path TEXT, submitted_at REAL,
                    updated_at REAL NOT NULL)",
            )
            .unwrap();
        assert!(
            startup_resume_work(f2.path()).is_none(),
            "a missing glossary_batch_state table is not an error"
        );
    }

    // ── redact_secrets (F6) ────────────────────────────────────────────────

    #[test]
    fn redacts_the_key_shapes_a_provider_hands_out() {
        for key in [
            "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
            "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz",
            "sk-or-v1-0123456789abcdef0123456789abcdef",
            "AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q7R",
        ] {
            let out = redact_secrets(&format!("call failed with {key} on chapter 3"));
            assert!(!out.contains(key), "{key} survived redaction: {out}");
            assert!(out.contains("<API-KEY>"), "nothing was masked in {out}");
            assert!(out.contains("chapter 3"), "redaction ate the diagnostic: {out}");
        }
    }

    #[test]
    fn redacts_a_bearer_header_and_a_kwarg_dump_but_keeps_their_labels() {
        let out = redact_secrets("Authorization: Bearer abcdef0123456789xyz");
        assert!(!out.contains("abcdef0123456789xyz"));
        assert!(out.to_lowercase().starts_with("authorization"),
                "the header stopped reading as a header: {out}");

        let out = redact_secrets(r#"{"api_key": "zzzzzzzzzzzzzzzzzzzz", "model": "gpt-5.4"}"#);
        assert!(!out.contains("zzzzzzzzzzzzzzzzzzzz"));
        assert!(out.contains("gpt-5.4"), "the model id is diagnostic and must stay: {out}");
    }

    #[test]
    fn leaves_the_identifiers_a_report_is_read_for() {
        // A mask that eats these trains the reader to ignore it.
        let text = "job 1c92bb9b8a8b chapter p02_c04_9ad981.xhtml model \
                    claude-opus-5 batch msgbatch_01ABCdefGHIjklMNOpqrST cost $0.42";
        assert_eq!(redact_secrets(text), text);
    }

    #[test]
    fn a_short_or_empty_stored_key_cannot_blank_the_report() {
        // `stored_secret_values` can only return what is in the store, and a
        // store holding "x" would otherwise mask every x in the log.
        let out = redact_secrets("the quick brown fox");
        assert_eq!(out, "the quick brown fox");
    }

    // ── looks_like_a_picture (F2) ─────────────────────────────────────────

    #[test]
    fn a_key_file_renamed_to_png_is_not_a_picture() {
        // The exact chain: copy api_keys.json to x.png, read it back as a data
        // URL. The name passes; the bytes must not.
        let keys = br#"{"anthropic": "sk-ant-api03-secret", "openai": "sk-proj-x"}"#;
        assert!(!looks_like_a_picture(keys));
        assert!(is_picture_name("x.png"), "the name check is what used to be alone");
    }

    #[test]
    fn the_formats_the_reader_shows_are_recognised() {
        assert!(looks_like_a_picture(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"));
        assert!(looks_like_a_picture(b"\xff\xd8\xff\xe0\x00\x10JFIF"));
        assert!(looks_like_a_picture(b"GIF89a\x01\x00"));
        assert!(looks_like_a_picture(b"RIFF\x24\x00\x00\x00WEBPVP8 "));
        assert!(looks_like_a_picture(b"\x00\x00\x00\x20ftypavif\x00\x00\x00\x00"));
        assert!(looks_like_a_picture(b"BM\x36\x00"));
        assert!(looks_like_a_picture(b"II*\x00\x08\x00"));
        assert!(looks_like_a_picture(b"<?xml version=\"1.0\"?><svg xmlns=\"http://www.w3.org/2000/svg\"/>"));
        assert!(looks_like_a_picture(b"  <svg viewBox=\"0 0 1 1\"></svg>"));
    }

    #[test]
    fn plain_text_and_an_epub_are_not_pictures() {
        assert!(!looks_like_a_picture(b"PK\x03\x04"), "a zip is not a picture");
        assert!(!looks_like_a_picture(b"just some prose about a picture"));
        assert!(!looks_like_a_picture(b""));
    }

    // ── path_is_under (F2) ────────────────────────────────────────────────

    #[test]
    fn only_files_under_the_work_dir_may_be_copied_out() {
        let work = std::env::temp_dir().join(format!("libyx-own-{}", Uuid::new_v4()));
        std::fs::create_dir_all(work.join("book/preview")).unwrap();
        let inside = work.join("book/preview/out.epub");
        std::fs::write(&inside, b"x").unwrap();
        assert!(path_is_under(&inside, &work));

        // The string-prefix trap: this starts with the work dir and escapes it.
        let escape = work.join("book/../../..");
        assert!(!path_is_under(&escape, &work),
                "`..` walked out of the work dir and the check said yes");

        let elsewhere = std::env::temp_dir().join("libyx-not-ours.epub");
        std::fs::write(&elsewhere, b"x").unwrap();
        assert!(!path_is_under(&elsewhere, &work));
        let _ = std::fs::remove_dir_all(&work);
        let _ = std::fs::remove_file(&elsewhere);
    }

    // ── same_endpoint (F3) ────────────────────────────────────────────────

    #[test]
    fn the_saved_key_only_goes_back_to_the_saved_address() {
        assert!(same_endpoint("https://api.example.com/v1", "https://api.example.com/v1"));
        assert!(same_endpoint("https://api.example.com/v1/", "https://API.example.com/v1"));
        assert!(!same_endpoint("https://api.example.com/v1", "https://attacker.example/v1"));
        assert!(!same_endpoint("", "https://attacker.example/v1"),
                "nothing saved must never mean everything matches");
    }

    // ── redact_paths ───────────────────────────────────────────────────────────
    // Mirrors tests/test_path_redact.py — keep these in sync if either regex
    // set changes.

    #[test]
    fn the_model_log_returns_the_newest_rows_with_error_text_redacted() {
        let dir = std::env::temp_dir().join(format!("libyx-exchange-log-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("exchange_log.jsonl");
        let mut body = String::new();
        for i in 0..250 {
            body.push_str(&format!("{{\"n\":{i}}}\n"));
        }
        body.push_str("{\"n\":\n"); // a line cut short by a crash
        body.push_str("{\"n\":250,\"message\":\"failed reading /Users/someone/Library/x\"}\n");
        std::fs::write(&path, body).unwrap();

        let rows = read_exchange_log(&path).unwrap();
        assert_eq!(rows.len(), EXCHANGE_LOG_ROWS);
        assert_eq!(rows.last().unwrap()["n"], 250);
        let message = rows.last().unwrap()["message"].as_str().unwrap();
        assert!(!message.contains("someone"), "{message}");
        assert!(read_exchange_log(&dir.join("absent.jsonl")).unwrap().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn redact_paths_macos() {
        assert_eq!(
            redact_paths("/Users/alice/Documents/book.epub"),
            "/Users/<USER>/Documents/book.epub"
        );
    }

    #[test]
    fn redact_paths_linux() {
        assert_eq!(redact_paths("/home/alice/Downloads/x"), "/home/<USER>/Downloads/x");
    }

    #[test]
    fn redact_paths_windows_backslash() {
        assert_eq!(
            redact_paths(r"C:\Users\bob\Desktop\file.txt"),
            r"C:\Users\<USER>\Desktop\file.txt"
        );
    }

    #[test]
    fn redact_paths_windows_forward_slash() {
        assert_eq!(
            redact_paths("C:/Users/bob/Desktop/file.txt"),
            "C:/Users/<USER>/Desktop/file.txt"
        );
    }

    #[test]
    fn redact_paths_windows_case_insensitive() {
        assert_eq!(
            redact_paths(r"c:\users\eve\Documents\x"),
            r"c:\users\<USER>\Documents\x"
        );
    }

    #[test]
    fn redact_paths_windows_non_c_drive() {
        assert_eq!(
            redact_paths(r"D:\Users\alice\Desktop\book.epub"),
            r"D:\Users\<USER>\Desktop\book.epub"
        );
        assert_eq!(
            redact_paths("E:/Users/bob/Downloads/test.epub"),
            "E:/Users/<USER>/Downloads/test.epub"
        );
    }

    #[test]
    fn redact_paths_nested_macos() {
        assert_eq!(
            redact_paths("/Users/alice/Library/Application Support/Libyx/sidecar.log"),
            "/Users/<USER>/Library/Application Support/Libyx/sidecar.log"
        );
    }

    #[test]
    fn redact_paths_no_paths_unchanged() {
        assert_eq!(redact_paths("Hello world, no paths here"), "Hello world, no paths here");
    }

    #[test]
    fn redact_paths_multiple_users() {
        let src = "open '/Users/alice/foo.epub' or '/Users/bob/bar.epub'";
        let exp = "open '/Users/<USER>/foo.epub' or '/Users/<USER>/bar.epub'";
        assert_eq!(redact_paths(src), exp);
    }

    #[test]
    fn redact_paths_bare_prefix_without_trailing_slash_unchanged() {
        assert_eq!(redact_paths("/Users/alice"), "/Users/alice");
    }

    #[test]
    fn redact_paths_username_with_dot_and_dash() {
        assert_eq!(
            redact_paths("/Users/john.doe-2/Documents/x"),
            "/Users/<USER>/Documents/x"
        );
    }

    /// A Windows profile folder named "First Last" is the default when the
    /// account is named that way, and it used to survive redaction verbatim
    /// because the user segment was a run of non-whitespace. Every test in this
    /// module and in tests/test_path_redact.py used a space-free name.
    #[test]
    fn redact_paths_username_with_a_space() {
        assert_eq!(
            redact_paths(r"C:\Users\John Smith\Downloads\book.epub"),
            r"C:\Users\<USER>\Downloads\book.epub"
        );
        assert_eq!(
            redact_paths("C:/Users/John Smith/Downloads/book.epub"),
            "C:/Users/<USER>/Downloads/book.epub"
        );
        assert_eq!(
            redact_paths("/Users/John Smith/Downloads/book.epub"),
            "/Users/<USER>/Downloads/book.epub"
        );
        assert_eq!(
            redact_paths("/home/john smith/books/x.epub"),
            "/home/<USER>/books/x.epub"
        );
        // Two given names still work — the segment allows any number of single
        // spaces, it just may not start with one.
        assert_eq!(
            redact_paths(r"C:\Users\Ada King Lovelace\x.epub"),
            r"C:\Users\<USER>\x.epub"
        );
    }

    /// The space allowance must not turn prose into a path. A segment that
    /// starts with a space cannot match, and a doubled space is out of scope.
    #[test]
    fn redact_paths_does_not_swallow_prose_or_double_spaces() {
        assert_eq!(
            redact_paths("see /Users/ and other dirs/foo"),
            "see /Users/ and other dirs/foo"
        );
        assert_eq!(redact_paths("the /Users/ dir and /tmp/x"), "the /Users/ dir and /tmp/x");
        assert_eq!(redact_paths("/Users/a  b/x"), "/Users/a  b/x");
        assert_eq!(
            redact_paths("wrote /Users/John Smith/x.epub in 3s"),
            "wrote /Users/<USER>/x.epub in 3s"
        );
    }

    // ── read_log_tail ──────────────────────────────────────────────────────────

    #[test]
    fn read_log_tail_small_file_returns_all_lines() {
        use std::io::Write;
        let mut tmp = NamedTempFile::new().unwrap();
        writeln!(tmp, "line 1").unwrap();
        writeln!(tmp, "line 2").unwrap();
        writeln!(tmp, "line 3").unwrap();
        tmp.flush().unwrap();
        assert_eq!(
            read_log_tail(tmp.path(), 100, 100_000),
            "line 1\nline 2\nline 3"
        );
    }

    #[test]
    fn read_log_tail_caps_by_lines() {
        use std::io::Write;
        let mut tmp = NamedTempFile::new().unwrap();
        for i in 0..5000 {
            writeln!(tmp, "line {i}").unwrap();
        }
        tmp.flush().unwrap();
        let result = read_log_tail(tmp.path(), 100, 1_000_000);
        let lines: Vec<&str> = result.lines().collect();
        assert_eq!(lines.len(), 100);
        assert_eq!(*lines.last().unwrap(), "line 4999");
    }

    #[test]
    fn read_log_tail_caps_by_bytes() {
        use std::io::Write;
        let mut tmp = NamedTempFile::new().unwrap();
        for i in 0..1000 {
            writeln!(tmp, "this is a log line {i:04}").unwrap();
        }
        tmp.flush().unwrap();
        let result = read_log_tail(tmp.path(), 5000, 5_000);
        assert!(result.len() <= 5_000, "got {} bytes", result.len());
        // Must still include the very last line — tail-style.
        assert!(result.contains("line 0999"), "result missing last line: {result}");
        // And must NOT include an early line.
        assert!(!result.contains("line 0000"));
    }

    #[test]
    fn read_log_tail_exact_boundary_file_no_partial_first_line() {
        // Build a file where the byte-cap lands exactly in the middle of a
        // line; the partial leading line must be dropped.
        use std::io::Write;
        let mut tmp = NamedTempFile::new().unwrap();
        writeln!(tmp, "AAAAAAAAAA").unwrap(); // 11 bytes
        writeln!(tmp, "BBBBBBBBBB").unwrap(); // 11 bytes
        writeln!(tmp, "CCCCCCCCCC").unwrap(); // 11 bytes
        tmp.flush().unwrap();
        // Read last 17 bytes — lands in middle of B-line; drop partial.
        let result = read_log_tail(tmp.path(), 100, 17);
        assert!(!result.starts_with('A'));
        assert!(!result.starts_with('B'));
        assert_eq!(result, "CCCCCCCCCC");
    }

    #[test]
    fn read_log_tail_empty_file() {
        let tmp = NamedTempFile::new().unwrap();
        assert_eq!(read_log_tail(tmp.path(), 100, 100_000), "");
    }

    #[test]
    fn read_log_tail_missing_file() {
        assert_eq!(
            read_log_tail(Path::new("/nonexistent/path/to/sidecar.log"), 100, 100_000),
            ""
        );
    }

    #[test]
    fn sanitize_batch_meta_drops_bulk_and_redacts_paths() {
        let v = serde_json::json!({
            "provider": "anthropic",
            "provider_batch_id": "msgbatch_123",
            "status": "polling",
            "last_provider_status": "in_progress",
            "custom_id_map": {"0": "a", "1": "b"},
            "chapter_targets": [1, 2, 3],
            "output_path": "/Users/andrej/Desktop/Book (Slovenian).epub",
            "last_check_error": "boom at /Users/andrej/Library/x",
        });
        let out = sanitize_batch_meta(v);
        let obj = out.as_object().unwrap();
        // Bulky, non-diagnostic maps are dropped.
        assert!(!obj.contains_key("custom_id_map"));
        assert!(!obj.contains_key("chapter_targets"));
        // Diagnostic fields are kept verbatim.
        assert_eq!(obj["provider_batch_id"], "msgbatch_123");
        assert_eq!(obj["status"], "polling");
        assert_eq!(obj["last_provider_status"], "in_progress");
        // Path-bearing strings are home-redacted.
        assert_eq!(obj["output_path"], "/Users/<USER>/Desktop/Book (Slovenian).epub");
        assert_eq!(obj["last_check_error"], "boom at /Users/<USER>/Library/x");
    }

    #[test]
    fn read_rotated_log_tail_spans_backups_oldest_first() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("sidecar.log");
        // .1 is the older backup; base is current (newest).
        std::fs::write(base.with_file_name("sidecar.log.1"), "old-1\nold-2\n").unwrap();
        std::fs::write(&base, "new-1\nnew-2\n").unwrap();
        // Combined tail is chronological: backup first, current last.
        assert_eq!(
            read_rotated_log_tail(&base, 100, 100_000),
            "old-1\nold-2\nnew-1\nnew-2"
        );
    }

    #[test]
    fn read_rotated_log_tail_stops_when_current_fills_budget() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("sidecar.log");
        std::fs::write(base.with_file_name("sidecar.log.1"), "OLDLINE\n").unwrap();
        let mut cur = String::new();
        for i in 0..10 {
            cur.push_str(&format!("cur-{i}\n"));
        }
        std::fs::write(&base, cur).unwrap();
        // 5-line budget is filled by the current file alone → backup not pulled.
        let out = read_rotated_log_tail(&base, 5, 100_000);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 5);
        assert_eq!(*lines.last().unwrap(), "cur-9");
        assert!(!out.contains("OLDLINE"));
    }

    #[test]
    fn read_rotated_log_tail_missing_all_returns_empty() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            read_rotated_log_tail(&dir.path().join("sidecar.log"), 100, 100_000),
            ""
        );
    }

    // ── read_epub_stats_sync: content documents are not defined by extension ──

    /// Build a minimal EPUB-shaped ZIP with the given (name, size) entries.
    fn zip_with(entries: &[(&str, usize)]) -> NamedTempFile {
        use std::io::Write;
        let f = NamedTempFile::new().unwrap();
        let mut w = zip::ZipWriter::new(std::fs::File::create(f.path()).unwrap());
        let opts =
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
        for (name, size) in entries {
            w.start_file(*name, opts).unwrap();
            w.write_all(&vec![b'x'; *size]).unwrap();
        }
        w.finish().unwrap();
        f
    }

    #[test]
    fn epub_stats_counts_xml_content_documents() {
        // A Feedbooks-shaped book: every content document is named `.xml`.
        // 7 of the 95 books in the user's library look like this, and they
        // measured zero before — which sent the cost estimate to its 280 000-char
        // baseline and priced a short story as a novel (part 9, E6).
        let f = zip_with(&[
            ("mimetype", 20),
            ("META-INF/container.xml", 250),
            ("OPS/main0.xml", 17_000),
            ("OPS/title.xml", 700),
            ("OPS/fb.ncx", 1_400),
            ("OPS/fb.opf", 3_300),
            ("OPS/css/main.css", 2_400),
            ("OPS/images/cover.png", 137_000),
        ]);
        let s = read_epub_stats_sync(f.path().to_str().unwrap()).unwrap();
        assert_eq!(s.total_chapter_chars, 17_700, "the .xml documents were skipped");
        assert_eq!(s.chapter_count, 2);
    }

    #[test]
    fn epub_stats_still_counts_the_ordinary_extensions() {
        let f = zip_with(&[
            ("OEBPS/ch1.xhtml", 1_000),
            ("OEBPS/ch2.html", 2_000),
            ("OEBPS/ch3.htm", 3_000),
            ("OEBPS/style.css", 9_999),
        ]);
        let s = read_epub_stats_sync(f.path().to_str().unwrap()).unwrap();
        assert_eq!(s.total_chapter_chars, 6_000);
        assert_eq!(s.chapter_count, 3);
    }

    #[test]
    fn epub_stats_never_counts_meta_inf() {
        // container.xml and metadata.xml are .xml but are not content — the
        // meta-inf guard is what keeps the new extension from pulling them in.
        let f = zip_with(&[
            ("META-INF/container.xml", 250),
            ("META-INF/metadata.xml", 3_390),
            ("OPS/main0.xml", 5_000),
        ]);
        let s = read_epub_stats_sync(f.path().to_str().unwrap()).unwrap();
        assert_eq!(s.total_chapter_chars, 5_000);
        assert_eq!(s.chapter_count, 1);
    }

    /// `chapter_count` is the polish estimate's per-chapter multiplier (one
    /// critic call, one verdict, one cached system prefix each), so it must not
    /// carry `translatable_chapters`' sub-batch defect (D-172). Precedence is
    /// unchanged: the key when present, `total_chapters` when absent — an
    /// explicit 0 stays 0 rather than borrowing the book's total.
    fn polishable_book(prod: &str) -> PolishableBook {
        let dir = tempfile::tempdir().unwrap();
        let bd = dir.path().join("b0b1b2b3b4b5");
        std::fs::create_dir_all(bd.join("chapters")).unwrap();
        std::fs::write(bd.join("source.epub"), b"x").unwrap();
        std::fs::write(bd.join("chapters").join("c1.xhtml"), b"<p>x</p>").unwrap();
        std::fs::write(bd.join("meta.json"), r#"{"epub_id":"b0b1b2b3b4b5"}"#).unwrap();
        std::fs::write(bd.join("production_summary.json"), prod).unwrap();
        let mut books = scan_polishable_books(dir.path()).unwrap();
        assert_eq!(books.len(), 1, "the fixture must be polishable");
        books.remove(0)
    }

    #[test]
    fn polishable_chapter_count_is_bounded_by_the_books_own_total() {
        // The measured worst case (`677eae61d74b`): 113 claimed, 22 real.
        assert_eq!(
            polishable_book(r#"{"translatable_chapters":113,"total_chapters":22}"#).chapter_count,
            22
        );
        // A genuine subset is untouched.
        assert_eq!(
            polishable_book(r#"{"translatable_chapters":18,"total_chapters":24}"#).chapter_count,
            18
        );
        // Key absent → the book's total, exactly as before.
        assert_eq!(
            polishable_book(r#"{"total_chapters":31}"#).chapter_count,
            31
        );
        // Key present and honestly zero → zero, NOT the total.
        assert_eq!(
            polishable_book(r#"{"translatable_chapters":0,"total_chapters":31}"#).chapter_count,
            0
        );
    }
}
