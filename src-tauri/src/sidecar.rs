use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write as IoWrite;
use std::sync::{Arc, Mutex};
use std::path::Path;
use std::time::Duration;

use serde::Serialize;
use tauri::AppHandle;
use tauri_plugin_shell::ShellExt;
use tauri_plugin_shell::process::{Command, CommandChild, CommandEvent};
use tokio::sync::Notify;

use crate::db;
use crate::keychain;

/// JSON commands sent to the sidecar via stdin.
///
/// Matches the `_HANDLERS` dict in `cli/sidecar.py`.  The `tag = "cmd"` makes
/// serde emit `{"cmd": "start", ...}` which Python parses via `payload.get("cmd")`.
#[derive(Debug, Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum SidecarCommand {
    Start {
        job_id: String,
        /// Path to a fresh EPUB to register. Omitted when `epub_id` reuses an
        /// already-registered book (glossary-editor flow).
        #[serde(skip_serializing_if = "Option::is_none")]
        epub_path: Option<String>,
        /// Reuse an already-registered book (e.g. after the glossary editor) so
        /// its edited glossary.json is picked up. Mutually exclusive with a
        /// fresh `epub_path` registration on the Python side.
        #[serde(skip_serializing_if = "Option::is_none")]
        epub_id: Option<String>,
        target: String,
        model: String,
        glossary_mode: String,
        polish_mode: String,
        polish_intensity: String,
        polish_custom_instructions: String,
        translate_custom_instructions: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        output_path: Option<String>,
        /// When present, used for the polish pass instead of `model`.
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_model: Option<String>,
        /// When present, used for glossary Pass 1a instead of the hardcoded Haiku default.
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_fast_model: Option<String>,
        /// When present, used for glossary Pass 1b instead of the hardcoded Opus default.
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_style_model: Option<String>,
        /// How invented names built from ordinary words are handled:
        /// "domesticate" (carry the meaning across), "preserve" (keep the
        /// source form), or absent = the model judges each one, which is the
        /// behaviour from before this control existed. Reaches the extraction
        /// AND the translate prompt, so it also governs names the glossary
        /// never captured.
        #[serde(skip_serializing_if = "Option::is_none")]
        name_policy: Option<String>,
        /// When false, skip Pass 1b (voice & style analysis). Defaults to true in Python.
        #[serde(skip_serializing_if = "Option::is_none")]
        deep_analysis: Option<bool>,
        /// When true, read the whole book for terminology instead of Pass 1a's
        /// sample. Defaults to FALSE in Python — it is the one glossary option
        /// whose cost scales with book length (one call per ~130 k characters).
        #[serde(skip_serializing_if = "Option::is_none")]
        deep_terms: Option<bool>,
        /// Continue an earlier volume's glossary instead of building one from
        /// scratch: its names, terms and voice are carried over, and — when
        /// Auto-glossary is on — this book's own Pass 1a runs and the two are
        /// merged (earlier volume wins on a conflict). `None` for an ordinary
        /// run.
        #[serde(skip_serializing_if = "Option::is_none")]
        series_seed_epub_id: Option<String>,
        /// When true, insert source-language originals alongside each translated block.
        #[serde(skip_serializing_if = "Option::is_none")]
        bilingual_mode: Option<bool>,
        /// "translation_first" (default) or "original_first".
        #[serde(skip_serializing_if = "Option::is_none")]
        bilingual_order: Option<String>,
        /// Sampling temperature for the translate pass. None = use Python default
        /// (0.3 for batch, provider default for realtime). Critic is not affected.
        #[serde(skip_serializing_if = "Option::is_none")]
        translate_temperature: Option<f64>,
        /// Reasoning level for DeepSeek models on this job: "off" (default),
        /// "low", "high" or "max". DeepSeek defaults thinking ON at "high", so
        /// omitting this is NOT a neutral choice on the wire — Python turns an
        /// absent value into an explicit "off". Governs translate, polish and the
        /// capped glossary steps; never the critic (deliberately uncapped) or
        /// Pass 1b. See docs/DEEPSEEK_PROVIDER_INVESTIGATION.md §12.
        #[serde(skip_serializing_if = "Option::is_none")]
        deepseek_thinking: Option<String>,
        /// Reasoning level for OpenAI models on this job's TRANSLATE pass.
        /// Off/Low/High; `low` is the default and today's pinned behaviour.
        /// Deliberately narrower than DeepSeek's twin — polish and the
        /// glossary keep the pin whatever this says. See
        /// docs/OPENAI_REASONING_CHOICE_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        openai_reasoning: Option<String>,
        /// Whether Anthropic models may think on this job's translate/polish
        /// pass: "on" or "off" (default). Reaches only the two models that
        /// think unless told not to — Sonnet 5 and Opus 5. A boolean rather
        /// than a level because their on-lever has none: "adaptive" is the
        /// model deciding per request, not a depth we choose. Absent means off;
        /// Python resolves anything unrecognised the same way. Never reaches
        /// the glossary passes or the critic.
        /// See docs/OPUS_5_INVESTIGATION.md §9.
        #[serde(skip_serializing_if = "Option::is_none")]
        anthropic_thinking: Option<String>,
        /// Thinking level for Gemini 3.8 Flash on this job's TRANSLATE pass:
        /// "low" (default, what Libyx always sent), "medium" or "high". Reaches
        /// that one model and that one pass — polish, the glossary and the
        /// reviewer keep their pins. Absent or unrecognised means low.
        /// See docs/GEMINI_38_FLASH_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        gemini_thinking: Option<String>,
        /// How many chapters the REALTIME translate pass may run at once.
        /// DeepSeek only; Python degrades it to 1 on every other provider and
        /// caps it at that provider's in-flight limit. Absent/None means one at
        /// a time, i.e. the behaviour before this field existed. Only on `start`
        /// — batch submits every chapter at once and preview translates one, so
        /// neither has a wave to size. See
        /// docs/CHAPTER_PARALLELISM_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        chapter_concurrency: Option<u32>,
        /// LLM sampling temperature for the polish pass (0.0–2.0). Default: 1.0.
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_temperature: Option<f64>,
        /// When false, translate boilerplate sections (acknowledgments, about-the-author,
        /// contributors, praise, "also by"). Omit to use the Python default (true = skip).
        #[serde(skip_serializing_if = "Option::is_none")]
        skip_boilerplate: Option<bool>,
        /// When true, append a Libyx colophon page to the output EPUB.
        #[serde(skip_serializing_if = "Option::is_none")]
        include_colophon: Option<bool>,
        /// When true, run a critic pass on the finished translation (in-app
        /// quality report + analysis afterword). Translate-only — gated on a
        /// complete translation Python-side.
        #[serde(skip_serializing_if = "Option::is_none")]
        review_translation: Option<bool>,
        /// Override the review (critic) model. None = Python default (Haiku 4.5).
        #[serde(skip_serializing_if = "Option::is_none")]
        review_model: Option<String>,
        /// Per-chapter selection from the drop-time panel: spine chapter_id ->
        /// should_translate. Overrides the heuristic skip default for the listed
        /// chapters; None/omitted = fully-automatic classification.
        #[serde(skip_serializing_if = "Option::is_none")]
        chapter_overrides: Option<HashMap<String, bool>>,
        /// Chapters the user explicitly asked to have re-translated (chapter
        /// review view): spine chapter_ids whose already-written files are
        /// dropped so the run redoes them. Distinct from `chapter_overrides` —
        /// re-ticking an already-selected chapter does not change its override,
        /// so the override diff alone would clear nothing and the run would skip
        /// it on file existence. None/omitted = today's behaviour.
        #[serde(skip_serializing_if = "Option::is_none")]
        retranslate_chapter_ids: Option<Vec<String>>,
        /// Build a fresh glossary from the chosen chapters only (the picker's
        /// selection, decided as the run decides it) instead of the whole
        /// book. None/false = whole book, today's behaviour. A glossary built
        /// this way is topped up by later runs whatever they send here — see
        /// docs/GLOSSARY_CHAPTER_SCOPE_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_scope: Option<bool>,
        /// Confirmed intra-document chapter boundaries (D-196). When present, the
        /// upload preflight re-splits a monolithic EPUB at these before new_book().
        /// Passed through verbatim (list of {block_index, title, kind, anchor}).
        #[serde(skip_serializing_if = "Option::is_none")]
        resplit_boundaries: Option<Vec<serde_json::Value>>,
        /// Which extraction fields the user asked Pass 1a to collect
        /// (`names`, `terms`, `idiomatic_phrases`, `name_renderings`).
        /// Omitted = every field, which is the behaviour of every run before
        /// this existed. Stored on the glossary, because a Continue cannot
        /// re-derive it: `GlossaryInfo.extract_model` falls back from `names`
        /// to `terms`, so a terms-only book would otherwise be billed for a
        /// names extraction its owner declined.
        #[serde(skip_serializing_if = "Option::is_none")]
        collect_fields: Option<Vec<String>>,
        /// The cost estimate shown on screen when the user pressed Start, in
        /// USD. Carried across so `_build_run_stats` can put it in the durable
        /// summary beside the figure the run actually billed — otherwise the
        /// quote lives only in a frontend variable and dies with the run, and
        /// nothing can ever say whether the estimator runs high or low.
        ///
        /// Passed rather than recomputed on the Python side: the estimator owns
        /// the rate table, the per-pass token model and the rules for which
        /// passes a configuration pays for. A second implementation would be a
        /// second model vocabulary to keep in sync (the D-331 trap).
        ///
        /// None wherever a comparison would lie, and the frontend is what knows:
        /// a resume or preview (no whole-book quote exists), a run with an
        /// unpriced pass (`translateEstimateBaselineUsd` already returns null —
        /// a baseline missing a billed pass reports an overrun on a run that was
        /// exactly on budget), and a free-tier run (the live figure is
        /// list-price fiction the user was never shown).
        #[serde(skip_serializing_if = "Option::is_none")]
        cost_estimate_usd: Option<f64>,
    },
    /// Batch-mode translation: submit to provider, poll via _poll_loop, finalize on completion.
    /// `output_path` is required — the save dialog is shown before submit.
    StartBatch {
        job_id: String,
        /// Path to a fresh EPUB to register. Omitted when `epub_id` reuses an
        /// already-registered book (glossary-editor flow).
        #[serde(skip_serializing_if = "Option::is_none")]
        epub_path: Option<String>,
        /// Reuse an already-registered book (e.g. after the glossary editor).
        #[serde(skip_serializing_if = "Option::is_none")]
        epub_id: Option<String>,
        target: String,
        model: String,
        glossary_mode: String,
        output_path: String,
        /// When false, skip pass 1b (voice & style analysis). Defaults to true in Python.
        #[serde(skip_serializing_if = "Option::is_none")]
        deep_analysis: Option<bool>,
        /// Continue an earlier volume's glossary instead of building one from
        /// scratch: its names, terms and voice are carried over, and — when
        /// Auto-glossary is on — this book's own Pass 1a runs and the two are
        /// merged (earlier volume wins on a conflict). `None` for an ordinary
        /// run.
        #[serde(skip_serializing_if = "Option::is_none")]
        series_seed_epub_id: Option<String>,
        /// Override model for glossary pass 1a (fast extraction).
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_fast_model: Option<String>,
        /// Override model for glossary pass 1b (style analysis).
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_style_model: Option<String>,
        /// How invented names built from ordinary words are handled:
        /// "domesticate" (carry the meaning across), "preserve" (keep the
        /// source form), or absent = the model judges each one, which is the
        /// behaviour from before this control existed. Reaches the extraction
        /// AND the translate prompt, so it also governs names the glossary
        /// never captured.
        #[serde(skip_serializing_if = "Option::is_none")]
        name_policy: Option<String>,
        /// When true, read the whole book for terminology instead of Pass 1a's
        /// sample. Defaults to FALSE in Python — see `Start::deep_terms`.
        #[serde(skip_serializing_if = "Option::is_none")]
        deep_terms: Option<bool>,
        /// When true, insert source-language originals alongside each translated block.
        #[serde(skip_serializing_if = "Option::is_none")]
        bilingual_mode: Option<bool>,
        /// "translation_first" (default) or "original_first".
        #[serde(skip_serializing_if = "Option::is_none")]
        bilingual_order: Option<String>,
        /// Sampling temperature for the translate pass. None = use Python default
        /// (0.3 for batch). Polish is not affected.
        #[serde(skip_serializing_if = "Option::is_none")]
        translate_temperature: Option<f64>,
        /// Reasoning level for DeepSeek models on this job — see `Start`.
        #[serde(skip_serializing_if = "Option::is_none")]
        deepseek_thinking: Option<String>,
        /// Reasoning level for OpenAI models on this job's TRANSLATE pass.
        /// Off/Low/High; `low` is the default and today's pinned behaviour.
        /// Deliberately narrower than DeepSeek's twin — polish and the
        /// glossary keep the pin whatever this says. See
        /// docs/OPENAI_REASONING_CHOICE_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        openai_reasoning: Option<String>,
        /// Whether Anthropic models may think on this job's translate/polish
        /// pass: "on" or "off" (default). Reaches only the two models that
        /// think unless told not to — Sonnet 5 and Opus 5. A boolean rather
        /// than a level because their on-lever has none: "adaptive" is the
        /// model deciding per request, not a depth we choose. Absent means off;
        /// Python resolves anything unrecognised the same way. Never reaches
        /// the glossary passes or the critic.
        /// See docs/OPUS_5_INVESTIGATION.md §9.
        #[serde(skip_serializing_if = "Option::is_none")]
        anthropic_thinking: Option<String>,
        /// Thinking level for Gemini 3.8 Flash on this job's TRANSLATE pass:
        /// "low" (default, what Libyx always sent), "medium" or "high". Reaches
        /// that one model and that one pass — polish, the glossary and the
        /// reviewer keep their pins. Absent or unrecognised means low.
        /// See docs/GEMINI_38_FLASH_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        gemini_thinking: Option<String>,
        /// When false, translate boilerplate sections. Omit to use the Python default (true = skip).
        #[serde(skip_serializing_if = "Option::is_none")]
        skip_boilerplate: Option<bool>,
        /// When true, append a Libyx colophon page to the output EPUB.
        #[serde(skip_serializing_if = "Option::is_none")]
        include_colophon: Option<bool>,
        /// User-supplied style guidance; replaces the AI voice-profile when non-empty.
        #[serde(skip_serializing_if = "Option::is_none")]
        translate_custom_instructions: Option<String>,
        /// When true, run a critic pass on the finished translation (quality
        /// report + analysis afterword). Acted on at finalize.
        #[serde(skip_serializing_if = "Option::is_none")]
        review_translation: Option<bool>,
        /// Override the review (critic) model. None = Python default (Haiku 4.5).
        #[serde(skip_serializing_if = "Option::is_none")]
        review_model: Option<String>,
        /// Per-chapter selection from the drop-time panel: spine chapter_id ->
        /// should_translate. None/omitted = fully-automatic classification.
        #[serde(skip_serializing_if = "Option::is_none")]
        chapter_overrides: Option<HashMap<String, bool>>,
        /// Chapters the user explicitly asked to have re-translated (chapter
        /// review view): spine chapter_ids whose already-written files are
        /// dropped so the run redoes them. Distinct from `chapter_overrides` —
        /// re-ticking an already-selected chapter does not change its override,
        /// so the override diff alone would clear nothing and the run would skip
        /// it on file existence. None/omitted = today's behaviour.
        #[serde(skip_serializing_if = "Option::is_none")]
        retranslate_chapter_ids: Option<Vec<String>>,
        /// Build a fresh glossary from the chosen chapters only (the picker's
        /// selection, decided as the run decides it) instead of the whole
        /// book. None/false = whole book, today's behaviour. A glossary built
        /// this way is topped up by later runs whatever they send here — see
        /// docs/GLOSSARY_CHAPTER_SCOPE_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_scope: Option<bool>,
        /// Confirmed intra-document chapter boundaries (D-196). See Start.
        #[serde(skip_serializing_if = "Option::is_none")]
        resplit_boundaries: Option<Vec<serde_json::Value>>,
        /// Which extraction fields the user asked Pass 1a to collect
        /// (`names`, `terms`, `idiomatic_phrases`, `name_renderings`).
        /// Omitted = every field, which is the behaviour of every run before
        /// this existed. Stored on the glossary, because a Continue cannot
        /// re-derive it: `GlossaryInfo.extract_model` falls back from `names`
        /// to `terms`, so a terms-only book would otherwise be billed for a
        /// names extraction its owner declined.
        #[serde(skip_serializing_if = "Option::is_none")]
        collect_fields: Option<Vec<String>>,
        /// Pre-run cost estimate in USD — see `Start`.
        #[serde(skip_serializing_if = "Option::is_none")]
        cost_estimate_usd: Option<f64>,
    },
    /// Generate a glossary ONLY (Pass 1a + optional 1b), then end. Step 1 of the
    /// glossary-editor flow: registers the book, writes <epub_id>/glossary.json,
    /// and surfaces epub_id in job state so the frontend can edit it (get_glossary
    /// + save_glossary) before starting translation against the same epub_id.
    StartGlossary {
        job_id: String,
        epub_path: String,
        target: String,
        /// Override model for glossary Pass 1a (fast extraction).
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_fast_model: Option<String>,
        /// Override model for glossary Pass 1b (style analysis).
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_style_model: Option<String>,
        /// How invented names built from ordinary words are handled:
        /// "domesticate" (carry the meaning across), "preserve" (keep the
        /// source form), or absent = the model judges each one, which is the
        /// behaviour from before this control existed. Reaches the extraction
        /// AND the translate prompt, so it also governs names the glossary
        /// never captured.
        #[serde(skip_serializing_if = "Option::is_none")]
        name_policy: Option<String>,
        /// When false, skip Pass 1b (voice & style analysis). Defaults to true in Python.
        #[serde(skip_serializing_if = "Option::is_none")]
        deep_analysis: Option<bool>,
        /// When true, read the whole book for terminology instead of Pass 1a's
        /// sample. Defaults to FALSE in Python — see `Start::deep_terms`.
        #[serde(skip_serializing_if = "Option::is_none")]
        deep_terms: Option<bool>,
        /// Continue an earlier volume's glossary instead of building one from
        /// scratch: its names, terms and voice are carried over, and — when
        /// Auto-glossary is on — this book's own Pass 1a runs and the two are
        /// merged (earlier volume wins on a conflict). `None` for an ordinary
        /// run.
        #[serde(skip_serializing_if = "Option::is_none")]
        series_seed_epub_id: Option<String>,
        /// Auto-glossary. Only ever `Some(false)` alongside a seed — that pair
        /// means "carry the earlier volume over, read nothing new" (free).
        /// Omitted for an ordinary run; Python defaults it to true.
        #[serde(skip_serializing_if = "Option::is_none")]
        auto_glossary: Option<bool>,
        /// Confirmed intra-document chapter boundaries (D-196). See `Start`.
        ///
        /// This command registers a fresh book exactly like `Start` does, and the
        /// re-split is materialised ONCE — in the upload preflight, before
        /// `new_book()`. Missing the field here did not delay the split, it lost
        /// it: `_handle_start_glossary` has parsed `resplit_boundaries` since
        /// D-196 and could never receive one, so every book registered through
        /// the review-glossary pause (opt-out, hence the default path whenever a
        /// glossary is built) was stored as the monolith the user had just split.
        #[serde(skip_serializing_if = "Option::is_none")]
        resplit_boundaries: Option<Vec<serde_json::Value>>,
        /// Which extraction fields the user asked Pass 1a to collect
        /// (`names`, `terms`, `idiomatic_phrases`, `name_renderings`).
        /// Omitted = every field, which is the behaviour of every run before
        /// this existed. Stored on the glossary, because a Continue cannot
        /// re-derive it: `GlossaryInfo.extract_model` falls back from `names`
        /// to `terms`, so a terms-only book would otherwise be billed for a
        /// names extraction its owner declined.
        #[serde(skip_serializing_if = "Option::is_none")]
        collect_fields: Option<Vec<String>>,
        /// Send this glossary run to the provider's batch queue instead of
        /// running it now: half the price, at the cost of a wait measured in
        /// minutes-to-hours rather than seconds.
        ///
        /// Only the standalone glossary job carries it. The glossary phase
        /// INSIDE a translation must never take that path — it would put a
        /// 24-hour SLA in the middle of a run the user is watching — which is
        /// why this field is on `StartGlossary` and not on `Start`.
        ///
        /// Omitted for every existing caller; Python defaults it to false, and
        /// falls back to realtime whenever the batch cannot be had (a provider
        /// with no integration, a custom endpoint, a run that also wants Pass
        /// 1a). The user asked for a cheaper glossary, not a different one.
        #[serde(skip_serializing_if = "Option::is_none")]
        batch: Option<bool>,
        /// The picker's selection, for `glossary_scope` below. Unread by this
        /// job unless that is true: an unscoped glossary reads the whole book.
        #[serde(skip_serializing_if = "Option::is_none")]
        chapter_overrides: Option<HashMap<String, bool>>,
        /// Build the glossary from the chosen chapters only. See `Start`.
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_scope: Option<bool>,
        /// Reasoning level for DeepSeek models on this job — see `Start`.
        #[serde(skip_serializing_if = "Option::is_none")]
        deepseek_thinking: Option<String>,
        /// Reasoning level for OpenAI models on this job's TRANSLATE pass.
        /// Off/Low/High; `low` is the default and today's pinned behaviour.
        /// Deliberately narrower than DeepSeek's twin — polish and the
        /// glossary keep the pin whatever this says. See
        /// docs/OPENAI_REASONING_CHOICE_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        openai_reasoning: Option<String>,
        /// Whether Anthropic models may think on this job's translate/polish
        /// pass: "on" or "off" (default). Reaches only the two models that
        /// think unless told not to — Sonnet 5 and Opus 5. A boolean rather
        /// than a level because their on-lever has none: "adaptive" is the
        /// model deciding per request, not a depth we choose. Absent means off;
        /// Python resolves anything unrecognised the same way. Never reaches
        /// the glossary passes or the critic.
        /// See docs/OPUS_5_INVESTIGATION.md §9.
        #[serde(skip_serializing_if = "Option::is_none")]
        anthropic_thinking: Option<String>,
        /// Thinking level for Gemini 3.8 Flash on this job's TRANSLATE pass:
        /// "low" (default, what Libyx always sent), "medium" or "high". Reaches
        /// that one model and that one pass — polish, the glossary and the
        /// reviewer keep their pins. Absent or unrecognised means low.
        /// See docs/GEMINI_38_FLASH_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        gemini_thinking: Option<String>,
    },
    /// Standalone polish on an existing translate job's work-dir.
    /// Requires source.epub + chapters/*.xhtml + glossary.json to be present.
    /// Writes to <epub_id>/polish_output.epub, then copies to output_path if given.
    StartPolish {
        job_id: String,
        epub_id: String,
        target_language: String,
        model: String,
        intensity: String,
        custom_instructions: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        output_path: Option<String>,
        /// Override critic model. None = use default (Haiku 4.5).
        #[serde(skip_serializing_if = "Option::is_none")]
        critic_model: Option<String>,
        /// When true, skip the critic phase entirely.
        #[serde(skip_serializing_if = "Option::is_none")]
        critic_disable: Option<bool>,
        /// "Guide" mode: run the critic for steering only — polish every
        /// chapter in full (no skip, no block narrowing), feedback only.
        #[serde(skip_serializing_if = "Option::is_none")]
        critic_guidance_only: Option<bool>,
        /// When true, inject a reader-facing "About this translation"
        /// analysis afterword built from the critic findings.
        #[serde(skip_serializing_if = "Option::is_none")]
        include_analysis: Option<bool>,
        /// When true, delete existing polish_chapters/ files before starting.
        #[serde(skip_serializing_if = "Option::is_none")]
        force_fresh: Option<bool>,
        /// LLM sampling temperature for the polish pass (0.0–2.0). Default: 1.0.
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_temperature: Option<f64>,
        /// Reasoning level for DeepSeek models on this job — see `Start`.
        #[serde(skip_serializing_if = "Option::is_none")]
        deepseek_thinking: Option<String>,
        /// Reasoning level for OpenAI models on this job's TRANSLATE pass.
        /// Off/Low/High; `low` is the default and today's pinned behaviour.
        /// Deliberately narrower than DeepSeek's twin — polish and the
        /// glossary keep the pin whatever this says. See
        /// docs/OPENAI_REASONING_CHOICE_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        openai_reasoning: Option<String>,
        /// Whether Anthropic models may think on this job's translate/polish
        /// pass: "on" or "off" (default). Reaches only the two models that
        /// think unless told not to — Sonnet 5 and Opus 5. A boolean rather
        /// than a level because their on-lever has none: "adaptive" is the
        /// model deciding per request, not a depth we choose. Absent means off;
        /// Python resolves anything unrecognised the same way. Never reaches
        /// the glossary passes or the critic.
        /// See docs/OPUS_5_INVESTIGATION.md §9.
        #[serde(skip_serializing_if = "Option::is_none")]
        anthropic_thinking: Option<String>,
        /// Thinking level for Gemini 3.8 Flash on this job's TRANSLATE pass:
        /// "low" (default, what Libyx always sent), "medium" or "high". Reaches
        /// that one model and that one pass — polish, the glossary and the
        /// reviewer keep their pins. Absent or unrecognised means low.
        /// See docs/GEMINI_38_FLASH_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        gemini_thinking: Option<String>,
        /// When true, append a Libyx colophon page to the output EPUB.
        #[serde(skip_serializing_if = "Option::is_none")]
        include_colophon: Option<bool>,
        /// How many chapters the polish pass may run at once. DeepSeek only;
        /// Python degrades it to 1 on every other provider and caps it at that
        /// provider's in-flight limit. Absent/None means one at a time, i.e.
        /// the behaviour before this field existed. Gated on the POLISH model,
        /// not the translate one — the wave lives in the polish loop. Only on
        /// `StartPolish`: the batch twin submits every chapter at once and the
        /// preview polishes one, so neither has a wave to size.
        #[serde(skip_serializing_if = "Option::is_none")]
        chapter_concurrency: Option<u32>,
        /// Pre-run cost estimate in USD — see `Start`. A polish run carries its
        /// own quote: it is a separate purchase, on a model that is often not
        /// the translate one, and `polish_summary.json` is where it lands.
        #[serde(skip_serializing_if = "Option::is_none")]
        cost_estimate_usd: Option<f64>,
    },
    /// Polish-preview job: polish ONE already-translated chapter as a
    /// before/after quality sample, on an existing translate job's work-dir.
    /// Requires source.epub + chapters/*.xhtml.  No critic, no output EPUB —
    /// writes the translated + polished chapter under <epub_id>/polish_preview/.
    StartPolishPreview {
        job_id: String,
        epub_id: String,
        target_language: String,
        model: String,
        intensity: String,
        custom_instructions: String,
        /// LLM sampling temperature for the polish pass (0.0–2.0). Default: 1.0.
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_temperature: Option<f64>,
        /// Reasoning level for DeepSeek models on this job — see `Start`.
        #[serde(skip_serializing_if = "Option::is_none")]
        deepseek_thinking: Option<String>,
        /// Reasoning level for OpenAI models on this job's TRANSLATE pass.
        /// Off/Low/High; `low` is the default and today's pinned behaviour.
        /// Deliberately narrower than DeepSeek's twin — polish and the
        /// glossary keep the pin whatever this says. See
        /// docs/OPENAI_REASONING_CHOICE_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        openai_reasoning: Option<String>,
        /// Whether Anthropic models may think on this job's translate/polish
        /// pass: "on" or "off" (default). Reaches only the two models that
        /// think unless told not to — Sonnet 5 and Opus 5. A boolean rather
        /// than a level because their on-lever has none: "adaptive" is the
        /// model deciding per request, not a depth we choose. Absent means off;
        /// Python resolves anything unrecognised the same way. Never reaches
        /// the glossary passes or the critic.
        /// See docs/OPUS_5_INVESTIGATION.md §9.
        #[serde(skip_serializing_if = "Option::is_none")]
        anthropic_thinking: Option<String>,
        /// Thinking level for Gemini 3.8 Flash on this job's TRANSLATE pass:
        /// "low" (default, what Libyx always sent), "medium" or "high". Reaches
        /// that one model and that one pass — polish, the glossary and the
        /// reviewer keep their pins. Absent or unrecognised means low.
        /// See docs/GEMINI_38_FLASH_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        gemini_thinking: Option<String>,
    },
    /// Batch-mode polish on an existing translate job's work-dir.
    /// Mirrors StartPolish but submits to the Anthropic Messages-Batches API and
    /// returns immediately.  output_path is required — the save dialog must be
    /// shown before submit since the user may not be present at finalization.
    StartPolishBatch {
        job_id: String,
        epub_id: String,
        target_language: String,
        model: String,
        intensity: String,
        custom_instructions: String,
        output_path: String,
        /// Override critic model. None = use default (Haiku 4.5).
        #[serde(skip_serializing_if = "Option::is_none")]
        critic_model: Option<String>,
        /// When true, skip the critic phase entirely.
        #[serde(skip_serializing_if = "Option::is_none")]
        critic_disable: Option<bool>,
        /// Guide mode: run the critic for steering only — polish every chapter
        /// with no block narrowing. Mirrors StartPolish.
        #[serde(skip_serializing_if = "Option::is_none")]
        critic_guidance_only: Option<bool>,
        /// Build + inject the "About this translation" analysis afterword.
        #[serde(skip_serializing_if = "Option::is_none")]
        include_analysis: Option<bool>,
        /// When true, delete existing polish_chapters/ files before starting.
        #[serde(skip_serializing_if = "Option::is_none")]
        force_fresh: Option<bool>,
        /// LLM sampling temperature for the polish pass (0.0–2.0). Default: 1.0.
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_temperature: Option<f64>,
        /// Reasoning level for DeepSeek models on this job — see `Start`.
        #[serde(skip_serializing_if = "Option::is_none")]
        deepseek_thinking: Option<String>,
        /// Reasoning level for OpenAI models on this job's TRANSLATE pass.
        /// Off/Low/High; `low` is the default and today's pinned behaviour.
        /// Deliberately narrower than DeepSeek's twin — polish and the
        /// glossary keep the pin whatever this says. See
        /// docs/OPENAI_REASONING_CHOICE_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        openai_reasoning: Option<String>,
        /// Whether Anthropic models may think on this job's translate/polish
        /// pass: "on" or "off" (default). Reaches only the two models that
        /// think unless told not to — Sonnet 5 and Opus 5. A boolean rather
        /// than a level because their on-lever has none: "adaptive" is the
        /// model deciding per request, not a depth we choose. Absent means off;
        /// Python resolves anything unrecognised the same way. Never reaches
        /// the glossary passes or the critic.
        /// See docs/OPUS_5_INVESTIGATION.md §9.
        #[serde(skip_serializing_if = "Option::is_none")]
        anthropic_thinking: Option<String>,
        /// Thinking level for Gemini 3.8 Flash on this job's TRANSLATE pass:
        /// "low" (default, what Libyx always sent), "medium" or "high". Reaches
        /// that one model and that one pass — polish, the glossary and the
        /// reviewer keep their pins. Absent or unrecognised means low.
        /// See docs/GEMINI_38_FLASH_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        gemini_thinking: Option<String>,
        /// When true, append a Libyx colophon page to the output EPUB.
        #[serde(skip_serializing_if = "Option::is_none")]
        include_colophon: Option<bool>,
        /// Pre-run cost estimate in USD — see `Start` and `StartPolish`.
        #[serde(skip_serializing_if = "Option::is_none")]
        cost_estimate_usd: Option<f64>,
    },
    /// Preview-chapter job: translate one chapter as a quality/cost sanity check.
    /// All settings are inherited from the Translate-tab state (model, lang, etc.).
    StartPreview {
        job_id: String,
        /// Path to a fresh EPUB to register. Omitted when `epub_id` reuses an
        /// already-registered book (the review-glossary pause builds + promotes
        /// the glossary under an epub_id, then the preview reuses it).
        #[serde(skip_serializing_if = "Option::is_none")]
        epub_path: Option<String>,
        /// Reuse an already-registered book so its (edited) glossary.json is
        /// picked up by _prepare_preview_glossary's reuse branch — no
        /// re-extraction. Mutually exclusive with a fresh `epub_path`.
        #[serde(skip_serializing_if = "Option::is_none")]
        epub_id: Option<String>,
        target_language: String,
        model: String,
        enable_glossary: bool,
        enable_voice_analysis: bool,
        enable_polish: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_fast_model: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        glossary_style_model: Option<String>,
        /// How invented names built from ordinary words are handled:
        /// "domesticate" (carry the meaning across), "preserve" (keep the
        /// source form), or absent = the model judges each one, which is the
        /// behaviour from before this control existed. Reaches the extraction
        /// AND the translate prompt, so it also governs names the glossary
        /// never captured.
        #[serde(skip_serializing_if = "Option::is_none")]
        name_policy: Option<String>,
        /// When true, read the whole book for terminology instead of Pass 1a's
        /// sample. The preview PROMOTES its glossary to the book's own, so a
        /// preview that dropped this flag would hand the full run a glossary
        /// built without the term pass — and the reuse rule means the full run
        /// never rebuilds it. See `Start::deep_terms`.
        #[serde(skip_serializing_if = "Option::is_none")]
        deep_terms: Option<bool>,
        /// Carry an earlier volume's glossary into this one. Same reason as
        /// `deep_terms` above, one step worse: the promoted glossary is what the
        /// full run reuses, and its idempotency check returns before
        /// `apply_series_seed` is reached — so a preview that dropped the seed
        /// did not merely show a sample without the carry-over, it locked the
        /// finished book out of one. See `Start::series_seed_epub_id`.
        #[serde(skip_serializing_if = "Option::is_none")]
        series_seed_epub_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_model: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_intensity: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_custom_instructions: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        translate_custom_instructions: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_critic_disable: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        bilingual_mode: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        bilingual_order: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        translate_temperature: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        polish_temperature: Option<f64>,
        /// Reasoning level for DeepSeek models on this job — see `Start`.
        #[serde(skip_serializing_if = "Option::is_none")]
        deepseek_thinking: Option<String>,
        /// Reasoning level for OpenAI models on this job's TRANSLATE pass.
        /// Off/Low/High; `low` is the default and today's pinned behaviour.
        /// Deliberately narrower than DeepSeek's twin — polish and the
        /// glossary keep the pin whatever this says. See
        /// docs/OPENAI_REASONING_CHOICE_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        openai_reasoning: Option<String>,
        /// Whether Anthropic models may think on this job's translate/polish
        /// pass: "on" or "off" (default). Reaches only the two models that
        /// think unless told not to — Sonnet 5 and Opus 5. A boolean rather
        /// than a level because their on-lever has none: "adaptive" is the
        /// model deciding per request, not a depth we choose. Absent means off;
        /// Python resolves anything unrecognised the same way. Never reaches
        /// the glossary passes or the critic.
        /// See docs/OPUS_5_INVESTIGATION.md §9.
        #[serde(skip_serializing_if = "Option::is_none")]
        anthropic_thinking: Option<String>,
        /// Thinking level for Gemini 3.8 Flash on this job's TRANSLATE pass:
        /// "low" (default, what Libyx always sent), "medium" or "high". Reaches
        /// that one model and that one pass — polish, the glossary and the
        /// reviewer keep their pins. Absent or unrecognised means low.
        /// See docs/GEMINI_38_FLASH_INVESTIGATION.md.
        #[serde(skip_serializing_if = "Option::is_none")]
        gemini_thinking: Option<String>,
        /// Confirmed intra-document chapter boundaries (D-196). See `Start`.
        ///
        /// Only meaningful alongside a fresh `epub_path` — a preview that reuses
        /// an `epub_id` targets a book that is already registered, and the
        /// re-split can only happen at registration. Same loss as
        /// `StartGlossary`: the preview registers the book the full run then
        /// reuses, so a dropped split here is permanent for that book.
        #[serde(skip_serializing_if = "Option::is_none")]
        resplit_boundaries: Option<Vec<serde_json::Value>>,
        /// Which extraction fields the user asked Pass 1a to collect
        /// (`names`, `terms`, `idiomatic_phrases`, `name_renderings`).
        /// Omitted = every field, which is the behaviour of every run before
        /// this existed. Stored on the glossary, because a Continue cannot
        /// re-derive it: `GlossaryInfo.extract_model` falls back from `names`
        /// to `terms`, so a terms-only book would otherwise be billed for a
        /// names extraction its owner declined.
        #[serde(skip_serializing_if = "Option::is_none")]
        collect_fields: Option<Vec<String>>,
    },
    /// Delete the preview/ subdirectory for epub_id.  Fire-and-forget; no job_id.
    DiscardPreview {
        epub_id: String,
    },
    /// Recover a previously-aborted batch (Library "Recover" action): re-run
    /// finalize in salvage mode for an already-registered book.
    RecoverBatch {
        job_id: String,
        epub_id: String,
        /// Optional per-block-rescue model override (same provider, e.g. a
        /// heavier model). None = reuse the original batch model.
        #[serde(skip_serializing_if = "Option::is_none")]
        model: Option<String>,
    },
    Cancel {
        job_id: String,
    },
    Shutdown,
}

/// Inner state guarded by one Mutex so `child` and `terminated` can be
/// replaced atomically during a sidecar respawn (D-025).
pub struct InnerSidecarState {
    /// The running sidecar process, or `None` before first spawn.
    pub child: Option<CommandChild>,
    /// Signalled by the drain task on `CommandEvent::Terminated`.
    /// A fresh `Arc<Notify::new()>` is allocated for each spawn so a respawn
    /// doesn't accidentally unblock a waiter on the previous process.
    pub terminated: Arc<Notify>,
    /// True while `respawn_sidecar` is mid-flight (between taking the old child
    /// and storing the new one). Lazy-spawn callsites in start_* commands must
    /// check this and fail fast — otherwise the ~5 s shutdown-wait window in
    /// respawn would let them spawn a parallel sidecar (TOCTOU).
    pub respawning: bool,
}

/// Tauri-managed state holding the running sidecar child process.
///
/// `None` until the first `start_translation` command. Re-used across calls
/// so the sidecar startup overhead (~12 s) is paid once per app session.
///
/// Both `child` and `terminated` live inside one `Mutex` so a respawn
/// (triggered by `save_key` — D-025) can swap them atomically without a
/// TOCTOU window between the two fields.
pub struct SidecarState {
    /// `Arc` so the stdout/stderr drain task spawned in `spawn_sidecar` can hold
    /// a clone and null out `child` the instant the process dies (see there).
    pub inner: Arc<Mutex<InnerSidecarState>>,
}

impl Default for SidecarState {
    fn default() -> Self {
        Self {
            inner: Arc::new(Mutex::new(InnerSidecarState {
                child: None,
                terminated: Arc::new(Notify::new()),
                respawning: false,
            })),
        }
    }
}

/// Error returned by lazy-spawn callsites when a respawn is in progress.
/// The frontend should treat this as transient and retry after a short delay.
pub const RESPAWN_IN_PROGRESS_ERR: &str =
    "Sidecar is restarting (likely after a key save) — please retry in a moment.";

/// Spawn the `libyx-sidecar` binary and wire its stdout+stderr to a log file.
///
/// stdout and stderr are drained by a background tokio task — without this the
/// pipe buffer fills and the sidecar stalls.  Log lands in
/// `<state_db_dir>/logs/sidecar-<unix_timestamp>.log`.
///
/// `terminated` is signalled once when the process exits (drain task sees
/// `CommandEvent::Terminated`).  Pass a clone of `SidecarState::terminated`.
/// Build a sidecar `Command`.
///
/// **Every spawn of `libyx-sidecar` must come from here, and that is the whole
/// point of the function** (D-667). While two EPUB backends existed the
/// selected one was injected here as an environment variable read from
/// `epub_backend.txt` (D-665), and the twenty-two one-shot commands in
/// `lib.rs` (assess, rebuild, export, resplit, source preview, chapter and
/// book edits, …) each built their own `Command` and silently ran the other
/// backend. The switch is gone since D-671 — there is one backend — but the
/// seam stays, because anything that has to reach every sidecar process
/// (a key, a flag, a working directory) has one place to be added and no
/// way to miss a spawn.
///
/// A helper cannot stop a new call site from calling `.sidecar(…)` directly,
/// so `tests/test_sidecar_spawns_go_through_one_seam.py` fails the build when
/// one does.
pub fn sidecar_command(app: &AppHandle) -> Result<Command, String> {
    app.shell()
        .sidecar("libyx-sidecar")
        .map_err(|e| format!("sidecar config error: {e}"))
}

pub fn spawn_sidecar(
    app: &AppHandle,
    inner: Arc<Mutex<InnerSidecarState>>,
    terminated: Arc<Notify>,
) -> Result<CommandChild, String> {
    let log_dir = db::state_db_path()
        .parent()
        .ok_or("state_db_path has no parent directory")?
        .join("logs");
    fs::create_dir_all(&log_dir)
        .map_err(|e| format!("cannot create sidecar log dir {log_dir:?}: {e}"))?;

    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let log_path = log_dir.join(format!("sidecar-{ts}.log"));
    let log_file = Arc::new(Mutex::new(
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("cannot open sidecar log {log_path:?}: {e}"))?,
    ));

    let (mut rx, child) = keychain::inject_keychain_keys(sidecar_command(app)?)
        .spawn()
    .map_err(|e| format!("sidecar spawn failed: {e}"))?;

    let log_clone = log_file.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            let line = match event {
                CommandEvent::Stdout(b) => {
                    format!("[stdout] {}\n", String::from_utf8_lossy(&b))
                }
                CommandEvent::Stderr(b) => {
                    format!("[stderr] {}\n", String::from_utf8_lossy(&b))
                }
                CommandEvent::Terminated(p) => {
                    // Signal the ExitRequested handler that Python has exited.
                    terminated.notify_one();
                    // Drop the dead child handle so the next start_* command
                    // lazy-respawns a fresh sidecar instead of writing to a
                    // broken pipe forever. Without this, a single sidecar crash
                    // wedges every future job into "stuck starting" until the
                    // app is relaunched. Guard with ptr_eq on `terminated`: a
                    // respawn allocates a new Notify and swaps in a new child,
                    // so an old drain task must NOT clear the new process.
                    let mut reconciled = None;
                    if let Ok(mut guard) = inner.lock() {
                        if Arc::ptr_eq(&guard.terminated, &terminated) {
                            guard.child = None;
                            let respawning = guard.respawning;
                            // Released before the DB write: reconciliation opens
                            // its own connection and must not hold the sidecar
                            // mutex, which every start_* command contends for.
                            drop(guard);
                            reconciled = Some(reconcile_after_sidecar_death(
                                &db::state_db_path(),
                                respawning,
                            ));
                        }
                    }
                    format!(
                        "[terminated] code={:?} signal={:?} reconciled={:?}\n",
                        p.code, p.signal, reconciled
                    )
                }
                _ => continue,
            };
            if let Ok(mut f) = log_clone.lock() {
                let _ = f.write_all(line.as_bytes());
            }
        }
    });

    Ok(child)
}

/// What the sidecar's death means for the rows it left behind.
///
/// Returns the number of `job_state` rows moved from `running` to
/// `interrupted`, or `None` when the death was a deliberate restart.
///
/// The drain task used to do nothing here but log, which made an OOM, a native
/// crash in a frozen dependency or an external kill completely invisible: the
/// job row went on saying `running`, `subscribe_progress` went on polling it
/// (its 30 s give-up counts only *missing* rows, and a stale one resets it), and
/// the user watched a progress bar that would never move again. Only quitting
/// and relaunching helped, because the sidecar's own start sweep was the one
/// thing that rewrote `running` → `interrupted` (R8).
///
/// A respawn is not a death. `respawn_sidecar` kills the process on purpose to
/// pick up a freshly saved key and brings a new one up within seconds; marking
/// its jobs interrupted would invent a failure the user never had.
///
/// Extracted from the `CommandEvent::Terminated` arm so the decision can be
/// tested — a `CommandChild` cannot be constructed in a test, but this can.
pub fn reconcile_after_sidecar_death(db_path: &Path, respawning: bool) -> Option<usize> {
    if respawning {
        return None;
    }
    match db::interrupt_orphaned_running_jobs(db_path) {
        Ok(n) => Some(n),
        // Never fatal: this runs on a background drain task with nobody to
        // report to, and a failure here leaves exactly the old behaviour.
        Err(_) => None,
    }
}

/// Serialize `cmd` as a JSON line and write it to `child`'s stdin.
pub fn write_stdin_command(child: &mut CommandChild, cmd: &SidecarCommand) -> Result<(), String> {
    let mut json =
        serde_json::to_string(cmd).map_err(|e| format!("JSON serialization failed: {e}"))?;
    json.push('\n');
    child
        .write(json.as_bytes())
        .map_err(|e| format!("stdin write failed: {e}"))
}

/// Gracefully restart the sidecar so a freshly saved API key takes effect.
///
/// # Sequence
///
/// 1. Lock `state.inner`, check `child.is_some()`.  If `None`, return `Ok(())`
///    immediately (sidecar was never spawned; next `start_translation` will pick
///    up the new key naturally).
/// 2. Set `respawning = true` and pre-allocate `new_terminated`, swapping it
///    into `inner.terminated` so any future `ExitRequested` handler that clones
///    `terminated` will get the notify for the *new* process, not the old one.
/// 3. Take `inner.child` (sets it to `None`) and drop the lock.
///    `inner.child == None` from here until step 6, but `respawning == true`
///    guards against parallel spawn attempts from `start_*` commands.
/// 4. Send `{"cmd":"shutdown"}` to the old process (outside the lock — sync).
/// 5. Await `old_terminated.notified()` with a 5 s timeout.  On timeout,
///    SIGKILL the old process.
/// 6. Spawn a fresh sidecar with `new_terminated`.
/// 7. Re-lock, store the new child, clear `respawning`. The flag is cleared
///    even on spawn failure so the next `start_*` call can attempt a fresh
///    spawn instead of being blocked indefinitely.
pub async fn respawn_sidecar(app: &AppHandle, state: &SidecarState) -> Result<(), String> {
    // Steps 1-3: extract old state atomically under the lock.
    let (mut old_child, old_terminated, new_terminated) = {
        let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
        if guard.child.is_none() {
            return Ok(());
        }
        if guard.respawning {
            return Err("Sidecar respawn already in progress.".to_string());
        }
        guard.respawning = true;
        let old_terminated = guard.terminated.clone();
        let new_terminated = Arc::new(Notify::new());
        guard.terminated = new_terminated.clone(); // inner keeps clone for ExitRequested
        let old_child = guard.child.take().unwrap();
        (old_child, old_terminated, new_terminated)
    }; // lock released — respawning=true protects the inner.child==None window

    // Step 4: send shutdown outside the lock.
    write_stdin_command(&mut old_child, &SidecarCommand::Shutdown).ok();

    // Step 5: await termination with 5 s timeout; SIGKILL on timeout.
    let timed_out = tokio::time::timeout(Duration::from_secs(5), old_terminated.notified())
        .await
        .is_err();
    if timed_out {
        old_child.kill().ok(); // consumes old_child
    }
    // non-timeout: old_child dropped here (process already exited)

    // Step 6: spawn replacement (new_terminated moves into the drain task).
    let spawn_result = spawn_sidecar(app, state.inner.clone(), new_terminated);

    // Step 7: re-lock; always clear `respawning` before returning so a spawn
    // failure doesn't permanently lock out future start_* commands.
    let mut guard = state.inner.lock().map_err(|e| e.to_string())?;
    guard.respawning = false;
    match spawn_result {
        Ok(new_child) => {
            guard.child = Some(new_child);
            Ok(())
        }
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_value(cmd: &SidecarCommand) -> serde_json::Value {
        serde_json::from_str(&serde_json::to_string(cmd).unwrap()).unwrap()
    }

    // ── The sidecar dying mid-run (R8) ────────────────────────────────────

    /// Seed the four shapes a `running` row can have when Python dies.
    fn seed_running_rows(db_path: &Path) {
        let conn = rusqlite::Connection::open(db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE job_state (
                job_id     TEXT PRIMARY KEY,
                status     TEXT,
                epub_id    TEXT,
                job_kind   TEXT,
                updated_at REAL NOT NULL
             );
             CREATE TABLE batch_state (job_id TEXT, status TEXT);
             CREATE TABLE glossary_batch_state (job_id TEXT, status TEXT);
             -- A realtime translate: nothing but the dead process was running it.
             INSERT INTO job_state VALUES ('jreal','running','b1','translate',1.0);
             -- Work sitting at a provider outlives the process that submitted it.
             INSERT INTO job_state VALUES ('jbatch','running','b2','translate',1.0);
             INSERT INTO batch_state VALUES ('jbatch','polling');
             INSERT INTO job_state VALUES ('jchain','running','b3','glossary',1.0);
             INSERT INTO glossary_batch_state VALUES ('jchain','ready_to_collect');
             -- A scratch preview must never reach the banner; its Discard
             -- deletes the whole underlying book.
             INSERT INTO job_state VALUES ('jprev','running','b4','polish_preview',1.0);
             -- Already finished before the death.
             INSERT INTO job_state VALUES ('jdone','complete','b5','translate',1.0);",
        )
        .unwrap();
    }

    fn status_of(db_path: &Path, job: &str) -> String {
        rusqlite::Connection::open(db_path)
            .unwrap()
            .query_row(
                "SELECT status FROM job_state WHERE job_id = ?1",
                [job],
                |r| r.get(0),
            )
            .unwrap()
    }

    #[test]
    fn a_dead_sidecar_interrupts_only_the_rows_nothing_else_is_running() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        seed_running_rows(&db_path);

        assert_eq!(
            reconcile_after_sidecar_death(&db_path, false),
            Some(1),
            "exactly the realtime run is orphaned by the death"
        );

        assert_eq!(
            status_of(&db_path, "jreal"),
            "interrupted",
            "the frozen progress screen is unfrozen by this row and nothing else; \
             `interrupted` is also what makes Resume and the banner reachable"
        );
        for job in ["jbatch", "jchain", "jprev"] {
            assert_eq!(
                status_of(&db_path, job),
                "running",
                "{job} must survive: its work is at a provider, or it is a \
                 scratch preview whose banner would delete a real book"
            );
        }
        assert_eq!(status_of(&db_path, "jdone"), "complete");
    }

    /// A respawn kills the process on purpose and brings a new one up in
    /// seconds. Reporting that as an interrupted run invents a failure.
    #[test]
    fn a_deliberate_respawn_reconciles_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        seed_running_rows(&db_path);

        assert_eq!(reconcile_after_sidecar_death(&db_path, true), None);
        assert_eq!(
            status_of(&db_path, "jreal"),
            "running",
            "a key save must not mark the job the user is watching as interrupted"
        );
    }

    /// The drain task has nobody to report to, so a bad DB must not panic it.
    #[test]
    fn a_missing_db_is_survivable() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nested").join("state.db");
        assert_eq!(reconcile_after_sidecar_death(&missing, false), None);
    }

    /// Read and write must name the same rows.
    ///
    /// `running_job_lost_on_quit` warns the user before a quit; this writer acts
    /// when the sidecar dies. They share `orphaned_running_predicate` precisely
    /// so they cannot drift — the mistake R6 was — and this is the assertion
    /// that the sharing is real rather than two copies that happen to agree.
    #[test]
    fn the_quit_warning_names_exactly_what_the_reconciler_flips() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        seed_running_rows(&db_path);

        let warned = db::running_job_lost_on_quit(&db_path).unwrap();
        assert_eq!(warned.as_deref(), Some("b1"), "the quit warning names jreal's book");

        reconcile_after_sidecar_death(&db_path, false);
        assert_eq!(
            db::running_job_lost_on_quit(&db_path).unwrap(),
            None,
            "after reconciliation there is nothing left to warn about"
        );
    }

    #[test]
    fn start_command_json_matches_python_parser() {
        let cmd = SidecarCommand::Start {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            chapter_concurrency: None,
            collect_fields: None,
            series_seed_epub_id: None,
            job_id: "job-1".into(),
            epub_path: Some("/tmp/book.epub".into()),
            epub_id: None,
            review_translation: None,
            review_model: None,
            chapter_overrides: None,
            retranslate_chapter_ids: None,
            glossary_scope: None,
            resplit_boundaries: None,
            target: "Swedish".into(),
            model: "mistral/mistral-small-latest".into(),
            glossary_mode: "off".into(),
            polish_mode: "off".into(),
            polish_intensity: "standard".into(),
            polish_custom_instructions: "".into(),
            translate_custom_instructions: "".into(),
            output_path: None,
            polish_model: None,
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            bilingual_mode: None,
            bilingual_order: None,
            translate_temperature: None,
            polish_temperature: None,
            skip_boilerplate: None,
            include_colophon: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["cmd"], "start");
        assert_eq!(v["job_id"], "job-1");
        assert_eq!(v["epub_path"], "/tmp/book.epub");
        assert_eq!(v["target"], "Swedish");
        assert_eq!(v["model"], "mistral/mistral-small-latest");
        assert_eq!(v["glossary_mode"], "off");
        assert_eq!(v["polish_mode"], "off");
        assert_eq!(v["polish_intensity"], "standard");
        assert_eq!(v["polish_custom_instructions"], "");
        assert_eq!(v["translate_custom_instructions"], "");
        // optional fields (None) are omitted — 10 required fields
        assert_eq!(v.as_object().unwrap().len(), 10);
    }

    #[test]
    fn start_command_with_output_path_includes_field() {
        let cmd = SidecarCommand::Start {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            chapter_concurrency: None,
            collect_fields: None,
            series_seed_epub_id: None,
            job_id: "job-1".into(),
            epub_path: Some("/tmp/book.epub".into()),
            epub_id: None,
            review_translation: None,
            review_model: None,
            chapter_overrides: None,
            retranslate_chapter_ids: None,
            glossary_scope: None,
            resplit_boundaries: None,
            target: "Swedish".into(),
            model: "mistral/mistral-small-latest".into(),
            glossary_mode: "off".into(),
            polish_mode: "off".into(),
            polish_intensity: "standard".into(),
            polish_custom_instructions: "".into(),
            translate_custom_instructions: "".into(),
            output_path: Some("/Users/you/Desktop/book (Swedish).epub".into()),
            polish_model: None,
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            bilingual_mode: None,
            bilingual_order: None,
            translate_temperature: None,
            polish_temperature: None,
            skip_boilerplate: None,
            include_colophon: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["output_path"], "/Users/you/Desktop/book (Swedish).epub");
        assert_eq!(v.as_object().unwrap().len(), 11);
    }

    #[test]
    fn start_command_carries_the_cost_estimate_under_the_name_python_reads() {
        // `_parse_cost_estimate` in cli/sidecar.py reads exactly this key, and a
        // silent rename on either side would not fail anything — it would just
        // stop writing receipts, on a field nothing else depends on. Pinned as a
        // literal here for the same reason D-331's pair of literals is.
        let cmd = SidecarCommand::Start {
            cost_estimate_usd: Some(2.5),
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            chapter_concurrency: None,
            collect_fields: None,
            series_seed_epub_id: None,
            job_id: "job-1".into(),
            epub_path: Some("/tmp/book.epub".into()),
            epub_id: None,
            review_translation: None,
            review_model: None,
            chapter_overrides: None,
            retranslate_chapter_ids: None,
            glossary_scope: None,
            resplit_boundaries: None,
            target: "Swedish".into(),
            model: "mistral/mistral-small-latest".into(),
            glossary_mode: "off".into(),
            polish_mode: "off".into(),
            polish_intensity: "standard".into(),
            polish_custom_instructions: "".into(),
            translate_custom_instructions: "".into(),
            output_path: None,
            polish_model: None,
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            bilingual_mode: None,
            bilingual_order: None,
            translate_temperature: None,
            polish_temperature: None,
            skip_boilerplate: None,
            include_colophon: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["cost_estimate_usd"], 2.5);
        assert_eq!(v.as_object().unwrap().len(), 11);
    }

    #[test]
    fn start_command_with_translate_temperature_includes_field() {
        let cmd = SidecarCommand::Start {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            chapter_concurrency: None,
            collect_fields: None,
            series_seed_epub_id: None,
            job_id: "job-1".into(),
            epub_path: Some("/tmp/book.epub".into()),
            epub_id: None,
            review_translation: None,
            review_model: None,
            chapter_overrides: None,
            retranslate_chapter_ids: None,
            glossary_scope: None,
            resplit_boundaries: None,
            target: "Swedish".into(),
            model: "claude-sonnet-4-6".into(),
            glossary_mode: "off".into(),
            polish_mode: "off".into(),
            polish_intensity: "standard".into(),
            polish_custom_instructions: "".into(),
            translate_custom_instructions: "".into(),
            output_path: None,
            polish_model: None,
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            bilingual_mode: None,
            bilingual_order: None,
            translate_temperature: Some(0.3),
            polish_temperature: None,
            skip_boilerplate: None,
            include_colophon: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["translate_temperature"], 0.3);
        assert_eq!(v.as_object().unwrap().len(), 11);
    }

    /// The wire name, pinned. Python reads `payload.get("deep_terms")`; serde
    /// drops an unknown key in silence at both ends, so a rename on either side
    /// turns the user's choice into a permanent `False` with nothing logged and
    /// nothing failing — the run just quietly builds the smaller glossary.
    #[test]
    fn start_command_serializes_deep_terms_under_the_key_python_reads() {
        let cmd = SidecarCommand::Start {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            chapter_concurrency: None,
            collect_fields: None,
            series_seed_epub_id: None,
            job_id: "job-1".into(),
            epub_path: Some("/tmp/book.epub".into()),
            epub_id: None,
            review_translation: None,
            review_model: None,
            chapter_overrides: None,
            retranslate_chapter_ids: None,
            glossary_scope: None,
            resplit_boundaries: None,
            target: "Swedish".into(),
            model: "mistral/mistral-small-latest".into(),
            glossary_mode: "auto".into(),
            polish_mode: "off".into(),
            polish_intensity: "standard".into(),
            polish_custom_instructions: "".into(),
            translate_custom_instructions: "".into(),
            output_path: None,
            polish_model: None,
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: Some(true),
            deep_analysis: None,
            bilingual_mode: None,
            bilingual_order: None,
            translate_temperature: None,
            polish_temperature: None,
            skip_boilerplate: None,
            include_colophon: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["deep_terms"], true);
        assert_eq!(v.as_object().unwrap().len(), 11);
    }

    /// Off is the default and has to STAY the default across the wire: the term
    /// pass is the one option billed per chapter, so an accidental `Some(false)`
    /// → `true` coercion anywhere would spend the user's money unasked.
    #[test]
    fn an_absent_deep_terms_is_omitted_so_python_defaults_it_off() {
        let cmd = SidecarCommand::StartGlossary {
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            collect_fields: None,
            job_id: "job-g".into(),
            epub_path: "/tmp/book.epub".into(),
            target: "Swedish".into(),
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            series_seed_epub_id: None,
            auto_glossary: None,
            batch: None,
            chapter_overrides: None,
            glossary_scope: None,
            resplit_boundaries: None,
        };
        let v = to_value(&cmd);
        assert!(v.get("deep_terms").is_none());
    }

    /// D-196 chapter detection, on the command that REGISTERS the book for the
    /// review-glossary pause. `_handle_start_glossary` has parsed
    /// `resplit_boundaries` since D-196 and this variant had no field to send
    /// one, so the parse was dead code and every book registered through the
    /// pause — the default path whenever a glossary is built — was stored as
    /// the monolith the user had just split. Nothing failed; the split was
    /// simply gone, with no record anywhere that it had been made.
    #[test]
    fn start_glossary_carries_resplit_boundaries_under_the_key_python_reads() {
        let cmd = SidecarCommand::StartGlossary {
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            collect_fields: None,
            job_id: "job-g".into(),
            epub_path: "/tmp/book.epub".into(),
            target: "Swedish".into(),
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            series_seed_epub_id: None,
            auto_glossary: None,
            batch: None,
            chapter_overrides: None,
            glossary_scope: None,
            resplit_boundaries: Some(vec![serde_json::json!({
                "block_index": 12, "title": "Chapter One", "kind": "heading", "anchor": "ch1"
            })]),
        };
        let v = to_value(&cmd);
        // The key name is the contract: `_parse_resplit_boundaries` reads
        // payload["resplit_boundaries"], and serde drops an unknown key in
        // silence at both ends — a rename here is this same bug again.
        assert_eq!(v["resplit_boundaries"][0]["block_index"], 12);
        assert_eq!(v["resplit_boundaries"][0]["title"], "Chapter One");
    }

    /// The batch flag on the command that owns it. `_handle_start_glossary`
    /// reads payload["batch"]; serde drops an unknown key in silence at both
    /// ends, so a rename here is D-196 again — the user picks the queue, the
    /// field never arrives, and the run quietly costs twice what was quoted.
    #[test]
    fn start_glossary_carries_the_batch_flag_under_the_key_python_reads() {
        let cmd = SidecarCommand::StartGlossary {
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            collect_fields: None,
            job_id: "job-g".into(),
            epub_path: "/tmp/book.epub".into(),
            target: "Swedish".into(),
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: Some(true),
            series_seed_epub_id: None,
            auto_glossary: Some(false),
            batch: Some(true),
            chapter_overrides: None,
            glossary_scope: None,
            resplit_boundaries: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["batch"], true);
    }

    /// Absent for every caller that does not ask for it, so Python's
    /// `payload.get("batch", False)` keeps the realtime behaviour every
    /// existing client has today. A `Some(false)` on the wire would mean the
    /// same thing, but an omitted key is what proves no caller was changed.
    #[test]
    fn start_glossary_without_batch_omits_the_field() {
        let cmd = SidecarCommand::StartGlossary {
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            collect_fields: None,
            job_id: "job-g".into(),
            epub_path: "/tmp/book.epub".into(),
            target: "Swedish".into(),
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            series_seed_epub_id: None,
            auto_glossary: None,
            batch: None,
            chapter_overrides: None,
            glossary_scope: None,
            resplit_boundaries: None,
        };
        let v = to_value(&cmd);
        assert!(v.get("batch").is_none());
    }

    /// The absent case, which must stay absent: an ordinary (non-monolith) book
    /// sends nothing, and `_parse_resplit_boundaries` returns None for a missing
    /// key — the preflight then registers the file byte-for-byte as dropped.
    #[test]
    fn start_glossary_without_resplit_boundaries_omits_the_field() {
        let cmd = SidecarCommand::StartGlossary {
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            collect_fields: None,
            job_id: "job-g".into(),
            epub_path: "/tmp/book.epub".into(),
            target: "Swedish".into(),
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            series_seed_epub_id: None,
            auto_glossary: None,
            batch: None,
            chapter_overrides: None,
            glossary_scope: None,
            resplit_boundaries: None,
        };
        let v = to_value(&cmd);
        assert!(v.get("resplit_boundaries").is_none());
    }

    /// Same field on the preview command, where the consequence is worse for the
    /// reason the seed and deep_terms notes on `StartPreview` give: the preview
    /// registers the book the full run reuses, so a monolith registered here can
    /// never be re-split.
    #[test]
    fn start_preview_carries_resplit_boundaries_under_the_key_python_reads() {
        let cmd = SidecarCommand::StartPreview {
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            collect_fields: None,
            job_id: "job-pv".into(),
            epub_path: Some("/tmp/book.epub".into()),
            epub_id: None,
            target_language: "Swedish".into(),
            model: "claude-sonnet-4-6".into(),
            enable_glossary: false,
            enable_voice_analysis: false,
            enable_polish: false,
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            series_seed_epub_id: None,
            polish_model: None,
            polish_intensity: None,
            polish_custom_instructions: None,
            translate_custom_instructions: None,
            polish_critic_disable: None,
            bilingual_mode: None,
            bilingual_order: None,
            translate_temperature: None,
            polish_temperature: None,
            resplit_boundaries: Some(vec![serde_json::json!({
                "block_index": 0, "title": "Prologue", "kind": "heading", "anchor": null
            })]),
        };
        let v = to_value(&cmd);
        assert_eq!(v["resplit_boundaries"][0]["block_index"], 0);
        assert_eq!(v["resplit_boundaries"][0]["title"], "Prologue");
    }

    #[test]
    fn start_batch_command_json_matches_python_parser() {
        let cmd = SidecarCommand::StartBatch {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            collect_fields: None,
            series_seed_epub_id: None,
            job_id: "job-batch".into(),
            epub_path: Some("/tmp/book.epub".into()),
            epub_id: None,
            review_translation: None,
            review_model: None,
            chapter_overrides: None,
            retranslate_chapter_ids: None,
            glossary_scope: None,
            resplit_boundaries: None,
            target: "Swedish".into(),
            model: "claude-haiku-4-5-20251001".into(),
            glossary_mode: "off".into(),
            output_path: "/Users/you/Desktop/book (Swedish).epub".into(),
            deep_analysis: None,
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            bilingual_mode: None,
            bilingual_order: None,
            translate_temperature: None,
            skip_boilerplate: None,
            include_colophon: None,
            translate_custom_instructions: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["cmd"], "start_batch");
        assert_eq!(v["job_id"], "job-batch");
        assert_eq!(v["epub_path"], "/tmp/book.epub");
        assert_eq!(v["target"], "Swedish");
        assert_eq!(v["model"], "claude-haiku-4-5-20251001");
        assert_eq!(v["glossary_mode"], "off");
        assert_eq!(v["output_path"], "/Users/you/Desktop/book (Swedish).epub");
        // None-fields are skipped by serde — only the 7 required fields appear
        assert_eq!(v.as_object().unwrap().len(), 7);
    }

    #[test]
    fn start_command_with_chapter_overrides_serializes_map() {
        let mut overrides = HashMap::new();
        overrides.insert("ch1".to_string(), false);
        overrides.insert("cover".to_string(), true);
        let cmd = SidecarCommand::Start {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            chapter_concurrency: None,
            collect_fields: None,
            series_seed_epub_id: None,
            job_id: "job-1".into(),
            epub_path: Some("/tmp/book.epub".into()),
            epub_id: None,
            review_translation: None,
            review_model: None,
            chapter_overrides: Some(overrides),
            retranslate_chapter_ids: None,
            glossary_scope: None,
            resplit_boundaries: None,
            target: "Swedish".into(),
            model: "claude-sonnet-4-6".into(),
            glossary_mode: "off".into(),
            polish_mode: "off".into(),
            polish_intensity: "standard".into(),
            polish_custom_instructions: "".into(),
            translate_custom_instructions: "".into(),
            output_path: None,
            polish_model: None,
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            bilingual_mode: None,
            bilingual_order: None,
            translate_temperature: None,
            polish_temperature: None,
            skip_boilerplate: None,
            include_colophon: None,
        };
        let v = to_value(&cmd);
        // Round-trips as a JSON object keyed by chapter_id → should_translate.
        assert_eq!(v["chapter_overrides"]["ch1"], false);
        assert_eq!(v["chapter_overrides"]["cover"], true);
        assert_eq!(v.as_object().unwrap().len(), 11);
    }

    #[test]
    fn start_command_without_chapter_overrides_omits_field() {
        let cmd = SidecarCommand::Start {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            chapter_concurrency: None,
            collect_fields: None,
            series_seed_epub_id: None,
            job_id: "job-1".into(),
            epub_path: Some("/tmp/book.epub".into()),
            epub_id: None,
            review_translation: None,
            review_model: None,
            chapter_overrides: None,
            retranslate_chapter_ids: None,
            glossary_scope: None,
            resplit_boundaries: None,
            target: "Swedish".into(),
            model: "claude-sonnet-4-6".into(),
            glossary_mode: "off".into(),
            polish_mode: "off".into(),
            polish_intensity: "standard".into(),
            polish_custom_instructions: "".into(),
            translate_custom_instructions: "".into(),
            output_path: None,
            polish_model: None,
            glossary_fast_model: None,
            glossary_style_model: None,
            name_policy: None,
            deep_terms: None,
            deep_analysis: None,
            bilingual_mode: None,
            bilingual_order: None,
            translate_temperature: None,
            polish_temperature: None,
            skip_boilerplate: None,
            include_colophon: None,
        };
        let v = to_value(&cmd);
        assert!(v.get("chapter_overrides").is_none());
        assert_eq!(v.as_object().unwrap().len(), 10);
    }

    #[test]
    fn start_polish_command_json_matches_python_parser() {
        let cmd = SidecarCommand::StartPolish {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            job_id: "job-p".into(),
            epub_id: "abc123def456".into(),
            target_language: "svenska".into(),
            model: "claude-sonnet-4-6".into(),
            intensity: "standard".into(),
            custom_instructions: "".into(),
            output_path: None,
            critic_model: None,
            critic_disable: None,
            critic_guidance_only: None,
            include_analysis: None,
            force_fresh: None,
            polish_temperature: None,
            include_colophon: None,
            chapter_concurrency: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["cmd"], "start_polish");
        assert_eq!(v["job_id"], "job-p");
        assert_eq!(v["epub_id"], "abc123def456");
        assert_eq!(v["target_language"], "svenska");
        assert_eq!(v["model"], "claude-sonnet-4-6");
        assert_eq!(v["intensity"], "standard");
        assert_eq!(v["custom_instructions"], "");
        // output_path=None is omitted — 7 fields
        assert_eq!(v.as_object().unwrap().len(), 7);
    }

    #[test]
    fn start_polish_with_output_path_includes_field() {
        let cmd = SidecarCommand::StartPolish {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            job_id: "job-p2".into(),
            epub_id: "abc123def456".into(),
            target_language: "svenska".into(),
            model: "claude-sonnet-4-6".into(),
            intensity: "light".into(),
            custom_instructions: "focus on dialogue".into(),
            output_path: Some("/Users/you/Desktop/Book (Polished).epub".into()),
            critic_model: None,
            critic_disable: None,
            critic_guidance_only: None,
            include_analysis: None,
            force_fresh: None,
            polish_temperature: None,
            include_colophon: None,
            chapter_concurrency: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["output_path"], "/Users/you/Desktop/Book (Polished).epub");
        assert_eq!(v.as_object().unwrap().len(), 8);
    }

    /// The wave size reaches the sidecar on the polish command, and only when
    /// the user asked for one — the `skip_serializing_if` is what keeps an
    /// untouched control off the wire, so Python's `.get()` sees None and the
    /// run stays one-at-a-time (D-390).
    #[test]
    fn start_polish_carries_chapter_concurrency_when_set() {
        let cmd = SidecarCommand::StartPolish {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            job_id: "job-p3".into(),
            epub_id: "abc123def456".into(),
            target_language: "svenska".into(),
            model: "deepseek/deepseek-v4-pro".into(),
            intensity: "standard".into(),
            custom_instructions: "".into(),
            output_path: None,
            critic_model: None,
            critic_disable: None,
            critic_guidance_only: None,
            include_analysis: None,
            force_fresh: None,
            polish_temperature: None,
            include_colophon: None,
            chapter_concurrency: Some(8),
        };
        let v = to_value(&cmd);
        assert_eq!(v["chapter_concurrency"], 8);
        assert_eq!(v.as_object().unwrap().len(), 8);
    }

    #[test]
    fn start_polish_batch_command_json_matches_python_parser() {
        let cmd = SidecarCommand::StartPolishBatch {
            cost_estimate_usd: None,
            deepseek_thinking: None,
            openai_reasoning: None,
            anthropic_thinking: None,
            gemini_thinking: None,
            job_id: "job-pb".into(),
            epub_id: "abc123def456".into(),
            target_language: "svenska".into(),
            model: "claude-sonnet-4-6".into(),
            intensity: "standard".into(),
            custom_instructions: "".into(),
            output_path: "/Users/you/Desktop/Book (Polished).epub".into(),
            critic_model: None,
            critic_disable: None,
            critic_guidance_only: None,
            include_analysis: None,
            force_fresh: None,
            polish_temperature: None,
            include_colophon: None,
        };
        let v = to_value(&cmd);
        assert_eq!(v["cmd"], "start_polish_batch");
        assert_eq!(v["job_id"], "job-pb");
        assert_eq!(v["epub_id"], "abc123def456");
        assert_eq!(v["target_language"], "svenska");
        assert_eq!(v["model"], "claude-sonnet-4-6");
        assert_eq!(v["intensity"], "standard");
        assert_eq!(v["custom_instructions"], "");
        assert_eq!(v["output_path"], "/Users/you/Desktop/Book (Polished).epub");
        assert_eq!(v.as_object().unwrap().len(), 8);
    }

    #[test]
    fn cancel_command_json_matches_python_parser() {
        let cmd = SidecarCommand::Cancel { job_id: "job-2".into() };
        let v = to_value(&cmd);
        assert_eq!(v["cmd"], "cancel");
        assert_eq!(v["job_id"], "job-2");
        assert_eq!(v.as_object().unwrap().len(), 2);
    }

    #[test]
    fn shutdown_command_json_matches_python_parser() {
        let cmd = SidecarCommand::Shutdown;
        let v = to_value(&cmd);
        assert_eq!(v["cmd"], "shutdown");
        // Python checks payload.get("cmd") only — no other fields expected
        assert_eq!(v.as_object().unwrap().len(), 1);
    }
}
