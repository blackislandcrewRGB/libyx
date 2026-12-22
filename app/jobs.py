"""Job entry points for glossary generation, translation, polish, and batch finalization.

Each public function is called by JobRunner (app/job_runner.py) in response to
Tauri IPC commands from the frontend. Job state is persisted in SQLite via
runner.set_state / runner.get_state so the Tauri polling loop can stream
progress to the UI.

Batch mode (translate_book_batch_job, finalize_batch_job, poll_batch_jobs)
submits work to provider batch APIs and polls for completion; the realtime
path (translate_book_job) is unchanged.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.job_runner import JobRunner

from app.epub_backend import Book, documents, is_nav
from dotenv import load_dotenv

from lxml import etree

from app.batch_marker import (
    _chunk_by_count_and_size,
    _split_marked_text,
    extract_chapter_markers,
    get_original_inner_html,
    parse_marked_response,
    reinsert_translations,
)
from app.bilingual import (
    apply_bilingual_expansion,
    css_href_for_chapter,
    make_bilingual_css_item,
)
from app.calibration import diff_pass_usage, emit_calibration_record
from app.source_script import residue_for_book
from app.batch_providers import (
    STATUS_CANCELLING,
    STATUS_COMPLETED,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PENDING,
    _strip_litellm_prefix,
    _sub_batch_char_budget,
    _sub_idx_from_cid,
    _submit_anthropic_polish_batch,
    _submit_gemini_polish_batch,
    _submit_mistral_polish_batch,
    _submit_openai_polish_batch,
    batch_failure_reason,
    batch_progress,
    cancel_batch_provider,
    check_batch_status,
    fetch_batch_results,
    gemini_model_health,
    get_api_key,
    load_latest_batch_raw,
    reports_live_progress,
    submit_batch_job,
    supports_batch,
)
from app.epub import (
    AllChaptersSkippedError,
    EmptyBookError,
    EpubParseError,
    UnreachableProseError,
    _build_toc_title_map,
    _read_spine_documents,
    assess_unreachable_prose,
    chapter_is_non_translatable,
    ensure_toc_uids,
    epub_safe_write,
    extract_book_chapters,
    extract_book_text,
    find_large_chapters,
    prune_toc_to_href,
    read_nav_landmarks,
    reinject_heads_in_output_epub,
    safe_read_epub,
    spine_documents_from_book,
)
from app.llm_cache import _cache_write_pays, set_cache_write_pays
from app.glossary import (
    PASS1A_FIELD_NAMES,
    PASS1B_SAMPLE_CHARS,
    FastGlossary,
    Glossary,
    build_glossary_fast,
    build_glossary_with_model,
    build_style_analysis_realtime,
    merge_glossaries,
    pass1a_fields_requested,
    pass1a_provenance,
    select_pass1a_samples,
    select_representative_samples,
)
from app.glossary_check import check_chapter_glossary, summarize
from app.env import read_env
from app.models import find_model
from app.model_preflight import (
    assert_models_live, ModelUnavailableError, preflight_target,
)
from app.custom_endpoint import CUSTOM_PROVIDER, is_custom_model
from app.language_check import chapter_plain_text, check_text as check_output_language
from app.colophon import (
    COLOPHON_GLOSSARY_LABELS,
    COLOPHON_INTENSITY_LABELS,
    COLOPHON_MODEL_LABELS,
    COLOPHON_MODE_LABELS,
    bcp47_to_english_name,
    build_colophon_xhtml,
    inject_colophon,
    replace_colophon_in_book,
)
from app.translation_notes import (
    build_afterword_xhtml,
    build_analysis_notes,
    inject_afterword,
)
from app.storage import (
    BookPaths, _chapter_is_complete, _chapter_has_untranslated,
    count_untranslated_blocks, book_paths, build_output_filename,
    enrich_meta_if_needed, existing_valid_glossary, has_lone_surrogate,
    invalidate_polish_for_chapter, load_batch_metadata,
    load_glossary, load_meta, persist_book_quote_typography,
    persist_book_target_language, read_ui_flag,
    resolve_book_quote_typography, resolve_output_path,
    resolve_polish_target_language, safe_id,
    save_batch_metadata, save_chapter_xhtml, save_meta, write_bytes_atomic,
    write_text_atomic,
)
from app.translation_markup import unknown_element_names
from app.translator import (
    # The two PERMANENT 429 classifiers. They moved down to translator.py so
    # the backoff ladder can consult them before spending 110 seconds retrying
    # a refusal that can never turn into a yes — see the note above
    # `_is_permanent_account_error` there. Imported under their original names
    # because this module's callers and tests address them here.
    _BILLING_EXHAUSTED_MARKERS,
    _ZERO_LIMIT_RE,
    _is_billing_exhausted_error,
    _is_unavailable_quota_error,
    _is_usage_limit_error,
    _MAX_BLOCKS_PER_BATCH,
    _OMISSION_RATIO_THRESHOLD,
    _RESCUE_CONCURRENCY,
    _build_wrap_str,
    _expand_flagged_block_ids,
    _extract_chapter_text_for_context,
    _extract_json,
    _log_polish_drift_evidence,
    _lost_link_text,
    _find_paragraphs,
    _fix_loose_ampersands,
    _gather_rescue,
    _has_corrupted_spans,
    _has_translatable_text,
    _inner_html,
    _is_cjk_target,
    _looks_like_hallucination,
    _normalize_quotes,
    _omission_ratio,
    _parse_xhtml,
    _polish_single_block,
    _provider_from_model,
    _set_inner_html,
    _set_inner_html_recover,
    _strip_code_fences,
    _translate_single_block,
    _translate_single_block_plaintext,
    _translate_single_block_self_correct,
    _try_apply_translation,
    _usage_log_ctx,
    _window_rescue_context,
    GatewayTimeoutError,
    ReasoningFilledOutputCap,
    RescueProviderOutage,
    critic_chapter,
    is_gateway_timeout,
    detect_translation_drift,
    polish_chapter_blocks,
    prune_and_rank_glossary,
    realign_polished_blocks,
    restore_missing_anchors,
    repair_mixed_script_in_tree,
    resolve_chapter_concurrency,
    translate_book_toc,
    translate_chapter,
)
from app.polish_prompts import build_polish_system_prompt
from app.critic import (
    PolishBlockChange,
    critic_config,
    issues_to_block_ids,
    load_persisted_critic,
    persist_critic,
    render_critic_feedback,
)
from app.usage_aggregator import (
    UsageAggregator,
    current_aggregator,
    merge_usage_snapshots,
    record_batch_usage,
    record_critic_disabled,
    record_critic_result,
    record_polish_realign,
    set_current_aggregator,
)

load_dotenv()
logger = logging.getLogger(__name__)


# ---------- Translation error classification --------------------------------

# Exceptions that indicate the *account or configuration* is broken — no
# amount of retrying will help. Re-raise these immediately so the job
# reaches status=failed rather than silently writing source bytes for every
# chapter (D-021). Provider-side transient failures (RateLimitError, Timeout,
# etc.) are already retried by _acompletion_with_backoff in translator.py
# and are NOT in this list.
_FATAL_TRANSLATION_ERRORS: tuple = ()


def _ensure_litellm():
    """Lazy-import litellm and populate _FATAL_TRANSLATION_ERRORS on first call."""
    global _FATAL_TRANSLATION_ERRORS
    import litellm as _litellm  # noqa: PLC0415
    if not _FATAL_TRANSLATION_ERRORS:
        _FATAL_TRANSLATION_ERRORS = (
            _litellm.AuthenticationError,    # 401 — bad/missing API key
            _litellm.PermissionDeniedError,  # 403 — key lacks permission
            _litellm.BudgetExceededError,    # credit/quota exhausted
            _litellm.NotFoundError,          # 404 — invalid model ID
            # Ours, and it belongs here for the same reason as the four above:
            # the setting is the fault, so the next chapter fails identically.
            # Retrying buys a book with nothing in it at the highest price the
            # model can charge. Measured: a DeepSeek preview at `max` spent
            # 16 001 of 16 001 output tokens thinking and wrote no translation.
            ReasoningFilledOutputCap,
        )
    return _litellm


class RescueRateLimitedError(Exception):
    """Raised inside per-block rescue when a provider rate-limit / daily quota
    (RateLimitError) is hit *after* _acompletion_with_backoff exhausted its
    retries. It propagates out of the rescue gather so finalize ABORTS the
    recovery and keeps the batch recoverable — instead of stamping the block
    EPYX-UNTRANSLATED, which would silently leave source-language (untranslated)
    text in the finished book. A transient/time-bounded limit is never an
    "untranslatable block"; re-running Recover later (or on a higher-quota
    model) completes it. `daily_quota` distinguishes a per-day exhaustion (only
    a wait or a model switch helps) from a transient per-minute spike.
    """

    def __init__(self, reason: str, *, daily_quota: bool = False) -> None:
        super().__init__(reason)
        self.daily_quota = daily_quota


class PreviewGlossaryError(RuntimeError):
    """Raised inside a preview run when the user REQUESTED a glossary but the
    extraction could not be produced due to an error (EPUB parse failure, or a
    Pass 1a build error — e.g. a provider 503 that outlived the translator's
    own retries). We abort the whole preview rather than silently translate the
    sample chapter without the glossary: a silent no-glossary preview lands in
    the Library as a "Preview · No glossary" card with no hint that the step the
    user asked for actually failed (the reported bug). A genuinely *empty*
    glossary (book with no proper names) is NOT this — that's a valid result and
    keeps returning None so the preview proceeds."""


class GlossaryPhaseError(RuntimeError):
    """Raised inside a FULL translate run (realtime or batch) when the user
    requested Auto-glossary but the glossary phase could not be produced due to
    an error (EPUB parse failure or a Pass 1a build error — e.g. a provider 503
    that outlived translator.py's own backoff). The whole translate job fails
    instead of quietly translating the entire book with no glossary at all:
    without a glossary, names/terms drift between chapters and the user has no
    hint the step they asked (and paid) for silently no-op'd (D-209, the
    full-flow analogue of D-208's PreviewGlossaryError). Same carve-outs as
    preview: a genuinely empty book (no extractable prose / no proper names) is
    a valid no-op, not this; and a Pass 1b (voice & style) failure still
    degrades to the fast-only glossary with a `voice_degraded` banner rather
    than aborting — names/terms are worth keeping."""


def _is_rate_limit_error(exc: BaseException) -> bool:
    """True if `exc` is a provider rate-limit / quota error (litellm
    RateLimitError). Transient (per-minute) or time-bounded (per-day quota) —
    never a reason to fall back to source language in rescue."""
    _litellm = _ensure_litellm()
    return isinstance(exc, _litellm.RateLimitError)


def _is_daily_quota_error(exc: BaseException) -> bool:
    """True if a RateLimitError is specifically a per-day quota exhaustion
    (e.g. Gemini `generate_requests_per_model_per_day`) rather than a transient
    per-minute spike. Drives a clearer user message (wait until reset / switch
    model, vs. just retry)."""
    msg = str(exc).lower()
    return (
        "per_model_per_day" in msg
        or "requests_per_day" in msg
        or "per day" in msg
        or "perday" in msg
        or "requests per day" in msg
    )


_BILLING_EXHAUSTED_GUIDANCE = (
    "Waiting will not clear this one, and a cheaper model bills the same "
    "account — add credits with your provider, then run Recover. The chapters "
    "already translated are reused for free."
)


# Deliberately does NOT suggest Batch mode. Google lists Batch API limits for
# Tier 1/2/3 only — it is a paid feature, so for the free-tier key this message
# most often reaches, switching mode is not an escape (session 204). Naming a
# mode that also cannot run is worse than naming none. A named constant so the
# test can assert on the string the user reads rather than on source text.
_ZERO_LIMIT_GUIDANCE = (
    "Waiting will not clear this one — the plan does not include it. "
    "Upgrading the key to a paid tier is the reliable fix."
)


def _is_transient_provider_error(exc: BaseException) -> bool:
    """True for a retryable provider error — rate-limit, 500, 502, 503, 504,
    timeout, connection. Reaching the rescue caller means
    `_acompletion_with_backoff` already exhausted its own retries, so this is a
    *sustained* outage: the surgical-recover path aborts recoverable rather than
    stamping good blocks EPYX-UNTRANSLATED (the 503-storm regression, session 139).

    The class tuple alone is not exhaustive over 5xx and cannot be: litellm's
    mapper has no 500 or 502 branch for OpenRouter and no 529 branch for any
    OpenAI-compatible provider, so those land on a bare `APIError` — the
    ANCESTOR of every class listed here, which isinstance misses as completely
    as an unrelated type. Measured in
    scripts/diag/probe_5xx_exception_mapping.py. `_is_unclassified_upstream_5xx`
    covers them by STATUS CODE rather than by widening the tuple, because the
    same catch-all arm also produces a bare `APIError` for 403."""
    _litellm = _ensure_litellm()
    return isinstance(exc, (
        _litellm.RateLimitError,
        _litellm.ServiceUnavailableError,
        _litellm.InternalServerError,
        # 502 — see the note beside translator._PROVIDER_ERRORS. The two must
        # agree, or the same fault aborts recoverable in realtime and stamps
        # blocks EPYX-UNTRANSLATED in batch.
        _litellm.BadGatewayError,
        _litellm.APIConnectionError,
        _litellm.Timeout,
        # 524 that survived even a single-block request: the gateway or the
        # model is too slow right now. Recoverable, never a stamped block —
        # the same reading the realtime rescue gives it via `_PROVIDER_ERRORS`.
        GatewayTimeoutError,
    )) or _is_unclassified_upstream_5xx(exc)


def _is_unclassified_upstream_5xx(exc: BaseException) -> bool:
    """True for a bare `APIError` carrying a status that means "ask again".

    The realtime ladder normalises these at the call site
    (`translator._normalized_unclassified_5xx`), so in practice this predicate
    sees an already-mapped class. It reads the raw form too because it is also
    applied to exceptions that did not come up through
    `_acompletion_with_backoff`, and because the two sides disagreeing is
    exactly how the same fault ends up aborting recoverable in one mode and
    stamping blocks EPYX-UNTRANSLATED in the other.

    Keyed on the status code, never on the class: `BadRequestError` and
    `AuthenticationError` are both subclasses of `APIError`, and OpenRouter's
    catch-all arm produces a bare `APIError` for 403 as well as for 500/502.
    """
    from app.translator import _RETRYABLE_UPSTREAM_STATUS

    _litellm = _ensure_litellm()
    if type(exc) is not _litellm.APIError:
        return False
    try:
        return int(getattr(exc, "status_code", None)) in _RETRYABLE_UPSTREAM_STATUS  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


# ---------- Batch-mode constants -------------------------------------------

# Adaptive poll schedule (seconds between provider checks). Index = poll_step.
# Stays at 300s after the last entry — Mistral and Anthropic batches typically
# settle within an hour for small books, so 5 min checks are plenty after the
# initial warmup.
_POLL_SCHEDULE: tuple[int, ...] = (30, 30, 60, 120, 180, 300)


# A-04: Anchor for fire-and-forget finalize tasks spawned from
# poll_batch_jobs. CPython holds running tasks alive via the event
# loop today, but storing the strong ref here makes the lifetime
# explicit and survives any future poll-loop refactor.
_finalize_tasks: set[asyncio.Task] = set()

# …and a lookup BY JOB, which the anchor above cannot serve. `_handle_cancel`
# reaches a running job through the sidecar's `jobs` dict, and a finalize is
# the one dispatch that never lands there: the poll loop lives in
# JobRunner._poll_loop, which has no access to it. The batch job's own
# registered task returned right after submit, so a Cancel arriving during
# finalize found a *done* task, wrote the terminal status and sent no
# `task.cancel()` — the screen said cancelled while the finalize kept running
# and kept spending. Keyed by job_id, released by the same done-callback, and
# read by the sidecar through `_finalize_task_for`.
_finalize_tasks_by_job: dict[str, asyncio.Task] = {}


def _spawn_finalize_task(
    coro, *, name: str | None = None, job_id: str | None = None,
) -> asyncio.Task:
    """Schedule a finalize coroutine, anchor its lifetime, and make it findable.

    `job_id` is optional so the anchor still works for callers with no job to
    key on; without it the task is simply not cancellable by job.
    """
    task = asyncio.create_task(coro, name=name)
    _finalize_tasks.add(task)
    if job_id:
        _finalize_tasks_by_job[job_id] = task

    def _release(t: asyncio.Task, jid: str | None = job_id) -> None:
        _finalize_tasks.discard(t)
        # Compare identity before popping: job ids are reused across a book's
        # runs, so a late callback must never evict a newer task's entry.
        if jid and _finalize_tasks_by_job.get(jid) is t:
            del _finalize_tasks_by_job[jid]

    task.add_done_callback(_release)
    return task


def _finalize_task_for(job_id: str) -> "asyncio.Task | None":
    """The in-flight finalize task for `job_id`, if one is running.

    Read by `cli.sidecar._handle_cancel` as a second source after the sidecar's
    own `jobs` dict.
    """
    return _finalize_tasks_by_job.get(job_id)


def _chapter_display_name(
    toc_map: "dict[str, str] | None", chapter_name: str, chapter_id: str,
) -> str:
    """The book's own name for a chapter, for text a reader will see.

    The same recipe `chapter_labels` is built with (:2897, :6311), so a warning
    that names a chapter and the grid tile that colours it can never disagree —
    which is the whole reason to name it at all.

    `chapter_name` is the item's href: a path inside the zip
    ("text/part0013.xhtml"), naming a file the user has never opened. The
    fallback is therefore the manifest id, not the href — the id is what the
    tile itself falls back to, so the two still match when a book has no TOC
    title for the chapter.
    """
    return (toc_map.get(chapter_name) if toc_map else None) or chapter_id


def _err(text: str, key: str, **params: Any) -> dict[str, Any]:
    """set_state kwargs for a localized failure message (D-216). `text` is the
    English fallback; the frontend renders `key` (under `error.*`) with `params`.
    Any raw exception/detail is kept in `params` AND embedded in `text`, so the
    frontend's provider-error categorization still matches on the raw content.
    Splat into set_state: `set_state(..., **_err("Boom: x", "error.boom", exc="x"))`."""
    return {"error": text, "error_key": key, "error_params": params}


def _mark_block_untranslated(element, block_idx: int) -> None:
    """Attach the EPYX-UNTRANSLATED marker (comment + data attributes) to a
    block that keeps its source language after rescue failed or was
    abandoned. The marker is the visible, countable signal that the block
    is untranslated — without it the failure is indistinguishable from a
    translated block in the output EPUB (K4).
    """
    try:
        element.append(etree.Comment(f" EPYX-UNTRANSLATED-{block_idx} "))
    except Exception as exc:
        logger.warning(
            "Block %d: could not attach EPYX-UNTRANSLATED comment: %s",
            block_idx, exc,
        )
    try:
        element.set("data-epyx-untranslated", "true")
        element.set("data-epyx-block-id", str(block_idx))
    except Exception as exc:
        logger.warning(
            "Block %d: could not set data-epyx-untranslated attribute: %s",
            block_idx, exc,
        )


_EPYX_COMMENT_RE = re.compile(r"<!--\s*EPYX-UNTRANSLATED-\d+\s*-->")


async def _resurrect_untranslated_blocks(
    chapter_path: Path,
    target_language: str,
    model: str,
    glossary: dict | None,
    *,
    chapter_id: str,
) -> int:
    """Re-translate ONLY the EPYX-UNTRANSLATED blocks of an already-finalized
    chapter, IN PLACE, preserving every already-translated block.

    This is the salvage/recover re-attempt (the freeze-trap fix, session 139).
    It replaces the earlier whole-chapter rebuild, which discarded good rescue
    work and re-exposed all blocks to provider failures — under a Gemini 503
    storm that turned 2 gaps into 10.

    Raises RescueRateLimitedError on a sustained transient provider error
    (rate-limit / 503 / timeout, after _acompletion_with_backoff exhausted its
    own retries) so the caller aborts RECOVERABLE — a provider outage must never
    *add* stamps. A block that genuinely fails (non-transient) keeps its stamp.

    Returns the number of blocks resurrected (stamp cleared).
    """
    try:
        root = etree.fromstring(
            chapter_path.read_bytes(),
            etree.XMLParser(resolve_entities=False, no_network=True),
        )
    except (etree.XMLSyntaxError, OSError) as exc:
        logger.warning("resurrect: cannot parse %s: %s", chapter_path.name, exc)
        return 0

    stamped = [
        el for el in root.iter()
        if isinstance(el.tag, str) and el.get("data-epyx-untranslated") == "true"
    ]
    fixed = 0
    for el in stamped:
        block_id = el.get("data-epyx-block-id", "?")
        # The stamped block holds the SOURCE inner HTML + the marker comment.
        source_inner = _EPYX_COMMENT_RE.sub("", _inner_html(el)).strip()
        if not _has_translatable_text(source_inner):
            continue
        try:
            translated = await _translate_single_block(
                source_inner, target_language, model, glossary,
                raise_provider_errors=True,
            )
        except Exception as exc:
            if _is_transient_provider_error(exc):
                raise RescueRateLimitedError(
                    str(exc), daily_quota=_is_daily_quota_error(exc),
                ) from exc
            logger.warning(
                "resurrect %s block %s raised (non-transient) — keeping stamp: %s",
                chapter_id, block_id, exc,
            )
            continue
        if not translated:
            continue  # genuine empty/failed — leave the stamp for a later Recover
        translated = _normalize_quotes(translated)
        if not _has_translatable_text(translated) or _looks_like_hallucination(
            source_inner, translated
        ):
            continue  # leave the stamp
        ok, _level = _try_apply_translation(
            el, translated, chapter=chapter_id, block_id=block_id,
        )
        if ok:
            el.attrib.pop("data-epyx-untranslated", None)
            el.attrib.pop("data-epyx-block-id", None)
            fixed += 1

    if fixed:
        try:
            xhtml_out = etree.tostring(
                root, encoding="unicode", method="xml", pretty_print=False,
            )
            save_chapter_xhtml(chapter_path, xhtml_out,
                               chapter=chapter_path.name)
        except Exception as exc:
            logger.warning(
                "resurrect: serialize/write failed for %s (%s) — leaving as-is",
                chapter_path.name, exc,
            )
            return 0
    # Tallied HERE rather than at the call site, and only after the write
    # succeeded: a rescue whose file could not be written returned 0 above, and
    # counting the attempt would report repairs the book does not have. Every
    # block here is a paid call that produced no new text — only a repair of
    # text already paid for — which is why it belongs in the run's receipt.
    if fixed:
        from app.usage_aggregator import record_blocks_rescued
        record_blocks_rescued(fixed)
    return fixed


def _provider_outage_cause(
    exc: BaseException, *, resume_action: str,
) -> tuple[str, str, bool, str]:
    """Classify a sustained transient provider failure into
    (cause, guidance, daily_quota, i18n_key).

    `resume_action` is what the user should press — "Recover" on the batch path,
    "Resume" on the realtime one. Everything else is identical, and that is the
    reason this is a function: the realtime abort used to say NOTHING at all
    (see translate_book_job's RescueProviderOutage arm), and the fix was one
    click away from becoming a second, drifting copy of these four branches —
    the exact defect family D-359 catalogued.
    """
    daily = getattr(exc, "daily_quota", False) or _is_daily_quota_error(exc)
    # Checked first: a zero limit is the more specific claim, and it is the one
    # case where "try again later" is wrong rather than merely unhelpful. It
    # also stays ahead of the billing check because a zero-limit message may
    # link to billing docs while meaning "your plan lacks this", not "you are
    # out of money".
    if _is_unavailable_quota_error(exc):
        cause = (
            "your API key's plan does not include a quota this run needs "
            "(the provider reported a limit of zero, not an exhausted one)"
        )
        return cause, _ZERO_LIMIT_GUIDANCE, daily, "error.outage.zeroLimit"
    if _is_billing_exhausted_error(exc):
        return ("your API account is out of credits",
                _BILLING_EXHAUSTED_GUIDANCE, daily, "error.outage.billing")
    # Not money and not a throttle: a plan's usage limit resets on the
    # provider's schedule, often hours out (D-692).
    if _is_usage_limit_error(exc):
        return (
            "your provider says its usage limit has been reached",
            f"A usage limit resets on the provider's own schedule, often after "
            f"some hours — press {resume_action} once it has, or switch to "
            f"another model.",
            daily, "error.outage.usageLimit",
        )
    # Ahead of the generic branch, which would call a 524 "busy or rate-limited"
    # and send the user to look for a quota. A 524 that reaches here survived the
    # batch being split all the way down to one paragraph, so it is speed, not
    # load: the model or the gateway cannot answer inside the gateway's window.
    if is_gateway_timeout(exc):
        return (
            "a gateway in front of the provider gave up waiting for the model's "
            "answer (HTTP 524), even for a single paragraph",
            f"The model or the gateway is too slow for the gateway's time limit "
            f"right now — wait a while and press {resume_action} again, or switch "
            f"to a faster model.",
            daily, "error.outage.gatewayTimeout",
        )
    if daily:
        return (
            "the provider's daily request quota was reached",
            "Gemini's free-tier daily limit resets at midnight Pacific — "
            f"press {resume_action} again later, or switch to a higher-quota "
            "model (e.g. Gemini Flash-Lite).",
            daily, "error.outage.dailyQuota",
        )
    return (
        "the provider was busy or rate-limited (a transient error)",
        f"Wait a few minutes and press {resume_action} again, or switch to a "
        "less-loaded model. If you are on a shared/free tier, adding your own "
        "provider key is usually what fixes this for good.",
        daily, "error.outage.rateLimited",
    )


async def _abort_recoverable_rescue(
    runner: "JobRunner", job_id: str, epub_id: str, exc: BaseException, *,
    idx: int, total: int, chapter_id: str, chapters_received: int,
) -> dict:
    """Stop a finalize/recover and keep the batch RECOVERABLE when rescue hits a
    sustained transient provider error (rate-limit / daily quota / 503).

    Never writes a "finished" EPUB with blocks left in source language, and never
    stamps — the user re-runs Recover later (or on a less-loaded / higher-quota
    model). Already-translated chapters stay on disk and are reused free. Shared
    by the gather rescue (D-163) and the surgical recover (session 139)."""
    cause, guidance, daily, _key = _provider_outage_cause(
        exc, resume_action="Recover")
    err = (
        f"Recovery paused at chapter {idx}/{total} — {cause}. Your translated "
        "chapters are saved and nothing was left in the original language. "
        f"{guidance}"
    )
    logger.error(
        "finalize_batch_job: rescue aborted (daily_quota=%s) for epub_id=%s at "
        "chapter %s — keeping recoverable: %s", daily, epub_id, chapter_id, exc,
    )
    await runner.set_state(
        job_id, status="failed", phase="failed", error=err,
        chapters_received=chapters_received,
        # The result screen shows "Recover in Library →" off THIS flag, not off
        # the wording above. It used to sniff the message for the literal
        # "Batch finalize aborted" — which is the *other* abort family's prefix
        # (see the two truncation/high-miss aborts below) — so this branch, the
        # one whose entire purpose is "your chapters are saved, go press
        # Recover", was the one that never offered the button. The user was left
        # with Try again and Start over, both of which re-pay for the whole book
        # (session 216).
        recoverable=True,
    )
    await runner.set_batch_state(
        epub_id, status="failed", failed_at=time.time(), last_check_error=err[:500],
    )
    return {
        "epub_id": epub_id, "status": "failed", "error": err,
        "reason": "rate_limited", "daily_quota": daily,
    }


# Phase C (RESCUE_IMPROVEMENT_INVESTIGATION §9): a batch chapter where at
# least this share of the TRANSLATABLE blocks came back missing/rejected is
# "whole-garbled" — re-translated in one chapter-level call instead of N
# per-block calls (the RPM-burst case). Below the ratio the surgical
# per-block path runs unchanged, preserving the paid good blocks.
_WHOLE_CHAPTER_RESCUE_RATIO = 0.8

# Upper bound on one chapter-level redo. Under a sustained provider outage
# translate_chapter's main pass grinds through retry + split-recursion for
# hours before its per-block rescue raises RescueProviderOutage; the timeout
# bounds that tail and falls back to the per-block path, which fast-aborts
# recoverable on outage (and simply completes when the provider is healthy).
_CHAPTER_REDO_TIMEOUT_S = 900.0


async def _redo_whole_garbled_chapter(
    raw_content: bytes,
    target_language: str,
    model: str,
    glossary: dict | None,
    *,
    chapter_id: str,
    canary_html: str,
    custom_instructions: str = "",
    should_stop: Any = None,
) -> tuple[str, Any] | None:
    """Re-translate a whole-garbled batch chapter in ONE chapter-level call.

    Reuses translate_chapter — the exact function realtime mode runs — so the
    redo gets full-chapter context, internal sub-batching (~1-2 calls instead
    of ~50 per-block calls), and the proven apply/rescue cascade.

    Returns (redone_xhtml, omission_report) on success, or None when the
    caller must fall back to the per-block rescue path:
      * chapter-level call timed out (outage tail — per-block fast-aborts), or
      * translate_chapter gave up and returned the original unchanged. That
        output must NEVER be written: it carries no EPYX-UNTRANSLATED stamps
        yet passes _chapter_is_complete, so the chapter would ship in the
        source language and be skipped by every future attempt (the K4 hole).

    Raises RescueRateLimitedError on a sustained transient provider error —
    from the canary probe or from translate_chapter's internal rescue
    (RescueProviderOutage) — so the caller aborts RECOVERABLE, exactly like
    the per-block path. Fatal errors (auth/permission/budget/model) propagate
    to _finalize_batch_job_safe.
    """
    _ensure_litellm()  # populate _FATAL_TRANSLATION_ERRORS / RateLimitError
    # Canary probe: one cheap single-block call before committing to the
    # chapter-level redo. If the provider is already dead (rate-limit storm,
    # exhausted daily quota — the Tata incident), this aborts recoverable
    # within one backoff cycle, same latency and same user message as the
    # per-block path — instead of entering translate_chapter's slow
    # retry/split grind. Its translation is discarded; a non-transient
    # failure (e.g. content filter) does not block the redo.
    try:
        await _translate_single_block(
            canary_html, target_language, model, glossary,
            raise_provider_errors=True,
        )
    except Exception as exc:
        if _is_transient_provider_error(exc):
            raise RescueRateLimitedError(
                str(exc), daily_quota=_is_daily_quota_error(exc),
            ) from exc
        if isinstance(exc, _FATAL_TRANSLATION_ERRORS):
            raise
        logger.warning(
            "chapter redo canary raised (non-transient) for %s — proceeding "
            "with chapter-level redo anyway: %s", chapter_id, exc,
        )

    # Decode exactly like translate_chapter does, so the give-up detection
    # below (output == input) is an exact string comparison.
    try:
        original_str = raw_content.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        original_str = raw_content.decode("utf-8", errors="replace")

    try:
        redone_xhtml, _summary, report = await asyncio.wait_for(
            translate_chapter(
                xhtml_bytes=raw_content,
                target_language=target_language,
                model=model,
                glossary=glossary,
                prev_summary="",
                should_stop=should_stop,
                custom_instructions=custom_instructions,
            ),
            timeout=_CHAPTER_REDO_TIMEOUT_S,
        )
    except TimeoutError:
        logger.warning(
            "chapter-level redo for %s exceeded %.0fs — falling back to "
            "per-block rescue (tokens spent on the abandoned call are lost)",
            chapter_id, _CHAPTER_REDO_TIMEOUT_S,
        )
        return None
    except RescueProviderOutage as exc:
        raise RescueRateLimitedError(
            str(exc), daily_quota=_is_daily_quota_error(exc),
        ) from exc

    if redone_xhtml == original_str:
        logger.warning(
            "chapter-level redo for %s gave up (returned the original) — "
            "falling back to per-block rescue so failures are stamped",
            chapter_id,
        )
        return None
    return redone_xhtml, report


# ─── Usage-aggregator wiring ────────────────────────────────────────────────
#
# Every job entry point installs a fresh UsageAggregator into the
# ContextVar at the top of its async function. _log_response_diagnostics
# and the batch-fetch path both write to it via the contextvar. The
# aggregator's snapshot is pushed to SQLite state at chapter boundaries
# (per-chapter cadence — UI renders at the same cadence anyway, so
# per-LLM-call writes would be redundant) and once at job end.

def _install_usage_aggregator() -> "UsageAggregator":
    """Create a fresh aggregator and bind it to the current asyncio task's
    context. Returns the aggregator so the caller can inspect totals at
    job-end time without going through the contextvar.
    """
    agg = UsageAggregator()
    set_current_aggregator(agg)
    # The translator's sent/answered counters are module state, not aggregator
    # state, because they are written from inside the retry ladder where no
    # aggregator may be bound. They still describe ONE run, so they are cleared
    # with the aggregator that does.
    try:
        from app.translator import reset_call_stats
        reset_call_stats()
    except Exception:      # a counter must never keep a job from starting
        logger.debug("call-stat reset failed", exc_info=True)
    return agg


def _usage_snapshot_kwargs() -> dict[str, Any]:
    """Return per-call kwargs for _set_state at chapter milestones —
    {"usage_by_model": ..., plus top-level critic counters}.

    The critic-counter top-level fields (critic_calls,
    polish_skipped_by_critic, polish_triggered_by_critic,
    critic_disabled_count, critic_skipped_too_short, critic_failed)
    are pushed to SQLite state per chapter so the UI can render
    "X skipped, Y polished by critic" live during the run.

    The 24-bucket critic_issues breakdown is NOT in the per-chapter
    snapshot — it's verbose and only useful at job-end. It lives in
    production_summary.json (via _build_run_stats) instead.
    """
    agg = current_aggregator()
    if agg is None:
        return {}
    return {
        "usage_by_model":              agg.snapshot(),
        "critic_calls":                agg.critic_calls,
        "polish_skipped_by_critic":    agg.polish_skipped_by_critic,
        "polish_triggered_by_critic":  agg.polish_triggered_by_critic,
        "critic_disabled_count":       agg.critic_disabled_count,
        "critic_skipped_too_short":    agg.critic_skipped_too_short,
        "critic_failed":               agg.critic_failed,
    }


def _running_cost_usd() -> float | None:
    """Best-effort running spend for the live "Spent so far" line — prices the
    bound aggregator's current snapshot at each chapter milestone so the UI can
    honour the "real cost while it runs" promise (the completed screen already
    shows the final total). Returns None when the aggregator is empty or a bucket
    is unpriced (custom OpenRouter ids etc.), so the UI omits the figure rather
    than displaying a wrong one — same policy as _job_completion_cost_usd. In-
    process glossary tokens (realtime translate) are included; a batch glossary
    ran in a separate process, so nothing is double-counted here."""
    agg = current_aggregator()
    if agg is None:
        return None
    snap = agg.snapshot()
    if not snap:
        return None
    from app.pricing import compute_cost_usd, has_unpriced_usage
    if has_unpriced_usage(snap):
        return None
    try:
        return compute_cost_usd(snap)
    except Exception:
        return None


def _running_cost_kwargs() -> dict[str, float]:
    """{"cost_usd": running} for a mid-run set_state, or {} when unpriceable.
    Safe to **-merge only into NON-terminal writes — terminal writes set the
    final cost_usd explicitly, so merging both would duplicate the keyword."""
    rc = _running_cost_usd()
    return {"cost_usd": rc} if rc is not None else {}


# How often the running spend is pushed to the job row while chapters are in
# flight. The UI's own poll is 4 s (the watchdog) and its clock ticks at 1 s
# (D-377), so anything under ~5 s buys nothing a user can see; anything much
# above it is the freeze this exists to remove. One row update per tick.
_SPEND_PULSE_SECONDS = 5.0


async def _capture_balance_before(runner, job_id: str, model: str | None) -> None:
    """Record the provider's own balance before a run starts.

    Only two providers answer (DeepSeek, OpenRouter); everything else is a
    no-op with no network call. Stored on the job row rather than in a local
    so the completion path — which is a different function, several thousand
    lines away — can read it back without threading an argument through.

    Best-effort throughout. This is a bookkeeping cross-check; it must never be
    able to delay or fail the run it is measuring.
    """
    try:
        from app.account_balance import BALANCE_ENDPOINTS, fetch_balance
        from app.translator import _provider_from_model
        provider = _provider_from_model(model) if model else None
        if provider not in BALANCE_ENDPOINTS:
            return
        from app.account_balance import api_key_for
        key = api_key_for(provider)
        bal = await asyncio.to_thread(fetch_balance, provider, key)
        if bal is None or bal.remaining is None:
            return
        await runner.set_state(job_id, balance_before={
            "provider": bal.provider, "currency": bal.currency,
            "remaining": bal.remaining,
        })
    except Exception:
        logger.debug("balance-before capture failed", exc_info=True)


async def _reconcile_balance_kwargs(runner, job_id: str, model: str | None,
                                    computed_usd: float | None) -> dict:
    """`{"cost_reconciliation": {...}}` for the terminal write, or `{}`.

    Reads the balance again and compares the drop against what Libyx computed
    from its own price table. `reconcile()` returns None for every case where
    the two figures are not honestly comparable, and this returns `{}` then —
    the surface shows nothing rather than a verdict it cannot support.
    """
    try:
        from app.account_balance import BALANCE_ENDPOINTS, Balance, fetch_balance, reconcile
        from app.translator import _provider_from_model
        provider = _provider_from_model(model) if model else None
        if provider not in BALANCE_ENDPOINTS or computed_usd is None:
            return {}
        state = await runner.get_state(job_id)
        raw = (state or {}).get("balance_before")
        if not isinstance(raw, dict) or raw.get("remaining") is None:
            return {}
        before = Balance(provider=raw.get("provider", provider),
                         currency=raw.get("currency", "USD"),
                         remaining=float(raw["remaining"]))
        from app.account_balance import api_key_for
        key = api_key_for(provider)
        after = await asyncio.to_thread(fetch_balance, provider, key)
        result = reconcile(before, after, computed_usd)
        return {"cost_reconciliation": result} if result else {}
    except Exception:
        logger.debug("cost reconciliation failed", exc_info=True)
        return {}


def _rate_limit_snapshot_for(model: str | None) -> dict | None:
    """Provider rate-limit headroom + any active backoff wait, or None.

    Pure read of state the translator already maintains — no API call is made
    to produce this, because the headers arrive on responses the user is
    already paying for.
    """
    if not model:
        return None
    try:
        from app.translator import current_rate_limit_snapshot
        snap = current_rate_limit_snapshot(model)
    except Exception:
        # A readout must never be able to disturb a run.
        logger.debug("rate-limit snapshot failed", exc_info=True)
        return None
    if snap:
        lo, hi = _unbilled_estimate_usd(model, snap.get("requests_unanswered") or 0)
        if hi is not None:
            snap["unbilled_low_usd"] = lo
            snap["unbilled_high_usd"] = hi
    return snap


def _unbilled_estimate_usd(
    model: str, unanswered: int,
) -> tuple[float | None, float | None]:
    """What the calls that never answered may have cost, as a RANGE.

    A reply that times out is still a reply the provider generated, and it is
    billed. Libyx cannot know how far it got, so this brackets it rather than
    asserting: the low end is what this run's own answered calls have averaged
    (the model is doing the same work on the same book), the high end is a full
    `_max_output_tokens_for` reply, which is the most it could have produced.

    Deliberately NOT folded into `cost_usd`. That field is what was BOOKED, and
    the balance reconciliation (app/account_balance.py::reconcile) exists to
    compare it against what the provider actually charged — mixing an estimate
    in would destroy the one measurement that can catch this class of bug.

    Returns (None, None) when there is nothing honest to say: nothing failed,
    the model is unpriced, or the run has no answered call to average yet AND
    no ceiling to fall back on.
    """
    if unanswered <= 0:
        return (None, None)
    try:
        from app.pricing import resolve_pricing
        from app.translator import _max_output_tokens_for
        pricing = resolve_pricing(model)
        if pricing is None:
            return (None, None)
        agg = current_aggregator()
        snap = agg.snapshot() if agg is not None else {}
        bucket = snap.get(model) or {}
        calls = int(bucket.get("calls") or 0)
        in_per = pricing.input_per_mtok / 1e6
        out_per = pricing.output_per_mtok / 1e6
        # The prompt is ours: even with no answered call we know roughly what a
        # request costs to send. Without one, only the ceiling is knowable.
        if calls > 0:
            avg_in = int(bucket.get("prompt_tokens") or 0) / calls
            avg_out = int(bucket.get("completion_tokens") or 0) / calls
        else:
            avg_in = 0.0
            avg_out = 0.0
        ceiling = _max_output_tokens_for(model)
        low = unanswered * (avg_in * in_per + avg_out * out_per)
        high = unanswered * (avg_in * in_per + ceiling * out_per)
        if high <= 0:
            return (None, None)
        return (round(low, 4), round(max(high, low), 4))
    except Exception:
        logger.debug("unbilled estimate failed", exc_info=True)
        return (None, None)


@contextlib.asynccontextmanager
async def _spend_pulse(runner, job_id: str, model: str | None = None):
    """Keep the live spend moving while chapters are being translated.

    THE DEFECT. `cost_usd` is priced off the bound aggregator, which is updated
    per LLM CALL — so the number is always fresh; only the WRITE was rare. It
    happened at chapter milestones, and a chapter is not a milestone until it is
    finished, so the figure on screen stood still for the whole chapter and then
    jumped. Reported at 8 chapters at once, where a wave froze it for ~15 min
    ("SPENT $0.02" while $0.19 had been spent), but the wave only made it
    visible: at the DEFAULT one-at-a-time a long chapter froze it for ~5 min,
    and a chapter that needs three batches for 15.

    Deliberately a clock and not a per-chapter write: a chapter is several
    calls, and the point is that money moves between them. It reads the same
    two helpers the milestone writes use, so live and final can't drift apart.

    Never fatal. A failed pulse is a stale number on a screen; killing the wave
    over it would cost the user a book.
    """
    # True once a rate-limit snapshot has been written, so the row can be
    # cleared exactly once when the state goes away again — without that, a
    # finished wave would leave "waiting 30 s" frozen on screen, and writing
    # `rate_limit: None` every tick would rewrite the row for nothing on the
    # providers that never report (DeepSeek, Gemini).
    wrote_rate_limit = False

    async def _tick() -> None:
        nonlocal wrote_rate_limit
        while True:
            await asyncio.sleep(_SPEND_PULSE_SECONDS)
            # The WHOLE body is guarded, not just the write. Reading the
            # snapshot touches seven aggregator attributes, and an exception
            # anywhere in there would end the task — not one tick, the task —
            # so the figure would freeze again for the rest of the wave with
            # nothing in the log to say why. Found by a test whose stub
            # aggregator was missing the critic counters.
            try:
                kwargs = {**_usage_snapshot_kwargs(), **_running_cost_kwargs()}
                # Guarded SEPARATELY from the money above, and deliberately so:
                # the rate-limit line is decoration, `cost_usd` is not, and they
                # share a tick. Folded into the outer try, a readout that raised
                # would silently take the spend figure down with it — which is
                # the bug this pulse exists to fix, reintroduced by its own new
                # feature. Caught by a test, not by review.
                try:
                    rl = _rate_limit_snapshot_for(model)
                except Exception:
                    rl = None
                    logger.debug("rate-limit readout failed", exc_info=True)
                if rl is not None:
                    kwargs["rate_limit"] = rl
                    wrote_rate_limit = True
                elif wrote_rate_limit:
                    kwargs["rate_limit"] = None
                    wrote_rate_limit = False
                # Empty on an unpriceable model (custom OpenRouter ids) or
                # before the first call lands. A bare set_state would still
                # take the lock and rewrite the row for nothing.
                if kwargs:
                    await runner.set_state(job_id, **kwargs)
            except Exception:
                logger.debug("spend pulse tick failed", exc_info=True)

    task = asyncio.create_task(_tick())
    try:
        yield
    finally:
        task.cancel()
        # Awaited, not abandoned: an un-awaited cancelled task logs
        # "Task exception was never retrieved" and, worse, could still be
        # mid-write while the fold below writes the same row.
        await asyncio.gather(task, return_exceptions=True)


def _split_fallback_count() -> int:
    """Read the per-job split-fallback counter off the bound aggregator.
    Returns 0 if no aggregator (caller still gets a valid int for the
    calibration record's required field)."""
    agg = current_aggregator()
    return getattr(agg, "split_fallback_events", 0) if agg is not None else 0


def _friction_stats() -> dict[str, int]:
    """The bound aggregator's non-zero friction counters, or {}.

    Wrapped rather than called inline so a build that predates
    `friction_snapshot` — an aggregator restored from an older snapshot, or a
    test double standing in for one — yields an empty dict instead of raising
    inside the summary builder that a finished run depends on.
    """
    agg = current_aggregator()
    if agg is None:
        return {}
    try:
        return agg.friction_snapshot()
    except Exception as exc:
        logger.warning("friction_snapshot failed (%s) — counters omitted", exc)
        return {}


def _pass_usage_stats() -> dict[str, dict[str, int]]:
    """The bound aggregator's per-pass token buckets, or {}.

    Same wrapper, same reason as `_friction_stats` above: an aggregator
    restored from a snapshot written before `by_pass_kind` existed, or a test
    double standing in for one, must yield {} rather than raise inside the
    summary builder a finished run depends on.
    """
    agg = current_aggregator()
    if agg is None:
        return {}
    try:
        return agg.pass_kind_snapshot()
    except Exception as exc:
        logger.warning("pass_kind_snapshot failed (%s) — buckets omitted", exc)
        return {}


def _load_submit_usage(paths: "BookPaths") -> dict[str, dict[str, int]]:
    """Read the translate submit-usage snapshot (glossary/voice Pass 1a/1b
    spend), or {} if absent/unreadable. Mirrors the polish_submit_usage read in
    finalize_polish_batch_job (D-171)."""
    if not paths.submit_usage.exists():
        return {}
    try:
        return json.loads(paths.submit_usage.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def persist_glossary_submit_usage(
    paths: "BookPaths", agg: "UsageAggregator | None",
) -> None:
    """Persist a glossary/voice-phase aggregator snapshot to submit_usage.json so
    a batch translate's finalize can fold the Pass 1a/1b spend into the job total.

    The Auto-glossary phase runs in the submit process under its own aggregator;
    finalize_batch_job installs a fresh one and never sees it, so without this the
    glossary + voice spend is dropped from the cost (D-171). The translate-batch
    analogue of the polish_submit_usage hand-off. Merge-with-existing (not
    overwrite) so a glossary-skipped retry (existing_valid_glossary → zero new
    calls → empty snapshot) preserves a real prior snapshot. Best-effort.
    """
    if agg is None:
        return
    snapshot = agg.snapshot()
    if not snapshot:
        return
    merged = merge_usage_snapshots(_load_submit_usage(paths), snapshot)
    try:
        write_text_atomic(
            paths.submit_usage,
            json.dumps(merged, ensure_ascii=False, indent=2),
        )
    except OSError as exc:
        logger.warning("Could not write submit_usage.json (%s)", exc)


def _emit_calibration(
    *,
    paths: BookPaths,
    job_id: str,
    job_kind: str,
    target_language: str,
    mode: str | None,
    models: dict[str, str | None],
    per_pass_usage: dict[str, dict[str, Any] | None],
    pass1b_attempts: int | None,
    started_at: float | None,
    target_chars: int | None,
    cost_usd: float | None,
    cache_savings_usd: float | None,
    critic_calls: int | None = None,
    critic_skipped_too_short: int | None = None,
    critic_failed: int | None = None,
    critic_disabled_count: int | None = None,
    polish_skipped_by_critic: int | None = None,
    polish_triggered_by_critic: int | None = None,
    critic_polish_models_share: bool = False,
    chapters_translated: int | None = None,
    chapters_total: int | None = None,
) -> None:
    """Thin wrapper around app.calibration.emit_calibration_record that
    pulls the aggregator snapshot + split-fallback counter from the
    current asyncio context. Each finalize block calls this with its
    own per-pass attribution; the helper handles the rest.

    `chapters_translated` / `chapters_total` default to None — "this pass
    does not report coverage". Only pass them from a caller that knows how
    much of the book it actually sent to a model.

    Best-effort by construction (the underlying emit_calibration_record
    swallows exceptions). A failed emit must never fail a job.
    """
    from app.pricing import has_unpriced_usage

    # Custom endpoints are excluded from the calibration corpus at this single
    # choke point (all four call sites route through here). The corpus exists to
    # predict cost and output density for the app's own frozen model registry;
    # a user-supplied endpoint has no stable identity — the same id can name a
    # different model on two machines — no usable price, and an unknown
    # tokenizer, so its records would add noise the readers cannot filter out.
    # Deciding it here rather than at the call sites means it cannot be missed
    # by a future fifth caller.
    if any(is_custom_model(m) for m in models.values() if m):
        logger.info(
            "calibration: skipping record for job %s — custom endpoint", job_id)
        return

    agg = current_aggregator()
    usage_full = agg.snapshot() if agg is not None else {}
    splits = _split_fallback_count()
    wall_clock = (time.time() - started_at) if started_at else None

    # Priceability is decided HERE, at the one point every calibration write
    # passes through, and from `usage_full` — the very dict handed to
    # usage_by_model_full below. Deriving it from a separately-fetched
    # aggregate would let the flag drift from the usage it describes.
    #
    # It has to live at this choke point rather than at the call sites: the
    # four callers compute cost four different ways (three straight from an
    # aggregator snapshot, one from run_stats with a recompute fallback), so a
    # per-site fix would have covered one of them. The cost fields are nulled
    # alongside the flag — a record reading `unpriced: true, total_cost_usd:
    # 0.0` would still hand a fabricated zero to anything reading only the cost.
    unpriced = has_unpriced_usage(usage_full) if usage_full else False
    if unpriced:
        cost_usd = None
        cache_savings_usd = None

    emit_calibration_record(
        paths=paths,
        job_id=job_id,
        job_kind=job_kind,
        target_language=target_language,
        mode=mode,
        models=models,
        per_pass_usage=per_pass_usage,
        pass1b_attempts=pass1b_attempts,
        split_fallback_events=splits,
        usage_by_model_full=usage_full,
        total_cost_usd=cost_usd,
        cache_savings_usd=cache_savings_usd,
        unpriced=unpriced,
        wall_clock_seconds=wall_clock,
        target_chars=target_chars,
        critic_calls=critic_calls,
        critic_skipped_too_short=critic_skipped_too_short,
        critic_failed=critic_failed,
        critic_disabled_count=critic_disabled_count,
        polish_skipped_by_critic=polish_skipped_by_critic,
        polish_triggered_by_critic=polish_triggered_by_critic,
        critic_polish_models_share=critic_polish_models_share,
        chapters_translated=chapters_translated,
        chapters_total=chapters_total,
        # From the same bound aggregator `usage_full` came from, at the same
        # choke point, so the counters describe the very run whose tokens sit
        # beside them.
        friction=_friction_stats(),
        pass_usage=_pass_usage_stats(),
    )


def emit_inline_glossary_calibration(
    *,
    paths: BookPaths,
    job_id: str,
    target_language: str,
    fast_model: str,
    style_model: str,
    snap_pass1a_start: dict[str, Any] | None,
    snap_after_pass1a: dict[str, Any],
    snap_after_pass1b: dict[str, Any] | None,
    pass1a_wall: float | None,
    pass1b_wall: float | None,
    pass1b_attempts: int | None,
    started_at: float | None,
) -> None:
    """F6: emit a ``glossary_two_pass`` calibration record for the realtime /
    glossary-editor Pass 1a(/1b) phase, so ``translate_book_job``'s
    ``_attach_glossary_stats`` folds the glossary spend into the displayed book
    cost. Reads the current aggregator's snapshot for the total.

    The **batch** path must NOT call this: batch finalize folds the glossary
    spend via the ``submit_usage.json`` hand-off (D-171) AND still runs
    ``_attach_glossary_stats`` (``include_glossary=True`` at the batch-translate
    completion), so a calibration file there would double-count the glossary.
    Only the in-process realtime translate — whose fresh per-run aggregator does
    NOT contain the glossary tokens — needs this. Best-effort; a failed emit
    never fails the job.

    ``snap_after_pass1b`` is None when Pass 1b did not run or failed (fast-only).

    ``snap_pass1a_start`` is None when Pass 1a did not run **at all** — the
    Auto-glossary-off runs (voice only, and carry-over + voice). The record then
    carries ``pass1a: null``, which is not the same as a zeroed PassUsage: an
    all-zero pass naming a model reads as "it ran and cost nothing", and that is
    the falsehood D-230 took out of the cost columns. ``snap_after_pass1a`` is
    then simply the snapshot Pass 1b's diff starts from.
    """
    try:
        from app.pricing import compute_cache_savings_usd, compute_cost_usd

        agg = current_aggregator()
        snap = agg.snapshot() if agg is not None else {}
        if not snap:
            return
        pass1a_pu = diff_pass_usage(
            before=snap_pass1a_start, after=snap_after_pass1a,
            model=fast_model, wall_clock_seconds=pass1a_wall,
        ) if snap_pass1a_start is not None else None
        if snap_after_pass1b is not None:
            pass1b_pu = diff_pass_usage(
                before=snap_after_pass1a, after=snap_after_pass1b,
                model=style_model, wall_clock_seconds=pass1b_wall,
            )
        else:
            pass1b_pu = None
        _emit_calibration(
            paths=paths, job_id=job_id,
            job_kind="glossary_two_pass",
            target_language=target_language, mode="realtime",
            models={"pass1a": fast_model if pass1a_pu is not None else None,
                    "pass1b": style_model if pass1b_pu is not None else None,
                    "translate": None, "polish": None},
            per_pass_usage={"pass1a": pass1a_pu, "pass1b": pass1b_pu,
                            "translate": None, "polish": None},
            pass1b_attempts=pass1b_attempts,
            started_at=started_at,
            target_chars=None,
            cost_usd=compute_cost_usd(snap),
            cache_savings_usd=compute_cache_savings_usd(snap),
        )
    except Exception:
        logger.exception("Inline glossary calibration emit failed")


async def _emit_single_pass_calibration(
    *,
    paths: BookPaths,
    job_id: str,
    job_kind: str,           # "translate" | "polish" | "glossary"
    pass_key: str,           # "translate" | "polish" | "pass1a"
    target_language: str,
    mode: str | None,
    model: str,
    chapters_dir: Path | None,    # for target_chars; None → null
    run_stats: dict[str, Any] | None,
    submitted_at: float | None = None,
    chapters_translated: int | None = None,
    chapters_total: int | None = None,
) -> None:
    """Emit calibration for a job that ran exactly one pass against a
    book. Used by translate_book_job, finalize_batch_job,
    polish_book_job_source_aware, and the legacy generate_glossary_job.

    Callers pass `submitted_at` directly (the epoch-float set at job
    entry). Pulls aggregator snapshot + split-fallback count via
    _emit_calibration. Best-effort: any exception is logged + swallowed.

    `chapters_translated` / `chapters_total` default to None and are the
    caller's judgement: pass them only when every token in this record paid
    for a chapter counted in it. Deliberately NOT derived from
    run_stats["translatable_chapters"] here, tempting though it is — that
    field means "chapters this book could translate", not "chapters this run
    sent to a model". Realtime translate and batch finalize pass them; polish,
    glossary and preview do not (docs/DIAGNOSTIC_SPIKE.md defect 4).
    """
    try:
        from app.calibration import _sum_chapter_chars

        agg = current_aggregator()
        usage_full = agg.snapshot() if agg is not None else {}
        started_at = submitted_at
        wall_clock = (time.time() - started_at) if started_at else None

        # Single-pass jobs put all aggregator usage under one pass key.
        # before={} → diff is the whole snapshot (since the aggregator
        # was fresh on job entry).
        pass_usage = diff_pass_usage(
            before={}, after=usage_full, model=model,
            wall_clock_seconds=wall_clock,
        )

        per_pass: dict[str, dict[str, Any] | None] = {
            "pass1a": None, "pass1b": None,
            "translate": None, "polish": None,
            "critic": None,
        }
        per_pass[pass_key] = pass_usage

        models_map: dict[str, str | None] = {
            "pass1a": None, "pass1b": None,
            "translate": None, "polish": None,
            "critic": None,
        }
        models_map[pass_key] = model

        # Critic attribution (polish-job only). Q4 of BESLUTADE FRÅGOR:
        # use model-attribution. critic-tokens live in
        # usage_by_model[critic_model]; we extract them from there to
        # populate per_pass_usage["critic"]. When critic_model ==
        # polish_model, the bucket carries BOTH passes' tokens — we
        # cannot separate without per-call tagging. Surface that via
        # the critic_polish_models_share flag so aggregate_calibration
        # can flag the cell as blended.
        critic_calls_v: int | None = None
        critic_skipped_too_short_v: int | None = None
        critic_failed_v: int | None = None
        critic_disabled_count_v: int | None = None
        polish_skipped_by_critic_v: int | None = None
        polish_triggered_by_critic_v: int | None = None
        critic_polish_models_share = False

        if pass_key == "polish" and agg is not None:
            critic_snap = agg.critic_snapshot()
            critic_calls_v = critic_snap["critic_calls"]
            critic_skipped_too_short_v = critic_snap["critic_skipped_too_short"]
            critic_failed_v = critic_snap["critic_failed"]
            critic_disabled_count_v = critic_snap["critic_disabled_count"]
            polish_skipped_by_critic_v = critic_snap["polish_skipped_by_critic"]
            polish_triggered_by_critic_v = critic_snap["polish_triggered_by_critic"]

            # Only attribute critic to per_pass when critic ran (not
            # when disabled or never reached due to standalone).
            if critic_calls_v and critic_calls_v > 0:
                from app.critic import critic_config
                critic_model_name = critic_config().model
                models_map["critic"] = critic_model_name
                if critic_model_name in usage_full:
                    per_pass["critic"] = diff_pass_usage(
                        before={}, after={
                            critic_model_name: usage_full[critic_model_name],
                        },
                        model=critic_model_name,
                        wall_clock_seconds=None,
                    )
                # Same-model attribution detection: when critic and
                # polish ran on the same model, per_pass["critic"] and
                # per_pass["polish"] both reflect the SAME usage_full
                # bucket → tokens are double-counted across the two
                # passes. Aggregator script uses the flag to mark
                # cells as blended rather than mis-aggregate.
                if critic_model_name == model:
                    critic_polish_models_share = True

        target_chars = _sum_chapter_chars(chapters_dir) if chapters_dir else None

        # cost_usd preference order:
        #   1. run_stats's pre-computed value (translate / polish — already
        #      runs through compute_cost_usd with the canonical aggregator)
        #   2. Live compute from aggregator snapshot (glossary jobs that
        #      don't build run_stats — gives them a cost_usd for free)
        cost_usd = (run_stats or {}).get("cost_usd")
        cache_savings = (run_stats or {}).get("cache_savings_usd")
        if cost_usd is None and usage_full:
            try:
                from app.pricing import (
                    compute_cache_savings_usd, compute_cost_usd,
                )
                cost_usd = compute_cost_usd(usage_full, mode=mode)
                cache_savings = compute_cache_savings_usd(usage_full, mode=mode)
            except Exception as exc:
                logger.exception("Cost computation failed (mode=%s): %s", mode, exc)
                cost_usd = 0.0
                cache_savings = 0.0

        _emit_calibration(
            paths=paths,
            job_id=job_id,
            job_kind=job_kind,
            target_language=target_language,
            mode=mode,
            models=models_map,
            per_pass_usage=per_pass,
            pass1b_attempts=None,
            started_at=started_at,
            target_chars=target_chars,
            cost_usd=cost_usd,
            cache_savings_usd=cache_savings,
            critic_calls=critic_calls_v,
            critic_skipped_too_short=critic_skipped_too_short_v,
            critic_failed=critic_failed_v,
            critic_disabled_count=critic_disabled_count_v,
            polish_skipped_by_critic=polish_skipped_by_critic_v,
            polish_triggered_by_critic=polish_triggered_by_critic_v,
            critic_polish_models_share=critic_polish_models_share,
            chapters_translated=chapters_translated,
            chapters_total=chapters_total,
        )
    except Exception:
        # Catch-all here AND inside emit_calibration_record so a bug in
        # this wiring layer (e.g. a state hash with unexpected types)
        # also fails open.
        logger.exception(
            "Single-pass calibration emit failed for job %s (kind=%s)",
            job_id, job_kind,
        )


# ─── Asterisk-normalisation auto-step ───────────────────────────────────────
#
# Mistral occasionally emits literal `*text*` instead of preserving italic
# markup. The DEL B prompt fix prevents most of this; this auto-step is the
# safety net that runs after every translate / batch-finalise / source-aware
# polish output is written, comparing the result to the source EPUB and
# rewriting any remaining asterisks into the right markup. Standalone polish
# is skipped (no source available — see `_try_normalize_asterisks`).
#
# Best-effort: any exception is caught, logged, and surfaced via a warning
# string in the colophon. The non-normalised EPUB stays on disk; the job
# completes either way.


def _try_normalize_asterisks(
    *,
    original_path: Path | None,
    output_path: Path,
) -> dict[str, Any]:
    """Run asterisk normalisation on `output_path` against `original_path`.

    Returns a dict with these fields (always all five present):
      applied:                 bool
      count:                   int   actionable decisions made
      warning:                 str | None  exception message if normalize crashed
      skipped:                 str | None  reason when skipped (no source, etc.)
      auto_stripped_review:    list[str]   "<chapter>#p<idx>" for REVIEW→STRIP fallbacks
      mutated_book:            EpubBook | None  caller writes if not None

    Failure mode: any exception is caught and reported via `warning`;
    `mutated_book` stays None so the caller leaves the on-disk file
    untouched. The job completes; the colophon shows the warning row.
    """
    if original_path is None:
        return {
            "applied":              False,
            "count":                0,
            "warning":              None,
            "skipped":              "no_original_available",
            "auto_stripped_review": [],
            "mutated_book":         None,
        }
    if not original_path.exists():
        return {
            "applied":              False,
            "count":                0,
            "warning":              None,
            "skipped":              "no_original_available",
            "auto_stripped_review": [],
            "mutated_book":         None,
        }
    try:
        from app.asterisk_normalize import Action, normalize_epub
        report, mutated = normalize_epub(
            original_path=original_path,
            translated_path=output_path,
            apply=True,
            output_path=output_path,
            auto_mode=True,
        )
        if report.structural_errors:
            return {
                "applied":              False,
                "count":                0,
                "warning":              "; ".join(report.structural_errors),
                "skipped":              None,
                "auto_stripped_review": [],
                "mutated_book":         None,
            }
        actionable_count = sum(
            1 for d in report.decisions
            if d.action in (Action.STRIP, Action.WRAP_QUOTES, Action.WRAP_ITALIC)
        )
        # Track auto-fallback strips separately so an operator can later audit
        # which paragraphs were stripped under uncertainty (vs. confidently).
        auto_stripped_review = [
            f"{d.chapter_file_name}#p{d.para_index_in_chapter}"
            for d in report.decisions
            if d.action == Action.STRIP and "auto-fallback" in (d.reason or "")
        ]
        return {
            "applied":              True,
            "count":                actionable_count,
            "warning":              None,
            "skipped":              None,
            "auto_stripped_review": auto_stripped_review,
            "mutated_book":         mutated,
        }
    except Exception as exc:
        logger.warning(
            "Asterisk normalisation failed (%s) — leaving non-normalised EPUB at %s",
            exc, output_path, exc_info=True,
        )
        return {
            "applied":              False,
            "count":                0,
            "warning":              str(exc),
            "skipped":              None,
            "auto_stripped_review": [],
            "mutated_book":         None,
        }


def _try_apply_typography(*, paths: BookPaths, output_path: Path,
                          target_language: str) -> int:
    """Opt-in target-language quote typography (feature N1a), best-effort.

    Runs at finalize, AFTER asterisk-normalisation + colophon have written the
    EPUB, so it operates on the final on-disk file. Gated per book by
    ``meta.json["quote_typography"]`` (stamped at translate-start from the global
    UI flag), so a polish run inherits the translation's choice and pre-feature
    books stay in canonical ASCII. Any failure leaves the EPUB untouched.
    """
    try:
        if not resolve_book_quote_typography(paths):
            return 0
        from app.typography import apply_typography_to_epub
        return apply_typography_to_epub(output_path, target_language)
    except Exception as exc:
        logger.warning("Quote typography pass failed (%s) — leaving EPUB at %s",
                       exc, output_path)
        return 0


def _try_write_fidelity_receipt(
    *,
    paths: BookPaths,
    output_path: Path,
    pass_kind: str,
    bilingual_mode: bool,
) -> None:
    """Record what the source's markup did on its way into the delivered book.

    Runs LAST on the finalize path, after the colophon re-render and the
    typography pass have both had their chance to rewrite the EPUB, so it
    measures the bytes the reader gets and not an intermediate.

    Skipped for a bilingual build: that output carries every source block twice,
    so `_find_paragraphs` returns roughly double and every chapter would be
    discarded as a count mismatch. A receipt that says "0 chapters measurable"
    on a healthy book is worse than no receipt, so it writes nothing instead.

    Best-effort in the strongest sense: this is a receipt for work already paid
    for and finished, and no failure here may touch the run. Any exception is
    logged and swallowed, exactly like the colophon injectors.
    """
    if bilingual_mode:
        return
    try:
        if not paths.source.exists() or not output_path.exists():
            return
        from app.fidelity import compare_epubs

        record = compare_epubs(paths.source, output_path)
        record["output"] = output_path.name

        existing: dict[str, Any] = {}
        if paths.fidelity.exists():
            try:
                loaded = json.loads(paths.fidelity.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, json.JSONDecodeError):
                # A corrupt receipt is replaced, not repaired. It carries no
                # state anything else depends on.
                existing = {}
        existing[pass_kind] = record
        write_text_atomic(
            paths.fidelity,
            json.dumps(existing, ensure_ascii=False, indent=2),
        )
        logger.info(
            "fidelity(%s): %d blocks over %d chapters, %d skipped, findings=%s",
            pass_kind, record["blocks_compared"], record["chapters_compared"],
            record["chapters_skipped"], record["findings"] or "none",
        )
    except Exception as exc:  # noqa: BLE001 — a receipt must never sink a run
        logger.warning("Fidelity receipt failed (%s) for %s", exc, output_path,
                       exc_info=True)


def _post_normalize_finalise(
    *,
    paths: BookPaths,
    output_path: Path,
    target_language: str,
    translate_stats: dict[str, Any] | None,
    polish_stats: dict[str, Any] | None,
    norm_result: dict[str, Any],
    bilingual_mode: bool = False,
    pass_kind: str | None = None,
) -> dict[str, Any] | None:
    """Re-render the colophon after asterisk-normalisation (see
    ``_finalise_colophon_after_normalize``), then apply target-language quote
    typography, then write the structure-fidelity receipt. Thin wrapper so all
    three run on every finalize path (translate / polish / batch) exactly once,
    in the order that leaves each one measuring or editing the right bytes.

    `pass_kind` names which pass wrote `output_path`. The four job paths pass
    `polish_stats` only when polish is the pass being finalized, so the default
    derivation is exact for them; `rebuild_output_epub` knows its own pass and
    passes it explicitly, because it loads BOTH summaries off disk and the
    derivation would call a translate rebuild "polish" on any book that had
    also been polished.
    """
    result = _finalise_colophon_after_normalize(
        paths=paths, output_path=output_path, target_language=target_language,
        translate_stats=translate_stats, polish_stats=polish_stats,
        norm_result=norm_result, bilingual_mode=bilingual_mode,
    )
    _try_apply_typography(
        paths=paths, output_path=output_path, target_language=target_language,
    )
    _try_write_fidelity_receipt(
        paths=paths, output_path=output_path,
        pass_kind=pass_kind or ("polish" if polish_stats is not None else "translate"),
        bilingual_mode=bilingual_mode,
    )
    return result


def _finalise_colophon_after_normalize(
    *,
    paths: BookPaths,
    output_path: Path,
    target_language: str,
    translate_stats: dict[str, Any] | None,
    polish_stats: dict[str, Any] | None,
    norm_result: dict[str, Any],
    bilingual_mode: bool = False,
) -> dict[str, Any] | None:
    """If normalisation produced any colophon-relevant change (count > 0,
    warning, or skipped), update the relevant run-stats with the new
    fields, re-render the colophon in the output EPUB, and write again.

    Returns the updated run_stats dict (the same `translate_stats` or
    `polish_stats` reference, mutated) or None if no update was needed.

    Two sources of mutated-book to write:
      1. norm_result["mutated_book"] — normalize_epub returned this when
         apply=True actually changed paragraphs.
      2. Read back from `output_path` — for warning/skipped cases where
         normalize didn't change content but the colophon still wants
         to show the row.
    """
    needs_update = (
        norm_result["count"] > 0
        or norm_result["warning"] is not None
        or norm_result["skipped"] is not None
    )
    if not needs_update:
        return None

    # Decide which run_stats dict to populate. Polish-only output (no
    # translate_stats present) updates polish; otherwise translate.
    target_stats = translate_stats if translate_stats is not None else polish_stats
    if target_stats is None:
        return None
    target_stats["asterisks_normalised"] = norm_result["count"]
    target_stats["normalisation_warning"] = norm_result["warning"]
    target_stats["normalisation_skipped"] = norm_result["skipped"]
    target_stats["auto_stripped_review_paragraphs"] = norm_result["auto_stripped_review"]

    # Source the book to write from: prefer normalize's mutated_book
    # (it already has the asterisk fixes); else read back from disk.
    book_to_write = norm_result.get("mutated_book")
    if book_to_write is None:
        try:
            book_to_write = safe_read_epub(output_path)
        except Exception as exc:
            logger.warning(
                "Could not read back %s to update colophon (%s) — colophon will "
                "lack the auto-normalisering row, EPUB itself is unchanged",
                output_path, exc,
            )
            return target_stats

    # Replace the colophon item with a freshly-rendered one carrying the
    # updated stats. replace_colophon_in_book is a no-op if the EPUB has
    # no colophon (defensive — every job in the pipeline injects one).
    replace_colophon_in_book(
        book_to_write,
        paths=paths,
        target_language=target_language,
        translate_stats=translate_stats,
        polish_stats=polish_stats,
    )
    epub_safe_write(book_to_write, output_path, target_language=target_language)

    # ebooklib's write_epub() strips <head> children — re-inject from the
    # source EPUB just like the primary rebuild paths do. Without this,
    # any job where normalisation actually fires loses the <head> contents
    # restored by the earlier reinject_heads_in_output_epub call.
    reinject_heads_in_output_epub(
        output_path,
        paths.source,
        extra_css_hrefs=["libyx-bilingual.css"] if bilingual_mode else [],
    )
    return target_stats


# ---------- Pass 1: generate glossary ---------------------------------------

async def generate_glossary_job(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    model: str,
    target_language: str,
) -> dict:
    """Read the uploaded EPUB, run Pass 1 with the chosen model, save glossary.

    target_language is passed through to the analyst prompt so style_examples
    and idiomatic_phrases.suggested_translation are written in that language.
    """
    _install_usage_aggregator()

    paths = book_paths(epub_id)
    if not paths.source.exists():
        await runner.set_state(job_id, status="failed",
                               **_err(f"Source EPUB missing: {paths.source}", "error.sourceEpubMissing", path=str(paths.source)))
        raise RuntimeError(f"Source EPUB missing: {paths.source}")

    # Fix C step 3 — skip the glossary LLM call if a previous attempt
    # of this same job already wrote a valid glossary to disk. On retry
    # (job crash or restart) a deep-glossary pass with Opus costs
    # €0.5–€2 — Fix C investigation §3.1 documents the spill.
    existing_glossary = existing_valid_glossary(paths)
    if existing_glossary is not None:
        logger.info(
            "Glossary already exists for %s — skipping regeneration",
            epub_id,
        )
        await runner.set_state(
            job_id,
            status="complete", phase="done",
            phase_label="Glossary ready (cached)",
            epub_id=epub_id, model=model, target_language=target_language,
            submitted_at=time.time(),
            glossary=existing_glossary,
            skipped_regeneration=True,
        )
        return existing_glossary

    _submitted_at = time.time()
    await runner.set_state(
        job_id,
        status="running", phase="reading_epub",
        phase_label="Analyzing book style…",
        epub_id=epub_id, model=model, target_language=target_language,
        # submitted_at powers the client-side ETA on the active-job page
        # (elapsed = now - submitted_at; per-chapter rate; remaining =
        # rate × chapters_remaining). Without this, "Time left" stays "—".
        submitted_at=_submitted_at,
    )

    try:
        book_text = extract_book_text(paths.source)
    except Exception as exc:
        await runner.set_state(job_id, status="failed",
                               **_err(f"Could not parse EPUB: {exc}", "error.couldNotParseEpub", exc=str(exc)))
        raise

    if not book_text.strip():
        await runner.set_state(job_id, status="failed",
                               **_err("No text content found in EPUB", "error.noTextContent"))
        raise RuntimeError("No text content found in EPUB")

    await runner.set_state(job_id, phase="generating_glossary",
                           phase_label="Analyzing book style…",
                           book_text_chars=len(book_text))

    try:
        glossary = await build_glossary_with_model(
            book_text, model, target_language=target_language,
            failure_log_path=paths.root / "pass1_failures.log",
        )
    except Exception as exc:
        await runner.set_state(
            job_id, status="failed",
            **_err(f"Glossary LLM call failed: {exc}", "error.glossaryLlmFailed", exc=str(exc)),
        )
        raise

    # by_alias=True so disk JSON keeps the "register" key the LLM produced
    # and the translator.py formatters expect (the Python attribute is
    # language_register to avoid shadowing BaseModel.register).
    glossary_dict = glossary.model_dump(by_alias=True)
    write_text_atomic(
        paths.glossary,
        json.dumps(glossary_dict, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    await runner.set_state(
        job_id,
        status="complete", phase="done", **_usage_snapshot_kwargs(),
        phase_label="Glossary ready",
        glossary=glossary_dict,
    )
    # Calibration: legacy single-pass glossary. Counts as the "pass1a"
    # cell in the aggregator (extracts names + terms + idioms in one
    # call, same role as Pass 1a in the two-pass flow). No translate /
    # polish output yet → target_chars = None.
    await _emit_single_pass_calibration(
        paths=paths, job_id=job_id,
        job_kind="glossary", pass_key="pass1a",
        target_language=target_language, mode=None, model=model,
        chapters_dir=None,
        run_stats=None,
        submitted_at=_submitted_at,
    )
    return glossary_dict


# ---------- Pass 1 (two-pass): fast names + style analysis -----------------

async def generate_glossary_two_pass_job(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    target_language: str,
    fast_model: str = "claude-haiku-4-5-20251001",
    style_model: str = "claude-opus-4-8",
    sampling: str = "smart",            # "smart" | "full"
    mode: str = "realtime",             # "realtime" | "batch" (batch falls back to realtime)
    name_policy: str | None = None,     # user-set; steers extraction AND translate
    deep_terms: bool = False,           # user-set; whole-book term pass in Pass 1a
    collect_fields: "list[str] | None" = None,  # user-set; which Pass 1a fields
) -> dict:
    """Two-pass glossary: fast model for names/terms/idioms, style model for
    voice/characters/examples/cultural notes. Merged into a single 2.0
    Glossary written to disk.

    Graceful degradation:
      • Pass 1a fails → translate runs without any glossary.
      • Pass 1b fails → keep Pass 1a output as the final glossary
        (degrades to single-pass quality).

    `mode="batch"` is currently downgraded to realtime with a worker-log
    warning. Real batch glossary support requires a generic single-request
    batch submission layer (the existing submit_batch_job is wired for
    chapter-marker translation); will land as a follow-up.
    """
    _install_usage_aggregator()

    paths = book_paths(epub_id)
    if not paths.source.exists():
        await runner.set_state(job_id, status="failed",
                               **_err(f"Source EPUB missing: {paths.source}", "error.sourceEpubMissing", path=str(paths.source)))
        raise RuntimeError(f"Source EPUB missing: {paths.source}")

    # Fix C step 3 — same skip as generate_glossary_job. A retry that
    # finds a valid glossary on disk hands it back without paying for
    # Pass 1a + Pass 1b again. If the on-disk glossary came from a
    # successful 1a but failed 1b, we still skip — that was the
    # "graceful degradation" outcome the previous attempt accepted.
    existing_glossary = existing_valid_glossary(paths)
    if existing_glossary is not None:
        logger.info(
            "Two-pass glossary already exists for %s — skipping regeneration",
            epub_id,
        )
        await runner.set_state(
            job_id,
            status="complete", phase="done",
            phase_label="Glossary ready (cached)",
            epub_id=epub_id, model=style_model,
            target_language=target_language,
            fast_model=fast_model, style_model=style_model,
            sampling=sampling, mode=mode,
            submitted_at=time.time(),
            glossary=existing_glossary,
            skipped_regeneration=True,
        )
        return existing_glossary

    if mode == "batch":
        logger.warning(
            "[%s] mode='batch' requested for two-pass glossary, but batch "
            "glossary infrastructure is not yet implemented; downgrading to "
            "realtime.", job_id,
        )
        mode = "realtime"

    # Pass 1a honours the cancel flag between every paid step, including
    # between term-pass slices (G1) — the note that used to stand here said the
    # phase was uncancellable "until Tauri cancel controls are wired up", and
    # stayed after they were. Pass 1b is still one call and therefore still
    # all-or-nothing; a cancel lands when it returns.
    await runner.set_state(
        job_id,
        status="running", phase="reading_epub",
        phase_label="Analyzing book style…",
        epub_id=epub_id, model=style_model, target_language=target_language,
        fast_model=fast_model, style_model=style_model,
        sampling=sampling, mode=mode,
        submitted_at=time.time(),  # see generate_glossary_job for rationale
    )

    # Read once, derive both the full text (for Pass 1a) and the chapter
    # list (for Pass 1b sample selection).
    try:
        chapters = extract_book_chapters(paths.source)
    except Exception as exc:
        await runner.set_state(job_id, status="failed",
                               **_err(f"Could not parse EPUB: {exc}", "error.couldNotParseEpub", exc=str(exc)))
        raise
    book_text = "\n\n".join(chapters)

    if not book_text.strip():
        await runner.set_state(job_id, status="failed",
                               **_err("No text content found in EPUB", "error.noTextContent"))
        raise RuntimeError("No text content found in EPUB")

    # ─── Pass 1a: fast extraction ─────────────────────────────────────────
    await runner.set_state(job_id, phase="glossary_fast",
                           phase_label="Extracting names and terms…",
                           book_text_chars=len(book_text))

    # Per-pass calibration: snapshot the aggregator at each pass boundary
    # so the calibration record can attribute usage cleanly to Pass 1a vs
    # Pass 1b — even when both passes use the same model (typical
    # "Same as translation"-style configs collapse into one model bucket
    # otherwise). The snapshot is a deep-copy dict so subsequent
    # aggregator mutations don't show through.
    _agg_pass1a_start = (current_aggregator().snapshot()
                         if current_aggregator() is not None else {})
    _pass1a_started_at = time.time()

    _usage_log_ctx.set((paths.root, "_glossary"))
    # Pre-sample large books: proportional spread across all chapters so that
    # names appearing only in later chapters (or notes sections) are represented.
    # select_pass1a_samples() gives each chapter an equal character budget, unlike
    # a simple head-truncation which would miss everything after chapter 3-4 in a
    # large book.
    pass1a_input = select_pass1a_samples(chapters, max_chars=150_000)
    logger.info(
        "[%s] Pass 1a input: %d chars sampled from %d chars total (%d chapters)",
        job_id, len(pass1a_input), len(book_text), len(chapters),
    )
    try:
        fast = await build_glossary_fast(
            pass1a_input, fast_model, target_language,
            failure_log_path=paths.root / "pass1_failures.log",
            name_policy=name_policy,
            chapters=chapters,          # whole book — feeds the candidate pass
            deep_terms=deep_terms,      # and the chunked term pass, when asked
            collect_fields=collect_fields,
            # G1 — every paid step of the extraction now honours this.
            should_stop=lambda: runner.is_cancelled(job_id),
        )
    except Exception as exc:
        # Pass 1a failed → degrade gracefully to an empty glossary so that
        # Pass 1b (voice/style) can still run and produce a voice_profile.
        # Hard-failing here would leave the user with no glossary at all,
        # including no voice & style data, which is worse than a partial result.
        logger.warning(
            "[%s] Pass 1a (fast glossary) failed (%s); "
            "continuing with empty glossary so Pass 1b can still run",
            job_id, exc,
        )
        await runner.set_state(
            job_id,
            warning=f"Pass 1a (names/terms) failed: {exc}",
        )
        fast = FastGlossary(names=[], terms=[], idiomatic_phrases=[])

    # Pass 1a done → snapshot for the diff (this becomes the "before"
    # for Pass 1b's diff and the "after" for Pass 1a's diff).
    _agg_after_pass1a = (current_aggregator().snapshot()
                        if current_aggregator() is not None else {})
    _pass1a_wall_clock = time.time() - _pass1a_started_at

    # Persist the fast glossary as a 2.0 Glossary so a Pass 1b failure
    # leaves us with a usable glossary on disk (single-pass fallback).
    fast_only = Glossary(
        names=fast.names,
        terms=fast.terms,
        idiomatic_phrases=fast.idiomatic_phrases,
        name_renderings=fast.name_renderings,  # N2 — survive a Pass 1b failure
        name_policy=name_policy,               # user-set: survive it too
        collect_fields=collect_fields,         # ditto — read by a later Continue
        extracted_by=pass1a_provenance(
            fast_model, produced=pass1a_fields_requested(collect_fields)),
    )
    write_text_atomic(
        paths.glossary,
        json.dumps(fast_only.model_dump(by_alias=True), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("[%s] Pass 1a done: %d names, %d terms, %d idioms",
                job_id, len(fast.names), len(fast.terms), len(fast.idiomatic_phrases))

    # ─── Pass 1b: style analysis ──────────────────────────────────────────
    await runner.set_state(job_id, phase="glossary_style",
                           phase_label="Analyzing voice and style…")

    if sampling == "full":
        samples_text = book_text
    else:
        samples_text = select_representative_samples(chapters, max_chars=PASS1B_SAMPLE_CHARS)

    _pass1b_started_at = time.time()
    try:
        style, pass1b_attempts = await build_style_analysis_realtime(
            samples_text, fast, style_model, target_language,
            failure_log_path=paths.root / "pass1_failures.log",
        )
    except Exception as exc:
        # Pass 1b failed → keep the fast-only glossary on disk and chain
        # translate. The user gets degraded but functional output.
        logger.warning(
            "[%s] Pass 1b failed (%s); keeping fast-only glossary",
            job_id, exc,
        )
        await runner.set_state(
            job_id, status="complete", phase="done", **_usage_snapshot_kwargs(),
            phase_label="Glossary ready (fast-only)",
            glossary=fast_only.model_dump(by_alias=True),
            warning=f"Pass 1b (style) failed: {exc}",
            # Persistent flag (not just the transient phase_label) so the UI can
            # keep a banner up: voice & style was paid for but couldn't be built,
            # and the run continues with names/terms only (fix 15).
            voice_degraded=True,
        )
        # Calibration on the fallback path — only Pass 1a contributed
        # tokens. pass1b is None so the aggregator can spot
        # fallback-runs in (model, mode, pass1b=None) cells. We don't
        # know pass1b_attempts here (the call raised before returning a
        # count); leave it None so a "Pass 1b failed before counting"
        # datapoint is distinguishable from "Pass 1b succeeded with N
        # attempts".
        try:
            from app.pricing import compute_cache_savings_usd, compute_cost_usd
            _pass1a_pu = diff_pass_usage(
                before=_agg_pass1a_start, after=_agg_after_pass1a,
                model=fast_model, wall_clock_seconds=_pass1a_wall_clock,
            )
            _agg_now = (current_aggregator().snapshot()
                        if current_aggregator() is not None else {})
            _emit_calibration(
                paths=paths, job_id=job_id,
                job_kind="glossary_two_pass",
                target_language=target_language, mode=mode,
                models={"pass1a": fast_model, "pass1b": None,
                        "translate": None, "polish": None},
                per_pass_usage={"pass1a": _pass1a_pu, "pass1b": None,
                                "translate": None, "polish": None},
                pass1b_attempts=None,
                started_at=_pass1a_started_at,
                target_chars=None,
                cost_usd=compute_cost_usd(_agg_now, mode=mode) if _agg_now else None,
                cache_savings_usd=compute_cache_savings_usd(_agg_now, mode=mode)
                                  if _agg_now else None,
            )
        except Exception:
            logger.exception("Calibration emit failed (pass1b-fallback path)")
        return fast_only.model_dump(by_alias=True)

    # ─── Merge + persist ──────────────────────────────────────────────────
    merged = merge_glossaries(fast, style, fast_model, style_model,
                            name_policy=name_policy,
                            collect_fields=collect_fields)
    merged_dict = merged.model_dump(by_alias=True)
    write_text_atomic(
        paths.glossary,
        json.dumps(merged_dict, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "[%s] Pass 1b done: voice_profile + %d character_voices + "
        "%d style_examples + %d cultural_notes (%d LLM attempts)",
        job_id,
        len(style.character_voices), len(style.style_examples),
        len(style.cultural_notes), pass1b_attempts,
    )

    # Pass 1b done — snapshot for the post-1b diff.
    _agg_after_pass1b = (current_aggregator().snapshot()
                        if current_aggregator() is not None else {})
    _pass1b_wall_clock = time.time() - _pass1b_started_at

    # pass1b_attempts is recorded so cost-calibration can separate
    # 1-call (happy path) from 2-call (validation-retry) and 3-call
    # (permissive fallback) datapoints. See docs/CALIBRATION.md.
    await runner.set_state(
        job_id, status="complete", phase="done", **_usage_snapshot_kwargs(),
        phase_label="Glossary ready",
        glossary=merged_dict, pass1b_attempts=pass1b_attempts,
    )
    # Calibration: two-pass glossary, full success path. Both Pass 1a
    # and Pass 1b populated via snapshot diffs so same-model configs
    # ("Same as translation") still get clean per-pass attribution.
    try:
        from app.pricing import compute_cache_savings_usd, compute_cost_usd
        _pass1a_pu = diff_pass_usage(
            before=_agg_pass1a_start, after=_agg_after_pass1a,
            model=fast_model, wall_clock_seconds=_pass1a_wall_clock,
        )
        _pass1b_pu = diff_pass_usage(
            before=_agg_after_pass1a, after=_agg_after_pass1b,
            model=style_model, wall_clock_seconds=_pass1b_wall_clock,
        )
        _emit_calibration(
            paths=paths, job_id=job_id,
            job_kind="glossary_two_pass",
            target_language=target_language, mode=mode,
            models={"pass1a": fast_model, "pass1b": style_model,
                    "translate": None, "polish": None},
            per_pass_usage={"pass1a": _pass1a_pu, "pass1b": _pass1b_pu,
                            "translate": None, "polish": None},
            pass1b_attempts=pass1b_attempts,
            started_at=_pass1a_started_at,
            target_chars=None,
            cost_usd=compute_cost_usd(_agg_after_pass1b, mode=mode)
                     if _agg_after_pass1b else None,
            cache_savings_usd=compute_cache_savings_usd(_agg_after_pass1b, mode=mode)
                              if _agg_after_pass1b else None,
        )
    except Exception:
        logger.exception("Calibration emit failed (two-pass success path)")
    return merged_dict


# ---------- Preview helpers -------------------------------------------------


def _count_words_in_xhtml(content: bytes) -> int:
    """Count whitespace-delimited words in the text of an XHTML document.

    Uses lxml to strip all tags, then splits on whitespace. Fast enough
    to run on every chapter in select_preview_chapter without an extra
    EpubBook open.
    """
    try:
        from lxml import etree as _etree
        root = _etree.fromstring(content, _etree.XMLParser(resolve_entities=False, no_network=True))
        text = " ".join(root.itertext())
        return len(text.split())
    except Exception:
        # Malformed XHTML — fall back to byte-length heuristic (1 word ≈ 6 bytes)
        return len(content) // 6


def _measure_xhtml(content: bytes) -> tuple[int, int]:
    """Return (word_count, char_count) for XHTML content.

    char_count is used for token estimation: estimated_tokens ≈ chars × 0.33
    (matches TOKENS_PER_CHAR calibration in main.ts, 2026-05-13 run).
    Falls back to byte-length heuristics on parse failure.
    """
    try:
        from lxml import etree as _etree
        text = " ".join(_etree.fromstring(content, _etree.XMLParser(resolve_entities=False, no_network=True)).itertext())
        return len(text.split()), len(text)
    except Exception:
        chars = len(content.decode("utf-8", errors="replace"))
        return chars // 6, chars


def select_preview_chapter(
    doc_items: list[tuple[str, str, bytes]],
    landmarks_map: dict[str, str],
    *,
    word_threshold: int = 1500,
) -> tuple[tuple[str, str, bytes], str, int]:
    """Pick the best chapter for a preview run.

    Filters out non-translatable chapters (same rules as translate_book_job:
    index, copyright-page, etc.). Among the remaining translatable chapters:
    - Returns the first one with >= word_threshold words, or
    - Falls back to the longest translatable chapter if none meets the threshold.

    Returns: (doc_item, selection_reason, word_count)
      selection_reason: "first_chapter_meeting_threshold" |
                        "longest_available_no_chapter_met_threshold"

    Raises ValueError if doc_items is empty or has no translatable chapters.
    word_count is the count for the selected chapter.
    """
    translatable: list[tuple[tuple[str, str, bytes], int]] = []
    for item in doc_items:
        chapter_id, chapter_name, content = item
        landmark_type = landmarks_map.get(chapter_id)
        skip, _ = chapter_is_non_translatable(
            content, landmark_type=landmark_type, filename=chapter_name,
        )
        if not skip:
            wc = _count_words_in_xhtml(content)
            translatable.append((item, wc))

    if not translatable:
        raise ValueError("No translatable chapters found in doc_items")

    for item, wc in translatable:
        if wc >= word_threshold:
            return item, "first_chapter_meeting_threshold", wc

    # Fallback: return longest translatable chapter
    item, wc = max(translatable, key=lambda x: x[1])
    return item, "longest_available_no_chapter_met_threshold", wc


# ---------- Deterministic glossary-adherence post-check ---------------------

# Wired into translate + finalize but OFF by default. Empirically (30-book
# corpus, session 115) the per-chapter exact-match primitive produced ~4 false
# positives per chapter, dominated by three structural causes: names Swedish
# localizes (India→Indien, Socrates→Sokrates), terms with no suggested_translation
# (preserve-exactly then demands the English word in the Swedish text), and
# multi-word terms broken by inflection/word-order. Surfacing those as
# "review recommended" would mislead, so the live call sites are gated off
# pending a cross-chapter-consistency redesign. cli/check_glossary runs the
# check on demand regardless of this flag. Opt back in with
# LIBYX_GLOSSARY_CHECK_ENABLE=1.
_GLOSSARY_CHECK_ENABLED = read_env(
    "LIBYX_GLOSSARY_CHECK_ENABLE", "EPYX_GLOSSARY_CHECK_ENABLE",
) == "1"


def _xhtml_plaintext(data: "bytes | str") -> str:
    """Plain text from a full chapter XHTML document, robust to malformed
    markup. Mirrors epub.extract_book_chapters' parser cascade (XML recover →
    HTML) and returns whitespace-collapsed itertext. Used only for substring
    glossary matching, so block structure is irrelevant — whole-document text
    is sufficient.
    """
    if not data:
        return ""
    if isinstance(data, str):
        data = data.encode("utf-8")
    for parser in (
        etree.XMLParser(recover=True, resolve_entities=False, no_network=True),
        etree.HTMLParser(),
    ):
        try:
            root = etree.fromstring(data, parser)
        except Exception:
            continue
        if root is None:
            continue
        return " ".join(" ".join(root.itertext()).split())
    return ""


def _run_glossary_check(
    *,
    paths: "BookPaths",
    sid: str,
    chapter_id: str,
    chapter_name: str,
    source_bytes: bytes,
    translated_xhtml: str,
    glossary: dict | None,
) -> dict | None:
    """Advisory deterministic glossary-adherence check for one finished chapter.

    Flags anchored glossary forms (names, terms, idioms — see
    app.glossary_check) that occur in the source chapter but whose expected
    target form is absent from the translation. When any are found, persists a
    per-chapter ``{sid}.glossary_check.json`` next to the translated chapter
    and returns the summary dict ``{"name","term","idiom","total"}``. Returns
    None when there's no glossary or no violations.

    Flag-only and best-effort: this never gates acceptance and never raises —
    a string check cannot model morphology, so a flag is a review hint, not a
    verdict. (Terminology is enforced proactively via the FROZEN TERMINOLOGY
    block in the translate/polish prompts; the critic no longer flags
    glossary_violation — D-139.) Any failure is logged and swallowed.
    """
    if not glossary:
        return None
    try:
        violations = check_chapter_glossary(
            _xhtml_plaintext(source_bytes),
            _xhtml_plaintext(translated_xhtml),
            glossary,
        )
        if not violations:
            return None
        summary = summarize(violations)
        payload = {
            "chapter_id": chapter_id,
            "chapter_name": chapter_name,
            "summary": summary,
            "violations": [
                {
                    "kind": v.kind,
                    "source_form": v.source_form,
                    "expected_target": v.expected_target,
                    "preserve_exactly": v.preserve_exactly,
                    "detail": v.detail,
                }
                for v in violations
            ],
        }
        write_text_atomic(
            paths.chapters / f"{sid}.glossary_check.json",
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.warning(
            "Glossary check: chapter %s (%r) — %d anchored form(s) present in "
            "source but missing from translation (%d name / %d term / %d idiom)",
            chapter_id, chapter_name, summary["total"],
            summary["name"], summary["term"], summary["idiom"],
        )
        return summary
    except Exception:
        logger.exception(
            "Glossary check failed for chapter %s — skipping (advisory only)",
            chapter_id,
        )
        return None


def stash_source_chapter(paths, sid: str, raw_content: bytes) -> None:
    """Put this chapter's SOURCE bytes where the frontend can read them.

    The live side-by-side view needs both halves of one chapter while the run is
    still going. The translated half is already on disk; the source half is
    inside `source.epub`, and getting it out means resolving container.xml → OPF
    → spine and re-deriving `safe_id` — in Rust, alongside the Python that owns
    both. Writing it here costs one file per chapter (measured: 815 KB across a
    340-page novel, against a 6.5 MB source.epub already sitting beside it) and
    keeps the derivation in one language. Same trade the preview already makes
    with `preview/source_chapter.xhtml`.

    Best-effort by construction. This is a convenience for a view the user may
    never open; a full disk or a permissions fault must not take down a run that
    has already been paid for. Callers do not check the result and there is
    nothing useful they could do with it.
    """
    try:
        paths.chapters_source.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(paths.chapters_source / f"{sid}.xhtml", raw_content)
    except Exception as exc:  # noqa: BLE001 — never sink a paid run for a preview
        logger.debug("live-view source stash failed for %s: %s", sid, exc)


# ---------- Pass 2: translate book ------------------------------------------


async def _run_translate_chapter_loop_and_build(
    *,
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    target_language: str,
    model: str,
    glossary: dict | None,
    doc_items: list[tuple[str, str, bytes]],
    landmarks_map: dict[str, str],
    toc_map: dict[str, str] | None = None,
    skip_classifications: list[tuple[bool, str | None]] | None = None,
    output_path: "Path | None" = None,
    bilingual_mode: bool = False,
    bilingual_order: str = "translation_first",
    temperature: float | None = None,
    final: bool = True,
    glossary_mode: str = "unknown",
    submitted_at: float | None = None,
    skip_boilerplate: bool = True,
    include_colophon: bool = False,
    custom_instructions: str = "",
    review_translation: bool = False,
    review_model: str | None = None,
    chapter_concurrency: int | None = None,
) -> dict:
    """Translate chapter loop + EPUB rebuild for a given set of doc_items.

    `chapter_concurrency` is the user's requested chapters-at-once (D-385).
    Defaults to None, i.e. one at a time — a caller that does not know the
    parameter exists gets today's behaviour, never a parallel run. The value is
    a REQUEST: `resolve_chapter_concurrency` degrades it to 1 on any provider
    it was not measured for and caps it at that provider's in-flight limit.

    `skip_classifications`, when supplied, is the per-chapter (skip, reason)
    list already computed by translate_book_job's preflight — spine-aligned
    with `doc_items`. Reusing it avoids a second full XHTML parse per chapter
    (chapter_is_non_translatable falls through to etree.fromstring when there's
    no early landmark/filename/toc hit). Falls back to a fresh classification
    per chapter when absent (e.g. a single-chapter preview slice).

    `doc_items` is the spine-ordered list of chapters to translate:
    (chapter_id, chapter_name, raw_xhtml_bytes).

    `landmarks_map` maps chapter_id → epub:type token (Lager 1 of chapter
    classification; empty dict when the source has no landmarks).

    Factored out of translate_book_job so a future preview-chapter job can
    reuse the loop / resilience / rebuild plumbing with a different output
    path and a single-chapter doc_items slice.
    """
    # NOTE: no _install_usage_aggregator() here — called from translate_book_job
    # which already installed an aggregator. ContextVar inheritance carries it
    # through the await into this helper.
    paths = book_paths(epub_id)

    paths.chapters.mkdir(parents=True, exist_ok=True)

    # Record the exact realtime system prompt the model is steered by, for the
    # in-app "Show the prompt" panel. Stable steering only (no per-chapter
    # continuity). Best-effort; never blocks the translate loop.
    from app.prompt_record import write_realtime_translate_prompt_record
    write_realtime_translate_prompt_record(
        paths,
        job_id=job_id,
        model=model,
        target_language=target_language,
        glossary=glossary,
        custom_instructions=custom_instructions,
    )

    total = len(doc_items)
    await runner.set_state(job_id, phase="translating",
                           phase_label="Translating chapters…",
                           total_chapters=total, current_chapter=0,
                           # Stamped at zero so a reader can tell "this run has
                           # finished nothing yet" from "this run predates the
                           # field", which is the difference between drawing 0%
                           # and falling back to the pointer that cannot answer.
                           chapters_done=0)

    prev_summary = ""
    errors: list[dict] = []
    skipped_chapter_names: list[str] = []
    failed_chapter_names: list[str] = []  # human names of chapters left in source language
    failed_indices: list[int] = []  # 0-based chapters that raised → red grid tile
    omission_indices: list[int] = []  # 0-based chapters flagged by the omission guard
    drift_indices: list[int] = []  # 0-based chapters whose response looks renumbered
    glossary_flag_indices: list[int] = []  # 0-based chapters with glossary-adherence flags
    wrong_language_indices: list[int] = []  # 0-based chapters that read as the SOURCE language
    glossary_flag_total = 0  # running count of anchored forms missing from translations
    attempted_count = 0  # chapters that reached the translate_chapter call
    # Chapters that ended up with a file on disk — translated, skipped through,
    # or reused from a previous run. Replaces `idx - 1` in everything the user is
    # TOLD, because with a wave in flight `idx` is what was dispatched, not what
    # is done. It also no longer counts a FAILED chapter, which `idx - 1` did:
    # "the N chapters already translated are saved" was overcounting by every
    # failure before this.
    done_count = 0
    # WHICH chapters are done, not just how many (D-388). The grid used to derive
    # this from position — everything before `current_chapter` was drawn green —
    # and that is a one-at-a-time story: `current_chapter` is the chapter
    # DISPATCHED, so a wave of N painted up to N-1 tiles as finished before a
    # single reply came back. Measured on a live run: three tiles were green in a
    # screenshot 1, 2 and 4 minutes before their files existed. A set cannot say
    # that, in the same way `skipped_indices` and `failed_indices` cannot — they
    # are the pattern this follows, down to the 0-based indices.
    done_indices: list[int] = []
    anchor_pass_done = False  # the solo first chapter has run (or was resumed)

    # ── Chapter-level concurrency (D-385) ──────────────────────────────────
    # `concurrency` chapters translate at once, in WAVES: fill up to N, run
    # them, process every outcome, then start the next N. Not a continuous
    # pipeline, and that is the point — a provider outage discovered by one
    # chapter can only be hammered by its own wave's siblings (at most N-1
    # calls) instead of by every remaining chapter in the book, so the
    # recoverable-abort promise below survives with a bounded overshoot.
    #
    # N == 1 is today's behaviour by construction, not by a parallel code path:
    # the walk below fills `pending` to one item and flushes immediately, so
    # every chapter still runs alone, in spine order, with its own predecessor's
    # tail as continuity. Only the >1 case changes anything.
    concurrency = resolve_chapter_concurrency(model, chapter_concurrency)
    # THE CONTINUITY ANCHOR, and why it is not the rolling chain. With chapters
    # in flight together, "the previous chapter's ending" does not exist yet for
    # most of them. Instead the FIRST translatable chapter runs alone, and the
    # tail of the first chapter that SUCCEEDS (in spine order — the fold loop is
    # ordered, so this is deterministic) becomes a fixed style anchor for every
    # chapter after it. Those are usually the same chapter; they differ when the
    # anchor chapter fails, and then the next wave runs with no anchor rather
    # than the book serialising itself behind a chapter that will never produce
    # one.
    #
    # Three reasons over dropping continuity outright: it is deterministic (a
    # rolling "whatever finished last" anchor would make two runs of the same
    # book send different prompts, which is exactly the comparison this feature
    # exists to allow); it keeps a real sample of the book's voice in the target
    # language, which is what the tail is FOR (translator.py:4599 labels it
    # "for stylistic continuity"); and it makes the system prompt byte-identical
    # across every parallel chapter, so it can live in the cached prefix rather
    # than the uncached suffix (translator.py:4569).
    #
    # What it gives up: the tail comes from chapter 1 rather than from chapter
    # N-1. The loop already ships three weaker states — empty at chapter 1 and
    # after a skipped chapter, and STALE after a failed one, since prev_summary
    # is not reset on the failure paths — and batch mode has never had any
    # continuity at all. See docs/CHAPTER_PARALLELISM_INVESTIGATION.md §2-§3.
    anchor_summary: str | None = None
    # Recorded whenever the user ASKED for a wave, not only when they got one.
    # `resolve_chapter_concurrency` can degrade the request — an unadmitted
    # provider, the provider semaphore, or a per-minute token ceiling too small
    # to carry two replies (see `_ceiling_allows`) — and until now a request of
    # 8 that resolved to 1 wrote nothing and logged nothing, so the one case the
    # ceiling exists to catch was also the one case that left no trace.
    if concurrency > 1 or (chapter_concurrency or 1) > 1:
        await runner.set_state(job_id, chapter_concurrency=concurrency)
        if concurrency < (chapter_concurrency or 1):
            logger.warning(
                "Job %s: asked for %r chapters at a time, running %d — capped "
                "by the provider semaphore or by %s's own rate-limit ceiling",
                job_id, chapter_concurrency, concurrency, model,
            )
        else:
            logger.info(
                "Job %s: translating %d chapters at a time (requested %r, model %s)",
                job_id, concurrency, chapter_concurrency, model,
            )

    async def _translate_one(
        idx: int, chapter_id: str, chapter_name: str, raw_content: bytes,
        sid: str, xhtml_path: Path, summary_path: Path, continuity: str,
    ) -> dict:
        """Translate one chapter and persist it. Never touches the shared
        accumulator lists — it returns an outcome and the caller applies it in
        spine order, so a wave's bookkeeping is identical whatever order the
        chapters finish in.

        Raises only what must kill the job: `_FATAL_TRANSLATION_ERRORS` and
        genuine BaseExceptions. Everything else comes back as an outcome kind.
        """
        nonlocal attempted_count
        display = _chapter_display_name(toc_map, chapter_name, chapter_id)
        out: dict = {
            "idx": idx, "chapter_id": chapter_id, "display": display,
            "kind": "failed", "summary": "", "error": None, "exc": None,
            "report": None, "wrong_language": None, "glossary_summary": None,
        }

        # The source stash and the current-chapter state write stay in the WALK,
        # not here: they run for resumed and skipped chapters too, and moving
        # them would stop the live view flashing through those — a change to the
        # N == 1 path, which this feature is not allowed to make. With a wave in
        # flight the view therefore points at the last chapter dispatched, i.e.
        # one representative member of the wave.
        attempted_count += 1
        try:
            # Set INSIDE this coroutine, never in the loop that creates them:
            # `asyncio.gather` wraps each coroutine in a Task and a Task copies
            # the context at creation, so a binding made out there would be
            # shared by every chapter in the wave and attribute one chapter's
            # usage to another. Same rule the critic fan-out follows.
            _usage_log_ctx.set((paths.root, chapter_id))
            xhtml_out, summary_out, omission_report = await translate_chapter(
                xhtml_bytes=raw_content,
                target_language=target_language,
                model=model,
                glossary=glossary,
                prev_summary=continuity,
                should_stop=lambda: runner.is_cancelled(job_id),
                temperature=temperature,
                custom_instructions=custom_instructions,
            )
        except _FATAL_TRANSLATION_ERRORS:
            raise
        except RescueProviderOutage as exc:
            out["kind"] = "outage"
            out["exc"] = exc
            return out
        except Exception as exc:
            logger.exception("Translation failed for chapter %s", chapter_id)
            out["error"] = str(exc)
            return out

        out["report"] = omission_report

        # If the user cancelled while this chapter was translating,
        # translate_chapter returned a partial result (abandoned blocks were
        # flagged EPYX-UNTRANSLATED, no paid rescue). Do NOT persist it: a
        # written file satisfies the resume-skip (xhtml_path.exists()), so this
        # half-translated chapter would be treated as done forever and a later
        # Resume would never finish it. Leave it unwritten so Resume
        # re-translates this chapter in full.
        if await runner.is_cancelled(job_id):
            out["kind"] = "cancelled"
            return out

        # translate_chapter can return the ORIGINAL for four different reasons.
        # Two are correct (no <p> blocks, or none with translatable text — an
        # image plate); two are genuine failures, and those set failed_reason.
        # Writing a failure through would put source bytes on disk with NO
        # EPYX-UNTRANSLATED stamp: byte-identical to a deliberate skip, so
        # count_untranslated_blocks reports nothing, the resume-skip treats it
        # as done forever, and Recover cannot reach it either (salvage only
        # re-attempts marker-bearing chapters). Route it through the same
        # surface as a raised chapter instead: red grid tile, named in the
        # completion warning, and no file — so Resume genuinely re-translates
        # it. Mirrors the batch guard in _redo_whole_garbled_chapter.
        if omission_report.failed_reason:
            out["error"] = omission_report.failed_reason
            logger.error(
                "Chapter %s came back untranslated (%s) — not persisting it, so "
                "Resume re-translates instead of freezing it as source",
                chapter_id, omission_report.failed_reason,
            )
            return out

        # Validated on the way to disk (D-662): the pipeline downstream parses
        # a saved chapter strictly and skips it in silence when it cannot.
        save_chapter_xhtml(xhtml_path, xhtml_out,
                           book=paths.epub_id, chapter=f"{sid}.xhtml")

        # And checked for markup the model invented (D-664). `<är/>` is
        # well-formed XML, so the validator above cannot see it — a model that
        # writes `<` before a word produces a legal element name and a chapter
        # that parses. Detection only: the measured examples have lost
        # characters, so there is nothing safe to reconstruct, and the chapter
        # is kept because it is still the user's best available text.
        invented = unknown_element_names(xhtml_out.encode("utf-8"), raw_content)
        if invented:
            out["invented_markup"] = invented
            logger.warning(
                "%s chapter %s: %d element name(s) the model invented and "
                "neither the source nor any specification defines — the text "
                "around them is damaged and cannot be recovered: %s",
                paths.epub_id, f"{sid}.xhtml", sum(invented.values()),
                ", ".join(sorted(invented)[:6]),
            )
        write_text_atomic(summary_path, summary_out)
        out["kind"] = "written"
        out["summary"] = summary_out

        # Wrong-language guard — the pipeline's only semantic check, and the one
        # thing standing between a user-supplied endpoint and a fluent, fully
        # shipped book in the wrong language (which `_apply_output_language`
        # would then stamp as correct). Advisory, never gates: the disposition
        # everywhere in this loop is log-and-ship, because reverting to source is
        # worse than delivering flawed prose the reader can see.
        #
        # Custom endpoints only. Every model in the frozen registry is a known
        # frontier model, so running it there would spend time to confirm what is
        # already true — and 2.7% of real chapters are false alarms, which is
        # cheap as an expert-mode signal and pure noise as a default.
        #
        # Runs here, on a chapter this job actually translated: apparatus
        # (copyright, index, acknowledgements) is legitimately left in the source
        # language and never reaches this point, which is what keeps the check
        # honest — 24 of 29 "wrong language" hits in the measurement were exactly
        # that kind of chapter, correctly identified but not a defect.
        if is_custom_model(model):
            # meta["language"] is the BCP-47 code extracted from the source EPUB.
            # Read here rather than from `book`, which this function does not
            # open until after the chapter loop.
            verdict = check_output_language(
                chapter_plain_text(xhtml_out),
                target_language=target_language,
                source_language=load_meta(paths).get("language") or "",
            )
            if verdict.is_wrong_language:
                out["wrong_language"] = bcp47_to_english_name(verdict.detected)
                logger.warning(
                    "Chapter %d (%r): the translation %s — the endpoint may not "
                    "handle this language pair",
                    idx, chapter_name, verdict.reason,
                )

        # Deterministic glossary-adherence flag (advisory; never gates).
        # Off by default — see _GLOSSARY_CHECK_ENABLED.
        if _GLOSSARY_CHECK_ENABLED:
            out["glossary_summary"] = _run_glossary_check(
                paths=paths, sid=sid, chapter_id=chapter_id,
                chapter_name=chapter_name, source_bytes=raw_content,
                translated_xhtml=xhtml_out, glossary=glossary,
            )
        return out

    async def _flush(batch: list[tuple]) -> dict | None:
        """Run one wave and fold its outcomes into the run's bookkeeping.

        Returns None to carry on, or the job's early-exit payload (cancelled /
        interrupted) when this wave ended the run.
        """
        nonlocal prev_summary, anchor_summary, done_count, glossary_flag_total
        async with _spend_pulse(runner, job_id, model):
            results = await asyncio.gather(
                *[_translate_one(*item) for item in batch], return_exceptions=True,
            )

        # Anything that ESCAPED a chapter ends the whole job, before a single
        # outcome is folded in. Three kinds reach here and all three want the
        # same disposition:
        #   * `_FATAL_TRANSLATION_ERRORS` — the setting is the fault, so the next
        #     chapter fails identically (D-372: a DeepSeek preview at `max` spent
        #     16 001 of 16 001 output tokens thinking and wrote nothing).
        #   * true BaseExceptions — CancelledError, KeyboardInterrupt.
        #   * anything else — a bug in `_translate_one` itself, which catches
        #     Exception around the LLM call but not around the writes. Failing
        #     loudly beats losing a chapter quietly.
        # One loop, not a fatal-specific pass first: that pass was redundant
        # (this one re-raises the same objects) and a mutation proved no test
        # could tell the difference.
        for res in results:
            if isinstance(res, BaseException):
                raise res

        # Outcomes folded in spine order so the index lists and the warning names
        # read the same whatever order the network finished in. `asyncio.gather`
        # already returns results in INPUT order, so the sort is belt-and-braces
        # rather than the mechanism — it is what keeps the invariant true if this
        # ever becomes `as_completed` for earlier per-chapter feedback.
        for out in sorted(results, key=lambda r: r["idx"]):
            idx, kind = out["idx"], out["kind"]
            if kind == "outage":
                exc = out["exc"]
                # A sustained transient provider outage (rate-limit / daily
                # quota / 503 / timeout) hit during this chapter's per-block
                # rescue. Do NOT persist a chapter with blocks left in the
                # source language, and do NOT keep hammering the provider across
                # the remaining chapters — stop now and end the job RECOVERABLE.
                # Chapters already written stay on disk; the per-chapter
                # resume-skip (xhtml_path.exists()) reuses them for free when the
                # user presses Resume. status='interrupted' surfaces the Resume
                # banner (get_interrupted_jobs). Realtime mirror of
                # _abort_recoverable_rescue (batch path, D-163/D-164).
                logger.error(
                    "Job %s: translation paused at chapter %d/%d — provider "
                    "outage during rescue; keeping recoverable, no "
                    "EPYX-UNTRANSLATED stamp and no output EPUB: %s",
                    job_id, idx, total, exc,
                )
                # F2 (field report 2026-08-11): this arm RETURNS rather than
                # raises, so it never reaches sidecar.py's `except Exception` —
                # the one place that writes `error`. The row therefore carried
                # status='interrupted' with error=NULL, and the frontend's
                # interrupted branch hides the error UI outright, so the screen
                # read "Translation cancelled at chapter 27 of 238." — the word
                # *cancelled*, for something the user never cancelled, with no
                # cause and not even a "copy report" button. Say it here instead;
                # the batch mirror (_abort_recoverable_rescue) always has.
                cause, guidance, _daily, err_key = _provider_outage_cause(
                    exc, resume_action="Resume")
                err = (
                    f"Translation paused at chapter {idx}/{total} — {cause}. The "
                    f"{done_count} chapters already translated are saved and "
                    "will be reused for free, and nothing was left in the "
                    f"original language. {guidance}"
                )
                await runner.set_state(
                    job_id,
                    status="interrupted", phase="interrupted",
                    current_chapter=done_count,
                    # Raw exception text rides along in error_params so the
                    # frontend's provider-error categorization (userHintFor,
                    # which matches on "ratelimiterror"/"429"/…) still has the
                    # substrings it needs — the prose above deliberately
                    # doesn't contain them.
                    **_err(err, err_key, current=idx, total=total,
                           done=done_count, detail=str(exc)[:500]),
                )
                return {
                    "epub_id": epub_id,
                    "status": "interrupted",
                    "chapters_completed": done_count,
                    "reason": "provider_outage",
                    "error": err,
                }

            if kind == "cancelled":
                logger.info(
                    "Job %s cancelled during chapter %d/%d — discarding partial "
                    "chapter so Resume re-translates it in full",
                    job_id, idx, total,
                )
                await runner.set_state(
                    job_id,
                    status="cancelled", phase="cancelled",
                    current_chapter=done_count,
                    cancelled_at_chapter=idx,
                )
                return {
                    "epub_id": epub_id,
                    "status": "cancelled",
                    "chapters_completed": done_count,
                }

            if kind == "failed":
                errors.append({
                    "chapter_id": out["chapter_id"], "error": out["error"],
                })
                # Badge the failed chapter's grid tile red and remember its name
                # for the completion warning — a failed realtime chapter keeps
                # its SOURCE language in the output, which the all-green grid
                # otherwise hides.
                failed_indices.append(idx - 1)
                failed_chapter_names.append(out["display"])
                await runner.set_state(job_id, failed_indices=failed_indices)
                continue

            # ── written ────────────────────────────────────────────────────
            done_count += 1
            done_indices.append(idx - 1)
            prev_summary = out["summary"]
            if anchor_summary is None:
                anchor_summary = out["summary"]
            await runner.set_state(
                job_id,
                current_chapter=done_count,
                # How many chapters are FINISHED, published under its own name.
                # `current_chapter` cannot answer it: the dispatch write below
                # overwrites this one with the chapter STARTED, so the field
                # alternates between two meanings within a single wave and a
                # reader outside this loop cannot tell which one it is holding.
                # That is how the Library card came to draw 100% on a run with
                # chapters still in the air — it divided the pointer by the
                # total. Skipped chapters are counted here too (they are on
                # disk and nothing more will happen to them), which is why this
                # is `done_count` and not `len(done_indices)`.
                chapters_done=done_count,
                # Published from the SAME fold as done_count, so the count and
                # the set can never disagree about a chapter.
                done_indices=done_indices,
                **_usage_snapshot_kwargs(),
                **_running_cost_kwargs(),
            )

            if out["wrong_language"] is not None:
                wrong_language_indices.append(idx - 1)
                # The detail travels beside the indices so the UI can say WHICH
                # language it found instead of "wrong language". At a 2.7%
                # false-positive rate that distinction is the whole value:
                # "English in a Swedish chapter" is usually apparatus and
                # expected, while anything else is a real failure, and a bare
                # flag cannot tell those apart without reading the log.
                #
                # One object for the run, not one per chapter: the check is
                # binary against a known pair, so `detected` is always the
                # source language.
                await runner.set_state(
                    job_id,
                    wrong_language_indices=wrong_language_indices,
                    wrong_language_detail={
                        "expected": target_language,
                        "detected": out["wrong_language"],
                    },
                )

            gc_summary = out["glossary_summary"]
            if gc_summary:
                glossary_flag_indices.append(idx - 1)
                glossary_flag_total += gc_summary["total"]
                await runner.set_state(
                    job_id,
                    glossary_flag_indices=glossary_flag_indices,
                    glossary_flag_total=glossary_flag_total,
                )

            omission_report = out["report"]
            for blk_id, blk_ratio in omission_report.near_miss:
                logger.info(
                    "Omission near-miss: epub=%s chapter=%r block=%d ratio=%.2f",
                    epub_id, out["display"], blk_id, blk_ratio,
                )
            if omission_report.escalated:
                # Chapter has block(s) the omission guard could not rescue.
                # Persist the 0-based index so the UI can badge the grid tile.
                omission_indices.append(idx - 1)
                await runner.set_state(job_id, omission_indices=omission_indices)
                logger.warning(
                    "Chapter %d (%r): %d block(s) flagged as possible omission",
                    idx, out["display"], len(omission_report.escalated),
                )
            if omission_report.drift_segments:
                # Renumbered-response check (detect_translation_drift). A THIRD
                # annotation rather than reusing `omission`, for the reason the
                # frontend's own comment gives about wrongLanguage: these are
                # different failure modes with different fixes. "Content may be
                # missing" is rescuable per block; "paragraphs may sit in the
                # wrong places" is not, and a reader told the wrong one looks in
                # the wrong place. The chapter is written and kept — this badges,
                # it does not gate.
                drift_indices.append(idx - 1)
                await runner.set_state(job_id, drift_indices=drift_indices)
                logger.warning(
                    "Chapter %d (%r): response may be renumbered — %d block(s) "
                    "in segment(s) %s. NOT auto-corrected; verify by hand.",
                    idx, out["display"], omission_report.drift_blocks,
                    [(f, l, f"{o:+d}") for f, l, o in omission_report.drift_segments],
                )
        return None

    pending: list[tuple] = []
    for idx, (chapter_id, chapter_name, raw_content) in enumerate(doc_items, 1):
        # Cooperative cancellation point. We check before dispatching a chapter
        # so a running chapter's LLM calls aren't interrupted mid-flight; the
        # worst case is one wave's worth of API tokens.
        if await runner.is_cancelled(job_id):
            logger.info(
                "Job %s cancelled by user at chapter %d/%d",
                job_id, idx, total,
            )
            await runner.set_state(
                job_id,
                status="cancelled", phase="cancelled",
                current_chapter=done_count,
                cancelled_at_chapter=idx,
            )
            return {
                "epub_id": epub_id,
                "status": "cancelled",
                "chapters_completed": done_count,
            }

        sid = safe_id(chapter_id)
        xhtml_path = paths.chapters / f"{sid}.xhtml"
        summary_path = paths.chapters / f"{sid}.summary"

        # BEFORE the state write, not after: the state write is what tells the
        # frontend which chapter is running, and the live view reads the source
        # the moment it learns that. Writing it afterwards leaves a window where
        # the screen has a chapter id and no text to show for it.
        stash_source_chapter(paths, sid, raw_content)

        # `current_chapter` is the chapter DISPATCHED, which is what it has
        # always meant. With a wave in flight it leads the finished count by up
        # to `concurrency` chapters; it stays monotonic, and every number the
        # user is TOLD (the outage and cancel messages below) uses `done_count`,
        # which counts chapters actually on disk.
        await runner.set_state(
            job_id,
            phase="translating",
            current_chapter=idx,
            current_chapter_id=chapter_id,
            current_chapter_name=chapter_name,
            # The file stem for this chapter's two halves. Sent rather than
            # recomputed: `safe_id` is a regex plus an MD5 slice, and a second
            # implementation of it in Rust or TypeScript is a silent divergence
            # waiting for the first chapter id with punctuation in it.
            current_chapter_sid=sid,
            **_usage_snapshot_kwargs(),
            **_running_cost_kwargs(),
        )

        if xhtml_path.exists():
            # Resume from previous run
            prev_summary = (
                summary_path.read_text(encoding="utf-8")
                if summary_path.exists() else ""
            )
            done_count += 1
            # A chapter reused from a previous run is done in every sense the
            # grid cares about — its file is on disk and it is readable. Without
            # this a Resume would draw every inherited chapter as still running.
            done_indices.append(idx - 1)
            await runner.set_state(job_id, done_indices=done_indices,
                                   chapters_done=done_count)
            # A resumed run inherits its anchor from the last chapter already on
            # disk, rather than spending a solo chapter to rebuild one. Same
            # determinism (the file is fixed) and a better voice sample than an
            # empty string.
            if concurrency > 1 and anchor_summary is None and prev_summary:
                anchor_summary = prev_summary
            continue

        # EPUB 3 semantic skip: indexes, notes, bibliography, copyright pages,
        # and a few other publisher-marked sections pass through unchanged.
        # Source-language by convention; translating an index also breaks its
        # page references. Skipped chapters still land in chapters/ so the
        # rebuild step finds them. Reset prev_summary so the next chapter
        # doesn't inherit notes/index text as continuity context.
        landmark_type = landmarks_map.get(chapter_id)
        toc_title = toc_map.get(chapter_name) if toc_map else None
        # Reuse the (skip, reason) classification computed once in
        # translate_book_job's preflight (idx is 1-based here, so idx-1 indexes
        # the spine-aligned list); fall back to a fresh call for callers that
        # didn't supply it. Avoids a redundant full XHTML parse per chapter.
        if skip_classifications is not None and idx - 1 < len(skip_classifications):
            skip, reason = skip_classifications[idx - 1]
        else:
            skip, reason = chapter_is_non_translatable(
                raw_content,
                landmark_type=landmark_type,
                filename=chapter_name,
                toc_title=toc_title,
                skip_boilerplate=skip_boilerplate,
            )
        if skip:
            # Ambiguous-skip cases (e.g. landmark_type="backmatter") get
            # a warning so an operator can audit whether the policy fits
            # this specific book. Specific-skip cases (e.g. "index") are
            # logged at info level — the policy is settled.
            log_method = (
                logger.warning if reason and "ambiguous" in reason
                else logger.info
            )
            log_method(
                "Chapter %s (id=%s, epub:type='%s'): non-translatable, "
                "writing source through unchanged",
                chapter_name, chapter_id, reason,
            )
            write_bytes_atomic(xhtml_path, raw_content)
            write_text_atomic(summary_path, "")
            prev_summary = ""
            done_count += 1
            skipped_chapter_names.append(chapter_name)
            # The one place `done_count` moved and told nobody. A skipped
            # chapter is finished — its file is on disk and nothing more will
            # happen to it — so a progress figure that left it out would stall
            # on every book with front matter. One row write per skipped
            # chapter, and a book has a handful.
            await runner.set_state(job_id, chapters_done=done_count)
            continue

        pending.append((
            idx, chapter_id, chapter_name, raw_content, sid,
            xhtml_path, summary_path,
            # Continuity is decided HERE, at dispatch: the rolling predecessor's
            # tail when chapters run alone (today's behaviour, untouched), the
            # fixed anchor when they run together.
            prev_summary if concurrency == 1 else (anchor_summary or ""),
        ))
        # The first translatable chapter of a parallel run goes alone, to
        # produce the anchor the rest will share. Bounded to one chapter: if it
        # FAILS there is no anchor, and `anchor_pass_done` is what stops that
        # from silently pinning the whole book back to one-at-a-time.
        limit = 1 if (concurrency > 1 and not anchor_pass_done) else concurrency
        if len(pending) >= limit:
            early = await _flush(pending)
            pending.clear()
            anchor_pass_done = True
            if early is not None:
                return early

    if pending:
        early = await _flush(pending)
        pending.clear()
        if early is not None:
            return early

    # M-02: drop local reference to the raw chapter bytes before the rebuild
    # opens a second EpubBook, bounding peak memory to one parse at a time.
    del doc_items

    # D-021 verdict, computed HERE rather than after the rebuild (F12e).
    # Both inputs are final the moment the chapter loop ends, and everything
    # between here and the old location is either free or paid: the optional
    # critic review (one LLM call per chapter) and the TOC pass both used to
    # run before anything had decided the job was a write-off. Spending on
    # analysis of a translation we are about to declare failed is the one
    # case where the money buys nothing at all.
    failed_count = len(errors)
    _translation_failed = (
        attempted_count > 0 and failed_count / attempted_count >= 0.5
    )

    # Rebuild output EPUB. Stamp the skipped-chapter list so the colophon
    # can list which sections were intentionally left in the source language.
    await runner.set_state(
        job_id, phase="rebuilding_epub",
        skipped_chapter_names=skipped_chapter_names,
    )

    if output_path is None:
        output_path = resolve_output_path(paths, target_language)
    book = safe_read_epub(paths.source)
    if bilingual_mode and not book.get_item_with_href("libyx-bilingual.css"):
        book.add_item(make_bilingual_css_item())

    # Optional translation-review: run the critic on the finished translation so
    # the in-app quality report + analysis afterword have data. Runs BEFORE the
    # rebuild loop mutates item content (we need pristine source bytes), and only
    # for a complete translation (final=True — never an intermediate translate-
    # then-polish build). Best-effort: a failure never fails the EPUB build.
    # critic.json lands in polish_chapters/ → a later polish reuses it for free.
    _review_critic_results: "dict | None" = None
    if review_translation and final and not _translation_failed:
        paths.polish_chapters.mkdir(parents=True, exist_ok=True)
        _rev_doc_items: list[tuple[str, str, bytes]] = []
        _rev_source: dict[str, bytes] = {}
        for item in documents(book):
            cid = item.get_id()
            saved = paths.chapters / f"{safe_id(cid)}.xhtml"
            if saved.exists():
                _rev_doc_items.append((cid, item.get_name(), saved.read_bytes()))
                _rev_source[cid] = item.get_content()
        try:
            await runner.set_state(
                job_id, phase="critic_phase",
                phase_label="Reviewing translation…",
            )
            _review_critic_results = await _run_critic_for_all_chapters(
                runner=runner, job_id=job_id, paths=paths,
                doc_items=_rev_doc_items,
                source_by_chapter_id=_rev_source,
                landmarks_map=landmarks_map,
                glossary_dict=glossary,
                target_language=target_language,
                source_language=book.language or "",
                critic_model=review_model,
            )
        except Exception as exc:
            logger.warning(
                "Translation review failed (%s) — continuing without it", exc,
            )

    for item in documents(book):
        saved = paths.chapters / f"{safe_id(item.get_id())}.xhtml"
        if saved.exists():
            if bilingual_mode:
                source_bytes = item.get_content()
                translated_bytes = saved.read_bytes()
                bilingual_bytes = apply_bilingual_expansion(
                    source_bytes, translated_bytes, order=bilingual_order,
                    css_href=css_href_for_chapter(item.get_name()),
                )
                item.set_content(bilingual_bytes)
            else:
                item.set_content(saved.read_bytes())
        elif not is_nav(item):
            # The nav document is exempt because it is not a chapter and never
            # was one — `spine_documents_from_book` leaves it out, so no run
            # writes a file for it, and ebooklib rebuilds its bytes from
            # `book.toc` on write anyway. Warning about it would put a line
            # reading "not translated" in the log of every completely
            # successful run of the 167 library books that carry one.
            logger.warning(
                "Chapter %s not translated — using source bytes as fallback",
                item.get_id(),
            )
    # Build run stats from current state + the in-memory aggregator's
    # snapshot. The aggregator is canonical (it has the LAST chapter's
    # tokens; the per-chapter state mirror doesn't write the snapshot
    # again until the final status="complete" set_state). Without this,
    # the saved production_summary.json carries an under-count that
    # silently propagates into any future polish-pass colophon.
    _agg = current_aggregator()
    _usage = _agg.snapshot() if _agg is not None else None
    translate_stats = _build_run_stats(
        await runner.get_state(job_id), kind="translate",
        usage_by_model=_usage,
        include_colophon=include_colophon,
        bilingual=bilingual_mode,
    )
    # Coverage, so a retry over part of the book adds to the book's record
    # instead of replacing it (R3 / D-589). `attempted_count` is the only
    # honest "chapters this run sent to a model": the resume check and the
    # non-translatable skip both `continue` before it increments.
    _save_production_summary(
        paths, translate_stats, job_id=job_id,
        chapters_translated=attempted_count, chapters_total=total,
    )
    if include_colophon:
        _try_inject_colophon(
            book,
            paths=paths,
            target_language=target_language,
            translate_stats=translate_stats,
            polish_stats=None,
        )
    if _review_critic_results is not None:
        _try_inject_analysis_afterword(
            book,
            doc_items=[
                (it.get_id(), it.get_name(), b"")
                for it in documents(book)
            ],
            critic_results=_review_critic_results,
            target_language=target_language,
        )
    # Skipped when the run is already a write-off (F12e) — the EPUB is still
    # written so the user can inspect whatever did translate, but a table of
    # contents in the target language is not worth paying for on top of a
    # translation we are about to mark failed.
    if not _translation_failed:
        await translate_book_toc(book, target_language, model, glossary,
                                 cache_path=paths.toc_titles)
    epub_safe_write(book, output_path, target_language=target_language)

    # Restore original <head> contents (title/link/meta). ebooklib's
    # write_epub() unconditionally strips <head> children, so we
    # post-patch the just-written zip from the raw source. Bilingual mode
    # layers libyx-bilingual.css on top of the restored head.
    reinject_heads_in_output_epub(
        output_path,
        paths.source,
        extra_css_hrefs=["libyx-bilingual.css"] if bilingual_mode else [],
    )

    # Auto-normalise asterisks against the original source. Best-effort:
    # any failure leaves the EPUB as-just-written and surfaces a warning
    # in the colophon. The DEL B prompt fix prevents most asterisks from
    # appearing in the first place; this is the safety net.
    norm_result = _try_normalize_asterisks(
        original_path=paths.source, output_path=output_path,
    )
    updated = _post_normalize_finalise(
        paths=paths, output_path=output_path,
        target_language=target_language,
        translate_stats=translate_stats, polish_stats=None,
        norm_result=norm_result,
        bilingual_mode=bilingual_mode,
    )
    if updated is not None:
        _save_production_summary(
            paths, updated, job_id=job_id,
            chapters_translated=attempted_count, chapters_total=total,
        )

    # Final job status from the chapter-failure rate (D-021). ≥50% of
    # attempted chapters failed → the translation is not useful, mark as
    # failed. <50% → complete with a visible warning. The EPUB is always
    # written so the user can inspect whatever did translate.
    # `_translation_failed` was decided before the rebuild so the paid
    # review + TOC passes could be skipped (F12e); this branch only turns
    # it into the status and the user-facing message.
    if _translation_failed:
        final_status = "failed"
        first_err = errors[0]["error"] if errors else ""
        final_error: str | None = (
            f"{failed_count}/{attempted_count} chapters failed — "
            f"translation aborted. First error: {first_err}"
        )
    elif failed_count > 0:
        final_status = "complete"
        _names = ", ".join(failed_chapter_names[:5]) if failed_chapter_names else ""
        _more = (
            f" (+{len(failed_chapter_names) - 5} more)"
            if len(failed_chapter_names) > 5 else ""
        )
        _which = f": {_names}{_more}" if _names else ""
        final_error = (
            f"{failed_count} chapter(s) could not be translated and were left in "
            f"the original language{_which}. Run the translation again to retry "
            f"them — chapters that finished are reused for free."
        )
    else:
        final_status = "complete"
        final_error = None

    _cost_usd = _job_completion_cost_usd(
        translate_stats, paths, include_glossary=True,
    )
    if final:
        # Ask the provider what it actually charged. Empty unless this run was
        # on DeepSeek or OpenRouter and the numbers are honestly comparable.
        _recon = await _reconcile_balance_kwargs(runner, job_id, model, _cost_usd)
        await runner.set_state(
            job_id,
            status=final_status, phase="done", **_usage_snapshot_kwargs(),
            output_path=str(output_path),
            errors=errors,
            **({"cost_usd": _cost_usd} if _cost_usd is not None else {}),
            **({"error": final_error} if final_error is not None else {}),
            **_recon,
        )
    else:
        # Polish phase follows: skip the terminal complete/failed write.
        # Record the translated EPUB path so Rust can surface it if polish fails.
        # cost_usd carries the translate phase's spend for the live cost line;
        # `translate_cost_usd` carries it for the polish completion to add on
        # top. Two keys because they have different lifetimes: cost_usd is a
        # hot column the polish loop's per-chapter milestone overwrites with
        # the POLISH run's running total (jobs.py `_running_cost_kwargs`), so
        # by completion it no longer holds what its reader assumed. Reading it
        # as `prior_cost_usd` doubled the standalone total and silently
        # dropped the translate spend from the inline one (F10).
        # `translate_cost_usd` is a long-tail `extra` key nothing else writes.
        await runner.set_state(
            job_id,
            status="running", phase="translate_done",
            phase_label="Translation complete — polishing…",
            output_path=str(output_path),
            errors=errors,
            **({"cost_usd": _cost_usd, "translate_cost_usd": _cost_usd}
               if _cost_usd is not None else {}),
            **({"error": final_error} if final_error is not None else {}),
        )
    await _emit_single_pass_calibration(
        paths=paths, job_id=job_id,
        job_kind="translate", pass_key="translate",
        target_language=target_language, mode="realtime", model=model,
        chapters_dir=paths.chapters,
        run_stats=translate_stats,
        submitted_at=submitted_at,
        # Run coverage. attempted_count is the only honest "chapters this
        # run sent to a model" in the codebase: the resume check and the
        # non-translatable skip both `continue` before it increments, so a
        # resumed or subset run reports what it actually did rather than
        # what the book contains. source_chars always describes the whole
        # book, so without this pair a partial run is indistinguishable
        # from a cheap one (docs/DIAGNOSTIC_SPIKE.md defect 4).
        chapters_translated=attempted_count,
        chapters_total=total,
    )
    return {"epub_id": epub_id, "output_path": str(output_path), "errors": errors}


def _apply_chapter_override(
    chapter_id: str,
    classification: tuple[bool, "str | None"],
    overrides: "dict[str, bool] | None",
) -> tuple[bool, "str | None"]:
    """Apply the user's per-chapter selection on top of the heuristic skip
    decision. `overrides` maps spine chapter_id → should_translate (from the
    drop-time chapter-selection panel); ids absent from the map keep the
    heuristic default. Returns the (skip, reason) the job should use.

    Empty/None overrides ⇒ today's fully-automatic behaviour, unchanged. Forcing
    every chapter off trips the existing all-chapters-skipped guard for free.
    """
    if overrides:
        choice = overrides.get(chapter_id)
        if choice is True:
            return (False, None)
        if choice is False:
            return (True, "user-skipped")
    return classification


def chapter_skip_decision(
    chapter_id: str,
    name: str,
    content: bytes,
    *,
    landmarks_map: dict,
    toc_map: dict,
    skip_boilerplate: bool,
    overrides: "dict[str, bool] | None",
) -> tuple[bool, "str | None"]:
    """The (skip, reason) a run gives one spine document: the heuristic, then
    the reader's own pick on top.

    One function because three callers ask it: the realtime job, the batch job,
    and the glossary when it is scoped to the chosen chapters. Where two copies
    of this drifted, the glossary would read one set of chapters and the run
    translate another.
    """
    return _apply_chapter_override(
        chapter_id,
        chapter_is_non_translatable(
            content,
            landmark_type=landmarks_map.get(chapter_id),
            filename=name,
            toc_title=toc_map.get(name),
            skip_boilerplate=skip_boilerplate,
        ),
        overrides,
    )


def chapter_ids_to_translate(
    source: "Path | str",
    chapter_overrides: "dict[str, bool] | None",
    skip_boilerplate: bool = True,
) -> frozenset[str]:
    """The spine ids a run with this selection will translate.

    Opens the book the way `translate_book_job` does and applies the same
    decision, so a glossary built from these ids reads exactly the chapters the
    run translates. Chapters already translated by an earlier run are included,
    because the selection includes them: the glossary scope is about which
    chapters the book's translation covers, not which ones this run pays for.
    """
    book = safe_read_epub(Path(source))
    doc_items, landmarks_map, toc_map, _fixed = spine_documents_from_book(book)
    return frozenset(
        chapter_id
        for chapter_id, name, content in doc_items
        if not chapter_skip_decision(
            chapter_id, name, content,
            landmarks_map=landmarks_map, toc_map=toc_map,
            skip_boilerplate=skip_boilerplate, overrides=chapter_overrides,
        )[0]
    )


async def translate_book_job(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    target_language: str,
    model: str,
    glossary_mode: str = "unknown",
    output_path: "Path | None" = None,
    final: bool = True,
    bilingual_mode: bool = False,
    bilingual_order: str = "translation_first",
    temperature: float | None = None,
    skip_boilerplate: bool = True,
    include_colophon: bool = False,
    custom_instructions: str = "",
    review_translation: bool = False,
    review_model: str | None = None,
    chapter_overrides: "dict[str, bool] | None" = None,
    name_policy: str | None = None,
    chapter_concurrency: int | None = None,
) -> dict:
    """Translate every chapter in the uploaded EPUB, write output.epub.

    glossary_mode is recorded in state for the side-panel pills only —
    the actual glossary is read from disk regardless. Defaults to
    "unknown" so legacy callers (curl, /api/jobs/translate, the legacy
    /ui/translate/{epub_id}/start route) keep working.
    """
    _ensure_litellm()
    _install_usage_aggregator()

    paths = book_paths(epub_id)
    if not paths.source.exists():
        await runner.set_state(job_id, status="failed",
                               **_err(f"Source EPUB missing: {paths.source}", "error.sourceEpubMissing", path=str(paths.source)))
        raise RuntimeError(f"Source EPUB missing: {paths.source}")

    # Pre-flight model liveness (D-120) — realtime translate. Until now this ran
    # only on the two batch-submit sites; a realtime user on a retired id (e.g.
    # Google sunsetting gemini-2.5-pro, which 404s for new users) hit it as a
    # per-chapter failure mid-run instead of a fast, actionable error. Mirror the
    # batch sites: fail fast with the "try instead" suggestions, fail-open on any
    # inconclusive signal (see model_preflight). Skipped for an id outside the
    # registry (find_model is None) — nothing to validate, and the real call will
    # surface any problem.
    # A custom endpoint takes the same path but a different check: instead of a
    # provider catalog it asks the user's own server whether it is running and
    # serves this model. That check reports an unreachable endpoint as dead
    # (see check_custom_model) — without it, "the server isn't running" would
    # present as a per-call backoff cascade rather than an error.
    # F4: ids OUTSIDE the registry (a user-added OpenRouter model, a preset) are
    # no longer skipped — preflight_target resolves the provider from the id's
    # own prefix. They are exactly the ids most likely to be wrong, since the
    # user typed them.
    _pf_target = preflight_target(model)
    _preflight: list[tuple[str, str]] = [_pf_target] if _pf_target else []
    if _preflight:
        try:
            await assert_models_live(_preflight, want_batch=False)
        except ModelUnavailableError as exc:
            await runner.set_state(job_id, status="failed", error=str(exc))
            raise

    # Persist the target language so the polish pass can recover it without a
    # UI choice (polish re-writes the existing translation in the same language).
    persist_book_target_language(paths, target_language)
    # Freeze the global quote-typography choice onto the book so every finalize
    # and any later polish inherit it (feature N1a).
    persist_book_quote_typography(paths, read_ui_flag("quote_typography"))

    # Read the provider's balance BEFORE the glossary pass, not after. The
    # completion compares this drop against `_job_completion_cost_usd(...,
    # include_glossary=True)` — so a reading taken after the glossary would
    # exclude spend the computed figure includes, and every run with a glossary
    # would report a false mismatch. The two windows have to cover the same
    # calls. No-op on the four providers that will not report a balance.
    await _capture_balance_before(runner, job_id, model)

    glossary = _with_name_policy(
        await _ranked_glossary_async(
            runner, job_id, paths, existing_valid_glossary(paths), target_language), name_policy)

    # Glossary spend is constant for the run (glossary pass already
    # finished); record it in SQLite state for observability. The
    # completed screen's "Cost:" line reads job_state.cost_usd, written
    # at job completion by _job_completion_cost_usd (which folds this
    # glossary spend into the total). Absent calibration file
    # (glossary_mode="off" or pre-glossary-tracking runs) → field is 0.0.
    _glossary_cal = _glossary_calibration_totals(paths)
    glossary_cost_usd = float(
        (_glossary_cal or {}).get("total_cost_usd") or 0.0
    )

    _submitted_at = time.time()
    await runner.set_state(
        job_id,
        status="running", phase="reading_epub",
        epub_id=epub_id, target_language=target_language, model=model,
        mode="standard", glossary_mode=glossary_mode,
        glossary_cost_usd=glossary_cost_usd,
        submitted_at=_submitted_at,  # see generate_glossary_job for rationale
        translate_temperature=temperature,
    )

    # Read all chapter content from source EPUB.
    book = safe_read_epub(paths.source)
    if not book.get_metadata("DC", "creator"):
        logger.warning(
            "[%s] EPUB has no dc:creator in OPF — colophon will use the "
            "target-language author fallback string",
            job_id,
        )
    # ONE definition of "what is a chapter", shared with the drop-time
    # assessment (`translatability.assess_epub`), Compare, the rebuild and
    # fidelity. This walk used to be spelled out by hand right here — the same
    # spine sort, the same landmarks and TOC maps — and when
    # `spine_documents_from_book` learned to leave the navigation document out
    # (D-458), the hand-written copy did not. Nothing was mistranslated by that:
    # a nav document classifies as `toc`, which is non-translatable even with
    # boilerplate-skipping off (measured: 167/167 of the library's nav
    # documents), and ebooklib regenerates its file from `book.toc` on write
    # regardless. What diverged was the COUNT the user reads — the scorecard
    # said 19 chapters on a book whose run then drew a 20-cell grid, on 167 of
    # 1003 books.
    #
    # `landmarks_map` is Lager 1 of the chapter-classification chain (see
    # `app.epub.read_nav_landmarks`); empty for a book with no nav landmarks,
    # in which case `chapter_is_non_translatable` falls through to body/section
    # markup.
    doc_items, landmarks_map, toc_map, fixed_layout_flag = (
        spine_documents_from_book(book))

    # Fixed-layout warning: pre-paginated EPUBs lose their layout when
    # Libyx outputs reflowable XHTML. Informational only — user may
    # still want the translated text.
    if fixed_layout_flag:
        logger.warning(
            "[%s] fixed-layout EPUB detected (rendition:layout=pre-paginated). "
            "Libyx outputs reflowable EPUB; original page layout will not be "
            "preserved.", job_id,
        )
        await runner.set_state(job_id, fixed_layout=True)
    # Preflight: refuse books with no document items at all. These would
    # complete silently with a body-less output EPUB (scan D-094: Max Beerholm
    # case — 0 ITEM_DOCUMENT entries despite a valid OPF).
    if not doc_items:
        err = EmptyBookError()
        await runner.set_state(job_id, status="failed", error=str(err))
        raise err
    # Build ordered chapter label list (TOC title → fallback to manifest ID).
    # Also pre-classify which chapters will be skipped so the UI can mark them
    # immediately — all data is in memory here (landmarks + content bytes).
    # Written to extra once before the loop; neither list changes during the run.
    chapter_labels = [
        toc_map.get(name) or chapter_id
        for chapter_id, name, _ in doc_items
    ]
    # Classify every chapter once (skip flag + reason), spine-aligned with
    # doc_items. The translate loop in _run_translate_chapter_loop_and_build
    # needs the same per-chapter (skip, reason); threading this list through
    # avoids a second full XHTML parse per chapter.
    skip_classifications: list[tuple[bool, str | None]] = [
        chapter_skip_decision(
            chapter_id, name, content,
            landmarks_map=landmarks_map, toc_map=toc_map,
            skip_boilerplate=skip_boilerplate, overrides=chapter_overrides,
        )
        for chapter_id, name, content in doc_items
    ]
    skipped_indices = [i for i, (skip, _reason) in enumerate(skip_classifications) if skip]
    # Spine-aligned file stems, so the live side-by-side view can address any
    # chapter by position without a second implementation of `safe_id` in
    # TypeScript. Written here with the labels because it is the same list, from
    # the same walk, and neither changes during the run — a view opened at
    # chapter 40 can then reach back to chapter 1 instead of only knowing the
    # stems that happened to stream past while it was open.
    chapter_sids = [safe_id(chapter_id) for chapter_id, _name, _ in doc_items]
    await runner.set_state(
        job_id,
        chapter_labels=chapter_labels,
        chapter_sids=chapter_sids,
        skipped_indices=skipped_indices,
    )

    # Preflight: refuse books where every chapter is non-translatable. These
    # would complete silently with a verbatim copy of the source (scan D-094:
    # Living Unbound case — 3 chapters, all skipped).
    if len(skipped_indices) == len(doc_items):
        err = AllChaptersSkippedError(len(doc_items))
        await runner.set_state(job_id, status="failed", error=str(err))
        raise err

    # Preflight: refuse books whose body prose lives in unreachable
    # containers (bare <div>, <td>, …). Catching this before the first
    # LLM call prevents the user-visible failure mode of getting a
    # "complete" translation that silently drops 86%+ of content.
    # Proportional: only HARD-refuse when the unreachable share is dominant.
    # A negligible tail (footnotes page, split-artifact fragment) is passed
    # through verbatim by the loop; refusing the whole book over it is worse.
    unreachable, _reach, _unreach, refuse_unreachable = assess_unreachable_prose(
        doc_items, landmarks_map, toc_map=toc_map, skip_boilerplate=skip_boilerplate,
    )
    if unreachable and refuse_unreachable:
        err = UnreachableProseError(unreachable)
        await runner.set_state(job_id, status="failed", error=str(err))
        raise err
    if unreachable:
        _total = _reach + _unreach
        logger.warning(
            "[%s] %d chapter(s) hold unreachable prose (%d chars, %.1f%% of "
            "body) — below refuse threshold; passing through verbatim, NOT "
            "refusing: %s", job_id, len(unreachable), _unreach,
            100.0 * _unreach / _total if _total else 0.0,
            [name for _cid, name, _ch in unreachable[:5]],
        )
        await runner.set_state(
            job_id,
            unreachable_chapters=[
                {"chapter_id": cid, "name": name, "chars": chars}
                for cid, name, chars in unreachable
            ],
        )

    # Large-chapter preflight: informational warning for chapters past
    # 200 KB. The library scan found these in 15% of books (largest:
    # *Determined* at 449 KB) — they don't fail, but they're the
    # dominant cost+latency outliers and the residual truncation risk
    # despite D-087/D-085. Surface via structured log + state so the UI
    # can decide what to show.
    large_chapters = find_large_chapters(
        doc_items, landmarks_map, toc_map=toc_map, skip_boilerplate=skip_boilerplate,
    )
    if large_chapters:
        logger.warning(
            "[%s] large-chapter preflight: %d chapter(s) > 200 KB: %s",
            job_id, len(large_chapters),
            [(name, f"{kb} KB", f"{batches} batches")
             for _cid, name, kb, batches in large_chapters[:5]],
        )
        await runner.set_state(
            job_id,
            large_chapters=[
                {"chapter_id": cid, "name": name,
                 "size_kb": kb, "estimated_batches": batches}
                for cid, name, kb, batches in large_chapters
            ],
        )

    # M-02: free the first EpubBook before the rebuild in the helper opens
    # a second one; bounding peak memory to one parse at a time.
    del book

    return await _run_translate_chapter_loop_and_build(
        runner=runner,
        job_id=job_id,
        epub_id=epub_id,
        target_language=target_language,
        model=model,
        glossary=glossary,
        doc_items=doc_items,
        landmarks_map=landmarks_map,
        toc_map=toc_map,
        skip_classifications=skip_classifications,
        output_path=output_path,
        bilingual_mode=bilingual_mode,
        bilingual_order=bilingual_order,
        temperature=temperature,
        final=final,
        glossary_mode=glossary_mode,
        submitted_at=_submitted_at,
        skip_boilerplate=skip_boilerplate,
        include_colophon=include_colophon,
        custom_instructions=custom_instructions,
        review_translation=review_translation,
        review_model=review_model,
        chapter_concurrency=chapter_concurrency,
    )


def _meta_fields_only(meta: dict[str, Any]) -> dict[str, Any]:
    """Strip epub_id from a meta dict before **-unpacking into set_batch_state."""
    return {k: v for k, v in meta.items() if k != "epub_id"}


async def _restore_batch_state_from_mirror(
    runner: "JobRunner", epub_id: str, meta: dict[str, Any],
) -> None:
    """Write back the `batch_state` row a crashed submit never wrote.

    Submit persists the batch twice: `batch_metadata.json` first (so a SIGTERM
    between the provider accepting and the bookkeeping cannot lose the batch
    id) and the SQLite row second. A force-quit, an OOM, or `set_batch_state`
    itself raising on a locked database leaves a fully-paid whole-book batch
    recorded only on disk — and nothing scans disk. `poll_batch_jobs` and
    startup resume both read `scan_active_batches()`, which is the table, so
    the batch becomes unfetchable by any path in the app.

    The submit-skip is where that state is first noticed with authority: it has
    already read the mirror and already trusted it enough to refuse a second
    bill. Restoring here rather than scanning every book's mirror at boot is
    not just the cheaper option — the translate finalizer writes its terminal
    `finalized` to `batch_state` only, never back to disk, so the mirror of
    every completed translate book reads `"status": "submitted"` forever. A
    boot scan would need exactly this "only when no row exists" guard to avoid
    walking the finished library back into the poll loop.

    `kind` is preserved verbatim, never inferred from the caller: the two
    submit paths share one mirror file and a polish batch restored as
    `translate` would be dispatched to the translate finalizer, which skips
    every already-translated chapter and overwrites the polish destination
    with the unpolished draft. Absent means a pre-`kind` mirror, which is the
    same legacy default the poll-loop dispatch applies.
    """
    fields = _meta_fields_only(meta)
    fields.setdefault("kind", "translate")
    await runner.set_batch_state(epub_id, **fields)
    logger.warning(
        "restored batch_state for %s from the disk mirror (provider=%s "
        "batch=%s kind=%s) — the row was missing, so nothing was polling a "
        "batch that has already been paid for",
        epub_id, meta.get("provider"), meta.get("provider_batch_id"),
        fields.get("kind"),
    )


def _next_poll_delay(step: int) -> int:
    """Adaptive seconds-to-next-poll for the given step.

    Steps beyond the schedule clamp to the last entry (300s).
    """
    if step < 0:
        step = 0
    if step >= len(_POLL_SCHEDULE):
        step = len(_POLL_SCHEDULE) - 1
    return _POLL_SCHEDULE[step]


def _resolve_translated_chapter_path(
    chapters_dir: Path,
    chapter_id: str,
) -> Path | None:
    """Return the on-disk path for a translated chapter, or None if missing.

    Tries the current naming scheme first (safe_id adds an MD5 suffix),
    then falls back to the legacy scheme used before the suffix was introduced
    (plain regex-sanitised stem). Both checks are needed for source-aware
    polish and batch-polish to handle books translated by older builds.
    """
    sid = safe_id(chapter_id)
    path = chapters_dir / f"{sid}.xhtml"
    if path.exists():
        return path
    # Legacy naming: plain sanitised stem, no MD5 suffix.
    legacy_sid = re.sub(r"[^A-Za-z0-9_-]", "_", chapter_id) or "chapter"
    legacy_path = chapters_dir / f"{legacy_sid}.xhtml"
    return legacy_path if legacy_path.exists() else None


# ---------- Colophon helpers ------------------------------------------------


def _build_run_stats(
    state: dict[str, Any],
    kind: str,
    *,
    usage_by_model: dict[str, dict[str, int]] | None = None,
    critic_stats: dict[str, Any] | None = None,
    realign_stats: dict[str, int] | None = None,
    include_colophon: bool | None = None,
    bilingual: bool | None = None,
) -> dict[str, Any]:
    """Distill a job state snapshot into the run_stats dict shape consumed
    by app.colophon.build_colophon_xhtml.

    `kind` is "translate" or "polish" — controls which fields are
    expected to be present.

    `usage_by_model`: pass the in-memory aggregator's snapshot (via
    `current_aggregator().snapshot()`) at call sites that have one. The
    in-memory aggregator is canonical; the SQLite state is a per-chapter
    mirror that misses the LAST chapter's tokens (the per-chapter
    snapshot is taken at the START of each chapter). Falls back to
    state["usage_by_model"] when no aggregator snapshot is provided
    (e.g., colophon re-rendering paths that don't run inside a job).

    `critic_stats`: pass the in-memory aggregator's critic_snapshot()
    at polish job-end so production_summary.json carries the per-job
    critic counters and 24-bucket issue breakdown. Only relevant when
    kind="polish"; ignored for translate. Falls back to state-mirror
    fields when not provided.

    Cost / savings are computed from the resolved usage_by_model so the
    saved production_summary.json carries the final numbers — polish
    runs that read it back get the correct figures even though they
    don't have access to the original job's aggregator.
    """
    from app.pricing import (
        compute_cache_savings_usd,
        compute_cost_usd,
        has_unpriced_usage,
    )

    model = state.get("model") or ""
    mode = state.get("mode") or ""
    glossary_mode = state.get("glossary_mode") or ""
    intensity = state.get("intensity") or ""

    # Resolve usage_by_model: in-memory snapshot (fresh) wins over state mirror.
    usage = usage_by_model
    if usage is None:
        usage = state.get("usage_by_model") or {}

    # A bucket whose model id has no PRICING entry contributes $0 to the sum
    # (PRICING["unknown"] is an all-zero row), so a run on an unpriced model
    # would record a *false* $0.00 — indistinguishable, on its face, from a
    # genuinely free run. Write None instead. Every reader of this field is
    # already built for it: db.rs counts the book under books_unpriced, the
    # colophon omits the row, and the Library / preview panels hide theirs.
    # It is also the policy _running_cost_usd and _job_completion_cost_usd
    # already apply to the live figures (H5) — this closes the write side.
    # cache_savings_usd rides along: it is derived from the same zero rates
    # and is equally meaningless. An EMPTY usage dict still means $0.00 —
    # has_unpriced_usage({}) is False, so the `if usage` arm is unchanged.
    if usage and has_unpriced_usage(usage):
        cost_usd = None
        cache_savings_usd = None
    else:
        cost_usd = compute_cost_usd(usage, mode=mode) if usage else 0.0
        cache_savings_usd = compute_cache_savings_usd(usage, mode=mode) if usage else 0.0

    # First-time-fallback INFO log: if a model in usage_by_model has no
    # entry in COLOPHON_MODEL_LABELS, the colophon will fall back to the
    # model id. Surface it once so a new model entering the codebase
    # without a label gets noticed rather than rendered as "claude-haiku-4-5-20251001".
    for raw_model in usage:
        if raw_model and raw_model not in COLOPHON_MODEL_LABELS:
            logger.info(
                "No colophon label for model %r — using id-tail as fallback. "
                "Add an entry to COLOPHON_MODEL_LABELS in app/colophon.py.",
                raw_model,
            )

    # Critic stats only meaningful for polish runs. Resolution order:
    # explicit param → state-mirror fallback (top-level fields pushed
    # by _usage_snapshot_kwargs throughout the run) → empty dict.
    resolved_critic_stats: dict[str, Any] = {}
    if kind == "polish":
        if critic_stats is not None:
            resolved_critic_stats = critic_stats
        elif any(k in state for k in (
            "critic_calls", "polish_skipped_by_critic",
            "polish_triggered_by_critic", "critic_disabled_count",
        )):
            resolved_critic_stats = {
                "critic_calls":                state.get("critic_calls", 0),
                "critic_skipped_too_short":    state.get("critic_skipped_too_short", 0),
                "critic_failed":               state.get("critic_failed", 0),
                "critic_disabled_count":       state.get("critic_disabled_count", 0),
                "polish_skipped_by_critic":    state.get("polish_skipped_by_critic", 0),
                "polish_triggered_by_critic":  state.get("polish_triggered_by_critic", 0),
                # critic_issues breakdown is not in state mirror (too verbose
                # for per-chapter snapshots); only present when explicit
                # critic_stats is passed.
            }

    return {
        "kind":                  kind,
        "model":                 model,
        "model_label":           COLOPHON_MODEL_LABELS.get(
            model, model.split("/")[-1] if model else None
        ),
        "mode":                  mode,
        "mode_label":            COLOPHON_MODE_LABELS.get(mode),
        "glossary_mode":         glossary_mode,
        "glossary_label":        COLOPHON_GLOSSARY_LABELS.get(glossary_mode),
        "intensity":             intensity,
        "intensity_label":       COLOPHON_INTENSITY_LABELS.get(intensity),
        # Sampling temperature for the translate pass. None when the caller
        # didn't set it (legacy/test paths); UI flows always send a number.
        # Polish runs ignore this field — _render_run_section gates by kind.
        "translate_temperature": state.get("translate_temperature"),
        "started_at":            state.get("submitted_at") or state.get("started_at"),
        "finished_at":           time.time(),
        "total_chapters":        state.get("total_chapters"),
        "translatable_chapters": state.get("total_translatable_chapters")
                                 or state.get("total_chapters"),
        "skipped_chapters":      state.get("skipped_chapter_names") or [],
        # Cost-tracking fields. usage_by_model is the per-model token
        # tally; cost_usd and cache_savings_usd are precomputed at run-
        # stats-build time so polish-side reads of production_summary.json
        # don't have to re-multiply through the pricing table.
        "usage_by_model":        usage,
        "cost_usd":              cost_usd,
        "cache_savings_usd":     cache_savings_usd,
        # What the user was quoted before they pressed Start, carried into the
        # durable summary so it can meet the figure above. Read through from
        # state (the start handler wrote it once, into `extra`) rather than
        # recomputed: the estimator lives entirely in the frontend, and a second
        # implementation here would be a second model vocabulary to keep in sync
        # — the D-331 trap.
        #
        # None is the common and correct case, and it means three different
        # things that all render the same way (no receipt): the run had no
        # estimate at all (resume, preview, glossary-only), or a pass in it had
        # no published rate — `translateEstimateBaselineUsd` already returns null
        # there, because a baseline that silently omits a billed pass would
        # report a wild overrun on a run that was exactly on budget — or the run
        # bills nothing (free-tier Google), where the live figure is list-price
        # fiction and the comparison would be against a number the user was
        # never shown.
        "cost_estimate_usd":     state.get("cost_estimate_usd"),
        # Critic-pass stats — empty {} for translate runs, populated
        # for polish runs via aggregator's critic_snapshot or state-
        # mirror fallback. See UsageAggregator.critic_snapshot for
        # the field set.
        "critic_stats":          resolved_critic_stats,
        # Renumbered-polish-response counters. Absent for translate runs and
        # for polish runs that predate the guard; a repair is never folded into
        # a success count, so `polish_blocks_rescued_after_realign` reads as
        # "paragraphs the re-index could not vouch for".
        "realign_stats":         realign_stats or {},
        # What the run had to fight through: provider waits, rescued blocks,
        # batch splits. Read off the live aggregator rather than from state —
        # unlike the critic counters there is no per-chapter state mirror for
        # these, and adding one would put four more fields through the `extra`
        # read-modify-write on every chapter to serve a figure nobody reads
        # until the run ends.
        #
        # Spread into the top level rather than nested, and only when non-zero
        # (`friction_snapshot` filters): a clean run's summary stays
        # byte-identical to one written before these counters existed, so no
        # reader has to tell "nothing happened" from "older book".
        **_friction_stats(),
        # Output toggles recorded for the in-app "translation info" panel
        # (Polish tab book list). Passed explicitly by the completion call
        # sites; falls back to the state mirror, then None for older runs
        # whose production_summary.json predates these keys.
        "include_colophon":      include_colophon
                                 if include_colophon is not None
                                 else state.get("include_colophon"),
        "bilingual":             bilingual
                                 if bilingual is not None
                                 else state.get("bilingual"),
        # Wrong-language guard, carried into the durable summary because the
        # grid dot is ephemeral: the chapter grid is fed by the live progress
        # channel and does not exist in the Library at all, so a week later the
        # only surviving trace would be a log line. `state` already carries both
        # keys — get_state flattens job_state.extra into the top level — so this
        # is a read-through, not a second mechanism.
        #
        # A count and the detected language, not a boolean: "3 chapters read as
        # English" is actionable a week later, "something was flagged" is not.
        # Absent (None) for every run that did not flag anything and for every
        # book translated before this field existed — readers must treat null
        # and 0 alike and render nothing.
        **_wrong_language_summary(state),
    }


def _wrong_language_summary(state: dict[str, Any]) -> dict[str, Any]:
    """The two durable wrong-language fields, or {} when nothing was flagged.

    Returns an empty dict rather than explicit nulls so a clean run's summary
    is byte-identical to one written before the guard existed — nothing
    downstream has to distinguish "no flags" from "older book".
    """
    indices = state.get("wrong_language_indices") or []
    if not indices:
        return {}
    detail = state.get("wrong_language_detail") or {}
    return {
        "wrong_language_chapters": len(indices),
        "wrong_language_detected": detail.get("detected"),
        "wrong_language_expected": detail.get("expected"),
    }


def _try_inject_colophon(
    book: Book,
    *,
    paths: BookPaths,
    target_language: str,
    translate_stats: dict[str, Any] | None,
    polish_stats: dict[str, Any] | None,
    preview_info: dict[str, Any] | None = None,
) -> bool:
    """Best-effort colophon injection. Logs any failure and continues —
    the EPUB build must never fail because of this metadata page.

    **Returns whether a colophon actually reached the book** (D-657). It
    returned `None` and the caller recorded `colophon=True` regardless, so
    when `add_item` was missing and the injection failed, the rebuild reported
    a colophon it had not written. A flag that lies is worse than a missing
    feature: it is the thing a measurement trusts.

    `preview_info`, when provided, passes through to build_colophon_xhtml
    to render a "PREVIEW" banner above the page title.
    """
    try:
        meta = enrich_meta_if_needed(paths)
    except Exception as exc:
        logger.warning("Could not load meta for colophon (%s) — skipping", exc)
        return False
    try:
        xhtml = build_colophon_xhtml(
            meta=meta,
            epub_id=paths.epub_id,
            target_language=target_language,
            translate_stats=translate_stats,
            polish_stats=polish_stats,
            preview_info=preview_info,
        )
    except Exception as exc:
        logger.warning("Colophon HTML build failed (%s) — skipping injection", exc)
        return False
    return inject_colophon(book, xhtml=xhtml, target_language=target_language)


def _try_inject_analysis_afterword(
    book: Book,
    *,
    doc_items: list[tuple[str, str, bytes]],
    critic_results: dict[str, Any],
    target_language: str,
) -> None:
    """Best-effort: build the reader-facing "About this translation" afterword
    from the critic results computed in Phase A and inject it into the output
    EPUB. Logs any failure and continues — the build must never fail for this.

    Skips injection when no chapter yielded a reader-relevant issue (see
    AnalysisNotes.has_content). The page is added in-memory only; the canonical
    chapter XHTML on disk is never touched, so a later polish re-reads pristine
    chapters. See docs/LITERARY_FIDELITY_INVESTIGATION.md §10–§11.
    """
    try:
        per_chapter = [
            (chapter_name, critic_results.get(safe_id(chapter_id)))
            for chapter_id, chapter_name, _ in doc_items
        ]
        notes = build_analysis_notes(per_chapter)
        if not notes.has_content:
            logger.info(
                "Analysis afterword: no reader-relevant issues flagged — skipping",
            )
            return
        xhtml = build_afterword_xhtml(notes, target_language=target_language)
        inject_afterword(book, xhtml, target_language=target_language)
    except Exception as exc:
        logger.warning(
            "Analysis afterword injection failed (%s) — building without it", exc,
        )


def _batch_run_coverage(
    *,
    salvage: bool,
    meta: dict[str, Any],
    chapters_with_batch_output: int,
    spine_documents: int,
) -> tuple[int | None, int]:
    """Run coverage for a batch finalize → (chapters_translated, chapters_total).

    THE INVARIANT, same as the realtime side's attempted_count: report a count
    ONLY when every token in this record paid for a chapter counted in this
    record. Two cases break it, and both must report None:

      salvage           A recover RE-FETCHES the provider results — the batch is
                        immutable (finalize_batch_job's own comment) — and
                        re-records the whole batch usage into this job's
                        aggregator. So the record carries batch tokens an
                        EARLIER job paid for, while this run only filled gaps.

      finalize_attempts A retry after a failed finalize is salvage=False and has
                        the same problem: _dispatch_startup_resume passes no
                        salvage (cli/sidecar.py) and _record_finalize_failure
                        retries up to _FINALIZE_MAX_ATTEMPTS, re-fetching
                        everything while processing only the remainder.

    DO NOT "fix" the None by wiring in spine_documents or the submitted-chapter
    count. Both look right and are wrong for exactly these two cases: a salvage
    would claim to have translated the whole book on someone else's tokens, and
    that silent misreport is worse than no data. None means "coverage not
    reported"; it is never confused with 0. Same trap as the realtime side —
    see docs/CORPUS_FIXES_INVESTIGATION.md "Batch coverage".

    `chapters_with_batch_output` is len(by_chapter): chapters this fetch
    returned at least one sub-batch for. A partial chapter-selection run
    therefore reports its selection — deselected chapters are classified skip
    and pre-written by the submitter, so they never enter custom_id_map and
    never reach by_chapter. That is the case defect 4 exists for.

    Not honest about everything: a first finalize whose gaps went to realtime
    rescue mixes batch and rescue tokens under one count. Bounded by the
    systemic-failure gate (>50% missing aborts) and conservative in direction —
    gap chapters are excluded from the count while their rescue tokens stay in
    the record, so tokens/char comes out slightly high, never low.
    """
    clean_first_finalize = (
        not salvage and int(meta.get("finalize_attempts") or 0) == 0
    )
    translated = chapters_with_batch_output if clean_first_finalize else None
    return translated, spine_documents


class SeriesSeedError(RuntimeError):
    """The user asked to continue from an earlier volume and we can't.

    Raised rather than silently falling back to a from-scratch glossary: the
    whole point of the choice is that this volume's terminology matches the last
    one, and a run that quietly drops the seed produces exactly the drift the
    user picked the feature to avoid — while charging for the passes.
    """


def resolve_series_seed(seed_epub_id: str, target_language: str) -> dict:
    """Return the earlier volume's glossary, or raise SeriesSeedError.

    Call this BEFORE any paid pass. A seed that has gone missing or that was
    built for another language is a stop, not a warning — and the user should
    hit it before being charged for Pass 1a, not after.

    The language guard lives here rather than only in the picker: the glossary
    schema carries target-language-specific renderings but no record of which
    language they are (docs/SERIES_GLOSSARY_INVESTIGATION.md §5.3), so seeding a
    Swedish glossary into an Italian run would inject Swedish into the prompt
    with nothing downstream to catch it. The UI filters the list; this refuses
    the call. A seed with no recorded target language (translated before the
    field existed) is allowed through — the picker warns, and refusing would
    lock those books out of the feature for good.
    """
    seed_paths = book_paths(seed_epub_id)
    seed = existing_valid_glossary(seed_paths)
    if seed is None:
        raise SeriesSeedError(
            "The book you chose to continue from no longer has a usable "
            "glossary. Pick another book, or turn off “Part of a series”."
        )

    seed_language = (load_meta(seed_paths).get("target_language") or "").strip()
    if seed_language and seed_language.casefold() != (target_language or "").strip().casefold():
        raise SeriesSeedError(
            f"That book was translated into {seed_language}, and this run "
            f"translates into {target_language}. Its glossary holds "
            f"{seed_language} wordings, so it can't carry over here."
        )
    return seed


def seed_carries_voice(seed_epub_id: str) -> bool:
    """Does this seed actually have a voice & style analysis to hand down?

    A series run switches Pass 1b off, because inheriting the earlier volume's
    voice is half of what the feature promises. That was unconditional, and a
    seed is offered whenever it has names OR terms OR voice — so a fast-only
    glossary could be chosen, the Voice & style toggle would lock itself with
    "Inherited from the earlier book", and the volume would end up with **no
    voice analysis at all**. Measured on this library: 5 of 68 seedable books
    have nothing to inherit, one of them a 208-name/534-term glossary that is
    the obvious first volume of a saga.

    The three-part test is the same one the picker shows the row's
    "terminology only" note from (`db::list_series_seeds`, `voice_style`) —
    hand-mirrored across the language boundary, so
    `tests/test_series_voice_inheritance.py` pins the two definitions together.

    Unreadable or missing seed → True, i.e. keep skipping the pass. The run is
    about to be stopped by `resolve_series_seed` anyway, and of the two ways to
    be wrong, billing for a pass on the strength of a file we could not read is
    the worse one.
    """
    try:
        seed = existing_valid_glossary(book_paths(seed_epub_id))
    except Exception:
        return True
    if seed is None:
        return True
    return bool(
        seed.get("voice_profile")
        or (seed.get("character_voices") or [])
        or (seed.get("style_examples") or [])
    )


def apply_series_seed(
    paths: BookPaths,
    seed_epub_id: str,
    fresh: dict | None,
    target_language: str,
) -> dict:
    """Fold `fresh` (this volume's extraction) into an earlier volume's glossary
    and write the result to this book's glossary.json.

    Returns the merged glossary dict. Also writes `series_merge.json` — the
    editor needs it to show the conflicts the merge resolved in the seed's
    favour (docs/SERIES_GLOSSARY_INVESTIGATION.md §8.5); the seed-wins rule is
    only defensible when the user can see what it decided.
    """
    from app.glossary import merge_series_glossary

    seed_paths = book_paths(seed_epub_id)
    seed = resolve_series_seed(seed_epub_id, target_language)

    merged, report = merge_series_glossary(seed, fresh)
    write_text_atomic(
        paths.glossary,
        json.dumps(merged, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    seed_meta = load_meta(seed_paths)
    try:
        write_text_atomic(
            paths.series_merge,
            json.dumps(
                {
                    "seed_epub_id": seed_epub_id,
                    "seed_title": seed_meta.get("title"),
                    "seed_author": seed_meta.get("author"),
                    "carried": report.carried,
                    "added": report.added,
                    "total_carried": report.total_carried,
                    "total_added": report.total_added,
                    "conflicts": [
                        {"field": c.field, "key": c.key,
                         "kept": c.kept, "found": c.found}
                        for c in report.conflicts
                    ],
                    # Book-level settings the seed overruled — this run's
                    # naming policy or formality, chosen minutes ago on the
                    # translate screen and silently replaced until now.
                    "overrides": [
                        {"field": o.field, "kept": o.kept, "found": o.found}
                        for o in report.overrides
                    ],
                },
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        # The merge itself succeeded and is on disk; only the editor's display
        # of it is lost. Never fail a paid run over a report file.
        logger.warning("Could not write series merge report for %s: %s",
                       paths.epub_id, exc)

    logger.info(
        "Series seed from %s: carried %d, added %d, %d conflict(s) resolved "
        "in the earlier book's favour%s",
        seed_epub_id, report.total_carried, report.total_added,
        len(report.conflicts),
        "".join(
            f"; {o.field} kept as {o.kept or 'the earlier volume’s'} "
            f"(this run asked for {o.found or 'a different value'})"
            for o in report.overrides
        ),
    )
    return merged


def _with_name_policy(glossary: dict | None, name_policy: str | None) -> dict | None:
    """Make sure the run's naming choice reaches the prompt even with no glossary.

    `name_policy` is stored ON the glossary — that is what carries it across a
    series and what the review editor edits. But it is not glossary *data*: it is
    a run setting that governs every name in the book, and Auto-glossary can be
    off. With no glossary object there was no carrier, so `_format_glossary`
    returned "" and the directive silently vanished — in exactly the
    configuration whose UI text promises it "applies to every name in the book".

    A stored value wins: it came either from this run's extraction (which was
    given the same policy) or from the user editing it in review, and both are
    more specific than the standing preference.
    """
    if not name_policy:
        return glossary
    if not glossary:
        return {"name_policy": name_policy}
    if glossary.get("name_policy"):
        return glossary
    return {**glossary, "name_policy": name_policy}


def _ranked_glossary(paths: BookPaths, glossary: dict | None,
                     target_language: str | None) -> dict | None:
    """Order the glossary's capped sections by how often each entry occurs in
    this book, and drop the entries the book does not contain at all.

    The caps keep the entries that carry the book rather than whichever the
    extractor emitted first; the floor removes the quarter of the list that
    occurs 0-1 times and therefore cannot be rendered inconsistently across
    chapters — the only thing the list exists to prevent (D-250, §9.2).

    Computed once per job from the whole book — never per chapter. The glossary
    sits in the cached system prefix, so a per-chapter order would change the
    prefix on every chapter (see `_build_system`).

    **The result feeds the prompt and is never written back.** Every write to
    `paths.glossary` persists the merged, unranked glossary, which is what keeps
    a series seed's carried-over entries alive for the next volume even though
    they are correctly absent from this one's prompt.

    Best-effort by design: an unreadable or textless EPUB returns the glossary
    untouched, exactly as it renders today — and in particular drops nothing.
    This is a prompt improvement, not a precondition for translating.
    """
    if not glossary:
        return glossary
    try:
        chapters = extract_book_chapters(paths.source)
        source_text = "\n\n".join(chapters)
    except Exception as exc:
        logger.warning(
            "Could not read %s to rank the glossary (%s) — using extraction order",
            paths.source, exc,
        )
        return glossary
    return prune_and_rank_glossary(glossary, source_text, target_language)


async def _ranked_glossary_async(
    runner, job_id: str, paths: BookPaths, glossary: dict | None,
    target_language: str | None,
) -> dict | None:
    """`_ranked_glossary` off the event loop, with a phase label while it runs.

    The ranking is O(entries × book text): `_occurrences` scans the whole book
    once per glossary entry, so the cost is the product of two things that both
    grow in a long series — the volume, and the glossary the earlier volumes
    carried over. Measured on *The Vigil* (2.55 M chars,
    docs/LONG_SERIES_SCALE_INVESTIGATION.md §5.1): 21 s at 300 entries per
    section, 62 s at 1 000, 119 s at 2 000. The EPUB parse is not the cost
    (0.1 s) — the scans are.

    Called synchronously from inside the job body, that time was spent with the
    event loop blocked: the sidecar could not answer a `cancel`, could not write
    job state, and showed no phase at all. A minute of that reads as a hung app.

    Two changes, neither of which makes it faster (that is a separate pass —
    one scan counting every probe, which has to be proved to give byte-identical
    counts before it can ship):

      * `asyncio.to_thread`, so the loop keeps serving while the scan runs. The
        work is pure CPU over data nothing else touches, and `_ranked_glossary`
        returns a copy — the stored glossary is never mutated (see its
        docstring), so there is nothing for another task to race with.
      * a phase, so the stall is visible as work rather than as a freeze.

    **The label is only emitted when there is something to rank.** With no
    glossary `_ranked_glossary` returns immediately, and a phase that appears
    and vanishes in the same tick is worse than none.
    """
    if not glossary:
        return glossary
    try:
        await runner.set_state(
            job_id, phase="ranking_glossary",
            phase_label="Preparing the glossary…",
        )
    except Exception as exc:
        # A progress label is never worth failing a paid run over. The ranking
        # itself still runs — losing the label costs visibility, not work.
        logger.warning("Could not set the glossary-ranking phase: %s", exc)
    return await asyncio.to_thread(
        _ranked_glossary, paths, glossary, target_language,
    )


async def _polish_prompt_glossary(
    runner, job_id: str, paths: BookPaths,
) -> dict | None:
    """The glossary copy the polish prompt gets — filtered the same way
    translate's is.

    Both polish paths used to read `glossary.json` raw while translate ranked
    and pruned it, so on a real book (*Orchards of the Moon*) translate was sent
    148 terms and polish 534 — including the 386 the user's own
    `min_term_occurrences` had deliberately held back, and the quarter of the
    list that occurs 0-1 times in the book at all (D-253).

    The deciding argument is not prompt size — the block sits in the cached
    prefix and the difference priced at about four cents a book. It is that the
    threshold is a **user control**. Polish's frozen-terminology instruction is
    absolute ("must appear in the given target form, never substitute a
    synonym"), so sending a held-back term told polish to rewrite finished prose
    toward a form the translator was never shown, for a term the user had
    excluded on purpose. A user who wants those enforced can lower the dial —
    and then both passes honour the same number, which is the point.

    **`target_language` is deliberately not passed**, so the bare NAMES list
    survives here even on a Latin-script target where translate drops it
    (D-244/D-267). That null result was measured for translate's *rendering*
    decision — does listing a name change how it is translated. In polish the
    same list does a different job: it backs "DO NOT replace proper nouns from
    the FROZEN TERMINOLOGY list" in a pass that rewrites every sentence. Nobody
    has measured it in that role, and a null result does not transfer across
    roles. `prune_and_rank_glossary`'s own docstring blesses this default —
    omitting the language keeps the list, deliberately, so a forgetful caller
    loses tokens rather than protection.

    Costs one extra full read of the source EPUB per polish job (not per
    chapter). Blocker RB — the ranking is still O(entries × book text) — now
    applies to polish too; the phase label from `_ranked_glossary_async` is
    what keeps that visible rather than looking like a hang.
    """
    stored = existing_valid_glossary(paths)
    if stored is None:
        logger.warning("[%s] No valid glossary.json; polishing without", job_id)
        return None
    ranked = await _ranked_glossary_async(runner, job_id, paths, stored, None)
    logger.info(
        "[%s] Polish glossary: %d/%d names, %d/%d terms after the same filter "
        "translate uses",
        job_id,
        len((ranked or {}).get("names") or []), len(stored.get("names") or []),
        len((ranked or {}).get("terms") or []), len(stored.get("terms") or []),
    )
    return ranked


def _glossary_calibration_records(paths: BookPaths) -> list[dict[str, Any]]:
    """Every glossary calibration record for this book, newest first.

    The glossary phase emits one whose `job_kind` is in {"glossary",
    "glossary_two_pass"} for each pass it pays for, so the translate side can
    fold the spend into production_summary (D-171).

    Scans BOTH locations. Records now live under
    calibration_dir(epub_id) = <work_dir>/calibration/<epub_id>/, out of
    delete_book's reach (docs/DIAGNOSTIC_SPIKE.md F5); records emitted
    before that move are still at paths.root/calibration_<job_id>.json and
    are deliberately not migrated. Both globs are one directory each, so
    this stays a per-book lookup rather than a corpus scan.
    """
    from app.calibration import calibration_dir

    candidates: list[tuple[float, dict]] = []
    corpus = calibration_dir(paths.epub_id)
    cal_paths = list(corpus.glob("*.json")) if corpus.exists() else []
    if paths.root.exists():
        cal_paths += list(paths.root.glob("calibration_*.json"))
    for cal_path in cal_paths:
        try:
            data = json.loads(cal_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("job_kind") in ("glossary", "glossary_two_pass"):
            try:
                mtime = cal_path.stat().st_mtime
            except OSError:
                mtime = 0.0
            candidates.append((mtime, data))
    candidates.sort(key=lambda kv: kv[0], reverse=True)
    return [data for _mtime, data in candidates]


def _glossary_calibration_totals(paths: BookPaths) -> dict[str, Any] | None:
    """This book's glossary spend across EVERY glossary pass it paid for.

    A sum, not the newest record. That distinction only started to matter when
    a book could owe a second pass: a glossary already on disk can still be
    missing its names (D-298's hand-written lists) or its voice (D-281's
    voice-only runs), and the upgrade that supplies it is charged separately.
    "Most recent wins" was written when at most one record could exist, and
    under it a $0.08 voice upgrade would have REPLACED a $1.56 extraction as
    the book's entire glossary cost — a wrong number where the old rule at
    least left a missing one.

    Safe on the existing corpus by measurement, not by argument: 0 of the 90
    books in the reference library have more than one glossary record (4 have
    exactly one), so this changes nothing that has already been written and
    only defines what happens from here.

    Each record holds one phase's spend (`_run_glossary_as_phase` emits at most
    once per call, and the realtime path gives that call its own aggregator),
    so summing cannot double-count a pass with itself.

    An unpriced record contributes 0.0, exactly as the single-record read did —
    `_emit_calibration` nulls the cost fields rather than fabricating them
    (D-230), and a null must not poison the sum for the passes that DO have a
    price.

    Returns None when the book has no glossary record at all.
    """
    records = _glossary_calibration_records(paths)
    if not records:
        return None
    total_cost = 0.0
    total_savings = 0.0
    usage: dict[str, dict[str, int]] = {}
    for rec in records:
        total_cost += float(rec.get("total_cost_usd") or 0.0)
        total_savings += float(rec.get("cache_savings_usd") or 0.0)
        for model, bucket in (rec.get("usage_by_model_full") or {}).items():
            dst = usage.setdefault(model, {})
            for key, value in (bucket or {}).items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                dst[key] = dst.get(key, 0) + value
    return {
        "total_cost_usd": total_cost,
        "cache_savings_usd": total_savings,
        "usage_by_model_full": usage,
        "record_count": len(records),
    }


def _attach_glossary_stats(
    stats: dict[str, Any], paths: BookPaths,
) -> dict[str, Any]:
    """If this book has any glossary calibration record, return a shallow copy
    of `stats` with `glossary_cost_usd`, `glossary_cache_savings_usd`, and
    `glossary_usage_by_model` added. Otherwise return `stats` unchanged.

    The colophon and Files & Jobs view sum these fields with the
    translate's own cost_usd to display the total Anthropic / Mistral
    spend for the book — the glossary pass is part of producing the
    translation, so it belongs in the visible total. Which is why these are
    totals across every glossary pass the book paid for, not the last one:
    see `_glossary_calibration_totals`.
    """
    glossary_data = _glossary_calibration_totals(paths)
    if glossary_data is None:
        return stats
    out = dict(stats)
    out["glossary_cost_usd"] = float(
        glossary_data.get("total_cost_usd") or 0.0
    )
    out["glossary_cache_savings_usd"] = float(
        glossary_data.get("cache_savings_usd") or 0.0
    )
    out["glossary_usage_by_model"] = (
        glossary_data.get("usage_by_model_full") or {}
    )
    return out


def _job_completion_cost_usd(
    stats: dict[str, Any],
    paths: BookPaths,
    *,
    include_glossary: bool,
    prior_cost_usd: float | None = None,
) -> float | None:
    """Job-total spend for the job_state.cost_usd column — feeds the
    completed screen's "Cost:" line. The column existed since B1 but
    nothing ever wrote it (H4).

    include_glossary: True for translate jobs — the glossary pass is part
    of producing the translation (same calibration source the colophon
    uses). prior_cost_usd: spend from an EARLIER phase of the same job that
    this completion should add to. The inline translate→polish flow writes
    the translate phase's total to `translate_cost_usd` at the translate_done
    transition and the polish completion passes it here. Never pass the
    `cost_usd` column: the per-chapter milestones overwrite it with the
    current phase's running total, so it would be added to itself (F10).

    Returns None when any usage bucket is unpriced (custom OpenRouter
    ids etc, H5) — omitting the line beats displaying a $0-inclusive
    total that misstates real spend.
    """
    from app.pricing import has_unpriced_usage

    if has_unpriced_usage(stats.get("usage_by_model") or {}):
        return None
    if include_glossary:
        stats = _attach_glossary_stats(stats, paths)
    return (
        float(stats.get("cost_usd") or 0.0)
        + float(stats.get("glossary_cost_usd") or 0.0)
        + float(prior_cost_usd or 0.0)
    )


def _count_written_chapters(paths: BookPaths) -> int | None:
    """How many chapter files this book has on disk right now.

    The honest answer to "how far did it get" — the same evidence the resume
    skip trusts (a chapter file exists ⇒ that chapter is paid for and kept).
    `current_chapter` in job state cannot answer it: since D-385 a realtime run
    translates N chapters in a wave, so the pointer names the last chapter
    STARTED, and D-388 is the bug where a pointer was read as a count.
    """
    try:
        return sum(1 for _ in paths.chapters.glob("*.xhtml"))
    except Exception:
        return None


def build_failure_receipt(state: dict[str, Any], paths: BookPaths) -> dict[str, Any]:
    """What a run that died fatally managed to do, and what it burned.

    The sibling of `_build_run_stats`, and deliberately a separate function: the
    two answer different questions. A completed run reports what it produced; a
    failed one reports how far it got and what is salvageable, and half the
    fields of the former do not exist for it (no output path, no expansion
    ratio, no colophon decisions).

    Reads STATE ONLY, plus a directory listing. Not the live aggregator: this
    runs from a callback on the state writer, which fires on paths where the
    job's asyncio context may already be unwinding, and a receipt that is
    sometimes richer and sometimes empty is worse than one that is always the
    same. Everything below is pushed to state at chapter milestones by
    `_usage_snapshot_kwargs`, so a run that died mid-book has real numbers here.

    Costs are None rather than 0.0 when they cannot be priced — the D-230 rule:
    a fabricated zero on a screen about money is worse than a blank.
    """
    usage = state.get("usage_by_model") or {}
    cost_usd: float | None = None
    if usage:
        try:
            from app.pricing import compute_cost_usd, has_unpriced_usage
            if not has_unpriced_usage(usage):
                cost_usd = compute_cost_usd(usage, mode=state.get("mode"))
        except Exception:  # a pricing failure must not cost us the receipt
            cost_usd = None

    return {
        "status":              "failed",
        "job_kind":            state.get("job_kind"),
        "job_id":              state.get("job_id"),
        "model":               state.get("model"),
        "mode":                state.get("mode"),
        "target_language":     state.get("target_language"),
        "phase":               state.get("phase"),
        "error":               state.get("error"),
        # The i18n key when the raising site set one (see `_err`), so the
        # failure screen can speak the user's language instead of echoing a
        # provider's English.
        "error_key":           state.get("error_key"),
        "started_at":          state.get("submitted_at") or state.get("started_at"),
        "failed_at":           time.time(),
        # How far it got. `chapters_written` is the load-bearing one — it is
        # what the user still HAS, and what Recover/Resume will reuse.
        "chapters_written":    _count_written_chapters(paths),
        "total_chapters":      state.get("total_chapters"),
        "current_chapter":     state.get("current_chapter"),
        # What it burned before it died. This is the blocker current.md tracks:
        # a fatal error used to report nothing about money at all.
        "usage_by_model":      usage,
        "cost_usd":            cost_usd,
        # What the user was quoted, so the failure screen can say "you were
        # quoted $2.10 and this stopped after $0.60" — read through, never
        # recomputed here (D-331).
        "cost_estimate_usd":   state.get("cost_estimate_usd"),
        # The anomaly counters state already carries. Absent keys stay absent:
        # a reader must not tell "nothing happened" from "older run".
        **{k: state[k] for k in (
            "critic_calls", "critic_failed", "polish_skipped_by_critic",
            "polish_triggered_by_critic",
        ) if state.get(k)},
        # Provider waits, rescued blocks, batch splits. These matter MORE on a
        # failure than on a success: "it was rate-limited 20 times and then
        # gave up" is a different afternoon from "it died on the first call",
        # and the two were indistinguishable. Best-effort like everything else
        # here — the aggregator is usually still bound at this point, since the
        # hook fires from inside the dying job's own task, but a receipt is
        # worth writing either way.
        **_friction_stats(),
        **_wrong_language_summary(state),
    }


def save_failure_receipt(paths: BookPaths, receipt: dict[str, Any]) -> None:
    """Persist a failure receipt. Best-effort — never raises."""
    try:
        write_text_atomic(
            paths.run_failure,
            json.dumps(receipt, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Could not write run_failure.json (%s)", exc)


async def write_failure_receipt(runner: Any, job_id: str) -> None:
    """Job-failure hook: build and persist the receipt for `job_id`.

    Registered on the JobRunner by the sidecar and called from `set_state` the
    moment a job's status first becomes "failed". A callback rather than a call
    at each raising site because there are 74 of those, spread across every
    provider path, and the one that gets forgotten is by definition the one
    nobody is watching.

    Silent on every failure of its own. This runs while a job is already dying;
    an exception here would replace a real provider error with a traceback from
    the bookkeeping.
    """
    try:
        state = await runner.get_state(job_id)
        epub_id = state.get("epub_id")
        if not epub_id:
            return          # died before the book was registered — nothing to key on
        paths = book_paths(str(epub_id))
        if not paths.root.exists():
            return
        state.setdefault("job_id", job_id)
        save_failure_receipt(paths, build_failure_receipt(state, paths))
    except Exception as exc:
        logger.warning("Could not record failure receipt for %s (%s)", job_id, exc)


def _attach_run_comparison(
    paths: BookPaths, stats: dict[str, Any], job_id: str | None,
) -> dict[str, Any]:
    """Attach a `comparison` block when this run cost notably more than the
    user's own earlier runs on the same model — see app/run_comparison.py for
    the gates and the measurement that set them.

    Translate only. A polish run has its own summary file and its own corpus
    slice; extending the comparison to it is a second measurement, not a second
    branch here.

    The "current record" is assembled from what is already in hand: run_stats
    carries the model, mode, cost and usage, and `paths.chapters` is the same
    directory the calibration emitter measures `target_chars` from. Building it
    here rather than threading a record down means every translate finalize is
    covered by one call, and a fifth one added later gets it for free.
    """
    if stats.get("kind") != "translate":
        return stats
    try:
        from app.calibration import _sum_chapter_chars
        from app.pricing import has_unpriced_usage
        from app.run_comparison import build_comparison
        from app.storage import WORK_DIR

        usage = stats.get("usage_by_model") or {}
        current = {
            "job_kind": "translate",
            "job_id": job_id,
            "mode": stats.get("mode"),
            "models": {"translate": stats.get("model")},
            "total_cost_usd": stats.get("cost_usd"),
            "target_chars": _sum_chapter_chars(paths.chapters),
            "usage_by_model_full": usage,
            "unpriced": has_unpriced_usage(usage) if usage else False,
        }
        block = build_comparison(WORK_DIR, current, job_id=job_id)
        if block:
            stats = {**stats, "comparison": block}
    except Exception as exc:
        # A receipt without a comparison is the normal case, not a degraded
        # one — over half of runs have no group deep enough to compare against
        # (measured: 53 % coverage). Losing it must never cost the summary.
        logger.warning("run comparison not attached (%s)", exc)
    return stats


def _target_language_of(paths: BookPaths) -> str | None:
    """The book's target language from meta.json, or None.

    Read here rather than threaded through the caller because the only consumer
    is the residue check, which needs it to answer "is this script legitimate in
    the output?" — Han in a Japanese-to-Chinese translation is not residue.
    """
    try:
        return json.loads(paths.meta.read_text(encoding="utf-8")).get(
            "target_language")
    except Exception:  # noqa: BLE001 — a missing meta is not a failed run
        return None


def _save_production_summary(
    paths: BookPaths, run_stats: dict[str, Any], *, job_id: str | None = None,
    chapters_translated: int | None = None,
    chapters_total: int | None = None,
) -> None:
    """Persist run_stats to disk as production_summary.json. Best-effort.

    Resume-safe: identical to _save_polish_summary — if a finalize-retry
    short-circuited every chapter via _chapter_is_complete and no LLM
    call fired this run, the previous summary's accounting is preserved.

    Glossary-aware: if a glossary calibration record exists for this
    book, its cost / usage is attached as `glossary_*` fields so the
    colophon and Files & Jobs view can display the combined total
    (translate + glossary).

    Gap-aware: records how many blocks were left in the source language with
    an EPYX-UNTRANSLATED stamp. Batch already persisted this to batch_state,
    but a REALTIME run had nowhere to put it — count_untranslated_blocks had a
    single call site, inside finalize_batch_job — so a realtime book's gaps
    were invisible to every surface in the app. Writing it here covers both
    modes with one code path, and lands it in the file the Library and the
    Details panel already read. Derived from what is on disk right now, not
    from this run's usage, so it is set unconditionally — including on the
    zero-call resume path where _preserve_resume_accounting restores the
    previous run's cost figures.
    """
    final_stats = _preserve_resume_accounting(
        paths.production_summary, run_stats,
        chapters_translated=chapters_translated,
        chapters_total=chapters_total,
        job_id=job_id,
    )
    final_stats = _attach_glossary_stats(final_stats, paths)
    # **Which EPUB backend wrote this book** (D-665). The sidecar says so once
    # at startup, and a log line is the wrong place to answer it three weeks
    # later about one particular book. Recorded here because this file is the
    # run's own record, is what the Library and the Details panel already read,
    # and is what a bug report carries. Deliberately NOT in the delivered book:
    # that file's shelf is the frozen data tokens, and build metadata is not
    # one of them.
    try:
        from app.epub_backend import backend_name
        final_stats["epub_backend"] = backend_name()
    except Exception as exc:  # noqa: BLE001
        # An unusable value raises, and the run is failing anyway — record the
        # reason rather than losing the whole summary to it.
        final_stats["epub_backend"] = f"unusable: {exc}"
    # Compares on `cost_usd` — the TRANSLATION alone, not the glossary-inclusive
    # total the receipt displays beside it. That is deliberate and is what makes
    # the two sides commensurable: every prior run in the corpus stores
    # `total_cost_usd` from this same field (`_emit_single_pass_calibration`
    # reads run_stats["cost_usd"]), so comparing the displayed total against a
    # history of translate-only figures would read a glossary as an overrun.
    # `_attach_glossary_stats` adds its own keys and leaves cost_usd alone, so
    # the order of these two lines does not matter — but the reason does.
    final_stats = _attach_run_comparison(paths, final_stats, job_id)
    try:
        final_stats["untranslated_blocks"] = count_untranslated_blocks(paths.chapters)
    except Exception as exc:  # never fail a save over a diagnostic count
        logger.warning("Could not count untranslated blocks (%s)", exc)
    # How much of the SOURCE script is still in the finished book. The same
    # argument as the line above — one place, both modes — and the same class of
    # defect it cannot see: `untranslated_blocks` counts only what the
    # translator stamped, so text that was never sent anywhere leaves no trace.
    # On the reported Japanese book that was 1 608 characters over 132 text
    # nodes in the delivered file and 1 in the repaired one; across the 74
    # Latin-source books here it is 0 for every one.
    residue = residue_for_book(
        paths.chapters, paths.chapters_source, paths.source,
        _target_language_of(paths),
    )
    if residue is not None:
        final_stats["source_script_residue"] = residue
    try:
        write_text_atomic(
            paths.production_summary,
            json.dumps(final_stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Could not write production_summary.json (%s)", exc)


def _load_production_summary(paths: BookPaths) -> dict[str, Any] | None:
    """Read production_summary.json, return None if missing/malformed."""
    try:
        return json.loads(paths.production_summary.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def _has_any_calls(usage_by_model: dict[str, Any] | None) -> bool:
    """True if at least one model bucket recorded ≥ 1 LLM call."""
    if not isinstance(usage_by_model, dict):
        return False
    return any(
        int((b or {}).get("calls") or 0) > 0
        for b in usage_by_model.values()
    )


def _sum_usage_by_model(
    prior: dict[str, Any] | None, new: dict[str, Any] | None,
) -> dict[str, Any]:
    """Per-model sum of two usage snapshots, keeping models only one side used.

    The per-model cost table reads this dict directly, so a retry on a
    different model must not drop the first run's row.
    """
    out: dict[str, Any] = {}
    for side in (prior or {}, new or {}):
        if not isinstance(side, dict):
            continue
        for model, bucket in side.items():
            if not isinstance(bucket, dict):
                continue
            acc = out.setdefault(model, {})
            for field, value in bucket.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    acc[field] = acc.get(field, 0) + value
                else:
                    acc.setdefault(field, value)
    return out


def _add_money(a: Any, b: Any) -> float | None:
    """Sum two money fields, propagating the unpriced `None`.

    `_build_run_stats` writes None rather than a false $0.00 when a run used a
    model with no price row, precisely so no surface reports a paid run as
    free. Treating None as zero here would reintroduce exactly that.
    """
    if a is None or b is None:
        return None
    try:
        return round(float(a) + float(b), 10)
    except (TypeError, ValueError):
        return None


# Stamped onto a summary whose accounting is a SUM rather than one run's own
# figures, naming the run already folded in. Every finalize path saves the
# summary twice — once before the post-normalize colophon re-render and once
# after — and an additive merge is not idempotent the way the old replace-based
# preserve was. Without this the second save would add the retry's spend to a
# file that already contains it.
_MERGED_JOB_KEY = "accounting_merged_job_id"


def _preserve_resume_accounting(
    summary_path: Path, new_stats: dict[str, Any], *,
    chapters_translated: int | None = None,
    chapters_total: int | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Keep the book's money record whole across a resume or a partial retry.

    `production_summary.json` is the book-level ledger — `db.rs` reads its
    `cost_usd` as `book_spend`, which feeds the Stats lifetime total, the
    monthly chart, avg/cheapest/priciest, the per-model table and the Library's
    cost sort. Two different runs can arrive holding less than the whole book,
    and each needs its own answer.

    ZERO CALLS (the original case). Every chapter resumed from disk, so the
    aggregator is empty. Preserve the prior accounting rather than writing
    zeros over it.

    A PARTIAL RETRY. Run 1 finalized with six failed chapters; the app invites
    the retry, and run 2's fresh aggregator holds only those six. `_has_any_calls`
    is True, so this used to short-circuit and rewrite the ledger with the
    retry's spend alone — the book billed the sum and every surface showed the
    remainder. Now the two runs' usage is summed.

    WHY COVERAGE AND NOT "did this run make calls". A batch finalize retry or a
    Recover re-fetches the provider's results — the batch is immutable — and
    re-records the WHOLE batch's usage into the new job's aggregator. There the
    new run already is the whole story and a merge would bill the book twice.
    `_batch_run_coverage` reports `chapters_translated=None` for exactly those
    two cases and its docstring says not to "fix" it; this reads that same
    signal. Unreported coverage never merges, so those paths keep today's
    behaviour. Absent coverage (every polish call site) likewise never merges.

    Timestamps and metadata come from the new run either way, so the file's
    mtime still reflects the latest activity.
    """
    try:
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return new_stats
    if not isinstance(prior, dict) or not _has_any_calls(prior.get("usage_by_model")):
        return new_stats

    if not _has_any_calls(new_stats.get("usage_by_model")):
        merged = dict(new_stats)
        for key in ("usage_by_model", "cost_usd", "cache_savings_usd",
                    "critic_stats"):
            if key in prior:
                merged[key] = prior[key]
        logger.info(
            "Resume run wrote 0 calls — preserving accounting from previous %s",
            summary_path.name,
        )
        return merged

    partial = (
        isinstance(chapters_translated, int)
        and isinstance(chapters_total, int)
        and 0 < chapters_translated < chapters_total
    )
    if not partial:
        return new_stats

    if job_id and prior.get(_MERGED_JOB_KEY) == job_id:
        # A second save inside the same job: the file already holds the book
        # total including this run. Keep it, take metadata from the new stats.
        merged = dict(new_stats)
        for key in ("usage_by_model", "cost_usd", "cache_savings_usd"):
            if key in prior:
                merged[key] = prior[key]
        merged[_MERGED_JOB_KEY] = job_id
        return merged

    merged = dict(new_stats)
    merged["usage_by_model"] = _sum_usage_by_model(
        prior.get("usage_by_model"), new_stats.get("usage_by_model"))
    merged["cost_usd"] = _add_money(
        prior.get("cost_usd"), new_stats.get("cost_usd"))
    merged["cache_savings_usd"] = _add_money(
        prior.get("cache_savings_usd"), new_stats.get("cache_savings_usd"))
    if job_id:
        merged[_MERGED_JOB_KEY] = job_id
    logger.info(
        "Partial retry (%d of %d chapters) — merging this run's usage into "
        "the book's record in %s",
        chapters_translated, chapters_total, summary_path.name,
    )
    return merged


def _save_polish_summary(paths: BookPaths, run_stats: dict[str, Any]) -> None:
    """Persist polish run_stats (including critic_stats) to disk as
    polish_summary.json. Best-effort. Polish's parallel to
    _save_production_summary — separate file so polish writes don't
    touch translate's record.

    Resume-safe: if every chapter was already on disk and no LLM call
    fired this run, the previous polish_summary's cost / usage /
    critic_stats are preserved instead of overwritten with zeros.
    """
    final_stats = _preserve_resume_accounting(paths.polish_summary, run_stats)
    try:
        write_text_atomic(
            paths.polish_summary,
            json.dumps(final_stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Could not write polish_summary.json (%s)", exc)


# ---------- Polish ---------------------------------------------------------

# Default fan-out for the parallel critic phase. Conservative — Haiku 4.5
# under Anthropic Tier 1 (50 RPM) tolerates this comfortably even on a
# 50-chapter book, and the helper finishes the whole phase in ~1 minute
# at this concurrency. Bump only after empirical evidence of headroom on
# the user's actual tier; lower if RateLimitError starts appearing in
# logs at chapter-fan-out boundaries.
_CRITIC_PARALLEL_DEFAULT = 4


async def _run_critic_for_all_chapters(
    *,
    runner: "JobRunner",
    job_id: str,
    paths: BookPaths,
    doc_items: list[tuple[str, str, bytes]],
    source_by_chapter_id: dict[str, bytes] | None,
    landmarks_map: dict[str, str],
    glossary_dict: dict | None,
    target_language: str,
    source_language: str = "",
    max_concurrency: int = _CRITIC_PARALLEL_DEFAULT,
    critic_model: str | None = None,
    critic_disable: bool | None = None,
    report_spend: bool = False,
) -> dict[str, "CriticResult | None"]:
    """Parallel critic phase — runs critic_chapter for every chapter that
    will reach the polish stage, bounded by a semaphore.

    `report_spend` opts a caller into carrying the running cost and the reviewer
    tally out on each completion. Off by default, and the default is the point:
    the bound aggregator must hold the WHOLE run's spend for a running total to
    be honest. It does on the polish paths, where this phase is part of the job
    that installed it. It does NOT in `finalize_batch_job`, which runs as its own
    task with a fresh aggregator and merges the submit-side usage only at the
    end — a running total from there would be smaller than the figure already on
    screen, and "Spent so far" would count DOWN.

    Mirrors the per-chapter filters in _run_polish_chapter_loop_and_build:
      - resume-skip: chapter_xhtml already in polish_chapters/
      - non-translatable-skip: epub:type landmark (index, copyright, …)
      - no-source-skip: critic needs source for all 8 issue types
      - disabled-skip: LIBYX_CRITIC_DISABLE=1

    Idempotent: when polish_chapters/{sid}.critic.json already exists,
    loads it instead of calling the LLM (resumed runs do zero LLM work).
    Persists fresh CriticResults so a crash mid-phase leaves resumable
    state. The downstream sync polish-loop re-persists for skip/polish
    routing — write_text_atomic makes the duplicate-write a safe no-op.

    Returns dict {sid: CriticResult | None}:
      - missing key   = chapter not iterated (resume- or non-translatable-skip)
      - None value    = critic deliberately skipped (disabled or no source)
      - CriticResult  = either fresh-from-LLM or loaded-from-disk

    A fatal provider error (bad key, revoked permission, exhausted budget,
    dead model id) propagates instead of degrading to "no verdict" — see the
    gather below and F4. Every other per-chapter failure still degrades.
    """
    _ensure_litellm()  # else _FATAL_TRANSLATION_ERRORS is () and never matches
    cfg = critic_config()
    if critic_model is not None or critic_disable is not None:
        from dataclasses import replace as _replace
        if critic_model is not None:
            cfg = _replace(cfg, model=critic_model)
        if critic_disable is not None:
            cfg = _replace(cfg, disabled=critic_disable)
    _critic_epub_dir = getattr(paths, "root", None)

    # Build tail-per-chapter: last 5 paragraphs of each chapter's draft,
    # keyed by chapter_id. Used to give the critic cross-chapter context.
    # Extracted from spine-ordered doc_items before parallelism so ordering
    # is guaranteed regardless of gather completion order.
    _TAIL_PARAGRAPHS = 5
    _chapter_ids_in_order = [cid for cid, _cn, _rc in doc_items]
    _tail_by_chapter_id: dict[str, str] = {}
    for cid, _cn, rc in doc_items:
        full_text = _extract_chapter_text_for_context(rc)
        paras = [p for p in full_text.split("\n\n") if p.strip()]
        _tail_by_chapter_id[cid] = "\n\n".join(paras[-_TAIL_PARAGRAPHS:])

    work: list[tuple[str, str, bytes, bytes | None, str | None]] = []
    for idx, (chapter_id, chapter_name, raw_content) in enumerate(doc_items):
        sid = safe_id(chapter_id)
        xhtml_path = paths.polish_chapters / f"{sid}.xhtml"
        if xhtml_path.exists():
            continue  # resume — sync loop will skip too
        landmark_type = landmarks_map.get(chapter_id)
        skip, _reason = chapter_is_non_translatable(
            raw_content, landmark_type=landmark_type, filename=chapter_name,
        )
        if skip:
            continue  # non-translatable; sync loop handles separately
        source = source_by_chapter_id.get(chapter_id) if source_by_chapter_id else None
        # idx is the spine position from enumerate — _chapter_ids_in_order is
        # built from the same doc_items, so idx-1 is the prior chapter. (Using
        # enumerate avoids an O(n) .index() scan per chapter and the wrong-prior
        # bug a duplicate manifest id would cause with .index().)
        prior_tail = _tail_by_chapter_id.get(_chapter_ids_in_order[idx - 1]) if idx > 0 else None
        work.append((sid, chapter_id, raw_content, source, prior_tail))

    if not work:
        return {}

    if cfg.disabled:
        for _ in work:
            record_critic_disabled()
        return {sid: None for sid, _cid, _rc, _s, _t in work}

    # `critic_total` is the phase's own denominator and is deliberately NOT
    # `total_chapters`: this counts only the chapters that reach the critic
    # (resume-skips and non-translatable pages were filtered out above), and on
    # the batch-polish path `total_chapters` is already spoken for by the number
    # of spine documents.
    await runner.set_state(
        job_id, phase="reviewing_translation",
        phase_label="Reviewing translation…",
        critic_done=0, critic_total=len(work),
    )

    sem = asyncio.Semaphore(max_concurrency)
    # Completions, not positions. The gather finishes out of order, so this can
    # only ever be a count — which is why it gets its own field rather than
    # borrowing `current_chapter` (rendered as "Chapter N of M" on the realtime
    # polish screen, where the same helper runs).
    _done = 0

    async def _report_one() -> None:
        """One chapter reviewed: bump the count, and carry the live spend and the
        reviewer tally out with it.

        The whole reason this phase was silent is that it is the only per-item
        work in the app outside a chapter loop, and the two helpers that keep the
        cost line and the reviewer line alive are called from chapter loops only
        (jobs.py `_running_cost_kwargs` / `_usage_snapshot_kwargs`). Merging them
        here is what makes "Spent so far" and "Reviewer so far" work on a batch
        polish run at all — on that path the critic is the only spend before the
        upload.

        Best-effort, like the rescue-progress writes: a progress row is never
        worth failing a paid phase over.
        """
        nonlocal _done
        _done += 1
        extras = (
            {**_usage_snapshot_kwargs(), **_running_cost_kwargs()}
            if report_spend else {}
        )
        try:
            await runner.set_state(
                job_id, critic_done=_done, critic_total=len(work), **extras,
            )
        except Exception:
            logger.debug("critic progress write failed", exc_info=True)

    async def _run_one(
        sid: str, chapter_id: str, raw: bytes, source: bytes | None,
        prior_tail: str | None,
    ) -> tuple[str, "CriticResult | None"]:
        if source is None:
            await _report_one()
            return (sid, None)
        # F7 — the only cancellation checks in this phase. gather() launches
        # every chapter at once and the semaphore merely queues them, so
        # without these a cancel during "Reviewing translation…" still paid
        # for all N critic calls. Checked twice on purpose: once before
        # queueing (skips work not yet started) and once after acquiring the
        # slot (catches a task that was already queued when the cancel
        # landed, immediately before it would spend).
        if await runner.is_cancelled(job_id):
            return (sid, None)
        async with sem:
            if await runner.is_cancelled(job_id):
                logger.info(
                    "[critic] chapter %s skipped — job %s cancelled",
                    chapter_id, job_id,
                )
                return (sid, None)
            existing = load_persisted_critic(paths, sid)
            if existing is not None:
                record_critic_result(existing)
                await _report_one()
                return (sid, existing)
            if _critic_epub_dir is not None:
                _usage_log_ctx.set((_critic_epub_dir, chapter_id))
            result = await critic_chapter(
                source_xhtml_bytes=source,
                draft_xhtml_bytes=raw,
                glossary=glossary_dict,
                target_language=target_language,
                model=cfg.model,
                prior_chapter_tail=prior_tail,
                source_language=source_language,
            )
            record_critic_result(result)
            persist_critic(paths, sid, result, chapter_id=chapter_id)
            await _report_one()
            return (sid, result)

    results = await asyncio.gather(
        *[_run_one(s, c, r, src, t) for s, c, r, src, t in work],
        return_exceptions=True,
    )
    # Per-chapter exceptions degrade gracefully to "no critic decision",
    # which downstream routing treats as "polish this chapter normally"
    # (see critic_results.get(sid) callsites). Cancellation still propagates.
    pairs: list[tuple[str, "CriticResult | None"]] = []
    failures = 0
    for (sid, chapter_id, _r, _s, _t), res in zip(work, results):
        if isinstance(res, BaseException) and not isinstance(res, Exception):
            raise res  # CancelledError, KeyboardInterrupt, etc.
        if isinstance(res, _FATAL_TRANSLATION_ERRORS):
            # F4, second half. Graceful degradation is right for a chapter
            # that failed on its own merits, but a bad key / revoked
            # permission / exhausted budget / dead model id fails all of
            # them, and "no verdict → polish anyway" then walks the whole
            # book into the same wall one chapter at a time. Surface the
            # cause instead of burning the phase.
            raise res
        if isinstance(res, Exception):
            failures += 1
            logger.warning(
                "[critic] chapter %s (%s) failed: %s — defaulting to polish",
                chapter_id, sid, res,
            )
            pairs.append((sid, None))
        else:
            pairs.append(res)
    if failures:
        logger.warning(
            "[critic] %d of %d chapter(s) failed critic — polish path used as fallback",
            failures, len(work),
        )
    return dict(pairs)


async def _run_post_polish_critic(
    *,
    runner: "JobRunner",
    job_id: str,
    paths: BookPaths,
    doc_items: list[tuple[str, str, bytes]],
    changed_chapter_ids: set[str],
    source_by_chapter_id: dict[str, bytes] | None,
    glossary_dict: dict | None,
    target_language: str,
    source_language: str = "",
    critic_model: str | None = None,
    max_concurrency: int = _CRITIC_PARALLEL_DEFAULT,
) -> dict[str, "CriticResult | None"]:
    """Phase B — re-run the critic on the *polished* chapter text (vs the
    original source) so the analysis afterword + quality report can show how
    polish changed the translation (D-139).

    Reads each chapter's polished XHTML from polish_chapters/{sid}.xhtml and
    persists the re-assessment to {sid}.critic.after.json (variant="after").
    The "after" file is kept separate from the pre-polish {sid}.critic.json so
    a later polish never reuses a post-polish verdict as its "before"
    baseline. Idempotent: a resume reloads .critic.after.json instead of
    re-calling the LLM.

    Only chapters polish actually modified (`changed_chapter_ids`) are
    re-judged — an unmodified chapter's polished text equals its draft, so its
    "after" verdict equals its "before"; the report/afterword layer reuses the
    pre-polish counts for those. To keep before→after an apples-to-apples
    comparison, each chapter is re-judged with the *same model that produced
    its before-file* (read from .critic.json); `critic_model` (or the config
    default) is only a fallback when no before-file exists.

    Best-effort: a failure drops that chapter (caller falls back to its
    pre-polish verdict). Returns {sid: CriticResult} for every chapter
    re-judged (fresh or reloaded).
    """
    if source_by_chapter_id is None or not changed_chapter_ids:
        return {}
    cfg = critic_config()
    if cfg.disabled:
        return {}
    _critic_epub_dir = getattr(paths, "root", None)
    _default_model = critic_model or cfg.model

    # Cross-chapter context tails, built from the POLISHED text on disk so the
    # after-pass sees the boundaries the reader will. Falls back to the draft
    # bytes when a chapter has no polished file (passed through unchanged).
    _TAIL_PARAGRAPHS = 5
    _chapter_ids_in_order = [cid for cid, _cn, _rc in doc_items]
    _content_by_id: dict[str, bytes] = {}
    _tail_by_chapter_id: dict[str, str] = {}
    for cid, _cn, rc in doc_items:
        sid = safe_id(cid)
        xhtml_path = paths.polish_chapters / f"{sid}.xhtml"
        try:
            content = xhtml_path.read_bytes() if xhtml_path.exists() else rc
        except OSError:
            content = rc
        _content_by_id[cid] = content
        full_text = _extract_chapter_text_for_context(content)
        paras = [p for p in full_text.split("\n\n") if p.strip()]
        _tail_by_chapter_id[cid] = "\n\n".join(paras[-_TAIL_PARAGRAPHS:])

    work: list[tuple[str, str, bytes, bytes, str | None, str]] = []
    for idx, (chapter_id, _chapter_name, _raw) in enumerate(doc_items):
        if chapter_id not in changed_chapter_ids:
            continue
        source = source_by_chapter_id.get(chapter_id)
        if source is None:
            continue
        polished = _content_by_id.get(chapter_id)
        if polished is None:
            continue
        sid = safe_id(chapter_id)
        before = load_persisted_critic(paths, sid)
        model_for_after = before.critic_model if before is not None else _default_model
        prior_tail = (
            _tail_by_chapter_id.get(_chapter_ids_in_order[idx - 1]) if idx > 0 else None
        )
        work.append((sid, chapter_id, polished, source, prior_tail, model_for_after))

    if not work:
        return {}

    await runner.set_state(
        job_id, phase="reviewing_polish",
        phase_label="Checking the polished text…",
    )

    sem = asyncio.Semaphore(max_concurrency)

    async def _run_one(
        sid: str, chapter_id: str, polished: bytes, source: bytes,
        prior_tail: str | None, model_for_after: str,
    ) -> tuple[str, "CriticResult | None"]:
        async with sem:
            existing = load_persisted_critic(paths, sid, variant="after")
            if existing is not None:
                return (sid, existing)
            if _critic_epub_dir is not None:
                _usage_log_ctx.set((_critic_epub_dir, chapter_id))
            result = await critic_chapter(
                source_xhtml_bytes=source,
                draft_xhtml_bytes=polished,
                glossary=glossary_dict,
                target_language=target_language,
                model=model_for_after,
                prior_chapter_tail=prior_tail,
                source_language=source_language,
            )
            persist_critic(paths, sid, result, chapter_id=chapter_id, variant="after")
            return (sid, result)

    results = await asyncio.gather(
        *[_run_one(s, c, p, src, t, m) for s, c, p, src, t, m in work],
        return_exceptions=True,
    )
    pairs: list[tuple[str, "CriticResult | None"]] = []
    for (sid, chapter_id, _p, _s, _t, _m), res in zip(work, results):
        if isinstance(res, BaseException) and not isinstance(res, Exception):
            raise res  # CancelledError, KeyboardInterrupt, etc.
        if isinstance(res, Exception):
            logger.warning(
                "[critic:after] chapter %s (%s) failed: %s — keeping pre-polish verdict",
                chapter_id, sid, res,
            )
            continue
        pairs.append(res)
    return dict(pairs)


def _write_chapter_polish_diff(
    paths: "BookPaths",
    sid: str,
    chapter_id: str,
    chapter_name: str,
    changes: "list[PolishBlockChange]",
) -> None:
    """Write per-chapter polish diff to polish_chapters/{sid}.polish_diff.json."""
    out = {
        "chapter_id": chapter_id,
        "chapter_name": chapter_name,
        "change_count": len(changes),
        "changes": [
            {"block_id": c.block_id, "before": c.before_html, "after": c.after_html}
            for c in changes
        ],
    }
    path = paths.polish_chapters / f"{sid}.polish_diff.json"
    try:
        write_text_atomic(path, json.dumps(out, ensure_ascii=False, indent=2))
    except Exception as exc:
        logger.warning("polish_diff write failed for %s: %s", sid, exc)


# ── F3: the polish resume marker needs a failure stamp ──────────────────
#
# `polish_chapters/{sid}.xhtml` doubles as the resume marker: its existence
# means "already polished, skip". But a per-chapter failure also writes to it
# — it has to, because for source-aware polish the rebuild's structural shell
# is the SOURCE-language EPUB, so a missing file ships source text rather than
# the translated draft. The two meanings collided: a 503-storm that failed
# chapters 20–30 of 50 left them looking done forever. Re-running reported
# "complete, 0 errors, 0 calls" while ten chapters stayed unpolished, and the
# only lever was force_fresh — which deletes every polished chapter and every
# critic result, re-billing the whole book to repair ten chapters.
#
# The stamp separates the two meanings. It sits beside the draft, so the
# rebuild is unaffected, and `force_fresh` already clears it (it unlinks
# .json). Failure detail is kept for the log, not read back.
_POLISH_FAILED_SUFFIX = ".failed.json"


def _polish_failed_path(paths: "BookPaths", sid: str):
    return paths.polish_chapters / f"{sid}{_POLISH_FAILED_SUFFIX}"


def _polish_chapter_failed(paths: "BookPaths", sid: str) -> bool:
    """True when the chapter's stored XHTML is a failed run's draft."""
    try:
        return _polish_failed_path(paths, sid).exists()
    except OSError:
        return False


def _mark_polish_chapter_failed(paths: "BookPaths", sid: str, error: str) -> None:
    try:
        write_text_atomic(
            _polish_failed_path(paths, sid),
            json.dumps({"error": error}, ensure_ascii=False),
        )
    except Exception as exc:
        # Best-effort: losing the stamp costs a resume that skips this
        # chapter — the old behaviour — never a corrupt book.
        logger.warning("could not stamp polish failure for %s: %s", sid, exc)


def _clear_polish_chapter_failed(paths: "BookPaths", sid: str) -> None:
    """Drop a previous run's stamp once the chapter polishes cleanly."""
    try:
        _polish_failed_path(paths, sid).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("could not clear polish failure stamp for %s: %s", sid, exc)


def _polish_failure_warning(failed_chapter_names: list[str]) -> dict[str, Any]:
    """set_state kwargs for "N chapters kept their draft" — or `{}` for a clean run.

    The polish twin of translate's completion warning (:2671), and it exists for
    the same reason: a failed polish chapter is written to disk as its unpolished
    translated draft, which is a perfectly valid chapter. Nothing downstream can
    tell it from a chapter the reviewer left alone, so without this the run ends
    "Polish ready" and the user learns the count only by opening tiles one at a
    time. The number is the actionable part — it is how many chapters a re-run
    will redo, and re-running is free for the ones that finished (the stamp is
    what makes the resume-skip re-attempt exactly these).

    Shared by the realtime loop and the batch finalizer so the two can't drift.
    """
    if not failed_chapter_names:
        return {}
    n = len(failed_chapter_names)
    names = ", ".join(failed_chapter_names[:5])
    more = f" (+{n - 5} more)" if n > 5 else ""
    return _err(
        f"{n} chapter(s) could not be polished and kept their translated text: "
        f"{names}{more}. Run the polish again to retry them — chapters that "
        f"finished are reused for free.",
        "error.polishChaptersFailed",
        count=n, names=f"{names}{more}",
    )


def _write_book_polish_diff(
    paths: "BookPaths",
    all_chapter_diffs: list[dict],
) -> None:
    """Write book-level polish diff summary to {paths.root}/polish_diff.md."""
    total_changes = sum(len(d["changes"]) for d in all_chapter_diffs)
    lines = [
        "# Polish diff",
        "",
        f"Total changes: **{total_changes}** across **{len(all_chapter_diffs)}** chapter(s)",
        "",
    ]
    for chapter_info in all_chapter_diffs:
        n = len(chapter_info["changes"])
        lines.append(f"## {chapter_info['chapter_name']} ({n} change{'s' if n != 1 else ''})")
        lines.append("")
        for ch in chapter_info["changes"]:
            lines.append(f"### Block {ch.block_id}")
            lines.append("")
            lines.append("**Before:**")
            lines.append("")
            lines.append(f"```html")
            lines.append(ch.before_html)
            lines.append("```")
            lines.append("")
            lines.append("**After:**")
            lines.append("")
            lines.append("```html")
            lines.append(ch.after_html)
            lines.append("```")
            lines.append("")
    md_path = paths.root / "polish_diff.md"
    try:
        write_text_atomic(md_path, "\n".join(lines))
    except Exception as exc:
        logger.warning("book-level polish_diff.md write failed: %s", exc)


async def _run_polish_chapter_loop_and_build(
    *,
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    target_language: str,
    intensity: str,
    model: str,
    custom_instructions: str,
    glossary_dict: dict | None,
    doc_items: list[tuple[str, str, bytes]],
    source_by_chapter_id: dict[str, bytes] | None,
    structural_source_path: Path,
    landmarks_map: dict[str, str],
    submitted_at: float | None = None,
    bilingual_mode: bool = False,
    bilingual_order: str = "translation_first",
    source_language: str = "",
    critic_model: str | None = None,
    critic_disable: bool | None = None,
    force_fresh: bool = False,
    temperature: float = 1.0,
    include_colophon: bool = False,
    critic_guidance_only: bool = False,
    include_analysis: bool = False,
    chapter_labels: list[str] | None = None,
    chapter_concurrency: int | None = None,
) -> dict:
    """Shared polish loop + output rebuild. Used by polish_book_job_source_aware;
    factored out so a future polish flavour (e.g. dual-language preview
    rebuild) can reuse the chapter-loop / resilience / rebuild plumbing.

    `doc_items` is the spine-ordered list of target-language chapters to
    polish: (chapter_id, chapter_name, raw_xhtml_bytes).

    `source_by_chapter_id` maps chapter_id → source-language XHTML bytes
    for the source-aware path; None for standalone (no source reference
    available).

    `chapter_concurrency` is the user's requested chapters-at-once for the
    POLISH pass (D-390). A REQUEST, not a setting: `resolve_chapter_concurrency`
    degrades it to 1 on any provider it was not measured for and caps it at that
    provider's in-flight limit. None/1 is the serial behaviour this loop has
    always had, reached through the same code with a wave of one.

    `landmarks_map` maps chapter_id → epub:type token from the source
    EPUB's nav.xhtml landmarks section (Lager 1 of chapter classification;
    see `app.epub.read_nav_landmarks`). Empty dict when the source has no
    landmarks. Consumed via `chapter_is_non_translatable(landmark_type=...)`
    so chapters that the publisher classified as non-translatable
    (index, endnotes, copyright-page, ...) are passed through unchanged
    to polish_chapters/ instead of being re-polished.

    `structural_source_bytes` is the EPUB used as the structural shell
    when rebuilding polish_output.epub. Polished chapter XHTML files are
    overlaid on top of this shell. For standalone, this is the uploaded
    target-language EPUB; for source-aware, this is the original
    source-language EPUB (matching how translate_book_job builds output).
    """
    # NOTE: no _install_usage_aggregator() here — this is a helper called
    # from polish_book_job_source_aware, which already installed an
    # aggregator at job entry. ContextVar inheritance carries it through
    # the await into this helper. Installing again here would silently
    # overwrite the parent's binding, which works today (child aggregator
    # inherits nothing from parent) but is a regression foot-gun if anyone
    # ever attaches metadata to the parent aggregator.
    paths = book_paths(epub_id)

    paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    if force_fresh and paths.polish_chapters.exists():
        for _f in paths.polish_chapters.iterdir():
            if _f.suffix in (".xhtml", ".json"):
                _f.unlink(missing_ok=True)
        logger.info("force_fresh: cleared polish_chapters/ for job %s", job_id)

    total = len(doc_items)
    # Spine-aligned file stems, the polish twin of the write in
    # translate_book_job (:2925). The live panel addresses a chapter by
    # POSITION and needs the stem to find `polish_chapters/{sid}.*` — without
    # this the panel has a position and no way to turn it into a filename, and
    # a second implementation of `safe_id` in TypeScript is not an option
    # (regex plus an MD5 slice; it diverges the first time a chapter id has
    # punctuation).
    #
    # Note this list is aligned to POLISH's doc_items, which is not the whole
    # spine: the caller drops chapters with no translated file on disk. That is
    # the right alignment — it is the same list `current_chapter` counts
    # through, so index i is the same chapter to both.
    #
    # Derived here, inside the shared loop every polish flavour goes through,
    # rather than at the call site: a gate each caller must remember is the
    # gate the next caller misses (D-374). `chapter_labels` is the opposite
    # case — it needs a TOC map this function does not have, so it arrives as
    # an argument and simply degrades to "Section N" when a caller has none.
    spine_fields: dict[str, Any] = {
        "chapter_sids": [safe_id(chapter_id) for chapter_id, _n, _c in doc_items],
    }
    if chapter_labels:
        spine_fields["chapter_labels"] = chapter_labels
    await runner.set_state(job_id, phase="polishing",
                           phase_label="Polishing chapters…",
                           total_chapters=total, current_chapter=0,
                           **spine_fields)

    # Phase A — run critic for every chapter that will reach polish, in
    # parallel. This used to be sequential per-chapter inside the loop
    # below; pulled out so batch-polish can reuse the same primitive.
    # Sync-polish keeps identical behaviour: same {sid}.critic.json files
    # are produced; routing inside the loop reads from this dict.
    critic_results = await _run_critic_for_all_chapters(
        runner=runner, job_id=job_id, paths=paths,
        doc_items=doc_items,
        source_by_chapter_id=source_by_chapter_id,
        landmarks_map=landmarks_map,
        glossary_dict=glossary_dict,
        target_language=target_language,
        source_language=source_language,
        critic_model=critic_model,
        critic_disable=critic_disable,
        # Same job, same aggregator — and this phase runs BEFORE the chapter
        # loop that would otherwise be the first thing to price the run, so
        # without this the cost line is blank for the whole review here too.
        report_spend=True,
    )
    # The helper flips phase to "reviewing_translation" while it runs.
    # Restore here so the loop starts with the polishing phase active.
    await runner.set_state(
        job_id, phase="polishing",
        phase_label="Polishing chapters…",
    )

    errors: list[dict] = []
    skipped_chapter_names: list[str] = []
    all_chapter_diffs: list[dict] = []  # accumulated for book-level polish_diff.md
    # The two lists translate has had since D-021, and polish never did. A failed
    # polish chapter keeps its translated draft on disk (see the write below), so
    # every downstream surface read it as done: the grid tile went green, the
    # strip counted it among the finished sections, and the run ended "Polish
    # ready" with the failure visible only if the user happened to open that one
    # tile in the read panel. The count is what tells them how many chapters a
    # re-run will redo — which is the whole question a failed chapter raises.
    failed_indices: list[int] = []       # 0-based → red grid tile + the live count
    failed_chapter_names: list[str] = []  # for the completion warning

    # ── Chapter-level concurrency (D-390) ──────────────────────────────────
    # The polish twin of D-385's translate waves: fill up to N chapters, run
    # them together, fold every outcome, then start the next N. Same reason for
    # waves over a pipeline — a provider outage found by one chapter can only be
    # hammered by its own wave's siblings, and a wave has a defined finish line
    # that keeps progress and resume simple.
    #
    # What polish does NOT need is the hard half of D-385. Translate had to
    # invent the fixed style anchor because `prev_summary` chains each chapter to
    # its predecessor's tail; this loop has never had a continuity chain at all
    # (see docs/CHAPTER_PARALLELISM_INVESTIGATION.md, "Vad som inte utretts"),
    # so there is nothing to preserve and no anchor pass. Every chapter's prompt
    # is built from its own draft, its own source, and its own critic feedback —
    # all per-chapter, none of it order-dependent.
    #
    # N == 1 goes through this same code with a wave of one, so the serial path
    # is not a second implementation that can drift.
    concurrency = resolve_chapter_concurrency(model, chapter_concurrency)
    if concurrency > 1:
        await runner.set_state(job_id, chapter_concurrency=concurrency)
        logger.info(
            "Job %s: polishing %d chapters at a time (requested %r, model %s)",
            job_id, concurrency, chapter_concurrency, model,
        )

    # Chapters that reached a terminal state — polished, skipped, or inherited
    # from a previous run. NOT the walk index: with a wave in flight `idx` is
    # what was DISPATCHED, and reporting that as completed on cancel would count
    # up to N-1 chapters that never finished. Translate learned the same lesson
    # (`done_count`, :2683).
    done_count = 0
    # The same fact as a 0-based SET, for the grid (D-388, now polish's problem
    # too). Without it the tiles fall back to the positional rule, and that rule
    # has one pointer: `current_chapter` is the chapter DISPATCHED, so a wave of
    # N paints its other N-1 members as FINISHED while they are still being
    # polished. Published from the same places `done_count` moves, so the count
    # and the set cannot disagree about a chapter.
    #
    # Skipped and resumed chapters go in here, unlike translate's twin — polish
    # publishes no `skipped_indices`, so a skipped tile has no other way to stop
    # being drawn as running, and its draft IS on disk, which is what the set
    # means.
    done_indices: list[int] = []
    pending: list[tuple] = []

    async def _polish_one(
        idx: int, chapter_id: str, chapter_name: str, raw_content: bytes,
        sid: str, xhtml_path: Path, source_for_chapter: bytes | None,
        critic_result: "CriticResult | None",
    ) -> dict:
        """Polish one chapter and persist it. Never touches the shared
        accumulator lists — it returns an outcome and `_flush` applies it in
        spine order, so a wave's bookkeeping is identical whatever order the
        chapters finish in.

        Raises only what must kill the job: `_FATAL_TRANSLATION_ERRORS` and
        genuine BaseExceptions. Every other failure comes back as failed=True
        with the draft kept, exactly as the serial loop did.
        """
        out: dict = {
            "idx": idx, "chapter_id": chapter_id, "chapter_name": chapter_name,
            "sid": sid, "failed": False, "error": None, "diffs": [],
        }
        critic_feedback_text = render_critic_feedback(critic_result)
        chapter_diffs: list[PolishBlockChange] = []
        try:
            # Set INSIDE this coroutine, never in the walk that creates them:
            # `asyncio.gather` wraps each coroutine in a Task and a Task copies
            # the context at creation, so a binding made out there would be
            # shared by every chapter in the wave and attribute one chapter's
            # usage to another. Same rule translate (:2338) and the critic
            # fan-out both follow.
            _usage_log_ctx.set((paths.root, chapter_id))
            xhtml_out, chapter_diffs = await polish_chapter_blocks(
                xhtml_bytes=raw_content,
                target_language=target_language,
                intensity=intensity,
                model=model,
                glossary=glossary_dict,
                custom_instructions=custom_instructions,
                source_xhtml_bytes=source_for_chapter,
                critic_feedback=critic_feedback_text,
                temperature=temperature,
                # In guide mode, do NOT restrict polish to flagged blocks —
                # the whole chapter is polished, with the critic findings only
                # steering via critic_feedback above.
                critic_issues=(
                    None
                    if critic_guidance_only
                    else (critic_result.issues if critic_result else None)
                ),
            )
        except _FATAL_TRANSLATION_ERRORS:
            # F4 — D-021's fatal class, same as translate (:2196) and preview
            # (:5210). A bad API key, a revoked permission, an exhausted
            # budget or an invalid model id fails EVERY chapter identically;
            # swallowing it per-chapter walked the whole book, wrote 50
            # drafts, and ended the job "complete" with an output EPUB byte
            # -identical to its input. Fail the job instead so the user is
            # told what to fix. (`_FATAL_TRANSLATION_ERRORS` is populated by
            # the `_ensure_litellm()` at job entry — without it the tuple is
            # empty and this clause is silently unreachable.)
            raise
        except Exception as exc:
            # Per-chapter failure: keep the draft for this chapter so the
            # output EPUB still rebuilds — for source-aware polish the
            # structural shell is the SOURCE-language book, so a missing
            # polish_chapters/ file ships the source text, not the draft.
            # Log but don't fail the whole job.
            out["error"] = str(exc)
            logger.exception(
                "Polish failed for chapter %s — keeping original", chapter_id,
            )
            xhtml_out = raw_content.decode("utf-8", errors="replace")
            out["failed"] = True

        write_text_atomic(xhtml_path, xhtml_out)
        # F3 — the draft above lands on the very path whose existence means
        # "already polished" to the resume check. Stamp the failure beside it
        # so a re-run re-polishes this chapter instead of short-circuiting it
        # as done; clear a stale stamp when the chapter succeeds.
        if out["failed"]:
            _mark_polish_chapter_failed(paths, sid, out["error"])
        else:
            # Clears a PREVIOUS run's stamp; this run's list is per-run and
            # starts empty, so a chapter that failed before and succeeds now is
            # correctly absent from both.
            _clear_polish_chapter_failed(paths, sid)
        out["diffs"] = chapter_diffs
        return out

    async def _flush(batch: list[tuple]) -> None:
        """Run one wave and fold its outcomes into the run's bookkeeping."""
        nonlocal done_count, done_indices
        async with _spend_pulse(runner, job_id, model):
            results = await asyncio.gather(
                *[_polish_one(*item) for item in batch], return_exceptions=True,
            )

        # Anything that ESCAPED a chapter ends the whole job, before a single
        # outcome is folded in — the fatal class above, true BaseExceptions
        # (CancelledError, KeyboardInterrupt), and any bug in `_polish_one`
        # itself, which guards the LLM call but not the writes around it.
        for res in results:
            if isinstance(res, BaseException):
                raise res

        # Folded in spine order so the index lists, the book-level diff and the
        # warning names read the same whatever order the network finished in.
        wave_failed = False
        for out in sorted(results, key=lambda r: r["idx"]):
            idx = out["idx"]
            done_count += 1
            if out["failed"]:
                wave_failed = True
                errors.append(
                    {"chapter_id": out["chapter_id"], "error": out["error"]}
                )
                # Same channel translate uses (:2336) — the Rust struct, the
                # change gate and the grid's "failed" tile status were all
                # already there and only ever fed by translate. Cumulative list,
                # re-sent whole, so a watchdog snapshot that omits it can never
                # un-fail a tile.
                failed_indices.append(idx - 1)
                # The labels this loop was already handed, rather than a second
                # trip through the TOC map: they are built with the same recipe
                # (:6311) and are spine-aligned to THIS doc_items, which is not
                # the whole spine. Absent only for a caller with no TOC map, and
                # then the href is still better than nothing.
                failed_chapter_names.append(
                    chapter_labels[idx - 1]
                    if chapter_labels and idx - 1 < len(chapter_labels)
                    else out["chapter_name"]
                )
            else:
                # Green only now, when the file is on disk — the whole point of
                # the set. A failed chapter deliberately goes to neither list
                # here: `failed_indices` above owns its tile, and the grid never
                # overrides a failed tile with a done one.
                done_indices.append(idx - 1)
            if out["diffs"]:
                _write_chapter_polish_diff(
                    paths, out["sid"], out["chapter_id"], out["chapter_name"],
                    out["diffs"],
                )
                all_chapter_diffs.append({
                    "chapter_id": out["chapter_id"],
                    "chapter_name": out["chapter_name"],
                    "changes": out["diffs"],
                })
        # One write per wave rather than one per chapter: both lists are
        # cumulative and re-sent whole, so the wave's last state is the only one
        # that matters. `failed_indices` rides along only when something failed,
        # which keeps a clean run's payload the shape it was.
        fold_fields: dict[str, Any] = {"done_indices": done_indices}
        if wave_failed:
            fold_fields["failed_indices"] = failed_indices
        await runner.set_state(job_id, **fold_fields)

    for idx, (chapter_id, chapter_name, raw_content) in enumerate(doc_items, 1):
        # Cooperative cancel between chapters (mirrors translate_book_job).
        # Chapters sitting in `pending` were never dispatched, so dropping them
        # here costs nothing — and `done_count` is what the user is told, so the
        # number never counts a chapter that is still in flight.
        if await runner.is_cancelled(job_id):
            logger.info(
                "Polish job %s cancelled at chapter %d/%d", job_id, idx, total,
            )
            await runner.set_state(
                job_id, status="cancelled", phase="cancelled",
                current_chapter=done_count, cancelled_at_chapter=idx,
            )
            return {"epub_id": epub_id, "status": "cancelled",
                    "chapters_completed": done_count}

        sid = safe_id(chapter_id)
        xhtml_path = paths.polish_chapters / f"{sid}.xhtml"

        # `current_chapter` is the chapter DISPATCHED, which is what it has
        # always meant here. With a wave in flight it leads the finished count,
        # and the grid needs exactly that: everything at or below the pointer
        # that is NOT in `done_indices` is a chapter still in the air.
        await runner.set_state(
            job_id, phase="polishing",
            current_chapter=idx,
            current_chapter_id=chapter_id,
            current_chapter_name=chapter_name,
            # Carried on the write the walk already makes, so publishing the set
            # every iteration costs no extra row traffic.
            done_indices=done_indices,
            **_usage_snapshot_kwargs(),
            **_running_cost_kwargs(),
        )

        if xhtml_path.exists() and not _polish_chapter_failed(paths, sid):
            # Resume from a previous run.
            done_count += 1
            done_indices.append(idx - 1)
            await runner.set_state(job_id, done_indices=done_indices)
            continue

        # EPUB 3 semantic skip — same list as translate. A polish pass on a
        # 600-line index would also truncate; keep the draft for these
        # sections regardless of which polish flavour we're running.
        # Note: polish reads landmarks from the SOURCE EPUB
        # (structural_source_bytes), which the caller passed in landmarks_map.
        landmark_type = landmarks_map.get(chapter_id)
        skip, reason = chapter_is_non_translatable(
            raw_content, landmark_type=landmark_type, filename=chapter_name,
        )
        if skip:
            log_method = (
                logger.warning if reason and "ambiguous" in reason
                else logger.info
            )
            log_method(
                "Polish: chapter %s (epub:type='%s') skipped — keeping draft",
                chapter_name, reason,
            )
            write_text_atomic(
                xhtml_path,
                raw_content.decode("utf-8", errors="replace"),
            )
            skipped_chapter_names.append(chapter_name)
            done_count += 1
            done_indices.append(idx - 1)
            continue

        source_for_chapter = (
            source_by_chapter_id.get(chapter_id)
            if source_by_chapter_id else None
        )

        # Untranslated-chapter guard. translate writes the SOURCE through to
        # chapters/ for any skipped chapter — both the heuristic non-translatable
        # set AND a chapter the user manually deselected (chapter_overrides). The
        # chapter_is_non_translatable check above re-catches the former, but a
        # deselected ordinary prose chapter looks translatable, so without this it
        # would reach the polish LLM — polishing source-language text as the target
        # is a category error (wasted cost + corrupts an intentionally-source
        # chapter). The passthrough bytes are byte-identical to the source EPUB's
        # (both are ebooklib item.get_content()), so equality is an exact,
        # false-positive-free signal — a real translation never equals its source.
        # Keep the draft verbatim, exactly like the heuristic skip.
        if source_for_chapter is not None and raw_content == source_for_chapter:
            logger.info(
                "Polish: chapter %s is still source language (untranslated) "
                "— keeping draft", chapter_name,
            )
            write_text_atomic(
                xhtml_path, raw_content.decode("utf-8", errors="replace"),
            )
            skipped_chapter_names.append(chapter_name)
            done_count += 1
            done_indices.append(idx - 1)
            continue

        # ─── Critic routing — result was computed by Phase A
        # (_run_critic_for_all_chapters above). Three branches still:
        #   1. disabled / no-source → critic_result is None
        #   2. source-aware         → critic_result is a CriticResult
        # Observability (record_critic_disabled / record_critic_result)
        # was emitted by the helper; do not re-emit here.
        critic_result = critic_results.get(sid)

        # ─── Routing ─────────────────────────────────────────────────
        # critic_guidance_only ("guide" mode): never gate. The critic ran
        # purely to produce steering feedback (and analysis data) — every
        # chapter still gets a full polish below. Bypassing the skip-branch
        # routes clean chapters through the polish branch, where
        # render_critic_feedback returns None for them (decision=="skip"),
        # so they polish normally with no special guidance.
        if (
            critic_result is not None
            and critic_result.decision == "skip"
            and not critic_guidance_only
        ):
            # SKIP-branch persistence — note that critic.json was already
            # written by Phase A (_run_critic_for_all_chapters) for this
            # chapter. The re-write below is a safe no-op via
            # write_text_atomic. Resume safety holds because:
            #   - On resume, Phase A re-loads the persisted critic via
            #     load_persisted_critic — no fresh LLM call.
            #   - This routing block sees decision=="skip" again and
            #     writes xhtml + re-persists critic. Atomic writes mean a
            #     crash anywhere in this branch leaves either the prior
            #     state or a complete new state on disk; never a torn one.
            # Pre-FAS-1 the code persisted critic.json AFTER xhtml here on
            # the theory that "critic.json exists + xhtml missing" would
            # mis-route at resume; that ordering is now obsolete because
            # Phase A persists upfront and the read path tolerates the
            # combo correctly.
            xhtml_out = raw_content.decode("utf-8", errors="replace")
            write_text_atomic(xhtml_path, xhtml_out)
            persist_critic(paths, sid, critic_result, chapter_id=chapter_id)
            logger.info(
                "[critic] chapter %s skipped polish (reason=%s)",
                chapter_id, critic_result.decision_reason,
            )
            done_count += 1
            done_indices.append(idx - 1)
            continue

        # POLISH branch — covers all decision="polish" cases AND the
        # disabled / standalone paths (critic_result is None). Persist
        # critic.json BEFORE polish runs so a mid-polish crash leaves
        # behind state usable for resume (load_persisted_critic returns
        # the result; resume skips the critic call and continues to
        # polish). xhtml is written once polish completes.
        if critic_result is not None:
            persist_critic(paths, sid, critic_result, chapter_id=chapter_id)
            logger.info(
                "[critic] chapter %s → polish (reason=%s, %d issues)",
                chapter_id, critic_result.decision_reason,
                len(critic_result.issues),
            )

        # Defensive phase_label re-set. Phase A (helper above) already
        # restored the label after the parallel critic phase, but a
        # mid-loop re-set keeps the polish-state explicit per chapter
        # in SQLite (cheap; the UI samples this).
        await runner.set_state(
            job_id, phase="polishing",
            phase_label="Polishing chapters…",
        )

        pending.append((
            idx, chapter_id, chapter_name, raw_content, sid, xhtml_path,
            source_for_chapter, critic_result,
        ))
        if len(pending) >= concurrency:
            await _flush(pending)
            pending.clear()

    # The book's last wave — anything from one chapter up to concurrency-1 that
    # the walk ended before filling. At concurrency == 1 this is unreachable
    # (every append flushes immediately), which is what keeps the serial path
    # byte-for-byte the behaviour it had.
    if pending:
        await _flush(pending)
        pending.clear()

    if all_chapter_diffs:
        _write_book_polish_diff(paths, all_chapter_diffs)

    # ─── Phase B: re-review the polished text (D-139) ─────────────────────
    # Only when analysis is requested; only the chapters polish changed.
    # Feeds the "after" side of the before→after quality report and an
    # afterword that reflects the polished text instead of the draft.
    after_critic_results: dict[str, "CriticResult | None"] = {}
    if include_analysis:
        try:
            after_critic_results = await _run_post_polish_critic(
                runner=runner, job_id=job_id, paths=paths,
                doc_items=doc_items,
                changed_chapter_ids={d["chapter_id"] for d in all_chapter_diffs},
                source_by_chapter_id=source_by_chapter_id,
                glossary_dict=glossary_dict,
                target_language=target_language,
                source_language=source_language,
                critic_model=critic_model,
            )
        except Exception as exc:
            logger.warning(
                "Post-polish review failed (%s) — afterword falls back to pre-polish",
                exc,
            )

    # ─── Rebuild the polished EPUB ────────────────────────────────────────
    await runner.set_state(job_id, phase="rebuilding_epub",
                           phase_label="Building output…",
                           skipped_chapter_names=skipped_chapter_names)

    meta = enrich_meta_if_needed(paths)
    base = build_output_filename(meta, target_language)
    # "{Author} - {Title} (Lang).epub" → "{Author} - {Title} (Lang) (Polished).epub"
    if base.lower().endswith(".epub"):
        polish_filename = base[:-5] + " (Polished).epub"
    else:
        polish_filename = base + " (Polished).epub"
    output_path = paths.root / polish_filename
    if meta.get("polish_output_filename") != polish_filename:
        meta["polish_output_filename"] = polish_filename
        save_meta(paths, meta)

    book = safe_read_epub(structural_source_path)
    if bilingual_mode and not book.get_item_with_href("libyx-bilingual.css"):
        book.add_item(make_bilingual_css_item())
    for item in documents(book):
        saved = paths.polish_chapters / f"{safe_id(item.get_id())}.xhtml"
        if saved.exists():
            if bilingual_mode:
                source_bytes = item.get_content()
                polished_bytes = saved.read_bytes()
                bilingual_bytes = apply_bilingual_expansion(
                    source_bytes, polished_bytes, order=bilingual_order,
                    css_href=css_href_for_chapter(item.get_name()),
                )
                item.set_content(bilingual_bytes)
            else:
                item.set_content(saved.read_bytes())
    # TOC pass BEFORE the usage snapshot below (F12c). It used to run just
    # above epub_safe_write, after the snapshot had already been taken — so
    # its spend landed in no summary at all, and `_preserve_resume_accounting`
    # hid it completely on a zero-call resume. Also before the colophon, whose
    # TOC entry is already written in the target language by `_get_l10n`: no
    # reason to pay to re-translate it, or to risk the model drifting it.
    await translate_book_toc(book, target_language, model, glossary_dict,
                             cache_path=paths.toc_titles)

    # Polish colophon shows BOTH the polish run's stats AND the underlying
    # translate's stats (loaded from production_summary.json — durable
    # across restarts; missing-file is handled gracefully). Polish
    # does NOT overwrite production_summary.json — translate's record
    # stays canonical.
    _agg = current_aggregator()
    _usage = _agg.snapshot() if _agg is not None else None
    _critic_stats = _agg.critic_snapshot() if _agg is not None else None
    _job_state = await runner.get_state(job_id)
    polish_stats = _build_run_stats(
        _job_state, kind="polish",
        critic_stats=_critic_stats,
        realign_stats=_agg.realign_snapshot() if _agg is not None else None,
        usage_by_model=_usage,
        include_colophon=include_colophon,
        bilingual=bilingual_mode,
    )
    translate_stats = _load_production_summary(paths)
    if include_colophon:
        _try_inject_colophon(
            book,
            paths=paths,
            target_language=target_language,
            translate_stats=translate_stats,
            polish_stats=polish_stats,
        )
    if include_analysis:
        # Prefer the post-polish verdict where we have it (changed chapters);
        # unchanged chapters keep their pre-polish verdict, which is identical
        # to their "after" anyway. The afterword thus describes the polished book.
        _afterword_critic = dict(critic_results)
        _afterword_critic.update(after_critic_results)
        _try_inject_analysis_afterword(
            book,
            doc_items=doc_items,
            critic_results=_afterword_critic,
            target_language=target_language,
        )
    epub_safe_write(book, output_path, target_language=target_language)

    # Restore original <head> contents — see translate-rebuild for context.
    # Uses structural_source_path (the originating EPUB) as the head donor.
    reinject_heads_in_output_epub(
        output_path,
        structural_source_path,
        extra_css_hrefs=["libyx-bilingual.css"] if bilingual_mode else [],
    )

    # Auto-normalise asterisks. Source-aware polish has paths.source =
    # original-language EPUB → can normalise. Standalone polish has
    # paths.source = uploaded translation → no source to compare
    # against; pass original_path=None and the helper records
    # `skipped="no_original_available"` so the colophon shows the
    # corresponding row. The flag is `source_by_chapter_id is not None`
    # (set by the source-aware caller, None for standalone).
    normalise_against = paths.source if source_by_chapter_id is not None else None
    norm_result = _try_normalize_asterisks(
        original_path=normalise_against, output_path=output_path,
    )
    # Polish doesn't overwrite production_summary.json — translate's
    # record stays canonical for any future polish run. Polish writes
    # its own polish_summary.json instead (Step 6) which carries
    # critic_stats and the polish-run's own usage_by_model.
    _save_polish_summary(paths, polish_stats)
    _post_normalize_finalise(
        paths=paths, output_path=output_path,
        target_language=target_language,
        translate_stats=translate_stats, polish_stats=polish_stats,
        norm_result=norm_result,
        bilingual_mode=bilingual_mode,
    )

    # prior_cost_usd: in the inline translate→polish flow this job row
    # already carries the translate phase's spend, written to
    # `translate_cost_usd` at the translate_done transition. NOT `cost_usd`
    # — that hot column has since been overwritten with this polish run's
    # own running total by the per-chapter milestone below, so reading it
    # here charged the polish run twice and lost the translate phase (F10).
    # Absent for a standalone polish, which is exactly right: nothing to add.
    _cost_usd = _job_completion_cost_usd(
        polish_stats, paths, include_glossary=False,
        prior_cost_usd=_job_state.get("translate_cost_usd"),
    )
    await runner.set_state(
        job_id, status="complete", phase="done", **_usage_snapshot_kwargs(),
        phase_label="Polish ready",
        output_path=str(output_path),
        errors=errors,
        **({"cost_usd": _cost_usd} if _cost_usd is not None else {}),
        # Still "complete": the EPUB is written and every chapter is in it. The
        # warning says which ones are the translated draft rather than polished.
        **_polish_failure_warning(failed_chapter_names),
    )
    # Calibration: polish runs against already-translated chapters
    # (paths.chapters) and writes polish_chapters. target_chars is the
    # bytes-sum of the polish output. Polish "mode" semantically applies
    # to translate (realtime vs batch); here we record the polish flow's
    # own mode label as None — aggregator's grouping uses (model, mode,
    # pass) and polish has its own pass column already.
    await _emit_single_pass_calibration(
        paths=paths, job_id=job_id,
        job_kind="polish", pass_key="polish",
        target_language=target_language, mode=None, model=model,
        chapters_dir=paths.polish_chapters,
        run_stats=polish_stats,
        submitted_at=submitted_at,
    )
    return {"epub_id": epub_id, "output_path": str(output_path), "errors": errors}


# ---------- Preview-chapter job (D-056) ------------------------------------


async def _prepare_preview_glossary(
    runner: "JobRunner",
    job_id: str,
    paths: "BookPaths",
    target_language: str,
    fast_model: str,
    style_model: str,
    run_style_pass: bool,
    name_policy: str | None = None,
    deep_terms: bool = False,
    run_fast_pass: bool = True,
    series_seed_epub_id: str | None = None,
    collect_fields: "list[str] | None" = None,
) -> "dict | None":
    """Hybrid glossary policy for preview runs (D-056):

    If {epub_id}/glossary.json already exists: copy it to preview_glossary
    and return the loaded dict. Log the copy.

    Otherwise: generate a fresh glossary into preview_glossary using the
    existing Pass 1a/1b inline code path, and PROMOTE the final result to
    {epub_id}/glossary.json (H12) — the passes and sampling are identical
    to the main glossary job, and without promotion the full run re-paid
    Pass 1a+1b (~$0.5-2 + minutes) for the same book on every
    preview-then-translate flow. Return the dict or None on failure.

    The parent glossary is never OVERWRITTEN (promotion is write-once,
    only when absent). Discard only touches preview/.
    """
    import shutil as _shutil
    from app.epub import extract_book_chapters
    from app.glossary import (
        PASS1B_SAMPLE_CHARS,
        FastGlossary,
        Glossary,
        build_glossary_fast,
        build_style_analysis_realtime,
        merge_glossaries,
        select_representative_samples,
    )

    if paths.glossary.exists():
        logger.info("[%s] preview: reusing existing glossary from %s", job_id, paths.glossary)
        data = existing_valid_glossary(paths)
        if data is None:
            logger.warning(
                "[%s] preview: existing glossary invalid — generating fresh", job_id,
            )
        else:
            try:
                paths.preview_root.mkdir(parents=True, exist_ok=True)
                _shutil.copy2(paths.glossary, paths.preview_glossary)
                return data
            except Exception as exc:
                logger.warning(
                    "[%s] preview: failed to copy glossary (%s) — generating fresh",
                    job_id, exc,
                )

    # Generate fresh glossary into preview_root
    logger.info("[%s] preview: no existing glossary — generating fresh into %s", job_id, paths.preview_glossary)
    await runner.set_state(job_id, phase="glossary_fast",
                           phase_label="Extracting names and terms…")
    try:
        chapters = extract_book_chapters(paths.source)
    except Exception as exc:
        logger.warning("[%s] preview: EPUB parse failed for glossary (%s)", job_id, exc)
        raise PreviewGlossaryError(
            f"Could not read the book to build the glossary: {exc}"
        ) from exc

    book_text = "\n\n".join(chapters)
    if not book_text.strip():
        # Not an error — the book has no extractable prose to mine for names.
        # Proceed without a glossary rather than aborting the sample.
        logger.warning("[%s] preview: no text in EPUB — skipping glossary", job_id)
        return None

    def _promote_to_parent(glossary_dict: dict) -> None:
        """Write-once promotion of the preview-generated glossary to
        {epub_id}/glossary.json so the full run reuses it instead of
        re-paying the glossary passes (H12). Never overwrites an
        existing parent; discard still only touches preview/."""
        if paths.glossary.exists():
            return
        try:
            write_text_atomic(
                paths.glossary,
                json.dumps(glossary_dict, ensure_ascii=False, indent=2),
            )
            logger.info(
                "[%s] preview: promoted fresh glossary to %s — "
                "the full run will reuse it", job_id, paths.glossary,
            )
        except OSError as exc:
            logger.warning(
                "[%s] preview: could not promote glossary to parent (%s)",
                job_id, exc,
            )

    # Check the seed before anything is paid for — same rule and same reason as
    # the full run (cli/sidecar.py): a seed that has gone missing or belongs to
    # another language must stop the run here, not after Pass 1a's bill.
    # SeriesSeedError propagates; falling back to a from-scratch glossary would
    # produce exactly the drift the user chose the feature to avoid, and on this
    # path it would then be PROMOTED and inherited by the full run.
    if series_seed_epub_id:
        resolve_series_seed(series_seed_epub_id, target_language)

    def _apply_seed(fresh: dict) -> dict:
        """Fold the earlier volume in and return the merged dict.

        `apply_series_seed` writes `paths.glossary` (and `series_merge.json`,
        which the editor needs to show what the merge decided) directly, so on
        this path it doubles as the promotion — `_promote_to_parent`'s
        write-once guard then correctly no-ops. Called again after Pass 1b for
        the reason the full run documents: the merge is always seed × fresh,
        never file × fresh, so re-applying with the complete glossary is exactly
        equivalent to having applied it once at the end.
        """
        if not series_seed_epub_id:
            return fresh
        return apply_series_seed(paths, series_seed_epub_id, fresh, target_language)

    _usage_log_ctx.set((paths.root, "_preview_glossary"))
    # Proportional spread sampling — same as the main glossary job. The
    # raw book_text used to go in unsampled, leaving build_glossary_fast's
    # head-truncation safety net to cut large books at 150k chars: names
    # appearing only in later chapters were missed, and the preview
    # glossary was too weak to be worth promoting (audit L4).
    # Voice & style with Auto-glossary off: Pass 1b alone, from an empty
    # FastGlossary. MEASURED to return a complete profile on 3/3 books
    # (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md §4). Safe to PROMOTE only
    # because the idempotency rule in _run_glossary_as_phase now has a names
    # upgrade — before that, promoting a glossary with no Pass 1a froze the book
    # in a state no later run could complete.
    if not run_fast_pass:
        fast = FastGlossary(names=[], terms=[])
    else:
        pass1a_input = select_pass1a_samples(chapters, max_chars=150_000)
        try:
            fast = await build_glossary_fast(
                pass1a_input, fast_model, target_language,
                failure_log_path=paths.root / "preview_pass1_failures.log",
                name_policy=name_policy,
                chapters=chapters,      # whole book — feeds the candidate pass
                deep_terms=deep_terms,  # and the chunked term pass, when asked
                collect_fields=collect_fields,
                # G1 — every paid step of the extraction now honours this.
                should_stop=lambda: runner.is_cancelled(job_id),
            )
        except Exception as exc:
            # The user asked for a glossary and Pass 1a errored out (e.g. a
            # provider 503 that outlived translator.py's own backoff). Abort the
            # preview instead of quietly translating the sample without a
            # glossary — see PreviewGlossaryError.
            logger.warning("[%s] preview: Pass 1a failed (%s) — aborting preview",
                           job_id, exc)
            raise PreviewGlossaryError(
                f"Glossary extraction failed: {exc}"
            ) from exc

    fast_only = Glossary(
        names=fast.names,
        terms=fast.terms,
        idiomatic_phrases=fast.idiomatic_phrases,
        name_renderings=fast.name_renderings,  # N2 — survive a Pass 1b failure
        name_policy=name_policy,               # user-set: survive it too
        collect_fields=collect_fields,         # ditto — read by a later Continue
        # Provenance only for a pass that RAN, and only for the fields it was
        # asked for. `extracted_by["names"]` is what the idempotency rule reads
        # to decide whether a glossary still needs Pass 1a; stamping it on a
        # voice-only preview — or on a terms-only one — would tell every later
        # run the extraction had already happened, which is the freeze this
        # whole change exists to remove.
        extracted_by=(
            pass1a_provenance(fast_model,
                              produced=pass1a_fields_requested(collect_fields))
            if run_fast_pass else {}),
    )
    fast_dict = _apply_seed(fast_only.model_dump(by_alias=True))
    paths.preview_root.mkdir(parents=True, exist_ok=True)
    write_text_atomic(
        paths.preview_glossary,
        json.dumps(fast_dict, ensure_ascii=False, indent=2),
    )

    if not run_style_pass:
        _promote_to_parent(fast_dict)
        return fast_dict

    await runner.set_state(job_id, phase="glossary_style",
                           phase_label="Analyzing voice and style…")
    samples_text = select_representative_samples(chapters, max_chars=PASS1B_SAMPLE_CHARS)
    _usage_log_ctx.set((paths.root, "_preview_glossary_style"))
    try:
        style, _ = await build_style_analysis_realtime(
            samples_text, fast, style_model, target_language,
            failure_log_path=paths.root / "preview_pass1_failures.log",
        )
        merged = merge_glossaries(fast, style, fast_model, style_model,
                            name_policy=name_policy,
                            collect_fields=collect_fields)
        merged_dict = merged.model_dump(by_alias=True)
        if not run_fast_pass:
            # merge_glossaries stamps the Pass 1a provenance unconditionally,
            # so a voice-only preview would come out claiming an extraction that
            # never happened — and the idempotency rule reads exactly that key
            # to decide whether the book still needs one.
            for _f in PASS1A_FIELD_NAMES:
                (merged_dict.get("extracted_by") or {}).pop(_f, None)
        merged_dict = _apply_seed(merged_dict)
        write_text_atomic(
            paths.preview_glossary,
            json.dumps(merged_dict, ensure_ascii=False, indent=2),
        )
        _promote_to_parent(merged_dict)
        return merged_dict
    except Exception as exc:
        logger.warning("[%s] preview: Pass 1b failed (%s) — using fast-only glossary", job_id, exc)
        _promote_to_parent(fast_dict)
        return fast_dict


async def preview_chapter_job(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    target_language: str,
    model: str,
    *,
    enable_glossary: bool = True,
    enable_voice_analysis: bool = False,
    enable_polish: bool = False,
    glossary_fast_model: str = "claude-haiku-4-5-20251001",
    glossary_style_model: str = "claude-opus-4-8",
    name_policy: str | None = None,
    deep_terms: bool = False,
    series_seed_epub_id: str | None = None,
    polish_model: str | None = None,
    polish_intensity: str = "standard",
    polish_custom_instructions: str = "",
    polish_critic_disable: bool = True,
    polish_critic_model: str | None = None,
    bilingual_mode: bool = False,
    bilingual_order: str = "translation_first",
    temperature: float | None = None,
    polish_temperature: float = 1.0,
    word_threshold: int = 1500,
    translate_custom_instructions: str = "",
    collect_fields: "list[str] | None" = None,
) -> dict:
    """Translate one representative chapter for a cost/quality preview run.

    Writes all artifacts under {epub_id}/preview/ (see BookPaths.preview_*).
    Supports three toggles:
      enable_glossary     — run Pass 1a (and optionally 1b via enable_voice_analysis)
      enable_voice_analysis — run Pass 1b; requires enable_glossary=True
      enable_polish       — run a polish pass on the translated chapter

    Polish here is critic-free by default (polish_critic_disable=True): when
    enabled it polishes the entire chapter with no critic gate, mirroring a
    real polish job run without "Add translation notes" (the toggle the critic
    is bound to in the main flow). This keeps the preview an honest sample of
    the default polish the user will actually get.

    Chapter selection: first translatable chapter with >= word_threshold words,
    or the longest available if none qualify (D-056).

    Always realtime. Concurrency policy: fails fast if any job is already
    running for this epub_id.
    """
    # A series run inherits the earlier volume's voice, so Pass 1b does not run
    # — the same rule and the same one-assignment shape as the full run
    # (`_run_glossary_as_phase`, cli/sidecar.py), including its narrowing: ONLY
    # when the seed actually has a voice to hand down (`seed_carries_voice`;
    # 5 of 68 seedable books in the reference library do not).
    #
    # This gate reached the full run in D-293 and never crossed to the preview,
    # which was not merely a missing skip: `_apply_seed` below merges seed x
    # fresh with the SEED winning every collision (merge_series_glossary), so
    # the paid profile was overwritten by the inherited one and only
    # non-colliding character voices survived. The bill was real and the output
    # was the same either way — and the same configuration with "Review
    # glossary before translating" ticked routes through `start_glossary`,
    # which HAS the gate, so the pause made it free and its absence made it
    # cost money.
    #
    # Assigned once here rather than at the `run_style_pass=` call site, because
    # four other things read this flag: the custom-endpoint pre-flight (probing
    # a style model this run will not call is how a preview fails over a model
    # it never uses), the glossary-phase gate, the mode label, and the
    # colophon's list of active toggles.
    if series_seed_epub_id and enable_voice_analysis and seed_carries_voice(
        series_seed_epub_id
    ):
        logger.info(
            "[%s] preview: series seed %s carries a voice — skipping Pass 1b "
            "(the merge would keep the seed's profile anyway)",
            job_id, series_seed_epub_id,
        )
        enable_voice_analysis = False

    _ensure_litellm()
    _install_usage_aggregator()

    paths = book_paths(epub_id)
    if not paths.source.exists():
        await runner.set_state(job_id, status="failed",
                               **_err(f"Source EPUB missing: {paths.source}", "error.sourceEpubMissing", path=str(paths.source)))
        raise RuntimeError(f"Source EPUB missing: {paths.source}")

    # Concurrency block (D-056 §F): reject if any OTHER job is already running
    # for this epub_id to avoid overlapping API spend and path collisions.
    # `!= job_id` matters: the handler now claims the slot synchronously before
    # scheduling this task (F11), so the row this finds is usually our own.
    # Without the comparison the job would refuse itself. The check still earns
    # its place as the last line of defence for callers that don't claim.
    blocking_job = await runner.get_running_job_for_epub(epub_id)
    if blocking_job and blocking_job != job_id:
        msg = (
            f"Cannot start preview: job {blocking_job} is already running for "
            f"epub_id={epub_id}. Cancel the active job first."
        )
        await runner.set_state(job_id, status="failed", error=msg)
        raise RuntimeError(msg)

    _submitted_at = time.time()
    await runner.set_state(
        job_id,
        status="running", phase="reading_epub",
        phase_label="Reading book…",
        epub_id=epub_id, target_language=target_language, model=model,
        job_kind="preview",
        mode="standard",
        submitted_at=_submitted_at,
    )

    # Polish on a custom endpoint used to be refused here (and in
    # polish_book_job_source_aware). Lifted in D-258: polish and translate share
    # one wire helper (translator._post_blocks_to_llm), so the pass asks nothing
    # of an unknown server that translation does not already ask — and this is
    # the cheapest place in the app to try one, since preview polishes a single
    # chapter. See docs/POLISH_CUSTOM_ENDPOINT_INVESTIGATION.md.

    # Pre-flight model liveness, same guard as translate_book_job. Preview is
    # the natural FIRST thing a user does with a newly configured endpoint, and
    # it was the one entry point without this: with the local server not running,
    # connection-refused maps to InternalServerError, which is retryable, so the
    # user got the full 10/30/60 s backoff per call and a job that looked hung
    # instead of "nothing answered at http://localhost:11434/v1".
    # F4: same widening as translate_book_job — an id outside MODELS resolves
    # its provider from its own prefix instead of being skipped.
    _pf_target = preflight_target(model)
    _pf: list[tuple[str, str]] = [_pf_target] if _pf_target else []
    # The secondary models a preview also calls. Custom ids ONLY, deliberately:
    # a built-in secondary is covered at the full-run entry points, and probing
    # every one of them would add live requests to a one-chapter preview that the
    # user did not ask for (the same rule polish_preview_job and the glossary
    # phase in cli/sidecar.py already follow). They became reachable when the
    # three preview sub-selects started accepting `custom/…` ids
    # (CUSTOM_SUB_SELECT_IDS, src/main.ts), so a built-in translate model with a
    # custom polish or glossary model reached an unprobed endpoint — the exact
    # "looks hung" failure this pre-flight exists to prevent.
    #
    # Only passes that will ACTUALLY run. The glossary condition mirrors
    # _prepare_preview_glossary's own reuse rule (D-056): with a valid
    # glossary.json on disk the preview copies it and calls no glossary model at
    # all, so probing one would be both a pointless request and a way to fail a
    # preview over a model it was never going to use.
    _fresh_glossary = enable_glossary and existing_valid_glossary(paths) is None
    for _secondary, _will_run in (
        (polish_model or model, enable_polish),
        (glossary_fast_model, _fresh_glossary),
        (glossary_style_model, _fresh_glossary and enable_voice_analysis),
    ):
        if _will_run and _secondary and is_custom_model(_secondary):
            if not any(m == _secondary for m, _ in _pf):
                _pf.append((_secondary, CUSTOM_PROVIDER))
    if _pf:
        try:
            await assert_models_live(_pf, want_batch=False)
        except ModelUnavailableError as exc:
            await runner.set_state(job_id, status="failed", error=str(exc))
            raise

    # ── Read EPUB + select chapter ──────────────────────────────────────────
    book = safe_read_epub(paths.source)
    # Same walk as the full run — see `translate_book_job`. A preview that
    # enumerated the book differently would extrapolate the full-book cost off
    # a different chapter set than the run it is previewing.
    doc_items, landmarks_map, toc_map, preview_fixed_layout = (
        spine_documents_from_book(book))
    # M-02: free first EpubBook before re-opening for rebuild later
    del book

    if preview_fixed_layout:
        logger.warning(
            "[%s] preview: fixed-layout EPUB detected (rendition:layout="
            "pre-paginated). Libyx outputs reflowable EPUB; original page "
            "layout will not be preserved.", job_id,
        )
        await runner.set_state(job_id, fixed_layout=True)

    # Preflight: refuse preview on books whose body prose is unreachable
    # by Libyx's block selector. Surfacing this at preview time gives the
    # user the same actionable error they would otherwise hit after a
    # full-book run. Proportional — same gate as the full run: only refuse
    # when the unreachable share is dominant, never over a negligible tail.
    unreachable, _reach, _unreach, refuse_unreachable = assess_unreachable_prose(
        doc_items, landmarks_map, toc_map=toc_map,
    )
    if unreachable and refuse_unreachable:
        err = UnreachableProseError(unreachable)
        await runner.set_state(job_id, status="failed", error=str(err))
        raise err

    try:
        (chapter_id, chapter_name, chapter_content), selection_reason, word_count = (
            select_preview_chapter(doc_items, landmarks_map, word_threshold=word_threshold)
        )
    except ValueError as exc:
        await runner.set_state(job_id, status="failed", error=str(exc))
        raise

    logger.info(
        "[%s] preview: selected chapter %s (%d words, reason=%s)",
        job_id, chapter_name, word_count, selection_reason,
    )
    await runner.set_state(
        job_id,
        phase_label=f"Preview chapter: {chapter_name}",
        phase_label_key="phase.previewChapter",
        phase_label_params={"chapter": chapter_name},
        preview_chapter_name=chapter_name,
        preview_chapter_id=chapter_id,
        preview_selection_reason=selection_reason,
        preview_word_count=word_count,
    )

    # ── Full-book metrics for cost extrapolation (D-057) ────────────────────
    # TOKENS_PER_CHAR = 0.33 matches main.ts calibration (2026-05-13 run).
    # Iterating doc_items here is cheap — we're about to del it anyway.
    _TOKS_PER_CHAR = 0.33
    _tb_words = 0
    _tb_chars = 0
    for _iid, _iname, _ic in doc_items:
        if chapter_is_non_translatable(_ic, landmark_type=landmarks_map.get(_iid), filename=_iname)[0]:
            continue
        _w, _c = _measure_xhtml(_ic)
        _tb_words += _w
        _tb_chars += _c
    total_book_words: int = _tb_words
    total_book_tokens: int = round(_tb_chars * _TOKS_PER_CHAR)
    _, _ch_chars = _measure_xhtml(chapter_content)
    preview_chapter_tokens: int = round(_ch_chars * _TOKS_PER_CHAR)

    # We only need the selected chapter's bytes; release the full spine.
    del doc_items

    # Save original chapter for the two-column comparison view in Phase 3 UI.
    write_bytes_atomic(paths.preview_root / "source_chapter.xhtml", chapter_content)

    # ── Glossary phase ──────────────────────────────────────────────────────
    glossary: dict | None = None
    glossary_mode_label = "none"
    # Either pass on its own is a reason to run the phase. Voice & style without
    # Pass 1a was MEASURED complete on 3/3 books
    # (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md §4); the preview was the last
    # flow still requiring the glossary, and the reason it did was the promotion
    # below — now safe, because the idempotency rule can add names to a glossary
    # that has none.
    # A series seed is the third way — matching the full run's gate in
    # cli/sidecar.py (`auto_glossary or series_seed_epub_id or deep_analysis`).
    # Carry-over on its own reads nothing and costs nothing, so it is not an
    # LLM pass; it is still a glossary this preview must show.
    # `paths.glossary.exists()` is the fourth way, and it is not a pass — it is
    # the absence of one. The full run reads the book's glossary from disk
    # WHATEVER the toggle says ("glossary_mode is recorded in state for the
    # side-panel pills only — the actual glossary is read from disk regardless",
    # translate_book_job). The preview did not, so a book that already had a
    # glossary and a user who left the boxes unticked got a sample translated
    # with NO glossary while the full run would have used one — the preview
    # showing something other than what it is previewing, which is the one thing
    # it must never do.
    #
    # Free: `_prepare_preview_glossary` checks for an existing glossary before
    # anything else and returns it. And when the file is present but unreadable,
    # the fresh path runs with both passes off, which builds an empty glossary
    # without making a single LLM call — so widening this gate cannot spend
    # money that the old gate would not have spent.
    if (enable_glossary or enable_voice_analysis or series_seed_epub_id
            or paths.glossary.exists()):
        # No Anthropic cache write for the preview's glossary phase (U3). Each
        # pass here builds its OWN system prompt — Pass 1a's differs from Pass
        # 1b's — so a prefix goes out once, and an Anthropic 1h write only pays
        # for itself from the third send (see `cache_write_pays`). Measured
        # across the library's preview jobs: max 2 calls per model bucket,
        # cache_read 0 on four of five, and the fifth read back and STILL came
        # out negative. $0.20 thrown away over 5 buckets, 6-17% of each job.
        #
        # Scoped to this phase, not the job: `translate_chapter` below can split
        # one chapter into many sub-batches that share a prefix, which is
        # exactly where caching does pay, so the marker is restored before it
        # runs. Gemini is unaffected either way — its cache costs nothing to
        # fill, and three preview jobs in the library collected free reads.
        _cache_token = set_cache_write_pays(False)
        try:
            glossary = await _prepare_preview_glossary(
                collect_fields=collect_fields,
                runner=runner,
                job_id=job_id,
                paths=paths,
                target_language=target_language,
                fast_model=glossary_fast_model,
                style_model=glossary_style_model,
                run_style_pass=enable_voice_analysis,
                run_fast_pass=enable_glossary,
                name_policy=name_policy,
                deep_terms=deep_terms,
                series_seed_epub_id=series_seed_epub_id,
            )
        except PreviewGlossaryError as exc:
            # Requested glossary could not be built — fail the whole preview
            # (user chose "abort" over a silent no-glossary sample). A failed
            # preview is hidden from the Library, so no misleading "No glossary"
            # card lingers; the user sees the error and can retry.
            await runner.set_state(job_id, status="failed", error=str(exc))
            raise RuntimeError(str(exc)) from exc
        finally:
            # Restore before the ranking pass and the chapter translation —
            # both can re-send one prefix enough times for a write to pay.
            _cache_write_pays.reset(_cache_token)
        if glossary is not None:
            # Ranked over the whole book, not the sampled chapter: the preview's
            # job is to show what the full run will do, and the full run ranks
            # book-wide.
            glossary = _with_name_policy(
                await _ranked_glossary_async(
                    runner, job_id, paths, glossary, target_language), name_policy)
            if paths.glossary.exists():
                glossary_mode_label = "reused"
            else:
                glossary_mode_label = "deep" if enable_voice_analysis else "single"
    paths.preview_chapters.mkdir(parents=True, exist_ok=True)

    # Snapshot aggregator BEFORE translation so we can separate the one-time
    # glossary+voice cost from the per-chapter translation cost.  The preview
    # estimate scales only the translation part by the book/chapter ratio;
    # one-time costs are added back at 1× so they don't get inflated 38×.
    _agg_before_translate = current_aggregator()
    _pre_translate_snap: dict[str, dict[str, int]] = (
        _agg_before_translate.snapshot() if _agg_before_translate is not None else {}
    )

    # ── Translate the preview chapter ────────────────────────────────────────
    await runner.set_state(job_id, phase="translating",
                           phase_label=f"Translating {chapter_name}…",
                           phase_label_key="phase.translatingNamed",
                           phase_label_params={"chapter": chapter_name},
                           total_chapters=1, current_chapter=0)

    sid = safe_id(chapter_id)
    xhtml_path = paths.preview_chapters / f"{sid}.xhtml"
    summary_path = paths.preview_chapters / f"{sid}.summary"

    if not xhtml_path.exists():
        # Check cancellation before starting the (single) translate call
        if await runner.is_cancelled(job_id):
            await runner.set_state(job_id, status="cancelled", phase="cancelled",
                                   current_chapter=0, cancelled_at_chapter=1)
            return {"epub_id": epub_id, "status": "cancelled", "chapters_completed": 0}

        await runner.set_state(job_id, phase="translating", current_chapter=1,
                               current_chapter_id=chapter_id,
                               current_chapter_name=chapter_name,
                               **_usage_snapshot_kwargs())
        try:
            _usage_log_ctx.set((paths.root, chapter_id))
            xhtml_out, summary_out, _preview_report = await translate_chapter(
                xhtml_bytes=chapter_content,
                target_language=target_language,
                model=model,
                glossary=glossary,
                prev_summary="",
                should_stop=lambda: runner.is_cancelled(job_id),
                temperature=temperature,
                custom_instructions=translate_custom_instructions,
            )
        except _FATAL_TRANSLATION_ERRORS:
            raise
        except Exception as exc:
            err_msg = f"Preview translation failed for {chapter_name}: {exc}"
            await runner.set_state(job_id, status="failed", error=err_msg)
            raise RuntimeError(err_msg) from exc

        # Same guard as the full translate loop: a preview that silently
        # returns the source is worse here than anywhere else — the user pays
        # for it specifically to judge the translation, and an untranslated
        # sample reads as a terrible model rather than a failed call.
        if _preview_report.failed_reason:
            err_msg = (
                f"Preview translation failed for {chapter_name}: "
                f"{_preview_report.failed_reason}"
            )
            await runner.set_state(job_id, status="failed", error=err_msg)
            raise RuntimeError(err_msg)

        write_text_atomic(xhtml_path, xhtml_out)
        write_text_atomic(summary_path, summary_out)

    # ── Polish phase (optional) ──────────────────────────────────────────────
    polish_xhtml_path: "Path | None" = None
    if enable_polish:
        if await runner.is_cancelled(job_id):
            await runner.set_state(job_id, status="cancelled", phase="cancelled",
                                   current_chapter=1, cancelled_at_chapter=1)
            return {"epub_id": epub_id, "status": "cancelled", "chapters_completed": 1}

        paths.preview_polish_chapters.mkdir(parents=True, exist_ok=True)
        polish_xhtml_path = paths.preview_polish_chapters / f"{sid}.xhtml"

        if not polish_xhtml_path.exists():
            await runner.set_state(job_id, phase="polishing",
                                   phase_label=f"Polishing {chapter_name}…",
                                   phase_label_key="phase.polishingNamed",
                                   phase_label_params={"chapter": chapter_name},
                                   **_usage_snapshot_kwargs())
            translated_bytes = xhtml_path.read_bytes()
            _eff_polish_model = polish_model or model

            # Critic pass (unless disabled). Disabled by default for preview so
            # polish runs on the whole chapter with no skip-gate — matches a
            # default real polish job (critic is bound to "Add translation notes").
            critic_feedback_text: "str | None" = None
            critic_issues_list: "list | None" = None
            if not polish_critic_disable:
                try:
                    _usage_log_ctx.set((paths.root, f"{chapter_id}_critic"))
                    crit = await critic_chapter(
                        source_xhtml_bytes=chapter_content,
                        draft_xhtml_bytes=translated_bytes,
                        glossary=glossary,
                        target_language=target_language,
                        model=polish_critic_model or "claude-haiku-4-5-20251001",
                    )
                    if crit.decision == "skip":
                        logger.info(
                            "[%s] preview critic: skip for %s (reason=%s)",
                            job_id, chapter_name, crit.decision_reason,
                        )
                        write_text_atomic(
                            polish_xhtml_path,
                            translated_bytes.decode("utf-8", errors="replace"),
                        )
                        polish_xhtml_path = None  # signal: use translated
                    else:
                        critic_feedback_text = render_critic_feedback(crit)
                        critic_issues_list = crit.issues
                except Exception as exc:
                    logger.warning(
                        "[%s] preview critic failed (%s) — polishing anyway", job_id, exc,
                    )

            if polish_xhtml_path is not None and not polish_xhtml_path.exists():
                try:
                    _usage_log_ctx.set((paths.root, f"{chapter_id}_polish"))
                    polished_out, _ = await polish_chapter_blocks(
                        xhtml_bytes=translated_bytes,
                        target_language=target_language,
                        intensity=polish_intensity,
                        model=_eff_polish_model,
                        glossary=glossary,
                        custom_instructions=polish_custom_instructions,
                        source_xhtml_bytes=chapter_content,
                        critic_feedback=critic_feedback_text,
                        temperature=polish_temperature,
                        critic_issues=critic_issues_list,
                        max_blocks_per_batch=20,
                    )
                    write_text_atomic(polish_xhtml_path, polished_out)
                except Exception as exc:
                    logger.warning(
                        "[%s] preview polish failed (%s) — falling back to translated",
                        job_id, exc,
                    )
                    write_text_atomic(
                        polish_xhtml_path,
                        translated_bytes.decode("utf-8", errors="replace"),
                    )

    # ── Mini-EPUB build (pruned spine) ──────────────────────────────────────
    await runner.set_state(job_id, phase="rebuilding_epub",
                           phase_label="Building preview EPUB…")

    # Determine which XHTML to use for the chapter (polish > translate)
    final_chapter_bytes: bytes
    if polish_xhtml_path and polish_xhtml_path.exists():
        final_chapter_bytes = polish_xhtml_path.read_bytes()
    else:
        final_chapter_bytes = xhtml_path.read_bytes()

    book = safe_read_epub(paths.source)

    # Prune spine: keep only the selected chapter
    original_spine = list(book.spine)
    new_spine = [(iid, props) for iid, props in original_spine if iid == chapter_id]
    book.spine = new_spine

    # Prune the TOC to match (F12d). The spine pruning above left book.toc
    # holding the WHOLE book's entries, and translate_book_toc below is a paid
    # call over everything it finds — a one-chapter preview was billing for a
    # 400-entry table of contents, and shipping a mini-EPUB whose TOC listed
    # 399 chapters that are not in it.
    _preview_href = None
    for _it in documents(book):
        if _it.get_id() == chapter_id:
            _preview_href = _it.get_name()
            break
    if _preview_href:
        book.toc = prune_toc_to_href(book.toc, _preview_href)

    # Swap in the translated/polished content
    if bilingual_mode and not book.get_item_with_href("libyx-bilingual.css"):
        book.add_item(make_bilingual_css_item())
    for item in documents(book):
        if item.get_id() == chapter_id:
            if bilingual_mode:
                source_bytes = item.get_content()
                bilingual_bytes = apply_bilingual_expansion(
                    source_bytes, final_chapter_bytes, order=bilingual_order,
                    css_href=css_href_for_chapter(item.get_name()),
                )
                item.set_content(bilingual_bytes)
            else:
                item.set_content(final_chapter_bytes)

    # Build run stats + inject preview colophon
    _agg = current_aggregator()
    _usage = _agg.snapshot() if _agg is not None else None
    translate_stats = _build_run_stats(
        await runner.get_state(job_id), kind="translate",
        usage_by_model=_usage,
    )
    translate_stats["total_chapters"] = 1
    translate_stats["translatable_chapters"] = 1

    # Split total cost into one-time (glossary + voice) vs per-chapter
    # (translation + optional polish).  The pre-translate snapshot holds
    # exactly the API calls made BEFORE the translation phase started, i.e.
    # the glossary passes.  The per-chapter part = total − one-time.
    from app.pricing import compute_cost_usd as _compute_cost_usd
    _one_time_cost_usd = (
        _compute_cost_usd(_pre_translate_snap, mode="standard")
        if _pre_translate_snap else 0.0
    )
    # Propagate the unpriced sentinel rather than fabricating a figure:
    # subtracting a priced glossary cost from an unpriceable total would write
    # a NEGATIVE translation_cost_usd (reachable when the glossary runs on a
    # priced model and the translation on an unpriced one). The preview panel
    # already hides itself when cost_usd is null, so None is the consistent value.
    _total_cost_usd = translate_stats.get("cost_usd")
    if _total_cost_usd is None:
        _one_time_cost_usd = None
        _translation_cost_usd = None
    else:
        _translation_cost_usd = float(_total_cost_usd) - _one_time_cost_usd

    def _round4(value: float | None) -> float | None:
        """round(v, 4), passing an unpriced None through untouched."""
        return None if value is None else round(value, 4)

    active_toggles: list[str] = []
    if enable_glossary:
        active_toggles.append("glossary")
    if enable_voice_analysis:
        active_toggles.append("voice analysis")
    if enable_polish:
        active_toggles.append("polish")

    preview_info_dict = {
        "chapter_name": chapter_name,
        "selection_reason": selection_reason,
        "word_count": word_count,
        "toggles": active_toggles,
    }

    meta = enrich_meta_if_needed(paths)
    _try_inject_colophon(
        book,
        paths=paths,
        target_language=target_language,
        translate_stats=translate_stats,
        polish_stats=None,
        preview_info=preview_info_dict,
    )
    await translate_book_toc(book, target_language, model, glossary,
                             cache_path=paths.toc_titles)
    paths.preview_root.mkdir(parents=True, exist_ok=True)
    epub_safe_write(book, paths.preview_epub, target_language=target_language)

    # ebooklib's write_epub() strips <head> children — restore them so
    # the downloadable preview EPUB retains the source's typography.
    reinject_heads_in_output_epub(
        paths.preview_epub,
        paths.source,
        extra_css_hrefs=["libyx-bilingual.css"] if bilingual_mode else [],
    )

    # Save preview summary (written to preview_root, not the canonical
    # production_summary.json which belongs to the real translate run)
    preview_summary = {
        **translate_stats,
        "preview_chapter_name": chapter_name,
        "preview_chapter_sid": sid,
        "preview_selection_reason": selection_reason,
        "preview_word_count": word_count,
        "preview_chapter_tokens": preview_chapter_tokens,
        "preview_toggles": active_toggles,
        "glossary_mode": glossary_mode_label,
        "total_book_words": total_book_words,
        "total_book_tokens": total_book_tokens,
        # Cost split for accurate full-book extrapolation (D-106):
        # only the per-chapter cost should be multiplied by the scale factor;
        # one-time costs (glossary, voice analysis) are added back at 1×.
        "one_time_cost_usd": _round4(_one_time_cost_usd),
        "translation_cost_usd": _round4(_translation_cost_usd),
    }
    try:
        write_text_atomic(
            paths.preview_summary,
            json.dumps(preview_summary, ensure_ascii=False, indent=2),
        )
    except Exception as exc:
        logger.warning("[%s] preview: could not write preview_summary (%s)", job_id, exc)

    await runner.set_state(
        job_id,
        status="complete", phase="done", **_usage_snapshot_kwargs(),
        phase_label="Preview ready",
        output_path=str(paths.preview_epub),
        glossary_mode=glossary_mode_label,
    )
    logger.info("[%s] preview complete: %s", job_id, paths.preview_epub)
    return {
        "epub_id": epub_id,
        "output_path": str(paths.preview_epub),
        "chapter_name": chapter_name,
        "chapter_sid": sid,
        "selection_reason": selection_reason,
        "word_count": word_count,
        "preview_chapter_tokens": preview_chapter_tokens,
        "total_book_words": total_book_words,
        "total_book_tokens": total_book_tokens,
        "one_time_cost_usd": _round4(_one_time_cost_usd),
        "translation_cost_usd": _round4(_translation_cost_usd),
    }


async def polish_preview_job(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    target_language: str,
    model: str,
    *,
    intensity: str = "standard",
    custom_instructions: str = "",
    polish_temperature: float = 1.0,
    word_threshold: int = 1500,
) -> dict:
    """Polish one representative already-translated chapter for a before/after
    preview.  The user has a completed translation and wants to judge whether
    polish is worth the full-book cost.

    Reads the existing translation (paths.chapters/) + glossary (paths.glossary),
    picks one real chapter (skips front/back-matter via select_preview_chapter),
    polishes it, and writes BOTH the pre-polish (translated) and post-polish text
    under {epub_id}/polish_preview/ for the two-column comparison view.

    No critic pass — a default polish job does not run the critic either (it is
    gated on "Add translation notes"), so this is an honest sample of the polish
    the user will actually get, without the extra critic latency/spend.

    job_kind="polish_preview": a scratch run on top of a real, already-"Done"
    book.  list_library ignores this kind so the book keeps its translated
    status (see db.rs).

    Always realtime.  Fails fast if any job is already running for this epub_id.
    """
    _ensure_litellm()
    _install_usage_aggregator()

    paths = book_paths(epub_id)
    if not paths.source.exists():
        await runner.set_state(job_id, status="failed",
                               **_err(f"Source EPUB missing: {paths.source}", "error.sourceEpubMissing", path=str(paths.source)))
        raise RuntimeError(f"Source EPUB missing: {paths.source}")
    if not paths.chapters.exists() or not any(paths.chapters.glob("*.xhtml")):
        await runner.set_state(job_id, status="failed",
                               **_err("No translated chapters — polish preview requires "
                                      "a completed translation",
                                      "error.polishPreviewNeedsTranslation"))
        raise RuntimeError("No translated chapters available")

    # Concurrency block (D-056 §F): reject if any OTHER job is already running
    # for this epub_id. `!= job_id` for the same reason as the preview job
    # above — the handler claims the slot before scheduling this task (F11).
    blocking_job = await runner.get_running_job_for_epub(epub_id)
    if blocking_job and blocking_job != job_id:
        msg = (
            f"Cannot start polish preview: job {blocking_job} is already running "
            f"for epub_id={epub_id}. Cancel the active job first."
        )
        await runner.set_state(job_id, status="failed", error=msg)
        raise RuntimeError(msg)

    target_language = (
        (target_language or "").strip()
        or resolve_polish_target_language(paths, "")
    )
    if not target_language:
        msg = (
            "Libyx cannot tell which language this book was translated into — "
            "its record is missing and the filename does not say. Choose the "
            "language in the polish panel and run it again."
        )
        await runner.set_state(job_id, status="failed", error=msg)
        raise RuntimeError(msg)

    # Pre-flight, custom endpoints only (D-258). This is the button the
    # local-model warning points at — "polish one chapter first and compare it"
    # — so it is the first thing a new endpoint runs, and the most likely moment
    # for the server to simply not be up. Without this, connection-refused reads
    # as retryable and the one-chapter preview burns the full 10/30/60 s backoff
    # looking hung. Built-in models are deliberately NOT probed here: they are
    # covered at the full-run entry points, and a live probe on every one-chapter
    # preview would be a request the user did not ask for.
    if is_custom_model(model):
        try:
            await assert_models_live([(model, CUSTOM_PROVIDER)], want_batch=False)
        except ModelUnavailableError as exc:
            await runner.set_state(job_id, status="failed", error=str(exc))
            raise

    _submitted_at = time.time()
    await runner.set_state(
        job_id,
        status="running", phase="reading_epub",
        phase_label="Loading translated chapters…",
        epub_id=epub_id, target_language=target_language, model=model,
        intensity=intensity, job_kind="polish_preview",
        mode="polish-source-aware",
        submitted_at=_submitted_at,
    )

    # ── Walk source spine → pair each chapter with its translated bytes ─────
    book = safe_read_epub(paths.source)
    nav_order = {item_id: pos for pos, (item_id, _) in enumerate(book.spine)}
    landmarks_map = read_nav_landmarks(book)
    doc_items: list[tuple[str, str, bytes]] = []
    source_by_chapter_id: dict[str, bytes] = {}
    for item in sorted(
        documents(book),
        key=lambda it: nav_order.get(it.get_id(), 999),
    ):
        chapter_id = item.get_id()
        translated_path = _resolve_translated_chapter_path(paths.chapters, chapter_id)
        if translated_path is None:
            continue
        doc_items.append((chapter_id, item.get_name(), translated_path.read_bytes()))
        source_by_chapter_id[chapter_id] = item.get_content()
    del book

    if not doc_items:
        await runner.set_state(job_id, status="failed",
                               **_err("No translatable chapters found on disk", "error.noChaptersToPolish"))
        raise RuntimeError("No translatable chapters")

    # Select one chapter — same policy as translate preview (first real
    # chapter over the word threshold, else the longest). Word counts are
    # measured on the translated text, which is what the user will see.
    try:
        (chapter_id, chapter_name, translated_bytes), selection_reason, word_count = (
            select_preview_chapter(doc_items, landmarks_map, word_threshold=word_threshold)
        )
    except ValueError as exc:
        await runner.set_state(job_id, status="failed", error=str(exc))
        raise

    # Full-book metric for cost extrapolation (only translatable chapters).
    _TOKS_PER_CHAR = 0.33
    _tb_words = 0
    _tb_chars = 0
    for _iid, _iname, _ib in doc_items:
        if chapter_is_non_translatable(
            _ib, landmark_type=landmarks_map.get(_iid), filename=_iname,
        )[0]:
            continue
        _w, _c = _measure_xhtml(_ib)
        _tb_words += _w
        _tb_chars += _c
    total_book_words = _tb_words
    total_book_tokens = round(_tb_chars * _TOKS_PER_CHAR)
    _, _ch_chars = _measure_xhtml(translated_bytes)
    preview_chapter_tokens = round(_ch_chars * _TOKS_PER_CHAR)

    source_bytes = source_by_chapter_id.get(chapter_id)
    del doc_items, source_by_chapter_id

    sid = safe_id(chapter_id)
    logger.info(
        "[%s] polish preview: selected chapter %s (%d words, reason=%s)",
        job_id, chapter_name, word_count, selection_reason,
    )
    await runner.set_state(
        job_id,
        phase_label=f"Polishing preview: {chapter_name}",
        phase_label_key="phase.polishingPreview",
        phase_label_params={"chapter": chapter_name},
        preview_chapter_name=chapter_name,
        preview_chapter_id=chapter_id,
        preview_selection_reason=selection_reason,
        preview_word_count=word_count,
    )

    # Save the pre-polish translated chapter for the "before" column.
    paths.polish_preview_root.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(paths.polish_preview_translated, translated_bytes)

    glossary = existing_valid_glossary(paths)

    # ── Polish the single chapter (no critic — mirrors default polish) ──────
    await runner.set_state(job_id, phase="polishing",
                           phase_label=f"Polishing {chapter_name}…",
                           phase_label_key="phase.polishingNamed",
                           phase_label_params={"chapter": chapter_name})
    polished_path = paths.polish_preview_root / f"{sid}.xhtml"
    try:
        _usage_log_ctx.set((paths.root, f"{chapter_id}_polish_preview"))
        polished_out, _changes = await polish_chapter_blocks(
            xhtml_bytes=translated_bytes,
            target_language=target_language,
            intensity=intensity,
            model=model,
            glossary=glossary,
            custom_instructions=custom_instructions,
            source_xhtml_bytes=source_bytes,
            critic_feedback=None,
            temperature=polish_temperature,
            critic_issues=None,
            max_blocks_per_batch=20,
        )
        write_text_atomic(polished_path, polished_out)
    except Exception as exc:
        await runner.set_state(job_id, status="failed", error=str(exc),
                               error_traceback=traceback.format_exc())
        raise

    # ── Cost: the whole preview spend is per-chapter polish (no one-time) ───
    _agg = current_aggregator()
    _usage = _agg.snapshot() if _agg is not None else {}
    from app.pricing import compute_cost_usd as _compute_cost_usd
    _polish_cost_usd = _compute_cost_usd(_usage, mode="standard") if _usage else 0.0

    summary = {
        "preview_chapter_name": chapter_name,
        "preview_chapter_sid": sid,
        "preview_selection_reason": selection_reason,
        "preview_word_count": word_count,
        "preview_chapter_tokens": preview_chapter_tokens,
        "total_book_words": total_book_words,
        "total_book_tokens": total_book_tokens,
        "cost_usd": round(_polish_cost_usd, 4),
        # Polish has no one-time (glossary/voice) leg — the full extrapolation
        # is the per-chapter polish cost scaled by book/chapter ratio. Set the
        # split fields so the shared cost panel (D-106) scales correctly:
        # one-time = 0, per-chapter = full cost.
        "one_time_cost_usd": 0.0,
        "translation_cost_usd": round(_polish_cost_usd, 4),
        "usage_by_model": _usage,
    }
    try:
        write_text_atomic(
            paths.polish_preview_summary,
            json.dumps(summary, ensure_ascii=False, indent=2),
        )
    except Exception as exc:
        logger.warning("[%s] polish preview: could not write summary (%s)", job_id, exc)

    await runner.set_state(
        job_id,
        status="complete", phase="done", **_usage_snapshot_kwargs(),
        phase_label="Polish preview ready",
    )
    logger.info("[%s] polish preview complete: %s", job_id, polished_path)
    return {
        "epub_id": epub_id,
        "chapter_name": chapter_name,
        "chapter_sid": sid,
        "selection_reason": selection_reason,
        "word_count": word_count,
        "cost_usd": round(_polish_cost_usd, 4),
    }


async def discard_orphaned_preview_dirs(runner: "JobRunner") -> int:
    """Delete preview/ subdirs where no active job is running for that epub_id.

    Called at sidecar startup after runner.start() has already marked all
    previously-running jobs as 'interrupted'.  At that point every
    get_running_job_for_epub() call returns None, so all preview dirs are
    cleaned up from the previous session.  Returns the number removed.
    """
    import shutil
    from app.paths import work_dir

    removed = 0
    wd = work_dir()
    if not wd.exists():
        return 0
    for epub_dir in wd.iterdir():
        if not epub_dir.is_dir():
            continue
        preview_dir = epub_dir / "preview"
        if not preview_dir.exists():
            continue
        epub_id = epub_dir.name
        if await runner.get_running_job_for_epub(epub_id) is None:
            shutil.rmtree(preview_dir, ignore_errors=True)
            removed += 1
    return removed


async def polish_book_job_source_aware(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    target_language: str,
    intensity: str,
    model: str,
    custom_instructions: str = "",
    bilingual_mode: bool = False,
    bilingual_order: str = "translation_first",
    critic_model: str | None = None,
    critic_disable: bool | None = None,
    force_fresh: bool = False,
    temperature: float = 1.0,
    include_colophon: bool = False,
    critic_guidance_only: bool = False,
    include_analysis: bool = False,
    chapter_concurrency: int | None = None,
) -> dict:
    """Polish an Epyx-translated book using its source-language original
    as reference (Step 2). Runs in the same work-dir as the translate job:

      paths.source              → English (or other source) original
      paths.chapters/*.xhtml    → translated chapters (the polish input)
      paths.glossary            → translate-pass glossary (richer than the
                                  fast-extracted freeze list — voice
                                  profile, character voices, etc.)

    Per-chapter failure keeps the draft and stamps `{sid}.failed.json` so the
    resume re-polishes it; cancel between chapters; resume on existing
    polish_chapters/ files.
    """
    _install_usage_aggregator()
    # Populate _FATAL_TRANSLATION_ERRORS before the chapter loop. Without
    # this the tuple is the empty tuple `()`, `except ():` matches nothing,
    # and F4's fatal re-raise is unreachable on a fresh sidecar — translate
    # only gets away with the same clause because translate_book_job calls
    # this first.
    _ensure_litellm()

    paths = book_paths(epub_id)
    if not paths.source.exists():
        await runner.set_state(job_id, status="failed",
                               **_err(f"Source EPUB missing: {paths.source}", "error.sourceEpubMissing", path=str(paths.source)))
        raise RuntimeError(f"Source EPUB missing: {paths.source}")
    if not paths.chapters.exists() or not any(paths.chapters.glob("*.xhtml")):
        await runner.set_state(job_id, status="failed",
                               **_err("No translated chapters in chapters/ — "
                                      "source-aware polish requires a completed translation",
                                      "error.polishNeedsTranslation"))
        raise RuntimeError("No translated chapters available")
    # NO glossary gate. A book translated with Auto-glossary off has no
    # glossary.json at all, and that is a configuration the app recommends — the
    # glossary help says to switch it off for a memoir or an essay collection.
    # Refusing to polish those books made the recommendation self-defeating, and
    # the refusal was never load-bearing: `_format_glossary_freeze_list` has
    # always had a no-glossary branch ("render proper nouns consistently"), and
    # the warning eight lines below was written for exactly this case and could
    # never fire while this gate stood in front of it. What polish genuinely
    # requires is the translation, which is checked above.

    # Realtime polish on a custom endpoint was refused here until D-258. The
    # exclusion came from the feature's original scoping ("realtime translate
    # only"), not from a measurement, and the mechanics never justified it:
    # polish and translate go through the SAME wire helper
    # (translator._post_blocks_to_llm), with no response_format and no
    # structured-output requirement, so this pass asks strictly less of an
    # unknown server than the glossary pass that already runs on one. What the
    # user keeps either way is the safety net that matters here: polish writes
    # polish_output.epub alongside output.epub and never over it, so a bad run
    # costs money, not the translation. Batch polish stays blocked (below, and
    # in polish_book_batch_job) — that is a provider-side discount the endpoint
    # genuinely cannot offer. See docs/POLISH_CUSTOM_ENDPOINT_INVESTIGATION.md.

    # Pre-flight model liveness (D-120) — realtime polish. Same guard as the
    # realtime translate path: a retired id fails fast with "try instead" rather
    # than per-chapter mid-run. Fail-open on inconclusive; skipped off-registry.
    # The custom branch mirrors preview_chapter_job: find_model() returns None
    # for a custom id, so without it a stopped local server would surface as a
    # job that looks hung (connection-refused reads as retryable, so every call
    # burns the full 10/30/60 s backoff) instead of naming the address.
    _model_def = find_model(model)
    _pf: list[tuple[str, str]] = []
    if _model_def is not None:
        _pf = [(model, _model_def.provider)]
    elif is_custom_model(model):
        _pf = [(model, CUSTOM_PROVIDER)]
    if _pf:
        try:
            await assert_models_live(_pf, want_batch=False)
        except ModelUnavailableError as exc:
            await runner.set_state(job_id, status="failed", error=str(exc))
            raise

    # Polish runs in the language the book was translated INTO. The UI sends an
    # explicit, user-editable choice; trust it (falling back to the book's own
    # record only when absent) and persist it so it is remembered next time and
    # used consistently by the prompt, colophon, and polished-output naming.
    target_language = (target_language or "").strip() or resolve_polish_target_language(paths, "")
    if not target_language:
        # Never persist a language nobody chose: this write becomes the book's
        # own answer, and every later pass agrees with it.
        msg = (
            "Libyx cannot tell which language this book was translated into — "
            "its record is missing and the filename does not say. Choose the "
            "language in the polish panel and run it again."
        )
        await runner.set_state(job_id, status="failed", error=msg)
        raise RuntimeError(msg)
    persist_book_target_language(paths, target_language)

    # Drop any prompt record from a previous run so the panel shows "preparing…"
    # until this run records its own (guarded again by job_id in the UI).
    from app.prompt_record import clear_polish_prompt_record
    clear_polish_prompt_record(paths)

    _submitted_at = time.time()
    await runner.set_state(
        job_id,
        status="running", phase="reading_epub",
        phase_label="Reading book…",
        epub_id=epub_id, target_language=target_language, model=model,
        intensity=intensity, mode="polish-source-aware", glossary_mode="reused",
        # submitted_at is what _build_run_stats reads to compute the colophon's
        # "Polering körtid" (finished_at - started_at). Without this set,
        # the colophon shows "—" because both fallbacks (submitted_at,
        # started_at) are absent. Same time.time() epoch float that the
        # batch path uses, so _build_run_stats works without a code change.
        submitted_at=_submitted_at,
    )

    # ─── Load existing translate glossary (no Pass 0 freeze list build) ──
    glossary_dict = await _polish_prompt_glossary(runner, job_id, paths)

    # ─── Walk the source EPUB to get spine order + per-chapter source bytes,
    # then for each chapter pull the translated XHTML from disk. Untranslated
    # chapters (rare for completed translate jobs) are skipped — polishing
    # English text against an English source would be a category error.
    await runner.set_state(job_id, phase="reading_epub",
                           phase_label="Loading translated chapters…")

    book = safe_read_epub(paths.source)
    nav_order = {item_id: pos for pos, (item_id, _) in enumerate(book.spine)}
    # Lager 1 of chapter classification (see app.epub.read_nav_landmarks).
    # Built from SOURCE EPUB; polish loop forwards it via the
    # _run_polish_chapter_loop_and_build signature so chapters
    # publisher-classified as non-translatable (index, endnotes, ...)
    # bypass the polish LLM call.
    landmarks_map = read_nav_landmarks(book)
    # The book's own names for its chapters. A polish run has never published
    # them, so the grid's tooltips and every surface that wants a chapter's
    # name have been falling back to its position. Built here because this is
    # where the source EPUB is already open.
    toc_map = _build_toc_title_map(book)
    doc_items: list[tuple[str, str, bytes]] = []
    chapter_labels: list[str] = []
    source_by_chapter_id: dict[str, bytes] = {}
    for item in sorted(
        documents(book),
        key=lambda it: nav_order.get(it.get_id(), 999),
    ):
        chapter_id = item.get_id()
        chapter_name = item.get_name()
        source_xhtml_bytes = item.get_content()
        translated_path = _resolve_translated_chapter_path(paths.chapters, chapter_id)
        if translated_path is None:
            logger.warning(
                "[%s] No translated chapter for %s — skipping",
                job_id, chapter_id,
            )
            continue
        translated_bytes = translated_path.read_bytes()
        doc_items.append((chapter_id, chapter_name, translated_bytes))
        # Appended in the SAME branch that appends doc_items, on purpose. A
        # label list built by a separate pass over the spine would not skip
        # what the `continue` above skips, so from the first chapter with no
        # translation onward every label would name a different chapter than
        # the one it sits against.
        chapter_labels.append(toc_map.get(chapter_name) or chapter_id)
        source_by_chapter_id[chapter_id] = source_xhtml_bytes

    if not doc_items:
        await runner.set_state(job_id, status="failed",
                               **_err("No translatable chapters found", "error.noChaptersToPolish"))
        raise RuntimeError("No translatable chapters")

    # Record the exact polish system prompt for the in-app "Show the prompt"
    # panel. Stable steering only (no per-chapter source text / critic
    # feedback). Best-effort; never blocks the polish loop.
    from app.prompt_record import write_polish_prompt_record
    write_polish_prompt_record(
        paths,
        job_id=job_id,
        mode="realtime",
        provider=None,
        model=model,
        target_language=target_language,
        intensity=intensity,
        glossary=glossary_dict,
        custom_instructions=custom_instructions,
    )

    return await _run_polish_chapter_loop_and_build(
        runner=runner, job_id=job_id, epub_id=epub_id,
        target_language=target_language, intensity=intensity, model=model,
        custom_instructions=custom_instructions,
        glossary_dict=glossary_dict,
        doc_items=doc_items,
        chapter_labels=chapter_labels,
        source_by_chapter_id=source_by_chapter_id,
        structural_source_path=paths.source,
        landmarks_map=landmarks_map,
        submitted_at=_submitted_at,
        bilingual_mode=bilingual_mode,
        bilingual_order=bilingual_order,
        source_language=book.language or "",
        critic_model=critic_model,
        critic_disable=critic_disable,
        force_fresh=force_fresh,
        temperature=temperature,
        include_colophon=include_colophon,
        critic_guidance_only=critic_guidance_only,
        include_analysis=include_analysis,
        chapter_concurrency=chapter_concurrency,
    )


# ---------- Polish (batch): submit ------------------------------------------
#
# Mirrors translate_book_batch_job in shape: submit returns immediately;
# poll_batch_jobs detects completion via the shared batch metadata
# (SQLite + disk mirror) and dispatches finalize_polish_batch_job.
# `kind: "polish"` in the metadata steers the poller to the right finalize.

# Polish-batch sub-batch block-count cap. The default 64 (_MAX_BLOCKS_PER_BATCH)
# was the *sole* output bound pre-D-146; the char budget (_sub_batch_char_budget)
# now bounds output, leaving the count cap a legacy limit that over-splits
# block-dense books. Excess splitting only costs money when the run-stable
# system prefix (task + voice + glossary, ~12.6k tok) isn't cached cheaply — and
# only Anthropic caches it reliably in batch (~90%, explicit cache_control + 1h
# TTL spanning the batch window). Every other provider caches the batch prefix
# poorly or not at all — measured on real runs: Mistral 0-30% (no mechanism
# wired; SDK 1.5.0 exposes none), Gemini 0% (implicit caching never fired in
# batch), OpenAI ~35% (padded auto-cache, but batch ordering/TTL limits hits).
# So on every non-Anthropic provider the prefix is re-billed near-full price on
# EVERY sub-batch call; on a block-dense book that dominates the bill
# (Casework/Mistral: 17 chapters → 254 calls, prefix ≈ 68% of input tokens).
# Raise the cap for them so the char budget binds instead, letting far more
# blocks share one prefix. Output stays safe on any provider: polish output≈input
# (no translate expansion), so the char budget sits at ~36% of the output-token
# cap (~2x headroom). Anthropic keeps the conservative 64 — its prefix is already
# cheap, so no cost upside to justify the larger-batch block-drop risk.
#
# TRANSLATE NOW SHARES THIS (session 221, D-313). The sentence that used to end
# this comment deferred the translate half — *"its smaller ~2.9k prefix also
# repeats per call … tracked separately (translate follow-up)"* — and its premise
# expired. "~2.9k" is from session 145; the term pass became unconditional
# (D-285) and the render cap went 40 → 120 → 400 (D-279/D-285), so D-290
# measured translate's prefix at ~19 700 chars, roughly 5k tokens.
#
# The other half of that deferral — "its char budget is calibrated to the
# truncation edge (output expands), so enlarging it is riskier" — was answered by
# measuring rather than by argument. Raising the BLOCK cap cannot reach the
# truncation edge, because `_split_marked_text` applies both bounds and the char
# budget is untouched. Replayed over all 90 library books
# (scripts/measure_sub_batch_split.py): 4 204 sub-batches → 3 045, **0** of them
# above the char budget, largest anywhere 79 986 chars against an 80 000 budget.
# It also self-limits where it should — gpt-4.1 (budget 40 960) moves 68 → 64 and
# gemini-3-pro (20 480) not at all, because their char budget already binds.
#
# **THAT LAST SENTENCE IS WRONG ABOUT GEMINI (found 2026-08-09, D-342).**
# `gemini/gemini-3-pro-preview` was retired and repointed in D-119; it is not in
# `_BATCH_MAX_TOKENS_BY_MODEL`, so the replay measured it at the 16 384 fallback
# — 16 384 x 1.25 = the 20 480 quoted above. Every Gemini id a user can actually
# select carries 64 000, i.e. an 80 000-char budget, the same as Mistral. On the
# book that failed, gemini-3.1-pro splits identically to the Mistral run that
# returned nothing: 20 requests, largest 79 927, eight over 50 000. So Gemini was
# never measured as safe here — a retired model was.
#
# Empirical derivation + per-provider cache rates:
# docs/POLISH_COST_CALIBRATION_INVESTIGATION.md (D-173),
# docs/PREFIX_REBILLING_INVESTIGATION.md (D-313).
_UNCACHED_MAX_BLOCKS = 256

# Polish only, and lower (D-361). D-360 measured drift by request size and
# deliberately did NOT pin a cap, because no cap between 10 and 61 blocks was
# distinguishable from any other — the corpus had nothing above 61 to compare
# against. It does now. Re-derived from the raw batch responses over the
# SINGLE-REQUEST chapters only, where request size IS the chapter's block count
# and a drift segment can belong to no other request:
#
#     1-99 blocks    0 drifted of 613
#     100-149        1 of 8
#     150+           1 of 2
#
# Both are real books: a 114-block chapter (56349b0e7c2d) and the 154-block
# chapter that shipped 8 lost and 4 duplicated paragraphs to a reader
# (d07e78190667). 96 sits below both with margin, inside the 0-of-613 band.
#
# **Polish only, because polish is all that was measured.** The constant above
# is shared with translate since D-313, and translate's largest real request is
# 118 blocks — inside the band this number would chop. Nothing here says
# translate is safe at 118; it says nobody has looked. Measure that separately
# before touching the shared number.
#
# The cost is small because the cap only binds where the char budget does not,
# i.e. on short-block dialogue-dense chapters — which is exactly the geometry
# that drifted. Replayed over the library's 961 polished chapters, 256 -> 96
# moves 1 861 requests to 2 012, +8.1 %. At the measured median prefix
# (2 230 tok) that is well under a cent per book; even at the ~12.6k figure
# quoted above it is a few cents. Reverting all the way to 64 would cost +21 %
# (2 250 requests) and nothing in the data distinguishes 64 from 96.
#
# Prevention, not detection: `realign_polished_blocks` repairs a renumbered
# response, but the repair is not free — the merge seam has no source at all
# and both seams go to the rescue loop. Keep both.
_POLISH_UNCACHED_MAX_BLOCKS = 96


def _provider_caches_batch_prefix(model: str) -> bool:
    """True when this provider serves the batch system prefix from cache.

    ONE owner for a question two batch paths ask. They were about to hold two
    copies of the same provider list, which is the shape D-240 found drifting in
    five places — and the list is already known to be going stale: the corpus now
    shows Gemini batch at 0.95x cache-read against D-173's measured 0 %
    (docs/PREFIX_REBILLING_INVESTIGATION.md CC-3). When that is re-measured from
    raw usage dicts rather than a ratio, it is one edit here rather than two.
    """
    return "claude" in (model or "")


# Per-chapter block-cap overrides learned from a detected renumbering, keyed by
# chapter_id. Lives in the book directory because it describes THIS book's
# chapters, and survives across runs so a re-polish does not repeat the mistake.
#
# TWO SHAPES, and the loader reads both. The original file was `{chapter_id:
# cap}` — the cap alone, which is all the submitter needs. It is now
# `{chapter_id: {cap, chapter, blocks, halvings, at}}`, because the file is also
# the only record that a provider renumbered its response on this book, and a
# bare integer cannot be shown to anyone: `chapter_id` is an EPUB document id,
# not a name a reader recognises, and "when" and "how many times" are not in
# there at all. Books polished before this change keep the old shape on disk and
# are never rewritten, so the loader has to accept an int forever.
_POLISH_CAP_OVERRIDES = "polish_block_caps.json"
# A halved cap stops here. Below this the prefix is re-billed for almost nothing
# and the request stops resembling a chapter at all.
_POLISH_CAP_FLOOR = 8


def _load_polish_cap_records(
    paths: "BookPaths | None",
) -> dict[str, dict[str, Any]]:
    """Every recorded halving for this book, normalised to the record shape.

    ONE parser for both on-disk shapes (see _POLISH_CAP_OVERRIDES): a legacy
    bare int becomes `{"cap": n}` with no other fields, which is honest — those
    facts were never recorded and must not be invented. Missing file, unreadable
    file and junk contents all mean "nothing recorded"; an entry whose cap is
    unusable is dropped rather than defaulted, because a wrong cap is worse than
    no cap. This must never be able to fail a polish.
    """
    if paths is None:
        return {}
    try:
        raw = json.loads(
            (paths.root / _POLISH_CAP_OVERRIDES).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in raw.items():
        if isinstance(v, bool):
            # bool is an int subclass; a True cap is junk, not a cap of 1.
            continue
        if isinstance(v, (int, float)):
            rec: dict[str, Any] = {"cap": v}
        elif isinstance(v, dict):
            rec = dict(v)
        else:
            continue
        cap = rec.get("cap")
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or cap < 1:
            continue
        rec["cap"] = int(cap)
        out[str(k)] = rec
    return out


def _load_polish_cap_overrides(paths: "BookPaths | None") -> dict[str, int]:
    """Per-chapter caps recorded by an earlier run's renumbering — the
    submitter's view, which is the cap and nothing else."""
    return {k: rec["cap"] for k, rec in _load_polish_cap_records(paths).items()}


def record_polish_cap_halving(
    paths: "BookPaths", chapter_id: str, blocks_in_request: int,
    *, chapter_name: str | None = None,
) -> int | None:
    """Halve this chapter's block cap after a renumbered response, and persist
    it so the next submit for this book uses the lower value.

    Why this and not a fixed global cap: 0 of 1 804 polish requests below 50
    blocks drifted, against 12 of 414 at 50+ — but every candidate cap from 10
    to 61 has zero drifted requests beneath it, so the data cannot discriminate
    inside that range (docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md §7.1). A fixed
    cap would be a guess inside [10, 61] that re-bills the system prefix on
    every book forever; halving on demand costs nothing until something goes
    wrong and produces the measurement series that would actually separate 40
    from 60.

    `chapter_name` is the display name the caller already has. It is stored
    rather than looked up later because the only other place it could come from
    is the spine, and a re-polish that resplit the book would resolve the id to
    a different chapter — the name has to be captured when the event happened.

    Returns the new cap, or None if it could not be written (never raises —
    losing the hint is not worth failing a job over).
    """
    target = max(_POLISH_CAP_FLOOR, max(1, blocks_in_request) // 2)
    try:
        current = _load_polish_cap_records(paths)
        prev = current.get(chapter_id)
        # The ratchet: a later, larger request must not raise a cap an earlier
        # failure lowered. The halving count still rises — a chapter that
        # renumbered twice at the floor did renumber twice, and that is the
        # measurement series this file exists to produce.
        halvings = int(prev.get("halvings", 1)) + 1 if prev else 1
        held = prev is not None and prev["cap"] <= target
        if held:
            prev["halvings"] = halvings
            prev["blocks"] = blocks_in_request
            prev["at"] = time.time()
            if chapter_name:
                prev["chapter"] = chapter_name
            target = prev["cap"]
        else:
            current[chapter_id] = {
                "cap": target,
                "chapter": chapter_name or chapter_id,
                "blocks": blocks_in_request,
                "halvings": halvings,
                "at": time.time(),
            }
        write_text_atomic(
            paths.root / _POLISH_CAP_OVERRIDES,
            json.dumps(current, ensure_ascii=False, indent=2, sort_keys=True),
        )
    except Exception as exc:  # noqa: BLE001 — advisory hint, never fatal
        logger.warning(
            "Could not record a polish block-cap halving for %s: %s",
            chapter_id, exc,
        )
        return None
    # Two different events, and the log has to say which. "Halved" was written
    # when the ratchet returned early and never reached here; it now does, so an
    # unchanged cap would otherwise be logged as a fresh halving and inflate the
    # very series this file exists to produce.
    logger.warning(
        "Polish block cap for chapter %s %s after a renumbered response of "
        "%d block(s) — renumbering #%d on this chapter; the next submit for "
        "this book will use it",
        chapter_id,
        f"held at {target}" if held else f"halved to {target}",
        blocks_in_request, halvings,
    )
    return target


def _polish_sub_batch_max_blocks(
    model: str,
    *,
    paths: "BookPaths | None" = None,
    chapter_id: str | None = None,
) -> int:
    """Block-count cap for polish-batch sub-batch splitting (paired with the
    char budget). Anthropic caches the per-call system prefix reliably in batch,
    so it keeps the conservative _MAX_BLOCKS_PER_BATCH; every other provider
    caches it poorly/not at all, so raise the cap to amortize the prefix over
    fewer, larger sub-batches (output stays safe — polish doesn't expand).

    D-346 — correction. This used to say polish "sub-batches never approach"
    the size that failed on Mistral translate. That conflated two things:
    polish's OUTPUT does not expand (true, D-173), but its REQUESTS are the same
    size as translate's, because it chunks the translated chapter's blocks under
    the same 80 000-char budget. Measured over 94 library books: largest polish
    request 79 973 chars, 161 over 50 000, 38 books affected — including the
    book that hung Mistral, at 79 898. The completion bound therefore lives in
    the shared `_sub_batch_char_budget` and covers both paths; this cap stays
    raised because block count was never the thing that was wrong.

    D-361 — half of that last clause expired. Block count was not what made
    Mistral HANG, which is what D-346 was answering, but it is what predicts a
    RENUMBERED response: 0 of 613 single-request polish chapters under 100
    blocks drifted against 2 of 10 at 100+. Polish therefore has its own,
    lower cap (`_POLISH_UNCACHED_MAX_BLOCKS`) instead of sharing translate's —
    see that constant for why the split is deliberate rather than tidy.

    `paths` + `chapter_id` consult the per-chapter overrides a previous run
    recorded after a renumbered response (see record_polish_cap_halving). The
    override only ever lowers the cap, and only for the one chapter that
    misbehaved."""
    base = (_MAX_BLOCKS_PER_BATCH if _provider_caches_batch_prefix(model)
            else _POLISH_UNCACHED_MAX_BLOCKS)
    if chapter_id is None:
        return base
    override = _load_polish_cap_overrides(paths).get(chapter_id)
    return min(base, override) if override else base


def _translate_sub_batch_max_blocks(model: str) -> int:
    """The same cap for translate-batch splitting. See the comment above.

    BATCH ONLY, and the boundary is not caution — realtime is bound differently.
    There the pair is `_MAX_BLOCKS_PER_BATCH` and `_MAX_OUTPUT_TOKENS = 16000`,
    which `app/translator.py:46-48` says *"must always move together"*: realtime
    has no char budget, so its 16k output ceiling is sized for exactly 64 blocks
    and raising one without the other truncates the reply mid-JSON. Batch has the
    char budget, which is why this is safe here and would not be there.

    **D-350: Mistral's 64-block pin is gone — the char ceiling replaced it.**
    D-342 pinned it back after a real failure: on `1c92bb9b8a8b` the 256-block
    submission ran 174 minutes, finished 0 of its 18 requests, produced no output
    file and no error, and was cancelled — having consumed a full pass of the
    book (220k input, 258k output tokens). That pin was always a stand-in. Block
    count is a proxy for request SIZE and a poor one (64 blocks of dialogue is
    ~5 000 chars, 64 of dense literary prose is 79 817), and D-346 replaced the
    proxy with the quantity itself, `_MAX_REQUEST_CHARS`.

    With the ceiling in place the 256 cap never binds at all. Measured on the
    failing book: requests carry a median of 72 blocks and at most 118 — nothing
    reaches 256, on either path. So this predicate no longer chooses a request
    SIZE; it only decides whether a size-bound request gets chopped a second time
    for no reason. At 64 that is what happened: 35 requests averaging 25 029
    chars against a 40 000 ceiling, i.e. the prefix re-billed 35 times to send
    the same book that fits in 28.

    Two live Mistral runs on that book, both after D-346, are the evidence:
    translate at 64 blocks finished 35 requests in ~7 min (git_sha 68d2d57), and
    polish at 256 blocks finished 28 requests in ~12 min (git_sha 68adb94). The
    second is the one that matters — polish is on the raised cap, so it sent
    exactly the geometry this line now produces for translate: median 72 blocks,
    max 118, largest 39 950 chars, against 39 991 here. The 79 927-char request
    is what Mistral could not complete, and the ceiling makes it unreachable.

    Anthropic was never affected: it caches the prefix, so it kept 64 throughout.
    gpt-4.1 and gpt-4.1-mini have a 40 960-char budget that lands on the ceiling
    — measured on the failing book: 30 requests, largest 40 953, none over
    50 000, about half the size Mistral choked on.

    **Gemini is NOT in that safe group, contrary to what D-313 recorded.** Its
    "20 480" came from `gemini/gemini-3-pro-preview`, a model id retired in
    D-119 and absent from `_BATCH_MAX_TOKENS_BY_MODEL`, so the replay measured
    the 16 384 fallback. Every selectable Gemini model is 64 000 → an 80 000-char
    budget, and on the failing book gemini-3.1-pro splits into exactly the same
    20 requests, largest 79 927, eight over 50 000. It is left raised only
    because nothing has been observed to go wrong there yet — not because it was
    measured safe. A live Gemini batch on a long book is the outstanding test.

    With the pin gone, translate and polish read ONE predicate again, which is
    the shape D-240 argued for — two copies of a provider list is how five of
    them drifted. D-342's `_is_mistral` helper (a registry lookup, so an
    OpenRouter-hosted `mistralai/...` route was not folded in with Mistral's own
    batch API) went with it; `git show 68d2d57` has it if the ceiling turns out
    not to be enough.
    """
    if _provider_caches_batch_prefix(model):
        return _MAX_BLOCKS_PER_BATCH
    return _UNCACHED_MAX_BLOCKS


def _build_polish_chapter_specs(
    *,
    doc_items: list[tuple[str, str, bytes]],
    paths: BookPaths,
    landmarks_map: dict[str, str],
    source_by_chapter_id: dict[str, bytes] | None,
    critic_results: dict[str, "CriticResult | None"],
    target_language: str,
    intensity: str,
    glossary_dict: dict | None,
    custom_instructions: str,
    model: str,
    critic_guidance_only: bool = False,
) -> tuple[list[dict], list[str], dict[str, list[int]]]:
    """Build the chapter_specs list for _submit_anthropic_polish_batch.

    Iterates doc_items in spine order, applying the same filters as
    sync polish:
      - resume-skip (xhtml already in polish_chapters/) → omit
      - non-translatable (epub:type landmark) → write draft, omit
      - critic decision == "skip" → write draft, persist critic, omit
      - everything else (decision == "polish" or critic_result is None)
        → parse XHTML, extract <p> blocks, filter translatable, split
        into _MAX_BLOCKS_PER_BATCH-sized batches, build the (stable,
        dynamic) system prompt, append to chapter_specs.

    Returns (chapter_specs, skipped_chapter_names, chapter_targets).
    chapter_targets maps chapter_id → sorted list of block IDs that were
    actually sent (after critic targeting + ±2 expansion). Missing key
    means full-chapter mode (no critic or no span matches). The names
    list feeds the same colophon column sync polish populates.

    Block-extraction logic is duplicated from polish_chapter_blocks
    intentionally (FAS 3 scope) — refactor when a third caller appears.
    """
    chapter_specs: list[dict] = []
    skipped_chapter_names: list[str] = []
    chapter_targets: dict[str, list[int]] = {}

    for chapter_id, chapter_name, raw_content in doc_items:
        sid = safe_id(chapter_id)
        xhtml_path = paths.polish_chapters / f"{sid}.xhtml"
        if xhtml_path.exists() and not _polish_chapter_failed(paths, sid):
            continue  # resume
        # A stamped chapter is a previous finalize's failed draft, not a
        # result. Re-submit it — otherwise a fresh run would skip it here
        # and finalize would have no blocks to apply, quietly clearing the
        # stamp without polishing anything (F3, batch half).

        landmark_type = landmarks_map.get(chapter_id)
        skip, reason = chapter_is_non_translatable(
            raw_content, landmark_type=landmark_type, filename=chapter_name,
        )
        if skip:
            log_method = (
                logger.warning if reason and "ambiguous" in reason
                else logger.info
            )
            log_method(
                "Polish-batch: chapter %s (epub:type='%s') non-translatable "
                "— writing draft verbatim", chapter_name, reason,
            )
            write_text_atomic(
                xhtml_path, raw_content.decode("utf-8", errors="replace"),
            )
            skipped_chapter_names.append(chapter_name)
            continue

        # Untranslated-chapter guard — see the matching branch in
        # _run_polish_chapter_loop_and_build. A chapter the user deselected during
        # translate is written through as source bytes; it looks translatable to
        # the heuristic above, so catch it by exact equality with the source EPUB's
        # bytes and keep the draft verbatim instead of polishing source as target.
        src_bytes = (
            source_by_chapter_id.get(chapter_id) if source_by_chapter_id else None
        )
        if src_bytes is not None and raw_content == src_bytes:
            logger.info(
                "Polish-batch: chapter %s is still source language "
                "(untranslated) — writing draft verbatim", chapter_name,
            )
            write_text_atomic(
                xhtml_path, raw_content.decode("utf-8", errors="replace"),
            )
            skipped_chapter_names.append(chapter_name)
            continue

        critic_result = critic_results.get(sid)
        if (
            critic_result is not None
            and critic_result.decision == "skip"
            and not critic_guidance_only
        ):
            # Mirrors sync polish's skip-branch: critic.json was already
            # persisted by Phase A; write xhtml + re-persist critic
            # (atomic-write no-op) so resume sees a complete state.
            # In guide mode the skip is bypassed — every chapter is polished.
            write_text_atomic(
                xhtml_path, raw_content.decode("utf-8", errors="replace"),
            )
            persist_critic(paths, sid, critic_result, chapter_id=chapter_id)
            logger.info(
                "[critic] chapter %s skipped polish (reason=%s)",
                chapter_id, critic_result.decision_reason,
            )
            continue

        # Polish-branch — parse, extract translatable blocks, split.
        # Duplicates polish_chapter_blocks's pre-LLM pipeline; see helper
        # docstring for refactor note.
        root = _parse_xhtml(raw_content)
        if root is None:
            logger.warning(
                "Polish-batch: could not parse %s — keeping draft",
                chapter_name,
            )
            write_text_atomic(
                xhtml_path, raw_content.decode("utf-8", errors="replace"),
            )
            skipped_chapter_names.append(chapter_name)
            continue
        paragraphs = _find_paragraphs(root)
        blocks_payload = [
            {"id": i, "html": _inner_html(p)}
            for i, p in enumerate(paragraphs)
        ]
        translatable_blocks = [
            b for b in blocks_payload if _has_translatable_text(b["html"])
        ]
        if not translatable_blocks:
            write_text_atomic(
                xhtml_path, raw_content.decode("utf-8", errors="replace"),
            )
            skipped_chapter_names.append(chapter_name)
            continue

        # Block-level targeting: mirror sync polish's sent_ids logic.
        # If critic_result has usable spans, restrict to flagged blocks
        # ±2 context neighbours and record the set for finalize. Chapters
        # where no spans match any block are omitted from chapter_targets
        # so finalize falls back to full-chapter (symmetric with sync's
        # translator.py:3189–3191 fallback).
        if (
            critic_result is not None
            and critic_result.issues
            and not critic_guidance_only
        ):
            # Guide mode: skip block-narrowing → full-chapter polish, with
            # critic_feedback still passed below as steering (not as a filter).
            flagged = issues_to_block_ids(critic_result.issues, blocks_payload)
            if flagged:
                translatable_id_list = [b["id"] for b in translatable_blocks]
                expanded = _expand_flagged_block_ids(flagged, translatable_id_list)
                if expanded:
                    translatable_blocks = [
                        b for b in translatable_blocks if b["id"] in expanded
                    ]
                    chapter_targets[chapter_id] = sorted(expanded)
                    logger.info(
                        "Polish-batch targeted: chapter %s — %d flagged → %d blocks sent (±2 context)",
                        chapter_id, len(flagged), len(translatable_blocks),
                    )
                else:
                    logger.info(
                        "Polish-batch targeted: chapter %s — no spans matched blocks"
                        " — falling back to full-chapter polish",
                        chapter_id,
                    )
            else:
                logger.info(
                    "Polish-batch targeted: chapter %s — critic_issues had no"
                    " usable spans — full-chapter polish",
                    chapter_id,
                )

        # Bound polish sub-batches by BOTH block count and char budget so a
        # dense chapter's output stays under the model's output-token cap —
        # same guard as the translate path (D-146). A truncated polish sub-batch
        # aborts the whole polish job exactly like translate.
        block_batches = _chunk_by_count_and_size(
            translatable_blocks,
            [len(b["html"]) for b in translatable_blocks],
            _polish_sub_batch_max_blocks(model, paths=paths, chapter_id=chapter_id),
            _sub_batch_char_budget(model, target_language),
        )

        # Source context + critic feedback feed build_polish_system_prompt
        # the same way sync polish builds its prompt; cache semantics
        # preserved (stable prefix shared across chapters in the batch).
        source_for_chapter = (
            source_by_chapter_id.get(chapter_id)
            if source_by_chapter_id else None
        )
        source_context = (
            _extract_chapter_text_for_context(source_for_chapter)
            if source_for_chapter else None
        )
        critic_feedback_text = render_critic_feedback(critic_result)
        if critic_result is not None:
            persist_critic(paths, sid, critic_result, chapter_id=chapter_id)
            logger.info(
                "[critic] chapter %s → polish-batch (reason=%s, %d issues)",
                chapter_id, critic_result.decision_reason,
                len(critic_result.issues),
            )

        system_prompt = build_polish_system_prompt(
            target_language, intensity, glossary_dict, custom_instructions,
            source_context=source_context,
            critic_feedback=critic_feedback_text,
        )

        chapter_specs.append({
            "chapter_id": chapter_id,
            "system_prompt": system_prompt,
            "block_batches": block_batches,
        })

    return chapter_specs, skipped_chapter_names, chapter_targets


async def _submit_batch_no_orphan(submit_coro):
    """Await a provider batch submit so a job-cancel landing mid-submit cannot
    orphan a fully-billed batch (F5).

    asyncio.to_thread's worker thread is uncancellable and the provider creates
    and bills the batch regardless of a task.cancel(). If CancelledError were
    allowed to propagate out of the bare `await`, the provider_batch_id would be
    discarded before it is persisted — the batch then bills silently with no row
    to poll, finalize, or cancel, and a retry pays for a SECOND batch. So we
    shield the submit and, on cancellation, still wait for the result and return
    it with was_cancelled=True instead of losing it. The caller persists the id
    (closing the orphan window) and then honours the cancel via
    _honor_cancel_after_submit.

    Returns (submit_result, was_cancelled). A submit *failure* propagates as its
    own exception, so the caller's existing except-block handles it unchanged.
    """
    fut = asyncio.ensure_future(submit_coro)
    try:
        return await asyncio.shield(fut), False
    except asyncio.CancelledError:
        # The submit worker can't be cancelled; wait it out so the billed id is
        # captured rather than orphaned, then let the caller honour the cancel.
        result = await asyncio.shield(fut)
        return result, True


async def _honor_cancel_after_submit(
    runner, job_id, epub_id, provider, provider_batch_id, api_key,
):
    """A cancel landed during a batch submit that has now completed + persisted.
    Cancel the just-created (billed) batch at the provider, mark the job + batch
    cancelled, and re-raise CancelledError so the cancellation propagates through
    the normal path. (F5)"""
    logger.info(
        "Batch %s: cancel landed during submit — cancelling the just-created "
        "batch %s at %s", epub_id, provider_batch_id, provider,
    )
    try:
        await asyncio.to_thread(
            cancel_batch_provider, provider, provider_batch_id, api_key,
        )
    except Exception:
        # Best-effort — the poll-loop cancel path (which reads the now-persisted
        # row) retries the provider cancel on its next tick.
        logger.exception(
            "Provider-cancel of just-submitted batch %s failed; poll-loop "
            "cancel path will retry", epub_id,
        )
    await runner.set_batch_state(epub_id, status="cancelled")
    await runner.set_state(job_id, status="cancelled", phase="cancelled")
    raise asyncio.CancelledError()


async def polish_book_batch_job(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    target_language: str,
    intensity: str,
    model: str,
    output_path: "Path | None" = None,
    custom_instructions: str = "",
    bilingual_mode: bool = False,
    bilingual_order: str = "translation_first",
    critic_model: str | None = None,
    critic_disable: bool | None = None,
    force_fresh: bool = False,
    temperature: float = 1.0,
    include_colophon: bool = False,
    critic_guidance_only: bool = False,
    include_analysis: bool = False,
) -> dict:
    """Submit a polish batch and return immediately.

    Pipeline:
      Phase A: critic for every chapter (parallel, semaphore-bounded;
               see _run_critic_for_all_chapters).
      Phase B: filter — resume-skip / non-translatable-skip handled by
               writing the draft to polish_chapters/; critic decision
               "skip" handled likewise.
      Phase C: build chapter_specs (parse, find paragraphs, split into
               _MAX_BLOCKS_PER_BATCH-sized batches, build the (stable,
               dynamic) polish system prompt with critic feedback).
      Phase D: submit via _submit_anthropic_polish_batch and persist
               metadata. Cron poller (FAS 4) detects completion and
               enqueues finalize_polish_batch_job.

    Submit-skip on retry mirrors translate_book_batch_job: an existing
    metadata entry with kind="polish" and status in
    {submitted, polling, ready_to_finalize} short-circuits without
    creating a second batch (D-004 idempotency).
    """
    _install_usage_aggregator()

    if await runner.is_cancelled(job_id):
        logger.info("Polish-batch job %s cancelled before submit", job_id)
        await runner.set_state(job_id, status="cancelled", phase="cancelled")
        return {"status": "cancelled"}

    paths = book_paths(epub_id)
    if not paths.source.exists():
        await runner.set_state(job_id, status="failed",
                               **_err(f"Source EPUB missing: {paths.source}", "error.sourceEpubMissing", path=str(paths.source)))
        raise RuntimeError(f"Source EPUB missing: {paths.source}")
    if not paths.chapters.exists() or not any(paths.chapters.glob("*.xhtml")):
        await runner.set_state(job_id, status="failed",
                               **_err("No translated chapters in chapters/ — "
                                      "polish-batch requires a completed translation",
                                      "error.polishNeedsTranslation"))
        raise RuntimeError("No translated chapters available")
    # No glossary gate — same reasoning as polish_book_job_source_aware above.
    # This path already logs "No valid glossary.json; polishing without" and
    # continues; the gate made that branch unreachable for the missing-file case.

    # Polish runs in the language the book was translated INTO. The UI sends an
    # explicit, user-editable choice; trust it (falling back to the book's own
    # record only when absent) and persist it so it is remembered next time and
    # used consistently by the prompt, colophon, and polished-output naming.
    target_language = (target_language or "").strip() or resolve_polish_target_language(paths, "")
    if not target_language:
        # Never persist a language nobody chose: this write becomes the book's
        # own answer, and every later pass agrees with it.
        msg = (
            "Libyx cannot tell which language this book was translated into — "
            "its record is missing and the filename does not say. Choose the "
            "language in the polish panel and run it again."
        )
        await runner.set_state(job_id, status="failed", error=msg)
        raise RuntimeError(msg)
    persist_book_target_language(paths, target_language)

    # Drop any stale prompt record from a previous run so the "Show the prompt"
    # panel shows "preparing…" during this run's critic/prep phase, not last
    # run's prompt. A fresh record is written after this run's submit succeeds.
    from app.prompt_record import clear_polish_prompt_record
    clear_polish_prompt_record(paths)

    # A custom id is outside MODELS, so find_model would reject it below as
    # "Unknown model id: custom/qwen3:8b" — technically the block that keeps
    # batch off a custom endpoint, but it reads as if the user mistyped
    # something. Name the actual reason first; the frontend already says the
    # same thing on the batch card (batch.notSupportedCustomEndpoint).
    if is_custom_model(model):
        msg = ("Batch discounts are only available on the built-in models. "
               "Your own endpoint runs in real time.")
        await runner.set_state(job_id, status="failed",
                               **_err(msg, "batch.notSupportedCustomEndpoint"))
        raise RuntimeError(msg)

    model_def = find_model(model)
    if model_def is None:
        await runner.set_state(job_id, status="failed",
                               **_err(f"Unknown model id: {model}", "error.unknownModelId", model=model))
        raise RuntimeError(f"Unknown model id: {model}")

    provider = model_def.provider
    if not supports_batch(provider):
        await runner.set_state(
            job_id, status="failed",
            **_err(f"Polish-batch is not supported for provider {provider!r}. "
                   "Use Realtime instead.",
                   "error.polishBatchNotSupportedByProvider", provider=provider),
        )
        raise RuntimeError(f"Polish-batch unsupported for provider {provider!r}")

    api_key = get_api_key(provider)
    if not api_key:
        await runner.set_state(job_id, status="failed",
                               **_err(f"Missing API key for provider {provider!r}",
                                      "error.missingApiKey", provider=provider))
        raise RuntimeError(f"Missing API key for provider {provider!r}")

    # D-004 submit-skip: check if a polish-batch is already in flight for
    # this epub_id. We share the batch metadata entry with translate but
    # key off `kind` so the two never collide. If a translate-batch is
    # currently running for the same book, we refuse rather than overwrite
    # — that would be a workflow error, not idempotency.
    existing_meta = await runner.get_batch_state(epub_id)
    row_was_missing = not existing_meta
    if row_was_missing:
        existing_meta = load_batch_metadata(paths) or {}
    existing_status = existing_meta.get("status")
    existing_kind = existing_meta.get("kind", "translate")  # legacy default
    existing_pbid = existing_meta.get("provider_batch_id")
    if existing_pbid and existing_status in {
        "submitted", "polling", "ready_to_finalize",
    }:
        if existing_kind != "polish":
            await runner.set_state(
                job_id, status="failed",
                error=(f"A {existing_kind}-batch is already in flight for "
                       f"this book (status={existing_status}). Wait for it "
                       "to finalize before starting polish-batch."),
            )
            raise RuntimeError(
                f"Conflicting in-flight batch (kind={existing_kind})"
            )
        logger.info(
            "polish_book_batch_job: batch already in flight for %s "
            "(status=%s, provider_batch_id=%s) — skipping resubmit",
            epub_id, existing_status, existing_pbid,
        )
        if row_was_missing:
            # Same hole, same shape, same money — see the translate skip.
            await _restore_batch_state_from_mirror(
                runner, epub_id, existing_meta)
        await runner.set_state(
            job_id, status="running", phase="batch_submitted",
            epub_id=epub_id, target_language=target_language, model=model,
            provider=provider, mode="batch", glossary_mode="reused",
            provider_batch_id=existing_pbid,
            total_chapters=existing_meta.get("total_chapters", 0),
        )
        return {
            "epub_id": epub_id,
            "provider_batch_id": existing_pbid,
            "total_chapters": existing_meta.get("total_chapters", 0),
            "skipped_resubmit": True,
        }

    # Pre-submit model liveness (D-120): same guard as translate-batch. Runs
    # only on the new-submit path so a resume is never blocked. This is the
    # exact failure that motivated the feature — a dead gemini-3-pro-preview
    # polish-batch (60/60 NOT_FOUND) that only surfaced after submission.
    try:
        await assert_models_live([(model, provider)], want_batch=True)
    except ModelUnavailableError as exc:
        await runner.set_state(job_id, status="failed", error=str(exc))
        raise

    await runner.set_state(
        job_id, status="running", phase="reading_epub",
        phase_label="Reading book…",
        epub_id=epub_id, target_language=target_language, model=model,
        provider=provider, mode="polish-batch", glossary_mode="reused",
        intensity=intensity,
        submitted_at=time.time(),
    )

    glossary_dict = await _polish_prompt_glossary(runner, job_id, paths)

    book = safe_read_epub(paths.source)
    nav_order = {item_id: pos for pos, (item_id, _) in enumerate(book.spine)}
    landmarks_map = read_nav_landmarks(book)
    doc_items: list[tuple[str, str, bytes]] = []
    source_by_chapter_id: dict[str, bytes] = {}
    for item in sorted(
        documents(book),
        key=lambda it: nav_order.get(it.get_id(), 999),
    ):
        chapter_id = item.get_id()
        chapter_name = item.get_name()
        source_xhtml_bytes = item.get_content()
        translated_path = _resolve_translated_chapter_path(paths.chapters, chapter_id)
        if translated_path is None:
            logger.warning(
                "[%s] No translated chapter for %s — skipping",
                job_id, chapter_id,
            )
            continue
        translated_bytes = translated_path.read_bytes()
        doc_items.append((chapter_id, chapter_name, translated_bytes))
        source_by_chapter_id[chapter_id] = source_xhtml_bytes

    if not doc_items:
        await runner.set_state(job_id, status="failed",
                               **_err("No translated chapters found", "error.polishNeedsTranslation"))
        raise RuntimeError("No translated chapters")

    paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    if force_fresh and paths.polish_chapters.exists():
        for _f in paths.polish_chapters.iterdir():
            if _f.suffix in (".xhtml", ".json"):
                _f.unlink(missing_ok=True)
        logger.info("force_fresh: cleared polish_chapters/ for batch job %s", job_id)

    # Phase A — parallel critic.
    await runner.set_state(job_id, phase="critic_phase",
                           total_chapters=len(doc_items))
    critic_results = await _run_critic_for_all_chapters(
        runner=runner, job_id=job_id, paths=paths,
        doc_items=doc_items,
        source_by_chapter_id=source_by_chapter_id,
        landmarks_map=landmarks_map,
        glossary_dict=glossary_dict,
        target_language=target_language,
        source_language=book.language or "",
        critic_model=critic_model,
        critic_disable=critic_disable,
        # On a batch polish run this phase is the ONLY spend before the upload,
        # and the aggregator installed at the top of this job holds all of it.
        report_spend=True,
    )

    # Persist critic counters AND submit-side usage_by_model to disk so
    # finalize_polish_batch_job (a separate asyncio task with its own
    # fresh aggregator context) can include real critic_calls /
    # polish_skipped_by_critic AND critic-LLM-spend in polish_summary.json.
    #
    # Usage is written via merge-with-existing: if Phase A re-runs after
    # a retry, it loads `*.critic.json` from disk and the fresh
    # aggregator's by_model is empty for the loaded chapters. Merging
    # against the previous attempt's persisted file preserves the original
    # tokens so we don't silently drop critic spend on retry.
    _submit_agg = current_aggregator()
    if _submit_agg is not None:
        write_text_atomic(
            paths.critic_snapshot,
            json.dumps(_submit_agg.critic_snapshot(), ensure_ascii=False, indent=2),
        )
        _existing_usage: dict[str, dict[str, int]] = {}
        if paths.polish_submit_usage.exists():
            try:
                _existing_usage = json.loads(
                    paths.polish_submit_usage.read_text(encoding="utf-8")
                )
            except (json.JSONDecodeError, OSError):
                _existing_usage = {}
        _merged_usage = merge_usage_snapshots(_existing_usage, _submit_agg.snapshot())
        write_text_atomic(
            paths.polish_submit_usage,
            json.dumps(_merged_usage, ensure_ascii=False, indent=2),
        )

    # Phases B + C — filter and build chapter_specs.
    await runner.set_state(job_id, phase="building_polish_batch")
    chapter_specs, skipped_chapter_names, chapter_targets = _build_polish_chapter_specs(
        doc_items=doc_items,
        paths=paths,
        landmarks_map=landmarks_map,
        source_by_chapter_id=source_by_chapter_id,
        critic_results=critic_results,
        target_language=target_language,
        intensity=intensity,
        glossary_dict=glossary_dict,
        custom_instructions=custom_instructions,
        model=model,
        critic_guidance_only=critic_guidance_only,
    )

    if not chapter_specs:
        # Everything was either resume-skipped, non-translatable, or
        # decision="skip". Nothing to submit. Find the best available
        # output file to stamp so the frontend's download button works.
        logger.info(
            "polish_book_batch_job: nothing to polish for %s "
            "(all chapters skipped or already complete)", epub_id,
        )
        _meta = load_meta(paths)
        _output_path: "Path | None" = None
        # Polish output first (this job's own artifact), then the TRANSLATION
        # output. `output_filename` is where a translate run actually writes —
        # resolve_output_path builds a friendly "{Author} - {Title} (Lang).epub"
        # and records it in meta. Only `paths.output` (output.epub) used to be
        # consulted here, and nothing in the pipeline has written that name for
        # a long time: its sole remaining writers are docstrings. So this lookup
        # found nothing for every real book and fell through to the "skipped"
        # branch below — which is not a terminal status (see there). Kept last
        # as a legacy fallback for books old enough to still carry the file.
        for _name in (
            _meta.get("polish_output_filename"), _meta.get("output_filename"),
        ):
            if not _name:
                continue
            _candidate = paths.root / _name
            if _candidate.exists():
                _output_path = _candidate
                break
        if _output_path is None and paths.output.exists():
            _output_path = paths.output
        if (
            _output_path is not None
            and output_path is not None
            and str(output_path) != str(_output_path)
        ):
            import shutil
            try:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(_output_path, output_path)
                _output_path = output_path
            except OSError as exc:
                logger.warning(
                    "polish_book_batch_job: copy to user output_path %s "
                    "failed: %s", output_path, exc,
                )
        if _output_path is None:
            # There is nothing to polish AND no file to hand back. This used to
            # end at status="skipped", which is NOT terminal: is_terminal
            # (src-tauri/src/lib.rs) and the frontend's terminal check both
            # match only complete/failed/cancelled/interrupted, so the job left
            # the progress screen spinning with no result and no way out. Fail
            # terminally with an actionable message instead — nothing was
            # submitted, so this costs the user nothing either way. Mirrors the
            # same branch in translate_book_batch_job.
            _no_output_msg = (
                "Nothing needed polishing, and this book has no assembled EPUB "
                "to hand back. Nothing was sent to the provider and nothing was "
                "charged — run the polish once in Realtime to build the file "
                "from the chapters you already have."
            )
            logger.warning(
                "polish_book_batch_job: nothing to polish for %s and no output "
                "file exists — failing terminally", epub_id,
            )
            await runner.set_state(
                job_id, status="failed", phase="complete",
                total_chapters=len(doc_items),
                skipped_chapter_names=skipped_chapter_names,
                **_err(_no_output_msg, "error.polishNothingToDoNoEpub"),
            )
            return {
                "epub_id": epub_id,
                "status": "failed",
                "submitted_requests": 0,
                "output_path": None,
                "error": _no_output_msg,
            }
        await runner.set_state(
            job_id,
            status="complete",
            phase="complete",
            total_chapters=len(doc_items),
            skipped_chapter_names=skipped_chapter_names,
            output_path=str(_output_path),
        )
        return {
            "epub_id": epub_id,
            "status": "complete",
            "submitted_requests": 0,
            "output_path": str(_output_path),
        }

    # Phase D — submit.
    await runner.set_state(job_id, phase="submitting_batch",
                           total_translatable_chapters=len(chapter_specs))
    try:
        if provider == "anthropic":
            _submit_coro = asyncio.to_thread(
                _submit_anthropic_polish_batch,
                model=model,
                chapter_specs=chapter_specs,
                api_key=api_key,
                temperature=temperature,
            )
        elif provider == "google":
            _submit_coro = asyncio.to_thread(
                _submit_gemini_polish_batch,
                model=_strip_litellm_prefix(model),
                chapter_specs=chapter_specs,
                api_key=api_key,
                temperature=temperature,
            )
        elif provider == "mistral":
            _submit_coro = asyncio.to_thread(
                _submit_mistral_polish_batch,
                model=_strip_litellm_prefix(model),
                chapter_specs=chapter_specs,
                api_key=api_key,
                temperature=temperature,
            )
        elif provider == "openai":
            _submit_coro = asyncio.to_thread(
                _submit_openai_polish_batch,
                model=model,
                chapter_specs=chapter_specs,
                api_key=api_key,
                temperature=temperature,
            )
        else:
            raise AssertionError(f"unreachable: provider={provider}")
        # F5: capture the batch id even if a cancel lands during the submit.
        (provider_batch_id, custom_id_map), _cancelled_mid_submit = \
            await _submit_batch_no_orphan(_submit_coro)
    except Exception as exc:
        logger.exception("Polish-batch submit failed for %s", epub_id)
        await runner.set_state(job_id, status="failed",
                               **_err(f"Polish-batch submit to {provider} failed: {exc}",
                                      "error.polishBatchSubmitFailed", provider=provider, exc=str(exc)))
        raise

    # Write provider_batch_id to disk immediately — before the best-effort
    # prompt-record write below and before any await — so a sidecar SIGTERM or
    # a disk-full failure in the window between submit and the full
    # save_batch_metadata doesn't lose the batch ID. Mirrors
    # translate_book_batch_job (jobs.py:5705): without this, a raise before the
    # full save would persist the batch_id NOWHERE, the submit-skip guard would
    # find no existing_meta, and the user's retry would submit (and pay for) a
    # SECOND polish batch. The full save_batch_metadata below overwrites this
    # idempotently (both writes are atomic tmp+replace).
    submitted_at = time.time()
    try:
        save_batch_metadata(paths, {
            "epub_id":           epub_id,
            "job_id":            job_id,
            "provider":          provider,
            "provider_batch_id": provider_batch_id,
            "model":             model,
            "target_language":   target_language,
            "intensity":         intensity,
            "custom_id_map":     custom_id_map,
            "status":            "submitted",
            "submitted_at":      submitted_at,
            "kind":              "polish",
        })
    except Exception as exc:
        # Already submitted to the provider but we couldn't persist the batch_id.
        # Without it we can't poll, finalize, or cancel — the batch is orphaned
        # and will silently bill. Fail loudly so the user can cancel manually.
        logger.exception(
            "ORPHAN BATCH: polish batch submitted to %s but save_batch_metadata "
            "failed. provider_batch_id=%s epub=%s",
            provider, provider_batch_id, epub_id,
        )
        await runner.set_state(
            job_id,
            status="failed",
            error=(
                f"Polish batch was submitted to {provider} (id={provider_batch_id}) "
                f"but writing batch metadata to disk failed: {exc}. "
                f"The batch is orphaned at the provider. Cancel it manually "
                f"in the provider dashboard to avoid charges."
            ),
        )
        raise

    # F5: a cancel that landed during the (uncancellable) submit is honoured
    # here — the batch id is now persisted, so cancel the just-billed batch at
    # the provider instead of polling it to completion.
    if _cancelled_mid_submit:
        await _honor_cancel_after_submit(
            runner, job_id, epub_id, provider, provider_batch_id, api_key)

    # Record the exact polish system prompt for the "Show the prompt" panel.
    # Best-effort and self-contained — never blocks a submitted batch.
    from app.prompt_record import write_polish_prompt_record
    write_polish_prompt_record(
        paths,
        job_id=job_id,
        mode="batch",
        provider=provider,
        model=model,
        target_language=target_language,
        intensity=intensity,
        glossary=glossary_dict,
        custom_instructions=custom_instructions,
    )

    next_check = submitted_at + _next_poll_delay(0)
    save_batch_metadata(paths, {
        "epub_id":           epub_id,
        "job_id":            job_id,
        "provider":          provider,
        "provider_batch_id": provider_batch_id,
        "model":             model,
        "target_language":   target_language,
        "intensity":         intensity,
        "custom_instructions": custom_instructions,
        "custom_id_map":     custom_id_map,
        "status":            "submitted",
        "submitted_at":      submitted_at,
        "kind":              "polish",
        "bilingual_mode":    bilingual_mode,
        "bilingual_order":   bilingual_order,
        "chapter_targets":   chapter_targets,
        "include_colophon":  include_colophon,
        "include_analysis":  include_analysis,
        "output_path":       str(output_path) if output_path else None,
    })

    batch_meta = {
        "epub_id": epub_id,
        "job_id": job_id,
        "provider": provider,
        "provider_batch_id": provider_batch_id,
        "model": model,
        "target_language": target_language,
        "intensity": intensity,
        "custom_instructions": custom_instructions,
        "submitted_at": submitted_at,
        "next_check_at": next_check,
        "poll_step": 0,
        "total_chapters": len(chapter_specs),
        "custom_id_map": custom_id_map,
        "status": "submitted",
        # `kind` ∈ {"translate", "polish"}. Steers cron-poller dispatch
        # in poll_batch_jobs (FAS 4) to the right finalize job.
        "kind": "polish",
        "bilingual_mode": bilingual_mode,
        "bilingual_order": bilingual_order,
        "chapter_targets": chapter_targets,
        # finalize_polish_batch_job reads the DB-backed batch state FIRST
        # (runner.get_batch_state), so these flags MUST live here, not only in
        # the disk meta above — otherwise finalize defaults them to False and
        # silently drops the colophon / afterword / post-polish review (D-139).
        "include_colophon": include_colophon,
        "include_analysis": include_analysis,
        "critic_guidance_only": critic_guidance_only,
        "output_path": str(output_path) if output_path else None,
    }
    await runner.set_batch_state(epub_id, **_meta_fields_only(batch_meta))
    save_batch_metadata(paths, batch_meta)

    await runner.set_state(
        job_id, status="running", phase="batch_submitted",
        phase_label="Polishing chapters…",
        provider=provider, provider_batch_id=provider_batch_id,
        submitted_at=submitted_at, total_chapters=len(chapter_specs),
        next_check_at=next_check,
        skipped_chapter_names=skipped_chapter_names,
    )
    return {
        "epub_id": epub_id,
        "provider_batch_id": provider_batch_id,
        "total_chapters": len(chapter_specs),
    }


# ---------- Batch finalize: realtime-rescue progress ------------------------
# When a batch comes back with a chapter Libyx can't parse (malformed JSON) or
# a chapter the provider dropped entirely, the finalizer re-does that chapter's
# blocks with per-block realtime calls so the book still comes out whole. That
# rescue can be hundreds of calls and shows up to the user as a long, opaque
# "Applying" step. These shared job_state fields let the UI say how many
# sections came back incomplete and how far the realtime redo has progressed
# (see finalize_batch_job / finalize_polish_batch_job and the "Applying"
# journey station in the frontend):
#   rescue_active         bool — a realtime rescue is currently running
#   rescue_chapters_total int  — sections that came back incomplete
#   rescue_blocks_total   int  — paragraphs to redo (exact upfront for polish;
#                                0 = unknown, e.g. translate discovers as it goes)
#   rescue_blocks_done    int  — paragraphs redone so far (global, cumulative)
# Writes are best-effort with a short timeout so SQLite contention never blocks
# the rescue itself (mirrors the translate finalizer's per-block write).


def _salvage_polish_translations(raw: str) -> list[dict]:
    """Best-effort recovery of polished blocks from a batch response whose
    overall JSON is malformed — a truncated array, a stray comma, or one
    unescaped character that broke json.loads on the whole payload.

    A "garbled" chapter usually still CONTAINS its translated blocks; only the
    wrapping is broken. Rather than dump the whole chapter to per-block realtime
    rescue (dozens of calls that burst provider rate limits), scan for the
    individual well-formed {"id": int, "html": str} objects with the real JSON
    parser and keep those — for free, no API call. Only the blocks salvage
    can't recover (typically a single truncated tail) then fall through to
    rescue. See docs/RESCUE_IMPROVEMENT_INVESTIGATION.md (Phase A).

    raw_decode is quote/brace-aware, so braces inside an html string value never
    confuse the scan: the malformed outer object fails to decode and is stepped
    over; each inner block decodes cleanly. Returns recovered objects in
    document order; [] if none survive. Never raises.
    """
    decoder = json.JSONDecoder()
    out: list[dict] = []
    i, n = 0, len(raw)
    while i < n:
        start = raw.find("{", i)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(raw, start)
        except ValueError:
            i = start + 1
            continue
        if (
            isinstance(obj, dict)
            and "id" in obj
            and isinstance(obj.get("html"), str)
        ):
            out.append({"id": obj["id"], "html": obj["html"]})
            # Skip past a collected block.
            i = end if end > start else start + 1
        else:
            # A wrapper object ({"translations": [...]}) or some other dict:
            # step INTO it (one char) so the inner {"id","html"} blocks are
            # still scanned, rather than consuming the whole thing at once.
            i = start + 1
    return out


def _count_translatable_blocks_in_xhtml(raw_xhtml_bytes: bytes) -> int:
    """Upper bound on the realtime rescue calls a fully-unparseable polished
    chapter needs: paragraph-level blocks carrying translatable text. Mirrors
    the block set _apply_polish_results_to_chapter rescues over so the upfront
    denominator matches the live counter."""
    root = _parse_xhtml(raw_xhtml_bytes)
    if root is None:
        return 0
    return sum(
        1 for p in _find_paragraphs(root)
        if _has_translatable_text(_inner_html(p))
    )


# ---------- Polish (batch): finalize ----------------------------------------

async def _apply_polish_results_to_chapter(
    *,
    raw_xhtml_bytes: bytes,
    polished_blocks: list[dict],
    target_language: str,
    intensity: str,
    model: str,
    glossary_dict: dict | None,
    source_xhtml_bytes: bytes | None,
    target_block_ids: set[int] | None = None,
    chapter: str = "?",
    paths: "BookPaths | None" = None,
    chapter_id: str | None = None,
    request_blocks: int = 0,
) -> tuple[str, list[PolishBlockChange]]:
    """Apply a chapter's polished blocks to its XHTML and return the
    polished XHTML as a string.

    Mirrors the post-processing pipeline in
    translator.polish_chapter_blocks (rad 2944+): normalize quotes,
    skip emptied / hallucinated blocks, _set_inner_html with
    _fix_loose_ampersands fallback, then per-block rescue via
    _polish_single_block for any block the apply loop didn't write.

    target_block_ids: if provided, rescue only fires for blocks in this
    set (mirrors sync polish's sent_ids guard at translator.py:3282).
    None means full-chapter rescue (current default for backward compat).

    Always returns a serialized XHTML string. Falls back to the
    original chapter on parse / serialization failure.
    """
    try:
        original = raw_xhtml_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        original = raw_xhtml_bytes.decode("utf-8", errors="replace")

    root = _parse_xhtml(raw_xhtml_bytes)
    if root is None:
        return original, []

    paragraphs = _find_paragraphs(root)
    if not paragraphs:
        return original, []

    blocks_payload = [
        {"id": i, "html": _inner_html(p)} for i, p in enumerate(paragraphs)
    ]
    translatable_ids = {
        b["id"] for b in blocks_payload if _has_translatable_text(b["html"])
    }

    # Renumbered-response guard (see translator.realign_polished_blocks). Runs
    # before anything is applied, so a response whose ids are all present and
    # all off-by-one is repaired rather than written. Ids the repair cannot
    # vouch for are simply absent from the result and fall into the rescue loop
    # below, which is where they belong.
    realign = realign_polished_blocks(
        blocks_payload, polished_blocks, chapter=chapter,
    )
    _log_polish_drift_evidence(
        chapter,
        _polish_sub_batch_max_blocks(model, paths=paths, chapter_id=chapter_id),
        blocks_payload, polished_blocks, realign,
    )
    polished_blocks = realign.blocks
    if realign.realigned:
        record_polish_realign(
            remapped=realign.remapped, rescued=len(realign.dropped),
        )
        if paths is not None and chapter_id and request_blocks:
            record_polish_cap_halving(
                paths, chapter_id, request_blocks,
                # `chapter` is the display name the caller resolved
                # (`chapter_name or chapter_id`); "?" is this function's own
                # default for callers that have neither, and storing it would
                # put a literal question mark in front of the user.
                chapter_name=chapter if chapter != "?" else None,
            )

    root_copy = deepcopy(root)
    paragraphs_copy = _find_paragraphs(root_copy)
    by_id = {i: p for i, p in enumerate(paragraphs_copy)}

    skipped: list[int] = []
    hallucinated: list[int] = []
    emptied: list[int] = []
    corrupted_spans: list[int] = []
    lost_links: list[int] = []
    processed_ids: set[int] = set()
    changes: list[PolishBlockChange] = []
    for t in polished_blocks:
        try:
            block_id = int(t["id"])
        except (KeyError, TypeError, ValueError):
            continue
        html = t.get("html")
        if not isinstance(html, str):
            continue
        if block_id not in by_id:
            continue
        html = _normalize_quotes(html)
        elem = by_id[block_id]
        original_block_html = blocks_payload[block_id]["html"]
        if (
            _has_translatable_text(original_block_html)
            and not _has_translatable_text(html)
        ):
            emptied.append(block_id)
            continue
        if _looks_like_hallucination(original_block_html, html):
            hallucinated.append(block_id)
            continue
        if _has_corrupted_spans(original_block_html, html):
            # Model turned a classed <span> (e.g. drop-cap opener) into a
            # self-closing tag with the class name spilled out as literal
            # text. Keep the original; the rescue loop below re-polishes it
            # (parity with sync polish_chapter_blocks — see B1 / part-2 review).
            corrupted_spans.append(block_id)
            continue
        if _lost_link_text(original_block_html, html):
            # A footnote marker or cross-reference lost its visible text. The
            # anchor may even still be there, so nothing structural notices.
            lost_links.append(block_id)
            continue
        html = restore_missing_anchors(original_block_html, html)
        if _set_inner_html(elem, html, block_id=block_id):
            processed_ids.add(block_id)
            if html != original_block_html:
                changes.append(PolishBlockChange(block_id, original_block_html, html))
            continue
        fixed = _fix_loose_ampersands(html)
        if fixed != html and _set_inner_html(elem, fixed, block_id=block_id):
            processed_ids.add(block_id)
            if fixed != original_block_html:
                changes.append(PolishBlockChange(block_id, original_block_html, fixed))
            continue
        if _set_inner_html_recover(elem, html, block_id=block_id):
            processed_ids.add(block_id)
            if html != original_block_html:
                changes.append(PolishBlockChange(block_id, original_block_html, html))
            continue
        skipped.append(block_id)

    for label, ids in (
        ("malformed HTML", skipped),
        ("hallucination", hallucinated),
        ("empty/structural-only", emptied),
        ("corrupted span tags", corrupted_spans),
        ("dropped link text", lost_links),
    ):
        if ids:
            logger.warning(
                "Polish-batch finalize: %d block(s) kept original (%s): %s",
                len(ids), label, ids,
            )

    # Rescue translatable blocks the apply loop didn't write.
    source_context = (
        _extract_chapter_text_for_context(source_xhtml_bytes)
        if source_xhtml_bytes else None
    )
    # Cap source_context so rescue calls don't exceed provider TPM limits on
    # large chapters.  Each rescue is a per-block realtime call; the full
    # chapter source (potentially 50 k+ tokens) is far too large.  4 000
    # characters (~1 000 tokens) gives the model enough surrounding prose to
    # stay consistent while keeping total request size well under 10 k tokens.
    rescue_candidates = [
        (block_id, p) for block_id, p in enumerate(paragraphs_copy)
        if block_id not in processed_ids
        # Targeted mode: blocks outside target_block_ids were never sent.
        and (target_block_ids is None or block_id in target_block_ids)
        and block_id in translatable_ids
    ]
    rescue_attempts = len(rescue_candidates)
    rescue_succeeded = 0

    async def _rescue_polish_block(block_id: int, p) -> None:
        nonlocal rescue_succeeded
        original_html = blocks_payload[block_id]["html"]
        polished_html = await _polish_single_block(
            original_html, target_language, intensity, model, glossary_dict,
            # Windowed cap (shared with the sync-polish rescue path) —
            # full-chapter context per block caused TPM-limit failures
            # on large chapters (commit 2497687), and head-truncation
            # gave late blocks unrelated context.
            source_context=_window_rescue_context(
                source_context, block_id, len(paragraphs_copy)),
        )
        if polished_html is None:
            return
        polished_html = _normalize_quotes(polished_html)
        if not _has_translatable_text(polished_html):
            return
        if _looks_like_hallucination(original_html, polished_html):
            return
        if _lost_link_text(original_html, polished_html):
            return
        polished_html = restore_missing_anchors(original_html, polished_html)
        if _set_inner_html(p, polished_html, block_id=block_id):
            rescue_succeeded += 1
            if polished_html != original_html:
                changes.append(PolishBlockChange(block_id, original_html, polished_html))
            return
        fixed = _fix_loose_ampersands(polished_html)
        if fixed != polished_html and _set_inner_html(p, fixed, block_id=block_id):
            rescue_succeeded += 1
            if fixed != original_html:
                changes.append(PolishBlockChange(block_id, original_html, fixed))
            return
        if _set_inner_html_recover(p, polished_html, block_id=block_id):
            rescue_succeeded += 1
            if polished_html != original_html:
                changes.append(PolishBlockChange(block_id, original_html, polished_html))

    if rescue_candidates:
        # Bounded concurrency (H9) — each task touches only its own
        # paragraph element; provider semaphores cap in-flight calls.
        _rescue_sem = asyncio.Semaphore(_RESCUE_CONCURRENCY)

        async def _bounded_polish_rescue(block_id: int, p) -> None:
            async with _rescue_sem:
                await _rescue_polish_block(block_id, p)

        await asyncio.gather(
            *(_bounded_polish_rescue(bid, p) for bid, p in rescue_candidates)
        )
    if rescue_attempts:
        logger.warning(
            "Polish-batch finalize rescue: %d/%d blocks rescued",
            rescue_succeeded, rescue_attempts,
        )

    # Repair stray Cyrillic homoglyphs the model emitted mid-word; no-op for
    # Cyrillic-script targets. Mirrors translator.polish_chapter_blocks.
    repair_mixed_script_in_tree(root_copy, target_language)

    try:
        return etree.tostring(
            root_copy, encoding="unicode", method="xml", pretty_print=False,
        ), changes
    except Exception as exc:
        logger.warning(
            "Polish-batch finalize serialization failed (%s) — keeping original",
            exc,
        )
        return original, []


async def finalize_polish_batch_job(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
) -> dict:
    """Fetch a polish batch's results, apply per-chapter, rescue missing
    blocks, rebuild the polished EPUB.

    Triggered by poll_batch_jobs (FAS 4) when an Anthropic polish-batch
    completes. Mirrors finalize_batch_job's structure but consumes the
    polish-specific {"translations": [...]}-JSON payload and routes
    missing/failed blocks through _polish_single_block instead of the
    translation rescue cascade.

    Idempotency: if status is already "complete", returns immediately
    without re-fetching or re-applying. Atomic xhtml writes mean a
    crash mid-finalize leaves a partial-but-consistent state on disk;
    JobRunner-backed resume re-applies the batch (results are still on
    Anthropic's side for 29 days) and writes only chapters whose
    polish_chapters/{sid}.xhtml is missing.
    """
    _install_usage_aggregator()

    if await runner.is_cancelled(job_id):
        logger.info("Polish-batch finalize for %s skipped — job %s cancelled",
                    epub_id, job_id)
        await runner.set_batch_state(epub_id, status="cancelled")
        await runner.set_state(job_id, status="cancelled", phase="cancelled")
        return {"epub_id": epub_id, "status": "cancelled"}

    meta = await runner.get_batch_state(epub_id)
    if not meta:
        paths = book_paths(epub_id)
        meta = load_batch_metadata(paths) or {}
        if not meta:
            logger.warning("finalize_polish_batch_job: no metadata for %s", epub_id)
            return {"error": "no_metadata"}
        meta.setdefault("epub_id", epub_id)
        await runner.set_batch_state(epub_id, **_meta_fields_only(meta))

    if meta.get("kind") != "polish":
        logger.error(
            "finalize_polish_batch_job: meta kind=%r is not 'polish' for %s "
            "— refusing to run", meta.get("kind"), epub_id,
        )
        return {"error": "wrong_kind"}

    # Idempotency: don't re-finalize a completed polish-batch. Accept both the
    # new terminal status ("finalized", matching the translate finalizer + the
    # completion banner) and the legacy "complete" so an in-flight batch written
    # by a prior app version still short-circuits across an in-place upgrade.
    if meta.get("status") in ("finalized", "complete"):
        logger.info(
            "finalize_polish_batch_job: %s already complete — skipping",
            epub_id,
        )
        return {"epub_id": epub_id, "status": "skipped_already_complete"}

    provider = meta["provider"]
    provider_batch_id = meta["provider_batch_id"]
    target_language = meta["target_language"]
    model = meta["model"]
    intensity = meta.get("intensity", "standard")
    custom_instructions = meta.get("custom_instructions", "")
    custom_id_map: dict = meta.get("custom_id_map") or {}
    bilingual_mode: bool = bool(meta.get("bilingual_mode", False))
    bilingual_order: str = str(meta.get("bilingual_order", "translation_first"))
    include_colophon: bool = bool(meta.get("include_colophon", False))
    include_analysis: bool = bool(meta.get("include_analysis", False))
    raw_chapter_targets: dict = meta.get("chapter_targets") or {}
    if not raw_chapter_targets:
        logger.info(
            "finalize_polish_batch_job: chapter_targets absent in batch_metadata"
            " — falling back to full-chapter rescue for all chapters of %s"
            " (likely in-flight job submitted before targeting was added)",
            epub_id,
        )
    paths = book_paths(epub_id)

    api_key = get_api_key(provider)
    if not api_key:
        err_msg = f"Missing API key for {provider} during polish finalize"
        await runner.set_state(job_id, status="failed", error=err_msg)
        await runner.set_batch_state(epub_id, status="failed", failed_at=time.time())
        return {"error": "no_api_key"}

    glossary_dict = existing_valid_glossary(paths)

    await runner.set_state(job_id, phase="fetching_results",
                           phase_label="Downloading results…")

    try:
        results = await asyncio.to_thread(
            fetch_batch_results,
            provider, provider_batch_id, api_key, epub_id=epub_id,
        )
    except Exception as exc:
        # Re-raise so _finalize_polish_batch_job_safe applies the shared
        # failure policy (bounded resume-retry instead of stranding the
        # batch row at ready_to_finalize with a dead job).
        logger.exception("fetch_batch_results failed for polish-batch %s", epub_id)
        raise RuntimeError(f"Could not fetch polish-batch results: {exc}") from exc

    for rec in results.usage_records:
        record_batch_usage(rec.get("model", model), rec.get("usage", {}))

    # D-084 fail-policy for polish-batch: mirrors the translate-batch guard in
    # finalize_batch_job.  Abort on output-cap truncation or a high chapter-miss
    # rate rather than silently realtime-rescuing hundreds of blocks at the
    # user's expense.
    #
    # Triggers (same thresholds as translate-batch):
    #   - Any chapter truncated (finish_reason=length) → output is partial.
    #   - More than 50% of submitted chapters missing → systemic batch failure.
    #
    # Below threshold: existing rescue path (_apply_polish_results_to_chapter)
    # handles legitimate per-request failures.
    _p_truncated: list[str] = []
    for _cid in getattr(results, "truncated_custom_ids", []) or []:
        _our_id = custom_id_map.get(_cid)
        if _our_id and _our_id not in _p_truncated:
            _p_truncated.append(_our_id)

    _p_total_unique = len(set(custom_id_map.values())) if custom_id_map else 0
    _p_returned_cids = set(results.text_by_custom_id or {})
    _p_chapters_with_result = {
        custom_id_map[_cid] for _cid in _p_returned_cids if _cid in custom_id_map
    }
    _p_missing = [
        _our_id for _our_id in dict.fromkeys(custom_id_map.values())
        if _our_id not in _p_chapters_with_result
    ]
    _p_miss_ratio = (
        len(_p_missing) / _p_total_unique if _p_total_unique > 0 else 0.0
    )
    _HIGH_MISS_RATIO_POLISH = 0.5
    # D-161 — bounded auto-rescue, mirroring finalize_batch_job. A small number
    # of truncated chapters (a stochastic model repetition loop on one sub-batch)
    # is healed by the per-block rescue below (_polish_single_block, one paragraph
    # per call — cannot truncate; a chapter that still can't be polished keeps its
    # already-translated draft). Abort only on systemic failure: more than
    # _AUTO_RESCUE_MAX_TRUNCATED_POLISH truncations, or >50% missing.
    _AUTO_RESCUE_MAX_TRUNCATED_POLISH = 2
    _p_systemic_failure = (
        _p_miss_ratio > _HIGH_MISS_RATIO_POLISH
        or len(_p_truncated) > _AUTO_RESCUE_MAX_TRUNCATED_POLISH
    )
    if (_p_truncated or _p_miss_ratio > _HIGH_MISS_RATIO_POLISH) and (
        not _p_systemic_failure
    ):
        logger.info(
            "finalize_polish_batch_job(auto-rescue): recovering %d truncated "
            "chapter(s) + %.0f%% missing via per-block rescue (epub_id=%s)",
            len(_p_truncated), _p_miss_ratio * 100, epub_id,
        )
    if _p_systemic_failure:
        _p_parts: list[str] = []
        _p_guidance: list[str] = []
        if _p_truncated:
            _p_parts.append(
                f"{len(_p_truncated)} chapter(s) truncated at output cap "
                f"(model hit MAX_TOKENS)"
            )
            _p_guidance.append(
                "This many chapters truncating at once signals a systemic issue "
                "(a model stuck in a repetition loop, or a misconfigured output "
                "cap) rather than one unlucky chapter — re-submit, and if it "
                "persists try a different model. A small number of truncations "
                "now auto-recovers without aborting."
            )
        if _p_miss_ratio > _HIGH_MISS_RATIO_POLISH:
            _p_parts.append(
                f"{len(_p_missing)}/{_p_total_unique} chapters "
                f"missing (>{int(_HIGH_MISS_RATIO_POLISH * 100)}% threshold)"
            )
            _p_guidance.append(
                "A high missing ratio signals a systemic batch/provider issue "
                "rather than a per-request hiccup — check provider status and "
                "re-submit."
            )
        err_msg = (
            "Batch finalize aborted — " + "; ".join(_p_parts) + ". "
            "Auto-rescue via realtime is disabled here to avoid silent cost "
            "surprises. " + " ".join(_p_guidance)
        )
        logger.error(
            "finalize_polish_batch_job: aborting epub_id=%s — %s",
            epub_id, "; ".join(_p_parts),
        )
        await runner.set_state(
            job_id, status="failed", phase="failed",
            error=err_msg,
            chapters_truncated=len(_p_truncated),
            # Polish batches are recoverable too (db.rs: submitted + a
            # provider_batch_id to re-fetch), so the same flag applies.
            recoverable=True,
        )
        await runner.set_batch_state(
            epub_id, status="failed", failed_at=time.time(),
            last_check_error=err_msg[:500],
        )
        return {
            "epub_id": epub_id,
            "status": "failed",
            "error": err_msg,
            "truncated": _p_truncated,
        }

    # Group polished blocks by chapter_id. Each batch-request returned
    # a JSON {"translations": [{"id": int, "html": str}, ...]}; we
    # accumulate translations across all batches that belong to the same
    # chapter. custom_id_map[cid] holds the real chapter_id; the cid
    # itself is a synthetic ASCII token (Anthropic regex constraint).
    polished_by_chapter: dict[str, list[dict]] = {}
    request_blocks: dict[str, int] = {}
    parse_failed_chapters: set[str] = set()
    # Whole-chapter rescues: parse-failed + provider-dropped chapters. Every
    # block in these gets redone with a realtime call — the bulk of the
    # "Applying" wait — so they drive the rescue-progress totals the UI shows.
    rescue_chapter_ids: set[str] = set()
    for cid, our_chapter_id in custom_id_map.items():
        text = results.text_by_custom_id.get(cid)
        if not text:
            # Missing or errored; rescue path will fill in via
            # _polish_single_block.
            rescue_chapter_ids.add(our_chapter_id)
            continue
        data = _extract_json(_strip_code_fences(text.strip()))
        translations = data.get("translations") if isinstance(data, dict) else None
        if not isinstance(translations, list):
            # JSON parse failed on the whole payload — but the individual blocks
            # usually survive. Recover them directly (free, no realtime call) so
            # one truncated/garbled block doesn't dump the whole chapter to
            # per-block rescue and burst the provider's rate limit. Only the
            # blocks salvage can't recover fall through to rescue, so this
            # chapter is NOT a whole-chapter rescue (kept out of
            # rescue_chapter_ids). See RESCUE_IMPROVEMENT_INVESTIGATION.md §A.
            salvaged = _salvage_polish_translations(text)
            if salvaged:
                logger.warning(
                    "Polish-batch finalize: JSON parse failed for %s — salvaged "
                    "%d block(s) from the raw response; only the rest will rescue",
                    cid, len(salvaged),
                )
                polished_by_chapter.setdefault(our_chapter_id, []).extend(salvaged)
                request_blocks[our_chapter_id] = max(
                    request_blocks.get(our_chapter_id, 0), len(salvaged))
                continue
            parse_failed_chapters.add(our_chapter_id)
            rescue_chapter_ids.add(our_chapter_id)
            logger.warning(
                "Polish-batch finalize: could not parse JSON for %s — "
                "rescue will fill missing blocks",
                cid,
            )
            continue
        _accepted = [t for t in translations
                     if isinstance(t, dict) and "id" in t and "html" in t]
        polished_by_chapter.setdefault(our_chapter_id, []).extend(_accepted)
        # Largest single REQUEST for this chapter, not the chapter's total. The
        # adaptive cap halves a request size, and a chapter split across three
        # sub-batches must not be told to halve their sum.
        request_blocks[our_chapter_id] = max(
            request_blocks.get(our_chapter_id, 0), len(_accepted))

    await runner.set_state(
        job_id, phase="reinserting",
        phase_label="Applying polish…",
        chapters_received=len(polished_by_chapter),
        chapters_parse_failed=len(parse_failed_chapters),
    )

    # Re-walk the source EPUB to map chapter_id → source bytes (for the
    # rescue path's source_context) and to know the spine order.
    book = safe_read_epub(paths.source)
    nav_order = {item_id: pos for pos, (item_id, _) in enumerate(book.spine)}
    # The book's own chapter names, for the completion warning. Built here
    # because the source EPUB is already open — the realtime path gets the same
    # thing as a pre-computed `chapter_labels` list from its caller.
    toc_map = _build_toc_title_map(book)
    source_by_chapter_id: dict[str, bytes] = {}
    chapter_iter: list[tuple[str, str, bytes]] = []
    for item in sorted(
        documents(book),
        key=lambda it: nav_order.get(it.get_id(), 999),
    ):
        chapter_id = item.get_id()
        chapter_name = item.get_name()
        # Mirror the submit path's resolver (B4 / part-2 review): try the
        # safe_id name, then the legacy plain-sanitised stem. Without the
        # fallback, a legacy-named book (WORK_DIR migrated from the predecessor
        # app) submits + bills every chapter but finds none here → the rebuild
        # ships the untranslated source, marked complete.
        translated_path = _resolve_translated_chapter_path(paths.chapters, chapter_id)
        if translated_path is None:
            continue
        chapter_iter.append((chapter_id, chapter_name, translated_path.read_bytes()))
        source_by_chapter_id[chapter_id] = item.get_content()

    paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    errors: list[dict] = []
    chapters_written = 0
    all_chapter_diffs: list[dict] = []
    # Same bookkeeping as the realtime loop. The batch screen is a journey rather
    # than a tile grid, so `failed_indices` has nothing to colour here — the
    # completion warning is where a batch user meets the count.
    failed_chapter_names: list[str] = []

    # Realtime-rescue progress (see _count_translatable_blocks_in_xhtml). The
    # denominator is known exactly upfront here: each whole-chapter rescue
    # redoes every translatable block in that chapter. Pre-scan gives the UI a
    # stable "paragraph X of Y" bar instead of a number that jumps per chapter.
    raw_by_chapter_id = {cid: raw for cid, _name, raw in chapter_iter}
    rescue_blocks_total = sum(
        _count_translatable_blocks_in_xhtml(raw_by_chapter_id[cid])
        for cid in rescue_chapter_ids if cid in raw_by_chapter_id
    )
    rescue_chapters_total = sum(
        1 for cid in rescue_chapter_ids if cid in raw_by_chapter_id
    )
    rescue_blocks_done = 0
    if rescue_chapters_total:
        await runner.set_state(
            job_id,
            rescue_active=True,
            rescue_chapters_total=rescue_chapters_total,
            rescue_blocks_total=rescue_blocks_total,
            rescue_blocks_done=0,
            rescue_block_ts=time.time(),
        )

    async def _advance_rescue_progress(n_blocks: int) -> None:
        # A whole-chapter rescue (Phase B) completes its blocks in one step, so
        # advance the "Applying" counter by the chapter's block count at once.
        # Best-effort write with a short timeout so SQLite contention never
        # stalls the finalize.
        nonlocal rescue_blocks_done
        rescue_blocks_done += n_blocks
        try:
            await asyncio.wait_for(
                runner.set_state(
                    job_id,
                    rescue_blocks_done=rescue_blocks_done,
                    rescue_blocks_total=max(rescue_blocks_total, rescue_blocks_done),
                    rescue_block_ts=time.time(),
                ),
                timeout=2.0,
            )
        except Exception as exc:
            logger.warning(
                "polish rescue progress-write failed (%s) — continuing", exc,
            )

    for idx, (chapter_id, chapter_name, raw_content) in enumerate(chapter_iter, start=1):
        # Cooperative cancellation between chapters — mirrors the translate
        # finalizer (H3). Finalize tasks are not in the sidecar jobs dict,
        # so task.cancel() can't reach them; the DB flag is the only
        # signal. Without this check, a cancel during polish finalize kept
        # spending on realtime rescue and the completion write later
        # overwrote the user's 'cancelled' status with 'complete'.
        if await runner.is_cancelled(job_id):
            logger.info(
                "Polish-batch finalize for %s cancelled at chapter %d/%d",
                epub_id, idx, len(chapter_iter),
            )
            await runner.set_batch_state(epub_id, status="cancelled")
            await runner.set_state(job_id, status="cancelled",
                                   phase="cancelled",
                                   current_chapter=idx - 1)
            return {"epub_id": epub_id, "status": "cancelled",
                    "chapters_completed": idx - 1}

        if job_id:
            await runner.set_state(job_id, phase="reinserting",
                                   current_chapter=idx,
                                   total_chapters=len(chapter_iter))

        sid = safe_id(chapter_id)
        xhtml_path = paths.polish_chapters / f"{sid}.xhtml"
        if xhtml_path.exists() and not _polish_chapter_failed(paths, sid):
            # Already finalised on a previous attempt of this same job
            # OR pre-written by submit (resume / non-translatable / skip
            # decision). Either way, leave it alone. The stamp is what
            # separates those legitimate done-markers from a failed
            # attempt's draft — same F3 collision as the realtime loop,
            # same shape, one floor down.
            continue

        chapter_diffs: list[PolishBlockChange] = []
        failed_marker = False
        try:
            if chapter_id in rescue_chapter_ids:
                # Whole chapter came back garbled/absent and salvage recovered
                # nothing → re-polish it in ONE call (a couple of sub-batches)
                # instead of ~50 per-block realtime calls that burst the
                # provider's RPM cap. Cheaper, keeps full-chapter context, and
                # polish_chapter_blocks self-rescues only what IT can't parse.
                # See RESCUE_IMPROVEMENT_INVESTIGATION.md §B.
                polished_xhtml, chapter_diffs = await polish_chapter_blocks(
                    xhtml_bytes=raw_content,
                    target_language=target_language,
                    intensity=intensity,
                    model=model,
                    glossary=glossary_dict,
                    custom_instructions=custom_instructions,
                    source_xhtml_bytes=source_by_chapter_id.get(chapter_id),
                )
                await _advance_rescue_progress(
                    _count_translatable_blocks_in_xhtml(raw_content))
            else:
                polished_blocks = polished_by_chapter.get(chapter_id, [])
                raw_ids = raw_chapter_targets.get(chapter_id)
                target_block_ids = set(raw_ids) if raw_ids else None
                polished_xhtml, chapter_diffs = await _apply_polish_results_to_chapter(
                    raw_xhtml_bytes=raw_content,
                    polished_blocks=polished_blocks,
                    target_language=target_language,
                    intensity=intensity,
                    model=model,
                    glossary_dict=glossary_dict,
                    source_xhtml_bytes=source_by_chapter_id.get(chapter_id),
                    target_block_ids=target_block_ids,
                    chapter=chapter_name or chapter_id,
                    paths=paths,
                    chapter_id=chapter_id,
                    request_blocks=request_blocks.get(chapter_id, 0),
                )
        except Exception as exc:
            errors.append({"chapter_id": chapter_id, "error": str(exc)})
            logger.exception(
                "Polish-batch finalize: %s failed — keeping draft",
                chapter_id,
            )
            polished_xhtml = raw_content.decode("utf-8", errors="replace")
            failed_marker = True

        write_text_atomic(xhtml_path, polished_xhtml)
        if failed_marker:
            _mark_polish_chapter_failed(paths, sid, errors[-1]["error"])
            failed_chapter_names.append(
                _chapter_display_name(toc_map, chapter_name, chapter_id))
        else:
            _clear_polish_chapter_failed(paths, sid)
        chapters_written += 1

        if chapter_diffs:
            _write_chapter_polish_diff(paths, sid, chapter_id, chapter_name, chapter_diffs)
            all_chapter_diffs.append({
                "chapter_id": chapter_id,
                "chapter_name": chapter_name,
                "changes": chapter_diffs,
            })

    if all_chapter_diffs:
        _write_book_polish_diff(paths, all_chapter_diffs)

    if rescue_chapters_total:
        # Realtime rescue done — drop the flag so the UI stops showing the
        # rescue detail and the final block count is recorded.
        await runner.set_state(
            job_id, rescue_active=False, rescue_blocks_done=rescue_blocks_done,
        )

    # ─── Phase B: re-review the polished text (D-139) ─────────────────────
    # Mirrors the sync loop. Phase A ran during submit; this re-judges only
    # the chapters the batch actually changed so the afterword + before→after
    # report reflect the polished book. source_by_chapter_id / chapter_iter
    # were rebuilt above from the source EPUB.
    after_critic_results: dict[str, "CriticResult | None"] = {}
    if include_analysis:
        try:
            after_critic_results = await _run_post_polish_critic(
                runner=runner, job_id=job_id, paths=paths,
                doc_items=chapter_iter,
                changed_chapter_ids={d["chapter_id"] for d in all_chapter_diffs},
                source_by_chapter_id=source_by_chapter_id,
                glossary_dict=glossary_dict,
                target_language=target_language,
                source_language=book.language or "",
            )
        except Exception as exc:
            logger.warning(
                "Post-polish review failed (%s) — afterword falls back to pre-polish",
                exc,
            )

    # ─── Rebuild the polished EPUB (mirrors _run_polish_chapter_loop_and_build
    # rebuild block; refactor candidate for FAS-future). ──────────────────
    await runner.set_state(
        job_id, phase="rebuilding_epub",
        phase_label="Building output…",
    )

    book_meta = enrich_meta_if_needed(paths)
    base = build_output_filename(book_meta, target_language)
    polish_filename = (
        base[:-5] + " (Polished).epub" if base.lower().endswith(".epub")
        else base + " (Polished).epub"
    )
    output_path = paths.root / polish_filename
    if book_meta.get("polish_output_filename") != polish_filename:
        book_meta["polish_output_filename"] = polish_filename
        save_meta(paths, book_meta)

    rebuild_book = safe_read_epub(paths.source)
    if bilingual_mode and not rebuild_book.get_item_with_href("libyx-bilingual.css"):
        rebuild_book.add_item(make_bilingual_css_item())
    for item in documents(rebuild_book):
        saved = paths.polish_chapters / f"{safe_id(item.get_id())}.xhtml"
        if saved.exists():
            if bilingual_mode:
                source_bytes = item.get_content()
                polished_bytes = saved.read_bytes()
                bilingual_bytes = apply_bilingual_expansion(
                    source_bytes, polished_bytes, order=bilingual_order,
                    css_href=css_href_for_chapter(item.get_name()),
                )
                item.set_content(bilingual_bytes)
            else:
                item.set_content(saved.read_bytes())

    _agg = current_aggregator()
    _finalize_usage = _agg.snapshot() if _agg is not None else None
    # Critic ran in the submit-job's aggregator (different asyncio task context).
    # Read the on-disk snapshots written by polish_book_batch_job; fall
    # back to the live aggregator if the files are absent (sync-polish
    # path or first-run-before-bridge-existed).
    _critic_stats = None
    if paths.critic_snapshot.exists():
        try:
            _critic_stats = json.loads(
                paths.critic_snapshot.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            pass
    if _critic_stats is None and _agg is not None:
        _critic_stats = _agg.critic_snapshot()
    # Merge submit-side critic-LLM tokens with finalize-side rebuild
    # tokens so polish_summary.json reflects the full per-job spend.
    _submit_usage: dict[str, dict[str, int]] = {}
    if paths.polish_submit_usage.exists():
        try:
            _submit_usage = json.loads(
                paths.polish_submit_usage.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            _submit_usage = {}
    _usage = merge_usage_snapshots(_submit_usage, _finalize_usage) or None
    polish_stats = _build_run_stats(
        await runner.get_state(job_id), kind="polish",
        critic_stats=_critic_stats,
        realign_stats=_agg.realign_snapshot() if _agg is not None else None,
        usage_by_model=_usage,
        include_colophon=include_colophon,
        bilingual=bilingual_mode,
    )
    translate_stats = _load_production_summary(paths)
    if include_colophon:
        _try_inject_colophon(
            rebuild_book,
            paths=paths,
            target_language=target_language,
            translate_stats=translate_stats,
            polish_stats=polish_stats,
        )
    if include_analysis:
        # Phase A ran during submit (a separate task); reload its critic.json
        # files from disk to build the afterword. doc_items only needs the
        # (id, name) pair here — bytes are unused by the helper.
        _aw_doc_items = [
            (it.get_id(), it.get_name(), b"")
            for it in documents(rebuild_book)
        ]
        _aw_critic = {
            safe_id(cid): load_persisted_critic(paths, safe_id(cid))
            for cid, _name, _ in _aw_doc_items
        }
        # Prefer the post-polish verdict (Phase B) for chapters that changed.
        _aw_critic.update(after_critic_results)
        _try_inject_analysis_afterword(
            rebuild_book,
            doc_items=_aw_doc_items,
            critic_results=_aw_critic,
            target_language=target_language,
        )
    await translate_book_toc(rebuild_book, target_language, model, glossary_dict,
                             cache_path=paths.toc_titles)
    epub_safe_write(rebuild_book, output_path, target_language=target_language)

    # ebooklib's write_epub() strips <head> children — restore them.
    # Polish-batch finalize is a separate code path from realtime polish;
    # both need this fix.
    reinject_heads_in_output_epub(
        output_path,
        paths.source,
        extra_css_hrefs=["libyx-bilingual.css"] if bilingual_mode else [],
    )

    norm_result = _try_normalize_asterisks(
        original_path=paths.source, output_path=output_path,
    )
    _save_polish_summary(paths, polish_stats)
    _post_normalize_finalise(
        paths=paths, output_path=output_path,
        target_language=target_language,
        translate_stats=translate_stats, polish_stats=polish_stats,
        norm_result=norm_result,
        bilingual_mode=bilingual_mode,
    )

    # Copy the finished EPUB to the destination the user picked in the save
    # dialog at submit time. The internal copy stays in the work dir for the
    # polishable-books scan and crash-resume. Mirrors realtime polish
    # (_handle_start_polish in cli/sidecar.py).
    final_output_path = output_path
    user_output_path = meta.get("output_path")
    if user_output_path and str(user_output_path) != str(output_path):
        import shutil
        try:
            user_dest = Path(user_output_path)
            user_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output_path, user_dest)
            final_output_path = user_dest
            logger.info(
                "finalize_polish_batch_job: copied polished EPUB to %s",
                user_dest,
            )
        except OSError as exc:
            logger.warning(
                "finalize_polish_batch_job: copy to user output_path %s "
                "failed: %s — file remains at %s",
                user_output_path, exc, output_path,
            )

    # Terminal status MUST match the translate finalizer ("finalized" + a
    # finalized_at): get_finalized_batches (db.rs) drives the boot/idle
    # completion banner off `status='finalized'`, so a polish batch that
    # finalized while the app was closed would otherwise complete silently with
    # no "reveal file" banner. (Library "completed" already worked via the job
    # row's status='complete'; only the banner was missed.)
    _polish_finalized_at = time.time()
    await runner.set_batch_state(
        epub_id, status="finalized", finalized_at=_polish_finalized_at,
    )
    save_batch_metadata(
        paths, {**meta, "status": "finalized", "finalized_at": _polish_finalized_at},
    )

    # H13: surface partial provider expiry — chapters missing from the
    # expired batch kept their translated draft or were rescued in
    # realtime, but the user must know the polish coverage is partial.
    _expiry_warning = None
    if meta.get("last_provider_status") == STATUS_EXPIRED:
        _expiry_warning = (
            f"Polish batch partially expired at {provider} — chapters "
            f"missing from the returned results kept their translated "
            f"draft or were re-polished via realtime rescue."
        )

    _cost_usd = _job_completion_cost_usd(
        polish_stats, paths, include_glossary=False,
    )
    # Two independent warnings share one `error` slot. When both apply the
    # combined form goes out as plain text with no key — resolveError falls back
    # to `error` then, and an i18n key cannot carry a sentence that isn't in its
    # template. Rare pairing: a partly-expired batch that ALSO had chapters raise
    # during reinsertion.
    _warning = _polish_failure_warning(failed_chapter_names)
    if _expiry_warning:
        _warning = (
            {"error": f"{_warning['error']} {_expiry_warning}"}
            if _warning else {"error": _expiry_warning}
        )
    await runner.set_state(
        job_id, status="complete", phase="done",
        phase_label="Polish ready",
        output_path=str(final_output_path),
        errors=errors,
        chapters_written=chapters_written,
        **_usage_snapshot_kwargs(),
        **({"cost_usd": _cost_usd} if _cost_usd is not None else {}),
        **_warning,
    )

    return {
        "epub_id": epub_id,
        "status": "complete",
        "chapters_written": chapters_written,
        "output_path": str(final_output_path),
    }


# ---------- Pass 2 (batch): submit ------------------------------------------

async def translate_book_batch_job(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    target_language: str,
    model: str,
    glossary_mode: str = "unknown",
    output_path: "Path | None" = None,
    bilingual_mode: bool = False,
    bilingual_order: str = "translation_first",
    temperature: float | None = None,
    skip_boilerplate: bool = True,
    include_colophon: bool = False,
    custom_instructions: str = "",
    review_translation: bool = False,
    review_model: str | None = None,
    chapter_overrides: "dict[str, bool] | None" = None,
    name_policy: str | None = None,
) -> dict:
    """Submit a marker-based batch translation; return immediately.

    Once submitted, control passes to the cron-driven poll_batch_jobs task,
    which checks every 30s and bumps next_check_at adaptively. When the
    provider reports completion, the poller enqueues finalize_batch_job to
    fetch results, run recovery, and rebuild the EPUB.
    """
    _install_usage_aggregator()

    # Early cancellation check — catches jobs that were queued and then
    # cancelled before the worker picked them up.
    if await runner.is_cancelled(job_id):
        logger.info("Batch job %s cancelled before submit", job_id)
        await runner.set_state(job_id, status="cancelled", phase="cancelled")
        return {"status": "cancelled"}

    paths = book_paths(epub_id)
    if not paths.source.exists():
        await runner.set_state(job_id, status="failed",
                               **_err(f"Source EPUB missing: {paths.source}", "error.sourceEpubMissing", path=str(paths.source)))
        raise RuntimeError(f"Source EPUB missing: {paths.source}")

    # Persist the target language so the polish pass can recover it without a
    # UI choice (polish re-writes the existing translation in the same language).
    persist_book_target_language(paths, target_language)
    # Freeze the global quote-typography choice onto the book so every finalize
    # and any later polish inherit it (feature N1a).
    persist_book_quote_typography(paths, read_ui_flag("quote_typography"))

    # Drop any stale prompt record from a previous run so the "Show the prompt"
    # panel shows "preparing…" during this run's prep, not last run's prompt.
    # A fresh record is written after this run's submit succeeds (below).
    from app.prompt_record import clear_translate_prompt_record
    clear_translate_prompt_record(paths)

    # A custom id is outside MODELS, so find_model would reject it below as
    # "Unknown model id: custom/qwen3:8b" — technically the block that keeps
    # batch off a custom endpoint, but it reads as if the user mistyped
    # something. Name the actual reason first; the frontend already says the
    # same thing on the batch card (batch.notSupportedCustomEndpoint).
    if is_custom_model(model):
        msg = ("Batch discounts are only available on the built-in models. "
               "Your own endpoint runs in real time.")
        await runner.set_state(job_id, status="failed",
                               **_err(msg, "batch.notSupportedCustomEndpoint"))
        raise RuntimeError(msg)

    model_def = find_model(model)
    if model_def is None:
        await runner.set_state(job_id, status="failed",
                               **_err(f"Unknown model id: {model}", "error.unknownModelId", model=model))
        raise RuntimeError(f"Unknown model id: {model}")

    provider = model_def.provider
    if not supports_batch(provider):
        await runner.set_state(
            job_id, status="failed",
            **_err(f"Provider {provider!r} has no batch API integration. "
                   "Pick a Mistral or Claude model, or use Realtime.",
                   "error.batchNotSupportedByProvider", provider=provider),
        )
        raise RuntimeError(f"Batch mode unsupported for provider {provider!r}")

    api_key = get_api_key(provider)
    if not api_key:
        env_var = "MISTRAL_API_KEY" if provider == "mistral" else "ANTHROPIC_API_KEY"
        await runner.set_state(job_id, status="failed",
                               **_err(f"Missing {env_var} in environment",
                                      "error.apiKeyMissingInEngine", envVar=env_var))
        raise RuntimeError(f"Missing API key for provider {provider!r}")

    # Fix C step 2 — submit-skip on retry. If a previous attempt of this
    # same job already submitted a batch to the provider (metadata records
    # "submitted" / "polling" / "ready_to_finalize"), return early with
    # the existing provider_batch_id. Without this, a retry would call
    # submit_batch_job again, the provider would create a SECOND batch,
    # and the user would be billed for both —
    # see Fix C investigation §3.1 for the failure mode.
    #
    # This must run before reading source.epub, extracting markers, or
    # any other work that would otherwise be re-done on every retry.
    existing_meta = await runner.get_batch_state(epub_id)
    row_was_missing = not existing_meta
    if row_was_missing:
        existing_meta = load_batch_metadata(paths) or {}
    existing_status = existing_meta.get("status")
    existing_pbid = existing_meta.get("provider_batch_id")
    if existing_pbid and existing_status in {
        "submitted", "polling", "ready_to_finalize",
    }:
        logger.info(
            "translate_book_batch_job: batch already in flight for %s "
            "(status=%s, provider_batch_id=%s) — skipping resubmit",
            epub_id, existing_status, existing_pbid,
        )
        if row_was_missing:
            # The mirror was good enough to refuse a second bill; it is good
            # enough to put the row back. Without this the skip tells the UI a
            # batch is in flight and leaves the poll loop nothing to poll.
            await _restore_batch_state_from_mirror(
                runner, epub_id, existing_meta)
        await runner.set_state(
            job_id, status="running", phase="batch_submitted",
            epub_id=epub_id, target_language=target_language, model=model,
            provider=provider, mode="batch", glossary_mode=glossary_mode,
            provider_batch_id=existing_pbid,
            total_chapters=existing_meta.get("total_chapters", 0),
        )
        return {
            "epub_id": epub_id,
            "provider_batch_id": existing_pbid,
            "total_chapters": existing_meta.get("total_chapters", 0),
            "skipped_resubmit": True,
        }

    # Pre-submit model liveness (D-120): catch a retired/invalid model id
    # before paying the batch round-trip and reading the whole EPUB. Runs only
    # on the new-submit path (after the resubmit-skip above) so a resume of an
    # already-submitted batch is never blocked. Fails fast on a definitive dead
    # signal; fail-open (proceeds) on any inconclusive/transient result.
    try:
        await assert_models_live([(model, provider)], want_batch=True)
    except ModelUnavailableError as exc:
        await runner.set_state(job_id, status="failed", error=str(exc))
        raise

    glossary = _with_name_policy(
        await _ranked_glossary_async(
            runner, job_id, paths, existing_valid_glossary(paths), target_language), name_policy)

    await runner.set_state(
        job_id, status="running", phase="reading_epub",
        phase_label="Reading book…",
        epub_id=epub_id, target_language=target_language, model=model,
        provider=provider, mode="batch", glossary_mode=glossary_mode,
        translate_temperature=temperature,
    )

    doc_items, landmarks_map, toc_map, fixed_layout_flag = _read_spine_documents(
        paths.source,
    )

    # Fixed-layout warning (Step 4) — emit before any other preflight so
    # the user sees it even if the unreachable-prose check fails the job.
    if fixed_layout_flag:
        logger.warning(
            "[%s] fixed-layout EPUB detected (rendition:layout=pre-paginated). "
            "Libyx outputs reflowable EPUB; original page layout will not be "
            "preserved.", job_id,
        )
        await runner.set_state(job_id, fixed_layout=True)

    # Preflight: bail before paying batch-submit cost on books whose body
    # prose is in containers Libyx's selector can't reach. Same rationale
    # as `translate_book_job`: silent ~empty output is worse than a clear
    # refusal that points at the Calibre workaround. Proportional — only
    # hard-refuse when the unreachable share is dominant (see
    # assess_unreachable_prose); a negligible tail is passed through verbatim.
    unreachable, _reach, _unreach, refuse_unreachable = assess_unreachable_prose(
        doc_items, landmarks_map, toc_map=toc_map, skip_boilerplate=skip_boilerplate,
    )
    if unreachable and refuse_unreachable:
        err = UnreachableProseError(unreachable)
        await runner.set_state(job_id, status="failed", error=str(err))
        raise err
    if unreachable:
        _total = _reach + _unreach
        logger.warning(
            "[%s] batch: %d chapter(s) hold unreachable prose (%d chars, "
            "%.1f%% of body) — below refuse threshold; passing through "
            "verbatim: %s", job_id, len(unreachable), _unreach,
            100.0 * _unreach / _total if _total else 0.0,
            [name for _cid, name, _ch in unreachable[:5]],
        )
        await runner.set_state(
            job_id,
            unreachable_chapters=[
                {"chapter_id": cid, "name": name, "chars": chars}
                for cid, name, chars in unreachable
            ],
        )

    # Large-chapter preflight (informational). Same shape as the realtime
    # path so the UI can render the warning uniformly across modes — but NOT the
    # same batch count: this path splits on the provider-gated cap (D-313), so
    # the estimate has to be told which one, or it reports 5 batches where the
    # run will make 2.
    large_chapters = find_large_chapters(
        doc_items, landmarks_map, toc_map=toc_map, skip_boilerplate=skip_boilerplate,
        max_blocks=_translate_sub_batch_max_blocks(model),
    )
    if large_chapters:
        logger.warning(
            "[%s] large-chapter preflight (batch): %d chapter(s) > 200 KB: %s",
            job_id, len(large_chapters),
            [(name, f"{kb} KB", f"{batches} batches")
             for _cid, name, kb, batches in large_chapters[:5]],
        )
        await runner.set_state(
            job_id,
            large_chapters=[
                {"chapter_id": cid, "name": name,
                 "size_kb": kb, "estimated_batches": batches}
                for cid, name, kb, batches in large_chapters
            ],
        )

    await runner.set_state(job_id, phase="extracting_markers",
                           total_chapters=len(doc_items))

    # Pre-write any chapter that has nothing to translate (front matter pages,
    # image-only chapters, or EPUB 3 semantic-skip sections like rearnotes /
    # index / bibliography) so the final rebuild step finds them and uses
    # them verbatim. Only chapters with at least one marker AND no semantic
    # skip-marker are sent to the batch.
    #
    # The semantic-skip check runs first so we don't waste a marker-extract
    # pass on a 600-paragraph index just to discard it (and avoid the
    # downstream truncation cascade in finalize_batch_job).
    paths.chapters.mkdir(parents=True, exist_ok=True)
    chapters: list[dict] = []
    skipped_non_translatable = 0
    skipped_chapter_names: list[str] = []
    reused_chapters = 0
    _ch_idx = 0
    for chapter_id, chapter_name, raw_content in doc_items:
        skip, reason = chapter_skip_decision(
            chapter_id, chapter_name, raw_content,
            landmarks_map=landmarks_map, toc_map=toc_map,
            skip_boilerplate=skip_boilerplate, overrides=chapter_overrides,
        )
        if skip:
            log_method = (
                logger.warning if reason and "ambiguous" in reason
                else logger.info
            )
            log_method(
                "Chapter %s (epub:type='%s'): non-translatable section, "
                "skipping batch submission",
                chapter_name, reason,
            )
            # Only write the source through when there is no file yet. Realtime
            # runs its resume-skip BEFORE the classifier, so a chapter an earlier
            # run translated survives a later change of the classifier's mind
            # there (skip_boilerplate toggled, heuristic changed); batch wrote
            # the source straight over it and the paid translation was gone.
            # The chapter stays in skipped_chapter_names either way: that list is
            # this run's record of what it did NOT translate, and emptying it on
            # every resume would strip the chapter review view of the only
            # evidence it has for "the user skipped this" (chapter_status
            # ._unchanged_intent). A preserved translation is not mislabelled by
            # that — compute_chapter_states compares content first and reports it
            # as translated, so the intent lookup is never reached.
            _skip_path = paths.chapters / f"{safe_id(chapter_id)}.xhtml"
            if not _skip_path.exists():
                write_bytes_atomic(_skip_path, raw_content)
            skipped_non_translatable += 1
            skipped_chapter_names.append(chapter_name)
            continue

        # Resume-skip (BS). A chapter that already has a file in chapters/ is
        # reused verbatim by finalize — its `else` branch leaves an existing
        # file alone, and the Fix C guard above it skips any chapter that is
        # already complete. Submitting it anyway buys a translation that is
        # then thrown away unread: a targeted re-do paid for the whole book and
        # updated one chapter, and every resume of a half-finished book re-paid
        # for the chapters it had. This is the realtime path's resume-skip
        # (`xhtml_path.exists()`, see translate_book_job) — batch was the only
        # mode that walked the whole spine regardless of what was on disk.
        #
        # File EXISTENCE, not _chapter_is_complete, deliberately:
        #   * it is the predicate the UI already prices against — the picker
        #     calls anything with a file "reused for free" (chapter_status
        #     .compute_chapter_states returns STATE_MISSING only when the file
        #     is absent), so the estimate and the bill now agree;
        #   * _chapter_is_complete requires a <p>, which a div-bodied chapter
        #     (D-198) never has — that is bug-hunt finding E2, and reusing the
        #     predicate here would re-bill exactly those chapters;
        #   * it is what the chapter review view is built on: re-doing a chapter
        #     means deleting its file (invalidate_chapters_for_retranslate),
        #     which is the same act in both modes.
        #
        # Deliberately NOT added to skipped_chapter_names: that list is the
        # run's record of what it passed through UNTRANSLATED, and
        # chapter_status._unchanged_intent reads it as "the user chose to skip
        # this". A reused chapter holds a translation; naming it there would
        # make the review view report it as skipped.
        chapter_path = paths.chapters / f"{safe_id(chapter_id)}.xhtml"
        if chapter_path.exists():
            reused_chapters += 1
            # Counted as translatable: total_translatable_chapters is the
            # BOOK's translatable-chapter count (Rust reads it as chapter_count
            # for the polish estimate, the colophon prints it as "x of y"), not
            # this run's submit count — D-172. Leaving reused chapters out
            # would shrink the book every time it was resumed.
            _ch_idx += 1
            continue

        elements, marked_text, _root = extract_chapter_markers(raw_content)
        if not elements or not marked_text.strip():
            write_bytes_atomic(
                paths.chapters / f"{safe_id(chapter_id)}.xhtml", raw_content,
            )
            continue
        # Split large chapters into sub-batches bounded by BOTH marker count and
        # char budget so output stays within the model's per-request output-token
        # cap. Count alone assumes ~200 tokens/block; a dense literary chapter
        # (D-146: Slovenian/Haiku) runs ~5× higher and blew the 64000-token cap
        # mid-stream, aborting the whole batch. The char budget splits such
        # chapters before that happens — and it is the ONLY one of the two that
        # does, which is why the count cap is provider-gated (D-313): on a
        # provider that re-bills the system prefix every call, splitting more
        # finely than output safety requires is pure tax. Measured over the
        # library: 4 204 sub-batches → 3 045, none above the char budget.
        sub_texts = _split_marked_text(
            marked_text, _translate_sub_batch_max_blocks(model),
            max_chars_per_sub=_sub_batch_char_budget(model, target_language),
        )
        for sub_idx, sub_text in enumerate(sub_texts):
            chapters.append({
                "chapter_id": chapter_id,
                "chapter_name": chapter_name,
                "marked_text": sub_text,
                "ch_idx": _ch_idx,
                "sub_batch_idx": sub_idx,
                "sub_batch_total": len(sub_texts),
            })
        _ch_idx += 1

    if skipped_non_translatable:
        logger.info(
            "Pre-skipped %d non-translatable chapter(s); %d sent to batch",
            skipped_non_translatable, len(chapters),
        )
    if reused_chapters:
        logger.info(
            "Resume-skipped %d already-translated chapter(s); %d sub-batch(es) "
            "sent to the provider for %s",
            reused_chapters, len(chapters), epub_id,
        )

    if not chapters:
        if reused_chapters:
            # Every selected chapter was already on disk. Before the resume-skip
            # this was unreachable — the loop submitted (and billed) the whole
            # book — but it is a flow the picker openly offers ("all N reused"),
            # so it must not fail. There is nothing to submit and nothing to pay
            # for; hand back the book that is already built. Mirrors
            # polish_book_batch_job's empty-chapter_specs branch, EXCEPT for its
            # no-output case: that one ends the job at status="skipped", which
            # neither is_terminal (lib.rs) nor the frontend's terminal check
            # counts as an ending, so the progress screen would spin forever.
            # Chapters complete with no assembled EPUB (a run interrupted
            # between the chapter writes and the rebuild) therefore fails with
            # an actionable message instead — still without creating a batch,
            # so it costs nothing either way.
            _existing_output: "Path | None" = None
            for _candidate in (
                resolve_output_path(paths, target_language), paths.output,
            ):
                if _candidate.exists():
                    _existing_output = _candidate
                    break
            if (
                _existing_output is not None
                and output_path is not None
                and str(output_path) != str(_existing_output)
            ):
                import shutil
                try:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(_existing_output, output_path)
                    _existing_output = output_path
                except OSError as exc:
                    logger.warning(
                        "translate_book_batch_job: copy to user output_path %s "
                        "failed: %s", output_path, exc,
                    )
            logger.info(
                "translate_book_batch_job: nothing to submit for %s — all %d "
                "translatable chapter(s) already translated; no batch created "
                "(output=%s)", epub_id, reused_chapters, _existing_output,
            )
            if _existing_output is None:
                _no_output_msg = (
                    "Every chapter is already translated, but this book has no "
                    f"assembled EPUB yet. Nothing was sent to {provider} and "
                    "nothing was charged — run it once in Realtime to build "
                    "the file from the chapters you already paid for."
                )
                await runner.set_state(
                    job_id, status="failed", phase="done",
                    epub_id=epub_id, mode="batch",
                    total_translatable_chapters=_ch_idx,
                    reused_chapters=reused_chapters,
                    **_err(_no_output_msg,
                           "error.batchAllTranslatedNoEpub",
                           provider=provider),
                )
                return {
                    "epub_id": epub_id,
                    "status": "failed",
                    "reused_chapters": reused_chapters,
                    "submitted_requests": 0,
                    "error": _no_output_msg,
                }
            await runner.set_state(
                job_id,
                status="complete",
                # No phase_label: the translate completions all leave it unset
                # (an unmapped string would ship untranslated to the UI —
                # _PHASE_LABEL_KEYS is what carries the i18n key, D-216).
                phase="done",
                epub_id=epub_id, target_language=target_language, model=model,
                provider=provider, mode="batch", glossary_mode=glossary_mode,
                total_translatable_chapters=_ch_idx,
                skipped_non_translatable=skipped_non_translatable,
                reused_chapters=reused_chapters,
                skipped_chapter_names=skipped_chapter_names,
                output_path=str(_existing_output),
            )
            return {
                "epub_id": epub_id,
                "status": "complete",
                "reused_chapters": reused_chapters,
                "submitted_requests": 0,
                "output_path": str(_existing_output),
            }
        await runner.set_state(job_id, status="failed",
                               **_err("EPUB has no translatable leaf elements",
                                      "error.epubNoReadableText"))
        raise RuntimeError("No translatable chapters")

    await runner.set_state(job_id, phase="submitting_batch",
                           # _ch_idx is the translatable-CHAPTER count; `chapters`
                           # is the flattened sub-batch list (one entry per split
                           # piece), so len(chapters) over-counts any book with
                           # large split chapters — e.g. 36 chapters → 51 sub-batches,
                           # yielding the impossible translatable(51) > total(37).
                           # production_summary surfaces this, and the polish cost
                           # estimate reads it as book.chapter_count (inflating the
                           # cache/critic terms). Use the real chapter count (D-172).
                           total_translatable_chapters=_ch_idx,
                           skipped_non_translatable=skipped_non_translatable,
                           # Chapters reused from disk instead of re-submitted.
                           # Kept separate from skipped_* so the run's own record
                           # still distinguishes "passed through untranslated"
                           # from "already translated, not paid for again".
                           reused_chapters=reused_chapters,
                           skipped_chapter_names=skipped_chapter_names)

    try:
        # F5: capture the batch id even if a cancel lands during the submit.
        (provider_batch_id, custom_id_map), _cancelled_mid_submit = \
            await _submit_batch_no_orphan(asyncio.to_thread(
                submit_batch_job,
                provider=provider,
                model=model,
                chapters=chapters,
                target_language=target_language,
                glossary=glossary,
                api_key=api_key,
                temperature=temperature,
                custom_instructions=custom_instructions,
            ))
    except Exception as exc:
        logger.exception("Batch submit failed for %s", epub_id)
        await runner.set_state(job_id, status="failed",
                               **_err(f"Batch submit to {provider} was not confirmed — "
                                      f"the batch may or may not have been created: {exc}",
                                      "error.batchSubmitFailed", provider=provider, exc=str(exc)))
        raise

    # Record the exact system prompt the model was steered by, for the in-app
    # "Show the prompt" transparency panel. Best-effort and self-contained
    # (the helper swallows its own errors) — never blocks a submitted batch.
    from app.prompt_record import write_batch_translate_prompt_record
    write_batch_translate_prompt_record(
        paths,
        job_id=job_id,
        provider=provider,
        model=model,
        target_language=target_language,
        glossary=glossary,
        custom_instructions=custom_instructions,
    )

    # Write provider_batch_id to disk immediately — before any await — so
    # a sidecar SIGTERM in the window between submit and _set_batch_meta
    # doesn't lose the batch ID. The submit-skip check (above) already
    # falls back to load_batch_metadata when SQLite state is empty (Fix C / D-004),
    # so this early disk write is what closes the double-billing race.
    # The full save_batch_metadata call below overwrites this with the
    # complete payload (next_check_at, poll_step, total_chapters, etc.);
    # both writes are atomic (tmp+replace) and idempotent.
    submitted_at = time.time()
    try:
        save_batch_metadata(paths, {
            "epub_id":           epub_id,
            "job_id":            job_id,
            "provider":          provider,
            "provider_batch_id": provider_batch_id,
            "model":             model,
            "target_language":   target_language,
            "custom_id_map":     custom_id_map,
            "status":            "submitted",
            "submitted_at":      submitted_at,
        })
    except Exception as exc:
        # The batch was already submitted to the provider but we couldn't
        # persist the batch_id. Without it we can't poll, finalize, or even
        # cancel — the batch is orphaned at the provider and will silently
        # bill. Fail loudly so the user knows to cancel manually.
        logger.exception(
            "ORPHAN BATCH: submitted to %s but save_batch_metadata failed. "
            "provider_batch_id=%s epub=%s",
            provider, provider_batch_id, epub_id,
        )
        await runner.set_state(
            job_id,
            status="failed",
            error=(
                f"Batch was submitted to {provider} (id={provider_batch_id}) "
                f"but writing batch metadata to disk failed: {exc}. "
                f"The batch is orphaned at the provider. Cancel it manually "
                f"in the provider dashboard to avoid charges."
            ),
        )
        raise

    # F5: a cancel that landed during the (uncancellable) submit is honoured
    # here — the batch id is now persisted, so cancel the just-billed batch at
    # the provider instead of polling it to completion.
    if _cancelled_mid_submit:
        await _honor_cancel_after_submit(
            runner, job_id, epub_id, provider, provider_batch_id, api_key)

    next_check = submitted_at + _next_poll_delay(0)

    batch_meta = {
        "epub_id": epub_id,
        "job_id": job_id,
        "provider": provider,
        "provider_batch_id": provider_batch_id,
        "model": model,
        "target_language": target_language,
        "submitted_at": submitted_at,
        "next_check_at": next_check,
        "poll_step": 0,
        "total_chapters": len(chapters),
        "custom_id_map": custom_id_map,
        "status": "submitted",
        # `kind` ∈ {"translate", "polish"}. Drives finalize-job dispatch
        # in poll_batch_jobs (FAS 4). Translate-batch sets it explicitly
        # so a missing field means "legacy meta, default to translate" —
        # backward compatible with batches submitted before this field.
        "kind": "translate",
        # Store at submission time so finalize can use the user-chosen path.
        "output_path": str(output_path) if output_path else None,
        # Bilingual mode params — stored so finalize_batch_job can expand
        # the EPUB without the original caller being present.
        "bilingual_mode": bilingual_mode,
        "bilingual_order": bilingual_order,
        "include_colophon": include_colophon,
        "custom_instructions": custom_instructions,
        "review_translation": review_translation,
        "review_model": review_model,
        # Same reason as the bilingual params above: finalize's gap-rescue
        # re-translates chapters with live calls, days later and often after a
        # restart, so the original caller is not present to pass this. Stored
        # here it survives; threaded through the recover command it would not
        # (startup-resume dispatches finalize with no UI involved at all).
        # Without it the batched chapters carried the # NAME POLICY directive
        # and the rescued ones did not — two naming rules in one book.
        "name_policy": name_policy,
    }
    # batch_meta carries epub_id (so the disk mirror is self-contained).
    # runner.set_batch_state takes epub_id separately, so strip it from the
    # kwargs to avoid a "multiple values for argument 'epub_id'" TypeError.
    await runner.set_batch_state(epub_id, **_meta_fields_only(batch_meta))
    save_batch_metadata(paths, batch_meta)  # filesystem mirror (full dict)

    await runner.set_state(
        job_id, status="running", phase="batch_submitted",
        provider=provider, provider_batch_id=provider_batch_id,
        submitted_at=submitted_at, total_chapters=len(chapters),
        next_check_at=next_check,
    )
    return {"epub_id": epub_id, "provider_batch_id": provider_batch_id,
            "total_chapters": len(chapters)}


# ---------- Cron poller ------------------------------------------------------


# ── Gemini model health while a batch waits (D-686) ────────────────────────
# See `gemini_model_health` in app/batch_providers.py for why the check exists.
# Not from the first poll: a batch a few minutes old is not slow, and a check at
# submit time would repeat what the preflight already asked. After that, at most
# once per interval whatever the poll schedule does — each check is ~26 tokens,
# but a signal that refreshes faster than anyone reads it only spends the
# user's quota.
_GEMINI_HEALTH_AFTER_S = 5 * 60
_GEMINI_HEALTH_EVERY_S = 5 * 60


def _gemini_health_due(meta: dict, now: float) -> bool:
    """True when a Gemini batch has waited long enough for a model check and the
    last one, if any, is old enough to repeat."""
    if meta.get("provider") != "google" or not meta.get("model"):
        return False
    submitted = float(meta.get("submitted_at") or 0)
    if not submitted or now - submitted < _GEMINI_HEALTH_AFTER_S:
        return False
    last = float((meta.get("provider_health") or {}).get("checked_at") or 0)
    return now - last >= _GEMINI_HEALTH_EVERY_S


def _classify_batch_poll_error(exc: BaseException) -> tuple[str, str]:
    """Classify a check_batch_status exception as ("permanent"|"transient", reason).

    Heuristic across four SDK error hierarchies (mistralai, anthropic, openai,
    google-genai) that don't share a base class. We probe for an HTTP status
    code on the exception or its `.response` (httpx-based SDKs surface it
    there), and fall back to a class-name keyword check for SDKs that wrap
    differently. Default is "transient" so unknown errors never spuriously
    kill long-running jobs.

    Permanent classes:
      * 400 / 404 / 410 status codes — malformed request, batch deleted, gone.
      * ValueError raised by check_batch_status itself for unknown providers.
      * Class names containing NotFound — the batch is gone.

    Transient classes:
      * 401 / 403 status codes (and Authentication / PermissionDenied /
        Forbidden SDK subclasses) — the batch is STILL running and billing at
        the provider; a rotated/briefly-unreadable key or an org-level spend-
        cap/permission blip self-heals, so we defer and keep the row active
        rather than abandon paid work and invite a double-billing resubmit.
        Mirrors the no_api_key defer in poll_batch_jobs (B3 / part-2 review).
      * 5xx status codes — server-side issue, retry will likely succeed.
      * Timeouts, connection errors — network blip.
      * Everything else — default conservative.
    """
    if isinstance(exc, ValueError):
        return ("permanent", "ValueError")
    code = (
        getattr(exc, "status_code", None)
        or getattr(exc, "code", None)
        or getattr(getattr(exc, "response", None), "status_code", None)
    )
    if isinstance(code, int):
        if code in (401, 403):
            return ("transient", f"HTTP {code}")
        if code in (400, 404, 410):
            return ("permanent", f"HTTP {code}")
        if 500 <= code <= 599:
            return ("transient", f"HTTP {code}")
    cls_name = type(exc).__name__
    # NotFound → the batch is gone → permanent. Auth/permission SDK subclasses
    # → transient (self-heals; see docstring), checked after NotFound so a
    # hypothetical "NotFoundAuthError" still reads as gone.
    if "NotFound" in cls_name:
        return ("permanent", cls_name)
    if any(
        marker in cls_name
        for marker in ("Authentication", "PermissionDenied", "Forbidden")
    ):
        return ("transient", cls_name)
    return ("transient", cls_name)


def _is_openai_file_not_yet_visible(reason: str) -> bool:
    """OpenAI's batch validator rejecting a file its own upload just accepted.

    A known, currently-active OpenAI-side bug (community reports as recent as
    2026-08-28): `files.create()` returns a file id, and `batches.create()`
    called right after fails validation with "Cannot find file <id>, or
    organization <org> does not have access to it" — even when
    `files.retrieve()` already shows `status: "processed"`. It is a backend
    propagation lag, not a problem with the account, the key, or the book.
    Fingerprinted on OpenAI's exact wording rather than the `invalid_request`
    code, which also covers unrelated failures (bad model id, malformed body).
    """
    low = reason.lower()
    return "cannot find file" in low and "does not have access to it" in low


async def poll_batch_jobs(runner: "JobRunner") -> dict:
    """Cron task: walk every active batch, ping ready jobs, dispatch finalize.

    Each job's `next_check_at` decides whether we actually call the provider,
    simulating the adaptive schedule (30, 30, 60, 120, 180, 300 s).

    Provider status checks run in parallel via asyncio.gather so a slow
    provider does not serialize the poll cycle across all active batches.
    """
    now = time.time()
    metas = await runner.scan_active_batches()

    if not metas:
        return {"checked": 0, "completed": 0, "failed": 0}

    completed_count = 0
    failed_count = 0
    error_count = 0

    # ── Fas 1: serial filter loop ──────────────────────────────────────────
    # Handles cancellation side-effects and all skip conditions. is_cancelled
    # is a fast local SQLite read — not worth parallelizing; its _set_batch_meta
    # side-effect must happen before any gather anyway.
    candidates: list[tuple[dict, str, str, str]] = []  # (meta, provider, batch_id, api_key)

    for meta in metas:
        epub_id = meta["epub_id"]
        status = meta.get("status")
        if status not in ("submitted", "polling", "cancelling"):
            continue  # finalized/failed/cancelled are terminal — finalize runs separately

        # Skip batches whose owning job was cancelled by the user — EXCEPT one
        # already in `cancelling`, which is here precisely because its job was
        # cancelled and the provider has not finished acting on it yet. Without
        # the exception this branch would fire on the first tick and send the
        # row straight to `cancelled`, which is the behaviour the status was
        # introduced to replace.
        meta_job_id = meta.get("job_id")
        if (status != "cancelling" and meta_job_id
                and await runner.is_cancelled(meta_job_id)):
            logger.info(
                "poll_batch_jobs: %s cancelled by user — stopping polls",
                epub_id,
            )
            provider = meta.get("provider")
            provider_batch_id = meta.get("provider_batch_id")
            if provider and provider_batch_id:
                api_key = get_api_key(provider)
                if api_key:
                    # Sync SDK HTTP call — offload so a slow provider
                    # endpoint can't stall the poll loop / event loop.
                    await asyncio.to_thread(
                        cancel_batch_provider,
                        provider, provider_batch_id, api_key,
                    )
                else:
                    logger.warning(
                        "poll_batch_jobs: no API key for provider %s — "
                        "cannot cancel batch %s at provider",
                        provider, provider_batch_id,
                    )
            # Same terminal-state choice the sidecar's own cancel handler makes,
            # for the same reason: whatever finished before the cancel is billed
            # and is published only when the provider settles, so a row with work
            # possibly waiting stays in the scan as `cancelling`. `completed == 0`
            # is evidence of an empty batch only where the counts move mid-run —
            # on Anthropic and Google it means "not readable".
            done_at_provider = int(
                (meta.get("batch_progress") or {}).get("completed") or 0
            )
            may_hold_work = (
                bool(done_at_provider) or not reports_live_progress(provider)
            )
            await runner.set_batch_state(
                epub_id,
                status=("cancelling" if (provider_batch_id and may_hold_work)
                        else "cancelled"),
            )
            continue

        next_check = float(meta.get("next_check_at") or 0)
        if now < next_check:
            continue

        provider = meta.get("provider")
        provider_batch_id = meta.get("provider_batch_id")
        if not provider or not provider_batch_id:
            continue

        api_key = get_api_key(provider)
        if not api_key:
            # The batch was submitted with a key that is currently unavailable
            # (deleted/rotated in Settings, file briefly unreadable, FileVault
            # not yet unlocked). The batch is STILL running and billing at the
            # provider. Treat this as a TRANSIENT poll condition — keep the
            # batch active and back off — so polling auto-resumes the moment the
            # key returns, exactly as the on-screen guidance promises.
            #
            # Marking it 'failed' here would be permanent: _ACTIVE_BATCH_STATUSES
            # excludes 'failed', so neither scan_active_batches (the poll source)
            # nor start()'s re-promotion would ever touch the row again, and the
            # Library Recover button stays hidden (no batch_raw snapshot yet) —
            # abandoning paid work even after the key is restored.
            step = int(meta.get("poll_step", 0)) + 1
            logger.warning(
                "poll_batch_jobs: no API key for %s — deferring poll of %s "
                "(batch_id=%s); will retry automatically once the key returns",
                provider, epub_id, provider_batch_id,
            )
            await runner.set_batch_state(
                epub_id,
                next_check_at=now + _next_poll_delay(step),
                poll_step=step,
                last_check_error="no_api_key",
            )
            continue

        candidates.append((meta, provider, provider_batch_id, api_key))

    checked_count = len(candidates)

    if not candidates:
        return {"checked": 0, "completed": 0, "failed": 0}

    # ── Fas 2: parallel provider status checks ─────────────────────────────
    # check_batch_status is a plain sync function making HTTP requests.
    # asyncio.to_thread offloads each call to the thread pool so provider
    # roundtrips run concurrently instead of serializing the 30s tick.
    results = await asyncio.gather(
        *[
            asyncio.to_thread(check_batch_status, provider, batch_id, api_key)
            for _, provider, batch_id, api_key in candidates
        ],
        return_exceptions=True,
    )

    # ── Fas 3: state updates in original meta order ────────────────────────
    for (meta, provider, provider_batch_id, api_key), result in zip(candidates, results):
        epub_id = meta["epub_id"]
        job_id = meta.get("job_id")
        # Rebind per row. Phase 1 binds `status` too, and without this line the
        # `status == "cancelling"` decision below reads whatever Phase 1 left
        # behind — the LAST row in `metas`, i.e. a different book's batch.
        status = meta.get("status")

        if isinstance(result, Exception):
            error_count += 1
            kind, reason = _classify_batch_poll_error(result)
            logger.warning(
                "Batch poll failed for %s (provider=%s, batch=%s) "
                "kind=%s reason=%s: %s",
                epub_id, provider, provider_batch_id, kind, reason, result,
            )
            if kind == "permanent":
                # Auth/not-found/malformed-request errors won't fix themselves;
                # fail the batch loudly so the user gets a clear message instead
                # of an indefinitely-polling job.
                err_msg = (
                    f"{provider} batch check failed permanently ({reason}): "
                    f"{result}. The batch may have been deleted, the API key "
                    f"may have been revoked, or the batch_id may be invalid. "
                    f"Cancel the batch at the provider if it is still running."
                )
                await runner.set_batch_state(
                    epub_id, status="failed",
                    last_check_error=str(result),
                    failed_at=now,
                )
                if job_id:
                    await runner.set_state(
                        job_id, status="failed", error=err_msg,
                    )
                failed_count += 1
                continue
            # Transient: bump poll_step so we don't hammer a flaky provider.
            step = int(meta.get("poll_step", 0)) + 1
            await runner.set_batch_state(
                epub_id,
                next_check_at=now + _next_poll_delay(step),
                poll_step=step,
                last_check_error=str(result),
            )
            continue

        new_status = result

        if new_status == STATUS_PENDING:
            step = int(meta.get("poll_step", 0)) + 1
            next_at = now + _next_poll_delay(step)
            # Per-request progress counts for the in-app progress box.
            # Anthropic/OpenAI/Mistral expose them; Gemini returns None.
            # Probed in a thread so the tick stays async; batch_progress
            # swallows provider errors into None, and we only persist a
            # non-None result so a transient probe blip never wipes the last
            # known counts (Gemini simply never sets the field).
            progress_fields: dict[str, Any] = {}
            try:
                progress = await asyncio.to_thread(
                    batch_progress, provider, provider_batch_id, api_key
                )
            except Exception:
                progress = None
            if progress is not None:
                progress_fields["batch_progress"] = {**progress, "checked_at": now}
            # Gemini reports nothing about the 503s its batch service retries,
            # so ask the model directly once the batch has waited a while
            # (D-686). Written beside the counts; the box reads it from extra.
            if _gemini_health_due(meta, now):
                try:
                    health = await asyncio.to_thread(
                        gemini_model_health, meta["model"], api_key)
                except Exception:
                    health = {"state": "unknown", "code": None}
                progress_fields["provider_health"] = {**health, "checked_at": now}
                if health.get("state") == "overloaded":
                    logger.info(
                        "Gemini health: %s answered %s to a test call while "
                        "batch %s waits", meta["model"], health.get("code"),
                        provider_batch_id,
                    )
            await runner.set_batch_state(
                epub_id,
                next_check_at=next_at,
                poll_step=step,
                status="polling",
                last_provider_status=new_status,
                # A reached provider clears the last failure. Nothing anywhere
                # cleared this column, so the two writers above (`no_api_key`
                # at :10369 and the transient branch at :10432) used to pin
                # their message on the row for the rest of the run — and the
                # box that now renders it would have said "the last check
                # failed" for hours after the checks started working again.
                #
                # Safe against the OTHER thing this column carries: every
                # finalize-abort writer sets `status="failed"` in the same
                # call, and `list_library` reads the column only when the row
                # is `failed` (db.rs:1195) — a terminal row is out of the poll
                # scan, so this line can never reach one.
                last_check_error=None,
                **progress_fields,
            )
            if job_id:
                await runner.set_state(
                    job_id, status="running", phase="batch_polling",
                    poll_step=step, next_check_at=next_at,
                    last_provider_status=new_status,
                )
            continue

        if new_status == STATUS_CANCELLING:
            # The provider has accepted a cancel and is still acting on it. The
            # results of whatever finished first are published only when it
            # reaches a terminal state, so this is the one answer that means
            # "ask again" rather than "decide". Same backoff ladder as a pending
            # batch; the row stays `cancelling` and stays in the poll scan.
            step = int(meta.get("poll_step", 0)) + 1
            next_at = now + _next_poll_delay(step)
            await runner.set_batch_state(
                epub_id, status="cancelling", next_check_at=next_at,
                poll_step=step, last_provider_status=new_status,
            )
            continue

        if status == "cancelling":
            # …and any other answer means it has settled. The results are
            # fetchable now, and the Library offers Recover on exactly this
            # state (src-tauri/src/db.rs).
            #
            # Deliberately NOT finalized here. The user pressed Cancel to STOP
            # the run; building the book anyway would override that, and the
            # money is safe either way — a provider keeps a finished batch's
            # output for weeks. What was missing was never the assembly, it was
            # that Libyx stopped watching and nobody was ever told the work had
            # landed.
            logger.info(
                "poll_batch_jobs: %s batch %s finished cancelling (provider "
                "status=%s) — results are now fetchable (epub_id=%s)",
                provider, provider_batch_id, new_status, epub_id,
            )
            await runner.set_batch_state(
                epub_id, status="cancelled", last_provider_status=new_status,
            )
            continue

        if new_status == STATUS_FAILED:
            # Ask the provider WHY before writing the failure down — see
            # `batch_failure_reason`. Costs one retrieve on a path that runs
            # once per batch, and it is the difference between a dead end and
            # a sentence the user can act on.
            why = None
            try:
                why = batch_failure_reason(provider, provider_batch_id, api_key)
            except Exception:  # noqa: BLE001 — never mask the failure itself
                logger.debug("failure-reason lookup raised", exc_info=True)
            logger.error(
                "batch FAILED at provider: epub_id=%s provider=%s batch=%s "
                "reason=%s",
                epub_id, provider, provider_batch_id, why or "(none given)",
            )
            await runner.set_batch_state(epub_id, status="failed",
                                         last_provider_status=new_status,
                                         failed_at=now)
            if job_id:
                text = f"{provider} batch job reported failure"
                if why:
                    text = f"{text}: {why}"
                if provider == "openai" and why and _is_openai_file_not_yet_visible(why):
                    error_key = "error.batchJobReportedFailure.openaiFileNotYetVisible"
                elif why:
                    error_key = "error.batchJobReportedFailure.withReason"
                else:
                    error_key = "error.batchJobReportedFailure"
                await runner.set_state(
                    job_id, status="failed",
                    **_err(text, error_key, provider=provider, reason=why or ""),
                )
            failed_count += 1
            continue

        # Completed OR expired — flip status and dispatch finalize as a
        # background task. STATUS_EXPIRED (H13): the provider timed out
        # the batch but already-completed requests are retrievable (and
        # billed) — fetching them through the normal finalize path beats
        # discarding paid results; the D-084 miss-ratio guard still
        # aborts if too little came back, and finalize surfaces a
        # partial-expiry warning (last_provider_status carries the
        # signal into batch_state).
        if new_status == STATUS_EXPIRED:
            logger.warning(
                "poll_batch_jobs: %s batch %s expired at provider — "
                "fetching partial results instead of discarding "
                "(epub_id=%s)",
                provider, provider_batch_id, epub_id,
            )
        await runner.set_batch_state(epub_id, status="ready_to_finalize",
                                     last_provider_status=new_status,
                                     completed_at=now)
        submitted_at_ts = float(meta.get("submitted_at") or 0)
        if submitted_at_ts:
            duration_s = now - submitted_at_ts
            total_chapters = meta.get("total_chapters", "?")
            if provider == "google":
                logger.info(
                    "gemini_batch_duration_seconds=%.1f epub_id=%s"
                    " provider_batch_id=%s total_chapters=%s",
                    duration_s, epub_id, provider_batch_id, total_chapters,
                )
            elif provider == "anthropic":
                logger.info(
                    "anthropic_batch_duration_seconds=%.1f epub_id=%s"
                    " provider_batch_id=%s total_chapters=%s",
                    duration_s, epub_id, provider_batch_id, total_chapters,
                )
            elif provider == "openai":
                logger.info(
                    "openai_batch_duration_seconds=%.1f epub_id=%s"
                    " provider_batch_id=%s total_chapters=%s",
                    duration_s, epub_id, provider_batch_id, total_chapters,
                )
        if job_id:
            await runner.set_state(job_id, phase="batch_completed",
                                   last_provider_status=new_status)

        # Dispatch by `kind`. Missing field defaults to "translate" so
        # batches submitted before FAS 3 (no kind written) still finalize
        # against finalize_batch_job. Unknown kind values are left
        # untouched — safer than guessing wrong, and the warning surfaces
        # the divergence in logs.
        #
        # Task lifetime is anchored in _finalize_tasks (see _spawn_finalize_task).
        # Sidecar shutdown still drops in-flight finalizes — acceptable since
        # the sidecar is long-lived per job and ready_to_finalize batches are
        # picked up on next startup-resume.
        kind = meta.get("kind", "translate")
        if kind == "translate":
            _spawn_finalize_task(
                _finalize_batch_job_safe(runner, job_id=job_id, epub_id=epub_id),
                name=f"finalize_translate_{epub_id}",
                job_id=job_id,
            )
        elif kind == "polish":
            _spawn_finalize_task(
                _finalize_polish_batch_job_safe(
                    runner, job_id=job_id, epub_id=epub_id),
                name=f"finalize_polish_{epub_id}",
                job_id=job_id,
            )
        else:
            logger.warning(
                "poll_batch_jobs: unknown batch kind=%r for %s "
                "(provider_batch_id=%s) — leaving meta intact, no finalize "
                "dispatched. Add explicit dispatch in poll_batch_jobs to "
                "recover.",
                kind, epub_id, provider_batch_id,
            )
            continue
        completed_count += 1

    if checked_count:
        logger.info(
            "Batch poll cycle: checked %d batches, %d errors",
            checked_count, error_count,
        )

    return {"checked": checked_count, "completed": completed_count, "failed": failed_count}


# ---------- Pass 2 (batch): finalize ----------------------------------------

async def finalize_batch_job(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    *,
    salvage: bool = False,
    model_override: str | None = None,
    # Normally read from the stored batch meta rather than passed — the
    # gap-rescue below needs it and no caller of this function has it. Kept as
    # an override so a test can state the value it is asserting on.
    name_policy: str | None = None,
) -> dict:
    """Fetch batch results, run recovery for misses, rebuild the EPUB.

    Triggered by poll_batch_jobs when the provider reports completion.
    Reads metadata from batch_state, fetches results, applies them via
    batch_marker.reinsert_translations, and runs per-block real-time calls
    for any markers that came back missing or invalid (so the result has
    the same coverage guarantees as the realtime path).

    salvage=True is the user-initiated recover path (a previously-aborted
    batch). It (a) falls back to the local batch_raw snapshot when the provider
    can no longer be fetched, and (b) skips the D-084 truncation/high-miss abort
    — the user has opted in with the cost shown, and the missing blocks flow
    through per-block rescue (which cannot truncate). A genuinely oversized lone
    block is stamped EPYX-UNTRANSLATED, so salvage always reaches full coverage.
    """
    # Bind a fresh aggregator for this finalize task. poll_batch_jobs
    # dispatches finalize via asyncio.create_task, so it runs in the same
    # event loop but with a fresh ContextVar=None. Without this install,
    # record_batch_usage and _usage_snapshot_kwargs() silently no-op.
    _install_usage_aggregator()

    # Early cancellation: if the user pressed Cancel between the cron
    # poller dispatching finalize and this task actually running, bail
    # before we spend tokens on the recovery pass.
    if await runner.is_cancelled(job_id):
        logger.info("Finalize for %s skipped — job %s cancelled by user",
                    epub_id, job_id)
        await runner.set_batch_state(epub_id, status="cancelled")
        await runner.set_state(job_id, status="cancelled", phase="cancelled")
        return {"epub_id": epub_id, "status": "cancelled"}

    meta = await runner.get_batch_state(epub_id)
    if not meta:
        # Try filesystem mirror as a backup (SQLite flush survival).
        paths = book_paths(epub_id)
        meta = load_batch_metadata(paths) or {}
        if not meta:
            logger.warning("finalize_batch_job: no metadata for %s", epub_id)
            return {"error": "no_metadata"}
        # Restore SQLite from the disk mirror so subsequent calls work.
        meta.setdefault("epub_id", epub_id)
        await runner.set_batch_state(epub_id, **_meta_fields_only(meta))

    # Defensive kind guard (mirrors finalize_polish_batch_job). A polish
    # batch mis-dispatched here would find every translated chapter already
    # complete, skip them all, and overwrite the user's polish destination
    # with the unpolished draft — silently discarding the paid polish batch.
    # Missing/None kind defaults to "translate" (pre-kind legacy rows).
    kind = meta.get("kind") or "translate"
    if kind != "translate":
        logger.error(
            "finalize_batch_job: meta kind=%r is not 'translate' for %s "
            "— refusing to run", kind, epub_id,
        )
        return {"error": "wrong_kind"}

    provider = meta["provider"]
    provider_batch_id = meta["provider_batch_id"]
    target_language = meta["target_language"]
    # The short-output omission guard is calibrated for non-CJK targets; a CJK
    # target legitimately compresses prose and would trip it on every block —
    # routing whole chapters into a needless (paid) realtime redo. Skip it there.
    omission_guard_on = not _is_cjk_target(target_language)
    model = meta["model"]
    # Per-block rescue may use a different model — and now a different PROVIDER —
    # than the original batch when the user picks one in the recover dialog
    # (salvage only; e.g. recover a Gemini batch on Anthropic when Gemini is
    # rate-limited). The original `model`/`provider` still label the batch's own
    # usage records and the result re-fetch (the provider batch is immutable);
    # only the live gap-rescue uses rescue_model → rescue_provider. The rescue
    # provider is DERIVED from rescue_model (no separate param threaded) and uses
    # the same tokens as get_api_key, so key lookup stays consistent.
    rescue_model = model_override or model
    rescue_provider = _provider_from_model(rescue_model)
    if model_override and model_override != model:
        logger.info(
            "finalize_batch_job(salvage): rescue model overridden %s → %s "
            "(provider %s → %s, epub_id=%s)",
            model, model_override, provider, rescue_provider, epub_id,
        )
    custom_id_map: dict = meta.get("custom_id_map") or {}
    bilingual_mode: bool = bool(meta.get("bilingual_mode", False))
    bilingual_order: str = str(meta.get("bilingual_order", "translation_first"))
    include_colophon: bool = bool(meta.get("include_colophon", False))
    review_translation: bool = bool(meta.get("review_translation", False))
    review_model = meta.get("review_model") or None
    # The submit job stored it (see translate_book_batch_job's batch_meta). An
    # explicit argument still wins, but nothing passes one: _finalize_batch_job_safe
    # has no such parameter and both dispatch sites — startup-resume and
    # recover_batch in cli/sidecar.py — run without the frontend. A batch
    # submitted before this field existed simply has None, which is the old
    # behaviour.
    name_policy = name_policy or meta.get("name_policy") or None
    paths = book_paths(epub_id)

    api_key = get_api_key(provider)
    if not api_key:
        err_msg = f"Missing API key for {provider} during finalize"
        await runner.set_state(job_id, status="failed", error=err_msg)
        await runner.set_batch_state(epub_id, status="failed", failed_at=time.time())
        return {"error": "no_api_key"}

    # Cross-provider recover: the gap-rescue runs on rescue_provider, whose key
    # litellm reads from the env keys injected at sidecar start. If that key is
    # missing the rescue calls would 401 and (per the rescue catch) silently
    # stamp source language — fail fast with an actionable message instead. The
    # original-provider key above is still required for the result re-fetch, so a
    # genuine cross-provider recover needs BOTH keys configured.
    if rescue_provider != provider and not get_api_key(rescue_provider):
        err_msg = (
            f"Recover is set to rescue with {rescue_model} ({rescue_provider}), "
            f"but no {rescue_provider} API key is configured. Add it in Settings, "
            f"or pick a {provider} model in the Recover dialog."
        )
        await runner.set_state(job_id, status="failed", error=err_msg)
        await runner.set_batch_state(
            epub_id, status="failed", failed_at=time.time(),
            last_check_error=err_msg[:500],
        )
        return {"error": "no_rescue_api_key"}

    # Ranked with the same deterministic function the submit job used, so a
    # rescued chapter is translated against the same glossary the batched ones
    # were — same source, same file, same order.
    glossary = _with_name_policy(
        await _ranked_glossary_async(
            runner, job_id, paths, existing_valid_glossary(paths), target_language), name_policy)

    await runner.set_state(job_id, phase="fetching_results",
                           phase_label="Downloading results…")

    results = None
    try:
        results = await asyncio.to_thread(
            fetch_batch_results, provider, provider_batch_id, api_key, epub_id=epub_id,
        )
    except Exception as exc:
        if not salvage:
            # Re-raise so _finalize_batch_job_safe applies the shared failure
            # policy (bounded resume-retry instead of stranding the batch row
            # at ready_to_finalize with a dead job).
            logger.exception("fetch_batch_results failed for %s", epub_id)
            raise RuntimeError(f"Could not fetch batch results: {exc}") from exc
        logger.warning(
            "salvage: provider fetch failed for %s (%s) — falling back to "
            "local batch_raw snapshot", epub_id, exc,
        )

    # Salvage fallback: if the provider returned nothing (expired) or errored,
    # reconstruct results from the persisted batch_raw snapshot.
    if salvage and (results is None or not results.text_by_custom_id):
        raw = await asyncio.to_thread(load_latest_batch_raw, epub_id)
        if raw is not None and raw.text_by_custom_id:
            logger.info(
                "salvage: using batch_raw snapshot (%d chapters) for %s",
                len(raw.text_by_custom_id), epub_id,
            )
            results = raw

    if results is None or (salvage and not results.text_by_custom_id):
        # Nothing to assemble from either source — keep the row recoverable
        # (status stays 'failed', not a terminal lock) so it remains in the
        # library and a later attempt (e.g. before provider expiry) can retry.
        err_msg = (
            "Recovery failed — no batch results available from the provider "
            "or a local snapshot. The batch may have expired and no "
            "batch_raw snapshot was found."
        )
        logger.error("finalize_batch_job(salvage): %s epub_id=%s", err_msg, epub_id)
        await runner.set_state(job_id, status="failed", error=err_msg)
        await runner.set_batch_state(
            epub_id, status="failed", failed_at=time.time(),
            last_check_error=err_msg[:500],
        )
        return {"epub_id": epub_id, "status": "failed", "error": err_msg}

    # Pump batch-side usage into the per-job aggregator. The aggregator was
    # bound on the worker context at job entry; results.usage_records is
    # keyed per succeeded result (Anthropic input/output tokens; Mistral
    # prompt/completion tokens). Cache fields are typically absent on
    # batch responses — record_batch_usage logs an INFO line the first
    # time it sees missing cache columns and accepts them as 0.
    for rec in results.usage_records:
        record_batch_usage(rec.get("model", model), rec.get("usage", {}))

    # Re-key from provider custom_id back to our chapter_id.
    # Group sub-batch results by chapter_id; accumulate texts in sub-batch
    # order so parse_marked_response sees all markers (order-independent, but
    # sorted for clarity). A chapter is "missing" only when ALL its sub-batches
    # are absent — partial sub-batch success degrades to per-block rescue.
    by_chapter_parts: dict[str, list[tuple[int, str]]] = {}
    for cid, our_id in custom_id_map.items():
        text = results.text_by_custom_id.get(cid)
        if text:
            sub_idx = _sub_idx_from_cid(cid)
            by_chapter_parts.setdefault(our_id, []).append((sub_idx, text))

    chapters_with_result: set[str] = set(by_chapter_parts)
    missing_chapters: list[str] = [
        our_id for our_id in dict.fromkeys(custom_id_map.values())
        if our_id not in chapters_with_result
    ]

    by_chapter: dict[str, str] = {
        our_id: "".join(t for _, t in sorted(parts))
        for our_id, parts in by_chapter_parts.items()
    }

    # Map truncated custom_ids → chapter_ids for diagnostics + fail-guard.
    truncated_chapters: list[str] = []
    for cid in getattr(results, "truncated_custom_ids", []) or []:
        our_id = custom_id_map.get(cid)
        if our_id and our_id not in truncated_chapters:
            truncated_chapters.append(our_id)

    total_unique_chapters = len({v for v in custom_id_map.values()})

    if missing_chapters:
        # Distinguish provider-side failures (request returned but marked
        # failed by Anthropic/OpenAI) from "never returned" (timed out,
        # SDK shape mismatch, partial-batch corruption). Same warning
        # surface either way; the breakdown helps when triaging from logs.
        logger.warning(
            "finalize_batch_job: %d/%d chapters missing from batch results "
            "(provider_failed=%d, truncated=%d): %s",
            len(missing_chapters), total_unique_chapters,
            getattr(results, "failed_count", 0),
            len(truncated_chapters),
            missing_chapters[:10] if len(missing_chapters) <= 10
            else f"{missing_chapters[:10]}...",
        )

    # D-084 fail-policy: abort finalize instead of silently realtime-rescuing
    # when a batch run has substantial failures. The Epyx-inherited design
    # was to auto-fill any miss via realtime calls so the resulting EPUB
    # always reached "complete coverage", but on Gemini 3 Pro this masked a
    # 16k-truncation bug AND would have charged the user realtime rates for
    # the same model that was already failing in batch.
    #
    # Triggers (any of) — D-161 narrowed these from "any truncation":
    #   - More than _AUTO_RESCUE_MAX_TRUNCATED chapters truncated (systemic, not
    #     one unlucky repetition loop — see the auto-rescue note below).
    #   - More than half the chapters missing (signals systemic batch issue,
    #     not a per-request hiccup that rescue is designed to paper over).
    #
    # Below threshold: existing rescue path runs (handles legitimate per-
    # request failures from Anthropic/OpenAI/Mistral batches, plus a small
    # number of truncated chapters via per-block rescue).
    #
    # salvage=True (user-initiated recover) bypasses this abort entirely: the
    # user opted in with the cost shown, and the same reinsert+rescue below
    # turns truncated/missing chapters into per-block rescues (which cannot
    # truncate). See D-146 recovery investigation.
    missing_ratio = (
        len(set(missing_chapters)) / total_unique_chapters
        if total_unique_chapters > 0 else 0.0
    )
    _HIGH_MISS_RATIO = 0.5
    # D-161 — bounded auto-rescue of truncated chapters. A *small* number of
    # truncated chapters is almost always a stochastic model repetition loop on
    # one sub-batch: the model ran its output away to the cap, not a "block too
    # large to fit the cap" problem (observed: a single Sonnet sub-batch emitting
    # 191k chars — ~15x its same-chapter sibling — before MAX_TOKENS). No
    # source-side splitting prevents it. The reinsert + per-block rescue below
    # physically cannot truncate (one paragraph per realtime call) and costs
    # cents for a chapter or two, so auto-heal it instead of discarding the whole
    # paid batch and forcing a manual Recover. The D-084/D-146 abort is kept only
    # for *systemic* failure — more than _AUTO_RESCUE_MAX_TRUNCATED truncations
    # (a misconfigured cap or a model that loops on everything, not one unlucky
    # sample), or >50% of chapters missing (provider meltdown) — where blanket
    # realtime rescue really would be a silent cost surprise. salvage=True
    # (manual Recover) bypasses the abort entirely, as before.
    _AUTO_RESCUE_MAX_TRUNCATED = 2
    systemic_failure = (
        missing_ratio > _HIGH_MISS_RATIO
        or len(truncated_chapters) > _AUTO_RESCUE_MAX_TRUNCATED
    )
    if (truncated_chapters or missing_ratio > _HIGH_MISS_RATIO) and (
        salvage or not systemic_failure
    ):
        logger.info(
            "finalize_batch_job(%s): recovering %d truncated chapter(s) + "
            "%.0f%% missing via reinsert + per-block rescue (epub_id=%s)",
            "salvage" if salvage else "auto-rescue",
            len(truncated_chapters), missing_ratio * 100, epub_id,
        )
    if not salvage and systemic_failure:
        parts: list[str] = []
        guidance: list[str] = []
        if truncated_chapters:
            parts.append(
                f"{len(truncated_chapters)} chapter(s) truncated at output cap "
                f"(model hit MAX_TOKENS)"
            )
            guidance.append(
                "This many chapters truncating at once signals a systemic issue "
                "(a model stuck in a repetition loop, or a misconfigured output "
                "cap) rather than one unlucky chapter — re-submit, and if it "
                "persists try a different model. A small number of truncations "
                "now auto-recovers without aborting."
            )
        if missing_ratio > _HIGH_MISS_RATIO:
            parts.append(
                f"{len(set(missing_chapters))}/{total_unique_chapters} chapters "
                f"missing (>{int(_HIGH_MISS_RATIO * 100)}% threshold)"
            )
            guidance.append(
                "A high missing ratio signals a systemic batch/provider issue "
                "rather than a per-request hiccup — check provider status and "
                "re-submit."
            )
        err_msg = (
            "Batch finalize aborted — " + "; ".join(parts) + ". "
            "Auto-rescue via realtime is disabled here to avoid silent cost "
            "surprises. " + " ".join(guidance)
        )
        logger.error(
            "finalize_batch_job: aborting epub_id=%s — %s",
            epub_id, "; ".join(parts),
        )
        await runner.set_state(
            job_id, status="failed", phase="failed",
            error=err_msg,
            chapters_received=len(by_chapter),
            chapters_missing=len(missing_chapters),
            chapters_truncated=len(truncated_chapters),
            # Same structural flag as _abort_recoverable_rescue: the batch row
            # stays recoverable, so the result screen offers the Library route.
            recoverable=True,
        )
        await runner.set_batch_state(
            epub_id, status="failed", failed_at=time.time(),
            last_check_error=err_msg[:500],
        )
        return {
            "epub_id": epub_id,
            "status": "failed",
            "error": err_msg,
            "missing": missing_chapters,
            "truncated": truncated_chapters,
        }

    # Re-walk the source EPUB and reinsert translations chapter by chapter.
    # Landmarks-map not needed here — chapters classified as non-translatable
    # were already pre-written by translate_book_batch_job (the submitter)
    # and filtered out of `by_chapter` because they weren't sent to the batch.
    doc_items, _landmarks_map, _toc_map, _fixed_layout = _read_spine_documents(paths.source)
    paths.chapters.mkdir(parents=True, exist_ok=True)

    if job_id:
        await runner.set_state(
            job_id, phase="reinserting",
            phase_label="Applying translations…",
            chapters_received=len(by_chapter),
            chapters_missing=len(missing_chapters),
            total_chapters=len(doc_items),
            # The batch twin of the realtime write in translate_book_job. A
            # batch run's chapters land here, one per pass through the loop
            # below, and its live view needs the same spine-aligned stems to
            # address them by. `_read_spine_documents` has just produced the
            # walk this is derived from, so it costs nothing extra.
            chapter_sids=[safe_id(cid) for cid, _name, _ in doc_items],
        )

    rescue_total = 0
    rescue_succeeded = 0
    rescue_failed = 0
    # Realtime-rescue progress for the "Applying" step. Unlike polish (where the
    # unparseable chapters are known upfront), translate discovers which blocks
    # need a realtime redo per chapter (batch-dropped + omission-shrunk), so the
    # denominator can't be pre-scanned — rescue_blocks_total stays 0 (unknown)
    # and the UI shows a running tally instead of a bounded bar.
    rescue_chapters_total = 0  # chapters that hit realtime rescue so far
    omission_chapters: list[str] = []  # chapters flagged by the omission guard
    # (chapter_id, blocks) for chapters whose response looks renumbered. Report
    # only — see detect_translation_drift; these are NOT rescued or re-indexed.
    drifted_chapters: list[tuple[str, int]] = []
    glossary_flag_chapters: list[str] = []  # chapters with glossary-adherence flags
    glossary_flag_total = 0  # anchored forms present in source but missing from translation
    # Submitted-but-dropped chapters (K4): these must be rescued, never
    # source-passthrough'd. Chapters absent from this set were never sent
    # to the batch (non-translatable, pre-written by the submitter).
    missing_chapter_set = set(missing_chapters)

    for idx, (chapter_id, chapter_name, raw_content) in enumerate(doc_items, start=1):
        # Cooperative cancellation between chapters in the recovery pass.
        if await runner.is_cancelled(job_id):
            logger.info(
                "Finalize for %s cancelled at chapter %d/%d",
                epub_id, idx, len(doc_items),
            )
            await runner.set_batch_state(epub_id, status="cancelled")
            await runner.set_state(job_id, status="cancelled",
                                   phase="cancelled",
                                   current_chapter=idx - 1,
                                   rescue_total=rescue_total,
                                   rescue_succeeded=rescue_succeeded,
                                   rescue_failed=rescue_failed)
            return {"epub_id": epub_id, "status": "cancelled",
                    "chapters_completed": idx - 1}

        sid = safe_id(chapter_id)
        chapter_path = paths.chapters / f"{sid}.xhtml"

        # A batch run reaches its chapters here rather than in the translate
        # loop, so this is where its live view gets the source half. The
        # chapters land one at a time through "Applying" exactly as a realtime
        # run's do — the only difference is that they were paid for hours ago.
        stash_source_chapter(paths, sid, raw_content)

        # Per-chapter progress: tick the counter for every spine item so the
        # user sees forward movement throughout reinsertion, and reset phase
        # back to "reinserting" after any "recovery" sub-phase for earlier
        # chapters (keeps the "Applying" grid box lit continuously).
        if job_id:
            await runner.set_state(job_id, phase="reinserting",
                                   current_chapter=idx,
                                   current_chapter_sid=sid)

        # Recover (salvage) RE-ATTEMPTS chapters a prior pass left with
        # EPYX-UNTRANSLATED gaps — the freeze-trap fix. SURGICAL: re-translate
        # ONLY the stamped blocks in place, preserving every already-translated
        # block. (An earlier whole-chapter rebuild discarded good work and
        # re-exposed all blocks to a Gemini 503 storm, turning 2 gaps into 10.)
        # On a sustained provider outage it aborts RECOVERABLE rather than
        # adding stamps. Auto-resume (salvage=False) keeps the stamp — Fix C.
        if (
            salvage
            and chapter_path.exists()
            and _chapter_has_untranslated(chapter_path)
        ):
            try:
                n_fixed = await _resurrect_untranslated_blocks(
                    chapter_path, target_language, rescue_model, glossary,
                    chapter_id=chapter_id,
                )
            except (RescueRateLimitedError, _ensure_litellm().RateLimitError) as exc:
                return await _abort_recoverable_rescue(
                    runner, job_id, epub_id, exc, idx=idx, total=len(doc_items),
                    chapter_id=chapter_id, chapters_received=len(by_chapter),
                )
            logger.info(
                "finalize(salvage): chapter %s — resurrected %d untranslated "
                "block(s) in place", chapter_id, n_fixed,
            )
            if n_fixed:
                # The translation just changed under any polish already on
                # disk. Drop that chapter's polish artifacts so a later polish
                # regenerates them, and so Compare stops pairing the repaired
                # translation against polish of the pre-repair text — which
                # renders as an enormous, meaningless difference (D-226 (a)).
                # Guarded on n_fixed: a salvage that repaired nothing changed
                # nothing, and re-polishing costs the user money.
                _n_stale = invalidate_polish_for_chapter(paths, chapter_id)
                if _n_stale:
                    logger.info(
                        "finalize(salvage): dropped %d stale polish artifact(s) "
                        "for chapter %s", _n_stale, chapter_id,
                    )
            continue

        marked_response = by_chapter.get(chapter_id)
        if marked_response is None:
            if chapter_id in missing_chapter_set and not chapter_path.exists():
                # A submitted chapter the batch dropped entirely (every
                # sub-batch absent, but below the D-084 abort threshold).
                # Writing the source through here would ship untranslated
                # chapters in a "complete" book — and permanently, because
                # source XHTML passes _chapter_is_complete on any retry.
                # Route the chapter through the same machinery as a partial
                # chapter instead: empty response → zero parsed translations
                # → every block goes to per-block rescue, with
                # EPYX-UNTRANSLATED stamped on blocks whose rescue fails.
                logger.warning(
                    "finalize: chapter %s missing from batch results "
                    "entirely — routing all blocks through realtime rescue",
                    chapter_id,
                )
                marked_response = ""
            else:
                # Never submitted (non-translatable, pre-written by the
                # submitter) — leave the existing file alone; write the
                # original through if it's somehow absent.
                if not chapter_path.exists():
                    write_bytes_atomic(chapter_path, raw_content)
                continue

        # Fix C step 1 — skip chapters that were fully finalized in a
        # previous attempt of this same job. On retry (e.g. after a crash
        # or restart), without this check every retry re-extracts markers,
        # re-applies translations, and re-runs every rescue LLM call from
        # scratch (see Fix C investigation §3.3 for the empirical
        # 14-minute retry case).
        # A chapter is "complete" iff its file parses, has a <body>, and
        # has at least one <p> descendant — see _chapter_is_complete.
        if _chapter_is_complete(chapter_path):
            logger.info(
                "finalize: chapter %s already finalized, skipping",
                chapter_id,
            )
            continue

        elements, _orig_marked, root = extract_chapter_markers(raw_content)
        if root is None or not elements:
            write_bytes_atomic(chapter_path, raw_content)
            continue

        translations = parse_marked_response(marked_response)
        new_root, new_elements, missing = reinsert_translations(
            root, elements, translations, chapter=chapter_id,
        )

        # Source-side inner HTML is read-only in this loop iteration — rescue
        # mutates only new_elements — so serialize each original block once and
        # reuse it across both omission scans (the pre-rescue shrink detection
        # below and the post-rescue classification further down). Avoids
        # re-serializing every source block subtree a second time per chapter.
        orig_inner = [get_original_inner_html(elements, i) for i in range(len(elements))]

        # Renumbered-response check — the batch half of the realtime call in
        # translate_chapter, sharing one implementation so the two cannot drift
        # apart (D-240 / part 12's K2/K3). Detection only: nothing below reads
        # the result, no block is re-indexed, and flagged blocks are NOT added
        # to `missing` — routing them to rescue would re-bill four healthy
        # chapters per real one. Blocks that failed reinsertion are excluded;
        # they still hold source text and would flag as trivially self-similar.
        _already_missing = set(missing)
        _drift = detect_translation_drift(
            {i: orig_inner[i] for i in range(len(elements))},
            {i: get_original_inner_html(new_elements, i)
             for i in range(len(new_elements)) if i not in _already_missing},
            chapter=chapter_id,
        )
        if _drift.drifted:
            drifted_chapters.append((chapter_id, _drift.block_count))

        # Omission guard: a batch translation that came back suspiciously
        # short is routed through rescue, exactly like a missing block — the
        # same "retry" pattern as the realtime path's phase-2 rescue.
        already_missing = set(missing)
        shrunk: list[int] = []
        for i in range(len(elements)):
            if i in already_missing:
                continue
            if not omission_guard_on:
                continue
            ratio = _omission_ratio(
                orig_inner[i],
                get_original_inner_html(new_elements, i),
            )
            if ratio is not None and ratio < _OMISSION_RATIO_THRESHOLD:
                shrunk.append(i)
        if shrunk:
            logger.warning(
                "finalize: chapter %s — %d block(s) suspiciously short, "
                "routing to rescue: %s",
                chapter_id, len(shrunk), shrunk,
            )
            missing = sorted(already_missing.union(shrunk))

        ch_rescue_before = (rescue_total, rescue_succeeded, rescue_failed)
        ch_plaintext = 0
        ch_plaintext_failed = 0
        ch_start_ts = time.monotonic()
        logger.info(
            "finalize: chapter %d/%d %s — %d elements, %d translations, %d to rescue",
            idx, len(doc_items), chapter_id, len(elements), len(translations), len(missing),
        )

        if missing:
            # This chapter needs a realtime redo — count it toward the
            # user-facing "N sections came back incomplete" total.
            rescue_chapters_total += 1
            # rescue_block_ts written here too so the window before the
            # first completed rescue isn't blind to monitoring.
            await runner.set_state(
                job_id, phase="recovery",
                current_chapter=idx,
                current_chapter_id=chapter_id,
                rescue_pending=len(missing),
                rescue_block_index=0,
                rescue_block_total=len(missing),
                rescue_block_ts=time.time(),
                rescue_active=True,
                rescue_chapters_total=rescue_chapters_total,
                rescue_blocks_done=rescue_total,
                **_usage_snapshot_kwargs(),
            )

            # Phase C (RESCUE_IMPROVEMENT_INVESTIGATION §9): a whole-garbled
            # chapter — ≥80% of its translatable blocks missing/rejected — is
            # re-done in ONE chapter-level call instead of N per-block calls
            # (which is what burst past Gemini's per-minute request cap in
            # the Andrej report). The ratio counts TRANSLATABLE blocks only:
            # extract_chapter_markers emits no marker for a block whose inner
            # HTML is empty after anchor-cleanup, so such blocks are always
            # "missing" and would inflate a naive all-elements ratio (the
            # per-block path no-ops them for the same reason).
            n_translatable = sum(1 for h in orig_inner if h.strip())
            missing_translatable = [i for i in missing if orig_inner[i].strip()]
            whole_garbled = n_translatable > 0 and (
                len(missing_translatable)
                >= _WHOLE_CHAPTER_RESCUE_RATIO * n_translatable
            )
            if whole_garbled:
                logger.info(
                    "finalize: chapter %s whole-garbled (%d/%d translatable "
                    "blocks missing) — chapter-level redo instead of per-block",
                    chapter_id, len(missing_translatable), n_translatable,
                )
                try:
                    redo = await _redo_whole_garbled_chapter(
                        raw_content, target_language, rescue_model, glossary,
                        chapter_id=chapter_id,
                        canary_html=orig_inner[missing_translatable[0]],
                        custom_instructions=str(
                            meta.get("custom_instructions") or ""),
                        should_stop=lambda: runner.is_cancelled(job_id),
                    )
                except (RescueRateLimitedError,
                        _ensure_litellm().RateLimitError) as exc:
                    return await _abort_recoverable_rescue(
                        runner, job_id, epub_id, exc, idx=idx,
                        total=len(doc_items), chapter_id=chapter_id,
                        chapters_received=len(by_chapter),
                    )
                if await runner.is_cancelled(job_id):
                    # Mirror the realtime loop (translate_book_job): discard a
                    # partial redo instead of writing it — a written file
                    # passes _chapter_is_complete, so the half-translated
                    # chapter would be treated as done forever.
                    logger.info(
                        "Finalize for %s cancelled during chapter-level redo "
                        "of %s — discarding partial output", epub_id, chapter_id,
                    )
                    await runner.set_batch_state(epub_id, status="cancelled")
                    await runner.set_state(job_id, status="cancelled",
                                           phase="cancelled",
                                           current_chapter=idx - 1,
                                           rescue_total=rescue_total,
                                           rescue_succeeded=rescue_succeeded,
                                           rescue_failed=rescue_failed)
                    return {"epub_id": epub_id, "status": "cancelled",
                            "chapters_completed": idx - 1}
                if redo is not None:
                    redo_xhtml, redo_report = redo
                    write_text_atomic(chapter_path, redo_xhtml)
                    # translate_chapter stamps the blocks its internal rescue
                    # failed non-transiently (same visibility semantics as the
                    # per-block path: stamped → countable → resurrectable by a
                    # later Recover). Count them into the rescue tallies.
                    n_redone = len(missing_translatable)
                    stamps = min(
                        redo_xhtml.count("data-epyx-untranslated"), n_redone)
                    rescue_total += n_redone
                    rescue_failed += stamps
                    rescue_succeeded += n_redone - stamps
                    if redo_report.escalated and (
                            chapter_name not in omission_chapters):
                        omission_chapters.append(chapter_name)
                    if _GLOSSARY_CHECK_ENABLED:
                        gc_summary = _run_glossary_check(
                            paths=paths, sid=sid, chapter_id=chapter_id,
                            chapter_name=chapter_name,
                            source_bytes=raw_content,
                            translated_xhtml=redo_xhtml, glossary=glossary,
                        )
                        if gc_summary:
                            if chapter_name not in glossary_flag_chapters:
                                glossary_flag_chapters.append(chapter_name)
                            glossary_flag_total += gc_summary["total"]
                    logger.info(
                        "finalize: chapter %d/%d %s done via chapter-level "
                        "redo — %d block(s) redone, %d stamped, elapsed=%.1fs",
                        idx, len(doc_items), chapter_id, n_redone, stamps,
                        time.monotonic() - ch_start_ts,
                    )
                    try:
                        await asyncio.wait_for(
                            runner.set_state(
                                job_id,
                                rescue_block_index=n_redone,
                                rescue_block_total=len(missing),
                                rescue_block_ts=time.time(),
                                rescue_blocks_done=rescue_total,
                                rescue_failed=rescue_failed,
                                current_chapter_id=None,
                            ),
                            timeout=2.0,
                        )
                    except Exception as exc:
                        logger.warning(
                            "redo progress-write failed for chapter %s (%s) "
                            "— continuing finalize", chapter_id, exc,
                        )
                    continue
                logger.warning(
                    "finalize: chapter-level redo unavailable for %s — "
                    "falling back to per-block rescue", chapter_id,
                )

            # Per-block progress writes during rescue (on completion: 1st
            # and every 10th). Without these, a hang inside the rescue is
            # invisible to monitoring — the Sideshow incident on
            # 2026-05-06/07 showed j_complete=182 stable for 8h while LLM
            # calls continued. rescue_block_* fields reflect MOST RECENT
            # rescue activity; compare rescue_block_ts against current
            # time to assess freshness.
            completed_rescues = 0

            async def _rescue_block(i: int) -> None:
                # Counter mutation is safe under concurrency: single event
                # loop, no awaits between read and write of the ints (H9).
                nonlocal rescue_total, rescue_succeeded, rescue_failed
                nonlocal ch_plaintext, ch_plaintext_failed
                rescue_total += 1
                original_inner = get_original_inner_html(elements, i)
                if not original_inner.strip():
                    return
                try:
                    translated = await _translate_single_block(
                        original_inner, target_language, rescue_model, glossary,
                        raise_provider_errors=True,
                    )
                except Exception as exc:
                    # A sustained transient provider outage (rate-limit / daily
                    # quota / 503 / timeout / connection, after
                    # _acompletion_with_backoff exhausted its own retries) is not
                    # an untranslatable block — abort the whole rescue (keeps the
                    # batch recoverable) instead of silently leaving source
                    # language in the finished book. Uses the BROAD transient
                    # check (not just RateLimitError) and raise_provider_errors so
                    # a 503-storm can't be swallowed to None and stamped — this
                    # makes the batch fresh-rescue identical to the surgical
                    # resurrect path + the realtime _rescue_block (P3, the last
                    # unfixed instance of the session-139 503-stamp regression).
                    if _is_transient_provider_error(exc):
                        raise RescueRateLimitedError(
                            str(exc), daily_quota=_is_daily_quota_error(exc),
                        ) from exc
                    logger.warning(
                        "Recovery call raised for chapter %s block %d: %s",
                        chapter_id, i, exc,
                    )
                    _mark_block_untranslated(new_elements[i], i)
                    rescue_failed += 1
                    return
                if not translated:
                    # K4: a failed first call used to leave the source text
                    # with no marker — indistinguishable from a translated
                    # block. Stamp it so the failure is visible/countable.
                    _mark_block_untranslated(new_elements[i], i)
                    rescue_failed += 1
                    return
                translated = _normalize_quotes(translated)
                if not _has_translatable_text(translated):
                    logger.warning(
                        "Rescue chapter %s block %d: re-translation returned "
                        "empty/structural-only output — keeping original",
                        chapter_id, i,
                    )
                    _mark_block_untranslated(new_elements[i], i)
                    rescue_failed += 1
                    return
                if _looks_like_hallucination(original_inner, translated):
                    logger.warning(
                        "Rescue chapter %s block %d: re-translation looks like "
                        "hallucination — keeping original",
                        chapter_id, i,
                    )
                    _mark_block_untranslated(new_elements[i], i)
                    rescue_failed += 1
                    return

                # Cascade: strict → amp-fix → recover. Cheapest first; no LLM.
                # Mirrors translate_chapter's rescue cascade exactly (P1.4 / Bug #7).
                ok, level = _try_apply_translation(
                    new_elements[i], translated, chapter=chapter_id, block_id=i
                )
                if ok:
                    rescue_succeeded += 1
                    if level != "strict":
                        logger.info("Rescue block %d: applied via %s", i, level)
                    return

                # Self-correcting LLM retry — show the model its malformed output
                # and the XML parse error. One attempt only.
                try:
                    etree.fromstring(
                        _build_wrap_str(new_elements[i], translated),
                        etree.XMLParser(resolve_entities=False, no_network=True),
                    )
                    xml_error = "(parse succeeded second time — odd)"
                except etree.XMLSyntaxError as exc:
                    xml_error = str(exc)
                logger.warning(
                    "Rescue block %d: parse failed at strict/amp-fix/recover — "
                    "trying self-correcting retry. error=%s",
                    i, xml_error[:200],
                )
                retry_html = await _translate_single_block_self_correct(
                    original_inner, translated, xml_error,
                    target_language, rescue_model, glossary,
                )
                if retry_html:
                    retry_html = _normalize_quotes(retry_html)
                    if (
                        _has_translatable_text(retry_html)
                        and not _looks_like_hallucination(original_inner, retry_html)
                    ):
                        ok, level = _try_apply_translation(
                            new_elements[i], retry_html, chapter=chapter_id, block_id=i
                        )
                        if ok:
                            rescue_succeeded += 1
                            logger.info(
                                "Rescue block %d: self-correct retry succeeded (%s)",
                                i, level,
                            )
                            return

                # Plain-text fallback — extract source text, translate as prose,
                # drop inline styling. Trade drop-cap formatting for translated content.
                logger.warning(
                    "Rescue block %d: self-correct failed — trying plain-text fallback",
                    i,
                )
                ch_plaintext += 1
                try:
                    plain_text = await _translate_single_block_plaintext(
                        original_inner, target_language, rescue_model, glossary,
                    )
                except Exception as exc:
                    if _is_rate_limit_error(exc):
                        raise RescueRateLimitedError(
                            str(exc), daily_quota=_is_daily_quota_error(exc),
                        ) from exc
                    logger.exception(
                        "Plaintext fallback raised for chapter %s block %d — "
                        "falling through to EPYX-UNTRANSLATED",
                        chapter_id, i,
                    )
                    ch_plaintext_failed += 1
                    plain_text = None
                if plain_text:
                    plain_text = _normalize_quotes(plain_text)
                    if _has_translatable_text(plain_text):
                        ok, level = _try_apply_translation(
                            new_elements[i], plain_text, chapter=chapter_id, block_id=i
                        )
                        if ok:
                            rescue_succeeded += 1
                            logger.warning(
                                "Rescue block %d: plain-text fallback succeeded — "
                                "drop-cap styling lost",
                                i,
                            )
                            return

                # All fallbacks exhausted — keep source HTML, attach EPYX-UNTRANSLATED
                # marker so operators can find the block post-hoc.
                logger.critical(
                    "Block %d: ALL fallbacks failed (strict/amp-fix/recover/"
                    "self-correct/plain-text) — keeping source language with "
                    "EPYX-UNTRANSLATED marker. chapter=%s input[:120]=%r",
                    i, chapter_id, original_inner[:120],
                )
                _mark_block_untranslated(new_elements[i], i)
                rescue_failed += 1

            _rescue_sem = asyncio.Semaphore(_RESCUE_CONCURRENCY)

            async def _bounded_rescue(i: int) -> None:
                nonlocal completed_rescues
                async with _rescue_sem:
                    await _rescue_block(i)
                # Fire-and-forget progress write with 2s timeout so SQLite
                # contention never blocks rescue.
                completed_rescues += 1
                if completed_rescues == 1 or completed_rescues % 10 == 0:
                    try:
                        await asyncio.wait_for(
                            runner.set_state(
                                job_id,
                                rescue_block_index=completed_rescues,
                                rescue_block_total=len(missing),
                                rescue_block_ts=time.time(),
                                # Global running tally across all rescue
                                # chapters — drives the "Applying" progress line.
                                rescue_blocks_done=rescue_total,
                                # Paragraphs a rescue couldn't fix (stamped for a
                                # later Recover) — the box warns live (fix 16).
                                rescue_failed=rescue_failed,
                            ),
                            timeout=2.0,
                        )
                    except Exception as exc:
                        logger.warning(
                            "rescue progress-write failed for chapter %s "
                            "(%s) — continuing rescue",
                            chapter_id, exc,
                        )

            # Bounded concurrency (H9): rescue blocks are independent and
            # each task mutates only new_elements[i] for its own i. Serial
            # rescue produced documented 8-11h finalize stalls.
            try:
                # _gather_rescue, not asyncio.gather: the abort below writes no
                # chapter, so every sibling still in flight is doing paid work
                # nobody will read — and, worse, keeping the provider's rate
                # limit saturated for the Recover the user presses next.
                # See translator._gather_rescue (field report F1).
                await _gather_rescue(
                    (_bounded_rescue(i) for i in missing),
                    what=f"batch rescue (chapter {chapter_id})",
                )
            except (RescueRateLimitedError, _ensure_litellm().RateLimitError) as exc:
                # Provider rate-limit / daily quota / 503 hit mid-rescue. Do NOT
                # write a "finished" EPUB with the remaining blocks left in the
                # source language — stop and keep the batch recoverable so the
                # user can resume later or recover on a less-loaded / higher-quota
                # model. Already-rescued chapters are reused free next Recover.
                return await _abort_recoverable_rescue(
                    runner, job_id, epub_id, exc, idx=idx, total=len(doc_items),
                    chapter_id=chapter_id, chapters_received=len(by_chapter),
                )

        # Omission guard — final classification. A block still below the
        # threshold after rescue is a possible silent omission: the content
        # is kept (reverting to source is worse) but the chapter is recorded
        # for a job-level warning (batch has no live chapter grid to badge).
        for i in range(len(elements)):
            if not omission_guard_on:
                break
            ratio = _omission_ratio(
                orig_inner[i],
                get_original_inner_html(new_elements, i),
            )
            if ratio is not None and ratio < _OMISSION_RATIO_THRESHOLD:
                if chapter_name not in omission_chapters:
                    omission_chapters.append(chapter_name)
                logger.warning(
                    "finalize: chapter %s block %d is only %.0f%% of source "
                    "length after rescue — possible silent omission",
                    chapter_id, i, ratio * 100,
                )

        # Repair stray Cyrillic homoglyphs (see translate_chapter); no-op for
        # Cyrillic-script targets.
        repair_mixed_script_in_tree(new_root, target_language)

        try:
            xhtml_out = etree.tostring(
                new_root, encoding="unicode", method="xml", pretty_print=False,
            )
        except Exception as exc:
            logger.warning("Serialization failed for chapter %s (%s) — keeping original",
                           chapter_id, exc)
            write_bytes_atomic(chapter_path, raw_content)
            continue

        write_text_atomic(chapter_path, xhtml_out)

        # Deterministic glossary-adherence flag (advisory; never gates).
        # Off by default — see _GLOSSARY_CHECK_ENABLED.
        if _GLOSSARY_CHECK_ENABLED:
            gc_summary = _run_glossary_check(
                paths=paths, sid=sid, chapter_id=chapter_id, chapter_name=chapter_name,
                source_bytes=raw_content, translated_xhtml=xhtml_out, glossary=glossary,
            )
            if gc_summary:
                if chapter_name not in glossary_flag_chapters:
                    glossary_flag_chapters.append(chapter_name)
                glossary_flag_total += gc_summary["total"]

        ch_rt = rescue_total - ch_rescue_before[0]
        ch_rs = rescue_succeeded - ch_rescue_before[1]
        ch_rf = rescue_failed - ch_rescue_before[2]
        logger.info(
            "finalize: chapter %d/%d %s done — %d translations, "
            "rescue %d ok/%d fail/%d total, plaintext=%d/%d, elapsed=%.1fs",
            idx, len(doc_items), chapter_id, len(translations),
            ch_rs, ch_rf, ch_rt,
            ch_plaintext - ch_plaintext_failed, ch_plaintext,
            time.monotonic() - ch_start_ts,
        )
        if missing:
            try:
                await asyncio.wait_for(
                    runner.set_state(job_id, current_chapter_id=None),
                    timeout=2.0,
                )
            except Exception:
                pass

    # Rebuild the output EPUB (same trailing logic as the realtime path).
    if rescue_chapters_total:
        # Reinsertion (incl. any realtime rescue) is done — drop the flag so
        # the UI stops showing the rescue detail before the rebuild step.
        await runner.set_state(
            job_id, rescue_active=False, rescue_blocks_done=rescue_total,
        )
    await runner.set_state(job_id, phase="rebuilding_epub")

    _stored_output_path = meta.get("output_path")
    if _stored_output_path and has_lone_surrogate(str(_stored_output_path)):
        # A path carrying a lone surrogate cannot be opened on any platform, so
        # every retry of this finalize is guaranteed to fail the same way — and
        # the destination is stored, so "retry on next app start" retries the
        # *broken* path forever. Books translated by a pre-fix Windows build
        # have one on disk (see _read_line): the batch is paid for and the
        # chapters are on disk, so fall back to the book folder rather than
        # strand them. Not a general ENOENT fallback — the user picked that
        # folder, and silently relocating a file they can still reach is its own
        # surprise. Only an unopenable path earns this.
        logger.error(
            "finalize: stored output_path is unopenable (undecodable character "
            "from a pre-fix Windows build) — writing to the book folder "
            "instead: %s", paths.root,
        )
        _stored_output_path = None
    output_path = (
        Path(_stored_output_path) if _stored_output_path
        else resolve_output_path(paths, target_language)
    )
    book = safe_read_epub(paths.source)
    if bilingual_mode and not book.get_item_with_href("libyx-bilingual.css"):
        book.add_item(make_bilingual_css_item())

    # Optional translation-review (batch): run the critic on the finished
    # translation before the rebuild loop mutates item content. Mirrors the
    # realtime path; best-effort. critic.json lands in polish_chapters/.
    _review_critic_results: "dict | None" = None
    if review_translation:
        paths.polish_chapters.mkdir(parents=True, exist_ok=True)
        _rev_doc_items: list[tuple[str, str, bytes]] = []
        _rev_source: dict[str, bytes] = {}
        for item in documents(book):
            cid = item.get_id()
            saved = paths.chapters / f"{safe_id(cid)}.xhtml"
            if saved.exists():
                _rev_doc_items.append((cid, item.get_name(), saved.read_bytes()))
                _rev_source[cid] = item.get_content()
        try:
            await runner.set_state(
                job_id, phase="critic_phase",
                phase_label="Reviewing translation…",
            )
            _review_critic_results = await _run_critic_for_all_chapters(
                runner=runner, job_id=job_id, paths=paths,
                doc_items=_rev_doc_items,
                source_by_chapter_id=_rev_source,
                landmarks_map=read_nav_landmarks(book),
                glossary_dict=glossary,
                target_language=target_language,
                source_language=book.language or "",
                critic_model=review_model,
            )
        except Exception as exc:
            logger.warning(
                "Translation review failed (%s) — continuing without it", exc,
            )

    for item in documents(book):
        saved = paths.chapters / f"{safe_id(item.get_id())}.xhtml"
        if saved.exists():
            if bilingual_mode:
                source_bytes = item.get_content()
                translated_bytes = saved.read_bytes()
                bilingual_bytes = apply_bilingual_expansion(
                    source_bytes, translated_bytes, order=bilingual_order,
                    css_href=css_href_for_chapter(item.get_name()),
                )
                item.set_content(bilingual_bytes)
            else:
                item.set_content(saved.read_bytes())
    # Build run stats from the batch job's SQLite state + the in-memory
    # aggregator. Same canonicality argument as translate_book_job:
    # batch fetch + recovery sync calls have all been pumped into
    # the aggregator at this point; the SQLite snapshot lags by one
    # set_state call. See _build_run_stats docstring for the full rationale.
    _agg = current_aggregator()
    _finalize_usage = _agg.snapshot() if _agg is not None else None
    # Fold in the Auto-glossary phase's Pass 1a/1b spend, captured at submit time
    # under a different aggregator (the finalize agg above never saw it — the
    # glossary phase ran in the submit process). Disjoint from the batch +
    # recovery usage, so the merge is a clean sum — the translate analogue of the
    # polish_submit_usage hand-off (D-171). Without it the glossary + voice spend
    # is dropped from the batch-translate cost.
    _usage = merge_usage_snapshots(_load_submit_usage(paths), _finalize_usage) or None
    _job_state = await runner.get_state(job_id)
    # recover_batch runs under a fresh job_id whose state was never stamped with
    # the original run's metadata (the submitter sets these on the batch job;
    # recovery mints a new one). Without backfilling, the rebuilt
    # production_summary.json carries empty model/mode/started_at and the Library
    # "Details" panel hides those rows for every recovered book. Backfill from
    # the batch meta we already loaded. Idempotent for the normal poll-driven
    # finalize — the submitter already set these, so `or` keeps the live values.
    _job_state["model"] = _job_state.get("model") or model
    _job_state["mode"] = _job_state.get("mode") or "batch"
    _job_state["submitted_at"] = _job_state.get("submitted_at") or meta.get("submitted_at")
    _submitted_at: float | None = _job_state.get("submitted_at")
    translate_stats = _build_run_stats(
        _job_state,
        kind="translate",
        usage_by_model=_usage,
        include_colophon=include_colophon,
        bilingual=bilingual_mode,
    )
    # Computed here rather than beside the calibration emit below because the
    # summary save needs it too (R3 / D-589). The None it reports for a salvage
    # or a finalize retry is load-bearing in BOTH readers: those runs re-fetch
    # the immutable batch and re-record its whole usage, so their figures are
    # already the book's total and must never be added to the prior summary.
    _cov_translated, _cov_total = _batch_run_coverage(
        salvage=salvage, meta=meta,
        chapters_with_batch_output=len(by_chapter),
        spine_documents=len(doc_items),
    )
    _save_production_summary(
        paths, translate_stats, job_id=job_id,
        chapters_translated=_cov_translated, chapters_total=_cov_total,
    )
    if include_colophon:
        _try_inject_colophon(
            book,
            paths=paths,
            target_language=target_language,
            translate_stats=translate_stats,
            polish_stats=None,
        )
    if _review_critic_results is not None:
        _try_inject_analysis_afterword(
            book,
            doc_items=[
                (it.get_id(), it.get_name(), b"")
                for it in documents(book)
            ],
            critic_results=_review_critic_results,
            target_language=target_language,
        )
    await translate_book_toc(book, target_language, model, glossary,
                             cache_path=paths.toc_titles)
    epub_safe_write(book, output_path, target_language=target_language)

    # ebooklib's write_epub() strips <head> children — restore them from
    # the source EPUB. Same fix as the realtime translate path; batch
    # finalize goes through this separate function.
    reinject_heads_in_output_epub(
        output_path,
        paths.source,
        extra_css_hrefs=["libyx-bilingual.css"] if bilingual_mode else [],
    )

    # Auto-normalise asterisks against the original source. Best-effort;
    # see translate_book_job for rationale.
    norm_result = _try_normalize_asterisks(
        original_path=paths.source, output_path=output_path,
    )
    updated = _post_normalize_finalise(
        paths=paths, output_path=output_path,
        target_language=target_language,
        translate_stats=translate_stats, polish_stats=None,
        norm_result=norm_result,
        bilingual_mode=bilingual_mode,
    )
    if updated is not None:
        _save_production_summary(
            paths, updated, job_id=job_id,
            chapters_translated=_cov_translated, chapters_total=_cov_total,
        )

    # Count real (letter-bearing) EPYX-UNTRANSLATED gaps so the Library keeps
    # offering Recover on a finalized-but-incomplete book (freeze-trap fix): the
    # user re-Recovers and salvage re-attempts just these blocks. Punctuation-
    # only scene-breaks are excluded; a clean book reports 0 → plain "Done".
    untranslated_blocks = count_untranslated_blocks(paths.chapters)

    await runner.set_batch_state(
        epub_id,
        status="finalized",
        finalized_at=time.time(),
        rescue_total=rescue_total,
        rescue_succeeded=rescue_succeeded,
        rescue_failed=rescue_failed,
        untranslated_blocks=untranslated_blocks,
        output_path=str(output_path),
    )

    # A batch run has no live chapter grid — surface omission-flagged
    # chapters as a job-level warning on the completed result screen.
    omission_warning = None
    if omission_chapters:
        shown = ", ".join(omission_chapters[:5])
        more = (
            f" (+{len(omission_chapters) - 5} more)"
            if len(omission_chapters) > 5 else ""
        )
        omission_warning = (
            f"{len(omission_chapters)} chapter(s) may have dropped content "
            f"during translation — compare them against the original in the "
            f"finished EPUB: {shown}{more}"
        )

    # Renumbered-response notice. A separate line from the omission warning
    # rather than folded into it: the two mean different things to a reader
    # ("content may be missing" vs "paragraphs may be in the wrong places"),
    # and the fix differs — the second is not recoverable by re-running blocks.
    # Deliberately hedged: at the shipped threshold four flags in five are false
    # (docs/TRANSLATE_DRIFT_DETECTION_INVESTIGATION.md §10.3), so this must read
    # as "look at this", never as "this is broken".
    if drifted_chapters:
        d_shown = ", ".join(cid for cid, _n in drifted_chapters[:5])
        d_more = (
            f" (+{len(drifted_chapters) - 5} more)"
            if len(drifted_chapters) > 5 else ""
        )
        drift_note = (
            f"{len(drifted_chapters)} chapter(s) show a pattern that can mean "
            f"paragraphs were placed out of order — often a false alarm on "
            f"repetitive prose, so check these against the original before "
            f"assuming anything is wrong: {d_shown}{d_more}"
        )
        omission_warning = (
            f"{omission_warning} {drift_note}" if omission_warning else drift_note
        )
        logger.warning(
            "finalize: %d chapter(s) flagged by the translate drift check "
            "(detection only, nothing re-indexed): %s",
            len(drifted_chapters),
            [(cid, n) for cid, n in drifted_chapters[:20]],
        )

    # Advisory glossary-adherence notice — anchored names/terms present in the
    # source but missing from the translation. Same soft warning-field pattern
    # as the omission warning; per-chapter detail is in {sid}.glossary_check.json.
    if glossary_flag_chapters:
        g_shown = ", ".join(glossary_flag_chapters[:5])
        g_more = (
            f" (+{len(glossary_flag_chapters) - 5} more)"
            if len(glossary_flag_chapters) > 5 else ""
        )
        glossary_warning = (
            f"{glossary_flag_total} glossary term(s) may be inconsistent across "
            f"{len(glossary_flag_chapters)} chapter(s) — review recommended: "
            f"{g_shown}{g_more}"
        )
        omission_warning = (
            f"{omission_warning} {glossary_warning}" if omission_warning
            else glossary_warning
        )

    # M7 (session 137): a sub-systemic batch (missing_ratio <= 50%, so no abort)
    # silently realtime-rescues every missing chapter at full, non-batch rates.
    # That can be a meaningful bill above the batch estimate the user agreed to,
    # so surface it. salvage=True is a user-initiated Recover with cost already
    # shown (skip), and the expiry branch below already names the missing set.
    if (
        not salvage
        and missing_chapters
        and meta.get("last_provider_status") != STATUS_EXPIRED
    ):
        n_missing = len(set(missing_chapters))
        rescue_warning = (
            f"{n_missing} chapter(s) were missing from the paid batch and were "
            f"re-translated in realtime (billed at standard, non-batch rates) to "
            f"complete the book."
        )
        omission_warning = (
            f"{rescue_warning} {omission_warning}" if omission_warning
            else rescue_warning
        )

    # H13: the batch expired at the provider and we finalized from the
    # partial results — must be surfaced, not silent. Same warning-field
    # pattern as the omission warning above.
    if meta.get("last_provider_status") == STATUS_EXPIRED:
        expiry_warning = (
            f"Batch partially expired at {provider} — "
            f"{len(missing_chapters)} chapter(s) were missing from the "
            f"returned results; {rescue_succeeded}/{rescue_total} "
            f"block-level realtime rescue(s) succeeded."
        )
        omission_warning = (
            f"{expiry_warning} {omission_warning}" if omission_warning
            else expiry_warning
        )

    _cost_usd = _job_completion_cost_usd(
        translate_stats, paths, include_glossary=True,
    )
    await runner.set_state(
        job_id, status="complete", phase="done", **_usage_snapshot_kwargs(),
        output_path=str(output_path),
        rescue_total=rescue_total,
        rescue_succeeded=rescue_succeeded,
        rescue_failed=rescue_failed,
        chapters_missing=len(missing_chapters),
        errors=[],
        error=omission_warning,
        **({"cost_usd": _cost_usd} if _cost_usd is not None else {}),
    )
    # Calibration: batch translate. Same per-pass shape as the
    # realtime path, but mode="batch". target_chars = bytes-sum of
    # paths.chapters (the recovery-completed translated XHTML).
    await _emit_single_pass_calibration(
        paths=paths, job_id=job_id,
        job_kind="translate", pass_key="translate",
        target_language=target_language, mode="batch", model=model,
        chapters_dir=paths.chapters,
        run_stats=translate_stats,
        submitted_at=_submitted_at,
        chapters_translated=_cov_translated,
        chapters_total=_cov_total,
    )

    return {
        "epub_id": epub_id,
        "output_path": str(output_path),
        "rescue": {
            "total": rescue_total,
            "succeeded": rescue_succeeded,
            "failed": rescue_failed,
        },
    }


_FINALIZE_MAX_ATTEMPTS = 3


def _write_error_message(exc: OSError) -> str:
    """Name the filesystem failure that actually happened.

    Both finalize wrappers used to label every OSError "Disk full or write
    error". Three of the four common causes are not disk-full and have entirely
    different remedies, and the guess is not free: a user whose output folder
    had a broken name spent their bug report ruling out disk space before
    reaching the real problem. errno, not exception class — ENOSPC arrives as a
    plain OSError with no dedicated subclass.
    """
    code = getattr(exc, "errno", None)
    if code == errno.ENOSPC:
        return f"Disk full: {exc}"
    if code == errno.ENOENT:
        return f"The output folder no longer exists: {exc}"
    if code in (errno.EACCES, errno.EPERM):
        return f"No permission to write the output file: {exc}"
    if code == errno.EROFS:
        return f"The output location is read-only: {exc}"
    return f"Write error: {exc}"


async def _record_finalize_failure(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    err: str,
) -> dict:
    """Failure policy shared by the finalize safety wrappers.

    Keeps batch_state at 'ready_to_finalize' so startup-resume retries the
    finalize on next launch (provider results stay fetchable for weeks —
    transient errors like a network blip or disk-full must not permanently
    discard a paid batch). The attempt count is tracked in batch_state
    extra (finalize_attempts); after _FINALIZE_MAX_ATTEMPTS the batch is
    marked failed so a deterministic error cannot cause infinite
    restart-resume loops (§7.6).
    """
    # Fail closed: if the attempt counter cannot be read, assume the budget
    # is exhausted rather than risking an infinite resume loop.
    attempts = _FINALIZE_MAX_ATTEMPTS
    try:
        meta = await runner.get_batch_state(epub_id) or {}
        attempts = int(meta.get("finalize_attempts") or 0) + 1
    except Exception:
        logger.exception(
            "finalize failure-policy: could not read batch state for %s", epub_id)
    try:
        if attempts < _FINALIZE_MAX_ATTEMPTS:
            await runner.set_batch_state(epub_id, finalize_attempts=attempts)
            err = (f"{err} (finalize will retry on next app start, "
                   f"attempt {attempts}/{_FINALIZE_MAX_ATTEMPTS})")
        else:
            await runner.set_batch_state(
                epub_id, status="failed", failed_at=time.time())
        if job_id:
            await runner.set_state(job_id, status="failed", error=err)
    except Exception:
        logger.exception(
            "finalize failure-policy: could not persist failed state for %s",
            epub_id)
    return {"error": err}


async def _finalize_batch_job_safe(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
    *,
    salvage: bool = False,
    model_override: str | None = None,
) -> dict:
    """Wrapper that converts any finalize_batch_job failure to failed state.

    finalize_batch_job writes many files (per-chapter xhtml, final EPUB,
    production summary). An unhandled exception — OSError on disk-full, or
    any other error in fetch/reinsert/rebuild — would otherwise leave
    batch_state.status stuck at 'ready_to_finalize' with a job stuck at
    'running' forever. This wrapper converts every failure into a clean
    failed job state, with a bounded resume-retry budget for the batch row
    (see _record_finalize_failure). (§7.6)

    Also: when finalize is dispatched by startup-resume after the previous
    process exited mid-batch, runner.start()'s recovery sweep has already
    flipped job_state.status from 'running' to 'interrupted'. Without re-
    promoting to 'running', the UI keeps showing "Translation cancelled"
    while finalize is actively processing (D-084). The promotion has to
    happen here in the wrapper so it runs before any internal early-return
    in finalize_batch_job.
    """
    try:
        await runner.set_state(job_id, status="running", phase="finalizing")
    except Exception:
        # Status promotion is best-effort; never block the actual finalize.
        pass
    try:
        return await finalize_batch_job(
            runner, job_id=job_id, epub_id=epub_id, salvage=salvage,
            model_override=model_override,
        )
    except OSError as exc:
        logger.exception("finalize: write error for epub_id=%s: %s", epub_id, exc)
        return await _record_finalize_failure(
            runner, job_id, epub_id, _write_error_message(exc))
    except Exception as exc:
        logger.exception("finalize: unhandled error for epub_id=%s: %s", epub_id, exc)
        return await _record_finalize_failure(
            runner, job_id, epub_id, f"Finalize failed: {exc}")


async def _finalize_polish_batch_job_safe(
    runner: "JobRunner",
    job_id: str,
    epub_id: str,
) -> dict:
    """Safety wrapper for finalize_polish_batch_job.

    Same contract as _finalize_batch_job_safe: status promotion at entry
    (startup-resume leaves the job at 'interrupted'), catch-all conversion
    of failures to a clean failed state with a bounded resume-retry budget.
    Before this wrapper existed the polish finalizer was dispatched bare,
    so even the disk-full case §7.6 was built for stranded polish batches.
    """
    try:
        await runner.set_state(job_id, status="running", phase="finalizing")
    except Exception:
        pass
    try:
        return await finalize_polish_batch_job(
            runner, job_id=job_id, epub_id=epub_id)
    except OSError as exc:
        logger.exception(
            "polish finalize: write error for epub_id=%s: %s", epub_id, exc)
        return await _record_finalize_failure(
            runner, job_id, epub_id, _write_error_message(exc))
    except Exception as exc:
        logger.exception(
            "polish finalize: unhandled error for epub_id=%s: %s", epub_id, exc)
        return await _record_finalize_failure(
            runner, job_id, epub_id, f"Polish finalize failed: {exc}")
