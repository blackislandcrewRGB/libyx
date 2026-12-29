"""Batch API wrappers for Mistral, Anthropic, OpenAI, and Google Gemini.

Provider-agnostic interface used by app/jobs.py:

    submit_batch_job(provider, model, chapters, target_language, glossary, api_key)
        -> (provider_batch_id, custom_id_map)

    check_batch_status(provider, provider_batch_id, api_key) -> "pending"|"completed"|"failed"

    fetch_batch_results(provider, provider_batch_id, api_key) -> BatchFetchResult

    cancel_batch_provider(provider, provider_batch_id, api_key) -> None

Each `chapters` entry is a dict {chapter_id, marked_text} produced by
batch_marker.extract_chapter_markers. The map ties our chapter_id back to the
provider's custom_id so we can re-key results in finalize_batch_job.

For Anthropic we mark the system prompt with cache_control:"ephemeral" — the
system block is identical across every chapter in the batch, so the prompt
cache returns ~90% of the cost on every cache hit. That's the main reason
batch + Anthropic is cheap.

`fetch_batch_results` returns a `BatchFetchResult` carrying both the
{custom_id → text} map and a list of per-result usage dicts so the caller
(`finalize_batch_job`) can pump the usage into the per-job
UsageAggregator. Anthropic batch responses typically don't expose
cache_creation/cache_read fields — those columns will be 0 on the
aggregated row. See app/usage_aggregator.record_batch_usage for the
INFO line that surfaces this fact once per job.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from app.language_density import sub_batch_budget_factor
from app.llm_cache import (
    _is_anthropic_model,
    _pad_system_prompt_for_cache,
    log_cache_debug,
)
from app.translator import (
    _format_custom_instructions,
    _format_glossary,
    _strip_code_fences,
    # OpenAI reasoning-model classification — single source of truth lives in
    # translator.py (lower-level module) so the realtime path can share it.
    _is_openai_reasoning_model,
    _openai_uses_max_completion_tokens,
    _openai_reasoning_effort,
    # Anthropic models that reject the temperature field outright (D-134).
    _anthropic_rejects_temperature,
    # THE owner of the `thinking` field for an Anthropic translate/polish
    # request — realtime asks the same function, so a job's setting cannot
    # mean one thing live and another in batch.
    anthropic_thinking_kwargs,
    # The Gemini 3.8 Flash thinking level on the translate pass (D-684) — the
    # realtime path asks the same function.
    _gemini_translate_effort,
    # Gemini 4+ capability rows (D-727): thinking level, output ceiling, sampling.
    gemini_caps,
    gemini_ignores_sampling,
    # Furigana guidance, gated on the SOURCE script — the ranges it reads live
    # beside `_expansion_ceiling`, which reads the same script for the same
    # recorded reason (a Japanese novel declaring `language: "en"`).
    ruby_guidance_for,
)

logger = logging.getLogger(__name__)

# SI-01: Cache provider SDK clients per (provider, api_key) so each
# poll/finalize doesn't re-do TLS handshakes and leak httpx file
# handles via the SDK's __del__-only cleanup. All four SDKs
# (anthropic, openai, mistral, google-genai) are httpx-backed and
# documented thread-safe for concurrent calls — sharing one client
# across the asyncio.to_thread workers is correct.
_CLIENT_CACHE: dict[tuple[str, str], Any] = {}
_CLIENT_CACHE_LOCK = threading.Lock()


def _cached_client(provider: str, api_key: str, factory: Callable[[str], Any]) -> Any:
    """Return a cached SDK client for (provider, api_key) or build one.

    The api_key is hashed before keying the cache; the raw key never
    leaves the caller's frame.
    """
    key = (provider, hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16])
    with _CLIENT_CACHE_LOCK:
        client = _CLIENT_CACHE.get(key)
        if client is None:
            client = factory(api_key)
            _CLIENT_CACHE[key] = client
        return client


@dataclass
class BatchFetchResult:
    """Return shape for fetch_batch_results.

    Replaces the previous bare-dict return so callers get both the
    text-by-custom-id map AND per-result usage dicts in one round trip.
    The usage list is keyed by custom_id too — caller can correlate or
    just feed the dicts straight into the UsageAggregator.
    """
    text_by_custom_id: dict[str, str] = field(default_factory=dict)
    # Each entry: {"custom_id": str, "model": str, "usage": dict-of-token-counts}
    # `usage` field shapes vary by provider (Anthropic uses input_tokens /
    # output_tokens; Mistral aligns with chat-completions
    # prompt_tokens / completion_tokens). app.usage_aggregator.record_batch_usage
    # accepts both shapes.
    usage_records: list[dict[str, Any]] = field(default_factory=list)
    # Provider-side per-result failures: requests the provider returned but
    # marked as failed (Anthropic: result.type in {errored, canceled,
    # expired}; OpenAI: status_code != 200 or error file entry). Distinct
    # from "never came back" — finalize_batch_job's missing-chapters set is
    # the union of these IDs and IDs the provider didn't return at all.
    failed_count: int = 0
    failed_custom_ids: list[str] = field(default_factory=list)
    # Truncated responses — provider returned text but the model hit the
    # output-token cap (finish_reason == MAX_TOKENS, or similar provider-
    # specific signal). The text is partial and unsafe to apply. Currently
    # detected by _fetch_gemini; other providers will be wired in as the
    # SDK surfaces become consistent. D-084 (2026-05-19) — silent
    # truncation was the root cause of the Gemini 3 Pro incident.
    truncated_count: int = 0
    truncated_custom_ids: list[str] = field(default_factory=list)
    # Set by fetch_batch_results when epub_id is provided — absolute path to
    # the persisted JSON snapshot for post-hoc forensics.
    raw_response_path: str | None = None

# Normalised status strings returned to callers.
STATUS_PENDING = "pending"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
# Expired/timed-out at the provider, but already-completed requests are
# still retrievable (and were billed). The poll loop routes this to the
# normal finalize path so partial results are fetched instead of
# discarded; genuine STATUS_FAILED keeps the hard-fail path (H13).
# Verified: OpenAI "expired" exposes output_file (completed) +
# error_file (expired requests).
# Mistral TIMEOUT_EXCEEDED: mechanism implemented but deliberately left
# DISABLED in production (_MISTRAL_EXPIRED_ROUTING_ENABLED = False) — the
# salvage-partials path was never runtime-verified and the task is written
# off (D-125). Falls back to STATUS_FAILED (pre-H13 behavior): a timed-out
# Mistral batch discards its billed partials, which we accept rather than
# spend a verification round-trip on a rare edge case. The code path stays
# so the flag can be flipped if Mistral-batch usage grows; see
# scripts/verify_mistral_timeout.py for the verification harness.
STATUS_EXPIRED = "expired"
# The provider has ACCEPTED a cancel and has not finished acting on it. Every
# provider has this state and every one of them used to be folded into
# STATUS_FAILED, which was right while nothing waited for the answer — and wrong
# the moment something did: the results of the requests that finished before the
# cancel are published only when the batch reaches a TERMINAL state, so "still
# cancelling" and "cancelled, results ready" are the difference between a fetch
# that comes back empty and one that comes back with the paid work in it.
#
# Measured on a real batch: OpenAI sat in `cancelling` for over 35 minutes with
# 29 of 30 requests complete and `output_file_id` still null, against a
# documented "up to 10 minutes".
STATUS_CANCELLING = "cancelling"

# Per-model output-token cap for batch requests. Models with verified higher
# caps get a bump so long chapters don't truncate mid-JSON and force the whole
# chapter into the per-block rescue path (more expensive per token than the
# original batch call). Anything not listed falls back to the conservative
# default below — historically that was the only value, so keeping it as the
# fallback preserves behaviour for unmapped models.
#
# Keys are post-`_strip_litellm_prefix` ids (the form passed to submit
# functions): "claude-sonnet-4-6", "gpt-4.1", "gemini-2.5-pro", etc.
#
# Verified (Anthropic / Google docs, 2026-05): Sonnet 4.6, Opus 4.7,
# Gemini 2.5 Pro, Gemini 2.5 Flash all support 64k output tokens. 64000 is
# used (rather than 65536) for headroom against any per-call envelope.
_BATCH_MAX_TOKENS_DEFAULT = 16384
_BATCH_MAX_TOKENS_BY_MODEL: dict[str, int] = {
    "claude-haiku-4-5-20251001": 64000,
    "claude-sonnet-4-6":         64000,
    "claude-sonnet-5":           64000,
    "claude-opus-4-7":           64000,
    "claude-opus-4-8":           64000,
    "claude-opus-5":             64000,
    # Claude 5.5 — 128K real output cap (probed 2026-10-15: 128000 ok, 128001
    # 400); 64000 for the same headroom as the rest of the block.
    "claude-haiku-5-5":          64000,
    "claude-sonnet-5-5":         64000,
    "claude-opus-5-6":           64000,   # 128K documented, not probed (D-732)
    "claude-sonnet-5-6":         64000,
    "gemini-2.5-pro":            64000,
    "gemini-2.5-flash":          64000,
    # Gemini 3.1 Pro — D-084 (2026-05-19): missing entry caused silent 16k
    # fallback that truncated 5/11 "successful" chapters in a real batch run.
    # D-119 (2026-06-14): repointed gemini-3-pro-preview → gemini-3.1-pro-preview
    # after Google sunset the old preview alias (batch returned NOT_FOUND).
    "gemini-3.1-pro-preview":    64000,
    # Gemini 3.1 Flash-Lite — 64K output per the DeepMind model card
    # (verified 2026-06).
    "gemini-3.1-flash-lite":     64000,
    # Gemini 3.5 Flash-Lite / 3.6 Flash — replace the retired 2.5 models in
    # the picker; same 64K Gemini output baseline.
    "gemini-3.5-flash-lite":     64000,
    "gemini-3.6-flash":          64000,
    # Gemini 3.8 Flash replaced 3.6 in the picker (D-684); 3.6 stays for a batch
    # still in flight. 65 536 output per litellm's live map, so the baseline fits.
    "gemini-3.8-flash":          64000,
    # Gemini 4 Argon — 32 768 is the MODEL's ceiling, not headroom. A batch with
    # one request above it is refused at create ("decoding continuation is not
    # supported for batch requests"), measured 2026-10-20 (D-727).
    "gemini-4-argon":            32768,
    "gemini-4-carbon":           32768,   # the same ceiling, from Google's model list
    "gemini-helium":             64000,   # 65 536 in Google's model list
    # OpenAI reasoning-capable models — D-085 (2026-05-19): o3 supports 100k
    # output, GPT-5.x supports 128k. Translation never needs more than ~25k
    # for a 50KB source, so 64k is a comfortable headroom that matches the
    # Anthropic/Gemini baseline and bounds worst-case cost on truncated
    # reasoning loops. _openai_reasoning_effort caps reasoning depth on top
    # of this so the budget actually reaches visible output.
    # RETIRED from the picker (session 261). Kept rather than deleted: the
    # fallback for an unknown id is 16384, which would silently truncate a
    # re-run of a historical o3 book — and an o-series id can still arrive
    # through the custom-endpoint box.
    "o3":                         64000,
    "gpt-5.4":                    64000,
    "gpt-5.4-mini":               64000,
    "gpt-5.4-nano":               64000,
    "gpt-5.5":                    64000,
    # GPT-5.6 (sol/terra/luna) — 128k real output cap; 64000 for the same
    # headroom/cost rationale as the rest of the GPT-5.x block above.
    "gpt-5.6-sol":                64000,
    "gpt-5.6-terra":              64000,
    "gpt-5.6-luna":               64000,
    # GPT-6 Sol/Luna (D-725) — also 128k real output cap, same 64000.
    "gpt-6-sol":                  64000,
    "gpt-6.1-sol":                64000,   # 128 000 real cap (probed, D-728)
    "gpt-6.2-sol":                64000,   # 128 000 real cap (probed 2026-11-24, D-731)
    "gpt-6.1-terra":              64000,   # 128K documented, not probed (D-732)
    "gpt-6-luna":                 64000,
    # GPT-4.1 family — hard model cap is 32 768 output tokens (OpenAI docs,
    # verified 2026-06). Do NOT raise to 64000: max_tokens above the model
    # cap is rejected with a 400 on every request in the batch.
    "gpt-4.1":                    32768,
    "gpt-4.1-mini":               32768,
    # Mistral — the missing entries here were the D-117 root cause (16k
    # fallback truncated 78% of markers on a 245KB chapter). The current
    # -latest aliases (Small 4, Medium 3.5, Large 4) all have 256k or larger
    # context windows and no separate output cap (prompt + max_tokens must
    # fit in context), so the 64k baseline is safe (verified 2026-06).
    "mistral-small-latest":       64000,
    "mistral-medium-latest":      64000,
    "mistral-large-latest":       64000,
    # DeepSeek — THESE TWO VALUES ARE DEAD AND MUST STAY. DeepSeek has no batch
    # API at all (supports_batch() excludes it, and both batch jobs refuse the
    # provider before any work), so _batch_max_tokens is never called for them.
    # They exist only because tests/test_model_registry_completeness.py requires
    # an entry for EVERY model in MODELS — a rule worth keeping, because the
    # alternative is a per-provider exemption list that the next batch-capable
    # provider would silently inherit. Do not read this row as a promise that
    # DeepSeek can batch. (The real cap would be generous: DeepSeek documents
    # 384K max output on both models.)
    "deepseek-v4-flash":          64000,
    "deepseek-v4-pro":            64000,
}


def _batch_max_tokens(model: str) -> int:
    """Output-token cap to send as max_tokens / max_output_tokens on a batch
    request for `model`. Falls back to `_BATCH_MAX_TOKENS_DEFAULT` for any
    model not in the per-model table.

    `model` is normalized with `_strip_litellm_prefix` first, so callers may
    pass either the litellm-style id ('gemini/gemini-2.5-pro' — as the
    `_sub_batch_char_budget` splitter in jobs.py does) or the bare table key.
    Without the strip, every gemini/* and mistral/* id missed the lookup and
    fell back to 16384, over-splitting the batch into ~4x more sub-batches than
    needed. Not a truncation bug — the submit path strips before sending the
    real max_tokens — but wastefully many requests (observed on a real
    gemini-2.5-pro run, 2026-06-29).

    The fallback is a last-resort safety net, not a supported configuration:
    a model whose real need exceeds it truncates at the cap and the D-084
    guard then aborts the whole batch (D-117). Every model in app.models
    MODELS must have an explicit entry — enforced by
    tests/test_batch_max_tokens_registry.py. The warning below catches ids
    that reach a submit function through any other path.
    """
    cap = _BATCH_MAX_TOKENS_BY_MODEL.get(_strip_litellm_prefix(model))
    if cap is None:
        logger.warning(
            "No _BATCH_MAX_TOKENS_BY_MODEL entry for model %r — falling "
            "back to conservative default %d. Long chapters may truncate "
            "at the cap and abort finalize (D-117). Add an explicit entry "
            "in app/batch_providers.py.",
            model, _BATCH_MAX_TOKENS_DEFAULT,
        )
        return _BATCH_MAX_TOKENS_DEFAULT
    return cap


# Input marked_text chars budgeted per output token of a model's cap, used to
# bound a sub-batch's translated output below the per-request output-token cap.
# Block-count splitting alone (≤_MAX_BLOCKS_PER_BATCH markers) does NOT bound
# output: it assumes ~200 tokens/block, but a dense literary chapter runs far
# higher. D-146 anchor — a real Slovenian/Haiku translate sub-batch hit the
# 64000-token cap at 159451 output chars (~2.49 output chars/token; FR→SL
# char-expansion ~1.1), i.e. its blocks were ~5× denser than the count
# assumes, so 64 of them blew the cap and aborted the whole (paid) batch.
#
# At 1.25 input-chars/cap-token the budget keeps a worst-case dense
# Latin-script European sub-batch near ~0.7 of the cap, with more headroom for
# typical prose — splitting *before* the model truncates. Input marked_text
# and translated output are structurally identical (same markers + inner HTML,
# only the prose differs), so input chars are a sound proxy for output volume.
# Calibrated for Latin-script European targets; denser-tokenizing target
# languages are corrected per (tokenizer-family x language) by
# app.language_density.sub_batch_budget_factor.
_SUB_BATCH_CHARS_PER_CAP_TOKEN = 1.25

# Hard ceiling on one request's input chars, INDEPENDENT of the model's output
# cap. D-346 — the second bound, answering a different question.
#
# `_SUB_BATCH_CHARS_PER_CAP_TOKEN * _batch_max_tokens(model)` answers "how large
# can a request be before the REPLY TRUNCATES" (D-146). Because it is derived
# from the output cap, it deliberately sizes a request to nearly fill a 64 000-
# token generation — and it was the only thing standing between us and a second,
# unasked question: "how large can a request be before the PROVIDER FAILS TO
# FINISH IT". On Mistral, 79 927 chars is past that line: 174 minutes, 0 of 18
# requests returned, no output file, no error (D-342).
#
# Two independent anchors put the safe size near 40 000:
#   * gpt-4.1's structural budget is 32 768 x 1.25 = 40 960 — the one uncached
#     provider with a real bound of its own, never observed to stall.
#   * Mistral's three successful pre-D-313 batches ran at the 64-block cap,
#     where the failing book's largest request is 38 704 chars.
# So <=38 704 is demonstrated to work and ~80 000 is demonstrated not to. Where
# between them the boundary sits is NOT known and is not worth buying — each
# probe is a paid batch and hours of wall clock.
#
# Applied to the BASE, before the language-density factor, so a denser target
# still shrinks strictly below the ceiling rather than flattening against it:
# the completion bound is about how much output one request must generate, and
# a dense target generates more of it per input char. The anchors above were
# both measured on Latin-script targets, which is exactly what the unscaled
# base means.
#
# Measured cost over 94 library books (scripts/measure_request_size_risk.py):
# 3 068 -> 3 323 requests on the 256-block providers, keeping 80 % of D-313's
# prefix saving and removing 100 % of the oversized requests (~$0.003/book);
# 4 340 -> 4 364 on Anthropic's 64-block cap, where 88 of 94 books do not move
# at all. See docs/BATCH_REQUEST_SIZE_INVESTIGATION.md.
_MAX_REQUEST_CHARS = 40_000


def _sub_batch_char_budget(model: str, target_language: str | None = None) -> int:
    """Max input marked_text chars per sub-batch for `model`: small enough that
    the translated output stays under the per-request output-token cap, AND
    small enough that the provider actually finishes the request.

    `target_language` (English name) applies an empirical per-(tokenizer-family
    x language) correction (app.language_density): denser targets shrink the
    budget so their heavier output-token volume still clears the cap (D-146). The
    factor is family-aware because the same script tokenizes very differently per
    provider — e.g. Bengali is ~1.26x English on OpenAI/o200k but ~4.94x on
    Anthropic, so a single per-language factor would be unsafe for one and
    wasteful for the other. Omitting target_language keeps the Latin baseline.

    Pair with the marked-text path —
        _split_marked_text(text, _MAX_BLOCKS_PER_BATCH,
                           max_chars_per_sub=_sub_batch_char_budget(model, target_language))
    — or with the equivalent char-budgeted block grouping on the polish path
    (_chunk_by_count_and_size keyed on each block's inner-HTML length). BOTH
    paths get the ceiling from here, which is why it lives in this one function
    rather than in either block-cap gate: polish reaches the same request sizes
    translate does (largest 79 973 over the library), contrary to what
    `_polish_sub_batch_max_blocks` used to claim.
    """
    base = min(
        _batch_max_tokens(model) * _SUB_BATCH_CHARS_PER_CAP_TOKEN,
        _MAX_REQUEST_CHARS,
    )
    return int(base * sub_batch_budget_factor(model, target_language))


def _sub_idx_from_cid(cid: str) -> int:
    """Extract sub-batch index from a cid.

    'chapter_0003'     → 0  (single-sub-batch, no suffix)
    'chapter_0003_02'  → 2  (multi-sub-batch, suffix present)

    The format is chapter_{ch_idx:04d} or chapter_{ch_idx:04d}_{sub:02d}.
    Split on '_': len==2 means bare (no sub-batch suffix); len==3 means
    suffixed. The bare form is also used by old batches already in flight.
    """
    parts = cid.split("_")
    if len(parts) == 3 and parts[2].isdigit():
        return int(parts[2])
    return 0


def _gemini_thinking_config(model: str, pass_kind: str = "other"):
    """Per-model thinking budget for Gemini batch requests (translate + polish).

    `pass_kind="translate"` reads the user's Gemini thinking level for the one
    model it reaches (D-684, `translator._gemini_translate_effort`); anything
    else — polish, and any caller that does not know the parameter — keeps the
    `low` pin below. The default is the pinned side for the same reason
    `_openai_reasoning_effort`'s is.

    Gemini 3 (Pro AND Flash): HARD `thinking_level=low`. Gemini 2.5 Flash: 0
    (no thinking — speed/cost).

    D-241 (2026-07-24): Flash used to be checked FIRST, so every gemini-3 Flash
    model got `thinking_budget=0` — the 2.5-era numeric lever. gemini-3.1-flash-lite
    still tolerates it, so it went unnoticed; gemini-3.5-flash-lite and
    gemini-3.6-flash REJECT it outright with `400 INVALID_ARGUMENT`, on every
    request in the batch. A user's 40-chapter book failed 49/49 that way. Measured
    against the live API, same key, same second: `thinking_budget=0` → 400,
    `thinking_level='low'` → 200. Note the batch job is still CREATED and reports
    a duration — the rejection is per-request, so the failure only surfaces at
    finalize. Fully disabling thinking is no longer expressible on these models
    (`none`/`off` are not valid ThinkingLevel values; `minimal` is the floor);
    `low` is chosen because it makes the batch path byte-identical in intent to
    `translator._gemini_low_thinking`, which has always been right here.

    Default-high thinking consumed >50% of output budget in the 2026-05-19
    incident (D-084); the earlier `thinking_budget=2048` is a SOFT allowance
    that gemini-3-pro IGNORES (D-163: 12–19k thinking tokens/chapter observed
    despite it), so it neither bounded cost/latency nor (on the rescue path)
    prevented truncation. `thinking_level` is gemini-3's hard control — the
    realtime translate/polish paths cap identically via litellm
    `reasoning_effort='low'` (translator._gemini_low_thinking). Translation/
    polish do not need deep reasoning (ICML 2026: reasoning is neutral-to-harmful
    for MT). Gemini 2.5 Pro: low fixed `thinking_budget=1024` — 2.5 uses the
    numeric budget (`thinking_level` is gemini-3-only) and can't be disabled
    (floor 128), so a low budget trims its dynamic ~8192 default (D-166). Critic
    keeps its full thinking (not routed here).
    """
    from google.genai import types as genai_types  # type: ignore
    caps = gemini_caps(model)
    if caps is not None:
        # D-727: a caps model is asked by level, never by budget. Before this it
        # fell through every branch below and returned None — provider default.
        level = (_gemini_translate_effort(model) if pass_kind == "translate"
                 else None) or caps.floor
        return genai_types.ThinkingConfig(
            thinking_level=level if level in caps.levels else caps.floor)
    m = model.lower()
    # Generation decides BEFORE tier. The reverse order shipped gemini-3 Flash
    # the 2.5-era numeric lever and killed two of the four models in the picker
    # — see the D-241 note above. Keep `gemini-3` first.
    if "gemini-3" in m:
        level = (_gemini_translate_effort(model) if pass_kind == "translate"
                 else None) or "low"
        return genai_types.ThinkingConfig(thinking_level=level)
    if "gemini-2.5" in m and "pro" in m:
        return genai_types.ThinkingConfig(thinking_budget=1024)
    if "flash" in m:
        return genai_types.ThinkingConfig(thinking_budget=0)
    return None


_BATCH_TEMPERATURE = 0.3


def _resolve_temperature(t: float | None) -> float:
    """Default to _BATCH_TEMPERATURE when caller didn't specify. Lets
    legacy call sites (tests, ad-hoc scripts) keep the old behaviour while
    UI-driven jobs pass an explicit value through."""
    return _BATCH_TEMPERATURE if t is None else t


# ── Prompt building (shared across providers) ────────────────────────────────

def sample_source_text(chapters: list[dict], limit: int = 4000) -> str:
    """A few thousand characters of the book's own marked text.

    Only ever used to ask what SCRIPT the source is in, so a shallow sample is
    enough and the cap keeps this off the hot path. Markers and tags are left in
    — they are ASCII and `source_is_han_kana` counts only letters, so they
    dilute nothing.
    """
    out: list[str] = []
    total = 0
    for ch in chapters:
        text = ch.get("marked_text") or ""
        out.append(text[: limit - total])
        total += len(out[-1])
        if total >= limit:
            break
    return "".join(out)


def _build_system_prompt(
    target_language: str,
    glossary: dict | None,
    custom_instructions: str = "",
    source_sample: str = "",
) -> str:
    """One-time system instructions for an entire batch chapter.

    Identical across every chapter in a batch so Anthropic's prompt cache
    can amortise it at 10% of full price after the first hit.

    `source_sample` is a few thousand characters of the book itself, used only
    to decide whether the furigana paragraph belongs here. Empty (the default,
    and what every legacy caller passes) means the prompt is byte-identical to
    the one before that paragraph existed — which is the point: the cached
    prefix of a Latin-source book must not move for a rule about Japanese.
    """
    parts = [
        f"You are a professional literary translator working into {target_language}.",
        "",
        "The input is one chapter of an EPUB book. Each translatable element is",
        "wrapped in unique markers ⟦Pn⟧...⟦/Pn⟧ where n is an integer. Inside",
        "each marker is HTML — translate the human-readable text but keep every",
        "tag and attribute exactly as given. Inline tags (<em>, <strong>, <span>,",
        "<a>, etc.) MUST be preserved with the same attributes.",
        "",
        "ABSOLUTE OUTPUT RULES:",
        "1. Output every input marker exactly: same number, same digits, same brackets.",
        "2. Do not merge, split, drop, reorder, or invent markers.",
        "3. Do not translate the markers themselves — only the content between them.",
        "4. Output ONLY the translated marked segments. No prose, no preamble,",
        "   no markdown code fences, no explanations.",
        "5. Never translate filenames, src/href/class/id values, or any HTML",
        "   attribute. Only translate text between tags.",
        "6. Escape XML-reserved characters in text content: write & as &amp;,",
        "   < as &lt;, > as &gt;. Inside attribute values also escape \" as",
        "   &quot;. Example: 'Tom & Jerry' → 'Tom &amp; Jerry'. Do not",
        "   double-escape: '&amp;' stays '&amp;', '&lt;' stays '&lt;'.",
    ]
    # Only for a Han/kana source — see ruby_guidance_for's docstring for why the
    # gate is on the script and not on a flag or the book's declared language.
    ruby = ruby_guidance_for(source_sample)
    if ruby:
        parts += ["", ruby]
    # The user's instructions are ADDED with a stated precedence over the
    # glossary's style guidance, not swapped in for the book's voice — the shared
    # builder in translator.py keeps realtime and batch from drifting.
    glossary_section = _format_glossary(glossary)
    if glossary_section:
        parts.append(glossary_section)
    custom_section = _format_custom_instructions(custom_instructions, glossary)
    if custom_section:
        parts.append(custom_section.lstrip("\n"))
    return "\n".join(parts)


def _build_user_prompt(marked_text: str, target_language: str) -> str:
    """Per-chapter user message — short, the marked content does the work.

    The instruction tail restates the most critical structural rules as a
    strict subset of the system prompt's ABSOLUTE OUTPUT RULES. The system
    prompt is followed by the (often large) glossary and then the cache-padding
    block, so those rules otherwise sit far from the point of generation — the
    "lost in the middle" zone. This user message is the last text the model
    reads before it answers, so echoing the rules here reinforces them via
    recency. Kept a strict subset (never a paraphrase) so the two can never
    conflict; XML-escaping is deliberately omitted — it has a deterministic
    code-side fallback (reinsert_translations) and need not be amplified here.
    """
    return (
        f"Translate every marked segment below into {target_language}.\n"
        "- Reproduce every ⟦Pn⟧ / ⟦/Pn⟧ marker exactly and in order: same "
        "count, same digits. Never merge, split, drop, reorder, or invent markers.\n"
        "- Preserve all inline HTML tags and their attributes; never translate "
        "attribute values (src, href, class, id).\n"
        "- Output only the translated marked segments — no prose, no preamble, "
        "no code fences.\n\n"
        f"{marked_text}"
    )


# ── Mistral ──────────────────────────────────────────────────────────────────

def _mistral_client(api_key: str):
    """Construct (or return cached) Mistral SDK client.

    The mistralai package has moved its top-level class around between
    releases (>=1.0 puts it at `mistralai.Mistral`; older versions had it
    under `mistralai.client.Mistral`). We try both so the worker keeps
    booting regardless of which version is pinned in requirements.txt.
    """
    def _build(k: str):
        try:
            from mistralai import Mistral  # type: ignore
            return Mistral(api_key=k)
        except ImportError:
            from mistralai.client import Mistral  # type: ignore
            return Mistral(api_key=k)
    return _cached_client("mistral", api_key, _build)


def _submit_mistral(
    model: str,
    chapters: list[dict],
    target_language: str,
    glossary: dict | None,
    api_key: str,
    temperature: float | None = None,
    custom_instructions: str = "",
) -> tuple[str, dict[str, str]]:
    """Submit a Mistral batch via the file-upload path.

    mistralai==1.5.0 (and presumably forward) removed the inline
    `requests=` kwarg from `client.batch.jobs.create`; the only supported
    path now is:
        1. Build JSONL where each line is {"custom_id": ..., "body": {...}}
        2. Upload it via `client.files.upload(file=..., purpose="batch")`
        3. `client.batch.jobs.create(input_files=[file_id], endpoint=..., model=..., metadata=...)`

    metadata values must be strings — the SDK rejects ints/bools — so we
    stringify everything we pass in.
    """
    client = _mistral_client(api_key)
    system_prompt = _build_system_prompt(
        target_language, glossary, custom_instructions,
        source_sample=sample_source_text(chapters))
    resolved_temp = _resolve_temperature(temperature)

    # 1. Build the JSONL payload.
    custom_id_map: dict[str, str] = {}
    jsonl_lines: list[str] = []
    for i, ch in enumerate(chapters):
        ch_idx    = ch.get("ch_idx", i)
        sub_total = ch.get("sub_batch_total", 1)
        sub_idx   = ch.get("sub_batch_idx", 0)
        cid = (f"chapter_{ch_idx:04d}_{sub_idx:02d}"
               if sub_total > 1 else f"chapter_{ch_idx:04d}")
        custom_id_map[cid] = ch["chapter_id"]
        request_obj = {
            "custom_id": cid,
            "body": {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": _build_user_prompt(ch["marked_text"], target_language)},
                ],
                "max_tokens": _batch_max_tokens(model),
                "temperature": resolved_temp,
                **_mistral_batch_thinking(model),
            },
        }
        jsonl_lines.append(json.dumps(request_obj, ensure_ascii=False))
    jsonl_bytes = "\n".join(jsonl_lines).encode("utf-8")

    # 2. Upload as a "batch" file. mistralai >=1.0 expects a dict matching
    #    the File schema (file_name + content); older clients may instead
    #    accept a file-like object. Try the dict form first.
    file_payload = {
        "file_name": "epub_translation_batch.jsonl",
        "content": jsonl_bytes,
    }
    try:
        upload_resp = client.files.upload(file=file_payload, purpose="batch")
    except TypeError:
        # Fall back for older SDKs that wanted a BytesIO file-like object.
        import io
        file_obj = io.BytesIO(jsonl_bytes)
        file_obj.name = "epub_translation_batch.jsonl"  # type: ignore[attr-defined]
        try:
            upload_resp = client.files.upload(file=file_obj, purpose="batch")
        except TypeError:
            # Older still: positional or `content=` argument shape.
            upload_resp = client.files.create(  # type: ignore[attr-defined]
                file=file_obj, purpose="batch",
            )

    input_file_id = getattr(upload_resp, "id", None) or upload_resp["id"]

    # 3. Create the batch job using the uploaded file.
    create_kwargs = {
        "input_files": [input_file_id],
        "endpoint": "/v1/chat/completions",
        "model": model,
        "metadata": {
            "job_type": "epub_translation_batch",
            "target_language": str(target_language),
            "chapter_count": str(len(chapters)),
        },
    }
    job = client.batch.jobs.create(**create_kwargs)
    return job.id, custom_id_map


# Deliberately False — H13 Mistral expired-routing is written off (D-125). The
# salvage path (absorb a TIMEOUT_EXCEEDED batch's billed partials instead of
# discarding them) was never runtime-verified and we chose not to spend the
# verification round-trip on a rare edge case. The mechanism + test stay intact;
# flip to True only after confirming with scripts/verify_mistral_timeout.py that
# a timed-out Mistral batch exposes completed results in outputs/results/output-file.
# OpenAI expired-routing is live and verified; this flag mirrors _GEMINI_EXPIRED_ROUTING_ENABLED.
_MISTRAL_EXPIRED_ROUTING_ENABLED = False


def _check_mistral(provider_batch_id: str, api_key: str) -> str:
    client = _mistral_client(api_key)
    job = client.batch.jobs.get(job_id=provider_batch_id)
    status = getattr(job, "status", "")
    if status == "SUCCESS":
        return STATUS_COMPLETED
    if status == "TIMEOUT_EXCEEDED" and _MISTRAL_EXPIRED_ROUTING_ENABLED:
        # Completed requests remain downloadable — fetch instead of
        # discarding paid results (H13). NOTE: results are only
        # downloadable for ~24h after the job ended.
        return STATUS_EXPIRED
    if status == "CANCELLATION_REQUESTED":
        return STATUS_CANCELLING
    if status in ("TIMEOUT_EXCEEDED", "FAILED", "CANCELLED"):
        return STATUS_FAILED
    return STATUS_PENDING


def _extract_mistral_message(response_obj) -> str | None:
    """Drill through one Mistral batch result to the message content string.

    The shape varies between SDK versions:
      * dict with response.body.choices[0].message.content
      * dict with response.choices[0].message.content

    Mistral occasionally wraps batch responses in markdown ``` fences
    (CLAUDE.md notes the JSON-mode quirk). Strip defensively here so the
    marker-based reinsert downstream doesn't trip on a fenced wrapper —
    `_strip_code_fences` is a no-op on un-fenced text, mirroring what
    realtime translation already does in translator.py.
    """
    try:
        body = response_obj["response"].get("body") or response_obj["response"]
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    content = mistral_answer_text(content)
    return None if content is None else _strip_code_fences(content)


def mistral_answer_text(content) -> str | None:
    """The answer in a Mistral `message.content`, without its thinking.

    A string on the models that do not reason. A reasoning reply is a LIST,
    `[{"type": "thinking", …}, {"type": "text", "text": …}]`, which litellm
    flattens in realtime and nobody flattens in a batch file (D-737).
    """
    if isinstance(content, list):
        parts = [p.get("text") for p in content
                 if isinstance(p, dict) and p.get("type") == "text"]
        return "".join(p for p in parts if isinstance(p, str))
    return content if isinstance(content, str) else None


def _mistral_batch_thinking(model: str) -> dict:
    """The realtime thinking level as raw body fields: no litellm here, so no
    `extra_body` wrapper either."""
    from app.translator import _mistral_low_thinking
    return dict(_mistral_low_thinking(model).get("extra_body") or {})


def _extract_mistral_usage(response_obj) -> tuple[str, dict[str, Any]] | None:
    """Drill through one Mistral batch result to (model, usage_dict).
    Returns None if the shape doesn't match (older SDK lacking usage,
    error responses). Symmetric with _extract_mistral_message — same
    body-vs-no-body fallback chain.

    THE CACHED-TOKEN FLATTEN, AND WHY IT WAS MISSING FOR A MONTH.

    Mistral began reporting `prompt_tokens_details.cached_tokens` on
    2026-07-08 — a sharp line in this machine's own batch dumps: 0 of 1 561
    records before that date carry it, 100% of every job after it does. This
    function passed the usage block through with `dict(usage)`, so the nested
    field arrived intact and unread: `record_batch_usage` looks for
    `cached_tokens` at the TOP level, and the cached prefix therefore stayed in
    `prompt_tokens` and was billed at the full input rate.

    `_fetch_openai` has flattened it since it shipped (see the `ptd` block in
    `fetch_batch_results`), and `UsageRecord.from_response` — the REALTIME
    path — already names Mistral in its promotion guard and already says both
    providers report prompt_tokens inclusive of cached. So the convention was
    settled in this repo before the batch path was written; only this line was
    missing, which is why the two paths priced the same tokens differently.

    Confirmed against the Mistral console (2026-08-08), one batch job on
    2026-08-05, the only mistral-large batch that day:

        Output  console 188 tn   ours 188 280                <- the anchor
        Cached  console 186 tn   ours 186 048
        Input   console 252 tn   prompt - cached = 252 321   <- MATCH
                                 prompt          = 438 369   <- what we billed

    The flatten is deliberately NOT a promotion: `record_batch_usage` owns
    "cached is inside prompt, so subtract" for every provider, and duplicating
    that here is how the two would drift.
    """
    try:
        body = response_obj["response"].get("body") or response_obj["response"]
        usage = body.get("usage") or {}
        if not usage:
            return None
        model = body.get("model") or response_obj.get("model") or ""
        out = dict(usage)
        ptd = usage.get("prompt_tokens_details") or {}
        cached = int(ptd.get("cached_tokens") or 0)
        if cached and not out.get("cached_tokens"):
            out["cached_tokens"] = cached
        # Same flatten, same reason, for hidden reasoning: `dict(usage)` carries
        # the nested block through intact, and a nested field that arrives intact
        # and unread is exactly how cached_tokens went unbilled for a month.
        # `record_batch_usage` reads both shapes, so this is belt-and-braces —
        # but the flat key is the one every other fetcher emits, and one shape
        # across four providers is cheaper to reason about than two.
        ctd = usage.get("completion_tokens_details") or {}
        reasoning = int(ctd.get("reasoning_tokens") or 0) if isinstance(ctd, dict) else 0
        if reasoning and not out.get("reasoning_tokens"):
            out["reasoning_tokens"] = reasoning
        return str(model), out
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def _extract_mistral_finish_reason(response_obj) -> str:
    """Return finish_reason for one Mistral batch result, or "" on any error.

    Mistral uses "length" (same as OpenAI) when the model hit MAX_TOKENS.
    Symmetric with _extract_mistral_message — same body-vs-no-body fallback.
    """
    try:
        body = response_obj["response"].get("body") or response_obj["response"]
        return str(body["choices"][0].get("finish_reason") or "")
    except (KeyError, IndexError, TypeError):
        return ""


def _fetch_mistral(provider_batch_id: str, api_key: str) -> BatchFetchResult:
    client = _mistral_client(api_key)
    job = client.batch.jobs.get(job_id=provider_batch_id)
    out = BatchFetchResult()
    # Idempotency guard: a result for the same custom_id may appear in more
    # than one of the SDK shapes below (e.g. older SDKs populate both
    # `outputs` and `results` with the same data). Without this set we'd
    # double-append usage_records and double-bill in the aggregator. Text
    # writes are last-write-wins so they're already idempotent, but the
    # set keeps both shapes consistent and lets _absorb skip cheaply.
    processed_cids: set[str] = set()

    def _absorb(cid: str | None, response_obj) -> bool:
        """Pull text + usage out of one result object. Returns True if at
        least the text was captured. Skips cids already absorbed via a
        previous fallback path so we can run all paths without
        double-counting."""
        if not cid or cid in processed_cids:
            return False
        if not isinstance(response_obj, dict):
            return False
        text = _extract_mistral_message(response_obj)
        captured = False
        # Detect output truncation (model hit MAX_TOKENS). Mistral uses
        # "length" — same signal as OpenAI. Populate truncated_custom_ids
        # so the D-084 fail-guard in finalize_batch_job fires and the user
        # sees a clear error instead of a silently half-translated EPUB.
        # We still store the partial text (it may contain valid early markers).
        finish_reason = _extract_mistral_finish_reason(response_obj)
        if finish_reason == "length":
            logger.warning(
                "Mistral batch truncated custom_id=%s finish_reason=length "
                "— partial translation accepted; D-084 fail-guard will fire",
                cid,
            )
            out.truncated_custom_ids.append(cid)
        if text:
            out.text_by_custom_id[cid] = text.strip()
            captured = True
        usage_pair = _extract_mistral_usage(response_obj)
        if usage_pair is not None:
            model, usage_dict = usage_pair
            out.usage_records.append({
                "custom_id": cid,
                "model": model,
                "usage": usage_dict,
            })
        if captured or usage_pair is not None:
            processed_cids.add(cid)
        return captured

    # All three paths run sequentially. `_absorb` is idempotent so the same
    # cid in both `outputs` and `results` is safe; expensive file-download
    # only triggers when the in-memory paths produced nothing. The previous
    # early-return on `outputs` masked recovery: if outputs was populated
    # but its shape was unparseable on the installed SDK, results /
    # file-download were never tried even though they might have worked.
    attempted_any = False

    outputs = getattr(job, "outputs", None)
    if outputs:
        attempted_any = True
        for o in outputs:
            try:
                cid = o.get("custom_id")
            except AttributeError:
                continue
            _absorb(cid, o)

    results = getattr(job, "results", None)
    if results:
        attempted_any = True
        for r in results:
            try:
                cid = r.get("custom_id")
            except AttributeError:
                continue
            _absorb(cid, r)

    # File download is a network round-trip + JSONL parse. Only trigger when
    # the cheaper in-memory paths returned nothing — at that point the file
    # is the only remaining recovery surface.
    #
    # KNOWN GAP (audit M3, separate fix): this zero-only trigger means a
    # PARTIALLY populated `outputs`/`results` shape masks the output file —
    # the remainder becomes "missing" and goes to realtime rescue. Affects
    # the H13 expired path the same way. Fix direction: trigger when
    # processed_cids covers fewer cids than the caller submitted.
    if not processed_cids:
        output_file = getattr(job, "output_file", None)
        if output_file:
            attempted_any = True
            try:
                file_resp = client.files.download(file_id=output_file)
                if hasattr(file_resp, "iter_lines") and callable(file_resp.iter_lines):
                    lines = file_resp.iter_lines()
                elif hasattr(file_resp, "text"):
                    lines = file_resp.text.splitlines()
                else:
                    lines = str(file_resp).splitlines()
                skipped_lines = 0
                total_lines = 0
                for line_no, line in enumerate(lines, start=1):
                    if isinstance(line, (bytes, bytearray)):
                        line = line.decode("utf-8", errors="replace")
                    if not line or not str(line).strip():
                        continue
                    total_lines += 1
                    try:
                        obj = json.loads(line)
                    except (json.JSONDecodeError, ValueError) as line_exc:
                        skipped_lines += 1
                        logger.warning(
                            "Mistral batch line decode failed at line %d: %s "
                            "(content[:200]=%r)",
                            line_no, line_exc, str(line)[:200],
                        )
                        continue
                    cid = obj.get("custom_id")
                    _absorb(cid, obj)
                if skipped_lines:
                    logger.warning(
                        "Mistral batch %s: %d of %d JSONL lines unparseable — "
                        "results may be incomplete; finalize will rescue missing custom_ids",
                        provider_batch_id, skipped_lines, total_lines,
                    )
            except Exception as exc:
                logger.warning(
                    "Mistral batch file download interrupted: %s "
                    "(already-parsed results are preserved; rescue path will fill gaps)",
                    exc,
                )

    if attempted_any and not processed_cids:
        logger.warning(
            "Mistral batch %s: all fetch paths empty/unparseable on this "
            "SDK — no results recovered",
            provider_batch_id,
        )
    return out


# ── Anthropic ────────────────────────────────────────────────────────────────

def _anthropic_client(api_key: str):
    def _build(k: str):
        import anthropic  # type: ignore
        return anthropic.Anthropic(api_key=k)
    return _cached_client("anthropic", api_key, _build)


def _anthropic_batches_api(client):
    """Resolve the batches API namespace for whatever anthropic SDK is installed.

    The Message Batches API was a beta in anthropic==0.40.0 and was promoted
    to GA in 0.41+. The two paths expose identical create/retrieve/results
    signatures and identical response shapes (BetaMessageBatch is a strict
    structural subset of MessageBatch — same .id, .processing_status,
    .custom_id, .result.type, .result.message.content fields), so we just
    pick whichever attribute path the installed SDK exposes.

    Order matters: the GA path wins when both exist, so a future upgrade
    automatically drops the beta header overhead.
    """
    msgs = getattr(client, "messages", None)
    if msgs is not None and hasattr(msgs, "batches"):
        return msgs.batches  # GA: anthropic >=0.41
    beta = getattr(client, "beta", None)
    if beta is not None:
        beta_msgs = getattr(beta, "messages", None)
        if beta_msgs is not None and hasattr(beta_msgs, "batches"):
            return beta_msgs.batches  # beta: anthropic ==0.40.x
    raise RuntimeError(
        "Installed anthropic SDK has no Message Batches API. "
        "Upgrade with `pip install -U anthropic` (>=0.40 required for beta, "
        ">=0.41 for GA)."
    )


def _submit_anthropic(
    model: str,
    chapters: list[dict],
    target_language: str,
    glossary: dict | None,
    api_key: str,
    temperature: float | None = None,
    custom_instructions: str = "",
) -> tuple[str, dict[str, str]]:
    client = _anthropic_client(api_key)
    batches_api = _anthropic_batches_api(client)
    system_prompt = _build_system_prompt(
        target_language, glossary, custom_instructions,
        source_sample=sample_source_text(chapters))
    resolved_temp = _resolve_temperature(temperature)

    # Pad the system prompt above Anthropic's per-model cache minimum so the
    # cache_control: ephemeral wrap below actually engages. Without padding,
    # the natural prompt (~500-1200 tokens) sits below the threshold for every
    # current Anthropic model and the cache silently never writes — every
    # chapter in the batch then pays full input price for the system block.
    if _is_anthropic_model(model):
        system_prompt = _pad_system_prompt_for_cache(system_prompt, model)
        print(
            f"[BatchSystemPrompt] chars={len(system_prompt)} "
            f"est_tokens={len(system_prompt)//4} model={model}"
        )

    # cache_control on the system block makes Anthropic cache it across every
    # chapter in this batch. First request pays full price, rest pay 10%.
    # ttl=1h: Anthropic's default ephemeral TTL is 5 min, but the batch API
    # processes individual requests over a longer window. The Tuberculosis
    # empirical (CALIBRATION.md §4) showed ~18 cache_writes on a stable
    # prompt across 34 calls — each 5-min window lapsed under processing
    # latency, forcing re-cache. 1h TTL pays 2× input rate on the single
    # cache_write but eliminates the multi-write pattern.
    system_blocks = [{
        "type": "text",
        "text": system_prompt,
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    }]

    custom_id_map: dict[str, str] = {}
    requests_list = []
    for i, ch in enumerate(chapters):
        ch_idx    = ch.get("ch_idx", i)
        sub_total = ch.get("sub_batch_total", 1)
        sub_idx   = ch.get("sub_batch_idx", 0)
        cid = (f"chapter_{ch_idx:04d}_{sub_idx:02d}"
               if sub_total > 1 else f"chapter_{ch_idx:04d}")
        custom_id_map[cid] = ch["chapter_id"]
        params = {
            "model": model,
            "max_tokens": _batch_max_tokens(model),
            "system": system_blocks,
            "messages": [{
                "role": "user",
                "content": _build_user_prompt(ch["marked_text"], target_language),
            }],
        }
        # Opus 4.8+ rejects the temperature field entirely (D-134); omit it.
        if not _anthropic_rejects_temperature(model):
            params["temperature"] = resolved_temp
        # Sonnet 5 and Opus 5 default adaptive thinking ON; the job's setting
        # decides, and `{}` here means the model has no default to answer.
        params.update(anthropic_thinking_kwargs(model))
        requests_list.append({"custom_id": cid, "params": params})

    batch = batches_api.create(requests=requests_list)
    return batch.id, custom_id_map


# ── Anthropic polish-batch ───────────────────────────────────────────────────
#
# Polish differs from translation-batch in three ways:
#   1. One chapter contributes one OR MORE requests — chapters are split
#      into block-batches (max 64 blocks each); each batch is a separate
#      Anthropic batch-request.
#   2. The system prompt comes as a (stable, dynamic) tuple from
#      build_polish_system_prompt: stable carries voice profile + glossary
#      + custom instructions and is shared across all chapters → cached;
#      dynamic carries per-chapter critic feedback → uncached.
#   3. The user payload is a {"blocks": [...]} JSON object (not marked
#      text), mirroring what _post_blocks_to_llm sends in sync polish.
#
# Custom-id convention: f"ch{ch_idx:04d}_b{batch_idx:02d}". Anthropic
# requires custom_id to match ^[a-zA-Z0-9_-]{1,64}$ — chapter_ids from
# ebooklib carry '.xhtml' and other invalid characters, so cids are
# synthetic ASCII tokens. The real chapter_id is preserved in the
# returned custom_id_map for finalize_polish_batch_job.

# D-022: polish runs at temperature=1.0 in both sync and batch. The
# polish prompt is written for the full sampling distribution (creative
# task — author voice, rhythm). We hardcode the value here rather than
# read _BATCH_TEMPERATURE because the latter is 0.3, intentional for
# translation-batch (rigorous translation), and inheriting it would
# silently downgrade polish quality.
_POLISH_BATCH_TEMPERATURE = 1.0

# Polish-batch output cap = the same per-model cap translate uses,
# _batch_max_tokens(model) (Gemini polish already did this; Anthropic/OpenAI/
# Mistral were unified to it). A truncated polish batch aborts the whole job
# (finalize_polish_batch_job, no rescue), so it needs translate's headroom —
# the old 24k hardcode was sized for 15-block batches and never scaled when
# batches grew to 64, so dense chapters truncated against it. Realtime/sync
# polish keeps its own 16k cap + recursive split-fallback
# (app.translator._post_blocks_to_llm), which recovers without the higher cap.


def _build_polish_system_blocks(
    system: "str | tuple[str, str]", model: str,
) -> list[dict]:
    """Build the Anthropic system-block list for one polish request.

    Mirrors sync polish's _build_system_message + _pad_system_prompt_for_cache:
      - tuple form (stable, dynamic) — stable padded + cached,
        dynamic appended uncached. Critic-feedback case.
      - str form — single padded + cached block. No critic feedback.

    Padding only applies to Anthropic models (matches the guard in
    _submit_anthropic above). For non-Anthropic models this helper is
    a no-op format conversion.
    """
    if isinstance(system, tuple):
        stable, dynamic = system
        if _is_anthropic_model(model):
            stable = _pad_system_prompt_for_cache(stable, model)
            assert isinstance(stable, str)
        blocks: list[dict] = [{
            "type": "text",
            "text": stable,
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }]
        if dynamic:
            blocks.append({
                "type": "text",
                "text": dynamic,
            })
        return blocks

    if _is_anthropic_model(model):
        system = _pad_system_prompt_for_cache(system, model)
        assert isinstance(system, str)
    return [{
        "type": "text",
        "text": system,
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    }]


def _submit_anthropic_polish_batch(
    model: str,
    chapter_specs: list[dict],
    api_key: str,
    temperature: float = 1.0,
) -> tuple[str, dict[str, str]]:
    """Submit a polish batch to the Anthropic Messages-Batches API.

    `chapter_specs` is a list of dicts; each dict describes one chapter:
      - "chapter_id": str — used as the custom_id prefix.
      - "system_prompt": str | (str, str) — the (stable, dynamic) tuple
        from build_polish_system_prompt, or a plain str if no critic
        feedback was injected.
      - "block_batches": list[list[dict]] — pre-split blockbatches; each
        inner list is one batch's worth of {"id": int, "html": str}
        dicts that will be JSON-encoded as the user payload.

    Returns (batch_id, custom_id_map) — same shape as `_submit_anthropic`
    so cron-poller / fetch infrastructure treats both the same way.
    custom_id_map[full_cid] = chapter_id for grouping results in
    finalize_polish_batch_job.
    """
    client = _anthropic_client(api_key)
    batches_api = _anthropic_batches_api(client)

    custom_id_map: dict[str, str] = {}
    requests_list: list[dict] = []

    for ch_idx, ch in enumerate(chapter_specs):
        chapter_id: str = ch["chapter_id"]
        system: str | tuple[str, str] = ch["system_prompt"]
        block_batches: list[list[dict]] = ch["block_batches"]

        system_blocks = _build_polish_system_blocks(system, model)

        for batch_idx, blocks in enumerate(block_batches):
            cid = f"ch{ch_idx:04d}_b{batch_idx:02d}"
            custom_id_map[cid] = chapter_id
            user_payload = json.dumps({"blocks": blocks}, ensure_ascii=False)
            params = {
                "model": model,
                "max_tokens": _batch_max_tokens(model),
                "system": system_blocks,
                "messages": [{
                    "role": "user",
                    "content": user_payload,
                }],
            }
            # Opus 4.8+ rejects the temperature field entirely (D-134); omit it.
            if not _anthropic_rejects_temperature(model):
                params["temperature"] = temperature
            # Same owner as translate and as realtime — see the import.
            params.update(anthropic_thinking_kwargs(model))
            requests_list.append({"custom_id": cid, "params": params})

    batch = batches_api.create(requests=requests_list)
    return batch.id, custom_id_map


# ── Gemini polish-batch ──────────────────────────────────────────────────────
#
# Mirrors _submit_anthropic_polish_batch but uses the google-genai SDK.
# Differences from Anthropic:
#   1. No per-block cache_control — the (stable, dynamic) tuple from
#      build_polish_system_prompt is flattened to a single string for
#      system_instruction. Gemini 2.5 implicit caching may still hit the
#      stable prefix across requests in the same job.
#   2. Custom-id stored in InlinedRequest.metadata["chapter_key"], which
#      _fetch_gemini already knows how to read (identical to translate-batch).
#   3. max_output_tokens uses _batch_max_tokens (64000 for 2.5 models) — the
#      per-model cap all polish submitters now share (it led; the others
#      followed).
#   4. thinking_budget=0 for Flash (matches translate-batch); default for Pro.

def _submit_gemini_polish_batch(
    model: str,
    chapter_specs: list[dict],
    api_key: str,
    temperature: float = 1.0,
) -> tuple[str, dict[str, str]]:
    """Submit a polish batch to the Google Gemini Batches API.

    Same chapter_specs shape as _submit_anthropic_polish_batch. The
    (stable, dynamic) system-prompt tuple is flattened to a single string
    for system_instruction. Returns (job.name, custom_id_map).
    """
    from google.genai import types as genai_types  # type: ignore

    client = _gemini_client(api_key)

    thinking_config = _gemini_thinking_config(model)

    custom_id_map: dict[str, str] = {}
    requests_list = []

    for ch_idx, ch in enumerate(chapter_specs):
        chapter_id: str = ch["chapter_id"]
        system: str | tuple[str, str] = ch["system_prompt"]
        block_batches: list[list[dict]] = ch["block_batches"]

        if isinstance(system, tuple):
            stable, dynamic = system
            system_text = stable + ("\n\n" + dynamic if dynamic else "")
        else:
            system_text = system

        gen_cfg = genai_types.GenerateContentConfig(
            system_instruction=system_text,
            max_output_tokens=_batch_max_tokens(model),
            temperature=None if gemini_ignores_sampling(model) else temperature,
            thinking_config=thinking_config,
        )

        for batch_idx, blocks in enumerate(block_batches):
            cid = f"ch{ch_idx:04d}_b{batch_idx:02d}"
            custom_id_map[cid] = chapter_id
            user_payload = json.dumps({"blocks": blocks}, ensure_ascii=False)
            requests_list.append(genai_types.InlinedRequest(
                contents=user_payload,
                metadata={"chapter_key": cid},
                config=gen_cfg,
            ))

    job = client.batches.create(
        model=model,
        src=requests_list,
        config=genai_types.CreateBatchJobConfig(display_name="epyx-polish-batch"),
    )
    return job.name, custom_id_map


# ── Mistral polish-batch ─────────────────────────────────────────────────────
#
# Same JSONL-file-upload pattern as _submit_mistral (translation). Each
# block_batch becomes one JSONL line; the full book is one upload + one job.
# _fetch_mistral's multi-fallback path (outputs → results → file-download)
# already calls _strip_code_fences via _extract_mistral_message, so Mistral's
# tendency to wrap JSON in markdown fences is handled transparently.

def _submit_mistral_polish_batch(
    model: str,
    chapter_specs: list[dict],
    api_key: str,
    temperature: float = 1.0,
) -> tuple[str, dict[str, str]]:
    """Submit a polish batch to the Mistral Batch API.

    Same chapter_specs shape as _submit_anthropic_polish_batch. Each
    block_batch becomes one JSONL line. Returns (job.id, custom_id_map).
    """
    client = _mistral_client(api_key)

    custom_id_map: dict[str, str] = {}
    jsonl_lines: list[str] = []

    for ch_idx, ch in enumerate(chapter_specs):
        chapter_id: str = ch["chapter_id"]
        system: str | tuple[str, str] = ch["system_prompt"]
        block_batches: list[list[dict]] = ch["block_batches"]

        if isinstance(system, tuple):
            stable, dynamic = system
            system_text = stable + ("\n\n" + dynamic if dynamic else "")
        else:
            system_text = system

        for batch_idx, blocks in enumerate(block_batches):
            cid = f"ch{ch_idx:04d}_b{batch_idx:02d}"
            custom_id_map[cid] = chapter_id
            user_payload = json.dumps({"blocks": blocks}, ensure_ascii=False)
            jsonl_lines.append(json.dumps({
                "custom_id": cid,
                "body": {
                    "messages": [
                        {"role": "system", "content": system_text},
                        {"role": "user",   "content": user_payload},
                    ],
                    "max_tokens": _batch_max_tokens(model),
                    "temperature": temperature,
                    **_mistral_batch_thinking(model),
                },
            }, ensure_ascii=False))

    jsonl_bytes = "\n".join(jsonl_lines).encode("utf-8")
    file_payload = {"file_name": "epyx_polish_batch.jsonl", "content": jsonl_bytes}
    try:
        upload_resp = client.files.upload(file=file_payload, purpose="batch")
    except TypeError:
        file_obj = io.BytesIO(jsonl_bytes)
        file_obj.name = "epyx_polish_batch.jsonl"  # type: ignore[attr-defined]
        upload_resp = client.files.upload(file=file_obj, purpose="batch")
    input_file_id = getattr(upload_resp, "id", None) or upload_resp["id"]

    job = client.batch.jobs.create(
        input_files=[input_file_id],
        endpoint="/v1/chat/completions",
        model=model,
        metadata={"job_type": "epyx_polish_batch"},
    )
    return job.id, custom_id_map


# ── OpenAI polish-batch ──────────────────────────────────────────────────────
#
# Same JSONL-file-upload + 24h window as _submit_openai (translation).
# System prompt is padded above OpenAI's 1024-token auto-cache threshold so
# the stable prefix is cached across every block_batch in the job.
# o-series reasoning models (o3, o1) omit temperature and use
# max_completion_tokens — same guard as translation. Polish at temperature=1.0
# for standard models (D-022); o-series gets default temperature (not settable).

def _submit_openai_polish_batch(
    model: str,
    chapter_specs: list[dict],
    api_key: str,
    temperature: float = 1.0,
) -> tuple[str, dict[str, str]]:
    """Submit a polish batch to the OpenAI Batch API.

    Same chapter_specs shape as _submit_anthropic_polish_batch. Each
    block_batch becomes one JSONL line. Returns (batch.id, custom_id_map).
    """
    client = _openai_client(api_key)
    uses_mct = _openai_uses_max_completion_tokens(model)  # max_completion_tokens vs max_tokens
    is_reasoning = _is_openai_reasoning_model(model)      # o-series only (no temperature)
    # POLISH, so no `pass_kind` — this keeps D-085's pin whatever the user chose
    # for the translation. Measured, not cautious: gpt-5.6-sol translates 12 of
    # 12 batches cleanly at `high` and burned the whole output cap on BOTH polish
    # calls at the same level, same chapter, same 64 blocks. The polish system
    # prompt is the only difference (4 922 chars vs 3 442).
    reasoning_effort = _openai_reasoning_effort(model)

    custom_id_map: dict[str, str] = {}
    jsonl_lines: list[str] = []

    for ch_idx, ch in enumerate(chapter_specs):
        chapter_id: str = ch["chapter_id"]
        system: str | tuple[str, str] = ch["system_prompt"]
        block_batches: list[list[dict]] = ch["block_batches"]

        if isinstance(system, tuple):
            stable, dynamic = system
            system_text = stable + ("\n\n" + dynamic if dynamic else "")
        else:
            system_text = system
        system_text = _pad_system_prompt_for_cache(system_text, model)

        for batch_idx, blocks in enumerate(block_batches):
            cid = f"ch{ch_idx:04d}_b{batch_idx:02d}"
            custom_id_map[cid] = chapter_id
            user_payload = json.dumps({"blocks": blocks}, ensure_ascii=False)

            body: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_text},
                    {"role": "user",   "content": user_payload},
                ],
            }
            # GPT-5.x + o-series require max_completion_tokens; GPT-4.1 uses max_tokens.
            # GPT-4.1's per-model cap is 32768 (its hard limit); the rest get 64000.
            if uses_mct:
                body["max_completion_tokens"] = _batch_max_tokens(model)
            else:
                body["max_tokens"] = _batch_max_tokens(model)
            # GPT-5.x and o-series reject temperature != 1 — omit for all
            # max_completion_tokens models (gpt-5.x + o-series).
            if not uses_mct:
                body["temperature"] = temperature
            # D-085/D-086: cap reasoning depth on o-series + GPT-5.x so the
            # max_completion_tokens budget reaches visible output.
            if reasoning_effort is not None:
                body["reasoning_effort"] = reasoning_effort

            jsonl_lines.append(json.dumps({
                "custom_id": cid,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }, ensure_ascii=False))

    jsonl_bytes = "\n".join(jsonl_lines).encode("utf-8")
    buf = io.BytesIO(jsonl_bytes)
    buf.name = "epyx_polish_batch.jsonl"
    upload = client.files.create(file=buf, purpose="batch")
    batch = client.batches.create(
        input_file_id=upload.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    return batch.id, custom_id_map


def _anthropic_status_of(batch) -> str:
    """Map a retrieved Anthropic batch to our status vocabulary.

    Split from the retrieve so the same mapping serves a status-only check and
    the combined status+counts read — the provider's vocabulary is the thing
    that must not exist in two copies.
    """
    status = getattr(batch, "processing_status", None)
    if status == "ended":
        return STATUS_COMPLETED
    if status == "canceling":
        return STATUS_CANCELLING
    if status in ("errored", "expired", "canceled"):
        return STATUS_FAILED
    return STATUS_PENDING


def _check_anthropic(provider_batch_id: str, api_key: str) -> str:
    client = _anthropic_client(api_key)
    batches_api = _anthropic_batches_api(client)
    return _anthropic_status_of(batches_api.retrieve(provider_batch_id))


def _iter_preserving_partial(stream, *, label: str, batch_id: str):
    """Yield from a provider result stream, swallowing a mid-download error so
    already-parsed results are preserved (finalize's rescue path then fills the
    gaps). Mirrors the file-download try/except in _fetch_openai / _fetch_mistral
    for Anthropic's streaming results() iterator, which otherwise lets a transient
    network drop discard the entire partially-populated BatchFetchResult."""
    it = iter(stream)
    while True:
        try:
            item = next(it)
        except StopIteration:
            return
        except Exception as exc:  # noqa: BLE001 — provider/transport error, preserve partials
            logger.warning(
                "%s batch %s result-stream download interrupted: %s "
                "(already-parsed results are preserved; rescue path will fill gaps)",
                label, batch_id, exc,
            )
            return
        yield item


def _fetch_anthropic(provider_batch_id: str, api_key: str) -> BatchFetchResult:
    client = _anthropic_client(api_key)
    batches_api = _anthropic_batches_api(client)
    out = BatchFetchResult()
    # Cache-field-presence tally: aggregate signal that surfaces a regression
    # if cache_control / padding / TTL silently stops engaging on batch.
    # Counts results with usage, vs those exposing cache_read_input_tokens
    # (the canary field — present iff Anthropic is reporting cache state at
    # all on this batch response). Single warning fires after the loop.
    results_with_usage = 0
    results_with_cache_field = 0
    batch_model = ""
    for result in _iter_preserving_partial(
        batches_api.results(provider_batch_id),
        label="Anthropic", batch_id=provider_batch_id,
    ):
        cid = getattr(result, "custom_id", None)
        if cid is None:
            continue
        # result.type is one of: succeeded, errored, canceled, expired.
        # Anything other than "succeeded" is a provider-side failure for
        # this request — count it so finalize_batch_job can distinguish
        # "provider rejected" from "never returned".
        result_type = getattr(result.result, "type", None)
        if result_type != "succeeded":
            out.failed_count += 1
            out.failed_custom_ids.append(cid)
            logger.debug(
                "Anthropic batch result failed: custom_id=%s type=%s",
                cid, result_type,
            )
            continue
        msg = getattr(result.result, "message", None)
        if msg is None:
            continue
        # Visible text only, chosen by block TYPE. A run with Anthropic thinking
        # switched on returns `thinking` blocks beside the text, and an older
        # SDK (the 0.40 a local build bundles) does not know that type: it
        # parses the block as a text block whose `.text` is None, and the join
        # died with "sequence item 0: expected str instance, NoneType found" —
        # a finished 74-chapter Opus 5 batch that could not be read (field
        # report 2026-10-28). Filtering on hasattr(text) let it through.
        text_parts = [
            b.text
            for b in (msg.content or [])
            if getattr(b, "type", "text") == "text" and isinstance(getattr(b, "text", None), str)
        ]
        text = "".join(text_parts).strip()
        # Truncation guard (D-085 / D-084 parity for Anthropic). Anthropic
        # surfaces stop_reason="max_tokens" when the response hit max_tokens.
        # With the user's thinking switch on (D-541) the thinking shares the
        # cap, so a hit can also mean the thinking ate it — the guard is right
        # either way: the visible text is incomplete.
        stop_reason = getattr(msg, "stop_reason", None) or ""
        if stop_reason == "max_tokens":
            logger.warning(
                "Anthropic batch truncated custom_id=%s stop_reason=max_tokens "
                "text_chars=%d",
                cid, len(text),
            )
            out.truncated_count += 1
            out.truncated_custom_ids.append(cid)
        elif text:
            out.text_by_custom_id[cid] = text
        # Capture usage even if text was empty — token spend was real.
        usage = getattr(msg, "usage", None)
        if usage is not None:
            results_with_usage += 1
            if not batch_model:
                batch_model = getattr(msg, "model", "") or ""
            usage_dict: dict[str, Any] = {
                "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                "output_tokens": getattr(usage, "output_tokens", 0) or 0,
            }
            # Cache fields are usually absent on Anthropic batch responses
            # but we copy them through if the SDK happens to expose them.
            cache_read = getattr(usage, "cache_read_input_tokens", None)
            if cache_read is not None:
                results_with_cache_field += 1
                usage_dict["cache_read_input_tokens"] = int(cache_read)
            cache_creation = getattr(usage, "cache_creation_input_tokens", None)
            if cache_creation is not None:
                usage_dict["cache_creation_input_tokens"] = int(cache_creation)
            # No `reasoning_tokens` here, and that is Anthropic's shape rather
            # than an omission: it does not itemise thinking in the usage block
            # the way OpenAI (completion_tokens_details.reasoning_tokens) and
            # Gemini (thoughts_token_count) do — extended-thinking output is
            # simply part of output_tokens. Nothing to extract, so the field
            # stays 0 for Anthropic batch rows.
            out.usage_records.append({
                "custom_id": cid,
                "model": getattr(msg, "model", "") or "",
                "usage": usage_dict,
            })
            # Per-result cache observability — fires when LIBYX_CACHE_DEBUG=1.
            # System block isn't available here (batch submit was earlier
            # and one shared block applies to every result), so we log
            # only the per-result usage breakdown plus custom_id for
            # correlation. Tracking cache_creation:cache_read across
            # results in chronological order shows the TTL pattern: with
            # 1h TTL we expect cw>0 only on the first result, cr>0 on
            # the rest. With 5min TTL we'd see cw flickering on across
            # results spaced >5min apart.
            log_cache_debug(
                source="anthropic_batch",
                system_blocks=None,
                usage=usage_dict,
                extra=f"custom_id={cid}",
            )

    # Cache-engagement canary. The only surface we have to detect a regression
    # in cache_control / padding / TTL on the batch path is whether Anthropic
    # exposes cache_read_input_tokens at all. The field has historically been
    # absent on some batch responses, so we only warn when *every* result is
    # missing it — that's the smoking-gun shape for "cache stopped engaging"
    # rather than the noisier "this one result didn't report cache fields".
    if results_with_usage > 0 and results_with_cache_field == 0:
        logger.warning(
            "Anthropic batch missing cache_read_input_tokens on all %d "
            "results — verify padding and cache_control TTL did not regress. "
            "batch_id=%s model=%s",
            results_with_usage, provider_batch_id, batch_model or "?",
        )
    if out.failed_count > 0:
        logger.info(
            "Anthropic batch %s: succeeded=%d failed=%d total=%d",
            provider_batch_id,
            len(out.text_by_custom_id),
            out.failed_count,
            len(out.text_by_custom_id) + out.failed_count,
        )
    return out


# ── OpenAI ───────────────────────────────────────────────────────────────────

def _openai_client(api_key: str):
    def _build(k: str):
        import openai  # type: ignore
        return openai.OpenAI(api_key=k)
    return _cached_client("openai", api_key, _build)


def _submit_openai(
    model: str,
    chapters: list[dict],
    target_language: str,
    glossary: dict | None,
    api_key: str,
    temperature: float | None = None,
    custom_instructions: str = "",
) -> tuple[str, dict[str, str]]:
    """Submit an OpenAI Batch translation job.

    Builds a JSONL file per the OpenAI Batch API spec, uploads it, and
    creates a batch with a 24-hour completion window (50% cheaper than
    synchronous calls). Returns (batch_id, custom_id_map) immediately —
    the caller polls via _check_openai / _fetch_openai.

    o-series reasoning models (o3, o1, …) use max_completion_tokens and
    omit temperature — standard chat params cause a 400 from the API.
    """
    client = _openai_client(api_key)
    system_prompt = _build_system_prompt(
        target_language, glossary, custom_instructions,
        source_sample=sample_source_text(chapters))
    resolved_temp = _resolve_temperature(temperature)
    # Pad above OpenAI's 1024-token auto-cache threshold. OpenAI caches
    # automatically (no cache_control needed); the system block is identical
    # across every chapter so any second-request onward pays ~50% (GPT-4o)
    # or ~25% (GPT-4.1) of prompt-input cost for the cached prefix.
    system_prompt = _pad_system_prompt_for_cache(system_prompt, model)
    logger.debug(
        "OpenAI batch system prompt: chars=%d est_tokens=%d model=%s",
        len(system_prompt), len(system_prompt) // 4, model,
    )
    uses_mct = _openai_uses_max_completion_tokens(model)  # max_completion_tokens vs max_tokens
    is_reasoning = _is_openai_reasoning_model(model)      # o-series only (no temperature)
    # TRANSLATE, so this is the one submitter that reads the user's level. Batch
    # was verified to honour the field with a real batch — low 35/35 vs high
    # 284/450 reasoning tokens on gpt-5.6-sol — which was worth checking rather
    # than assuming: the Gemini batch queue in this same module silently ignores
    # a field that works in realtime.
    reasoning_effort = _openai_reasoning_effort(model, pass_kind="translate")

    custom_id_map: dict[str, str] = {}
    jsonl_lines: list[str] = []
    for i, ch in enumerate(chapters):
        ch_idx    = ch.get("ch_idx", i)
        sub_total = ch.get("sub_batch_total", 1)
        sub_idx   = ch.get("sub_batch_idx", 0)
        cid = (f"chapter_{ch_idx:04d}_{sub_idx:02d}"
               if sub_total > 1 else f"chapter_{ch_idx:04d}")
        custom_id_map[cid] = ch["chapter_id"]

        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _build_user_prompt(ch["marked_text"], target_language)},
            ],
        }
        # GPT-5.x + o-series require max_completion_tokens; GPT-4.1 uses max_tokens.
        # Sending max_tokens to GPT-5.x returns HTTP 400 (D-086, 2026-05-19).
        if uses_mct:
            body["max_completion_tokens"] = _batch_max_tokens(model)
        else:
            body["max_tokens"] = _batch_max_tokens(model)
        # GPT-5.x and o-series reject temperature != 1 ("only default supported").
        # Only send temperature for models that use max_tokens (GPT-4.1 family).
        if not uses_mct:
            body["temperature"] = resolved_temp
        # reasoning_effort = "low" for o-series + GPT-5.x. Caps reasoning
        # depth so the max_completion_tokens budget reaches visible output.
        # Default ("medium") burned >50% of budget on chain-of-thought in
        # the Gemini 3 Pro D-084 incident pattern. None for non-reasoning
        # models (gpt-4.1, gpt-4.1-mini) — those would reject the parameter.
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort

        jsonl_lines.append(json.dumps({
            "custom_id": cid,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": body,
        }, ensure_ascii=False))

    jsonl_bytes = "\n".join(jsonl_lines).encode("utf-8")
    buf = io.BytesIO(jsonl_bytes)
    buf.name = "epub_translation_batch.jsonl"

    upload = client.files.create(file=buf, purpose="batch")
    batch = client.batches.create(
        input_file_id=upload.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    return batch.id, custom_id_map


def _check_openai(provider_batch_id: str, api_key: str) -> str:
    return _openai_status_of(
        _openai_client(api_key).batches.retrieve(provider_batch_id))


def _openai_status_of(batch) -> str:
    """Map a retrieved OpenAI batch to our status vocabulary. See
    `_anthropic_status_of` for why this is split from the retrieve."""
    status = getattr(batch, "status", "")
    if status == "completed":
        return STATUS_COMPLETED
    if status == "expired":
        # Completed requests are in output_file_id (and billed); expired
        # requests are in error_file_id with custom_id preserved. Route
        # to finalize so the paid partials are absorbed (H13).
        return STATUS_EXPIRED
    if status == "cancelling":
        return STATUS_CANCELLING
    if status in ("failed", "cancelled"):
        return STATUS_FAILED
    # validating, in_progress, finalizing → still running
    return STATUS_PENDING


def _fetch_openai(provider_batch_id: str, api_key: str) -> BatchFetchResult:
    """Download and parse the OpenAI batch output NDJSON.

    Output file format (one JSON object per line):
      {"id": "...", "custom_id": "chapter_0000",
       "response": {"status_code": 200, "body": {chat-completion object}},
       "error": null}

    Partial failures (error != null) are logged and skipped — finalize_batch_job
    runs recovery on any missing chapter_ids.
    """
    client = _openai_client(api_key)
    batch = client.batches.retrieve(provider_batch_id)
    out = BatchFetchResult()

    def _absorb_file(file_id: str, is_error_file: bool = False) -> None:
        try:
            content_resp = client.files.content(file_id)
            raw = content_resp.content
            skipped_lines = 0
            total_lines = 0
            for line_no, line_bytes in enumerate(raw.splitlines(), start=1):
                line = line_bytes.decode("utf-8", errors="replace").strip() if isinstance(line_bytes, (bytes, bytearray)) else str(line_bytes).strip()
                if not line:
                    continue
                total_lines += 1
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as line_exc:
                    skipped_lines += 1
                    logger.warning(
                        "OpenAI batch line decode failed at line %d: %s "
                        "(content[:200]=%r)",
                        line_no, line_exc, line[:200],
                    )
                    continue
                cid = obj.get("custom_id")
                if not cid:
                    continue
                if is_error_file:
                    # Top-level "error" field holds batch-routing errors.
                    # Per-request validation errors (e.g. unsupported_parameter)
                    # come back as status_code=400 with error in response.body.
                    err = obj.get("error") or {}
                    if not err:
                        resp = obj.get("response") or {}
                        err = (resp.get("body") or {}).get("error") or {}
                    logger.warning(
                        "OpenAI batch partial failure custom_id=%s code=%s message=%s",
                        cid, err.get("code"), err.get("message"),
                    )
                    out.failed_count += 1
                    out.failed_custom_ids.append(cid)
                    continue
                response = obj.get("response") or {}
                if response.get("status_code") != 200:
                    logger.warning(
                        "OpenAI batch non-200 custom_id=%s status=%s",
                        cid, response.get("status_code"),
                    )
                    out.failed_count += 1
                    out.failed_custom_ids.append(cid)
                    continue
                body = response.get("body") or {}
                choices = body.get("choices") or []
                if not choices:
                    continue
                first_choice = choices[0]
                text = (first_choice.get("message") or {}).get("content") or ""
                # Truncation guard (D-085 / D-084 parity for OpenAI). OpenAI
                # returns finish_reason="length" when the model hit
                # max_completion_tokens (reasoning + visible combined for
                # o-series and GPT-5.x). Treat as truncated and skip — the
                # text is partial and unsafe to apply, and finalize's fail-
                # policy guard will surface it.
                finish_reason = first_choice.get("finish_reason") or ""
                if finish_reason == "length":
                    logger.warning(
                        "OpenAI batch truncated custom_id=%s finish_reason=length "
                        "text_chars=%d",
                        cid, len(text),
                    )
                    out.truncated_count += 1
                    out.truncated_custom_ids.append(cid)
                elif text:
                    out.text_by_custom_id[cid] = text.strip()
                usage = body.get("usage") or {}
                if usage:
                    ptd = usage.get("prompt_tokens_details") or {}
                    cached_t = int(ptd.get("cached_tokens") or 0)
                    # Hidden reasoning, flattened out of
                    # completion_tokens_details. A subset of completion_tokens,
                    # kept for observability and never priced — see
                    # UsageRecord.reasoning_tokens. Before this, a finished batch
                    # run kept NO record of what its thinking cost: the level was
                    # not stored either, so the only way to check whether a raised
                    # reasoning level had landed was to read a rotated sidecar log.
                    ctd = usage.get("completion_tokens_details") or {}
                    usage_dict = {
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "cached_tokens": cached_t,
                        "reasoning_tokens": int(ctd.get("reasoning_tokens") or 0),
                    }
                    # Cache writes (D-728): included in prompt_tokens, billed at
                    # 1.25x on the 5.6/6 families — record_batch_usage gates on
                    # the row having a write rate, same as realtime.
                    cw = int(ptd.get("cache_write_tokens") or 0)
                    if cw:
                        usage_dict["cache_write_tokens"] = cw
                    out.usage_records.append({
                        "custom_id": cid,
                        "model": body.get("model") or "",
                        "usage": usage_dict,
                    })
                    log_cache_debug(
                        source="openai_batch",
                        system_blocks=None,
                        usage={
                            "input_tokens": usage.get("prompt_tokens", 0),
                            "output_tokens": usage.get("completion_tokens", 0),
                            # OpenAI's cached_tokens maps to the cache-read slot
                            "cache_read_input_tokens": cached_t,
                        },
                        extra=f"custom_id={cid}",
                    )
            if skipped_lines:
                logger.warning(
                    "OpenAI batch %s: %d of %d JSONL lines unparseable — "
                    "results may be incomplete; finalize will rescue missing custom_ids",
                    provider_batch_id, skipped_lines, total_lines,
                )
        except Exception as exc:
            label = "error" if is_error_file else "output"
            logger.warning(
                "OpenAI batch %s file download interrupted: %s "
                "(already-parsed results are preserved; rescue path will fill gaps)",
                label, exc,
            )

    output_file_id = getattr(batch, "output_file_id", None)
    if output_file_id:
        _absorb_file(output_file_id, is_error_file=False)

    error_file_id = getattr(batch, "error_file_id", None)
    if error_file_id:
        _absorb_file(error_file_id, is_error_file=True)

    if out.failed_count > 0:
        logger.info(
            "OpenAI batch %s: succeeded=%d failed=%d total=%d",
            provider_batch_id,
            len(out.text_by_custom_id),
            out.failed_count,
            len(out.text_by_custom_id) + out.failed_count,
        )
    return out


# ── Google Gemini ─────────────────────────────────────────────────────────────

def _gemini_client(api_key: str):
    def _build(k: str):
        import google.genai as genai  # type: ignore
        return genai.Client(api_key=k)
    return _cached_client("google", api_key, _build)


def _submit_gemini(
    model: str,
    chapters: list[dict],
    target_language: str,
    glossary: dict | None,
    api_key: str,
    temperature: float | None = None,
    custom_instructions: str = "",
) -> tuple[str, dict[str, str]]:
    """Submit a Gemini inline batch translation job.

    Uses the google-genai SDK with InlinedRequest objects (no GCS required,
    suitable for ≤200 chapters / ~100 MB). Results come back in-memory via
    dest.inlined_responses when the job succeeds — no separate download step.

    Flash models: thinkingBudget=0 (disables chain-of-thought) for speed/cost.
    Pro models: default thinking (quality matters more, billing reflects it).

    The custom-id equivalent is stored in each request's `metadata` dict under
    the key "chapter_key"; the same key appears in each InlinedResponse.metadata
    so we can round-trip chapter_id ↔ cid.
    """
    from google.genai import types as genai_types  # type: ignore

    client = _gemini_client(api_key)
    system_prompt = _build_system_prompt(
        target_language, glossary, custom_instructions,
        source_sample=sample_source_text(chapters))
    resolved_temp = _resolve_temperature(temperature)

    # The translate submitter — the one Gemini batch that reads the user's level.
    thinking_config = _gemini_thinking_config(model, pass_kind="translate")

    custom_id_map: dict[str, str] = {}
    requests_list = []
    for i, ch in enumerate(chapters):
        ch_idx    = ch.get("ch_idx", i)
        sub_total = ch.get("sub_batch_total", 1)
        sub_idx   = ch.get("sub_batch_idx", 0)
        cid = (f"chapter_{ch_idx:04d}_{sub_idx:02d}"
               if sub_total > 1 else f"chapter_{ch_idx:04d}")
        custom_id_map[cid] = ch["chapter_id"]

        gen_cfg = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=_batch_max_tokens(model),
            thinking_config=thinking_config,
            temperature=None if gemini_ignores_sampling(model) else resolved_temp,
        )
        requests_list.append(genai_types.InlinedRequest(
            contents=_build_user_prompt(ch["marked_text"], target_language),
            metadata={"chapter_key": cid},
            config=gen_cfg,
        ))

    job = client.batches.create(
        model=model,
        src=requests_list,
        config=genai_types.CreateBatchJobConfig(display_name="epyx-batch"),
    )
    return job.name, custom_id_map


# TODO(H13): flip to True once runtime-verified that an expired Gemini
# batch actually exposes partial `dest.inlined_responses` for completed
# requests. OpenAI/Mistral expose partials at expiry; Gemini's behavior
# is undocumented — do NOT enable on assumption.
_GEMINI_EXPIRED_ROUTING_ENABLED = False


def _check_gemini(provider_batch_id: str, api_key: str) -> str:
    client = _gemini_client(api_key)
    job = client.batches.get(name=provider_batch_id)
    state = job.state.name if job.state else ""
    if state == "JOB_STATE_SUCCEEDED":
        return STATUS_COMPLETED
    if state == "JOB_STATE_EXPIRED" and _GEMINI_EXPIRED_ROUTING_ENABLED:
        return STATUS_EXPIRED
    if state == "JOB_STATE_CANCELLING":
        return STATUS_CANCELLING
    if state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
        return STATUS_FAILED
    return STATUS_PENDING


def _fetch_gemini(provider_batch_id: str, api_key: str) -> BatchFetchResult:
    """Collect translation text + usage from a completed Gemini inline batch.

    Results live in job.dest.inlined_responses — no HTTP download needed.
    Partial failures (r.error) are logged and skipped; finalize_batch_job
    recovery handles any missing chapter_ids.

    Usage accounting: candidates_token_count (visible output) +
    thoughts_token_count (reasoning/thinking) are summed into
    `completion_tokens` because Gemini bills thinking tokens at the same
    output rate. Flash batches with thinking_budget=0 will have
    thoughts_token_count=0.
    """
    client = _gemini_client(api_key)
    job = client.batches.get(name=provider_batch_id)
    out = BatchFetchResult()

    def _record_usage(resp, cid: str) -> None:
        """Record token spend for one result — including safety-blocked /
        candidate-less ones, which are still billed. Gemini bills thinking
        tokens at the output rate, so candidates_token_count +
        thoughts_token_count are summed into completion_tokens."""
        um = getattr(resp, "usage_metadata", None) if resp is not None else None
        if um is None:
            return
        output_tokens = (
            (getattr(um, "candidates_token_count", None) or 0)
            + (getattr(um, "thoughts_token_count", None) or 0)
        )
        # Gemini reports the cached-prefix subset in `cached_content_token_count`
        # (part of `prompt_token_count`, like OpenAI's prompt_tokens_details).
        # It bills at a fraction of input, so split it out: prompt_tokens keeps
        # only the fresh portion, cache_read_input_tokens the cached one — the
        # disjoint shape compute_cost_usd expects. Without this the whole prompt
        # was billed fresh, over-stating Gemini batch cost (the same blind spot
        # D-174 found on Mistral — but Gemini DOES report it, so we use the real
        # number rather than an estimate).
        prompt_total = getattr(um, "prompt_token_count", None) or 0
        cached = min(getattr(um, "cached_content_token_count", None) or 0, prompt_total)
        out.usage_records.append({
            "custom_id": cid,
            "model": getattr(resp, "model_version", "") or "",
            "usage": {
                "prompt_tokens": prompt_total - cached,
                "completion_tokens": output_tokens,
                "cache_read_input_tokens": cached,
                # Already summed INTO completion_tokens above, and kept here as
                # its own unpriced counter for the same reason the other
                # providers do — so a finished run records what its thinking
                # cost. Do not subtract it from completion_tokens: Gemini bills
                # thinking at the output rate, which is why it was summed in.
                "reasoning_tokens": int(
                    getattr(um, "thoughts_token_count", None) or 0
                ),
            },
        })

    inlined = (job.dest.inlined_responses or []) if job.dest else []
    for r in inlined:
        cid = (r.metadata or {}).get("chapter_key")
        if not cid:
            continue
        if r.error:
            logger.warning(
                "Gemini batch partial failure cid=%s error=%s", cid, r.error,
            )
            out.failed_count += 1
            out.failed_custom_ids.append(cid)
            continue
        if not r.response or not r.response.candidates:
            # Billed but no candidate (e.g. a prompt-level safety block).
            # Classify as a provider-side failure so finalize's miss-ratio
            # guard sees it instead of a phantom "never returned", and still
            # record the billed usage before skipping.
            logger.warning(
                "Gemini batch cid=%s — no candidates in response, treating as failed",
                cid,
            )
            out.failed_count += 1
            out.failed_custom_ids.append(cid)
            _record_usage(getattr(r, "response", None), cid)
            continue

        candidate = r.response.candidates[0]
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        # Drop thought parts before joining. A thinking-enabled request can
        # return the model's reasoning as its own part — `Part(text=…,
        # thought=True)` — and joining it would put reasoning in the book.
        #
        # `thought is True`, deliberately, not truthiness and not a `thought
        # is False` check:
        #   * google-genai 2.4.0 types `Part.thought` as Optional[bool] with
        #     default None, so an ordinary text part carries None, NOT False.
        #     `is False` would therefore match nothing and filter nothing.
        #   * `thought_signature` is NOT usable as the marker: it is an opaque
        #     signature that can ride along on ORDINARY text parts to preserve
        #     context across turns, so filtering on it would discard real
        #     translation — the exact fail-unsafe direction this guard exists
        #     to avoid.
        # Anything else — None, absent, False — keeps the part. Leaking a
        # thought block is bad; silently dropping translated text is worse.
        #
        # Not a fix for the self-correction defect in
        # docs/investigations/GEMINI_SELF_CORRECTION_LEAKAGE.md: that was
        # falsified structurally (parts concatenate in order and cannot
        # interleave; the observed corrections were mid-clause). This closes a
        # gap that has never been seen firing.
        visible: list[str] = []
        thought_parts = 0
        for p in parts:
            if not (hasattr(p, "text") and p.text):
                continue
            if getattr(p, "thought", None) is True:
                thought_parts += 1
                continue
            visible.append(p.text)
        if thought_parts:
            # Warning, not debug: a thought part reaching batch output is
            # information we do not currently have and want to see.
            logger.warning(
                "Gemini batch cid=%s — filtered %d thought part(s) from the "
                "response before joining (%d visible part(s) kept)",
                cid, thought_parts, len(visible),
            )
        text = "".join(visible).strip()

        # Truncation guard: if Gemini stopped because it hit the output cap
        # (MAX_TOKENS), the text is partial — applying it would write a
        # half-translated chapter to the EPUB. Treat as failed so finalize
        # surfaces it (D-084). finish_reason is usually an enum whose .name
        # is "MAX_TOKENS"; fall back to str() for resilience across SDK
        # versions.
        finish_reason = getattr(candidate, "finish_reason", None)
        finish_name = (
            getattr(finish_reason, "name", None)
            or (str(finish_reason) if finish_reason is not None else "")
        )
        # CONTINUATION is Argon's word for the same thing at its 32 768 ceiling
        # (D-727); the SDK enum does not know it, so it arrives as a string.
        if "MAX_TOKENS" in finish_name.upper() or "CONTINUATION" in finish_name.upper():
            logger.warning(
                "Gemini batch truncated cid=%s finish_reason=%s text_chars=%d",
                cid, finish_name, len(text),
            )
            out.truncated_count += 1
            out.truncated_custom_ids.append(cid)
            # Skip text storage — finalize treats unmapped cids as missing
            # and the truncation tally drives the fail-policy guard.
        elif text:
            out.text_by_custom_id[cid] = text
        else:
            # Candidate returned but no usable text and not a truncation — e.g.
            # a SAFETY / RECITATION / PROHIBITED_CONTENT block, or empty parts.
            # Billed but unusable: classify as a provider-side failure so the
            # miss-ratio guard sees it rather than silently re-spending on
            # realtime rescue with a misleading "never returned" tally.
            logger.warning(
                "Gemini batch cid=%s — no usable text (finish_reason=%s), "
                "treating as failed",
                cid, finish_name or "?",
            )
            out.failed_count += 1
            out.failed_custom_ids.append(cid)

        _record_usage(r.response, cid)
    return out


# ── Public API ───────────────────────────────────────────────────────────────

def _strip_litellm_prefix(model_id: str) -> str:
    """Strip a leading 'mistral/' or 'anthropic/' if present.

    We keep the LiteLLM-style id in app/models.py for consistency with the
    realtime path, but the batch SDKs want the raw model name.
    """
    if "/" in model_id:
        return model_id.split("/", 1)[1]
    return model_id


def submit_batch_job(
    provider: str,
    model: str,
    chapters: list[dict],
    target_language: str,
    glossary: dict | None,
    api_key: str,
    temperature: float | None = None,
    custom_instructions: str = "",
) -> tuple[str, dict[str, str]]:
    """Submit a marker-based batch translation. Returns immediately.

    Returns (provider_batch_id, custom_id_map). The map's keys are the
    provider-side custom_ids ("chapter_0000", ...), values are our
    chapter_id strings — used by finalize to re-key results.

    `temperature`, when given, overrides the default _BATCH_TEMPERATURE
    (0.3) on every provider that accepts a temperature parameter. OpenAI
    reasoning models (o3, o1, …) ignore it — the API rejects the field.
    """
    raw_model = _strip_litellm_prefix(model)
    if provider == "mistral":
        return _submit_mistral(raw_model, chapters, target_language, glossary, api_key, temperature=temperature, custom_instructions=custom_instructions)
    if provider == "anthropic":
        return _submit_anthropic(raw_model, chapters, target_language, glossary, api_key, temperature=temperature, custom_instructions=custom_instructions)
    if provider == "openai":
        return _submit_openai(raw_model, chapters, target_language, glossary, api_key, temperature=temperature, custom_instructions=custom_instructions)
    if provider == "google":
        return _submit_gemini(raw_model, chapters, target_language, glossary, api_key, temperature=temperature, custom_instructions=custom_instructions)
    raise ValueError(f"Batch mode not supported for provider {provider!r}")


def check_batch_status(provider: str, provider_batch_id: str, api_key: str) -> str:
    """Poll the provider for batch state. Returns one of the STATUS_* constants."""
    if provider == "mistral":
        return _check_mistral(provider_batch_id, api_key)
    if provider == "anthropic":
        return _check_anthropic(provider_batch_id, api_key)
    if provider == "openai":
        return _check_openai(provider_batch_id, api_key)
    if provider == "google":
        return _check_gemini(provider_batch_id, api_key)
    raise ValueError(f"Batch mode not supported for provider {provider!r}")


def batch_failure_reason(
    provider: str, provider_batch_id: str, api_key: str,
) -> "str | None":
    """Why the provider failed this batch, in the provider's own words.

    Every provider puts a reason on the batch object and Libyx read none of
    them: a failed batch reached the user as "<provider> reported that the
    batch job failed" and nothing else. That sentence is unactionable and it is
    also, often, wrong about where to look — the most common cause of an OpenAI
    batch failing within a minute of submission is `token_limit_exceeded`,
    which is an ACCOUNT-level batch queue limit and has nothing to do with the
    key, the model or the book. Someone whose key works fine in a realtime app
    has no way to discover that from here, because realtime and batch have
    separate limits.

    Called only on the failure branch, so it costs one extra retrieve on a path
    that happens once per batch. Best-effort throughout: a reason that cannot
    be read must never turn a reported failure into a crash, so every arm
    returns None rather than raising.
    """
    try:
        if provider == "openai":
            batch = _openai_client(api_key).batches.retrieve(provider_batch_id)
            # errors.data[*] = {code, message, param, line}
            errors = getattr(batch, "errors", None)
            data = getattr(errors, "data", None) or (
                errors.get("data") if isinstance(errors, dict) else None)
            parts = []
            for item in (data or [])[:3]:
                code = (getattr(item, "code", None)
                        or (item.get("code") if isinstance(item, dict) else None))
                msg = (getattr(item, "message", None)
                       or (item.get("message") if isinstance(item, dict) else None))
                parts.append(" ".join(str(x) for x in (code, msg) if x))
            return "; ".join(p for p in parts if p) or None

        if provider == "google":
            job = _gemini_client(api_key).batches.get(name=provider_batch_id)
            err = getattr(job, "error", None)
            if err is None:
                return None
            msg = getattr(err, "message", None) or str(err)
            code = getattr(err, "code", None)
            return " ".join(str(x) for x in (code, msg) if x) or None

        if provider == "mistral":
            job = _mistral_client(api_key).batch.jobs.get(job_id=provider_batch_id)
            errors = getattr(job, "errors", None) or []
            parts = []
            for item in list(errors)[:3]:
                msg = (getattr(item, "message", None)
                       or (item.get("message") if isinstance(item, dict) else None))
                if msg:
                    parts.append(str(msg))
            return "; ".join(parts) or None

        if provider == "anthropic":
            # Message Batches carry no error object — the only fact available
            # is how many requests errored, and saying that is better than
            # saying nothing.
            batch = _anthropic_batches_api(
                _anthropic_client(api_key)).retrieve(provider_batch_id)
            counts = getattr(batch, "request_counts", None)
            errored = getattr(counts, "errored", None)
            expired = getattr(counts, "expired", None)
            bits = [f"{errored} request(s) errored" if errored else "",
                    f"{expired} expired" if expired else ""]
            return ", ".join(b for b in bits if b) or None
    except Exception:
        logger.debug("could not read a failure reason for %s/%s",
                     provider, provider_batch_id, exc_info=True)
    return None


# ── Batch progress (per-request counts) ──────────────────────────────────────
# check_batch_status() collapses the provider response to one coarse state.
# batch_progress() keeps the per-request counts that 3 of 4 providers expose,
# so the UI can show "how far along" a still-running batch is. Google Gemini's
# inline batch API exposes no counts through the SDK (batch_stats/completion_stats
# are None), so it returns None — callers fall back to the coarse state for Gemini.
#
# MEASURED 2026-09-10 (D-686), so nobody builds it on the SDK's silence: the RAW
# REST resource (`GET v1beta/batches/{id}`) does carry `metadata.batchStats`
# while running — `requestCount`, `pendingRequestCount`, then
# `successfulRequestCount` / `failedRequestCount`. But the counts do not MOVE
# during the run. Two live batches on gemini-3.1-flash-lite, polled every 5-10 s:
# 6 short requests went 6 pending -> 6 succeeded at 136 s, and 40 requests of
# very different lengths (20 to 900 words) went 40 pending -> 40 succeeded at
# 125 s, both in ONE step, seconds before the job reported SUCCEEDED. That is
# Anthropic's frozen-count shape, not a progress bar, so Google stays out of
# _LIVE_PROGRESS_PROVIDERS and this still returns None. What the box shows for a
# slow Gemini batch instead is `gemini_model_health` below.
#
# Normalized shape (all ints):
#   {"total": N, "completed": done, "succeeded": ok, "failed": bad}
# where `completed` = requests no longer processing (succeeded + failed).
# Note: counts are in *requests*, which can exceed chapters because long
# chapters are split across multiple batch requests (see custom_id_map).
# Returns None when the provider exposes no counts or the lookup fails — a
# progress probe must never break polling, so callers also guard with
# try/except, but batch_progress already swallows provider errors into None.


def _progress_mistral(provider_batch_id: str, api_key: str) -> dict | None:
    client = _mistral_client(api_key)
    job = client.batch.jobs.get(job_id=provider_batch_id)
    total = getattr(job, "total_requests", None)
    if total is None:
        return None
    succeeded = getattr(job, "succeeded_requests", 0) or 0
    failed = getattr(job, "failed_requests", 0) or 0
    completed = getattr(job, "completed_requests", None)
    if completed is None:
        completed = succeeded + failed
    out = {"total": int(total), "completed": int(completed),
           "succeeded": int(succeeded), "failed": int(failed)}
    return _with_started(out, _mistral_started(job))


# ── "Has the provider actually started?" ─────────────────────────────────────
# `check_batch_status` collapses QUEUED and RUNNING into one `pending`, because
# the poll loop treats them identically — both mean "ask again later". The USER
# does not experience them identically: one is a queue, the other is work in
# progress, and a run that sits at 0-of-N is read very differently depending on
# which it is.
#
# Observed 2026-08-09: a Mistral batch reported RUNNING for nearly three hours
# with 0 of 18 requests finished, on an account whose previous 123-request batch
# finished in 17 minutes. The screen said "queued on Mistral's side" the whole
# time, because that is all `pending` could say — while the provider's own
# object had `status='RUNNING'` and `started_at` set from the first minute.
#
# Tri-state on purpose. True/False are claims; None means this provider does not
# tell us, and the UI must then keep its older, vaguer wording rather than guess.
# Anthropic is the None case that matters: its `request_counts.processing` is
# non-zero from submission, so it cannot distinguish a queue from work.


def _mistral_started(job) -> "bool | None":
    status = (getattr(job, "status", "") or "").upper()
    if status == "QUEUED":
        return False
    if status in ("RUNNING", "SUCCESS"):
        return True
    return None


def _openai_started(batch) -> "bool | None":
    status = (getattr(batch, "status", "") or "").lower()
    if status == "validating":
        return False
    if status in ("in_progress", "finalizing", "completed"):
        return True
    return None


def _with_started(counts: dict, started: "bool | None") -> dict:
    """Attach `started` only when the provider actually said something.

    Absent means unknown — the same thing Anthropic's counts say by carrying no
    such key at all. A literal `None` in the payload would read as a third state
    the UI would have to special-case, and it would break every caller that
    compares the counts dict whole."""
    if started is None:
        return counts
    return {**counts, "started": started}


def _openai_progress_of(batch) -> dict | None:
    rc = getattr(batch, "request_counts", None)
    total = getattr(rc, "total", None) if rc is not None else None
    if total is None:
        return None
    # OpenAI's request_counts.completed means "succeeded"; failed is separate.
    succeeded = getattr(rc, "completed", 0) or 0
    failed = getattr(rc, "failed", 0) or 0
    out = {"total": int(total), "completed": int(succeeded + failed),
           "succeeded": int(succeeded), "failed": int(failed)}
    return _with_started(out, _openai_started(batch))


def _progress_openai(provider_batch_id: str, api_key: str) -> dict | None:
    return _openai_progress_of(
        _openai_client(api_key).batches.retrieve(provider_batch_id))


def _progress_anthropic(provider_batch_id: str, api_key: str) -> dict | None:
    client = _anthropic_client(api_key)
    batches_api = _anthropic_batches_api(client)
    return _anthropic_progress_of(batches_api.retrieve(provider_batch_id))


def _anthropic_progress_of(batch) -> dict | None:
    rc = getattr(batch, "request_counts", None)
    if rc is None:
        return None
    processing = getattr(rc, "processing", 0) or 0
    succeeded = getattr(rc, "succeeded", 0) or 0
    errored = getattr(rc, "errored", 0) or 0
    canceled = getattr(rc, "canceled", 0) or 0
    expired = getattr(rc, "expired", 0) or 0
    total = processing + succeeded + errored + canceled + expired
    if total == 0:
        return None
    failed = errored + canceled + expired
    # `started` is deliberately absent: Anthropic reports every unfinished
    # request as `processing` from the moment the batch is accepted, so there is
    # no signal here that separates "queued" from "working". Claiming either
    # would be a guess, and the UI's job is to say less rather than guess.
    return {"total": int(total), "completed": int(succeeded + failed),
            "succeeded": int(succeeded), "failed": int(failed)}


# Providers whose per-request counts MOVE while the batch is running.
#
# Not the same set as "reports counts at all". Anthropic reports counts and
# freezes every one of them but `processing` at zero until the whole batch has
# ended (the SDK's own MessageBatchRequestCounts docstring says so; measured on
# a real library, 6 of 6 Anthropic rows carrying a snapshot read
# `completed: 0` at the LAST poll before the batch completed). Google reports
# no counts at all.
#
# So on those two, `completed == 0` means "we do not know", not "nothing has
# finished" — and the two readings lead to opposite decisions. The one that
# costs money is Cancel: a cancelled batch's finished requests are billed and
# published when the provider settles, so treating an unknown as a zero
# forfeits paid work. See the cancel handler in cli/sidecar.py and
# `provider_holds_results` in src-tauri/src/db.rs, which mirrors this set.
_LIVE_PROGRESS_PROVIDERS = frozenset({"openai", "mistral"})


def reports_live_progress(provider: str | None) -> bool:
    """True iff this provider's counts move before the batch ends.

    Callers use it to tell "nothing finished" from "we cannot see". An unknown
    provider answers False — the conservative reading, which keeps watching.
    """
    return provider in _LIVE_PROGRESS_PROVIDERS


def batch_progress(provider: str, provider_batch_id: str, api_key: str) -> dict | None:
    """Per-request batch progress counts, or None when unavailable.

    Anthropic / OpenAI / Mistral expose request counts; Google Gemini does not
    (returns None — the UI shows the coarse state instead). Any provider error
    is swallowed into None so a progress probe never disrupts the poll loop.
    """
    try:
        if provider == "mistral":
            return _progress_mistral(provider_batch_id, api_key)
        if provider == "openai":
            return _progress_openai(provider_batch_id, api_key)
        if provider == "anthropic":
            return _progress_anthropic(provider_batch_id, api_key)
        # google (Gemini) and anything else: no per-request counts.
        return None
    except Exception:
        logger.debug(
            "batch_progress probe failed for %s/%s",
            provider, provider_batch_id, exc_info=True,
        )
        return None


# ── Is the model itself answering? (Gemini batch health, D-686) ─────────────
# Google's batch service retries a 503 INSIDE the job and says nothing about it
# while the job runs. Measured 2026-09-10 on gemini-3.8-flash: the AI Studio log
# showed a wall of "503" generateContent attempts while the batch object said
# only RUNNING, and 2 of 20 requests had finished after 8 minutes. The batch API
# has no field for that, and the log is not readable through the API.
#
# What Libyx CAN see is whether the same model answers one tiny realtime call
# right now. That is a signal about the MODEL on this key, not proof about this
# batch — the copy on screen says exactly that, and nothing here changes what
# the run does. ~10 input and at most 16 output tokens per check.
_HEALTH_OVERLOADED_CODES = frozenset({503, 529})


def gemini_model_health(model: str, api_key: str) -> dict:
    """One tiny realtime call to `model`, classified.

    Returns ``{"state": "ok" | "overloaded" | "unknown", "code": int | None}``
    and never raises: a health probe must not be able to disturb the poll loop.
    Only a 503/529 counts as overloaded — a 429 is the user's own quota, a 400
    or 404 is a problem the batch poll will report on its own, and reading any
    of those as "Google is overloaded" would send the user the wrong way.

    The thinking config is the translate pin (`low` on gemini-3), not the
    extraction floor: 3.8 Flash rejects `minimal` with a 400, which this would
    then misreport as unknown on exactly the model it exists for.
    """
    try:
        from google.genai import errors as genai_errors  # type: ignore
        from google.genai import types as genai_types  # type: ignore
    except Exception:
        return {"state": "unknown", "code": None}
    try:
        _gemini_client(api_key).models.generate_content(
            model=_strip_litellm_prefix(model),
            contents="ping",
            config=genai_types.GenerateContentConfig(
                max_output_tokens=16,
                thinking_config=_gemini_thinking_config(model),
            ),
        )
        return {"state": "ok", "code": None}
    except genai_errors.APIError as exc:
        code = getattr(exc, "code", None)
        if code in _HEALTH_OVERLOADED_CODES:
            return {"state": "overloaded", "code": int(code)}
        return {"state": "unknown", "code": code if isinstance(code, int) else None}
    except Exception:
        logger.debug("gemini_model_health probe failed for %s", model, exc_info=True)
        return {"state": "unknown", "code": None}


def check_batch_status_with_progress(
    provider: str, provider_batch_id: str, api_key: str,
) -> "tuple[str, dict | None]":
    """Status AND per-request counts from ONE provider call, where possible.

    Both facts live on the same batch object at Anthropic and OpenAI, and the
    glossary poller wants both on every tick — so asking twice was two HTTPS
    round trips for one read. That was tolerable at a five-minute schedule and
    is the wrong shape at sixty seconds, which is what the chain now runs
    (`_GLOSSARY_POLL_SCHEDULE`).

    The status mapping is NOT re-implemented here: `_anthropic_status_of` and
    `_openai_status_of` are the same functions the status-only checks call. A
    provider's vocabulary changing must break one place, not two.

    Providers without a combined arm fall back to the two existing calls, so
    this is always safe to use — it is an optimisation, not a capability. The
    counts degrade to None on any error, exactly as `batch_progress` does: a
    progress probe must never be what stops a poll.
    """
    def _counts(fn, batch) -> "dict | None":
        # Only the COUNTS degrade quietly. A failed retrieve is a failed status
        # read and must reach the caller — swallowing it would report a live
        # batch as pending for ever.
        try:
            return fn(batch)
        except Exception:
            logger.debug("progress derivation failed for %s/%s",
                         provider, provider_batch_id, exc_info=True)
            return None

    if provider == "anthropic":
        batch = _anthropic_batches_api(
            _anthropic_client(api_key)).retrieve(provider_batch_id)
        return _anthropic_status_of(batch), _counts(_anthropic_progress_of, batch)
    if provider == "openai":
        batch = _openai_client(api_key).batches.retrieve(provider_batch_id)
        return _openai_status_of(batch), _counts(_openai_progress_of, batch)
    return (check_batch_status(provider, provider_batch_id, api_key),
            batch_progress(provider, provider_batch_id, api_key))


def _persist_batch_raw(
    epub_id: str,
    provider: str,
    provider_batch_id: str,
    result: "BatchFetchResult",
) -> "Path | None":
    """Write a JSON snapshot of the parsed batch result to disk.

    Saved at work/{epub_id}/batch_raw/{provider}_{safe_batch_id}_{ts}.json.
    Retries of the same batch produce distinct files (different timestamps).
    Swallows all errors so a filesystem failure never blocks finalize.
    """
    try:
        from pathlib import Path
        from app.storage import book_paths, write_text_atomic
        ts = int(time.time())
        safe_bid = re.sub(r"[^a-zA-Z0-9._-]", "_", provider_batch_id)
        raw_dir: Path = book_paths(epub_id).root / "batch_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        # One file per fetch, never one file per second. The name carried
        # `int(time.time())`, so two fetches of the same batch inside one wall-
        # clock second — a retry after a transient provider error is exactly
        # that fast — reused the name and `write_text_atomic` replaced the
        # earlier snapshot. When the earlier one held the chapters and the
        # retry came back empty, the paid work was gone from disk, which no
        # rule in `load_latest_batch_raw` can undo.
        out_path = raw_dir / f"{provider}_{safe_bid}_{ts}.json"
        _dedupe = 1
        while out_path.exists():
            out_path = raw_dir / f"{provider}_{safe_bid}_{ts}-{_dedupe}.json"
            _dedupe += 1
        payload = {
            "provider": provider,
            "provider_batch_id": provider_batch_id,
            "fetched_at_unix": ts,
            "chapters_ok": len(result.text_by_custom_id),
            "failed_count": result.failed_count,
            "failed_custom_ids": result.failed_custom_ids,
            "text_by_custom_id": result.text_by_custom_id,
            "usage_records": result.usage_records,
        }
        write_text_atomic(out_path, json.dumps(payload, ensure_ascii=False, indent=2))
        return out_path
    except Exception:
        logger.exception("Failed to persist raw batch response for epub=%s", epub_id)
        return None


def load_latest_batch_raw(epub_id: str) -> "BatchFetchResult | None":
    """Reconstruct a BatchFetchResult from the FULLEST batch_raw/*.json snapshot.

    Salvage fallback for the recover flow: when the provider batch can no longer
    be fetched (past the provider's retention window, or a transient provider
    error) but `_persist_batch_raw` left a local snapshot of the parsed result,
    rebuild a BatchFetchResult from it so finalize can still assemble the book.

    The snapshot stores `text_by_custom_id`, `usage_records`, `failed_count` and
    `failed_custom_ids` (see `_persist_batch_raw`). It does NOT store
    truncated_custom_ids — that's fine: truncated chapters were never written to
    `text_by_custom_id`, so finalize sees them as missing and routes their blocks
    through per-block rescue anyway. Returns None when no readable snapshot
    exists. Pure + fail-open: never raises on a missing dir or corrupt file.

    **Fullest, not newest, and that is the fix.** A snapshot is written on every
    fetch, so the newest is simply whatever the last attempt returned. This
    function is reached only when the provider can no longer be fetched at all —
    which is the same condition that produces empty and partial re-fetches — so
    "newest" routinely meant "the one that failed", and one empty re-fetch
    shadowed a snapshot holding every chapter the user had paid for. The app
    then reported that no snapshot was found.

    Coverage cannot legitimately shrink: a batch's results do not un-finish. So
    the snapshot with the most chapters is the most complete view of what was
    paid for, and ties go to the newest, whose usage records and failed list are
    the fresher truth. An older snapshot's usage records can under-report cost
    slightly; losing thirty chapters is the worse trade, and finalize's job here
    is to assemble the book.

    A corrupt file is now skipped rather than fatal, for the same reason: it
    must not hide a readable one behind it.
    """
    try:
        from app.storage import book_paths
        raw_dir = book_paths(epub_id).root / "batch_raw"
        snaps = list(raw_dir.glob("*.json"))
        if not snaps:
            return None
        best: tuple[int, float] | None = None
        data = None
        for snap in snaps:
            try:
                candidate = json.loads(snap.read_text(encoding="utf-8"))
                rank = (
                    len(candidate.get("text_by_custom_id") or {}),
                    snap.stat().st_mtime,
                )
            except Exception:
                logger.warning(
                    "load_latest_batch_raw: skipping unreadable snapshot %s", snap
                )
                continue
            if best is None or rank > best:
                best, data = rank, candidate
        if data is None:
            return None
    except Exception:
        logger.exception("load_latest_batch_raw failed for epub=%s", epub_id)
        return None
    return BatchFetchResult(
        text_by_custom_id=data.get("text_by_custom_id") or {},
        usage_records=data.get("usage_records") or [],
        failed_count=int(data.get("failed_count") or 0),
        failed_custom_ids=data.get("failed_custom_ids") or [],
    )


def fetch_batch_results(
    provider: str,
    provider_batch_id: str,
    api_key: str,
    epub_id: str | None = None,
) -> BatchFetchResult:
    """Pull translated marked text + per-result usage for every succeeded
    request.

    Returns a `BatchFetchResult` with:
      .text_by_custom_id  — {custom_id: translated_marked_text}. Missing ids
                            (provider-side failures) simply aren't in the
                            dict; finalize_batch_job runs recovery against
                            whatever's missing.
      .usage_records      — list of {"custom_id", "model", "usage"} dicts,
                            one per succeeded result that exposed usage data.
                            Anthropic batch typically lacks cache_*_tokens
                            on these dicts; aggregator handles missing
                            fields gracefully.

    Pass epub_id to persist a raw JSON snapshot of the parsed result to
    work/{epub_id}/batch_raw/ for post-hoc forensics. The path is stored
    in BatchFetchResult.raw_response_path.

    Breaking change from the previous return type (`dict[str, str]`):
    `finalize_batch_job` is the only caller in-tree; updated accordingly.
    """
    if provider == "mistral":
        out = _fetch_mistral(provider_batch_id, api_key)
    elif provider == "anthropic":
        out = _fetch_anthropic(provider_batch_id, api_key)
    elif provider == "openai":
        out = _fetch_openai(provider_batch_id, api_key)
    elif provider == "google":
        out = _fetch_gemini(provider_batch_id, api_key)
    else:
        raise ValueError(f"Batch mode not supported for provider {provider!r}")

    if epub_id:
        raw_path = _persist_batch_raw(epub_id, provider, provider_batch_id, out)
        if raw_path:
            out.raw_response_path = str(raw_path)
            logger.info(
                "batch raw response persisted: epub=%s provider=%s chapters=%d path=%s",
                epub_id, provider, len(out.text_by_custom_id), raw_path,
            )

    return out


def get_api_key(provider: str) -> str | None:
    """Return the env-var-loaded API key for `provider`, or None if unset."""
    if provider == "mistral":
        return os.environ.get("MISTRAL_API_KEY")
    if provider == "anthropic":
        return os.environ.get("ANTHROPIC_API_KEY")
    if provider == "openai":
        return os.environ.get("OPENAI_API_KEY")
    if provider == "google":
        return os.environ.get("GEMINI_API_KEY")
    if provider == "openrouter":
        return os.environ.get("OPENROUTER_API_KEY")
    if provider == "deepseek":
        return os.environ.get("DEEPSEEK_API_KEY")
    return None


def supports_batch(provider: str) -> bool:
    """True iff this provider has a batch API integrated here.

    DeepSeek is deliberately absent and this is not a "not yet": DeepSeek's
    first-party API has no batch endpoint (the batch offerings that show up in
    search are third-party hosts of the open weights, with their own keys and
    ids). Both batch jobs check this before doing any work — see the
    supports_batch call sites in app/jobs.py — so the refusal is free.
    """
    return provider in ("mistral", "anthropic", "openai", "google")


# ── Cancel ────────────────────────────────────────────────────────────────────


def _cancel_anthropic(provider_batch_id: str, api_key: str) -> None:
    try:
        client = _anthropic_client(api_key)
        _anthropic_batches_api(client).cancel(provider_batch_id)
        logger.info("Anthropic batch cancelled: %s", provider_batch_id)
    except Exception as exc:
        logger.warning("Anthropic batch cancel failed for %s: %s", provider_batch_id, exc)


def _cancel_openai(provider_batch_id: str, api_key: str) -> None:
    try:
        _openai_client(api_key).batches.cancel(provider_batch_id)
        logger.info("OpenAI batch cancelled: %s", provider_batch_id)
    except Exception as exc:
        logger.warning("OpenAI batch cancel failed for %s: %s", provider_batch_id, exc)


def _cancel_mistral(provider_batch_id: str, api_key: str) -> None:
    try:
        _mistral_client(api_key).batch.jobs.cancel(job_id=provider_batch_id)
        logger.info("Mistral batch cancelled: %s", provider_batch_id)
    except Exception as exc:
        logger.warning("Mistral batch cancel failed for %s: %s", provider_batch_id, exc)


def _cancel_gemini(provider_batch_id: str, api_key: str) -> None:
    try:
        _gemini_client(api_key).batches.cancel(name=provider_batch_id)
        logger.info("Gemini batch cancelled: %s", provider_batch_id)
    except Exception as exc:
        logger.warning("Gemini batch cancel failed for %s: %s", provider_batch_id, exc)


def cancel_batch_provider(provider: str, provider_batch_id: str, api_key: str) -> None:
    """Tell the provider to stop processing a submitted batch.

    Swallows all errors — a cancel failure is non-fatal since the user has
    already expressed intent to stop and local state is already marked
    cancelled. Errors are logged at WARNING level.
    """
    if provider == "mistral":
        return _cancel_mistral(provider_batch_id, api_key)
    if provider == "anthropic":
        return _cancel_anthropic(provider_batch_id, api_key)
    if provider == "openai":
        return _cancel_openai(provider_batch_id, api_key)
    if provider == "google":
        return _cancel_gemini(provider_batch_id, api_key)
    logger.warning("cancel_batch_provider: unsupported provider %r", provider)
