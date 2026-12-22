"""Per-job aggregation of LLM token usage.

The translator pipeline funnels every sync LLM response through
`translator._log_response_diagnostics`, and every batch-fetched response
through `batch_providers._fetch_anthropic` / `_fetch_mistral`. Both
already read `response.usage` for logging; this module gives them a
shared in-memory accumulator to write to so the sidecar job runner can
stamp a `usage_by_model` snapshot into SQLite job_state at chapter boundaries.

Design:
  - `UsageAggregator` is a tiny per-job state holder; one instance per
    sidecar job.
  - The current aggregator is held in a `ContextVar` (`_aggregator`)
    so call-sites don't need to pass it through every signature in the
    stack. The sidecar spawns each job in its own asyncio task, which
    gives us a fresh context — no leakage between jobs.
  - `record_usage(response)` is the one-call hook the diagnostics
    function uses. It reads the response shape (`response.model`,
    `response.usage.{prompt,completion,cache_*}_tokens`) and merges
    into the per-model bucket. No-op if no aggregator is set (ad-hoc scripts).

What's recorded per (provider/model) bucket:
    calls
    prompt_tokens               input tokens not served from cache
    completion_tokens           output tokens
    cache_creation_input_tokens Anthropic 5m/1h cache writes
    cache_read_input_tokens     Anthropic cache hits

Cache fields are 0 when the response doesn't expose them (Mistral, OpenAI
4o family, batch responses on Anthropic). The colophon's downstream cost
math just multiplies by 0 for those rows — no special-casing needed.
"""

from __future__ import annotations

import contextvars
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.critic import CRITIC_ISSUE_TYPES, CRITIC_SEVERITIES
from app.llm_cache import (
    _is_anthropic_model,
    _is_deepseek_model,
    _is_gemini_model,
    _is_mistral_model,
    _is_openai_model,
)
from app.pricing import PRICING, deepseek_rate_window, normalize_model_name

if TYPE_CHECKING:
    from app.critic import CriticResult

logger = logging.getLogger(__name__)


def _empty_critic_issue_buckets() -> dict[str, dict[str, int]]:
    """Initialise the 24-bucket nested dict {severity: {issue_type: 0}}.

    Pre-populating zeros (rather than starting empty and inserting on
    first hit) gives the JSON snapshot a stable shape even on books
    with no issues — easier to graph / aggregate across runs.
    """
    return {sev: {it: 0 for it in CRITIC_ISSUE_TYPES} for sev in CRITIC_SEVERITIES}


def _prices_cache_writes(model: str) -> bool:
    """True when this model's row carries a cache-write rate (D-728)."""
    p = PRICING.get(normalize_model_name(model))
    return bool(p and p.cache_write_1h_per_mtok > 0)


def _warn_if_cached_request_is_long(
    model: str, prompt_tokens: int, cache_creation: int, cache_read: int,
) -> None:
    """A request whose FRESH input is under the long-context threshold but whose
    full input (fresh + cache write + cache read) is over it is billed at the
    normal rate here, and the provider may bill the whole of it at the long rate
    (Haiku 5.5: every rate x5 above 100K). The cache rates have no long-context
    twin in ModelPricing and the surcharge on them is unverified, so the cost is
    possibly UNDER-stated — say so rather than stay silent. Libyx's largest
    request is ~50K tokens, so this should never fire."""
    pricing = PRICING.get(normalize_model_name(model))
    threshold = pricing.long_context_threshold_tokens if pricing else None
    total = prompt_tokens + cache_creation + cache_read
    if (threshold is not None and total > threshold
            and prompt_tokens <= threshold and (cache_creation or cache_read)):
        logger.warning(
            "%s request carried %d input tokens incl. cache (over its %d long-context "
            "threshold); cached tokens are not surcharged in our cost, so the shown "
            "cost may be low.", model, total, threshold,
        )


def _route_long_context(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> tuple[int, int, int, int]:
    """Return (prompt, completion, prompt_long, completion_long).

    When a model has a long-context threshold and the request's prompt_tokens
    exceeds it, the entire request is routed to the *_long fields (the whole
    amount, not just the excess — that is how Google bills Gemini 2.5 Pro).
    Called per-request, before aggregation, so bucket sums never need a
    threshold check downstream.
    """
    canonical = normalize_model_name(model)
    pricing = PRICING.get(canonical)
    threshold = pricing.long_context_threshold_tokens if pricing else None
    if threshold is not None and prompt_tokens > threshold:
        return 0, 0, prompt_tokens, completion_tokens
    return prompt_tokens, completion_tokens, 0, 0


def _is_deepseek_offpeak(model: str) -> bool:
    """True when this call is DeepSeek AND the clock is outside a peak window.

    Read once, at record time, for the reasons in `UsageRecord.is_offpeak`. The
    clock is read in UTC inside `deepseek_rate_window` — never local time; a
    local reading would give every non-UTC user a stable, wrong answer (see the
    DEEPSEEK_REPRICED_AT block in app/pricing.py).

    Returns False for every non-DeepSeek model, and False for DeepSeek before
    the repricing instant, when there were no windows to be outside of.
    """
    if not _is_deepseek_model(model):
        return False
    return deepseek_rate_window() == "offpeak"


# Which pipeline pass a `_caller` string belongs to. The keys are the
# `_caller=` literals passed to `translator._acompletion_with_backoff`; the
# values are the buckets `by_pass_kind` tallies into.
#
# WHY A TABLE AND NOT A PREFIX RULE. `_translate_single_block`,
# `_translate_single_block_self_correct` and `_translate_single_block_plaintext`
# are three rungs of ONE rescue cascade and must land in one bucket, while
# `_polish_single_block` shares their shape and must not. A prefix rule that got
# those four right would still put `critic_chapter` under "chapter".
_PASS_KIND_BY_CALLER: dict[str, str] = {
    "_translate_single_block": "rescue",
    "_translate_single_block_self_correct": "rescue",
    "_translate_single_block_plaintext": "rescue",
    "_polish_single_block": "polish_rescue",
    "critic_chapter": "critic",
}


def pass_kind_for_caller(caller: str | None) -> str:
    """Map a `_caller` string to its `by_pass_kind` bucket.

    Unknown callers fall through to the caller string itself rather than to a
    catch-all: the translate and polish passes reach the LLM through
    `_post_blocks_to_llm`, which passes its own caller through verbatim, and a
    bucket named after that caller is more useful than one named "other". A
    caller nobody recognises is a new pass that nobody has classified yet, and
    seeing its real name in the record is how it gets classified.
    """
    if not caller:
        return "unknown"
    return _PASS_KIND_BY_CALLER.get(caller, caller)


@dataclass
class UsageRecord:
    """One LLM call's token tally. Created from a response object via
    `UsageRecord.from_response` or built explicitly from batch-fetch data
    (which doesn't have a single response object to read).
    """
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    # OpenAI prompt-cache hits (prompt_tokens_details.cached_tokens).
    # 0 for Anthropic/Mistral/Gemini responses that don't expose this field.
    cached_tokens: int = 0
    # Long-context tokens: set when a single request's prompt_tokens exceeded
    # the model's long_context_threshold_tokens. Routed by _route_long_context
    # at record time; compute_cost_usd applies the higher per-Mtok rate.
    prompt_tokens_long: int = 0
    completion_tokens_long: int = 0
    # Hidden reasoning tokens — the private chain of thought a reasoning model
    # writes and the user never sees. OBSERVABILITY ONLY, and the reason that
    # matters: this is a SUBSET of `completion_tokens`, not an addition to it.
    # Every provider here bills thinking at the output rate and already counts it
    # inside the completion total, so adding this to any cost sum double-bills
    # the same tokens. Nothing in app/pricing.py reads it, and
    # test_reasoning_tokens_are_never_priced pins that.
    #
    # Why it is recorded at all: a finished run had no record of what its
    # thinking cost. The realtime path printed it per call to the sidecar log
    # (translator._log_reasoning_burn) and the batch path dropped it entirely, so
    # the only way to answer "did the reasoning level actually land" was to grep a
    # rotated log — which is what it took to measure D-385 §5.
    reasoning_tokens: int = 0
    # True for batch-API usage (record_batch_usage). Routes the record's
    # tokens into the bucket's *_batch fields so compute_cost_usd can apply
    # the batch discount to exactly these tokens — and full rate to the
    # realtime rescue/critic calls a batch job also makes (H6).
    is_batch: bool = False
    # True for a DeepSeek call made outside a peak window (see
    # pricing.deepseek_rate_window). Routes into *_offpeak, priced at half.
    # Decided HERE, per call, and never at compute time: a run can straddle a
    # window boundary, and pricing the whole bucket by the clock at read time
    # would re-price already-spent tokens every time the live cost stat
    # refreshes. Same reasoning, and the same record-time placement, as
    # `prompt_tokens_long`.
    is_offpeak: bool = False
    # Which pass of the pipeline spent these tokens, and whether this call was
    # a first attempt or a re-send. Both are OBSERVABILITY ONLY — they steer
    # `by_pass_kind`, never `by_model`, so no priced field and no existing
    # consumer can see them. See `UsageAggregator.by_pass_kind` for why they
    # exist at all.
    pass_kind: str = "unknown"
    attempt: int = 1

    @classmethod
    def from_response(cls, response: Any) -> "UsageRecord | None":
        """Build a record from a litellm-shaped response (or our
        `_AnthropicResponse` bypass). Returns None if the response lacks
        a usage block — e.g., a streaming response we never consumed,
        or a malformed/error response that bubbled back without one.

        Normalizes every provider onto the one shape compute_cost_usd knows:
        `prompt_tokens` INCLUDES cache_creation and EXCLUDES cache_read.
        Through the pinned litellm all four providers arrive inclusive of the
        cached portion — they just disagree about WHERE the cached count is
        reported (Anthropic and Gemini in `cache_read_input_tokens`, OpenAI and
        Mistral only in `prompt_tokens_details.cached_tokens`). Promotion and
        subtraction are therefore two separate steps; see the block comment
        below for why collapsing them into one billed Gemini twice.
        Token-conservation invariant holds either way.
        """
        usage = getattr(response, "usage", None)
        if usage is None:
            return None
        # Model can live on the response (litellm) or in _hidden_params for
        # some passthrough cases. Best-effort: try .model first, fall back to
        # _hidden_params if present, then sentinel "unknown".
        model = getattr(response, "model", None) or ""
        if not model and hasattr(response, "_hidden_params"):
            hidden = response._hidden_params or {}
            model = hidden.get("model", "")
        if not model:
            model = "unknown"
        model = str(model)
        ptd = getattr(usage, "prompt_tokens_details", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cache_creation_input_tokens = int(
            getattr(usage, "cache_creation_input_tokens", 0) or 0
        )
        cache_read_input_tokens = int(
            getattr(usage, "cache_read_input_tokens", 0) or 0
        )
        cached_tokens = int(
            getattr(ptd, "cached_tokens", 0) or 0
        ) if ptd is not None else 0
        # OpenAI cache WRITES (D-728). The 5.6 and 6 families report the
        # written prefix in prompt_tokens_details.cache_write_tokens and bill
        # it at 1.25x input; prompt_tokens already includes it, which is the
        # exact shape the cache_creation bucket expects. Promoted only where
        # the row prices a write — a model with no write rate would otherwise
        # have its written prefix billed at $0.
        if (_is_openai_model(model) and cache_creation_input_tokens == 0
                and ptd is not None and _prices_cache_writes(model)):
            cache_creation_input_tokens = int(getattr(ptd, "cache_write_tokens", 0) or 0)
        # Hidden reasoning, reported by every provider here in the same place
        # litellm normalizes it to: completion_tokens_details.reasoning_tokens.
        # This is the counter translator._log_reasoning_burn already reads for its
        # per-call warning; recording it means a finished run keeps the number
        # instead of it living only in a log that rotates. Never subtracted from
        # completion_tokens — it is already inside them.
        ctd = getattr(usage, "completion_tokens_details", None)
        reasoning_tokens = int(
            getattr(ctd, "reasoning_tokens", 0) or 0
        ) if ctd is not None else 0
        # ── Disjoint-prompt normalization ────────────────────────────────
        #
        # THE INVARIANT the rest of the pipeline is built on: prompt_tokens
        # INCLUDES cache_creation and EXCLUDES cache_read. `_bucket_cost_usd`
        # has exactly one rule — `(prompt − cache_creation) × input_rate` plus
        # the two cache terms — so anything reaching it in another shape is
        # mis-billed.
        #
        # EVERY provider we route through the pinned litellm reports
        # prompt_tokens INCLUSIVE of the cached portion:
        #   - Anthropic: transformation.py:2093-2099 adds BOTH cache fields in.
        #   - OpenAI / Mistral: prompt_tokens counts the cached prefix, which is
        #     itemised in prompt_tokens_details.cached_tokens.
        #   - Gemini: prompt_tokens is usageMetadata.promptTokenCount, and
        #     litellm subtracts the cached count from prompt_tokens_details.
        #     text_tokens precisely because the total is inclusive
        #     (vertex_and_google_ai_studio_gemini.py:1859-1874).
        #
        # This runs as TWO steps, and that is the whole fix for U1. It used to
        # be one: "if the Anthropic-shaped field is empty, promote AND
        # subtract". But litellm fills cache_read_input_tokens ITSELF for Gemini
        # (vertex_and_google_ai_studio_gemini.py:1906) — so on Gemini the guard
        # was never satisfiable, the subtraction it also owned never ran, and
        # every cached Gemini token was billed twice: once at the full input
        # rate inside prompt_tokens and once at the cache-read rate. Measured
        # over this machine's library: 25 jobs, $2.92 over-charged, up to 33% of
        # a single job's reported cost. "Has the field been filled?" and "has
        # the prompt been reduced?" are different questions.
        #   - DeepSeek: prompt_tokens counts the cached prefix, which litellm
        #     lifts out of DeepSeek's own prompt_cache_hit_tokens into
        #     prompt_tokens_details.cached_tokens — i.e. the OpenAI shape.
        #     Verified on a real response 2026-08-11: prompt_tokens 1702 with
        #     cached_tokens 1664 and NO usage.cache_read_input_tokens. Left out
        #     of this tuple, that call priced 20.6x too high, because the whole
        #     cached prefix paid full input rate instead of DeepSeek's cache-read
        #     rate — which is 1/50th of input, the steepest of any provider here.
        _inclusive_provider = (
            _is_openai_model(model)
            or _is_mistral_model(model)
            or _is_gemini_model(model)
            or _is_deepseek_model(model)
        )
        # Step 1 — PROMOTE. OpenAI and Mistral report the cached count only in
        # prompt_tokens_details; give it the Anthropic-shaped home so
        # compute_cost_usd applies the discounted rate (Mistral: 10% of input).
        # Never overrides a value litellm already set — for Gemini it already
        # has, which is why this step is now a no-op there rather than the
        # gate for everything below.
        if _inclusive_provider and cache_read_input_tokens == 0 and cached_tokens > 0:
            cache_read_input_tokens = cached_tokens
            cached_tokens = 0
        # Step 2 — SUBTRACT, restoring the invariant. The guard is arithmetic,
        # not provenance: `prompt_tokens >= cache_creation + cache_read` can
        # only hold while prompt_tokens still carries the cached portion, so a
        # caller that hands us already-disjoint values — or a future litellm
        # that stops adding them — is not double-subtracted. Re-verify against
        # transformation.py on any litellm bump.
        #
        # Scoped to the four providers whose convention has been read out of
        # litellm's source. A custom endpoint's shape is unknown and prices at
        # $0 anyway (PRICING["unknown"]), so it is left exactly as it arrives.
        #
        # The batch path does NOT come through here: record_batch_usage builds
        # its records from raw provider dicts and does its own normalization.
        if (
            (_inclusive_provider or _is_anthropic_model(model))
            and cache_read_input_tokens > 0
            and prompt_tokens >= cache_creation_input_tokens + cache_read_input_tokens
        ):
            prompt_tokens = prompt_tokens - cache_read_input_tokens
        # Long-context routing: if this single request exceeded the model's
        # threshold, route all tokens to *_long fields so compute_cost_usd
        # applies the surcharge rate. Token-conservation holds:
        #   prompt_tokens + prompt_tokens_long == original prompt_tokens.
        _warn_if_cached_request_is_long(
            model, prompt_tokens, cache_creation_input_tokens, cache_read_input_tokens)
        prompt_tokens, completion_tokens, prompt_long, completion_long = (
            _route_long_context(model, prompt_tokens, completion_tokens)
        )
        # A long-routed request carries its written prefix inside prompt_long
        # already (billed at the long input rate). Leaving it in the write
        # bucket too would subtract it from a prompt_tokens that is now 0 and
        # drive the input term negative (D-728; reachable only on OpenAI, the
        # one provider with both a write rate and a long-context threshold).
        if prompt_long and cache_creation_input_tokens:
            cache_creation_input_tokens = 0
        return cls(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            cached_tokens=cached_tokens,
            prompt_tokens_long=prompt_long,
            completion_tokens_long=completion_long,
            reasoning_tokens=reasoning_tokens,
            is_offpeak=_is_deepseek_offpeak(model),
        )


@dataclass
class UsageAggregator:
    """Per-job token tally, bucketed by model. Mutated by `record(...)` and
    read by `snapshot(...)` for serialisation into Redis state.

    Not thread-safe — but mutation is safe in practice because everything
    runs on one event loop and `record()` contains no awaits: setdefault
    and the increments execute atomically with respect to other tasks.
    This holds under the bounded-concurrency rescue loops (H9,
    `_RESCUE_CONCURRENCY` in app/translator.py) and the critic-phase
    `asyncio.gather` — concurrent *tasks* are fine, concurrent *threads*
    are not. Keep awaits out of `record()` if it ever changes.

    Beyond per-model token tallies the aggregator also carries a small
    bag of pipeline-event counters that calibration consumers want
    (split_fallback_events). Counters live here rather than in a parallel
    module so the calibration emitter only has to read one source of truth.
    """
    by_model: dict[str, dict[str, int]] = field(default_factory=dict)
    # The same tokens as `by_model`, re-bucketed by WHICH PASS spent them and
    # whether the call was a first attempt or a re-send. Strictly parallel:
    # `record()` writes both from one record, nothing in app/pricing.py reads
    # this one, and `snapshot()` still returns `by_model` alone — so adding it
    # cannot move a single cent of any cost the app reports.
    #
    # WHY IT EXISTS. `by_model` keys on the model and nothing else, so a rescue
    # call and a clean-pass call on the same model land in the same bucket. That
    # made the question "what did the retries cost" unanswerable from a finished
    # run: `friction_snapshot` counts the EVENTS (waits, rescued blocks, splits)
    # and no field anywhere counted their TOKENS. The session-353 token sweep
    # could only reach 2.7% as a proxy — prefix cost re-sent beyond one call per
    # chapter — because the real number was not recorded by anything.
    #
    # Keys are `pass_kind` for a first attempt and `f"{pass_kind}_retry"` for
    # any later rung of the backoff ladder, so a bucket's retry twin is the
    # cost of that pass's re-sends and nothing else.
    by_pass_kind: dict[str, dict[str, int]] = field(default_factory=dict)
    # Number of times _translate_batch had to recursively split a batch
    # after exhausting in-batch retries. A non-zero value tells the
    # calibration aggregator that some chapter exercised the fallback
    # path; the realtime cost prediction's ±20% upper band exists
    # specifically to cover this case. One increment per split decision,
    # so a 4→2+2 → 2+1+1 cascade reads as 3.
    split_fallback_events: int = 0

    # ── Provider-side waits ──────────────────────────────────────────
    #
    # How many times a call backed off and tried again. The retry ladder in
    # translator._acall_with_retries has always LOGGED each wait and never
    # counted one, so a run that spent twenty minutes being 429ed looked
    # identical to a run that never saw one — same cost, same output, same
    # silence. That is the gap the run debrief exists to close
    # (docs/RUN_DEBRIEF_INVESTIGATION.md §2d).
    #
    # Two counters rather than one, because they are two different stories to
    # tell a user: a rate limit means "your key's quota is the bottleneck, the
    # run is fine", while a timeout or a 503 means "the provider was unwell".
    # The advice that follows differs, so folding them would make the line
    # unactionable.
    #
    # Counts WAITS, not failed calls: the final attempt after the last wait
    # raises rather than sleeping, and it is the sleeping that the user
    # experienced as the run taking forever.
    rate_limit_waits: int = 0
    provider_retry_waits: int = 0

    # Blocks that came back untranslated and were re-sent one at a time to be
    # filled in (`_resurrect_untranslated_blocks`). Every one is a paid call
    # that produced no new text — only a repair of text already paid for — so
    # it is a direct answer to "why did this cost more than usual", and it was
    # logged per chapter and never totalled.
    blocks_rescued: int = 0

    # ── Renumbered-polish-response counters ──────────────────────────
    #
    # A polish response whose ids all came back but whose content is shifted by
    # one block. Detected by translator.realign_polished_blocks and repaired in
    # place; these count what that repair did, so a re-index is never reported
    # as a clean win. See docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md.
    #   polish_response_realigned          responses found renumbered and repaired
    #   polish_blocks_remapped             blocks moved to their real id
    #   polish_blocks_rescued_after_realign  seams the repair could not vouch
    #                                      for, left to per-block rescue
    #   polish_response_discarded          responses dropped whole (reserved for
    #                                      the case where no consistent offset
    #                                      exists; the repair path handles the
    #                                      rest, so this stays 0 today)
    polish_response_realigned: int = 0
    polish_blocks_remapped: int = 0
    polish_blocks_rescued_after_realign: int = 0
    polish_response_discarded: int = 0

    # ── Critic-pass counters (Step 6) ────────────────────────────────
    #
    # All zero by default; populated by record_critic_* helpers below.
    # Invariants (verified empirically — see docs/CRITIC_OBSERVATIONS.md):
    #   critic_calls = polish_skipped_by_critic + polish_triggered_by_critic
    #   critic_failed ≤ polish_triggered_by_critic
    #   too_short / disabled chapters are NOT counted in critic_calls
    #   (they are tracked separately as critic_skipped_too_short and
    #   critic_disabled_count respectively).
    critic_calls: int = 0
    critic_skipped_too_short: int = 0
    critic_failed: int = 0
    critic_disabled_count: int = 0
    polish_skipped_by_critic: int = 0
    polish_triggered_by_critic: int = 0

    # 24-bucket nested dict, severity × issue_type. JSON-native form.
    # Aggregates across all critic_calls in this job.
    critic_issues: dict[str, dict[str, int]] = field(
        default_factory=_empty_critic_issue_buckets,
    )
    # Set to True after the first batch response with missing cache fields is
    # logged — suppresses the repeated INFO notice for the rest of the job.
    # compare=False/repr=False so it doesn't pollute equality checks or debug
    # output; it's observability state, not job-result data.
    _cache_missing_logged: bool = field(default=False, compare=False, repr=False)

    def record(self, rec: UsageRecord) -> None:
        bucket = self.by_model.setdefault(rec.model, {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cached_tokens": 0,
            "prompt_tokens_long": 0,
            "completion_tokens_long": 0,
            "prompt_tokens_batch": 0,
            "completion_tokens_batch": 0,
            "cache_creation_input_tokens_batch": 0,
            "cache_read_input_tokens_batch": 0,
            "prompt_tokens_long_batch": 0,
            "completion_tokens_long_batch": 0,
            # DeepSeek off-peak. Only three fields, not a full mirror of the
            # set above: DeepSeek has no batch endpoint and no long-context
            # threshold, so off-peak can never combine with either — the
            # suffixes do not multiply out.
            "prompt_tokens_offpeak": 0,
            "completion_tokens_offpeak": 0,
            "cache_read_input_tokens_offpeak": 0,
            "reasoning_tokens": 0,
        })
        bucket["calls"] += 1
        bucket["cached_tokens"] += rec.cached_tokens
        # NOT split into a `_batch` twin like the priced fields below. The split
        # exists so compute_cost_usd can apply the batch discount to exactly the
        # right tokens; these are already counted inside completion_tokens and are
        # priced there, so a second bucket would only invite someone to add them
        # to a total. One key, unpriced.
        # `.get`, not `+=` on a bare key: a bucket restored from a snapshot
        # written before this field existed (a resumed job's state mirror,
        # submit_usage.json) has no such key, and a KeyError here would take down
        # a run over a diagnostic counter.
        bucket["reasoning_tokens"] = (
            bucket.get("reasoning_tokens", 0) + rec.reasoning_tokens
        )
        # Batch-API tokens go to the *_batch fields (priced at the batch
        # discount); realtime tokens to the regular fields (full rate).
        # DeepSeek tokens recorded outside a peak window go to *_offpeak
        # (priced at half). The three are mutually exclusive by construction:
        # DeepSeek has no batch endpoint, so `is_batch` and `is_offpeak` can
        # never both be set — pinned by test_offpeak_never_coexists_with_batch.
        suffix = "_batch" if rec.is_batch else ("_offpeak" if rec.is_offpeak else "")
        for field_name, value in (
            ("prompt_tokens", rec.prompt_tokens),
            ("completion_tokens", rec.completion_tokens),
            ("cache_creation_input_tokens", rec.cache_creation_input_tokens),
            ("cache_read_input_tokens", rec.cache_read_input_tokens),
            ("prompt_tokens_long", rec.prompt_tokens_long),
            ("completion_tokens_long", rec.completion_tokens_long),
        ):
            key = f"{field_name}{suffix}"
            bucket[key] = bucket.get(key, 0) + value
        self._record_pass_kind(rec)

    def _record_pass_kind(self, rec: UsageRecord) -> None:
        """Tally `rec` into `by_pass_kind`. Never raises into `record()`.

        Deliberately NOT sharing the `by_model` bucket-builder: that dict's key
        set is the priced one (`_USAGE_BUCKET_KEYS`, consumed by
        compute_cost_usd and merge_usage_snapshots), and letting a diagnostic
        view reach into it is how the two would come to be edited as one. This
        bucket carries the five fields a cost question actually needs and no
        batch/offpeak/long suffixes — a pass's spend is compared against another
        pass's, not re-priced.
        """
        try:
            key = rec.pass_kind if rec.attempt <= 1 else f"{rec.pass_kind}_retry"
            bucket = self.by_pass_kind.setdefault(key, {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            })
            bucket["calls"] += 1
            bucket["prompt_tokens"] += rec.prompt_tokens + rec.prompt_tokens_long
            bucket["completion_tokens"] += (
                rec.completion_tokens + rec.completion_tokens_long
            )
            bucket["cache_creation_input_tokens"] += rec.cache_creation_input_tokens
            bucket["cache_read_input_tokens"] += rec.cache_read_input_tokens
        except Exception as exc:  # pragma: no cover — defensive, same rule as record_usage
            logger.warning("pass-kind tally failed (%s) — by_model is unaffected", exc)

    def pass_kind_snapshot(self) -> dict[str, dict[str, int]]:
        """Deep copy of `by_pass_kind`, `{}` when nothing was recorded.

        Empty-means-empty for the same reason `friction_snapshot` drops zeros:
        a record written before this existed and a run that spent nothing must
        read back identically, so no consumer has to tell "no retries" from
        "older book".
        """
        return {k: dict(v) for k, v in self.by_pass_kind.items()}

    def record_split_fallback(self) -> None:
        """Tally one batch-split-after-retries event. Called from
        translator._translate_batch right before it recurses on left/right
        halves. Per-job counter, snapshot via `split_fallback_events`."""
        self.split_fallback_events += 1

    def record_provider_wait(self, *, rate_limited: bool) -> None:
        """Tally one back-off-and-retry wait. Called from the retry ladder in
        translator._acall_with_retries at the moment it decides to sleep."""
        if rate_limited:
            self.rate_limit_waits += 1
        else:
            self.provider_retry_waits += 1

    def record_blocks_rescued(self, n: int) -> None:
        """Tally blocks re-sent individually after coming back untranslated."""
        if n > 0:
            self.blocks_rescued += n

    def record_polish_realign(
        self, *, remapped: int, rescued: int, discarded: bool = False,
    ) -> None:
        """Tally one renumbered polish response and what the repair did with it.

        The three numbers are kept apart on purpose: "we found and fixed a
        renumbering" and "and N paragraphs still had to be redone by hand" are
        different facts, and collapsing them would let a partial repair read as
        a complete one.
        """
        if discarded:
            self.polish_response_discarded += 1
            return
        self.polish_response_realigned += 1
        self.polish_blocks_remapped += remapped
        self.polish_blocks_rescued_after_realign += rescued

    def realign_snapshot(self) -> dict[str, int]:
        """Plain-dict snapshot of the renumbered-response counters, shaped like
        `critic_snapshot` so polish_summary.json can carry both."""
        return {
            "polish_response_realigned": self.polish_response_realigned,
            "polish_blocks_remapped": self.polish_blocks_remapped,
            "polish_blocks_rescued_after_realign":
                self.polish_blocks_rescued_after_realign,
            "polish_response_discarded": self.polish_response_discarded,
        }

    def friction_snapshot(self) -> dict[str, int]:
        """The counters that answer "why did this run cost what it cost".

        Only non-zero entries, so a clean run's summary is byte-identical to
        one written before these counters existed — nothing downstream has to
        tell "nothing happened" from "older book", which is the same rule
        `_wrong_language_summary` follows and for the same reason.
        """
        out = {
            "rate_limit_waits": self.rate_limit_waits,
            "provider_retry_waits": self.provider_retry_waits,
            "blocks_rescued": self.blocks_rescued,
            "split_fallback_events": self.split_fallback_events,
        }
        return {k: v for k, v in out.items() if v}

    def record_critic_result(self, result: "CriticResult") -> None:
        """Increment counters from a CriticResult. Routing is internal:
        too_short results bump only `critic_skipped_too_short` (no LLM
        call was made); other results bump `critic_calls` and the
        appropriate skip/polish counter, plus per-bucket issue counts.

        Caller-side note: the chapter-loop in _run_polish_chapter_loop_and_build
        passes EVERY non-None CriticResult through this method —
        including loaded-from-disk results on resume. Issue counts
        thus reflect "what critic decided across the book this run",
        not "what fresh LLM calls produced this run". For "fresh
        calls only", count `critic.json` files created vs. loaded.
        """
        if result.decision_reason == "too_short":
            self.critic_skipped_too_short += 1
            return

        self.critic_calls += 1
        if result.decision_reason == "critic_failed":
            self.critic_failed += 1

        for iss in result.issues:
            sev_bucket = self.critic_issues.get(iss.severity)
            if sev_bucket is None:
                # Unknown severity — would have failed validation, but
                # be defensive: don't crash, log and skip.
                logger.warning(
                    "record_critic_result: unknown severity %r — issue not bucketed",
                    iss.severity,
                )
                continue
            if iss.issue_type in sev_bucket:
                sev_bucket[iss.issue_type] += 1
            else:
                logger.warning(
                    "record_critic_result: unknown issue_type %r — issue not bucketed",
                    iss.issue_type,
                )

        if result.decision == "skip":
            self.polish_skipped_by_critic += 1
        elif result.decision == "polish":
            self.polish_triggered_by_critic += 1

    def record_critic_disabled(self) -> None:
        """Tally one chapter where LIBYX_CRITIC_DISABLE=1 short-circuited
        the critic call. Surfaced in observability so a disabled-rollback
        is visible (per Q3 in BESLUTADE FRÅGOR — silent disable is hard
        to debug).
        """
        self.critic_disabled_count += 1

    def critic_snapshot(self) -> dict[str, Any]:
        """Plain-dict snapshot of critic-pass counters for state /
        production_summary. Returns a deep copy so later mutations
        don't show through."""
        return {
            "critic_calls":              self.critic_calls,
            "critic_skipped_too_short":  self.critic_skipped_too_short,
            "critic_failed":             self.critic_failed,
            "critic_disabled_count":     self.critic_disabled_count,
            "polish_skipped_by_critic":  self.polish_skipped_by_critic,
            "polish_triggered_by_critic": self.polish_triggered_by_critic,
            "critic_issues":             {
                sev: dict(buckets) for sev, buckets in self.critic_issues.items()
            },
        }

    def snapshot(self) -> dict[str, dict[str, int]]:
        """Plain-dict copy suitable for JSON-serialisation into SQLite job_state.
        Returns a deep copy so later mutations don't show through.
        """
        return {model: dict(bucket) for model, bucket in self.by_model.items()}

    @property
    def total_calls(self) -> int:
        return sum(b["calls"] for b in self.by_model.values())


# Canonical key set written by `record()` and exposed by `snapshot()`. Kept
# next to record() in source so a future field addition has one obvious
# place to update (record + this tuple + merge_usage_snapshots picks it up).
_USAGE_BUCKET_KEYS: tuple[str, ...] = (
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "cached_tokens",
    "prompt_tokens_long",
    "completion_tokens_long",
    "prompt_tokens_batch",
    "completion_tokens_batch",
    "cache_creation_input_tokens_batch",
    "cache_read_input_tokens_batch",
    "prompt_tokens_long_batch",
    "completion_tokens_long_batch",
    # DeepSeek off-peak — priced at DEEPSEEK_OFF_PEAK_MULTIPLIER. Three fields,
    # not a mirror of the batch set: off-peak cannot combine with batch (no
    # DeepSeek batch endpoint) or long-context (no DeepSeek threshold).
    "prompt_tokens_offpeak",
    "completion_tokens_offpeak",
    "cache_read_input_tokens_offpeak",
    # Unpriced subset of completion_tokens — see UsageRecord.reasoning_tokens.
    # Listed here so a merged snapshot carries it across the submit→finalize
    # boundary like every other field; `bucket.get(key, 0)` in the merge means an
    # older snapshot without the key contributes 0 rather than raising.
    "reasoning_tokens",
)


def merge_usage_snapshots(
    *snapshots: dict[str, dict[str, int]] | None,
) -> dict[str, dict[str, int]]:
    """Sum per-model usage buckets across multiple `snapshot()` outputs.

    Used to bridge submit→finalize arq job boundaries where the submit
    job's aggregator has critic-LLM tokens and the finalize job's fresh
    aggregator has rebuild-side tokens; their union is the per-job
    usage_by_model needed for polish_summary.json.

    Same model in multiple snapshots → fields are summed; models unique
    to one snapshot → carried through unchanged. None / empty inputs are
    skipped. Preserves all keys in `_USAGE_BUCKET_KEYS` (incl. cached_tokens
    and *_long), unlike `colophon._merge_usage` which only carries the
    five base fields used by the cost rows.
    """
    out: dict[str, dict[str, int]] = {}
    for snap in snapshots:
        if not snap:
            continue
        for model_id, bucket in snap.items():
            dest = out.setdefault(model_id, {k: 0 for k in _USAGE_BUCKET_KEYS})
            for key in _USAGE_BUCKET_KEYS:
                dest[key] += int(bucket.get(key, 0) or 0)
    return out


# ── Context-bound current aggregator ──────────────────────────────────────

_aggregator: contextvars.ContextVar["UsageAggregator | None"] = contextvars.ContextVar(
    "libyx_usage_aggregator", default=None,
)


def set_current_aggregator(agg: UsageAggregator | None) -> contextvars.Token:
    """Bind `agg` as the current aggregator for this asyncio task and its
    awaited descendants. Returns the token the caller can pass to
    `_aggregator.reset(token)` to restore the previous value (rarely
    needed in the arq job model — each job runs in its own context and
    the binding evaporates when the task ends).
    """
    return _aggregator.set(agg)


def current_aggregator() -> UsageAggregator | None:
    """Return the aggregator bound for the current asyncio task, or None
    if nothing's bound (legacy callers, ad-hoc scripts, /api/test-llm).
    """
    return _aggregator.get()


def record_usage(response: Any, caller: str | None = None, attempt: int = 1) -> None:
    """Single-call hook called from `translator._log_response_diagnostics`
    after every LLM response. No-op when no aggregator is set, when the
    response has no usage block, or when an exception sneaks through
    (e.g., a malformed mock object during tests). Best-effort by design —
    a usage-recording bug must never break the translation pipeline.

    `caller` and `attempt` steer `by_pass_kind` only; both default so that any
    caller written before they existed still records exactly what it did — into
    the "unknown" bucket, and into `by_model` unchanged.
    """
    agg = _aggregator.get()
    if agg is None:
        return
    try:
        rec = UsageRecord.from_response(response)
        if rec is not None:
            rec.pass_kind = pass_kind_for_caller(caller)
            rec.attempt = attempt
            agg.record(rec)
    except Exception as exc:
        logger.warning("record_usage failed (%s) — continuing without aggregation", exc)


def record_split_fallback() -> None:
    """Module-level hook called from translator._translate_batch when a
    batch-split-after-retries decision happens. No-op when no aggregator
    is bound (legacy callers, ad-hoc scripts) so a missing aggregator
    never fails the translation."""
    agg = _aggregator.get()
    if agg is None:
        return
    try:
        agg.record_split_fallback()
    except Exception as exc:
        logger.warning(
            "record_split_fallback failed (%s) — counter not incremented",
            exc,
        )


def record_provider_wait(*, rate_limited: bool) -> None:
    """Module-level hook called from the retry ladder in
    translator._acall_with_retries each time it decides to back off and sleep.

    No-op without a bound aggregator, and silent on its own failure, for the
    reason every hook in this module is: this runs inside the error path of a
    paid call that is already going badly, and a counter must never be the
    thing that turns a survivable 429 into a failed job.
    """
    agg = _aggregator.get()
    if agg is None:
        return
    try:
        agg.record_provider_wait(rate_limited=rate_limited)
    except Exception as exc:
        logger.warning(
            "record_provider_wait failed (%s) — counter not incremented", exc)


def record_blocks_rescued(n: int) -> None:
    """Module-level hook for blocks re-sent individually after coming back
    untranslated. No-op without a bound aggregator."""
    agg = _aggregator.get()
    if agg is None:
        return
    try:
        agg.record_blocks_rescued(n)
    except Exception as exc:
        logger.warning(
            "record_blocks_rescued failed (%s) — counter not incremented", exc)


def record_polish_realign(
    *, remapped: int, rescued: int, discarded: bool = False,
) -> None:
    """Module-level hook for the renumbered-response repair. No-op when no
    aggregator is bound — a missing aggregator must never fail a polish."""
    agg = _aggregator.get()
    if agg is None:
        return
    try:
        agg.record_polish_realign(
            remapped=remapped, rescued=rescued, discarded=discarded,
        )
    except Exception as exc:
        logger.warning(
            "record_polish_realign failed (%s) — counter not incremented", exc,
        )


def record_critic_result(result: "CriticResult") -> None:
    """Module-level proxy for UsageAggregator.record_critic_result.
    No-op when no aggregator is bound."""
    agg = _aggregator.get()
    if agg is None:
        return
    try:
        agg.record_critic_result(result)
    except Exception as exc:
        logger.warning(
            "record_critic_result failed (%s) — counters not updated", exc,
        )


def record_critic_disabled() -> None:
    """Module-level proxy for UsageAggregator.record_critic_disabled.
    No-op when no aggregator is bound."""
    agg = _aggregator.get()
    if agg is None:
        return
    try:
        agg.record_critic_disabled()
    except Exception as exc:
        logger.warning(
            "record_critic_disabled failed (%s) — counter not incremented", exc,
        )


def record_batch_usage(model: str, usage_dict: dict[str, Any]) -> None:
    """Variant of `record_usage` for batch-fetched responses where we have
    raw usage dicts (provider SDK gives us dicts, not `_AnthropicResponse`-
    shaped objects). Caller passes the model id explicitly because batch
    results don't always echo it back.

    Logs an INFO line the FIRST time per aggregator-lifetime that cache
    fields are missing on a batch response — useful for spotting a
    provider that started exposing them again, or one that stopped.
    """
    agg = _aggregator.get()
    if agg is None:
        return
    try:
        # Anthropic batch: input_tokens / output_tokens (not prompt_/completion_).
        # Mistral batch: prompt_tokens / completion_tokens (litellm-aligned).
        prompt = int(
            usage_dict.get("prompt_tokens")
            or usage_dict.get("input_tokens")
            or 0
        )
        completion = int(
            usage_dict.get("completion_tokens")
            or usage_dict.get("output_tokens")
            or 0
        )
        cache_creation = int(usage_dict.get("cache_creation_input_tokens") or 0)
        cache_read = int(usage_dict.get("cache_read_input_tokens") or 0)
        # OpenAI batch cache writes (D-728) — see UsageRecord.from_response.
        if (_is_openai_model(model) and cache_creation == 0
                and _prices_cache_writes(model)):
            cache_creation = int(usage_dict.get("cache_write_tokens") or 0)
        cached_tokens = int(usage_dict.get("cached_tokens") or 0)
        # Hidden reasoning. Read from BOTH shapes: the fetchers that build an
        # explicit dict flatten it to a top-level `reasoning_tokens`, while
        # `_extract_mistral_usage` passes the provider's block through with
        # `dict(usage)`, so there it is still nested where the API put it. Same
        # both-shapes lesson as `cached_tokens` (D-174): a nested field that
        # arrives intact and unread is the failure mode, not a missing one.
        ctd = usage_dict.get("completion_tokens_details") or {}
        reasoning_tokens = int(
            usage_dict.get("reasoning_tokens")
            or (ctd.get("reasoning_tokens") if isinstance(ctd, dict) else 0)
            or 0
        )
        # OpenAI/Mistral/Gemini normalization: same as UsageRecord.from_response
        # — promote cached_tokens into cache_read_input_tokens and reduce
        # prompt_tokens so compute_cost_usd applies the discounted rate, not
        # full input rate. The batch fetchers hand us shapes the realtime path
        # never sees, so the two normalizers are deliberately not shared: here
        # _fetch_openai passes prompt_tokens INCLUSIVE with a separate
        # cached_tokens (batch_providers.py:1683-1696), while _fetch_gemini has
        # already split the two apart (batch_providers.py:1870-1879) and arrives
        # disjoint — hence the `cache_read == 0` guard, which is correct here
        # precisely because the value it protects was set by our own code.
        if (
            (_is_openai_model(model) or _is_mistral_model(model) or _is_gemini_model(model))
            and cache_read == 0
            and cached_tokens > 0
        ):
            cache_read = cached_tokens
            prompt = max(0, prompt - cached_tokens)
            cached_tokens = 0
        # Anthropic batch normalization (U2). _fetch_anthropic copies the raw
        # Messages-API usage block through (batch_providers.py:1418-1430), and
        # there `input_tokens` EXCLUDES both cache fields. The realtime path
        # arrives via litellm, which folds them in
        # (anthropic/chat/transformation.py:2093-2099), and _bucket_cost_usd is
        # built for that one convention: prompt_tokens INCLUDES cache_creation.
        # Fold it in here, beside the other three providers' normalization,
        # rather than teaching the pricing layer a per-provider special case.
        #
        # Left uncorrected, `(prompt − cache_creation) × input_rate` removed
        # tokens that were never in prompt, under-billing every cached Anthropic
        # batch by cache_creation × input_rate × 0.5 — $1.10 across this
        # machine's library — and on the two cache-heaviest jobs
        # (cache_creation > input_tokens) the input term went NEGATIVE.
        #
        # Keyed on the KEY NAME, not on arithmetic. Only _fetch_anthropic sends
        # `input_tokens`; the other fetchers send `prompt_tokens`. No arithmetic
        # test can separate an exclusive prompt from an inclusive one — a real
        # bucket in the library has prompt 92 155 against cache_creation 2 997 +
        # cache_read 83 916, which is consistent with both readings. If the
        # Anthropic fetcher ever switches key the fold stops, which is the right
        # failure: a changed key means a changed shape.
        if (
            _is_anthropic_model(model)
            and "prompt_tokens" not in usage_dict
            and cache_creation > 0
        ):
            prompt += cache_creation
        # Long-context routing: same per-request threshold check as from_response.
        prompt, completion, prompt_long, completion_long = (
            _route_long_context(model or "unknown", prompt, completion)
        )
        if prompt_long and cache_creation and _is_openai_model(model):
            cache_creation = 0   # same guard as from_response (D-728)
        agg.record(UsageRecord(
            model=model or "unknown",
            prompt_tokens=prompt,
            completion_tokens=completion,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
            cached_tokens=cached_tokens,
            prompt_tokens_long=prompt_long,
            completion_tokens_long=completion_long,
            reasoning_tokens=reasoning_tokens,
            is_batch=True,
        ))
        # First-time-missing-cache-fields notice, scoped to this aggregator.
        # Skipped for OpenAI and Mistral: zero cache_creation is expected
        # (auto-cache, no explicit write directive), and zero cache_read just
        # means no hits on this call — not a missing-field concern.
        if (
            cache_creation == 0
            and cache_read == 0
            and not _is_openai_model(model)
            and not _is_mistral_model(model)
            and not agg._cache_missing_logged
        ):
            logger.info(
                "Batch response had no cache_creation/cache_read fields — "
                "expected for Anthropic batch (cache stats not reported); "
                "tally will read 0 for cache columns on batch rows.",
            )
            agg._cache_missing_logged = True
    except Exception as exc:
        logger.warning(
            "record_batch_usage failed (%s) — continuing without aggregation",
            exc,
        )
