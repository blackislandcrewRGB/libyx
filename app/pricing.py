"""Per-model token pricing for live cost rendering.

Powers the "Cost so far" stat on the active-job page. The frontend's
`RATES` table in `src/main.ts` is a separate concern — those
are pre-submit per-book estimates ("this book will cost ~$1.78"). This
module is per-Mtok rates used to turn real `usage_by_model` token counts
(produced by `app/usage_aggregator.py`) into a money number.

Source of truth for the rates: `docs/pricing-source-2026-05.md`. When
rates change, update both files in one commit so the diff traces back
to a verified upstream.

USD is the native currency for every provider and the display currency
in the UI — all compute_cost_usd / compute_cache_savings_usd functions
return USD directly without conversion.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


# Anthropic, OpenAI, Mistral and Gemini all give 50% off input/output/cache
# rates for batch API calls. Applied uniformly across all rate-based terms in
# compute_cost_usd and compute_cache_savings_usd when is_batch_mode(mode).
# Realtime and realtime-polish modes pay full rate.
BATCH_DISCOUNT_MULTIPLIER: float = 0.5


def is_batch_mode(mode: str | None) -> bool:
    """Return True if mode indicates a batch-API submission.

    Covers both translation-batch ("batch") and polish-batch ("polish-batch").
    Any future batch variant should be added here so discount logic stays in
    one place instead of scattered string literals.
    """
    return mode in {"batch", "polish-batch"}


@dataclass(frozen=True)
class ModelPricing:
    """Per-Mtok rates in USD. Converted to EUR at compute time via
    `USD_TO_EUR`. See `docs/pricing-source-2026-05.md` for sourcing.

    Anthropic cache-write: 5m TTL = 1.25× input (cache_write_5m_per_mtok),
    1h TTL = 2.00× input (cache_write_1h_per_mtok). All Epyx call-sites
    use `ttl: "1h"`, so compute_cost_eur applies the 1h rate.
    cache_write_5m_per_mtok is kept for reference and the savings helper.

    Other providers have cache_write_*_per_mtok = 0.0 (Mistral: no caching;
    OpenAI/Gemini: automatic cache, not explicit write directives).

    Long-context surcharge: when a single request's prompt_tokens exceeds
    long_context_threshold_tokens, the entire request is billed at the long
    rates (input_per_mtok_long, output_per_mtok_long). Routing happens at
    record time in usage_aggregator.py — compute_cost_eur consumes already-
    routed bucket fields. None = no surcharge for this model.
    Cache rates are unaffected by long-context (verified for Gemini 2.5 Pro:
    cache_read stays $0.3125/Mtok regardless of prompt length).
    """
    input_per_mtok: float
    output_per_mtok: float
    cache_write_5m_per_mtok: float = 0.0
    cache_write_1h_per_mtok: float = 0.0
    cache_read_per_mtok: float = 0.0
    input_per_mtok_long: float = 0.0
    output_per_mtok_long: float = 0.0
    long_context_threshold_tokens: int | None = None


# ── DeepSeek's time-of-day billing ───────────────────────────────────────────
#
# From 2026-08-16 16:00 UTC DeepSeek stopped charging one flat rate and started
# charging by time of day: a peak rate inside two daily windows, and exactly
# half of it the rest of the day.
#
# **THE WINDOWS ARE UTC, AND THAT IS NOT A FORMATTING CHOICE.** They describe
# DeepSeek's billing clock, which is the same instant for a user in Stockholm,
# São Paulo and Seoul. Comparing them against a LOCAL clock would mis-bill every
# user who is not on UTC — and mis-bill them *systematically* rather than
# randomly, which is what makes it dangerous: a user at UTC+2 running at 09:00
# local is at 07:00 UTC, squarely inside a peak window, and a local-clock check
# would hand them the half-price rate every single morning. The error would look
# like a stable discount, not a bug. Every comparison here therefore happens in
# UTC, and the ONLY place the user's own timezone may appear is when telling
# them *when to run* — see `deepseek_peak_windows_local()` in src/main.ts, which
# converts these same boundaries for display and nothing else.
#
# The repricing is encoded rather than diarised on purpose. This file has been
# bitten twice by dated manual follow-ups (the Sonnet 5 note above, which had to
# be CANCELLED rather than carried out, and the i18n cost note in D-397). A
# scheduled change that applies itself needs nobody to remember the day.
DEEPSEEK_REPRICED_AT = datetime(2026, 8, 16, 16, 0, tzinfo=timezone.utc)

# Peak windows as [start_hour, end_hour) in UTC. 01:00–04:00 and 06:00–10:00.
DEEPSEEK_PEAK_WINDOWS_UTC: tuple[tuple[int, int], ...] = ((1, 4), (6, 10))

# The windows apply MONDAY THROUGH FRIDAY only. DeepSeek ended weekend peak
# pricing at 00:00 Beijing on 2026-08-23 — the same 16:00-UTC-the-day-before
# convention as the repricing above — so a Saturday or Sunday is off-peak at
# every hour, including inside a window.
#
# Libyx read only the hour, so on a weekend morning it quoted the PEAK rate:
# exactly double what DeepSeek charges. Not a display bug — `resolve_pricing`
# feeds the estimate, the calibration and the recorded cost.
DEEPSEEK_WEEKEND_OFFPEAK_AT = datetime(2026, 8, 22, 16, 0, tzinfo=timezone.utc)

# Monday is 0 in `datetime.weekday()`, so Saturday and Sunday are 5 and 6.
_WEEKEND_WEEKDAYS: frozenset[int] = frozenset({5, 6})

# Off-peak is exactly half of peak on every column — input, output and cache
# hit — which is why it can be a multiplier over one rate row instead of a
# second table. Same shape, and the same 0.5, as BATCH_DISCOUNT_MULTIPLIER;
# the two can never stack because DeepSeek has no batch endpoint at all
# (batch_providers.supports_batch(), mirrored in main.ts::batchBlockReasonFor).
DEEPSEEK_OFF_PEAK_MULTIPLIER: float = 0.5

# What DeepSeek charged before DEEPSEEK_REPRICED_AT: one flat rate, no windows.
# Kept because a run in progress across the cutover, or a snapshot re-priced
# from a stored calibration record, still has to resolve the rate that was
# actually charged. Not reachable for any request made after the cutover.
_DEEPSEEK_FLAT_PRICING: dict[str, "ModelPricing"] = {}  # filled below PRICING


def deepseek_rate_window(at: "datetime | None" = None) -> str:
    """Which DeepSeek rate applies at `at` — "flat", "peak" or "offpeak".

    `at` must be timezone-aware; a naive datetime is rejected rather than
    guessed at, because guessing is exactly the bug this function exists to
    prevent (see the block comment above). Defaults to now, in UTC.
    """
    if at is None:
        at = datetime.now(timezone.utc)
    elif at.tzinfo is None:
        raise ValueError(
            "deepseek_rate_window needs a timezone-aware datetime — a naive one "
            "would be read as local time and mis-bucket every non-UTC user."
        )
    at = at.astimezone(timezone.utc)
    if at < DEEPSEEK_REPRICED_AT:
        return "flat"
    # The UTC weekday, not the user's: the windows are published in UTC, so the
    # days that bound them are too. A user in Auckland at Monday 08:00 local is
    # at Sunday 19:00 UTC and is billed off-peak.
    if at >= DEEPSEEK_WEEKEND_OFFPEAK_AT and at.weekday() in _WEEKEND_WEEKDAYS:
        return "offpeak"
    hour = at.hour
    for start, end in DEEPSEEK_PEAK_WINDOWS_UTC:
        if start <= hour < end:
            return "peak"
    return "offpeak"


# ── Scheduled price changes (D-727) ─────────────────────────────────────────
#
# A provider's published "this rate until X, that rate from X" used to live in a
# comment beside the row, and a comment is a promise somebody has to keep on the
# day. This is the clock instead: PRICING holds the rate in force now, and each
# entry here is a (moment, row) the rate becomes. `resolve_pricing` picks the
# latest entry whose moment has passed, so the switch needs no release.
#
# The moments are 00:00 UTC on the date Google's page names. Google does not say
# which time zone it means; UTC errs by at most a few hours on one day.
# Mirrored in src/main.ts::SCHEDULED_RATES (tests/test_scheduled_pricing_sync.py).
_SCHEDULED_PRICING: dict[str, list[tuple[datetime, "ModelPricing"]]] = {}  # filled below PRICING


def resolve_pricing(
    canonical: str, *, at: "datetime | None" = None,
) -> "ModelPricing | None":
    """The rate row for `canonical` that is in force at `at`.

    Identical to `PRICING.get(canonical)` except for DeepSeek, whose row changed
    value on a date, and the models in `_SCHEDULED_PRICING`, whose rows will.
    Callers that price live usage should prefer this over reading PRICING
    directly.
    """
    if canonical in _DEEPSEEK_FLAT_PRICING and deepseek_rate_window(at) == "flat":
        return _DEEPSEEK_FLAT_PRICING[canonical]
    schedule = _SCHEDULED_PRICING.get(canonical)
    if schedule:
        if at is None:
            at = datetime.now(timezone.utc)
        elif at.tzinfo is None:
            raise ValueError("resolve_pricing needs a timezone-aware datetime")
        in_force = [row for when, row in schedule if at >= when]
        if in_force:
            return in_force[-1]
    return PRICING.get(canonical)


# Canonical key per model = the LiteLLM id used in `app/models.py:MODELS`.
# normalize_model_name() maps known variants (provider-prefixed,
# date-suffix-stripped, etc.) to one of these keys.
PRICING: dict[str, ModelPricing] = {
    # Anthropic — write: 5m=1.25× input, 1h=2.00× input. Read: 0.10× input.
    # Epyx uses ttl="1h" everywhere; compute_cost_eur applies cache_write_1h_per_mtok.
    # Anthropic — no long-context surcharge; flat pricing regardless of prompt size.
    "claude-haiku-4-5-20251001": ModelPricing(
        input_per_mtok=1.00,
        output_per_mtok=5.00,
        cache_write_5m_per_mtok=1.25,
        cache_write_1h_per_mtok=2.00,
        cache_read_per_mtok=0.10,
        long_context_threshold_tokens=None,
    ),
    "claude-sonnet-4-6": ModelPricing(
        input_per_mtok=3.00,
        output_per_mtok=15.00,
        cache_write_5m_per_mtok=3.75,
        cache_write_1h_per_mtok=6.00,
        cache_read_per_mtok=0.30,
        long_context_threshold_tokens=None,
    ),
    # Claude Sonnet 5: $2/$10 shipped as INTRODUCTORY pricing through 2026-08-31,
    # with a scheduled rise to the $3/$15 sticker on 2026-09-01. Anthropic has
    # since CANCELLED that rise — their pricing page now reads: "The $2/$10 per
    # million input/output token pricing for Claude Sonnet 5 ... is now the
    # standard price. The previously scheduled increase ... will not occur."
    # (verified 2026-08-14).
    #
    # These are therefore permanent rates, not a countdown. The old note here
    # pointed at a docs/state backlog item to bump them after 2026-08-31 — that
    # item is withdrawn, and carrying it out would over-state every Sonnet 5 cost
    # by 50 %. Do not "restore" the sticker price on a calendar.
    # Cache: write 5m 1.25× input, write 1h 2× input, read 0.10× input.
    "claude-sonnet-5": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cache_write_5m_per_mtok=2.50,
        cache_write_1h_per_mtok=4.00,
        cache_read_per_mtok=0.20,
        long_context_threshold_tokens=None,
    ),
    # Claude Haiku 5.5 / Sonnet 5.5 — rates from Anthropic's model pages as
    # relayed by the 2026-10-15 scout report (NOT re-read by us; the API does not
    # expose prices). Haiku's 1h cache write (0.20) is the 2x-input ratio of every
    # other row, not a published figure. Every Haiku 5.5 rate is 5x above 100K
    # input tokens (report); Libyx's largest single request is the 150K-char
    # glossary sample (~50K tokens), so the tier is not reached in normal use.
    # Cache rates under the surcharge are assumed to scale too (unverified).
    "claude-haiku-5-5": ModelPricing(
        input_per_mtok=0.10,
        output_per_mtok=0.50,
        cache_write_5m_per_mtok=0.125,
        cache_write_1h_per_mtok=0.20,
        cache_read_per_mtok=0.01,
        input_per_mtok_long=0.50,
        output_per_mtok_long=2.50,
        long_context_threshold_tokens=100_000,
    ),
    "claude-sonnet-5-5": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cache_write_5m_per_mtok=2.50,
        cache_write_1h_per_mtok=4.00,
        cache_read_per_mtok=0.10,   # 5% of input; 0.20 was wrong until 2026-12-22
        long_context_threshold_tokens=None,
    ),
    # Claude 5.6 (D-732), Anthropic's pricing page read 2026-12-22.
    "claude-opus-5-6": ModelPricing(
        input_per_mtok=4.00,
        output_per_mtok=20.00,
        cache_write_5m_per_mtok=5.00,
        cache_write_1h_per_mtok=8.00,
        cache_read_per_mtok=0.20,
        long_context_threshold_tokens=None,
    ),
    "claude-sonnet-5-6": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cache_write_5m_per_mtok=2.50,
        cache_write_1h_per_mtok=4.00,
        cache_read_per_mtok=0.10,
        long_context_threshold_tokens=None,
    ),
    "claude-opus-4-7": ModelPricing(
        input_per_mtok=5.00,
        output_per_mtok=25.00,
        cache_write_5m_per_mtok=6.25,
        cache_write_1h_per_mtok=10.00,
        cache_read_per_mtok=0.50,
        long_context_threshold_tokens=None,
    ),
    "claude-opus-4-8": ModelPricing(
        input_per_mtok=5.00,
        output_per_mtok=25.00,
        cache_write_5m_per_mtok=6.25,
        cache_write_1h_per_mtok=10.00,
        cache_read_per_mtok=0.50,
        long_context_threshold_tokens=None,
    ),
    # Opus 5 is priced identically to Opus 4.8 — every column, to the cent —
    # and, unlike the Sonnet 4.6 → Sonnet 5 step, it does NOT come with a new
    # tokenizer that quietly raises the token count behind an unchanged rate.
    # Measured 2026-09-05 on 20 000 chars of real chapter prose through
    # count_tokens: 6 982 tokens against 4.8's 6 983, i.e. the same tokenizer
    # (scripts/diag/opus5_tokenizer_probe.py). So the same book bills the same
    # on both, and this row needs no footnote of the kind Sonnet 5 carries.
    "claude-opus-5": ModelPricing(
        input_per_mtok=5.00,
        output_per_mtok=25.00,
        cache_write_5m_per_mtok=6.25,
        cache_write_1h_per_mtok=10.00,
        cache_read_per_mtok=0.50,
        long_context_threshold_tokens=None,
    ),

    # OpenAI — auto-caches prompts above ~1024 tokens (we pad to 4200 chars;
    # see app/llm_cache.py). cached_tokens from prompt_tokens_details is
    # normalized into cache_read_input_tokens at record time (see
    # app/usage_aggregator.py::_is_openai_model), so this column applies
    # uniformly across providers.
    #
    # cache_read ratio is GENERATION-DEPENDENT — do not copy it between rows:
    #   * GPT-4.1 era + o3: 25% of input (75% cached-input discount).
    #   * GPT-5.x:          10% of input (90% cached-input discount).
    # The GPT-5.x rows carried the 25% ratio from the 4.1 era until 2026-07-16,
    # over-stating every cached read by 2.5× (gpt-5.4 0.625→0.25, -mini
    # 0.1875→0.075, -nano 0.05→0.02, gpt-5.5 1.25→0.50). Verified against
    # OpenAI's pricing page and litellm's rate map; both agree on all seven rows.
    #
    # cache_write_* = 0 for every OpenAI row — but the reason CHANGED at 5.6:
    #   * ≤ GPT-5.5: writes genuinely are not separately billed.
    #   * GPT-5.6+:  writes ARE billed at 1.25× input (sol $5.00 / terra $3.125 /
    #     luna $1.25, per OpenAI's "Cache writes" pricing column; sol's figure
    #     tracks its 2026-08-21 reprice below, was $6.25). We still
    #     model 0 because the pinned litellm (1.83.14) has no cache_write_tokens
    #     support anywhere in its source, so usage_aggregator can never populate
    #     cache_creation_input_tokens for OpenAI — the rate would multiply zero.
    #     Setting it non-zero would only skew the frontend RATES estimate (which
    #     DOES model cache writes, main.ts::estimateUsd) away from the live cost
    #     the backend can actually compute, making the two disagree. Net effect:
    #     GPT-5.6 cost is understated by the write premium on ~46% of
    #     system-prompt tokens (~3% of a translate run). Revisit if litellm is
    #     bumped to a version that reports cache_write_tokens. DO NOT "fix" this
    #     to 1.25× input without also teaching usage_aggregator to read the
    #     token count — see D-224.
    #
    # Long-context: GPT-4.1 family has no surcharge (verified May 2026 against
    # finout.io/openai-vs-anthropic-api-pricing-comparison and OpenRouter).
    # GPT-5.4/5.5/5.6: prompts >272K tokens are billed at 2× input / 1.5× output
    # for the entire request. cache_read is unaffected by the surcharge. The
    # threshold is a family-wide constant and is NOT derived from the context
    # window — gpt-5.4-mini/nano cap at exactly 272K so their surcharge can
    # never fire, while gpt-5.4/5.5/5.6 hold 1.05M and it can.
    "gpt-4.1": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=8.00,
        cache_read_per_mtok=0.50,
        long_context_threshold_tokens=None,
    ),
    "gpt-4.1-mini": ModelPricing(
        input_per_mtok=0.40,
        output_per_mtok=1.60,
        cache_read_per_mtok=0.10,
        long_context_threshold_tokens=None,
    ),
    "gpt-5.4": ModelPricing(
        input_per_mtok=2.50,
        output_per_mtok=15.00,
        cache_read_per_mtok=0.25,    # 10% of input (GPT-5.x ratio)
        input_per_mtok_long=5.00,    # 2× input_per_mtok
        output_per_mtok_long=22.50,  # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    "gpt-5.4-mini": ModelPricing(
        input_per_mtok=0.75,
        output_per_mtok=4.50,
        cache_read_per_mtok=0.075,   # 10% of input (GPT-5.x ratio)
        input_per_mtok_long=1.50,    # 2× input_per_mtok
        output_per_mtok_long=6.75,   # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    "gpt-5.4-nano": ModelPricing(
        input_per_mtok=0.20,
        output_per_mtok=1.25,
        cache_read_per_mtok=0.02,    # 10% of input (GPT-5.x ratio)
        input_per_mtok_long=0.40,    # 2× input_per_mtok
        output_per_mtok_long=1.875,  # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    # o3 — RETIRED from the picker (session 261), kept for historical books'
    # cost accounting exactly like the Gemini 2.5 rows above. Do not delete: a
    # book translated with o3 still resolves its rates through here, and a
    # missing row prices it at zero rather than failing visibly.
    #
    # reasoning_tokens are counted in completion_tokens by the SDK; no separate
    # rate is needed — our billing formula is correct. Real-world output spend
    # can be 2-5× higher than a naive completion-token estimate because the
    # chain-of-thought tokens are billed as output.
    "o3": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=8.00,
        cache_read_per_mtok=0.50,
        long_context_threshold_tokens=None,
    ),
    "gpt-5.5": ModelPricing(
        input_per_mtok=5.00,
        output_per_mtok=30.00,
        cache_read_per_mtok=0.50,    # 10% of input (GPT-5.x ratio)
        input_per_mtok_long=10.00,   # 2× input_per_mtok
        output_per_mtok_long=45.00,  # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    # GPT-5.6 (2026-07-09) — sol/terra/luna. Same >272K surcharge shape as the
    # 5.4 family; 1.05M context so it can actually fire. Rates verified against
    # OpenAI's pricing page + the three model reference pages, cross-checked
    # against litellm's rate map (both agree on every column).
    # See the cache_write note in the OpenAI comment block above: writes are
    # billed at 1.25× input for this family but modelled as 0 deliberately.
    #
    # REPRICED 2026-07-30 (three weeks after launch): luna −80 %, terra −20 %,
    # sol unchanged. Re-verified against OpenAI's pricing page on 07-31 — do NOT
    # take these from litellm, which is pinned (D-225 disconnected the live
    # cost-map fetch) and still carries the launch rates. The surcharge shape is
    # intact: long = 2× input / 1.5× output, cache read = 10 % of input, so this
    # is a uniform rescale of the base, not a new price model.
    #
    # SOL REPRICED AGAIN 2026-08-21 (promotional, "available at least through
    # November 21, 2026" per OpenAI's own wording — not a permanent cut like
    # the 07-30 terra/luna move): input $5.00→$4.00 (−20 %), output
    # $30.00→$20.00 (−33 %), cache_read $0.50→$0.40 (ratio holds at 10 % of
    # input). Verified against OpenAI's community announcement, the
    # openai.com pricing post, and independent press coverage (CNBC,
    # Enterprise DNA) — all agree on $4.00/$20.00. Long-context multipliers
    # rescaled with the base (2× input / 1.5× output); OpenAI's page does not
    # list the >272K row explicitly for sol, so this assumes the surcharge
    # SHAPE is unchanged, same assumption D-534's neighboring rows already
    # made. Re-verify if a book actually crosses the 272K threshold on sol.
    #
    # THE PROMOTION ENDED. OpenAI's pricing page read 2026-12-22: back to
    # $5.00/$30.00, cached $0.50, cache write $6.25.
    "gpt-5.6-sol": ModelPricing(
        input_per_mtok=5.00,
        output_per_mtok=30.00,
        cache_read_per_mtok=0.50,    # 10% of input
        cache_write_5m_per_mtok=6.25,   # 1.25× input (D-728)
        cache_write_1h_per_mtok=6.25,
        input_per_mtok_long=10.00,   # 2× input_per_mtok
        output_per_mtok_long=45.00,  # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    "gpt-5.6-terra": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=12.00,
        cache_read_per_mtok=0.20,    # 10% of input
        cache_write_5m_per_mtok=2.50,   # 1.25× input (D-728)
        cache_write_1h_per_mtok=2.50,
        input_per_mtok_long=4.00,    # 2× input_per_mtok
        output_per_mtok_long=18.00,  # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    "gpt-5.6-luna": ModelPricing(
        input_per_mtok=0.20,
        output_per_mtok=1.20,
        cache_read_per_mtok=0.02,    # 10% of input
        cache_write_5m_per_mtok=0.25,   # 1.25× input (D-728)
        cache_write_1h_per_mtok=0.25,
        input_per_mtok_long=0.40,    # 2× input_per_mtok
        output_per_mtok_long=1.80,   # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    # GPT-6 (D-725) — OpenAI's pricing page and each model page, fetched
    # 2026-09-26; litellm's live map agrees on every rate below. Same shape as
    # 5.6: cached reads at 10 % of input, >272K input billed at 2× input and
    # 1.5× output for the whole request (Luna's page states it verbatim).
    # Cache writes are listed at 1.25× input and modelled as 0, for the reason
    # the OpenAI block's header gives.
    "gpt-6-sol": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cache_read_per_mtok=0.20,    # 10% of input
        cache_write_5m_per_mtok=2.50,   # 1.25× input (D-728)
        cache_write_1h_per_mtok=2.50,
        input_per_mtok_long=4.00,    # 2× input_per_mtok
        output_per_mtok_long=15.00,  # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    # GPT-6.1 Sol (D-728), developers.openai.com/api/docs/models/gpt-6.1-sol read
    # 2026-10-26: $2 / $10, cached $0.10 (5 % — half of 6-Sol's 10 %), cache
    # writes $2.50 (1.25×), same 272K long-context rule.
    "gpt-6.1-sol": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cache_read_per_mtok=0.10,    # 5% of input
        cache_write_5m_per_mtok=2.50,
        cache_write_1h_per_mtok=2.50,
        input_per_mtok_long=4.00,    # 2× input_per_mtok
        output_per_mtok_long=15.00,  # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    # GPT-6.2 Sol (D-731), developers.openai.com/api/docs/pricing read
    # 2026-11-24: GPT-6.1 Sol's rates — $2 / $10, cached $0.10, cache writes
    # $2.50 (30-min retention; the 12-h $5.00 write is never requested), same
    # 272K long-context rule. The page's $12 / $60 row is Ultrafast, a speed
    # tier Libyx never asks for.
    "gpt-6.2-sol": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cache_read_per_mtok=0.10,    # 5% of input
        cache_write_5m_per_mtok=2.50,
        cache_write_1h_per_mtok=2.50,
        input_per_mtok_long=4.00,    # 2× input_per_mtok
        output_per_mtok_long=15.00,  # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    # GPT-6.1 Terra (D-732), OpenAI's pricing page read 2026-12-22.
    "gpt-6.1-terra": ModelPricing(
        input_per_mtok=1.00,
        output_per_mtok=5.00,
        cache_read_per_mtok=0.05,    # 5% of input
        cache_write_5m_per_mtok=1.25,
        cache_write_1h_per_mtok=1.25,
        input_per_mtok_long=2.00,    # 2× input_per_mtok
        output_per_mtok_long=7.50,   # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),
    "gpt-6-luna": ModelPricing(
        input_per_mtok=0.10,
        output_per_mtok=0.50,
        cache_read_per_mtok=0.01,    # 10% of input
        cache_write_5m_per_mtok=0.125,   # 1.25× input (D-728)
        cache_write_1h_per_mtok=0.125,
        input_per_mtok_long=0.20,    # 2× input_per_mtok
        output_per_mtok_long=0.75,   # 1.5× output_per_mtok
        long_context_threshold_tokens=272_000,
    ),

    # Google Gemini — implicit-cache discount; same caveat as OpenAI.
    # Neither Flash nor Flash-Lite has a documented long-context surcharge.
    # Cache read was 0.0625 until 2026-08-14 — 25% of input, which is the
    # GPT-4.1-era OpenAI ratio, not Google's. Google's published cached-input
    # price is $0.025 (10% of input), matching every other Gemini row here. The
    # 2.5x over-statement is the same mistake the OpenAI comment block above
    # describes finding on the GPT-5.x rows in July; this row was missed by that
    # sweep. Verified against Google's pricing page 2026-08-14.
    "gemini/gemini-3.1-flash-lite": ModelPricing(
        input_per_mtok=0.25,
        output_per_mtok=1.50,
        cache_read_per_mtok=0.025,   # 10% of input
        long_context_threshold_tokens=None,
    ),
    # Gemini 3.5 Flash-Lite — the current cheap tier; the same list price as
    # 2.5 Flash ($0.30/$2.50), which is why that one was dropped from the picker
    # rather than kept alongside. Cache read is Google's published cached-input
    # rate (10% of input). No long-context surcharge. Google lists no context
    # caching for this model at all (pricing page, 2026-09-16).
    "gemini/gemini-3.5-flash-lite": ModelPricing(
        input_per_mtok=0.30,
        output_per_mtok=2.50,
        cache_read_per_mtok=0.03,
        long_context_threshold_tokens=None,
    ),
    # Gemini 3.6 Flash — Google's current flagship Flash, on PROMOTIONAL pricing
    # through 2026-12-31: $0.75/$3.75, rising to $1.50/$7.50 on 2027-01-01.
    #
    # This row held the post-promo price until 2026-08-14, i.e. it was quoting
    # 2027's rate in 2026 and over-stating the model by 2x. Corrected to the rate
    # actually being charged. Unlike the Sonnet 5 note above — where a scheduled
    # rise was CANCELLED and must not be applied — this one is still scheduled,
    # so the doubling is a real future edit, not a withdrawn one. Do not confuse
    # the two: verify against Google's page before acting on either date.
    # Cache read is the published cached-input rate (10% of input). No
    # long-context surcharge.
    "gemini/gemini-3.6-flash": ModelPricing(
        input_per_mtok=0.75,     # $1.50 from 2027-01-01
        output_per_mtok=3.75,    # $7.50 from 2027-01-01
        cache_read_per_mtok=0.075,   # 10% of input; $0.15 from 2027-01-01
        long_context_threshold_tokens=None,
    ),
    # Gemini 3.8 Flash — replaced 3.6 Flash in the picker 2026-09-10 (D-684);
    # 3.6's row above stays for the books already translated with it. Google's
    # pricing page lists 3.6, 3.7 and 3.8 Flash with IDENTICAL rows, including
    # the same promotional window and the same doubling on 2027-01-01, and
    # OpenRouter plus litellm's live map agree to the cent. Thinking bills as
    # output at the output rate, no separate column.
    "gemini/gemini-3.8-flash": ModelPricing(
        input_per_mtok=0.75,     # $1.50 from 2027-01-01 — _SCHEDULED_PRICING
        output_per_mtok=3.75,    # $7.50 from 2027-01-01
        cache_read_per_mtok=0.075,   # 10% of input; $0.15 from 2027-01-01
        long_context_threshold_tokens=None,
    ),
    # Gemini 4 Argon (D-727) — read on ai.google.dev/pricing 2026-10-20:
    # $2.00 / $10.00, cached $0.10 through 2026-11-30; $4.00 / $20.00, cached
    # $0.20 from 2026-12-01 (the switch is in _SCHEDULED_PRICING). Implicit
    # caching only, no long-context surcharge, thinking bills as output. Not on
    # the free tier at all.
    "gemini/gemini-4-argon": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=10.00,
        cache_read_per_mtok=0.10,
        long_context_threshold_tokens=None,
    ),
    # Carbon and Helium (D-732), Google's pricing page read 2026-12-22. Argon's
    # row above stays for books already translated with it. Google announces a
    # 1.25× cache-write charge on Gemini 4 from 2027-01-12; whether that covers
    # implicit caching, the only kind Libyx uses there, is not stated.
    "gemini/gemini-4-carbon": ModelPricing(
        input_per_mtok=4.00,
        output_per_mtok=20.00,
        cache_read_per_mtok=0.20,
        long_context_threshold_tokens=None,
    ),
    "gemini/gemini-helium": ModelPricing(
        input_per_mtok=1.50,
        output_per_mtok=7.50,
        cache_read_per_mtok=0.075,
        long_context_threshold_tokens=None,
    ),
    # Gemini 2.5 Flash — dropped from OUR picker, kept for historical books'
    # cost accounting. See D-119 pattern.
    #
    # NOT retired by Google, and this comment said it was until 2026-09-16.
    #
    # GOOGLE WITHDREW THE DATE. When D-236 dropped these two (2026-07-24),
    # Google's page really did list 2026-10-16 as the shutdown — the number was
    # read off the page, not invented. Re-checked 2026-09-16: the deprecations
    # page now lists both 2.5 Flash and 2.5 Pro under GA with "No shutdown date
    # announced", and the only October 2026 date on it belongs to
    # gemini-2.5-flash-image (2026-10-02), a different model.
    #
    # Same trap as the cancelled Sonnet 5 rise above, in the other direction: a
    # date copied into a comment keeps asserting itself long after the source
    # has moved. Verify against Google's page before acting on either.
    #
    # What still justifies keeping it out of the picker is unrelated to any
    # date: 3.5 Flash-Lite costs the same to the cent and is a year newer. That
    # is our product decision, not Google's schedule — say so if a user asks.
    # See docs/GEMINI_FREE_TIER_INVESTIGATION.md §1-2.
    #
    # Cache read is Google's published cached-input rate, 10% of input. It was
    # 0.075 until 2026-09-17 — 2.5x high, the same slip the 3.1 Flash-Lite row
    # carried until 2026-08-14 (pricing page, re-checked 2026-09-17).
    "gemini/gemini-2.5-flash": ModelPricing(
        input_per_mtok=0.30,
        output_per_mtok=2.50,
        cache_read_per_mtok=0.03,
        long_context_threshold_tokens=None,
    ),
    # Gemini 2.5 Pro: dropped from OUR picker (it was already 404ing for new
    # users mid-July 2026), kept for historical books'
    # cost accounting. Prompts >200K tokens are billed at 2× input / 1.5× output
    # for the entire request (not just the excess). Cache read stays $0.3125/Mtok
    # regardless of prompt length — cache rates are unaffected by the surcharge.
    # Source: Google Cloud pricing page, verified May 2026.
    "gemini/gemini-2.5-pro": ModelPricing(
        input_per_mtok=1.25,
        output_per_mtok=10.00,
        cache_read_per_mtok=0.3125,
        input_per_mtok_long=2.50,    # 2× input_per_mtok
        output_per_mtok_long=15.00,  # 1.5× output_per_mtok
        long_context_threshold_tokens=200_000,
    ),
    # Gemini 3.1 Pro: same tiered-pricing pattern as 2.5 Pro. Prompts >200K
    # tokens billed at 2× input / 1.5× output for the entire request.
    #
    # CACHE READ DOES NOT STAY FLAT HERE, unlike 2.5 Pro above. Google prices
    # cached input at $0.20 below the threshold and $0.40 above it — it tracks
    # the 2× input tier. This comment claimed the opposite until 2026-08-14,
    # inherited from the 2.5 Pro row where flat-cache WAS verified true.
    # ModelPricing has one cache_read_per_mtok and no long variant, so the split
    # cannot be expressed; cached reads on >200K prompts are under-stated by 2×.
    # Narrow in practice (needs both a cache hit and a 200K+ prompt) and left
    # unmodelled deliberately — but the comment now says so instead of denying it.
    "gemini/gemini-3.1-pro-preview": ModelPricing(
        input_per_mtok=2.00,
        output_per_mtok=12.00,
        cache_read_per_mtok=0.20,    # 10% of input_per_mtok
        input_per_mtok_long=4.00,    # 2× input_per_mtok
        output_per_mtok_long=18.00,  # 1.5× output_per_mtok
        long_context_threshold_tokens=200_000,
    ),

    # Mistral — automatic prompt caching: cached tokens billed at 10% of
    # input rate (per Mistral API docs, https://docs.mistral.ai/api).
    # No long-context surcharge.
    # mistral-*-latest aliases resolve to the current generation:
    #   mistral-large-latest → mistral-large-4 (since late 2026; was Large 3)
    #   mistral-small-latest → mistral-small-2603 (Mistral Small 4, Mar 2026)
    # Prices verified May 2026 against official Mistral model docs
    # (docs.mistral.ai/models/mistral-small-4-0-26-03 and mistral-large-3-25-12).
    "mistral/mistral-small-latest": ModelPricing(
        input_per_mtok=0.15,
        output_per_mtok=0.60,
        cache_read_per_mtok=0.015,  # 10% of input
        long_context_threshold_tokens=None,
    ),
    # Mistral Medium — REPRICED 2026-08-14 from $0.40/$2.00 to $1.50/$7.50, and
    # the reason is a trap worth keeping: nothing about Mistral's price for a
    # given model changed. The ALIAS moved. `mistral-medium-latest` pointed at
    # mistral-medium-2508 (Medium 3.1) when this row was written; it now resolves
    # to mistral-medium-2604 (Medium 3.5), which is a 3.75x more expensive tier.
    # Verified against Mistral's own /v1/models, which lists the alias set:
    #   mistral-medium-latest -> ["mistral-medium-3.5", "mistral-medium-2604", ...]
    #
    # This failed SILENTLY for the worst possible reason — it kept working.
    # Mistral echoes back the dated id, `_MISTRAL_DATED_RE` rewrites it to the
    # -latest key, the lookup succeeds, and no "has no pricing entry" warning
    # fires. test_every_model_normalizes_to_a_priced_id asks whether a model
    # resolves to A price, never whether it resolves to the RIGHT one.
    # Pinning a dated id instead would trade this failure for the opposite one
    # (a silent $0 when the pin is retired), which is why the alias stays.
    # Auto-cache at 10% of input, same as Small/Large.
    "mistral/mistral-medium-latest": ModelPricing(
        input_per_mtok=1.50,
        output_per_mtok=7.50,
        cache_read_per_mtok=0.15,   # 10% of input
        long_context_threshold_tokens=None,
    ),
    # The alias moved from Large 3 to Large 4 (D-737), the same trap as Medium
    # above: https://docs.mistral.ai/models/mistral-large-4, read 2026-12-29.
    "mistral/mistral-large-latest": ModelPricing(
        input_per_mtok=0.70,
        output_per_mtok=2.10,
        cache_read_per_mtok=0.07,  # 10% of input
        long_context_threshold_tokens=None,
    ),
    # Large 3 under its dated id, kept for runs that recorded it.
    "mistral/mistral-large-2512": ModelPricing(
        input_per_mtok=0.50,
        output_per_mtok=1.50,
        cache_read_per_mtok=0.05,
        long_context_threshold_tokens=None,
    ),

    # DeepSeek — automatic on-disk prefix caching, no cache_control and no
    # separately billed write, so cache_write_* stay 0 (same shape as Mistral).
    # The cache-read discount is far steeper than any other provider's.
    # Verified against DeepSeek's own Models & Pricing table
    # (api-docs.deepseek.com/quick_start/pricing) — NOT from litellm's map, and
    # NOT from the comparison sites, several of which quote a
    # "deepseek-v4-pro-max" SKU that DeepSeek's table does not list.
    # No long-context surcharge: 1M context is billed flat.
    #
    # THESE ROWS ARE THE PEAK RATES AND ONLY APPLY FROM `DEEPSEEK_REPRICED_AT`.
    # Before that instant DeepSeek billed a single flat rate, kept in
    # `_DEEPSEEK_FLAT_PRICING` below; `resolve_pricing()` picks between them by
    # clock rather than by anyone remembering to edit this file on the day.
    # See the block above PRICING for the whole scheme.
    # Flash was repriced DOWN on 2026-09-10 04:00 UTC, when DeepSeek released
    # V4.1 Flash and folded every non-Pro id into it. Measured that morning:
    # the pre-launch test id `deepseek-v4.1-flash-expires-on-0910` and the id
    # Libyx sends both answer from one deployment (same system_fingerprint
    # a382e8bd585e…), so these rates apply to our calls. Off-peak is still
    # exactly half — the announced 0.15/0.60/0.003 are half of these.
    "deepseek/deepseek-v4-flash": ModelPricing(
        input_per_mtok=0.30,
        output_per_mtok=1.20,
        cache_read_per_mtok=0.006,     # 2.0% of input
        long_context_threshold_tokens=None,
    ),
    # Pro is UNCHANGED and stays that way until 2026-09-14 12:00 Beijing, when
    # DeepSeek retires it and routes Pro requests to V4.1 Flash at Flash's
    # price. That date is deliberately NOT encoded: it already slipped once
    # (the first notice said "around September 10"), and a self-applying date
    # that moves is worse than no date at all — it goes wrong silently and
    # looks like diligence. Measured 2026-09-10: Pro is still genuinely Pro,
    # fingerprint 004dcd18023a… against Flash's a382e8bd585e…, 108 vs 55
    # prompt tokens on identical text. Watch that fingerprint, not the calendar.
    "deepseek/deepseek-v4-pro": ModelPricing(
        input_per_mtok=1.32,
        output_per_mtok=3.96,
        cache_read_per_mtok=0.044,     # 3.3% of input
        long_context_threshold_tokens=None,
    ),

    # Defensive fallback for model names not in MODELS — e.g., a future test
    # config or an SDK that started echoing back a different id format. Cost
    # rendering returns €0 for those rather than throwing.
    "unknown": ModelPricing(
        input_per_mtok=0.0,
        output_per_mtok=0.0,
    ),
}


# DeepSeek's pre-2026-08-16 flat rates. Declared after PRICING because
# resolve_pricing() falls through to PRICING for everything else; see the
# DEEPSEEK_REPRICED_AT block above for why this is a table rather than a note.
_DEEPSEEK_FLAT_PRICING.update({
    "deepseek/deepseek-v4-flash": ModelPricing(
        input_per_mtok=0.14,
        output_per_mtok=0.28,
        cache_read_per_mtok=0.0028,    # 2% of input
        long_context_threshold_tokens=None,
    ),
    "deepseek/deepseek-v4-pro": ModelPricing(
        input_per_mtok=0.435,
        output_per_mtok=0.87,
        cache_read_per_mtok=0.003625,  # 0.83% of input
        long_context_threshold_tokens=None,
    ),
})


def _gemini_doubled(row: "ModelPricing") -> "ModelPricing":
    return ModelPricing(
        input_per_mtok=row.input_per_mtok * 2,
        output_per_mtok=row.output_per_mtok * 2,
        cache_read_per_mtok=row.cache_read_per_mtok * 2,
        long_context_threshold_tokens=None,
    )


_GEMINI_FLASH_2027 = datetime(2027, 1, 1, tzinfo=timezone.utc)
_SCHEDULED_PRICING.update({
    "gemini/gemini-4-argon": [
        (datetime(2026, 12, 1, tzinfo=timezone.utc), _gemini_doubled(PRICING["gemini/gemini-4-argon"])),
    ],
    # The doubling the 3.6 / 3.8 rows have carried as comments since August.
    "gemini/gemini-3.8-flash": [
        (_GEMINI_FLASH_2027, _gemini_doubled(PRICING["gemini/gemini-3.8-flash"])),
    ],
    "gemini/gemini-3.6-flash": [
        (_GEMINI_FLASH_2027, _gemini_doubled(PRICING["gemini/gemini-3.6-flash"])),
    ],
})


# ── Name normalisation ───────────────────────────────────────────────────────
#
# Why this exists: response.model echoes back the upstream API's id, which
# differs by provider:
#   - Anthropic returns the bare dated id: "claude-haiku-4-5-20251001"
#   - Mistral returns the provider-prefixed id: "mistral/mistral-large-latest"
#   - OpenAI returns the bare id: "gpt-4.1"
#   - Gemini (via litellm) returns the provider-prefixed id: "gemini/gemini-2.5-flash"
#
# Plus, some configs / call sites pass the LiteLLM-prefixed form (e.g.,
# "anthropic/claude-haiku-4-5-20251001") or the un-dated Anthropic id
# ("claude-haiku-4-5"). All of those need to land on the same canonical
# bucket — otherwise usage splits between two pricing rows and one of them
# becomes "unknown", silently zeroing out half the spend.

_ALIAS_MAP: dict[str, str] = {
    # Each canonical key maps to itself (so PRICING.get(...) after normalize
    # is one lookup) plus every reasonable variant we expect to see.
    #
    # Anthropic: bare-dated, un-dated, with anthropic/ prefix in either form.
    "claude-haiku-4-5-20251001":            "claude-haiku-4-5-20251001",
    "claude-haiku-4-5":                      "claude-haiku-4-5-20251001",
    "anthropic/claude-haiku-4-5-20251001":  "claude-haiku-4-5-20251001",
    "anthropic/claude-haiku-4-5":            "claude-haiku-4-5-20251001",

    "claude-sonnet-4-6":                     "claude-sonnet-4-6",
    "anthropic/claude-sonnet-4-6":           "claude-sonnet-4-6",

    "claude-sonnet-5":                       "claude-sonnet-5",
    "anthropic/claude-sonnet-5":             "claude-sonnet-5",

    "claude-haiku-5-5":                      "claude-haiku-5-5",
    "anthropic/claude-haiku-5-5":            "claude-haiku-5-5",

    "claude-sonnet-5-5":                     "claude-sonnet-5-5",
    "anthropic/claude-sonnet-5-5":           "claude-sonnet-5-5",

    "claude-opus-5-6":                       "claude-opus-5-6",
    "anthropic/claude-opus-5-6":             "claude-opus-5-6",
    "claude-sonnet-5-6":                     "claude-sonnet-5-6",
    "anthropic/claude-sonnet-5-6":           "claude-sonnet-5-6",

    "claude-opus-4-7":                       "claude-opus-4-7",
    "anthropic/claude-opus-4-7":             "claude-opus-4-7",

    "claude-opus-4-8":                       "claude-opus-4-8",
    "anthropic/claude-opus-4-8":             "claude-opus-4-8",

    "claude-opus-5":                         "claude-opus-5",
    "anthropic/claude-opus-5":               "claude-opus-5",

    # Mistral: canonical form has provider prefix; accept the un-prefixed too.
    "mistral/mistral-small-latest":          "mistral/mistral-small-latest",
    "mistral-small-latest":                  "mistral/mistral-small-latest",
    "mistral/mistral-medium-latest":         "mistral/mistral-medium-latest",
    "mistral-medium-latest":                 "mistral/mistral-medium-latest",
    "mistral/mistral-medium-2508":           "mistral/mistral-medium-latest",
    "mistral-medium-2508":                   "mistral/mistral-medium-latest",
    "mistral/mistral-large-latest":          "mistral/mistral-large-latest",
    "mistral-large-latest":                  "mistral/mistral-large-latest",
    "mistral/mistral-large-4":               "mistral/mistral-large-latest",
    "mistral-large-4":                       "mistral/mistral-large-latest",
    "mistral/mistral-large-4-0":             "mistral/mistral-large-latest",
    "mistral-large-4-0":                     "mistral/mistral-large-latest",
    "mistral/mistral-large-2512":            "mistral/mistral-large-2512",
    "mistral-large-2512":                    "mistral/mistral-large-2512",

    # OpenAI: bare id is canonical; accept openai/-prefixed too.
    "gpt-4.1":                               "gpt-4.1",
    "openai/gpt-4.1":                        "gpt-4.1",
    "gpt-4.1-mini":                          "gpt-4.1-mini",
    "openai/gpt-4.1-mini":                   "gpt-4.1-mini",
    "gpt-5.4":                               "gpt-5.4",
    "openai/gpt-5.4":                        "gpt-5.4",
    "gpt-5.4-mini":                          "gpt-5.4-mini",
    "openai/gpt-5.4-mini":                   "gpt-5.4-mini",
    "gpt-5.4-nano":                          "gpt-5.4-nano",
    "openai/gpt-5.4-nano":                   "gpt-5.4-nano",
    "o3":                                    "o3",
    "openai/o3":                             "o3",
    "gpt-5.5":                               "gpt-5.5",
    "openai/gpt-5.5":                        "gpt-5.5",
    "gpt-5.6-sol":                           "gpt-5.6-sol",
    "openai/gpt-5.6-sol":                    "gpt-5.6-sol",
    "gpt-5.6-terra":                         "gpt-5.6-terra",
    "openai/gpt-5.6-terra":                  "gpt-5.6-terra",
    "gpt-5.6-luna":                          "gpt-5.6-luna",
    "openai/gpt-5.6-luna":                   "gpt-5.6-luna",
    "gpt-6-sol":                             "gpt-6-sol",
    "gpt-6.1-sol":                           "gpt-6.1-sol",
    "openai/gpt-6.1-sol":                    "gpt-6.1-sol",
    "gpt-6.2-sol":                           "gpt-6.2-sol",
    "openai/gpt-6.2-sol":                    "gpt-6.2-sol",
    "gpt-6.1-terra":                         "gpt-6.1-terra",
    "openai/gpt-6.1-terra":                  "gpt-6.1-terra",
    "openai/gpt-6-sol":                      "gpt-6-sol",
    "gpt-6-luna":                            "gpt-6-luna",
    "openai/gpt-6-luna":                     "gpt-6-luna",

    # Gemini: provider-prefixed form is canonical; accept the un-prefixed too.
    "gemini/gemini-3.1-flash-lite":          "gemini/gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite":                 "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-3.5-flash-lite":          "gemini/gemini-3.5-flash-lite",
    "gemini-3.5-flash-lite":                 "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.6-flash":               "gemini/gemini-3.6-flash",
    "gemini-3.6-flash":                      "gemini/gemini-3.6-flash",
    "gemini/gemini-3.8-flash":               "gemini/gemini-3.8-flash",
    "gemini-3.8-flash":                      "gemini/gemini-3.8-flash",
    "gemini/gemini-4-argon":                 "gemini/gemini-4-argon",
    "gemini-4-argon":                        "gemini/gemini-4-argon",
    "gemini/gemini-4-carbon":                "gemini/gemini-4-carbon",
    "gemini-4-carbon":                       "gemini/gemini-4-carbon",
    "gemini/gemini-helium":                  "gemini/gemini-helium",
    "gemini-helium":                         "gemini/gemini-helium",
    # 2.5 Flash / Pro: dropped from the picker, kept so historical books resolve.
    "gemini/gemini-2.5-flash":               "gemini/gemini-2.5-flash",
    "gemini-2.5-flash":                      "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-pro":                 "gemini/gemini-2.5-pro",
    "gemini-2.5-pro":                        "gemini/gemini-2.5-pro",
    # Canonical is the live gemini-3.1-pro-preview. Google sunset the old
    # gemini-3-pro-preview alias (D-119, 2026-06-14) — kept here so historical
    # calibration records / cost lookups still resolve.
    "gemini/gemini-3.1-pro-preview":         "gemini/gemini-3.1-pro-preview",
    "gemini-3.1-pro-preview":                "gemini/gemini-3.1-pro-preview",
    "gemini/gemini-3-pro-preview":           "gemini/gemini-3.1-pro-preview",
    "gemini-3-pro-preview":                  "gemini/gemini-3.1-pro-preview",

    # DeepSeek: canonical form has the provider prefix (MODELS uses it, and it
    # is the only form litellm will route). The BARE form is not optional
    # politeness — DeepSeek echoes the bare id back as `response.model`, so
    # that is the key usage_aggregator actually looks up. Measured 2026-08-11:
    # with only the prefixed key present, a real call logged "has no pricing
    # entry" and priced at $0.00. That is the silent-$0 trap
    # test_every_model_normalizes_to_a_priced_id exists to catch.
    #
    # `deepseek-flash` is that same trap sprung a second time. On 2026-09-10
    # DeepSeek renamed the model to an UNVERSIONED id: `/models` stopped listing
    # `deepseek-v4-flash`, and a request sent under the old name now echoes back
    # `deepseek-flash`. Measured that morning — every Flash call resolved to
    # "unknown" and priced at $0.00. The old name still routes, so nothing else
    # broke and nothing else announced it.
    #
    # Both names map to one row on purpose: this maps an ID to a PRICE, and
    # what the rate is has not been established (DeepSeek's own pricing page
    # still showed the old table hours after the rename, and the announced
    # Pro-to-Flash rerouting measurably had NOT happened). Splitting the row
    # would mean inventing a second set of numbers to put in it. See
    # docs/DEEPSEEK_V41_FLASH_INVESTIGATION.md.
    "deepseek/deepseek-v4-flash":            "deepseek/deepseek-v4-flash",
    "deepseek-v4-flash":                     "deepseek/deepseek-v4-flash",
    "deepseek/deepseek-flash":               "deepseek/deepseek-v4-flash",
    "deepseek-flash":                        "deepseek/deepseek-v4-flash",
    "deepseek/deepseek-v4-pro":              "deepseek/deepseek-v4-pro",
    "deepseek-v4-pro":                       "deepseek/deepseek-v4-pro",

    # OpenRouter: the curated index.html option routes Gemini 2.5 Flash
    # through OpenRouter, which passes through the upstream per-token
    # pricing for this model. Without this alias the whole run
    # cost-accounts as $0 (H5). Custom OpenRouter model ids remain
    # "unknown" — has_unpriced_usage() lets callers surface that instead
    # of reporting a misleading $0-inclusive total.
    "openrouter/google/gemini-2.5-flash":    "gemini/gemini-2.5-flash",
}


# OpenAI batch responses echo back the resolved, date-stamped model id
# (e.g. "gpt-4.1-2025-04-14") instead of the submitted alias ("gpt-4.1").
# Strip the trailing -YYYY-MM-DD suffix before alias lookup so we don't
# land on "unknown" and silently zero out the cost.
_OPENAI_DATE_SUFFIX_RE = re.compile(r"-\d{4}-\d{2}-\d{2}$")

# Mistral echoes back the resolved dated id ("mistral-large-2512",
# "mistral-small-2603", with or without the mistral/ prefix) when a
# -latest alias is submitted. Rewrite any dated small/medium/large id to
# the -latest pricing key so the bucket doesn't land on "unknown" → $0
# (H7 — the alias map used to cover only mistral-medium-2508, added
# after being bitten once).
_MISTRAL_DATED_RE = re.compile(
    r"^(?:mistral/)?(mistral-(?:small|medium|large))-\d{4}$"
)


def normalize_model_name(raw: str | None) -> str:
    """Map a response-echoed model id to the canonical PRICING key.

    Returns "unknown" for empty input or any name not in the alias map.
    Callers should pass the normalised key to PRICING.get(...) — that's
    the one place where "unknown" gets matched against the zero-cost
    sentinel row.
    """
    if not raw:
        return "unknown"
    if raw in _ALIAS_MAP:
        return _ALIAS_MAP[raw]
    # Strip trailing date suffix (e.g. "gpt-4.1-2025-04-14" → "gpt-4.1")
    # before retrying the alias lookup. Only OpenAI uses -YYYY-MM-DD format;
    # Anthropic uses YYYYMMDD (no dashes) and is already in the alias map.
    stripped = _OPENAI_DATE_SUFFIX_RE.sub("", raw)
    if stripped != raw:
        return _ALIAS_MAP.get(stripped, "unknown")
    # Dated Mistral ids → the corresponding -latest pricing key.
    m = _MISTRAL_DATED_RE.match(raw)
    if m:
        return _ALIAS_MAP.get(f"mistral/{m.group(1)}-latest", "unknown")
    return "unknown"


def has_unpriced_usage(usage_by_model: dict[str, dict[str, int]]) -> bool:
    """True when any bucket with nonzero tokens has no pricing entry.

    Used by callers that display a job-total cost: a total that silently
    includes $0 for an unpriced model (custom OpenRouter ids, future
    response-echo variants) misstates real spend — better to omit the
    figure than to show a wrong one (H5).
    """
    for raw_model, bucket in usage_by_model.items():
        if normalize_model_name(raw_model) != "unknown":
            continue
        if any(
            int(bucket.get(k, 0) or 0)
            for k in bucket
            if k != "calls"
        ):
            return True
    return False


# ── Cost computation ─────────────────────────────────────────────────────────

# Bucket fields carrying batch-API tokens, routed at record time by
# usage_aggregator.record_batch_usage (suffix "_batch" on each priced
# field). Snapshots written before that routing existed have none of
# these keys — see the legacy fallback in compute_cost_usd.
_BATCH_TOKEN_KEYS: tuple[str, ...] = (
    "prompt_tokens_batch",
    "completion_tokens_batch",
    "cache_creation_input_tokens_batch",
    "cache_read_input_tokens_batch",
    "prompt_tokens_long_batch",
    "completion_tokens_long_batch",
)


def _has_batch_routed_tokens(usage_by_model: dict[str, dict[str, int]]) -> bool:
    return any(
        int(bucket.get(k, 0) or 0)
        for bucket in usage_by_model.values()
        for k in _BATCH_TOKEN_KEYS
    )


def _bucket_cost_usd(
    bucket: dict[str, int], pricing: "ModelPricing", suffix: str = "",
) -> float:
    """Full-rate USD for one bucket's regular ("") or batch ("_batch")
    token fields. The caller applies any batch discount."""
    prompt = int(bucket.get(f"prompt_tokens{suffix}", 0) or 0)
    completion = int(bucket.get(f"completion_tokens{suffix}", 0) or 0)
    cache_w = int(bucket.get(f"cache_creation_input_tokens{suffix}", 0) or 0)
    cache_r = int(bucket.get(f"cache_read_input_tokens{suffix}", 0) or 0)
    prompt_long = int(bucket.get(f"prompt_tokens_long{suffix}", 0) or 0)
    completion_long = int(bucket.get(f"completion_tokens_long{suffix}", 0) or 0)
    # Anthropic includes cache_creation in usage.input_tokens, so
    # prompt_tokens = regular_input + cache_creation.  Subtract cache_w
    # before applying the input rate; cache_write_1h_per_mtok below
    # covers those tokens at the correct (higher) rate.  For all other
    # providers cache_w == 0, so the subtraction is a no-op.
    return (
        (prompt - cache_w) * pricing.input_per_mtok
        + completion * pricing.output_per_mtok
        + cache_w * pricing.cache_write_1h_per_mtok
        + cache_r * pricing.cache_read_per_mtok
        + prompt_long * pricing.input_per_mtok_long
        + completion_long * pricing.output_per_mtok_long
    ) / 1_000_000.0


# HISTORICAL DATA ONLY SINCE 2026-08-08. Mistral's batch API began reporting
# `prompt_tokens_details.cached_tokens` on 2026-07-08 — a sharp line in this
# machine's dumps: 0 of 1 561 records before, 100% of every job after — and
# `_extract_mistral_usage` now flattens it, so a live Mistral batch arrives with
# a real `cache_read_input_tokens_batch` and this estimate is skipped by the
# `cache_b > 0` guard below. What it still covers is a snapshot recorded BEFORE
# that date and re-priced later (stored calibration records, a salvaged
# `batch_raw`), which is why it is kept rather than deleted.
#
# The original problem it was written for, preserved because it is the reason
# the fallback is the shape it is: a Mistral batch bucket used to reach cost
# computation with cache_read=0 and the full run-stable prefix counted as
# fresh prompt, over-stating cost ~2.6x (app billed $0.56 for a job the Mistral
# dashboard charged €0.18). But Mistral DOES auto-cache the prefix in batch.
#
# The cached amount is STRUCTURAL, not a flat fraction of input: the run-stable
# system prefix (task + voice + glossary) is what caches, re-sent once per
# sub-batch call. So cached ≈ (prefix tokens) × (calls). Confirmed on two
# providers: Guide/Mistral cached 2,039 tok/call, Shadow/OpenAI cached 2,364
# tok/call — both ≈ the measured stable prefix. The cache *fraction* therefore
# swings with book structure (Guide's tiny chapters → 74% cached; Shadow's big
# chapters → 26%), so a flat fraction would badly under-state big-chapter books
# (the dangerous direction). Instead we cap the credit at one prefix per call:
#   cached = min(prompt_tokens_batch, CACHED_PER_CALL × calls)
# CACHED_PER_CALL sits BELOW the observed per-call cache (polish ~2.0k, Shadow
# ~2.4k; translate prefix runs larger, ~2.7k OpenAI) so cost errs slightly high
# and never under-states. `calls` is already in the bucket — no prompt plumbing.
# Refine as more dashboard data lands (empirical-params discipline).
# See docs/POLISH_COST_CALIBRATION_INVESTIGATION.md (Follow-up B). Only fires for
# Mistral batch buckets whose cache_read is genuinely 0 — never overrides real
# cache data (OpenAI/Gemini report it; the app already records those correctly).
_MISTRAL_BATCH_CACHED_PER_CALL_POLISH = 1_800
_MISTRAL_BATCH_CACHED_PER_CALL_TRANSLATE = 2_400


def _with_estimated_mistral_batch_cache(
    usage_by_model: dict[str, dict[str, int]], mode: str | None,
) -> dict[str, dict[str, int]]:
    """Return a shallow copy of the snapshot where Mistral batch buckets have
    an estimated cached-prefix portion moved from `prompt_tokens_batch` into
    `cache_read_input_tokens_batch`, so downstream billing charges it at the
    cache-read rate. The estimate is the per-call prefix repetition capped at
    the bucket's own prompt total (see the structural rationale above). Never
    mutates the input, never touches a bucket whose cache_read is already
    populated, and leaves non-Mistral buckets untouched.

    ONLY FOR THE MODES THE TWO CONSTANTS WERE CALIBRATED AGAINST, and that gate
    is the point rather than a detail. Both constants are named after a prompt —
    `..._TRANSLATE` and `..._POLISH` — and were measured against those prompts'
    run-stable prefix. Applied to a caller they were never fitted for they are
    not an estimate but a number: the glossary chain's shared system prompt is
    423 tokens on Pass 1a, 249 on the candidate pass and 680 on the term pass
    (median over 71 books), so 2 400 per call is 3.5-9.6x too high and on the
    top-up stage it credits the ENTIRE stage as cached. That chain prices with
    no mode at all (`glossary_batch._chain_cost_usd`), correctly — its tokens
    are all batch-routed, so it needs no legacy hint — and it is exactly the
    caller this fallback must not reach.

    The gate is safe for the paths that DO want it: a live Mistral translate or
    polish batch now arrives with a real cached figure and is skipped by the
    `cache_b > 0` test below regardless of mode, and a pre-2026-07-08 snapshot
    re-priced from a calibration record carries its own `mode` string.
    """
    if not is_batch_mode(mode):
        return usage_by_model
    per_call = (
        _MISTRAL_BATCH_CACHED_PER_CALL_POLISH
        if (mode and "polish" in mode)
        else _MISTRAL_BATCH_CACHED_PER_CALL_TRANSLATE
    )
    adjusted: dict[str, dict[str, int]] = {}
    for raw_model, bucket in usage_by_model.items():
        prompt_b = int(bucket.get("prompt_tokens_batch", 0) or 0)
        cache_b = int(bucket.get("cache_read_input_tokens_batch", 0) or 0)
        calls = int(bucket.get("calls", 0) or 0)
        if (
            prompt_b <= 0
            or cache_b > 0
            or calls <= 0
            or not normalize_model_name(raw_model).startswith("mistral")
        ):
            adjusted[raw_model] = bucket
            continue
        cached = min(prompt_b, per_call * calls)
        new_bucket = dict(bucket)
        new_bucket["prompt_tokens_batch"] = prompt_b - cached
        new_bucket["cache_read_input_tokens_batch"] = cached
        adjusted[raw_model] = new_bucket
    return adjusted


def compute_cost_usd(
    usage_by_model: dict[str, dict[str, int]],
    *,
    mode: str | None = None,
) -> float:
    """Sum cost across every model bucket and return USD.

    Batch-API tokens live in the `*_batch` bucket fields (routed at
    record time by usage_aggregator.record_batch_usage) and get
    BATCH_DISCOUNT_MULTIPLIER (0.5×). Regular fields — including the
    realtime rescue/critic calls a batch job makes — always pay full
    rate (H6: the old mode-wide discount under-reported those).

    `mode` ("batch" / "polish-batch") is kept for legacy snapshots
    recorded before batch-routing existed: when a batch-mode snapshot has
    no `*_batch` fields at all, every token in it came from the old
    mixed recording and the historical uniform discount is applied.

    Accepts the snapshot shape produced by `UsageAggregator.snapshot()`:

        {
          "<model-id>": {
            "calls": int,
            "prompt_tokens": int,
            "completion_tokens": int,
            "cache_creation_input_tokens": int,
            "cache_read_input_tokens": int,
            ...
          },
          ...
        }

    Unknown model ids contribute 0 — surfaced via a WARNING here and via
    `has_unpriced_usage()` for callers that must not display a
    $0-inclusive total. Token counts missing on a bucket are treated as
    0 — Mistral responses for instance never carry cache_*_tokens.
    """
    # Mistral batch doesn't report cached tokens; credit the auto-cached
    # prefix so cost isn't ~2.6x over-stated (see _with_estimated_mistral_batch_cache).
    usage_by_model = _with_estimated_mistral_batch_cache(usage_by_model, mode)
    # Long-context tokens are pre-routed at record time (see usage_aggregator.py).
    legacy_uniform_discount = (
        is_batch_mode(mode) and not _has_batch_routed_tokens(usage_by_model)
    )
    total_usd = 0.0
    for raw_model, bucket in usage_by_model.items():
        canonical = normalize_model_name(raw_model)
        pricing = resolve_pricing(canonical) or PRICING["unknown"]
        if canonical == "unknown" and any(
            int(bucket.get(k, 0) or 0) for k in bucket if k != "calls"
        ):
            logger.warning(
                "compute_cost_usd: model %r has no pricing entry — its "
                "tokens contribute $0 to the total. Add an alias in "
                "app/pricing.py (or surface via has_unpriced_usage).",
                raw_model,
            )
        realtime_usd = _bucket_cost_usd(bucket, pricing)
        batch_usd = _bucket_cost_usd(bucket, pricing, "_batch")
        # DeepSeek tokens recorded outside a peak window. Routed at record time
        # by usage_aggregator (the same place batch and long-context are routed)
        # because a book takes 20-100 minutes against 3-4 hour windows and can
        # straddle one — reading the clock HERE instead would re-price every
        # accumulated token at whatever window the live "Cost so far" refresh
        # happens to land in. Empty for every other provider, and empty for
        # DeepSeek before DEEPSEEK_REPRICED_AT.
        offpeak_usd = _bucket_cost_usd(bucket, pricing, "_offpeak")
        if legacy_uniform_discount:
            # Pre-batch-routing snapshots predate off-peak routing too, so
            # offpeak_usd is 0 here by construction; added for the invariant,
            # not because it can fire.
            total_usd += (
                realtime_usd + batch_usd + offpeak_usd
            ) * BATCH_DISCOUNT_MULTIPLIER
        else:
            total_usd += (
                realtime_usd
                + batch_usd * BATCH_DISCOUNT_MULTIPLIER
                + offpeak_usd * DEEPSEEK_OFF_PEAK_MULTIPLIER
            )
    return total_usd


def compute_cache_savings_usd(
    usage_by_model: dict[str, dict[str, int]],
    *,
    mode: str | None = None,
) -> float:
    """Net USD saved by prompt-caching, summed across every model bucket.

    Anthropic 1h cache (what Epyx uses): every cache_read pays 0.10× input
    instead of 1.00×, saving (input − cache_read) per Mtok. Cache_creation
    pays 2.00× input (1h TTL), so every cache-write costs an extra
    (cache_write_1h − input) per Mtok vs "no caching at all".

    Net savings is therefore:
        cache_read    × (input_rate − cache_read_rate)       # always ≥ 0
      + cache_creation × (input_rate − cache_write_1h_rate)  # ≤ 0 for Anthropic

    In batch mode (mode in {"batch", "polish-batch"}) all rates are halved
    (BATCH_DISCOUNT_MULTIPLIER), so both terms halve.
    Result can be negative if a job paid for cache writes but never read
    them back (e.g., a one-shot batch). The colophon caller renders the
    parenthetical "($X.XX saved)" only when the net is meaningfully
    positive — see `_render_cost_section` in app/colophon.py.

    Mistral auto-caches with cache_read at 10% of input — the read-savings
    term contributes here too. Mistral has no cache_creation field
    (auto-cache is silent), so the write-overhead term is zero in practice.

    Same batch-routing split as compute_cost_usd: `*_batch` cache fields
    get the batch discount, regular fields pay full rate, with the
    uniform-discount fallback for legacy snapshots.
    """
    # Mirror compute_cost_usd: credit Mistral's unreported batch cache so the
    # "saved" line is consistent with the corrected cost.
    usage_by_model = _with_estimated_mistral_batch_cache(usage_by_model, mode)
    legacy_uniform_discount = (
        is_batch_mode(mode) and not _has_batch_routed_tokens(usage_by_model)
    )
    total_usd = 0.0
    for raw_model, bucket in usage_by_model.items():
        canonical = normalize_model_name(raw_model)
        pricing = resolve_pricing(canonical) or PRICING["unknown"]
        # Per-Mtok deltas vs "everything is normal input".
        read_savings_per_mtok = pricing.input_per_mtok - pricing.cache_read_per_mtok
        write_overhead_per_mtok = pricing.input_per_mtok - pricing.cache_write_1h_per_mtok

        def _savings(suffix: str) -> float:
            cache_w = int(bucket.get(f"cache_creation_input_tokens{suffix}", 0) or 0)
            cache_r = int(bucket.get(f"cache_read_input_tokens{suffix}", 0) or 0)
            return (
                cache_r * read_savings_per_mtok
                + cache_w * write_overhead_per_mtok
            ) / 1_000_000.0

        realtime_usd = _savings("")
        batch_usd = _savings("_batch")
        # Off-peak cache reads saved half as many dollars as peak ones, because
        # both sides of the delta halve. Same multiplier as the cost side.
        offpeak_usd = _savings("_offpeak")
        if legacy_uniform_discount:
            total_usd += (
                realtime_usd + batch_usd + offpeak_usd
            ) * BATCH_DISCOUNT_MULTIPLIER
        else:
            total_usd += (
                realtime_usd
                + batch_usd * BATCH_DISCOUNT_MULTIPLIER
                + offpeak_usd * DEEPSEEK_OFF_PEAK_MULTIPLIER
            )
    return total_usd
