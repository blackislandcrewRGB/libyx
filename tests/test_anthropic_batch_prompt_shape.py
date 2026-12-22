"""U2 regression: Anthropic batch usage must reach the pricing layer in the
same shape the realtime path does.

`_bucket_cost_usd` has exactly one rule — `prompt_tokens` INCLUDES
cache_creation and EXCLUDES cache_read, so the input term is
`(prompt − cache_creation) × input_rate`. The realtime path satisfies it
because litellm folds both cache fields into prompt_tokens
(`litellm/llms/anthropic/chat/transformation.py:2093-2099`). The batch path did
not: `_fetch_anthropic` copies the raw Messages-API block through
(`app/batch_providers.py:1418-1430`), where `input_tokens` EXCLUDES both cache
fields. The subtraction therefore removed tokens that were never in prompt.

Measured over this machine's library before the fix: 8 Anthropic-batch buckets
under-billed by $1.10 in total, and on the two cache-heaviest jobs
(`f51e69c2`: prompt 363 173 vs cache_creation 606 800; `d0ab4eea`: 320 988 vs
401 846) the input term came out NEGATIVE.

The mock dicts here are the literal shapes the fetchers build — Anthropic's
keyed `input_tokens`/`output_tokens`, everyone else's `prompt_tokens`/
`completion_tokens`. That key difference is what the fix keys on, so a test
that "helpfully" renames them would silently stop testing anything.
"""

from __future__ import annotations

import pytest

from app.pricing import PRICING, compute_cost_usd
from app.usage_aggregator import (
    UsageAggregator,
    record_batch_usage,
    set_current_aggregator,
)


def _record(model: str, usage: dict) -> dict:
    agg = UsageAggregator()
    set_current_aggregator(agg)
    try:
        record_batch_usage(model, usage)
    finally:
        set_current_aggregator(None)
    return agg.snapshot()


# ── 1. The shape ─────────────────────────────────────────────────────────


def test_anthropic_batch_cache_creation_folded_into_prompt() -> None:
    """Raw Messages-API shape in → the pipeline's inclusive shape out.

    Fails against pre-fix code: prompt_tokens_batch came back 2000.
    """
    snap = _record("claude-sonnet-4-6", {
        "input_tokens": 2000,               # excludes both cache fields
        "output_tokens": 1000,
        "cache_creation_input_tokens": 4000,
        "cache_read_input_tokens": 0,
    })
    b = snap["claude-sonnet-4-6"]
    assert b["prompt_tokens_batch"] == 6000            # 2000 + 4000 folded in
    assert b["cache_creation_input_tokens_batch"] == 4000
    # The invariant _bucket_cost_usd relies on, stated directly.
    assert (b["prompt_tokens_batch"]
            - b["cache_creation_input_tokens_batch"]) == 2000


def test_anthropic_batch_input_term_never_goes_negative() -> None:
    """The library's own failure case: a batch where the cached prefix is
    larger than the fresh input (`d0ab4eea`, 116 calls, sonnet-4-6). Pre-fix
    `(prompt − cache_creation)` was −697 per call.
    """
    snap = _record("claude-sonnet-4-6", {
        "input_tokens": 2767,
        "output_tokens": 1000,
        "cache_creation_input_tokens": 3464,
    })
    b = snap["claude-sonnet-4-6"]
    assert b["prompt_tokens_batch"] >= b["cache_creation_input_tokens_batch"]


def test_anthropic_batch_without_cache_fields_is_unchanged() -> None:
    """No cache_creation → nothing to fold. Guards against the fix widening
    into a general +something."""
    snap = _record("claude-sonnet-4-6", {
        "input_tokens": 5000, "output_tokens": 3000,
    })
    assert snap["claude-sonnet-4-6"]["prompt_tokens_batch"] == 5000


# ── 2. The money ─────────────────────────────────────────────────────────


def test_anthropic_batch_cost_charges_every_input_token_once() -> None:
    """Fails against pre-fix code: $0.016500 instead of $0.022500."""
    snap = _record("claude-sonnet-4-6", {
        "input_tokens": 2000,
        "output_tokens": 1000,
        "cache_creation_input_tokens": 4000,
    })
    p = PRICING["claude-sonnet-4-6"]
    honest = (2000 * p.input_per_mtok
              + 1000 * p.output_per_mtok
              + 4000 * p.cache_write_1h_per_mtok) / 1_000_000 * 0.5
    assert compute_cost_usd(snap, mode="batch") == pytest.approx(honest)


# ── 3. The other three providers must not move ───────────────────────────


@pytest.mark.parametrize("model,usage,expect_prompt,expect_cache_read", [
    # _fetch_openai: prompt_tokens INCLUSIVE, cached_tokens itemised separately.
    ("gpt-4.1",
     {"prompt_tokens": 3000, "completion_tokens": 500, "cached_tokens": 2560},
     440, 2560),
    # _fetch_mistral: same shape after the cached-token flatten.
    ("mistral-large-latest",
     {"prompt_tokens": 5000, "completion_tokens": 900, "cached_tokens": 4000},
     1000, 4000),
    # _fetch_gemini: already split by our own code — arrives DISJOINT, and must
    # not be folded, promoted or subtracted a second time.
    ("gemini/gemini-3.6-flash",
     {"prompt_tokens": 1200, "completion_tokens": 300,
      "cache_read_input_tokens": 8000},
     1200, 8000),
])
def test_non_anthropic_batch_shapes_unchanged(
    model: str, usage: dict, expect_prompt: int, expect_cache_read: int,
) -> None:
    b = _record(model, usage)[model]
    assert b["prompt_tokens_batch"] == expect_prompt
    assert b["cache_read_input_tokens_batch"] == expect_cache_read


def test_anthropic_realtime_shaped_batch_dict_is_not_double_folded() -> None:
    """The fold keys on the KEY NAME, not on arithmetic: only _fetch_anthropic
    sends `input_tokens`. A dict that already speaks the inclusive
    `prompt_tokens` convention must be taken at face value — otherwise a future
    fetcher rewrite would silently double-count the cached prefix.
    """
    snap = _record("claude-sonnet-4-6", {
        "prompt_tokens": 6000,              # already inclusive
        "completion_tokens": 1000,
        "cache_creation_input_tokens": 4000,
    })
    assert snap["claude-sonnet-4-6"]["prompt_tokens_batch"] == 6000
