"""Tests for Mistral prompt-caching support.

Mistral Large 3 and Small auto-cache repeated prefixes; cached tokens
are billed at 10% of the input rate (Mistral API docs:
https://docs.mistral.ai/api). Mistral reports cache hits via
`prompt_tokens_details.cached_tokens` INCLUSIVE of `prompt_tokens`
(OpenAI-style). `app/usage_aggregator.py` normalizes Mistral responses
identically to OpenAI: subtract `cached_tokens` from `prompt_tokens`
and promote into `cache_read_input_tokens` so `compute_cost_usd`
applies the 10% rate to cached tokens.

Covers:
  1. _is_mistral_model — model name detection
  2. UsageRecord.from_response — Mistral normalization shape
  3. record_batch_usage — Mistral normalization on the batch path
  4. Anthropic responses unaffected by Mistral normalization
  5. compute_cost_usd applies the cache_read discount for Mistral Large
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.llm_cache import _is_mistral_model
from app.pricing import compute_cost_usd
from app.usage_aggregator import (
    UsageAggregator,
    UsageRecord,
    record_batch_usage,
    set_current_aggregator,
)


# ── 1. _is_mistral_model ────────────────────────────────────────────────


@pytest.mark.parametrize("model,expected", [
    ("mistral-large-latest", True),
    ("mistral-small-latest", True),
    ("mistral-medium-3.5", True),
    ("Mistral-Large-Latest", True),         # case-insensitive
    ("mistral/mistral-large-latest", True),  # provider-prefixed
    ("mistral/mistral-large-2512", True),
    ("gpt-4.1", False),
    ("claude-sonnet-4-6", False),
    ("gemini-2.5-pro", False),
    ("", False),
])
def test_is_mistral_model(model: str, expected: bool) -> None:
    assert _is_mistral_model(model) is expected


# ── 2. UsageRecord.from_response — normalization shape ─────────────────


@dataclass
class _MockTokensDetails:
    cached_tokens: int


@dataclass
class _MockUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    prompt_tokens_details: object | None = None


@dataclass
class _MockResponse:
    model: str
    usage: _MockUsage


def test_from_response_mistral_normalizes_cached_tokens() -> None:
    """Mistral response: prompt_tokens=2000 with cached_tokens=1500
    must normalize to prompt_tokens=500 + cache_read_input_tokens=1500.
    Token conservation: 500 + 1500 == 2000.
    """
    resp = _MockResponse(
        model="mistral/mistral-large-latest",
        usage=_MockUsage(
            prompt_tokens=2000,
            completion_tokens=300,
            prompt_tokens_details=_MockTokensDetails(cached_tokens=1500),
        ),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.cache_read_input_tokens == 1500  # promoted from cached_tokens
    assert rec.prompt_tokens == 500              # 2000 - 1500
    assert rec.cached_tokens == 0               # consumed
    assert rec.prompt_tokens + rec.cache_read_input_tokens == 2000


# ── 3. record_batch_usage — Mistral batch path ─────────────────────────


def test_record_batch_usage_mistral_normalizes() -> None:
    """Mistral batch path uses the same normalization."""
    agg = UsageAggregator()
    set_current_aggregator(agg)
    try:
        record_batch_usage("mistral/mistral-large-latest", {
            "prompt_tokens": 5000,
            "completion_tokens": 800,
            "cached_tokens": 4000,
        })
        snap = agg.snapshot()["mistral/mistral-large-latest"]
        # Batch usage routes into the *_batch fields (H6); the cache
        # promotion applies the same way there.
        assert snap["cache_read_input_tokens_batch"] == 4000  # promoted
        assert snap["prompt_tokens_batch"] == 1000             # 5000 - 4000
        assert snap["cached_tokens"] == 0                      # consumed
        assert (snap["prompt_tokens_batch"]
                + snap["cache_read_input_tokens_batch"]) == 5000
    finally:
        set_current_aggregator(None)


# ── 4. Anthropic unaffected by Mistral normalization ─────────────────


def test_anthropic_response_unaffected_by_mistral_normalization() -> None:
    """The Mistral cached_tokens path must not fire for Anthropic. Anthropic
    gets its own cache_read normalization instead: the pinned litellm reports
    prompt_tokens INCLUSIVE of cache_read (input + cache_creation + cache_read),
    so cache_read is subtracted out (3000 − 1000 = 2000).
    """
    @dataclass
    class _MockAnthropicUsage:
        prompt_tokens: int = 3000
        completion_tokens: int = 400
        cache_read_input_tokens: int = 1000
        cache_creation_input_tokens: int = 500
        prompt_tokens_details: object | None = None

    resp = _MockResponse(
        model="claude-sonnet-4-6",
        usage=_MockAnthropicUsage(),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.prompt_tokens == 2000             # 3000 − 1000 cache_read
    assert rec.cache_read_input_tokens == 1000   # preserved


# ── 5. compute_cost_usd applies cache discount for Mistral ─────────────


def test_mistral_large_cache_hit_priced_at_10_percent() -> None:
    """Post-normalization Mistral bucket: cached portion is priced at
    cache_read_per_mtok ($0.05 = 10% of input $0.50). A 1M-token call
    with 800K cache hits should cost roughly:

      200,000 × $0.50/M = $0.10  (uncached input)
      800,000 × $0.05/M = $0.04  (cache_read at 10% rate)
      300,000 × $1.50/M = $0.45  (output)
                          ───────
                          $0.59 USD

    Without the cache discount (pre-fix): 1,000,000 × $0.50 = $0.50 just
    for input, missing the discount on the cached portion.
    """
    normalized_bucket = {
        "mistral/mistral-large-latest": {
            "prompt_tokens": 200_000,              # uncached only (post-normalization)
            "cache_read_input_tokens": 800_000,    # promoted from cached_tokens
            "completion_tokens": 300_000,
        },
    }
    expected_usd = (
        200_000 * 0.50
        + 800_000 * 0.05
        + 300_000 * 1.50
    ) / 1_000_000
    actual = compute_cost_usd(normalized_bucket)
    assert abs(actual - expected_usd) < 1e-10, (
        f"expected {expected_usd:.10f} USD, got {actual:.10f} — "
        "Mistral cache_read_per_mtok column may be wrong"
    )
