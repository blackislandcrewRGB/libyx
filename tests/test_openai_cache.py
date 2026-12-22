"""Tests for OpenAI prompt-caching support (Fas B).

Covers:
  1. _is_openai_model — model name detection.
  2. _cache_min_chars — OpenAI threshold returned, Anthropic unchanged,
     Mistral/Gemini still return None.
  3. _pad_system_prompt_for_cache — OpenAI system prompt padded ≥4200 chars
     (≥1024 token estimate), realtime path already calls this function so
     no translator-path test needed beyond the pad function itself.
  4. UsageRecord.from_response — cached_tokens extracted from
     prompt_tokens_details; absent field defaults to 0 (defensive).
  5. UsageAggregator.record — cached_tokens summed in bucket.
  6. record_batch_usage — cached_tokens picked up from usage_dict.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.llm_cache import (
    _cache_min_chars,
    _is_openai_model,
    _pad_system_prompt_for_cache,
)
from app.usage_aggregator import (
    UsageAggregator,
    UsageRecord,
    record_batch_usage,
    set_current_aggregator,
)


# ── 1. _is_openai_model ──────────────────────────────────────────────────

@pytest.mark.parametrize("model,expected", [
    ("gpt-4.1", True),
    ("gpt-4.1-mini", True),
    ("gpt-4o", True),
    ("GPT-4.1", True),           # case-insensitive
    ("openai/gpt-4.1", True),    # prefixed form
    ("o3", True),                # reasoning model
    ("o1-mini", True),
    ("o4-mini", True),
    ("claude-sonnet-4-6", False),
    ("mistral-large-latest", False),
    ("gemini-2.5-pro", False),
    ("", False),
])
def test_is_openai_model(model: str, expected: bool) -> None:
    assert _is_openai_model(model) is expected


# ── 2. _cache_min_chars ──────────────────────────────────────────────────

def test_cache_min_chars_openai_returns_4200() -> None:
    assert _cache_min_chars("gpt-4.1") == 4200
    assert _cache_min_chars("gpt-4o") == 4200
    assert _cache_min_chars("o3") == 4200


def test_cache_min_chars_anthropic_unchanged() -> None:
    assert _cache_min_chars("claude-sonnet-4-6") == 8200
    assert _cache_min_chars("claude-haiku-4-5-20251001") == 16400
    assert _cache_min_chars("claude-opus-4-7") == 16400
    assert _cache_min_chars("claude-opus-4") == 4200  # older → default


def test_cache_min_chars_other_providers_return_none() -> None:
    assert _cache_min_chars("mistral-large-latest") is None
    assert _cache_min_chars("") is None


# ── 3. _pad_system_prompt_for_cache ──────────────────────────────────────

_SHORT_PROMPT = "Translate the following text to Swedish."  # ~40 chars, ~10 tokens


def test_openai_realtime_prompt_padded_above_threshold() -> None:
    """After padding, the system prompt must be ≥4200 chars (≥1024 token estimate)
    so OpenAI's auto-cache engages on the second request with the same prefix.
    """
    padded = _pad_system_prompt_for_cache(_SHORT_PROMPT, "gpt-4.1")
    assert isinstance(padded, str)
    assert len(padded) >= 4200, f"Expected ≥4200 chars, got {len(padded)}"


def test_openai_prompt_already_above_threshold_not_doubled() -> None:
    long_prompt = "x" * 5000
    padded = _pad_system_prompt_for_cache(long_prompt, "gpt-4.1")
    assert padded == long_prompt  # already clears threshold — no extra append


def test_non_openai_prompt_not_padded_by_openai_path() -> None:
    """Mistral prompts must not be padded (returns unchanged)."""
    original = _SHORT_PROMPT
    assert _pad_system_prompt_for_cache(original, "mistral-large-latest") == original


def test_anthropic_prompt_still_padded() -> None:
    """Existing Anthropic path must still work after the refactor."""
    padded = _pad_system_prompt_for_cache(_SHORT_PROMPT, "claude-sonnet-4-6")
    assert len(padded) >= 8200


# ── 4. UsageRecord.from_response — cached_tokens extraction ─────────────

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


def test_from_response_extracts_cached_tokens() -> None:
    """OpenAI: after normalization, cached_tokens is promoted to
    cache_read_input_tokens and subtracted from prompt_tokens so
    compute_cost_usd applies the discounted rate automatically.
    Token-conservation invariant: 208 + 1792 == 2000 (original prompt_tokens).
    """
    resp = _MockResponse(
        model="gpt-4.1",
        usage=_MockUsage(
            prompt_tokens=2000,
            completion_tokens=300,
            prompt_tokens_details=_MockTokensDetails(cached_tokens=1792),
        ),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    # Post-normalization shape (Anthropic-compatible):
    assert rec.cache_read_input_tokens == 1792  # promoted from cached_tokens
    assert rec.prompt_tokens == 208              # 2000 - 1792 (uncached only)
    assert rec.cached_tokens == 0               # consumed by normalization
    # Token conservation: uncached + cached == original prompt_tokens
    assert rec.prompt_tokens + rec.cache_read_input_tokens == 2000


def test_from_response_missing_prompt_tokens_details_defaults_to_zero() -> None:
    resp = _MockResponse(
        model="gpt-4.1",
        usage=_MockUsage(prompt_tokens=500, completion_tokens=100),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.cached_tokens == 0


def test_from_response_none_prompt_tokens_details_defaults_to_zero() -> None:
    resp = _MockResponse(
        model="gpt-4.1",
        usage=_MockUsage(
            prompt_tokens=500,
            prompt_tokens_details=None,
        ),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.cached_tokens == 0


def test_from_response_cached_tokens_zero_value() -> None:
    resp = _MockResponse(
        model="gpt-4.1",
        usage=_MockUsage(
            prompt_tokens=500,
            prompt_tokens_details=_MockTokensDetails(cached_tokens=0),
        ),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.cached_tokens == 0


# ── 5. UsageAggregator.record — cached_tokens in bucket ─────────────────

def test_aggregator_sums_cached_tokens() -> None:
    agg = UsageAggregator()
    agg.record(UsageRecord(model="gpt-4.1", prompt_tokens=2000, cached_tokens=1792))
    agg.record(UsageRecord(model="gpt-4.1", prompt_tokens=2000, cached_tokens=1792))
    snap = agg.snapshot()
    assert snap["gpt-4.1"]["cached_tokens"] == 3584
    assert snap["gpt-4.1"]["calls"] == 2


def test_aggregator_cached_tokens_zero_for_anthropic_rows() -> None:
    """Anthropic records carry no cached_tokens — bucket must start at 0."""
    agg = UsageAggregator()
    agg.record(UsageRecord(
        model="claude-sonnet-4-6",
        prompt_tokens=1000, completion_tokens=500,
        cache_creation_input_tokens=8000, cache_read_input_tokens=0,
    ))
    snap = agg.snapshot()
    assert snap["claude-sonnet-4-6"]["cached_tokens"] == 0


# ── 6. record_batch_usage — cached_tokens from usage_dict ────────────────

def test_record_batch_usage_picks_up_cached_tokens() -> None:
    """OpenAI batch path: cached_tokens is normalized into cache_read_input_tokens
    and prompt_tokens is reduced by the same amount. Token-conservation holds.
    """
    agg = UsageAggregator()
    set_current_aggregator(agg)
    try:
        record_batch_usage("gpt-4.1", {
            "prompt_tokens": 3000,
            "completion_tokens": 400,
            "cached_tokens": 2560,
        })
        snap = agg.snapshot()
        # Post-normalization shape — batch usage lands in *_batch (H6):
        assert snap["gpt-4.1"]["cache_read_input_tokens_batch"] == 2560  # promoted
        assert snap["gpt-4.1"]["prompt_tokens_batch"] == 440              # 3000 - 2560
        assert snap["gpt-4.1"]["cached_tokens"] == 0                      # consumed
        # Token conservation:
        assert (snap["gpt-4.1"]["prompt_tokens_batch"]
                + snap["gpt-4.1"]["cache_read_input_tokens_batch"]) == 3000
    finally:
        set_current_aggregator(None)


def test_record_batch_usage_missing_cached_tokens_defaults_to_zero() -> None:
    agg = UsageAggregator()
    set_current_aggregator(agg)
    try:
        record_batch_usage("gpt-4.1", {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            # no "cached_tokens" key — older response shape or no cache hit
        })
        snap = agg.snapshot()
        assert snap["gpt-4.1"]["cached_tokens"] == 0
        assert snap["gpt-4.1"]["cache_read_input_tokens_batch"] == 0  # no hit → no promotion
        assert snap["gpt-4.1"]["prompt_tokens_batch"] == 1000         # unchanged
    finally:
        set_current_aggregator(None)


# ── New tests: normalization shape + guard + Anthropic unaffected ────────────


def test_openai_cache_normalizes_into_anthropic_shape() -> None:
    """Full aggregator roundtrip via from_response: after record(), the bucket
    has Anthropic-compatible shape — prompt_tokens is uncached-only and
    cache_read_input_tokens holds the cached portion. Token conservation holds.
    """
    agg = UsageAggregator()

    resp = _MockResponse(
        model="gpt-4.1",
        usage=_MockUsage(
            prompt_tokens=2000,
            completion_tokens=500,
            prompt_tokens_details=_MockTokensDetails(cached_tokens=1792),
        ),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    agg.record(rec)

    snap = agg.snapshot()["gpt-4.1"]
    assert snap["prompt_tokens"] == 208             # uncached only: 2000 - 1792
    assert snap["cache_read_input_tokens"] == 1792  # promoted
    assert snap["cached_tokens"] == 0               # consumed — not double-stored
    # Token conservation: sum equals original prompt_tokens
    assert snap["prompt_tokens"] + snap["cache_read_input_tokens"] == 2000


def test_prefilled_cache_read_field_still_gets_the_prompt_subtraction() -> None:
    """A pre-populated cache_read_input_tokens must NOT suppress the
    prompt_tokens subtraction. This test used to assert the opposite, and that
    assumption is exactly the U1 bug: litellm fills cache_read_input_tokens
    itself for Gemini while leaving prompt_tokens inclusive, so reading "field
    already set" as "already normalized" billed every cached Gemini token twice.

    Promotion (move cached_tokens into the Anthropic-shaped field) and
    subtraction (take the cached portion out of prompt_tokens) are two separate
    questions. Promotion must not overwrite an existing value; subtraction must
    still happen while the arithmetic says the prompt is still inclusive.
    """
    @dataclass
    class _MockUsageWithBothFields:
        prompt_tokens: int = 1000       # inclusive of the 800 cached
        completion_tokens: int = 200
        cache_read_input_tokens: int = 800  # already in Anthropic field
        cache_creation_input_tokens: int = 0
        prompt_tokens_details: object | None = None

    resp = _MockResponse(
        model="gpt-4.1",
        usage=_MockUsageWithBothFields(),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.cache_read_input_tokens == 800  # not overwritten
    assert rec.prompt_tokens == 200            # 1000 − 800, disjoint invariant
    assert rec.prompt_tokens + rec.cache_read_input_tokens == 1000
    assert rec.cached_tokens == 0


def test_already_disjoint_prompt_is_not_double_subtracted() -> None:
    """The subtraction guard is arithmetic: `prompt >= cache_creation +
    cache_read` can only hold while prompt still carries the cached portion.
    A caller handing us genuinely disjoint values — or a future litellm that
    stops adding them in — must be left alone.
    """
    @dataclass
    class _MockDisjointUsage:
        prompt_tokens: int = 200        # already excludes the 800 cached
        completion_tokens: int = 200
        cache_read_input_tokens: int = 800
        cache_creation_input_tokens: int = 0
        prompt_tokens_details: object | None = None

    resp = _MockResponse(model="gpt-4.1", usage=_MockDisjointUsage())
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.prompt_tokens == 200  # untouched — 200 < 0 + 800
    assert rec.cache_read_input_tokens == 800


def test_anthropic_response_unaffected_by_openai_normalization() -> None:
    """The OpenAI cached_tokens path (prompt_tokens_details) must not fire for
    Anthropic. Anthropic instead gets its OWN normalization: the pinned litellm
    builds prompt_tokens as input + cache_creation + cache_read, so cache_read
    is subtracted out (3000 − 1000 = 2000) to restore the disjoint invariant.
    cache_read_input_tokens is preserved.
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
    # OpenAI path skipped; Anthropic cache_read normalization applied.
    assert rec.prompt_tokens == 2000            # 3000 − 1000 cache_read
    assert rec.cache_read_input_tokens == 1000  # preserved
    assert rec.cache_creation_input_tokens == 500  # cache_creation stays in prompt
    assert rec.cached_tokens == 0
