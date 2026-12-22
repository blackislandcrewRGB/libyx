"""Tests for is_batch_mode() and the batch discount in compute_cost_usd.

Regression for J-H01-adjacent: polish_book_batch_job stores mode="polish-batch"
but pricing.py previously only discounted when mode=="batch", so polish-batch
jobs showed 2× actual cost in the colophon.
"""
from __future__ import annotations

import pytest

from app.pricing import (
    BATCH_DISCOUNT_MULTIPLIER,
    compute_cache_savings_usd,
    compute_cost_usd,
    is_batch_mode,
)
from app.colophon import COLOPHON_MODE_LABELS


_OPUS_ONLY_USAGE = {
    "claude-opus-4-7": {
        "prompt_tokens": 100_000,
        "completion_tokens": 50_000,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
}


class TestIsBatchMode:
    def test_batch_is_batch(self):
        assert is_batch_mode("batch") is True

    def test_polish_batch_is_batch(self):
        assert is_batch_mode("polish-batch") is True

    def test_realtime_is_not_batch(self):
        assert is_batch_mode("standard") is False

    def test_polish_is_not_batch(self):
        assert is_batch_mode("polish") is False

    def test_none_is_not_batch(self):
        assert is_batch_mode(None) is False

    def test_empty_string_is_not_batch(self):
        assert is_batch_mode("") is False


class TestPolishBatchDiscount:
    def test_polish_batch_gets_half_rate(self):
        """compute_cost_usd(mode='polish-batch') ≈ 0.5 × compute_cost_usd(mode='polish')."""
        full = compute_cost_usd(_OPUS_ONLY_USAGE, mode="polish")
        discounted = compute_cost_usd(_OPUS_ONLY_USAGE, mode="polish-batch")
        assert abs(discounted - full * BATCH_DISCOUNT_MULTIPLIER) < 0.001

    def test_batch_and_polish_batch_give_same_cost(self):
        """'batch' and 'polish-batch' apply the same multiplier."""
        batch_cost = compute_cost_usd(_OPUS_ONLY_USAGE, mode="batch")
        polish_batch_cost = compute_cost_usd(_OPUS_ONLY_USAGE, mode="polish-batch")
        assert abs(batch_cost - polish_batch_cost) < 1e-9

    def test_cache_savings_polish_batch_discounted(self):
        usage_with_cache = {
            "claude-opus-4-7": {
                "prompt_tokens": 100_000,
                "completion_tokens": 0,
                "cache_creation_input_tokens": 10_000,
                "cache_read_input_tokens": 50_000,
            }
        }
        full = compute_cache_savings_usd(usage_with_cache, mode="polish")
        discounted = compute_cache_savings_usd(usage_with_cache, mode="polish-batch")
        assert abs(discounted - full * BATCH_DISCOUNT_MULTIPLIER) < 0.001


class TestCacheCreationNotDoubleCharged:
    """Regression for pricing bug: Anthropic includes cache_creation_input_tokens
    in usage.input_tokens, so prompt_tokens = regular_input + cache_creation.
    compute_cost_usd must not charge cache_creation at both input_rate AND
    cache_write_rate — only at cache_write_rate.
    """

    def test_cache_creation_charged_at_write_rate_only(self):
        """Sonnet 4.6: input $3.00, output $15.00, cacheWrite $6.00.
        100k regular + 50k cache_creation → prompt_tokens=150k (Anthropic shape).
        Expected: 100k×$3 + 50k×$6 + 20k×$15 = $0.30 + $0.30 + $0.30 = $0.90.
        Pre-fix bug: 150k×$3 + 50k×$6 = $0.45+$0.30 = $0.75 (input alone).
        """
        usage = {
            "claude-sonnet-4-6": {
                "prompt_tokens": 150_000,          # 100k regular + 50k cache_creation
                "completion_tokens": 20_000,
                "cache_creation_input_tokens": 50_000,
                "cache_read_input_tokens": 0,
            }
        }
        expected_usd = (
            100_000 * 3.00   # regular input only
            + 20_000 * 15.00  # output
            + 50_000 * 6.00   # cache_creation at write rate
        ) / 1_000_000
        actual = compute_cost_usd(usage)
        assert abs(actual - expected_usd) < 1e-9, (
            f"expected {expected_usd:.9f} USD, got {actual:.9f} — "
            "cache_creation may be double-charged at input+write rate"
        )

    def test_no_cache_creation_unaffected(self):
        """When cache_creation == 0 (non-Anthropic providers), the fix is a
        no-op: (prompt - 0) × input_rate == prompt × input_rate."""
        result_before_fix_equivalent = compute_cost_usd(_OPUS_ONLY_USAGE)
        # Manually compute expected with cache_w=0 → same formula either way
        from app.pricing import PRICING, normalize_model_name
        p = PRICING[normalize_model_name("claude-opus-4-7")]
        expected_usd = (100_000 * p.input_per_mtok + 50_000 * p.output_per_mtok) / 1_000_000
        assert abs(result_before_fix_equivalent - expected_usd) < 1e-9


class TestColophonLabel:
    def test_polish_batch_label_exists(self):
        assert "polish-batch" in COLOPHON_MODE_LABELS

    def test_polish_batch_label_non_empty(self):
        assert COLOPHON_MODE_LABELS["polish-batch"]

    def test_polish_batch_label_distinct_from_batch(self):
        # Should be visually distinct in the colophon
        assert COLOPHON_MODE_LABELS["polish-batch"] != COLOPHON_MODE_LABELS["batch"]
