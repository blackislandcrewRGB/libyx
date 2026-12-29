"""Cost-accounting fixes from the 2026-06-10 audit (H4–H7).

H4 — job_state.cost_usd was never written; _job_completion_cost_usd now
computes the job-total at every completion site.
H5 — OpenRouter ids cost-accounted as $0; the curated id is aliased and
has_unpriced_usage() lets callers omit misleading totals.
H6 — the batch discount was applied to a batch job's ENTIRE usage,
including full-price realtime rescue/critic calls; batch tokens now live
in *_batch bucket fields and only they get the discount.
H7 — dated Mistral response echoes (mistral-large-2512 etc.) normalized
to "unknown" → $0; a generic rewrite maps them to the -latest keys.
"""

from __future__ import annotations

import pytest

from app.pricing import (
    BATCH_DISCOUNT_MULTIPLIER,
    PRICING,
    compute_cache_savings_usd,
    compute_cost_usd,
    has_unpriced_usage,
    normalize_model_name,
)


# ── H7: dated Mistral ids ────────────────────────────────────────────────────


@pytest.mark.parametrize("raw,expected", [
    # Large 3 kept its own row when `latest` moved to Large 4 at another price (D-737).
    ("mistral-large-2512", "mistral/mistral-large-2512"),
    ("mistral/mistral-large-2512", "mistral/mistral-large-2512"),
    ("mistral-large-4-0", "mistral/mistral-large-latest"),
    ("mistral-small-2603", "mistral/mistral-small-latest"),
    ("mistral/mistral-small-2603", "mistral/mistral-small-latest"),
    ("mistral-medium-2508", "mistral/mistral-medium-latest"),  # pre-existing alias
    ("mistral-medium-2701", "mistral/mistral-medium-latest"),  # future date
])
def test_dated_mistral_ids_normalize_to_latest(raw, expected):
    assert normalize_model_name(raw) == expected


def test_non_mistral_dated_patterns_stay_unknown():
    assert normalize_model_name("mistral-tiny-2512") == "unknown"
    assert normalize_model_name("magistral-small-2506") == "unknown"


# ── H5: OpenRouter ───────────────────────────────────────────────────────────


def test_curated_openrouter_id_prices_as_gemini_flash():
    assert (normalize_model_name("openrouter/google/gemini-2.5-flash")
            == "gemini/gemini-2.5-flash")


def test_has_unpriced_usage_detects_unknown_bucket_with_tokens():
    usage = {
        "claude-sonnet-4-6": {"calls": 2, "prompt_tokens": 1000,
                              "completion_tokens": 500},
        "openrouter/some/custom-model": {"calls": 1, "prompt_tokens": 800,
                                         "completion_tokens": 300},
    }
    assert has_unpriced_usage(usage) is True


def test_has_unpriced_usage_ignores_empty_unknown_and_known_models():
    assert has_unpriced_usage({
        "claude-sonnet-4-6": {"calls": 2, "prompt_tokens": 1000,
                              "completion_tokens": 500},
    }) is False
    # Unknown bucket with zero tokens (e.g. a failed call) — not unpriced spend.
    assert has_unpriced_usage({
        "weird-model": {"calls": 1, "prompt_tokens": 0, "completion_tokens": 0},
    }) is False
    assert has_unpriced_usage({}) is False


# ── H6: batch discount applies only to batch-routed tokens ──────────────────


_SONNET_IN = PRICING["claude-sonnet-4-6"].input_per_mtok    # 3.00
_SONNET_OUT = PRICING["claude-sonnet-4-6"].output_per_mtok  # 15.00


def test_mixed_bucket_discounts_only_batch_tokens():
    """1M batch prompt tokens + 1M realtime prompt tokens, mode=batch:
    the realtime (rescue/critic) million pays full rate."""
    usage = {
        "claude-sonnet-4-6": {
            "calls": 10,
            "prompt_tokens": 1_000_000,        # realtime rescue/critic
            "completion_tokens": 0,
            "prompt_tokens_batch": 1_000_000,  # batch API
            "completion_tokens_batch": 0,
        },
    }
    expected = _SONNET_IN + _SONNET_IN * BATCH_DISCOUNT_MULTIPLIER
    assert compute_cost_usd(usage, mode="batch") == pytest.approx(expected)


def test_legacy_snapshot_keeps_uniform_discount():
    """Snapshots recorded before batch routing existed have no *_batch
    fields — a batch-mode compute must keep the historical uniform
    discount so old production summaries don't re-price."""
    usage = {
        "claude-sonnet-4-6": {
            "calls": 5,
            "prompt_tokens": 1_000_000,
            "completion_tokens": 1_000_000,
        },
    }
    expected = (_SONNET_IN + _SONNET_OUT) * BATCH_DISCOUNT_MULTIPLIER
    assert compute_cost_usd(usage, mode="batch") == pytest.approx(expected)


def test_realtime_mode_never_discounts():
    usage = {
        "claude-sonnet-4-6": {
            "calls": 5,
            "prompt_tokens": 1_000_000,
            "completion_tokens": 0,
        },
    }
    assert compute_cost_usd(usage, mode="standard") == pytest.approx(_SONNET_IN)


def test_batch_fields_discounted_even_without_mode():
    """Batch-routed tokens carry their own discount regardless of the
    mode label (defensive: a mislabeled snapshot can't double-charge)."""
    usage = {
        "claude-sonnet-4-6": {
            "calls": 1,
            "prompt_tokens_batch": 1_000_000,
        },
    }
    expected = _SONNET_IN * BATCH_DISCOUNT_MULTIPLIER
    assert compute_cost_usd(usage, mode=None) == pytest.approx(expected)


def test_cache_savings_split_mirrors_cost_split():
    """Cache savings: batch-routed cache reads halved, realtime full."""
    usage = {
        "claude-sonnet-4-6": {
            "calls": 2,
            "cache_read_input_tokens": 1_000_000,
            "cache_read_input_tokens_batch": 1_000_000,
        },
    }
    read_delta = (PRICING["claude-sonnet-4-6"].input_per_mtok
                  - PRICING["claude-sonnet-4-6"].cache_read_per_mtok)
    expected = read_delta + read_delta * BATCH_DISCOUNT_MULTIPLIER
    assert compute_cache_savings_usd(usage, mode="batch") == pytest.approx(expected)


# ── H4: _job_completion_cost_usd ─────────────────────────────────────────────


def _paths(tmp_path):
    from app.storage import BookPaths
    return BookPaths(epub_id="cost-test", root=tmp_path)


def test_job_completion_cost_basic(tmp_path):
    from app import jobs
    stats = {
        "cost_usd": 1.50,
        "usage_by_model": {"claude-sonnet-4-6": {"calls": 1,
                                                 "prompt_tokens": 100}},
    }
    assert jobs._job_completion_cost_usd(
        stats, _paths(tmp_path), include_glossary=False,
    ) == pytest.approx(1.50)


def test_job_completion_cost_adds_glossary_and_prior(tmp_path, monkeypatch):
    from app import jobs
    monkeypatch.setattr(
        jobs, "_glossary_calibration_totals",
        lambda paths: {"total_cost_usd": 0.25, "cache_savings_usd": 0.0,
                       "usage_by_model_full": {}},
    )
    stats = {
        "cost_usd": 1.00,
        "usage_by_model": {"claude-sonnet-4-6": {"calls": 1,
                                                 "prompt_tokens": 100}},
    }
    total = jobs._job_completion_cost_usd(
        stats, _paths(tmp_path), include_glossary=True, prior_cost_usd=0.50,
    )
    assert total == pytest.approx(1.75)  # 1.00 + 0.25 glossary + 0.50 prior


def test_job_completion_cost_none_when_unpriced(tmp_path):
    """A $0-inclusive total misleads — unpriced usage yields None so the
    UI omits the Cost line entirely (H5)."""
    from app import jobs
    stats = {
        "cost_usd": 1.00,
        "usage_by_model": {
            "openrouter/custom/thing": {"calls": 3, "prompt_tokens": 5000,
                                        "completion_tokens": 2000},
        },
    }
    assert jobs._job_completion_cost_usd(
        stats, _paths(tmp_path), include_glossary=True,
    ) is None


# ── Anthropic cache_read double-count regression (2026-07-01) ────────────────
#
# The pinned litellm builds Anthropic prompt_tokens as
#   input_tokens + cache_creation + cache_read
# (litellm/llms/anthropic/chat/transformation.py). from_response now subtracts
# cache_read so the disjoint invariant holds; without it, cache_read was billed
# at full input rate AND the cache-read rate — over-stating a cache-heavy polish
# run ~60% and inflating the full-book estimate. Reproduces the observed
# 5138-word chapter numbers.


def test_anthropic_inclusive_prompt_tokens_not_double_counted():
    from dataclasses import dataclass
    from app.usage_aggregator import UsageRecord

    @dataclass
    class _Usage:
        # litellm-shaped: prompt_tokens INCLUDES cache_creation + cache_read
        prompt_tokens: int = 21523        # = 3067 uncached + 18456 cache_read
        completion_tokens: int = 3000
        cache_read_input_tokens: int = 18456
        cache_creation_input_tokens: int = 0
        prompt_tokens_details: object | None = None

    @dataclass
    class _Resp:
        model: str = "claude-opus-4-8"
        usage: object = None

    rec = UsageRecord.from_response(_Resp(usage=_Usage()))
    assert rec is not None
    # cache_read stripped out of prompt_tokens (disjoint invariant restored).
    assert rec.prompt_tokens == 21523 - 18456    # 3067 truly-uncached
    assert rec.cache_read_input_tokens == 18456

    bucket = {
        "prompt_tokens": rec.prompt_tokens,
        "completion_tokens": rec.completion_tokens,
        "cache_creation_input_tokens": rec.cache_creation_input_tokens,
        "cache_read_input_tokens": rec.cache_read_input_tokens,
    }
    cost = compute_cost_usd({"claude-opus-4-8": bucket})
    # opus 4.8: input $5/M, output $25/M, cache_read $0.50/M
    expected = (3067 * 5 + 3000 * 25 + 18456 * 0.5) / 1e6
    assert cost == pytest.approx(expected, rel=1e-6)
    # The pre-fix bug would have billed the 18456 cache_read at $5/M too:
    buggy = (21523 * 5 + 3000 * 25 + 18456 * 0.5) / 1e6
    assert cost < buggy  # regression guard
