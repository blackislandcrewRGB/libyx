"""Hidden reasoning tokens survive from the provider to production_summary.json.

Before this, a finished run kept no record of what its thinking cost. The
realtime path printed it per call to the sidecar log
(`translator._log_reasoning_burn`) and the batch fetchers dropped it on the
floor, so the only way to answer "did the raised reasoning level actually land"
was to grep a log that rotates — which is literally what measuring D-385 §5 took.

The counter is OBSERVABILITY ONLY. It is a SUBSET of completion_tokens: every
provider here bills thinking at the output rate and already counts it inside the
completion total. The first test below is the one that matters — adding it to any
cost sum would double-bill the same tokens.

Run with: pytest tests/test_reasoning_tokens_recorded.py -v
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.usage_aggregator import (
    UsageAggregator,
    UsageRecord,
    merge_usage_snapshots,
    record_batch_usage,
    set_current_aggregator,
)


# ── the invariant: never priced ──────────────────────────────────────────────


def test_reasoning_tokens_are_never_priced() -> None:
    """Two identical buckets, one carrying reasoning_tokens, must cost the same.

    If this ever fails, thinking is being billed twice: once inside
    completion_tokens where the provider put it, and once again on its own.
    """
    from app.pricing import compute_cost_usd

    plain = {"gpt-5.6-terra": {
        "calls": 1, "prompt_tokens": 10_000, "completion_tokens": 8_000,
    }}
    with_reasoning = {"gpt-5.6-terra": {
        "calls": 1, "prompt_tokens": 10_000, "completion_tokens": 8_000,
        "reasoning_tokens": 6_777,
    }}
    assert compute_cost_usd(plain) == compute_cost_usd(with_reasoning)
    assert compute_cost_usd(plain) > 0, "fixture must use a priced model"


def test_the_field_is_not_split_into_a_batch_twin() -> None:
    """The priced fields have `_batch` twins so the discount lands on exactly the
    right tokens. This one must NOT — a second bucket would only invite someone
    to add the two together."""
    from app.usage_aggregator import _USAGE_BUCKET_KEYS

    assert "reasoning_tokens" in _USAGE_BUCKET_KEYS
    assert "reasoning_tokens_batch" not in _USAGE_BUCKET_KEYS


# ── realtime path ────────────────────────────────────────────────────────────


def _usage(prompt: int, completion: int, reasoning: int | None) -> SimpleNamespace:
    ctd = SimpleNamespace(reasoning_tokens=reasoning) if reasoning is not None else None
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        completion_tokens_details=ctd,
    )


def test_from_response_reads_reasoning_tokens() -> None:
    rec = UsageRecord.from_response(
        SimpleNamespace(model="deepseek/deepseek-v4-pro",
                        usage=_usage(7_000, 9_734, 6_777))
    )
    assert rec is not None
    assert rec.reasoning_tokens == 6_777
    # And it is NOT removed from the completion total it lives inside.
    assert rec.completion_tokens == 9_734


def test_a_model_that_does_not_reason_records_zero() -> None:
    rec = UsageRecord.from_response(
        SimpleNamespace(model="gpt-4.1", usage=_usage(500, 200, None))
    )
    assert rec is not None
    assert rec.reasoning_tokens == 0


# ── batch path ───────────────────────────────────────────────────────────────


@pytest.fixture
def agg():
    a = UsageAggregator()
    token = set_current_aggregator(a)
    yield a
    try:
        set_current_aggregator(None)
    except Exception:
        pass
    del token


def test_record_batch_usage_reads_the_flat_shape(agg) -> None:
    """What _fetch_openai and _fetch_gemini now emit."""
    record_batch_usage("gpt-5.6-terra", {
        "prompt_tokens": 7_066, "completion_tokens": 3_691,
        "cached_tokens": 0, "reasoning_tokens": 2_100,
    })
    assert agg.by_model["gpt-5.6-terra"]["reasoning_tokens"] == 2_100


def test_record_batch_usage_reads_the_nested_shape(agg) -> None:
    """What _extract_mistral_usage's `dict(usage)` pass-through can still carry.

    The flatten there makes this belt-and-braces, and that is deliberate: a
    nested field arriving intact and unread is exactly how cached_tokens went
    unbilled for a month (D-174).
    """
    record_batch_usage("mistral-large-latest", {
        "prompt_tokens": 1_000, "completion_tokens": 900,
        "completion_tokens_details": {"reasoning_tokens": 450},
    })
    assert agg.by_model["mistral-large-latest"]["reasoning_tokens"] == 450


def test_a_bucket_from_an_older_snapshot_does_not_crash(agg) -> None:
    """A resumed job's state mirror was written before this field existed. A
    KeyError there would take down a run over a diagnostic counter."""
    agg.by_model["gpt-5.6-terra"] = {
        "calls": 3, "prompt_tokens": 100, "completion_tokens": 50,
        "cached_tokens": 0, "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0, "prompt_tokens_long": 0,
        "completion_tokens_long": 0, "prompt_tokens_batch": 0,
        "completion_tokens_batch": 0, "cache_creation_input_tokens_batch": 0,
        "cache_read_input_tokens_batch": 0, "prompt_tokens_long_batch": 0,
        "completion_tokens_long_batch": 0,
    }  # note: no reasoning_tokens
    record_batch_usage("gpt-5.6-terra", {
        "prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 4,
    })
    assert agg.by_model["gpt-5.6-terra"]["reasoning_tokens"] == 4


def test_merging_snapshots_carries_the_field() -> None:
    """submit→finalize crosses a process boundary through merged snapshots; a
    field missing from that list is silently dropped there."""
    merged = merge_usage_snapshots(
        {"m": {"completion_tokens": 10, "reasoning_tokens": 6}},
        {"m": {"completion_tokens": 20, "reasoning_tokens": 9}},
        {"m": {"completion_tokens": 5}},  # older snapshot, no such key
    )
    assert merged["m"]["reasoning_tokens"] == 15
    assert merged["m"]["completion_tokens"] == 35


# ── the fetchers ─────────────────────────────────────────────────────────────


def test_openai_batch_keeps_reasoning_tokens() -> None:
    """The exact shape an OpenAI batch output line carries."""
    from app import batch_providers as bp
    import inspect

    src = inspect.getsource(bp._fetch_openai)
    assert '"reasoning_tokens": int(ctd.get("reasoning_tokens") or 0)' in src, (
        "the OpenAI fetcher must flatten completion_tokens_details"
    )


def test_gemini_batch_keeps_its_thought_tokens() -> None:
    """Gemini names it thoughts_token_count and Libyx already sums it INTO
    completion_tokens (it bills at the output rate). Keeping it separately must
    not change that sum."""
    from app import batch_providers as bp
    import inspect

    src = inspect.getsource(bp._fetch_gemini)
    assert '"reasoning_tokens": int(' in src
    assert 'getattr(um, "thoughts_token_count", None) or 0' in src
    # The summing into completion_tokens is still there — this is additive.
    assert 'getattr(um, "thoughts_token_count", None) or 0' in src
    assert "candidates_token_count" in src


def test_mistral_batch_flattens_reasoning_like_it_flattens_cached() -> None:
    from app.batch_providers import _extract_mistral_usage

    got = _extract_mistral_usage({"response": {"body": {
        "model": "mistral-large-latest",
        "usage": {
            "prompt_tokens": 100, "completion_tokens": 80,
            "completion_tokens_details": {"reasoning_tokens": 30},
        },
    }}})
    assert got is not None
    model, usage = got
    assert model == "mistral-large-latest"
    assert usage["reasoning_tokens"] == 30
    # The nested block is passed through untouched, as before.
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 30}


def test_anthropic_batch_has_nothing_to_extract() -> None:
    """Anthropic does not itemise thinking in its usage block — extended-thinking
    output is simply part of output_tokens. The 0 is its shape, not an omission,
    and the comment must say so or the next reader 'fixes' it."""
    from app import batch_providers as bp
    import inspect

    src = inspect.getsource(bp._fetch_anthropic)
    assert "does not itemise thinking" in src
