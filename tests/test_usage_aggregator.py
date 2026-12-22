"""Tests for the per-job UsageAggregator + ContextVar-based collection.

Five test cases:
  1. Aggregator buckets per-model correctly across multiple sync calls.
  2. ContextVars don't leak between concurrent asyncio tasks.
  3. Nested-await chain inside the same task preserves the binding.
  4. Batch-fetch result parsing routes usage into the same aggregator.
  5. Mixed sync + batch run aggregates both into one bucket per model.

No LLM calls. Mocked response objects mirror the litellm /
_AnthropicResponse / batch-result shapes the production code reads.
"""

import asyncio
from dataclasses import dataclass

import pytest

from app.usage_aggregator import (
    UsageAggregator,
    UsageRecord,
    current_aggregator,
    record_batch_usage,
    record_usage,
    set_current_aggregator,
)


# ── Mock response shapes ─────────────────────────────────────────────────


@dataclass
class _MockUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


@dataclass
class _MockResponse:
    """Mirrors litellm response: .model + .usage."""
    model: str
    usage: _MockUsage


# ── 1. Per-model bucketing ───────────────────────────────────────────────


def test_aggregator_buckets_per_model_correctly() -> None:
    """Two calls to the same model should sum into one bucket; calls to
    different models should land in separate buckets, each with its own
    `calls` counter and token totals.
    """
    agg = UsageAggregator()

    # Two Sonnet calls
    agg.record(UsageRecord(
        model="claude-sonnet-4-6",
        prompt_tokens=1000, completion_tokens=500,
        cache_creation_input_tokens=200, cache_read_input_tokens=0,
    ))
    agg.record(UsageRecord(
        model="claude-sonnet-4-6",
        prompt_tokens=200, completion_tokens=100,
        cache_creation_input_tokens=0, cache_read_input_tokens=950,
    ))
    # One Mistral call (no cache fields, like real Mistral responses)
    agg.record(UsageRecord(
        model="mistral-large-latest",
        prompt_tokens=4000, completion_tokens=3000,
    ))

    snap = agg.snapshot()
    assert set(snap.keys()) == {"claude-sonnet-4-6", "mistral-large-latest"}

    sonnet = snap["claude-sonnet-4-6"]
    assert sonnet["calls"] == 2
    assert sonnet["prompt_tokens"] == 1200
    assert sonnet["completion_tokens"] == 600
    assert sonnet["cache_creation_input_tokens"] == 200
    assert sonnet["cache_read_input_tokens"] == 950

    mistral = snap["mistral-large-latest"]
    assert mistral["calls"] == 1
    assert mistral["prompt_tokens"] == 4000
    assert mistral["completion_tokens"] == 3000
    assert mistral["cache_creation_input_tokens"] == 0
    assert mistral["cache_read_input_tokens"] == 0

    assert agg.total_calls == 3


# ── 2. Concurrent-task isolation (the contextvars-leakage trap) ──────────


def test_concurrent_tasks_dont_leak_aggregator() -> None:
    """Two asyncio tasks each install a separate aggregator. Whatever
    LLM calls they make must land in their own bucket — never in the
    other task's. This is exactly the scenario where naive global state
    would silently produce cross-job contamination.
    """
    async def worker_a() -> UsageAggregator:
        agg_a = UsageAggregator()
        set_current_aggregator(agg_a)
        await asyncio.sleep(0)  # yield to worker_b
        record_usage(_MockResponse(
            model="model-a",
            usage=_MockUsage(prompt_tokens=100, completion_tokens=50),
        ))
        await asyncio.sleep(0)
        record_usage(_MockResponse(
            model="model-a",
            usage=_MockUsage(prompt_tokens=200, completion_tokens=100),
        ))
        return agg_a

    async def worker_b() -> UsageAggregator:
        agg_b = UsageAggregator()
        set_current_aggregator(agg_b)
        await asyncio.sleep(0)
        record_usage(_MockResponse(
            model="model-b",
            usage=_MockUsage(prompt_tokens=999, completion_tokens=888),
        ))
        return agg_b

    async def runner() -> tuple[UsageAggregator, UsageAggregator]:
        return await asyncio.gather(worker_a(), worker_b())

    agg_a, agg_b = asyncio.run(runner())

    # Each aggregator must contain ONLY its own calls.
    assert set(agg_a.snapshot().keys()) == {"model-a"}, (
        f"agg_a leaked: {agg_a.snapshot()!r}"
    )
    assert set(agg_b.snapshot().keys()) == {"model-b"}, (
        f"agg_b leaked: {agg_b.snapshot()!r}"
    )
    assert agg_a.snapshot()["model-a"]["calls"] == 2
    assert agg_a.snapshot()["model-a"]["prompt_tokens"] == 300
    assert agg_b.snapshot()["model-b"]["calls"] == 1
    assert agg_b.snapshot()["model-b"]["prompt_tokens"] == 999


# ── 3. Nested-await chain preserves binding ──────────────────────────────


def test_nested_await_chain_inherits_aggregator() -> None:
    """Bind aggregator at the top of an async task, then descend through
    multiple awaits — every leaf await must still see the same binding.

    This guards against a future refactor that introduces
    `asyncio.create_task(deep())` instead of `await deep()`. create_task
    spawns a NEW task with its own context copy, which is a different
    isolation semantics — useful in some cases but a foot-gun if the
    refactorer didn't realise the aggregator depended on inheritance.
    """
    async def deepest() -> UsageAggregator | None:
        # Four levels of await deep — should still see the binding.
        return current_aggregator()

    async def deeper() -> UsageAggregator | None:
        await asyncio.sleep(0)
        return await deepest()

    async def shallow() -> UsageAggregator | None:
        await asyncio.sleep(0)
        return await deeper()

    async def runner() -> tuple[UsageAggregator, UsageAggregator | None]:
        agg = UsageAggregator()
        set_current_aggregator(agg)
        leaf_agg = await shallow()
        return agg, leaf_agg

    bound, leaf = asyncio.run(runner())
    assert leaf is bound, (
        "nested awaits lost ContextVar binding — a refactor likely "
        "introduced create_task() or run_in_executor() somewhere"
    )


# ── 4. Batch-fetch usage routes into aggregator ──────────────────────────


def test_record_batch_usage_routes_into_aggregator() -> None:
    """record_batch_usage takes the raw usage-dict shapes that
    Anthropic and Mistral batch APIs produce (input_tokens / output_tokens
    on Anthropic; prompt_tokens / completion_tokens on Mistral) and
    routes them into the bound aggregator.
    """
    async def runner() -> UsageAggregator:
        agg = UsageAggregator()
        set_current_aggregator(agg)

        # Anthropic-shape dict (input/output, no cache fields)
        record_batch_usage("claude-sonnet-4-6", {
            "input_tokens": 5000,
            "output_tokens": 3000,
        })
        # Mistral-shape dict (prompt/completion, also no cache fields)
        record_batch_usage("mistral-large-latest", {
            "prompt_tokens": 4000,
            "completion_tokens": 2500,
        })
        # One more Anthropic to verify same-model accumulation
        record_batch_usage("claude-sonnet-4-6", {
            "input_tokens": 1000,
            "output_tokens": 800,
        })
        return agg

    agg = asyncio.run(runner())
    snap = agg.snapshot()

    # Batch-API usage routes into the *_batch fields (H6) so
    # compute_cost_usd can discount exactly these tokens.
    assert snap["claude-sonnet-4-6"]["calls"] == 2
    assert snap["claude-sonnet-4-6"]["prompt_tokens_batch"] == 6000
    assert snap["claude-sonnet-4-6"]["completion_tokens_batch"] == 3800
    assert snap["claude-sonnet-4-6"]["prompt_tokens"] == 0
    assert snap["claude-sonnet-4-6"]["completion_tokens"] == 0
    assert snap["claude-sonnet-4-6"]["cache_creation_input_tokens_batch"] == 0
    assert snap["claude-sonnet-4-6"]["cache_read_input_tokens_batch"] == 0

    assert snap["mistral-large-latest"]["calls"] == 1
    assert snap["mistral-large-latest"]["prompt_tokens_batch"] == 4000


# ── 5. Mixed sync + batch lands in one aggregator ────────────────────────


def test_sync_and_batch_calls_share_one_aggregator() -> None:
    """A real translation run mixes batch-fetch usage (recovery is sync,
    main pass is batch) into one aggregator. Both code paths must add
    to the same per-model bucket so the colophon shows the total spend
    rather than just one half.
    """
    async def runner() -> UsageAggregator:
        agg = UsageAggregator()
        set_current_aggregator(agg)

        # Simulate a batch chapter delivered via fetch
        record_batch_usage("claude-sonnet-4-6", {
            "input_tokens": 8000, "output_tokens": 5000,
        })
        # Simulate two recovery sync calls on the same model
        for _ in range(2):
            record_usage(_MockResponse(
                model="claude-sonnet-4-6",
                usage=_MockUsage(prompt_tokens=500, completion_tokens=400),
            ))
        return agg

    agg = asyncio.run(runner())
    snap = agg.snapshot()
    bucket = snap["claude-sonnet-4-6"]
    assert bucket["calls"] == 3  # 1 batch + 2 sync
    # Same bucket, but batch and realtime tokens are tracked separately
    # (H6) — the colophon folds them back together for display, while
    # compute_cost_usd discounts only the batch portion.
    assert bucket["prompt_tokens_batch"] == 8000
    assert bucket["completion_tokens_batch"] == 5000
    assert bucket["prompt_tokens"] == 500 + 500
    assert bucket["completion_tokens"] == 400 + 400


# ── Critic-pass counters (Step 6) ────────────────────────────────────


def test_critic_counters_default_to_zero_with_pre_populated_buckets():
    """Fresh aggregator has zero counters and the per-severity issue-dict
    pre-populated to zero for every critic issue type (10 since D-139 dropped
    glossary_violation) — JSON snapshots have stable shape even on books with
    no issues."""
    agg = UsageAggregator()
    assert agg.critic_calls == 0
    assert agg.critic_skipped_too_short == 0
    assert agg.critic_failed == 0
    assert agg.critic_disabled_count == 0
    assert agg.polish_skipped_by_critic == 0
    assert agg.polish_triggered_by_critic == 0
    assert set(agg.critic_issues.keys()) == {"critical", "moderate", "minor"}
    for sev_bucket in agg.critic_issues.values():
        assert len(sev_bucket) == 10
        assert "glossary_violation" not in sev_bucket
        assert all(v == 0 for v in sev_bucket.values())


def test_record_critic_result_polish_decision_increments_counters():
    from app.critic import CriticIssue, CriticResult

    agg = UsageAggregator()
    result = CriticResult(
        issues=[
            CriticIssue(issue_type="literalism",
                        severity="critical", explanation="y"),
            CriticIssue(issue_type="awkward_prose",
                        severity="moderate", explanation="y"),
            CriticIssue(issue_type="awkward_prose",
                        severity="minor", explanation="y"),
        ],
        severity_summary={"critical": 1, "moderate": 1, "minor": 1},
        decision="polish", decision_reason="critical_1",
        critic_model="m", timestamp="t",
    )
    agg.record_critic_result(result)
    assert agg.critic_calls == 1
    assert agg.polish_triggered_by_critic == 1
    assert agg.polish_skipped_by_critic == 0
    assert agg.critic_failed == 0
    assert agg.critic_issues["critical"]["literalism"] == 1
    assert agg.critic_issues["moderate"]["awkward_prose"] == 1
    assert agg.critic_issues["minor"]["awkward_prose"] == 1
    # Other buckets stay zero
    assert agg.critic_issues["critical"]["voice_drift"] == 0


def test_record_critic_result_skip_decision_increments_skipped():
    from app.critic import CriticResult

    agg = UsageAggregator()
    result = CriticResult(
        issues=[],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="skip", decision_reason="clean",
        critic_model="m", timestamp="t",
    )
    agg.record_critic_result(result)
    assert agg.critic_calls == 1
    assert agg.polish_skipped_by_critic == 1
    assert agg.polish_triggered_by_critic == 0


def test_record_critic_result_too_short_does_not_count_as_call():
    """too_short means we never made an LLM call. critic_calls stays 0;
    critic_skipped_too_short increments instead."""
    from app.critic import CriticResult

    agg = UsageAggregator()
    result = CriticResult(
        issues=[],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="skip", decision_reason="too_short",
        critic_model="m", timestamp="t",
    )
    agg.record_critic_result(result)
    assert agg.critic_calls == 0
    assert agg.critic_skipped_too_short == 1
    assert agg.polish_skipped_by_critic == 0


def test_record_critic_result_critic_failed_counts_as_call_and_failure():
    from app.critic import CriticResult

    agg = UsageAggregator()
    result = CriticResult(
        issues=[],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="polish", decision_reason="critic_failed",
        critic_model="m", timestamp="t",
    )
    agg.record_critic_result(result)
    assert agg.critic_calls == 1
    assert agg.critic_failed == 1
    assert agg.polish_triggered_by_critic == 1


def test_record_critic_disabled_increments_only_disabled_counter():
    agg = UsageAggregator()
    agg.record_critic_disabled()
    agg.record_critic_disabled()
    assert agg.critic_disabled_count == 2
    assert agg.critic_calls == 0
    assert agg.polish_skipped_by_critic == 0


def test_critic_snapshot_returns_deep_copy():
    """Mutating the snapshot must NOT affect the aggregator state."""
    from app.critic import CriticIssue, CriticResult

    agg = UsageAggregator()
    agg.record_critic_result(CriticResult(
        issues=[CriticIssue(issue_type="literalism",
                            severity="critical", explanation="y")],
        severity_summary={"critical": 1, "moderate": 0, "minor": 0},
        decision="polish", decision_reason="critical_1",
        critic_model="m", timestamp="t",
    ))
    snap = agg.critic_snapshot()
    assert snap["critic_calls"] == 1
    snap["critic_calls"] = 999
    snap["critic_issues"]["critical"]["literalism"] = 999
    assert agg.critic_calls == 1
    assert agg.critic_issues["critical"]["literalism"] == 1


def test_record_critic_result_unknown_severity_does_not_crash(caplog):
    """Defensive: a malformed CriticResult that bypassed validation
    shouldn't crash record_critic_result."""
    from app.critic import CriticIssue, CriticResult

    agg = UsageAggregator()
    bad = CriticResult(
        issues=[CriticIssue(issue_type="literalism",
                            severity="catastrophic", explanation="y")],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="polish", decision_reason="critical_0",
        critic_model="m", timestamp="t",
    )
    with caplog.at_level("WARNING"):
        agg.record_critic_result(bad)  # must not raise
    assert agg.critic_calls == 1
    assert any("unknown severity" in rec.getMessage() for rec in caplog.records)


def test_module_level_record_critic_proxies():
    from app.critic import CriticResult
    from app.usage_aggregator import (
        record_critic_disabled,
        record_critic_result,
        set_current_aggregator,
    )

    async def runner():
        agg = UsageAggregator()
        set_current_aggregator(agg)
        record_critic_disabled()
        record_critic_result(CriticResult(
            issues=[],
            severity_summary={"critical": 0, "moderate": 0, "minor": 0},
            decision="skip", decision_reason="clean",
            critic_model="m", timestamp="t",
        ))
        return agg

    agg = asyncio.run(runner())
    assert agg.critic_disabled_count == 1
    assert agg.critic_calls == 1
    assert agg.polish_skipped_by_critic == 1


# ── Long-context routing ─────────────────────────────────────────────────────


def _gemini_response(prompt_tokens: int, completion_tokens: int) -> _MockResponse:
    return _MockResponse(
        model="gemini/gemini-2.5-pro",
        usage=_MockUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def test_from_response_routes_long_context_above_threshold() -> None:
    """Gemini Pro with prompt_tokens > 200K: entire count moves to *_long fields."""
    rec = UsageRecord.from_response(_gemini_response(250_000, 8_000))
    assert rec is not None
    assert rec.prompt_tokens == 0
    assert rec.completion_tokens == 0
    assert rec.prompt_tokens_long == 250_000
    assert rec.completion_tokens_long == 8_000


def test_from_response_does_not_route_below_threshold() -> None:
    """Gemini Pro with prompt_tokens <= 200K: stays in standard fields."""
    rec = UsageRecord.from_response(_gemini_response(150_000, 5_000))
    assert rec is not None
    assert rec.prompt_tokens == 150_000
    assert rec.completion_tokens == 5_000
    assert rec.prompt_tokens_long == 0
    assert rec.completion_tokens_long == 0


def test_from_response_does_not_route_at_exact_threshold() -> None:
    """prompt_tokens == 200_000 (not greater than) → no surcharge."""
    rec = UsageRecord.from_response(_gemini_response(200_000, 5_000))
    assert rec is not None
    assert rec.prompt_tokens == 200_000
    assert rec.prompt_tokens_long == 0


def test_from_response_no_routing_for_model_without_threshold() -> None:
    """Sonnet has no long-context threshold — never routes regardless of size."""
    big_response = _MockResponse(
        model="claude-sonnet-4-6",
        usage=_MockUsage(prompt_tokens=1_000_000, completion_tokens=50_000),
    )
    rec = UsageRecord.from_response(big_response)
    assert rec is not None
    assert rec.prompt_tokens == 1_000_000
    assert rec.prompt_tokens_long == 0


def test_from_response_token_conservation_long_context() -> None:
    """prompt_tokens + prompt_tokens_long == original prompt_tokens."""
    original_prompt = 300_000
    original_completion = 12_000
    rec = UsageRecord.from_response(_gemini_response(original_prompt, original_completion))
    assert rec is not None
    assert rec.prompt_tokens + rec.prompt_tokens_long == original_prompt
    assert rec.completion_tokens + rec.completion_tokens_long == original_completion


def test_aggregator_accumulates_long_context_tokens() -> None:
    """Two long-context Gemini calls accumulate in the bucket's *_long fields."""
    agg = UsageAggregator()
    agg.record(UsageRecord(
        model="gemini/gemini-2.5-pro",
        prompt_tokens=0, completion_tokens=0,
        prompt_tokens_long=250_000, completion_tokens_long=8_000,
    ))
    agg.record(UsageRecord(
        model="gemini/gemini-2.5-pro",
        prompt_tokens=0, completion_tokens=0,
        prompt_tokens_long=300_000, completion_tokens_long=10_000,
    ))
    bucket = agg.snapshot()["gemini/gemini-2.5-pro"]
    assert bucket["prompt_tokens_long"] == 550_000
    assert bucket["completion_tokens_long"] == 18_000
    assert bucket["prompt_tokens"] == 0


def test_record_batch_usage_routes_long_context() -> None:
    """record_batch_usage applies the same per-request threshold check."""
    agg = UsageAggregator()
    set_current_aggregator(agg)

    async def runner():
        record_batch_usage("gemini/gemini-2.5-pro", {
            "prompt_tokens": 250_000,
            "completion_tokens": 8_000,
        })

    asyncio.run(runner())
    bucket = agg.snapshot()["gemini/gemini-2.5-pro"]
    # Long-context routing composes with batch routing (H6): a batch
    # request over the threshold lands in *_long_batch.
    assert bucket["prompt_tokens"] == 0
    assert bucket["prompt_tokens_batch"] == 0
    assert bucket["prompt_tokens_long"] == 0
    assert bucket["prompt_tokens_long_batch"] == 250_000
    assert bucket["completion_tokens_long_batch"] == 8_000


def test_record_batch_usage_no_routing_below_threshold() -> None:
    """Batch usage below threshold stays in the (non-long) batch fields."""
    agg = UsageAggregator()
    set_current_aggregator(agg)

    async def runner():
        record_batch_usage("gemini/gemini-2.5-pro", {
            "prompt_tokens": 100_000,
            "completion_tokens": 5_000,
        })

    asyncio.run(runner())
    bucket = agg.snapshot()["gemini/gemini-2.5-pro"]
    assert bucket["prompt_tokens_batch"] == 100_000
    assert bucket["prompt_tokens_long_batch"] == 0
    assert bucket["prompt_tokens"] == 0
