"""Tests for Gemini prompt-caching support (Fas C).

Covers:
  1. _is_gemini_model — model name detection.
  2. _cache_min_chars — Gemini threshold returned (8200), Anthropic/OpenAI
     unchanged, Mistral still returns None.
  3. _pad_system_prompt_for_cache — Gemini system prompt padded ≥8200 chars
     (~2048 token estimate, covers both Flash and Pro minimums).
  4. _build_system_message — cache_control block emitted for Gemini str form,
     Gemini tuple form (stable prefix only), no scope field (LiteLLM compat),
     and plain string returned for non-Gemini/non-Anthropic providers.
  5. cached_tokens extraction — same prompt_tokens_details.cached_tokens path
     as OpenAI; already handled by UsageRecord.from_response but verified here
     with a Gemini-labelled model to catch any future provider guard.
  6. Batch duration logging — gemini_batch_duration_seconds logged on
     completion, skipped for other providers.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.llm_cache import (
    _cache_min_chars,
    _is_gemini_model,
    _pad_system_prompt_for_cache,
)
from app.translator import _build_system_message
from app.usage_aggregator import UsageRecord


# ── 1. _is_gemini_model ──────────────────────────────────────────────────────

@pytest.mark.parametrize("model,expected", [
    ("gemini/gemini-2.5-flash", True),
    ("gemini/gemini-2.5-pro", True),
    ("gemini-2.5-flash", True),        # bare id without prefix
    ("gemini-2.5-pro", True),
    ("GEMINI/gemini-2.5-flash", True), # case-insensitive
    ("claude-sonnet-4-6", False),
    ("gpt-4.1", False),
    ("mistral-large-latest", False),
    ("openai/gpt-4.1", False),
    ("", False),
])
def test_is_gemini_model(model: str, expected: bool) -> None:
    assert _is_gemini_model(model) is expected


# ── 2. _cache_min_chars ──────────────────────────────────────────────────────

def test_cache_min_chars_gemini_returns_8200() -> None:
    assert _cache_min_chars("gemini/gemini-2.5-flash") == 8200
    assert _cache_min_chars("gemini/gemini-2.5-pro") == 8200
    assert _cache_min_chars("gemini-2.5-flash") == 8200


def test_cache_min_chars_anthropic_unchanged() -> None:
    assert _cache_min_chars("claude-sonnet-4-6") == 8200
    assert _cache_min_chars("claude-haiku-4-5-20251001") == 16400
    assert _cache_min_chars("claude-opus-4-7") == 16400


def test_cache_min_chars_openai_unchanged() -> None:
    assert _cache_min_chars("gpt-4.1") == 4200
    assert _cache_min_chars("gpt-4o") == 4200


def test_cache_min_chars_mistral_returns_none() -> None:
    assert _cache_min_chars("mistral-large-latest") is None
    assert _cache_min_chars("") is None


# ── 3. _pad_system_prompt_for_cache ──────────────────────────────────────────

_SHORT = "Translate the following text to Swedish."  # ~40 chars, ~10 tokens


def test_gemini_prompt_padded_above_8200_chars() -> None:
    padded = _pad_system_prompt_for_cache(_SHORT, "gemini/gemini-2.5-flash")
    assert isinstance(padded, str)
    assert len(padded) >= 8200, f"Expected ≥8200 chars, got {len(padded)}"


def test_gemini_prompt_already_long_not_doubled() -> None:
    long_prompt = "x" * 9000
    padded = _pad_system_prompt_for_cache(long_prompt, "gemini/gemini-2.5-pro")
    assert padded == long_prompt


def test_gemini_tuple_stable_padded_dynamic_unchanged() -> None:
    padded = _pad_system_prompt_for_cache((_SHORT, "dynamic part"), "gemini/gemini-2.5-flash")
    assert isinstance(padded, tuple)
    stable, dynamic = padded
    assert len(stable) >= 8200
    assert dynamic == "dynamic part"


def test_mistral_prompt_not_padded() -> None:
    assert _pad_system_prompt_for_cache(_SHORT, "mistral-large-latest") == _SHORT


# ── 4. _build_system_message — Gemini cache_control ──────────────────────────

def test_gemini_str_form_has_cache_control_ephemeral() -> None:
    msg = _build_system_message("system text", "gemini/gemini-2.5-flash")
    assert msg["role"] == "system"
    content = msg["content"]
    assert isinstance(content, list)
    assert len(content) == 1
    block = content[0]
    assert block["type"] == "text"
    assert block["text"] == "system text"
    assert block["cache_control"] == {"type": "ephemeral"}


def test_gemini_str_form_no_scope_in_cache_control() -> None:
    """Regression: scope field must NOT be present (LiteLLM passes it to
    Google API which returns 400 on unknown fields — bug #23149)."""
    msg = _build_system_message("system text", "gemini/gemini-2.5-flash")
    block = msg["content"][0]
    assert "scope" not in block["cache_control"]
    assert "ttl" not in block["cache_control"]


def test_gemini_tuple_form_stable_cached_dynamic_not() -> None:
    msg = _build_system_message(("stable prefix", "dynamic suffix"), "gemini/gemini-2.5-pro")
    content = msg["content"]
    assert len(content) == 2
    assert content[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in content[1]
    assert content[1]["text"] == "dynamic suffix"


def test_gemini_bare_model_id_also_gets_cache_control() -> None:
    msg = _build_system_message("text", "gemini-2.5-flash")
    assert isinstance(msg["content"], list)
    assert msg["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_cache_control_unchanged() -> None:
    msg = _build_system_message("text", "claude-sonnet-4-6")
    block = msg["content"][0]
    assert block["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_openai_no_cache_control() -> None:
    msg = _build_system_message("text", "gpt-4.1")
    assert isinstance(msg["content"], str)
    assert msg["content"] == "text"


def test_mistral_no_cache_control() -> None:
    msg = _build_system_message("text", "mistral-large-latest")
    assert isinstance(msg["content"], str)


def test_mistral_tuple_collapsed_to_string() -> None:
    msg = _build_system_message(("stable", "dynamic"), "mistral-large-latest")
    assert msg["content"] == "stabledynamic"


# ── 5. cached_tokens from Gemini response ────────────────────────────────────

@dataclass
class _MockPromptTokensDetails:
    cached_tokens: int | None


@dataclass
class _MockUsage:
    """Shaped after what the pinned litellm actually returns for Gemini.

    `cache_read_input_tokens` is NOT optional decoration: litellm sets it from
    cachedContentTokenCount on every Gemini response
    (vertex_and_google_ai_studio_gemini.py:1901-1909) alongside the same value
    in prompt_tokens_details.cached_tokens. This dataclass used to omit it, and
    that omission is what kept U1 green for the life of Gemini support — the
    normalization guard keyed on the missing field, so the test exercised a
    branch production could never reach. Do not remove the field.
    """
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_tokens_details: object | None = None
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class _MockResponse:
    model: str
    usage: _MockUsage


def test_gemini_cached_tokens_removed_from_prompt_in_the_real_litellm_shape() -> None:
    """THE U1 REGRESSION TEST. Gemini usage is inclusive — prompt_tokens is
    usageMetadata.promptTokenCount, which counts the cached prefix — and litellm
    reports the cached count in BOTH cache_read_input_tokens and
    prompt_tokens_details.cached_tokens.

    That double reporting is what broke the old normalization: it was gated on
    `cache_read_input_tokens == 0`, so on Gemini it never fired and the cached
    tokens stayed inside prompt_tokens, billed at the full input rate AND again
    at the cache-read rate. Measured over the library before the fix: 25 jobs,
    $2.92 over-charged, up to 33% of a single job's cost.

    Fails against pre-fix code (prompt_tokens comes back 3000, not 952).
    """
    resp = _MockResponse(
        model="gemini/gemini-2.5-flash",
        usage=_MockUsage(
            prompt_tokens=3000,                 # INCLUSIVE of the 2048 cached
            completion_tokens=400,
            cache_read_input_tokens=2048,       # litellm sets this itself
            prompt_tokens_details=_MockPromptTokensDetails(cached_tokens=2048),
        ),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.model == "gemini/gemini-2.5-flash"
    assert rec.cache_read_input_tokens == 2048   # kept, not overwritten
    assert rec.prompt_tokens == 952              # 3000 - 2048 (uncached only)
    assert rec.prompt_tokens + rec.cache_read_input_tokens == 3000


def test_gemini_cached_tokens_priced_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The money assertion behind the shape assertion above: a heavily-cached
    Gemini call must cost the cache rate on the cached portion, not the input
    rate plus the cache rate."""
    from app.pricing import PRICING, compute_cost_usd
    from app.usage_aggregator import UsageAggregator, set_current_aggregator, record_usage

    agg = UsageAggregator()
    set_current_aggregator(agg)
    record_usage(_MockResponse(
        model="gemini/gemini-3.6-flash",
        usage=_MockUsage(
            prompt_tokens=10_000,
            completion_tokens=500,
            cache_read_input_tokens=8_000,
            prompt_tokens_details=_MockPromptTokensDetails(cached_tokens=8_000),
        ),
    ))
    set_current_aggregator(None)
    p = PRICING["gemini/gemini-3.6-flash"]
    honest = (2_000 * p.input_per_mtok
              + 500 * p.output_per_mtok
              + 8_000 * p.cache_read_per_mtok) / 1_000_000
    assert compute_cost_usd(agg.snapshot()) == pytest.approx(honest)
    # Pre-fix this returned 2.5x honest ($0.019950 vs $0.007950).
    assert compute_cost_usd(agg.snapshot()) < honest * 1.001


def test_gemini_no_cached_content_defaults_to_zero() -> None:
    resp = _MockResponse(
        model="gemini/gemini-2.5-flash",
        usage=_MockUsage(
            prompt_tokens=1000,
            prompt_tokens_details=_MockPromptTokensDetails(cached_tokens=None),
        ),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.cached_tokens == 0


def test_gemini_absent_prompt_tokens_details_defaults_to_zero() -> None:
    resp = _MockResponse(
        model="gemini/gemini-2.5-flash",
        usage=_MockUsage(prompt_tokens=500),
    )
    rec = UsageRecord.from_response(resp)
    assert rec is not None
    assert rec.cached_tokens == 0


# ── 6. Batch duration logging ─────────────────────────────────────────────────
# Session 6: migrated from _scan_batch_meta+ctx to make_runner (JobRunner).
# Seed batch state so scan_active_batches returns real rows; patch only
# check_batch_status / get_api_key / finalize_* (network/disk side-effects).


def test_gemini_batch_duration_logged_on_completion(caplog, make_runner) -> None:
    """When a Google batch completes, gemini_batch_duration_seconds is logged."""
    import time

    from app.jobs import poll_batch_jobs

    now = time.time()
    submitted = now - 1234.5  # ~20 minutes ago
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "book1",
            status="polling",
            job_id="job1",
            provider="google",
            provider_batch_id="batches/abc123",
            submitted_at=submitted,
            next_check_at=0.0,
            poll_step=1,
            total_chapters=10,
            kind="translate",
        )
        with (
            patch("app.jobs.check_batch_status", return_value="completed"),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.finalize_batch_job", new=AsyncMock(return_value={})),
            patch("app.jobs.finalize_polish_batch_job", new=AsyncMock(return_value={})),
            caplog.at_level(logging.INFO, logger="app.jobs"),
        ):
            return await poll_batch_jobs(runner)

    asyncio.run(_run())

    assert any("gemini_batch_duration_seconds" in r.message for r in caplog.records), (
        f"Expected gemini_batch_duration_seconds in logs. Got: {[r.message for r in caplog.records]}"
    )


def test_non_gemini_batch_duration_not_logged(caplog, make_runner) -> None:
    """Non-Google providers must not emit the Gemini duration log line."""
    import time

    from app.jobs import poll_batch_jobs

    now = time.time()
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "book2",
            status="polling",
            job_id="job2",
            provider="anthropic",
            provider_batch_id="batch_abc",
            submitted_at=now - 300,
            next_check_at=0.0,
            poll_step=1,
            total_chapters=5,
            kind="translate",
        )
        with (
            patch("app.jobs.check_batch_status", return_value="completed"),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.finalize_batch_job", new=AsyncMock(return_value={})),
            patch("app.jobs.finalize_polish_batch_job", new=AsyncMock(return_value={})),
            caplog.at_level(logging.INFO, logger="app.jobs"),
        ):
            return await poll_batch_jobs(runner)

    asyncio.run(_run())

    assert not any("gemini_batch_duration_seconds" in r.message for r in caplog.records)


def test_anthropic_batch_duration_logged_on_completion(caplog, make_runner) -> None:
    """When an Anthropic batch completes, anthropic_batch_duration_seconds is logged."""
    import time

    from app.jobs import poll_batch_jobs

    now = time.time()
    submitted = now - 987.6
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "book3",
            status="polling",
            job_id="job3",
            provider="anthropic",
            provider_batch_id="batch_abc123",
            submitted_at=submitted,
            next_check_at=0.0,
            poll_step=1,
            total_chapters=8,
            kind="translate",
        )
        with (
            patch("app.jobs.check_batch_status", return_value="completed"),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.finalize_batch_job", new=AsyncMock(return_value={})),
            patch("app.jobs.finalize_polish_batch_job", new=AsyncMock(return_value={})),
            caplog.at_level(logging.INFO, logger="app.jobs"),
        ):
            return await poll_batch_jobs(runner)

    asyncio.run(_run())

    assert any("anthropic_batch_duration_seconds" in r.message for r in caplog.records), (
        f"Expected anthropic_batch_duration_seconds in logs. Got: {[r.message for r in caplog.records]}"
    )


def test_openai_batch_duration_logged_on_completion(caplog, make_runner) -> None:
    """When an OpenAI batch completes, openai_batch_duration_seconds is logged."""
    import time

    from app.jobs import poll_batch_jobs

    now = time.time()
    submitted = now - 2345.6
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "book4",
            status="polling",
            job_id="job4",
            provider="openai",
            provider_batch_id="batch_xyz789",
            submitted_at=submitted,
            next_check_at=0.0,
            poll_step=1,
            total_chapters=12,
            kind="translate",
        )
        with (
            patch("app.jobs.check_batch_status", return_value="completed"),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.finalize_batch_job", new=AsyncMock(return_value={})),
            patch("app.jobs.finalize_polish_batch_job", new=AsyncMock(return_value={})),
            caplog.at_level(logging.INFO, logger="app.jobs"),
        ):
            return await poll_batch_jobs(runner)

    asyncio.run(_run())

    assert any("openai_batch_duration_seconds" in r.message for r in caplog.records), (
        f"Expected openai_batch_duration_seconds in logs. Got: {[r.message for r in caplog.records]}"
    )
