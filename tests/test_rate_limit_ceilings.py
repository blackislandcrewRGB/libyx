"""Remembering each model's rate-limit ceiling, and deciding concurrency from it.

The ceiling arrives in every response header and Libyx already captured it —
into a dict wiped on quit, which is exactly the window that matters when
deciding what to offer before a run. There is no endpoint to ask instead, and a
hand-typed "tier" would not answer the question anyway: one real Tier 2 key
reports 450 000 tokens/minute on gpt-4.1 and 2 000 000 on gpt-5.4-mini.

See docs/RATE_LIMIT_CEILING_INVESTIGATION.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.rate_limit_ceilings as rlc
from app.translator import resolve_chapter_concurrency


@pytest.fixture(autouse=True)
def _isolated_store(tmp_path, monkeypatch):
    """Never touch the developer's real store."""
    monkeypatch.setattr(rlc, "work_dir", lambda: tmp_path)
    yield


# ── remembering ──────────────────────────────────────────────────────────────


def test_a_ceiling_survives_the_process_that_learned_it():
    """The whole point: known during a run, still known at the next start."""
    rlc.remember("gpt-5.6-sol", {"x-ratelimit-limit-tokens": "500000",
                                 "x-ratelimit-limit-requests": "500"})
    assert rlc.tokens_per_minute("gpt-5.6-sol") == 500_000


def test_only_the_limit_is_stored_never_the_headroom():
    """Remaining headroom rots in seconds and is handled live by the adaptive
    delay. Persisting it would be a number that is wrong by the time it is
    read, and worse, wrong in the direction of looking safe."""
    rlc.remember("gpt-5.6-sol", {
        "x-ratelimit-limit-tokens": "500000",
        "x-ratelimit-remaining-tokens": "12",
    })
    blob = json.loads((rlc._path()).read_text("utf-8"))
    flat = json.dumps(blob)
    assert "500000" in flat
    assert "remaining" not in flat, "headroom must never be persisted"


def test_each_model_keeps_its_own_ceiling():
    """The ceiling belongs to the model, not the account — one key logged 30k
    and 1M on the same day. Keying by provider would collapse a factor of 33."""
    rlc.remember("gpt-4.1", {"x-ratelimit-limit-tokens": "30000"})
    rlc.remember("gpt-5.6-sol", {"x-ratelimit-limit-tokens": "500000"})
    assert rlc.tokens_per_minute("gpt-4.1") == 30_000
    assert rlc.tokens_per_minute("gpt-5.6-sol") == 500_000


def test_mistrals_header_spelling_is_understood():
    rlc.remember("mistral/mistral-large-latest",
                 {"x-ratelimit-limit-tokens-minute": "400000",
                  "x-ratelimit-limit-req-minute": "15"})
    assert rlc.tokens_per_minute("mistral/mistral-large-latest") == 400_000


def test_a_provider_that_publishes_nothing_records_nothing():
    """DeepSeek and Google send no ratelimit headers at all. Storing an empty
    entry would make `tokens_per_minute` look answered when it is not."""
    rlc.remember("deepseek/deepseek-v4-pro", {})
    rlc.remember("deepseek/deepseek-v4-pro", {"x-some-other-header": "1"})
    assert rlc.tokens_per_minute("deepseek/deepseek-v4-pro") is None


def test_an_unreadable_store_is_an_empty_memory_not_a_crash():
    """This is an optimisation over asking again; a corrupt cache must never
    fail a run."""
    rlc._path().write_text("{ not json", encoding="utf-8")
    assert rlc.tokens_per_minute("gpt-5.6-sol") is None
    rlc.remember("gpt-5.6-sol", {"x-ratelimit-limit-tokens": "500000"})
    assert rlc.tokens_per_minute("gpt-5.6-sol") == 500_000


def test_an_unchanged_ceiling_does_not_rewrite_the_file():
    """Called on every response of every run; only the timestamp would move."""
    rlc.remember("gpt-5.6-sol", {"x-ratelimit-limit-tokens": "500000"})
    first = rlc._path().read_text("utf-8")
    rlc.remember("gpt-5.6-sol", {"x-ratelimit-limit-tokens": "500000"})
    assert rlc._path().read_text("utf-8") == first


def test_a_tier_upgrade_overwrites_the_old_ceiling():
    rlc.remember("gpt-4.1", {"x-ratelimit-limit-tokens": "30000"})
    rlc.remember("gpt-4.1", {"x-ratelimit-limit-tokens": "450000"})
    assert rlc.tokens_per_minute("gpt-4.1") == 450_000


# ── deciding concurrency from it ─────────────────────────────────────────────

_DEEPSEEK = "deepseek/deepseek-v4-pro"
_MISTRAL = "mistral/mistral-large-latest"


def test_an_unseen_model_is_decided_by_the_semaphore_exactly_as_before():
    """The safety polarity: unknown falls to today's behaviour, never faster."""
    assert resolve_chapter_concurrency(_DEEPSEEK, 8) == 8
    assert resolve_chapter_concurrency(_MISTRAL, 8) == 4


def test_a_ceiling_too_small_for_two_requests_forces_serial():
    """The case this exists for. A 30 000-token ceiling cannot carry two replies
    at Libyx's own 16 000-token output cap, so the honest answer is one chapter
    — not eight that spend the minute earning 429s."""
    rlc.remember(_MISTRAL, {"x-ratelimit-limit-tokens-minute": "30000"})
    assert resolve_chapter_concurrency(_MISTRAL, 4) == 1


def test_a_roomy_ceiling_leaves_the_semaphore_in_charge():
    rlc.remember(_MISTRAL, {"x-ratelimit-limit-tokens-minute": "400000"})
    assert resolve_chapter_concurrency(_MISTRAL, 8) == 4


def test_the_ceiling_never_raises_above_the_semaphore():
    """A 2 000 000 ceiling does not license more in-flight calls than the
    provider pacing allows — the two caps compose, they do not compete."""
    rlc.remember(_MISTRAL, {"x-ratelimit-limit-tokens-minute": "2000000"})
    assert resolve_chapter_concurrency(_MISTRAL, 99) == 4


def test_ceiling_derived_concurrency_matches_the_published_tiers():
    """Against the real per-model numbers from an OpenAI dashboard (Tier 1 and
    Tier 2), so the derivation is calibrated against observed reality rather
    than against its own arithmetic.

    OpenAI is not yet an admitted provider, so this asserts the DERIVATION
    (`_ceiling_allows`) rather than the end result — which is what will decide
    the answer the day it is admitted.
    """
    from app.translator import _ceiling_allows

    tier1 = {
        "gpt-5.6-sol": 500_000, "gpt-5.6-terra": 500_000, "gpt-5.5": 500_000,
        "gpt-5.4": 500_000, "gpt-5.6-luna": 200_000, "gpt-5.4-mini": 200_000,
        "gpt-4.1-mini": 200_000, "gpt-4.1": 30_000, "o3": 30_000,
    }
    for model, ceiling in tier1.items():
        rlc.remember(model, {"x-ratelimit-limit-tokens": str(ceiling)})

    # Every GPT-5 clears the semaphore's 8 even on Tier 1 — the correction in
    # OPENAI_CHAPTER_PARALLELISM_INVESTIGATION.md §5b.
    for model in ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.5", "gpt-5.4",
                  "gpt-5.6-luna", "gpt-5.4-mini", "gpt-4.1-mini"):
        assert _ceiling_allows(model) >= 8, model

    # And the two that genuinely cannot: the retiring legacy model and the
    # delisted o-series, both at 30 000 on Tier 1.
    for model in ("gpt-4.1", "o3"):
        assert _ceiling_allows(model) == 1, model


def test_the_header_names_match_the_translators():
    """Two copies of the same provider knowledge — the module keeps its own so
    the UI path need not import litellm. They must not drift."""
    from app import translator as T

    assert rlc._TOKEN_LIMIT_HEADERS == T._RATE_LIMIT_TOKEN_HEADERS
    assert rlc._REQUEST_LIMIT_HEADERS == T._RATE_LIMIT_HEADERS


# ── the probe, which is what covers a brand-new user ─────────────────────────


def test_the_liveness_probe_records_the_ceiling(monkeypatch):
    """A user who has translated nothing still gets a ceiling before their
    first job, because the D-120 liveness probe already fires a 1-token real
    completion at the exact model and simply threw the answer away.

    This is the whole reason no tier needs typing in.
    """
    import asyncio
    import types

    import app.model_preflight as mp

    response = types.SimpleNamespace(_hidden_params={
        "additional_headers": {
            "llm_provider-x-ratelimit-limit-tokens": "1000000",
            "llm_provider-x-ratelimit-limit-requests": "5000",
        }
    })

    class _FakeLiteLLM:
        @staticmethod
        async def acompletion(**_kwargs):
            return response

    monkeypatch.setitem(__import__("sys").modules, "litellm", _FakeLiteLLM)

    state, _reason = asyncio.run(mp.probe_model("gpt-5.6-sol", "openai"))
    assert state == "live"
    assert rlc.tokens_per_minute("gpt-5.6-sol") == 1_000_000


def test_a_bookkeeping_failure_never_turns_a_live_probe_dead(monkeypatch):
    """model_preflight is fail-open by design — a guard, not a gate. Recording
    a ceiling is strictly bookkeeping and must not be able to fail a probe."""
    import asyncio
    import types

    import app.model_preflight as mp

    class _FakeLiteLLM:
        @staticmethod
        async def acompletion(**_kwargs):
            return types.SimpleNamespace(_hidden_params={})

    monkeypatch.setitem(__import__("sys").modules, "litellm", _FakeLiteLLM)
    monkeypatch.setattr(rlc, "remember",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))

    state, _ = asyncio.run(mp.probe_model("gpt-5.6-sol", "openai"))
    assert state == "live"


def test_the_smallest_anthropic_ceiling_is_the_one_remembered():
    """Anthropic publishes four token ceilings at once and they differ by up to
    5x. Recording whichever is named first would store a budget the account does
    not have — for a real key that is 12 000 000 combined against 2 000 000 of
    output. See ANTHROPIC_REASONING_AND_PARALLELISM_INVESTIGATION.md §3."""
    rlc.remember("claude-sonnet-5", {
        "x-ratelimit-limit-tokens": "12000000",              # litellm's combined
        "anthropic-ratelimit-input-tokens-limit": "10000000",
        "anthropic-ratelimit-output-tokens-limit": "2000000",  # the smallest
        "anthropic-ratelimit-tokens-limit": "12000000",
    })
    assert rlc.tokens_per_minute("claude-sonnet-5") == 2_000_000


def test_a_single_axis_provider_is_unaffected():
    """OpenAI and Mistral send one token ceiling each; the minimum of one value
    is that value, so this change must be a no-op for them."""
    rlc.remember("gpt-5.6-sol", {"x-ratelimit-limit-tokens": "1000000"})
    rlc.remember("mistral/mistral-large-latest",
                 {"x-ratelimit-limit-tokens-minute": "400000"})
    assert rlc.tokens_per_minute("gpt-5.6-sol") == 1_000_000
    assert rlc.tokens_per_minute("mistral/mistral-large-latest") == 400_000
