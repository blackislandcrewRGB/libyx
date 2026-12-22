"""Tests for _extract_rate_limit_headers and _compute_adaptive_delay.

Covers:
  a. Unprefixed keys (Anthropic httpx-bypass shape, LiteLLM <1.83).
  b. llm_provider-prefixed keys (LiteLLM 1.83+ Mistral/OpenAI shape).
  c. Both present simultaneously — no double-counting, consistent value.
  d. No rate-limit headers — same fallback as before (DELAY_FAST).
  e. _compute_adaptive_delay tiers driven by extracted headers.

All tests use hand-constructed _hidden_params dicts — no live API calls.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.models import GEMINI_PRO_PARALLEL_DEFAULT, model_parallel_override
from app.translator import (
    _DELAY_CRITICAL,
    _DELAY_FAST,
    _DELAY_MODERATE,
    _DELAY_SLOW,
    _LAST_HEADERS_BY_PROVIDER,
    _LITELLM_TIMEOUT_DEFAULT,
    _LITELLM_TIMEOUT_OVERRIDES,
    _LLM_PROVIDER_HEADER_PREFIX,
    _PROVIDER_SEMAPHORES,
    _compute_adaptive_delay,
    _extract_rate_limit_headers,
    _sem_for,
    _timeout_for,
)


# Model id used by all _compute_adaptive_delay tests; resolves to provider
# "anthropic" via _provider_from_model. The choice is arbitrary — we just
# need a stable model→provider mapping so the per-provider header bucket is
# predictable.
_TEST_MODEL = "claude-test-model"
_TEST_PROVIDER = "anthropic"


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_response(**hp_kwargs) -> SimpleNamespace:
    """Build a duck-typed response with _hidden_params."""
    return SimpleNamespace(_hidden_params=hp_kwargs)


def _make_response_with_subdict(subdict_key: str, headers: dict) -> SimpleNamespace:
    return SimpleNamespace(_hidden_params={subdict_key: headers})


def _set_last_headers(**kwargs) -> None:
    """Replace the test provider's header bucket with the given headers."""
    _LAST_HEADERS_BY_PROVIDER[_TEST_PROVIDER] = dict(kwargs)


def _clear_last_headers() -> None:
    _LAST_HEADERS_BY_PROVIDER.clear()


# ── _extract_rate_limit_headers ───────────────────────────────────────────────

class TestExtractRateLimitHeaders:
    def test_a_unprefixed_keys_flat_hp(self):
        """Old shape (Anthropic bypass / LiteLLM <1.83): keys stored flat in
        _hidden_params without any prefix."""
        resp = _make_response(**{
            "x-ratelimit-remaining-req-minute": "45",
            "x-ratelimit-limit-req-minute": "60",
            "unrelated-header": "ignore",
        })
        result = _extract_rate_limit_headers(resp)
        assert result["x-ratelimit-remaining-req-minute"] == "45"
        assert result["x-ratelimit-limit-req-minute"] == "60"
        assert "unrelated-header" not in result

    def test_b_prefixed_keys_in_additional_headers(self):
        """LiteLLM 1.83+ shape: keys in additional_headers subdict, prefixed
        with 'llm_provider-'."""
        headers = {
            "llm_provider-x-ratelimit-remaining-req-minute": "1498",
            "llm_provider-x-ratelimit-limit-req-minute": "1500",
            "llm_provider-x-ratelimit-remaining-tokens-minute": "999000",
            "llm_provider-content-type": "application/json",  # not ratelimit
        }
        resp = _make_response_with_subdict("additional_headers", headers)
        result = _extract_rate_limit_headers(resp)
        # Prefix must be stripped
        assert result["x-ratelimit-remaining-req-minute"] == "1498"
        assert result["x-ratelimit-limit-req-minute"] == "1500"
        assert result["x-ratelimit-remaining-tokens-minute"] == "999000"
        # Non-ratelimit headers excluded
        assert "content-type" not in result
        assert "llm_provider-content-type" not in result

    def test_b_prefixed_keys_in_response_headers(self):
        """Same normalization for the response_headers subdict variant."""
        headers = {"llm_provider-x-ratelimit-remaining-req-minute": "5"}
        resp = _make_response_with_subdict("response_headers", headers)
        result = _extract_rate_limit_headers(resp)
        assert result["x-ratelimit-remaining-req-minute"] == "5"

    def test_c_both_prefixed_and_unprefixed_simultaneously(self):
        """When both forms appear (flat unprefixed + subdict prefixed), they
        normalize to the same key. Last-seen (subdict) overwrites flat value,
        but both hold the same data so no corruption occurs."""
        resp = SimpleNamespace(_hidden_params={
            "x-ratelimit-remaining-req-minute": "100",   # flat, unprefixed
            "additional_headers": {
                "llm_provider-x-ratelimit-remaining-req-minute": "100",  # same value
            },
        })
        result = _extract_rate_limit_headers(resp)
        # Key present exactly once, value consistent
        assert result["x-ratelimit-remaining-req-minute"] == "100"
        assert list(result.keys()).count("x-ratelimit-remaining-req-minute") == 1

    def test_d_no_rate_limit_headers_returns_empty(self):
        """No ratelimit keys → empty dict (DELAY_FAST fallback path)."""
        resp = _make_response(**{"content-type": "application/json", "server": "nginx"})
        result = _extract_rate_limit_headers(resp)
        assert result == {}

    def test_d_no_hidden_params_returns_empty(self):
        """Response without _hidden_params attribute returns empty dict."""
        resp = SimpleNamespace()
        result = _extract_rate_limit_headers(resp)
        assert result == {}

    def test_hidden_params_not_dict_returns_empty(self):
        """_hidden_params of non-dict type returns empty dict gracefully."""
        resp = SimpleNamespace(_hidden_params="not-a-dict")
        result = _extract_rate_limit_headers(resp)
        assert result == {}

    def test_prefix_constant_value(self):
        """Sanity-check the prefix constant matches what LiteLLM 1.83 uses."""
        assert _LLM_PROVIDER_HEADER_PREFIX == "llm_provider-"


# ── _compute_adaptive_delay ───────────────────────────────────────────────────

class TestComputeAdaptiveDelay:
    def setup_method(self):
        _clear_last_headers()

    def teardown_method(self):
        _clear_last_headers()

    def test_e_no_headers_returns_delay_fast(self):
        result = _compute_adaptive_delay(_TEST_MODEL)
        assert result == _DELAY_FAST

    def test_e_above_50pct_returns_delay_fast(self):
        _set_last_headers(**{
            "x-ratelimit-remaining-req-minute": "900",
            "x-ratelimit-limit-req-minute": "1000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_FAST

    def test_e_between_20_and_50pct_returns_moderate(self):
        _set_last_headers(**{
            "x-ratelimit-remaining-req-minute": "300",
            "x-ratelimit-limit-req-minute": "1000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_MODERATE

    def test_e_below_20pct_returns_slow(self):
        _set_last_headers(**{
            "x-ratelimit-remaining-req-minute": "100",
            "x-ratelimit-limit-req-minute": "1000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_SLOW

    def test_e_below_5_remaining_returns_critical(self):
        _set_last_headers(**{
            "x-ratelimit-remaining-req-minute": "3",
            "x-ratelimit-limit-req-minute": "1000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_CRITICAL

    def test_e_missing_limit_key_returns_delay_fast(self):
        """remaining present but limit absent → DELAY_FAST (can't compute pct)."""
        _set_last_headers(**{"x-ratelimit-remaining-req-minute": "300"})
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_FAST

    def test_e_missing_remaining_key_returns_delay_fast(self):
        """limit present but remaining absent → DELAY_FAST."""
        _set_last_headers(**{"x-ratelimit-limit-req-minute": "1000"})
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_FAST


class TestTimeoutFor:
    """_timeout_for routes each provider to its own override and leaves the
    rest on the default. Covers prefixed and unprefixed model strings since
    both shapes appear in the codebase."""

    def test_mistral_prefixed_uses_override(self):
        assert _timeout_for("mistral/mistral-large-latest") == 300.0

    def test_mistral_unprefixed_uses_override(self):
        # _provider_from_model recognises bare "mistral-large-latest"
        assert _timeout_for("mistral-large-latest") == 300.0

    def test_anthropic_uses_override(self):
        assert _timeout_for("anthropic/claude-sonnet-4-6") == 300.0

    def test_claude_unprefixed_uses_override(self):
        assert _timeout_for("claude-haiku-4-5-20251001") == 300.0

    def test_openai_uses_override(self):
        # 1200s, paired with the 64000-token ceiling reasoning High is allowed
        # to fill (raised from 300 the same day, when that ceiling moved).
        # Provider-wide, so it covers every id shape and every future OpenAI
        # reasoning model. Why that number:
        # tests/test_openai_reasoning_timeout.py derives it from the ceiling.
        assert _timeout_for("openai/gpt-4.1") == 1200.0

    def test_gpt_unprefixed_uses_override(self):
        assert _timeout_for("gpt-4.1") == 1200.0

    def test_gemini_uses_default(self):
        assert _timeout_for("gemini/gemini-2.5-pro") == 120.0

    def test_empty_model_uses_anthropic_override(self):
        # empty string maps to "anthropic" provider via _provider_from_model fallback
        assert _timeout_for("") == 300.0

    def test_constants_match_documented_values(self):
        assert _LITELLM_TIMEOUT_DEFAULT == 120.0
        # DeepSeek is no longer in the 300s group, and never joined it for the
        # same reason as the other two: it documents that a request may sit
        # QUEUED up to ten minutes before inference starts, so the 120s default
        # would time out every call during a busy period. It moved to 1200s
        # when its reasoning ceiling went to 64000 tokens — the two are a pair
        # (D-387), and tests/test_deepseek_reasoning_ceiling.py derives the
        # requirement from the ceiling rather than restating the number.
        # OpenAI moved twice on 2026-09-02: to 300s when GPT-5.6 + reasoning
        # High was measured timing out 21 of ~37 calls at the 120s default,
        # then to 1200s when the same level's output ceiling went to 64000 —
        # at which point 300s would have reinstated the first bug.
        assert _LITELLM_TIMEOUT_OVERRIDES == {
            "mistral": 300.0, "anthropic": 300.0, "deepseek": 1200.0,
            "openai": 1200.0,
        }


# ── Model-aware concurrency cap (Gemini Pro low-RPM tiers) ──────────────────
# Gemini Pro's tier RPM (e.g. 25) is far below Flash's, so the flat google
# provider cap (6) overshoots and churns 429s during realtime rescue. Pro gets
# a tighter per-model semaphore; everything else keeps the provider cap.


class TestModelAwareConcurrency:
    def test_gemini_pro_models_capped(self):
        for mid in ("gemini/gemini-3.1-pro-preview", "gemini/gemini-2.5-pro"):
            assert model_parallel_override(mid) == GEMINI_PRO_PARALLEL_DEFAULT
            assert _sem_for(mid)._value == GEMINI_PRO_PARALLEL_DEFAULT

    def test_gemini_flash_keeps_provider_default(self):
        # Flash has no override → shares the google provider semaphore (6).
        for mid in ("gemini/gemini-2.5-flash", "gemini/gemini-3.1-flash-lite"):
            assert model_parallel_override(mid) is None
            assert _sem_for(mid) is _PROVIDER_SEMAPHORES["google"]

    def test_non_gemini_models_unaffected(self):
        for mid in ("claude-sonnet-5", "mistral/mistral-large-latest", "gpt-5.4"):
            assert model_parallel_override(mid) is None

    def test_pro_semaphore_is_stable_and_distinct(self):
        # Same model id → same cached semaphore instance (a fresh one each call
        # would defeat the concurrency cap); distinct from Flash's.
        a = _sem_for("gemini/gemini-2.5-pro")
        b = _sem_for("gemini/gemini-2.5-pro")
        assert a is b
        assert a is not _sem_for("gemini/gemini-2.5-flash")

    def test_env_override_respected(self, monkeypatch):
        monkeypatch.setenv("MODEL_PARALLEL_OVERRIDE_GEMINI_PRO", "1")
        assert model_parallel_override("gemini/gemini-2.5-pro") == 1


# ── the token axis (ACCOUNT_STATUS_INVESTIGATION.md §2.2) ────────────────────
#
# Stored since the substring matcher was written, read only from 2026-09-01. A
# book is few, very large requests — the shape that drains tokens-per-minute
# while the requests axis barely moves — so watching requests alone was watching
# the axis least likely to bind.

class TestTokenAxis:
    def setup_method(self):
        _clear_last_headers()

    def teardown_method(self):
        _clear_last_headers()

    def test_a_drained_token_budget_slows_a_healthy_request_budget(self):
        """The case the whole change exists for: plenty of requests left, almost
        no tokens. Before this, the brake read 99% and stayed at full speed."""
        _set_last_headers(**{
            "x-ratelimit-remaining-requests": "990",
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-tokens": "3000",
            "x-ratelimit-limit-tokens": "30000",     # 10% left
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_SLOW

    def test_the_stricter_axis_wins_in_either_direction(self):
        # Tokens healthy, requests tight -> requests decides.
        _set_last_headers(**{
            "x-ratelimit-remaining-requests": "100",
            "x-ratelimit-limit-requests": "1000",    # 10% left
            "x-ratelimit-remaining-tokens": "900000",
            "x-ratelimit-limit-tokens": "1000000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_SLOW

    def test_both_healthy_stays_fast(self):
        _set_last_headers(**{
            "x-ratelimit-remaining-requests": "900",
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-tokens": "900000",
            "x-ratelimit-limit-tokens": "1000000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_FAST

    def test_a_token_only_provider_is_still_paced(self):
        """An absent axis must never make the brake looser — the max is taken
        over the axes actually found, not over a default-fast placeholder."""
        _set_last_headers(**{
            "x-ratelimit-remaining-tokens": "1000",
            "x-ratelimit-limit-tokens": "100000",    # 1% left
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_SLOW

    def test_mistral_spelling_is_read_too(self):
        """Mistral publishes `-tokens-minute`; it was captured and unread the
        same way OpenAI's `-tokens` was."""
        _set_last_headers(**{
            "x-ratelimit-remaining-tokens-minute": "5000",
            "x-ratelimit-limit-tokens-minute": "100000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_SLOW

    def test_anthropics_input_axis_is_preferred_over_its_combined_one(self):
        """For a book the INPUT axis binds; the combined header is documented as
        "the most restrictive limit currently in effect", which need not be the
        one about to run out. Input is listed first, so it wins."""
        _set_last_headers(**{
            "anthropic-ratelimit-input-tokens-remaining": "1000",
            "anthropic-ratelimit-input-tokens-limit": "100000",   # 1%
            "anthropic-ratelimit-tokens-remaining": "999000",
            "anthropic-ratelimit-tokens-limit": "1000000",        # 99%
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_SLOW

    def test_a_headerless_provider_is_unchanged(self):
        """DeepSeek sends no ratelimit headers at all — this change must be a
        no-op there, not a new source of delay."""
        assert _compute_adaptive_delay("deepseek/deepseek-v4-pro") == _DELAY_FAST

    def test_the_request_floor_still_wins_outright(self):
        """<5 requests left is one call from a 429 and outranks any token
        reading, healthy or not."""
        _set_last_headers(**{
            "x-ratelimit-remaining-requests": "2",
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-tokens": "999999",
            "x-ratelimit-limit-tokens": "1000000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_CRITICAL


class TestStrictestAxisWins:
    """Reading the FIRST matching axis let Anthropic's combined ceiling speak
    for its input ceiling, and they disagree across a threshold.

    Measured over 297 real observations from the library: output never dropped
    below 97.8 %, the combined bottomed at 50.0 %, and input at 40.2 %. Reading
    the combined therefore answered FAST where the binding axis had already
    crossed into MODERATE. See ANTHROPIC_REASONING_AND_PARALLELISM_INVESTIGATION.md §4.
    """

    def setup_method(self):
        _clear_last_headers()

    def teardown_method(self):
        _clear_last_headers()

    def test_the_real_anthropic_header_set_is_paced_by_its_input_axis(self):
        """The exact shape Anthropic sends, at the tightest ratios actually
        observed. litellm's rewrite of the COMBINED ceiling is listed first, so
        this fails the moment the code goes back to first-match."""
        _set_last_headers(**{
            # litellm's rewrite of the combined axis — first in the list.
            "x-ratelimit-remaining-tokens": "6000000",
            "x-ratelimit-limit-tokens": "12000000",          # 50.0 %  -> FAST
            "x-ratelimit-remaining-requests": "9998",
            "x-ratelimit-limit-requests": "10000",           # 99.98 % -> FAST
            # The axis that actually binds.
            "anthropic-ratelimit-input-tokens-remaining": "181000",
            "anthropic-ratelimit-input-tokens-limit": "450000",   # 40.2 % -> MODERATE
            "anthropic-ratelimit-output-tokens-remaining": "1956000",
            "anthropic-ratelimit-output-tokens-limit": "2000000", # 97.8 % -> FAST
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_MODERATE, (
            "the input axis is the strictest one present and must decide"
        )

    def test_the_output_axis_can_bind_too(self):
        """It measured slack on this library's runs, but a 90 000-token output
        ceiling appears in the same logs — on some model or tier it binds, and
        taking the minimum is what makes that free."""
        _set_last_headers(**{
            "x-ratelimit-remaining-tokens": "11000000",
            "x-ratelimit-limit-tokens": "12000000",
            "anthropic-ratelimit-input-tokens-remaining": "9000000",
            "anthropic-ratelimit-input-tokens-limit": "10000000",
            "anthropic-ratelimit-output-tokens-remaining": "9000",
            "anthropic-ratelimit-output-tokens-limit": "90000",   # 10 % -> SLOW
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_SLOW

    def test_a_remaining_is_never_paired_with_a_neighbours_limit(self):
        """Pairs, not two parallel lists. Given only the input axis, the ratio
        must be input/input — a fall-through to the combined LIMIT would read
        181000/12000000 and report a near-empty budget as SLOW."""
        _set_last_headers(**{
            "anthropic-ratelimit-input-tokens-remaining": "400000",
            "anthropic-ratelimit-input-tokens-limit": "450000",   # 89 % -> FAST
            "x-ratelimit-limit-tokens": "12000000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_FAST

    def test_the_request_floor_still_outranks_every_ratio(self):
        _set_last_headers(**{
            "x-ratelimit-remaining-requests": "2",
            "x-ratelimit-limit-requests": "10000",
            "anthropic-ratelimit-input-tokens-remaining": "450000",
            "anthropic-ratelimit-input-tokens-limit": "450000",
        })
        assert _compute_adaptive_delay(_TEST_MODEL) == _DELAY_CRITICAL

    def test_the_flat_name_tuples_stay_derived_from_the_pairs(self):
        """Other modules read the flat views. Deriving them means a new axis
        cannot be added to one and forgotten in the other."""
        from app import translator as T

        assert T._RATE_REMAINING_HEADERS == tuple(r for r, _ in T._REQUEST_AXIS_PAIRS)
        assert T._RATE_LIMIT_HEADERS == tuple(l for _, l in T._REQUEST_AXIS_PAIRS)
        assert T._RATE_REMAINING_TOKEN_HEADERS == tuple(r for r, _ in T._TOKEN_AXIS_PAIRS)
        assert T._RATE_LIMIT_TOKEN_HEADERS == tuple(l for _, l in T._TOKEN_AXIS_PAIRS)
