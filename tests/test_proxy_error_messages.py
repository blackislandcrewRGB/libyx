"""Four smaller things from the same user log (D-692).

  1. A subscription proxy's 429 "The usage limit has been reached" was retried
     like a throttle, ~2 minutes per batch, while the hint said "wait a minute".
  2. A gateway relayed its upstream's failure as a 400 ("Upstream request
     failed") with no hint, and an HTTP/2 stream reset as a 400 that was never
     retried.
  3. Every Timeout was logged "per-call timeout=1800s", including a gateway's
     504 that arrived after ~120 s.
  4. The bug report said nothing about how the custom endpoint was tuned.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path

import pytest

import app.translator as T
from app.jobs import _ensure_litellm, _is_transient_provider_error, _provider_outage_cause

litellm = _ensure_litellm()
T._ensure_litellm()

ROOT = Path(__file__).resolve().parent.parent
MAIN_TS = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")
EN = json.loads((ROOT / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))

USAGE_LIMIT = "RateLimitError: OpenAIException - Codex upstream returned HTTP 429: The usage limit has been reached"


def _drive(exc_factory, model: str = "custom/m"):
    slept: list[float] = []
    calls = {"n": 0}
    real_sleep = asyncio.sleep

    async def fake_sleep(d, *a, **k):
        slept.append(float(d))
        return await real_sleep(0)

    async def boom(**kwargs):
        calls["n"] += 1
        raise exc_factory()

    orig = litellm.acompletion
    T.asyncio.sleep = fake_sleep
    litellm.acompletion = boom
    try:
        with pytest.raises(Exception) as caught:
            asyncio.run(T._acompletion_with_backoff(
                model=model, messages=[{"role": "user", "content": "x"}], _caller="test"))
    finally:
        litellm.acompletion = orig
        T.asyncio.sleep = real_sleep
    return calls["n"], [w for w in slept if w >= 1.0], caught.value


def _ts_function(name: str) -> str:
    return MAIN_TS.split(f"function {name}(", 1)[1].split("\n}", 1)[0]


# ── 1. usage limit ──────────────────────────────────────────────────────────

def test_a_usage_limit_is_asked_once():
    attempts, waits, _exc = _drive(
        lambda: litellm.RateLimitError(message=USAGE_LIMIT, llm_provider="openai", model="m"))
    assert attempts == 1 and waits == []


def test_a_plain_throttle_still_gets_the_ladder():
    attempts, _waits, _exc = _drive(
        lambda: litellm.RateLimitError(message="429 Too Many Requests", llm_provider="openai", model="m"))
    assert attempts == len(T._RATE_LIMIT_WAITS) + 1


def test_the_pause_names_the_usage_limit():
    exc = litellm.RateLimitError(message=USAGE_LIMIT, llm_provider="openai", model="m")
    cause, guidance, _daily, key = _provider_outage_cause(exc, resume_action="Resume")
    assert key == "error.outage.usageLimit"
    assert "usage limit" in cause and "Resume" in guidance
    assert "{{current}}" in EN[key] and "{{done}}" in EN[key]


def test_the_frontend_hint_says_usage_limit_before_rate_limit():
    body = _ts_function("categorizeError")
    assert body.index('t("error.usageLimit")') < body.index('t("error.rateLimit")')
    assert EN["error.usageLimit"]


def test_the_two_usage_limit_lists_do_not_drift():
    ts_markers = set(re.findall(r'"([^"]+)"', _ts_function("looksLikeUsageLimit")))
    assert set(T._USAGE_LIMIT_MARKERS) <= ts_markers


# ── 2. gateway 400s ─────────────────────────────────────────────────────────

STREAM_RESET = "OpenAIException - stream error: stream ID 9; INTERNAL_ERROR; received from peer"


def _bad_request(message: str):
    return litellm.BadRequestError(message=message, llm_provider="openai", model="m")


def test_a_relayed_stream_reset_is_retried_on_a_custom_endpoint():
    attempts, waits, exc = _drive(lambda: _bad_request(STREAM_RESET))
    assert attempts == len(T._RATE_LIMIT_WAITS) + 1 and len(waits) == 3
    assert _is_transient_provider_error(exc)


def test_a_stream_reset_on_a_built_in_provider_is_left_alone():
    attempts, _waits, exc = _drive(lambda: _bad_request(STREAM_RESET), model="gpt-5")
    assert attempts == 1 and "BadRequest" in type(exc).__name__


def test_upstream_request_failed_is_not_retried_but_explained():
    """Three jobs in five minutes each died on it within seconds — persistent,
    so the fix is the sentence, not the ladder."""
    attempts, _waits, _exc = _drive(lambda: _bad_request("OpenAIException - Upstream request failed"))
    assert attempts == 1
    assert 't("error.custom.upstreamFailed")' in _ts_function("categorizeError")
    assert "Upstream request failed" in EN["error.custom.upstreamFailed"]


# ── 3. the TIMEOUT line says which clock ran out ────────────────────────────

def _timeout(status: int):
    exc = litellm.Timeout(message="timed out", model="m", llm_provider="openai")
    exc.status_code = status
    return exc


def test_a_gateway_504_is_logged_as_the_gateways(caplog):
    with caplog.at_level(logging.WARNING, logger="app.translator"):
        _drive(lambda: _timeout(504), model="gpt-5")
    lines = [r.getMessage() for r in caplog.records if "TIMEOUT" in r.getMessage()]
    assert lines and all("HTTP 504" in line and "within" not in line for line in lines), lines


def test_our_own_read_timeout_is_logged_with_our_number(caplog):
    with caplog.at_level(logging.WARNING, logger="app.translator"):
        _drive(lambda: _timeout(408), model="gpt-5")
    lines = [r.getMessage() for r in caplog.records if "TIMEOUT" in r.getMessage()]
    assert lines and all(f"within {T._timeout_for('gpt-5')}s" in line for line in lines), lines


# ── 4. the bug report carries the endpoint's tuning, never its address ──────

def test_the_app_state_carries_the_custom_endpoint_tuning():
    body = MAIN_TS.split("async function collectAppState(", 1)[1].split("\n}\n", 1)[0]
    block = body[body.index("custom_endpoint:"):]
    block = block[:block.index("}")]
    for field in ("mode", "timeout_s", "parallel", "max_blocks", "retries", "min_wait_s"):
        assert f"{field}:" in block, field
    assert "baseUrl" not in block and "base_url" not in block, "the address names someone's server"
