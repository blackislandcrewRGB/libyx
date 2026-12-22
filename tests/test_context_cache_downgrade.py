"""F2/F3 — a key with no context-cache storage must not kill the run.

Google's free tier reports `TotalCachedContentStorageTokensPerModelFreeTier …
limit=0` on the cachedContents *create*, which happens before generateContent —
so every realtime call died before translating a line (session 204, user report;
docs/GEMINI_FREE_TIER_CACHE_INVESTIGATION.md).

The guard that matters most here is the NARROWNESS of the trigger: a paid key
must never reach the downgrade, because dropping its cache measured +82% on
input cost. Several tests below exist only to hold that line.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy

import pytest

from app.jobs import _is_unavailable_quota_error
from app.translator import (
    _LEARNED_NO_CONTEXT_CACHE,
    _build_system_message,
    _disable_context_cache,
    _is_context_cache_quota_error,
    _strip_cache_control,
)

FREE_TIER_429 = (
    "litellm.RateLimitError: GeminiException - {\"error\": {\"code\": 429, "
    "\"message\": \"TotalCachedContentStorageTokensPerModelFreeTier limit "
    "exceeded for model gemini-3.5-flash-lite: limit=0, requested=2548\", "
    "\"status\": \"RESOURCE_EXHAUSTED\"}}"
)

GEMINI = "gemini/gemini-3.5-flash-lite"


@pytest.fixture(autouse=True)
def _clear_learned():
    _LEARNED_NO_CONTEXT_CACHE.clear()
    yield
    _LEARNED_NO_CONTEXT_CACHE.clear()


def _gemini_kwargs() -> dict:
    """A call shaped exactly like realtime translate builds it."""
    return {
        "model": GEMINI,
        "messages": [
            _build_system_message("system prompt " * 100, GEMINI),
            {"role": "user", "content": "{\"blocks\": []}"},
        ],
    }


# ---------- the error classifier ------------------------------------------

def test_recognises_the_reported_error():
    assert _is_context_cache_quota_error(Exception(FREE_TIER_429))


@pytest.mark.parametrize("other", [
    # A per-minute spike. Retrying DOES help — stripping the cache here would
    # cost a paid user their 90% discount for nothing.
    "RateLimitError: 429 Resource has been exhausted (e.g. check quota).",
    # A daily quota. Also transient, also must not strip.
    "generate_requests_per_model_per_day limit exceeded: limit=200",
    # A token-per-minute quota that merely mentions caching-adjacent words.
    "InputTokensPerModelPerMinute limit exceeded for model gemini-3.5-flash",
    "",
])
def test_leaves_every_other_rate_limit_alone(other):
    assert not _is_context_cache_quota_error(Exception(other))


# ---------- stripping ------------------------------------------------------

def test_strip_removes_the_marker_and_reports_it():
    kwargs = _gemini_kwargs()
    assert any(
        "cache_control" in b for b in kwargs["messages"][0]["content"]
    ), "fixture must start WITH a cache_control marker or it proves nothing"

    assert _strip_cache_control(kwargs) is True
    assert not any("cache_control" in b for b in kwargs["messages"][0]["content"])


def test_strip_keeps_the_prompt_text_intact():
    """The padding is real translation guidance, not filler — it must survive."""
    kwargs = _gemini_kwargs()
    before = [b["text"] for b in kwargs["messages"][0]["content"]]
    _strip_cache_control(kwargs)
    assert [b["text"] for b in kwargs["messages"][0]["content"]] == before


def test_strip_reports_false_when_there_was_nothing_to_remove():
    """False means 'a retry would fail identically' — the caller must not make one."""
    kwargs = {"model": "gpt-5.6-sol", "messages": [
        {"role": "system", "content": "plain string content"},
        {"role": "user", "content": "hi"},
    ]}
    assert _strip_cache_control(kwargs) is False


def test_strip_survives_messages_shapes_it_does_not_own():
    assert _strip_cache_control({"model": GEMINI}) is False
    assert _strip_cache_control({"messages": None}) is False
    assert _strip_cache_control({"messages": ["not a dict"]}) is False


# ---------- the decision ---------------------------------------------------

def test_downgrade_fires_and_is_remembered():
    kwargs = _gemini_kwargs()
    assert _disable_context_cache(Exception(FREE_TIER_429), kwargs) is True
    assert GEMINI in _LEARNED_NO_CONTEXT_CACHE


def test_downgrade_does_not_fire_on_an_ordinary_rate_limit():
    """The load-bearing test: a paid key's cache must survive a 429 spike."""
    kwargs = _gemini_kwargs()
    exc = Exception("RateLimitError: 429 Resource has been exhausted.")
    assert _disable_context_cache(exc, kwargs) is False
    assert any("cache_control" in b for b in kwargs["messages"][0]["content"])
    assert not _LEARNED_NO_CONTEXT_CACHE


def test_downgrade_does_not_fire_twice_on_the_same_call():
    """Second time there is nothing left to strip, so a retry would be wasted."""
    kwargs = _gemini_kwargs()
    assert _disable_context_cache(Exception(FREE_TIER_429), kwargs) is True
    assert _disable_context_cache(Exception(FREE_TIER_429), kwargs) is False


# ---------- wiring ---------------------------------------------------------

def _recording_provider(monkeypatch):
    """Stand in for the wire: record every request, 429 the ones that ask to
    cache — exactly as a free-tier Google key behaves.

    Records rather than merely raising, so the assertions are about what the
    model actually received on each attempt, not about the mock's own control
    flow.
    """
    import litellm

    seen: list[dict] = []

    async def fake_acompletion(**kwargs):
        seen.append(deepcopy(kwargs))
        asks_to_cache = any(
            isinstance(b, dict) and "cache_control" in b
            for m in kwargs.get("messages", [])
            for b in (m.get("content") if isinstance(m.get("content"), list) else [])
        )
        if asks_to_cache:
            raise litellm.RateLimitError(
                message=FREE_TIER_429, model=kwargs.get("model", ""),
                llm_provider="gemini",
            )
        return litellm.ModelResponse(**{
            "id": "x", "object": "chat.completion", "created": 0,
            "model": kwargs.get("model", ""),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        })

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setattr("app.translator._compute_adaptive_delay", lambda _m: 0.0)
    return seen


def _cache_control_seen(request: dict) -> bool:
    return any(
        isinstance(b, dict) and "cache_control" in b
        for m in request.get("messages", [])
        for b in (m.get("content") if isinstance(m.get("content"), list) else [])
    )


def test_a_free_tier_key_costs_one_wasted_call_not_the_run(monkeypatch):
    """The reported bug, end to end through the real call path.

    Guards the coupling and not just the helper: four decisions in this repo
    shipped dead because every test called the function directly and none
    proved the call site reached it (D-235, D-249, D-265). A substring check on
    the source cannot do that — it survives `if False and …`.
    """
    from app.translator import _acompletion_with_backoff

    seen = _recording_provider(monkeypatch)
    resp = asyncio.run(_acompletion_with_backoff(
        _caller="test", model=GEMINI, messages=_gemini_kwargs()["messages"],
        max_tokens=16,
    ))

    assert resp.choices[0].message.content == "ok", "the run must complete"
    assert len(seen) == 2, "one refused call, one immediate retry"
    assert _cache_control_seen(seen[0]), "first attempt should have asked to cache"
    assert not _cache_control_seen(seen[1]), "retry must drop cache_control"
    # The padding is real translation guidance — the retry must not lose it.
    assert seen[1]["messages"][0]["content"][0]["text"] == \
        seen[0]["messages"][0]["content"][0]["text"]


def test_the_rest_of_the_book_does_not_re_earn_the_429(monkeypatch):
    """The learned shortcut: one wasted call per process, not per chapter."""
    from app.translator import _acompletion_with_backoff

    seen = _recording_provider(monkeypatch)
    for _ in range(3):
        asyncio.run(_acompletion_with_backoff(
            _caller="test", model=GEMINI, messages=_gemini_kwargs()["messages"],
            max_tokens=16,
        ))

    assert len(seen) == 4, "1 refused + 1 retry, then 2 clean calls"
    assert [_cache_control_seen(s) for s in seen] == [True, False, False, False]


def test_a_concurrent_burst_does_not_all_pay_the_429(monkeypatch):
    """Libyx always runs Google 6-wide, so the learned shortcut has to survive
    a burst — not just sequential calls.

    Measured on a real free-tier key before this was fixed: 24 gathered calls
    produced 23 downgrades, because the pre-loop check runs before the
    semaphore and every coroutine cleared it at gather time.
    """
    from app.translator import _acompletion_with_backoff

    seen = _recording_provider(monkeypatch)

    async def burst():
        await asyncio.gather(*[
            _acompletion_with_backoff(
                _caller="test", model=GEMINI,
                messages=_gemini_kwargs()["messages"], max_tokens=16,
            )
            for _ in range(12)
        ])

    asyncio.run(burst())

    refused = sum(1 for s in seen if _cache_control_seen(s))
    assert refused < 12, (
        f"{refused}/12 calls each earned their own 429 — the learned "
        "shortcut is not reaching calls already queued on the semaphore"
    )


def test_a_paid_key_is_never_downgraded(monkeypatch):
    """The load-bearing guard, through the call path.

    Dropping a paid key's cache measured +82% on input cost — so a provider
    that answers normally must keep cache_control on every single call.
    """
    import litellm

    from app.translator import _acompletion_with_backoff

    seen: list[dict] = []

    async def paid_provider(**kwargs):
        seen.append(deepcopy(kwargs))
        return litellm.ModelResponse(**{
            "id": "x", "object": "chat.completion", "created": 0,
            "model": kwargs.get("model", ""),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        })

    monkeypatch.setattr(litellm, "acompletion", paid_provider)
    monkeypatch.setattr("app.translator._compute_adaptive_delay", lambda _m: 0.0)
    for _ in range(3):
        asyncio.run(_acompletion_with_backoff(
            _caller="test", model=GEMINI, messages=_gemini_kwargs()["messages"],
            max_tokens=16,
        ))

    assert len(seen) == 3, "no retries — nothing was refused"
    assert all(_cache_control_seen(s) for s in seen)
    assert not _LEARNED_NO_CONTEXT_CACHE


# ---------- F3: the guidance ----------------------------------------------

def test_zero_limit_is_recognised_as_unavailable():
    assert _is_unavailable_quota_error(Exception(FREE_TIER_429))


def test_a_model_absent_from_the_free_tier_is_recognised():
    """Verbatim from a real free-tier key (session 204). Gemini 3.1 Pro is
    0 RPM / 0 TPM / 0 RPD there — not throttled, simply not included.

    Note the separator: Google writes `limit: 0` here and `limit=0` on the
    cache refusal. The first version of the regex accepted only `=` and missed
    this one, which is the case a user is likelier to hit.
    """
    pro = (
        "Quota exceeded for metric: generativelanguage.googleapis.com/"
        "generate_content_free_tier_requests, limit: 0, model: gemini-3.1-pro"
    )
    assert _is_unavailable_quota_error(Exception(pro))


@pytest.mark.parametrize("exhausted", [
    "generate_requests_per_model_per_day limit exceeded: limit=200",
    "limit=1000, requested=2548",
    "RateLimitError: 429 Resource has been exhausted.",
    # Gemini 3.6 Flash on free tier: 20 RPD. A real limit that runs out —
    # "wait for the reset" is correct advice, so this must NOT match.
    "generate_content_free_tier_requests, limit: 20, model: gemini-3.6-flash",
])
def test_an_exhausted_quota_is_not_an_unavailable_one(exhausted):
    """A real limit that ran out still gets 'wait and retry' — it clears."""
    assert not _is_unavailable_quota_error(Exception(exhausted))


@pytest.mark.parametrize("not_zero", ["limit=05, requested=9", "limit: 0.5", "limit=07"])
def test_zero_limit_is_not_confused_by_a_longer_number(not_zero):
    """A leading zero is not a zero limit."""
    assert not _is_unavailable_quota_error(Exception(not_zero))


def test_guidance_for_a_zero_limit_does_not_tell_the_user_to_wait():
    import inspect

    from app import jobs

    # The four cause branches moved from _abort_recoverable_rescue into the
    # shared _provider_outage_cause when the realtime abort learned to name its
    # cause too (F2). Same property, now asserted for both callers at once.
    src = inspect.getsource(jobs._provider_outage_cause)
    assert "_is_unavailable_quota_error(exc)" in src, "F3 classifier not wired"
    assert "Waiting will not clear this one" in jobs._ZERO_LIMIT_GUIDANCE


def test_the_guidance_does_not_send_a_free_tier_user_to_batch():
    """Batch is a paid Gemini feature (Tier 1+), so it is not an escape from a
    zero-limit quota — and this message reaches free-tier keys most often.
    Suggesting a mode that also cannot run is worse than suggesting none."""
    import inspect

    from app import jobs

    assert "batch" not in jobs._ZERO_LIMIT_GUIDANCE.lower(), (
        "zero-limit guidance must not recommend Batch mode"
    )
    # ...and the branch must actually serve that constant, not a copy.
    assert "_ZERO_LIMIT_GUIDANCE" in inspect.getsource(jobs._provider_outage_cause)
