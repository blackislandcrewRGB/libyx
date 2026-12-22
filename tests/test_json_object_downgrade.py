"""json_schema → json_object downgrade for custom endpoints.

Measured basis: docs/JSON_OBJECT_FALLBACK_INVESTIGATION.md. The load-bearing
finding is that swapping the response_format alone does NOT work — the schema
has to travel in the prompt — so the tests pin both halves, plus the gate that
keeps every built-in provider out of this path.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from app import translator as tr


@pytest.fixture(autouse=True)
def _isolate_learning():
    tr._LEARNED_NO_JSON_SCHEMA.clear()
    tr._LEARNED_UNSUPPORTED_PARAMS.clear()
    yield
    tr._LEARNED_NO_JSON_SCHEMA.clear()
    tr._LEARNED_UNSUPPORTED_PARAMS.clear()


GROQ_400 = ("litellm.BadRequestError: OpenAIException - This model does not "
            "support response format `json_schema`. See supported models at "
            "https://console.groq.com/docs/structured-outputs#supported-models")

SCHEMA = {"type": "object", "properties": {"names": {"type": "array"}},
          "required": ["names"]}


class _BadRequest(Exception):
    status_code = 400


def _kwargs(model="custom/llama-3.3-70b-versatile", *, system="SYSTEM PROMPT"):
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "BOOK TEXT"},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "FastGlossary", "schema": SCHEMA,
                            "strict": False},
        },
    }


# ── the refusal matcher ───────────────────────────────────────────────────────

def test_matches_the_groq_refusal():
    assert tr._refuses_json_schema(GROQ_400)


def test_does_not_match_an_unrelated_400():
    # This one carries a rejection marker the sampling-param path looks for.
    # Downgrading the response format over a token-cap complaint would be wrong.
    assert not tr._refuses_json_schema(
        "Unsupported parameter: 'max_tokens' is not supported with this model")
    assert not tr._refuses_json_schema(
        "Unsupported value: 'temperature' does not support 0.3")


# ── the gate ──────────────────────────────────────────────────────────────────

def test_built_in_models_are_never_downgraded():
    for model in ("claude-sonnet-5", "gemini/gemini-3.6-flash", "gpt-5.6-terra",
                  "mistral/mistral-large-latest"):
        kw = _kwargs(model)
        assert tr._downgrade_response_format(_BadRequest(GROQ_400), kw) is False
        assert kw["response_format"]["type"] == "json_schema"
        assert kw["messages"][1]["content"] == "BOOK TEXT"


def test_custom_model_is_downgraded():
    kw = _kwargs()
    assert tr._downgrade_response_format(_BadRequest(GROQ_400), kw) is True
    assert kw["response_format"] == {"type": "json_object"}


# ── the half that a plain parameter swap would miss ───────────────────────────

def test_the_schema_travels_into_the_user_message():
    """Measured: json_object without the schema failed 2/2 (invented shape)."""
    kw = _kwargs()
    tr._downgrade_response_format(_BadRequest(GROQ_400), kw)
    user = kw["messages"][1]["content"]
    assert user.startswith("BOOK TEXT")
    assert json.dumps(SCHEMA, ensure_ascii=False) in user
    assert "do not rename, uppercase, or restructure" in user


def test_the_cached_system_prompt_is_untouched():
    """The prefix guard. cache_control rides on the system message
    (_build_system_message), so the schema must never be written there."""
    kw = _kwargs(system="STABLE CACHED PREFIX")
    before = dict(kw["messages"][0])
    tr._downgrade_response_format(_BadRequest(GROQ_400), kw)
    assert kw["messages"][0] == before
    assert "json" not in kw["messages"][0]["content"].lower()


def test_schema_lands_on_the_last_user_turn_of_a_correction_retry():
    """A validation retry appends assistant+user turns; the model answers the
    LAST one, so that is where the schema has to be."""
    kw = _kwargs()
    kw["messages"] += [
        {"role": "assistant", "content": "{}"},
        {"role": "user", "content": "CORRECTION"},
    ]
    tr._downgrade_response_format(_BadRequest(GROQ_400), kw)
    assert kw["messages"][1]["content"] == "BOOK TEXT"          # untouched
    assert kw["messages"][3]["content"].startswith("CORRECTION")
    assert json.dumps(SCHEMA, ensure_ascii=False) in kw["messages"][3]["content"]


# ── no-ops ────────────────────────────────────────────────────────────────────

def test_no_downgrade_without_a_json_schema_request():
    kw = _kwargs()
    kw.pop("response_format")
    assert tr._downgrade_response_format(_BadRequest(GROQ_400), kw) is False


def test_no_downgrade_on_a_non_400():
    kw = _kwargs()
    assert tr._downgrade_response_format(RuntimeError(GROQ_400), kw) is False
    assert kw["response_format"]["type"] == "json_schema"


def test_downgrade_is_idempotent():
    kw = _kwargs()
    tr._downgrade_response_format(_BadRequest(GROQ_400), kw)
    once = kw["messages"][1]["content"]
    assert tr._apply_json_object_downgrade(kw) is False
    assert kw["messages"][1]["content"] == once


# ── end to end through _acompletion_with_backoff ──────────────────────────────

def _run(coro):
    return asyncio.run(coro)


def test_one_retry_then_success_and_the_lesson_sticks(monkeypatch):
    """First call 400s, second succeeds downgraded — and the NEXT call for the
    same model skips the wasted 400 entirely."""
    seen: list[dict] = []

    class _FakeLitellm:
        RateLimitError = type("RateLimitError", (Exception,), {})
        Timeout = type("Timeout", (Exception,), {})

        @staticmethod
        async def acompletion(**kw):
            seen.append(kw)
            if kw.get("response_format", {}).get("type") == "json_schema":
                raise _BadRequest(GROQ_400)
            return "ok"

    monkeypatch.setattr(tr, "_ensure_litellm", lambda: _FakeLitellm)
    monkeypatch.setattr(tr, "_log_response_diagnostics", lambda *a, **k: None)
    monkeypatch.setattr(tr, "_compute_adaptive_delay", lambda *a, **k: 0)
    monkeypatch.setattr(tr, "_PROVIDER_ERRORS", (_FakeLitellm.RateLimitError,))

    assert _run(tr._acompletion_with_backoff(_caller="t", **_kwargs())) == "ok"
    assert [k["response_format"]["type"] for k in seen] == \
        ["json_schema", "json_object"]
    assert "custom/llama-3.3-70b-versatile" in tr._LEARNED_NO_JSON_SCHEMA

    seen.clear()
    assert _run(tr._acompletion_with_backoff(_caller="t", **_kwargs())) == "ok"
    assert [k["response_format"]["type"] for k in seen] == ["json_object"]
