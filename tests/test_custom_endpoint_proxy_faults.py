"""Three proxy faults from a user's log that D-688 did not cover (D-689).

docs/CUSTOM_ENDPOINT_TRANSPORT_INVESTIGATION.md §8:

  L1  A custom id NAMED like a Gemini got Libyx's Gemini thinking lever
      (`reasoning_effort`). litellm refuses that client-side for an unknown
      openai-route model — zero HTTP requests, measured — and nothing dropped it,
      so every glossary and translate call on that model died.
  L4  Glossary Pass 1a is one request over a sample of up to 150 000 characters.
      A gateway 524 there aborted the job; nothing could make the request smaller.
  L2  A proxy answered HTTP 200 with the content `Execution error`. It was read
      as a malformed model reply (a validation retry in translate, an abort in
      glossary) instead of as the provider fault it was.
"""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import pytest

import app.glossary as G
import app.translator as T
from app.jobs import _ensure_litellm

litellm = _ensure_litellm()
T._ensure_litellm()


@pytest.fixture(autouse=True)
def _forget_learned_params():
    T._LEARNED_UNSUPPORTED_PARAMS.clear()
    yield
    T._LEARNED_UNSUPPORTED_PARAMS.clear()


def _reply(content, prompt_tokens=0, completion_tokens=0):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        _hidden_params={},
    )


def _drive(responder, *, model="custom/m", **call_kwargs):
    """One `_acompletion_with_backoff` against a stub; returns (calls, waits, result|exc)."""
    slept: list[float] = []
    calls: list[dict] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(d, *a, **k):
        slept.append(float(d))
        return await real_sleep(0)

    async def stub(**kwargs):
        calls.append(dict(kwargs))
        return responder(len(calls), kwargs)

    orig = litellm.acompletion
    T.asyncio.sleep = fake_sleep
    litellm.acompletion = stub
    try:
        try:
            outcome = asyncio.run(T._acompletion_with_backoff(
                model=model, messages=[{"role": "user", "content": "x"}],
                _caller="test", **call_kwargs))
        except Exception as exc:  # noqa: BLE001 — the raised object is the answer
            outcome = exc
    finally:
        litellm.acompletion = orig
        T.asyncio.sleep = real_sleep
    return calls, [w for w in slept if w >= 1.0], outcome


def _client_side_refusal(param: str = "reasoning_effort") -> Exception:
    """The real object litellm raises — obtained without a network: it refuses
    before connecting (measured, zero requests), so the address is never used."""
    async def call():
        await litellm.acompletion(
            model="openai/gemini-3.5-flash", api_base="http://127.0.0.1:9/v1",
            api_key="test", max_retries=0, timeout=2,
            messages=[{"role": "user", "content": "x"}], **{param: "none"})

    with pytest.raises(Exception) as caught:
        asyncio.run(call())
    return caught.value


# ── L1: no name-based lever on a custom id, and a client-side refusal is dropped ──

@pytest.mark.parametrize("model", ["custom/gemini-3.5-flash", "custom/gemini-3.1-pro",
                                   "custom/gemini-2.5-flash"])
def test_a_custom_id_named_like_gemini_gets_no_gemini_lever(model):
    assert T._extraction_thinking_kwargs(model) == {}
    assert T._translate_thinking_kwargs(model) == {}


def test_a_real_gemini_keeps_its_lever():
    assert T._extraction_thinking_kwargs("gemini/gemini-3.6-flash") == {"reasoning_effort": "none"}
    assert T._translate_thinking_kwargs("gemini/gemini-3.6-flash") == {"reasoning_effort": "low"}


def test_the_refusal_is_client_side_and_names_the_param():
    exc = _client_side_refusal()
    assert "UnsupportedParams" in type(exc).__name__
    assert T._client_refused_params(exc) == ("reasoning_effort",)


def test_a_client_side_refusal_is_dropped_learned_and_retried_once():
    refusal = _client_side_refusal()

    def responder(n, kwargs):
        if "reasoning_effort" in kwargs:
            raise refusal
        return _reply('{"ok": true}', 5, 3)

    calls, waits, outcome = _drive(responder, reasoning_effort="none")
    assert not isinstance(outcome, Exception), outcome
    assert len(calls) == 2 and "reasoning_effort" not in calls[1]
    assert waits == []
    assert "reasoning_effort" in T._LEARNED_UNSUPPORTED_PARAMS["custom/m"]


def test_a_refusal_naming_a_load_bearing_param_is_not_dropped():
    """Dropping max_tokens would unbound the reply; the allowlist keeps the
    drop to levers whose absence only changes behaviour, never safety."""
    exc = litellm.UnsupportedParamsError(
        message="openai does not support parameters: ['max_tokens', 'response_format'], for model=m.",
        llm_provider="openai", model="m")
    kwargs = {"model": "custom/m", "max_tokens": 10, "response_format": {"type": "json_object"}}
    assert T._drop_client_refused_params(exc, kwargs) == ()
    assert "max_tokens" in kwargs and "response_format" in kwargs


def test_a_server_400_is_not_read_as_a_client_side_refusal():
    exc = litellm.BadRequestError(
        message="openai does not support parameters: ['reasoning_effort']",
        llm_provider="openai", model="m")
    assert T._client_refused_params(exc) == ()


# ── L4: Pass 1a asks again on a smaller sample after a gateway timeout ──────

def _chapters(n=20, size=10_000):
    return [("Word " * (size // 5))[:size] for _ in range(n)]


def test_a_gateway_timeout_halves_the_sample_and_asks_again():
    chapters = _chapters()
    sample = G.select_pass1a_samples(chapters, max_chars=150_000)
    asked: list[int] = []

    async def ask(text):
        asked.append(len(text))
        if len(text) > 80_000:
            raise T.GatewayTimeoutError("gateway timeout (HTTP 524)")
        return "answer"

    assert asyncio.run(G._ask_pass1a_shrinking_on_gateway_timeout(ask, sample, chapters)) == "answer"
    assert len(asked) == 2 and asked[1] <= asked[0] // 2 + 100, asked


def test_it_gives_up_after_the_last_shrink():
    chapters = _chapters()
    sample = G.select_pass1a_samples(chapters, max_chars=150_000)
    asked: list[int] = []

    async def ask(text):
        asked.append(len(text))
        raise T.GatewayTimeoutError("gateway timeout (HTTP 524)")

    with pytest.raises(T.GatewayTimeoutError):
        asyncio.run(G._ask_pass1a_shrinking_on_gateway_timeout(ask, sample, chapters))
    assert len(asked) == G._PASS1A_GATEWAY_SHRINKS + 1, asked


def test_other_errors_are_not_shrunk_for():
    chapters = _chapters()
    asked: list[int] = []

    async def ask(text):
        asked.append(len(text))
        raise litellm.ServiceUnavailableError(message="503", llm_provider="openai", model="m")

    with pytest.raises(litellm.ServiceUnavailableError):
        asyncio.run(G._ask_pass1a_shrinking_on_gateway_timeout(
            ask, G.select_pass1a_samples(chapters, max_chars=150_000), chapters))
    assert len(asked) == 1


def test_without_chapters_there_is_nothing_to_resample():
    async def ask(text):
        raise T.GatewayTimeoutError("gateway timeout (HTTP 524)")

    with pytest.raises(T.GatewayTimeoutError):
        asyncio.run(G._ask_pass1a_shrinking_on_gateway_timeout(ask, "x" * 1000, None))


def test_build_glossary_fast_routes_pass1a_through_it():
    src = inspect.getsource(G.build_glossary_fast)
    assert "_ask_pass1a_shrinking_on_gateway_timeout(" in src


# ── L2: an HTTP 200 carrying an error is a provider fault ───────────────────

@pytest.mark.parametrize("content,usage,expected", [
    ("Execution error", (0, 0), True),
    ("  Upstream error\n", (None, None), True),
    ('{"translations": []}', (0, 0), False),     # genuine JSON, server omits usage
    ("Execution error", (120, 4), False),         # the server counted a real prompt
    ("x" * 200, (0, 0), False),                   # too long to be a proxy's error line
    ("", (0, 0), False),                          # empty has its own handling
])
def test_what_counts_as_an_error_text_reply(content, usage, expected):
    assert (T._error_text_reply(_reply(content, *usage)) is not None) is expected


def test_a_json_call_on_a_custom_endpoint_retries_an_error_text_reply():
    def responder(n, kwargs):
        assert "_expects_json" not in kwargs, "the private flag leaked to litellm"
        return _reply("Execution error") if n < 3 else _reply('{"translations": []}', 10, 5)

    calls, waits, outcome = _drive(responder, _expects_json=True)
    assert not isinstance(outcome, Exception), outcome
    assert len(calls) == 3 and len(waits) == 2
    assert outcome.choices[0].message.content == '{"translations": []}'


def test_a_response_format_call_counts_as_expecting_json():
    calls, _waits, outcome = _drive(
        lambda n, kw: _reply("Execution error") if n == 1 else _reply('{"names": []}', 10, 5),
        response_format={"type": "json_object"})
    assert len(calls) == 2 and not isinstance(outcome, Exception)


def test_it_ends_as_a_provider_fault_when_it_never_clears():
    calls, _waits, outcome = _drive(lambda n, kw: _reply("Execution error"), _expects_json=True)
    assert len(calls) == len(T._RATE_LIMIT_WAITS) + 1
    assert isinstance(outcome, T._PROVIDER_ERRORS)
    assert "Execution error" in str(outcome)


@pytest.mark.parametrize("model,flag", [("gpt-5", True), ("custom/m", False)])
def test_left_alone_off_a_custom_endpoint_or_off_a_json_call(model, flag):
    kwargs = {"_expects_json": True} if flag else {}
    calls, _waits, outcome = _drive(lambda n, kw: _reply("Execution error"), model=model, **kwargs)
    assert len(calls) == 1
    assert outcome.choices[0].message.content == "Execution error"


def test_the_block_poster_declares_it_expects_json():
    assert "_expects_json=True" in inspect.getsource(T._post_blocks_to_llm)
