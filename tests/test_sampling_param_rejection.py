"""Temperature the provider refuses: the id-based strip, and the 400 fallback.

Two defects, one user report (2026-07-30): GPT-5.6 reached through a user's own
OpenAI-compatible proxy took the run's temperature all the way to OpenAI, which
answered *"Only the default (1) is supported"*. The user raised the slider to
1.0 to get the book to start.

The cause is that the reasoning classification reads the model id, and only
`openai/` was stripped from it, so `openrouter/openai/gpt-5.6-sol` and
`custom/gpt-5.6-sol` both slipped past a guard that catches the bare id.
`openrouter/openai/…` is fixed at the source (it *is* the OpenAI model, always).
`custom/…` deliberately is not — a user's own server may host a model merely
named after an OpenAI one, and that model may well accept temperature — so it
is covered reactively instead: the provider names the parameter in its 400, we
drop that parameter and retry once.

End-to-end cases run against a mock OpenAI-compatible server on loopback, same
harness and style as tests/test_custom_endpoint.py.
"""

from __future__ import annotations

import asyncio
import json
import http.server
import socketserver
import threading

import pytest

from app import custom_endpoint as ce
from app.translator import (
    _LEARNED_UNSUPPORTED_PARAMS,
    _bare_openai_model,
    _drop_rejected_sampling_params,
    _is_bad_request,
    _normalize_openai_reasoning_kwargs,
    _openai_reasoning_effort,
    _openai_uses_max_completion_tokens,
    _rejected_sampling_params,
)


def run(coro):
    return asyncio.run(coro)


# The message OpenAI actually returns, verbatim — the string this whole
# mechanism is matched against. If OpenAI rewords it, this test is the one that
# should fail, not a user's book run.
OPENAI_REJECTION = (
    "Unsupported value: 'temperature' does not support 0.3 with this model. "
    "Only the default (1) is supported."
)


@pytest.fixture(autouse=True)
def _forget_learned_params():
    """The learned blocklist is process-global; keep it from leaking between
    tests (a stale entry would make a later test pass for the wrong reason)."""
    _LEARNED_UNSUPPORTED_PARAMS.clear()
    yield
    _LEARNED_UNSUPPORTED_PARAMS.clear()


# ── B: the id-based classification ───────────────────────────────────────────


@pytest.mark.parametrize("model_id", [
    "gpt-5.6-sol",
    "openai/gpt-5.6-sol",
    "openrouter/openai/gpt-5.6-sol",   # the gap this fixes
    "openrouter/openai/gpt-5.5",
    "openrouter/openai/o3",
])
def test_openai_reasoning_models_are_classified_through_every_routing_prefix(model_id):
    """OpenRouter hands the request to OpenAI, which rejects a non-default
    temperature exactly as it does on a direct call — so the id must classify
    the same through either route."""
    assert _openai_uses_max_completion_tokens(model_id) is True
    assert _openai_reasoning_effort(model_id) == "low"

    kwargs = {"temperature": 0.3, "top_p": 0.9, "max_tokens": 16}
    _normalize_openai_reasoning_kwargs(model_id, kwargs)
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs
    assert kwargs["reasoning_effort"] == "low"


@pytest.mark.parametrize("model_id,expected", [
    ("openrouter/openai/gpt-5.6-sol", "gpt-5.6-sol"),
    ("openai/gpt-5.6-sol",            "gpt-5.6-sol"),
    ("OpenRouter/OpenAI/GPT-5.5",     "gpt-5.5"),
    ("gpt-4.1",                       "gpt-4.1"),
    ("custom/gpt-5.6-sol",            "custom/gpt-5.6-sol"),
])
def test_only_openai_routing_prefixes_are_stripped(model_id, expected):
    assert _bare_openai_model(model_id) == expected


@pytest.mark.parametrize("model_id", [
    "openrouter/deepseek/deepseek-v4-flash",
    "openrouter/meta-llama/llama-4-maverick",
    "openrouter/google/gemini-2.5-flash",
    "gpt-4.1",
    "claude-sonnet-4-6",
])
def test_non_openai_reasoning_models_keep_their_temperature(model_id):
    """The prefix strip must not widen to models routed *through* OpenRouter
    that are not OpenAI's — DeepSeek and Llama take a temperature."""
    kwargs = {"temperature": 0.3}
    _normalize_openai_reasoning_kwargs(model_id, kwargs)
    assert kwargs["temperature"] == 0.3


def test_a_custom_id_is_left_to_the_reactive_path_on_purpose():
    """Not an oversight: the app cannot know what a user's own server serves
    under the name `gpt-5.6-sol`, and a local model of that name may honour
    temperature. The 400 fallback settles it with evidence instead."""
    kwargs = {"temperature": 0.3}
    _normalize_openai_reasoning_kwargs("custom/gpt-5.6-sol", kwargs)
    assert kwargs["temperature"] == 0.3


# ── A: reading the rejection out of the provider's 400 ───────────────────────


@pytest.mark.parametrize("message,expected", [
    (OPENAI_REJECTION, ("temperature",)),
    ("temperature is deprecated for this model", ("temperature",)),          # Anthropic
    ("Unsupported value: 'top_p' does not support 0.9", ("top_p",)),
    ("temperature and top_p are not supported", ("temperature", "top_p")),
    # Names no sampling param → not ours, must propagate untouched.
    ("Unsupported parameter: 'max_tokens' is not supported with this model. "
     "Use 'max_completion_tokens' instead.", ()),
    # Names one, but carries no rejection marker → a value complaint, not a
    # refusal; retrying without the field is not the answer.
    ("temperature must be between 0 and 2", ()),
    ("Rate limit reached for gpt-5.6-sol", ()),
])
def test_rejection_is_read_from_the_message(message, expected):
    assert _rejected_sampling_params(message) == expected


class _FakeBadRequest(Exception):
    status_code = 400


class _BadRequestError(Exception):
    """litellm's class name, without importing litellm's exception tree."""


@pytest.mark.parametrize("exc,expected", [
    (_FakeBadRequest("boom"), True),
    (_BadRequestError("boom"), True),
    (TimeoutError("boom"), False),
    (ValueError("boom"), False),
])
def test_only_a_400_can_trigger_the_retry(exc, expected):
    assert _is_bad_request(exc) is expected


def test_the_rejected_param_is_dropped_and_remembered():
    kwargs = {"model": "custom/gpt-5.6-sol", "temperature": 0.3, "max_tokens": 16}
    dropped = _drop_rejected_sampling_params(_FakeBadRequest(OPENAI_REJECTION), kwargs)

    assert dropped == ("temperature",)
    assert "temperature" not in kwargs
    assert kwargs["max_tokens"] == 16, "only the named param goes"
    assert _LEARNED_UNSUPPORTED_PARAMS["custom/gpt-5.6-sol"] == {"temperature"}


def test_a_temperature_of_zero_still_counts_as_present():
    """0.0 is falsy; a membership test is the only correct check here."""
    kwargs = {"model": "custom/m", "temperature": 0.0}
    assert _drop_rejected_sampling_params(
        _FakeBadRequest(OPENAI_REJECTION), kwargs) == ("temperature",)


def test_no_retry_when_the_named_param_was_not_being_sent():
    """The retry would rebuild the identical request and fail identically —
    so an empty return is what stops a pointless second call."""
    kwargs = {"model": "custom/m", "max_tokens": 16}
    assert _drop_rejected_sampling_params(_FakeBadRequest(OPENAI_REJECTION), kwargs) == ()
    assert _LEARNED_UNSUPPORTED_PARAMS == {}


def test_an_unrelated_400_is_not_swallowed():
    exc = _FakeBadRequest("Unsupported parameter: 'max_tokens' is not supported")
    kwargs = {"model": "custom/m", "temperature": 0.3}
    assert _drop_rejected_sampling_params(exc, kwargs) == ()
    assert kwargs["temperature"] == 0.3, "an unrelated 400 changes nothing"


# ── A, end to end: mock OpenAI-compatible server that refuses temperature ────


class _Handler(http.server.BaseHTTPRequestHandler):
    """Answers like OpenAI behind a proxy: 400 on any temperature ≠ 1."""

    def log_message(self, *args):  # keep pytest output clean
        pass

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"null")
        self.server.seen.append(body)
        temp = body.get("temperature") if isinstance(body, dict) else None
        if temp is not None and temp != 1:
            self._json(400, {"error": {
                "message": OPENAI_REJECTION,
                "type": "invalid_request_error",
                "param": "temperature",
                "code": "unsupported_value",
            }})
            return
        self._json(200, {
            "id": "chatcmpl-mock", "object": "chat.completion", "created": 1,
            "model": "gpt-5.6-sol",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7,
                      "total_tokens": 18},
        })


@pytest.fixture
def refusing_server(monkeypatch):
    httpd = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    httpd.seen = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv(
        "LIBYX_CUSTOM_BASE_URL", f"http://127.0.0.1:{httpd.server_address[1]}/v1")
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_LOCAL)
    monkeypatch.delenv("LIBYX_CUSTOM_API_KEY", raising=False)
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_a_refused_temperature_costs_one_retry_not_the_run(refusing_server):
    """A proxy whose model name means nothing to litellm: the refusal can only
    come back over the wire, as a real 400. Before this, that 400 ended the
    phase."""
    from app.translator import _acompletion_with_backoff

    resp = run(_acompletion_with_backoff(
        _caller="test",
        model="custom/proxied-model",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        temperature=0.3,
    ))

    assert resp.choices[0].message.content == "ok"
    assert len(refusing_server.seen) == 2, "one refused call, one retry"
    assert refusing_server.seen[0]["temperature"] == 0.3
    assert "temperature" not in refusing_server.seen[1]


def test_the_reported_case_survives_whichever_layer_refuses(refusing_server):
    """The user's actual id — `custom/gpt-5.6-sol` — end to end.

    Deliberately does NOT pin *who* refuses. litellm 1.91.3 validates the gpt-5
    family itself and can raise UnsupportedParamsError ("Only temperature=1 is
    supported") without a round-trip — that wording is what the user reported
    seeing — but whether it does depends on which model-cost map that process
    loaded, so the same call is refused locally in one run and by the server in
    the next. Measured both ways while writing this test. The fallback catches
    either, and what Libyx actually owes the user is this: the run completes,
    and the model never sees the temperature it refuses.
    """
    from app.translator import _acompletion_with_backoff

    resp = run(_acompletion_with_backoff(
        _caller="test",
        model="custom/gpt-5.6-sol",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        temperature=0.3,
    ))

    assert resp.choices[0].message.content == "ok"
    assert len(refusing_server.seen) <= 2, "at most one refused call plus the retry"
    assert "temperature" not in refusing_server.seen[-1], (
        "the call that succeeded still carried the refused parameter"
    )


def test_the_refusal_is_learned_so_the_next_chapter_pays_nothing(refusing_server):
    """A book is one call per chapter. Re-discovering the refusal every time
    would double the request count for the whole run."""
    from app.translator import _acompletion_with_backoff

    for _ in range(3):
        run(_acompletion_with_backoff(
            _caller="test", model="custom/proxied-model",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16, temperature=0.3))

    assert len(refusing_server.seen) == 4, (
        "expected 2 calls for the first chapter and 1 for each of the next two"
    )
    assert all("temperature" not in body for body in refusing_server.seen[1:])


def test_a_model_that_accepts_temperature_keeps_it(refusing_server):
    """The fallback must stay reactive: nothing is stripped pre-emptively, so a
    server that honours the knob still gets it."""
    from app.translator import _acompletion_with_backoff

    run(_acompletion_with_backoff(
        _caller="test", model="custom/local-model",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16, temperature=1))

    assert refusing_server.seen[0]["temperature"] == 1
    assert _LEARNED_UNSUPPORTED_PARAMS == {}
