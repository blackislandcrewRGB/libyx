"""Custom OpenAI-compatible endpoint: config, routing and the wire contract.

The end-to-end cases run against a mock OpenAI-compatible server on loopback —
no network, no API key, no real model. That is deliberate and not a shortcut:
the claims being defended are about what *litellm* puts on the wire at the
pinned version (1.91.3), and a mock is the only way to assert the exact request
path, the exact Authorization header and the exact JSON body. Three of these
were measured to contradict the external research this feature was scoped from,
so they are pinned here rather than trusted.

Style follows tests/test_cli_sidecar.py: sync test functions wrapping
asyncio.run, since pytest-asyncio is not configured in pyproject.toml.
"""

from __future__ import annotations

import asyncio
import json
import http.server
import socketserver
import threading
import time

import pytest

from app import custom_endpoint as ce
from app.llm_cache import _pad_system_prompt_for_cache
from app.translator import (
    _coerce_json_object,
    _max_blocks_for,
    _max_output_tokens_for,
    _provider_from_model,
    _timeout_for,
)


def run(coro):
    return asyncio.run(coro)


# ── mock OpenAI-compatible server ────────────────────────────────────────────


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep pytest output clean
        pass

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.server.seen.append({"method": "GET", "path": self.path,
                                 "headers": dict(self.headers), "body": None})
        # Exact match, not endswith: a server that mounts its API at /v1 does
        # not answer /v1/anything-else/models, and the "no catalog here" test
        # depends on that 404.
        if self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": "mock-model", "object": "model"},
                {"id": "other-model", "object": "model"}]})
            return
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        self.server.seen.append({"method": "POST", "path": self.path,
                                 "headers": dict(self.headers), "body": body})
        self._json(200, {
            "id": "chatcmpl-mock", "object": "chat.completion", "created": 1,
            "model": "mock-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant",
                                     "content": '{"translations": []}'}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7,
                      "total_tokens": 18},
        })


class _MockServer:
    def __init__(self):
        self.httpd = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
        self.httpd.seen = []
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    @property
    def seen(self):
        return self.httpd.seen

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = _MockServer()
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def configured(server, monkeypatch):
    """Point the app at the mock server, in local mode."""
    monkeypatch.setenv("LIBYX_CUSTOM_BASE_URL", server.base_url)
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_LOCAL)
    monkeypatch.delenv("LIBYX_CUSTOM_API_KEY", raising=False)
    return server


# ── URL normalisation ────────────────────────────────────────────────────────


@pytest.mark.parametrize("raw,expected", [
    # The three shapes measured against litellm 1.91.3: it normalises a trailing
    # slash itself but neither adds a missing /v1 nor collapses a doubled one.
    ("http://localhost:11434/v1",   "http://localhost:11434/v1"),
    ("http://localhost:11434/v1/",  "http://localhost:11434/v1"),
    ("http://localhost:11434",      "http://localhost:11434/v1"),
    ("http://localhost:11434/v1/v1", "http://localhost:11434/v1"),
    ("http://localhost:11434/V1",   "http://localhost:11434/v1"),
    ("  http://localhost:11434  ",  "http://localhost:11434/v1"),
    # No scheme typed — the overwhelmingly common paste. http, not https,
    # because the case is a local server.
    ("localhost:1234",              "http://localhost:1234/v1"),
    # Path-prefixed gateways keep their prefix and gain exactly one /v1.
    ("https://gw.example.com/llm",  "https://gw.example.com/llm/v1"),
    # Query strings are meaningless on a base URL and break path joining.
    ("https://h.example/v1?k=1",    "https://h.example/v1"),
    # Not usable → empty, so callers can treat it as "not configured".
    ("",                            ""),
    ("   ",                         ""),
    ("ftp://localhost/v1",          ""),
    ("file:///etc/passwd",          ""),
    # An IPv6 literal keeps its brackets — urlsplit().hostname strips them.
    ("http://[::1]:8080",           "http://[::1]:8080/v1"),
    # A malformed port is not a usable address.
    ("http://host:notaport/v1",     ""),
])
def test_normalize_base_url(raw, expected):
    assert ce.normalize_base_url(raw) == expected


@pytest.mark.parametrize("raw", [
    "https://user:sk-secret123@gw.example.com/v1",
    "https://sk-token@gw.example.com/v1",
    "http://admin:hunter2@192.168.1.50:1234",
])
def test_credentials_in_the_url_never_survive_normalisation(raw):
    """A base URL is not treated as a secret, so it must not carry one.

    It is formatted into ModelUnavailableError messages (app/model_preflight.py)
    which reach job_state.error and from there the bug report, and into
    sidecar.log — none of which is key-redacted, while the Settings copy
    promises keys are stripped from a report. The authority is rebuilt from
    hostname/port so carrying userinfo is structurally impossible rather than
    something to remember. src/main.ts rejects such a URL outright with an
    explanation; this is the fail-safe behind that.
    """
    out = ce.normalize_base_url(raw)
    assert out, "a credentialed URL should still normalise to a usable address"
    assert "@" not in out
    for secret in ("sk-secret123", "sk-token", "hunter2", "admin", "user"):
        assert secret not in out


@pytest.mark.parametrize("url,local", [
    ("http://localhost:11434/v1", True),
    ("http://127.0.0.1:8080/v1", True),
    ("http://192.168.1.50:1234/v1", True),
    ("http://10.0.0.4/v1", True),
    ("http://172.16.0.9/v1", True),
    ("http://172.31.255.1/v1", True),
    ("http://mac-studio.local:1234/v1", True),
    # 172.32 is outside the private range — must not be treated as LAN.
    ("http://172.32.0.1/v1", False),
    ("https://api.together.xyz/v1", False),
    ("https://api.groq.com/openai/v1", False),
])
def test_looks_local(url, local):
    assert ce.looks_local(url) is local


def test_plaintext_remote_flagged_but_lan_is_not():
    assert ce.is_plaintext_remote("http://cheap-gpu.example.com/v1") is True
    assert ce.is_plaintext_remote("http://192.168.1.50:1234/v1") is False
    assert ce.is_plaintext_remote("https://cheap-gpu.example.com/v1") is False


# ── model ids ────────────────────────────────────────────────────────────────


def test_id_helpers_keep_slashes_in_the_model_name():
    assert ce.is_custom_model("custom/qwen3:8b") is True
    assert ce.is_custom_model("gpt-4.1") is False
    assert ce.is_custom_model("") is False
    assert ce.is_custom_model(None) is False
    # Only the one known prefix is stripped — the model name may contain slashes.
    assert ce.bare_model("custom/meta-llama/Llama-3.3-70B") == "meta-llama/Llama-3.3-70B"
    assert ce.to_litellm_model("custom/meta-llama/Llama-3.3-70B") == "openai/meta-llama/Llama-3.3-70B"


def test_custom_id_is_not_mistaken_for_openai():
    """The id-shape decision, guarded.

    An `openai/` prefix would make llm_cache._is_openai_model true, and the
    system prompt would be padded past OpenAI's auto-cache threshold with a
    7047-char block — for a cache a user's endpoint does not have. It would also
    pick OpenAI's concurrency and timeout. Everything downstream must see
    `custom`.
    """
    assert _provider_from_model("custom/gpt-oss-120b") == ce.CUSTOM_PROVIDER
    # Even when the hosted model is literally named after another provider.
    assert _provider_from_model("custom/claude-clone") == ce.CUSTOM_PROVIDER
    assert _provider_from_model("custom/gemini-ish") == ce.CUSTOM_PROVIDER


def test_no_cache_padding_for_a_custom_endpoint():
    prompt = "x" * 600
    assert _pad_system_prompt_for_cache(prompt, "custom/llama-3.3-70b") == prompt
    # Control: a real OpenAI id still gets padded, so the test would catch the
    # padding being disabled for everyone.
    assert len(_pad_system_prompt_for_cache(prompt, "openai/gpt-4.1")) > 4200


# ── tuning ───────────────────────────────────────────────────────────────────


def test_local_mode_timeout_is_long_enough_to_be_usable(configured, monkeypatch):
    """The stock 120s default would time out every call on a local model.

    A local model generates 10-55 tok/s, so one full reply is minutes. This is
    the difference between the local path working and not working at all.
    """
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_LOCAL)
    assert _timeout_for("custom/qwen3:8b") == 1800.0
    # Unrelated models keep their own values — a provider's own override where
    # it has one (OpenAI gained 300s for GPT-5.6's reasoning, see
    # test_openai_reasoning_timeout.py) and the stock default where it does not.
    assert _timeout_for("gpt-4.1") == 1200.0
    assert _timeout_for("gemini/gemini-3.1-pro-preview") == 120.0
    assert _timeout_for("claude-sonnet-5") == 300.0


def test_cloud_mode_gets_its_own_shorter_timeout(configured, monkeypatch):
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_CLOUD)
    assert _timeout_for("custom/llama-3.3-70b") == 600.0


def test_batch_size_and_token_cap_move_together(configured, monkeypatch):
    """A token cap below what the batch needs truncates the reply mid-JSON.

    That fails the parse and sends the whole batch to paid per-block rescue, so
    the two numbers must never be tuned independently.
    """
    for mode in (ce.MODE_LOCAL, ce.MODE_CLOUD):
        monkeypatch.setenv("LIBYX_CUSTOM_MODE", mode)
        blocks = _max_blocks_for("custom/m")
        tokens = _max_output_tokens_for("custom/m")
        assert tokens / blocks >= 375, (
            f"{mode}: {tokens} tokens for {blocks} blocks leaves under 375 "
            f"tokens per block — a long paragraph would truncate the reply")
    # Stock models are untouched.
    assert _max_blocks_for("gpt-4.1") == 64
    assert _max_output_tokens_for("gpt-4.1") == 16000


def test_unconfigured_custom_id_falls_back_to_the_safe_tuning(monkeypatch):
    monkeypatch.delenv("LIBYX_CUSTOM_BASE_URL", raising=False)
    assert ce.endpoint_config() is None
    assert _timeout_for("custom/m") == 1800.0  # local = conservative


# ── the key leak ─────────────────────────────────────────────────────────────


def test_dummy_key_is_used_when_the_endpoint_is_keyless(configured):
    cfg = ce.endpoint_config()
    assert cfg is not None
    # Non-empty: the upstream openai client raises client-side without one, so
    # a keyless local server still needs something sent.
    assert cfg.api_key == ce._DUMMY_KEY


def test_configured_key_wins_over_the_dummy(configured, monkeypatch):
    monkeypatch.setenv("LIBYX_CUSTOM_API_KEY", "sk-together-real")
    assert ce.endpoint_config().api_key == "sk-together-real"


def test_overrides_always_carry_an_explicit_api_key(configured, monkeypatch):
    """The regression guard for the credential leak.

    litellm's openai route falls back to OPENAI_API_KEY from the environment,
    and the Tauri shell injects the user's real OpenAI key into the sidecar env
    on every run. If `api_key` is ever dropped from these overrides, the user's
    paid OpenAI key is posted to whatever host they typed.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-REAL-openai-key")
    overrides = ce.litellm_overrides("custom/mock-model")
    assert overrides["api_key"] == ce._DUMMY_KEY
    assert overrides["api_key"] != "sk-REAL-openai-key"
    assert overrides["model"] == "openai/mock-model"
    assert overrides["api_base"] == ce.endpoint_config().base_url
    # Non-custom models must not be rerouted at all.
    assert ce.litellm_overrides("gpt-4.1") == {}


def test_no_overrides_when_nothing_is_configured(monkeypatch):
    monkeypatch.delenv("LIBYX_CUSTOM_BASE_URL", raising=False)
    assert ce.litellm_overrides("custom/m") == {}


# ── the wire contract, end to end ────────────────────────────────────────────


def test_call_reaches_the_endpoint_with_the_right_route_and_key(configured, monkeypatch):
    """Full path through the real backoff wrapper against the mock server."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-REAL-openai-key-must-not-leak")
    from app.translator import _acompletion_with_backoff

    resp = run(_acompletion_with_backoff(
        _caller="test",
        model="custom/mock-model",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=_max_output_tokens_for("custom/mock-model"),
    ))

    posts = [r for r in configured.seen if r["method"] == "POST"]
    assert len(posts) == 1, "expected exactly one request, no retries"
    req = posts[0]
    # litellm appends /chat/completions to the base URL; we own the /v1.
    assert req["path"] == "/v1/chat/completions"
    # The bare model id, not the custom/ or openai/ form.
    assert req["body"]["model"] == "mock-model"
    assert req["body"]["max_tokens"] == 8000
    auth = {k.lower(): v for k, v in req["headers"].items()}["authorization"]
    assert auth == f"Bearer {ce._DUMMY_KEY}"
    assert "sk-REAL-openai-key-must-not-leak" not in auth
    # The server's usage block survives onto the response.
    assert resp.usage.prompt_tokens == 11


def test_litellm_sends_no_parameters_a_minimal_server_would_reject(configured):
    """Measured at 1.91.3: exactly {model, messages, max_tokens} goes out.

    Minimal OpenAI-compatible servers reject unknown fields with a 400, so a
    future litellm bump that starts injecting `user`, `metadata` or
    `stream_options` would break every endpoint at once. Pinned here because it
    would otherwise only show up as a user's bug report.
    """
    from app.translator import _acompletion_with_backoff

    run(_acompletion_with_backoff(
        _caller="test", model="custom/mock-model",
        messages=[{"role": "user", "content": "hi"}], max_tokens=16,
    ))
    body = [r for r in configured.seen if r["method"] == "POST"][0]["body"]
    assert set(body) <= {"model", "messages", "max_tokens", "timeout"}


# ── preflight ────────────────────────────────────────────────────────────────


def test_preflight_accepts_a_model_the_server_lists(configured):
    from app.model_preflight import check_custom_model

    status = run(check_custom_model("custom/mock-model", want_batch=False))
    assert status.state == "live"


def test_preflight_names_what_the_server_actually_serves(configured):
    """The most common failure after shipping this feature is a model-name
    mismatch. Listing the real ids turns it into a one-click fix."""
    from app.model_preflight import check_custom_model

    status = run(check_custom_model("custom/typo-model", want_batch=False))
    assert status.state == "dead"
    assert "does not serve" in status.reason
    assert "custom/mock-model" in status.suggestions


def test_preflight_reports_a_stopped_server_as_dead_and_fast(monkeypatch):
    """Diverges from the module's fail-open rule on purpose.

    Connection-refused surfaces as InternalServerError, which the retry wrapper
    treats as transient — so without this, "the server isn't running" would cost
    the full 10/30/60s backoff on every call instead of one clear error.
    """
    from app.model_preflight import check_custom_model

    # Port 1 on loopback: nothing listens there, and the refusal is immediate.
    monkeypatch.setenv("LIBYX_CUSTOM_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_LOCAL)
    status = run(check_custom_model("custom/whatever", want_batch=False))
    assert status.state == "dead"
    assert "nothing answered" in status.reason


def test_preflight_refuses_batch_on_a_custom_endpoint(configured):
    from app.model_preflight import check_custom_model

    status = run(check_custom_model("custom/mock-model", want_batch=True))
    assert status.state == "dead"
    assert "batch" in status.reason.lower()


def test_preflight_fails_when_no_endpoint_is_configured(monkeypatch):
    from app.model_preflight import check_custom_model

    monkeypatch.delenv("LIBYX_CUSTOM_BASE_URL", raising=False)
    status = run(check_custom_model("custom/m", want_batch=False))
    assert status.state == "dead"
    assert "Settings" in status.reason


def test_catalog_of_a_server_without_a_models_endpoint_is_inconclusive(monkeypatch):
    """Several OpenAI-compatible servers do not implement /models. A 404 there
    must never be read as "the model is dead" — only as "no information"."""
    from app.model_preflight import fetch_custom_catalog

    server = _MockServer()
    try:
        state, ids = fetch_custom_catalog(f"{server.base_url}/nope", "k")
        assert state == "unknown"
        assert ids == ()
    finally:
        server.close()


class _SlowCatalog(_Handler):
    """Answers /models correctly, just not quickly."""

    def do_GET(self):
        time.sleep(0.6)
        super().do_GET()


class _HtmlCatalog(_Handler):
    """Answers /models with a gateway's HTML instead of JSON."""

    def do_GET(self):
        body = b"<html><body>502 Bad Gateway</body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _serve(handler):
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    httpd.seen = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/v1"


@pytest.mark.parametrize("handler,label", [(_SlowCatalog, "slow"),
                                           (_HtmlCatalog, "non-JSON")])
def test_a_slow_or_unparseable_catalog_is_inconclusive_not_unreachable(
        monkeypatch, handler, label):
    """A hosted proxy listing a few hundred models can take longer than the
    budget, and a gateway can answer /models with its own HTML. Both were read
    as "nothing is listening" — which then refused the job and told the user
    the server was not running and the address was wrong, three false claims
    about a server that was serving the model."""
    from app import model_preflight as mp

    monkeypatch.setattr(mp, "_CUSTOM_CATALOG_TIMEOUT", 0.3)
    httpd, base = _serve(handler)
    try:
        state, ids = mp.fetch_custom_catalog(base, "k")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert (state, ids) == ("unknown", ())


def test_a_slow_catalog_does_not_refuse_the_job(monkeypatch):
    """The verdict the user actually meets: inconclusive falls through to the
    probe, and `unknown` never blocks a run."""
    from app import model_preflight as mp

    monkeypatch.setattr(mp, "_CUSTOM_CATALOG_TIMEOUT", 0.3)
    httpd, base = _serve(_SlowCatalog)
    monkeypatch.setenv("LIBYX_CUSTOM_BASE_URL", base)
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_LOCAL)
    try:
        status = run(mp.check_custom_model("custom/mock-model", want_batch=False))
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert status.state != "dead"
    assert "nothing answered" not in status.reason


# ── bare-array rescue (P3) ───────────────────────────────────────────────────


def test_bare_top_level_array_is_rewrapped_not_crashed():
    """Documented small-model failure mode: the translations list without its
    envelope. Previously reached data.get("translations") and raised
    AttributeError, escaping translate_chapter's "never raises" contract and
    shipping the chapter in the source language with no markers."""
    parsed = [{"id": 1, "html": "<p>ett</p>"}, {"id": 2, "html": "<p>två</p>"}]
    assert _coerce_json_object(parsed) == {"translations": parsed}


def test_json_object_passes_through_unchanged():
    obj = {"translations": [{"id": 1, "html": "<p>x</p>"}]}
    assert _coerce_json_object(obj) is obj


@pytest.mark.parametrize("parsed", [
    ["just", "strings"],           # not translation records
    [{"no_id": 1}],                # dicts without an id
    [],                            # empty
    "a string",
    42,
    None,
])
def test_non_object_replies_return_none_rather_than_raising(parsed):
    assert _coerce_json_object(parsed) is None


# ── glossary: output ceiling on a custom endpoint ────────────────────────────


def _fake_completion(payload: str, finish_reason: str = "stop"):
    """Minimal stand-in for a litellm ModelResponse: the three attributes
    _call_json_schema reads (content, finish_reason, usage)."""
    class _Msg:
        content = payload
        tool_calls = None
    class _Choice:
        message = _Msg()
    _Choice.finish_reason = finish_reason
    class _Usage:
        completion_tokens = 10
    class _Resp:
        choices = [_Choice()]
        usage = _Usage()
    return _Resp()


def _capture_max_tokens(monkeypatch, model: str):
    """Run _call_json_schema against `model` and report the max_tokens that
    reached the provider call."""
    from app import glossary as g

    seen: dict = {}

    async def _fake(*, _caller, model, messages, max_tokens, **kw):
        seen["max_tokens"] = max_tokens
        return _fake_completion('{"ok": true}')

    monkeypatch.setattr(g, "_acompletion_with_backoff", _fake)
    monkeypatch.setattr(g, "_persist_usage_log", lambda *a, **k: None)
    run(g._call_json_schema(
        model=model, system_prompt="s", user_content="u",
        schema={"type": "object"}, schema_name="X",
        max_tokens=32000, caller="test",
    ))
    return seen["max_tokens"]


def test_glossary_asks_a_custom_endpoint_for_no_more_than_its_mode_allows(
    configured, monkeypatch
):
    """Pass 1a asks for 32000 output tokens; an unknown server may reject that
    outright rather than simply return less, and on a local model every output
    token is wall-clock time.

    Safe for Pass 1a specifically because _PASS1A_MAX_INPUT_CHARS was itself
    calibrated against an ~8k-token output ceiling (see its comment) — which is
    exactly what local mode allows, so the input side needs no second cut.
    """
    assert _capture_max_tokens(monkeypatch, "custom/qwen3:8b") == 8000
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_CLOUD)
    assert _capture_max_tokens(monkeypatch, "custom/qwen3:8b") == 12000


def test_a_chosen_longest_answer_raises_the_glossary_ceiling(configured, monkeypatch):
    """Field report 2026-11-23: "Longest answer" set to 128000, and Pass 1a
    still stopped at 32000 — six paid runs of a reasoning model behind a
    gateway, each cut off mid-thought. The setting's own text is "the most one
    request may write, thinking included"; the clamp made it min(pass, chosen),
    so a choice could only ever lower a glossary ceiling."""
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_CLOUD)
    monkeypatch.setenv("LIBYX_CUSTOM_MAX_TOKENS", "128000")
    assert _capture_max_tokens(monkeypatch, "custom/z-ai/glm-5.3:thinking") == 128000


def test_a_chosen_longest_answer_also_lowers_it(configured, monkeypatch):
    """The other direction the setting exists for: a server that refuses a
    large `max_tokens`. The glossary asks for 32000; the user's 20000 wins."""
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_CLOUD)
    monkeypatch.setenv("LIBYX_CUSTOM_MAX_TOKENS", "20000")
    assert _capture_max_tokens(monkeypatch, "custom/m") == 20000


def test_automatic_longest_answer_keeps_the_mode_clamp(configured, monkeypatch):
    """Untouched setting → exactly the old behaviour, so a local server that
    cannot absorb a 32000-token request is still protected."""
    monkeypatch.delenv("LIBYX_CUSTOM_MAX_TOKENS", raising=False)
    assert _capture_max_tokens(monkeypatch, "custom/m") == 8000


def test_a_chosen_longest_answer_never_reaches_a_built_in_model(monkeypatch):
    """The setting belongs to the custom endpoint; a built-in glossary model
    keeps its own ceiling even when the variable is set."""
    monkeypatch.setenv("LIBYX_CUSTOM_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("LIBYX_CUSTOM_MAX_TOKENS", "128000")
    assert _capture_max_tokens(monkeypatch, "claude-haiku-4-5-20251001") == 32000


@pytest.mark.parametrize("model", [
    "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gemini/gemini-3.6-flash",
])
def test_glossary_ceiling_is_untouched_for_built_in_models(model, monkeypatch):
    """The clamp keys off tuning_for(), which is None for every non-custom id."""
    assert _capture_max_tokens(monkeypatch, model) == 32000


def test_truncated_glossary_on_a_custom_endpoint_fails_instead_of_retrying(
    configured, monkeypatch
):
    """Retrying a truncation against a hard ceiling cannot succeed: the retry
    prompt appends the truncated reply plus a correction, so it asks for the
    same JSON from a LONGER prompt. On a local model that costs minutes to
    prove. Fail once, with something the user can act on."""
    from app import glossary as g

    calls = {"n": 0}

    async def _fake(*, _caller, model, messages, max_tokens, **kw):
        calls["n"] += 1
        return _fake_completion('{"trunc', finish_reason="length")

    monkeypatch.setattr(g, "_acompletion_with_backoff", _fake)
    monkeypatch.setattr(g, "_persist_usage_log", lambda *a, **k: None)
    with pytest.raises(g.GlossaryOutputTruncated) as exc:
        run(g._call_json_schema(
            model="custom/qwen3:8b", system_prompt="s", user_content="u",
            schema={"type": "object"}, schema_name="X",
            max_tokens=32000, caller="test", max_validation_retries=1,
        ))
    assert calls["n"] == 1, "must not spend a second call on a hard ceiling"
    assert "Auto-glossary" in str(exc.value)
