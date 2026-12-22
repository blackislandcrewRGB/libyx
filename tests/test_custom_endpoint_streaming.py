"""Streamed replies on a custom endpoint (D-693), against a local server.

Off unless the user turns it on. When on, the reply is streamed and reassembled
so every caller still receives an ordinary response. Measured against litellm
1.91.3, three proxy shapes fail silently and are the reason most of this file
exists: a server that ignores `stream` (empty reply, no error), a stream cut off
midway (partial text marked "stop", no error), and a trickle that no per-read
timeout bounds.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import app.translator as T
from app.jobs import _ensure_litellm, _is_transient_provider_error

litellm = _ensure_litellm()
T._ensure_litellm()

CONTENT = '{"translations": [{"id": 1, "html": "Hej"}]}'


def _chunk(delta, finish=None, usage=None) -> bytes:
    body = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        body["usage"] = usage
    return f"data: {json.dumps(body)}\n\n".encode()


@pytest.fixture
def server(monkeypatch):
    state: dict = {"mode": "ok", "requests": []}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _json(self, code: int, payload: dict):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append({k: req.get(k) for k in ("stream", "stream_options")})
            mode, streaming = state["mode"], bool(req.get("stream"))
            usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
            if not streaming or mode == "ignores_stream":
                return self._json(200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                                        "choices": [{"index": 0, "finish_reason": "stop",
                                                     "message": {"role": "assistant", "content": CONTENT}}],
                                        "usage": usage})
            if mode == "rejects_stream":
                return self._json(400, {"error": {"message": "stream is not supported by this server",
                                                  "type": "invalid_request_error"}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(_chunk({"role": "assistant", "content": CONTENT[:12]}))
            self.wfile.flush()
            if mode == "dies_midway":
                self.connection.shutdown(2)
                return
            if mode == "trickle":
                for _ in range(8):
                    time.sleep(0.4)
                    self.wfile.write(_chunk({"content": ""}))
                    self.wfile.flush()
            self.wfile.write(_chunk({"content": CONTENT[12:]}))
            self.wfile.write(_chunk({}, finish="length" if mode == "truncated" else "stop"))
            if (req.get("stream_options") or {}).get("include_usage"):
                self.wfile.write(_chunk({}, usage=usage))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("LIBYX_CUSTOM_BASE_URL", f"http://127.0.0.1:{httpd.server_address[1]}/v1")
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", "cloud")
    monkeypatch.setenv("LIBYX_CUSTOM_API_KEY", "test")
    monkeypatch.setenv("LIBYX_CUSTOM_STREAM", "on")
    for name in ("LIBYX_CUSTOM_RETRIES", "LIBYX_CUSTOM_MIN_WAIT_S", "LIBYX_CUSTOM_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    T._LEARNED_NO_STREAM.clear()
    try:
        yield state
    finally:
        T._LEARNED_NO_STREAM.clear()
        httpd.shutdown()
        httpd.server_close()


def _call(model="custom/m", **kwargs):
    real_sleep = asyncio.sleep

    async def no_wait(d, *a, **k):
        return await real_sleep(0)

    T.asyncio.sleep = no_wait
    try:
        return asyncio.run(T._acompletion_with_backoff(
            model=model, messages=[{"role": "user", "content": "x"}], _caller="test", **kwargs))
    finally:
        T.asyncio.sleep = real_sleep


def test_off_unless_turned_on(server, monkeypatch):
    monkeypatch.delenv("LIBYX_CUSTOM_STREAM")
    _call()
    assert server["requests"] == [{"stream": None, "stream_options": None}]


def test_a_streamed_reply_arrives_whole_with_real_usage(server):
    response = _call(_expects_json=True)
    assert server["requests"] == [{"stream": True, "stream_options": {"include_usage": True}}]
    assert response.choices[0].message.content == CONTENT
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (11, 7)


def test_a_real_truncation_still_reads_length(server):
    """Left to the batch loop's split, exactly as unstreamed — not retried here."""
    server["mode"] = "truncated"
    response = _call(_expects_json=True)
    assert len(server["requests"]) == 1
    assert response.choices[0].finish_reason == "length"


def test_a_server_that_ignores_stream_is_asked_again_unstreamed_and_remembered(server):
    server["mode"] = "ignores_stream"
    response = _call(_expects_json=True)
    assert response.choices[0].message.content == CONTENT
    assert [r["stream"] for r in server["requests"]] == [True, None]
    _call(_expects_json=True)
    assert [r["stream"] for r in server["requests"]] == [True, None, None], "not learned"


def test_a_server_that_refuses_stream_is_asked_again_unstreamed_and_remembered(server):
    server["mode"] = "rejects_stream"
    response = _call(_expects_json=True)
    assert response.choices[0].message.content == CONTENT
    assert [r["stream"] for r in server["requests"]] == [True, None]
    assert "custom/m" in T._LEARNED_NO_STREAM


def test_a_stream_cut_off_midway_is_a_retryable_fault(server, monkeypatch):
    server["mode"] = "dies_midway"
    monkeypatch.setenv("LIBYX_CUSTOM_RETRIES", "1")
    with pytest.raises(Exception) as caught:
        _call(_expects_json=True)
    assert len(server["requests"]) == 2, "retried once, as the user's setting says"
    assert _is_transient_provider_error(caught.value)
    assert "ended before it was complete" in str(caught.value)


def test_a_trickle_is_bounded_by_the_whole_call_not_per_read(server):
    server["mode"] = "trickle"
    wire = dict(model="openai/m", api_base=T.litellm_overrides("custom/m")["api_base"], api_key="test",
                max_retries=0, timeout=1, messages=[{"role": "user", "content": "x"}])
    started = time.monotonic()
    with pytest.raises(litellm.Timeout):
        asyncio.run(T._complete_maybe_streamed(litellm, wire, "custom/m", expects_json=True))
    assert time.monotonic() - started < 3


def test_never_on_a_built_in_provider(server):
    assert T._wants_stream("custom/m")
    assert not T._wants_stream("gpt-5")
