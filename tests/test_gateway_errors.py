"""Gateway errors in front of a provider (D-688).

docs/CUSTOM_ENDPOINT_TRANSPORT_INVESTIGATION.md, measured with
scripts/diag/probe_custom_gateway_errors.py against litellm 1.91.3, then
corrected against a user's real log:

  F1  Cloudflare's 520-524 were not handled. A plain-text 52x reaches Libyx as a
      bare `APIError` (not retried at all); a REAL Cloudflare 524 says "A timeout
      occurred", which litellm maps to `Timeout` with status 408 — retried four
      times, identically, ~2 minutes apart.
  F2  Retry-After was never honoured. The parser read `exc.response.headers`,
      which litellm leaves empty; a header lives on
      `exc.litellm_response_headers`, and Cloudflare puts `retry_after` in the
      JSON body as well.
  F3  One failing batch on a custom endpoint was 12 requests, and every batch
      of the chapter paid them before anything stopped.

The rule each test pins, in one line each:
  * 520-523 get the ladder; 525/526 do not.
  * 524 is asked ONCE, whatever class litellm gave it, and the batch is split —
    never resent unchanged — with the size that got through remembered.
  * Retry-After is read where it actually is, on 5xx as well as 429, capped.
  * On a custom endpoint a sustained provider error ends the chapter after one
    ladder, recoverable.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

import app.translator as T
from app.jobs import _ensure_litellm, _is_transient_provider_error, _provider_outage_cause
from app.translator import RescueProviderOutage

litellm = _ensure_litellm()
T._ensure_litellm()

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _forget_learned_batch_sizes():
    T._LEARNED_MAX_BLOCKS.clear()
    yield
    T._LEARNED_MAX_BLOCKS.clear()


def _bare(status: int, headers: dict | None = None) -> Exception:
    """What litellm's catch-all arm constructs for a code it has no branch for."""
    exc = litellm.APIError(
        status_code=status, message=f"upstream said {status}",
        llm_provider="openai", model="m", request=None)
    if headers is not None:
        exc.litellm_response_headers = httpx.Headers(headers)
    return exc


def _with_headers(exc: Exception, headers: dict) -> Exception:
    exc.litellm_response_headers = httpx.Headers(headers)
    return exc


def _cloudflare_524_as_litellm_maps_it() -> Exception:
    """The real shape: `Timeout` (status 408) raised while handling the
    provider's own exception, which is the one that carries 524."""
    try:
        raise _bare(524)
    except Exception:
        try:
            raise litellm.Timeout(
                message="OpenAIException - Error code: 524 - {'title': 'Error 524: "
                        "A timeout occurred', 'retry_after': 120}",
                model="m", llm_provider="openai")
        except litellm.Timeout as mapped:
            return mapped


def _drive(exc_factory, model: str = "claude-opus-4-8"):
    """One `_acompletion_with_backoff` against a stub that always raises.

    Returns (attempts, the retry waits, what reached the caller). Sleeps are
    recorded, not slept; the sub-second adaptive pre-call delay is filtered out.
    """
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
                model=model, messages=[{"role": "user", "content": "x"}],
                _caller="test"))
    finally:
        litellm.acompletion = orig
        T.asyncio.sleep = real_sleep
    return calls["n"], [w for w in slept if w >= 1.0], caught.value


def _make_batch(n: int) -> list[dict]:
    return [{"id": i, "html": f"<p>block {i}</p>"} for i in range(n)]


def _ok(blocks: list[dict]) -> list[dict]:
    return [{"id": b["id"], "html": f"<p>ok {b['id']}</p>"} for b in blocks]


# ── F1: 520-523 wait it out, 524 does not ───────────────────────────────────

@pytest.mark.parametrize("status", [520, 521, 522, 523])
def test_an_origin_side_cloudflare_error_gets_the_whole_ladder(status):
    attempts, waits, exc = _drive(lambda: _bare(status))
    assert attempts == len(T._RATE_LIMIT_WAITS) + 1
    assert len(waits) == 3
    assert getattr(exc, "status_code", None) == status
    assert _is_transient_provider_error(_bare(status))


@pytest.mark.parametrize("status", [525, 526])
def test_a_tls_failure_at_the_gateway_is_not_retried(status):
    attempts, waits, _exc = _drive(lambda: _bare(status))
    assert attempts == 1 and waits == []
    assert not _is_transient_provider_error(_bare(status))


def test_a_gateway_timeout_is_asked_exactly_once():
    attempts, waits, exc = _drive(lambda: _bare(524))
    assert attempts == 1, f"{attempts} identical long requests for a 524"
    assert waits == []
    assert isinstance(exc, T.GatewayTimeoutError)
    assert exc.status_code == 524


def test_the_real_cloudflare_524_is_asked_exactly_once():
    """The shape from the user's log. litellm raised `Timeout` with status 408,
    so a check on the raised object alone saw no 524 and the ladder resent it."""
    sample = _cloudflare_524_as_litellm_maps_it()
    assert isinstance(sample, litellm.Timeout) and sample.status_code != 524
    attempts, waits, exc = _drive(_cloudflare_524_as_litellm_maps_it)
    assert attempts == 1 and waits == []
    assert isinstance(exc, T.GatewayTimeoutError)


def test_an_ordinary_timeout_is_still_retried():
    """The context walk must not turn every Timeout into a gateway timeout."""
    attempts, waits, exc = _drive(
        lambda: litellm.Timeout(message="Request timed out.", model="m", llm_provider="openai"))
    assert attempts == len(T._RATE_LIMIT_WAITS) + 1
    assert not isinstance(exc, T.GatewayTimeoutError)


def test_524_can_never_join_the_retry_set():
    assert T._GATEWAY_TIMEOUT_STATUS not in T._RETRYABLE_UPSTREAM_STATUS


def test_a_gateway_timeout_reads_as_a_provider_fault_everywhere():
    """Member of the tuple, so every rescue site ends the job recoverable rather
    than stamping the block — and the batch-side predicate agrees."""
    exc = T.GatewayTimeoutError("gateway timeout (HTTP 524)")
    assert isinstance(exc, T._PROVIDER_ERRORS)
    assert _is_transient_provider_error(exc)


# ── F1: the batch loops split on 524 and never resend a batch unchanged ─────

def test_translate_batch_splits_on_524_and_remembers_the_size():
    sent: list[tuple[int, ...]] = []

    async def gateway(blocks, *args, **kwargs):
        sent.append(tuple(b["id"] for b in blocks))
        if len(blocks) > 2:
            raise T.GatewayTimeoutError("gateway timeout (HTTP 524)")
        return _ok(blocks)

    async def run():
        with patch("app.translator._request_translations", side_effect=gateway):
            return await T._translate_batch(_make_batch(8), "Swedish", "custom/m", None, "")

    result = asyncio.run(run())
    assert sorted(t["id"] for t in result) == list(range(8))
    assert len(sent) == len(set(sent)), f"a batch was resent unchanged: {sent}"
    # 8 → 4 → 2+2; the right-hand 4 is already known too big, so it is split
    # without being sent → 2+2.
    assert len(sent) == 6, sent
    assert T._max_blocks_for("custom/m") == 2


def test_a_gateway_that_times_out_on_everything_costs_log_n_requests():
    """The case the split must not make worse than before: a gateway that 524s
    at every size. Walking the whole split tree is 2n-1 requests of ~125 s each
    (15 for 8 blocks, measured); halving down one branch and stopping at a
    single paragraph is log2(n)+1, then a recoverable pause."""
    sent: list[int] = []

    async def gateway(blocks, *args, **kwargs):
        sent.append(len(blocks))
        raise T.GatewayTimeoutError("gateway timeout (HTTP 524)")

    async def run():
        with patch("app.translator._request_translations", side_effect=gateway):
            return await T._translate_batch(_make_batch(8), "Swedish", "custom/m", None, "")

    with pytest.raises(RescueProviderOutage):
        asyncio.run(run())
    assert sent == [8, 4, 2, 1], sent


def test_polish_batch_splits_on_524_too():
    sent: list[tuple[int, ...]] = []

    async def gateway(blocks, *args, **kwargs):
        sent.append(tuple(b["id"] for b in blocks))
        if len(blocks) > 2:
            raise T.GatewayTimeoutError("gateway timeout (HTTP 524)")
        return _ok(blocks)

    async def run():
        with patch("app.translator._request_polish", side_effect=gateway):
            return await T._polish_batch(_make_batch(8), "Swedish", "standard", "custom/m", None, "")

    result = asyncio.run(run())
    assert sorted(t["id"] for t in result) == list(range(8))
    assert len(sent) == len(set(sent)), f"a batch was resent unchanged: {sent}"


def test_the_learned_ceiling_only_ever_lowers():
    assert T._learn_gateway_batch_ceiling("m", 32) == 16
    assert T._learn_gateway_batch_ceiling("m", 64) == 16
    assert T._learn_gateway_batch_ceiling("m", 4) == 2
    assert T._learn_gateway_batch_ceiling("m", 1) == 1
    assert T._max_blocks_for("other") == T._MAX_BLOCKS_PER_BATCH


def test_the_rest_of_the_chapter_uses_the_lowered_size(monkeypatch):
    """Read per batch, not once per chapter — otherwise every remaining batch of
    the chapter re-earns the 524 at the old size."""
    model = "mistral/mistral-small-latest"
    monkeypatch.setattr(T, "_MAX_BLOCKS_PER_BATCH", 8)
    sizes: list[int] = []

    async def batch(blocks, *args, **kwargs):
        sizes.append(len(blocks))
        if len(sizes) == 1:
            T._learn_gateway_batch_ceiling(model, 8)
        return [{"id": b["id"], "html": f"<em>{b['html']}</em>"} for b in blocks]

    paras = "".join(f"<p>Paragraph {i}.</p>" for i in range(12))
    xhtml = (f"<?xml version='1.0' encoding='utf-8'?><html xmlns='http://www.w3.org/1999/xhtml'>"
             f"<body>{paras}</body></html>").encode()
    with patch("app.translator._translate_batch", new=batch), \
         patch("app.translator._translate_single_block", new=AsyncMock(return_value=None)):
        asyncio.run(T.translate_chapter(
            xhtml_bytes=xhtml, target_language="Swedish", model=model,
            glossary=None, prev_summary=""))
    assert sizes == [8, 4], sizes


def test_a_single_paragraph_that_still_times_out_pauses_the_job_recoverable():
    chapter = ("<?xml version='1.0' encoding='utf-8'?><html xmlns='http://www.w3.org/1999/xhtml'>"
               "<body><p>One paragraph with enough text to translate.</p></body></html>").encode()
    with patch("app.translator._translate_batch", new=AsyncMock(return_value=None)), \
         patch("app.translator._translate_single_block",
               new=AsyncMock(side_effect=T.GatewayTimeoutError("gateway timeout (HTTP 524)"))):
        with pytest.raises(RescueProviderOutage):
            asyncio.run(T.translate_chapter(
                xhtml_bytes=chapter, target_language="Swedish", model="custom/m",
                glossary=None, prev_summary=""))


def test_the_pause_says_gateway_timeout_not_rate_limit():
    try:
        try:
            raise T.GatewayTimeoutError("gateway timeout (HTTP 524)")
        except T.GatewayTimeoutError as inner:
            raise RescueProviderOutage(str(inner)) from inner
    except RescueProviderOutage as outer:
        cause, guidance, _daily, key = _provider_outage_cause(outer, resume_action="Resume")
    assert key == "error.outage.gatewayTimeout"
    assert "524" in cause and "Resume" in guidance
    en = json.loads((ROOT / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert "{{current}}" in en[key] and "{{done}}" in en[key]


# ── F2: Retry-After ─────────────────────────────────────────────────────────

def test_retry_after_on_a_503_is_honoured():
    def unavailable():
        return _with_headers(
            litellm.ServiceUnavailableError(message="busy", llm_provider="openai", model="m"),
            {"retry-after": "120"})

    _attempts, waits, _exc = _drive(unavailable)
    assert waits == [120.0, 120.0, 120.0], waits


def test_retry_after_survives_normalising_an_unclassified_502():
    _attempts, waits, _exc = _drive(lambda: _bare(502, {"Retry-After": "60"}))
    assert len(waits) == 3 and all(w >= 60.0 for w in waits), waits


def test_a_cloudflare_retry_after_in_the_body_is_honoured():
    """The user's log: Cloudflare's 502 body carries `'retry_after': 60`."""
    def bad_gateway():
        return litellm.BadGatewayError(
            message="OpenAIException - Error code: 502 - {'title': 'Error 502: Bad gateway', "
                    "'retryable': True, 'retry_after': 60}",
            llm_provider="openai", model="m")

    _attempts, waits, _exc = _drive(bad_gateway)
    assert len(waits) == 3 and all(w >= 60.0 for w in waits), waits


def test_retry_after_is_capped():
    def rate_limited():
        return _with_headers(
            litellm.RateLimitError(message="slow down", llm_provider="openai", model="m"),
            {"retry-after": "3600"})

    _attempts, waits, _exc = _drive(rate_limited)
    assert waits == [T._RETRY_AFTER_CAP_S] * 3, waits


def test_the_parser_reads_where_the_value_actually_is_and_rejects_the_rest():
    parse = T._parse_retry_after_seconds
    assert parse(SimpleNamespace(litellm_response_headers=httpx.Headers({"Retry-After": "7.5"}))) == 7.5
    assert parse(SimpleNamespace(litellm_response_headers=None,
                                 response=SimpleNamespace(headers={"retry-after": "4"}))) == 4.0
    assert parse(RuntimeError('{"retry_after": 45, "retryable": true}')) == 45.0
    for raw in ("Wed, 21 Oct 2026 07:28:00 GMT", "-1", "nan", ""):
        assert parse(SimpleNamespace(litellm_response_headers=httpx.Headers({"retry-after": raw}))) is None
    assert parse(RuntimeError("no hint in here")) is None


# The body a real Gemini 429 carries. Google states the wait as a protobuf
# Duration inside RetryInfo — camelCase, quoted, unit suffix — and sends no
# Retry-After header at all, so this string is the ONLY hint there is.
_GEMINI_429_BODY = {
    "error": {
        "code": 429,
        "message": "You exceeded your current quota, please check your plan and "
                   "billing details.",
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{
                 "quotaMetric": "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_requests",
                 "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                 "quotaValue": "50"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo",
             "retryDelay": "34s"},
        ],
    }
}


def test_googles_retry_delay_is_read_where_google_actually_puts_it():
    """Gemini's wait lives in RetryInfo, not in a header and not in snake_case.

    Until this was read, every Gemini 429 fell through to the blind 10/30/60 s
    ladder — and Gemini sends no x-ratelimit-* headers either, so that was
    Libyx ignoring the only thing Google says about when to come back.
    """
    parse = T._parse_retry_after_seconds
    # json.dumps (double quotes) and a Python dict repr (single quotes) are both
    # shapes litellm's message text has been seen in.
    assert parse(RuntimeError(json.dumps(_GEMINI_429_BODY))) == 34.0
    assert parse(RuntimeError(str(_GEMINI_429_BODY))) == 34.0
    # Fractions are legal Durations.
    assert parse(RuntimeError('"retryDelay": "1.5s"')) == 1.5


def test_the_retry_delay_pattern_stays_narrow():
    """A Duration without its unit is some other key's number, not a wait.

    The `s` is the whole guard: drop it and any quoted digit string next to a
    key that happens to contain "retryDelay" would stall a run.
    """
    parse = T._parse_retry_after_seconds
    for raw in ('"retryDelay": "34"',        # no unit — not a Duration
                '"retryDelay": 34',          # unquoted — not the shape Google sends
                '"retryDelayMs": "34s"',     # different key, matched only by prefix
                '"quotaValue": "50"'):       # a quota size, never a wait
        assert parse(RuntimeError(raw)) is None, raw


def test_googles_retry_delay_reaches_the_ladder():
    """End to end: a real Gemini 429 makes the ladder wait what Google asked.

    The parser alone proves nothing — the value has to survive
    `RateLimitError` and the max(jittered, hint) choice to change any wait.
    """
    def rate_limited():
        return litellm.RateLimitError(
            message=json.dumps(_GEMINI_429_BODY), llm_provider="gemini",
            model="gemini/gemini-3.5-flash-lite")

    _attempts, waits, _exc = _drive(
        rate_limited, model="gemini/gemini-3.5-flash-lite")
    # 34 s beats the 10 s rung (jittered to at most 13 s) and the 30 s one
    # (at most 39 s — so only the floor is asserted there); the 60 s rung wins.
    assert waits[0] == 34.0, waits
    assert waits[1] >= 34.0, waits
    assert waits[-1] >= 60.0, waits


# ── The litellm contract, on the wire ───────────────────────────────────────

_CLOUDFLARE_524 = {
    "title": "Error 524: A timeout occurred", "status": 524, "error_code": 524,
    "detail": "The origin web server did not return a complete response within "
              "the 120-second Proxy Read Timeout window.",
    "cloudflare_error": True, "retryable": True, "retry_after": 120,
}


@pytest.fixture
def gateway():
    """A local server answering every POST with the status and body it is told to."""
    state: dict = {"code": 429, "retry_after": "90", "json": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            payload = (json.dumps(state["json"]).encode() if state["json"] is not None
                       else b"<html>error</html>")
            self.send_response(state["code"])
            self.send_header("Content-Type",
                             "application/json" if state["json"] is not None else "text/html")
            if state["retry_after"]:
                self.send_header("Retry-After", state["retry_after"])
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield state, f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


def _wire_error(base_url: str) -> Exception:
    async def call():
        await litellm.acompletion(
            model="openai/m", api_base=base_url, api_key="test", max_retries=0,
            timeout=10, messages=[{"role": "user", "content": "x"}])

    with pytest.raises(Exception) as caught:
        asyncio.run(call())
    return caught.value


def test_on_the_wire_retry_after_is_where_the_parser_looks(gateway):
    """Pins litellm's half: if a bump moves the header again, this fails rather
    than the ladder silently going back to ignoring every Retry-After."""
    state, base = gateway
    for code in (429, 503):
        state["code"] = code
        assert T._parse_retry_after_seconds(_wire_error(base)) == 90.0, code


def test_on_the_wire_a_plain_524_is_recognised(gateway):
    state, base = gateway
    state["code"] = 524
    assert T._gateway_timeout(_wire_error(base)) is not None


def test_on_the_wire_a_cloudflare_524_is_recognised_and_its_body_read(gateway):
    """The shape the user's gateway actually sent: JSON body, no header."""
    state, base = gateway
    state.update(code=524, retry_after=None, json=_CLOUDFLARE_524)
    exc = _wire_error(base)
    assert isinstance(exc, litellm.Timeout), "litellm's mapping moved — revisit F1"
    assert T._gateway_timeout(exc) is not None
    assert T._parse_retry_after_seconds(exc) == 120.0


# ── F3: a custom endpoint stops after one ladder ────────────────────────────

def _unavailable():
    return litellm.ServiceUnavailableError(message="503", llm_provider="openai", model="m")


def test_custom_translate_batch_stops_the_chapter_after_one_ladder():
    """In the user's log a 429 "usage limit reached" cost 12 requests per batch,
    batch after batch, until they cancelled. Now: one ladder, then the chapter
    ends recoverable instead of starting the next batch into the same wall."""
    calls = {"n": 0}

    async def down(blocks, *args, **kwargs):
        calls["n"] += 1
        raise _unavailable()

    async def run():
        with patch("app.translator._request_translations", side_effect=down):
            return await T._translate_batch(_make_batch(4), "Swedish", "custom/m", None, "")

    with pytest.raises(RescueProviderOutage):
        asyncio.run(run())
    assert calls["n"] == 1


def test_custom_polish_batch_stops_after_one_ladder():
    calls = {"n": 0}

    async def down(blocks, *args, **kwargs):
        calls["n"] += 1
        raise _unavailable()

    async def run():
        with patch("app.translator._request_polish", side_effect=down):
            return await T._polish_batch(_make_batch(4), "Swedish", "standard", "custom/m", None, "")

    assert asyncio.run(run()) is None
    assert calls["n"] == 1


def test_a_built_in_provider_keeps_its_three_ladders():
    """Deliberately unchanged until an outage run shows whether the second and
    third ladder ever rescue a batch on a built-in provider."""
    calls = {"n": 0}

    async def down(blocks, *args, **kwargs):
        calls["n"] += 1
        raise _unavailable()

    async def run():
        with patch("app.translator._request_translations", side_effect=down):
            return await T._translate_batch(_make_batch(4), "Swedish", "gpt-5", None, "")

    assert asyncio.run(run()) is None
    assert calls["n"] == T._MAX_RETRIES + 1
