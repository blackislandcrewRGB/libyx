"""A custom endpoint behind a gateway: what does each gateway error do to a run?

Read-only probe for docs/CUSTOM_ENDPOINT_TRANSPORT_INVESTIGATION.md. A local
HTTP server plays a Cloudflare-fronted OpenAI-compatible gateway and the REAL
translator code is driven at it as a cloud-mode custom endpoint. Nothing leaves
the machine and nothing is billed. Backoff sleeps are recorded, not slept.

  A. per status: the class litellm maps it to, whether the ladder / the
     transient predicate would retry it, and where Retry-After ends up
  B. per status, end to end through `_translate_batch`: HTTP requests sent,
     the waits chosen, and what reaches the caller
  C. stream=True: does litellm reassemble it, and are the token counts real

Run: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/diag/probe_custom_gateway_errors.py
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

STATE: dict = {"code": 200, "retry_after": None, "hits": 0}
CONTENT = '{"translations":[{"id":1,"html":"Hej"}]}'


def _chunk(delta: dict, finish=None, usage=None) -> bytes:
    body = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        body["usage"] = usage
    return f"data: {json.dumps(body)}\n\n".encode()


class Gateway(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        STATE["hits"] += 1
        STATE["last_request"] = req
        code = STATE["code"]
        if code != 200:
            self.send_response(code)
            self.send_header("Content-Type", "text/html")
            if STATE["retry_after"]:
                self.send_header("Retry-After", STATE["retry_after"])
            self.end_headers()
            self.wfile.write(b"<html>error code: %d</html>" % code)
            return
        usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(_chunk({"role": "assistant", "content": CONTENT[:10]}))
            self.wfile.flush()
            time.sleep(0.05)
            self.wfile.write(_chunk({"content": CONTENT[10:]}))
            self.wfile.write(_chunk({}, finish="stop"))
            if (req.get("stream_options") or {}).get("include_usage"):
                self.wfile.write(_chunk({}, usage=usage))
            self.wfile.write(b"data: [DONE]\n\n")
            return
        data = json.dumps({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": CONTENT}}],
            "usage": usage,
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
threading.Thread(target=server.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{server.server_address[1]}/v1"
os.environ["LIBYX_CUSTOM_BASE_URL"] = BASE
os.environ["LIBYX_CUSTOM_MODE"] = "cloud"
os.environ["LIBYX_CUSTOM_API_KEY"] = "probe"

import litellm  # noqa: E402

import app.translator as T  # noqa: E402
from app.jobs import _is_transient_provider_error  # noqa: E402

litellm.suppress_debug_info = True
T._ensure_litellm()
logging.disable(logging.CRITICAL)

RAW_KW = dict(model="openai/m", api_base=BASE, api_key="probe", max_retries=0,
              timeout=10, messages=[{"role": "user", "content": "x"}])
CASES = [(429, "90"), (502, "60"), (503, "120"), (504, "60"),
         (520, "60"), (522, None), (524, "120")]


async def section_a() -> None:
    print("A. class mapping on the wire (custom endpoint route)")
    for code, ra in CASES:
        STATE.update(code=code, retry_after=ra)
        try:
            await litellm.acompletion(**RAW_KW)
        except Exception as exc:  # noqa: BLE001 — the mapped class IS the answer
            norm = T._normalized_unclassified_5xx(exc)
            header = (getattr(exc, "litellm_response_headers", None) or {}).get("retry-after")
            print(f"  {code} -> {type(exc).__name__:<24} "
                  f"ladder={isinstance(norm or exc, T._PROVIDER_ERRORS)!s:<5} "
                  f"transient={_is_transient_provider_error(exc)!s:<5} "
                  f"Retry-After sent={ra!s:<4} on exc.litellm_response_headers={header!s:<4} "
                  f"read by _parse_retry_after_seconds={T._parse_retry_after_seconds(exc)}")


async def section_b() -> None:
    print("\nB. end to end through _translate_batch (8 blocks, cloud mode)")
    real_sleep = asyncio.sleep
    waits: list[float] = []

    async def recorded_sleep(seconds, *args, **kwargs):
        if seconds >= 1:  # the adaptive pre-call delay is 0.2s; keep only backoff
            waits.append(round(seconds, 1))
        await real_sleep(0)

    blocks = [{"id": i, "html": f"<p>Block {i}.</p>"} for i in range(1, 9)]
    asyncio.sleep = recorded_sleep
    try:
        for code, ra in CASES:
            STATE.update(code=code, retry_after=ra, hits=0)
            waits.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    res = await T._translate_batch(blocks, "Swedish", "custom/m", None, "")
                    outcome = f"returned {res!r}"
                except Exception as exc:  # noqa: BLE001
                    outcome = f"RAISED {type(exc).__name__} {getattr(exc, 'status_code', '')}"
            print(f"  {code} Retry-After={ra!s:<4} requests={STATE['hits']:<3} "
                  f"waited={sum(waits):6.1f}s {waits} -> {outcome}")
    finally:
        asyncio.sleep = real_sleep


async def section_c() -> None:
    print("\nC. stream=True through litellm")
    STATE.update(code=200, retry_after=None)
    plain = await litellm.acompletion(**RAW_KW)
    print(f"  non-stream: usage prompt={plain.usage.prompt_tokens} "
          f"completion={plain.usage.completion_tokens}  (server said 11 / 7)")
    for opts in (None, {"include_usage": True}):
        kw = dict(RAW_KW, stream=True)
        if opts:
            kw["stream_options"] = opts
        started = time.monotonic()
        chunks, first = [], None
        async for chunk in await litellm.acompletion(**kw):
            first = first if first is not None else time.monotonic() - started
            chunks.append(chunk)
        built = litellm.stream_chunk_builder(chunks, messages=RAW_KW["messages"])
        print(f"  stream_options={opts}: first chunk {first * 1000:.0f} ms, "
              f"content intact={built.choices[0].message.content == CONTENT}, "
              f"usage prompt={built.usage.prompt_tokens} completion={built.usage.completion_tokens}")


async def main() -> None:
    import importlib.metadata as md
    print(f"litellm {md.version('litellm')}\n")
    await section_a()
    await section_b()
    await section_c()


asyncio.run(main())
server.shutdown()
