"""Read-only probe for docs/MODEL_AND_LICENCE_REVIEW_2026-12-29_INVESTIGATION.md.

`mistral-large-latest` moved to Mistral Large 4, which reasons unless told
otherwise. Which `reasoning_effort` words does it take, does litellm 1.91.3 let
the field through, and what does each level cost? Synthetic prose only.

SPENDS REAL MONEY (under $0.03). Stops at BUDGET and never retries. Run:
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/diag/mistral_large4_probe.py
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.disable(logging.CRITICAL)

import certifi  # noqa: E402

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
import httpx  # noqa: E402

from scripts.diag.claude56_and_scout_probe import BLOCKS, KEYS, SYSTEM, ok_json  # noqa: E402

BUDGET, SPENT = 0.03, 0.0
MODEL = "mistral-large-latest"
MSG = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": BLOCKS}]


def book(i: int, o: int) -> float:
    global SPENT
    usd = (i * 0.70 + o * 2.10) / 1e6
    SPENT += usd
    return usd


async def raw(client: httpx.AsyncClient, label: str, **kw) -> None:
    if SPENT > BUDGET:
        print(f"  {label:34} skipped, budget"); return
    t = time.time()
    r = await client.post("https://api.mistral.ai/v1/chat/completions", timeout=170,
                          json={"model": MODEL, "messages": MSG, "max_tokens": 16000, **kw},
                          headers={"Authorization": "Bearer " + KEYS["mistral"]})
    j = r.json()
    if r.status_code != 200:
        print(f"  {label:34} {r.status_code} {json.dumps(j)[:260]}"); return
    u, c = j["usage"], j["choices"][0]
    body = c["message"]["content"]
    shape = "str" if isinstance(body, str) else "+".join(p["type"] for p in body)
    text = body if isinstance(body, str) else "".join(p.get("text", "") for p in body if p["type"] == "text")
    think = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    usd = book(u["prompt_tokens"], u["completion_tokens"])
    print(f"  {label:34} 200 {c['finish_reason']} in={u['prompt_tokens']} out={u['completion_tokens']} "
          f"think={think} content={shape} {ok_json(text)} ${usd:.4f} {time.time() - t:.0f}s", flush=True)


async def via_litellm(label: str, **kw) -> None:
    import litellm
    os.environ["MISTRAL_API_KEY"] = KEYS["mistral"]
    try:
        r = await litellm.acompletion(model="mistral/" + MODEL, messages=MSG, max_tokens=16000,
                                      temperature=0.3, timeout=170, max_retries=0, **kw)
    except Exception as exc:  # noqa: BLE001 — the refusal is the answer
        print(f"  {label:34} {type(exc).__name__} {str(exc)[:260]}"); return
    u = r.usage
    think = getattr(u.completion_tokens_details, "reasoning_tokens", None) if u.completion_tokens_details else None
    usd = book(u.prompt_tokens, u.completion_tokens)
    print(f"  {label:34} ok out={u.completion_tokens} think={think} "
          f"{ok_json(r.choices[0].message.content)} ${usd:.4f}", flush=True)


async def main() -> None:
    async with httpx.AsyncClient() as c:
        await asyncio.gather(raw(c, "none", reasoning_effort="none"), raw(c, "low", reasoning_effort="low"),
                             raw(c, "omitted"))
        await asyncio.gather(raw(c, "none temp0.3", reasoning_effort="none", temperature=0.3),
                             raw(c, "low temp0.3 json", reasoning_effort="low", temperature=0.3,
                                 response_format={"type": "json_object"}))
    await via_litellm("litellm kwarg low", reasoning_effort="low")
    await via_litellm("litellm extra_body low", extra_body={"reasoning_effort": "low"})
    print(f"total ${SPENT:.4f}")


asyncio.run(main())
