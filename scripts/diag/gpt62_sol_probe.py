"""Read-only probe: what does gpt-6.2-sol accept, and what does it cost on Libyx's shape?

Answers docs/GPT62_SOL_INVESTIGATION.md: is the id live on the key, which
reasoning levels exist (the scout report says no `none`), whether temperature
is refused, whether `max_tokens` is refused like GPT-6, reasoning tokens per
level on a translate-shaped request vs gpt-6.1-sol, what litellm 1.91.3 does with
the id, and whether the Batch API takes it. Synthetic prose only.

SPENDS REAL MONEY (cents). Run:
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/diag/gpt62_sol_probe.py [section ...]
Sections: models levels sampling compare litellm batch
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

KEY = json.loads((Path.home() / "Library/Application Support/Libyx/api_keys.json").read_text())["openai"]
H = {"Authorization": f"Bearer {KEY}"}
NEW, OLD = "gpt-6.2-sol", "gpt-6.1-sol"

SENT = ["The harbour lights came on one by one, as if someone were counting them.",
        "Her aunt kept the letters in a biscuit tin and never once read them aloud.",
        "By the third winter the mill had stopped pretending it would reopen.",
        "He laughed at the joke a moment too late, and everyone noticed.",
        "Nothing in the house was new, but everything had been mended twice."]
BLOCKS = "\n".join(f'{{"i": {i}, "text": "{" ".join(SENT[(i + j) % 5] for j in range(4))}"}}' for i in range(40))
SYSTEM = ("You are a literary translator. Translate each block into Swedish. Answer with JSON "
          '{"blocks": [{"i": n, "text": "..."}]} and nothing else. Keep tone, names and every block.')

def chat(model: str, **kw) -> tuple[int, dict, float]:
    body = {"model": model, "messages": [{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": BLOCKS}]}
    body.update(kw)
    t = time.time()
    r = httpx.post("https://api.openai.com/v1/chat/completions", headers=H, json=body, timeout=600)
    return r.status_code, r.json(), time.time() - t

def line(label: str, code: int, j: dict, dt: float) -> str:
    if code != 200:
        return f"  {label:30} {code} {j.get('error', {}).get('message', '')[:150]}"
    u = j["usage"]; d = u.get("completion_tokens_details") or {}
    c = j["choices"][0]
    return (f"  {label:30} 200 finish={c['finish_reason']} in={u['prompt_tokens']} "
            f"out={u['completion_tokens']} reasoning={d.get('reasoning_tokens')} "
            f"cached={(u.get('prompt_tokens_details') or {}).get('cached_tokens')} {dt:.0f}s")

def s_models() -> None:
    r = httpx.get("https://api.openai.com/v1/models", headers=H, timeout=30)
    ids = sorted(m["id"] for m in r.json().get("data", []) if m["id"].startswith("gpt-6"))
    print("## models:", ids)

def s_levels() -> None:
    print("## reasoning levels on", NEW, "(40 blocks, max_completion_tokens 16000)")
    for lv in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        print(line(lv, *chat(NEW, reasoning_effort=lv, max_completion_tokens=16000)))

def s_sampling() -> None:
    print("## sampling / token-cap shape")
    print(line("low + temperature 0.3", *chat(NEW, reasoning_effort="low", temperature=0.3, max_completion_tokens=16000)))
    print(line("low + temperature 1", *chat(NEW, reasoning_effort="low", temperature=1, max_completion_tokens=16000)))
    print(line("low + top_p 0.9", *chat(NEW, reasoning_effort="low", top_p=0.9, max_completion_tokens=16000)))
    print(line("max_tokens instead", *chat(NEW, reasoning_effort="low", max_tokens=16000)))
    print(line("no reasoning_effort (default)", *chat(NEW, max_completion_tokens=16000)))
    print(line("max_completion_tokens 128000", *chat(NEW, reasoning_effort="low", max_completion_tokens=128000)))
    print(line("max_completion_tokens 128001", *chat(NEW, reasoning_effort="low", max_completion_tokens=128001)))

def s_compare() -> None:
    print("## low x3 and high x2, new vs old (same request)")
    for m in (NEW, OLD):
        for lv, n in (("low", 3), ("high", 2)):
            for _ in range(n):
                print(line(f"{m} {lv}", *chat(m, reasoning_effort=lv, max_completion_tokens=16000)))

def s_litellm() -> None:
    print("## through Libyx's own call path (D-725 adapter, litellm 1.91.3)")
    import os
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ["OPENAI_API_KEY"] = KEY
    from app import translator as t
    async def go(label, **kw):
        try:
            r = await t._acompletion_with_backoff("probe", model=NEW, messages=[
                {"role": "system", "content": SYSTEM}, {"role": "user", "content": BLOCKS}], **kw)
            d = getattr(r.usage, "completion_tokens_details", None)
            print(f"  {label:30} ok out={r.usage.completion_tokens} reasoning={getattr(d, 'reasoning_tokens', None)}")
        except Exception as e:  # noqa: BLE001
            print(f"  {label:30} {type(e).__name__}: {str(e)[:150]}")
    async def main():
        t.ensure_model_costs_registered()
        await go("pin (low), temp 0.3, max_tokens", max_tokens=16000, temperature=0.3)
        await go("explicit none", max_tokens=16000, reasoning_effort="none")
    asyncio.run(main())

def s_batch() -> None:
    print("## Batch API — one request, create and poll ~9 min")
    line_ = json.dumps({"custom_id": "p1", "method": "POST", "url": "/v1/chat/completions",
                        "body": {"model": NEW, "reasoning_effort": "low", "max_completion_tokens": 16000,
                                 "messages": [{"role": "system", "content": SYSTEM},
                                              {"role": "user", "content": BLOCKS}]}})
    f = httpx.post("https://api.openai.com/v1/files", headers=H,
                   files={"file": ("p.jsonl", line_.encode())}, data={"purpose": "batch"}, timeout=60).json()
    b = httpx.post("https://api.openai.com/v1/batches", headers=H, json={
        "input_file_id": f["id"], "endpoint": "/v1/chat/completions", "completion_window": "24h"}, timeout=60).json()
    print("  created", b.get("id"), b.get("status"), b.get("errors"))
    t0 = time.time()
    while b.get("status") not in ("completed", "failed", "expired", "cancelled") and time.time() - t0 < 540:
        time.sleep(20)
        b = httpx.get(f"https://api.openai.com/v1/batches/{b['id']}", headers=H, timeout=60).json()
    print("  status", b.get("status"), b.get("request_counts"), b.get("errors"))
    if b.get("output_file_id"):
        out = httpx.get(f"https://api.openai.com/v1/files/{b['output_file_id']}/content", headers=H, timeout=60).text
        resp = json.loads(out.splitlines()[0])["response"]
        print("  ", resp["status_code"], json.dumps(resp["body"].get("usage", {}))[:200])
    elif b.get("status") not in ("completed", "failed"):
        print("  still running — check later:", b.get("id"))

SECTIONS = {"models": s_models, "levels": s_levels, "sampling": s_sampling,
            "compare": s_compare, "litellm": s_litellm, "batch": s_batch}
if __name__ == "__main__":
    for name in (sys.argv[1:] or list(SECTIONS)):
        SECTIONS[name]()
