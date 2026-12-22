"""Read-only probe: what does gemini-4-argon accept, and what does it cost?

Answers the questions docs/GEMINI_4_ARGON_INVESTIGATION.md needs before an
adapter is written: thinking levers and their cost on a translate-shaped
request, whether temperature does anything, implicit caching, structured
output, the real output ceiling, tokenizer vs 3.8 Flash, and what litellm
1.91.3 puts on the wire. Synthetic prose only — no book text.

THIS PROBE SPENDS REAL MONEY (well under $1). Run:
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/diag/gemini4_argon_probe.py [section ...]
Sections: thinking temperature cache schema ceiling tokens litellm (default: all)
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

MODEL = "gemini-4-argon"
BASE = "https://generativelanguage.googleapis.com/v1beta/models"
KEY = json.loads((Path.home() / "Library/Application Support/Libyx/api_keys.json").read_text())["gemini"]
H = {"x-goog-api-key": KEY}

SENTENCES = [
    "The harbour lights came on one by one, as if someone were counting them.",
    "Her aunt kept the letters in a biscuit tin and never once read them aloud.",
    "By the third winter the mill had stopped pretending it would reopen.",
    "He laughed at the joke a moment too late, and everyone noticed.",
    "The road to the coast was lined with signs for places nobody visited.",
    "She had learned to read weather the way other people read faces.",
    "Nothing in the house was new, but everything had been mended twice.",
    "The ferry was late again, and the passengers had stopped complaining.",
]
def paragraphs(n: int) -> list[str]:
    return [" ".join(SENTENCES[(i + j) % len(SENTENCES)] for j in range(5)) for i in range(n)]

GUIDE = ("Translation guidance: keep the author's tone and rhythm; keep names as written; "
         "preserve every <p> tag and its index; do not add or drop sentences; render idioms "
         "with a natural target-language equivalent rather than word for word. ") * 40
SYSTEM = "You are a literary translator. Translate each numbered block into Swedish. " + GUIDE

def body(text: str, gen: dict, system: str = SYSTEM) -> dict:
    return {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": gen}

def call(text: str, gen: dict, system: str = SYSTEM, model: str = MODEL) -> tuple[int, dict]:
    r = httpx.post(f"{BASE}/{model}:generateContent", headers=H, json=body(text, gen, system), timeout=600)
    return r.status_code, r.json()

def summary(code: int, j: dict) -> str:
    if code != 200:
        return f"{code} {j.get('error', {}).get('message', '')[:140]}"
    u = j.get("usageMetadata", {})
    c = (j.get("candidates") or [{}])[0]
    return (f"200 finish={c.get('finishReason')} in={u.get('promptTokenCount')} "
            f"cached={u.get('cachedContentTokenCount', 0)} out={u.get('candidatesTokenCount')} "
            f"think={u.get('thoughtsTokenCount', 0)}")

def text_of(j: dict) -> str:
    parts = (j.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))

BLOCKS = "\n\n".join(f"<p data-i=\"{i}\">{p}</p>" for i, p in enumerate(paragraphs(24)))

def s_thinking() -> None:
    print("## thinking — 24-block translate request, n=2 per arm")
    arms = [("default", {}),
            ("level low", {"thinkingConfig": {"thinkingLevel": "low"}}),
            ("level medium", {"thinkingConfig": {"thinkingLevel": "medium"}}),
            ("level high", {"thinkingConfig": {"thinkingLevel": "high"}}),
            ("level minimal", {"thinkingConfig": {"thinkingLevel": "minimal"}}),
            ("budget 0", {"thinkingConfig": {"thinkingBudget": 0}}),
            ("budget 1024", {"thinkingConfig": {"thinkingBudget": 1024}}),
            ("level+budget", {"thinkingConfig": {"thinkingLevel": "low", "thinkingBudget": 0}})]
    for label, gen in arms:
        for _ in range(2 if label not in ("level minimal", "level+budget") else 1):
            print(f"  {label:14}", summary(*call(BLOCKS, dict(gen, maxOutputTokens=16000))))

def s_temperature() -> None:
    print("## temperature — same short request x3 at 0.0 and at 2.0 (thinking low)")
    short = "Translate into Swedish, output only the translation: " + paragraphs(1)[0]
    for t in (0.0, 2.0):
        outs = []
        for _ in range(3):
            code, j = call(short, {"temperature": t, "thinkingConfig": {"thinkingLevel": "low"}}, system="You translate.")
            outs.append(text_of(j) if code == 200 else f"ERR{code}")
        print(f"  temp {t}: distinct outputs {len(set(outs))}/3")

def s_cache() -> None:
    print("## implicit cache — identical long prefix twice")
    for i in range(2):
        print(f"  call {i+1}", summary(*call(BLOCKS[:2000], {"thinkingConfig": {"thinkingLevel": "low"}, "maxOutputTokens": 4000})))

def s_schema() -> None:
    print("## structured output")
    schema = {"type": "object", "properties": {"names": {"type": "array", "items": {"type": "string"}}}, "required": ["names"]}
    prompt = "List the proper names in: Marta met Pemberton and the colonel at Harwich."
    for field in ("responseSchema", "responseJsonSchema"):
        code, j = call(prompt, {"responseMimeType": "application/json", field: schema,
                                "thinkingConfig": {"thinkingLevel": "low"}}, system="Extract names.")
        print(f"  {field:18}", summary(code, j), "|", text_of(j)[:80] if code == 200 else "")

def s_ceiling() -> None:
    print("## output ceiling — ask for far more than 32K tokens, maxOutputTokens 65536")
    # A word-list ask was answered in 117 tokens (the model declined the busywork),
    # so the ceiling is read the way Libyx would hit it: one very long translate
    # request, ~400 blocks (~40K output tokens), against a 65 536 cap.
    big = "\n\n".join(f"<p data-i=\"{i}\">{p}</p>" for i, p in enumerate(paragraphs(400)))
    print("  ", summary(*call(big, {"maxOutputTokens": 65536, "thinkingConfig": {"thinkingLevel": "low"}})))

def s_tokens() -> None:
    print("## tokenizer — countTokens on the same text")
    for m in (MODEL, "gemini-3.8-flash"):
        r = httpx.post(f"{BASE}/{m}:countTokens", headers=H,
                       json={"contents": [{"parts": [{"text": BLOCKS}]}]}, timeout=60)
        print(f"  {m:18} {r.json().get('totalTokens')}")

def s_litellm() -> None:
    print("## litellm 1.91.3 — real calls through acompletion, what reaches the wire")
    import os
    os.environ["GEMINI_API_KEY"] = KEY
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    import litellm
    async def go(label, **kw):
        try:
            r = await litellm.acompletion(model=f"gemini/{MODEL}", messages=[
                {"role": "user", "content": "Translate into Swedish: " + paragraphs(1)[0]}], **kw)
            d = getattr(r.usage, "completion_tokens_details", None)
            print(f"  {label:34} ok out={r.usage.completion_tokens} reasoning={getattr(d, 'reasoning_tokens', None)}")
        except Exception as e:  # noqa: BLE001
            print(f"  {label:34} {type(e).__name__}: {str(e)[:120]}")
    async def main():
        await go("plain")
        await go("temperature 0.3", temperature=0.3)
        await go("reasoning_effort low (unregistered)", reasoning_effort="low")
        await go("thinkingConfig kwarg high", thinkingConfig={"thinkingLevel": "high"})
        await go("thinking_level kwarg high", thinking_level="high")
        await go("extra_body generationConfig high", extra_body={"generationConfig": {"thinkingConfig": {"thinkingLevel": "high"}}})
    asyncio.run(main())

SECTIONS = {"thinking": s_thinking, "temperature": s_temperature, "cache": s_cache, "schema": s_schema,
            "ceiling": s_ceiling, "tokens": s_tokens, "litellm": s_litellm}
if __name__ == "__main__":
    for name in (sys.argv[1:] or list(SECTIONS)):
        SECTIONS[name]()
