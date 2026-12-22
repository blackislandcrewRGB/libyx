"""Read-only probe for docs/MODEL_SCOUT_2026-12-22_INVESTIGATION.md.

Output tokens per translate-shaped request on the Claude 5.6 pair at each
effort, against the Claude models Libyx ships, plus acceptance/cost of the
Gemini 4 and GPT-6 candidates. Raw provider APIs, synthetic prose only.

SPENDS REAL MONEY (about $0.50 for everything). No retries: a non-400 failure
stops that provider's section. Run:
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/diag/claude56_and_scout_probe.py [claude openai gemini]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

KEYS = json.loads((Path.home() / "Library/Application Support/Libyx/api_keys.json").read_text())
SENT = ["The harbour lights came on one by one, as if someone were counting them.",
        "Her aunt kept the letters in a biscuit tin and never once read them aloud.",
        "By the third winter the mill had stopped pretending it would reopen.",
        "He laughed at the joke a moment too late, and everyone noticed.",
        "Nothing in the house was new, but everything had been mended twice."]
N = 12
BLOCKS = "\n".join(json.dumps({"i": i, "text": " ".join(SENT[(i + j) % 5] for j in range(3))}) for i in range(N))
SYSTEM = ("You are a literary translator. Translate each block into Swedish. Answer with JSON "
          '{"blocks": [{"i": n, "text": "..."}]} and nothing else. Keep tone, names and every block.')
TOTAL = 0.0


class Stop(Exception):
    pass


def ok_json(text: str) -> str:
    try:
        return f"blocks={len(json.loads(text[text.index('{'):text.rindex('}') + 1])['blocks'])}/{N}"
    except Exception:
        return "blocks=UNPARSED"


def report(label: str, r: httpx.Response, dt: float, parse, price: tuple[float, float]) -> None:
    global TOTAL
    j = r.json()
    if r.status_code != 200:
        print(f"  {label:44} {r.status_code} {str((j.get('error') or {}).get('message', j))[:170]}", flush=True)
        if r.status_code not in (400, 404):
            raise Stop
        return
    i, o, think, stop, text = parse(j)
    usd = (i * price[0] + o * price[1]) / 1e6
    TOTAL += usd
    print(f"  {label:44} 200 stop={stop} in={i} out={o} think={think} {ok_json(text)} ${usd:.4f} {dt:.0f}s", flush=True)


def claude(model: str, label: str, price, **kw) -> None:
    body = {"model": model, "max_tokens": 16000, "system": SYSTEM, "messages": [{"role": "user", "content": BLOCKS}], **kw}
    t = time.time()
    r = httpx.post("https://api.anthropic.com/v1/messages", json=body, timeout=300,
                   headers={"x-api-key": KEYS["anthropic"], "anthropic-version": "2023-06-01"})

    def parse(j):
        u = j["usage"]
        return (u["input_tokens"], u["output_tokens"], (u.get("output_tokens_details") or {}).get("thinking_tokens"),
                j["stop_reason"], "".join(b.get("text", "") for b in j["content"] if b["type"] == "text"))
    report(f"{model} {label}", r, time.time() - t, parse, price)


def openai(model: str, label: str, price, **kw) -> None:
    body = {"model": model, "max_completion_tokens": 16000, **kw,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": BLOCKS}]}
    t = time.time()
    r = httpx.post("https://api.openai.com/v1/chat/completions", json=body, timeout=300,
                   headers={"Authorization": "Bearer " + KEYS["openai"]})

    def parse(j):
        u, c = j["usage"], j["choices"][0]
        return (u["prompt_tokens"], u["completion_tokens"],
                (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), c["finish_reason"], c["message"]["content"] or "")
    report(f"{model} {label}", r, time.time() - t, parse, price)


def gemini(model: str, level: str, price, **gen) -> None:
    body = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": [{"role": "user", "parts": [{"text": BLOCKS}]}],
            "generationConfig": {"maxOutputTokens": 16000, "thinkingConfig": {"thinkingLevel": level}, **gen}}
    t = time.time()
    r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", json=body,
                   timeout=300, headers={"x-goog-api-key": KEYS.get("google") or KEYS.get("gemini")})

    def parse(j):
        u, c = j["usageMetadata"], j["candidates"][0]
        th = u.get("thoughtsTokenCount", 0)
        return (u["promptTokenCount"], u.get("candidatesTokenCount", 0) + th, th, c.get("finishReason"),
                "".join(p.get("text", "") for p in (c.get("content") or {}).get("parts", []) if not p.get("thought")))
    report(f"{model} {level}{' temp' if gen else ''}", r, time.time() - t, parse, price)


def s_claude() -> None:
    O5, O, S = (5, 25), (4, 20), (2, 10)
    for m, p in (("claude-opus-5-6", O), ("claude-sonnet-5-6", S)):
        claude(m, "thinking=disabled", p, thinking={"type": "disabled"})
        claude(m, "temperature=0.3", p, temperature=0.3, output_config={"effort": "low"})
        for _ in range(3):
            claude(m, "effort=low", p, output_config={"effort": "low"})
        claude(m, "effort=medium", p, output_config={"effort": "medium"})
    for _ in range(2):
        claude("claude-opus-5-5", "effort=low", O, output_config={"effort": "low"})
        claude("claude-opus-5", "off", O5, thinking={"type": "disabled"})
        claude("claude-sonnet-5-5", "off", S, thinking={"type": "between_tools"})
    tool = [{"name": "json_tool_call", "input_schema": {"type": "object", "properties": {"blocks": {"type": "array"}}}}]
    for m, p, th in (("claude-sonnet-5-5", S, {"thinking": {"type": "between_tools"}}),
                     ("claude-sonnet-5-6", S, {"output_config": {"effort": "low"}})):
        claude(m, "FORCED TOOL", p, tools=tool, tool_choice={"type": "tool", "name": "json_tool_call"}, **th)


def s_openai() -> None:
    for lv in ("none", "low"):
        for _ in range(2):
            openai("gpt-6.1-terra", lv, (1, 5), reasoning_effort=lv)
    openai("gpt-6.1-terra", "none temp0.3", (1, 5), reasoning_effort="none", temperature=0.3)
    openai("gpt-6.2-sol", "low", (2, 10), reasoning_effort="low")
    openai("gpt-6-luna", "none", (0.1, 0.5), reasoning_effort="none")
    openai("gpt-6.3-astra", "low", (8, 40), reasoning_effort="low")


def s_gemini() -> None:
    for m, p, lvs in (("gemini-helium", (1.5, 7.5), ("minimal", "minimal", "low")),
                      ("gemini-4-hydrogen", (1.5, 7.5), ("minimal", "low", "low")),
                      ("gemini-4-neon", (3, 15), ("minimal", "low", "low")),
                      ("gemini-4-carbon", (4, 20), ("low",)),
                      ("gemini-4-argon", (4, 20), ("low",)),
                      ("gemini-3.8-flash", (0.75, 3.75), ("low", "low"))):
        for lv in lvs:
            gemini(m, lv, p)
    gemini("gemini-helium", "minimal", (1.5, 7.5), temperature=0.3)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["claude", "openai", "gemini"]:
        print("##", name)
        try:
            globals()["s_" + name]()
        except Stop:
            print("  STOPPED: unexpected failure, not retried")
    print(f"total ≈ ${TOTAL:.3f}")
