"""Two questions the Anthropic thinking switch cannot ship without answering.

1. DOES THE CEILING NEED RAISING? `_max_output_tokens_for` gives a realtime
   translate batch 16 000 output tokens, and Anthropic counts thinking tokens
   inside `max_tokens` — the same shape that made DeepSeek and OpenAI `high`
   need `_DEEPSEEK_REASONING_OUTPUT_TOKENS` / `_OPENAI_REASONING_OUTPUT_TOKENS`
   (both 64 000). On OpenAI it was measured: one call in four spent 16 000 of
   16 000 on reasoning and returned no translation at all. There is no Anthropic
   branch. This probes whether 64 000 is even accepted.

2. WHAT IS SONNET 5'S REAL MULTIPLIER? The quote carries 12x for Sonnet 5,
   inherited from D-179 — a real measurement, but of ONE paragraph on a litellm
   two versions old, and it is now driving a "+$16.55 on this book" badge. Opus 5
   got a fresh three-run measurement; Sonnet 5 deserves the same before its
   number is shown to anyone.

THIS PROBE SPENDS REAL MONEY (a few cents). It prints what it cost.

Run:  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/diag/anthropic_reasoning_ceiling.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

MODELS = ("claude-sonnet-5", "claude-opus-5")
REPEATS = 3


def _load_key() -> None:
    p = Path.home() / "Library/Application Support/Libyx/api_keys.json"
    os.environ["ANTHROPIC_API_KEY"] = json.loads(p.read_text())["anthropic"]


def _paragraph() -> str:
    from app.epub import extract_book_chapters

    src = corpus.sample_book()
    for text in extract_book_chapters(src):
        for para in text.split("\n"):
            if 900 < len(para) < 1800:
                return para.strip()
    raise SystemExit("no paragraph found")


async def _call(model: str, thinking: dict | None, max_tokens: int, system: str, user: str):
    from app.translator import _acompletion_with_backoff

    kw: dict = {"model": model, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
    if thinking is not None:
        kw["thinking"] = thinking
    return await _acompletion_with_backoff("anthropic_ceiling_probe", **kw)


async def main() -> None:
    _load_key()
    from app.pricing import PRICING

    para = _paragraph()
    system = ("You are a literary translator. Translate the user's paragraph into "
              "Swedish. Preserve voice, register and paragraph structure. Return "
              "only the translation.")
    spend = 0.0

    def bill(model: str, u) -> None:
        nonlocal spend
        p = PRICING[model]
        spend += (u.prompt_tokens * p.input_per_mtok
                  + u.completion_tokens * p.output_per_mtok) / 1_000_000

    print("── 1. Is max_tokens=64000 accepted? ─────────────────────────────")
    for model in MODELS:
        for cap in (16000, 64000, 128000):
            try:
                r = await _call(model, {"type": "disabled"}, cap, system, para)
                bill(model, r.usage)
                print(f"  {model:<18} max_tokens={cap:<7} accepted")
            except Exception as exc:
                msg = str(exc).replace("\n", " ")
                i = msg.find("max_tokens")
                print(f"  {model:<18} max_tokens={cap:<7} REJECTED: "
                      f"{(msg[i:i+90] if i != -1 else msg[:90])}")

    print("\n── 2. Thinking on vs off, n=3 ───────────────────────────────────")
    for model in MODELS:
        rows: dict[str, list[int]] = {}
        for label, thinking in (("off", {"type": "disabled"}), ("on", {"type": "adaptive"})):
            outs = []
            for _ in range(REPEATS):
                r = await _call(model, thinking, 16000, system, para)
                bill(model, r.usage)
                outs.append(r.usage.completion_tokens)
            rows[label] = outs
        off = sum(rows["off"]) / REPEATS
        on = sum(rows["on"]) / REPEATS
        print(f"  {model}")
        print(f"    off {rows['off']}  mean {off:.0f}")
        print(f"    on  {rows['on']}  mean {on:.0f}")
        print(f"    -> {on / off:.2f}x")

    print(f"\nmeasured spend: ${spend:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
