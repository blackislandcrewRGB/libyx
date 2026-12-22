"""Measure what Gemini's context cache is actually worth on realtime translate.

Question: F1 (drop the cache padding on Gemini) fixes the free-tier 429, but does
it cost PAID Gemini users the cache they have today?

Three arms, each = 3 sequential calls with a STABLE system prompt and a DIFFERENT
user payload per call — exactly the shape of realtime translate across chapters.
Cache reads can therefore only come from the system prefix.

  A  shipped   : padded (>=8200 chars) + cache_control  -> litellm creates cachedContents
  B  F1        : unpadded              + cache_control  -> litellm's 1024-tok gate SKIPS it
  C  baseline  : unpadded, no cache_control at all

Each arm uses a different target language so the prompt prefixes differ and one
arm cannot read another's cache (implicit caching works on common prefixes).

Run with LITELLM_LOCAL_MODEL_COST_MAP=True — the shipped condition (D-268).
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from app.llm_cache import _pad_system_prompt_for_cache  # noqa: E402
from app.translator import (  # noqa: E402
    _build_system,
    _build_system_message,
    _max_output_tokens_for,
    _translate_thinking_kwargs,
    ensure_model_costs_registered,
)

MODEL = "gemini/gemini-3.5-flash-lite"
CALLS_PER_ARM = 3

# Distinct-but-comparable targets: the language name is on line 1 of the system
# prompt, so the prefixes diverge immediately and the arms stay isolated.
ARMS = [
    ("A shipped  (padded + cache_control)", "Latvian", True, True),
    ("B F1       (unpadded + cache_control)", "Lithuanian", False, True),
    ("C baseline (unpadded, no cache_control)", "Estonian", False, False),
]

_PROSE = (
    "The harbour lay under a thin coat of frost, and the boats knocked together "
    "in the swell like animals crowding for warmth. She had walked this pier "
    "every morning for eleven years and had never once seen it empty. "
)


def _payload(call_idx: int) -> list[dict]:
    """A different 'chapter' per call — same shape, different content."""
    body = (_PROSE * 6)[:1800]
    return [{"id": f"P{call_idx}_{i}", "html": f"<p>{body}</p>"} for i in range(2)]


async def _one_call(system_msg: dict, call_idx: int) -> dict:
    import litellm

    resp = await litellm.acompletion(
        model=MODEL,
        messages=[
            system_msg,
            {"role": "user", "content": json.dumps({"blocks": _payload(call_idx)})},
        ],
        max_tokens=_max_output_tokens_for(MODEL),
        **_translate_thinking_kwargs(MODEL),
    )
    u = resp.usage
    details = getattr(u, "prompt_tokens_details", None)
    return {
        "prompt": getattr(u, "prompt_tokens", 0) or 0,
        "completion": getattr(u, "completion_tokens", 0) or 0,
        "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
    }


async def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY not set")
    ensure_model_costs_registered()

    for label, lang, pad, cache in ARMS:
        system_text = _build_system(lang, None, "", False)
        if pad:
            system_text = _pad_system_prompt_for_cache(system_text, MODEL)
        if cache:
            system_msg = _build_system_message(system_text, MODEL)
            n_chars = len(system_text) if isinstance(system_text, str) else sum(map(len, system_text))
        else:
            flat = system_text if isinstance(system_text, str) else "".join(system_text)
            system_msg = {"role": "system", "content": flat}
            n_chars = len(flat)

        print(f"\n=== {label} | target={lang} | system={n_chars} chars (~{n_chars // 4} tok)")
        try:
            for i in range(1, CALLS_PER_ARM + 1):
                r = await _one_call(system_msg, i)
                hit = r["cache_read"] or r["cached_tokens"]
                print(
                    f"  call {i}: prompt={r['prompt']:6d} completion={r['completion']:5d} "
                    f"cached={hit:6d}  {'<-- CACHE HIT' if hit else ''}"
                )
                await asyncio.sleep(2)
        except Exception as exc:  # noqa: BLE001 — the failure IS a result here
            print(f"  FAILED: {type(exc).__name__}: {str(exc)[:300]}")


if __name__ == "__main__":
    asyncio.run(main())
