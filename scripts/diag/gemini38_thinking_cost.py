"""Read-only probe: what does Gemini 3.8 Flash's thinking level cost on a real translate batch?

Gemini 3.8 Flash accepts `thinking_level` low / medium / high and rejects
`minimal` outright (400 "Thinking level MINIMAL is not supported for this
model", measured 2026-09-10). Libyx has always sent `low` on translate. The
question before offering medium and high as a user choice:

  1. How much hidden thinking does each level add on a REAL 64-block translate
     batch? A one-sentence probe cannot answer that — D-547 shipped a probe
     figure that was ten times wrong on a whole book.
  2. Does the thinking count INSIDE `max_tokens`? If it does, a 16 000 ceiling
     shared with thinking can return no translation (D-544's OpenAI shape).
  3. Is the level a valid `ThinkingConfig` on the google-genai SDK, i.e. what
     the batch submitter sends? D-241 was a lever realtime accepted and the
     batch queue rejected per request.

Goes through the app's own call path: `_request_translations` builds the real
system prompt and calls `_post_blocks_to_llm`; only the Gemini thinking level
and (for question 2) the output ceiling are patched. The control arm is
gemini-3.6-flash at `low`, the model 3.8 replaces in the picker.

THIS PROBE SPENDS REAL MONEY (Gemini paid tier, well under $1). It prints the
measured spend at the end.

Run:  LIBYX_SAMPLE_EPUB=<book.epub> PYTHONDONTWRITEBYTECODE=1 \
      .venv/bin/python scripts/diag/gemini38_thinking_cost.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

G38 = "gemini/gemini-3.8-flash"
G36 = "gemini/gemini-3.6-flash"
BLOCKS = 64            # _MAX_BLOCKS_PER_BATCH
TARGET = "Swedish"

# (label, model, level, n, ceiling override or None)
#
# The FIRST run (2026-09-10) measured low at n=2 — 9 402 and 9 421 output
# tokens, 0 thinking, 64/64 blocks back — and then medium at the then-shipped
# 16 000 ceiling: 15 361 of 15 996 output tokens were thinking, finish=length,
# and the batch raised _TruncatedBatch with no translation. That arm is kept
# below as the case this probe must be able to FAIL on; the rest run at the
# ceiling the app now uses for a raised level (_GEMINI_REASONING_OUTPUT_TOKENS).
ARMS: tuple[tuple[str, str, str, int, int | None], ...] = (
    ("3.8 low",              G38, "low",    1, None),
    ("3.8 medium",           G38, "medium", 2, None),
    ("3.8 high",             G38, "high",   2, None),
    ("3.6 low (control)",    G36, "low",    1, None),
    ("3.8 medium, cap 16k",  G38, "medium", 1, 16000),
)


def _load_key() -> str:
    p = Path.home() / "Library/Application Support/Libyx/api_keys.json"
    key = json.loads(p.read_text())["gemini"]
    os.environ["GEMINI_API_KEY"] = key
    return key


def _blocks() -> list[dict]:
    """The first 64 translatable blocks of the first chapter that has that many."""
    from app.translator import (
        _find_paragraphs, _has_translatable_text, _inner_html, _parse_xhtml,
    )

    src = corpus.sample_book()
    with zipfile.ZipFile(src) as zf:
        for name in corpus._content_docs(zf):
            root = _parse_xhtml(zf.read(name))
            if root is None:
                continue
            blocks = [{"id": i, "html": _inner_html(p)}
                      for i, p in enumerate(_find_paragraphs(root))]
            blocks = [b for b in blocks if _has_translatable_text(b["html"])]
            if len(blocks) >= BLOCKS:
                return [{"id": i, "html": b["html"]} for i, b in enumerate(blocks[:BLOCKS])]
    raise SystemExit(f"no chapter with {BLOCKS} translatable blocks")


async def _arm(model: str, level: str, ceiling: int | None, blocks: list[dict]):
    """One real translate batch at the job-level setting the sidecar binds.

    Returns (usage, finish or exception name, blocks back, seconds). A
    truncated batch raises inside the app; the usage of the call that was cut
    off is still recorded, because that is the number the question is about.
    """
    import time

    import app.translator as tr

    seen: list = []
    real_call = tr._acompletion_with_backoff
    real_cap = tr._max_output_tokens_for

    async def _record(*a, **kw):
        r = await real_call(*a, **kw)
        seen.append(r)
        return r

    tr._acompletion_with_backoff = _record
    if ceiling is not None:
        tr._max_output_tokens_for = lambda m: ceiling
    token = tr.set_gemini_effort(level)
    started = time.monotonic()
    back, note = 0, ""
    try:
        out = await tr._request_translations(blocks, TARGET, model, None, "", False)
        back = len(out or [])
    except Exception as e:  # noqa: BLE001 — a truncation IS a result here
        note = type(e).__name__
    finally:
        tr._gemini_effort.reset(token)
        tr._acompletion_with_backoff = real_call
        tr._max_output_tokens_for = real_cap
    secs = time.monotonic() - started
    if not seen:
        return None, note or "no call", 0, secs
    r = seen[0]
    finish = r.choices[0].finish_reason if r.choices else "empty"
    return r.usage, note or finish, back, secs


def _sdk_levels(key: str) -> list[str]:
    """Question 3: does the batch submitter's lever accept each level?"""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    rows = []
    for level in ("low", "medium", "high"):
        try:
            r = client.models.generate_content(
                model="gemini-3.8-flash",
                contents="Translate into Swedish: The harbour was quiet at dawn.",
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level=level),
                    max_output_tokens=4096))
            rows.append(f"  SDK thinking_level={level:<6} ok   "
                        f"thoughts={r.usage_metadata.thoughts_token_count}")
        except Exception as e:  # noqa: BLE001 — the rejection IS the finding
            rows.append(f"  SDK thinking_level={level:<6} FAIL {str(e).replace(key, '***')[:160]}")
    return rows


def _register() -> None:
    """What the sidecar does at boot, plus the retired control model.

    Without this the first arm dies before it is sent: litellm's bundled map
    does not know gemini-3.8-flash, so its reasoning-lever gate rejects
    `reasoning_effort` with UnsupportedParamsError (the probe's first run,
    2026-09-10). `register_missing_model_costs` covers MODELS; 3.6 left MODELS
    in the same change, so it is registered here the same way, by hand.
    """
    import litellm

    from app.pricing import PRICING
    from app.translator import register_missing_model_costs

    register_missing_model_costs()
    p = PRICING[G36]
    litellm.register_model({G36: {
        "litellm_provider": "gemini", "mode": "chat",
        "input_cost_per_token": p.input_per_mtok / 1_000_000,
        "output_cost_per_token": p.output_per_mtok / 1_000_000,
        "supports_reasoning": True,
    }})


async def main() -> None:
    key = _load_key()
    _register()
    blocks = _blocks()
    chars = sum(len(b["html"]) for b in blocks)
    print(f"batch: {len(blocks)} blocks, {chars} chars of source HTML\n")

    from app.pricing import PRICING
    rates = PRICING["gemini/gemini-3.6-flash"]   # 3.8 bills identically
    spend = 0.0
    rows = []
    for label, model, level, n, ceiling in ARMS:
        for _ in range(n):
            usage, finish, back, secs = await _arm(model, level, ceiling, blocks)
            if usage is None:
                rows.append(f"{label:<22} {finish}")
                continue
            out = usage.completion_tokens or 0
            ctd = getattr(usage, "completion_tokens_details", None)
            think = getattr(ctd, "reasoning_tokens", None) or 0
            share = think / out if out else 0.0
            rows.append(
                f"{label:<22} {usage.prompt_tokens:>6} {out:>6} {think:>6} "
                f"{out - think:>7} {share:>6.1%} {finish:>16} {back:>5} "
                f"{secs:>6.0f}s {out / secs if secs else 0:>6.0f}")
            spend += (usage.prompt_tokens * rates.input_per_mtok
                      + out * rates.output_per_mtok) / 1_000_000

    # Printed together at the end: the app logs every call in between.
    print(f"\n{'arm':<22} {'in':>6} {'out':>6} {'think':>6} {'visible':>7} "
          f"{'share':>6} {'finish':>16} {'back':>5} {'time':>7} {'tok/s':>6}")
    for row in rows:
        print(row)

    print()
    for row in _sdk_levels(key):
        print(row)
    print(f"\nmeasured spend: ${spend:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
