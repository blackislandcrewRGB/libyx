"""Read-only probe: what does Opus 5's default-on thinking cost on a translate call?

Opus 5 runs adaptive thinking when the `thinking` parameter is omitted; Opus 4.8
runs without it. Thinking tokens bill as OUTPUT ($25/Mtok). D-179 measured the
same shape on Sonnet 5 at ~12x completion tokens. This asks the question for
Opus 5, on the real call path (`_acompletion_with_backoff`), with a real
literary paragraph and a real translate instruction.

Also reads the returned TEXT, not only the token count: Anthropic documents a
failure mode where Opus 5 with thinking disabled can leak `<thinking>` tags into
the visible response. In a translator that writes chapter HTML that is a
content-integrity bug, not a cosmetic one.

Opus 5 is not in app/models.py yet, so it is registered here exactly the way
`register_missing_model_costs()` would register it (rates copied from the
opus-4-8 PRICING row, which is identical per docs/OPUS_5_INVESTIGATION.md §1).

THIS PROBE SPENDS REAL MONEY. It prints the measured cost at the end.

Run:  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/diag/opus5_thinking_cost.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

OPUS5 = "claude-opus-5"
OPUS48 = "claude-opus-4-8"

# n=3 on the two arms the answer depends on; n=1 on the controls. Repeats
# because a single probe cannot separate a default from noise — D-389 saw the
# SAME prompt return 2350 and 3511 reasoning tokens an hour apart.
ARMS: tuple[tuple[str, str, bool, int], ...] = (
    ("opus-5  thinking OFF", OPUS5,  True,  3),
    ("opus-5  thinking omitted (default)", OPUS5,  False, 3),
    ("opus-4.8 thinking OFF", OPUS48, True,  1),
    ("opus-4.8 thinking omitted (default)", OPUS48, False, 1),
)


def _load_key() -> None:
    p = Path.home() / "Library/Application Support/Libyx/api_keys.json"
    os.environ["ANTHROPIC_API_KEY"] = json.loads(p.read_text())["anthropic"]


def _paragraph() -> str:
    """One real literary paragraph from the local corpus."""
    from app.epub import extract_book_chapters

    src = (Path(os.environ["PROBE_EPUB"]).expanduser()
           if os.environ.get("PROBE_EPUB") else corpus.sample_book())
    for text in extract_book_chapters(src):
        for para in text.split("\n"):
            if 900 < len(para) < 1800:
                return para.strip()
    raise SystemExit("no paragraph of 900-1800 chars found")


def _register_opus5() -> None:
    """What register_missing_model_costs() would do once Opus 5 is in MODELS."""
    import litellm

    from app.pricing import PRICING

    p = PRICING["claude-opus-4-8"]   # identical rate card, see the report §1
    litellm.register_model({OPUS5: {
        "litellm_provider": "anthropic",
        "mode": "chat",
        "input_cost_per_token": p.input_per_mtok / 1_000_000,
        "output_cost_per_token": p.output_per_mtok / 1_000_000,
        "cache_read_input_token_cost": p.cache_read_per_mtok / 1_000_000,
        "supports_reasoning": True,
    }})


async def _one(model: str, disable: bool, system: str, user: str):
    from app.translator import _acompletion_with_backoff

    kwargs: dict = {
        "model": model,
        "max_tokens": 16000,        # the real _max_output_tokens_for budget
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if disable:
        kwargs["thinking"] = {"type": "disabled"}
    return await _acompletion_with_backoff("opus5_thinking_probe", **kwargs)


async def main() -> None:
    _load_key()
    _register_opus5()

    para = _paragraph()
    system = ("You are a literary translator. Translate the user's paragraph into "
              "Swedish. Preserve voice, register and paragraph structure. Return "
              "only the translation.")
    print(f"paragraph: {len(para)} chars\n")

    from app.pricing import PRICING
    rates = PRICING["claude-opus-4-8"]
    spend = 0.0
    rows = []

    for label, model, disable, n in ARMS:
        outs, ins, leaks = [], [], 0
        for _ in range(n):
            r = await _one(model, disable, system, para)
            u = r.usage
            outs.append(u.completion_tokens)
            ins.append(u.prompt_tokens)
            text = r.choices[0].message.content or ""
            if re.search(r"</?thinking\b|</?antml|<\|", text, re.I):
                leaks += 1
            spend += (u.prompt_tokens * rates.input_per_mtok
                      + u.completion_tokens * rates.output_per_mtok) / 1_000_000
        rows.append((label, n, ins, outs, leaks))

    base = None
    print(f"{'arm':<38} {'n':>2} {'in':>6} {'out tokens':>22} {'leak':>5}")
    for label, n, ins, outs, leaks in rows:
        mean = sum(outs) / len(outs)
        if base is None:
            base = mean
        shown = ", ".join(str(o) for o in outs)
        print(f"{label:<38} {n:>2} {sum(ins)//len(ins):>6} "
              f"{shown:>22} {leaks:>5}")

    off = sum(rows[0][3]) / len(rows[0][3])
    on = sum(rows[1][3]) / len(rows[1][3])
    print(f"\nOpus 5 default vs disabled: {on:.0f} / {off:.0f} = {on / off:.2f}x output tokens")
    c48_off = rows[2][3][0]
    c48_on = rows[3][3][0]
    print(f"Opus 4.8 control:           {c48_on} / {c48_off} = {c48_on / c48_off:.2f}x "
          f"(expect ~1.0 — 4.8 does not think when omitted)")
    print(f"\nmeasured spend: ${spend:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
