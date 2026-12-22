"""Read-only probe: which Anthropic models in the picker accept a thinking setting?

Libyx is considering a user-facing "Anthropic reasoning" control in Advanced
options, alongside the two that already exist for DeepSeek and OpenAI. That
control is only honest if every model in the family accepts the setting — and
Anthropic has changed the thinking API twice across the five models we ship, so
the answer cannot be read off a table.

Asks each model, live, on the app's own call path:
  * `thinking={"type":"adaptive"}`  — the on-lever for 4.6-and-later
  * `thinking={"type":"disabled"}`  — the off-lever Libyx already uses
  * `thinking={"type":"enabled","budget_tokens":N}` — the pre-4.6 on-lever
  * the parameter omitted           — the provider's own default

and reports HTTP outcome plus completion tokens, so "accepted" is separated from
"accepted and actually did something".

THIS PROBE SPENDS REAL MONEY (a few cents — the prompt is one sentence).

Run:  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/diag/anthropic_thinking_support.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

MODES: dict[str, dict] = {
    "omitted":       {},
    "adaptive":      {"thinking": {"type": "adaptive"}},
    "disabled":      {"thinking": {"type": "disabled"}},
    "budget_tokens": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
}

PROMPT = ("Translate into Swedish, output only the translation: "
          "\"The old man stared at the sea and said nothing for a long while.\"")


def _load_key() -> None:
    p = Path.home() / "Library/Application Support/Libyx/api_keys.json"
    os.environ["ANTHROPIC_API_KEY"] = json.loads(p.read_text())["anthropic"]


async def _probe(model: str, mode: str) -> str:
    from app.translator import _acompletion_with_backoff

    try:
        r = await _acompletion_with_backoff(
            "anthropic_thinking_probe",
            model=model, max_tokens=4000,
            messages=[{"role": "user", "content": PROMPT}],
            **MODES[mode],
        )
    except Exception as exc:
        name = type(exc).__name__
        msg = str(exc).replace("\n", " ")
        # The interesting part of a 400 is the sentence the provider wrote.
        for marker in ("anthropic does not support", "Only temperature",
                       "does not support", "Input tag", "budget_tokens",
                       "thinking"):
            i = msg.find(marker)
            if i != -1:
                msg = msg[i:i + 95]
                break
        else:
            msg = msg[:95]
        return f"REJECTED  {name}: {msg}"

    u = r.usage
    reasoning = getattr(u, "completion_tokens_details", None)
    hidden = getattr(reasoning, "reasoning_tokens", None) if reasoning else None
    extra = f", hidden={hidden}" if hidden else ""
    return f"ok        completion={u.completion_tokens}{extra}"


async def main() -> None:
    _load_key()
    from app.models import MODELS

    models = [m.id for m in MODELS if m.provider == "anthropic"]
    if len(sys.argv) > 1:                      # optional id filter
        models = [m for m in models if any(a in m for a in sys.argv[1:])]
    print("models:", ", ".join(models), "\n")

    for model in models:
        print(model)
        for mode in MODES:
            # budget_tokens is only worth asking of the model that still takes
            # it; on 4.7+ it is documented as removed and the 400 is the point.
            print(f"   {mode:<14} {await _probe(model, mode)}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
