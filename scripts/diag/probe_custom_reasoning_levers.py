"""Which request field changes a custom endpoint model's reasoning?

LIVE CALLS — spends money on the user's own custom-endpoint key. Six requests,
each capped at ``max_tokens=2500``; on qwen/qwen3.8-max-0902 via OpenRouter
($6/M output) the worst case is 6 × 2 500 × $6/M ≈ $0.09.

Why: a run on that model spent all 12 000 output tokens thinking and wrote
nothing (docs/CUSTOM_ENDPOINT_REASONING_INVESTIGATION.md §1). Libyx sends no
reasoning setting to a ``custom/`` model (translator.py `_gemini_low_thinking`,
D-689). Before a user-facing Reasoning choice picks a wire shape, this measures
which shape the endpoint actually honours.

The arms go through ``extra_body`` — the channel litellm forwards verbatim; a
``reasoning_effort`` KWARG is refused client-side for an unknown openai-route
model (D-689, measured). Arm 0 sends nothing and is the control: a lever that
reads the same as arm 0 did nothing. Arm "high" is there so the probe can fail
in the other direction too — a lever that moves nothing moves neither way.

The prompt is constructed here, not taken from a book (D-610). The key is read
from api_keys.json and never printed.

    .venv/bin/python scripts/diag/probe_custom_reasoning_levers.py [model] [--reps N]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.custom_endpoint import normalize_base_url  # noqa: E402

STORE = Path.home() / "Library" / "Application Support" / "Libyx" / "api_keys.json"
MAX_TOKENS = 2500
OUTPUT_PRICE_PER_TOKEN = 6e-6   # qwen3.8-max-0902 on OpenRouter, public metadata

SYSTEM = (
    "You translate English into Swedish. Reply with JSON only, no prose: "
    '{"t": "<the translation>"}'
)
USER = (
    "The committee met on a rainy Tuesday and, after a long argument about the "
    "budget, agreed to postpone every decision until the spring."
)

ARMS: list[tuple[str, dict | None]] = [
    ("0 control (nothing)", None),
    ("1 reasoning_effort=low", {"reasoning_effort": "low"}),
    ("2 reasoning.effort=low", {"reasoning": {"effort": "low"}}),
    ("3 reasoning.effort=high", {"reasoning": {"effort": "high"}}),
    ("4 reasoning.enabled=false", {"reasoning": {"enabled": False}}),
    ("5 reasoning_effort=none", {"reasoning_effort": "none"}),
]


def _reasoning_tokens(usage) -> int | None:
    details = getattr(usage, "completion_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
    if details is None:
        return None
    if isinstance(details, dict):
        return details.get("reasoning_tokens")
    return getattr(details, "reasoning_tokens", None)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = args[0] if args else "qwen/qwen3.8-max-0902"
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 1

    store = json.loads(STORE.read_text(encoding="utf-8"))
    base = normalize_base_url(store.get("custom_base_url", ""))
    key = store.get("custom", "")
    if not base:
        sys.exit("No custom endpoint saved.")

    import litellm  # the pinned one, from the venv

    print(f"endpoint host: {base.split('/')[2]}   model: {model}   max_tokens: {MAX_TOKENS}   reps: {reps}")
    print(f"{'arm':<28} {'rep':>3} {'finish':>8} {'reason':>7} {'compl':>6} {'answer':>7} {'sec':>6} {'$':>7}  note")
    spent = 0.0
    for name, extra in ARMS:
        for rep in range(reps):
            kwargs = dict(
                model=f"openai/{model}", api_base=base, api_key=key or "libyx-no-key",
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
                max_tokens=MAX_TOKENS, temperature=0.3, timeout=600,
            )
            if extra is not None:
                kwargs["extra_body"] = extra
            t0 = time.monotonic()
            try:
                resp = litellm.completion(**kwargs)
            except Exception as exc:  # the refusal IS a result for this probe
                print(f"{name:<28} {rep:>3} {'ERROR':>8} {'':>7} {'':>6} {'':>7} {time.monotonic() - t0:>6.1f} {'':>7}  "
                      f"{type(exc).__name__}: {str(exc)[:160]}")
                continue
            secs = time.monotonic() - t0
            choice = resp.choices[0]
            text = (choice.message.content or "").strip()
            usage = resp.usage
            compl = getattr(usage, "completion_tokens", 0) or 0
            reason = _reasoning_tokens(usage)
            cost = compl * OUTPUT_PRICE_PER_TOKEN
            spent += cost
            parsed = "json" if text.startswith("{") and '"t"' in text else ("text" if text else "EMPTY")
            print(f"{name:<28} {rep:>3} {choice.finish_reason or '':>8} {str(reason):>7} {compl:>6} "
                  f"{len(text):>7} {secs:>6.1f} {cost:>7.4f}  {parsed}")
    print(f"\noutput spend ≈ ${spent:.4f} (input ≈ 60 tokens per call, negligible)")


if __name__ == "__main__":
    main()
