"""What an empty account costs in time before Libyx says so.

A 429 usually means "slow down" and the backoff ladder is right. An account with
no money answers 429 too, and answers it again in ten seconds, and in forty, and
in a hundred — so every wait in front of it is spent re-asking a question with a
fixed answer, while the screen says nothing is wrong.

This drives the real `_translate_batch` against a stub that always raises the
provider's own billing message, with `asyncio.sleep` recorded instead of slept,
and reports the two numbers that matter: refused round trips, and seconds
waited. It runs both arms — the guard as shipped, and the guard disabled — so
the improvement is a measurement and not a claim.

The second block is the control that gives the first one meaning: a genuine
throttling 429 must still get the whole ladder. A "fix" that made both rows fast
would have removed retrying, not improved it.

READ-ONLY and OFFLINE. `litellm.acompletion` is replaced for the duration; no
request leaves the machine and nothing is billed.

    .venv/bin/python scripts/diag/permanent_refusal_cost.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import app.translator as T  # noqa: E402

#: What each provider actually sends when the money is gone, and one real
#: throttling message to prove the ladder still runs for those.
CASES = {
    "anthropic, no credit":
        "Your credit balance is too low to access the Anthropic API.",
    "openai, no quota":
        "You exceeded your current quota, please check your plan and billing "
        "details. (insufficient_quota)",
    "google, prepay gone":
        "429 RESOURCE_EXHAUSTED. Your prepayment credits are depleted.",
    "mistral, no balance":
        '429 {"message":"Insufficient balance"}',
    "google, zero quota":
        "429 RESOURCE_EXHAUSTED: Quota exceeded for quota metric "
        "'free_tier_requests, limit: 0, model: gemini-3.1-pro",
    "TRANSIENT (control)":
        "429 Too Many Requests. Please retry shortly.",
}


def _run(message: str, *, guard: bool) -> tuple[int, float]:
    import litellm

    slept: list[float] = []
    calls = {"n": 0}
    real_sleep = asyncio.sleep

    async def fake_sleep(d, *a, **k):
        slept.append(float(d))
        return await real_sleep(0)

    async def boom(**kwargs):
        calls["n"] += 1
        raise litellm.RateLimitError(
            message=message, llm_provider="anthropic", model="m")

    original_guard = T._is_permanent_account_error
    original_call = litellm.acompletion
    if not guard:
        T._is_permanent_account_error = lambda exc: False
    T.asyncio.sleep = fake_sleep
    litellm.acompletion = boom
    try:
        blocks = [{"id": i, "html": f"<p>block {i}</p>"} for i in range(12)]
        asyncio.run(T._translate_batch(
            blocks, "Swedish", "claude-opus-4-8", None, "", temperature=0.3))
    except Exception:  # noqa: BLE001 — the abort is the expected outcome
        pass
    finally:
        litellm.acompletion = original_call
        T.asyncio.sleep = real_sleep
        T._is_permanent_account_error = original_guard
    # Sub-second entries are the adaptive pre-call delay, not a retry wait.
    return calls["n"], sum(w for w in slept if w >= 1.0)


def main() -> int:
    print(f"{'case':24} {'guard':8} {'calls':>6} {'waited':>9}")
    for label, message in CASES.items():
        for guard in (False, True):
            n, waited = _run(message, guard=guard)
            print(f"{label:24} {'on' if guard else 'off':8} {n:6} {waited:8.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
