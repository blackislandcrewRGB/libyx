"""Every shipped model must work on litellm's BUNDLED model-cost map.

Since 2026-07-17 `translator._ensure_litellm()` pins LITELLM_LOCAL_MODEL_COST_MAP=True,
so the bundled map is not a fallback any more — it is the ONLY map every user runs on.
That closed the one route by which a frozen .app could rot from the outside (litellm
otherwise fetches the map from BerriAI's live main branch at import, and the
alias-expansion after the fetch is not exception-wrapped), but it also means a gap in
the bundled map now reaches EVERY user instead of only firewalled ones.

`register_missing_model_costs()` is what makes the bundled map sufficient. This file is
its guard. It exists because two real gaps shipped undetected on the old 1.83.14 pin —
both invisible to every other test, because they only appear when the remote map is
absent:

1. `claude-sonnet-5` — registered for routing, but the entry conferred no reasoning
   support, so litellm's supports_reasoning() gate rejected `thinking={"type":"disabled"}`
   with UnsupportedParamsError. That lever is what keeps Sonnet 5's default-on thinking
   off (~12x output tokens, D-179), and the error subclasses BadRequestError, is not in
   `_PROVIDER_ERRORS`, and so is never retried: the job dies on the first block.
   **Still live on 1.91.3** — sonnet-5 is absent from its bundled map too.

2. `gemini/gemini-3.1-flash-lite` — routes fine from its `gemini/` prefix, so the old
   "register only what cannot route" loop skipped it entirely; but it was absent from
   1.83.14's bundled map, so the same gate rejected its `reasoning_effort="low"` cap.
   **Not reproducible on 1.91.3**: its map carries flash-lite, so the bump alone closed
   this instance. The `needs_reasoning` branch that handles it is kept and is NOT dead
   code — pinning to the bundled map means every future Gemini/Mistral model lands in
   exactly this state (routes from its prefix, absent from a map we no longer refresh)
   until someone bumps litellm. It is the mechanism that makes the pin safe over time;
   it simply has no fleet member exercising it today.

Two different mechanisms, one symptom. Hence the sweep asserts the END state — the exact
call the realtime path makes — rather than any single table, so a third mechanism is
caught too.

Runs in a subprocess: LITELLM_LOCAL_MODEL_COST_MAP is read at `import litellm`, and the
suite imports litellm long before this file, so setting it in-process would be a no-op.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]

# Runs in a fresh interpreter. Goes through `_acompletion_with_backoff` — the real
# chokepoint (8 of 12 litellm call sites) — rather than re-implementing its kwarg
# assembly, so the test cannot drift from the code it guards. It applies the OpenAI
# normalizer and the Anthropic temperature strip internally; the callers contribute
# `_translate_thinking_kwargs`, so the probe does that part exactly as they do.
#
# (An earlier draft duplicated the assembly and forgot the temperature strip, which
# produced a false failure for claude-opus-4-8. Going through the real function is
# the point.)
_PROBE = """
import os, sys, json, asyncio
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
sys.path.insert(0, {repo!r})

from app.models import MODELS
from app import translator as T


async def main():
    T.register_missing_model_costs()
    failures = []
    for m in MODELS:
        kwargs = {{
            "model": m.id,
            "messages": [{{"role": "user", "content": "x"}}],
            "mock_response": "ok",
            "max_tokens": 256,
            "temperature": 0.3,
        }}
        kwargs.update(T._translate_thinking_kwargs(m.id))   # what every caller adds
        levers = [k for k in kwargs if k in ("reasoning_effort", "thinking")]
        try:
            await T._acompletion_with_backoff("offline-map-test", **kwargs)
        except Exception as exc:
            failures.append({{
                "id": m.id,
                "levers": levers,
                "error": f"{{type(exc).__name__}}: {{exc}}"[:160],
            }})
    print(json.dumps({{"total": len(MODELS), "failures": failures}}))


asyncio.run(main())
"""


@pytest.fixture(scope="module")
def offline_probe() -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE.format(repo=str(_REPO))],
        capture_output=True, text=True, encoding="utf-8", cwd=str(_REPO), timeout=180,
    )
    if proc.returncode != 0:
        pytest.fail(f"offline probe crashed (rc={proc.returncode}):\n{proc.stderr[-2000:]}")
    # litellm logs to stdout, so take the last line — the probe prints JSON last.
    line = next(
        (ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("{")), None
    )
    if line is None:
        pytest.fail(f"offline probe emitted no JSON:\n{proc.stdout[-2000:]}")
    return json.loads(line)


def test_every_shipped_model_works_on_the_bundled_map(offline_probe: dict) -> None:
    """The realtime call must succeed for every model with no network map.

    Guards both known mechanisms (missing route, missing reasoning support) and any
    future one, because it asserts the actual acompletion call rather than a table.
    """
    failures = offline_probe["failures"]
    assert not failures, "Models that fail on litellm's bundled cost map:\n" + "\n".join(
        f"  {f['id']} (levers={f['levers']}): {f['error']}" for f in failures
    )


def test_probe_covered_the_whole_fleet(offline_probe: dict) -> None:
    """Guards the guard: a probe that silently tested nothing would pass the test above.

    (This session shipped a `pip-audit` run against an empty requirements list and read
    its "no vulnerabilities" as a pass — vacuous success is not hypothetical.)
    """
    from app.models import MODELS

    assert offline_probe["total"] == len(MODELS) >= 15


# The sweep above sets LITELLM_LOCAL_MODEL_COST_MAP itself, so it cannot notice if
# _ensure_litellm() stops doing so. This is that guard — without it, deleting the pin
# leaves the whole file green while every shipped build silently goes back to fetching
# BerriAI's live main branch at startup.
_PIN_PROBE = """
import os, sys, json
os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)   # the shipped condition
sys.path.insert(0, {repo!r})

from app.translator import _ensure_litellm

litellm = _ensure_litellm()
print(json.dumps({{
    "env": os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP"),
    "map_size": len(litellm.model_cost),
}}))
"""


def test_ensure_litellm_pins_the_bundled_cost_map() -> None:
    """_ensure_litellm() must disable litellm's live cost-map fetch before importing it.

    litellm reads LITELLM_LOCAL_MODEL_COST_MAP at import time, so this only works if the
    variable is set before `import litellm` — hence the fresh interpreter, and hence the
    rule that nothing may import litellm at module level.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _PIN_PROBE.format(repo=str(_REPO))],
        capture_output=True, text=True, encoding="utf-8", cwd=str(_REPO), timeout=120,
    )
    assert proc.returncode == 0, f"pin probe crashed:\n{proc.stderr[-2000:]}"
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("{")), None)
    assert line is not None, f"pin probe emitted no JSON:\n{proc.stdout[-2000:]}"
    result = json.loads(line)

    assert result["env"] == "True", (
        "_ensure_litellm() did not set LITELLM_LOCAL_MODEL_COST_MAP — every shipped "
        "build would fetch BerriAI's live main branch at startup and parse it with a "
        "pinned parser, with no way to roll back an installed .app."
    )

