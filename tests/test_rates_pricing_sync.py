"""Drift-guard: the frontend RATES table must stay in sync with PRICING.

`src/main.ts` holds a hand-maintained `RATES` table that drives the pre-run
cost estimate. It silently drifted from `app/pricing.py` once (backlog #10):
Mistral Small was left at old pricing and the Anthropic cacheWrite values were
stale 5m-TTL rates. This test fails the moment the two diverge again.
"""

import re
from pathlib import Path

import pytest

from app.models import MODELS
from app.pricing import PRICING

_MAIN_TS = Path(__file__).resolve().parents[1] / "src" / "main.ts"

_RATES_BLOCK_RE = re.compile(r"const RATES:[^=]*=\s*\{(.*?)\n\};", re.DOTALL)
_ENTRY_RE = re.compile(
    r'"(?P<id>[^"]+)"\s*:\s*\{\s*'
    r"input:\s*(?P<input>[0-9.]+)\s*,\s*"
    r"output:\s*(?P<output>[0-9.]+)\s*,\s*"
    r"cacheWrite:\s*(?P<cacheWrite>[0-9.]+)\s*,\s*"
    r"cacheRead:\s*(?P<cacheRead>[0-9.]+)\s*,?\s*\}"
)


def _parse_rates() -> dict[str, dict[str, float]]:
    block = _RATES_BLOCK_RE.search(_MAIN_TS.read_text(encoding="utf-8"))
    assert block, "RATES object literal not found in src/main.ts"
    return {
        m.group("id"): {
            "input": float(m.group("input")),
            "output": float(m.group("output")),
            "cacheWrite": float(m.group("cacheWrite")),
            "cacheRead": float(m.group("cacheRead")),
        }
        for m in _ENTRY_RE.finditer(block.group(1))
    }


_RATES = _parse_rates()
_MODEL_IDS = [m.id for m in MODELS]


@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_rates_has_entry_for_every_model(model_id: str) -> None:
    assert model_id in _RATES, (
        f"{model_id} is in app/models.py MODELS but missing from the RATES "
        f"table in src/main.ts — add it so the cost estimate shows."
    )


@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_rates_match_pricing(model_id: str) -> None:
    if model_id not in _RATES:
        pytest.skip("missing entry — see test_rates_has_entry_for_every_model")
    assert model_id in PRICING, f"{model_id} missing from app/pricing.py PRICING"
    r = _RATES[model_id]
    p = PRICING[model_id]
    assert r["input"] == p.input_per_mtok, f"{model_id} input rate drift"
    assert r["output"] == p.output_per_mtok, f"{model_id} output rate drift"
    assert r["cacheRead"] == p.cache_read_per_mtok, f"{model_id} cacheRead drift"
    # cacheWrite mirrors the 1h-TTL rate; non-Anthropic models default to 0.0.
    assert r["cacheWrite"] == p.cache_write_1h_per_mtok, f"{model_id} cacheWrite drift"


def test_no_rates_entries_outside_models() -> None:
    extra = set(_RATES) - set(_MODEL_IDS)
    assert not extra, f"RATES table has entries not in MODELS: {sorted(extra)}"
