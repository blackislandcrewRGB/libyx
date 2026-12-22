"""D-727: scheduled price changes switch on the day, and both sides agree."""
import re
from datetime import datetime, timezone
from pathlib import Path

from app.pricing import PRICING, _SCHEDULED_PRICING, resolve_pricing

_MAIN_TS = (Path(__file__).resolve().parents[1] / "src/main.ts").read_text("utf-8")


def _utc(*a) -> datetime:
    return datetime(*a, tzinfo=timezone.utc)


def test_argon_doubles_on_1_december_2026() -> None:
    before = resolve_pricing("gemini/gemini-4-argon", at=_utc(2026, 11, 30, 23, 59))
    after = resolve_pricing("gemini/gemini-4-argon", at=_utc(2026, 12, 1, 0, 0))
    assert (before.input_per_mtok, before.output_per_mtok, before.cache_read_per_mtok) == (2.0, 10.0, 0.10)
    assert (after.input_per_mtok, after.output_per_mtok, after.cache_read_per_mtok) == (4.0, 20.0, 0.20)


def test_flash_doubles_on_1_january_2027() -> None:
    for m in ("gemini/gemini-3.8-flash", "gemini/gemini-3.6-flash"):
        assert resolve_pricing(m, at=_utc(2026, 12, 31, 23)).output_per_mtok == 3.75
        assert resolve_pricing(m, at=_utc(2027, 1, 1)).output_per_mtok == 7.50


def test_unscheduled_models_are_untouched() -> None:
    assert resolve_pricing("claude-sonnet-5-5", at=_utc(2030, 1, 1)) is PRICING["claude-sonnet-5-5"]


def test_naive_datetime_is_refused() -> None:
    import pytest
    with pytest.raises(ValueError):
        resolve_pricing("gemini/gemini-4-argon", at=datetime(2026, 12, 2))


def test_main_ts_mirrors_every_scheduled_row() -> None:
    block = re.search(r"const SCHEDULED_RATES:[^=]*=\s*\{(.*?)\n\};", _MAIN_TS, re.S)
    assert block, "SCHEDULED_RATES not found in src/main.ts"
    ts = {}
    for model, when, i, o, r in re.findall(
            r'"([^"]+)":\s*\[\{ from: "([^"]+)", rates: \{ input: ([\d.]+), output:\s*([\d.]+), cacheWrite: 0, cacheRead: ([\d.]+) \} \}\]',
            block.group(1)):
        ts[model] = (datetime.fromisoformat(when.replace("Z", "+00:00")), float(i), float(o), float(r))
    py = {m: (w, row.input_per_mtok, row.output_per_mtok, row.cache_read_per_mtok)
          for m, sched in _SCHEDULED_PRICING.items() for w, row in sched}
    assert ts == py
