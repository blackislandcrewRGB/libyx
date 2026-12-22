"""The two glossary-default maps are hand-mirrored — gate them.

`_GLOSSARY_DEFAULT_BY_PROVIDER` (app/models.py) decides which model the sidecar
actually runs Pass 1a on; `GLOSSARY_FALLBACK_MODEL` (src/main.ts) decides which
model the *cost estimate* and the start payload name. Nothing kept them in step
but a comment on each saying "keep the two in sync", which is the shape that
shipped a silently-wrong target-language list before (D-240).

A drift here is quiet in the worst way: the estimate prices one model, the run
bills another, and no test fails.

Note the deliberate key difference — Python keys the map by the provider name
used in `MODELS` ("google"), TypeScript by the name `modelToProvider` returns
("gemini"). That is a real, load-bearing difference, so it is encoded here
rather than asserted away.
"""
from __future__ import annotations

import re
from pathlib import Path

from app.models import _GLOSSARY_DEFAULT_BY_PROVIDER

MAIN_TS = Path(__file__).resolve().parent.parent / "src" / "main.ts"

# python provider key -> typescript provider key
_KEY_ALIASES = {"google": "gemini"}


def _parse_ts_map() -> dict[str, str]:
    src = MAIN_TS.read_text(encoding="utf-8")
    m = re.search(
        r"const GLOSSARY_FALLBACK_MODEL:\s*Record<string,\s*string>\s*=\s*\{(.*?)\}",
        src, re.S,
    )
    assert m, "GLOSSARY_FALLBACK_MODEL not found in src/main.ts"
    return dict(re.findall(r"(\w+)\s*:\s*\"([^\"]+)\"", m.group(1)))


def test_glossary_default_maps_agree() -> None:
    ts = _parse_ts_map()
    py = {_KEY_ALIASES.get(k, k): v for k, v in _GLOSSARY_DEFAULT_BY_PROVIDER.items()}
    assert py == ts, (
        "app/models.py::_GLOSSARY_DEFAULT_BY_PROVIDER and "
        "src/main.ts::GLOSSARY_FALLBACK_MODEL disagree.\n"
        f"  python (aliased to TS keys): {py}\n"
        f"  typescript:                  {ts}\n"
        "The estimate would price a different model than the run bills."
    )


def test_ts_map_is_not_empty() -> None:
    """Guards the regex itself: a refactor that renames or reformats the TS
    constant must fail loudly here rather than silently parse to {} and make
    the parity assertion vacuous."""
    assert len(_parse_ts_map()) >= 4
