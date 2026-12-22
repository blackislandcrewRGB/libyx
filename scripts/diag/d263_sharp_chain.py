"""D-263 §10 — the one remaining verification: the whole chain in one sharp run.

Runs UNPATCHED production code against Groq via the custom endpoint with a model
that refuses `json_schema` (`llama-3.3-70b-versatile`). What has to be true:

  1. the first call 400s on json_schema,
  2. `_downgrade_response_format` classifies it and rewrites the request,
  3. the model id is added to `_LEARNED_NO_JSON_SCHEMA`,
  4. **the retried call validates** — this is the step the quota ate on 07-31,
  5. Pass 1b (the big nested voice schema) then also validates.

6 000 chars deliberately: §8b measured that size to validate on the first
downgraded attempt, so it exercises the same chain for ~half the tokens. The
downgrade retry is not the Pydantic self-correction retry — it fires on the
first call to a fresh model regardless of input size.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

KEYS = Path.home() / "Library/Application Support/Libyx/api_keys.json"
BOOK = corpus.sample_book()
MODEL = "custom/llama-3.3-70b-versatile"
CHARS = 6_000

# Env before importing app.* — custom_endpoint reads these at call time, but the
# sidecar sets them at spawn, so mirror that ordering exactly.
_keys = json.loads(KEYS.read_text(encoding="utf-8"))
os.environ["LIBYX_CUSTOM_BASE_URL"] = _keys["custom_base_url"]
os.environ["LIBYX_CUSTOM_API_KEY"] = _keys["custom"]

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from app import translator                                          # noqa: E402
from app.epub import extract_book_chapters                          # noqa: E402
from app.glossary import (build_glossary_fast,                      # noqa: E402
                          build_style_analysis_realtime)


async def main() -> int:
    chapters = [c for c in extract_book_chapters(BOOK.read_bytes()) if len(c) > 400]
    text = "\n\n".join(chapters)[:CHARS]
    print(f"book={BOOK.name}  chapters={len(chapters)}  sending={len(text)} chars")
    print(f"base_url={os.environ['LIBYX_CUSTOM_BASE_URL']}  model={MODEL}")
    print(f"learned-set before: {translator._LEARNED_NO_JSON_SCHEMA}\n")

    fast = await build_glossary_fast(text, MODEL, target_language="Swedish")
    learned = set(translator._LEARNED_NO_JSON_SCHEMA)
    print("\n── Pass 1a ──")
    print(f"  VALIDATED: {type(fast).__name__}")
    print(f"  names={len(fast.names)} terms={len(fast.terms)} "
          f"idioms={len(fast.idiomatic_phrases)}")
    print(f"  sample names: {fast.names[:6]}")
    print(f"  learned-no-json_schema: {learned}")
    if MODEL not in learned:
        print("  !! downgrade never fired — model accepted json_schema this time")

    # 1b is reported separately: on 07-31 the quota ate this call and took Pass
    # 1a's evidence down with it in the traceback. A 1b failure must not cost us
    # the 1a result a second time.
    try:
        style, attempts = await build_style_analysis_realtime(
            text, fast, MODEL, target_language="Swedish")
    except Exception as exc:                                   # noqa: BLE001
        print("\n── Pass 1b ── FAILED")
        print(f"  {type(exc).__name__}: {str(exc)[:300]}")
        return 2
    print("\n── Pass 1b ──")
    print(f"  VALIDATED after {attempts} attempt(s)")
    vp = style.voice_profile
    print(f"  voice_profile present: {vp is not None}")
    if vp:
        print(f"  tone={vp.tone!r} register={vp.language_register!r} "
              f"pov={vp.narrator_pov!r}")
    print(f"  character_voices={len(style.character_voices)} "
          f"style_examples={len(style.style_examples)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
