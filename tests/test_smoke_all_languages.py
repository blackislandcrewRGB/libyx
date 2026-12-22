"""Crash-smoke test: run translate_book_job once per target language.

This is a CRASH smoke test, not a quality evaluation. For every language
in app.models.TARGET_LANGUAGES it runs the real translation pipeline
against a tiny fixture EPUB and asserts the pipeline survives without
raising — exercising spine read, block selection, block-ID validation,
EPUB rebuild and colophon generation.

It makes real (cheap) LLM calls, so it is gated OFF by default:
  - skipped unless the environment variable LIBYX_SMOKE_LLM=1 is set
  - marked @pytest.mark.smoke for explicit selection / deselection

A plain `pytest` run never executes it and needs no API key.

Run the full 43-language sweep with:

    LIBYX_SMOKE_LLM=1 python3 -m pytest tests/test_smoke_all_languages.py -v -s

It needs a Mistral API key reachable by the pipeline (api_keys.json in the
Libyx user-data dir, or the provider's env var). Estimated cost for the
whole sweep with mistral-small is a few cents.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path

import pytest
from app.epub_backend import read_book

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from smoke_epub import (  # noqa: E402
    build_fixture_epub as _build_fixture_epub,
    inject_api_keys,
    is_transient as _is_transient,
    slug as _slug,
)

from app.colophon import _L10N as _COLOPHON_L10N
from app.models import TARGET_LANGUAGES


@pytest.fixture(autouse=True)
def _load_api_keys(monkeypatch):
    inject_api_keys(monkeypatch)


# ── Gating ────────────────────────────────────────────────────────────────
_SMOKE_ENABLED = os.environ.get("LIBYX_SMOKE_LLM") == "1"

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        not _SMOKE_ENABLED,
        reason="real-LLM smoke test — set LIBYX_SMOKE_LLM=1 to run",
    ),
]

# ── Config ────────────────────────────────────────────────────────────────
_SMOKE_MODEL = "mistral/mistral-small-latest"
_MAX_ATTEMPTS = 3
_LANGUAGES = [name for name, _ in TARGET_LANGUAGES]


@pytest.mark.parametrize("language", _LANGUAGES)
def test_translate_smoke(language, make_runner, caplog):
    """Translate the fixture EPUB into `language` — assert no crash."""
    from app.jobs import translate_book_job
    from app.storage import book_paths, write_bytes_atomic

    # ── Arrange: write the fixture under a fresh epub_id ──────────────────
    epub_id = f"smoke-{_slug(language)}"
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(paths.source, _build_fixture_epub())

    src_spine = len(read_book(paths.source, ignore_ncx=True).spine)

    async def _run():
        runner = make_runner(":memory:")
        await runner.start()
        try:
            return await translate_book_job(
                runner,
                job_id=f"smoke-{epub_id}",
                epub_id=epub_id,
                target_language=language,
                model=_SMOKE_MODEL,
                include_colophon=True,
            )
        finally:
            await runner.stop()

    # ── Act: run the pipeline, retrying only on transient provider errors ─
    result = None
    with caplog.at_level(logging.WARNING):
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            caplog.clear()
            try:
                result = asyncio.run(_run())
                break
            except Exception as exc:  # noqa: BLE001
                if _is_transient(exc):
                    if attempt < _MAX_ATTEMPTS:
                        time.sleep(2 * attempt)
                        continue
                    pytest.skip(
                        f"{language}: transient provider failure after "
                        f"{_MAX_ATTEMPTS} attempts — {exc}"
                    )
                raise  # non-transient → genuine crash → fail the test

    # ── Assert: hard pass/fail signals ───────────────────────────────────
    assert result is not None
    assert result["errors"] == [], (
        f"{language}: pipeline reported chapter errors: {result['errors']}"
    )

    out_path = Path(result["output_path"])
    assert out_path.exists(), f"{language}: output EPUB not written: {out_path}"

    out_book = read_book(out_path, ignore_ncx=True)  # must not raise
    # The colophon adds one spine document, so output >= source; a dropped
    # chapter would push output below source and fail here.
    assert len(out_book.spine) >= src_spine, (
        f"{language}: spine shrank — {len(out_book.spine)} < {src_spine}"
    )

    # ── Soft signals: surfaced in output, never fatal ────────────────────
    hallucination_flags = sum(
        1 for r in caplog.records if "hallucinated output" in r.getMessage()
    )
    colophon_localized = language in _COLOPHON_L10N
    print(
        f"[smoke] {language:<22} "
        f"colophon={'localized' if colophon_localized else 'ENGLISH-FALLBACK'} "
        f"hallucination_flags={hallucination_flags}"
    )
