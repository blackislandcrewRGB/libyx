"""Structural quality checks: re-run translate_book_job per target language
and assert correctness properties on the output EPUB — no LLM evaluation.

Checks performed on each translated EPUB:
  Hard (fail the test):
    - result["errors"] == []                    (chapter-level pipeline errors)
    - data-epyx-untranslated count == 0         (every block was translated)
    - output char count >= 30% of source        (catastrophic drop-out guard)
    - dc:language OPF metadata == expected BCP-47 code

  Soft (logged, never fatal):
    - expansion_ratio = output_chars / source_chars  (CJK expansion is fine)
    - leakthrough = True when a distinctive English phrase survives verbatim
      into a Latin-script translation (skipped for CJK/RTL/Devanagari targets
      where script change is itself evidence of translation)

Language detection is intentionally omitted: langdetect / lingua are not
production dependencies, and false-positive rates on ~275-char samples are
too high for the similar-language pairs in our 43-language list.

This test is gated OFF by default:
  - skipped unless LIBYX_QUALITY_CHECK=1
  - marked @pytest.mark.quality

Run the full sweep with:

    LIBYX_QUALITY_CHECK=1 python3 -m pytest tests/test_quality_structural.py -v -s

Needs a Mistral API key (api_keys.json or MISTRAL_API_KEY env var).
Estimated cost: ~€0.006 for all 43 languages (same as the crash-smoke sweep).
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest
from app.epub_backend import read_book, documents

from lxml import etree

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from smoke_epub import (  # noqa: E402
    CHAPTER_XHTML,
    build_fixture_epub,
    inject_api_keys,
    is_transient,
    slug,
)

from app.epub import _ENGLISH_TO_BCP47
from app.models import TARGET_LANGUAGES

# ── Gating ────────────────────────────────────────────────────────────────
_QUALITY_ENABLED = os.environ.get("LIBYX_QUALITY_CHECK") == "1"

pytestmark = [
    pytest.mark.quality,
    pytest.mark.skipif(
        not _QUALITY_ENABLED,
        reason="structural quality check — set LIBYX_QUALITY_CHECK=1 to run",
    ),
]

# ── Config ────────────────────────────────────────────────────────────────
_MODEL = "mistral/mistral-small-latest"
_MAX_ATTEMPTS = 3
_LANGUAGES = [name for name, _ in TARGET_LANGUAGES]

# Languages whose script change is self-evident evidence of translation;
# verbatim-English leakthrough check is meaningless or misleading for these.
_NON_LATIN_SCRIPT = frozenset({
    "Arabic", "Hebrew", "Persian",
    "Bengali", "Hindi", "Marathi",
    "Thai", "Filipino",
    "Japanese", "Korean", "Mandarin (Simplified)",
})

# Phrases distinctive enough to flag as leaked English if found verbatim.
_ENGLISH_MARKERS = (
    "The old iron gate opened slowly",
    "Birds sang in the tall green trees",
)


@pytest.fixture(autouse=True)
def _load_api_keys(monkeypatch):
    inject_api_keys(monkeypatch)


# ── Helpers ───────────────────────────────────────────────────────────────

def _epub_items(epub_path: Path):
    """Return (book, list-of-ITEM_DOCUMENT-items) from the output EPUB."""
    book = read_book(epub_path, ignore_ncx=True)
    return book, list(documents(book))


def _collect_text_and_markers(items) -> tuple[str, int]:
    """Return (concatenated_plain_text, untranslated_marker_count) from items."""
    parts: list[str] = []
    untranslated = 0
    for item in items:
        raw = item.get_content().decode("utf-8", errors="replace")
        untranslated += raw.count('data-epyx-untranslated="true"')
        try:
            root = etree.fromstring(raw.encode("utf-8"), etree.XMLParser(recover=True))
            parts.append(" ".join(root.itertext()))
        except Exception:
            pass
    return " ".join(parts).strip(), untranslated


# ── Test ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("language", _LANGUAGES)
def test_structural_quality(language, make_runner):
    """Translate fixture EPUB into `language` and assert structural correctness."""
    from app.jobs import translate_book_job
    from app.storage import book_paths, write_bytes_atomic

    epub_id = f"quality-{slug(language)}"
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(paths.source, build_fixture_epub())

    # Source char count: plain text stripped from the fixture chapter.
    try:
        src_root = etree.fromstring(CHAPTER_XHTML, etree.XMLParser(recover=True))
        src_chars = len(" ".join(src_root.itertext()).strip())
    except Exception:
        src_chars = 0

    async def _run():
        runner = make_runner(":memory:")
        await runner.start()
        try:
            return await translate_book_job(
                runner,
                job_id=f"quality-{epub_id}",
                epub_id=epub_id,
                target_language=language,
                model=_MODEL,
                include_colophon=False,
            )
        finally:
            await runner.stop()

    result = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            result = asyncio.run(_run())
            break
        except Exception as exc:  # noqa: BLE001
            if is_transient(exc):
                if attempt < _MAX_ATTEMPTS:
                    time.sleep(2 * attempt)
                    continue
                pytest.skip(
                    f"{language}: transient provider failure after "
                    f"{_MAX_ATTEMPTS} attempts — {exc}"
                )
            raise

    # ── Hard assertions ───────────────────────────────────────────────────
    assert result is not None
    assert result["errors"] == [], (
        f"{language}: chapter errors: {result['errors']}"
    )

    out_path = Path(result["output_path"])
    assert out_path.exists(), f"{language}: output EPUB not written"

    out_book, items = _epub_items(out_path)

    # dc:language must match the expected BCP-47 code.
    lang_meta = out_book.get_metadata("DC", "language")
    expected_bcp47 = _ENGLISH_TO_BCP47.get(language, language)
    assert lang_meta, f"{language}: no dc:language in output OPF"
    assert lang_meta[0][0] == expected_bcp47, (
        f"{language}: dc:language={lang_meta[0][0]!r}, expected {expected_bcp47!r}"
    )

    tgt_text, untranslated = _collect_text_and_markers(items)
    tgt_chars = len(tgt_text)

    # No untranslated blocks surviving to output.
    assert untranslated == 0, (
        f"{language}: {untranslated} block(s) marked data-epyx-untranslated"
    )

    # Translated text must be at least 30% of source (catastrophic drop-out guard).
    if src_chars > 0:
        shrink_ratio = tgt_chars / src_chars
        assert shrink_ratio >= 0.30, (
            f"{language}: output text is {shrink_ratio:.0%} of source "
            f"({tgt_chars} vs {src_chars} chars) — catastrophic drop-out"
        )

    # ── Soft signals: logged, never fatal ────────────────────────────────
    expansion_ratio = tgt_chars / src_chars if src_chars > 0 else 0.0
    leakthrough = (
        language not in _NON_LATIN_SCRIPT
        and any(marker in tgt_text for marker in _ENGLISH_MARKERS)
    )
    print(
        f"[quality] {language:<22} "
        f"expansion_ratio={expansion_ratio:.2f} "
        f"leakthrough={leakthrough}"
    )
