"""Tests for the missing-dc:creator warning (D-094).

Low-severity case: an EPUB with no dc:creator in the OPF parses and
translates fine, but the job should log a warning and the colophon must
render a sane author string (target-language fallback) rather than empty.
"""
from __future__ import annotations

import asyncio
import io
import logging
import zipfile
from unittest.mock import AsyncMock, patch

import pytest

from app.colophon import build_colophon_xhtml
from app.translator import ChapterOmissionReport


# ── EPUB fixture ──────────────────────────────────────────────────────────────


def _make_epub_no_creator() -> bytes:
    """Minimal translatable EPUB with no dc:creator in the OPF."""
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">test-no-creator</dc:identifier>'
        '<dc:title>No Creator Book</dc:title>'
        # No dc:creator
        '<dc:language>en</dc:language>'
        '<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>'
        '</metadata>'
        '<manifest>'
        '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
        '</manifest>'
        '<spine><itemref idref="ch1"/></spine>'
        '</package>'
    )
    ch1 = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        '<head><title>Chapter 1</title></head>'
        '<body><p>Hello world.</p></body>'
        '</html>'
    )
    container = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"'
        ' version="1.0">'
        '<rootfiles>'
        '<rootfile full-path="OEBPS/content.opf"'
        ' media-type="application/oebps-package+xml"/>'
        '</rootfiles>'
        '</container>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip",
                    compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/ch1.xhtml", ch1)
    return buf.getvalue()


# ── helpers ───────────────────────────────────────────────────────────────────


async def _run_job(epub_bytes: bytes):
    from app.job_runner import JobRunner
    from app.jobs import translate_book_job
    from app.storage import book_paths

    epub_id = "test-no-creator-book"
    job_id = "test-job-no-creator"
    runner = JobRunner()
    await runner.start()
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.source.write_bytes(epub_bytes)
    exc_caught = None
    try:
        with (
            patch("app.jobs.translate_chapter",
                  new_callable=AsyncMock,
                  return_value=("<p>Translated.</p>", "", ChapterOmissionReport())),
            patch("app.jobs.translate_book_toc", AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs.reinject_heads_in_output_epub"),
            patch("app.jobs._emit_single_pass_calibration",
                  AsyncMock(return_value=None)),
            patch("app.jobs._try_normalize_asterisks", return_value=None),
            patch("app.jobs._post_normalize_finalise", return_value=None),
            patch("app.jobs._save_production_summary"),
            patch("app.jobs._try_inject_colophon"),
            patch("app.jobs._build_run_stats", return_value={}),
        ):
            await translate_book_job(
                runner=runner,
                job_id=job_id,
                epub_id=epub_id,
                target_language="Swedish",
                model="claude-sonnet-4-6",
                glossary_mode="off",
            )
    except Exception as exc:
        exc_caught = exc
    state = await runner.get_state(job_id)
    await runner.stop()
    return state, exc_caught


# ── tests ─────────────────────────────────────────────────────────────────────


def test_missing_creator_logs_warning(caplog):
    """translate_book_job must log a warning when the EPUB has no dc:creator."""
    with caplog.at_level(logging.WARNING, logger="app.jobs"):
        asyncio.run(_run_job(_make_epub_no_creator()))
    warning_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("dc:creator" in m for m in warning_msgs), (
        f"expected a dc:creator warning, got: {warning_msgs}"
    )


def test_missing_creator_job_completes():
    """A missing dc:creator must not abort the job — status must be complete."""
    state, exc = asyncio.run(_run_job(_make_epub_no_creator()))
    assert exc is None, f"job raised unexpectedly: {exc!r}"
    assert state["status"] == "complete"


def test_colophon_uses_author_fallback_when_meta_author_is_none():
    """build_colophon_xhtml must use the target-language author_fallback string
    when meta['author'] is None, not an empty string."""
    html = build_colophon_xhtml(
        meta={"title": "Test Book", "author": None},
        epub_id="test-epub-id",
        target_language="Swedish",
        translate_stats=None,
        polish_stats=None,
    )
    # Swedish fallback: "okänd författare"
    assert "okänd" in html, (
        f"Expected Swedish author fallback 'okänd författare' in colophon, got: {html[:500]}"
    )


def test_colophon_uses_author_fallback_when_meta_author_is_absent():
    """build_colophon_xhtml must handle a meta dict that has no 'author' key at all."""
    html = build_colophon_xhtml(
        meta={"title": "Test Book"},  # no 'author' key
        epub_id="test-epub-id",
        target_language="English",
        translate_stats=None,
        polish_stats=None,
    )
    # English fallback: "unknown author"
    assert "unknown author" in html, (
        f"Expected English author fallback in colophon, got: {html[:500]}"
    )
