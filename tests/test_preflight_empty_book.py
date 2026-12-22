"""Tests for the EmptyBookError preflight guard (D-094).

Silent failure mode: safe_read_epub succeeds but the OPF manifest has no
ITEM_DOCUMENT entries. Without the guard the translation loop runs on an
empty doc_items list and writes a body-less EPUB with status=complete.
"""
from __future__ import annotations

import asyncio
import io
import zipfile
from unittest.mock import AsyncMock, patch

import pytest

from app.epub import EmptyBookError
from app.job_runner import JobRunner
from app.jobs import translate_book_job
from app.storage import book_paths


# ── EPUB fixture ──────────────────────────────────────────────────────────────


def _make_epub_no_docs() -> bytes:
    """Minimal EPUB whose manifest contains no XHTML/HTML document items."""
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">test-empty</dc:identifier>'
        '<dc:title>Empty Test Book</dc:title>'
        '<dc:creator>Test Author</dc:creator>'
        '<dc:language>en</dc:language>'
        '<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>'
        '</metadata>'
        '<manifest>'
        '<item id="css" href="style.css" media-type="text/css"/>'
        '</manifest>'
        '<spine></spine>'
        '</package>'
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
        zf.writestr("OEBPS/style.css", "body { font-family: serif; }")
    return buf.getvalue()


# ── helper ────────────────────────────────────────────────────────────────────


async def _run(epub_bytes: bytes):
    epub_id = "test-empty-book"
    job_id = "test-job-empty"
    runner = JobRunner()
    await runner.start()
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.source.write_bytes(epub_bytes)
    exc_caught = None
    try:
        with (
            patch("app.jobs.translate_book_toc", AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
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


def test_empty_book_raises_empty_book_error():
    state, exc = asyncio.run(_run(_make_epub_no_docs()))
    assert isinstance(exc, EmptyBookError), f"expected EmptyBookError, got {exc!r}"


def test_empty_book_sets_status_failed():
    state, exc = asyncio.run(_run(_make_epub_no_docs()))
    assert state["status"] == "failed"


def test_empty_book_error_message_is_informative():
    state, exc = asyncio.run(_run(_make_epub_no_docs()))
    assert exc is not None
    msg = str(exc)
    assert "no readable chapters" in msg or "no document items" in msg


def test_empty_book_error_message_in_state():
    state, _exc = asyncio.run(_run(_make_epub_no_docs()))
    assert state.get("error"), "state should carry the error string"
    assert "no" in state["error"].lower()
