"""Tests for the AllChaptersSkippedError preflight guard (D-094).

Silent failure mode: an EPUB has document items but every chapter is
classified non-translatable (cover, copyright, toc, boilerplate …).
Without the guard the translation loop runs over zero chapters and writes
an unmodified copy of the source EPUB with status=complete.
"""
from __future__ import annotations

import asyncio
import io
import zipfile
from unittest.mock import AsyncMock, patch

import pytest

from app.epub import AllChaptersSkippedError
from app.job_runner import JobRunner
from app.jobs import translate_book_job
from app.storage import book_paths


# ── EPUB fixtures ─────────────────────────────────────────────────────────────


def _container_xml() -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"'
        ' version="1.0">'
        '<rootfiles>'
        '<rootfile full-path="OEBPS/content.opf"'
        ' media-type="application/oebps-package+xml"/>'
        '</rootfiles>'
        '</container>'
    )


def _make_epub_all_cover() -> bytes:
    """EPUB with one chapter whose <body> carries epub:type='cover'.
    chapter_is_non_translatable returns (True, 'cover') for it."""
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">test-all-cover</dc:identifier>'
        '<dc:title>All Cover Book</dc:title>'
        '<dc:creator>Test Author</dc:creator>'
        '<dc:language>en</dc:language>'
        '<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>'
        '</metadata>'
        '<manifest>'
        '<item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>'
        '</manifest>'
        '<spine><itemref idref="cover"/></spine>'
        '</package>'
    )
    cover_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"'
        ' xmlns:epub="http://www.idpf.org/2007/ops">'
        '<head><title>Cover</title></head>'
        '<body epub:type="cover"><img src="cover.jpg" alt="cover"/></body>'
        '</html>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip",
                    compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", _container_xml())
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/cover.xhtml", cover_xhtml)
    return buf.getvalue()


def _make_epub_mixed() -> bytes:
    """EPUB with one cover chapter (skipped) and one body chapter (translatable)."""
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">test-mixed</dc:identifier>'
        '<dc:title>Mixed Book</dc:title>'
        '<dc:creator>Test Author</dc:creator>'
        '<dc:language>en</dc:language>'
        '<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>'
        '</metadata>'
        '<manifest>'
        '<item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
        '</manifest>'
        '<spine>'
        '<itemref idref="cover"/>'
        '<itemref idref="ch1"/>'
        '</spine>'
        '</package>'
    )
    cover_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"'
        ' xmlns:epub="http://www.idpf.org/2007/ops">'
        '<head><title>Cover</title></head>'
        '<body epub:type="cover"><img src="cover.jpg" alt="cover"/></body>'
        '</html>'
    )
    ch1_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        '<head><title>Chapter 1</title></head>'
        '<body><p>Hello world.</p></body>'
        '</html>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip",
                    compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", _container_xml())
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/cover.xhtml", cover_xhtml)
        zf.writestr("OEBPS/ch1.xhtml", ch1_xhtml)
    return buf.getvalue()


# ── helper ────────────────────────────────────────────────────────────────────


async def _run(epub_bytes: bytes, *, chapter_overrides=None):
    epub_id = "test-all-skipped"
    job_id = "test-job-skipped"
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
                  return_value=("<p>Translated.</p>", "")),
            patch("app.jobs.translate_book_toc", AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs._emit_single_pass_calibration",
                  AsyncMock(return_value=None)),
        ):
            await translate_book_job(
                runner=runner,
                job_id=job_id,
                epub_id=epub_id,
                target_language="Swedish",
                model="claude-sonnet-4-6",
                glossary_mode="off",
                chapter_overrides=chapter_overrides,
            )
    except Exception as exc:
        exc_caught = exc
    state = await runner.get_state(job_id)
    await runner.stop()
    return state, exc_caught


# ── tests ─────────────────────────────────────────────────────────────────────


def test_all_skipped_raises_all_chapters_skipped_error():
    """All-cover EPUB must raise AllChaptersSkippedError."""
    state, exc = asyncio.run(_run(_make_epub_all_cover()))
    assert isinstance(exc, AllChaptersSkippedError), (
        f"expected AllChaptersSkippedError, got {exc!r}"
    )


def test_all_skipped_sets_status_failed():
    state, _exc = asyncio.run(_run(_make_epub_all_cover()))
    assert state["status"] == "failed"


def test_all_skipped_error_message_is_informative():
    _state, exc = asyncio.run(_run(_make_epub_all_cover()))
    assert exc is not None
    msg = str(exc)
    assert "non-translatable" in msg


def test_all_skipped_error_is_distinct_from_empty_book():
    """AllChaptersSkippedError message must differ from EmptyBookError so the
    failure log is diagnostic (different wording for different root causes)."""
    from app.epub import EmptyBookError
    empty_msg = str(EmptyBookError())
    skipped_msg = str(AllChaptersSkippedError(1))
    assert empty_msg != skipped_msg
    # empty: "no … chapters", skipped: "non-translatable"
    assert "non-translatable" not in empty_msg
    assert "non-translatable" in skipped_msg


def test_mixed_epub_does_not_raise():
    """An EPUB with at least one translatable chapter must not raise
    AllChaptersSkippedError — the guard fires only when ALL chapters are skipped."""
    state, exc = asyncio.run(_run(_make_epub_mixed()))
    assert not isinstance(exc, AllChaptersSkippedError), (
        "mixed EPUB (one cover + one body chapter) must not trigger the guard"
    )


# ── chapter_overrides (selection panel) ────────────────────────────────────────


def test_override_forces_skipped_cover_on():
    """An all-cover EPUB normally raises AllChaptersSkippedError; forcing the
    cover ON via chapter_overrides must translate it instead (no raise, and the
    cover is not in skipped_indices)."""
    state, exc = asyncio.run(
        _run(_make_epub_all_cover(), chapter_overrides={"cover": True})
    )
    assert not isinstance(exc, AllChaptersSkippedError), (
        "forcing the only chapter ON must clear the all-skipped guard"
    )
    assert state.get("skipped_indices") == []


def test_override_forces_body_chapter_off():
    """Forcing the lone body chapter OFF in a cover+body EPUB leaves every
    chapter skipped → the all-chapters-skipped guard must fire."""
    state, exc = asyncio.run(
        _run(_make_epub_mixed(), chapter_overrides={"ch1": False})
    )
    assert isinstance(exc, AllChaptersSkippedError), (
        "cover (default-skip) + body (user-skip) = all skipped → must raise"
    )
