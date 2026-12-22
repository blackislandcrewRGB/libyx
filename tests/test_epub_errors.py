"""Tests for safe_read_epub and EpubParseError (R-02).

Verifies that every concrete failure mode of ebooklib.epub.read_epub is
caught and converted to EpubParseError with the original exception
preserved as __cause__.

Three fixture EPUBs are constructed in-memory using the zipfile module
so the tests have no on-disk fixtures and run in any environment.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from app.epub import EpubParseError, safe_read_epub
from app.epub_backend import BackendError


# ── fixture builders ──────────────────────────────────────────────────────────


def _write_epub_bytes(zf: zipfile.ZipFile) -> None:
    """Write the minimum container + OPF skeleton to an open ZipFile."""
    zf.writestr("mimetype", "application/epub+zip")
    zf.writestr(
        "META-INF/container.xml",
        '<?xml version="1.0"?>'
        '<container version="1.0"'
        ' xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf"'
        ' media-type="application/oebps-package+xml"/>'
        "</rootfiles>"
        "</container>",
    )


def _valid_opf() -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:identifier id=\"uid\">test-uid</dc:identifier>"
        "<dc:title>Test</dc:title>"
        "<dc:language>en</dc:language>"
        "</metadata>"
        "<manifest/>"
        "<spine/>"
        "</package>"
    )


def _make_bad_zip_epub(tmp_path: Path) -> Path:
    """An EPUB whose bytes are not a zip at all."""
    p = tmp_path / "bad_zip.epub"
    p.write_bytes(b"this is not a zip file")
    return p


def _make_broken_opf_epub(tmp_path: Path) -> Path:
    """A zip-valid EPUB whose OPF file contains broken XML.

    ebooklib's parse_string returns None for broken XML, and the subsequent
    attribute access raises AttributeError — confirmed by empirical test.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        _write_epub_bytes(zf)
        zf.writestr("OEBPS/content.opf", b"<package<BROKEN>>>")
    p = tmp_path / "broken_opf.epub"
    p.write_bytes(buf.getvalue())
    return p


def _make_missing_opf_epub(tmp_path: Path) -> Path:
    """A zip-valid EPUB whose container.xml points to an OPF that does not
    exist in the zip — triggers BackendError('Can not find container file').
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?>'
            '<container version="1.0"'
            ' xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            "<rootfiles>"
            '<rootfile full-path="OEBPS/does_not_exist.opf"'
            ' media-type="application/oebps-package+xml"/>'
            "</rootfiles>"
            "</container>",
        )
        # deliberately omit does_not_exist.opf
    p = tmp_path / "missing_opf.epub"
    p.write_bytes(buf.getvalue())
    return p


# ── tests ─────────────────────────────────────────────────────────────────────


def test_safe_read_epub_raises_EpubParseError_on_bad_zip(tmp_path: Path) -> None:
    """Bad zip bytes → ebooklib raises BackendError; safe_read_epub wraps it
    as EpubParseError and preserves the cause."""
    path = _make_bad_zip_epub(tmp_path)

    with pytest.raises(EpubParseError) as exc_info:
        safe_read_epub(path)

    err = exc_info.value
    assert err.path == path
    assert err.__cause__ is not None
    # ebooklib converts BadZipFile → BackendError
    assert isinstance(err.__cause__, BackendError), (
        f"expected BackendError as cause, got {type(err.__cause__)}"
    )
    assert "bad_zip.epub" in str(err)


def test_safe_read_epub_raises_EpubParseError_on_broken_opf(tmp_path: Path) -> None:
    """Broken OPF XML → ebooklib's parse_string returns None, subsequent
    attribute access raises AttributeError; safe_read_epub wraps it."""
    path = _make_broken_opf_epub(tmp_path)

    with pytest.raises(EpubParseError) as exc_info:
        safe_read_epub(path)

    err = exc_info.value
    assert err.path == path
    assert err.__cause__ is not None
    assert isinstance(err.__cause__, (AttributeError, Exception))
    assert "broken_opf.epub" in str(err)


def test_safe_read_epub_raises_EpubParseError_on_missing_opf(tmp_path: Path) -> None:
    """Missing OPF file → the backend raises a BackendError naming the OPF;
    safe_read_epub wraps it and preserves __cause__."""
    path = _make_missing_opf_epub(tmp_path)

    with pytest.raises(EpubParseError) as exc_info:
        safe_read_epub(path)

    err = exc_info.value
    assert err.path == path
    assert err.__cause__ is not None

    assert isinstance(err.__cause__, BackendError), (
        f"expected BackendError as cause, got {type(err.__cause__)}"
    )
    assert "OPF" in str(err.__cause__)


def test_safe_read_epub_original_attribute_matches_cause(tmp_path: Path) -> None:
    """EpubParseError.original is the same object as __cause__."""
    path = _make_bad_zip_epub(tmp_path)
    with pytest.raises(EpubParseError) as exc_info:
        safe_read_epub(path)
    err = exc_info.value
    assert err.original is err.__cause__


def test_safe_read_epub_opens_valid_epub(tmp_path: Path) -> None:
    """Sanity check: a well-formed EPUB passes through without error."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        _write_epub_bytes(zf)
        zf.writestr("OEBPS/content.opf", _valid_opf())
    p = tmp_path / "valid.epub"
    p.write_bytes(buf.getvalue())

    book = safe_read_epub(p)
    assert book is not None
