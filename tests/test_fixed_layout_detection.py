"""Tests for `is_fixed_layout` (Step 4 of the EPUB-library hardening
pass).

Library scan found 1/180 books with rendition:layout=pre-paginated
(an illustrated *Object Describer*, 72 viewport chapters). Such books
lose their layout when Libyx outputs reflowable XHTML. Detection is
informational only — the user may still want the translated text — so
the job emits a structured warning at start but never refuses.
"""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

from app.epub import is_fixed_layout, safe_read_epub


_CONTAINER_XML = """<?xml version="1.0" encoding="utf-8"?>
<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

_NAV_XHTML = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>Nav</title></head>
<body><nav epub:type="toc"><ol><li><a href="ch1.xhtml">Ch1</a></li></ol></nav></body>
</html>
"""

_CHAPTER_XHTML = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Chapter 1</title></head>
<body><p>Hello.</p></body>
</html>
"""


def _build_opf(extra_meta: list[str]) -> str:
    """Build minimal content.opf with optional extra <meta> rows inside
    <metadata>."""
    extras = "\n".join(extra_meta)
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
        'unique-identifier="bookid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        '    <dc:identifier id="bookid">test-fixed</dc:identifier>\n'
        "    <dc:title>Test</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        '    <meta property="dcterms:modified">2026-05-19T00:00:00Z</meta>\n'
        f"{extras}\n"
        "  </metadata>\n"
        "  <manifest>\n"
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n'
        '    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>\n'
        "  </manifest>\n"
        "  <spine>\n"
        '    <itemref idref="ch1"/>\n'
        "  </spine>\n"
        "</package>\n"
    )


def _build_epub(extra_meta: list[str]) -> bytes:
    """Build a minimal EPUB 3 zip with the requested extra <meta> rows."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo("mimetype")
        info.compress_type = zipfile.ZIP_STORED
        zf.writestr(info, "application/epub+zip")
        zf.writestr("META-INF/container.xml", _CONTAINER_XML)
        zf.writestr("OEBPS/content.opf", _build_opf(extra_meta))
        zf.writestr("OEBPS/nav.xhtml", _NAV_XHTML)
        zf.writestr("OEBPS/ch1.xhtml", _CHAPTER_XHTML)
    return buf.getvalue()


def _load(epub_bytes: bytes):
    with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as f:
        f.write(epub_bytes)
        path = Path(f.name)
    try:
        return safe_read_epub(path)
    finally:
        path.unlink(missing_ok=True)


# ── EPUB 3 spec form ──────────────────────────────────────────────────────


def test_pre_paginated_via_meta_property_detected() -> None:
    """The canonical EPUB 3 form:
    `<meta property="rendition:layout">pre-paginated</meta>`."""
    epub_bytes = _build_epub([
        '    <meta property="rendition:layout">pre-paginated</meta>'
    ])
    assert is_fixed_layout(_load(epub_bytes)) is True


def test_reflowable_explicit_returns_false() -> None:
    """An explicit `rendition:layout = reflowable` is NOT fixed-layout;
    must not trigger the warning."""
    epub_bytes = _build_epub([
        '    <meta property="rendition:layout">reflowable</meta>'
    ])
    assert is_fixed_layout(_load(epub_bytes)) is False


def test_no_rendition_meta_returns_false() -> None:
    """Absence of any rendition:layout meta — the common case for
    reflowable books — returns False."""
    epub_bytes = _build_epub([])
    assert is_fixed_layout(_load(epub_bytes)) is False


# ── legacy ibooks / EPUB 2 form ───────────────────────────────────────────


def test_pre_paginated_via_meta_name_content_detected() -> None:
    """Legacy ibooks form:
    `<meta name="rendition:layout" content="pre-paginated"/>`.
    Apple Books / older publishers still ship this."""
    epub_bytes = _build_epub([
        '    <meta name="rendition:layout" content="pre-paginated"/>'
    ])
    assert is_fixed_layout(_load(epub_bytes)) is True


def test_legacy_reflowable_returns_false() -> None:
    """Legacy form with content=reflowable — not fixed-layout."""
    epub_bytes = _build_epub([
        '    <meta name="rendition:layout" content="reflowable"/>'
    ])
    assert is_fixed_layout(_load(epub_bytes)) is False


# ── edge cases ────────────────────────────────────────────────────────────


def test_case_insensitive_match() -> None:
    """`pre-paginated` value should match regardless of case — defensive
    against publishers that ship `Pre-Paginated` or all-caps variants."""
    epub_bytes = _build_epub([
        '    <meta property="rendition:layout">PRE-PAGINATED</meta>'
    ])
    assert is_fixed_layout(_load(epub_bytes)) is True


def test_whitespace_around_value_tolerated() -> None:
    """Value with surrounding whitespace still matches — defensive
    against pretty-printed OPFs."""
    epub_bytes = _build_epub([
        '    <meta property="rendition:layout">  pre-paginated  </meta>'
    ])
    assert is_fixed_layout(_load(epub_bytes)) is True


def test_unrelated_property_does_not_trigger() -> None:
    """Other rendition:* properties (orientation, spread) without
    layout=pre-paginated must not trigger the warning."""
    epub_bytes = _build_epub([
        '    <meta property="rendition:orientation">portrait</meta>',
        '    <meta property="rendition:spread">landscape</meta>',
    ])
    assert is_fixed_layout(_load(epub_bytes)) is False
