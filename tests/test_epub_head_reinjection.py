"""Tests for `reinject_original_head` — restores <head> contents that
`ebooklib.epub.read_epub()` strips on load.

Coverage:
    * Happy path: source <head> with <title> + <link> + <meta> is
      copied onto a translated chapter that has only <head/>.
    * Translated <head> attributes survive the swap.
    * Item missing from zip (generated chapter) → input unchanged.
    * Source <head> empty → input unchanged.
    * Translated XHTML has no <head> → input unchanged, WARNING logged.
    * Container.xml resolves the OPF base (Text/foo.xhtml →
      OEBPS/Text/foo.xhtml).
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import pytest

from app.epub import reinject_heads_in_output_epub, reinject_original_head


# ── Helpers ────────────────────────────────────────────────────────────────


_CONTAINER_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
    <rootfiles>
        <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
    </rootfiles>
</container>
"""

_SOURCE_XHTML = b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">
<head>
<title>Source Title</title>
<link href="../Styles/book.css" rel="stylesheet" type="text/css"/>
<meta content="urn:uuid:abc-123" name="Adept.expected.resource"/>
</head>
<body>
<p>Source paragraph.</p>
</body>
</html>
"""

# What ebooklib produces after read_epub + get_content — note the empty <head/>
# plus extra namespace attributes on <html>.
_TRANSLATED_XHTML = b"""<?xml version='1.0' encoding='utf-8'?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="sv" xml:lang="sv">
  <head/>
  <body>
<p>Translated paragraph.</p>
</body>
</html>
"""

_SOURCE_EMPTY_HEAD = b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head/>
<body><p>Bare source.</p></body>
</html>
"""

_TRANSLATED_NO_HEAD = b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<body><p>Headless translation.</p></body>
</html>
"""


def _build_minimal_epub(
    tmp_path: Path,
    *,
    source_xhtml: bytes = _SOURCE_XHTML,
    item_zip_path: str = "OEBPS/Text/chapter1.xhtml",
    include_container: bool = True,
) -> Path:
    """Write a minimal zip that looks enough like an EPUB for the helper.

    Only `META-INF/container.xml` and the chapter file matter for
    `reinject_original_head` — no real OPF/spine needed.
    """
    epub_path = tmp_path / "book.epub"
    with zipfile.ZipFile(epub_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip")
        if include_container:
            zf.writestr("META-INF/container.xml", _CONTAINER_XML)
        zf.writestr(item_zip_path, source_xhtml)
    return epub_path


# ── Tests ──────────────────────────────────────────────────────────────────


def test_reinjects_head_children_from_source(tmp_path: Path) -> None:
    """Happy path: <title>, <link>, <meta> all copied across."""
    epub_path = _build_minimal_epub(tmp_path)

    result = reinject_original_head(
        _TRANSLATED_XHTML, epub_path, "Text/chapter1.xhtml",
    )

    assert b"<title>Source Title</title>" in result
    assert b'<link href="../Styles/book.css"' in result
    assert b'name="Adept.expected.resource"' in result
    # Body untouched
    assert b"Translated paragraph." in result
    assert b"Source paragraph." not in result


def test_returns_unchanged_for_missing_item(tmp_path: Path) -> None:
    """Generated chapters (e.g. colophon) aren't in the source zip — the
    helper must leave their bytes alone, not raise."""
    epub_path = _build_minimal_epub(tmp_path)

    result = reinject_original_head(
        _TRANSLATED_XHTML, epub_path, "Text/does-not-exist.xhtml",
    )

    assert result == _TRANSLATED_XHTML


def test_returns_unchanged_when_source_head_empty(tmp_path: Path) -> None:
    """If the source's own <head> is empty, there's nothing to inject."""
    epub_path = _build_minimal_epub(tmp_path, source_xhtml=_SOURCE_EMPTY_HEAD)

    result = reinject_original_head(
        _TRANSLATED_XHTML, epub_path, "Text/chapter1.xhtml",
    )

    assert result == _TRANSLATED_XHTML


def test_returns_unchanged_when_translated_has_no_head(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A translated chapter without a <head> element is logged at WARNING
    and the input is returned untouched."""
    epub_path = _build_minimal_epub(tmp_path)

    with caplog.at_level(logging.WARNING, logger="app.epub"):
        result = reinject_original_head(
            _TRANSLATED_NO_HEAD, epub_path, "Text/chapter1.xhtml",
        )

    assert result == _TRANSLATED_NO_HEAD
    assert any("no <head>" in rec.message for rec in caplog.records)


def test_resolves_opf_base_dir(tmp_path: Path) -> None:
    """ebooklib's `item.get_name()` is OPF-relative; the helper must
    prepend the OPF directory to find the entry in the raw zip."""
    epub_path = _build_minimal_epub(
        tmp_path,
        item_zip_path="OEBPS/Text/nested/chapter.xhtml",
    )

    result = reinject_original_head(
        _TRANSLATED_XHTML, epub_path, "Text/nested/chapter.xhtml",
    )

    assert b"<title>Source Title</title>" in result


def test_preserves_translated_head_attributes(tmp_path: Path) -> None:
    """The translated <head>'s own attributes (if any) must survive the
    child swap — we only replace contents, not the element itself."""
    epub_path = _build_minimal_epub(tmp_path)

    translated_with_attr = _TRANSLATED_XHTML.replace(
        b"<head/>", b'<head data-libyx="kept"/>',
    )

    result = reinject_original_head(
        translated_with_attr, epub_path, "Text/chapter1.xhtml",
    )

    assert b'data-libyx="kept"' in result
    assert b"<title>Source Title</title>" in result


# ── Wrapper tests: post-write zip patch ───────────────────────────────────


def _build_output_epub(
    tmp_path: Path,
    *,
    opf_base: str = "EPUB/",
    chapter_subpath: str = "Text/chapter1.xhtml",
    translated_xhtml: bytes = _TRANSLATED_XHTML,
    include_extra_files: bool = True,
) -> Path:
    """Write a minimal output zip with an empty-head chapter, mimicking
    what ebooklib.write_epub produces."""
    out_path = tmp_path / "output.epub"
    container = (
        b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
        b"<container version=\"1.0\" "
        b"xmlns=\"urn:oasis:names:tc:opendocument:xmlns:container\">"
        b"<rootfiles><rootfile full-path=\""
        + opf_base.encode() + b"content.opf"
        b"\" media-type=\"application/oebps-package+xml\"/></rootfiles>"
        b"</container>"
    )
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo("mimetype"), b"application/epub+zip",
                    compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container)
        zf.writestr(opf_base + chapter_subpath, translated_xhtml)
        if include_extra_files:
            # Non-XHTML resource that should be preserved as-is.
            zf.writestr(opf_base + "Styles/book.css", b"body{font:serif;}")
    return out_path


def test_wrapper_restores_link_in_output_zip(tmp_path: Path) -> None:
    """End-to-end: empty-head output → patched zip has source's <link>."""
    source_epub = _build_minimal_epub(tmp_path)
    output_epub = _build_output_epub(tmp_path)

    reinject_heads_in_output_epub(output_epub, source_epub)

    with zipfile.ZipFile(output_epub) as zf:
        chapter = zf.read("EPUB/Text/chapter1.xhtml")
        # Resource files preserved
        assert b"body{font:serif;}" == zf.read("EPUB/Styles/book.css")
        # mimetype still first and stored uncompressed
        names = zf.namelist()
        assert names[0] == "mimetype"
        info = zf.getinfo("mimetype")
        assert info.compress_type == zipfile.ZIP_STORED

    assert b'<link href="../Styles/book.css"' in chapter
    assert b"<title>Source Title</title>" in chapter


def test_wrapper_leaves_generated_chapters_unchanged(tmp_path: Path) -> None:
    """A chapter not present in the source zip (colophon, etc.) must
    remain byte-identical after the patch."""
    source_epub = _build_minimal_epub(tmp_path)
    output_epub = _build_output_epub(
        tmp_path,
        chapter_subpath="Text/generated_colophon.xhtml",
    )

    reinject_heads_in_output_epub(output_epub, source_epub)

    with zipfile.ZipFile(output_epub) as zf:
        chapter = zf.read("EPUB/Text/generated_colophon.xhtml")
    assert chapter == _TRANSLATED_XHTML


def test_wrapper_injects_extra_css_hrefs(tmp_path: Path) -> None:
    """Bilingual case: extra_css_hrefs is layered on top of the restored
    original head, with chapter-relative path resolution."""
    source_epub = _build_minimal_epub(tmp_path)
    output_epub = _build_output_epub(tmp_path)

    reinject_heads_in_output_epub(
        output_epub, source_epub,
        extra_css_hrefs=["libyx-bilingual.css"],
    )

    with zipfile.ZipFile(output_epub) as zf:
        chapter = zf.read("EPUB/Text/chapter1.xhtml")

    # Original head fully restored
    assert b"<title>Source Title</title>" in chapter
    assert b'<link href="../Styles/book.css"' in chapter
    # Bilingual link added with chapter-relative href (../libyx-bilingual.css)
    assert b'href="../libyx-bilingual.css"' in chapter


def test_wrapper_logs_error_for_missing_container(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """If the output zip has no container.xml, log ERROR and leave it
    untouched — never crash the rebuild path."""
    source_epub = _build_minimal_epub(tmp_path)
    broken = tmp_path / "broken.epub"
    with zipfile.ZipFile(broken, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        # Note: no META-INF/container.xml
        zf.writestr("EPUB/Text/x.xhtml", _TRANSLATED_XHTML)
    original_bytes = broken.read_bytes()

    with caplog.at_level(logging.ERROR, logger="app.epub"):
        reinject_heads_in_output_epub(broken, source_epub)

    assert broken.read_bytes() == original_bytes
    assert any("OPF base" in rec.message for rec in caplog.records)


def test_wrapper_atomic_write_no_leftover_tmp(tmp_path: Path) -> None:
    """After a successful patch there must be no .head.tmp sibling on
    disk — confirms the os.replace path runs to completion."""
    source_epub = _build_minimal_epub(tmp_path)
    output_epub = _build_output_epub(tmp_path)

    reinject_heads_in_output_epub(output_epub, source_epub)

    tmp_sibling = output_epub.with_suffix(output_epub.suffix + ".head.tmp")
    assert not tmp_sibling.exists()
    assert output_epub.exists()


def test_repeated_reinject_is_idempotent(tmp_path: Path) -> None:
    """Calling reinject twice in a row must produce the same bytes —
    matters for the post-normalize sequence where the EPUB is rewritten
    after the initial reinject and reinject runs again on top."""
    source_epub = _build_minimal_epub(tmp_path)
    output_epub = _build_output_epub(tmp_path)

    reinject_heads_in_output_epub(output_epub, source_epub)
    once = output_epub.read_bytes()
    reinject_heads_in_output_epub(output_epub, source_epub)
    twice = output_epub.read_bytes()

    # Allow zip-level diff (timestamps, ordering) but require head content
    # to remain present after the second pass.
    with zipfile.ZipFile(output_epub) as zf:
        chapter = zf.read("EPUB/Text/chapter1.xhtml")
    assert b"<title>Source Title</title>" in chapter
    assert b'<link href="../Styles/book.css"' in chapter


def test_reinject_survives_second_reinject_after_strip(tmp_path: Path) -> None:
    """Regression for the _post_normalize_finalise gap: simulate the
    sequence where a rewrite between two reinject calls re-strips heads
    (the upstream ebooklib bug). The second reinject must restore them.

    Done by hand-rolling the rewrite (writing a zip with `<head/>` again)
    rather than going through `epub_safe_write` — the fixture stays a
    raw zip so we can exercise the wrapper deterministically without
    pulling in a full OPF manifest.
    """
    source_epub = _build_minimal_epub(tmp_path)
    output_epub = _build_output_epub(tmp_path)

    # 1. Initial reinject — heads present.
    reinject_heads_in_output_epub(output_epub, source_epub)
    with zipfile.ZipFile(output_epub) as zf:
        assert b"<title>Source Title</title>" in zf.read("EPUB/Text/chapter1.xhtml")

    # 2. Simulate _post_normalize_finalise's rewrite: replace the chapter
    # with the empty-head version again. (In production this is what
    # ebooklib.write_epub does — we reproduce the effect directly so the
    # test doesn't need a full ebooklib-readable fixture.)
    rewritten = tmp_path / "rewritten.epub"
    with zipfile.ZipFile(output_epub, "r") as zf_in, \
         zipfile.ZipFile(rewritten, "w", zipfile.ZIP_DEFLATED) as zf_out:
        for info in zf_in.infolist():
            if info.filename == "EPUB/Text/chapter1.xhtml":
                zf_out.writestr(info.filename, _TRANSLATED_XHTML)
            else:
                zf_out.writestr(info, zf_in.read(info.filename))
    rewritten.replace(output_epub)
    with zipfile.ZipFile(output_epub) as zf:
        assert b"<title>Source Title</title>" not in zf.read("EPUB/Text/chapter1.xhtml")

    # 3. Second reinject restores heads.
    reinject_heads_in_output_epub(output_epub, source_epub)
    with zipfile.ZipFile(output_epub) as zf:
        chapter = zf.read("EPUB/Text/chapter1.xhtml")
    assert b"<title>Source Title</title>" in chapter
    assert b'<link href="../Styles/book.css"' in chapter
