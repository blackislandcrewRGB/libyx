"""A vertical Japanese or Chinese book translated into English must stop
running down the page in columns.

Field report: a Japanese light novel translated into English shipped with its
source `writing-mode: vertical-rl` intact, so the English was set in vertical
columns right to left. D-599 had already cleared the spine's
`page-progression-direction` for such a target; the stylesheet half survived,
because the source CSS comes back verbatim — from the .css files the book
carries, and from the `<style>` blocks `reinject_heads_in_output_epub`
restores into every head.

The rewrite runs at the end of that restore, gated on the OUTPUT's
`dc:language`: a vertical-capable target (ja, zh-*) keeps its columns, and a
book whose OPF cannot be read is left exactly as it was.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app.epub import reinject_heads_in_output_epub

_CONTAINER = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b'<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
    b'<rootfiles><rootfile full-path="OEBPS/content.opf" '
    b'media-type="application/oebps-package+xml"/></rootfiles></container>'
)

_VERTICAL_CSS = (
    b"html { -epub-writing-mode: vertical-rl; -webkit-writing-mode: vertical-rl;"
    b" writing-mode: vertical-rl; }\n"
    b".yoko { writing-mode: horizontal-tb; }\n"
    b".old { writing-mode: tb-rl; }\n"
    b".tcy { text-combine-upright: all; }\n"
)

_SOURCE_CHAPTER = (
    b'<?xml version="1.0" encoding="utf-8"?>'
    b'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title>'
    b'<link rel="stylesheet" type="text/css" href="style.css"/>'
    b"<style>body { -epub-writing-mode: vertical-rl; }</style>"
    b"</head><body><p>x</p></body></html>"
)

_TRANSLATED_CHAPTER = (
    b'<?xml version="1.0" encoding="utf-8"?>'
    b'<html xmlns="http://www.w3.org/1999/xhtml"><head/>'
    b'<body style="writing-mode: vertical-rl"><p>The room.</p></body></html>'
)


def _opf(language: str | None) -> bytes:
    lang = f"<dc:language>{language}</dc:language>" if language else ""
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"{lang}</metadata></package>"
    ).encode()


def _zip(path: Path, *, language: str | None, chapter: bytes) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo("mimetype"), b"application/epub+zip",
                    compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", _CONTAINER)
        zf.writestr("OEBPS/content.opf", _opf(language))
        zf.writestr("OEBPS/style.css", _VERTICAL_CSS)
        zf.writestr("OEBPS/c1.xhtml", chapter)
    return path


def _run(tmp_path: Path, target: str | None) -> tuple[bytes, bytes]:
    source = _zip(tmp_path / "src.epub", language="ja", chapter=_SOURCE_CHAPTER)
    output = _zip(tmp_path / "out.epub", language=target, chapter=_TRANSLATED_CHAPTER)
    reinject_heads_in_output_epub(output, source)
    with zipfile.ZipFile(output) as zf:
        return zf.read("OEBPS/style.css"), zf.read("OEBPS/c1.xhtml")


def test_english_target_sets_every_vertical_spelling_horizontal(tmp_path: Path) -> None:
    css, doc = _run(tmp_path, "en")
    assert b"vertical" not in css and b"tb-rl" not in css, css
    assert css.count(b"writing-mode: horizontal-tb") == 5, css
    # Unrelated vertical-only properties are inert in horizontal text; kept.
    assert b"text-combine-upright: all" in css
    # The restored <style> block and the inline style attribute, both.
    assert b"<style>body { -epub-writing-mode: horizontal-tb; }</style>" in doc, doc
    assert b'style="writing-mode: horizontal-tb"' in doc, doc


@pytest.mark.parametrize("target", ["ja", "zh-Hant", "zh-Hans", "zh"])
def test_a_vertical_capable_target_keeps_its_columns(tmp_path: Path, target: str) -> None:
    css, doc = _run(tmp_path, target)
    assert css == _VERTICAL_CSS
    assert b'style="writing-mode: vertical-rl"' in doc


def test_an_unreadable_language_changes_nothing(tmp_path: Path) -> None:
    css, doc = _run(tmp_path, None)
    assert css == _VERTICAL_CSS
    assert b'style="writing-mode: vertical-rl"' in doc


def test_idempotent(tmp_path: Path) -> None:
    source = _zip(tmp_path / "src.epub", language="ja", chapter=_SOURCE_CHAPTER)
    output = _zip(tmp_path / "out.epub", language="sv", chapter=_TRANSLATED_CHAPTER)
    reinject_heads_in_output_epub(output, source)
    first = zipfile.ZipFile(output).read("OEBPS/style.css")
    reinject_heads_in_output_epub(output, source)
    assert zipfile.ZipFile(output).read("OEBPS/style.css") == first
