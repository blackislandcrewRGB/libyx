"""What the colophon still carries after ebooklib has written it (C1, C3).

Both bugs these guard against were invisible in every unit test that
inspected `build_colophon_xhtml`'s return value, because both are losses
that happen *during the write*. So every assertion here reads the bytes
back out of a written EPUB, never the builder's output.

C1 — `EpubHtml.get_content()` rebuilds `<head>` from the item's own
`title`/`links` and rebuilds `<body>` from the old body's children. An
inline `<style>`, a `dir` attribute and `epub:type` on `<body>` are all
dropped. Measured before the fix: 0 of 25 colophons in the reference
library carried a stylesheet, and 25 of 25 failed
`chapter_is_non_translatable` — the check the module documents as their
protection on a polish round-trip.

C3 — ebooklib types a manifest item purely from its declared media type,
so an OPF that says `text/xml` for its NCX yields a plain `EpubItem`,
which `write_epub` copies verbatim. Every `book.toc` mutation is then
discarded: the colophon's TOC entry, and `translate_book_toc`'s *paid*
output with it.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pytest
from app.epub_backend import Book, write_book, new_book, new_document, new_resource, new_nav, TocLink, documents, is_ncx

from app.colophon import build_colophon_xhtml, inject_colophon, replace_colophon_in_book
from app.epub import chapter_is_non_translatable, epub_safe_write, safe_read_epub
from app.storage import BookPaths

_META = {"title": "A Book", "author": "An Author", "language": "en"}


def _minimal_book(*, ncx_media_type: str | None = None) -> Book:
    """A book with one chapter, optionally carrying an NCX item declared
    with `ncx_media_type` (None = let ebooklib add its own on write).
    """
    book = new_book()
    book.set_identifier("test-id")
    book.set_title("A Book")
    book.set_language("en")

    ch = new_document(uid="ch1", file_name="ch1.xhtml", title="Chapter One", lang="en")
    ch.set_content(b"<html><body><p>Hello</p></body></html>")
    book.add_item(ch)
    # A nav document, so the written EPUB can be read back at all — ebooklib's
    # reader dereferences it unconditionally.
    book.add_item(new_nav())
    book.spine = [ch]
    book.toc = [TocLink("ch1.xhtml", "Chapter One", "ch1")]

    if ncx_media_type is not None:
        stray = new_resource(
            uid="ncx", file_name="toc.ncx", media_type=ncx_media_type,
            content=b'<?xml version="1.0"?><ncx><docTitle><text>A Book</text>'
                    b'</docTitle><navMap/></ncx>',
        )
        book.add_item(stray)
    return book


def _write_and_open(book: Book, path: Path) -> zipfile.ZipFile:
    """Write through the production route.

    `epub_safe_write`, not a bare `write_epub` — it backfills TOC uids, and
    ebooklib's NCX writer crashes on `uid=None` (the shape a book read back
    from disk comes in with). Every production write site goes through it,
    so these assertions should too.
    """
    epub_safe_write(book, path)
    return zipfile.ZipFile(path)


def _inject(book: Book, target_language: str) -> None:
    xhtml = build_colophon_xhtml(
        meta=_META, epub_id="abc123", target_language=target_language,
        translate_stats=None, polish_stats=None,
    )
    assert inject_colophon(book, xhtml=xhtml, target_language=target_language)


# ── C1 ─────────────────────────────────────────────────────────────────────

def test_shipped_colophon_still_has_its_stylesheet(tmp_path: Path):
    """The written page must link a stylesheet that is actually in the zip.

    Before the fix the CSS lived in an inline <style> and every shipped
    colophon rendered with the reader's default styling.
    """
    book = _minimal_book()
    _inject(book, "Swedish")
    z = _write_and_open(book, tmp_path / "out.epub")

    doc = z.read("EPUB/epyx_colophon.xhtml").decode("utf-8")
    head = re.search(r"<head>(.*?)</head>", doc, re.S).group(1)

    assert "epyx_colophon.css" in head, "stylesheet is not linked from <head>"
    assert "EPUB/epyx_colophon.css" in z.namelist(), "linked stylesheet is not in the zip"
    css = z.read("EPUB/epyx_colophon.css").decode("utf-8")
    assert "float: left" in css, "stylesheet does not carry the dt/dd layout"


def test_shipped_colophon_is_still_marked_non_translatable(tmp_path: Path):
    """The round-trip guard has to hold on the SHIPPED bytes.

    `epub:type` on <body> does not survive the write, so the marker rides
    on a <section> instead. Without this the colophon reads as ordinary
    prose when a produced EPUB is re-opened as a source, and gets sent to
    the model as a paid chapter.
    """
    book = _minimal_book()
    _inject(book, "Swedish")
    z = _write_and_open(book, tmp_path / "out.epub")
    shipped = z.read("EPUB/epyx_colophon.xhtml")

    assert chapter_is_non_translatable(
        shipped, filename="epyx_colophon.xhtml"
    ) == (True, "copyright-page")


@pytest.mark.parametrize("language,code", [("Arabic", "ar"), ("Hebrew", "he")])
def test_rtl_colophon_ships_right_to_left(tmp_path: Path, language: str, code: str):
    """RTL targets need `dir` on the item, not in the markup string."""
    book = _minimal_book()
    _inject(book, language)
    z = _write_and_open(book, tmp_path / "out.epub")

    doc = z.read("EPUB/epyx_colophon.xhtml").decode("utf-8")
    html_tag = re.search(r"<html[^>]*>", doc).group(0)
    assert 'dir="rtl"' in html_tag, f"{language} colophon ships left-to-right"
    assert f'lang="{code}"' in html_tag

    css = z.read("EPUB/epyx_colophon.css").decode("utf-8")
    assert "direction: rtl" in css
    assert "margin-right: 11em" in css, "RTL dt/dd mirroring missing"


def test_ltr_colophon_carries_no_rtl_rules(tmp_path: Path):
    book = _minimal_book()
    _inject(book, "Swedish")
    z = _write_and_open(book, tmp_path / "out.epub")

    assert 'dir="rtl"' not in z.read("EPUB/epyx_colophon.xhtml").decode("utf-8")
    assert "direction: rtl" not in z.read("EPUB/epyx_colophon.css").decode("utf-8")


def test_re_render_after_a_disk_round_trip_keeps_one_stylesheet(tmp_path: Path):
    """`_finalise_colophon_after_normalize` re-reads the written EPUB and
    writes it again. ebooklib does not parse <head> back into `item.links`
    on read, so the second write drops the stylesheet unless
    `replace_colophon_in_book` re-attaches it — and must not accumulate a
    duplicate when it does.
    """
    book = _minimal_book()
    _inject(book, "Swedish")
    first = tmp_path / "first.epub"
    write_book(book, first)

    reread = safe_read_epub(first)
    colophon = next(
        i for i in reread.get_items()
        if str(i.get_id() or "").startswith("epyx_colophon")
        and str(i.file_name).endswith(".xhtml")
    )
    assert colophon.links == [], "fixture assumption: links are lost on read"

    paths = BookPaths("abc123", tmp_path)
    (tmp_path / "meta.json").write_text('{"title": "A Book", "author": "An Author"}')
    assert replace_colophon_in_book(
        reread, paths=paths, target_language="Swedish",
        translate_stats=None, polish_stats=None,
    )

    second = tmp_path / "second.epub"
    z = _write_and_open(reread, second)
    doc = z.read("EPUB/epyx_colophon.xhtml").decode("utf-8")

    assert "EPUB/epyx_colophon.css" in z.namelist()
    assert doc.count("epyx_colophon.css") == 1, "duplicate <link> after re-render"
    assert len([n for n in z.namelist() if n.endswith("epyx_colophon.css")]) == 1


# ── C3 ─────────────────────────────────────────────────────────────────────

def test_a_mislabeled_ncx_still_gets_a_regenerated_toc(tmp_path: Path):
    """An OPF declaring its NCX as text/xml must not silently freeze the TOC.

    Written through `safe_read_epub`, which is where the repair lives, so
    this exercises the same route every job takes.
    """
    src = tmp_path / "src.epub"
    write_book(_minimal_book(ncx_media_type="text/xml"), src)

    book = safe_read_epub(src)
    ncx_items = [
        i for i in book.get_items()
        if str(getattr(i, "file_name", "")).lower().endswith(".ncx")
    ]
    assert ncx_items, "fixture assumption: the source carries an .ncx"
    assert all(is_ncx(i) for i in ncx_items)

    _inject(book, "Swedish")
    z = _write_and_open(book, tmp_path / "out.epub")

    written = [n for n in z.namelist() if n.endswith(".ncx")]
    assert len(written) == 1, f"expected exactly one NCX, got {written}"
    assert "epyx_colophon" in z.read(written[0]).decode("utf-8")


def test_a_mislabeled_ncx_does_not_freeze_translated_toc_labels(tmp_path: Path):
    """The expensive half of C3: `translate_book_toc` mutates `book.toc`,
    and a verbatim-copied NCX threw that paid output away.
    """
    src = tmp_path / "src.epub"
    write_book(_minimal_book(ncx_media_type="text/xml"), src)

    book = safe_read_epub(src)
    for entry in book.toc:
        if hasattr(entry, "title"):
            entry.title = "Kapitel ett"

    z = _write_and_open(book, tmp_path / "out.epub")
    ncx = z.read([n for n in z.namelist() if n.endswith(".ncx")][0]).decode("utf-8")
    assert "Kapitel ett" in ncx, "translated TOC label was discarded on write"
    assert "Chapter One" not in ncx


def test_a_correctly_declared_ncx_is_left_alone(tmp_path: Path):
    """The repair must not touch healthy books, and must never produce a
    second NCX (two `EpubNcx` items mean two generated tables of contents).
    """
    src = tmp_path / "src.epub"
    write_book(_minimal_book(ncx_media_type="application/x-dtbncx+xml"), src)

    book = safe_read_epub(src)
    ncx_items = [
        i for i in book.get_items()
        if str(getattr(i, "file_name", "")).lower().endswith(".ncx")
    ]
    assert len(ncx_items) == 1
    assert is_ncx(ncx_items[0])

    z = _write_and_open(book, tmp_path / "out.epub")
    assert len([n for n in z.namelist() if n.endswith(".ncx")]) == 1


def test_a_book_with_no_ncx_is_untouched(tmp_path: Path):
    """EPUB 3 outputs often have no NCX at all — the repair must no-op."""
    src = tmp_path / "src.epub"
    write_book(_minimal_book(), src)

    book = safe_read_epub(src)
    _inject(book, "Swedish")
    z = _write_and_open(book, tmp_path / "out.epub")
    assert "EPUB/epyx_colophon.xhtml" in z.namelist()
