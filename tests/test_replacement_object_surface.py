"""The replacement answers the object surface the way the wrapper reads it.

`test_epub_libyx_backend.py::test_the_replacement_is_measured_against_the_
written_surface` checks that every Protocol member EXISTS on the replacement's
objects. D-668 found that presence was never the hard part: `get_metadata`
existed and read a different store, `metadata` existed and filed a whole class
of row under the wrong key, `direction` and `links` existed and were stored
where nothing delivered them. Each was answered quietly and wrongly, and the
suite could not see it because the suite had never been run against this
backend.

These are the semantics that actually diverged between the two backends
while both existed, pinned individually so a regression is caught on an
ordinary run. The other backend is gone (D-671); the divergences are kept
because each one was a quiet wrong answer that no Protocol check could see.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app.epub import epub_safe_write, is_fixed_layout, safe_read_epub
from app.epub_backend import (
    BackendError, TocLeaf, documents, new_book, new_document,
    new_nav, new_ncx, read_book, write_book,
)

OPF_NS = "http://www.idpf.org/2007/opf"




def _book_with_opf_meta(tmp_path: Path, rows: str) -> Path:
    """A minimal EPUB 3 whose `<metadata>` carries `rows` verbatim."""
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
        'unique-identifier="bookid">\n'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        '<dc:identifier id="bookid">urn:uuid:surface</dc:identifier>\n'
        "<dc:title>Surface</dc:title><dc:language>en</dc:language>\n"
        f"{rows}\n"
        "</metadata>\n"
        '<manifest><item id="c1" href="c1.xhtml" '
        'media-type="application/xhtml+xml"/>\n'
        '<item id="cov" href="cover.jpg" media-type="image/jpeg"/></manifest>\n'
        '<spine><itemref idref="c1"/></spine></package>'
    )
    path = tmp_path / "surface.epub"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:'
            'names:tc:opendocument:xmlns:container"><rootfiles><rootfile '
            'full-path="OEBPS/c.opf" media-type="application/oebps-package+xml"'
            "/></rootfiles></container>",
        )
        zf.writestr("OEBPS/c.opf", opf)
        zf.writestr(
            "OEBPS/c1.xhtml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>One</title>'
            "</head><body><p>text</p></body></html>",
        )
        zf.writestr("OEBPS/cover.jpg", b"\xff\xd8\xff")
    return path


# ── the metadata dict ───────────────────────────────────────────────────────


def test_a_bare_meta_property_is_filed_under_the_opf_namespace(tmp_path):
    """`<meta property=…>` belongs to the element's own namespace, not `None`.

    Filing it under `None` hid it from every reader that looks it up as
    `book.metadata[OPF_NS][None]` — `is_fixed_layout`, the `dcterms:modified`
    round trip, `_strip_proprietary_meta`.
    """
    path = _book_with_opf_meta(
        tmp_path,
        '<meta property="rendition:layout">pre-paginated</meta>\n'
        '<meta property="dcterms:modified">2026-01-02T03:04:05Z</meta>',
    )
    book = read_book(path, ignore_ncx=True)
    rows = book.metadata.get(OPF_NS, {}).get(None) or []
    assert [attrs.get("property") for _v, attrs in rows] == [
        "rendition:layout", "dcterms:modified"]
    assert None not in book.metadata, (
        "a bare <meta property> was filed under the None namespace again")


def test_a_fixed_layout_book_is_detected(tmp_path):
    """The user-visible half of the row above: the pre-paginated warning."""
    path = _book_with_opf_meta(
        tmp_path, '<meta property="rendition:layout">pre-paginated</meta>')
    assert is_fixed_layout(read_book(path, ignore_ncx=True)) is True


def test_get_metadata_reads_the_dict_and_not_the_tree(tmp_path):
    """One store, so an edit is visible before the write serialises it.

    `<meta name="cover">` is the case that proves it: the tree route looked for
    an `<opf:cover>` element, which no book has, so `app.storage`'s cover
    lookup came back empty for every book.
    """
    path = _book_with_opf_meta(tmp_path, '<meta name="cover" content="cov"/>')
    book = read_book(path, ignore_ncx=True)
    assert [a.get("content") for _v, a in book.get_metadata("OPF", "cover")] \
        == ["cov"]
    assert [v for v, _a in book.get_metadata("DC", "title")] == ["Surface"]

    book.metadata["http://purl.org/dc/elements/1.1/"]["title"] = [("Ändrad", {})]
    assert [v for v, _a in book.get_metadata("DC", "title")] == ["Ändrad"], (
        "an edit to the dict must be visible through get_metadata")


# ── what the item stores, and what the writer delivers ──────────────────────


def _translatable_book(tmp_path: Path) -> Path:
    book = new_book()
    book.set_identifier("urn:uuid:deliver")
    book.set_title("Deliver")
    book.set_language("en")
    ch = new_document(uid="c1", file_name="c1.xhtml", title="One", lang="en")
    ch.set_content(
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><head>'
        b"<title>One</title></head><body><p>text</p></body></html>")
    book.add_item(ch)
    book.add_item(new_ncx())
    book.add_item(new_nav())
    book.spine = ["nav", ch]
    book.toc = [TocLeaf("c1.xhtml", "One", "c1")]
    out = tmp_path / "src.epub"
    write_book(book, out)
    return out


def test_an_rtl_target_puts_dir_on_every_document(tmp_path):
    """Storing `item.direction` is not delivering it (EPUB 3.3 §5.7.1)."""
    source = _translatable_book(tmp_path)
    out = tmp_path / "he.epub"
    epub_safe_write(safe_read_epub(source), out, target_language="Hebrew")
    with zipfile.ZipFile(out) as zf:
        doc = zf.read(
            next(n for n in zf.namelist() if n.endswith("c1.xhtml"))).decode()
    assert 'dir="rtl"' in doc and 'lang="he"' in doc, doc


def test_a_document_with_nothing_set_is_copied_byte_for_byte(tmp_path):
    """The other half of the rule: a pass-through write touches no document."""
    source = _translatable_book(tmp_path)
    out = tmp_path / "same.epub"
    write_book(read_book(source, ignore_ncx=True), out)
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(out) as b:
        name = next(n for n in a.namelist() if n.endswith("c1.xhtml"))
        assert a.read(name) == b.read(name)


def test_add_link_reaches_the_head_once(tmp_path):
    """The colophon's stylesheet rides on `item.links`, and must not double."""
    source = _translatable_book(tmp_path)
    out = tmp_path / "linked.epub"
    book = read_book(source, ignore_ncx=True)
    item = next(iter(documents(book)))
    item.add_link(href="s.css", rel="stylesheet", type="text/css")
    item.add_link(href="s.css", rel="stylesheet", type="text/css")
    write_book(book, out)
    with zipfile.ZipFile(out) as zf:
        doc = zf.read(
            next(n for n in zf.namelist() if n.endswith("c1.xhtml"))).decode()
    assert doc.count("s.css") == 1, doc


# ── the plumbing the adapter itself needs ───────────────────────────────────


def test_an_item_is_hashable(tmp_path):
    """Callers put items in a set; a dataclass with `eq=True` would not allow it."""
    source = _translatable_book(tmp_path)
    items = list(read_book(source, ignore_ncx=True).get_items())
    assert len({*items}) == len(items)


def test_guide_can_be_assigned(tmp_path):
    """`_read_opf_guide`'s fallback replaces it wholesale."""
    source = _translatable_book(tmp_path)
    book = read_book(source, ignore_ncx=True)
    book.guide = [{"type": "toc", "href": "c1.xhtml"}]
    assert book.guide == [{"type": "toc", "href": "c1.xhtml"}]


def test_the_replacements_failure_is_a_backend_error(tmp_path):
    """Named gap 2: one exception type at the seam, whatever the backend raised."""
    bad = tmp_path / "bad.epub"
    bad.write_bytes(b"not a zip")
    with pytest.raises(BackendError):
        read_book(bad, ignore_ncx=True)


def test_a_write_that_cannot_happen_says_so_in_the_contracts_words(tmp_path):
    book = read_book(_translatable_book(tmp_path), ignore_ncx=True)
    with pytest.raises(OSError) as caught:
        write_book(book, tmp_path / "no-such-dir" / "out.epub")
    assert "produced no file" in str(caught.value)
