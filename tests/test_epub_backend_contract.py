"""What a backend must do — pinned so the replacement can be measured.

**This file imports nothing but `app.epub_backend` and asserts nothing about
the library underneath.** It was the suite that got pointed at the
replacement unchanged while two backends existed; `docs/EPUB_BACKEND_CONTRACT.md`
is its prose, and every assertion here is a line in that document.

Its sibling `tests/test_epub_backend.py` pins the seam itself — that nothing
imports the old library, that the owned table-of-contents shapes normalise —
so neither file drifts into the other's job.
"""
from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from app.epub_backend import (
    TocHeading, TocLeaf, documents, is_nav, is_ncx, navigation_is_empty,
    new_book, new_document, new_nav, new_ncx, new_resource, read_book,
    write_book,
)

REPO = Path(__file__).resolve().parents[1]


def build(uid: str = "urn:isbn:9780000000001", *, toc=None, title="Tiny"):
    book = new_book()
    book.set_identifier(uid); book.set_title(title); book.set_language("en")
    one = new_document(uid="ch1", file_name="ch1.xhtml", title="One", lang="en")
    one.set_content(b"<html><body><p>First chapter.</p></body></html>")
    two = new_document(uid="ch2", file_name="ch2.xhtml", title="Two", lang="en")
    two.set_content(b"<html><body><p>Second chapter.</p></body></html>")
    book.add_item(one); book.add_item(two)
    book.add_item(new_resource(uid="css", file_name="s.css",
                               media_type="text/css", content=b"p{margin:0}"))
    book.add_item(new_ncx()); book.add_item(new_nav())
    book.toc = toc if toc is not None else [
        TocLeaf("ch1.xhtml", "One", "ch1"), TocLeaf("ch2.xhtml", "Two", "ch2")]
    book.spine = ["nav", one, two]
    return book


def written(tmp_path: Path, book, name="out.epub") -> Path:
    out = tmp_path / name
    write_book(book, out)
    return out


def entry(path: Path, suffix: str) -> bytes:
    with zipfile.ZipFile(path) as zf:
        for n in zf.namelist():
            if n.lower().endswith(suffix):
                return zf.read(n)
    raise AssertionError(f"no {suffix} in {path.name}: {zipfile.ZipFile(path).namelist()}")


# ── the archive ─────────────────────────────────────────────────────────────


def test_the_first_entry_is_an_uncompressed_mimetype(tmp_path):
    out = written(tmp_path, build())
    with zipfile.ZipFile(out) as zf:
        first = zf.infolist()[0]
        assert first.filename == "mimetype"
        assert first.compress_type == zipfile.ZIP_STORED
        assert zf.read("mimetype") == b"application/epub+zip"


def test_a_write_that_produces_no_file_raises(tmp_path):
    with pytest.raises(OSError):
        write_book(build(), tmp_path / "no-such-folder" / "out.epub")


def test_the_archive_clock_is_a_function_of_the_book_and_not_of_the_run(tmp_path):
    """Two writes of one book agree; two books differ; neither is today."""
    a = written(tmp_path, build("urn:isbn:1"), "a.epub")
    b = written(tmp_path, build("urn:isbn:1"), "b.epub")
    c = written(tmp_path, build("urn:isbn:2"), "c.epub")

    def stamps(p):
        with zipfile.ZipFile(p) as zf:
            return {i.date_time for i in zf.infolist()}

    assert stamps(a) == stamps(b), "the same book wrote two different clocks"
    assert stamps(a) != stamps(c), "two books share one clock"
    assert len(stamps(a)) == 1, "one book, one stamp across the whole archive"
    assert {s[0] for s in stamps(a)} != {datetime.now().year}, (
        "the archive clock is the wall clock again")


# ── the table of contents ───────────────────────────────────────────────────


def test_book_toc_is_a_list_of_owned_entries_after_a_read(tmp_path):
    book = read_book(written(tmp_path, build()), ignore_ncx=True)
    assert isinstance(book.toc, list)
    assert all(isinstance(e, (TocLeaf, TocHeading)) for e in book.toc), book.toc


def test_a_book_whose_navigation_is_empty_says_so():
    assert navigation_is_empty([])
    assert navigation_is_empty(None)
    assert not navigation_is_empty([TocLeaf("ch1.xhtml", "One")])
    assert not navigation_is_empty([TocHeading("Part", "", [])])


def test_a_heading_with_no_children_still_reaches_the_file(tmp_path):
    out = written(tmp_path, build(toc=[TocHeading("Part One", "", []),
                                       TocLeaf("ch1.xhtml", "One", "ch1")]))
    assert b"Part One" in entry(out, ".ncx")
    assert b"Part One" in entry(out, "nav.xhtml")


def test_a_none_title_and_an_empty_title_are_different_bytes(tmp_path):
    none_nav = entry(written(tmp_path, build(toc=[TocLeaf("ch1.xhtml", None, "ch1")]),
                             "none.epub"), "nav.xhtml")
    empty_nav = entry(written(tmp_path, build(toc=[TocLeaf("ch1.xhtml", "", "ch1")]),
                              "empty.epub"), "nav.xhtml")
    assert none_nav != empty_nav


def test_the_navigation_documents_are_regenerated_from_book_toc(tmp_path):
    """Not copied from the source: a mutated `book.toc` must reach the file."""
    book = read_book(written(tmp_path, build()), ignore_ncx=True)
    book.toc = [TocLeaf("ch1.xhtml", "A wholly different title", "ch1")]
    out = written(tmp_path, book, "second.epub")
    assert b"A wholly different title" in entry(out, ".ncx")
    assert b"A wholly different title" in entry(out, "nav.xhtml")


def test_a_nested_heading_round_trips(tmp_path):
    toc = [TocHeading("Part One", "", [TocLeaf("ch1.xhtml", "One", "ch1")]),
           TocLeaf("ch2.xhtml", "Two", "ch2")]
    book = read_book(written(tmp_path, build(toc=toc)), ignore_ncx=True)
    heads = [e for e in book.toc if isinstance(e, TocHeading)]
    assert len(heads) == 1 and heads[0].title == "Part One"
    assert [c.title for c in heads[0].children] == ["One"]


# ── selection ───────────────────────────────────────────────────────────────


def test_documents_includes_the_navigation_document(tmp_path):
    book = read_book(written(tmp_path, build()), ignore_ncx=True)
    docs = list(documents(book))
    assert any(is_nav(d) for d in docs), "the nav document is not a document"
    assert {d.file_name for d in docs if not is_nav(d)} >= {"ch1.xhtml", "ch2.xhtml"}


def test_the_ncx_is_an_ncx_and_the_nav_is_not(tmp_path):
    book = read_book(written(tmp_path, build()), ignore_ncx=True)
    items = list(book.get_items())
    assert sum(1 for i in items if is_ncx(i)) == 1
    assert sum(1 for i in items if is_nav(i)) == 1
    assert not any(is_ncx(i) and is_nav(i) for i in items)


# ── resources ───────────────────────────────────────────────────────────────


def test_a_plain_resource_is_copied_through_verbatim(tmp_path):
    out = written(tmp_path, build())
    with zipfile.ZipFile(out) as zf:
        css = next(n for n in zf.namelist() if n.endswith("s.css"))
        assert zf.read(css) == b"p{margin:0}"


# ── the item vocabulary is Libyx's (D-648) ──────────────────────────────────


def test_item_kind_is_the_vocabulary_and_it_is_not_a_number(tmp_path):
    from app.epub_backend import ItemKind, item_kind

    book = read_book(written(tmp_path, build()), ignore_ncx=True)
    kinds = {i.get_name(): item_kind(i) for i in book.get_items()}
    assert all(isinstance(k, ItemKind) for k in kinds.values()), kinds
    assert kinds["ch1.xhtml"] is ItemKind.DOCUMENT
    assert kinds["s.css"] is ItemKind.STYLE
    assert kinds["toc.ncx"] is ItemKind.NAVIGATION
    # A value that reaches a log or an artefact says what it is.
    assert str(ItemKind.DOCUMENT) == "document"


def test_items_of_kind_agrees_with_the_named_selectors(tmp_path):
    from app.epub_backend import ItemKind, items_of_kind

    book = read_book(written(tmp_path, build()), ignore_ncx=True)
    by_kind = {i.get_name() for i in items_of_kind(book, ItemKind.DOCUMENT)}
    named = {i.get_name() for i in documents(book)}
    assert by_kind == named and by_kind


