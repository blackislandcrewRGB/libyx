"""The book's identifier comes from the book, not from a per-read UUID (D-639).

`EpubBook.__init__` seeds `uid` with `uuid.uuid4()` and the reader overwrites it
only when a `<dc:identifier>` carries the id that `<package unique-identifier>`
names. Three shapes escape that, and all three reach the delivered file through
`dtb:uid` in the NCX. Measured over all 1 003 books: 997 declare a usable
identifier, 3 fail to read at all, and **one book falls into each of the three
cells** —

* an empty element (`<dc:identifier id="…"/>`): `uid` is `None` and the write
  **raises** `TypeError` out of lxml, after the whole run has been paid for;
* no identifier at all, and identifiers that exist but none with the named id:
  the constructor's UUID is written, **a different one on every read**.

The second pair is the `4627030b` determinism class on the same field, and
neither book was in the 249-book sample that a determinism control had been
run against.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pytest

from app.epub import _backfill_missing_uid, epub_safe_write, safe_read_epub
from app.epub_backend import Book, new_book, new_document, new_nav, new_ncx


def _book(*, identifiers: list[tuple[str | None, str | None]],
          unique_id: str | None) -> Book:
    """`identifiers` is [(value, id-attribute)]; `unique_id` is what
    `<package unique-identifier>` names, i.e. ebooklib's `IDENTIFIER_ID`."""
    book = new_book()
    book.set_title("A Book")
    book.set_language("en")
    # `new_book` has already seeded a random uid + one identifier row; replace
    # the metadata wholesale exactly as `_load_metadata` does on read.
    book.metadata = {}
    for value, id_attr in identifiers:
        book.add_metadata("DC", "identifier", value,
                          {"id": id_attr} if id_attr else {})
    book.add_metadata("DC", "title", "A Book")
    if unique_id is not None:
        book.IDENTIFIER_ID = unique_id
    ch = new_document(uid="c1", file_name="c1.xhtml", title="One")
    ch.set_content(b'<?xml version="1.0" encoding="utf-8"?><html '
                   b'xmlns="http://www.w3.org/1999/xhtml"><head><title>One'
                   b"</title></head><body><p>x</p></body></html>")
    book.add_item(ch); book.add_item(new_ncx()); book.add_item(new_nav())
    book.spine = ["nav", ch]
    book.toc = []
    return book


def test_an_empty_identifier_element_is_filled_from_the_attribute() -> None:
    """The crashing shape. `unique-identifier="isbn_…"` is the book's identity
    spelled in the attribute rather than in the element."""
    book = _book(identifiers=[(None, "isbn_9780393076578")],
                 unique_id="isbn_9780393076578")
    book.uid = None                       # what the reader leaves behind
    _backfill_missing_uid(book, Path("x.epub"))
    assert book.uid == "isbn_9780393076578"
    values = [v for v, _o in book.get_metadata("DC", "identifier")]
    assert values == ["isbn_9780393076578"], "the empty row is filled in place"


def test_an_identifier_that_exists_under_another_id_is_preferred() -> None:
    """`unique-identifier` names an id nothing carries, so the reader left the
    constructor's UUID. The book's real identifier is right there."""
    book = _book(identifiers=[("urn:isbn:9780000000001", "calibre-id")],
                 unique_id="p9781448147052")
    book.uid = "6f1c4c6e-0000-4000-8000-000000000000"   # a minted UUID
    _backfill_missing_uid(book, Path("x.epub"))
    assert book.uid == "urn:isbn:9780000000001"


def test_a_book_with_no_identifier_at_all_gets_a_derived_one() -> None:
    book = _book(identifiers=[], unique_id="p9781448147052")
    book.uid = "6f1c4c6e-0000-4000-8000-000000000000"
    _backfill_missing_uid(book, Path("x.epub"))
    assert book.uid == "p9781448147052"
    assert [v for v, _o in book.get_metadata("DC", "identifier")] == [
        "p9781448147052"], "the OPF must declare what it points at"


def test_the_digest_is_the_last_resort_and_is_stable() -> None:
    """Reached only when the book declares nothing AND `unique-identifier` is
    absent or is ebooklib's default `'id'`. No book in the corpus takes this
    branch, which is why it is asserted here rather than measured there."""
    first = _book(identifiers=[], unique_id="id")
    first.uid = "6f1c4c6e-0000-4000-8000-000000000000"
    _backfill_missing_uid(first, Path("x.epub"))
    assert first.uid.startswith("urn:libyx:")

    again = _book(identifiers=[], unique_id="id")
    again.uid = "0000ffff-0000-4000-8000-000000000000"   # a DIFFERENT mint
    _backfill_missing_uid(again, Path("x.epub"))
    assert again.uid == first.uid, "derived from the book, not from the run"

    other = _book(identifiers=[], unique_id="id")
    other.add_item(new_document(uid="c2", file_name="c2.xhtml", title="Two"))
    other.uid = None
    _backfill_missing_uid(other, Path("x.epub"))
    assert other.uid != first.uid, "a different book gets a different one"


def test_a_book_that_declares_its_identifier_is_untouched() -> None:
    book = _book(identifiers=[("urn:uuid:abc", "bookid")], unique_id="bookid")
    book.uid = "urn:uuid:abc"
    _backfill_missing_uid(book, Path("x.epub"))
    assert book.uid == "urn:uuid:abc"
    assert len(book.get_metadata("DC", "identifier")) == 1


def test_other_identifiers_are_not_dropped() -> None:
    """`set_identifier` would have replaced the whole list with one row. The
    repair edits the empty row and leaves the rest."""
    book = _book(identifiers=[(None, "bookid"),
                              ("urn:isbn:9780000000002", "isbn")],
                 unique_id="bookid")
    book.uid = None
    _backfill_missing_uid(book, Path("x.epub"))
    values = sorted(v for v, _o in book.get_metadata("DC", "identifier"))
    assert len(values) == 2, "no row was added or removed"
    assert "urn:isbn:9780000000002" in values, "the other identifier survives"
    assert book.uid == "urn:isbn:9780000000002", (
        "and it is the value the empty row was filled with, because a declared "
        "identifier outranks the attribute")


def test_the_write_that_used_to_raise_now_succeeds(tmp_path: Path) -> None:
    """The whole point: `_get_ncx` hands `book.uid` to lxml and a `None` there
    is `TypeError: Argument must be bytes or unicode, got 'NoneType'`."""
    book = _book(identifiers=[(None, "isbn_1")], unique_id="isbn_1")
    book.uid = None
    _backfill_missing_uid(book, Path("x.epub"))
    out = tmp_path / "out.epub"
    epub_safe_write(book, out, target_language="Swedish")      # must not raise
    with zipfile.ZipFile(out) as zf:
        ncx = zf.read(next(n for n in zf.namelist() if n.endswith(".ncx")))
    assert re.search(rb'content="isbn_1"[^>]*name="dtb:uid"', ncx) or \
        re.search(rb'name="dtb:uid"[^>]*content="isbn_1"', ncx)


def test_two_writes_of_the_same_book_produce_the_same_ncx(tmp_path: Path) -> None:
    """The determinism half. Without the backfill these two differ, because the
    UUID is minted in `EpubBook.__init__` on each construction."""
    def once(name: str) -> bytes:
        book = _book(identifiers=[], unique_id="p1")
        _backfill_missing_uid(book, Path("x.epub"))
        epub_safe_write(book, tmp_path / name, target_language="Swedish")
        with zipfile.ZipFile(tmp_path / name) as zf:
            return zf.read(next(n for n in zf.namelist() if n.endswith(".ncx")))
    assert once("a.epub") == once("b.epub")


def test_the_repair_runs_on_the_read_path(tmp_path: Path) -> None:
    """`safe_read_epub` is the seam every production read goes through, and it
    is where the other three read-side repairs live."""
    import inspect
    src = inspect.getsource(safe_read_epub)
    assert "_backfill_missing_uid(book, path)" in src
