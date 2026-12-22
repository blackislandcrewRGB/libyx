"""The synthesised entry names the book before it names nothing (D-636).

`_toc_entry_title` ended its chain at a localised generic — "Bokens början" —
for **166 of the 192** books that reach D-619's guard [measured 2026-09-08 over
all 1 003]. That string is not confined to the table of contents. A one-entry
TOC maps every page to that one entry, so KOReader reads it back out for the
chapter of every highlight, bookmark, annotation and search result, and in the
status bar for a reader who has enabled the footer item. Executed, not read:
KOReader's own `ReaderToc:getTocTitleByPage` returns the single entry's string
for all 300 pages of a synthetic book (`docs/READER_BEHAVIOUR_INVESTIGATION.md`
§S1a).

So the generic is false from page two onward, where the book's own `dc:title` is
true throughout — and `dc:title` was measured present and non-blank for 192 of
192. The generic stays as the last link for the book that has none; no such book
exists in the corpus, which is the reason to keep it rather than to drop it.
"""
from __future__ import annotations

import pytest

from app.colophon import _L10N
from app.epub import _toc_entry_title, book_title_of
from app.epub_backend import Book, new_book, new_document, new_nav, new_ncx


def _book(*, dc_title: str | None = "The Book's Own Name",
          doc_title: str = "", body: str = "<p>x</p>") -> Book:
    book = new_book()
    book.set_identifier("i")
    if dc_title is not None:
        book.set_title(dc_title)
    book.set_language("en")
    ch = new_document(uid="c1", file_name="c1.xhtml", title=doc_title)
    ch.set_content(
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<html xmlns="http://www.w3.org/1999/xhtml"><head>'
        f"<title>{doc_title}</title></head><body>{body}</body></html>".encode())
    book.add_item(ch); book.add_item(new_ncx()); book.add_item(new_nav())
    book.spine = ["nav", ch]
    book.toc = []
    return book


def test_a_book_with_no_title_and_no_heading_gets_its_own_name() -> None:
    book = _book()
    entry = _toc_entry_title(book.get_item_with_id("c1"), "Swedish",
                             book_title_of(book))
    assert entry == "The Book's Own Name"


def test_the_documents_own_title_still_wins() -> None:
    """The order is unchanged; `dc:title` was inserted at the END of the chain,
    not at the front. A book Libyx built itself does set the document title."""
    book = _book(doc_title="Chapter One")
    assert _toc_entry_title(book.get_item_with_id("c1"), "Swedish",
                            book_title_of(book)) == "Chapter One"


def test_a_plausible_heading_still_wins() -> None:
    """D-635's clause is upstream of this one: a heading that names a chapter is
    more informative than the book's name, which names no chapter at all."""
    book = _book(body="<h1>A Heading</h1><p>x</p>")
    assert _toc_entry_title(book.get_item_with_id("c1"), "Swedish",
                            book_title_of(book)) == "A Heading"


def test_an_implausible_heading_falls_through_to_the_book_name() -> None:
    """The asterism of D-635 — no letter in any script — is rejected, and the
    fallback it lands on is now the book rather than the generic."""
    book = _book(body="<h1>*\xa0\xa0\xa0*\xa0\xa0\xa0*</h1><p>x</p>")
    assert _toc_entry_title(book.get_item_with_id("c1"), "Swedish",
                            book_title_of(book)) == "The Book's Own Name"


@pytest.mark.parametrize("dc_title,why", [
    (None, "no dc:title element at all"),
    ("", "an empty dc:title"),
    ("   \n\t ", "a whitespace-only dc:title"),
])
def test_the_localised_generic_is_still_the_last_link(dc_title, why) -> None:
    """All three blank shapes answer the same way, so the caller has one falsy
    case rather than three. No book in the corpus takes this branch — which is
    precisely why it must keep working: an empty entry title is what D-619
    exists to prevent."""
    book = _book(dc_title=dc_title)
    entry = _toc_entry_title(book.get_item_with_id("c1"), "Swedish",
                             book_title_of(book))
    assert entry == _L10N["Swedish"]["toc_start"], why
    assert entry != _L10N["English"]["toc_start"], "still localised (D-630)"


@pytest.mark.parametrize("dc_title,expected", [
    ("  Padded  ", "Padded"),
    ("Plain", "Plain"),
    (None, ""),
    ("", ""),
    ("\u00a0\u2003", ""),  # NBSP + EM SPACE: str.strip is Unicode-aware
])
def test_book_title_of_strips_and_never_raises(dc_title, expected) -> None:
    book = _book(dc_title=dc_title)
    assert book_title_of(book) == expected


def test_book_title_of_survives_a_book_that_cannot_answer() -> None:
    """A missing title is "no title", never a failed write."""
    class Hostile:
        def get_metadata(self, *_a, **_k):
            raise RuntimeError("no metadata here")
    assert book_title_of(Hostile()) == ""


def test_the_href_spelling_is_not_what_changed() -> None:
    """D-623 added RSC-012/RSC-020/RSC-005 by putting a raw href in the minted
    entry. This change touches the title only; the href is still what
    `_synthesise_minimal_toc` quotes. Pinned here because the two live one line
    apart and a future edit to either will read this file."""
    import inspect

    from app.epub import _synthesise_minimal_toc
    src = inspect.getsource(_synthesise_minimal_toc)
    assert 'quote(first.get_name(), safe="/")' in src
