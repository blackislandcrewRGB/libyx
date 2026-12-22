"""An NCX's navPoint ids must be unique, whatever minted them (D-670).

Found by criterion 5 — the first real translation of a book with a deep table
of contents — and by nothing before it. The delivered file carried 12
`RSC-005`, all of them "The 'id' attribute does not have a unique value" in the
NCX, against a source epubcheck reports zero errors on. Replaying the same
finished work directory through both backends isolated it to the writer: the
ebooklib arm was clean and the replacement's was not, with identical chapter
text in both.

**The mechanism.** Two synthesisers write into one id namespace and they count
different populations:

  * `app.epub.ensure_toc_uids` gives a LEAF `toc_{stem}_{n}`, where `n` counts
    leaves — a heading deliberately consumes no number, which is why
    `TocHeading` has no `uid` field at all;
  * `app.epub_libyx._minted_uid` gives a HEADING `toc_{stem}_{p}`, where `p` is
    its position among all navPoints, headings included.

A heading with no href of its own borrows its first descendant's, so it shares
that leaf's `stem`. When the two counters agree on the number, the ids are
equal. Over the reference shelf with every uid synthesised — the state every
*translated* book reaches, because the cached-TOC path drops the publisher's
ids — 98 of 1 003 books collided, 330 ids in all. After the fix: 0.

The guarantee is uniqueness, not a third numbering scheme; a scheme can collide
again for a reason nobody predicted. These tests therefore assert the property,
and separately assert that nothing moves where there was no collision.
"""
from __future__ import annotations

import collections
import re
import zipfile
from pathlib import Path

import pytest

from app.epub import ensure_toc_uids
from app.epub_backend import (
    TocHeading, TocLeaf, new_book, new_document, new_nav, new_ncx,
    new_resource, write_book,
)

_ID = re.compile(rb'<navPoint[^>]*\bid="([^"]*)"')


def _book(toc, *, files=("c001", "c002", "c003")):
    book = new_book()
    book.set_identifier("urn:isbn:9780000000001")
    book.set_title("Deep"); book.set_language("en")
    items = []
    for name in files:
        doc = new_document(uid=name, file_name=f"{name}.xhtml", title=name, lang="en")
        doc.set_content(b"<html><body><p>x</p></body></html>")
        book.add_item(doc); items.append(doc)
    book.add_item(new_resource(uid="css", file_name="s.css",
                               media_type="text/css", content=b"p{margin:0}"))
    book.add_item(new_ncx()); book.add_item(new_nav())
    book.toc = toc
    book.spine = ["nav", *items]
    return book


def _ncx_ids(tmp_path: Path, book, name="out.epub") -> list[bytes]:
    out = tmp_path / name
    write_book(book, out)
    with zipfile.ZipFile(out) as zf:
        ncx = next(zf.read(n) for n in zf.namelist() if n.lower().endswith(".ncx"))
    return _ID.findall(ncx)


def _collides(toc) -> list:
    """The shape that produced the real defect.

    A heading with no href of its own, whose first child is a leaf in the file
    the heading will borrow its href from.
    """
    return toc


#: The delivered book's shape, reduced to the smallest thing that reproduces
#: it: enough leaves ahead of the heading that the position counter and the
#: leaf counter meet on the same number under it.
_DEEP = [
    TocLeaf("c001.xhtml", "Front", None),
    TocHeading("Part One", "", [
        TocLeaf("c002.xhtml", "Chapter", None),
        TocLeaf("c002.xhtml#s1", "Section", None),
    ]),
    TocHeading("Part Two", "", [
        TocLeaf("c003.xhtml", "Chapter", None),
    ]),
]


def test_the_delivered_shape_no_longer_repeats_an_id(tmp_path):
    book = _book(_collides([*_DEEP]))
    ensure_toc_uids(book)
    ids = _ncx_ids(tmp_path, book)
    dups = {i: n for i, n in collections.Counter(ids).items() if n > 1}
    assert not dups, f"duplicate navPoint ids: {dups}"


@pytest.mark.parametrize("toc", [
    pytest.param(_DEEP, id="heading-borrows-first-child-href"),
    pytest.param([TocHeading("Part", "", [TocLeaf("c001.xhtml", "A", None)])],
                 id="single-heading-over-single-leaf"),
    pytest.param([TocHeading("Outer", "", [
        TocHeading("Inner", "", [TocLeaf("c001.xhtml", "A", None)])])],
        id="nested-headings-over-one-leaf"),
    pytest.param([TocLeaf("c001.xhtml", "A", None),
                  TocLeaf("c001.xhtml#b", "B", None),
                  TocHeading("Part", "", [TocLeaf("c001.xhtml#c", "C", None)])],
                 id="every-entry-in-one-file"),
])
def test_ids_are_unique_for_any_toc_shape(tmp_path, toc):
    """The property, not the arithmetic that happens to satisfy it today."""
    book = _book(toc)
    ensure_toc_uids(book)
    ids = _ncx_ids(tmp_path, book)
    assert len(ids) == len(set(ids)), (
        f"{len(ids) - len(set(ids))} repeated of {len(ids)}: "
        f"{[i for i, n in collections.Counter(ids).items() if n > 1]}")


def test_a_leaf_keeps_the_uid_it_owns_and_the_minted_heading_yields(tmp_path):
    """Precedence, because it decides which bytes move.

    A leaf's uid is a real value the rest of the pipeline synthesised and can
    resume against; a heading's is invented at write time and belongs to no
    one. So the heading is the one that takes the suffix.
    """
    book = _book(_DEEP)
    ensure_toc_uids(book)
    owned = []

    def walk(entries):
        for e in entries:
            if isinstance(e, TocHeading):
                walk(e.children)
            else:
                owned.append(e.uid.encode())

    walk(book.toc)
    ids = _ncx_ids(tmp_path, book)
    for uid in owned:
        assert uid in ids, f"leaf uid {uid!r} was renamed; a heading should yield"


def test_nothing_moves_when_there_is_no_collision(tmp_path):
    """The fix must be inert on the 905 books that were already valid.

    A flat TOC mints no heading ids at all, so every id here is a leaf's own
    and must appear verbatim — no suffix, no renumbering.
    """
    toc = [TocLeaf("c001.xhtml", "One", None),
           TocLeaf("c002.xhtml", "Two", None),
           TocLeaf("c003.xhtml", "Three", None)]
    book = _book(toc)
    ensure_toc_uids(book)
    expected = [e.uid.encode() for e in book.toc]
    assert _ncx_ids(tmp_path, book) == expected


def test_a_heading_id_keeps_its_position_number_when_it_is_free(tmp_path):
    """The suffix appears only on collision, so a free minted id is untouched.

    Pinned because the cheap fix — suffixing every heading unconditionally, or
    giving headings their own prefix — would also pass every test above while
    moving the NCX bytes of every book that has a heading.

    The heading here has an href of its OWN, so it borrows nothing and its stem
    differs from the leaf's. That is what makes the id free; see the test below
    for why a *borrowing* heading is not free but guaranteed to collide.
    """
    book = _book([TocHeading("Part", "c003.xhtml",
                             [TocLeaf("c001.xhtml", "A", None)])])
    ensure_toc_uids(book)
    ids = _ncx_ids(tmp_path, book)
    assert ids == [b"toc_c003_1", b"toc_c001_1"], ids


def test_the_first_borrowing_heading_always_collides(tmp_path):
    """Not a coincidence of arithmetic — a structural certainty, and the reason
    9.8 % of the shelf was affected rather than a handful of books.

    A heading at navPoint position `p` has `p = (points before) + 1`; its first
    child leaf is leaf number `n = (leaves before) + 1`. With no earlier
    heading, points before == leaves before, so `p == n` — and a heading that
    borrows its first child's href also shares the leaf's stem. Same stem, same
    number, same id, every time.

    Written down because it makes the fix's necessity independent of any one
    book: this is not a rare alignment that a different corpus would not hit.
    """
    book = _book([TocHeading("Part", "", [TocLeaf("c002.xhtml", "A", None)])])
    ensure_toc_uids(book)
    ids = _ncx_ids(tmp_path, book)
    # The leaf keeps `toc_c002_1`; the heading, which would have taken the same
    # id, yields.
    assert ids == [b"toc_c002_1_2", b"toc_c002_1"], ids


def test_the_same_leaf_object_twice_does_not_repeat_its_id(tmp_path):
    """Aliasing is the other way one id can reach the page twice.

    `unique()` guards a real uid against `used` for exactly this: it costs
    nothing when the tree is a tree, and the alternative is an invalid file if
    it ever is not.
    """
    leaf = TocLeaf("c001.xhtml", "Shared", "fixed_uid")
    book = _book([leaf, TocHeading("Part", "", [leaf])])
    ids = _ncx_ids(tmp_path, book)
    assert len(ids) == len(set(ids)), ids
