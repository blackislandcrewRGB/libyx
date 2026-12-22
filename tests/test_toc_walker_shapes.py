"""The four walkers over `book.toc` traverse both shapes the owned type has.

`book.toc` holds `TocLeaf`s and `TocHeading`s between `read_book` and
`write_book`, and those are the two node kinds ebooklib's parsers produced
under their own names — a bare `Link`, and a `(Section, [children])` 2-tuple
whose right half is a `list`. Measured across 40 474 nodes in 1 003 books with
zero exceptions (`docs/TOC_NORMALISATION_INVESTIGATION.md` §2.1); both parsers
construct that list unconditionally, and the pin has not moved.

An earlier reading of a write-time crash attributed a third shape,
`(Section, Link)`, to a real book, and four walkers plus a `_toc_children`
helper grew tolerance for it. ebooklib 0.18 cannot build that shape and its
writer raises `TypeError` on it, so a book carrying one could not have been
written either — the tolerance only moved the crash from the walker to the
writer. It is gone (D-622), and so are the tests that fed it: a test for a
shape that cannot occur pins nothing.

What stays is the coverage that matters — each walker over the two shapes that
do occur, and the empty TOC.
"""
from __future__ import annotations

from app.epub_backend import new_book, new_nav, TocHeading, TocLeaf

from app.epub import _fix_toc_titles_from_nav, ensure_toc_uids


# ─── ensure_toc_uids ────────────────────────────────────────────────────────

def _book(toc):
    b = new_book()
    b.toc = toc
    return b


def test_uids_still_walk_a_normal_nested_toc():
    a, b = TocLeaf("a.xhtml", "A", ""), TocLeaf("b.xhtml", "B", "")
    book = _book([TocHeading("S", children=[a, b])])

    ensure_toc_uids(book)

    assert a.uid and b.uid and a.uid != b.uid


def test_uids_handle_a_flat_toc_of_bare_links():
    a = TocLeaf("a.xhtml", "A", "")
    book = _book([a])
    ensure_toc_uids(book)
    assert a.uid


# ─── _fix_toc_titles_from_nav ───────────────────────────────────────────────

def _book_with_nav(toc):
    book = new_book()
    nav = new_nav()
    nav.content = (
        b'<html><body><nav epub:type="toc"><ol>'
        b'<li><a href="ch1.xhtml">C<small>HAPTER</small> 1</a></li>'
        b"</ol></nav></body></html>"
    )
    book.add_item(nav)
    book.toc = toc
    return book


def test_titles_still_repaired_through_a_normal_nested_toc():
    child = TocLeaf("ch1.xhtml", "C", "")
    book = _book_with_nav([TocHeading("Part", children=[child])])

    _fix_toc_titles_from_nav(book)

    assert child.title == "CHAPTER 1"


def test_an_empty_toc_is_a_no_op_rather_than_a_crash():
    ensure_toc_uids(_book([]))
    _fix_toc_titles_from_nav(_book_with_nav([]))


# ─── _collect_toc_items (the third walker) ──────────────────────────────────

def test_collect_still_walks_a_normal_nested_toc():
    from app.translator import _collect_toc_items

    a, b = TocLeaf("a.xhtml", "A", ""), TocLeaf("b.xhtml", "B", "")
    got = _collect_toc_items([TocHeading("S", children=[a, b])])
    assert [i.title for i in got] == ["S", "A", "B"]


# ─── _build_toc_title_map (the fourth walker, session 201) ──────────────────

def _book_with_toc(toc):
    b = new_book()
    b.toc = toc
    return b


def test_title_map_still_walks_a_normal_nested_toc():
    from app.epub import _build_toc_title_map

    got = _build_toc_title_map(_book_with_toc([
        TocHeading("S", "s.xhtml", [TocLeaf("a.xhtml", "A", ""),
                                    TocLeaf("b.xhtml", "B", "")]),
    ]))
    assert got == {"s.xhtml": "S", "a.xhtml": "A", "b.xhtml": "B"}


def test_title_map_skips_an_entry_with_no_href_and_keeps_the_rest():
    """The blast radius D-622 widened, now closed by the owned type.

    Before D-622 the walk asked `hasattr(item, "href")` per entry. D-622
    removed that, so reaching for `.href` raised and the blanket `except`
    abandoned the walk where it stood — entries before the bad node survived,
    every entry after it was lost, silently, and this map is what names
    chapters and feeds `assess_unreachable_prose`.

    `from_backend` ends it without a guard: an object with no `href` converts
    to a leaf with `href=""`, which the walk skips like any other entry with no
    destination. Nothing in the corpus produces such an entry — both of the
    backend's node kinds carry `href`, and D-623 removed the last Libyx-side
    producer of a third — so this pins a property of the conversion rather than
    a book that exists.
    """
    from app.epub import _build_toc_title_map

    class _NoHref:
        title = "Nameless"

    got = _build_toc_title_map(_book_with_toc([
        TocLeaf("a.xhtml", "A", ""), _NoHref(), TocLeaf("b.xhtml", "B", ""),
    ]))
    assert got == {"a.xhtml": "A", "b.xhtml": "B"}, (
        "an unusable entry must cost only itself — losing everything after it "
        "is the failure this test was written for")


# ─── the minted id is an XML Name (D-627) ───────────────────────────────────


def test_a_minted_uid_is_an_xml_name_even_when_the_href_is_encoded():
    """`<navPoint id>` is an XML `ID`, so it must be a Name. A filename is not.

    The one path that reaches this in production is D-623's converted preview
    entry: its href is `quote(keep_href, safe="/")`, because a TOC href is a
    URI and 5 chapters in the reference library carry a literal space — so the
    `%` of the encoding lands in the stem `ensure_toc_uids` builds its id out
    of, and `%` is not a Name character. Measured over every previewable
    chapter of all 1 003 books: 5 minted ids of 11 419, in one book, and `%`
    is the only offender in the set.
    """
    from app.epub import _id_safe

    book = _book([TocLeaf("Text/001%20-%20A%20Title.xhtml", "A Title", None)])
    ensure_toc_uids(book)
    assert book.toc[0].uid == "toc_001_20-_20A_20Title_1"

    # A stem that is already an NCName comes through untouched — the fix must
    # change 5 ids in the library and no others.
    for stem in ("chapter-1", "ch.1_a", "Kapitäl", "9lives", ""):
        assert _id_safe(stem) == stem, stem
    assert _id_safe("a b%c/d") == "a_b_c_d"
    # `A:B` used to come through untouched and does not since D-649: an XML
    # `ID` is an NCName, which may not hold a colon. Measured over all 1 003
    # books, 0 of 38 458 table-of-contents leaves would mint a stem containing
    # one, so the corpus does not move — the rule is simply right now.
    assert _id_safe("A:B") == "A_B"


def test_the_books_own_invalid_ids_are_left_alone():
    """Only ids this code MINTS are sanitised. 2 462 ids in the reference
    library are invalid as the books ship them — mostly UUIDs starting with a
    digit — and rewriting those would change bytes across the corpus to fix
    nothing Libyx broke."""
    theirs = TocLeaf("a.xhtml", "A", "9f3b%c1-not-a-name")
    ensure_toc_uids(_book([theirs]))
    assert theirs.uid == "9f3b%c1-not-a-name"
