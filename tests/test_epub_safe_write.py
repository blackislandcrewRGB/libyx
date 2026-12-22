"""Tests for app/epub.py:ensure_toc_uids + epub_safe_write.

Covers:
  - ensure_toc_uids backfills missing uids and is idempotent
    (existing uids must not be overwritten)
  - epub_safe_write succeeds on a book whose TOC items have uid=None,
    where the raw `epub.write_epub` would crash with TypeError
  - The synthesised uid is stable across runs (slug-from-href)

The bug this guards against: ebooklib's NCX generator does
`etree.SubElement(itm, 'navPoint', {'id': item.uid})` and crashes with
TypeError when uid is None — common on EPUB 3 books built without an
explicit NCX (which is most modern outputs).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.epub_backend import (
    Book, TocHeading, TocLeaf, new_book, new_document, new_ncx, new_nav)

from app.epub import ensure_toc_uids, epub_safe_write


def _make_book_with_missing_toc_uids() -> Book:
    """Build a minimal EPUB whose TOC entries have uid=None — the exact
    shape that crashes write_epub before the helper exists.
    """
    book = new_book()
    book.set_identifier("test-id")
    book.set_title("Test")
    book.set_language("sv")

    item = new_document(
        uid="ch1", file_name="ch1.xhtml", title="Chapter 1", lang="sv",
    )
    item.set_content(b"<html><body><p>Hello</p></body></html>")
    book.add_item(item)
    book.spine = [item]

    # The problem path: a leaf in book.toc with uid left at the default
    # None. ebooklib's Link constructor used to leave uid optional; modern
    # versions still don't require it on construction. The downstream NCX
    # writer is what crashes.
    bad_leaf = TocLeaf("ch1.xhtml", "Chapter 1", uid=None)
    book.toc = [bad_leaf]

    book.add_item(new_ncx())
    book.add_item(new_nav())
    return book


def test_ensure_toc_uids_backfills_none_uid() -> None:
    """A TOC link with uid=None must come out with a non-empty uid after
    ensure_toc_uids. The synthesised value should reflect the href slug
    so it's human-meaningful and stable.
    """
    book = _make_book_with_missing_toc_uids()
    assert book.toc[0].uid is None, "fixture sanity: uid starts as None"
    ensure_toc_uids(book)
    assert book.toc[0].uid, "uid was not backfilled"
    # Slug should derive from "ch1.xhtml" → contains "ch1"
    assert "ch1" in book.toc[0].uid, (
        f"expected uid to encode the chapter filename slug; got {book.toc[0].uid!r}"
    )


def test_ensure_toc_uids_is_idempotent() -> None:
    """A second call must not overwrite uids that already exist —
    otherwise rebuilds-as-resumes would emit different navigation
    structure each time, breaking byte-stable output.
    """
    book = _make_book_with_missing_toc_uids()
    ensure_toc_uids(book)
    first_uid = book.toc[0].uid
    assert first_uid, "first call must populate the uid"

    ensure_toc_uids(book)
    assert book.toc[0].uid == first_uid, (
        f"uid changed across runs: {first_uid!r} → {book.toc[0].uid!r}; "
        "ensure_toc_uids must be a no-op on already-populated entries"
    )


def test_ensure_toc_uids_preserves_existing_nonempty_uids() -> None:
    """Books that already have explicit uids (e.g. set by colophon
    injection) must not get those uids stomped on by the backfill walk.
    """
    book = _make_book_with_missing_toc_uids()
    book.toc[0].uid = "explicit_user_uid"
    ensure_toc_uids(book)
    assert book.toc[0].uid == "explicit_user_uid", (
        "explicitly-set uid was overwritten — ensure_toc_uids must only "
        "backfill missing/empty uids"
    )


def test_a_heading_consumes_no_uid_and_does_not_shift_the_leaves() -> None:
    """`ensure_toc_uids` numbers what it mints, and a heading must never take a
    number — that is the reason `TocHeading` carries no `uid` field.

    This replaces a test that set `section.uid = None` by hand so that the
    walker's `hasattr(section, "uid")` probe would fire, then asserted the
    section got a `toc_section_N`. A real backend `Section` has no `uid`
    attribute at all, so that branch never fired on a book — the test was
    proving the behaviour of a shape it had constructed itself. The property
    that actually holds, and that the NCX bytes of 95 books depend on, is that
    the leaf numbering is the same with and without a heading above it.
    """
    book = _make_book_with_missing_toc_uids()
    a = TocLeaf("ch1.xhtml", "Chapter 1", uid=None)
    b = TocLeaf("ch2.xhtml", "Chapter 2", uid=None)
    book.toc = [TocHeading("Part I", children=[a, b])]

    ensure_toc_uids(book)

    assert (a.uid, b.uid) == ("toc_ch1_1", "toc_ch2_2"), (
        "a heading that consumed a counter number would shift every later "
        "leaf's toc_<stem>_<n> and change the NCX bytes of 95 books")
    assert not hasattr(book.toc[0], "uid"), (
        "TocHeading must not grow a uid field — the numbering above is what "
        "depends on it")

    flat = _make_book_with_missing_toc_uids()
    c = TocLeaf("ch1.xhtml", "Chapter 1", uid=None)
    d = TocLeaf("ch2.xhtml", "Chapter 2", uid=None)
    flat.toc = [c, d]
    ensure_toc_uids(flat)
    assert (c.uid, d.uid) == (a.uid, b.uid), (
        "the same two leaves must be numbered the same with a heading above "
        "them as without one")


def test_epub_safe_write_succeeds_on_book_with_none_uids(tmp_path: Path) -> None:
    """End-to-end: epub_safe_write(book, path) must complete on a book
    whose TOC has uid=None entries. Without the helper this crashes
    with `TypeError: Argument must be bytes or unicode, got 'NoneType'`
    from the backend's NCX generator.
    """
    book = _make_book_with_missing_toc_uids()
    out = tmp_path / "out.epub"
    # Direct epub.write_epub on this book would raise. We're not testing
    # that here — just that the safe wrapper completes.
    epub_safe_write(book, out)
    assert out.exists(), "safe_write reported success but file is missing"
    assert out.stat().st_size > 0, "safe_write produced an empty file"


def test_epub_safe_write_accepts_str_and_path(tmp_path: Path) -> None:
    """The wrapper takes Path | str — call sites are mixed. Both
    forms must work.
    """
    book = _make_book_with_missing_toc_uids()
    p1 = tmp_path / "a.epub"
    p2 = str(tmp_path / "b.epub")
    epub_safe_write(book, p1)        # Path
    epub_safe_write(book, p2)        # str
    assert p1.exists() and Path(p2).exists()


# ── the empty-TOC guard (D-619) ────────────────────────────────────────────
#
# A falsy `book.toc` is not a book without navigation. ebooklib emits it as
# `<navMap/>` and an empty `<ol/>`, epubcheck rejects both, and re-reading that
# file yields the bare `Link` of D-618 — so Libyx manufactured the book that
# crashed its own next write. The one-chapter preview empties the TOC for 155
# of 943 reference books through `prune_toc_to_href`, so this is a live path,
# not a defensive one.

import logging
import zipfile

from app.epub import _toc_entry_title, epub_safe_write, safe_read_epub
from app.epub_backend import is_toc_link, read_book


def _book_with_no_toc(*, title: str = "", body: str = "<p>x</p>") -> Book:
    book = new_book()
    book.set_identifier("empty-toc"); book.set_title("A Book")
    book.set_language("en")
    ch = new_document(uid="c1", file_name="c1.xhtml", title=title)
    ch.set_content(
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>{title}</title>'
        f"</head><body>{body}</body></html>".encode()
    )
    book.add_item(ch); book.add_item(new_ncx()); book.add_item(new_nav())
    book.spine = ["nav", ch]
    book.toc = []
    return book


def _navigation(path: Path) -> tuple[bytes, bytes]:
    with zipfile.ZipFile(path) as zf:
        ncx = next(n for n in zf.namelist() if n.lower().endswith(".ncx"))
        nav = next(n for n in zf.namelist() if n.lower().endswith("nav.xhtml"))
        return zf.read(ncx), zf.read(nav)


def test_an_empty_toc_is_written_as_one_real_entry(tmp_path: Path) -> None:
    out = tmp_path / "out.epub"
    epub_safe_write(_book_with_no_toc(title="Chapter One"), out)

    ncx, nav = _navigation(out)
    assert ncx.count(b"<navPoint") == 1, "an empty <navMap/> is invalid EPUB"
    assert nav.count(b"<li") == 1, (
        "the nav document's <ol> must not be empty — it is mandatory in EPUB 3, "
        "so dropping the NCX cannot fix this on its own"
    )
    assert b"c1.xhtml" in ncx


def test_the_self_manufacture_chain_is_closed(tmp_path: Path) -> None:
    """Write, re-read, write again. Before the guard the middle step returned a
    bare `Link` and the third step raised `TypeError: 'Link' object is not
    iterable` — at EPUB assembly, after the run had been paid for."""
    first = tmp_path / "gen1.epub"
    epub_safe_write(_book_with_no_toc(), first)

    reread = safe_read_epub(first)
    assert isinstance(reread.toc, list) and not is_toc_link(reread.toc)
    assert len(reread.toc) == 1

    epub_safe_write(reread, tmp_path / "gen2.epub")   # must not raise


def test_the_guard_says_so(tmp_path: Path, caplog) -> None:
    """A TOC that empties itself is a bug in whoever emptied it, everywhere
    except the preview prune. A guard that repaired it quietly would hide the
    next one."""
    with caplog.at_level(logging.WARNING, logger="app.epub"):
        epub_safe_write(_book_with_no_toc(), tmp_path / "out.epub")

    assert any("empty table of contents" in r.getMessage()
               for r in caplog.records), "the guard fired without saying so"
    fired = next(r for r in caplog.records
                 if "empty table of contents" in r.getMessage())
    assert "test_the_guard_says_so" in fired.getMessage(), (
        "the warning must name the code path that emptied the TOC, not just "
        "that one did"
    )


def test_a_book_with_a_toc_is_untouched(tmp_path: Path) -> None:
    book = _book_with_no_toc(title="Real")
    book.toc = [TocLeaf("c1.xhtml", "Real Entry", "u1")]
    epub_safe_write(book, tmp_path / "out.epub")

    ncx, _nav = _navigation(tmp_path / "out.epub")
    # The guard's own uid, not the generic string: since D-636 the last link of
    # the chain is the book's `dc:title`, so "did the guard fire" cannot be
    # asked by looking for "Start of book" any more.
    assert b"Real Entry" in ncx and b"libyx_toc_start" not in ncx


# ── the title chain ─────────────────────────────────────────────────────────


def test_title_chain_prefers_the_documents_own_title() -> None:
    book = _book_with_no_toc(title="Chapter One")
    assert _toc_entry_title(book.get_item_with_id("c1"), "Swedish") == "Chapter One"


def test_title_chain_falls_back_to_the_first_heading() -> None:
    book = _book_with_no_toc(title="", body="<h1>A Heading</h1><p>x</p>")
    assert _toc_entry_title(book.get_item_with_id("c1"), "Swedish") == "A Heading"


def test_title_chain_ends_at_a_localised_generic_never_the_filename() -> None:
    """`chapter_0007.xhtml` as the only line of a book's table of contents is
    worse than a generic word.

    Since D-636 this is the link BELOW `dc:title`, reached only by a book with
    no usable title of its own — none exists in the corpus, and the branch is
    kept precisely because an empty entry is what D-619 exists to prevent. The
    third argument is left at its default here to address that link directly;
    `tests/test_toc_entry_falls_back_to_book_title.py` covers the one above it.

    It is the TARGET's generic, not English's. This test asserted the English
    string until D-629, which was true and was pinning the gap: `toc_start`
    existed in the English block alone, so every other target shipped
    "Start of book" as the one line of its table of contents.
    """
    from app.colophon import _L10N

    item = _book_with_no_toc(title="").get_item_with_id("c1")
    generic = _toc_entry_title(item, "Swedish")

    assert generic == _L10N["Swedish"]["toc_start"]
    assert generic != _L10N["English"]["toc_start"]
    assert "c1.xhtml" not in generic and ".xhtml" not in generic


def test_the_generic_title_is_a_catalogue_key_not_a_literal() -> None:
    """It goes through the same table the colophon uses, so it is filled and
    maintained like any other row rather than living as a literal at the
    call site. All 59 blocks carry it since D-629 —
    `tests/test_toc_start_is_localised.py` is where that is pinned."""
    from app.colophon import _L10N, _get_l10n, _label

    assert "toc_start" in _L10N["English"]
    # A language whose block does not carry the key degrades to English rather
    # than failing the whole EPUB build (`_label`'s contract). No block is in
    # that state today; the contract is what makes adding the next row safe.
    assert _label(_get_l10n("Swedish"), "toc_start")
    assert _label({}, "toc_start") == _L10N["English"]["toc_start"]


def test_a_spaced_filename_is_percent_encoded(tmp_path: Path) -> None:
    """`get_name()` is the decoded zip path (D-480) but a TOC href is a URI.
    Two of fifteen sampled previews carried a space, and an unencoded entry
    would have added one more RSC-020 to books already full of them."""
    book = _book_with_no_toc()
    book.get_item_with_id("c1").file_name = "Text/001 - Title.xhtml"
    out = tmp_path / "out.epub"
    epub_safe_write(book, out)

    ncx, _nav = _navigation(out)
    assert b"001%20-%20Title.xhtml" in ncx, "space left raw in the synthesised href"


def test_a_book_with_no_documents_at_all_does_not_crash(tmp_path: Path) -> None:
    book = new_book()
    book.set_identifier("x"); book.set_title("T"); book.set_language("en")
    book.add_item(new_ncx()); book.add_item(new_nav())
    book.spine = ["nav"]
    book.toc = []
    epub_safe_write(book, tmp_path / "out.epub")   # nothing to point at; must not raise


# ── the guard's predicate, and what the owned type did to it (D-621, D-626) ─
#
# D-621 widened the guard from `not book.toc` to "nothing reaches navigation":
# a list holding only bare Sections was non-empty, so `if not book.toc` never
# fired for it, and the book was written with <navMap/> anyway — the invalid
# output D-619 exists to prevent. 943 of 43 942 (book, chapter) pairs in the
# reference library pruned to exactly that shape.
#
# The owned type removes the shape, so the guard is `not toc` again. The three
# tests that fed bare Sections through `epub_safe_write` are replaced by one
# that asks the type the same question, plus the untitled-leaf case below —
# which is the half of D-621 that is STILL TRUE and still the reason the two
# counts are not interchangeable.


def test_no_owned_toc_can_reach_the_writer_as_a_dropped_entry(
        tmp_path: Path) -> None:
    """What the three bare-Section tests were really asserting, asked of the
    type instead of the writer.

    Each of them built `book.toc = [TocSection(...), ...]` — an entry ebooklib
    drops in silence — and checked that the guard noticed. `book.toc` cannot
    hold one any more: every owned entry becomes a `Link` or a
    `(Section, [children])` tuple, both of which the writers emit. So the
    guard has nothing left to widen for, and the property to pin is that a
    non-empty owned TOC always produces navigation.
    """
    import zipfile

    from app.epub_backend import navigation_is_empty

    cases = {
        "leaf": [TocLeaf("c1.xhtml", "A", "u1")],
        "childless-heading": [TocHeading("A", "c1.xhtml")],
        "heading-over-leaf": [TocHeading("A", "c1.xhtml",
                                         [TocLeaf("c1.xhtml", "B", "u2")])],
        "heading-no-href": [TocHeading("A", "")],
    }
    for name, toc in cases.items():
        assert not navigation_is_empty(toc), name
        book = _book_with_no_toc(title="Chapter One")
        book.toc = toc
        out = tmp_path / f"{name}.epub"
        epub_safe_write(book, out)
        with zipfile.ZipFile(out) as zf:
            ncx = zf.read(next(n for n in zf.namelist() if n.endswith(".ncx")))
        assert ncx.count(b"<navPoint") >= 1, (
            f"{name} reached the writer as nothing at all")
        assert b"libyx_toc_start" not in ncx, (
            f"the guard fired on {name}, which writes")

    assert navigation_is_empty([]) and navigation_is_empty(None)


def test_a_pruned_section_reaches_the_written_navigation(tmp_path: Path) -> None:
    """The end of the D-620 story, asserted where it is decided: in the file.

    A bare `Section` reached the output in no form — ebooklib's nav and NCX
    writers have no case for one — so a preview of a chapter that IS a
    section's own page shipped without an entry for the chapter it contained,
    after `_collect_toc_items` had counted and the model had been billed for
    its title. `prune_toc_to_href` now converts it (D-623), and this asserts
    the conversion all the way through the writer rather than at the pruner.
    """
    import zipfile

    from app.epub import prune_toc_to_href
    from app.epub_backend import (
        TocLink, TocSection, new_book, new_document, new_nav, new_ncx)

    book = new_book()
    book.set_identifier("pruned-section")
    book.set_title("A Book in Parts")
    book.set_language("en")
    part = new_document(uid="part1", file_name="part1.xhtml",
                        title="Part One", lang="en")
    part.set_content(b"<html><body><h1>Part One</h1></body></html>")
    chapter = new_document(uid="ch1", file_name="ch1.xhtml",
                           title="One", lang="en")
    chapter.set_content(b"<html><body><p>Text</p></body></html>")
    for item in (part, chapter):
        book.add_item(item)
    book.add_item(new_ncx())
    book.add_item(new_nav())
    book.toc = [(TocSection("Part One", "part1.xhtml"),
                 [TocLink("ch1.xhtml", "One", "ch1")])]

    # The preview: spine and TOC both pruned to the part's own page.
    book.spine = [part]
    book.toc = prune_toc_to_href(book.toc, "part1.xhtml")

    out = tmp_path / "preview.epub"
    epub_safe_write(book, out)

    with zipfile.ZipFile(out) as z:
        ncx = next(n for n in z.namelist() if n.endswith(".ncx"))
        nav = next(n for n in z.namelist() if n.endswith("nav.xhtml"))
        ncx_bytes = z.read(ncx)
        nav_bytes = z.read(nav)

    assert b"Part One" in ncx_bytes, (
        "the entry never reached the NCX — a bare Section is written by nobody")
    assert b"Part One" in nav_bytes, "the entry never reached the nav document"
    assert b"part1.xhtml" in ncx_bytes
    assert b"<navMap/>" not in ncx_bytes and b"<navMap />" not in ncx_bytes
    assert b"libyx_toc_start" not in ncx_bytes, (
        "the D-619 guard must stand down: this book has a real entry of its "
        "own, so no synthesised one belongs in the file")
