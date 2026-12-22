"""The EPUB backend, measured against the contract rather than claimed.

Written while `app/epub_libyx.py` was the *second* backend, selectable beside
ebooklib and off by default (D-647), and kept as the record of what each
named gap cost when it was open: every one of them was silent. Since D-671 it
is the only backend, and the switch these tests once guarded is gone — what
remains is what the backend does to a book.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app.epub_backend import (
    TocHeading, TocLeaf, is_nav, is_ncx, new_book,
    new_document, new_nav, new_ncx, new_resource, read_book, write_book,
)
from app.epub_libyx import LibyxBook, LibyxEpubError

REPO = Path(__file__).resolve().parents[1]


def a_book(tmp_path: Path) -> Path:
    """A real EPUB, written by the backend itself."""
    book = new_book()
    book.set_identifier("urn:isbn:9780000000001")
    book.set_title("Tiny"); book.set_language("en")
    one = new_document(uid="ch1", file_name="ch1.xhtml", title="One", lang="en")
    one.set_content(b"<html><body><p>First chapter.</p></body></html>")
    two = new_document(uid="ch2", file_name="ch2.xhtml", title="Two", lang="en")
    two.set_content(b"<html><body><p>Second chapter.</p></body></html>")
    book.add_item(one); book.add_item(two)
    book.add_item(new_resource(uid="css", file_name="s.css",
                               media_type="text/css", content=b"p{margin:0}"))
    book.add_item(new_ncx()); book.add_item(new_nav())
    book.toc = [TocHeading("Part One", "", [TocLeaf("ch1.xhtml", "One", "ch1")]),
                TocLeaf("ch2.xhtml", "Two", "ch2")]
    book.spine = ["nav", one, two]
    out = tmp_path / "source.epub"
    write_book(book, out)
    return out


def _open_fds() -> int | None:
    fd_dir = Path("/dev/fd")
    return len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None


def test_a_read_book_holds_no_handle_on_its_file(tmp_path):
    """An open handle is a lock on Windows, and a book lives a long time.

    The 0.4.2 tag failed 15 tests on the Windows CI gate: writing a book back
    over the path it was read from was "Access is denied", and removing it was
    "used by another process" — the proof pass, the post-normalize finalise and
    a composed article all do one or the other. macOS allows both, so the
    descriptor count is the part of this test that can fail here; the replace
    and the unlink are the part that fails on Windows.
    """
    source = a_book(tmp_path)
    before = _open_fds()
    book = read_book(source, ignore_ncx=False)
    if before is not None:
        assert _open_fds() == before, "reading a book left a file open"
    write_book(book, source)  # back over its own path, book still alive
    assert read_book(source, ignore_ncx=False).title == "Tiny"
    source.unlink()
    assert book.title == "Tiny"


# ── 2. what it meets today ──────────────────────────────────────────────────


def test_it_reads_a_book_and_owns_the_table_of_contents(tmp_path):
    source = a_book(tmp_path)
    book = read_book(source, ignore_ncx=True)
    assert isinstance(book, LibyxBook)
    assert isinstance(book.toc, list) and book.toc
    assert all(isinstance(e, (TocLeaf, TocHeading)) for e in book.toc), book.toc
    heads = [e for e in book.toc if isinstance(e, TocHeading)]
    assert [h.title for h in heads] == ["Part One"]
    assert [c.title for c in heads[0].children] == ["One"]


def test_it_finds_the_identifier_the_book_declares(tmp_path):
    source = a_book(tmp_path)
    book = read_book(source, ignore_ncx=True)
    assert book.uid == "urn:isbn:9780000000001"


def test_its_predicates_agree_with_the_adapter_s(tmp_path):
    source = a_book(tmp_path)
    book = read_book(source, ignore_ncx=True)
    items = list(book.get_items())
    assert sum(1 for i in items if is_ncx(i)) == 1
    assert sum(1 for i in items if is_nav(i)) == 1


def test_a_round_trip_copies_every_untouched_entry_byte_for_byte(tmp_path):
    """A round trip that changes nothing changes nothing.

    It used to change the OPF, because the fixture was written by the other
    backend and this one re-serialised its `<metadata>`; with one backend the
    source is already in its own shape, and the pass-through leaves every
    entry alone — which is the stronger property, and the one D-655 measured
    over the corpus (1 003 of 1 003, 0 books whose `<package version>` moved).

    The navigation documents are rebuilt from `book.toc` **only when the table
    of contents actually changed**, compared as a table of contents rather than
    as bytes. Rewriting them unconditionally cost 702 broken fragment
    identifiers across 15 corpus books: chapters link back to
    `toc.xhtml#toc-prologue`, and a list rebuilt from the owned entries has
    nowhere to keep the publisher's ids.

    Every chapter, stylesheet and image comes out byte-for-byte — the property
    that makes a comparison against the other backend readable at all.
    """
    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    write_book(read_book(source, ignore_ncx=True), out)
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(out) as b:
        assert b.namelist()[0] == "mimetype"
        assert b.infolist()[0].compress_type == zipfile.ZIP_STORED
        assert a.namelist() == b.namelist()
        moved = {n for n in a.namelist() if a.read(n) != b.read(n)}
    assert moved == set(), moved


def test_it_pins_the_archive_clock_the_same_way(tmp_path):
    """Contract C-7 is carried over, not reinvented: the same book gets the
    same stamp whichever backend wrote it."""
    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    write_book(read_book(source, ignore_ncx=True), out)

    def stamps(p):
        with zipfile.ZipFile(p) as zf:
            return {i.date_time for i in zf.infolist()}

    assert len(stamps(out)) == 1
    assert stamps(out) == stamps(source)


# ── 3. the gaps, asserted rather than skipped ───────────────────────────────


def test_gap_1_is_closed_and_a_foreign_book_is_still_refused(tmp_path):
    """Named gap 1, **closed by D-663** — and the guard it leaves behind.

    `new_book()` returns this backend's own book now, so the old assertion
    (that writing one raises) is gone: it asserted the gap, and the gap is
    shut. What must survive is the narrower refusal it was standing in for —
    an object that is not this backend's book cannot be written by it,
    because its bytes and its tree are not ours to serialise.
    """
    from app.epub_libyx import LibyxBook

    assert isinstance(new_book(), LibyxBook)
    # A genuinely foreign object, whichever backend is selected.
    with pytest.raises(LibyxEpubError, match="named gap 1"):
        write_book(object(), tmp_path / "x.epub")


def test_the_navigation_is_regenerated_from_the_owned_toc(tmp_path):
    """Named gap 2, closed by D-649. Both documents follow `book.toc`."""
    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    book = read_book(source, ignore_ncx=True)
    book.toc = [TocLeaf("ch1.xhtml", "A wholly different title", "ch1")]
    write_book(book, out)
    with zipfile.ZipFile(out) as zf:
        nav = next(zf.read(n) for n in zf.namelist() if n.endswith("nav.xhtml"))
        ncx = next(zf.read(n) for n in zf.namelist() if n.endswith(".ncx"))
    assert b"A wholly different title" in nav
    assert b"A wholly different title" in ncx
    assert b"Part One" not in nav and b"Part One" not in ncx


def test_a_declared_id_survives_the_round_trip(tmp_path):
    """A leaf that arrived with an id keeps it; only a leaf without one gets a
    minted one, and the shape matches what the wrapper mints (contract W-5)."""
    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    book = read_book(source, ignore_ncx=True)
    book.toc = [TocLeaf("ch1.xhtml", "One", "kept-id"),
                TocLeaf("ch2.xhtml", "Two", None)]
    write_book(book, out)
    with zipfile.ZipFile(out) as zf:
        ncx = next(zf.read(n) for n in zf.namelist() if n.endswith(".ncx")).decode()
    assert 'id="kept-id"' in ncx
    assert 'id="toc_ch2_2"' in ncx, ncx


def test_the_package_version_is_not_touched(tmp_path):
    """An EPUB 2 must not come out claiming to be an EPUB 3. That rewrite is
    one of the defects the replacement exists to stop reproducing, and the
    cheapest way not to reproduce it is to never write the attribute."""
    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    book = read_book(source, ignore_ncx=True)
    book.opf.set("version", "2.0")          # pretend the source is EPUB 2
    write_book(book, out)
    again = read_book(out, ignore_ncx=True)
    assert again.version == "2.0"


def test_the_rest_of_the_nav_document_is_left_alone(tmp_path):
    """Only the toc `<nav>`'s `<ol>` is replaced. A landmarks nav, a page list
    and the document's own head are the publisher's, not the writer's."""
    source = a_book(tmp_path)
    with zipfile.ZipFile(source) as zf:
        name = next(n for n in zf.namelist() if n.endswith("nav.xhtml"))
        original = zf.read(name).decode()
    injected = original.replace(
        "</body>",
        '<nav epub:type="landmarks"><ol><li>'
        '<a epub:type="bodymatter" href="ch1.xhtml">Start</a></li></ol></nav>'
        "</body>")
    patched = tmp_path / "patched.epub"
    with zipfile.ZipFile(source) as zin, zipfile.ZipFile(patched, "w") as zout:
        for info in zin.infolist():
            data = injected.encode() if info.filename == name else zin.read(info.filename)
            zout.writestr(info.filename, data)

    out = tmp_path / "out.epub"
    book = read_book(patched, ignore_ncx=True)
    book.toc = [TocLeaf("ch2.xhtml", "Only this one", "ch2")]
    write_book(book, out)
    with zipfile.ZipFile(out) as zf:
        nav = zf.read(name).decode()
    assert 'epub:type="landmarks"' in nav
    assert ">Start</a>" in nav
    assert "Only this one" in nav


def test_the_navigation_is_read_as_utf8_not_latin1(tmp_path):
    """`1\xa0\xa0A Feline Feeding` must not come back as `1Â\xa0Â\xa0A Feline…`.

    lxml's HTML parser falls back to Latin-1 when a document gives it nothing
    to sniff, and one corpus book's nav does exactly that: **no XML
    declaration**, and its charset declared on `http-equiv="default-style"`
    rather than `Content-Type`. Read that way every non-ASCII character in the
    table of contents came back mojibake, and the writer then put the mojibake
    in the delivered file — plus 83 broken fragment identifiers, because a
    corrupted title made the rewrite fire at all.

    The fixture reproduces that shape exactly; with the XML declaration present
    lxml gets it right and the test would prove nothing.
    """
    source = a_book(tmp_path)
    title = "1\u00a0\u00a0A Feline Feeding"
    with zipfile.ZipFile(source) as zf:
        name = next(n for n in zf.namelist() if n.endswith("nav.xhtml"))
        nav = zf.read(name).decode("utf-8").replace(">One<", f">{title}<")
    nav = nav.replace("<?xml version='1.0' encoding='utf-8'?>\n", "")
    nav = nav.replace(
        "<head>",
        '<head><meta content="text/html; charset=UTF-8" '
        'http-equiv="default-style"/>', 1)
    patched = tmp_path / "patched.epub"
    with zipfile.ZipFile(source) as zin, zipfile.ZipFile(patched, "w") as zout:
        for info in zin.infolist():
            data = nav.encode("utf-8") if info.filename == name else zin.read(info.filename)
            zout.writestr(info.filename, data)

    book = read_book(patched, ignore_ncx=True)
    titles = []

    def walk(entries):
        for entry in entries:
            titles.append(entry.title)
            walk(getattr(entry, "children", None) or [])

    walk(book.toc)
    assert title in titles, titles
    assert not any("\u00c2" in (t or "") for t in titles), titles


def test_an_unchanged_table_of_contents_leaves_the_publisher_s_markup_alone(tmp_path):
    """The ids a publisher puts on the TOC's own list are load-bearing: chapters
    link back to `toc.xhtml#toc-prologue`. Rebuilding the list unconditionally
    dropped them — 702 broken fragments across 15 corpus books."""
    source = a_book(tmp_path)
    with zipfile.ZipFile(source) as zf:
        name = next(n for n in zf.namelist() if n.endswith("nav.xhtml"))
        nav = zf.read(name).decode("utf-8").replace("<li>", '<li id="toc-one">', 1)
    patched = tmp_path / "ids.epub"
    with zipfile.ZipFile(source) as zin, zipfile.ZipFile(patched, "w") as zout:
        for info in zin.infolist():
            data = nav.encode("utf-8") if info.filename == name else zin.read(info.filename)
            zout.writestr(info.filename, data)

    out = tmp_path / "out.epub"
    write_book(read_book(patched, ignore_ncx=True), out)
    with zipfile.ZipFile(out) as zf:
        assert b'id="toc-one"' in zf.read(name)


# ── the production wrapper can use it (D-653) ───────────────────────────────


def test_the_metadata_element_is_untouched_when_nothing_changed(tmp_path):
    """A pass-through write must not reserialise `<metadata>`.

    The dict the wrapper mutates is built from the OPF on read and written back
    only when it differs from what was read — the same rule the navigation
    documents follow. Without it every book's metadata would be rebuilt from a
    projection, which is how prefixes, comments and ordering get lost.
    """
    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    book = read_book(source, ignore_ncx=True)
    assert not book.metadata_changed()
    write_book(book, out)
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(out) as b:
        name = next(n for n in a.namelist() if n.endswith(".opf"))
        assert b"<metadata" in a.read(name)
        # the OPF is re-serialised from its tree, so compare the element's own
        # text rather than the file's bytes
        import re
        pick = re.compile(rb"<metadata.*?</metadata>", re.S)
        assert pick.search(a.read(name)).group(0) == pick.search(b.read(name)).group(0)


def test_a_changed_metadata_dict_reaches_the_file(tmp_path):
    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    book = read_book(source, ignore_ncx=True)
    book.add_metadata("DC", "contributor", "Libyx", {"id": "trn"})
    assert book.metadata_changed()
    write_book(book, out)
    with zipfile.ZipFile(out) as zf:
        opf = zf.read(next(n for n in zf.namelist() if n.endswith(".opf")))
    assert b"Libyx" in opf and b'id="trn"' in opf


def test_language_is_settable_and_does_not_write_the_element_twice(tmp_path):
    """`apply_translation_metadata` assigns `book.language` AND replaces the
    `dc:language` row in the dict. If the setter wrote the element too, the
    target language would land in the file twice."""
    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    book = read_book(source, ignore_ncx=True)
    book.language = "sv"
    book.metadata.setdefault(
        "http://purl.org/dc/elements/1.1/", {})["language"] = [("sv", {})]
    write_book(book, out)
    with zipfile.ZipFile(out) as zf:
        opf = zf.read(next(n for n in zf.namelist() if n.endswith(".opf")))
    assert opf.count(b"<dc:language") == 1, opf


def test_the_production_write_path_runs_on_this_backend(tmp_path):
    """`app.epub.epub_safe_write` end to end — the pair a translation uses.

    This is what named gap 2 was: the wrapper calls an API the backend did not
    have (`metadata`, `language`, `set_direction`, `add_metadata`), so the
    replacement could write a pass-through and not a translation.
    """
    from app.epub import epub_safe_write, safe_read_epub

    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    epub_safe_write(safe_read_epub(source), out, target_language="Swedish")
    with zipfile.ZipFile(out) as zf:
        opf = zf.read(next(n for n in zf.namelist() if n.endswith(".opf")))
    assert b">sv<" in opf, opf
    assert b"dcterms:modified" in opf


def test_the_sidecar_says_which_backend_at_startup():
    """A bug report about a delivered file needs the backend's name in it.

    Deliberately not in the delivered book, so the log is the only trace.
    `cli/sidecar.py` logs it beside the other two "say once, at startup"
    lines. One backend now (D-671), and the line stays: logs from before say
    `ebooklib` in the same place, and a bug report has to be datable.
    """
    source = (REPO / "cli" / "sidecar.py").read_text(encoding="utf-8")
    assert "from app.epub_backend import backend_name" in source, (
        "the sidecar no longer reports which EPUB backend is in force")
    assert 'logger.info("EPUB backend: %s", backend_name())' in source


def test_set_content_reaches_the_delivered_file(tmp_path):
    """A chapter written into a book must be the chapter in the file.

    **This is the whole write path of a translation.** `app.rebuild` lays each
    translated chapter over the source with `item.set_content(bytes)` and then
    calls `epub_safe_write`; if those bytes do not reach the archive, the
    delivered book is the publisher's original with new navigation and new
    metadata, and nothing anywhere says so.

    It went unseen because every corpus measurement so far wrote an
    **unchanged** book — 1 003 of 1 003 written, 0 version changes — and a
    writer that ignores content is indistinguishable from a correct one until
    something changes the content.

    Was a **strict xfail** from D-655 until D-657 closed the gap. It is a hard
    assertion now, and it is the one test in this file that would have caught
    the defect on the day it was written.
    """
    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    book = read_book(source, ignore_ncx=True)
    first = next(iter(documents_of(book)))
    first.set_content(b"<html><body><p>MARKER-set-content</p></body></html>")
    write_book(book, out)
    with zipfile.ZipFile(out) as zf:
        found = any(b"MARKER-set-content" in zf.read(n) for n in zf.namelist())
    assert found, (
        "the replacement discarded a chapter set with set_content — the "
        "delivered book carries the source text instead")


def documents_of(book):
    from app.epub_backend import documents
    return list(documents(book))


#: Nothing. The replacement satisfies the adapter's written surface as of
#: D-657, and this list stays empty: it is the shape of the assertion below,
#: kept as a name so a future gap has somewhere to be declared and argued for
#: rather than quietly tolerated.
BOOK_GAP: list[str] = []
RESOURCE_GAP: list[str] = []
DOCUMENT_GAP: list[str] = []


def _protocol_members(proto):
    return list(getattr(proto, "__annotations__", {})) + [
        n for n in dir(proto)
        if not n.startswith("_") and callable(getattr(proto, n, None))]


def test_the_replacement_is_measured_against_the_written_surface(tmp_path):
    """The Protocols are checked against this backend's real objects.

    While two backends existed `tests/test_epub_backend.py` checked the
    Protocols against the other one only. Nothing checked this backend
    against the same surface, and that is the structural reason three separate holes
    (`add_item`, `guide`, `Resource.content`) reached a delivered book before
    anyone looked: every one of them is read through `getattr(…, default)` or
    inside a best-effort `except`, so an absent member is not an error, it is
    a quieter answer.

    D-655 for what each hole cost. **It was a recording test until D-657 and
    is a gate now** — the lists above are empty and the assertion is
    conformance. It was deliberately not made a gate on the day the gaps were
    found: a permanently red step in `npm run verify` is a step people learn
    to read past, and the discipline that caught this is the only reason it
    was caught.
    """
    from app.epub_backend import Book, Document, Resource, documents

    source = a_book(tmp_path)
    book = read_book(source, ignore_ncx=True)
    item = next(iter(documents(book)))

    assert sorted(n for n in _protocol_members(Book)
                  if not hasattr(book, n)) == BOOK_GAP
    assert sorted(n for n in _protocol_members(Resource)
                  if not hasattr(item, n)) == RESOURCE_GAP
    assert sorted(n for n in _protocol_members(Document)
                  if not hasattr(item, n)) == DOCUMENT_GAP


def test_add_item_reaches_the_manifest_the_spine_and_the_archive(tmp_path):
    """A page added to a book that was read must be in the delivered file.

    The colophon, the translation notes and the bilingual stylesheet are all
    added this way, and all three are best-effort — so before D-657, when
    `add_item` did not exist, the failure was a `logger.warning` and the book
    simply lacked the page. 39 of 39 books lost their colophon that way.

    Three places have to agree, which is why they are asserted together: the
    OPF manifest (or no reader knows the file exists), the spine (or it is not
    in the reading order), and the archive itself (or the manifest points at
    nothing).
    """
    from app.epub_backend import new_document

    source = a_book(tmp_path)
    out = tmp_path / "out.epub"
    book = read_book(source, ignore_ncx=True)
    added = new_document(uid="extra", file_name="extra.xhtml",
                         title="Extra", lang="sv")
    added.set_content(b"<html><body><p>ADDED-PAGE</p></body></html>")
    book.add_item(added)
    book.spine = list(book.spine) + [("extra", "yes")]
    write_book(book, out)

    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        opf = zf.read(next(n for n in names if n.endswith(".opf"))).decode()
        assert any(b"ADDED-PAGE" in zf.read(n) for n in names), "not in the archive"
    assert 'href="extra.xhtml"' in opf, "not in the manifest"
    assert 'idref="extra"' in opf, "not in the reading order"


def test_the_guide_survives_so_landmarks_do(tmp_path):
    """`book.guide` exists, because its absence was silent and cost money.

    `app.epub._read_opf_guide` reads it as `getattr(book, "guide", None) or []`
    — the shape of standing rule 4 — so a backend without the attribute
    answers "no guide" instead of raising, and 814 of 1 000 books lost their
    landmarks entirely (D-655). Landmarks decide what is carried over
    untranslated rather than paid for as prose.
    """
    from app.epub import _read_opf_guide

    source = a_book(tmp_path)
    book = read_book(source, ignore_ncx=True)
    assert isinstance(book.guide, list)
    # The wrapper must be able to read it without a getattr default.
    assert isinstance(_read_opf_guide(book), dict)


def test_items_are_the_same_objects_across_calls(tmp_path):
    """`get_items()` returns the book's items, not fresh copies of them.

    The deeper half of D-655: `get_items` built a new `LibyxItem` from the OPF
    on every call, so `item.set_content(…)` wrote to an object the next call
    threw away. Every mutating caller in the pipeline holds an item across
    calls, so identity is a requirement and not a detail.
    """
    source = a_book(tmp_path)
    book = read_book(source, ignore_ncx=True)
    first = list(book.get_items())[0]
    assert list(book.get_items())[0] is first
    assert book.get_item_with_id(first.get_id()) is first


def test_metadata_comments_survive_the_rewrite(tmp_path):
    """A comment inside `<metadata>` is not deleted by the rewrite.

    Measured at 16 comments in 9 books of the corpus before D-657. They are
    carried across rather than round-tripped, so they land at the top of the
    rebuilt element instead of where the publisher had them — the trade is
    stated in `_write_metadata` and is deliberate.
    """
    from app.epub_libyx import _write_metadata
    from lxml import etree

    opf = etree.fromstring(
        b'<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        b'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        b'<!-- publisher note --><dc:title>T</dc:title></metadata></package>')
    _write_metadata(opf, {"http://purl.org/dc/elements/1.1/":
                          {"title": [("T2", {})]}})
    assert b"publisher note" in etree.tostring(opf)


def test_the_modification_stamp_is_written_in_the_source_version(tmp_path):
    """`dcterms:modified` in OPF 2's spelling on an EPUB 2, EPUB 3's on a 3.

    OPF 2.0.1 has no `property` attribute; writing EPUB 3's form into an
    EPUB 2 package is invalid and epubcheck said so in **57 of 85** replayed
    books, every one of them ours — none of those sources carried the element
    before Libyx wrote it (D-658).

    It hid behind the other backend rewriting `<package version>` to `3.0`,
    which made its EPUB 3 metadata valid in the EPUB 3 it had just invented.
    """
    from datetime import datetime, timezone
    from lxml import etree
    from app.epub_libyx import _set_modified

    class FakeBook:
        def __init__(self, version):
            self.version = version
            self.opf = etree.fromstring(
                b'<package xmlns="http://www.idpf.org/2007/opf">'
                b'<metadata/></package>')

    two = FakeBook("2.0")
    _set_modified(two, datetime(2020, 1, 2, 3, 4, 5, tzinfo=timezone.utc))
    xml2 = etree.tostring(two.opf)
    assert b'name="dcterms:modified"' in xml2 and b'content=' in xml2
    assert b"property=" not in xml2

    three = FakeBook("3.0")
    _set_modified(three, datetime(2020, 1, 2, 3, 4, 5, tzinfo=timezone.utc))
    assert b'property="dcterms:modified"' in etree.tostring(three.opf)


def test_an_injected_page_takes_the_source_book_s_doctype():
    """Every page Libyx adds is written in the version the source declares.

    The colophon and the afterword were authored as EPUB 3 and shipped into
    whatever the publisher had. `HTM-004` in 30 of 85 books until D-658.
    """
    from app.epub import fit_injected_page

    class FakeBook:
        def __init__(self, version):
            self.version = version

    page = '<?xml version="1.0"?>\n<!DOCTYPE html>\n<html/>'
    assert "XHTML 1.1" in fit_injected_page(page, FakeBook("2.0"))
    assert fit_injected_page(page, FakeBook("3.0")) == page
    # A book built from nothing has no version to preserve, and is EPUB 3.
    assert fit_injected_page(page, FakeBook("")) == page


def test_a_skipped_document_is_announced(caplog):
    """A step that cannot parse a document says so, once per book per step.

    Repairing the publisher's markup is declined, so the content passes
    through — but a skip nobody hears is how one book of 85 shipped its
    markdown emphasis as literal asterisks with nothing in the log (D-658).
    """
    import logging
    from app.epub import log_skipped_documents

    with caplog.at_level(logging.WARNING, logger="app.epub"):
        log_skipped_documents("asterisk normalisation", "book.epub",
                              ["a.xhtml", "b.xhtml", "c.xhtml", "d.xhtml"])
        log_skipped_documents("quote typography", "book.epub", [])

    assert len(caplog.records) == 1, "one line per book per step, and none for zero"
    message = caplog.records[0].getMessage()
    assert "asterisk normalisation" in message and "4 document(s)" in message
    assert "not repaired" in message


def test_a_book_built_from_nothing_is_written_and_is_valid(tmp_path):
    """Gap 1: `new_book()` on the replacement, all the way to a file.

    The two PDF builders and the fixtures construct a book rather than reading
    one, and until D-663 `new_book`, `new_ncx` and `new_nav` returned ebooklib
    objects whatever the switch said — so the replacement could deliver a book
    it had read and not one it had built.

    **Two consequences are stated rather than left implied**, because three
    design consequences in this workstream existed unwritten and each cost a
    stop: a document built from nothing has no publisher version to preserve,
    so it is EPUB 3 and D-658's rule resolves to EPUB 3 for everything it
    emits; and it has no inherited `playOrder` or entry ids, so D-652's
    regenerate branch always applies.
    """
    from app.epub_backend import new_ncx, new_nav
    from app.epub import epub_safe_write

    out = tmp_path / "built.epub"
    book = read_book  # noqa: F841 — keep the import used above honest
    from app.epub_backend import new_book
    b = new_book()
    b.set_identifier("urn:libyx:built-1")
    b.set_title("Built"); b.set_language("sv"); b.add_author("A. Writer")
    doc = new_document(uid="ch1", file_name="ch1.xhtml", title="One", lang="sv")
    doc.set_content(b'<html xmlns="http://www.w3.org/1999/xhtml"><head>'
                    b"<title>One</title></head><body><p>Hej.</p></body></html>")
    b.add_item(doc); b.add_item(new_ncx()); b.add_item(new_nav())
    b.toc = [TocLeaf("ch1.xhtml", "One", "ch1")]
    b.spine = ["nav", doc]
    epub_safe_write(b, out, page_list=False)

    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        opf = zf.read(next(n for n in names if n.endswith(".opf"))).decode()
    assert names[0] == "mimetype", "mimetype first, stored"
    assert "META-INF/container.xml" in names
    assert 'version="3.0"' in opf, "built from nothing means EPUB 3"
    assert 'toc="ncx"' in opf, "an EPUB with an NCX must name it on the spine"
    assert 'idref="ch1"' in opf and 'idref="nav"' in opf


def test_add_item_mints_an_id_when_the_caller_gives_none(tmp_path):
    """The PDF builders call `new_document(title=…, file_name=…)` and no uid.

    ebooklib mints one inside `add_item`; without the same, the manifest gets
    `id=""`, no spine `itemref` can name the item, and every nav and NCX entry
    pointing at it becomes "a reference to a resource that is not a spine
    item" — 15 epubcheck errors across 5 PDF-built books, against 0 from the
    other backend (D-663).
    """
    from app.epub_backend import new_book

    b = new_book()
    first = new_document(file_name="book.xhtml", title="T", lang="sv")
    second = new_document(file_name="book.xhtml", title="T2", lang="sv")
    b.add_item(first); b.add_item(second)
    assert first.get_id() == "book"
    assert second.get_id() == "book_2", "a collision gets a suffix"
