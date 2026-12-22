"""The adapter is the only seam to the EPUB backend (D-615, D-671).

Three things are pinned here and nowhere else:

1. Nothing imports ebooklib. It was the backend until D-671 and the reason
   the seam exists; the licence (AGPL-3.0) is why it may not come back
   through a probe, a fixture or a "temporary" import.
2. The `Book` / `Document` / `Resource` Protocols describe what the backend
   returns. No type checker runs in CI, so the claim is verified here against
   real objects, constructed and read.
3. `book.toc` is a list of owned entries whatever a caller hands in — the
   shapes the previous backend produced (a bare node for an empty navMap, a
   `(heading, [children])` tuple, a content document sitting in the list) all
   normalise, and none of them loses a destination on the way.

The gate the backend has to pass is `tests/test_epub_backend_contract.py`,
which imports only `app.epub_backend` and asserts nothing about the
implementation. `docs/EPUB_BACKEND_CONTRACT.md` is the prose for both.
"""
from __future__ import annotations

import subprocess

import pytest
from pathlib import Path

from app.epub_backend import (
    Book, Document, Resource, TocHeading, TocLeaf, TocLink, TocSection,
    documents, is_document,
    is_nav, is_ncx, is_toc_link, is_toc_section, new_book, new_document,
    new_nav, new_ncx, new_resource, read_book, write_book,
)

REPO = Path(__file__).resolve().parents[1]
DAISY = "http://www.daisy.org/z3986/2005/ncx/"


# ── 1. nobody imports the old library ───────────────────────────────────────


def test_nothing_imports_ebooklib():
    """Grepped rather than tried: an import that fails at runtime would fail
    only where it runs, and a probe under `scripts/diag/` runs nowhere in
    `npm run verify`."""
    out = sorted(subprocess.run(
        ["grep", "-rlE", r"^\s*(from ebooklib(\.\w+)? import|import ebooklib\b)",
         "--include=*.py", "app", "cli", "scripts", "tests"],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8",
    ).stdout.split())
    assert out == [], (
        f"ebooklib is imported again: {out} — it is AGPL-3.0 and was removed "
        "in D-671; go through app.epub_backend"
    )


def test_ebooklib_is_not_a_dependency():
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "ebooklib" not in text.lower(), "ebooklib is back in pyproject.toml"
    spec = (REPO / "libyx-sidecar.spec").read_text(encoding="utf-8")
    assert "ebooklib" not in spec.lower(), "ebooklib is back in the PyInstaller spec"


# ── 2. the Protocols hold for real objects ──────────────────────────────────


def _tiny_book(tmp_path: Path):
    book = new_book()
    book.set_identifier("tiny"); book.set_title("Tiny"); book.set_language("en")
    ch = new_document(uid="ch1", file_name="ch1.xhtml", title="One", lang="en")
    ch.set_content(b"<html><body><p>Hello.</p></body></html>")
    css = new_resource(uid="css", file_name="s.css", media_type="text/css", content=b"p{}")
    book.add_item(ch); book.add_item(css); book.add_item(new_ncx()); book.add_item(new_nav())
    book.toc = [TocLeaf("ch1.xhtml", "One", "ch1")]
    book.spine = ["nav", ch]
    out = tmp_path / "tiny.epub"
    write_book(book, out)
    return book, out


def test_constructed_objects_satisfy_the_protocols(tmp_path):
    book, _ = _tiny_book(tmp_path)
    assert isinstance(book, Book)
    docs = list(documents(book))
    assert docs and all(isinstance(d, Document) for d in docs)
    assert all(isinstance(d, Resource) for d in docs)
    css = book.get_item_with_href("s.css")
    assert isinstance(css, Resource)


def test_read_objects_satisfy_the_protocols_and_predicates(tmp_path):
    _, out = _tiny_book(tmp_path)
    book = read_book(out, ignore_ncx=True)
    assert isinstance(book, Book)
    items = list(book.get_items())
    assert all(isinstance(i, Resource) for i in items)
    docs = list(documents(book))
    assert docs and all(isinstance(d, Document) and is_document(d) for d in docs)
    assert sum(is_nav(i) for i in items) == 1
    assert sum(is_ncx(i) for i in items) == 1
    assert not any(is_nav(i) for i in items if not is_document(i))
    (leaf,) = book.toc
    assert isinstance(leaf, TocLeaf) and not isinstance(leaf, TocHeading)
    # The predicates describe the owned types, under both spellings.
    assert is_toc_link(TocLink("a.xhtml", "A", "u"))
    assert is_toc_section(TocSection("Part", "")) and not is_toc_link(TocSection("Part", ""))


# ── 3. the container is a list, whatever the file holds (D-618) ─────────────
#
# The previous backend's NCX parser built its result by recursion and returned
# a bare node for a navPoint with no children; a `<navMap>` with no navPoints
# hit that base case for the map itself, so `book.toc` came back as a single
# `Link('', '', '')` rather than `[]` — 53 of the 1 003 reference books. Four
# call sites iterate the container directly and die on it. The backend of our
# own returns a list; the seam's `_entry_list` still normalises the bare node
# because callers and tests may build one.


def _epub2_with_navmap(nav_points: str) -> bytes:
    """A minimal EPUB 2 whose NCX navMap holds exactly `nav_points`.

    Hand-built for the same reason `test_ncx_toc_survives_spine_without_toc.py`
    builds its own: `tests/fixtures/build_epub.py` always emits a nav document,
    so it cannot produce a book whose only navigation is an NCX.
    """
    import io
    import zipfile

    ncx = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
        "<head/><docTitle><text>T</text></docTitle>"
        f"<navMap>{nav_points}</navMap></ncx>"
    )
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" '
        'unique-identifier="i"><metadata '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="i">u</dc:identifier><dc:title>T</dc:title>'
        "<dc:language>en</dc:language></metadata><manifest>"
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
        '<item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>'
        '</manifest><spine toc="ncx"><itemref idref="c1"/></spine></package>'
    )
    container = (
        '<?xml version="1.0"?><container version="1.0" '
        'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
        '<rootfile full-path="OEBPS/content.opf" '
        'media-type="application/oebps-package+xml"/></rootfiles></container>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip",
                    compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/toc.ncx", ncx)
        zf.writestr("OEBPS/c1.xhtml",
                    '<?xml version="1.0" encoding="utf-8"?>'
                    '<html xmlns="http://www.w3.org/1999/xhtml"><head>'
                    "<title>C</title></head><body><p>x</p></body></html>")
    return buf.getvalue()


def test_an_empty_navmap_reads_as_an_empty_list_not_a_bare_link(tmp_path: Path):
    src = tmp_path / "empty.epub"
    src.write_bytes(_epub2_with_navmap(""))

    book = read_book(src, ignore_ncx=True)

    assert isinstance(book.toc, list), (
        f"the container is {type(book.toc).__name__} — four call sites iterate "
        "it directly and raise TypeError on a bare node; see D-618"
    )
    assert book.toc == []


def test_a_populated_navmap_is_untouched(tmp_path: Path):
    src = tmp_path / "full.epub"
    src.write_bytes(_epub2_with_navmap(
        '<navPoint id="a"><navLabel><text>One</text></navLabel>'
        '<content src="c1.xhtml"/></navPoint>'))

    book = read_book(src, ignore_ncx=True)

    assert isinstance(book.toc, list) and len(book.toc) == 1
    assert isinstance(book.toc[0], TocLeaf) and book.toc[0].title == "One"


def test_a_content_document_in_the_toc_converts_to_a_leaf():
    """A THIRD entry shape that Libyx never produces, kept readable.

    The previous backend's writers had a case for a content document sitting
    directly in `book.toc`: destination from `file_name` rather than `href`,
    navPoint id from `get_id()` rather than `uid`. `ensure_toc_uids` used to
    skip it via a `hasattr(item, "uid")` probe, so it reached those writers
    intact. The owned type has two shapes, not three, so the conversion has to
    carry the document's destination across — a leaf built from `href` alone
    would silently point at nothing. Worth pinning because nothing in the
    pipeline exercises it: the only producer of this shape was a test.
    """
    from app.epub_backend import from_backend

    doc = new_document(uid="c1", file_name="text/c1.xhtml", title="One")
    (leaf,) = from_backend([doc])
    assert leaf == TocLeaf("text/c1.xhtml", "One", "c1")


def test_a_bare_node_with_a_destination_is_kept():
    """No reference book produces one — all 53 are empty in href and title —
    but a `<navMap>` carrying a label and no navPoints reaches the same base
    case with a real target, and a named destination is not ours to drop."""
    from app.epub_backend import _entry_list

    link = TocLink("ch1.xhtml", "One", "u1")
    assert _entry_list(link) == [link]
    assert _entry_list(TocLink("", "Named", "")) != []
    assert _entry_list(TocLink("", "", "")) == []
    assert _entry_list(None) == []


def test_a_list_container_is_the_same_object():
    """Every walker mutates entries in place through `book.toc`; rebuilding the
    list on each read would be a silent copy, not a normalisation."""
    from app.epub_backend import _entry_list

    entries = [TocLink("a.xhtml", "A", "a")]
    assert _entry_list(entries) is entries


# ── 4. the owned table of contents (§6.2 / §6.3) ────────────────────────────


def _proj(toc):
    """Any TOC shape as comparable data — the thing normalising must keep.

    Reads the pre-D-615 shapes (`(heading, [children])` tuples, nodes with
    `href`/`title`/`uid`) and the owned ones alike, so an input and its
    normalised form project to the same value exactly when nothing was lost.
    """
    out = []
    for n in toc:
        if isinstance(n, tuple):
            out.append(("S", getattr(n[0], "title", None),
                        getattr(n[0], "href", None), _proj(n[1])))
        elif isinstance(n, TocHeading):
            out.append(("S", n.title, n.href, _proj(n.children)))
        else:
            out.append(("L", n.href, n.title, n.uid))
    return out


@pytest.mark.parametrize("toc", [
    pytest.param([TocLink("a.xhtml", "A", "u")], id="leaf"),
    pytest.param([TocLink("a.xhtml", "A", None)], id="leaf-uid-none"),
    pytest.param([TocLink("a.xhtml", None, "u")], id="leaf-title-none"),
    pytest.param([TocLink("a.xhtml", "", "u")], id="leaf-title-empty"),
    pytest.param([(TocSection("P", "p.xhtml"), [TocLink("a.xhtml", "A", "u")])],
                 id="heading"),
    pytest.param([(TocSection("P", "p.xhtml"), [])], id="heading-childless"),
    pytest.param([(TocSection("V", "v.xhtml"),
                   [(TocSection("P", "p.xhtml"), [TocLink("a.xhtml", "A", "u")])])],
                 id="nested"),
    pytest.param([TocHeading("P", "p.xhtml", [TocLeaf("a.xhtml", "A", "u")])],
                 id="owned-heading"),
])
def test_every_shape_normalises_without_loss(toc) -> None:
    """`from_backend(x)` keeps every destination, title and id of `x`, for
    every shape a caller has ever handed the seam — and is idempotent, so a
    walker may call it on an already-owned list without a copy or a change.

    `title=None` and `title=''` are separate cases because they serialise
    differently — `<a href="…"/>` against `<a href="…"></a>` — in 28 books of
    the reference library, so collapsing them would be a byte change.
    """
    from app.epub_backend import from_backend

    owned = from_backend(toc)
    assert all(isinstance(e, (TocLeaf, TocHeading)) for e in owned)
    assert _proj(owned) == _proj(list(toc))
    assert from_backend(owned) == owned


def test_a_tuple_container_normalises_to_a_list() -> None:
    """`pdf_epub` assigns a tuple as the whole TOC, and no producer normalises
    an assignment. The conversion is free to return a list — but it must not
    lose the entry."""
    from app.epub_backend import from_backend

    assert _proj(from_backend((TocLink("a.xhtml", "A", "u"),))) == [
        ("L", "a.xhtml", "A", "u")]


def test_a_heading_has_no_uid_field_at_all() -> None:
    """Not "carries None" — has no such attribute, so `ensure_toc_uids`' counter
    cannot consume a number for one even by accident.

    Measured cost of getting this wrong: of the 167 books where anything is
    minted, 95 would have their NCX bytes shift (Phase 0 §8.1 quotes 167; 72 of
    those are flat, with no heading before a minted leaf).
    """
    heading = TocHeading("Part One", "p.xhtml")
    assert not hasattr(heading, "uid")
    assert hasattr(TocLeaf("a.xhtml", "A"), "uid")


def test_a_childless_heading_stays_a_heading() -> None:
    """The bare `Section` — written by nobody — is unrepresentable now, which
    is what lets the type drop the third state §10.3 would otherwise need.
    A heading with no children is still a heading, with an empty child list,
    and the backend DOES write it (`test_epub_libyx_backend.py`)."""
    from app.epub_backend import from_backend

    (node,) = from_backend([TocHeading("Part One", "p.xhtml")])
    assert isinstance(node, TocHeading) and node.children == []
    # …under the old spelling too: a `TocSection` outside a tuple was the
    # dropped shape, and is a written heading now.
    (node,) = from_backend([TocSection("Part One", "p.xhtml")])
    assert isinstance(node, TocHeading) and node.children == []


def test_from_backend_duck_types_rather_than_isinstance() -> None:
    """Two test modules stand in for the entry types with their own stubs, so
    the conversion cannot discriminate by class."""
    from app.epub_backend import from_backend

    class _Stub:
        href, title = "a.xhtml", "A"

    (entry,) = from_backend([_Stub()])
    assert isinstance(entry, TocLeaf)
    assert (entry.href, entry.title, entry.uid) == ("a.xhtml", "A", None)


def test_the_empty_navmap_link_still_becomes_an_empty_list() -> None:
    """D-618 normalises the old base case away, and the owned type is built on
    top of that rather than beside it."""
    from app.epub_backend import from_backend

    assert from_backend(TocLink("", "", "")) == []
    assert from_backend(None) == []
