"""Detect chapters must fix the EPUB 3 nav, not only the NCX.

THE DEFECT, from a user's finished book (2026-09-16). A 335-page PDF was
imported, run through Detect chapters, and translated. It reached their Kobo
with **two** TOC entries for **fifteen** chapters, so there was nothing to
navigate.

The split was not at fault. The intermediate EPUB in the work dir had it right:

    toc.ncx    15 navPoints, correct titles   (_patch_ncx did its job)
    nav.xhtml   1 entry, stale                (nothing ever touched it)

What undid it is that the production read path opens books with
``ignore_ncx=True`` (`app/epub.py:347`), so the EPUB 3 nav wins and the NCX is
never consulted. The stale one-entry nav became ``book.toc``, and the write
regenerated BOTH navigation documents from it — discarding the split's own
NCX work before any reader saw it. `_patch_ncx` was, on the only path that
matters, dead code.

The test that would have caught it is the round trip, not an assertion about
either document alone: split, then read the result back the way the app does,
and ask what `book.toc` says. Both documents are still checked, because the
NCX is what an older reader falls back to.
"""

from __future__ import annotations

import io
import zipfile

import pytest
from lxml import etree

from app.chapter_detect import Boundary
from app.epub_resplit import resplit_epub

CONTAINER = (
    '<?xml version="1.0"?>'
    '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
    '<rootfiles><rootfile full-path="EPUB/content.opf" '
    'media-type="application/oebps-package+xml"/></rootfiles></container>'
)
# EPUB 3, shaped like what app/pdf_epub.py writes: ONE document, and one TOC
# entry carrying the book title, in both navigation documents.
OPF = (
    '<?xml version="1.0"?>'
    '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
    '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
    '<dc:title>Test</dc:title><dc:identifier id="id">urn:test</dc:identifier></metadata>'
    "<manifest>"
    '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
    '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
    '<item id="body" href="book.xhtml" media-type="application/xhtml+xml"/>'
    "</manifest>"
    '<spine toc="ncx"><itemref idref="nav"/><itemref idref="body"/></spine></package>'
)
NAV = (
    '<html xmlns="http://www.w3.org/1999/xhtml" '
    'xmlns:epub="http://www.idpf.org/2007/ops" lang="en" xml:lang="en">'
    "<head><title>Test</title></head><body>"
    '<nav epub:type="toc" id="toc"><ol>'
    '<li><a href="book.xhtml">Test</a></li>'
    "</ol></nav></body></html>"
)
NCX = (
    '<?xml version="1.0"?>'
    '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
    "<head/><docTitle><text>Test</text></docTitle>"
    '<navMap><navPoint id="np1" playOrder="1"><navLabel><text>Test</text></navLabel>'
    '<content src="book.xhtml"/></navPoint></navMap></ncx>'
)
BODY_INNER = (
    "<h1>ONE</h1><p>First chapter body.</p>"
    "<h1>TWO</h1><p>Second chapter body.</p>"
    "<h1>THREE</h1><p>Third chapter body.</p>"
)
XHTML = "http://www.w3.org/1999/xhtml"
NCX_NS = "http://www.daisy.org/z3986/2005/ncx/"


def _make_epub() -> tuple[bytes, list]:
    body = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>b</title></head>'
        f"<body>{BODY_INNER}</body></html>"
    ).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("EPUB/content.opf", OPF)
        z.writestr("EPUB/nav.xhtml", NAV)
        z.writestr("EPUB/toc.ncx", NCX)
        z.writestr("EPUB/book.xhtml", body)
    return buf.getvalue(), [("body", "book.xhtml", body)]


BOUNDS = [Boundary(0, "One", "chapter", "ONE"),
          Boundary(2, "Two", "chapter", "TWO"),
          Boundary(4, "Three", "chapter", "THREE")]


@pytest.fixture(scope="module")
def split() -> bytes:
    epub, doc_items = _make_epub()
    return resplit_epub(epub, doc_items, BOUNDS).epub_bytes


def _read(split_bytes: bytes, name: str) -> bytes:
    return zipfile.ZipFile(io.BytesIO(split_bytes)).read(name)


def test_the_nav_gets_one_entry_per_chapter(split: bytes) -> None:
    """The document the app actually reads. One entry before, three after."""
    tree = etree.fromstring(_read(split, "EPUB/nav.xhtml"))
    links = [(a.get("href"), (a.text or "").strip())
             for a in tree.iter(f"{{{XHTML}}}a")]
    assert [t for _h, t in links] == ["One", "Two", "Three"], links
    assert all(h.endswith(".xhtml") and "book.xhtml" != h for h, _t in links), links


def test_the_stale_monolith_entry_is_gone(split: bytes) -> None:
    """Left in place it is a TOC row pointing at a file that no longer exists."""
    nav = _read(split, "EPUB/nav.xhtml").decode()
    assert 'href="book.xhtml"' not in nav, nav


def test_the_ncx_still_gets_its_entries_too(split: bytes) -> None:
    """The nav is what the app reads; the NCX is what an older device falls
    back to. Fixing one must not have quietly stopped the other."""
    tree = etree.fromstring(_read(split, "EPUB/toc.ncx"))
    labels = [e.text for e in tree.iter(f"{{{NCX_NS}}}text")][1:]  # [0] is docTitle
    assert labels == ["One", "Two", "Three"], labels


def test_the_round_trip_is_what_the_translation_will_see(split: bytes, tmp_path) -> None:
    """THE REGRESSION. Every assertion above passed on the shipped code except
    this one: the app opens with ignore_ncx=True, so a correct NCX beside a
    stale nav still produced a two-entry `book.toc`, and the write copied that
    back over both documents."""
    from app.epub import safe_read_epub

    out = tmp_path / "split.epub"
    out.write_bytes(split)
    book = safe_read_epub(out)
    titles = [getattr(e, "title", None) for e in book.toc]
    assert titles == ["One", "Two", "Three"], (
        f"book.toc is {titles} — the nav the app reads is still the stale one")


def test_a_nav_in_a_subdirectory_gets_hrefs_relative_to_itself(tmp_path) -> None:
    """Hrefs travel through this module relative to the OPF; a nav points at
    its targets relative to ITSELF. The two agree only while the nav sits
    beside the OPF, which is the one arrangement the fixture above has."""
    from app.epub_resplit import _patch_nav

    patched = _patch_nav(
        NAV.encode(), "nav/nav.xhtml", {"book.xhtml"},
        ["text/book_ch000.xhtml", "text/book_ch001.xhtml"], ["One", "Two"])
    assert patched is not None
    hrefs = [a.get("href") for a in etree.fromstring(patched).iter(f"{{{XHTML}}}a")]
    assert hrefs == ["../text/book_ch000.xhtml", "../text/book_ch001.xhtml"], hrefs


def test_an_unparseable_nav_is_left_alone() -> None:
    """Same contract as _patch_ncx: a document we cannot read is a document we
    do not rewrite. Returning junk here would break a book that merely had an
    unusual nav."""
    from app.epub_resplit import _patch_nav

    assert _patch_nav(b"<not xml", "nav.xhtml", set(), ["a.xhtml"], ["A"]) is None
    assert _patch_nav(b"<html xmlns='http://www.w3.org/1999/xhtml'><body/></html>",
                      "nav.xhtml", set(), ["a.xhtml"], ["A"]) is None
