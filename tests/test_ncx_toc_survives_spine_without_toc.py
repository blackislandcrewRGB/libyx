"""A book whose <spine> omits `toc=` must keep its table of contents (R2).

The previous backend read the NCX only when the spine named it, so a book
that ships a correctly-declared NCX but no `toc` attribute on `<spine>`, and
no EPUB 3 nav document, opened with `book.toc == []` — and the write path then
regenerated its NCX from the empty list and shipped `<navMap/>` where the
source had twenty named chapters. Measured on the reference library: 12 of
445 books. `app.epub._restore_toc_from_ncx` (D-584) repaired it from above the
seam until D-671; the backend reads the NCX itself now, and these tests pin
the property rather than the repair.

Not reachable with `tests/fixtures/build_epub.py` — that builder always
emits `properties="nav"`, which is one of the two conditions that has to be
absent. Hence the local EPUB 2 builder below.

The two ways a book can arrive already-populated — a spine that names the
NCX, and a nav document — are asserted untouched rather than assumed to be.
"""

from __future__ import annotations

import pytest
import io
import zipfile
from pathlib import Path

from app.epub_backend import Book, new_book, read_book
from lxml import etree

from app.epub import epub_safe_write, safe_read_epub

DAISY = "http://www.daisy.org/z3986/2005/ncx/"
OPF = "http://www.idpf.org/2007/opf"

# Deliberately mixed front matter, body and back matter: the titles a reader
# loses are not only chapter numbers.
NCX_TITLES = [
    "Cover", "About the Author", "Other Books By This Author", "Title Page",
    "Dedication", "Chapter 1", "Chapter 2", "Chapter 3", "Chapter 4",
    "Chapter 5", "Chapter 6", "Chapter 7", "Chapter 8", "Chapter 9",
    "Chapter 10", "Chapter 11", "Chapter 12", "Chapter 13", "Chapter 14",
    "Copyright",
]
NCX_IDS = (
    ["cvi", "ata", "obk", "tp", "ded"]
    + [f"c{i:02d}" for i in range(1, 15)]
    + ["cop"]
)
assert len(NCX_TITLES) == len(NCX_IDS) == 20

# Distinct on purpose: when a nav document is present it is the source the
# toc must come from, and these titles are how the test can tell.
NAV_TITLES = ["Nav Front", "Nav Body"]


def _build_epub2(*, spine_toc: bool, nav_document: bool) -> bytes:
    """A hand-built EPUB carrying a 20-navPoint NCX.

    `spine_toc` controls whether `<spine>` carries `toc="ncx"`;
    `nav_document` whether the manifest also holds a `properties="nav"`
    item. The R2 trigger is both switched off.
    """
    nav_points = "\n".join(
        f'    <navPoint id="np{n}" playOrder="{n}">\n'
        f"      <navLabel><text>{title}</text></navLabel>\n"
        f'      <content src="{item_id}.xhtml"/>\n'
        f"    </navPoint>"
        for n, (title, item_id) in enumerate(zip(NCX_TITLES, NCX_IDS), start=1)
    )
    ncx = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<ncx xmlns="{DAISY}" version="2005-1">\n'
        '  <head><meta name="dtb:uid" content="urn:uuid:r2-fixture"/></head>\n'
        "  <docTitle><text>R2 Fixture</text></docTitle>\n"
        f"  <navMap>\n{nav_points}\n  </navMap>\n"
        "</ncx>\n"
    )

    manifest = [
        '    <item id="ncx" href="toc.ncx" '
        'media-type="application/x-dtbncx+xml"/>'
    ]
    if nav_document:
        manifest.append(
            '    <item id="nav" href="nav.xhtml" '
            'media-type="application/xhtml+xml" properties="nav"/>'
        )
    manifest += [
        f'    <item id="{i}" href="{i}.xhtml" '
        'media-type="application/xhtml+xml"/>'
        for i in NCX_IDS
    ]
    spine = "\n".join(f'    <itemref idref="{i}"/>' for i in NCX_IDS)

    opf = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<package xmlns="{OPF}" version="3.0" unique-identifier="bookid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        '    <dc:identifier id="bookid">urn:uuid:r2-fixture</dc:identifier>\n'
        "    <dc:title>R2 Fixture</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        '    <meta property="dcterms:modified">2026-09-05T00:00:00Z</meta>\n'
        "  </metadata>\n"
        "  <manifest>\n" + "\n".join(manifest) + "\n  </manifest>\n"
        f'  <spine{" toc=\"ncx\"" if spine_toc else ""}>\n{spine}\n  </spine>\n'
        "</package>\n"
    )

    container = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
        'version="1.0">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="OEBPS/content.opf" '
        'media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )

    nav_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">\n'
        "<head><title>Nav</title></head>\n"
        '<body><nav epub:type="toc"><ol>\n'
        f'  <li><a href="{NCX_IDS[0]}.xhtml">{NAV_TITLES[0]}</a></li>\n'
        f'  <li><a href="{NCX_IDS[5]}.xhtml">{NAV_TITLES[1]}</a></li>\n'
        "</ol></nav></body>\n</html>\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED
        )
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/toc.ncx", ncx)
        if nav_document:
            zf.writestr("OEBPS/nav.xhtml", nav_xhtml)
        for title, item_id in zip(NCX_TITLES, NCX_IDS):
            zf.writestr(
                f"OEBPS/{item_id}.xhtml",
                '<?xml version="1.0" encoding="utf-8"?>\n'
                '<html xmlns="http://www.w3.org/1999/xhtml">'
                f"<head><title>{title}</title></head>"
                f"<body><h1>{title}</h1><p>Body text of {title}.</p></body>"
                "</html>",
            )
    return buf.getvalue()


def _write_fixture(tmp_path: Path, name: str, **kwargs) -> Path:
    src = tmp_path / f"{name}.epub"
    src.write_bytes(_build_epub2(**kwargs))
    return src


def _written_navpoint_titles(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        ncx_name = next(n for n in zf.namelist() if n.endswith(".ncx"))
        raw = zf.read(ncx_name)
    root = etree.fromstring(raw)
    return [
        p.findtext(f"{{{DAISY}}}navLabel/{{{DAISY}}}text")
        for p in root.findall(f".//{{{DAISY}}}navPoint")
    ]


def _toc_titles(book: Book) -> list[str]:
    """Flatten `book.toc` — leaves, and headings with children."""
    out: list[str] = []

    def walk(nodes):
        for node in nodes:
            out.append(node.title)
            walk(getattr(node, "children", None) or [])

    walk(book.toc)
    return out


# ── the regression ─────────────────────────────────────────────────────────


def test_navpoints_survive_a_spine_that_does_not_name_the_ncx(tmp_path: Path):
    """20 navPoints in, 20 navPoints out. Before the fix: 0, a 407-byte
    <navMap/>, and a book no reader can navigate."""
    src = _write_fixture(tmp_path, "src", spine_toc=False, nav_document=False)
    assert _written_navpoint_titles(src) == NCX_TITLES, "fixture assumption"

    book = safe_read_epub(src)
    assert _toc_titles(book) == NCX_TITLES, (
        "safe_read_epub handed back a book whose toc does not carry the NCX's "
        "chapter titles — the write below will erase them"
    )

    out = tmp_path / "out.epub"
    epub_safe_write(book, out)
    assert _written_navpoint_titles(out) == NCX_TITLES


# ── the read is exact ─────────────────────────────────────────────────────


def test_a_spine_that_names_its_ncx_is_left_alone(tmp_path: Path):
    src = _write_fixture(tmp_path, "src", spine_toc=True, nav_document=False)
    book = read_book(src, ignore_ncx=True)
    before = _toc_titles(book)
    assert before == NCX_TITLES, "fixture assumption: the backend read the NCX"

    out = tmp_path / "out.epub"
    epub_safe_write(safe_read_epub(src), out)
    assert _written_navpoint_titles(out) == NCX_TITLES


def test_a_book_with_a_nav_document_is_left_alone(tmp_path: Path):
    """The nav document wins even though the spine names no NCX, so
    `book.toc` carries its two entries and not the NCX's twenty."""
    src = _write_fixture(tmp_path, "src", spine_toc=False, nav_document=True)
    book = read_book(src, ignore_ncx=True)
    assert _toc_titles(book) == NAV_TITLES, "fixture assumption"

    assert _toc_titles(book) == NAV_TITLES, (
        "the NCX overrode a toc that came from the nav document"
    )
    assert _toc_titles(safe_read_epub(src)) == NAV_TITLES


def test_a_book_with_no_ncx_at_all_is_left_alone(tmp_path: Path):
    book = new_book()
    assert book.toc == []
