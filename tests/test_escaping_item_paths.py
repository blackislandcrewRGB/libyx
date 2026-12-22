"""A manifest path that climbs out of the OPF directory stays where it is (D-634).

Three books of the reference library declare an item whose href carries a
literal `..` segment. The previous backend re-rooted every book under `EPUB/`
on write and emitted `EPUB/` + the unresolved name — a zip entry called,
literally, `EPUB/../js/kobo.js`, which it then could not read back — so the
seam carried a compensation that moved an item nothing referred to. The
backend of our own copies every untouched entry under its source name and
never re-roots (contract C-4), so the compensation is gone with the library
(D-671), and what these tests pin is the property it existed to protect: a
referenced item must not move.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

CONTAINER = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
 <rootfiles><rootfile full-path="OEBPS/content.opf"
  media-type="application/oebps-package+xml"/></rootfiles></container>"""

OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="i">
 <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:identifier id="i">x</dc:identifier><dc:title>T</dc:title>
  <dc:language>en</dc:language>
  <meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>
 </metadata>
 <manifest>
  <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
  <item id="c1" href="xhtml/c1.xhtml" media-type="application/xhtml+xml"/>
  <item id="escaped" href="../%(escaped)s" media-type="%(mtype)s"/>
 </manifest>
 <spine><itemref idref="c1"/></spine>
</package>"""

NAV = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>n</title></head><body><nav epub:type="toc"><ol>
<li><a href="xhtml/c1.xhtml">One</a></li></ol></nav></body></html>"""

CHAPTER = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>c1</title>%(head)s</head>
<body><h1>One</h1><p>text</p></body></html>"""


def build(path: Path, *, escaped: str, mtype: str, head: str = "") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("OEBPS/content.opf", OPF % {"escaped": escaped, "mtype": mtype})
        z.writestr("OEBPS/nav.xhtml", NAV)
        z.writestr("OEBPS/xhtml/c1.xhtml", CHAPTER % {"head": head})
        z.writestr(escaped, "payload")
    return path


def names(book):
    return sorted((i.file_name or "") for i in book.get_items())


def test_a_reference_in_the_body_also_keeps_it(tmp_path: Path) -> None:
    from app.epub_backend import read_book

    src = build(tmp_path / "c.epub", escaped="img/pic.png", mtype="image/png")
    with zipfile.ZipFile(src, "a") as z:
        z.writestr("OEBPS/xhtml/c2.xhtml",
                   CHAPTER % {"head": ""} + '<img src="../../img/pic.png"/>')
    book = read_book(src, ignore_ncx=True)
    assert "../img/pic.png" in names(book)


def test_dots_inside_a_file_name_are_not_a_path_segment(tmp_path: Path) -> None:
    """One book of the library carries `figure_6.3..jpg` in six items. A
    substring test would move all six; the predicate is a path SEGMENT."""
    from app.epub_backend import read_book

    src = build(tmp_path / "f.epub", escaped="img/figure_6.3..jpg",
                mtype="image/jpeg")
    with zipfile.ZipFile(src, "a") as z:
        z.writestr("OEBPS/img/plain_6.3..jpg", "x")
    book = read_book(src, ignore_ncx=True)
    assert "figure_6.3..jpg" in " ".join(names(book))
