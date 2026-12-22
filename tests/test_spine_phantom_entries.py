"""A comment inside `<spine>` must not make a book unwritable.

ebooklib's `_load_spine` builds the spine with
`[(t.get('idref'), t.get('linear', 'yes')) for t in spine]` — iterating every
child node, comments included. A comment has no `idref`, so it arrives as
`(None, None)`: harmless going in, and fatal coming out, where
`_write_opf_spine` hands `idref=None` to lxml and gets
`TypeError: Argument must be bytes or unicode, got 'NoneType'`.

The failure shape is why this is repaired rather than reported: such a book
reads, registers, detects chapters and translates perfectly, and dies at the
final write with the whole run already paid for. Measured at 1 book in 1 018
in the reference library (`scripts/diag/spine_comment_scan.py`) — rare, and a
total loss when it lands.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app.epub import epub_safe_write, safe_read_epub

_CONTAINER = """<?xml version="1.0"?>
<container version="1.0"
 xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf"
   media-type="application/oebps-package+xml"/></rootfiles>
</container>"""

_OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="i">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="i">urn:uuid:1</dc:identifier>
    <dc:title>Commented Spine</dc:title>
    <dc:language>ko</dc:language>
  </metadata>
  <manifest>
    <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
    <item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="c1"/><!--front matter-->
    <!--body-->
    <itemref idref="c2"/>
  </spine>
</package>"""

_CHAPTER = ('<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>c</title>'
            "</head><body><p>text</p></body></html>")


@pytest.fixture()
def commented_spine_epub(tmp_path: Path) -> Path:
    p = tmp_path / "commented.epub"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", _CONTAINER)
        z.writestr("OEBPS/content.opf", _OPF)
        z.writestr("OEBPS/c1.xhtml", _CHAPTER)
        z.writestr("OEBPS/c2.xhtml", _CHAPTER)
    return p


def test_phantom_entries_are_dropped_on_read(commented_spine_epub: Path) -> None:
    book = safe_read_epub(str(commented_spine_epub))
    phantoms = [e for e in book.spine
                if not isinstance(e, str) and e[0] is None]
    assert phantoms == [], f"comments still in the spine: {book.spine}"


def test_the_real_reading_order_survives(commented_spine_epub: Path) -> None:
    """Dropping a comment must not reorder or lose a document."""
    book = safe_read_epub(str(commented_spine_epub))
    assert [e[0] for e in book.spine] == ["c1", "c2"]


def test_such_a_book_can_be_written_back_out(commented_spine_epub: Path,
                                             tmp_path: Path) -> None:
    """The whole point: this raised TypeError inside lxml before the repair."""
    book = safe_read_epub(str(commented_spine_epub))
    out = tmp_path / "out.epub"
    epub_safe_write(book, out, target_language="English")
    assert out.exists() and out.stat().st_size > 0
    with zipfile.ZipFile(out) as z:
        opf = next(n for n in z.namelist() if n.endswith(".opf"))
        assert z.read(opf).count(b"<itemref") == 2
