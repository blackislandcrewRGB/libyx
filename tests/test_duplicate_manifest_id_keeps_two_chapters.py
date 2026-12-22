"""Two manifest items sharing an id must stay two chapters.

Chapter files are named `storage.safe_id(chapter_id)`, and the chapter id is the
EPUB's own manifest id. `safe_id` defends against ids that differ only in
punctuation ("chapter.1" vs "chapter_1") by hashing the original — but two items
that carry the *same* id hash the same, so both chapters resolve to one filename
and the second silently overwrites the first. The book ships with one chapter's
text in place of another's, and nothing reports it.

Measured on the real library before fixing: **1 of 1001 EPUBs carries a
duplicate manifest id, and it is `ncx` declared twice** — the NCX is not an
ITEM_DOCUMENT, so it never reaches this code. Zero books collide on a document
item today. The id is an XML ID and a conforming EPUB cannot repeat it; what
this guards is the malformed book, where the failure is silent chapter loss.

The first occurrence keeps its id on purpose: every book already translated is
keyed by these ids on disk and in the user's per-chapter selections, so renaming
them wholesale would renumber existing work.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app.epub import _read_spine_documents
from app.storage import safe_id

_DOC = (
    '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
    "<body><p>{body}</p></body></html>"
)


def _epub(path: Path, manifest: str, spine: str) -> Path:
    opf = f"""<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="i">
 <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:identifier id="i">x</dc:identifier><dc:title>Dup</dc:title>
  <dc:language>en</dc:language>
 </metadata>
 <manifest>{manifest}</manifest>
 <spine>{spine}</spine>
</package>"""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        z.writestr("content.opf", opf)
        z.writestr("a.xhtml", _DOC.format(body="CHAPTER ONE TEXT"))
        z.writestr("b.xhtml", _DOC.format(body="CHAPTER TWO TEXT"))
    return path


@pytest.fixture
def duplicate_id_book(tmp_path):
    return _epub(
        tmp_path / "dup.epub",
        '<item id="c1" href="a.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="c1" href="b.xhtml" media-type="application/xhtml+xml"/>',
        '<itemref idref="c1"/><itemref idref="c1"/>',
    )


@pytest.fixture
def normal_book(tmp_path):
    return _epub(
        tmp_path / "ok.epub",
        '<item id="c1" href="a.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="c2" href="b.xhtml" media-type="application/xhtml+xml"/>',
        '<itemref idref="c1"/><itemref idref="c2"/>',
    )


def test_two_documents_sharing_an_id_get_two_chapter_files(duplicate_id_book):
    docs, *_ = _read_spine_documents(duplicate_id_book)
    assert len(docs) == 2, "both documents are still in the spine"

    stems = [safe_id(cid) for cid, _, _ in docs]
    assert len(set(stems)) == 2, (
        f"both chapters resolve to one file ({stems[0]}); the second overwrites "
        "the first and one chapter's text is lost from the delivered book"
    )


def test_the_two_chapters_keep_their_own_text(duplicate_id_book):
    """The point of the ids is that content follows them."""
    docs, *_ = _read_spine_documents(duplicate_id_book)
    by_stem = {safe_id(cid): content for cid, _, content in docs}
    bodies = sorted(b"ONE" in c and "ONE" or "TWO" for c in by_stem.values())
    assert bodies == ["ONE", "TWO"], f"a chapter was lost: {bodies}"


def test_the_first_occurrence_keeps_its_original_id(duplicate_id_book):
    """Existing books must not renumber.

    Chapter files on disk and the user's per-chapter selections are both keyed
    by these ids, so only the *later* duplicate may be renamed.
    """
    docs, *_ = _read_spine_documents(duplicate_id_book)
    assert docs[0][0] == "c1"
    assert docs[1][0] != "c1"


def test_an_ordinary_book_is_untouched(normal_book):
    """No book in the real library collides; none of them may change either."""
    docs, *_ = _read_spine_documents(normal_book)
    assert [cid for cid, _, _ in docs] == ["c1", "c2"]


def test_the_rename_is_stable_across_reimports(duplicate_id_book):
    """A resume has to find the same chapter files it wrote.

    A counter-based suffix would be stable only while the spine order is; a
    name-derived one is stable outright, and the href is unique where the id
    was not.
    """
    first = [cid for cid, _, _ in _read_spine_documents(duplicate_id_book)[0]]
    second = [cid for cid, _, _ in _read_spine_documents(duplicate_id_book)[0]]
    assert first == second
