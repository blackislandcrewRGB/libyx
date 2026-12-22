"""A fragment the parser rejects must not be cut out of the book in silence.

WHAT THIS PROTECTS. The re-split works on one coordinate system:
`iter_content_children` walks the monolith's documents and yields their
top-level children in reading order. It re-parses each fragment, and a fragment
`lxml.html.fromstring` rejects was skipped with a bare `except Exception:
continue` — yielding nothing for it, silently.

That alone would only under-count blocks. What makes it destructive is what
`resplit_epub` does next: it builds the new segment documents from that stream,
and then removes EVERY id in `mono_id_set` from the OPF manifest and spine. The
skipped fragment's content never entered a segment, and its own manifest item
and itemref are deleted with the rest. Its text is gone from the book — not
untranslated, not empty, absent — and the confirm dialog renders identically to
a success.

`fromstring` is permissive, but not infinitely: an empty document, a
whitespace-only one, and one carrying nothing but an XML declaration all raise
`ParserError("Document is empty")`. All three are ordinary output from a
converter or a hand-assembled EPUB.

THE CHOICE: refuse, not partially apply. Keeping the unreadable fragment in the
spine while cutting the others around it puts an orphan document at an
arbitrary position in a book whose chapter boundaries the user has just
confirmed — a wrong book that looks like a right one. Refusing loses nothing:
the caller falls back to the original file, which still has all of its text.
What was missing was ever saying so.
"""

from __future__ import annotations

import io
import zipfile

import pytest

from app.chapter_detect import Boundary, iter_content_children
from app.epub_resplit import ResplitFragmentUnreadable, resplit_epub

CONTAINER = (
    '<?xml version="1.0"?>'
    '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
    '<rootfiles><rootfile full-path="content.opf" '
    'media-type="application/oebps-package+xml"/></rootfiles></container>'
)
OPF = (
    '<?xml version="1.0"?>'
    '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="id">'
    '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
    '<dc:title>T</dc:title><dc:identifier id="id">urn:test</dc:identifier></metadata>'
    "<manifest>"
    '<item id="body" href="body.html" media-type="application/xhtml+xml"/>'
    '<item id="part2" href="part2.html" media-type="application/xhtml+xml"/>'
    '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
    "</manifest>"
    '<spine toc="ncx"><itemref idref="body"/><itemref idref="part2"/></spine></package>'
)
NCX = (
    '<?xml version="1.0"?>'
    '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
    "<head/><docTitle><text>T</text></docTitle>"
    '<navMap><navPoint id="np1" playOrder="1"><navLabel><text>Body</text></navLabel>'
    '<content src="body.html"/></navPoint></navMap></ncx>'
)

BODY = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>b</title></head>'
    '<body><div>'
    '<p><span class="bold">ONE</span></p><p>First chapter body.</p>'
    '<p><span class="bold">TWO</span></p><p>Second chapter body.</p>'
    "</div></body></html>"
).encode("utf-8")

# The three shapes `lxml.html.fromstring` actually rejects. Each is ordinary
# output from a converter or a hand-assembled EPUB.
UNREADABLE = {
    "empty": b"",
    "whitespace only": b"   \n\t  ",
    "xml declaration only": b'<?xml version="1.0" encoding="utf-8"?>\n',
}


def _epub(part2: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip",
                   compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("content.opf", OPF)
        z.writestr("toc.ncx", NCX)
        z.writestr("body.html", BODY)
        z.writestr("part2.html", part2)
    return buf.getvalue()


def _doc_items(part2: bytes):
    return [("body", "body.html", BODY), ("part2", "part2.html", part2)]


_BOUNDS = [Boundary(0, "One", "chapter", "ONE"),
           Boundary(2, "Two", "chapter", "TWO")]


# ── the mechanism ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("label", sorted(UNREADABLE))
def test_an_unreadable_fragment_yields_nothing_at_all(label):
    """Sanity, and the reason the deletion is silent: it is not a partial read.

    The fragment contributes zero blocks, so nothing downstream can notice its
    absence by counting.
    """
    items = _doc_items(UNREADABLE[label])
    seen = {did for _idx, did, _el in iter_content_children(items)}
    assert seen == {"body"}, f"{label}: the parser accepted what it should reject"


@pytest.mark.parametrize("label", sorted(UNREADABLE))
def test_the_resplit_refuses_rather_than_dropping_it(label):
    with pytest.raises(ResplitFragmentUnreadable) as caught:
        resplit_epub(_epub(UNREADABLE[label]), _doc_items(UNREADABLE[label]),
                     _BOUNDS)
    assert "part2" in str(caught.value), (
        "the refusal must name the document, or nobody can find the file that "
        "stopped the split"
    )


def test_a_readable_two_document_monolith_still_splits():
    """The guard must key on the parse failure, not on having two documents."""
    part2 = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>p</title></head>'
        '<body><div><p><span class="bold">THREE</span></p>'
        "<p>Third chapter body.</p></div></body></html>"
    ).encode("utf-8")
    res = resplit_epub(_epub(part2), _doc_items(part2),
                       _BOUNDS + [Boundary(4, "Three", "chapter", "THREE")])
    assert len(res.new_ids) == 3
    body = b"".join(
        zipfile.ZipFile(io.BytesIO(res.epub_bytes)).read(h) for h in res.new_hrefs
    ).decode("utf-8")
    assert "Third chapter body." in body, (
        "the second document's text must reach the new segments — this is the "
        "positive control for the deletion the refusal above prevents"
    )


def test_the_refusal_is_a_distinct_type_the_callers_can_name():
    """It is not a ValueError among the others.

    The two call sites both fall back to the uncut original, which is correct
    and must stay — but only one of the failures they can hit means "a piece of
    this book cannot be read", and that is the one worth telling the user
    about.
    """
    assert issubclass(ResplitFragmentUnreadable, Exception)
    assert not issubclass(ResplitFragmentUnreadable, ValueError)


# ── the sibling the sweep named, re-measured after R2 landed ────────────────
#
# R19 also flagged that the re-split writes the reader's confirmed titles ONLY
# into the NCX, while Libyx opens every book with `ignore_ncx=True` — so the
# labels would be written somewhere the app does not read. R2's fix
# (`app/epub.py::_restore_toc_from_ncx`) has since landed and changes the
# answer, but only for half the books. Measured, not reasoned:
#
#   EPUB2, no nav document  book.toc is empty after ignore_ncx, so the restore
#                           reads the patched NCX. The confirmed titles arrive.
#   EPUB3, with a nav doc   `_load_opf_file` parses the nav regardless of the
#                           spine, so book.toc is already populated and the
#                           restore correctly leaves it alone. The re-split
#                           now patches the nav too, so the confirmed titles
#                           arrive here as well.
#
# The EPUB3 half was open until 2026-09-16 and was worse than "unread":
# ebooklib's `_write_items` regenerates every NCX from `book.toc`, so the next
# write replaced the patched NCX with the nav-derived one and the confirmed
# titles were gone from the file too. A user's finished book reached their
# Kobo with two TOC entries for fifteen chapters. `_patch_nav` in
# app/epub_resplit.py closes it; the xfail that stood here as a tripwire for
# that work has been removed because the work is done.

_NAV = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml" '
    'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>n</title></head>'
    '<body><nav epub:type="toc"><ol><li><a href="body.html">Body</a></li></ol>'
    "</nav></body></html>"
)


def _epub_with_nav(include_nav: bool) -> bytes:
    opf = OPF.replace(
        '<item id="part2" href="part2.html" media-type="application/xhtml+xml"/>',
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" '
        'properties="nav"/>' if include_nav else "",
    ).replace('<itemref idref="part2"/>', "")
    if include_nav:
        opf = opf.replace('version="2.0"', 'version="3.0"')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip",
                   compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("content.opf", opf)
        z.writestr("toc.ncx", NCX)
        z.writestr("body.html", BODY)
        if include_nav:
            z.writestr("nav.xhtml", _NAV)
    return buf.getvalue()


def _toc_titles(toc) -> list[str]:
    out: list[str] = []
    for x in toc:
        if isinstance(x, tuple):
            out += _toc_titles(x[1])
            out.append(getattr(x[0], "title", None))
        else:
            out.append(getattr(x, "title", None))
    return [t for t in out if t]


def _split_and_reopen(epub_bytes: bytes, tmp_path) -> list[str]:
    from app.epub import safe_read_epub

    res = resplit_epub(epub_bytes, [("body", "body.html", BODY)],
                       [Boundary(0, "Chapter One Confirmed", "chapter", "ONE"),
                        Boundary(2, "Chapter Two Confirmed", "chapter", "TWO")])
    out = tmp_path / "out.epub"
    out.write_bytes(res.epub_bytes)
    return _toc_titles(safe_read_epub(str(out)).toc)


def test_on_an_epub2_the_confirmed_titles_now_reach_the_app(tmp_path):
    """R2's NCX restore closed this half. Pinned so it cannot quietly reopen."""
    assert _split_and_reopen(_epub_with_nav(False), tmp_path) == [
        "Chapter One Confirmed", "Chapter Two Confirmed"]


def test_on_an_epub3_the_confirmed_titles_reach_the_app(tmp_path):
    """Was an xfail tripwire until `_patch_nav` landed — see the note above."""
    assert _split_and_reopen(_epub_with_nav(True), tmp_path) == [
        "Chapter One Confirmed", "Chapter Two Confirmed"]
