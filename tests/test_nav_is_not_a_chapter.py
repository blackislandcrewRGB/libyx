"""The EPUB 3 navigation document is not a chapter (D-458).

`spine_documents_from_book` walks every `ITEM_DOCUMENT`, and the nav document is
one — so it was counted as a chapter: an extra row in Compare's chapter column,
an extra "chapter with no right-hand side", a chapter count one too high, and on
a converted PDF the FIRST chapter, wearing the book's own title.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.epub_backend import Book, Document, new_book, new_document, new_ncx, new_nav, TocLink, documents, is_nav


from app.epub import epub_safe_write, spine_documents_from_book  # noqa: E402


def _book(with_nav: bool) -> Book:
    book = new_book()
    book.set_identifier("nav-test")
    book.set_title("A Book")
    book.set_language("en")
    documents = []
    for n in (1, 2):
        doc = new_document(title=f"Chapter {n}", file_name=f"c{n}.xhtml", lang="en")
        doc.set_content(f"<html><body><h1>Chapter {n}</h1><p>It began.</p></body></html>"
                        .encode("utf-8"))
        book.add_item(doc)
        documents.append(doc)
    book.toc = tuple(TocLink(d.file_name, d.title, d.file_name) for d in documents)
    book.add_item(new_ncx())
    if with_nav:
        book.add_item(new_nav())
        book.spine = ["nav", *documents]
    else:
        book.spine = list(documents)
    return book


def test_the_navigation_document_is_not_offered_as_a_chapter(tmp_path):
    """`is_nav(item)` is not a filename guess: ebooklib builds that
    class on read for exactly one reason — the manifest declares
    `properties="nav"` — which is the publisher's own statement.
    """
    from app.epub import safe_read_epub

    path = tmp_path / "with-nav.epub"
    epub_safe_write(_book(with_nav=True), path)
    opened = safe_read_epub(path)
    assert any(is_nav(i)
               for i in documents(opened)), \
        "the fixture must actually carry a nav document"

    docs, _landmarks, _toc, _fixed = spine_documents_from_book(opened)
    assert [name for _id, name, _c in docs] == ["c1.xhtml", "c2.xhtml"]


def test_a_book_without_one_is_untouched(tmp_path):
    """833 of the 1003 corpus books have no nav document at all. Nothing about
    them may move."""
    from app.epub import safe_read_epub

    path = tmp_path / "no-nav.epub"
    epub_safe_write(_book(with_nav=False), path)
    docs, _l, _t, _f = spine_documents_from_book(safe_read_epub(path))
    assert [name for _id, name, _c in docs] == ["c1.xhtml", "c2.xhtml"]


def test_the_nav_document_still_ships_in_the_delivered_book(tmp_path):
    """The output EPUB is rebuilt by walking the book itself, not this list. A
    filter here that reached the delivered file would produce an invalid EPUB 3.
    """
    from app.epub import safe_read_epub

    path = tmp_path / "with-nav.epub"
    epub_safe_write(_book(with_nav=True), path)
    opened = safe_read_epub(path)
    names = [i.get_name() for i in documents(opened)]
    assert "nav.xhtml" in names, "the manifest keeps it; only the chapter list does not"


# ── The run must enumerate what the assessment enumerated ──────────────────
#
# D-458 changed `spine_documents_from_book`, but `translate_book_job` and the
# preview job each carried their own hand-written copy of that walk and kept the
# nav document. Nothing was mistranslated — a nav document classifies as `toc`,
# non-translatable even with boilerplate-skipping off, and ebooklib regenerates
# its file from `book.toc` on write — but the COUNT the user reads diverged:
# `assess` reported 19 chapters on a book whose run then wrote 20 chapter files
# and drew a 20-cell grid, on 167 of the 1003 library books.
#
# Pinned by reading the source, not by running a job: the defect was one line of
# duplicated enumeration, and a test that re-implements the walk to compare
# outputs would pass just as happily against a third copy of it.

def _job_source() -> str:
    return (Path(__file__).resolve().parents[1] / "app" / "jobs.py").read_text(
        encoding="utf-8")


def test_the_translate_run_uses_the_shared_chapter_walk():
    """`translate_book_job` asks `spine_documents_from_book`, like the
    assessment, Compare, the rebuild and fidelity all do."""
    src = _job_source()
    start = src.index("async def translate_book_job(")
    body = src[start:src.index("\nasync def ", start + 1)]
    assert "spine_documents_from_book(book)" in body, \
        "translate_book_job must not enumerate chapters on its own"


def test_no_job_hand_rolls_the_spine_walk_over_every_document():
    """The four remaining `nav_order` walks (polish realtime, polish preview,
    polish batch, the batch rescue re-walk) pair each source document with an
    existing translated chapter file and skip the ones without — so they exclude
    the nav document by construction. Any NEW hand-written walk that reads
    `item.get_content()` straight into a chapter list is the defect coming back.
    """
    src = _job_source()
    offenders = [
        line.strip() for line in src.splitlines()
        if "doc_items.append((item.get_id(), item.get_name(), item.get_content()))"
        in line
    ]
    assert offenders == [], (
        "a job is building its own chapter list from every ITEM_DOCUMENT; "
        "call spine_documents_from_book instead"
    )


def test_the_nav_document_is_never_reported_as_an_untranslated_chapter(tmp_path):
    """The rebuild walks every document to apply saved chapter files. With the
    nav document gone from the chapter list, no run writes a file for it — so
    the fallback branch must not log it as a chapter that was left untranslated.
    """
    import inspect

    from app import jobs

    src = inspect.getsource(jobs._run_translate_chapter_loop_and_build)
    marker = "Chapter %s not translated — using source bytes as fallback"
    assert marker in src, "the fallback warning moved — re-point this test"
    guard = src[:src.index(marker)]
    assert "is_nav(" in guard.rsplit("if saved.exists():", 1)[-1], \
        "the fallback warning must exempt the navigation document"
