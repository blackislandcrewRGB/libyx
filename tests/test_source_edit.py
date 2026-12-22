"""Correcting a book's source text before anything has been translated.

The reading view's editing half (docs/SOURCE_EDIT_INVESTIGATION.md). What these
pin down is not "does lxml remove an element" — it is the three things that
would fail silently and expensively:

  * the GATE, because a correction to a translated book's source cuts its
    chapter files loose from the ids they were named after;
  * the HARDLINK, because a conversion folder holds the same book under two
    names and an atomic write breaks the link — the reading view would show a
    correction the translated book does not contain;
  * the ADDRESS, because a block is named by its text and there are three block
    partitions in this app that do not agree (D-404).
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.source_edit import (  # noqa: E402
    BACKUP_NAME,
    JOURNAL_NAME,
    SourceEditError,
    apply_source_ops,
    edit_source,
    refuse_reason,
    revert_source,
)

CONTAINER = b"""<?xml version="1.0"?><container version="1.0"
 xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>
 <rootfile full-path="content.opf" media-type="application/oebps-package+xml"/>
 </rootfiles></container>"""

OPF = b"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="i">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="i">x</dc:identifier><dc:title>T</dc:title><dc:language>en</dc:language>
</metadata>
<manifest><item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/></manifest>
<spine><itemref idref="c1"/></spine></package>"""

CHAPTER = b"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>One</title><link rel="stylesheet" href="s.css"/></head>
<body>
<h1>Chapter One</h1>
<p id="p1">Alpha <em>beta</em> gamma. 61</p>
<p>A page number crept in.</p>
<p>* * *</p>
<p>This sentence was cut in half by the page turn</p>
<p>* * *</p>
<p>depart-</p>
<p>ment of state</p>
</body></html>"""


def make_epub(chapter: bytes = CHAPTER) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("content.opf", OPF)
        z.writestr("c1.xhtml", chapter)
    return buf.getvalue()


def read_chapter(epub_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as z:
        return z.read("c1.xhtml").decode("utf-8")


def texts(epub_bytes: bytes) -> list[str]:
    from app.source_edit import _blocks_of, _text_of
    from app.translator import _parse_xhtml

    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as z:
        root = _parse_xhtml(z.read("c1.xhtml"))
    return [_text_of(b) for b in _blocks_of(root)]


# ── the four corrections ─────────────────────────────────────────────────────

def test_a_page_number_welded_into_a_heading_can_be_taken_out():
    result = apply_source_ops(make_epub(), [
        {"op": "set_block", "chapter_id": "c1", "was": "Alpha beta gamma. 61",
         "html": "Alpha <em>beta</em> gamma."}])
    assert result.applied == 1 and result.failed == 0
    assert "Alpha beta gamma." in texts(result.epub_bytes)
    # The book's own markup survives a correction to the words inside it. The
    # emphasis, the id a footnote may point at, the stylesheet and the doctype
    # are all the publisher's and none of them is the user's to lose.
    out = read_chapter(result.epub_bytes)
    assert "<em>beta</em>" in out
    assert 'id="p1"' in out
    assert 'href="s.css"' in out
    assert out.startswith("<?xml") and "<!DOCTYPE" in out


def test_a_paragraph_that_is_not_the_book_s_can_be_removed():
    result = apply_source_ops(make_epub(), [
        {"op": "delete_block", "chapter_id": "c1", "was": "A page number crept in."}])
    assert result.applied == 1
    assert "A page number crept in." not in texts(result.epub_bytes)


def test_a_sentence_the_page_turn_cut_can_be_split_where_it_broke():
    whole = "This sentence was cut in half by the page turn"
    result = apply_source_ops(make_epub(), [
        {"op": "split_block", "chapter_id": "c1", "was": whole,
         "offset": len("This sentence was cut in half")}])
    assert result.applied == 1, [r.detail for r in result.reports]
    after = texts(result.epub_bytes)
    assert "This sentence was cut in half" in after
    assert "by the page turn" in after


def test_a_word_broken_across_two_paragraphs_is_joined_without_its_hyphen():
    """The commonest reason to reach for this, and the one where a plain space
    would produce a word nobody wrote: "depart-" + "ment" is one word."""
    result = apply_source_ops(make_epub(), [
        {"op": "merge_block", "chapter_id": "c1", "was": "depart-"}])
    assert result.applied == 1
    assert "department of state" in texts(result.epub_bytes)


def test_two_ordinary_paragraphs_are_joined_with_a_space():
    result = apply_source_ops(make_epub(), [
        {"op": "merge_block", "chapter_id": "c1", "was": "A page number crept in."}])
    assert result.applied == 1
    assert "A page number crept in. * * *" in texts(result.epub_bytes)


# ── the address ──────────────────────────────────────────────────────────────

def test_a_repeated_paragraph_is_told_apart_by_its_occurrence():
    """A book that prints "* * *" between every scene has dozens of identical
    blocks, and a correction has to reach the one the reader was looking at."""
    before = texts(make_epub())
    assert before.count("* * *") == 2
    result = apply_source_ops(make_epub(), [
        {"op": "delete_block", "chapter_id": "c1", "was": "* * *", "occurrence": 1}])
    after = texts(result.epub_bytes)
    assert after.count("* * *") == 1
    # The FIRST one survived: the second was the one asked for.
    assert after.index("* * *") < after.index("This sentence was cut in half by the page turn")


# A pasted article opens with a picture and nothing else. The reading view draws
# that block, gives it a paragraph bar and offers to remove it, exactly as it does
# for a paragraph of prose.
PICTURE_CHAPTER = CHAPTER.replace(
    b"<h1>Chapter One</h1>",
    b'<h1>Chapter One</h1>\n<p><img src="images/img001.gif"/></p>')


def test_a_block_with_no_text_is_still_a_block_the_reader_can_remove():
    """An empty `was` is not a malformed op — it is an address.

    Refusing the empty string turned Remove on a picture into "an edit arrived
    without the text it applies to", which is true and useless: the reader can
    see there is no text, and is pointing at the picture.
    """
    result = apply_source_ops(make_epub(PICTURE_CHAPTER), [
        {"op": "delete_block", "chapter_id": "c1", "was": ""}])
    assert result.applied == 1 and result.failed == 0
    # Read the chapter back out: the archive is COMPRESSED, so searching the
    # EPUB's bytes for a filename finds nothing whether it is there or not.
    assert "img001.gif" not in read_chapter(result.epub_bytes)
    # …and the prose either side of it is untouched.
    assert "Chapter One" in texts(result.epub_bytes)
    assert "A page number crept in." in texts(result.epub_bytes)


def test_two_textless_blocks_are_told_apart_by_occurrence():
    """The same mechanism that separates a book's dozens of identical "* * *"."""
    chapter = PICTURE_CHAPTER.replace(
        b"<p>A page number crept in.</p>",
        b'<p><img src="images/img002.gif"/></p>\n<p>A page number crept in.</p>')
    result = apply_source_ops(make_epub(chapter), [
        {"op": "delete_block", "chapter_id": "c1", "was": "", "occurrence": 1}])
    assert result.applied == 1
    out = read_chapter(result.epub_bytes)
    assert "img001.gif" in out, "the first picture was not the one asked for"
    assert "img002.gif" not in out


def test_an_op_that_carries_no_address_at_all_is_still_refused():
    """Absent and empty are different: one is a malformed op, the other a picture."""
    result = apply_source_ops(make_epub(PICTURE_CHAPTER), [
        {"op": "delete_block", "chapter_id": "c1"}])
    assert result.applied == 0 and result.failed == 1
    assert "without the text it applies to" in result.reports[0].detail


def test_a_split_still_needs_words_on_both_sides_of_it():
    """The two ops that genuinely need text refuse an empty address on their own
    terms, so widening the guard above did not open a way to cut a picture."""
    result = apply_source_ops(make_epub(PICTURE_CHAPTER), [
        {"op": "split_block", "chapter_id": "c1", "was": "", "offset": 0}])
    assert result.applied == 0 and result.failed == 1
    result = apply_source_ops(make_epub(PICTURE_CHAPTER), [
        {"op": "split_chapter", "chapter_id": "c1", "was": "", "title": "Two"}])
    assert result.applied == 0 and result.failed == 1
    assert "needs a paragraph" in result.reports[0].detail


def test_a_correction_that_no_longer_matches_is_reported_and_not_guessed_at():
    result = apply_source_ops(make_epub(), [
        {"op": "delete_block", "chapter_id": "c1", "was": "a paragraph this book never had"}])
    assert result.applied == 0 and result.failed == 1
    assert "no longer in the chapter" in result.reports[0].detail
    # …and the book is untouched, byte for byte.
    assert texts(result.epub_bytes) == texts(make_epub())


def test_an_unknown_chapter_is_refused_rather_than_written_anywhere():
    result = apply_source_ops(make_epub(), [
        {"op": "set_block", "chapter_id": "nope", "was": "Chapter One", "html": "X"}])
    assert result.applied == 0 and result.failed == 1
    assert "no chapter with the id" in result.reports[0].detail


# A paper's DOI line, the masthead above its title and every entry of its
# reference list reach the reader carrying this stamp: text the pipeline must not
# translate. It is still a paragraph the reading view DRAWS, with a bar on it and
# a Remove in that bar.
VERBATIM_CHAPTER = CHAPTER.replace(
    b"<p>A page number crept in.</p>",
    b'<p>A page number crept in.</p>\n'
    b'<p data-libyx-verbatim="apparatus">https://doi.org/10.3998/ergo.2275</p>')


def test_a_carry_verbatim_paragraph_is_one_the_reader_can_still_remove():
    """Addressed through the translator's partition, it was invisible to
    `locate` — so every op on one came back as "that paragraph is no longer in
    the chapter — it may have been changed by an earlier edit" about a paragraph
    sitting in plain view, unedited. What the model is not sent and what the
    reader can point at are two different questions."""
    epub = make_epub(VERBATIM_CHAPTER)
    assert "https://doi.org/10.3998/ergo.2275" in texts(epub)
    result = apply_source_ops(epub, [
        {"op": "delete_block", "chapter_id": "c1",
         "was": "https://doi.org/10.3998/ergo.2275"}])
    assert result.applied == 1 and result.failed == 0
    assert "https://doi.org/10.3998/ergo.2275" not in texts(result.epub_bytes)


def test_a_verbatim_paragraph_is_counted_when_repeats_are_told_apart():
    """`occurrence` is a count over the blocks the VIEW drew. A partition that
    subtracts some of them counts to a different number, and the correction then
    lands on a paragraph the reader never looked at."""
    chapter = CHAPTER.replace(
        b"<p>A page number crept in.</p>",
        b'<p data-libyx-verbatim="apparatus">* * *</p>\n'
        b"<p>A page number crept in.</p>")
    result = apply_source_ops(make_epub(chapter), [
        {"op": "delete_block", "chapter_id": "c1", "was": "* * *", "occurrence": 0}])
    assert result.applied == 1
    after = texts(result.epub_bytes)
    assert after.count("* * *") == 2, "the stamped one was the first, and was asked for"


def test_the_translator_still_never_sees_a_carry_verbatim_block():
    """The subtraction is not gone — it is asked for by the caller that bills."""
    from app.translator import _find_paragraphs, _parse_xhtml

    root = _parse_xhtml(VERBATIM_CHAPTER)
    seen = ["".join(b.itertext()).strip() for b in _find_paragraphs(root)]
    assert "https://doi.org/10.3998/ergo.2275" not in seen


# ── the chapter, as a chapter ────────────────────────────────────────────────

OPF2 = b"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="i">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="i">x</dc:identifier><dc:title>T</dc:title><dc:language>en</dc:language>
</metadata>
<manifest>
<item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
<item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/>
<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
</manifest>
<spine toc="ncx"><itemref idref="c1"/><itemref idref="c2"/></spine></package>"""

NCX = b"""<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><navMap>
<navPoint id="n1" playOrder="1"><navLabel><text>Chapter One</text></navLabel>
<content src="c1.xhtml"/></navPoint>
<navPoint id="n2" playOrder="2"><navLabel><text>Chapter Two</text></navLabel>
<content src="c2.xhtml"/></navPoint>
</navMap></ncx>"""

CHAPTER2 = b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Two</title></head>
<body><h1>Chapter Two</h1><p>The second chapter opens here.</p>
<p>And carries on for a while.</p></body></html>"""


def make_book() -> bytes:
    """Two chapters and a real NCX — what a chapter op has to keep true."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("content.opf", OPF2)
        z.writestr("toc.ncx", NCX)
        z.writestr("c1.xhtml", CHAPTER)
        z.writestr("c2.xhtml", CHAPTER2)
    return buf.getvalue()


def toc_titles(epub_bytes: bytes, tmp_path: Path) -> list[str]:
    """What the BOOK calls its chapters, read the way the app reads it."""
    from app.epub import _read_spine_documents

    path = tmp_path / "b.epub"
    path.write_bytes(epub_bytes)
    _items, _lm, toc_map, _fx = _read_spine_documents(path)
    return [" ".join(v.split()) for v in toc_map.values()]


def test_a_chapter_can_be_renamed_where_the_book_keeps_chapter_names(tmp_path):
    """`_chapter_label` prefers the TOC over everything, so a rename that only
    touched the heading would not change the name the chooser, the rail and the
    delivered book use."""
    result = apply_source_ops(make_book(), [
        {"op": "rename_chapter", "chapter_id": "c2", "title": "The second one"}])
    assert result.applied == 1, [r.detail for r in result.reports]
    assert "The second one" in toc_titles(result.epub_bytes, tmp_path)
    assert "Chapter One" in toc_titles(result.epub_bytes, tmp_path)


def test_a_chapter_with_no_toc_entry_is_renamed_by_its_own_heading():
    """30% of the reference library's spine documents have no TOC entry, and
    those are named after their first heading instead. A rename that silently
    did nothing is the worst of the three outcomes."""
    result = apply_source_ops(make_epub(), [
        {"op": "rename_chapter", "chapter_id": "c1", "title": "An explanatory note"}])
    assert result.applied == 1
    assert result.reports[0].detail == "its own heading"
    assert "An explanatory note" in texts(result.epub_bytes)
    assert "Chapter One" not in texts(result.epub_bytes)


def test_an_empty_name_is_refused_rather_than_leaving_a_nameless_chapter():
    result = apply_source_ops(make_book(), [
        {"op": "rename_chapter", "chapter_id": "c1", "title": "   "}])
    assert result.applied == 0
    assert "needs a name" in result.reports[0].detail


def test_only_the_table_of_contents_names_a_chapter_not_a_link_to_it(tmp_path):
    """The first file naming a chapter is often the PREVIOUS chapter, which
    carries a "next" link to it. Found on a real book: renaming by scanning
    every document rewrote the words inside that link, and reading the current
    title that way returned the link's own text rather than the chapter's name.
    """
    from app.source_edit import _current_title, _toc_documents

    linking = CHAPTER.replace(
        b"<h1>Chapter One</h1>",
        b'<h1>Chapter One</h1><p><a href="c2.xhtml">On to the next bit</a></p>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("content.opf", OPF2)
        z.writestr("toc.ncx", NCX)
        z.writestr("c1.xhtml", linking)
        z.writestr("c2.xhtml", CHAPTER2)
    book = buf.getvalue()

    assert _toc_documents(book) == ["toc.ncx"]
    assert _current_title(book, "c2.xhtml") == "Chapter Two"
    result = apply_source_ops(book, [
        {"op": "rename_chapter", "chapter_id": "c2", "title": "Renamed"}])
    assert result.applied == 1
    assert result.reports[0].detail == "toc.ncx"
    with zipfile.ZipFile(io.BytesIO(result.epub_bytes)) as z:
        assert b"On to the next bit" in z.read("c1.xhtml")


def test_a_chapter_can_be_split_in_two_at_a_paragraph(tmp_path):
    """One document in, two out — `resplit_epub`, which was written for D-196's
    monolith and has nothing in it that is about monoliths."""
    from app.epub import _read_spine_documents

    result = apply_source_ops(make_book(), [
        {"op": "split_chapter", "chapter_id": "c2",
         "was": "And carries on for a while.", "title": "Second half"}])
    assert result.applied == 1, [r.detail for r in result.reports]
    path = tmp_path / "b.epub"
    path.write_bytes(result.epub_bytes)
    items, _lm, toc_map, _fx = _read_spine_documents(path)
    assert len(items) == 3          # c1 + the two halves of c2
    titles = [" ".join(v.split()) for v in toc_map.values()]
    assert "Second half" in titles
    # …and the half above keeps the name it already had, rather than becoming an
    # untitled front segment.
    assert "Chapter Two" in titles
    # No words gained or lost.
    joined = " ".join(" ".join(c.decode("utf-8").split()) for _i, _n, c in items)
    assert "The second chapter opens here." in joined
    assert "And carries on for a while." in joined


def test_splitting_at_the_first_paragraph_is_refused():
    """It would leave nothing above the cut — a chapter that is entirely its own
    second half."""
    result = apply_source_ops(make_book(), [
        {"op": "split_chapter", "chapter_id": "c2",
         "was": "Chapter Two", "title": "X"}])
    assert result.applied == 0
    assert "already opens the chapter" in result.reports[0].detail


def test_two_chapters_can_be_joined_into_one(tmp_path):
    """The same primitive run the other way: two documents in, one out, wearing
    the earlier chapter's name."""
    from app.epub import _read_spine_documents

    result = apply_source_ops(make_book(), [
        {"op": "merge_chapter", "chapter_id": "c2", "previous_id": "c1"}])
    assert result.applied == 1, [r.detail for r in result.reports]
    path = tmp_path / "b.epub"
    path.write_bytes(result.epub_bytes)
    items, _lm, toc_map, _fx = _read_spine_documents(path)
    assert len(items) == 1
    joined = " ".join(items[0][2].decode("utf-8").split())
    assert "A page number crept in." in joined
    assert "The second chapter opens here." in joined
    assert "Chapter One" in [" ".join(v.split()) for v in toc_map.values()]


def test_a_merge_with_nothing_above_it_says_so():
    result = apply_source_ops(make_book(), [
        {"op": "merge_chapter", "chapter_id": "c1"}])
    assert result.applied == 0
    assert "no chapter before this one" in result.reports[0].detail


def test_a_spine_op_and_a_block_op_in_one_batch_see_each_other(tmp_path):
    """A chapter op rewrites the whole archive, so the correction after it has
    to see the book it produced — not the one the batch started with."""
    result = apply_source_ops(make_book(), [
        {"op": "rename_chapter", "chapter_id": "c2", "title": "Renamed"},
        {"op": "delete_block", "chapter_id": "c2", "was": "And carries on for a while."},
    ])
    assert result.applied == 2, [r.detail for r in result.reports]
    assert "Renamed" in toc_titles(result.epub_bytes, tmp_path)
    with zipfile.ZipFile(io.BytesIO(result.epub_bytes)) as z:
        assert "And carries on" not in z.read("c2.xhtml").decode("utf-8")


# ── the gate ─────────────────────────────────────────────────────────────────

class _Paths:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.chapters = root / "chapters"
        self.polish_chapters = root / "polish_chapters"


def test_a_book_with_no_output_may_be_corrected(tmp_path):
    assert refuse_reason(_Paths(tmp_path)) is None


@pytest.mark.parametrize("directory,word", [("chapters", "translated"),
                                            ("polish_chapters", "polished")])
def test_a_book_that_has_been_run_is_refused(tmp_path, directory, word):
    """The one check that matters. A translated book's chapter files are named
    from the source's own manifest ids and its edit overlays are keyed by block
    index; a correction here moves both out from under them, silently."""
    (tmp_path / directory).mkdir()
    (tmp_path / directory / "a.xhtml").write_text("<html/>", encoding="utf-8")
    reason = refuse_reason(_Paths(tmp_path))
    assert reason and word in reason


def test_an_empty_chapters_directory_is_not_a_translated_book(tmp_path):
    """`new_book` creates `chapters/` at registration, so its EXISTENCE proves
    nothing — the same distinction `_compare_impl` makes."""
    (tmp_path / "chapters").mkdir()
    assert refuse_reason(_Paths(tmp_path)) is None


# ── writing it back ──────────────────────────────────────────────────────────

def test_both_names_of_a_hardlinked_conversion_get_the_correction(tmp_path):
    """The failure this feature could most easily have shipped.

    A PDF conversion leaves `{stem}.epub` and `source.epub` hard-linked to one
    inode: the reading view reads the second, the run registers the FIRST. And
    an atomic write is a rename, which breaks the link — so a naive write would
    show the correction in the reading view and translate the book without it.
    """
    source = tmp_path / "source.epub"
    twin = tmp_path / "book.epub"
    source.write_bytes(make_epub())
    twin.hardlink_to(source)

    edit_source(tmp_path, [
        {"op": "delete_block", "chapter_id": "c1", "was": "A page number crept in."}])

    assert "A page number crept in." not in texts(source.read_bytes())
    assert "A page number crept in." not in texts(twin.read_bytes())
    # …and it is still ONE file. Two copies would be correct and wasteful; the
    # point of the link is that a 3 MB book is not stored twice.
    assert source.stat().st_ino == twin.stat().st_ino


def test_the_imported_book_is_kept_and_can_be_put_back(tmp_path):
    """Deleting a paragraph has no inverse op, so what is offered is the copy
    taken before the FIRST correction — not an undo stack."""
    source = tmp_path / "source.epub"
    source.write_bytes(make_epub())

    edit_source(tmp_path, [
        {"op": "delete_block", "chapter_id": "c1", "was": "A page number crept in."}])
    assert (tmp_path / BACKUP_NAME).exists()
    edit_source(tmp_path, [
        {"op": "delete_block", "chapter_id": "c1", "was": "Chapter One"}])
    assert "Chapter One" not in texts(source.read_bytes())

    # The backup is the IMPORT and not the last save: both corrections go.
    assert revert_source(tmp_path) is True
    back = texts(source.read_bytes())
    assert "A page number crept in." in back and "Chapter One" in back


def test_a_correction_is_refused_when_the_imported_copy_cannot_be_kept(
        tmp_path, monkeypatch):
    """The backup was best-effort, and following the failing branch to the user
    is what condemned it: the copy was skipped, `source.epub` was overwritten
    anyway, and "Put the book back" then found nothing and reported "This book
    has not been corrected." — false in both halves, for a change that had
    already happened and could no longer be taken back.

    Refusing is possible because nothing is on disk yet at that point: the
    corrected book exists only in `result.epub_bytes`. `_edit_source_impl`
    turns SourceEditError into the error the reader sees.
    """
    import app.storage as storage

    source = tmp_path / "source.epub"
    source.write_bytes(make_epub())
    before = source.read_bytes()

    real = storage.write_bytes_atomic

    def refuse_the_backup(path, data, *args, **kwargs):
        if Path(path).name == BACKUP_NAME:
            raise OSError(28, "No space left on device")
        return real(path, data, *args, **kwargs)

    monkeypatch.setattr(storage, "write_bytes_atomic", refuse_the_backup)

    with pytest.raises(SourceEditError) as caught:
        edit_source(tmp_path, [{"op": "delete_block", "chapter_id": "c1",
                                "was": "A page number crept in."}])

    assert "not saved" in str(caught.value)
    # The book is untouched, and nothing claims otherwise.
    assert source.read_bytes() == before
    assert not (tmp_path / BACKUP_NAME).exists()
    assert not (tmp_path / JOURNAL_NAME).exists()


def test_nothing_to_revert_says_so_rather_than_failing(tmp_path):
    (tmp_path / "source.epub").write_bytes(make_epub())
    assert revert_source(tmp_path) is False


def test_the_journal_keeps_what_was_corrected(tmp_path):
    """D-446's objection to source editing survives this feature: for a PDF
    import the source EPUB is OURS, so a fault in it is a fault in
    `app/pdf_extract.py`, and a hand-edit repairs one book while hiding the
    evidence that would have repaired the rest. The journal is the answer."""
    source = tmp_path / "source.epub"
    source.write_bytes(make_epub())
    edit_source(tmp_path, [
        {"op": "merge_block", "chapter_id": "c1", "was": "depart-"}])

    entries = json.loads((tmp_path / JOURNAL_NAME).read_text(encoding="utf-8"))
    assert len(entries) == 1
    assert entries[0]["op"] == "merge_block"
    assert entries[0]["was"] == "depart-"
    assert "department of state" in entries[0]["now"]


def test_a_refused_correction_leaves_no_journal_and_no_backup(tmp_path):
    """Nothing happened, so nothing is recorded as having happened — and the
    backup must be the IMPORT, which a failed write must not consume."""
    source = tmp_path / "source.epub"
    before = make_epub()
    source.write_bytes(before)
    result = edit_source(tmp_path, [
        {"op": "delete_block", "chapter_id": "c1", "was": "not in this book"}])
    assert result.applied == 0
    assert not (tmp_path / JOURNAL_NAME).exists()
    assert not (tmp_path / BACKUP_NAME).exists()
    assert source.read_bytes() == before


def test_the_corrected_book_is_still_a_book(tmp_path):
    """Whatever else it does, this must not produce something a reader refuses:
    the archive keeps its uncompressed `mimetype` first and the spine still
    resolves."""
    from app.epub import _read_spine_documents

    source = tmp_path / "source.epub"
    source.write_bytes(make_epub())
    edit_source(tmp_path, [
        {"op": "split_block", "chapter_id": "c1",
         "was": "This sentence was cut in half by the page turn",
         "offset": len("This sentence was cut in half")}])

    with zipfile.ZipFile(source) as z:
        assert z.namelist()[0] == "mimetype"
        assert z.getinfo("mimetype").compress_type == zipfile.ZIP_STORED
    items, _lm, _tm, _fx = _read_spine_documents(source)
    assert len(items) == 1


# ── putting a paragraph back ─────────────────────────────────────────────────
# `insert_block` exists for one reason: a delete had no inverse, so the reading
# view's undo could offer every correction back except the one that destroys
# something. See docs/IMPORT_PROOFING_VIEW_INVESTIGATION.md §3, stage 4.4.

def test_a_deleted_paragraph_can_be_put_back_where_it_was():
    gone = apply_source_ops(make_epub(), [
        {"op": "delete_block", "chapter_id": "c1", "was": "A page number crept in."}])
    assert "A page number crept in." not in texts(gone.epub_bytes)

    # The anchor is the paragraph that MOVED UP into the gap, and the new one
    # goes before it — which is the address the viewer has after a delete.
    back = apply_source_ops(gone.epub_bytes, [
        {"op": "insert_block", "chapter_id": "c1", "was": "* * *",
         "occurrence": 0, "where": "before", "html": "A page number crept in."}])
    assert back.applied == 1 and back.failed == 0
    assert texts(back.epub_bytes) == texts(make_epub())


def test_an_insert_takes_the_anchor_s_shell_but_never_its_id():
    result = apply_source_ops(make_epub(), [
        {"op": "insert_block", "chapter_id": "c1", "was": "Alpha beta gamma. 61",
         "where": "after", "html": "A new paragraph."}])
    assert result.applied == 1
    out = read_chapter(result.epub_bytes)
    # One id, not two: `id="p1"` is what a footnote link resolves to, and two
    # elements answering to it is a broken book.
    assert out.count('id="p1"') == 1
    assert "A new paragraph." in texts(result.epub_bytes)


def test_an_insert_can_name_a_tag_the_anchor_does_not_have():
    result = apply_source_ops(make_epub(), [
        {"op": "insert_block", "chapter_id": "c1", "was": "A page number crept in.",
         "where": "before", "tag": "h2", "html": "A heading put back"}])
    assert result.applied == 1
    assert "<h2>A heading put back</h2>" in read_chapter(result.epub_bytes)


def test_an_insert_with_nothing_in_it_is_refused():
    result = apply_source_ops(make_epub(), [
        {"op": "insert_block", "chapter_id": "c1", "was": "A page number crept in.",
         "where": "before", "html": "   "}])
    assert result.applied == 0 and result.failed == 1


def test_an_insert_beside_a_paragraph_the_book_does_not_have_is_refused():
    result = apply_source_ops(make_epub(), [
        {"op": "insert_block", "chapter_id": "c1", "was": "Nothing says this",
         "where": "after", "html": "X"}])
    assert result.applied == 0 and result.failed == 1
