"""Bug-hunt finding E1 — the `"index"` filename substring needs corroboration.

`"index"` sat in `_FILENAME_SUBSTRINGS` as a bare substring match against the
basename. It is a real back-of-book *sakregister* marker, but it collides with
the near-universal HTML→EPUB convention of naming the main content document
`index.html` / `index.xhtml`. A skip writes the chapter's source bytes verbatim
and marks it done, so the collision either refused a valid single-file book
outright (`AllChaptersSkippedError`) or shipped a chapter in the source
language inside a "100 % complete" book.

Measured with `scripts/measure_index_filename_skip.py` over the 1003-EPUB
corpus: 143 spine documents were skipped by nothing but this substring, and
**32 of them across 23 books were real prose — 1.56 M characters** (M. Calder
and Redmond novels whose spine documents are literally `index.html`, four
Pratchell short stories, Silence Speaks' Calibre split parts). The other 111
were real indexes, so dropping the keyword outright would have started paying
to translate all of them.

`_body_looks_like_index` now demands one of two corroborating signals. Both
carry real weight in the corpus: 88 of the 111 indexes are caught by link
density, 23 by the leading word. The cases below are shaped after the actual
documents on both sides of that measurement.
"""

from __future__ import annotations

from app.epub import chapter_is_non_translatable


def _xhtml(body_inner: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        f'<body>{body_inner}</body>\n'
        '</html>\n'
    ).encode("utf-8")


def _prose(paragraphs: int = 12) -> str:
    return "".join(
        f"<p>Dortmunder betraktade dörren och undrade om den var larmad, "
        f"vilket den nummer {i} med all sannolikhet var.</p>"
        for i in range(paragraphs)
    )


def _linked_index(entries: int = 60) -> str:
    """A hyperlinked sakregister: mostly <a href>, ~0.05 links per char."""
    return "<p>Index</p>" + "".join(
        f'<p>post {i}, <a href="ch1.xhtml#p{i}">{i}</a>, '
        f'<a href="ch2.xhtml#p{i}">{i + 100}</a></p>'
        for i in range(entries)
    )


# ── the prose half: these used to ship untranslated ──────────────────────


def test_single_file_book_named_index_is_translated() -> None:
    """The refused-book shape. A Calibre/Pandoc/web-converted EPUB has one
    spine document called `index.html`; skipping it left the preflight with
    nothing to translate and it raised AllChaptersSkippedError on a
    perfectly valid book."""
    skip, reason = chapter_is_non_translatable(
        _xhtml(_prose()), filename="index.html",
    )
    assert skip is False, f"refused a valid single-file book (reason={reason})"


def test_index_named_prose_page_is_translated() -> None:
    """The silent-ship shape, and the more expensive of the two: one chapter
    of a multi-document book passes through in the source language, carries
    no EPYX-UNTRANSLATED marker, and is therefore uncounted and
    unrecoverable inside a book the UI calls complete."""
    skip, _ = chapter_is_non_translatable(
        _xhtml(_prose()), filename="OEBPS/index.xhtml",
    )
    assert skip is False


def test_index_substring_in_a_longer_name_is_translated() -> None:
    """Bare substring: `index2.html` is how the Dortmunder novels name
    their body documents (160 kB of prose each)."""
    for name in ("01-body-1/index2.html", "the-index.xhtml", "index-1.html"):
        skip, _ = chapter_is_non_translatable(_xhtml(_prose()), filename=name)
        assert skip is False, name


def test_calibre_split_part_with_letter_suffix_is_translated() -> None:
    """`_CALIBRE_SPLIT_RE` exempted `index_split_001.html` but not
    `index_split_001a.html` — Calibre appends a letter when it splits a
    part again. Silence Speaks ships two such parts and both were being
    dropped."""
    for name in ("index_split_001.html", "index_split_001a.html",
                 "index_split_001b.html"):
        skip, _ = chapter_is_non_translatable(_xhtml(_prose()), filename=name)
        assert skip is False, name


def test_prose_that_merely_mentions_an_index_is_translated() -> None:
    """The leading-word signal reads the first few tokens, not the whole
    body — prose about indexes is still prose."""
    body = (
        "<p>Han slog upp bokens register och letade efter namnet.</p>"
        + _prose()
    )
    skip, _ = chapter_is_non_translatable(_xhtml(body), filename="index.xhtml")
    assert skip is False


# ── the index half: these must keep skipping ────────────────────────────


def test_hyperlinked_index_is_skipped() -> None:
    """88 of the 111 real indexes in the corpus look like this: link
    density 0.0338–0.1102, versus 0.0000–0.00001 for every prose chapter."""
    skip, reason = chapter_is_non_translatable(
        _xhtml(_linked_index()), filename="xhtml/19_Index.xhtml",
    )
    assert skip is True
    assert reason == "filename:index"


def test_print_index_without_links_is_skipped() -> None:
    """The other 23. A print-derived index carries no hyperlinks at all —
    it opens by telling you so — but it always names itself first."""
    body = (
        "<h1>Index</h1>"
        "<p>Page numbers listed correspond to the print edition of this "
        "book. You can use your device's search function to locate "
        "particular terms in the text.</p>"
        + "".join(f"<p>uppslagsord {i}, {i * 3}–{i * 3 + 2}</p>"
                  for i in range(40))
    )
    skip, reason = chapter_is_non_translatable(
        _xhtml(body), filename="text/9780062466679_Index.xhtml",
    )
    assert skip is True
    assert reason == "filename:index"


def test_index_behind_an_alphabet_jump_bar_is_skipped() -> None:
    """Several publishers open the page with an A–Z jump bar before the
    heading, which is why the leading-word check scans the first few
    tokens rather than only the first."""
    body = (
        "<p>ABCDEFGHIJKLMNOPQRSTUVWXYZ</p><h1>INDEX</h1>"
        + "".join(f"<p>uppslagsord {i}, {i * 3}</p>" for i in range(40))
    )
    skip, _ = chapter_is_non_translatable(_xhtml(body), filename="index.xhtml")
    assert skip is True


def test_swedish_register_page_is_skipped() -> None:
    """Corpus has both `Personregister` and `Titelregister` (Proggiga
    barnböcker) — the leading-word list is not English-only."""
    body = (
        "<h1>Personregister</h1>"
        + "".join(f"<p>Namn {i} (19{i}0–99), {i * 4}</p>" for i in range(40))
    )
    skip, _ = chapter_is_non_translatable(_xhtml(body), filename="index001.html")
    assert skip is True


def test_epub_type_index_still_skips_without_the_filename() -> None:
    """The corroboration only gates the *filename* layer. A publisher that
    marks the page up properly is unaffected, whatever the file is called."""
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">\n'
        '<head><title>Stub</title></head>\n'
        f'<body epub:type="index">{_prose()}</body>\n'
        '</html>\n'
    ).encode("utf-8")
    skip, reason = chapter_is_non_translatable(content, filename="ch09.xhtml")
    assert skip is True
    assert reason == "index"


def test_the_other_filename_substrings_are_untouched() -> None:
    """Only `index` was moved out of the plain substring list; the rest
    kept their 999-EPUB zero-false-positive record and must still fire on
    a body that looks like anything at all."""
    for name, expected in (
        ("OEBPS/endnotes.xhtml", "filename:endnotes"),
        ("footnotes_01.html", "filename:footnotes"),
        ("biblio.xhtml", "filename:biblio"),
        ("OPS/feedbooks.xml", "filename:feedbooks"),
    ):
        skip, reason = chapter_is_non_translatable(
            _xhtml(_prose()), filename=name,
        )
        assert skip is True, name
        assert reason == expected
