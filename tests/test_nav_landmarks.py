"""Tests for app/epub.py:read_nav_landmarks and chapter_is_non_translatable.

Covers:
  - Test A: synthetic EPUB modeled after Peepshow's nav.xhtml
    (landmarks-section nested in <body>, hrefs with `html/`
    subdirectory, fragment in one href). Verifies both that
    `read_nav_landmarks` resolves each href back to a chapter id with
    the right epub:type, AND that `chapter_is_non_translatable`
    returns the correct verdict for each Peepshow-relevant token.
    (Layer 1 — landmarks)
  - Test B: synthetic EPUB without a landmarks-section. The function
    must return an empty dict — never raise.
  - Test C: Layer 4 filename heuristic — publishers (e.g. Penguin
    Random House) that omit epub:type but use consistent naming.

The bug guarded against: discovered in the Sideshow finalize hang on
2026-05-06/07. nav.xhtml carried all chapter classification in a
landmarks-section, but the pipeline never read it. ch30 (a 567-entry
index) was sent to translation and triggered an 11h Mistral rescue loop.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from app.epub_backend import Book, read_book, documents


from app.epub import chapter_is_non_translatable, read_nav_landmarks
from tests.fixtures.build_epub import build_epub_with_landmarks


def _read_epub_bytes(epub_bytes: bytes) -> Book:
    """Write zip bytes to a tempfile and parse with ebooklib's reader.
    Mirrors how `app/epub.py:extract_chapters` handles real uploads."""
    with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as tmp:
        tmp.write(epub_bytes)
        tmp_path = Path(tmp.name)
    try:
        return read_book(tmp_path, ignore_ncx=True)
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def _resolve_id_for_href(book: Book, href: str) -> str | None:
    """Find the manifest item whose file_name suffix-matches `href`
    (after stripping a fragment), and return its id. Mirrors the
    resolution logic inside `read_nav_landmarks`."""
    path = href.split("#", 1)[0]
    for item in documents(book):
        fn = item.file_name or ""
        if fn.endswith(path) or path.endswith(fn):
            return item.get_id()
    return None


def test_read_nav_landmarks_with_complete_section() -> None:
    """A book whose nav.xhtml has a complete landmarks-section must:
      1. resolve every href back to its chapter id with the publisher's
         epub:type token, and
      2. drive `chapter_is_non_translatable` to skip the right ones
         (index, endnotes, backmatter) and translate the rest
         (acknowledgments, bodymatter)."""
    landmarks = [
        ("bodymatter", "html/ch01.xhtml", "Chapter 1"),
        ("acknowledgments", "html/ack.xhtml", "Acknowledgments"),
        ("backmatter", "about.xhtml", "About the Author"),  # no `html/` prefix
        ("endnotes", "html/notes.xhtml", "Notes"),
        ("index", "html/idx.xhtml#Ind1", "Index"),  # fragment must be stripped
    ]
    epub_bytes = build_epub_with_landmarks(landmarks)
    book = _read_epub_bytes(epub_bytes)

    landmark_map = read_nav_landmarks(book)

    # 1. Each landmark href resolves to the right chapter id with the
    #    right epub:type.
    for etype, href, _title in landmarks:
        chap_id = _resolve_id_for_href(book, href)
        assert chap_id is not None, f"Could not resolve href={href!r} to a chapter id"
        assert landmark_map.get(chap_id) == etype, (
            f"Expected landmark_map[{chap_id!r}] == {etype!r}, "
            f"got {landmark_map.get(chap_id)!r}"
        )

    # 2. chapter_is_non_translatable verdict-by-verdict, with neutral
    #    body bytes so Layer 1 (landmark_type) is the path under test.
    neutral_body = b"<html><body><p>x</p></body></html>"

    skip, reason = chapter_is_non_translatable(neutral_body, landmark_type="index")
    assert skip is True
    assert reason == "index"

    skip, reason = chapter_is_non_translatable(neutral_body, landmark_type="endnotes")
    assert skip is True
    assert reason == "endnotes"

    skip, reason = chapter_is_non_translatable(neutral_body, landmark_type="backmatter")
    assert skip is True
    assert reason is not None
    assert "ambiguous" in reason, (
        f"backmatter should be flagged ambiguous in reason; got {reason!r}"
    )

    # With skip_boilerplate=True (default), acknowledgments is skipped.
    skip, reason = chapter_is_non_translatable(
        neutral_body, landmark_type="acknowledgments"
    )
    assert skip is True
    assert reason == "acknowledgments"

    # With skip_boilerplate=False the user has opted in — translate it.
    skip, reason = chapter_is_non_translatable(
        neutral_body, landmark_type="acknowledgments", skip_boilerplate=False,
    )
    assert skip is False, (
        f"acknowledgments must be translated when skip_boilerplate=False, "
        f"got skip={skip} reason={reason!r}"
    )

    skip, reason = chapter_is_non_translatable(
        neutral_body, landmark_type="bodymatter"
    )
    assert skip is False, (
        f"bodymatter must be translated, got skip={skip} reason={reason!r}"
    )


def test_read_nav_landmarks_no_landmarks_section() -> None:
    """A book whose nav.xhtml has no `<nav epub:type="landmarks">` must
    return an empty dict — never raise. The pipeline relies on this
    graceful-empty contract to fall through to Lager 2 (per-chapter
    epub:type markup)."""
    epub_bytes = build_epub_with_landmarks([])
    book = _read_epub_bytes(epub_bytes)

    landmark_map = read_nav_landmarks(book)

    assert landmark_map == {}, (
        f"Expected empty dict for book without landmarks, got {landmark_map!r}"
    )


_NEUTRAL = b"<html><body><p>x</p></body></html>"


def test_filename_heuristic_prh_nts() -> None:
    """PRH/RH notes chapters use _nts_ separator convention and carry no
    epub:type markup. Layer 4 must detect them via the anchored pattern."""
    skip, reason = chapter_is_non_translatable(
        _NEUTRAL, filename="xhtml/sule_9780593593967_epub3_nts_r1.xhtml"
    )
    assert skip is True
    assert reason == "filename:nts"


def test_filename_heuristic_safe_substrings() -> None:
    """endnotes, footnotes, biblio substrings must trigger skip.

    `index` is deliberately absent: on the 1003-EPUB corpus the bare
    substring skipped 32 real prose chapters across 23 books, so it now
    requires body corroboration and cannot fire on a neutral stub. Its own
    contract lives in tests/test_index_filename_corroboration.py (E1)."""
    cases = [
        ("xhtml/endnotes.xhtml", "filename:endnotes"),
        ("text/footnotes-ch1.xhtml", "filename:footnotes"),
        ("xhtml/bibliography.xhtml", "filename:biblio"),
    ]
    for filename, expected_reason in cases:
        skip, reason = chapter_is_non_translatable(_NEUTRAL, filename=filename)
        assert skip is True, f"Expected skip for {filename!r}, got skip=False"
        assert reason == expected_reason, f"{filename!r}: expected {expected_reason!r}, got {reason!r}"


def test_filename_heuristic_no_false_positives() -> None:
    """Filenames that contain the letters but not the pattern must not skip."""
    safe_names = [
        "xhtml/contents.xhtml",              # contains 'nts' but not '_nts_'
        # "xhtml/acknowledgments.xhtml" — intentionally skipped by Layer 4b boilerplate
        "xhtml/chapter01.xhtml",             # normal chapter
        "xhtml/introduction.xhtml",          # contains 'index'? no
        "xhtml/hints.xhtml",                 # contains 'nts' but not '_nts_'
        # 'notes' with a prefix/suffix — translatable prose, must NOT skip
        "text/authors-notes.xhtml",          # Author's Notes foreword
        "text/Authors_Notes.xhtml",          # same, capitalized
        "text/translators-notes.xhtml",      # Translator's Notes — must translate
        "text/editorial-notes.xhtml",        # Editorial notes
        "text/sidenotes.xhtml",              # inline sidenotes (no word separator)
    ]
    for filename in safe_names:
        skip, reason = chapter_is_non_translatable(_NEUTRAL, filename=filename)
        assert skip is False, f"False positive for {filename!r}: skip=True reason={reason!r}"


def test_filename_heuristic_notes_exact_stem() -> None:
    """'Notes.xhtml' (standalone notes chapter) must be skipped via exact-stem
    rule. The word 'notes' with a prefix/suffix (authors-notes, sidenotes)
    must NOT be skipped — those are translatable prose (D-089 regression guard).
    """
    # Should skip: bare Notes.xhtml — virtually always an endnotes/references section
    for fname in ("text/Notes.xhtml", "notes.xhtml", "OEBPS/NOTES.XHTML"):
        skip, reason = chapter_is_non_translatable(_NEUTRAL, filename=fname)
        assert skip is True, f"Expected skip for {fname!r}, got False"
        assert reason == "filename:exact:notes", f"{fname!r}: reason={reason!r}"

    # Must NOT skip: notes with a prefix or suffix — translatable prose
    for fname in (
        "text/authors-notes.xhtml",
        "text/Authors_Notes.xhtml",
        "text/translators-notes.xhtml",
        "text/sidenotes.xhtml",
        "text/editorial-notes.xhtml",
        "text/note-to-reader.xhtml",     # singular 'note' — also safe
    ):
        skip, reason = chapter_is_non_translatable(_NEUTRAL, filename=fname)
        assert skip is False, (
            f"False positive for {fname!r}: skip=True reason={reason!r}. "
            "notes with a prefix/suffix is translatable prose — must not skip."
        )


def test_filename_heuristic_calibre_split_exempt() -> None:
    """Calibre's auto-split parts (e.g. `index_split_NNN.html`) must NOT trigger
    the sakregister filename heuristic — they are body splits, not a sakregister.

    Calibre splits large source HTML at ~260 KB; with the default intermediate
    stem "index.html" every part inherits the "index" prefix. Previously this
    false-matched the "index" substring rule and caused entire Calibre-converted
    EPUBs to be classified as 100% non-translatable.
    """
    cases = [
        "index_split_000.html",
        "index_split_013.html",
        "OEBPS/index_split_001.xhtml",
        "endnotes_split_004.html",     # paranoid: notes prefix + split
        "footnotes_split_002.xhtml",
        "bibliography_split_007.html",
    ]
    for filename in cases:
        skip, reason = chapter_is_non_translatable(_NEUTRAL, filename=filename)
        assert skip is False, (
            f"False positive for Calibre split {filename!r}: reason={reason!r}"
        )


def test_filename_heuristic_none_filename() -> None:
    """filename=None must not crash and must leave the result unchanged."""
    skip, reason = chapter_is_non_translatable(_NEUTRAL, filename=None)
    assert skip is False
    assert reason is None


def test_filename_heuristic_layer1_wins() -> None:
    """landmark_type takes priority over filename — Layer 1 before Layer 4."""
    # landmark says bodymatter (translatable) but filename says endnotes
    skip, reason = chapter_is_non_translatable(
        _NEUTRAL,
        landmark_type="bodymatter",
        filename="xhtml/endnotes.xhtml",
    )
    # bodymatter is not in NON_TRANSLATABLE_EPUB_TYPES, so falls through to filename
    assert skip is True
    assert reason == "filename:endnotes"

    # landmark says endnotes — skip regardless of filename
    skip, reason = chapter_is_non_translatable(
        _NEUTRAL,
        landmark_type="endnotes",
        filename="xhtml/chapter01.xhtml",
    )
    assert skip is True
    assert reason == "endnotes"


# ── D-096: heading-based skip-override tests ─────────────────────────────────

_PROSE_BODY = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
    * 40  # ~2 600 chars — well above the 10 K toc-mislabel threshold? No, need > 10K
)
# Build a body large enough to trigger the 10 K toc-mislabel threshold.
_LONG_PROSE = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 200  # ~11 400 chars


def _xhtml_with_heading(heading: str, body_text: str = _LONG_PROSE) -> bytes:
    """Return XHTML bytes with a single h1 and paragraph body."""
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<head><title>Test</title></head>"
        f"<body><h1>{heading}</h1><p>{body_text}</p></body>"
        "</html>"
    ).encode()


def _xhtml_with_epub_type(epub_type: str, heading: str, body_text: str = _LONG_PROSE) -> bytes:
    """Return XHTML bytes with epub:type on body and a heading."""
    _EPUB_NS = "http://www.idpf.org/2007/ops"
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"'
        f' xmlns:epub="{_EPUB_NS}">'
        "<head><title>Test</title></head>"
        f'<body epub:type="{epub_type}"><h1>{heading}</h1><p>{body_text}</p></body>'
        "</html>"
    ).encode()


def _xhtml_section_epub_type(epub_type: str, heading: str, body_text: str = _LONG_PROSE) -> bytes:
    """Return XHTML bytes with epub:type on a first-child section."""
    _EPUB_NS = "http://www.idpf.org/2007/ops"
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"'
        f' xmlns:epub="{_EPUB_NS}">'
        "<head><title>Test</title></head>"
        f'<body><section epub:type="{epub_type}"><h1>{heading}</h1><p>{body_text}</p></section></body>'
        "</html>"
    ).encode()


# ── toc whitelist override (D-096 commit 1) ──────────────────────────────────


def test_toc_landmark_long_prose_heading_rescued() -> None:
    """A chapter with landmark_type='toc', body > 10 K chars, and a prose
    heading (not in the nav whitelist) must be rescued and marked translatable.
    Reproduces Living Unbound — entire book labeled toc."""
    content = _xhtml_with_heading("Part One: Rising")
    skip, reason = chapter_is_non_translatable(content, landmark_type="toc")
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"


def test_toc_landmark_genuine_toc_still_skipped() -> None:
    """A genuine TOC chapter (heading='Contents', body short) must still skip."""
    short_toc = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
        "<body><h1>Contents</h1><nav><ul><li>Chapter 1</li></ul></nav></body></html>"
    ).encode()
    skip, reason = chapter_is_non_translatable(short_toc, landmark_type="toc")
    assert skip is True
    assert reason == "toc"


def test_toc_landmark_long_but_nav_heading_still_skipped() -> None:
    """Body > 10 K chars but heading IS in whitelist → still skipped (e.g.
    an unusually long table-of-contents document with heading 'Contents')."""
    content = _xhtml_with_heading("Contents")
    skip, reason = chapter_is_non_translatable(content, landmark_type="toc")
    assert skip is True
    assert reason == "toc"


def test_toc_body_epub_type_rescued() -> None:
    """epub:type='toc' on body element, prose heading → rescued."""
    content = _xhtml_with_epub_type("toc", "Introduction")
    skip, reason = chapter_is_non_translatable(content)
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"


def test_toc_section_epub_type_rescued() -> None:
    """epub:type='toc' on first section, prose heading → rescued."""
    content = _xhtml_section_epub_type("toc", "Foreword")
    skip, reason = chapter_is_non_translatable(content)
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"


def test_toc_short_body_not_rescued_regardless_of_heading() -> None:
    """Body ≤ 10 K chars with a prose heading — short enough to be a real
    navigation stub, so the override does NOT fire; it stays skipped."""
    short_content = _xhtml_with_heading("Introduction", body_text="Short nav doc.")
    skip, reason = chapter_is_non_translatable(short_content, landmark_type="toc")
    assert skip is True
    assert reason == "toc"


# ── footnotes/rearnotes prose-heading override (D-096 commit 2) ──────────────


def test_footnotes_landmark_prose_heading_rescued() -> None:
    """landmark_type='footnotes' with heading 'Introduction' → rescued.
    Reproduces Art of Statistics Introduction mislabeling."""
    content = _xhtml_with_heading("Introduction")
    skip, reason = chapter_is_non_translatable(content, landmark_type="footnotes")
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"


def test_rearnotes_landmark_epilogue_rescued() -> None:
    """landmark_type='rearnotes' with heading 'Epilogue' → rescued.
    Reproduces Science Frauds Epilogue mislabeling."""
    content = _xhtml_with_heading("Epilogue")
    skip, reason = chapter_is_non_translatable(content, landmark_type="rearnotes")
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"


def test_rearnotes_landmark_genuine_notes_still_skipped() -> None:
    """Genuine rearnotes (heading 'Notes', short citation body) must still skip."""
    notes_content = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
        "<body><h2>Notes</h2><ol><li>Smith 2020, p. 45.</li></ol></body></html>"
    ).encode()
    skip, reason = chapter_is_non_translatable(notes_content, landmark_type="rearnotes")
    assert skip is True
    assert reason == "rearnotes"


def test_footnotes_body_epub_type_rescued() -> None:
    """epub:type='footnotes' on body element, heading 'Foreword' → rescued."""
    content = _xhtml_with_epub_type("footnotes", "Foreword")
    skip, reason = chapter_is_non_translatable(content)
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"


def test_rearnotes_section_epub_type_rescued() -> None:
    """epub:type='rearnotes' on first section, heading 'Afterword' → rescued."""
    content = _xhtml_section_epub_type("rearnotes", "Afterword")
    skip, reason = chapter_is_non_translatable(content)
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"


def test_prose_headings_all_trigger_rescue() -> None:
    """All eight prose-section headings in _PROSE_SECTION_HEADINGS must rescue
    a footnotes-labeled chapter. Guards against missing entries."""
    headings = [
        "Introduction", "Foreword", "Preface", "Prologue",
        "Epilogue", "Afterword", "Author's Note", "Authors' Note",
    ]
    for heading in headings:
        content = _xhtml_with_heading(heading)
        skip, reason = chapter_is_non_translatable(content, landmark_type="footnotes")
        assert skip is False, (
            f"heading={heading!r}: expected translatable, got skip=True reason={reason!r}"
        )


# ── _nts_ source-note heading override (D-096 commit 3) ──────────────────────


def test_nts_source_note_heading_rescued() -> None:
    """A _nts_-named chapter with heading 'A Note on Sources' must be rescued.
    Confirmed on Stray Men and two other survey books."""
    content = _xhtml_with_heading("A Note on the Sources")
    skip, reason = chapter_is_non_translatable(
        content, filename="xhtml/book_9780593000000_epub3_nts_r1.xhtml"
    )
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"


def test_nts_citation_list_still_skipped() -> None:
    """A _nts_-named chapter with a non-source-note heading must still skip."""
    content = _xhtml_with_heading("Notes")
    skip, reason = chapter_is_non_translatable(
        content, filename="xhtml/sule_9780593593967_epub3_nts_r1.xhtml"
    )
    assert skip is True
    assert reason == "filename:nts"


def test_nts_sources_and_notes_heading_rescued() -> None:
    """'Sources and Notes' heading also triggers rescue."""
    content = _xhtml_with_heading("Sources and Notes")
    skip, reason = chapter_is_non_translatable(
        content, filename="xhtml/book_epub3_nts_r1.xhtml"
    )
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"


def test_nts_note_on_sources_heading_rescued() -> None:
    """'Note on Sources' (without 'a') triggers rescue."""
    content = _xhtml_with_heading("Note on Sources")
    skip, reason = chapter_is_non_translatable(
        content, filename="xhtml/book_epub3_nts_r1.xhtml"
    )
    assert skip is False, f"Expected translatable; got skip=True reason={reason!r}"
