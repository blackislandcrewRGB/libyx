"""Tests for Fix D — EPUB 2 OPF `<guide>` fallback in read_nav_landmarks.

A scan of 999 user-collection EPUBs found 16% with EPUB 3 landmarks
and 82% with EPUB 2 guide. Combined coverage: 97.9%. Without the
fallback, only 16% of the collection benefits from publisher-supplied
chapter classification. With the fallback, ch30-style 567-paragraph
indexes in EPUB 2 books are caught and skipped before the rescue loop
triggers.

Run with: python3 -m pytest tests/test_opf_guide_fallback.py -v
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from app.epub_backend import Book, read_book, new_book, documents

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.epub import (  # noqa: E402
    _GUIDE_TYPE_TO_LANDMARK_TYPE,
    _read_opf_guide,
    chapter_is_non_translatable,
    read_nav_landmarks,
)


def _read_epub_bytes(epub_bytes: bytes) -> Book:
    """Mirror tests/test_nav_landmarks.py:_read_epub_bytes."""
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


# ── Source-priority: landmarks wins over guide ──────────────────────────


def test_landmarks_take_priority_over_guide() -> None:
    """When BOTH `<nav epub:type="landmarks">` and `<guide>` are
    present, the EPUB 3 landmarks reading must win — guide is fallback,
    not augmentation. Protects existing EPUB 3 behavior from regression."""
    landmarks = [
        ("bodymatter", "html/ch01.xhtml", "Chapter 1"),
        ("index", "html/idx.xhtml", "Index"),
    ]
    # Guide says ch01 is the cover (wrong) and idx is bodymatter (wrong) —
    # if guide were merged, the result would mis-classify both.
    guide_entries = [
        ("cover", "html/ch01.xhtml", "Chapter 1"),
        ("text", "html/idx.xhtml", "Index"),
    ]
    epub_bytes = build_epub_with_landmarks(
        landmarks, guide_entries=guide_entries,
    )
    book = _read_epub_bytes(epub_bytes)

    result = read_nav_landmarks(book)

    # Find the chapter ids by suffix-matching href against item file_name.

    by_path = {
        item.file_name.split("/")[-1]: item.get_id()
        for item in documents(book)
    }
    ch01_id = by_path.get("ch01.xhtml")
    idx_id = by_path.get("idx.xhtml")
    assert ch01_id is not None and idx_id is not None
    assert result[ch01_id] == "bodymatter", (
        "landmarks should win over guide; got "
        f"{result.get(ch01_id)!r} for ch01"
    )
    assert result[idx_id] == "index", (
        f"landmarks should win over guide; got {result.get(idx_id)!r} for idx"
    )


# ── Guide as fallback when landmarks empty ──────────────────────────────


def test_guide_used_as_fallback_when_no_landmarks() -> None:
    """The 82% of EPUB 2 books that ship `<guide>` but no nav landmarks
    must get publisher-classified chapter info via the fallback. Each
    EPUB 2 type maps to its EPUB 3 SSV-equivalent."""
    guide_entries = [
        ("text", "html/ch01.xhtml", "Chapter 1"),
        ("cover", "html/cover.xhtml", "Cover"),
        ("toc", "html/toc.xhtml", "Table of Contents"),
        ("index", "html/idx.xhtml", "Index"),
        ("acknowledgements", "html/ack.xhtml", "Acknowledgements"),
        ("title-page", "html/title.xhtml", "Title Page"),
    ]
    epub_bytes = build_epub_with_landmarks(
        [], guide_entries=guide_entries,
    )
    book = _read_epub_bytes(epub_bytes)

    result = read_nav_landmarks(book)

    # All six guide entries land in the result, with EPUB 3-equivalent tokens.

    by_path = {
        item.file_name.split("/")[-1]: item.get_id()
        for item in documents(book)
    }
    expected = {
        "ch01.xhtml":   "bodymatter",
        "cover.xhtml":  "cover",
        "toc.xhtml":    "toc",
        "idx.xhtml":    "index",
        "ack.xhtml":    "acknowledgments",  # UK→US normalisation
        "title.xhtml":  "titlepage",        # hyphen stripped
    }
    for filename, expected_token in expected.items():
        chap_id = by_path[filename]
        assert result[chap_id] == expected_token, (
            f"{filename}: expected {expected_token!r}, got {result.get(chap_id)!r}"
        )


def test_no_landmarks_no_guide_returns_empty_dict() -> None:
    """The ~2% of books with neither metadata source must produce an
    empty dict, not raise. Caller falls through to per-chapter markup
    or default-translate."""
    epub_bytes = build_epub_with_landmarks([])
    book = _read_epub_bytes(epub_bytes)

    assert read_nav_landmarks(book) == {}


# ── Type-mapping: every entry in _GUIDE_TYPE_TO_LANDMARK_TYPE ───────────


@pytest.mark.parametrize("guide_type,expected_landmark", [
    ("text",             "bodymatter"),
    ("start",            "bodymatter"),
    ("cover",            "cover"),
    ("toc",              "toc"),
    ("title-page",       "titlepage"),
    ("copyright-page",   "copyright-page"),
    ("copyright",        "copyright-page"),
    ("index",            "index"),
    ("bibliography",     "bibliography"),
    ("glossary",         "glossary"),
    ("acknowledgements", "acknowledgments"),
    ("acknowledgments",  "acknowledgments"),
    ("dedication",       "dedication"),
    ("foreword",         "foreword"),
    ("preface",          "preface"),
    ("epigraph",         "epigraph"),
    ("loi",              "loi"),
    ("lot",              "lot"),
    ("notes",            "notes"),
])
def test_guide_type_mapping(guide_type: str, expected_landmark: str) -> None:
    """Every documented mapping in _GUIDE_TYPE_TO_LANDMARK_TYPE must
    actually translate as documented."""
    epub_bytes = build_epub_with_landmarks(
        [], guide_entries=[(guide_type, "html/x.xhtml", "Test")],
    )
    book = _read_epub_bytes(epub_bytes)
    result = read_nav_landmarks(book)
    assert len(result) == 1
    assert next(iter(result.values())) == expected_landmark


def test_guide_type_mapping_is_case_insensitive() -> None:
    """Real EPUBs in the wild emit `Cover`, `COVER`, `Title-Page`, etc.
    with mixed casing. The fallback must lowercase before lookup."""
    epub_bytes = build_epub_with_landmarks(
        [],
        guide_entries=[
            ("Cover",      "html/c.xhtml",     "Cover"),
            ("Title-Page", "html/title.xhtml", "Title"),
            ("INDEX",      "html/idx.xhtml",   "Index"),
        ],
    )
    book = _read_epub_bytes(epub_bytes)
    result = read_nav_landmarks(book)
    assert sorted(result.values()) == ["cover", "index", "titlepage"]


# ── Unknown / vendor-specific / namespaced types ────────────────────────


def test_unknown_guide_type_logs_warning_and_drops_entry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unrecognised guide type must not crash. It must log a single
    warning per process (deduped via _warned_unknown_guide_types) and
    drop the entry from the returned dict."""
    # Reset the module-level dedup set so this test is order-independent.
    from app.epub import _warned_unknown_guide_types
    _warned_unknown_guide_types.discard("nonsense-type")

    epub_bytes = build_epub_with_landmarks(
        [],
        guide_entries=[
            ("text",          "html/ch01.xhtml", "Chapter 1"),
            ("nonsense-type", "html/wat.xhtml",  "Mystery"),
        ],
    )
    book = _read_epub_bytes(epub_bytes)

    with caplog.at_level(logging.WARNING, logger="app.epub"):
        result = read_nav_landmarks(book)

    # The known entry survives; the unknown one is dropped.
    assert "bodymatter" in result.values()
    assert all(v != "nonsense-type" for v in result.values())

    matches = [
        r for r in caplog.records
        if "Unknown <guide> type" in r.getMessage()
    ]
    assert matches, "Unknown type must produce a warning"
    assert "nonsense-type" in matches[0].getMessage()


def test_other_dot_namespaced_types_are_silently_ignored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """OPF 2.0.1 explicitly allows publisher-specific extensions under
    the `other.*` prefix. They're semantically opaque to us — drop
    them without a warning."""
    epub_bytes = build_epub_with_landmarks(
        [],
        guide_entries=[
            ("text",                 "html/ch01.xhtml", "Chapter 1"),
            ("other.publisherthing", "html/x.xhtml",    "Vendor extension"),
        ],
    )
    book = _read_epub_bytes(epub_bytes)

    with caplog.at_level(logging.WARNING, logger="app.epub"):
        result = read_nav_landmarks(book)

    # Bodymatter gets through; other.* is dropped silently.
    assert any(v == "bodymatter" for v in result.values())
    matches = [
        r for r in caplog.records
        if "Unknown <guide> type" in r.getMessage()
        and "other.publisherthing" in r.getMessage()
    ]
    assert matches == [], (
        "other.* prefix should be silently dropped, no warning expected"
    )


def test_kindle_specific_types_are_silently_ignored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """thumbimagestandard / coverimagestandard appear in Kindle-converted
    EPUBs but aren't in any public spec. Drop without a warning."""
    epub_bytes = build_epub_with_landmarks(
        [],
        guide_entries=[
            ("text",                  "html/ch01.xhtml", "Chapter 1"),
            ("thumbimagestandard",    "html/t.xhtml",    "Thumbnail"),
            ("coverimagestandard",    "html/c.xhtml",    "Cover image"),
        ],
    )
    book = _read_epub_bytes(epub_bytes)

    with caplog.at_level(logging.WARNING, logger="app.epub"):
        result = read_nav_landmarks(book)

    matches = [
        r for r in caplog.records
        if "Unknown <guide> type" in r.getMessage()
    ]
    assert matches == [], (
        "Kindle-specific types should be silently dropped; got "
        f"{[r.getMessage() for r in matches]!r}"
    )


# ── End-to-end: chapter_is_non_translatable consumes guide-derived map ──


def test_guide_derived_map_drives_skip_decisions() -> None:
    """The whole point: an EPUB 2 book with index-via-guide must get
    its index-chapter skipped by `chapter_is_non_translatable` exactly
    the same way an EPUB 3 book would. Layer 1 (landmark_type) is the
    test path — body/section markup is neutral here."""
    epub_bytes = build_epub_with_landmarks(
        [],
        guide_entries=[
            ("text",  "html/ch01.xhtml", "Chapter 1"),
            ("index", "html/idx.xhtml",  "Index"),
            ("toc",   "html/toc.xhtml",  "TOC"),
        ],
    )
    book = _read_epub_bytes(epub_bytes)
    landmark_map = read_nav_landmarks(book)

    by_path = {
        item.file_name.split("/")[-1]: item.get_id()
        for item in documents(book)
    }

    neutral = b"<html><body><p>x</p></body></html>"

    skip, reason = chapter_is_non_translatable(
        neutral, landmark_type=landmark_map[by_path["ch01.xhtml"]],
    )
    assert (skip, reason) == (False, None), (
        f"bodymatter must translate; got skip={skip} reason={reason!r}"
    )

    skip, reason = chapter_is_non_translatable(
        neutral, landmark_type=landmark_map[by_path["idx.xhtml"]],
    )
    assert skip is True
    assert reason == "index"

    skip, reason = chapter_is_non_translatable(
        neutral, landmark_type=landmark_map[by_path["toc.xhtml"]],
    )
    assert skip is True
    assert reason == "toc"


# ── _read_opf_guide unit (graceful when book.guide is unset) ────────────


def test_read_opf_guide_handles_book_with_no_guide_attribute() -> None:
    """A book object that doesn't have a populated `.guide` (newly
    constructed, or read from a malformed OPF where ebooklib left it
    empty) must produce an empty dict, not raise."""
    book = new_book()
    assert _read_opf_guide(book) == {}


def test_read_opf_guide_handles_malformed_guide_entries() -> None:
    """Defensive: book.guide should always be list-of-dicts, but if
    something publishes `[None, {"href": "x"}]` we must drop those
    entries and not crash."""
    book = new_book()
    book.guide = [
        None,                               # not a dict — drop
        {"href": "x.xhtml"},                # missing type — drop
        {"type": "text"},                   # missing href — drop
        {"type": "", "href": "x.xhtml"},    # empty type — drop
    ]
    assert _read_opf_guide(book) == {}
