"""Tests for `_resolve_href_to_chapter_id` in `app.epub`.

Covers:
1. Case-insensitive matching — landmark "cover" vs file_name "Cover.xhtml"
2. Longest-match disambiguation when multiple items share a suffix
3. Bidirectional endswith — both href-contains-filename and filename-contains-href
4. Edge cases: empty href, None-equivalent, no match, fragment-only href
5. Regression: the exact mix-cased Cover case documented in CLAUDE.md
"""

from __future__ import annotations

import types
from unittest.mock import MagicMock

from app.epub_backend import Book, Document


from app.epub import _resolve_href_to_chapter_id


# ── helpers ───────────────────────────────────────────────────────────────────


def _make_item(file_name: str, item_id: str) -> Document:
    """Return a minimal EpubHtml mock with the given file_name and id."""
    item = MagicMock(spec=Document)
    item.file_name = file_name
    item.get_id.return_value = item_id
    return item


def _make_book(*items: Document) -> Book:
    """Return a book mock whose get_items_of_type returns *items*."""
    book = MagicMock(spec=Book)
    book.get_items_of_type.return_value = list(items)
    return book


# ── 1. Case-insensitive matching ──────────────────────────────────────────────


def test_lowercase_href_matches_mixed_case_filename() -> None:
    """href 'cover.xhtml' should match file_name 'OEBPS/Cover.xhtml'."""
    item = _make_item("OEBPS/Cover.xhtml", "cover-item")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "cover.xhtml") == "cover-item"


def test_uppercase_href_matches_lowercase_filename() -> None:
    """href 'Cover.xhtml' should match file_name 'OEBPS/cover.xhtml'."""
    item = _make_item("OEBPS/cover.xhtml", "cover-item")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "Cover.xhtml") == "cover-item"


def test_allcaps_href_matches_lowercase_filename() -> None:
    """href 'COVER.XHTML' should match file_name 'OEBPS/Cover.xhtml'."""
    item = _make_item("OEBPS/Cover.xhtml", "cover-item")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "COVER.XHTML") == "cover-item"


def test_case_insensitive_does_not_cross_item_boundary() -> None:
    """Each item is still matched individually; wrong filename → None."""
    item = _make_item("OEBPS/chapter1.xhtml", "ch1")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "Cover.xhtml") is None


# ── 2. Longest-match disambiguation ───────────────────────────────────────────


def test_longest_match_wins_for_ambiguous_suffix() -> None:
    """When 'OEBPS/chapters/ch1.xhtml' and 'extras/ch1.xhtml' both end with
    'ch1.xhtml', the item with the longer file_name wins."""
    short_item = _make_item("extras/ch1.xhtml", "extra-ch1")
    long_item = _make_item("OEBPS/chapters/ch1.xhtml", "oebps-ch1")
    # Put shorter item first — ordering must not affect result
    book = _make_book(short_item, long_item)
    result = _resolve_href_to_chapter_id(book, "ch1.xhtml")
    assert result == "oebps-ch1"


def test_longest_match_stable_regardless_of_iteration_order() -> None:
    """Iteration order reversal must not change result — sort is stable."""
    short_item = _make_item("extras/ch1.xhtml", "extra-ch1")
    long_item = _make_item("OEBPS/chapters/ch1.xhtml", "oebps-ch1")
    # Reverse order this time
    book = _make_book(long_item, short_item)
    result = _resolve_href_to_chapter_id(book, "ch1.xhtml")
    assert result == "oebps-ch1"


def test_single_candidate_returned_without_ambiguity() -> None:
    """When only one item matches, return it directly (no sorting edge-case)."""
    item = _make_item("OEBPS/chapter1.xhtml", "ch1")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "chapter1.xhtml") == "ch1"


# ── 3. Bidirectional endswith ──────────────────────────────────────────────────


def test_href_longer_than_filename_item_is_suffix_of_href() -> None:
    """href 'OEBPS/chapters/foreword.xhtml' should match item with
    file_name 'foreword.xhtml' (item-name is a suffix of the href)."""
    item = _make_item("foreword.xhtml", "foreword")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "OEBPS/chapters/foreword.xhtml") == "foreword"


def test_href_shorter_than_filename_href_is_suffix_of_item() -> None:
    """href 'intro.xhtml' should match item with file_name
    'OEBPS/intro.xhtml' (href is a suffix of the item name)."""
    item = _make_item("OEBPS/intro.xhtml", "intro")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "intro.xhtml") == "intro"


def test_bidirectional_case_insensitive_combined() -> None:
    """Full path href, mixed case, item is suffix of href. Both must cooperate."""
    item = _make_item("Copyright.xhtml", "copyright")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "OEBPS/copyright.XHTML") == "copyright"


# ── 4. Edge cases ─────────────────────────────────────────────────────────────


def test_empty_href_returns_none() -> None:
    """Empty string href → None."""
    item = _make_item("OEBPS/chapter1.xhtml", "ch1")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "") is None


def test_fragment_only_href_returns_none() -> None:
    """href '#section1' — path after stripping fragment is empty → None."""
    item = _make_item("OEBPS/chapter1.xhtml", "ch1")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "#section1") is None


def test_href_with_fragment_strips_fragment_before_match() -> None:
    """href 'chapter1.xhtml#section2' → matches 'OEBPS/chapter1.xhtml'."""
    item = _make_item("OEBPS/chapter1.xhtml", "ch1")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "chapter1.xhtml#section2") == "ch1"


def test_no_match_returns_none() -> None:
    """href 'nonexistent.xhtml' with no matching items → None."""
    item = _make_item("OEBPS/chapter1.xhtml", "ch1")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "nonexistent.xhtml") is None


def test_empty_book_returns_none() -> None:
    """No items in book → None regardless of href."""
    book = _make_book()
    assert _resolve_href_to_chapter_id(book, "chapter1.xhtml") is None


def test_item_with_empty_filename_skipped() -> None:
    """Items with empty file_name are skipped gracefully."""
    empty_item = _make_item("", "empty")
    good_item = _make_item("OEBPS/chapter1.xhtml", "ch1")
    book = _make_book(empty_item, good_item)
    assert _resolve_href_to_chapter_id(book, "chapter1.xhtml") == "ch1"


# ── 5. Regression: Cover vs cover (CLAUDE.md documented case) ────────────────


def test_regression_cover_landmark_mixed_case() -> None:
    """Landmark href 'cover' (from <a epub:type='cover' href='cover'>) must
    match manifest item with file_name 'OEBPS/Cover.xhtml'.

    This is the exact case documented in CLAUDE.md under 'Key learnings':
    'Case-insensitive matching for EPUB metadata. Real-world EPUBs emit
    Cover, COVER, Title-Page etc. with mixed casing.'
    """
    cover = _make_item("OEBPS/Cover.xhtml", "cover-id")
    chapter = _make_item("OEBPS/chapter1.xhtml", "ch1-id")
    copyright_ = _make_item("OEBPS/copyright.xhtml", "copyright-id")
    book = _make_book(cover, chapter, copyright_)

    # Landmark emits lowercase href
    assert _resolve_href_to_chapter_id(book, "cover.xhtml") == "cover-id"
    # Landmark emits original mixed-case href
    assert _resolve_href_to_chapter_id(book, "Cover.xhtml") == "cover-id"
    # ALL-CAPS variant
    assert _resolve_href_to_chapter_id(book, "COVER.XHTML") == "cover-id"


def test_regression_title_page_mixed_case() -> None:
    """'Title-Page.xhtml' in manifest vs 'title-page.xhtml' in landmark href."""
    item = _make_item("OEBPS/Title-Page.xhtml", "title-page-id")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "title-page.xhtml") == "title-page-id"
