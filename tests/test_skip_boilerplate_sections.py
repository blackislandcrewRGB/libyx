"""Tests for boilerplate section skipping (Layer 4b of chapter_is_non_translatable).

Covers:
  - epub:type-based detection via _BOILERPLATE_EPUB_TYPES (acknowledgments)
  - TOC-title exact match via _BOILERPLATE_TITLE_STEMS
  - Filename substring match via _BOILERPLATE_FILENAME_SUBSTRINGS
  - skip_boilerplate=False disables all boilerplate checks
  - Dedication is NOT skipped (intentionally excluded from boilerplate stems)
  - Existing NON_TRANSLATABLE_EPUB_TYPES still fire regardless of skip_boilerplate
"""

from __future__ import annotations

import pytest

from app.epub import chapter_is_non_translatable


_EPUB_NS = "http://www.idpf.org/2007/ops"


def _xhtml(body_inner: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        f'<body>{body_inner}</body>\n'
        '</html>\n'
    ).encode("utf-8")


def _xhtml_with_epub_type(section_type: str, body_inner: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">\n'
        '<head><title>Stub</title></head>\n'
        f'<body><section epub:type="{section_type}">{body_inner}</section></body>\n'
        '</html>\n'
    ).encode("utf-8")


# ── epub:type detection (Layers 1-3 boilerplate extension) ───────────────────


def test_acknowledgments_epub_type_section_skipped_by_default() -> None:
    content = _xhtml_with_epub_type(
        "acknowledgments",
        "<p>Thanks to my editor, my agent, and my dog.</p>",
    )
    skip, reason = chapter_is_non_translatable(content, filename="ack.xhtml")
    assert skip is True
    assert reason == "acknowledgments"


def test_acknowledgments_epub_type_translated_when_opt_out() -> None:
    content = _xhtml_with_epub_type(
        "acknowledgments",
        "<p>Thanks to my editor, my agent, and my dog.</p>",
    )
    skip, _reason = chapter_is_non_translatable(
        content, filename="ack.xhtml", skip_boilerplate=False,
    )
    assert skip is False


def test_acknowledgements_british_spelling_epub_type_skipped() -> None:
    content = _xhtml_with_epub_type(
        "acknowledgements",
        "<p>The author wishes to thank…</p>",
    )
    skip, reason = chapter_is_non_translatable(content, filename="ack.xhtml")
    assert skip is True
    assert reason == "acknowledgements"


def test_acknowledgments_landmark_skipped_by_default() -> None:
    content = _xhtml("<p>Thanks to everyone.</p>")
    skip, reason = chapter_is_non_translatable(
        content, landmark_type="acknowledgments",
    )
    assert skip is True
    assert reason == "acknowledgments"


def test_acknowledgments_landmark_translated_when_opt_out() -> None:
    content = _xhtml("<p>Thanks to everyone.</p>")
    skip, _reason = chapter_is_non_translatable(
        content, landmark_type="acknowledgments", skip_boilerplate=False,
    )
    assert skip is False


# ── TOC title matching (Layer 4b) ────────────────────────────────────────────


@pytest.mark.parametrize("title", [
    "Acknowledgments",
    "Acknowledgements",
    "About the Author",
    "About the Authors",
    "About the Writer",
    "Contributors",
    "By the Same Author",
    "By the Same Authors",
    "Praise",
])
def test_boilerplate_toc_title_skipped(title: str) -> None:
    """Exact-match stems. 'Also by' / 'Praise for' style titles are
    covered by test_boilerplate_toc_title_prefix_skipped instead."""
    content = _xhtml("<p>Some content here.</p>")
    skip, reason = chapter_is_non_translatable(
        content, filename="section.xhtml", toc_title=title,
    )
    assert skip is True, f"Expected {title!r} to be skipped"
    assert reason and reason.startswith("boilerplate:title:")


def test_toc_title_case_insensitive() -> None:
    content = _xhtml("<p>Some content here.</p>")
    skip, reason = chapter_is_non_translatable(
        content, filename="section.xhtml", toc_title="ABOUT THE AUTHOR",
    )
    assert skip is True
    assert reason == "boilerplate:title:about the author"


# ── TOC-title prefix matching: the "{stem} {name}" pattern ───────────────────


@pytest.mark.parametrize("title,prefix", [
    ("Praise for 12% Calmer", "praise for"),
    ("Praise for THE PAMPERING OF THE MODERN MIND", "praise for"),
    ('Praise for "The Age of Spectator Commerce"', "praise for"),
    ("Advance Praise for Walking, Fast and Slow", "advance praise for"),
    ("ADVANCE PRAISE FOR THE BOOK", "advance praise for"),
    ("Acclaim for The Power of Soon", "acclaim for"),
    ("ACCLAIM FOR THIS NOVEL", "acclaim for"),
    ("Also by Will Storrow", "also by"),
    ("Also by Aleksandr Solovyov", "also by"),
    ("ALSO BY MARTA WELLING", "also by"),
    ("Other Books by Jakob Kornhill", "other books by"),
    ("Other Books by This Author", "other books by"),
])
def test_boilerplate_toc_title_prefix_skipped(title: str, prefix: str) -> None:
    content = _xhtml("<p>A blurb or a list of titles.</p>")
    skip, reason = chapter_is_non_translatable(
        content, filename="section.xhtml", toc_title=title,
    )
    assert skip is True, f"Expected {title!r} to be skipped"
    assert reason == f"boilerplate:title-prefix:{prefix}"


def test_bare_also_by_still_skipped_via_prefix() -> None:
    """'Also by' with no trailing name is subsumed by the prefix match."""
    content = _xhtml("<p>List.</p>")
    skip, reason = chapter_is_non_translatable(
        content, filename="s.xhtml", toc_title="Also by",
    )
    assert skip is True
    assert reason == "boilerplate:title-prefix:also by"


def test_toc_title_prefix_opt_out() -> None:
    content = _xhtml("<p>List.</p>")
    skip, _reason = chapter_is_non_translatable(
        content, filename="s.xhtml", toc_title="Also by Will Storrow",
        skip_boilerplate=False,
    )
    assert skip is False


def test_about_author_requires_exact_match_not_prefix() -> None:
    """about-author is exact-match only — 'About the Author's Craft' is a
    real chapter title and must NOT be caught by a prefix rule."""
    content = _xhtml("<p>An essay about the craft of writing.</p>")
    skip, _reason = chapter_is_non_translatable(
        content, filename="craft.xhtml",
        toc_title="About the Author's Craft",
    )
    assert skip is False


def test_in_praise_of_not_prefix_matched() -> None:
    """'In Praise of Slowness' must not match — the prefix is 'praise for',
    and this title neither starts with it nor equals the bare 'praise' stem."""
    content = _xhtml("<p>An essay in praise of a slower life.</p>")
    skip, _reason = chapter_is_non_translatable(
        content, filename="ch04.xhtml", toc_title="In Praise of Slowness",
    )
    assert skip is False


def test_toc_title_strips_whitespace() -> None:
    content = _xhtml("<p>Content.</p>")
    skip, _reason = chapter_is_non_translatable(
        content, filename="s.xhtml", toc_title="  Acknowledgments  ",
    )
    assert skip is True


def test_dedication_not_skipped() -> None:
    """Dedication is intentionally kept translatable — short, meaningful prose."""
    content = _xhtml("<p>For my mother.</p>")
    skip, _reason = chapter_is_non_translatable(
        content, filename="dedication.xhtml", toc_title="Dedication",
    )
    assert skip is False


def test_chapter_one_not_skipped() -> None:
    content = _xhtml("<p>It was a dark and stormy night.</p>")
    skip, _reason = chapter_is_non_translatable(
        content, filename="ch01.xhtml", toc_title="Chapter 1",
    )
    assert skip is False


def test_authors_note_not_skipped_by_title() -> None:
    """'About the Author's Craft' should NOT match 'about the author' (no substring)."""
    content = _xhtml("<p>Prose about craft.</p>")
    skip, _reason = chapter_is_non_translatable(
        content, filename="craft.xhtml", toc_title="About the Author's Craft",
    )
    assert skip is False


def test_boilerplate_title_opt_out() -> None:
    content = _xhtml("<p>Thanks to everyone.</p>")
    skip, _reason = chapter_is_non_translatable(
        content,
        filename="ack.xhtml",
        toc_title="Acknowledgments",
        skip_boilerplate=False,
    )
    assert skip is False


# ── Filename detection (Layer 4b) ─────────────────────────────────────────────


@pytest.mark.parametrize("filename", [
    "text/acknowledgment.xhtml",
    "text/acknowledgements.xhtml",
    "OEBPS/about_the_author.xhtml",
    "text/about-the-author.xhtml",
    "text/aboutauthor.xhtml",
    "text/abouttheauthor.xhtml",
    "text/also_by.xhtml",
    "text/also-by.xhtml",
    "text/alsoby.xhtml",
    "text/praise_for.xhtml",
    "text/praise-for.xhtml",
    "text/praisefor.xhtml",
    "text/_contributors.xhtml",
])
def test_boilerplate_filename_skipped(filename: str) -> None:
    content = _xhtml("<p>Some content here.</p>")
    skip, reason = chapter_is_non_translatable(content, filename=filename)
    assert skip is True, f"Expected {filename!r} to be skipped"
    assert reason and reason.startswith("boilerplate:filename:")


def test_boilerplate_filename_opt_out() -> None:
    content = _xhtml("<p>Content.</p>")
    skip, _reason = chapter_is_non_translatable(
        content, filename="text/acknowledgment.xhtml", skip_boilerplate=False,
    )
    assert skip is False


# ── Layer precedence ──────────────────────────────────────────────────────────


def test_non_translatable_epub_type_unaffected_by_skip_boilerplate_false() -> None:
    """NON_TRANSLATABLE_EPUB_TYPES (index, copyright, etc.) always fire,
    regardless of skip_boilerplate."""
    content = _xhtml_with_epub_type("copyright-page", "<p>© 2025 Publisher.</p>")
    skip, reason = chapter_is_non_translatable(
        content, filename="copyright.xhtml", skip_boilerplate=False,
    )
    assert skip is True
    assert reason == "copyright-page"


def test_boilerplate_epub_type_fires_before_filename_layer() -> None:
    """When both epub:type=acknowledgments and a boilerplate filename match,
    the epub:type layer (3) fires first and gives the more precise reason."""
    content = _xhtml_with_epub_type(
        "acknowledgments", "<p>Thanks.</p>",
    )
    skip, reason = chapter_is_non_translatable(
        content, filename="text/acknowledgment.xhtml",
    )
    assert skip is True
    assert reason == "acknowledgments"
