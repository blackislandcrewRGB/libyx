"""Tests for polish target-language persistence + resolution (app.storage).

Polish must run in the language a book was translated INTO — never re-chosen
in the UI or hard-coded. Translate persists the language to meta.json; polish
recovers it authoritatively (with legacy fallbacks). These guard that chain.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.storage import (
    BookPaths,
    load_meta,
    persist_book_target_language,
    resolve_polish_target_language,
    save_meta,
)


def _paths(tmp_path: Path) -> BookPaths:
    return BookPaths(epub_id="t", root=tmp_path)


# ── persist_book_target_language ────────────────────────────────────────────


def test_persist_writes_target_language(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_target_language(p, "German")
    assert load_meta(p)["target_language"] == "German"


def test_persist_is_idempotent_and_preserves_other_keys(tmp_path: Path):
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t", "title": "Book", "language": "en"})
    persist_book_target_language(p, "French")
    persist_book_target_language(p, "French")  # no-op second time
    meta = load_meta(p)
    assert meta["target_language"] == "French"
    assert meta["title"] == "Book"          # existing keys untouched
    assert meta["language"] == "en"         # source language not clobbered


def test_persist_ignores_empty_language(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_target_language(p, "   ")
    assert "target_language" not in load_meta(p)


def test_persist_strips_whitespace(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_target_language(p, "  Spanish  ")
    assert load_meta(p)["target_language"] == "Spanish"


# ── resolve_polish_target_language ──────────────────────────────────────────


def test_resolve_prefers_meta_target_language(tmp_path: Path):
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t", "target_language": "Japanese",
                  "output_filename": "Book (German).epub"})  # meta wins over filename
    assert resolve_polish_target_language(p, "Swedish") == "Japanese"


def test_resolve_falls_back_to_output_filename(tmp_path: Path):
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t", "output_filename": "Tolstoy - War (German).epub"})
    assert resolve_polish_target_language(p, "Swedish") == "German"


def test_resolve_parses_language_before_polished_marker(tmp_path: Path):
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t",
                  "polish_output_filename": "Tolstoy - War (German) (Polished).epub"})
    # The (Polished) marker must not be mistaken for the language.
    assert resolve_polish_target_language(p, "Swedish") == "German"


def test_resolve_uses_fallback_when_nothing_recorded(tmp_path: Path):
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t", "title": "Book"})  # no language, no filename
    assert resolve_polish_target_language(p, "Italian") == "Italian"


def test_resolve_returns_nothing_rather_than_guessing(tmp_path: Path):
    """This used to answer "Swedish" — the developer's own language, which for
    everyone else could only ever be wrong, and wrong invisibly.

    It mattered more here than at the front door: the polish job PERSISTS
    whatever this returns (`persist_book_target_language`), so the guess became
    the book's own answer to the question and every later pass agreed with it.

    Measured over the real 112-book library when this changed: 33 books reach
    this branch, but 31 of them were never translated, so polish is unreachable
    for them — it fires for 2, both aborted mid-run.
    """
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t"})
    assert resolve_polish_target_language(p, "") == ""


def test_a_caller_supplied_fallback_is_still_honoured(tmp_path: Path):
    """Step 3 is unchanged: the UI's own choice is a real answer, not a guess."""
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t"})
    assert resolve_polish_target_language(p, "Icelandic") == "Icelandic"


def test_resolve_handles_title_with_parentheses(tmp_path: Path):
    # Title itself contains parens; the language suffix is still the last group.
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t",
                  "output_filename": "Book (Special Edition) (Norwegian).epub"})
    assert resolve_polish_target_language(p, "Swedish") == "Norwegian"


def test_persist_then_resolve_roundtrip(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_target_language(p, "Dutch")
    assert resolve_polish_target_language(p, "Swedish") == "Dutch"
