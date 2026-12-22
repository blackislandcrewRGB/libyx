"""Tests for the quote-typography persistence contract (app.storage).

The global UI flag is read only at translate-start and stamped into meta.json;
every finalize/polish read comes from meta.json, so polish inherits the
translation's choice and pre-feature books stay in canonical ASCII.
"""

from __future__ import annotations

import json
from pathlib import Path

import app.storage as storage
from app.storage import (
    BookPaths,
    load_meta,
    persist_book_quote_typography,
    read_ui_flag,
    resolve_book_quote_typography,
    save_meta,
)


def _paths(tmp_path: Path) -> BookPaths:
    return BookPaths(epub_id="t", root=tmp_path)


# ── persist / resolve round-trip ─────────────────────────────────────────────


def test_persist_and_resolve_true(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_quote_typography(p, True)
    assert load_meta(p)["quote_typography"] is True
    assert resolve_book_quote_typography(p) is True


def test_persist_and_resolve_false(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_quote_typography(p, False)
    assert resolve_book_quote_typography(p) is False


def test_persist_preserves_other_keys(tmp_path: Path):
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t", "title": "Book", "target_language": "German"})
    persist_book_quote_typography(p, True)
    persist_book_quote_typography(p, True)  # idempotent
    meta = load_meta(p)
    assert meta["quote_typography"] is True
    assert meta["title"] == "Book"
    assert meta["target_language"] == "German"


def test_resolve_fieldless_book_is_false(tmp_path: Path):
    # a book translated before the feature existed has no field → ASCII behaviour,
    # never retroactively retypeset
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t", "title": "Old Book"})
    assert resolve_book_quote_typography(p) is False


def test_resolve_missing_meta_is_false(tmp_path: Path):
    assert resolve_book_quote_typography(_paths(tmp_path)) is False


# ── read_ui_flag ─────────────────────────────────────────────────────────────


def test_read_ui_flag_true(tmp_path: Path, monkeypatch):
    (tmp_path / "ui_flags.json").write_text(json.dumps({"quote_typography": True}))
    monkeypatch.setattr(storage, "WORK_DIR", tmp_path)
    assert read_ui_flag("quote_typography") is True


def test_read_ui_flag_default_when_absent(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(storage, "WORK_DIR", tmp_path)  # no ui_flags.json
    assert read_ui_flag("quote_typography", default=False) is False
    (tmp_path / "ui_flags.json").write_text(json.dumps({"other": True}))
    assert read_ui_flag("quote_typography", default=False) is False  # key absent


def test_read_ui_flag_malformed_returns_default(tmp_path: Path, monkeypatch):
    (tmp_path / "ui_flags.json").write_text("{ not valid json")
    monkeypatch.setattr(storage, "WORK_DIR", tmp_path)
    assert read_ui_flag("quote_typography", default=False) is False
    # non-bool value → default (never coerce a string/number into a flag)
    (tmp_path / "ui_flags.json").write_text(json.dumps({"quote_typography": "yes"}))
    assert read_ui_flag("quote_typography", default=False) is False
