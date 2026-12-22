"""Tests for jobs._resolve_translated_chapter_path.

The helper centralises the two-step lookup:
  1. Current naming: safe_id(chapter_id) + ".xhtml"
  2. Legacy naming: regex-sanitised stem + ".xhtml" (books translated before
     the MD5 suffix was added to safe_id)
"""
import re
from pathlib import Path

import pytest

from app.jobs import _resolve_translated_chapter_path
from app.storage import safe_id


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _legacy_sid(chapter_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", chapter_id) or "chapter"


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_returns_current_path_when_exists(tmp_path):
    chapter_id = "c01"
    sid = safe_id(chapter_id)
    f = tmp_path / f"{sid}.xhtml"
    f.write_text("<html/>", encoding="utf-8")

    result = _resolve_translated_chapter_path(tmp_path, chapter_id)
    assert result == f


def test_falls_back_to_legacy_when_current_missing(tmp_path):
    chapter_id = "c01"
    legacy = tmp_path / f"{_legacy_sid(chapter_id)}.xhtml"
    legacy.write_text("<html/>", encoding="utf-8")

    result = _resolve_translated_chapter_path(tmp_path, chapter_id)
    assert result == legacy


def test_returns_none_when_neither_exists(tmp_path):
    result = _resolve_translated_chapter_path(tmp_path, "c01")
    assert result is None


def test_prefers_current_over_legacy_when_both_exist(tmp_path):
    """If somehow both files exist, the current-naming path wins."""
    chapter_id = "c01"
    sid = safe_id(chapter_id)
    current = tmp_path / f"{sid}.xhtml"
    legacy = tmp_path / f"{_legacy_sid(chapter_id)}.xhtml"
    current.write_text("<html/>", encoding="utf-8")
    legacy.write_text("<html/>", encoding="utf-8")

    result = _resolve_translated_chapter_path(tmp_path, chapter_id)
    assert result == current


def test_handles_chapter_id_with_special_chars(tmp_path):
    """chapter_ids with slashes / dots / spaces sanitise correctly."""
    chapter_id = "part1/chapter 2.xhtml"
    sid = safe_id(chapter_id)
    f = tmp_path / f"{sid}.xhtml"
    f.write_text("<html/>", encoding="utf-8")

    result = _resolve_translated_chapter_path(tmp_path, chapter_id)
    assert result == f


def test_legacy_fallback_with_special_chars(tmp_path):
    chapter_id = "part1/chapter 2.xhtml"
    legacy = tmp_path / f"{_legacy_sid(chapter_id)}.xhtml"
    legacy.write_text("<html/>", encoding="utf-8")

    result = _resolve_translated_chapter_path(tmp_path, chapter_id)
    assert result == legacy


def test_empty_chapter_id_falls_back_to_chapter_sentinel(tmp_path):
    """Empty chapter_id → re.sub returns '' → 'chapter' sentinel is used."""
    chapter_id = ""
    legacy = tmp_path / "chapter.xhtml"
    legacy.write_text("<html/>", encoding="utf-8")

    result = _resolve_translated_chapter_path(tmp_path, chapter_id)
    assert result == legacy
