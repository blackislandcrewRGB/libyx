"""Tests for the chapter-selection persistence contract (G2).

The chapter picker's deviations are stamped into meta.json at translate-start
(realtime and batch), so a later resume/reuse run can restore the picker to what
the user chose instead of resetting to the heuristic defaults. The assess-by-id
path reads them back and attaches them to the report; a fresh local-file drop
(path is not a registered ``source.epub``) never picks up a stored selection.
"""

from __future__ import annotations

from pathlib import Path

import cli.sidecar as sidecar
from app.storage import (
    BookPaths,
    invalidate_changed_chapter_overrides,
    load_meta,
    persist_book_chapter_overrides,
    read_book_chapter_overrides,
    safe_id,
    save_meta,
)


def _paths(tmp_path: Path) -> BookPaths:
    return BookPaths(epub_id="t", root=tmp_path)


def _write_chapter(p: BookPaths, cid: str) -> Path:
    """Write a chapter .xhtml + .summary as a prior run would have."""
    p.chapters.mkdir(parents=True, exist_ok=True)
    f = p.chapters / f"{safe_id(cid)}.xhtml"
    f.write_bytes(b"<html/>")
    (p.chapters / f"{safe_id(cid)}.summary").write_text("s", encoding="utf-8")
    return f


# ── persist / read round-trip ────────────────────────────────────────────────


def test_persist_and_read_round_trip(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_chapter_overrides(p, {"ch1": False, "cover": True})
    assert read_book_chapter_overrides(p) == {"ch1": False, "cover": True}


def test_none_clears_stored_selection(tmp_path: Path):
    """A run that resets to all-defaults (None) must not leave a stale selection
    behind for the next resume to restore."""
    p = _paths(tmp_path)
    persist_book_chapter_overrides(p, {"ch1": False})
    persist_book_chapter_overrides(p, None)
    assert read_book_chapter_overrides(p) == {}
    assert "chapter_overrides" not in load_meta(p)


def test_empty_map_clears_like_none(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_chapter_overrides(p, {"ch1": False})
    persist_book_chapter_overrides(p, {})
    assert read_book_chapter_overrides(p) == {}


def test_persist_preserves_other_keys(tmp_path: Path):
    p = _paths(tmp_path)
    save_meta(p, {"epub_id": "t", "title": "Book", "target_language": "German"})
    persist_book_chapter_overrides(p, {"ch1": False})
    persist_book_chapter_overrides(p, {"ch1": False})  # idempotent
    meta = load_meta(p)
    assert meta["chapter_overrides"] == {"ch1": False}
    assert meta["title"] == "Book"
    assert meta["target_language"] == "German"


def test_read_fieldless_book_is_empty(tmp_path: Path):
    assert read_book_chapter_overrides(_paths(tmp_path)) == {}


def test_values_coerced_to_bool(tmp_path: Path):
    p = _paths(tmp_path)
    # A hand-edited / legacy meta.json with truthy-but-not-bool values.
    save_meta(p, {"epub_id": "t", "chapter_overrides": {"ch1": 0, "ch2": 1}})
    assert read_book_chapter_overrides(p) == {"ch1": False, "ch2": True}


# ── assess-restore helper (registered book vs fresh drop) ────────────────────


def test_assess_helper_reads_registered_book(tmp_path: Path):
    root = tmp_path / "abc123"
    root.mkdir()
    (root / "source.epub").write_bytes(b"x")
    persist_book_chapter_overrides(BookPaths(epub_id="abc123", root=root),
                                   {"ch1": False})
    got = sidecar._load_persisted_chapter_overrides_for_assess(
        str(root / "source.epub"))
    assert got == {"ch1": False}


def test_assess_helper_ignores_fresh_drop(tmp_path: Path):
    """A dropped local file (arbitrary name in Downloads) must never restore a
    stored selection, even if a meta.json happens to sit beside it."""
    root = tmp_path / "abc123"
    root.mkdir()
    persist_book_chapter_overrides(BookPaths(epub_id="abc123", root=root),
                                   {"ch1": False})
    got = sidecar._load_persisted_chapter_overrides_for_assess(
        str(root / "Some Downloaded Book.epub"))
    assert got == {}


def test_assess_helper_missing_meta_is_empty(tmp_path: Path):
    root = tmp_path / "abc123"
    root.mkdir()
    (root / "source.epub").write_bytes(b"x")
    got = sidecar._load_persisted_chapter_overrides_for_assess(
        str(root / "source.epub"))
    assert got == {}


# ── invalidate_changed_chapter_overrides (resume with a changed selection) ────
#
# chapters/<id>.xhtml is written for a real translation, an auto-skip
# passthrough, OR a user-skip passthrough — the resume path can't tell them
# apart and reuses whatever exists. When the picker choice for a chapter changes
# between runs, its stale file must be dropped so the loop re-processes it (else
# a re-selected chapter ships as source, or a de-selected one keeps a stale
# translation / overwrites a paid one). Invalidation diffs the newly-supplied
# deviations against the persisted ones.


def test_invalidate_deletes_reselected_chapter(tmp_path: Path):
    """Prev run skipped ch5 (source on disk); user re-selects it (deviation
    reverts to default) → stale source file must be deleted so it gets translated."""
    p = _paths(tmp_path)
    persist_book_chapter_overrides(p, {"ch5": False})   # previous run's selection
    f = _write_chapter(p, "ch5")
    invalidate_changed_chapter_overrides(p, None)       # user reverted to default
    assert not f.exists()
    assert not (p.chapters / f"{safe_id('ch5')}.summary").exists()


def test_invalidate_deletes_deselected_translated_chapter(tmp_path: Path):
    """Prev run translated ch3 (no deviation); user now de-selects it → the paid
    translation must be dropped so the loop rewrites it as source passthrough."""
    p = _paths(tmp_path)
    f = _write_chapter(p, "ch3")
    invalidate_changed_chapter_overrides(p, {"ch3": False})
    assert not f.exists()


def test_invalidate_keeps_unchanged_chapter(tmp_path: Path):
    """The D-210 restore round-trip re-sends the same selection — nothing changed,
    so the existing (correct) chapter file must be preserved (no re-billing)."""
    p = _paths(tmp_path)
    persist_book_chapter_overrides(p, {"ch5": False})
    f = _write_chapter(p, "ch5")
    invalidate_changed_chapter_overrides(p, {"ch5": False})
    assert f.exists()


def test_invalidate_deletes_on_value_flip(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_chapter_overrides(p, {"ch5": True})           # force-translate
    f = _write_chapter(p, "ch5")
    invalidate_changed_chapter_overrides(p, {"ch5": False})    # flipped to skip
    assert not f.exists()


def test_invalidate_only_touches_changed_chapters(tmp_path: Path):
    p = _paths(tmp_path)
    persist_book_chapter_overrides(p, {"ch1": False, "ch2": False})
    f1 = _write_chapter(p, "ch1")     # deviation unchanged → keep
    f2 = _write_chapter(p, "ch2")     # deviation reverted → delete
    other = _write_chapter(p, "ch9")  # never in any override map → untouched
    invalidate_changed_chapter_overrides(p, {"ch1": False})
    assert f1.exists()
    assert not f2.exists()
    assert other.exists()


def test_invalidate_missing_files_is_noop(tmp_path: Path):
    """A fresh book (no prior chapter files) must not raise."""
    p = _paths(tmp_path)
    persist_book_chapter_overrides(p, {"ch5": False})
    invalidate_changed_chapter_overrides(p, {"ch5": True})  # no files on disk
