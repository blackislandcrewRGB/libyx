"""Polish output is invalidated when the translation under it changes.

Polish output is a function of the translation it was produced from. When a
chapter is re-translated — because the user changed the chapter selection, or
because a recover repaired untranslated blocks in place — any polish already
on disk describes text that no longer exists.

Left behind it does two things: a later polish run skips the chapter (its
resume-skip is `if xhtml_path.exists()`) and ships stale content, and the
Compare view pairs the NEW translation against the OLD polish, reporting the
difference between two drafts as if the polish had made it. On a real book
that read as "~40% rewritten" when the true figure was ~2% (D-226).

Deleting costs the user a re-polish, so these tests also pin the conservative
half: nothing is deleted when nothing changed.
"""

from __future__ import annotations

from app.storage import (
    BookPaths,
    invalidate_changed_chapter_overrides,
    invalidate_polish_for_chapter,
    persist_book_chapter_overrides,
    safe_id,
)


def _book(tmp_path, epub_id="inv-book") -> BookPaths:
    paths = BookPaths(epub_id=epub_id, root=tmp_path / epub_id)
    paths.chapters.mkdir(parents=True, exist_ok=True)
    paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    return paths


def _seed_chapter(paths: BookPaths, chapter_id: str) -> None:
    """One translated chapter plus the four polish artifacts derived from it."""
    sid = safe_id(chapter_id)
    (paths.chapters / f"{sid}.xhtml").write_text("<p>translated</p>")
    (paths.chapters / f"{sid}.summary").write_text("tail")
    for name in (
        f"{sid}.xhtml",
        f"{sid}.critic.json",
        f"{sid}.critic.after.json",
        f"{sid}.polish_diff.json",
    ):
        (paths.polish_chapters / name).write_text("{}")


def test_invalidate_removes_every_polish_artifact(tmp_path):
    """All four sidecars go, not just the .xhtml.

    A stale .critic.json would also be a verdict on text that no longer
    exists, and it is reloaded for free on a resume.
    """
    paths = _book(tmp_path)
    _seed_chapter(paths, "ch1")

    removed = invalidate_polish_for_chapter(paths, "ch1")

    assert removed == 4
    assert not list(paths.polish_chapters.glob(f"{safe_id('ch1')}.*"))
    # The translation itself is this function's caller's business, not its own.
    assert (paths.chapters / f"{safe_id('ch1')}.xhtml").exists()


def test_invalidate_does_not_touch_other_chapters(tmp_path):
    """Collision guard: invalidating ch1 must not take ch10 with it.

    Two things prevent it, and the test pins the pair: safe_id appends a hash
    of the original id (ch1 -> ch1_e26fd7, ch10 -> ch10_2ba72b), and the glob
    puts a literal dot after the sid. Getting this wrong would silently
    destroy paid polish for a chapter nobody asked to invalidate.
    """
    paths = _book(tmp_path)
    _seed_chapter(paths, "ch1")
    _seed_chapter(paths, "ch10")

    invalidate_polish_for_chapter(paths, "ch1")

    assert not list(paths.polish_chapters.glob(f"{safe_id('ch1')}.*"))
    assert len(list(paths.polish_chapters.glob(f"{safe_id('ch10')}.*"))) == 4


def test_invalidate_is_safe_when_nothing_polished(tmp_path):
    """A book that was never polished must not raise or report deletions."""
    paths = _book(tmp_path)
    (paths.chapters / f"{safe_id('ch1')}.xhtml").write_text("<p>x</p>")

    assert invalidate_polish_for_chapter(paths, "ch1") == 0


def test_invalidate_is_safe_without_a_polish_dir(tmp_path):
    """Best-effort: never raises into the job."""
    paths = BookPaths(epub_id="no-polish", root=tmp_path / "no-polish")
    paths.chapters.mkdir(parents=True)
    assert invalidate_polish_for_chapter(paths, "ch1") == 0


def test_selection_change_invalidates_the_polish_too(tmp_path):
    """The chapter-selection path (D-226 (a)).

    Re-selecting a chapter deletes its translation so the loop re-runs it.
    The polish built from the old translation has to go with it.
    """
    paths = _book(tmp_path)
    _seed_chapter(paths, "ch1")
    _seed_chapter(paths, "ch2")
    # ch1 was skipped last run; the user has now re-selected it.
    persist_book_chapter_overrides(paths, {"ch1": True})

    invalidate_changed_chapter_overrides(paths, {})

    assert not (paths.chapters / f"{safe_id('ch1')}.xhtml").exists()
    assert not list(paths.polish_chapters.glob(f"{safe_id('ch1')}.*")), (
        "polish built from the deleted translation must not survive it"
    )
    # ch2's selection did not change — its paid polish is untouched.
    assert (paths.chapters / f"{safe_id('ch2')}.xhtml").exists()
    assert len(list(paths.polish_chapters.glob(f"{safe_id('ch2')}.*"))) == 4


def test_unchanged_selection_deletes_nothing(tmp_path):
    """The conservative half: re-polishing costs money.

    Nothing may be deleted on a run where the selection is identical.
    """
    paths = _book(tmp_path)
    _seed_chapter(paths, "ch1")
    persist_book_chapter_overrides(paths, {"ch1": True})

    invalidate_changed_chapter_overrides(paths, {"ch1": True})

    assert (paths.chapters / f"{safe_id('ch1')}.xhtml").exists()
    assert len(list(paths.polish_chapters.glob(f"{safe_id('ch1')}.*"))) == 4
