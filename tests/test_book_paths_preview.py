"""Tests for BookPaths.preview_* properties (D-056 preview-chapter feature)."""

from pathlib import Path

import pytest

from app.storage import BookPaths


@pytest.fixture
def paths(tmp_path):
    return BookPaths(epub_id="test-epub-id", root=tmp_path / "test-epub-id")


def test_preview_root_is_sibling_of_chapters(paths):
    assert paths.preview_root == paths.root / "preview"
    assert paths.preview_root != paths.chapters


def test_preview_chapters_under_preview_root(paths):
    assert paths.preview_chapters == paths.preview_root / "chapters"
    assert paths.preview_chapters != paths.chapters


def test_preview_polish_chapters_under_preview_root(paths):
    assert paths.preview_polish_chapters == paths.preview_root / "polish_chapters"
    assert paths.preview_polish_chapters != paths.polish_chapters


def test_preview_glossary_under_preview_root(paths):
    assert paths.preview_glossary == paths.preview_root / "glossary.json"
    assert paths.preview_glossary != paths.glossary


def test_preview_epub_under_preview_root(paths):
    assert paths.preview_epub == paths.preview_root / "preview.epub"
    assert paths.preview_epub != paths.output


def test_preview_summary_under_preview_root(paths):
    assert paths.preview_summary == paths.preview_root / "production_summary.json"
    assert paths.preview_summary != paths.production_summary


def test_preview_paths_are_isolated(paths):
    """All preview paths are descendants of preview_root — discard is one rmtree."""
    preview_paths = [
        paths.preview_chapters,
        paths.preview_polish_chapters,
        paths.preview_glossary,
        paths.preview_epub,
        paths.preview_summary,
    ]
    for p in preview_paths:
        assert paths.preview_root in p.parents or p == paths.preview_root, (
            f"{p} is not under preview_root={paths.preview_root}"
        )
