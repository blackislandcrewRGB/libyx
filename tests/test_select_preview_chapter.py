"""Tests for select_preview_chapter and _count_words_in_xhtml."""

from __future__ import annotations

import pytest

from app.jobs import _count_words_in_xhtml, select_preview_chapter


def _make_xhtml(text: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        f"<body><p>{text}</p></body>"
        "</html>"
    ).encode()


def _words(n: int) -> str:
    return " ".join(f"word{i}" for i in range(n))


# ── _count_words_in_xhtml ─────────────────────────────────────────────────

def test_count_words_simple():
    content = _make_xhtml("hello world foo bar")
    assert _count_words_in_xhtml(content) == 4


def test_count_words_empty():
    content = _make_xhtml("")
    assert _count_words_in_xhtml(content) == 0


def test_count_words_malformed_fallback():
    # Non-XHTML bytes — should not raise; uses byte-length heuristic
    result = _count_words_in_xhtml(b"not xml at all " * 10)
    assert isinstance(result, int)
    assert result >= 0


# ── select_preview_chapter ────────────────────────────────────────────────

def _item(chapter_id: str, name: str, n_words: int) -> tuple[str, str, bytes]:
    return (chapter_id, name, _make_xhtml(_words(n_words)))


def _non_translatable(chapter_id: str, name: str) -> tuple[str, str, bytes]:
    content = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        '<body epub:type="index"><p>Index</p></body>'
        "</html>"
    ).encode()
    return (chapter_id, name, content)


def test_empty_raises():
    with pytest.raises(ValueError, match="No translatable"):
        select_preview_chapter([], {})


def test_all_non_translatable_raises():
    # Use the landmarks_map to mark chapters as non-translatable
    items = [_item("ch1", "ch1.xhtml", 100)]
    landmarks = {"ch1": "index"}
    with pytest.raises(ValueError, match="No translatable"):
        select_preview_chapter(items, landmarks)


def test_first_chapter_meeting_threshold():
    items = [
        _item("ch1", "ch1.xhtml", 500),
        _item("ch2", "ch2.xhtml", 2000),
        _item("ch3", "ch3.xhtml", 3000),
    ]
    item, reason, wc = select_preview_chapter(items, {}, word_threshold=1500)
    assert item[0] == "ch2"
    assert reason == "first_chapter_meeting_threshold"
    assert wc >= 1500


def test_fallback_to_longest_when_none_meets_threshold():
    items = [
        _item("ch1", "ch1.xhtml", 100),
        _item("ch2", "ch2.xhtml", 800),
        _item("ch3", "ch3.xhtml", 500),
    ]
    item, reason, wc = select_preview_chapter(items, {}, word_threshold=1500)
    assert item[0] == "ch2"
    assert reason == "longest_available_no_chapter_met_threshold"
    assert wc >= 800


def test_skips_landmark_non_translatable():
    items = [
        _item("cover", "cover.xhtml", 5),
        _item("ch1", "ch1.xhtml", 2000),
    ]
    landmarks = {"cover": "cover"}
    item, reason, wc = select_preview_chapter(items, landmarks, word_threshold=1500)
    assert item[0] == "ch1"
    assert reason == "first_chapter_meeting_threshold"


def test_single_translatable_chapter():
    items = [_item("ch1", "ch1.xhtml", 50)]
    item, reason, wc = select_preview_chapter(items, {})
    assert item[0] == "ch1"
    assert reason == "longest_available_no_chapter_met_threshold"


def test_word_count_returned():
    items = [_item("ch1", "ch1.xhtml", 2000)]
    _, _, wc = select_preview_chapter(items, {})
    assert wc > 0
