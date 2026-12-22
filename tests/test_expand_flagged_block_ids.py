"""Unit tests for _expand_flagged_block_ids (extracted from polish_chapter_blocks).

Covers boundary capping, overlapping windows, and ignored-absent IDs.
"""

from app.translator import _expand_flagged_block_ids


def test_empty_flagged_returns_empty():
    assert _expand_flagged_block_ids(set(), [0, 1, 2, 3, 4]) == set()


def test_empty_translatable_returns_empty():
    assert _expand_flagged_block_ids({2}, []) == set()


def test_single_flagged_at_start_caps_lower_bound():
    # idx 0 → window [max(0,-2), min(5,3)) = [0,3)
    result = _expand_flagged_block_ids({0}, [0, 1, 2, 3, 4])
    assert result == {0, 1, 2}


def test_single_flagged_at_end_caps_upper_bound():
    # idx 4 → window [max(0,2), min(5,7)) = [2,5) → ids 2,3,4
    result = _expand_flagged_block_ids({4}, [0, 1, 2, 3, 4])
    assert result == {2, 3, 4}


def test_single_flagged_in_middle_full_window():
    # idx 2 → window [0,5) → all 5
    result = _expand_flagged_block_ids({2}, [0, 1, 2, 3, 4])
    assert result == {0, 1, 2, 3, 4}


def test_multiple_flagged_overlapping_windows_no_duplicates():
    # ids 1 and 3 in list [0,1,2,3,4]; windows overlap at 2
    result = _expand_flagged_block_ids({1, 3}, [0, 1, 2, 3, 4])
    assert result == {0, 1, 2, 3, 4}


def test_flagged_id_not_in_translatable_is_ignored():
    # block id 99 is not in the translatable list — silently skipped
    result = _expand_flagged_block_ids({99}, [0, 1, 2])
    assert result == set()


def test_non_contiguous_translatable_ids():
    # translatable IDs can be non-contiguous (structural blocks excluded)
    # ids [0, 2, 5, 8, 11], flagged={5} → idx 2 → window [0,5) → [0,2,5,8,11]
    result = _expand_flagged_block_ids({5}, [0, 2, 5, 8, 11])
    assert result == {0, 2, 5, 8, 11}


def test_list_shorter_than_window():
    # Only 2 elements in translatable list, flagged is first one
    result = _expand_flagged_block_ids({0}, [0, 3])
    assert result == {0, 3}
