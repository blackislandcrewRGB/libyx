"""An empty re-fetch must not shadow a snapshot holding paid chapters.

`_persist_batch_raw` writes a snapshot on every fetch, and `load_latest_batch_raw`
picked the newest by mtime. Those two rules together mean the salvage path — the
one reached exactly when the provider can no longer be fetched — hands finalize
whatever the *last* fetch happened to return. One empty or partial re-fetch (a
transient provider error, a batch aged past its retention window) therefore
shadows a snapshot holding every chapter the user has already paid for, and the
app reports that no snapshot was found.

This is P2 from the sweep: a plausible artefact written over a real one, and
indistinguishable downstream. `tests/test_d146_batch_recovery.py::
test_load_latest_batch_raw_reconstructs_newest` pins only the benign direction —
a newer file with MORE content wins — which is why nothing caught the inverse.

Two independent holes, both closed here: the loader now prefers the fullest
snapshot rather than the newest, and the writer no longer collides two fetches
of the same batch within one second onto one filename, which destroyed the good
snapshot outright rather than merely hiding it.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

from app.batch_providers import BatchFetchResult, load_latest_batch_raw


def _patch_book_paths(monkeypatch, root):
    monkeypatch.setattr(
        "app.storage.book_paths", lambda _eid: SimpleNamespace(root=root)
    )


def _snapshot(raw_dir, name, chapters, *, mtime, failed=0):
    p = raw_dir / name
    p.write_text(
        json.dumps(
            {
                "text_by_custom_id": chapters,
                "usage_records": [{"custom_id": c} for c in chapters],
                "failed_count": failed,
                "failed_custom_ids": [],
            }
        )
    )
    os.utime(p, (mtime, mtime))
    return p


def test_an_empty_refetch_does_not_shadow_thirty_paid_chapters(tmp_path, monkeypatch):
    """The reported case, at its reported size."""
    raw_dir = tmp_path / "batch_raw"
    raw_dir.mkdir()
    paid = {f"chapter_{i:04d}": f"T{i}" for i in range(1, 31)}
    _snapshot(raw_dir, "anthropic_b_100.json", paid, mtime=1000)
    # A later fetch that came back with nothing — the provider erred, or the
    # batch aged out. Newest by mtime, and worthless.
    _snapshot(raw_dir, "anthropic_b_200.json", {}, mtime=2000)
    _patch_book_paths(monkeypatch, tmp_path)

    res = load_latest_batch_raw("epub1")
    assert res is not None, "an empty snapshot is not the same as no snapshot"
    assert len(res.text_by_custom_id) == 30, (
        "the salvage path handed finalize the empty re-fetch and lost 30 paid "
        f"chapters; got {len(res.text_by_custom_id)}"
    )
    assert res.text_by_custom_id == paid


def test_a_partial_refetch_does_not_shadow_a_fuller_one(tmp_path, monkeypatch):
    """Not just empty — any regression in coverage must not win."""
    raw_dir = tmp_path / "batch_raw"
    raw_dir.mkdir()
    full = {f"chapter_{i:04d}": f"T{i}" for i in range(1, 21)}
    _snapshot(raw_dir, "openai_b_100.json", full, mtime=1000)
    _snapshot(raw_dir, "openai_b_200.json", dict(list(full.items())[:5]), mtime=2000)
    _patch_book_paths(monkeypatch, tmp_path)

    res = load_latest_batch_raw("epub1")
    assert len(res.text_by_custom_id) == 20


def test_the_newer_snapshot_still_wins_when_it_is_not_worse(tmp_path, monkeypatch):
    """The benign direction must keep working, ties included.

    A re-fetch with the same coverage is the fresher truth: same chapters, but
    newer usage records and a newer failed list.
    """
    raw_dir = tmp_path / "batch_raw"
    raw_dir.mkdir()
    same = {"chapter_0001": "OLD"}
    _snapshot(raw_dir, "g_b_100.json", same, mtime=1000, failed=7)
    _snapshot(raw_dir, "g_b_200.json", {"chapter_0001": "NEW"}, mtime=2000, failed=1)
    _patch_book_paths(monkeypatch, tmp_path)

    res = load_latest_batch_raw("epub1")
    assert res.text_by_custom_id == {"chapter_0001": "NEW"}
    assert res.failed_count == 1


def test_two_fetches_in_the_same_second_do_not_collide(tmp_path, monkeypatch):
    """The writer must not overwrite a good snapshot with an empty one.

    Filenames were `{provider}_{batch}_{int(time.time())}.json`, so a retry
    inside the same wall-clock second reused the name and `write_text_atomic`
    replaced the good file. That is a loss on disk, which no loader rule can
    undo.
    """
    from app.batch_providers import _persist_batch_raw

    monkeypatch.setattr(
        "app.storage.book_paths", lambda _eid: SimpleNamespace(root=tmp_path)
    )
    frozen = 1_700_000_000
    monkeypatch.setattr("app.batch_providers.time.time", lambda: frozen)

    good = BatchFetchResult(
        text_by_custom_id={f"chapter_{i:04d}": "T" for i in range(1, 31)},
        usage_records=[], failed_count=0, failed_custom_ids=[],
    )
    empty = BatchFetchResult(
        text_by_custom_id={}, usage_records=[], failed_count=0, failed_custom_ids=[],
    )
    p_good = _persist_batch_raw("epub1", "anthropic", "batch_x", good)
    p_empty = _persist_batch_raw("epub1", "anthropic", "batch_x", empty)

    assert p_good is not None and p_empty is not None
    assert p_good != p_empty, (
        "two fetches of the same batch in one second wrote to the same path; "
        "the 30-chapter snapshot was destroyed, not merely shadowed"
    )
    assert p_good.exists(), "the good snapshot must survive on disk"

    _patch_book_paths(monkeypatch, tmp_path)
    res = load_latest_batch_raw("epub1")
    assert len(res.text_by_custom_id) == 30
