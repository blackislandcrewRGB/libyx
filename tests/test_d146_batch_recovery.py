"""D-146 recovery — salvage finalize + batch_raw fallback.

Backend core of the in-app "recover a failed batch" feature (see
docs/PARTIAL_BATCH_RECOVERY_INVESTIGATION.md). A batch that aborted at finalize
(e.g. >2 truncated chapters or >50% missing — D-161; a single truncation now
auto-recovers) left its translations in the provider batch AND in the local
batch_raw snapshot. Recovery re-runs finalize with salvage=True:

  1. load_latest_batch_raw — reconstruct results from the newest snapshot when
     the provider can no longer be fetched.
  2. finalize_batch_job(salvage=True) — bypass the D-084 truncation/high-miss
     abort and route missing blocks through per-block rescue instead; fall back
     to batch_raw when the provider fetch fails; stay recoverable (status
     'failed') when neither source has anything.
"""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.batch_providers import BatchFetchResult, load_latest_batch_raw


# ── load_latest_batch_raw ────────────────────────────────────────────────────


def _patch_book_paths(monkeypatch, root):
    # load_latest_batch_raw does `from app.storage import book_paths` at call
    # time, so patching the storage attribute is what takes effect.
    monkeypatch.setattr(
        "app.storage.book_paths", lambda _eid: SimpleNamespace(root=root)
    )


def test_load_latest_batch_raw_reconstructs_newest(tmp_path, monkeypatch):
    raw_dir = tmp_path / "batch_raw"
    raw_dir.mkdir()
    old = raw_dir / "anthropic_b_100.json"
    old.write_text(json.dumps({
        "text_by_custom_id": {"chapter_0001": "OLD"},
        "usage_records": [], "failed_count": 0, "failed_custom_ids": [],
    }))
    new = raw_dir / "anthropic_b_200.json"
    new.write_text(json.dumps({
        "text_by_custom_id": {"chapter_0001": "T1", "chapter_0002": "T2"},
        "usage_records": [{"custom_id": "chapter_0001"}],
        "failed_count": 1, "failed_custom_ids": ["chapter_0003"],
    }))
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))
    _patch_book_paths(monkeypatch, tmp_path)

    res = load_latest_batch_raw("epub1")
    assert res is not None
    assert res.text_by_custom_id == {"chapter_0001": "T1", "chapter_0002": "T2"}
    assert res.failed_custom_ids == ["chapter_0003"]
    assert res.failed_count == 1
    # Snapshots never store truncated ids — truncated chapters are simply absent
    # from text_by_custom_id and finalize routes them to rescue.
    assert res.truncated_custom_ids == []


def test_load_latest_batch_raw_no_dir_returns_none(tmp_path, monkeypatch):
    _patch_book_paths(monkeypatch, tmp_path)  # no batch_raw/ under root
    assert load_latest_batch_raw("epub1") is None


def test_load_latest_batch_raw_corrupt_returns_none(tmp_path, monkeypatch):
    raw_dir = tmp_path / "batch_raw"
    raw_dir.mkdir()
    (raw_dir / "x_1.json").write_text("{ not valid json")
    _patch_book_paths(monkeypatch, tmp_path)
    assert load_latest_batch_raw("epub1") is None


# ── finalize_batch_job(salvage=...) ──────────────────────────────────────────


class _FakeRunner:
    def __init__(self, *, batch_meta):
        self._batch_meta = batch_meta
        self.state_calls: list[dict] = []
        self.batch_state_calls: list[dict] = []

    async def is_cancelled(self, job_id):
        return False

    async def get_batch_state(self, epub_id):
        return dict(self._batch_meta)

    async def set_state(self, job_id, **kw):
        self.state_calls.append({"job_id": job_id, **kw})

    async def set_batch_state(self, epub_id, **kw):
        self.batch_state_calls.append({"epub_id": epub_id, **kw})


def _meta(n=5):
    return {
        "provider": "anthropic",
        "provider_batch_id": "msgbatch_x",
        "target_language": "Slovenian",
        "model": "claude-haiku-4-5-20251001",
        "custom_id_map": {f"ch_{i:04d}": f"chap_{i}" for i in range(n)},
        "bilingual_mode": False,
        "bilingual_order": "translation_first",
    }


# Sentinel raised from a patched _read_spine_documents to prove finalize got
# *past* the abort guard and into the reinsertion phase.
_REACHED = RuntimeError("reached-reinsertion")


def _run_finalize(tmp_path, *, salvage, fetch_result=None, fetch_exc=None,
                  batch_raw=None, meta=None):
    from app import jobs
    runner = _FakeRunner(batch_meta=meta or _meta())

    async def _run():
        fetch_patch = (
            patch.object(jobs, "fetch_batch_results", side_effect=fetch_exc)
            if fetch_exc is not None
            else patch.object(jobs, "fetch_batch_results", return_value=fetch_result)
        )
        with fetch_patch, \
             patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "load_latest_batch_raw", return_value=batch_raw), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "book_paths", return_value=SimpleNamespace(
                 source=tmp_path / "s.epub", chapters=tmp_path / "chapters")), \
             patch.object(jobs, "_read_spine_documents", side_effect=_REACHED), \
             patch.object(jobs, "_install_usage_aggregator"):
            return await jobs.finalize_batch_job(
                runner, "job1", "epub1", salvage=salvage,
            )

    return runner, _run


def test_default_finalize_auto_rescues_one_truncation(tmp_path):
    # D-161: without salvage, ONE truncated chapter (≤ _AUTO_RESCUE_MAX_TRUNCATED)
    # no longer aborts — it reaches reinsertion just like salvage, where the
    # truncated chapter's blocks go to per-block rescue.
    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}": f"t{i}" for i in range(4)},
        truncated_count=1, truncated_custom_ids=["ch_0004"],
    )
    runner, run = _run_finalize(tmp_path, salvage=False, fetch_result=results)
    with pytest.raises(RuntimeError, match="reached-reinsertion"):
        asyncio.run(run())
    assert not [c for c in runner.state_calls if c.get("status") == "failed"]


def test_default_finalize_aborts_on_many_truncations(tmp_path):
    # D-161: > _AUTO_RESCUE_MAX_TRUNCATED truncated chapters is systemic and still
    # aborts without salvage, even with miss-ratio under 50% (3/10).
    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}": f"t{i}" for i in range(7)},
        truncated_count=3,
        truncated_custom_ids=["ch_0007", "ch_0008", "ch_0009"],
    )
    _runner, run = _run_finalize(
        tmp_path, salvage=False, fetch_result=results, meta=_meta(10),
    )
    out = asyncio.run(run())
    assert out["status"] == "failed"
    assert "truncat" in out["error"].lower()


def test_salvage_bypasses_truncation_abort(tmp_path):
    # salvage=True must NOT abort on truncation — it proceeds into reinsertion
    # (where the truncated chapter's blocks go to per-block rescue).
    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}": f"t{i}" for i in range(4)},
        truncated_count=1, truncated_custom_ids=["ch_0004"],
    )
    _runner, run = _run_finalize(tmp_path, salvage=True, fetch_result=results)
    with pytest.raises(RuntimeError, match="reached-reinsertion"):
        asyncio.run(run())


def test_salvage_falls_back_to_batch_raw_when_provider_fetch_fails(tmp_path):
    # Provider fetch errors (e.g. expired); salvage reconstructs from batch_raw
    # and proceeds.
    raw = BatchFetchResult(text_by_custom_id={"ch_0000": "t0", "ch_0001": "t1"})
    _runner, run = _run_finalize(
        tmp_path, salvage=True,
        fetch_exc=RuntimeError("batch expired"), batch_raw=raw,
    )
    with pytest.raises(RuntimeError, match="reached-reinsertion"):
        asyncio.run(run())


def test_salvage_stays_recoverable_when_no_source(tmp_path):
    # Provider fetch fails AND no batch_raw snapshot → recovery fails but the
    # row stays 'failed' (recoverable), never a terminal lock.
    runner, run = _run_finalize(
        tmp_path, salvage=True,
        fetch_exc=RuntimeError("batch expired"), batch_raw=None,
    )
    out = asyncio.run(run())
    assert out["status"] == "failed"
    assert any(c.get("status") == "failed" for c in runner.batch_state_calls)


def test_default_finalize_still_raises_on_fetch_error(tmp_path):
    # Non-salvage fetch errors must still re-raise (resume-retry policy) — the
    # batch_raw fallback is salvage-only.
    _runner, run = _run_finalize(
        tmp_path, salvage=False, fetch_exc=RuntimeError("transient"),
        batch_raw=BatchFetchResult(text_by_custom_id={"ch_0000": "t0"}),
    )
    with pytest.raises(RuntimeError, match="Could not fetch batch results"):
        asyncio.run(run())
