"""Tests for the critic-snapshot disk bridge (submit→finalize job boundary).

polish_book_batch_job writes `critic_snapshot.json` after Phase A so
finalize_polish_batch_job (a separate arq process with a fresh aggregator)
can include real critic_calls / polish_skipped_by_critic in
polish_summary.json.

See docs/state/current.md backlog #0 for the motivation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.storage import BookPaths


# ─── BookPaths.critic_snapshot property ───────────────────────────────────


def test_bookpaths_critic_snapshot_path(tmp_path):
    """critic_snapshot resolves to root/critic_snapshot.json."""
    paths = BookPaths(epub_id="test-123", root=tmp_path)
    assert paths.critic_snapshot == tmp_path / "critic_snapshot.json"


def test_bookpaths_critic_snapshot_does_not_exist_by_default(tmp_path):
    """Fresh BookPaths: critic_snapshot.json is absent until submit-job writes it."""
    paths = BookPaths(epub_id="test-123", root=tmp_path)
    assert not paths.critic_snapshot.exists()


# ─── Submit-side write ────────────────────────────────────────────────────


def test_critic_snapshot_written_with_correct_keys(tmp_path):
    """When polish_book_batch_job finishes Phase A with a non-zero
    aggregator, it writes a valid critic_snapshot.json containing all
    UsageAggregator.critic_snapshot() keys."""
    from app.critic import CriticResult
    from app.usage_aggregator import UsageAggregator

    agg = UsageAggregator()
    # Simulate one critic call that decided to skip (only_minors path).
    result = CriticResult(
        issues=[],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="skip",
        decision_reason="only_minors",
        critic_model="claude-haiku-4-5-20251001",
        timestamp="2026-05-09T00:00:00Z",
    )
    agg.record_critic_result(result)

    snap = agg.critic_snapshot()
    assert snap["critic_calls"] == 1
    assert snap["polish_skipped_by_critic"] == 1

    # The job writes this via write_text_atomic — simulate that directly.
    from app.storage import write_text_atomic
    paths = BookPaths(epub_id="test-123", root=tmp_path)
    write_text_atomic(
        paths.critic_snapshot,
        json.dumps(snap, ensure_ascii=False, indent=2),
    )

    # File must now be loadable with correct values.
    loaded = json.loads(paths.critic_snapshot.read_text(encoding="utf-8"))
    assert loaded["critic_calls"] == 1
    assert loaded["polish_skipped_by_critic"] == 1
    assert "critic_issues" in loaded


# ─── Finalize-side read ───────────────────────────────────────────────────


def test_finalize_prefers_disk_snapshot_over_empty_aggregator(tmp_path):
    """When critic_snapshot.json exists with real counters, the finalize
    loading code returns those counters rather than the fresh aggregator's
    zero values."""
    snap_data = {
        "critic_calls": 5,
        "critic_skipped_too_short": 1,
        "critic_failed": 0,
        "critic_disabled_count": 0,
        "polish_skipped_by_critic": 3,
        "polish_triggered_by_critic": 2,
        "critic_issues": {},
    }
    paths = BookPaths(epub_id="test-123", root=tmp_path)
    paths.critic_snapshot.write_text(
        json.dumps(snap_data, ensure_ascii=False),
        encoding="utf-8",
    )

    # Reproduce the finalize loading logic verbatim.
    _critic_stats = None
    if paths.critic_snapshot.exists():
        try:
            _critic_stats = json.loads(
                paths.critic_snapshot.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            pass

    assert _critic_stats is not None
    assert _critic_stats["critic_calls"] == 5
    assert _critic_stats["polish_skipped_by_critic"] == 3


def test_finalize_falls_back_gracefully_when_snapshot_absent(tmp_path):
    """Absent critic_snapshot.json → _critic_stats stays None, which is
    the same as the pre-bridge behaviour (sync-polish path)."""
    paths = BookPaths(epub_id="test-123", root=tmp_path)
    assert not paths.critic_snapshot.exists()

    _critic_stats = None
    if paths.critic_snapshot.exists():
        try:
            _critic_stats = json.loads(
                paths.critic_snapshot.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            pass

    assert _critic_stats is None


def test_finalize_falls_back_gracefully_when_snapshot_malformed(tmp_path):
    """Malformed critic_snapshot.json → caught, _critic_stats stays None."""
    paths = BookPaths(epub_id="test-123", root=tmp_path)
    paths.critic_snapshot.write_text("NOT JSON {{{", encoding="utf-8")

    _critic_stats = None
    if paths.critic_snapshot.exists():
        try:
            _critic_stats = json.loads(
                paths.critic_snapshot.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            pass

    assert _critic_stats is None


# ─── polish_submit_usage bridge (critic-LLM-spend) ───────────────────────


def test_bookpaths_polish_submit_usage_path(tmp_path):
    """polish_submit_usage resolves to root/polish_submit_usage.json."""
    paths = BookPaths(epub_id="test-123", root=tmp_path)
    assert paths.polish_submit_usage == tmp_path / "polish_submit_usage.json"


def test_merge_usage_snapshots_unions_disjoint_models():
    """Submit-side critic Haiku + finalize-side rebuild Sonnet → union."""
    from app.usage_aggregator import merge_usage_snapshots

    submit = {
        "claude-haiku-4-5-20251001": {
            "calls": 17, "prompt_tokens": 8500, "completion_tokens": 1200,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
        },
    }
    finalize = {
        "claude-sonnet-4-6": {
            "calls": 1, "prompt_tokens": 200, "completion_tokens": 50,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
        },
    }
    merged = merge_usage_snapshots(submit, finalize)
    assert set(merged.keys()) == {
        "claude-haiku-4-5-20251001", "claude-sonnet-4-6",
    }
    assert merged["claude-haiku-4-5-20251001"]["calls"] == 17
    assert merged["claude-sonnet-4-6"]["calls"] == 1


def test_merge_usage_snapshots_sums_overlapping_model():
    """Same model in both snapshots → all 8 fields summed."""
    from app.usage_aggregator import merge_usage_snapshots

    a = {
        "claude-haiku-4-5-20251001": {
            "calls": 5, "prompt_tokens": 1000, "completion_tokens": 200,
            "cache_creation_input_tokens": 100, "cache_read_input_tokens": 50,
            "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
        },
    }
    b = {
        "claude-haiku-4-5-20251001": {
            "calls": 3, "prompt_tokens": 600, "completion_tokens": 80,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 25,
            "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
        },
    }
    merged = merge_usage_snapshots(a, b)
    bucket = merged["claude-haiku-4-5-20251001"]
    assert bucket["calls"] == 8
    assert bucket["prompt_tokens"] == 1600
    assert bucket["completion_tokens"] == 280
    assert bucket["cache_creation_input_tokens"] == 100
    assert bucket["cache_read_input_tokens"] == 75


def test_merge_usage_snapshots_skips_none_and_empty():
    """None and empty inputs are silently skipped."""
    from app.usage_aggregator import merge_usage_snapshots

    snap = {
        "x": {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5,
              "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
              "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0},
    }
    # Output carries the full _USAGE_BUCKET_KEYS shape — input keys
    # preserved, absent keys (the *_batch fields, H6) zero-filled.
    merged = merge_usage_snapshots(None, snap, {}, None)
    assert {k: merged["x"][k] for k in snap["x"]} == snap["x"]
    assert merged["x"]["prompt_tokens_batch"] == 0
    assert merge_usage_snapshots(None, None) == {}
    assert merge_usage_snapshots() == {}


def test_merge_usage_snapshots_preserves_all_eight_keys():
    """Long-context and cached_tokens keys flow through (regression vs.
    colophon._merge_usage which only carries the 5 base fields)."""
    from app.usage_aggregator import merge_usage_snapshots

    snap = {
        "model-x": {
            "calls": 1, "prompt_tokens": 100, "completion_tokens": 50,
            "cache_creation_input_tokens": 10, "cache_read_input_tokens": 20,
            "cached_tokens": 30, "prompt_tokens_long": 40, "completion_tokens_long": 50,
        },
    }
    merged = merge_usage_snapshots(snap)
    assert merged["model-x"]["cached_tokens"] == 30
    assert merged["model-x"]["prompt_tokens_long"] == 40
    assert merged["model-x"]["completion_tokens_long"] == 50


def test_polish_submit_usage_retry_safe_via_merge_with_existing(tmp_path):
    """Simulates the arq-retry-after-Phase-A scenario:
       1. Submit-job run #1 makes critic LLM calls, writes file with real tokens.
       2. Crash → arq retries.
       3. Run #2's Phase A re-loads `*.critic.json` from disk → fresh agg's
          by_model is empty.
       4. Merge-with-existing preserves run #1's tokens.
    """
    from app.storage import write_text_atomic
    from app.usage_aggregator import merge_usage_snapshots

    paths = BookPaths(epub_id="test-123", root=tmp_path)
    initial_snapshot = {
        "claude-haiku-4-5-20251001": {
            "calls": 17, "prompt_tokens": 8500, "completion_tokens": 1200,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
        },
    }
    write_text_atomic(
        paths.polish_submit_usage,
        json.dumps(initial_snapshot, ensure_ascii=False, indent=2),
    )

    # Retry: aggregator is fresh, by_model empty (everything loaded from disk).
    retry_snapshot: dict[str, dict[str, int]] = {}
    existing = json.loads(paths.polish_submit_usage.read_text(encoding="utf-8"))
    merged = merge_usage_snapshots(existing, retry_snapshot)
    write_text_atomic(
        paths.polish_submit_usage,
        json.dumps(merged, ensure_ascii=False, indent=2),
    )

    final = json.loads(paths.polish_submit_usage.read_text(encoding="utf-8"))
    assert final["claude-haiku-4-5-20251001"]["calls"] == 17
    assert final["claude-haiku-4-5-20251001"]["prompt_tokens"] == 8500


def test_finalize_includes_critic_spend_via_polish_submit_usage(tmp_path):
    """When polish_submit_usage.json contains real critic Haiku tokens
    and the finalize aggregator has rebuild Sonnet tokens, the merge
    yields a dict with both — which is what _build_run_stats consumes."""
    from app.usage_aggregator import merge_usage_snapshots

    paths = BookPaths(epub_id="test-123", root=tmp_path)
    paths.polish_submit_usage.write_text(
        json.dumps({
            "claude-haiku-4-5-20251001": {
                "calls": 17, "prompt_tokens": 8500, "completion_tokens": 1200,
                "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
            },
        }),
        encoding="utf-8",
    )
    finalize_usage = {
        "claude-sonnet-4-6": {
            "calls": 1, "prompt_tokens": 200, "completion_tokens": 50,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
        },
    }

    # Reproduce the finalize loading + merge logic verbatim.
    submit_usage: dict[str, dict[str, int]] = {}
    if paths.polish_submit_usage.exists():
        try:
            submit_usage = json.loads(
                paths.polish_submit_usage.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            submit_usage = {}
    merged = merge_usage_snapshots(submit_usage, finalize_usage) or None

    assert merged is not None
    assert "claude-haiku-4-5-20251001" in merged  # critic spend bridged
    assert "claude-sonnet-4-6" in merged          # finalize rebuild
    assert merged["claude-haiku-4-5-20251001"]["calls"] == 17


def test_finalize_falls_back_when_polish_submit_usage_absent(tmp_path):
    """Sync-polish path: file absent → only finalize-side usage flows
    through. Same shape as pre-bridge behaviour."""
    from app.usage_aggregator import merge_usage_snapshots

    paths = BookPaths(epub_id="test-123", root=tmp_path)
    finalize_usage = {
        "claude-sonnet-4-6": {
            "calls": 1, "prompt_tokens": 200, "completion_tokens": 50,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
        },
    }

    submit_usage: dict[str, dict[str, int]] = {}
    if paths.polish_submit_usage.exists():
        try:
            submit_usage = json.loads(
                paths.polish_submit_usage.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            submit_usage = {}
    merged = merge_usage_snapshots(submit_usage, finalize_usage) or None

    assert merged is not None
    assert list(merged.keys()) == ["claude-sonnet-4-6"]


def test_finalize_falls_back_when_polish_submit_usage_malformed(tmp_path):
    """Malformed file → caught, treated as empty, only finalize flows through."""
    from app.usage_aggregator import merge_usage_snapshots

    paths = BookPaths(epub_id="test-123", root=tmp_path)
    paths.polish_submit_usage.write_text("NOT JSON {{{", encoding="utf-8")

    finalize_usage = {
        "claude-sonnet-4-6": {
            "calls": 1, "prompt_tokens": 200, "completion_tokens": 50,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
        },
    }

    submit_usage: dict[str, dict[str, int]] = {}
    if paths.polish_submit_usage.exists():
        try:
            submit_usage = json.loads(
                paths.polish_submit_usage.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            submit_usage = {}
    merged = merge_usage_snapshots(submit_usage, finalize_usage) or None

    assert merged is not None
    assert list(merged.keys()) == ["claude-sonnet-4-6"]


def test_finalize_returns_none_when_both_sides_empty(tmp_path):
    """No submit file, no finalize aggregator → merged collapses to None
    (preserves pre-bridge `_usage = None` semantics for downstream)."""
    from app.usage_aggregator import merge_usage_snapshots

    paths = BookPaths(epub_id="test-123", root=tmp_path)
    submit_usage: dict[str, dict[str, int]] = {}
    finalize_usage = None
    merged = merge_usage_snapshots(submit_usage, finalize_usage) or None
    assert merged is None
