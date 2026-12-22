"""Tests for the translate submit-usage disk bridge (D-171).

The Auto-glossary phase (Pass 1a names/terms + Pass 1b voice/style) runs in the
batch-submit process under its own aggregator. finalize_batch_job runs in a
separate process with a fresh aggregator and never sees that spend, so without a
bridge the glossary + voice cost is dropped from the batch-translate total
(symptom: app "Cost:" ~30% below the provider bill when voice ran on an
expensive model). `persist_glossary_submit_usage` writes the snapshot to
submit_usage.json; finalize reads + merges it — the translate analogue of the
polish critic `polish_submit_usage` bridge.

See docs/GLOSSARY_COST_INVESTIGATION.md.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from app.jobs import _load_submit_usage, persist_glossary_submit_usage
from app.storage import BookPaths
from app.usage_aggregator import merge_usage_snapshots


def _bucket(calls: int, pin: int, pout: int) -> dict[str, int]:
    return {
        "calls": calls, "prompt_tokens": pin, "completion_tokens": pout,
        "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
        "cached_tokens": 0, "prompt_tokens_long": 0, "completion_tokens_long": 0,
    }


# ─── BookPaths.submit_usage property ──────────────────────────────────────


def test_bookpaths_submit_usage_path(tmp_path):
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    assert paths.submit_usage == tmp_path / "submit_usage.json"


def test_bookpaths_submit_usage_absent_by_default(tmp_path):
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    assert not paths.submit_usage.exists()


# ─── Submit-side write (persist_glossary_submit_usage) ────────────────────


def test_persist_writes_glossary_snapshot(tmp_path):
    """A glossary/voice aggregator snapshot is written and reloads with both
    the fast (Pass 1a) and voice (Pass 1b) models — the exact ones dropped in
    the reported gpt-5.4-nano + gpt-5.5 run."""
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    agg = MagicMock()
    agg.snapshot.return_value = {
        "gpt-5.4-nano": _bucket(2, 5000, 3000),   # Pass 1a fast glossary
        "gpt-5.5":      _bucket(1, 15000, 5000),  # Pass 1b voice/style
    }
    persist_glossary_submit_usage(paths, agg)

    loaded = _load_submit_usage(paths)
    assert set(loaded) == {"gpt-5.4-nano", "gpt-5.5"}
    assert loaded["gpt-5.5"]["prompt_tokens"] == 15000
    assert loaded["gpt-5.4-nano"]["calls"] == 2


def test_persist_noop_for_none_agg(tmp_path):
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    persist_glossary_submit_usage(paths, None)
    assert not paths.submit_usage.exists()


def test_persist_noop_for_empty_snapshot_preserves_prior(tmp_path):
    """Glossary-skipped retry (existing_valid_glossary → zero new LLM calls →
    empty snapshot) must NOT clobber a real prior snapshot."""
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    paths.submit_usage.write_text(
        json.dumps({"gpt-5.5": _bucket(1, 15000, 5000)}), encoding="utf-8",
    )
    empty = MagicMock()
    empty.snapshot.return_value = {}
    persist_glossary_submit_usage(paths, empty)
    assert _load_submit_usage(paths)["gpt-5.5"]["prompt_tokens"] == 15000


def test_persist_merges_with_existing(tmp_path):
    """Two writes accumulate (merge-with-existing), so a Pass 1b that lands
    after Pass 1a was already flushed doesn't drop the earlier tokens."""
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    a = MagicMock(); a.snapshot.return_value = {"gpt-5.4-nano": _bucket(2, 5000, 3000)}
    b = MagicMock(); b.snapshot.return_value = {"gpt-5.5": _bucket(1, 15000, 5000)}
    persist_glossary_submit_usage(paths, a)
    persist_glossary_submit_usage(paths, b)
    loaded = _load_submit_usage(paths)
    assert set(loaded) == {"gpt-5.4-nano", "gpt-5.5"}


# ─── Finalize-side read (_load_submit_usage) ──────────────────────────────


def test_load_submit_usage_absent_is_empty(tmp_path):
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    assert _load_submit_usage(paths) == {}


def test_load_submit_usage_malformed_is_empty(tmp_path):
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    paths.submit_usage.write_text("NOT JSON {{{", encoding="utf-8")
    assert _load_submit_usage(paths) == {}


# ─── Finalize merge (reproduces finalize_batch_job, the bug site) ─────────


def test_finalize_folds_glossary_spend_into_total(tmp_path):
    """The regression: submit_usage (glossary gpt-5.4-nano + voice gpt-5.5) plus
    the finalize-side batch translation (gpt-5.4-mini) merge into one usage map
    carrying all three — so the glossary/voice spend reaches the cost."""
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    agg = MagicMock()
    agg.snapshot.return_value = {
        "gpt-5.4-nano": _bucket(2, 5000, 3000),
        "gpt-5.5":      _bucket(1, 15000, 5000),
    }
    persist_glossary_submit_usage(paths, agg)

    finalize_usage = {"gpt-5.4-mini": _bucket(51, 211074, 197889)}
    # Verbatim finalize_batch_job merge expression (D-171).
    merged = merge_usage_snapshots(_load_submit_usage(paths), finalize_usage) or None

    assert merged is not None
    assert set(merged) == {"gpt-5.4-nano", "gpt-5.5", "gpt-5.4-mini"}
    assert merged["gpt-5.4-mini"]["completion_tokens"] == 197889  # translate intact
    assert merged["gpt-5.5"]["prompt_tokens"] == 15000            # voice bridged


def test_finalize_unchanged_when_no_glossary(tmp_path):
    """Auto-glossary off → no submit_usage → finalize total is translate-only,
    identical to pre-fix behaviour (no double-count, no regression)."""
    paths = BookPaths(epub_id="t-1", root=tmp_path)
    finalize_usage = {"gpt-5.4-mini": _bucket(51, 211074, 197889)}
    merged = merge_usage_snapshots(_load_submit_usage(paths), finalize_usage) or None
    assert merged is not None
    assert list(merged) == ["gpt-5.4-mini"]
