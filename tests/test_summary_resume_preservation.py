"""Tests for the resume-protection in _save_polish_summary and
_save_production_summary.

Background: when a polish or finalize job is restarted after every
chapter is already complete on disk, the per-chapter loop
short-circuits (xhtml_path.exists() → continue) and no LLM call fires.
The aggregator therefore reports an empty usage_by_model, and without
protection the saved summary file overwrites the previous run's real
cost / usage / critic stats with zeros.

The fix: _preserve_resume_accounting() reads the prior summary, and
when the new run contributed zero calls but the prior run did record
real work, the accounting fields are preserved on the new write.
Timestamps and metadata still come from the new run.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from app.jobs import (
    _has_any_calls,
    _preserve_resume_accounting,
    _save_polish_summary,
    _save_production_summary,
)
from app.storage import BookPaths


# ── _has_any_calls ──────────────────────────────────────────────────────


@pytest.mark.parametrize("usage,expected", [
    (None, False),
    ({}, False),
    ({"m": {"calls": 0}}, False),
    ({"m": {"calls": 0}, "n": {"calls": 0}}, False),
    ({"m": {"calls": 1}}, True),
    ({"m": {"calls": 0}, "n": {"calls": 5}}, True),
    ({"m": {}}, False),                      # bucket without calls field
    ({"m": {"calls": None}}, False),         # explicit None
    ("not a dict", False),
])
def test_has_any_calls(usage: object, expected: bool) -> None:
    assert _has_any_calls(usage) is expected


# ── _preserve_resume_accounting ────────────────────────────────────────


def _make_stats(
    *,
    calls: int,
    cost: float,
    extra_keys: dict | None = None,
) -> dict:
    """Minimal run-stats dict resembling _build_run_stats output."""
    base = {
        "kind": "polish",
        "started_at": 100.0,
        "finished_at": 200.0,
        "model": "mistral/mistral-large-latest",
        "usage_by_model": {
            "mistral/mistral-large-latest": {
                "calls": calls,
                "prompt_tokens": calls * 1000,
                "completion_tokens": calls * 200,
            },
        } if calls > 0 else {},
        "cost_usd": cost,
        "cache_savings_usd": 0.0,
        "critic_stats": {"critic_calls": calls},
    }
    if extra_keys:
        base.update(extra_keys)
    return base


def test_preserve_when_new_run_did_no_work_but_prior_run_did(
    tmp_path: Path,
) -> None:
    """The classic resume case: prior summary recorded a real polish run;
    new run resumed from disk with no LLM calls. Accounting must be
    preserved.
    """
    summary_path = tmp_path / "polish_summary.json"
    prior = _make_stats(calls=22, cost=1.12)
    summary_path.write_text(json.dumps(prior), encoding="utf-8")

    new_run = _make_stats(calls=0, cost=0.0, extra_keys={
        "started_at": 999.0,    # newer timestamp
        "finished_at": 1099.0,
    })
    merged = _preserve_resume_accounting(summary_path, new_run)

    # Accounting fields from prior:
    assert merged["usage_by_model"] == prior["usage_by_model"]
    assert merged["cost_usd"] == 1.12
    assert merged["critic_stats"] == prior["critic_stats"]
    # Metadata fields from new run:
    assert merged["started_at"] == 999.0
    assert merged["finished_at"] == 1099.0


def test_no_preservation_when_new_run_recorded_calls(tmp_path: Path) -> None:
    """With no coverage reported, a run that did real work replaces.

    This is the conservative default and it still holds. It is not a claim
    that a working run is always the book's whole story — a partial retry is
    not, and `_preserve_resume_accounting` now sums the two when the caller
    reports honest coverage (see tests/test_summary_partial_retry_merge.py).
    What this pins is the answer when coverage is absent or unreported, which
    is every polish call site and every batch salvage / finalize retry: those
    runs re-fetch the immutable batch and re-record its whole usage, so adding
    the prior summary would bill the book twice.
    """
    summary_path = tmp_path / "polish_summary.json"
    summary_path.write_text(
        json.dumps(_make_stats(calls=10, cost=0.50)),
        encoding="utf-8",
    )

    new_run = _make_stats(calls=20, cost=1.00)
    merged = _preserve_resume_accounting(summary_path, new_run)
    assert merged is new_run  # short-circuited, returned unchanged


def test_no_preservation_when_no_prior_summary_on_disk(tmp_path: Path) -> None:
    """Fresh first run with empty usage (degenerate case, but realistic
    for an all-skipped polish): no prior to preserve, write the zero.
    """
    summary_path = tmp_path / "polish_summary.json"
    new_run = _make_stats(calls=0, cost=0.0)
    merged = _preserve_resume_accounting(summary_path, new_run)
    assert merged is new_run


def test_no_preservation_when_prior_summary_also_empty(tmp_path: Path) -> None:
    """If both the prior and the new run have empty usage, nothing
    meaningful to preserve — write the new (with current timestamps).
    """
    summary_path = tmp_path / "polish_summary.json"
    summary_path.write_text(
        json.dumps(_make_stats(calls=0, cost=0.0)),
        encoding="utf-8",
    )

    new_run = _make_stats(calls=0, cost=0.0)
    merged = _preserve_resume_accounting(summary_path, new_run)
    assert merged is new_run


def test_no_preservation_when_prior_summary_unparseable(tmp_path: Path) -> None:
    """A corrupted prior summary must not block the new write."""
    summary_path = tmp_path / "polish_summary.json"
    summary_path.write_text("{not valid json", encoding="utf-8")

    new_run = _make_stats(calls=0, cost=0.0)
    merged = _preserve_resume_accounting(summary_path, new_run)
    assert merged is new_run


# ── _save_polish_summary integration ───────────────────────────────────


def test_save_polish_summary_resume_preserves_prior_cost(tmp_path: Path) -> None:
    """End-to-end: a polish run with empty usage must NOT overwrite a
    prior summary's recorded cost.
    """
    paths = BookPaths(epub_id="test", root=tmp_path)
    prior = _make_stats(calls=22, cost=1.12)
    paths.polish_summary.write_text(json.dumps(prior), encoding="utf-8")

    _save_polish_summary(paths, _make_stats(calls=0, cost=0.0))

    saved = json.loads(paths.polish_summary.read_text(encoding="utf-8"))
    assert saved["cost_usd"] == 1.12
    assert saved["usage_by_model"] == prior["usage_by_model"]


def test_save_polish_summary_real_run_overwrites_prior(tmp_path: Path) -> None:
    """A polish run with real calls must overwrite normally."""
    paths = BookPaths(epub_id="test", root=tmp_path)
    paths.polish_summary.write_text(
        json.dumps(_make_stats(calls=22, cost=1.12)),
        encoding="utf-8",
    )

    _save_polish_summary(paths, _make_stats(calls=30, cost=2.00))

    saved = json.loads(paths.polish_summary.read_text(encoding="utf-8"))
    assert saved["cost_usd"] == 2.00


# ── _save_production_summary integration ───────────────────────────────


def test_save_production_summary_resume_preserves_prior_cost(
    tmp_path: Path,
) -> None:
    """Same protection on the translate side — finalize-retry where every
    chapter is already complete must not zero out the original cost.
    """
    paths = BookPaths(epub_id="test", root=tmp_path)
    prior = _make_stats(calls=33, cost=1.50)
    paths.production_summary.write_text(json.dumps(prior), encoding="utf-8")

    _save_production_summary(paths, _make_stats(calls=0, cost=0.0))

    saved = json.loads(paths.production_summary.read_text(encoding="utf-8"))
    assert saved["cost_usd"] == 1.50
