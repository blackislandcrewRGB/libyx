"""Tests for the glossary-cost attachment in production_summary +
colophon rendering.

A translate run produces production_summary.json with cost_usd for
the translate pass only. The glossary pass (Pass 1a + Pass 1b) runs
as a separate job and writes its own calibration_<job_id>.json.
Without folding the glossary cost in, the colophon and Files & Jobs
view under-report the total Anthropic / Mistral spend by the
glossary's contribution (€0.50 was the gap on Solar Draw).

The fix: _save_production_summary calls _attach_glossary_stats,
which scans paths.root for the latest calibration record with
job_kind in {glossary, glossary_two_pass} and copies its cost /
usage into the summary as glossary_*_eur / glossary_usage_by_model.
The colophon's cost-row sum and token-merge then include those
fields automatically.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.colophon import _build_cost_rows, _merge_usage, _get_l10n

_L10N = _get_l10n("English")
from app.jobs import (
    _attach_glossary_stats,
    _glossary_calibration_totals,
    _save_production_summary,
    emit_inline_glossary_calibration,
)
from app.storage import BookPaths


# ── _glossary_calibration_totals ────────────────────────────────────────


def _write_calibration(
    paths: BookPaths,
    job_id: str,
    *,
    job_kind: str,
    total_cost_usd: float | None = 0.5,
    cache_savings_usd: float | None = -0.03,
    usage_by_model_full: dict | None = None,
) -> Path:
    cal = paths.root / f"calibration_{job_id}.json"
    cal.write_text(
        json.dumps({
            "job_kind": job_kind,
            "job_id": job_id,
            "total_cost_usd": total_cost_usd,
            "cache_savings_usd": cache_savings_usd,
            "usage_by_model_full": usage_by_model_full or {
                "claude-sonnet-4-6": {
                    "calls": 1,
                    "prompt_tokens": 84005,
                    "completion_tokens": 2190,
                },
            },
        }),
        encoding="utf-8",
    )
    return cal


def test_glossary_totals_ignore_other_job_kinds(tmp_path: Path) -> None:
    """Other calibration files (translate, polish) must be ignored —
    only glossary / glossary_two_pass records qualify.
    """
    paths = BookPaths(epub_id="test", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    _write_calibration(paths, "trans1", job_kind="translate")
    _write_calibration(paths, "polish1", job_kind="polish")
    _write_calibration(
        paths, "glo1", job_kind="glossary_two_pass",
        total_cost_usd=0.50,
    )
    data = _glossary_calibration_totals(paths)
    assert data is not None
    assert data["total_cost_usd"] == 0.50
    assert data["record_count"] == 1


def test_glossary_totals_sum_every_pass_the_book_paid_for(tmp_path: Path) -> None:
    """**Replaces** a test that pinned the opposite rule ("pick the most recent
    so the summary reflects the current run, not a stale earlier attempt").

    That rule was written when at most one glossary record could exist. A book
    can now owe a SECOND pass on a glossary it already has — names for a
    hand-written list (D-298), voice for a voice-less one (D-281) — and the
    upgrade is charged separately. Under newest-wins a $0.08 voice upgrade
    replaced a $1.56 extraction as the book's entire glossary cost: a wrong
    number where the missing record only left an incomplete one.

    Not double-counting: each record holds ONE phase's spend, because
    `_run_glossary_as_phase` emits at most once per call and the realtime path
    gives that call its own aggregator. And nothing already written moves —
    measured, 0 of 90 books in the reference library have more than one record.
    """
    import os

    paths = BookPaths(epub_id="test", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    older = _write_calibration(
        paths, "old", job_kind="glossary_two_pass",
        total_cost_usd=0.30, cache_savings_usd=-0.02,
        usage_by_model_full={"claude-haiku-4-5-20251001": {
            "calls": 2, "prompt_tokens": 100}},
    )
    os.utime(older, (1000.0, 1000.0))
    _write_calibration(
        paths, "upgrade", job_kind="glossary_two_pass",
        total_cost_usd=0.55, cache_savings_usd=-0.01,
        usage_by_model_full={"claude-haiku-4-5-20251001": {
            "calls": 1, "prompt_tokens": 40}},
    )
    data = _glossary_calibration_totals(paths)
    assert data is not None
    assert data["total_cost_usd"] == pytest.approx(0.85)
    assert data["cache_savings_usd"] == pytest.approx(-0.03)
    # Same model on both passes merges into one bucket rather than the newer
    # one winning — the colophon renders these as the book's token breakdown.
    assert data["usage_by_model_full"] == {
        "claude-haiku-4-5-20251001": {"calls": 3, "prompt_tokens": 140},
    }


def test_glossary_totals_return_none_when_missing(
    tmp_path: Path,
) -> None:
    """A book with no glossary pass yet → no calibration record → None."""
    paths = BookPaths(epub_id="test", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    assert _glossary_calibration_totals(paths) is None


def test_glossary_totals_skip_unparseable_files(
    tmp_path: Path,
) -> None:
    """A corrupt calibration file must not block the lookup."""
    paths = BookPaths(epub_id="test", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    (paths.root / "calibration_bad.json").write_text("{not json", encoding="utf-8")
    _write_calibration(
        paths, "good", job_kind="glossary_two_pass",
        total_cost_usd=0.40,
    )
    data = _glossary_calibration_totals(paths)
    assert data is not None
    assert data["total_cost_usd"] == 0.40


def test_an_unpriced_record_does_not_poison_the_sum(tmp_path: Path) -> None:
    """`_emit_calibration` nulls the cost fields rather than fabricating them
    when a bucket cannot be priced (D-230). A null must contribute nothing and
    must not take the priced passes down with it."""
    paths = BookPaths(epub_id="test", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    _write_calibration(paths, "priced", job_kind="glossary_two_pass",
                       total_cost_usd=0.40)
    _write_calibration(paths, "unpriced", job_kind="glossary_two_pass",
                       total_cost_usd=None, cache_savings_usd=None)
    data = _glossary_calibration_totals(paths)
    assert data["total_cost_usd"] == pytest.approx(0.40)


# ── F6: emit_inline_glossary_calibration (realtime write side) ──────────


def test_emit_inline_glossary_calibration_writes_foldable_record(
    tmp_path: Path,
) -> None:
    """F6: the realtime / glossary-editor glossary phase emits a
    glossary_two_pass calibration record whose cost the existing
    _attach_glossary_stats read path folds into the book total. Without it the
    realtime translate's Cost line under-reports by the Pass 1a/1b spend."""
    from app.usage_aggregator import (
        UsageAggregator,
        UsageRecord,
        set_current_aggregator,
    )

    paths = BookPaths(epub_id="cal", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)

    agg = UsageAggregator()
    agg.record(UsageRecord(
        model="claude-haiku-4-5-20251001",
        prompt_tokens=120_000, completion_tokens=8_000,
    ))
    token = set_current_aggregator(agg)
    try:
        emit_inline_glossary_calibration(
            paths=paths, job_id="gcal", target_language="svenska",
            fast_model="claude-haiku-4-5-20251001",
            style_model="claude-opus-4-8",
            snap_pass1a_start={}, snap_after_pass1a=agg.snapshot(),
            snap_after_pass1b=None,
            pass1a_wall=1.0, pass1b_wall=None, pass1b_attempts=None,
            started_at=0.0,
        )
    finally:
        set_current_aggregator(None)
        del token

    # Records live outside the book dir so delete_book cannot erase them
    # (docs/DIAGNOSTIC_SPIKE.md F5). The round-trip below is the load-bearing
    # part: the read path must still find the record at its new home.
    from app.calibration import calibration_dir

    cal = calibration_dir("cal") / "gcal.json"
    assert cal.exists(), "expected a glossary calibration record on disk"
    assert not list(tmp_path.glob("calibration_*.json")), (
        "record must not be written into the book dir"
    )
    rec = json.loads(cal.read_text(encoding="utf-8"))
    assert rec["job_kind"] == "glossary_two_pass"
    assert rec["total_cost_usd"] > 0.0
    # And it folds into the translate cost via the existing read path.
    folded = _attach_glossary_stats({"kind": "translate", "cost_usd": 1.0}, paths)
    assert folded["glossary_cost_usd"] == rec["total_cost_usd"] > 0.0


def test_emit_inline_glossary_calibration_noop_when_aggregator_empty(
    tmp_path: Path,
) -> None:
    """No recorded spend (e.g. a fully-cached glossary reuse) → no calibration
    file, so a later translate isn't handed a bogus $0 glossary record."""
    from app.usage_aggregator import UsageAggregator, set_current_aggregator

    paths = BookPaths(epub_id="cal2", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)

    token = set_current_aggregator(UsageAggregator())  # empty
    try:
        emit_inline_glossary_calibration(
            paths=paths, job_id="empty", target_language="svenska",
            fast_model="claude-haiku-4-5-20251001",
            style_model="claude-opus-4-8",
            snap_pass1a_start={}, snap_after_pass1a={}, snap_after_pass1b=None,
            pass1a_wall=None, pass1b_wall=None, pass1b_attempts=None,
            started_at=0.0,
        )
    finally:
        set_current_aggregator(None)
        del token

    assert list(tmp_path.glob("calibration_*.json")) == []


# ── _attach_glossary_stats ──────────────────────────────────────────────


def test_attach_glossary_stats_adds_fields(tmp_path: Path) -> None:
    paths = BookPaths(epub_id="test", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    _write_calibration(
        paths, "g", job_kind="glossary_two_pass",
        total_cost_usd=0.50, cache_savings_usd=-0.03,
        usage_by_model_full={
            "claude-opus-4-7": {"calls": 1, "prompt_tokens": 17938},
        },
    )
    base = {"kind": "translate", "cost_usd": 1.47}
    out = _attach_glossary_stats(base, paths)
    assert out["glossary_cost_usd"] == 0.50
    assert out["glossary_cache_savings_usd"] == -0.03
    assert "claude-opus-4-7" in out["glossary_usage_by_model"]
    # Non-glossary fields preserved unchanged.
    assert out["cost_usd"] == 1.47
    assert out["kind"] == "translate"


def test_attach_glossary_stats_no_calibration_returns_unchanged(
    tmp_path: Path,
) -> None:
    paths = BookPaths(epub_id="test", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    base = {"kind": "translate", "cost_usd": 1.47}
    out = _attach_glossary_stats(base, paths)
    assert out is base or out == base
    assert "glossary_cost_usd" not in out


# ── _save_production_summary integration ───────────────────────────────


def test_save_production_summary_attaches_glossary(tmp_path: Path) -> None:
    """End-to-end: the saved JSON file carries the glossary fields."""
    paths = BookPaths(epub_id="test", root=tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    _write_calibration(
        paths, "g", job_kind="glossary_two_pass",
        total_cost_usd=0.50,
    )
    run_stats = {
        "kind": "translate",
        "model": "claude-sonnet-4-6",
        "mode": "batch",
        "cost_usd": 1.47,
        "cache_savings_usd": -0.13,
        "usage_by_model": {
            "claude-sonnet-4-6": {
                "calls": 19, "prompt_tokens": 120634,
                "completion_tokens": 150974,
            },
        },
    }
    _save_production_summary(paths, run_stats)

    saved = json.loads(paths.production_summary.read_text(encoding="utf-8"))
    assert saved["cost_usd"] == 1.47
    assert saved["glossary_cost_usd"] == 0.50


# ── Colophon: cost row + token merge include glossary ──────────────────


def test_colophon_cost_row_includes_glossary() -> None:
    """The 'Kostnad' row must show translate + glossary combined."""
    translate_stats = {
        "kind": "translate",
        "model": "claude-sonnet-4-6",
        "model_label": "Sonnet 4.6",
        "cost_usd": 1.47,
        "cache_savings_usd": -0.13,
        "glossary_cost_usd": 0.50,
        "glossary_cache_savings_usd": -0.03,
        "usage_by_model": {
            "claude-sonnet-4-6": {
                "prompt_tokens": 120634, "completion_tokens": 150974,
            },
        },
        "glossary_usage_by_model": {
            "claude-opus-4-7": {
                "prompt_tokens": 17938, "completion_tokens": 4309,
            },
        },
    }
    rows = _build_cost_rows(translate_stats, polish_stats=None, l10n=_L10N)
    cost_row = next(r for r in rows if r[0] == "Cost:")
    # Combined: 1.47 + 0.50 = 1.97 €
    assert "1.97" in cost_row[1] or "1,97" in cost_row[1]


def test_colophon_token_merge_includes_glossary_models() -> None:
    """Glossary's per-model tokens must show up in the breakdown rows."""
    translate_stats = {
        "kind": "translate",
        "usage_by_model": {
            "claude-sonnet-4-6": {
                "prompt_tokens": 120634, "completion_tokens": 150974,
            },
        },
        "glossary_usage_by_model": {
            "claude-opus-4-7": {
                "prompt_tokens": 17938, "completion_tokens": 4309,
            },
        },
    }
    merged = _merge_usage(translate_stats, None)
    assert "claude-sonnet-4-6" in merged
    assert "claude-opus-4-7" in merged
    assert merged["claude-sonnet-4-6"]["prompt_tokens"] == 120634
    assert merged["claude-opus-4-7"]["prompt_tokens"] == 17938


def test_colophon_glossary_same_model_as_translate_sums() -> None:
    """If glossary used the same model as translate (e.g., both Sonnet),
    the merged bucket should sum prompts and completions instead of
    creating a duplicate entry.
    """
    translate_stats = {
        "kind": "translate",
        "usage_by_model": {
            "claude-sonnet-4-6": {"prompt_tokens": 100, "completion_tokens": 50},
        },
        "glossary_usage_by_model": {
            "claude-sonnet-4-6": {"prompt_tokens": 200, "completion_tokens": 30},
        },
    }
    merged = _merge_usage(translate_stats, None)
    assert list(merged.keys()) == ["claude-sonnet-4-6"]
    assert merged["claude-sonnet-4-6"]["prompt_tokens"] == 300
    assert merged["claude-sonnet-4-6"]["completion_tokens"] == 80
