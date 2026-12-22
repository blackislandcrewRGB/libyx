"""An unpriced run must be self-describing in the calibration corpus (D-230).

`PRICING["unknown"]` is an all-zero row, so `compute_cost_usd` returns a
perfectly valid 0.0 for a model it cannot price. `09a23ae` stopped that false
zero reaching `production_summary.json`, but the calibration write path derives
cost independently — three of its four call sites compute straight from an
aggregator snapshot and never consult run_stats — so the corpus kept recording
0.0 for real, paid-for runs.

The corpus already distinguishes two states and says so in
`CalibrationRecord`'s docstring: `None` = "this cell wasn't exercised",
`0.0` = "ran, spent nothing". An unpriced run is a THIRD state — "ran, spent
real money, cannot price it" — so it gets its own field rather than a third
meaning bolted onto `None`.
"""

from __future__ import annotations

import json

import pytest

from app.calibration import emit_calibration_record
from app.storage import BookPaths

_PRICED = "claude-haiku-4-5-20251001"
# A real OpenRouter response echo: the bare upstream id, in no alias map.
_UNPRICED = "qwen/qwen3-8b-04-28"

_TOKENS = {"calls": 20, "prompt_tokens": 122_853, "completion_tokens": 98_849}


@pytest.fixture
def emit(tmp_path):
    """Write one record and hand back the parsed JSON."""
    root = tmp_path / "books" / "unpriced-book"
    root.mkdir(parents=True, exist_ok=True)

    def _emit(**kwargs):
        base = dict(
            paths=BookPaths(epub_id="unpriced-book", root=root),
            job_id="job-1",
            job_kind="translate",
            target_language="Swedish",
            mode="realtime",
            models={"translate": _PRICED},
            per_pass_usage={"translate": {"model": _PRICED}},
            pass1b_attempts=None,
            split_fallback_events=0,
            usage_by_model_full={},
            total_cost_usd=1.0,
            cache_savings_usd=0.0,
            wall_clock_seconds=1.0,
            target_chars=None,
        )
        base.update(kwargs)
        out = emit_calibration_record(**base)
        assert out is not None, "emit is best-effort but must succeed here"
        return json.loads(out.read_text(encoding="utf-8"))
    return _emit


# ── The record schema ───────────────────────────────────────────────────────


def test_unpriced_defaults_to_false(emit) -> None:
    """Additive field: every existing caller keeps writing a priced record."""
    assert emit()["unpriced"] is False


def test_unpriced_record_carries_the_flag_and_no_numeric_cost(emit) -> None:
    record = emit(unpriced=True, total_cost_usd=None, cache_savings_usd=None)
    assert record["unpriced"] is True
    assert record["total_cost_usd"] is None
    assert record["cache_savings_usd"] is None


def test_adding_the_field_did_not_bump_the_schema(emit) -> None:
    """calibration.py's own rule: a new field with a sensible default is
    additive. A bump would make the diag readers reject every v4 record."""
    from app.calibration import CALIBRATION_SCHEMA_VERSION
    assert CALIBRATION_SCHEMA_VERSION == 4
    assert emit()["schema_version"] == 4


# ── Derivation at the choke point ───────────────────────────────────────────


def _emitted_via_jobs(tmp_path, usage, monkeypatch):
    """Drive jobs._emit_calibration with `usage` bound as the live aggregator
    snapshot, and return the record it wrote.

    This is the single point all four call sites funnel through
    (test_all_calibration_writes_go_through_the_choke_point pins that), so
    exercising it here covers every site's flag derivation at once.
    """
    from app import jobs

    captured: dict = {}

    class _FakeAgg:
        def snapshot(self):
            return usage

    monkeypatch.setattr(jobs, "current_aggregator", lambda: _FakeAgg())
    monkeypatch.setattr(jobs, "_split_fallback_count", lambda: 0)
    monkeypatch.setattr(
        jobs, "emit_calibration_record",
        lambda **kw: captured.update(kw),
    )
    jobs._emit_calibration(
        paths=BookPaths(epub_id="unpriced-book", root=tmp_path),
        job_id="job-1", job_kind="translate",
        target_language="Swedish", mode="realtime",
        models={"translate": _PRICED},
        per_pass_usage={"translate": {"model": _PRICED}},
        pass1b_attempts=None, started_at=None, target_chars=None,
        # Both call-site shapes are represented: a site that computed a float
        # (the three aggregator-snapshot sites) must still be overridden.
        cost_usd=0.0, cache_savings_usd=0.0,
    )
    return captured


def test_priced_usage_is_not_flagged(tmp_path, monkeypatch) -> None:
    """Regression guard for the common path."""
    kw = _emitted_via_jobs(tmp_path, {_PRICED: dict(_TOKENS)}, monkeypatch)
    assert kw["unpriced"] is False
    assert kw["total_cost_usd"] == 0.0        # caller's value, untouched
    assert kw["cache_savings_usd"] == 0.0


def test_unpriced_usage_is_flagged_and_costs_nulled(tmp_path, monkeypatch) -> None:
    kw = _emitted_via_jobs(tmp_path, {_UNPRICED: dict(_TOKENS)}, monkeypatch)
    assert kw["unpriced"] is True
    assert kw["total_cost_usd"] is None
    assert kw["cache_savings_usd"] is None


def test_mixed_usage_is_treated_as_unpriced(tmp_path, monkeypatch) -> None:
    """A priced glossary model beside an unpriced translate model still has no
    honest total — a partial sum would understate real spend."""
    kw = _emitted_via_jobs(
        tmp_path, {_PRICED: dict(_TOKENS), _UNPRICED: dict(_TOKENS)}, monkeypatch,
    )
    assert kw["unpriced"] is True
    assert kw["total_cost_usd"] is None


def test_empty_usage_is_not_unpriced(tmp_path, monkeypatch) -> None:
    """No usage is "nothing ran", not "cannot be priced" — the caller's cost
    (a real 0.0, or None for a pass that didn't run) must survive."""
    kw = _emitted_via_jobs(tmp_path, {}, monkeypatch)
    assert kw["unpriced"] is False
    assert kw["total_cost_usd"] == 0.0


def test_flag_describes_the_snapshot_that_lands_in_the_record(
    tmp_path, monkeypatch,
) -> None:
    """The flag must be derived from the SAME dict passed as
    usage_by_model_full — deriving it from a separately-fetched aggregate
    would let the two drift apart within one record."""
    usage = {_UNPRICED: dict(_TOKENS)}
    kw = _emitted_via_jobs(tmp_path, usage, monkeypatch)
    assert kw["usage_by_model_full"] == usage
    assert kw["unpriced"] is True


def test_all_calibration_writes_go_through_the_choke_point() -> None:
    """The four emit sites (jobs.py ~854/~995/~1600/~1660) compute cost four
    different ways, so the flag is derived at the one place they share. If a
    fifth site ever calls emit_calibration_record directly it would bypass the
    derivation entirely — pin the invariant rather than trust convention."""
    import inspect

    from app import jobs

    source = inspect.getsource(jobs)
    assert source.count("emit_calibration_record(") == 1, (
        "emit_calibration_record must be called only from _emit_calibration; "
        "a direct call elsewhere skips the unpriced derivation"
    )
    assert source.count("_emit_calibration(") >= 5  # 1 def + 4 call sites


# ── Aggregate safety: the corpus reader ─────────────────────────────────────


def test_diag_reader_never_reports_a_numeric_cost_for_an_unpriced_record() -> None:
    """scripts/diag/_common.py used `float(... or 0.0)`, which turned an
    unpriced record straight back into the fabricated zero this whole change
    exists to prevent. It has zero callers today; this pins it before it
    acquires one."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diag"))
    from _common import Record  # type: ignore[import-not-found]

    unpriced = Record(path=Path("x.json"), data={
        "unpriced": True, "total_cost_usd": None,
        "usage_by_model_full": {_UNPRICED: dict(_TOKENS)},
    })
    assert unpriced.unpriced is True
    assert unpriced.cost_usd is None
    # The distinction the old accessor destroyed:
    real_zero = Record(path=Path("y.json"), data={"total_cost_usd": 0.0})
    not_exercised = Record(path=Path("z.json"), data={})
    assert real_zero.cost_usd == 0.0
    assert not_exercised.cost_usd is None
    assert real_zero.unpriced is False and not_exercised.unpriced is False


def test_summing_a_corpus_must_skip_unpriced_rather_than_coerce() -> None:
    """The aggregate-safety property in one line: no arithmetic over the
    corpus can silently absorb an unpriced record as 0.0."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diag"))
    from _common import Record  # type: ignore[import-not-found]

    records = [
        Record(path=Path("a.json"), data={"total_cost_usd": 1.50}),
        Record(path=Path("b.json"), data={"total_cost_usd": 0.0}),
        Record(path=Path("c.json"), data={"unpriced": True, "total_cost_usd": None}),
    ]
    priced = [r.cost_usd for r in records if r.cost_usd is not None]
    assert priced == [1.50, 0.0]
    assert sum(priced) == 1.50
    # A caller that forgets to filter gets a TypeError, not a wrong number.
    with pytest.raises(TypeError):
        sum(r.cost_usd for r in records)  # type: ignore[misc]
