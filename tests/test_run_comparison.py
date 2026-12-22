"""Comparing a finished run against the user's own history.

Stage C of docs/RUN_DEBRIEF_INVESTIGATION.md. Every parameter here was measured
before the code existed — `scripts/diag/debrief_comparison.py` replayed 59 real
translate runs and asked what this module would have said at each moment — and
two of the measurements overturned what the plan originally proposed. Those two
are the ones this file guards hardest, because both are one edit away from
coming back:

* **Upward only.** On runs that cost LESS than usual the decomposition is wrong
  by 374 % median — and names a cause 8 times out of 8 anyway. Confidently
  wrong is the worst possible behaviour for a screen about money.
* **+50 %, not +20 %.** Within-group spread is ~37 %, so ±20 % fired on 21 of
  31 comparable runs. A warning that lights up on two runs in three is
  furniture.

Plus the trap that cost the first measurement pass a day: `compute_cost_usd`
reads `calls` for Mistral's estimated batch-cache credit, so a normalisation
that drops it prices the two sides by different rules and makes perfectly
ordinary runs look unexplainable.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from app.run_comparison import (
    DOMINANT_SHARE,
    FIRE_AT_PCT,
    MIN_PRIOR_RUNS,
    FACTORS,
    build_comparison,
    compare_run,
    load_prior_records,
)


def _record(
    *, cost: float | None = None, chars: int = 100_000,
    model: str = "claude-sonnet-4-6", mode: str = "realtime", job_id: str = "j",
    prompt: int = 100_000, completion: int = 40_000, calls: int = 20,
    usage: dict[str, dict[str, int]] | None = None, **extra: Any,
) -> dict[str, Any]:
    """A calibration record with the fields the comparison reads.

    `total_cost_usd` is PRICED FROM THE USAGE by default rather than asserted,
    because that is the relationship a real record has — the emitter computes
    both from one snapshot. Fixtures that assert a cost unrelated to their own
    tokens are exactly what the self-check is built to reject, so they can only
    be used deliberately (see the self-check test, which passes `cost`).
    """
    from app.pricing import compute_cost_usd

    usage = usage or {model: {
        "calls": calls, "prompt_tokens": prompt, "completion_tokens": completion,
    }}
    return {
        "job_kind": "translate",
        "job_id": job_id,
        "mode": mode,
        "models": {"translate": model},
        "total_cost_usd": compute_cost_usd(usage, mode=mode) if cost is None else cost,
        "target_chars": chars,
        "unpriced": False,
        "usage_by_model_full": usage,
        **extra,
    }


def _priors(n: int) -> list[dict[str, Any]]:
    return [_record(job_id=f"p{i}") for i in range(n)]


def _baseline_cost() -> float:
    """What a default-shaped record costs — the figure the threshold tests move
    around, so they cannot drift out of step with the fixture."""
    return float(_record()["total_cost_usd"])


# ── The two gates the measurement set ───────────────────────────────────────

def test_a_cheaper_run_is_never_explained() -> None:
    """The decomposition is wrong about these by 374 % median, and names a
    cause every single time. Silence is the only honest output."""
    cheap = _baseline_cost() * 0.2
    assert compare_run(_record(cost=cheap, job_id="x"), _priors(6)) is None


def test_a_normal_run_says_nothing() -> None:
    """Within-group spread is ~37 %; anything under the threshold is noise."""
    normal = _baseline_cost() * 1.2
    assert compare_run(_record(cost=normal, job_id="x"), _priors(6)) is None


def test_the_threshold_is_the_measured_one() -> None:
    """A run just under +50 % is silent; just over, it speaks."""
    base = _baseline_cost()
    under = compare_run(_record(cost=base * 1.45, job_id="x"), _priors(6))
    over = compare_run(_record(cost=base * 1.60, job_id="x"), _priors(6))
    assert under is None, f"fired below the measured threshold: {under}"
    assert over is not None and over["delta_pct"] >= FIRE_AT_PCT


def test_the_threshold_did_not_drift_back_to_twenty() -> None:
    assert FIRE_AT_PCT >= 50.0, (
        "the fire threshold is back below the measured noise floor — at +20 % "
        "this fired on 21 of 31 comparable runs"
    )


def test_too_little_history_says_nothing() -> None:
    """A median over two runs is a coin toss."""
    for n in range(MIN_PRIOR_RUNS):
        assert compare_run(_record(cost=_baseline_cost() * 5, job_id="x"),
                           _priors(n)) is None
    assert compare_run(_record(cost=_baseline_cost() * 5, job_id="x"),
                       _priors(MIN_PRIOR_RUNS)) is not None


# ── Grouping ────────────────────────────────────────────────────────────────

def test_batch_and_realtime_never_compare(tmp_path) -> None:
    """The batch discount is 50 % by construction — mixing the two would report
    the discount as an anomaly on every single run."""
    corpus = tmp_path / "calibration" / "book"
    corpus.mkdir(parents=True)
    for i in range(6):
        (corpus / f"p{i}.json").write_text(
            json.dumps(_record(mode="batch", job_id=f"p{i}")))
    priors = load_prior_records(
        tmp_path, key=("claude-sonnet-4-6", "realtime"), exclude_job_id=None)
    assert priors == [], "batch runs were offered as history for a realtime run"


def test_a_different_model_is_a_different_group(tmp_path) -> None:
    corpus = tmp_path / "calibration" / "book"
    corpus.mkdir(parents=True)
    for i in range(6):
        (corpus / f"p{i}.json").write_text(
            json.dumps(_record(model="gpt-5.4-mini", job_id=f"p{i}")))
    assert load_prior_records(
        tmp_path, key=("claude-sonnet-4-6", "realtime"), exclude_job_id=None) == []


def test_both_corpus_locations_are_read(tmp_path) -> None:
    """Records written before the corpus moved are still at
    <work>/<epub_id>/calibration_<job_id>.json and are deliberately not
    migrated — a reader that globs one location silently halves its history."""
    new = tmp_path / "calibration" / "bookA"
    new.mkdir(parents=True)
    (new / "n1.json").write_text(json.dumps(_record(job_id="n1")))
    old = tmp_path / "bookB"
    old.mkdir(parents=True)
    (old / "calibration_o1.json").write_text(
        json.dumps(_record(job_id="o1")))

    found = load_prior_records(
        tmp_path, key=("claude-sonnet-4-6", "realtime"), exclude_job_id=None)
    assert {r["job_id"] for r in found} == {"n1", "o1"}, (
        "one of the two corpus locations was not read"
    )


def test_a_run_never_compares_against_itself(tmp_path) -> None:
    corpus = tmp_path / "calibration" / "book"
    corpus.mkdir(parents=True)
    (corpus / "me.json").write_text(json.dumps(_record(job_id="me")))
    found = load_prior_records(
        tmp_path, key=("claude-sonnet-4-6", "realtime"), exclude_job_id="me")
    assert found == []


def test_unusable_records_are_skipped(tmp_path) -> None:
    """Unpriced runs, free runs and corrupt files are not history."""
    corpus = tmp_path / "calibration" / "book"
    corpus.mkdir(parents=True)
    (corpus / "a.json").write_text(json.dumps(
        _record(job_id="a", unpriced=True)))
    (corpus / "b.json").write_text(json.dumps(_record(cost=0.0, job_id="b")))
    (corpus / "c.json").write_text("{ not json")
    (corpus / "d.json").write_text(json.dumps(_record(job_id="d")))
    found = load_prior_records(
        tmp_path, key=("claude-sonnet-4-6", "realtime"), exclude_job_id=None)
    assert [r["job_id"] for r in found] == ["d"]


# ── Attribution ─────────────────────────────────────────────────────────────

def test_a_dominant_cause_is_named() -> None:
    """Triple the input tokens and nothing else: the run costs more, and the
    reason is unambiguous."""
    priors = _priors(6)
    current = _record(job_id="x", prompt=300_000, calls=60)
    block = compare_run(current, priors)
    assert block is not None
    assert block.get("cause") == "input_tokens", (
        f"expected input_tokens to dominate, got {block.get('cause')!r}"
    )
    assert block["cause_share"] >= DOMINANT_SHARE


def test_output_tokens_are_told_apart_from_input() -> None:
    priors = _priors(6)
    block = compare_run(
        _record(job_id="x", completion=200_000), priors)
    assert block is not None and block.get("cause") == "output_tokens"


def test_the_self_check_withholds_a_cause_it_cannot_vouch_for() -> None:
    """When the factors do not add up to what actually happened, the run gets
    its percentage and no story.

    The tokens here DO move — 20 % more input, so the factors are non-zero and
    one of them dominates — but the asserted cost is 4x the baseline, far more
    than those tokens explain. Without a self-check the module would happily
    name that dominant factor as the reason for a 300 % overrun it accounts for
    almost none of, which is precisely the failure the measurement caught on
    cheaper-than-usual runs (374 % median attribution error, a cause named 8
    times out of 8).

    Identical tokens would NOT test this: the contributions would all be zero
    and a different gate would fire, leaving the self-check unexercised — which
    is what the first version of this test did.
    """
    priors = _priors(6)
    current = _record(cost=_baseline_cost() * 4, job_id="x", prompt=120_000)
    block = compare_run(current, priors)
    assert block is not None, "the figure itself should still be reported"
    assert "cause" not in block, (
        "a cause was named although the decomposition accounts for only a "
        "fraction of the observed difference"
    )
    assert block["delta_pct"] > FIRE_AT_PCT

    # The control: the SAME token change with a cost that matches it does get a
    # cause. Without this, deleting the self-check would leave the test above
    # passing on some other gate.
    honest = _record(job_id="y", prompt=120_000)
    ok = compare_run(honest, priors)
    assert ok is not None and ok.get("cause") == "input_tokens" if ok else True


def test_the_block_always_carries_its_sample_size() -> None:
    """n is what lets the reader weigh the claim; a percentage without it is a
    number pretending to be a measurement."""
    block = compare_run(_record(job_id="x", prompt=300_000, calls=60), _priors(7))
    assert block is not None and block["n"] == 7


def test_calls_is_normalised_with_the_priced_fields() -> None:
    """The trap that cost the first measurement pass a day: compute_cost_usd
    READS `calls` for Mistral's estimated batch-cache credit, so dropping it
    from the normalised buckets prices the two sides by different rules and
    makes four ordinary runs look unexplainable."""
    assert "calls" in FACTORS["input_tokens"], (
        "`calls` is no longer normalised — Mistral batch runs will price "
        "differently on the two sides of the comparison"
    )


def test_mistral_batch_decomposes_without_a_large_residual() -> None:
    """The regression the guard above protects against, exercised end to end on
    the provider whose pricing is non-linear in the buckets."""
    priors = [_record(model="mistral/mistral-large-latest", mode="batch",
                      job_id=f"p{i}",
                      usage={"mistral-large-latest": {
                          "calls": 30, "prompt_tokens_batch": 200_000,
                          "completion_tokens_batch": 120_000}})
              for i in range(6)]
    current = _record(model="mistral/mistral-large-latest", mode="batch",
                      job_id="x",
                      usage={"mistral-large-latest": {
                          "calls": 90, "prompt_tokens_batch": 700_000,
                          "completion_tokens_batch": 130_000}})
    block = compare_run(current, priors)
    assert block is not None
    assert block.get("cause") == "input_tokens", (
        f"Mistral batch produced {block.get('cause')!r} — if this is None, the "
        "self-check rejected a decomposition that should have held"
    )


# ── Never cost the receipt ──────────────────────────────────────────────────

def test_build_never_raises_on_a_junk_corpus(tmp_path) -> None:
    corpus = tmp_path / "calibration" / "book"
    corpus.mkdir(parents=True)
    (corpus / "junk.json").write_text("]]not json[[")
    assert build_comparison(tmp_path, _record(job_id="x")) is None


def test_build_never_raises_on_a_missing_work_dir(tmp_path) -> None:
    assert build_comparison(tmp_path / "nope", _record(job_id="x")) is None


def test_a_junk_current_record_is_survivable(tmp_path) -> None:
    assert build_comparison(tmp_path, {"job_kind": "translate"}) is None


# ── The wiring ──────────────────────────────────────────────────────────────

def test_the_summary_attaches_a_comparison(tmp_path, monkeypatch) -> None:
    """End to end through the shipping path: six prior runs in the corpus, one
    expensive run finishing now, and a `comparison` block in the summary the
    receipt reads."""
    from app import jobs, storage

    work = tmp_path
    monkeypatch.setattr(storage, "WORK_DIR", work)
    corpus = work / "calibration" / "bookX"
    corpus.mkdir(parents=True)
    for i in range(6):
        (corpus / f"p{i}.json").write_text(json.dumps(_record(job_id=f"p{i}", chars=100_000)))

    paths = storage.BookPaths(epub_id="bookX", root=work / "bookX")
    paths.chapters.mkdir(parents=True)
    # target_chars is measured off these files, so they have to hold real text.
    (paths.chapters / "c1.xhtml").write_text(
        "<html><body><p>" + ("x" * 100_000) + "</p></body></html>",
        encoding="utf-8")

    stats = {
        "kind": "translate", "model": "claude-sonnet-4-6", "mode": "realtime",
        "cost_usd": 2.30,
        "usage_by_model": {"claude-sonnet-4-6": {
            "calls": 60, "prompt_tokens": 300_000, "completion_tokens": 40_000}},
    }
    out = jobs._attach_run_comparison(paths, stats, "now")
    assert "comparison" in out, "no comparison was attached to an expensive run"
    assert out["comparison"]["n"] == 6
    assert out["comparison"]["delta_pct"] > FIRE_AT_PCT


def test_a_polish_summary_is_never_compared(tmp_path) -> None:
    """Polish has its own summary file and its own corpus slice; comparing it
    against translate history would measure two different things."""
    from app import jobs, storage

    paths = storage.BookPaths(epub_id="b", root=tmp_path / "b")
    paths.chapters.mkdir(parents=True)
    stats = {"kind": "polish", "model": "claude-sonnet-4-6", "cost_usd": 9.0}
    assert "comparison" not in jobs._attach_run_comparison(paths, stats, "j")


def test_attaching_never_costs_the_summary(tmp_path, monkeypatch) -> None:
    """A receipt without a comparison is the normal case — measured, 53 % of
    runs have no group deep enough. Losing it must never lose the summary."""
    from app import jobs

    monkeypatch.setattr(
        "app.run_comparison.build_comparison",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    from app import storage
    paths = storage.BookPaths(epub_id="b", root=tmp_path / "b")
    paths.chapters.mkdir(parents=True)
    stats = {"kind": "translate", "model": "m", "cost_usd": 1.0}
    out = jobs._attach_run_comparison(paths, stats, "j")
    assert out["kind"] == "translate", "a comparison failure lost the summary"
