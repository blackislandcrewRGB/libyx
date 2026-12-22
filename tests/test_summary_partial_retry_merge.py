"""A retry over part of a book must not become the book's whole cost record.

WHAT THIS PROTECTS. `production_summary.json` is the book-level money record.
`src-tauri/src/db.rs` reads its `cost_usd` as `book_spend`, and that one number
feeds the Stats lifetime total, the monthly bars, `avg_cost_usd`,
cheapest/priciest book, the per-model cost table and the Library's "Most
expensive first" sort. For a BYOK user it is the figure reconciled against a
provider invoice.

Run 1 translates a 40-chapter book; 6 chapters fail. Under the 50 % gate the
run still finalizes, and the summary records the whole book's spend. The app's
own text then invites the retry — chapters that finished are reused for free.
Run 2 gets a fresh aggregator holding only those 6 chapters, so
`_has_any_calls` is True, `_preserve_resume_accounting` short-circuits, and the
file is rewritten with the retry's spend alone. The book billed the sum; every
surface in the app shows the remainder.

THE CASE THE OLD SHORT-CIRCUIT WAS GUARDING, which a naive merge would break:
a batch finalize retry or a Recover re-fetches the provider's results — the
batch is immutable — and re-records the WHOLE batch's usage into the new job's
aggregator. There the new run's usage already is the whole story, and adding
the prior summary to it would report roughly double. The codebase already knows
this: `_batch_run_coverage` returns `chapters_translated=None` for exactly
those two cases, with a docstring telling you not to "fix" the None.

So the merge is gated on that same signal rather than on "did this run make any
calls". Coverage must be a real count AND smaller than the book — a partial
run, and honestly partial. `None` never merges, so the batch retry and salvage
paths keep the behaviour they have today.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.jobs import _preserve_resume_accounting


def _stats(*, model: str = "m1", calls: int, cost: float | None,
           savings: float = 0.0) -> dict:
    return {
        "kind": "translate",
        "usage_by_model": {
            model: {"calls": calls,
                    "prompt_tokens": calls * 1000,
                    "completion_tokens": calls * 200},
        } if calls > 0 else {},
        "cost_usd": cost,
        "cache_savings_usd": savings,
    }


def _prior(tmp_path: Path, stats: dict) -> Path:
    p = tmp_path / "production_summary.json"
    p.write_text(json.dumps(stats), encoding="utf-8")
    return p


# ── the defect ──────────────────────────────────────────────────────────────

def test_a_six_chapter_retry_does_not_erase_a_forty_chapter_bill(
        tmp_path: Path) -> None:
    path = _prior(tmp_path, _stats(calls=34, cost=2.10))
    new = _stats(calls=6, cost=0.31)

    merged = _preserve_resume_accounting(
        path, new, chapters_translated=6, chapters_total=40)

    assert merged["cost_usd"] == 2.41, (
        "the book billed 2.41 and the record says only what the retry spent"
    )
    assert merged["usage_by_model"]["m1"]["calls"] == 40
    assert merged["usage_by_model"]["m1"]["prompt_tokens"] == 40_000


def test_the_merge_sums_per_model_and_keeps_models_the_retry_never_used(
        tmp_path: Path) -> None:
    """A retry on a different model must not drop the first run's model row.

    The per-model cost table reads this dict directly.
    """
    path = _prior(tmp_path, _stats(model="opus", calls=34, cost=2.10))
    new = _stats(model="haiku", calls=6, cost=0.31)

    merged = _preserve_resume_accounting(
        path, new, chapters_translated=6, chapters_total=40)

    assert set(merged["usage_by_model"]) == {"opus", "haiku"}
    assert merged["usage_by_model"]["opus"]["calls"] == 34
    assert merged["usage_by_model"]["haiku"]["calls"] == 6


def test_cache_savings_are_summed_with_the_cost(tmp_path: Path) -> None:
    path = _prior(tmp_path, _stats(calls=34, cost=2.10, savings=0.40))
    new = _stats(calls=6, cost=0.31, savings=0.05)

    merged = _preserve_resume_accounting(
        path, new, chapters_translated=6, chapters_total=40)
    assert merged["cache_savings_usd"] == 0.45


# ── the cases the merge must NOT touch ──────────────────────────────────────

def test_a_full_rerun_replaces_rather_than_adds(tmp_path: Path) -> None:
    """Coverage equal to the book means this run is the whole story."""
    path = _prior(tmp_path, _stats(calls=40, cost=2.10))
    new = _stats(calls=40, cost=1.90)

    merged = _preserve_resume_accounting(
        path, new, chapters_translated=40, chapters_total=40)
    assert merged is new


def test_unreported_coverage_never_merges(tmp_path: Path) -> None:
    """The batch salvage / finalize-retry path.

    `_batch_run_coverage` reports None there because the re-fetch re-records
    the whole batch's usage into this run. Merging would double the book.
    """
    path = _prior(tmp_path, _stats(calls=40, cost=2.10))
    new = _stats(calls=40, cost=2.10)

    merged = _preserve_resume_accounting(
        path, new, chapters_translated=None, chapters_total=40)
    assert merged is new, (
        "coverage is unreported, so this run may already carry the whole "
        "batch's tokens — adding the prior summary would bill the book twice"
    )


def test_an_unpriced_side_makes_the_total_unpriced(tmp_path: Path) -> None:
    """`None` cost means "this run ran on a model with no price row".

    `_build_run_stats` writes None rather than a false $0.00 precisely so no
    surface reports a paid run as free. A sum that treated None as zero would
    reintroduce exactly that.
    """
    path = _prior(tmp_path, _stats(calls=34, cost=None))
    new = _stats(calls=6, cost=0.31)

    merged = _preserve_resume_accounting(
        path, new, chapters_translated=6, chapters_total=40)
    assert merged["cost_usd"] is None


def test_a_zero_call_resume_still_preserves_rather_than_merges(
        tmp_path: Path) -> None:
    """The original protection is untouched: nothing new to add, so keep."""
    path = _prior(tmp_path, _stats(calls=34, cost=2.10))
    new = _stats(calls=0, cost=0.0)

    merged = _preserve_resume_accounting(
        path, new, chapters_translated=0, chapters_total=40)
    assert merged["cost_usd"] == 2.10
    assert merged["usage_by_model"]["m1"]["calls"] == 34


def test_the_second_save_in_the_same_job_does_not_add_the_retry_twice(
        tmp_path: Path) -> None:
    """Every finalize path saves the summary twice.

    Once before the post-normalize colophon re-render and once after, both from
    the same run's stats. The old preserve was replace-based and so idempotent
    for free; an additive merge is not. The second save must recognise a file
    that already contains this run and keep the total rather than doubling it.
    """
    path = _prior(tmp_path, _stats(calls=34, cost=2.10))
    new = _stats(calls=6, cost=0.31)

    first = _preserve_resume_accounting(
        path, new, chapters_translated=6, chapters_total=40, job_id="job-1")
    assert first["cost_usd"] == 2.41
    path.write_text(json.dumps(first), encoding="utf-8")

    second = _preserve_resume_accounting(
        path, dict(new), chapters_translated=6, chapters_total=40,
        job_id="job-1")
    assert second["cost_usd"] == 2.41, (
        "the second save added this run's spend to a file that already held it"
    )
    assert second["usage_by_model"]["m1"]["calls"] == 40

    path.write_text(json.dumps(second), encoding="utf-8")
    third = _preserve_resume_accounting(
        path, dict(new), chapters_translated=6, chapters_total=40,
        job_id="job-1")
    assert third["cost_usd"] == 2.41


def test_a_later_job_still_adds_its_own_spend(tmp_path: Path) -> None:
    """The idempotency stamp is per job, not a permanent freeze.

    A third run over the remaining chapters is new money and must be added.
    """
    path = _prior(tmp_path, _stats(calls=34, cost=2.10))
    first = _preserve_resume_accounting(
        path, _stats(calls=6, cost=0.31),
        chapters_translated=6, chapters_total=40, job_id="job-1")
    path.write_text(json.dumps(first), encoding="utf-8")

    second = _preserve_resume_accounting(
        path, _stats(calls=2, cost=0.10),
        chapters_translated=2, chapters_total=40, job_id="job-2")
    assert second["cost_usd"] == 2.51
    assert second["usage_by_model"]["m1"]["calls"] == 42
