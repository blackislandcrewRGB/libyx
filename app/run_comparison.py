"""Compare a finished run against the user's own earlier runs on the same model.

Stage C of docs/RUN_DEBRIEF_INVESTIGATION.md, and every parameter in it was
MEASURED before a line of it was written — `scripts/diag/debrief_comparison.py`
replayed 59 real translate runs chronologically and asked what this module would
have said at each moment. Four of the findings are load-bearing here, and two of
them killed the design the plan originally proposed:

* **Upward only.** Attribution reproduces the observed difference with 6 %
  median error on runs that cost MORE, and 374 % on runs that cost less — where
  it also names a cause 8 times out of 8, confidently and wrongly. A cheaper
  run therefore gets no comparison at all. Nobody needs an explanation for
  saving money.
* **+50 %, not +20 %.** The natural spread of cost-per-character within one
  (model, mode) group is ~37 % median deviation. A ±20 % threshold fired on 21
  of 31 comparable runs — furniture, not a signal.
* **`target_chars`, not `source_chars`.** Every run is partial: boilerplate is
  skipped by default, so 17 of 17 records that report coverage translated
  20–92 % of their chapters. Dividing a partial run's cost by the whole book's
  length makes cheapness out of skipped front matter. `target_chars` counts
  only the chapters that were written.
* **A self-check.** Both the observed difference and the factors' sum are
  computable here, and when they disagree the decomposition is not to be
  trusted for that run. It then reports the percentage with no cause rather
  than a confident guess.

Everything is best-effort: this is a postscript to a finished, paid run, and a
comparison that cannot be computed must leave the receipt exactly as it would
have been without it.
"""
from __future__ import annotations

import json
import logging
import statistics
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── Measured parameters (see the module docstring for the evidence) ─────────

MIN_PRIOR_RUNS = 3
"""Below this a median is a coin toss — the same rule the Stats tab's
estimate-error column already applies to its own sample size."""

FIRE_AT_PCT = 50.0
"""Only ABOVE this, and only upward. Measured: +20 % fires on two runs in
three."""

DOMINANT_SHARE = 0.25
"""A cause is named only when it accounts for at least this much of the total
movement. Below it, the run gets its percentage and no story."""

SELF_CHECK_TOLERANCE = 0.25
"""Maximum |modelled − observed| / |observed| for the decomposition to be
trusted on a given run."""

MAX_RECORDS_SCANNED = 2000
"""A backstop, not a tuning knob. The corpus is one small JSON per run; a
library of 106 books held 109 of them. This only bounds the pathological case
so a finished run can never be delayed by a directory that grew unnoticed."""

# Bucket groups → the cause the debrief names. Every priced field the aggregator
# records appears in exactly one group; a field in none would vanish into the
# residual and look like an unexplainable difference.
FACTORS: dict[str, tuple[str, ...]] = {
    "output_tokens": (
        "completion_tokens", "completion_tokens_batch",
        "completion_tokens_long", "completion_tokens_long_batch",
        "completion_tokens_offpeak",
    ),
    "input_tokens": (
        "prompt_tokens", "prompt_tokens_batch",
        "prompt_tokens_long", "prompt_tokens_long_batch",
        "prompt_tokens_offpeak",
        # Not itself priced, but Mistral batch pricing READS it:
        # _with_estimated_mistral_batch_cache credits per_call * calls tokens at
        # the cache-read rate. Leaving it out made the credit vanish from the
        # modelled side while the stored cost still had it, which is what made
        # four Mistral runs look unexplainable in the first measurement pass.
        # Every field compute_cost_usd reads must be normalised, not only the
        # priced ones. It belongs in THIS group because more calls for the same
        # text IS the re-send signal.
        "calls",
    ),
    "cache_reads": (
        "cache_read_input_tokens", "cache_read_input_tokens_batch",
        "cache_read_input_tokens_offpeak",
    ),
    "cache_writes": (
        "cache_creation_input_tokens", "cache_creation_input_tokens_batch",
    ),
}
_ALL_FIELDS = tuple(f for group in FACTORS.values() for f in group)


def _record_is_usable(r: dict[str, Any]) -> bool:
    """A record that can sit on either side of a money comparison."""
    cost = r.get("total_cost_usd")
    return (
        r.get("job_kind") == "translate"
        and not r.get("unpriced")
        and isinstance(cost, (int, float))
        and cost > 0
        and isinstance(r.get("target_chars"), (int, float))
        and (r.get("target_chars") or 0) > 0
        and isinstance(r.get("usage_by_model_full"), dict)
        and bool(r["usage_by_model_full"])
        and isinstance((r.get("models") or {}).get("translate"), str)
    )


def _group_key(r: dict[str, Any]) -> tuple[str, str]:
    """Exact model id and mode.

    Exact rather than a family: models differ in price by an order of magnitude,
    and a new model is a new group — which is also what stops a price change
    from being read as a cost anomaly, since a repriced model that keeps its id
    is rare while a new tier always gets a new one.

    Batch and realtime never compare: the discount is 50 % by construction, so
    mixing them would report the discount as an anomaly on every run.
    """
    return (str((r.get("models") or {}).get("translate")), str(r.get("mode")))


def load_prior_records(
    work_dir: Path, *, key: tuple[str, str], exclude_job_id: str | None,
) -> list[dict[str, Any]]:
    """Every usable translate record in `key`'s group, except this run's own.

    Reads BOTH corpus locations. Records written before the move still sit at
    `<work_dir>/<epub_id>/calibration_<job_id>.json` and are deliberately not
    migrated, so a reader that globs one location silently halves its history
    (app/calibration.py documents the same rule for every other reader).

    Excluded by job_id rather than by ordering: this run's own record may or may
    not have been emitted yet depending on which finalize block calls us, and a
    run that compares against itself would report a delta of zero.
    """
    paths: list[Path] = []
    corpus = work_dir / "calibration"
    if corpus.exists():
        paths += sorted(corpus.glob("*/*.json"))
    paths += sorted(work_dir.glob("*/calibration_*.json"))

    out: list[dict[str, Any]] = []
    for p in paths[:MAX_RECORDS_SCANNED]:
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, ValueError):
            continue          # a corrupt record is one fewer data point, not a failure
        if not isinstance(r, dict):
            continue
        if exclude_job_id and r.get("job_id") == exclude_job_id:
            continue
        if _record_is_usable(r) and _group_key(r) == key:
            out.append(r)
    return out


def _buckets(r: dict[str, Any]) -> dict[str, dict[str, float]]:
    """`usage_by_model_full` normalised to per-1000-characters."""
    scale = 1000.0 / float(r["target_chars"])
    return {
        model: {k: float(b.get(k, 0) or 0) * scale for k in _ALL_FIELDS}
        for model, b in (r.get("usage_by_model_full") or {}).items()
    }


def _price(norm: dict[str, dict[str, float]], mode: str | None) -> float:
    from app.pricing import compute_cost_usd

    usage = {m: {k: int(round(v)) for k, v in b.items()} for m, b in norm.items()}
    return compute_cost_usd(usage, mode=mode)


def _per_kchar(r: dict[str, Any]) -> float:
    return float(r["total_cost_usd"]) / float(r["target_chars"]) * 1000.0


def _median_buckets(priors: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Field-by-field median of the priors' normalised buckets.

    Per field rather than picking one representative run: the question each
    factor answers is "is THIS field unusual", and a single run would import
    its own quirks into every other field's baseline.
    """
    acc: dict[str, dict[str, list[float]]] = {}
    for p in priors:
        for model, b in _buckets(p).items():
            fields = acc.setdefault(model, {})
            for k, v in b.items():
                fields.setdefault(k, []).append(v)
    return {
        m: {k: statistics.median(vs) for k, vs in fields.items()}
        for m, fields in acc.items()
    }


def _attribute(
    current: dict[str, Any], priors: list[dict[str, Any]],
) -> tuple[dict[str, float], float]:
    """Decompose the per-kchar difference into factor contributions.

    Returns (contributions, modelled_total). For a fixed model and mode cost is
    linear in token buckets, so each factor's share is measured by
    counterfactual: re-price this run with only that group's fields rolled back
    to the historical median.
    """
    mode = current.get("mode")
    cur_b = _buckets(current)
    base_b = _median_buckets(priors)
    models = set(cur_b) | set(base_b)
    empty = {k: 0.0 for k in _ALL_FIELDS}
    cur_full = {m: dict(cur_b.get(m, empty)) for m in models}
    base_full = {m: dict(base_b.get(m, empty)) for m in models}

    cur_price = _price(cur_full, mode)
    modelled = cur_price - _price(base_full, mode)

    contributions: dict[str, float] = {}
    for label, fields in FACTORS.items():
        cf = {m: dict(cur_full[m]) for m in models}
        for m in models:
            for f in fields:
                cf[m][f] = base_full[m][f]
        contributions[label] = cur_price - _price(cf, mode)
    return contributions, modelled


def compare_run(
    current: dict[str, Any], priors: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """The comparison block for `current`, or None when there is nothing honest
    to say. Every `return None` below is one of the measured gates.
    """
    if len(priors) < MIN_PRIOR_RUNS or not _record_is_usable(current):
        return None

    baseline = statistics.median(_per_kchar(p) for p in priors)
    if baseline <= 0:
        return None
    this = _per_kchar(current)
    delta_pct = (this - baseline) / baseline * 100.0

    # Upward only, and only well clear of the noise. A cheaper run gets nothing:
    # the decomposition is wrong about those (374 % median error) while still
    # naming a cause every time, and no one needs an explanation for a saving.
    if delta_pct < FIRE_AT_PCT:
        return None

    block: dict[str, Any] = {
        "n": len(priors),
        "baseline_usd_per_kchar": round(baseline, 8),
        "this_usd_per_kchar": round(this, 8),
        "delta_pct": round(delta_pct, 1),
    }

    try:
        contributions, modelled = _attribute(current, priors)
    except Exception as exc:
        logger.warning("run comparison: attribution failed (%s)", exc)
        return block          # the figure still stands; only the cause is lost

    observed = this - baseline
    # The self-check the measurement made possible: when the factors do not add
    # up to what actually happened, the decomposition is not to be trusted for
    # this run. Say the percentage, skip the story.
    if observed <= 0 or abs(modelled - observed) > SELF_CHECK_TOLERANCE * abs(observed):
        return block

    total = sum(abs(v) for v in contributions.values())
    if total <= 0:
        return block
    cause, value = max(contributions.items(), key=lambda kv: abs(kv[1]))
    share = abs(value) / total
    # A cause has to dominate to be worth naming. "Several things each moved it
    # a little" is not a finding, and dressing it as one is how a receipt starts
    # inventing explanations.
    if share >= DOMINANT_SHARE and value > 0:
        block["cause"] = cause
        block["cause_share"] = round(share, 3)
    return block


def build_comparison(
    work_dir: Path, current: dict[str, Any], *, job_id: str | None = None,
) -> dict[str, Any] | None:
    """Load this run's peers and compare against them. Never raises."""
    try:
        if not _record_is_usable(current):
            return None
        priors = load_prior_records(
            work_dir, key=_group_key(current), exclude_job_id=job_id)
        return compare_run(current, priors)
    except Exception as exc:
        logger.warning("run comparison failed (%s) — receipt written without it", exc)
        return None
