"""Stage C of docs/RUN_DEBRIEF_INVESTIGATION.md, run BEFORE any UI is built.

The plan proposes that a finished run be compared against the user's own earlier
runs on the same model, with book length normalised out, and that a dominant
cause be named when one can be computed. Every number in that proposal is a
guess until it is run over the real corpus: how often would the comparison have
had enough history to say anything, how often would it have fired, and when it
fired, could the cost delta actually be attributed to a cause — or would the app
have shown the user a percentage with a shrug?

This script answers those questions by REPLAYING history. For each translate run
in chronological order it asks what the debrief would have said at that moment,
using only the records that existed before it. Nothing here writes; it reads the
calibration corpus and app.pricing's rate table.

    python3 scripts/diag/debrief_comparison.py

Attribution method. For a fixed model and mode, cost is linear in token buckets,
so a cost difference decomposes exactly into bucket differences. Each factor's
contribution is measured by counterfactual: re-price the run with ONE bucket
group swapped to the historical median's per-character rate and take the
difference. What the factors cannot explain is reported as a residual rather
than being distributed among them — a decomposition that always sums to 100% by
construction would tell us nothing about whether the explanation line can work.
"""
from __future__ import annotations

import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common import Record, load_records  # noqa: E402

from app.pricing import compute_cost_usd  # noqa: E402

# The plan's starting thresholds. The whole point of this script is to find out
# whether they are the right ones.
MIN_PRIOR_RUNS = 3
FIRE_AT_PCT = 20.0
DOMINANT_SHARE = 0.25

# Bucket groups, mapped to the cause the debrief would name. Every priced field
# in UsageAggregator.record() appears exactly once — a field in no group would
# vanish silently into the residual and look like an unexplainable delta.
FACTORS: dict[str, tuple[str, ...]] = {
    "output tokens (incl. reasoning)": (
        "completion_tokens", "completion_tokens_batch",
        "completion_tokens_long", "completion_tokens_long_batch",
        "completion_tokens_offpeak",
    ),
    "input tokens (re-sends, retries, splits)": (
        "prompt_tokens", "prompt_tokens_batch",
        "prompt_tokens_long", "prompt_tokens_long_batch",
        "prompt_tokens_offpeak",
        # `calls` is not itself priced, but Mistral batch pricing reads it:
        # _with_estimated_mistral_batch_cache credits per_call * calls tokens
        # to the cache-read rate. Leaving it out of the normalised buckets made
        # the credit vanish on the modelled side while the record's stored cost
        # still had it — which is what produced four "unexplainable" Mistral
        # batch runs with 50-68% residual. It belongs in THIS group because a
        # higher call count for the same text IS the re-send/split signal.
        "calls",
    ),
    "cache reads (cheap input)": (
        "cache_read_input_tokens", "cache_read_input_tokens_batch",
        "cache_read_input_tokens_offpeak",
    ),
    "cache writes": (
        "cache_creation_input_tokens", "cache_creation_input_tokens_batch",
    ),
}
ALL_BUCKET_FIELDS = tuple(f for group in FACTORS.values() for f in group)


def _model_of(r: Record) -> str | None:
    m = r.models().get("translate")
    return str(m) if m else None


# Which length the cost is divided by. This is the script's central question,
# not a setting: `source_chars` is the whole source EPUB, but a translate run
# only ever pays for the chapters it actually sent — boilerplate is skipped by
# default, so EVERY run is partial (measured: 17/17 records that report
# coverage, 20%–92%). Dividing a partial run's cost by the whole book's length
# makes cheapness out of skipped front matter. `target_chars` is the plain text
# of paths.chapters/*.xhtml — only the chapters that were written — so it is
# the denominator whose shape matches the numerator.
DENOMINATOR = "target_chars"


def _length(r: Record) -> int:
    v = r.data.get(DENOMINATOR)
    return int(v) if isinstance(v, (int, float)) and v else 0


def _usable(r: Record) -> bool:
    """A record that can sit on either side of a money comparison."""
    return (
        r.kind == "translate"
        and not r.unpriced
        and r.cost_usd is not None
        and r.cost_usd > 0
        and _length(r) > 0
        and _model_of(r) is not None
        and bool(r.data.get("usage_by_model_full"))
    )


def _per_kchar(r: Record) -> float:
    """The comparison metric: USD per 1 000 characters (see DENOMINATOR)."""
    return (r.cost_usd or 0.0) / _length(r) * 1000.0


def _buckets(r: Record) -> dict[str, dict[str, float]]:
    """usage_by_model_full as floats, per 1 000 characters."""
    scale = 1000.0 / _length(r)
    out: dict[str, dict[str, float]] = {}
    for model, b in (r.data.get("usage_by_model_full") or {}).items():
        out[model] = {
            k: float(b.get(k, 0) or 0) * scale
            for k in ALL_BUCKET_FIELDS
        }
    return out


def _price(norm: dict[str, dict[str, float]], mode: str | None) -> float:
    """Price a per-kchar bucket set. Rounded to ints because compute_cost_usd
    takes token counts; the scale (thousands per kchar) keeps rounding noise
    far below the deltas being measured."""
    usage = {m: {k: int(round(v)) for k, v in b.items()} for m, b in norm.items()}
    return compute_cost_usd(usage, mode=mode)


def _median_buckets(priors: list[Record]) -> dict[str, dict[str, float]]:
    """Field-by-field median of the priors' per-kchar buckets.

    Per field rather than picking one median run: the question a factor answers
    is 'is THIS field unusual', and a single representative run would import its
    own quirks into every other field's baseline.
    """
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for p in priors:
        for model, b in _buckets(p).items():
            for k, v in b.items():
                acc[model][k].append(v)
    return {
        m: {k: statistics.median(vs) for k, vs in fields.items()}
        for m, fields in acc.items()
    }


def _attribute(
    cur: Record, priors: list[Record],
) -> tuple[list[tuple[str, float]], float, float]:
    """Decompose the per-kchar cost delta into factor contributions.

    Returns (contributions, residual, modelled_delta). Contributions are USD per
    kchar; positive means the factor pushed this run's cost UP relative to the
    historical median.
    """
    mode = cur.data.get("mode")
    cur_b = _buckets(cur)
    base_b = _median_buckets(priors)
    # Models present in one side only (a run that added a rescue model, say) are
    # kept: their absence on the other side is itself a real difference.
    models = set(cur_b) | set(base_b)
    empty = {k: 0.0 for k in ALL_BUCKET_FIELDS}
    cur_full = {m: dict(cur_b.get(m, empty)) for m in models}
    base_full = {m: dict(base_b.get(m, empty)) for m in models}

    modelled_delta = _price(cur_full, mode) - _price(base_full, mode)

    contributions: list[tuple[str, float]] = []
    for label, fields in FACTORS.items():
        # Counterfactual: this run, with only this factor's fields rolled back
        # to the historical median.
        cf = {m: dict(cur_full[m]) for m in models}
        for m in models:
            for f in fields:
                cf[m][f] = base_full[m][f]
        contributions.append((label, _price(cur_full, mode) - _price(cf, mode)))

    residual = modelled_delta - sum(c for _, c in contributions)
    return contributions, residual, modelled_delta


def _denominator_dispersion() -> None:
    """Which length makes cost-per-char a stable quantity at all?

    Run before anything else, because a comparison whose metric is noisy on
    identical work cannot be rescued by tuning a threshold. Dispersion is
    measured WITHIN each (model, mode) group — across groups it is meaningless,
    since models differ in price by an order of magnitude.
    """
    global DENOMINATOR
    print("0. Choosing the denominator")
    print("-" * 72)
    print("   Spread of cost-per-1000-chars within each model x mode group,")
    print("   as median |deviation from group median|. Lower is a better metric.")
    for denom in ("source_chars", "target_chars"):
        DENOMINATOR = denom
        recs = [r for r in load_records() if _usable(r)]
        groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
        for r in recs:
            groups[(_model_of(r) or "?", r.mode)].append(r)
        devs: list[float] = []
        for rs in groups.values():
            if len(rs) < 4:
                continue
            vals = [_per_kchar(r) for r in rs]
            med = statistics.median(vals)
            if med:
                devs += [abs(v - med) / med * 100.0 for v in vals]
        spread = statistics.median(devs) if devs else float("nan")
        print(f"     {denom:<14} n={len(recs):3d} runs, {len(devs):3d} comparisons"
              f"  → median deviation {spread:5.1f}%")
    DENOMINATOR = "target_chars"
    print()


def main() -> None:
    _denominator_dispersion()
    records = [r for r in load_records() if _usable(r)]
    records.sort(key=lambda r: str(r.data.get("timestamp") or ""))
    print(f"usable translate records: {len(records)}"
          f"   (denominator: {DENOMINATOR})\n")

    groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for r in records:
        groups[(_model_of(r) or "?", r.mode)].append(r)

    print("1. Comparison groups (model x mode) — the gate on history")
    print("-" * 72)
    for (model, mode), rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        enough = max(0, len(rs) - MIN_PRIOR_RUNS)
        print(f"  {len(rs):3d} runs  {model} / {mode}"
              f"   → {enough} could be compared")
    print()

    # ── Replay ──────────────────────────────────────────────────────────────
    seen: dict[tuple[str, str], list[Record]] = defaultdict(list)
    comparable: list[dict[str, Any]] = []
    for r in records:
        key = (_model_of(r) or "?", r.mode)
        priors = seen[key]
        if len(priors) >= MIN_PRIOR_RUNS:
            # Baseline = the median of the priors' actual costs, which is what
            # "your typical run" means to a reader.
            #
            # Pricing the median TOKEN PROFILE instead was tried, on the theory
            # that it would make the factor contributions sum exactly. Measured:
            # it made the comparison worse. Median-per-field builds a profile no
            # real run has (the fields are correlated — a run that cached well
            # has both high cache_read and low prompt_tokens), and pricing that
            # chimera landed far off the group's actual middle: median deviation
            # rose from 38.8% to 68.4% on the same corpus. An exactly-summing
            # decomposition against a baseline that is not where the runs are is
            # a worse instrument, not a better one.
            base = statistics.median(_per_kchar(p) for p in priors)
            cur = _per_kchar(r)
            comparable.append({
                "rec": r, "priors": list(priors), "n": len(priors),
                "base": base, "cur": cur,
                "delta_pct": (cur - base) / base * 100.0 if base else 0.0,
            })
        seen[key].append(r)

    print("2. Coverage — how often the debrief could say anything at all")
    print("-" * 72)
    pct = len(comparable) / len(records) * 100 if records else 0
    print(f"  runs with >= {MIN_PRIOR_RUNS} priors in their group: "
          f"{len(comparable)} / {len(records)}  ({pct:.0f}%)")
    print(f"  runs that would show no comparison         : "
          f"{len(records) - len(comparable)}")
    print()

    if not comparable:
        print("  Nothing to calibrate — corpus has no group deep enough.")
        return

    deltas = sorted(abs(c["delta_pct"]) for c in comparable)
    print("3. Distribution of |deviation from the group median|")
    print("-" * 72)
    for q, name in ((0.5, "median"), (0.75, "p75"), (0.9, "p90"), (1.0, "max")):
        i = min(len(deltas) - 1, int(q * (len(deltas) - 1)))
        print(f"  {name:>6}: {deltas[i]:6.1f}%")
    print()

    print("4. Threshold sensitivity — how loud is each cut-off?")
    print("-" * 72)
    print("   (a run that fires shows the user a deviation line)")
    for thresh in (10, 15, 20, 25, 30, 40, 50, 75, 100):
        n = sum(1 for d in deltas if d >= thresh)
        share = n / len(deltas) * 100
        print(f"  >= {thresh:3d}%  fires on {n:3d} / {len(deltas)} runs  ({share:4.0f}%)")
    print()

    # ── Attribution on the runs that would fire ─────────────────────────────
    firing = [c for c in comparable if abs(c["delta_pct"]) >= FIRE_AT_PCT]
    print(f"5. Attribution on the {len(firing)} runs that fire at "
          f"±{FIRE_AT_PCT:.0f}%")
    print("-" * 72)
    named = 0
    unexplained = 0
    residual_shares: list[float] = []
    dominant_counts: dict[str, int] = defaultdict(int)

    for c in sorted(firing, key=lambda c: -abs(c["delta_pct"])):
        r: Record = c["rec"]
        contribs, residual, modelled = _attribute(r, c["priors"])
        actual = c["cur"] - c["base"]
        total_abs = sum(abs(v) for _, v in contribs) + abs(residual)
        top = max(contribs, key=lambda kv: abs(kv[1])) if contribs else ("", 0.0)
        share = abs(top[1]) / total_abs if total_abs else 0.0
        res_share = abs(residual) / total_abs if total_abs else 0.0
        residual_shares.append(res_share)
        if share >= DOMINANT_SHARE:
            named += 1
            dominant_counts[top[0]] += 1
        else:
            unexplained += 1

        print(f"  {r.data.get('timestamp','?')[:10]}  {_model_of(r)} / {r.mode}")
        print(f"      n={c['n']}  {c['cur']*1000:.3f} vs median "
              f"{c['base']*1000:.3f} µ$/char   "
              f"delta {c['delta_pct']:+.0f}%")
        print(f"      modelled delta {modelled*1000:+.3f} vs actual "
              f"{actual*1000:+.3f} µ$/char")
        for label, v in sorted(contribs, key=lambda kv: -abs(kv[1])):
            if abs(v) > 1e-9:
                print(f"        {v*1000:+8.3f}  {label}")
        print(f"        {residual*1000:+8.3f}  (residual)")
        verdict = (f"NAMES '{top[0]}' ({share:.0%})" if share >= DOMINANT_SHARE
                   else "NO DOMINANT CAUSE — would show the % with no reason")
        print(f"      → {verdict}")
        splits = int(r.data.get("split_fallback_events") or 0)
        if splits:
            print(f"      (split_fallback_events = {splits})")
        print()

    print("6. Verdict")
    print("-" * 72)
    if firing:
        print(f"  fires with a named cause : {named} / {len(firing)}")
        print(f"  fires with no named cause: {unexplained} / {len(firing)}")
        print(f"  median residual share    : "
              f"{statistics.median(residual_shares):.0%}")
        if dominant_counts:
            print("  causes actually named:")
            for label, n in sorted(dominant_counts.items(), key=lambda kv: -kv[1]):
                print(f"    {n:3d}x  {label}")
    else:
        print("  Nothing fires at the proposed threshold.")


if __name__ == "__main__":
    main()
