"""STEP 5 — Calibration fit. Decides Cluster 3 (#2 vs #3 vs #26).

Fits content tokens/char per (model x pass) from the corpus and compares to
the hardcoded TOKENS_PER_CHAR = 0.33 (src/main.ts:347). Reports the residual
spread WITHIN each model cell — that number is the decision:

  * tight within-model spread  => a per-model fit works => #3 ALIVE, #26 (break
    the data-controller boundary for a shared corpus) is not needed
  * wide within-model spread   => only a probe of THIS book helps => #2

TWO CONTAMINANTS MUST BE REMOVED FIRST, both found by this spike:

  1. RESUME. _preserve_resume_accounting (app/jobs.py:2953-2989) is
     all-or-nothing: a resumed run overwrites usage with only THAT run's
     figures, while source_chars still describes the whole book. Book
     One book has 5 records from one morning. Any book with >1 record is
     unusable for a fit.

  2. PREFIX IN THE INPUT COUNT. The estimate models content tokens
     (chars * 0.33) and adds the prefix separately (src/main.ts:475, :488), so
     the fit must subtract the prefix from input_tokens.

     Whether input_tokens includes cache_read is per-record and detectable:
     app/usage_aggregator.py:166-172 promotes cached_tokens into
     cache_read_input_tokens, subtracts it from prompt_tokens, and THEN SETS
     cached_tokens = 0. So a surviving cached_tokens > 0 proves the guard did
     not fire and prompt_tokens is still inclusive.

Read-only. No writes, no network.
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.diag._common import load_records, rule  # noqa: E402

TOKENS_PER_CHAR_MAIN_TS = 0.33  # src/main.ts:347


MODELLED_PREFIX_TOKS = 2740  # src/main.ts:349


def totals_from_ubm(record) -> dict[str, int]:
    """Sum usage_by_model_full across realtime AND batch fields.

    MUST NOT use per_pass_usage: PassUsage.from_snapshot_diff
    (app/calibration.py:141-150) builds its delta from exactly eight keys,
    none of them *_batch, while usage_aggregator.record routes batch tokens
    to prompt_tokens_batch (app/usage_aggregator.py:290). So for a batch job
    per_pass_usage.translate.input_tokens holds ONLY the realtime rescue
    tokens — 47 of 61 records in this corpus are batch.
    """
    out = dict(prompt=0, completion=0, cache_read=0, cache_creation=0,
               cached=0, calls=0)
    for bucket in (record.data.get("usage_by_model_full") or {}).values():
        g = lambda k: int(bucket.get(k, 0) or 0)  # noqa: E731
        out["calls"] += g("calls")
        out["prompt"] += g("prompt_tokens") + g("prompt_tokens_batch")
        out["completion"] += g("completion_tokens") + g("completion_tokens_batch")
        out["cache_read"] += (g("cache_read_input_tokens")
                              + g("cache_read_input_tokens_batch"))
        out["cache_creation"] += (g("cache_creation_input_tokens")
                                  + g("cache_creation_input_tokens_batch"))
        out["cached"] += g("cached_tokens")
    return out


def content_tokens(t: dict, cached_provider: bool) -> tuple[int, str]:
    """Prompt tokens minus the prefix. Returns (tokens, how)."""
    prompt, cr, cw, ct = t["prompt"], t["cache_read"], t["cache_creation"], t["cached"]
    if cr > 0 or cw > 0:
        # A cached path: the prefix is measurable. cached_tokens surviving > 0
        # proves the app/usage_aggregator.py:166 guard did not fire, so prompt
        # is still inclusive of the cache reads.
        if ct > 0:
            return max(0, prompt - cr - cw), "incl"
        return max(0, prompt - cw), "excl"
    # No cache fields at all: the prefix is buried in prompt_tokens with no
    # way to separate it. Fall back to the estimate's own assumed prefix size
    # (src/main.ts:349) times the call count. This is an ASSUMPTION, not a
    # measurement — flagged as such in the output.
    return max(0, prompt - MODELLED_PREFIX_TOKS * t["calls"]), "ASSUM"


def main() -> int:
    records = load_records()
    rule("A. Filtering")
    print(f"  records on disk                        : {len(records)}")

    per_book = Counter(r.epub_id for r in records)
    clean = [r for r in records if per_book[r.epub_id] == 1]
    print(f"  dropped: book has >1 record (resume)   : {len(records) - len(clean)}"
          f"  ({len(records) - len(clean)} records over "
          f"{sum(1 for v in per_book.values() if v > 1)} books)")

    usable = []
    for r in clean:
        if r.kind != "translate" or not r.source_chars:
            continue
        t = totals_from_ubm(r)
        if t["prompt"] <= 0 or t["calls"] <= 0:
            continue
        usable.append((r, t))
    print(f"  dropped: not translate / no chars / no usage : {len(clean) - len(usable)}")
    print(f"  USABLE for a translate fit             : {len(usable)}")

    print("\n  THIRD CONTAMINANT, unfilterable: chapter selection. The user can")
    print("  translate a subset (selectedCharsFactor, src/main.ts:5216) but")
    print("  source_chars always describes the WHOLE book. Nothing in the record")
    print("  says how many chapters actually ran, so a partial run is")
    print("  indistinguishable from a cheap one. Watch for absurdly low tok/char.")

    rule("B. Fitted content tokens/char per record (from usage_by_model_full)")
    print(f"  reference: TOKENS_PER_CHAR = {TOKENS_PER_CHAR_MAIN_TS} (src/main.ts:347)")
    print("  how: excl/incl = prefix measured from cache fields; ASSUM = prefix")
    print("       assumed at 2740 tok/call because the provider reports no cache.\n")
    print(f"  {'model':28s} {'mode':9s} {'src_chars':>9s} {'calls':>5s} "
          f"{'tok/char':>8s} {'vs 0.33':>8s} {'how':>6s}")
    cells: dict[str, list[float]] = defaultdict(list)
    for r, t in sorted(usable, key=lambda rt: str((rt[0].pass_usage("translate") or {}).get("model"))):
        pu = r.pass_usage("translate") or {}
        model = str(pu.get("model") or (r.models() or {}).get("translate") or "?")
        ct, how = content_tokens(t, cached_provider=(t["cache_read"] > 0))
        if ct <= 0:
            continue
        tpc = ct / r.source_chars
        cells[f"{model}|{how}"].append(tpc)
        print(f"  {model[:28]:28s} {r.mode:9s} {r.source_chars:9d} {t['calls']:5d} "
              f"{tpc:8.3f} {tpc / TOKENS_PER_CHAR_MAIN_TS:7.2f}x {how:>6s}")

    rule("C. Per-model fit and WITHIN-MODEL spread — the Cluster 3 decider")
    print(f"  {'model':30s} {'n':>3s} {'median':>7s} {'min':>7s} {'max':>7s} "
          f"{'spread':>7s} {'CV':>6s}")
    summary = []
    for model, vals in sorted(cells.items(), key=lambda kv: -len(kv[1])):
        if len(vals) < 2:
            continue
        med = statistics.median(vals)
        lo, hi = min(vals), max(vals)
        cv = (statistics.pstdev(vals) / statistics.mean(vals)) if statistics.mean(vals) else 0
        summary.append((model, len(vals), med, lo, hi, cv))
        print(f"  {model[:30]:30s} {len(vals):3d} {med:7.3f} {lo:7.3f} {hi:7.3f} "
              f"{hi / lo if lo else 0:6.1f}x {cv:6.2f}")

    rule("D. Cross-model spread (is one global constant defensible?)")
    meds = [s[2] for s in summary]
    if len(meds) >= 2:
        print(f"  per-model medians: {', '.join(f'{m:.3f}' for m in sorted(meds))}")
        print(f"  cross-model range: {min(meds):.3f} .. {max(meds):.3f} "
              f"= {max(meds) / min(meds):.1f}x")
        allv = [v for vals in cells.values() for v in vals]
        print(f"  corpus median    : {statistics.median(allv):.3f} "
              f"vs hardcoded {TOKENS_PER_CHAR_MAIN_TS} "
              f"({statistics.median(allv) / TOKENS_PER_CHAR_MAIN_TS:.2f}x)")

    rule("VERDICT")
    fittable = [s for s in summary if s[1] >= 3]
    print(f"  model cells with n >= 3: {len(fittable)}")
    for model, n, med, lo, hi, cv in fittable:
        tight = cv < 0.15
        print(f"    {model[:30]:30s} n={n} median={med:.3f} CV={cv:.2f} "
              f"{'TIGHT' if tight else 'WIDE'}")
    print()
    if not fittable:
        print("  Not enough n>=3 cells to judge within-model spread. #3 BLOCKED on corpus.")
    else:
        worst_cv = max(s[5] for s in fittable)
        print(f"  worst within-model CV among n>=3 cells: {worst_cv:.2f}")
        if worst_cv < 0.15:
            print("  => within-model spread is TIGHT: a per-model fit works.")
            print("     #3 ALIVE. #2 not needed. #26 not needed (local corpus suffices).")
        else:
            print("  => within-model spread is WIDE: per-book variance dominates.")
            print("     A per-model fit alone is not enough; #2 (probe this book) matters.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
