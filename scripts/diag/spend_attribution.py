"""STEP 2 — Spend attribution by pass.

Target verdicts: #19 (rescue <2% => dead), #25, #31 (pass1a+1b <5% => cost
argument dead), and input for #7.

CONSTRAINT FOUND BY STEP 1: per_pass_usage.{pass1a,pass1b,critic} is populated
in 0 of 61 records, so the corpus cannot answer the glossary question directly.

Workaround for rescue, which DOES work: in a translate/batch job the aggregator
splits tokens into batch-routed (`*_batch`) and realtime fields
(app/usage_aggregator.py:290, suffix = "_batch" if rec.is_batch else "").
Inside a batch job, realtime tokens are by definition NOT the batch translate.
Attribute them by model:

  * realtime tokens on the SAME model as the batch translate  => rescue/critic
  * realtime tokens on a DIFFERENT model                      => glossary
    (D-171 folds submit-time glossary usage into the finalize snapshot via
    merge_usage_snapshots, app/jobs.py:8397)

Costs are priced with app.pricing so the split is in USD, not raw tokens.
Read-only. No writes, no network.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.pricing import (  # noqa: E402
    BATCH_DISCOUNT_MULTIPLIER,
    PRICING,
    normalize_model_name,
)
from scripts.diag._common import load_records, pct, rule  # noqa: E402

REALTIME_KEYS = (
    "prompt_tokens", "completion_tokens",
    "cache_creation_input_tokens", "cache_read_input_tokens",
    "prompt_tokens_long", "completion_tokens_long",
)
BATCH_KEYS = tuple(f"{k}_batch" for k in REALTIME_KEYS)


def _price(model: str):
    try:
        return PRICING.get(normalize_model_name(model))
    except Exception:  # noqa: BLE001
        return None


def _cost(bucket: dict, keys: tuple[str, ...], model: str) -> float:
    p = _price(model)
    if p is None:
        return 0.0
    g = lambda k: int(bucket.get(k, 0) or 0)  # noqa: E731
    prompt, completion, cw, cr, pl, cl = (g(k) for k in keys)
    return (
        (prompt - cw) * p.input_per_mtok
        + completion * p.output_per_mtok
        + cw * p.cache_write_1h_per_mtok
        + cr * p.cache_read_per_mtok
        + pl * p.input_per_mtok_long
        + cl * p.output_per_mtok_long
    ) / 1_000_000.0


def _tokens(bucket: dict, keys: tuple[str, ...]) -> int:
    return sum(int(bucket.get(k, 0) or 0) for k in keys[:2])


def main() -> int:
    records = load_records()
    if not records:
        print("No records. Nothing to attribute.")
        return 0

    rule("A. What per_pass_usage can attribute directly")
    direct: dict[str, float] = defaultdict(float)
    for r in records:
        for p in ("pass1a", "pass1b", "translate", "polish", "critic"):
            pu = r.pass_usage(p)
            if not pu:
                continue
            m = str(pu.get("model") or "")
            b = {
                "prompt_tokens": pu.get("input_tokens", 0),
                "completion_tokens": pu.get("output_tokens", 0),
                "cache_creation_input_tokens": pu.get("cache_creation_tokens", 0),
                "cache_read_input_tokens": pu.get("cache_read_tokens", 0),
                "prompt_tokens_long": pu.get("prompt_tokens_long", 0),
                "completion_tokens_long": pu.get("completion_tokens_long", 0),
            }
            direct[p] += _cost(b, REALTIME_KEYS, m)
    tot_direct = sum(direct.values())
    for p in ("pass1a", "pass1b", "translate", "polish", "critic"):
        print(f"  {p:10s} ${direct[p]:9.4f}   {pct(direct[p], tot_direct)}")
    print(f"  {'TOTAL':10s} ${tot_direct:9.4f}")
    print("\n  NOTE: pass1a/pass1b/critic are structurally 0 — see step 1.")

    rule("B. Batch jobs: realtime-vs-batch token split (the rescue proxy)")
    print("  Inside a translate/batch job, realtime tokens on the translate model")
    print("  are rescue/critic; realtime tokens on another model are glossary.\n")

    agg = {"batch_translate": 0.0, "rescue_same_model": 0.0, "glossary_other_model": 0.0}
    tok = {"batch_translate": 0, "rescue_same_model": 0, "glossary_other_model": 0}
    n_batch = 0
    n_legacy = 0
    per_book: list[tuple[str, float, float, float]] = []

    for r in records:
        if r.kind != "translate" or r.mode != "batch":
            continue
        # Mirror app/pricing.py:508-513 (_has_batch_routed_tokens). A record
        # predating batch routing has NO *_batch keys at all (None, not 0) and
        # recorded its batch tokens in the plain fields. Counting those as
        # realtime would label the batch translate itself as "rescue".
        ubm_probe = r.data.get("usage_by_model_full") or {}
        has_batch_fields = any(
            b.get(k) is not None for b in ubm_probe.values() for k in BATCH_KEYS
        )
        if not has_batch_fields:
            n_legacy += 1
            continue
        n_batch += 1
        ubm = r.data.get("usage_by_model_full") or {}
        tpass = r.pass_usage("translate") or {}
        tmodel = normalize_model_name(str(tpass.get("model") or ""))
        bt = rs = gl = 0.0
        for model, bucket in ubm.items():
            nm = normalize_model_name(model)
            b_cost = _cost(bucket, BATCH_KEYS, model) * BATCH_DISCOUNT_MULTIPLIER
            r_cost = _cost(bucket, REALTIME_KEYS, model)
            bt += b_cost
            tok["batch_translate"] += _tokens(bucket, BATCH_KEYS)
            if nm == tmodel:
                rs += r_cost
                tok["rescue_same_model"] += _tokens(bucket, REALTIME_KEYS)
            else:
                gl += r_cost
                tok["glossary_other_model"] += _tokens(bucket, REALTIME_KEYS)
        agg["batch_translate"] += bt
        agg["rescue_same_model"] += rs
        agg["glossary_other_model"] += gl
        per_book.append((r.epub_id, bt, rs, gl))

    total = sum(agg.values())
    print(f"  modern batch records analysed : {n_batch}")
    print(f"  legacy records EXCLUDED       : {n_legacy}  (no *_batch fields — "
          f"pre-routing schema, app/pricing.py:508-513)\n")
    print(f"  {'component':24s} {'USD':>10s}  {'share':>7s}  {'tokens':>12s}")
    for k in ("batch_translate", "rescue_same_model", "glossary_other_model"):
        print(f"  {k:24s} {agg[k]:10.4f}  {pct(agg[k], total)}  {tok[k]:12,d}")
    print(f"  {'TOTAL':24s} {total:10.4f}")

    rule("C. Per-book rescue share (batch jobs, non-trivial only)")
    print(f"  {'epub_id':14s} {'batch$':>9s} {'rescue$':>9s} {'gloss$':>8s} {'rescue%':>8s}")
    for eid, bt, rs, gl in sorted(per_book, key=lambda t: -(t[2])):
        s = bt + rs + gl
        if s < 0.01:
            continue
        print(f"  {eid:14s} {bt:9.4f} {rs:9.4f} {gl:8.4f} {pct(rs, s):>8s}")

    rule("D. SEGMENTED — modern records only, split by whether a batch actually ran")
    print("  Even among modern records, some have *_batch fields present but zero:")
    print("  a finalize that fetched nothing, or a salvage run whose batch tokens")
    print("  were billed to an earlier job's record (cli/sidecar.py:1611 ->")
    print("  finalize_batch_job(salvage=True)). Those are not batch translates.\n")

    true_batch = [t for t in per_book if t[1] > 0.0]
    rescue_only = [t for t in per_book if t[1] == 0.0 and t[2] > 0.0]

    tb_bt = sum(t[1] for t in true_batch)
    tb_rs = sum(t[2] for t in true_batch)
    tb_gl = sum(t[3] for t in true_batch)
    tb_tot = tb_bt + tb_rs + tb_gl
    ro_rs = sum(t[2] for t in rescue_only)

    print(f"  true batch finalises (batch$ > 0) : {len(true_batch):3d} records")
    print(f"    batch translate                 : ${tb_bt:9.4f}  {pct(tb_bt, tb_tot)}")
    print(f"    rescue/critic (realtime)        : ${tb_rs:9.4f}  {pct(tb_rs, tb_tot)}")
    print(f"    glossary (other model)          : ${tb_gl:9.4f}  {pct(tb_gl, tb_tot)}")
    print()
    print(f"  rescue-only runs (batch$ == 0)    : {len(rescue_only):3d} records, "
          f"${ro_rs:.4f} of pure realtime spend")
    print()
    shares = sorted(100.0 * t[2] / (t[1] + t[2] + t[3])
                    for t in true_batch if (t[1] + t[2] + t[3]) > 0.01)
    if shares:
        mid = shares[len(shares) // 2]
        print(f"  per-job rescue share within true batch finalises:")
        print(f"    min {shares[0]:5.2f}%   median {mid:5.2f}%   max {shares[-1]:5.2f}%")

    rule("VERDICTS")
    naive = 100.0 * agg["rescue_same_model"] / total if total else 0.0
    seg = 100.0 * tb_rs / tb_tot if tb_tot else 0.0
    gloss_share = 100.0 * tb_gl / tb_tot if tb_tot else 0.0
    print(f"  rescue share, NAIVE aggregate (contaminated) : {naive:5.2f}%")
    print(f"  rescue share, true batch finalises only      : {seg:5.2f}%")
    print(f"  glossary (other-model) share, true batch     : {gloss_share:5.2f}%")
    print()
    print(f"  #19 tiered rescue : {'DEAD (<2%)' if seg < 2 else f'ALIVE ({seg:.1f}% > 2% threshold)'}")
    print(f"  #31/#25 glossary  : {'cost arg DEAD (<5%)' if gloss_share < 5 else 'ALIVE'}")
    print()
    print("  CAVEAT: 'glossary' here is only the other-model realtime spend visible")
    print("  in usage_by_model_full. It is NOT pass1a/pass1b (0/61 on disk, step 1),")
    print("  and it undercounts any glossary run on the same model as translate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
