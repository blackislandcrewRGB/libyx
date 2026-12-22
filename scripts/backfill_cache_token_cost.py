"""Backfill: re-state the usage snapshots the U1 / U2 cost bugs recorded wrong.

`53de40f` fixed the two recorders. It cannot fix what they already wrote:
`cost_usd` is a stored number, not something recomputed on read, so every job
in the library keeps the figure it was given. This script restates the stored
snapshots and moves each stored cost by exactly the delta the repair causes.

    python3 scripts/backfill_cache_token_cost.py            # dry run
    python3 scripts/backfill_cache_token_cost.py --apply    # write

See docs/COST_USAGE_REVIEW_INVESTIGATION.md U1 + U2.

TWO REPAIRS, each keyed on a marker the buggy path left behind:

  U1  Gemini realtime — litellm reports prompt_tokens INCLUSIVE of the cached
      prefix and fills cache_read_input_tokens itself, so the old normalizer's
      subtraction never ran and the cached tokens were billed twice. The
      fingerprint is unambiguous: `cached_tokens > 0` on a Gemini bucket means
      the promotion branch did not run, and by construction it then equals the
      non-batch `cache_read_input_tokens`. Repair: subtract it out of
      `prompt_tokens`, then zero `cached_tokens` — which is also what makes
      this pass self-marking. The *_batch fields are NOT touched: _fetch_gemini
      has always split the two apart itself (batch_providers.py:1870-1879).

  U2  Anthropic batch — `input_tokens` from the Messages API excludes both
      cache fields, and nothing folded cache_creation back in, so
      `(prompt - cache_creation)` subtracted tokens that were never there.
      Repair: `prompt_tokens_batch += cache_creation_input_tokens_batch`.
      There is no arithmetic fingerprint for this one (a bucket can satisfy
      both conventions), so idempotency rides on the per-object marker below.

COST IS MOVED BY THE DELTA, NEVER RECOMPUTED. A stored `cost_usd` is not
always `compute_cost_usd(usage)`: a translate job's figure includes the
glossary pass (`_job_completion_cost_usd(..., include_glossary=True)`), and old
rows were priced against rate tables that have since changed (GPT-5.6 repriced
2026-07-30, the GPT-5.x cache ratio corrected 2026-07-16). Repricing from
scratch would silently fold both of those into a change nobody asked for. So
the adjustment is

    stored_cost + (compute_cost_usd(repaired) - compute_cost_usd(as_stored))

with the object's own `mode`, using the SHIPPED pricing function on both sides.
Anything the repair does not touch cancels out.

`cache_savings_usd` is deliberately left alone — neither repair changes
cache_creation or cache_read, the only inputs to `compute_cache_savings_usd`.
The script asserts that instead of assuming it, and refuses to write an object
whose savings moved.

SAFE BY CONSTRUCTION:
  * `--apply` tars every file it may touch, plus state.db, first.
  * refuses to run while Libyx is running — the sidecar owns state.db.
  * a per-object marker (`cost_backfill`) makes re-runs no-ops.
  * a Gemini bucket whose `cached_tokens` does not equal its non-batch
    `cache_read_input_tokens` is skipped and named, never guessed at.
  * every JSON write goes through `write_text_atomic` (the repo's only
    disk-write path); state.db is written in one transaction.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm_cache import _is_anthropic_model, _is_gemini_model  # noqa: E402
from app.paths import work_dir                                    # noqa: E402
from app.pricing import (                                         # noqa: E402
    compute_cache_savings_usd,
    compute_cost_usd,
)
from app.storage import write_text_atomic                         # noqa: E402

MARKER_KEY = "cost_backfill"
MARKER_VALUE = "u1u2"


# ── The two repairs ──────────────────────────────────────────────────────────


def repair_usage(
    usage: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    """Return (repaired copy, notes, refusals). Never mutates the input."""
    out: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    refusals: list[str] = []
    for model, bucket in usage.items():
        b = dict(bucket)
        # ── U1 ──
        cached = int(b.get("cached_tokens", 0) or 0)
        if _is_gemini_model(model) and cached > 0:
            cache_read = int(b.get("cache_read_input_tokens", 0) or 0)
            prompt = int(b.get("prompt_tokens", 0) or 0)
            if cached != cache_read:
                refusals.append(
                    f"{model}: cached_tokens {cached} != cache_read "
                    f"{cache_read} — not the U1 fingerprint, left alone",
                )
            elif prompt < cached:
                refusals.append(
                    f"{model}: prompt_tokens {prompt} < cached {cached} — "
                    f"already disjoint, left alone",
                )
            else:
                b["prompt_tokens"] = prompt - cached
                b["cached_tokens"] = 0
                notes.append(f"U1 {model}: prompt {prompt} → {prompt - cached}")
        # ── U2 ──
        cw_b = int(b.get("cache_creation_input_tokens_batch", 0) or 0)
        if _is_anthropic_model(model) and cw_b > 0:
            prompt_b = int(b.get("prompt_tokens_batch", 0) or 0)
            b["prompt_tokens_batch"] = prompt_b + cw_b
            notes.append(
                f"U2 {model}: prompt_batch {prompt_b} → {prompt_b + cw_b}",
            )
        out[model] = b
    return out, notes, refusals


def adjust(
    usage: dict[str, dict[str, Any]] | None,
    stored_cost: float | None,
    mode: str | None,
) -> tuple[dict[str, Any] | None, float | None, list[str], list[str]] | None:
    """Repair one (usage, cost, mode) triple. Returns None when nothing moves."""
    if not usage:
        return None
    repaired, notes, refusals = repair_usage(usage)
    if not notes:
        return None
    before = compute_cost_usd(usage, mode=mode)
    after = compute_cost_usd(repaired, mode=mode)
    sav_before = compute_cache_savings_usd(usage, mode=mode)
    sav_after = compute_cache_savings_usd(repaired, mode=mode)
    if abs(sav_after - sav_before) > 1e-9:
        refusals.append(
            f"cache_savings moved {sav_before:.6f} → {sav_after:.6f} — "
            f"the repair was supposed to leave it invariant; object skipped",
        )
        return None
    new_cost = None if stored_cost is None else stored_cost + (after - before)
    return repaired, new_cost, notes, refusals


# ── Object walkers ───────────────────────────────────────────────────────────


def _marked(obj: dict[str, Any], container: str | None = None) -> bool:
    bag = obj.get(container) if container else obj
    return isinstance(bag, dict) and bag.get(MARKER_KEY) == MARKER_VALUE


def _mark(obj: dict[str, Any], container: str | None = None) -> None:
    if container:
        bag = obj.get(container)
        if not isinstance(bag, dict):
            bag = {}
            obj[container] = bag
        bag[MARKER_KEY] = MARKER_VALUE
    else:
        obj[MARKER_KEY] = MARKER_VALUE


def do_json_files(
    paths: list[Path],
    pairs: tuple[tuple[str, str], ...],
    *,
    marker_container: str | None,
    derived_keys: frozenset[str] = frozenset(),
    apply: bool,
    report: list[str],
) -> tuple[int, float]:
    """Repair every (usage_key, cost_key) pair in each file, in ONE pass.

    One pass, not one per pair, because the marker is per FILE: a second pass
    over the same paths would find its own marker and skip the pair it had not
    reached yet.

    `derived_keys` names usage keys this file only CACHES from somewhere else.
    `production_summary.glossary_usage_by_model` is copied out of the glossary
    pass's calibration record by `_attach_glossary_stats`, and this file does
    not record that job's `mode` — so a batch-discount delta cannot be computed
    here honestly. Such a pair is reported and refused rather than guessed at.
    It is a no-op on the current library (0 of 5 glossary-side buckets carry
    either fingerprint), so this is a guard, not a gap.
    """
    changed = 0
    delta_total = 0.0
    for p in sorted(paths):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            report.append(f"  !! {p.name}: unreadable ({exc}) — skipped")
            continue
        if _marked(doc, marker_container):
            continue
        touched = False
        for usage_key, cost_key in pairs:
            usage = doc.get(usage_key)
            if not usage:
                continue
            if usage_key in derived_keys:
                _, notes, _ = repair_usage(usage)
                if notes:
                    report.append(
                        f"  {p.parent.name}/{p.name}: {usage_key} needs repair "
                        f"but this file does not record that pass's mode — "
                        f"REFUSED, fix the glossary calibration record instead",
                    )
                continue
            res = adjust(usage, doc.get(cost_key), doc.get("mode"))
            if res is None:
                continue
            repaired, new_cost, notes, refusals = res
            delta = (new_cost - doc[cost_key]) if new_cost is not None else 0.0
            delta_total += delta
            touched = True
            report.append(
                f"  {p.parent.name}/{p.name} [{cost_key}]  ${doc.get(cost_key)} → "
                f"{'None' if new_cost is None else f'${new_cost:.6f}'} "
                f"({delta:+.6f})",
            )
            for n in notes:
                report.append(f"      {n}")
            for r in refusals:
                report.append(f"      SKIP {r}")
            doc[usage_key] = repaired
            if new_cost is not None:
                doc[cost_key] = new_cost
        if touched:
            changed += 1
            if apply:
                _mark(doc, marker_container)
                write_text_atomic(
                    p, json.dumps(doc, ensure_ascii=False, indent=2),
                )
    return changed, delta_total


def do_state_db(db: Path, *, apply: bool, report: list[str]) -> tuple[int, float]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rows = con.execute("select * from job_state").fetchall()
    changed = 0
    delta_total = 0.0
    writes: list[tuple[str, float | None, str, str]] = []
    for r in rows:
        try:
            extra = json.loads(r["extra"] or "{}")
        except json.JSONDecodeError:
            extra = {}
        if extra.get(MARKER_KEY) == MARKER_VALUE:
            continue
        try:
            usage = json.loads(r["usage_by_model"] or "{}")
        except json.JSONDecodeError:
            continue
        res = adjust(usage, r["cost_usd"], r["mode"])
        if res is None:
            continue
        repaired, new_cost, notes, refusals = res
        delta = (new_cost - r["cost_usd"]) if new_cost is not None else 0.0
        delta_total += delta
        changed += 1
        report.append(
            f"  job {r['job_id'][:8]} mode={r['mode']}  "
            f"${r['cost_usd']} → {'None' if new_cost is None else f'${new_cost:.6f}'} "
            f"({delta:+.6f})",
        )
        for n in notes:
            report.append(f"      {n}")
        for x in refusals:
            report.append(f"      SKIP {x}")
        extra[MARKER_KEY] = MARKER_VALUE
        writes.append((
            json.dumps(repaired, ensure_ascii=False),
            new_cost,
            json.dumps(extra, ensure_ascii=False),
            r["job_id"],
        ))
    if apply and writes:
        with con:
            for usage_json, cost, extra_json, job_id in writes:
                if cost is None:
                    con.execute(
                        "update job_state set usage_by_model=?, extra=? "
                        "where job_id=?",
                        (usage_json, extra_json, job_id),
                    )
                else:
                    con.execute(
                        "update job_state set usage_by_model=?, cost_usd=?, "
                        "extra=? where job_id=?",
                        (usage_json, cost, extra_json, job_id),
                    )
    con.close()
    return changed, delta_total


# ── Backup ───────────────────────────────────────────────────────────────────


def make_backup(w: Path, files: list[Path]) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = w / f".cost-backfill-backup-{stamp}.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        for p in files:
            tar.add(p, arcname=str(p.relative_to(w)))
    shutil.copy2(w / "state.db", w / f"state.db.bak-cost-backfill-{stamp}")
    return out


def libyx_running() -> bool:
    try:
        res = subprocess.run(
            ["pgrep", "-f", "Libyx.app"], capture_output=True, text=True,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except OSError:
        return False


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true", help="write (default: dry run)")
    args = ap.parse_args()

    w = work_dir()
    db = w / "state.db"
    if not db.exists():
        print(f"no state.db at {db}")
        return 1
    if args.apply and libyx_running():
        print(
            "Libyx is running — quit it first. The sidecar owns state.db and "
            "would overwrite these rows from its in-memory state.",
        )
        return 1

    corpus = sorted((w / "calibration").glob("*/*.json"))
    legacy = sorted(w.glob("*/calibration_*.json"))
    prod = sorted(w.glob("*/production_summary.json"))
    polish = sorted(w.glob("*/polish_summary.json"))

    if args.apply:
        backup = make_backup(w, corpus + legacy + prod + polish)
        print(f"backup: {backup}\n")

    report: list[str] = []
    totals: list[tuple[str, int, float]] = []

    report.append("state.db job_state:")
    n, d = do_state_db(db, apply=args.apply, report=report)
    totals.append(("state.db job_state", n, d))

    for label, paths, pairs, container, derived in (
        ("calibration corpus", corpus,
         (("usage_by_model_full", "total_cost_usd"),), "extra", frozenset()),
        ("calibration (legacy, in book dir)", legacy,
         (("usage_by_model_full", "total_cost_usd"),), "extra", frozenset()),
        ("production_summary.json", prod,
         (("usage_by_model", "cost_usd"),
          ("glossary_usage_by_model", "glossary_cost_usd")), None,
         frozenset({"glossary_usage_by_model"})),
        ("polish_summary.json", polish,
         (("usage_by_model", "cost_usd"),), None, frozenset()),
    ):
        report.append(f"\n{label}:")
        n, d = do_json_files(
            paths, pairs, marker_container=container, derived_keys=derived,
            apply=args.apply, report=report,
        )
        totals.append((label, n, d))

    print("\n".join(report))
    print("\n" + "=" * 72)
    for label, n, d in totals:
        print(f"{label:42} {n:4} objects  {d:+.4f} USD")
    print(f"{'TOTAL':42} {sum(t[1] for t in totals):4} objects  "
          f"{sum(t[2] for t in totals):+.4f} USD")
    if not args.apply:
        print("\nDRY RUN — nothing written. Re-run with --apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
