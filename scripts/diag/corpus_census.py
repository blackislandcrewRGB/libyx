"""STEP 1 — Corpus census. Gates every other analysis in this spike.

Answers: how many calibration_*.json exist right now, what (model x language x
pass) cells they cover, and whether the corpus is usable for a fit at all.

Also reports two things the census surfaced that the map missed:

  * schema_version drift — app/calibration.py:221 documents "currently 3";
    check what the records on disk actually carry.
  * the defeated normalization guard — app/usage_aggregator.py:165-172
    promotes cached_tokens into cache_read_input_tokens and subtracts it from
    prompt_tokens, but ONLY when `cache_read_input_tokens == 0`. A record with
    BOTH fields populated means the guard skipped, so prompt_tokens may still
    be inclusive of the cache reads. _bucket_cost_usd (app/pricing.py:533)
    subtracts only cache_creation, never cache_read — so an inclusive
    prompt_tokens is billed at full input rate AND again at the cache-read
    rate. This counts the records with that signature.

Read-only. No writes, no network.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.diag._common import PASSES, Record, load_records, rule, work_dir  # noqa: E402


def main() -> int:
    wd = work_dir()
    print(f"WORK_DIR: {wd}")
    if not wd.exists():
        print("VERDICT: WORK_DIR does not exist. Corpus = 0. #3 is impossible.")
        return 1

    book_dirs = [d for d in wd.iterdir() if d.is_dir()]
    records = load_records(wd)

    rule("1. Corpus size")
    print(f"book dirs under WORK_DIR : {len(book_dirs)}")
    print(f"calibration_*.json       : {len(records)}")
    print(f"distinct books w/ records: {len({r.epub_id for r in records})}")
    if not records:
        print("\nVERDICT: corpus = 0. #3 (flywheel) is impossible today.")
        return 0

    rule("2. schema_version on disk (app/calibration.py:221 documents 'currently 3')")
    for v, n in sorted(Counter(r.schema for r in records).items()):
        print(f"  schema {v}: {n:3d} records")

    rule("3. git_sha spread (V3: the cutoff-SHA list lives in a doc that does not exist)")
    shas = Counter(r.git_sha for r in records)
    print(f"  distinct git_sha values : {len(shas)}")
    print(f"  records with 'unknown'  : {shas.get('unknown', 0)}")
    print("  top 5 by record count:")
    for sha, n in shas.most_common(5):
        print(f"    {sha[:12]}  {n:3d}")

    rule("4. Coverage by job_kind / mode")
    for key, n in sorted(Counter(f"{r.kind}/{r.mode}" for r in records).items()):
        print(f"  {key:24s} {n:3d}")

    rule("5. Populated per_pass_usage keys (the fixed-shape promise)")
    pass_counts = Counter()
    for r in records:
        for p in r.populated_passes():
            pass_counts[p] += 1
    for p in PASSES:
        print(f"  {p:10s} populated in {pass_counts[p]:3d} / {len(records)} records")

    rule("6. (model x pass) cells — the unit a fit would need")
    cells: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for r in records:
        for p in r.populated_passes():
            pu = r.pass_usage(p) or {}
            m = pu.get("model") or "?"
            cells[(str(m), p)].append(r)
    print(f"  distinct (model x pass) cells: {len(cells)}")
    print(f"  cells with n >= 3            : {sum(1 for v in cells.values() if len(v) >= 3)}")
    print(f"  cells with n == 1            : {sum(1 for v in cells.values() if len(v) == 1)}")
    print()
    for (m, p), rs in sorted(cells.items(), key=lambda kv: -len(kv[1])):
        langs = sorted({r.lang for r in rs})
        print(f"  n={len(rs):3d}  {m:34s} {p:10s} langs={','.join(langs[:4])}")

    rule("7. Target languages")
    for lang, n in Counter(r.lang for r in records).most_common():
        print(f"  {lang:22s} {n:3d}")

    rule("8. Defeated-guard signature (cached_tokens > 0 AND cache_read_tokens > 0)")
    print("   app/usage_aggregator.py:166 only normalizes when cache_read == 0.")
    print("   Both populated => prompt_tokens may still include the cache reads,")
    print("   and app/pricing.py:533 subtracts only cache_creation.")
    print()
    hits: list[tuple[str, str, int, int, int, int]] = []
    for r in records:
        for p in r.populated_passes():
            pu = r.pass_usage(p) or {}
            ct = int(pu.get("cached_tokens") or 0)
            cr = int(pu.get("cache_read_tokens") or 0)
            it = int(pu.get("input_tokens") or 0)
            calls = int(pu.get("calls") or 0)
            if ct > 0 and cr > 0:
                hits.append((str(pu.get("model") or "?"), p, it, cr, ct, calls))
    print(f"  records/passes with both populated: {len(hits)}")
    if hits:
        by_model = Counter(h[0] for h in hits)
        for m, n in by_model.most_common():
            print(f"    {m:34s} {n:3d}")
        print()
        print("  Inclusive-vs-exclusive check. If prompt_tokens EXCLUDES cache reads,")
        print("  then (input - cache_read) is nonsense and input/source_chars is absurd.")
        print("  Content tok/char should land near 0.2-0.5 for prose.")
        print()
        print(f"  {'model':30s} {'calls':>5s} {'src_chars':>9s} {'incl.':>7s} {'excl.':>7s}  reading")
        incl_votes = excl_votes = 0
        for r in records:
            for p in r.populated_passes():
                pu = r.pass_usage(p) or {}
                ct = int(pu.get("cached_tokens") or 0)
                cr = int(pu.get("cache_read_tokens") or 0)
                it = int(pu.get("input_tokens") or 0)
                calls = int(pu.get("calls") or 0)
                if not (ct > 0 and cr > 0 and r.source_chars):
                    continue
                incl = (it - cr) / r.source_chars  # if input INCLUDES cache reads
                excl = it / r.source_chars  # if input EXCLUDES them
                if 0.05 < incl < 1.0 and not (0.05 < excl < 1.0):
                    reading, incl_votes = "INCLUDES", incl_votes + 1
                elif 0.05 < excl < 1.0 and not (0.05 < incl < 1.0):
                    reading, excl_votes = "excludes", excl_votes + 1
                else:
                    reading = "ambiguous"
                print(
                    f"  {str(pu.get('model'))[:30]:30s} {calls:5d} {r.source_chars:9d} "
                    f"{incl:7.3f} {excl:7.3f}  {reading}"
                )
        print()
        print(f"  votes: INCLUDES={incl_votes}  excludes={excl_votes}")

    rule("VERDICT")
    usable = [r for r in records if r.source_chars > 0 and r.populated_passes()]
    print(f"  records with source_chars > 0 and >=1 populated pass: {len(usable)}")
    print(f"  fittable (model x pass) cells with n >= 3           : "
          f"{sum(1 for v in cells.values() if len(v) >= 3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
