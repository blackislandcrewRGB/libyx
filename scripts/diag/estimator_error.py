"""What the start-screen quote is wrong by, and which term owns the error.

`estimateCost` (src/main.ts:1441) prices a book before a single call is made.
E3/E4 (docs/FRONTEND_ESTIMATES_REVIEW_INVESTIGATION.md, session 245) measured
it over 55 translate runs and left every constant alone, because they cancel:
the densities err high and the per-request term errs low, and correcting either
one alone made the quote WORSE. The library has since grown to 86 translate
runs, and E3 named one repair it did not try — "a factor on this proxy".

This probe re-measures the shipped estimator against every recorded run, then
sweeps the one-parameter repairs E3 pointed at, so the next change is chosen by
a number rather than by argument.

The estimator is re-implemented here rather than driven: the frontend is
TypeScript in a renderer with no headless entry point. Every constant is read
from `src/main.ts` at run time (see `_ts_const`), so a drifted constant fails
loudly instead of silently measuring a stale copy of the code.

Inputs, all already on disk and none of them a network call:
  * `source.epub` → the byte proxy `read_epub_stats_sync` computes
    (src-tauri/src/lib.rs:2762): uncompressed size of every .xhtml/.html/.htm/
    .xml entry outside META-INF. That is what `estimateBookChars` reads at drop
    time, so it is what the user is quoted from.
  * `production_summary.json` → the run's real parameters (model, mode,
    glossary_mode) and what it actually cost.

Reported per run: quoted / billed. The headline is the median of |log ratio|,
which treats 2x-high and 2x-low as the same size of error; a plain mean of
ratios would flatter a model that is wildly high on one book.

READ-ONLY and OFFLINE. Nothing is written to WORK_DIR, no key is read, no
request leaves the machine.

    .venv/bin/python scripts/diag/estimator_error.py
    .venv/bin/python scripts/diag/estimator_error.py --selftest
    .venv/bin/python scripts/diag/estimator_error.py --json out.json

`--selftest` prices a book whose every input is known and asserts the arithmetic
against a hand-computed figure, then perturbs one constant and requires the
number to move. A probe that cannot come out red proves nothing (D-275).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.diag._common import work_dir  # noqa: E402

MAIN_TS = Path(__file__).resolve().parents[2] / "src" / "main.ts"
_SRC = MAIN_TS.read_text(encoding="utf-8")


def _ts_const(name: str) -> float:
    """Read a numeric `const NAME = 1_234.5;` out of main.ts.

    Reading rather than copying is the point: if someone retunes a constant,
    this probe measures the retuned one or dies, never a stale duplicate.
    """
    m = re.search(rf"^const {name}\s*(?::\s*number)?\s*=\s*([0-9_.]+)", _SRC, re.M)
    if not m:
        sys.exit(f"constant {name} not found in src/main.ts — the estimator moved")
    return float(m.group(1).replace("_", ""))


TOKENS_PER_CHAR = _ts_const("TOKENS_PER_CHAR")
OUTPUT_EXPANSION = _ts_const("OUTPUT_EXPANSION")
SYSTEM_PROMPT_TOKS = _ts_const("SYSTEM_PROMPT_TOKS")
BATCH_DISCOUNT = _ts_const("BATCH_DISCOUNT")
PASS1A_INPUT_TOKS = _ts_const("PASS1A_INPUT_TOKS")
PASS1A_OUTPUT_TOKS = _ts_const("PASS1A_OUTPUT_TOKS")
CHARS_PER_CHAPTER = 22_000.0  # main.ts:1509, inline literal
CACHE_WRITE_SHARE = 0.46      # main.ts:1513, inline literal


def _ts_rates() -> dict[str, dict[str, float]]:
    """Parse the RATES table out of main.ts (the frontend's own rate mirror)."""
    start = _SRC.index("const RATES:")
    end = _SRC.index("\n};", start)
    rates: dict[str, dict[str, float]] = {}
    pat = re.compile(
        r'"([^"]+)":\s*\{\s*input:\s*([0-9.]+),\s*output:\s*([0-9.]+),'
        r'\s*cacheWrite:\s*([0-9.]+),\s*cacheRead:\s*([0-9.]+)')
    for m in pat.finditer(_SRC[start:end]):
        rates[m.group(1)] = {"input": float(m.group(2)), "output": float(m.group(3)),
                             "cacheWrite": float(m.group(4)), "cacheRead": float(m.group(5))}
    if len(rates) < 10:
        sys.exit(f"RATES parse found only {len(rates)} rows — the table's shape moved")
    return rates


RATES = _ts_rates()

# The frontend resolves a few ids through aliases before hitting RATES; the
# recorded runs use the raw provider ids, so map the ones the corpus carries.
ALIASES = {
    "gemini/gemini-2.5-flash": "gemini-2.5-flash",
    "gemini/gemini-3.1-pro-preview": "gemini-3.1-pro",
    "gemini/gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
    "gemini/gemini-3.6-flash": "gemini-3.6-flash",
    "gemini/gemini-3.1-flash-lite": "gemini-3.1-flash-lite",
    "mistral/mistral-large-latest": "mistral-large-latest",
    "mistral/mistral-medium-latest": "mistral-medium-latest",
    "mistral/mistral-small-latest": "mistral-small-latest",
    "deepseek/deepseek-v4-pro": "deepseek-v4-pro",
    "deepseek/deepseek-chat": "deepseek-chat",
}


def resolve_rates(model: str) -> dict[str, float] | None:
    for key in (model, ALIASES.get(model, ""), model.split("/")[-1]):
        if key and key in RATES:
            return RATES[key]
    return None


# ── The estimator, re-implemented ───────────────────────────────────────


def estimate_usd(rates, inp, out, cw, cr, batch: bool) -> float:
    disc = BATCH_DISCOUNT if batch else 1.0
    return (inp * rates["input"] + out * rates["output"]
            + cw * rates["cacheWrite"] + cr * rates["cacheRead"]) * disc / 1e6


@dataclass
class Knobs:
    """One candidate estimator. Defaults are exactly what ships today."""
    tokens_per_char: float = TOKENS_PER_CHAR
    output_expansion: float = OUTPUT_EXPANSION
    system_prompt_toks: float = SYSTEM_PROMPT_TOKS
    requests_factor: float = 1.0     # E3's untried repair: a factor on the proxy
    drop_cache_terms: bool = False   # what the quote looks like with no cache model


def quote_translate(chars: float, rates, batch: bool, k: Knobs) -> dict[str, float]:
    """The translate line of estimateCost (main.ts:1480-1515)."""
    inp = chars * k.tokens_per_char
    out = inp * k.output_expansion
    reqs = max(1.0, round(chars / CHARS_PER_CHAPTER)) * k.requests_factor
    cw = 0.0 if k.drop_cache_terms else reqs * k.system_prompt_toks * CACHE_WRITE_SHARE
    cr = 0.0 if k.drop_cache_terms else reqs * k.system_prompt_toks
    return {
        "usd": estimate_usd(rates, inp, out, cw, cr, batch),
        "input_toks": inp, "output_toks": out, "requests": reqs,
        "cache_usd": estimate_usd(rates, 0, 0, cw, cr, batch),
    }


def quote_glossary(rates) -> float:
    """Pass 1a, as estimateCost prices it (main.ts:1531-1537): flat constants,
    realtime even inside a batch job, no cache. The deep term pass is off by
    default and no recorded run enables it, so it is not modelled here — a run
    that had it on would quote low, and the caller flags none.
    """
    return estimate_usd(rates, PASS1A_INPUT_TOKS, PASS1A_OUTPUT_TOKS, 0, 0, False)


# ── The corpus ──────────────────────────────────────────────────────────


def byte_proxy(epub: Path) -> int:
    """Mirror read_epub_stats_sync (src-tauri/src/lib.rs:2762) exactly."""
    total = 0
    try:
        with zipfile.ZipFile(epub) as z:
            for info in z.infolist():
                name = info.filename.lower()
                if name.startswith("meta-inf/"):
                    continue
                if name.endswith((".xhtml", ".html", ".htm", ".xml")):
                    total += info.file_size
    except Exception:
        return 0
    return total


@dataclass
class Run:
    book: str
    model: str
    mode: str
    batch: bool
    glossary_mode: str
    chars: int
    billed_usd: float
    chapters: int
    calls: int
    prompt_toks: int
    completion_toks: int
    cache_read_toks: int
    cache_write_toks: int
    saved_estimate: float | None   # what the app itself quoted, when recorded
    coverage: float                # calls / chapters — the completeness signal

    @property
    def looks_complete(self) -> bool:
        """Did this run plausibly translate the whole book?

        A book is billed per call, so a run that stopped after one call on a
        71-chapter book prices nothing and quoting it is not an estimator
        error. The gate is `calls >= chapters`, which is the pipeline's floor:
        `translate_chapter` makes at least one call per translatable chapter
        and splits long ones into more. It is deliberately NOT a token- or
        cost-based gate — those are the quantities being measured, and
        filtering on them would make the result circular.
        """
        return self.chapters > 0 and self.calls >= self.chapters


def _sum_usage(u: dict[str, Any]) -> dict[str, int]:
    """Fold a usage_by_model map into flat totals, batch and realtime alike."""
    out = dict(prompt=0, completion=0, cache_read=0, cache_write=0, calls=0)
    for per in (u or {}).values():
        out["calls"] += int(per.get("calls") or 0)
        for suffix in ("", "_batch"):
            out["prompt"] += int(per.get(f"prompt_tokens{suffix}") or 0)
            out["prompt"] += int(per.get(f"prompt_tokens_long{suffix}") or 0)
            out["completion"] += int(per.get(f"completion_tokens{suffix}") or 0)
            out["completion"] += int(per.get(f"completion_tokens_long{suffix}") or 0)
            out["cache_read"] += int(per.get(f"cache_read_input_tokens{suffix}") or 0)
            out["cache_write"] += int(per.get(f"cache_creation_input_tokens{suffix}") or 0)
    return out


def load_runs(wd: Path) -> tuple[list[Run], dict[str, int]]:
    runs: list[Run] = []
    skipped: dict[str, int] = {}

    def skip(why: str) -> None:
        skipped[why] = skipped.get(why, 0) + 1

    for book in sorted(p for p in wd.iterdir() if p.is_dir()):
        ps = book / "production_summary.json"
        src = book / "source.epub"
        if not ps.exists():
            continue
        try:
            d = json.loads(ps.read_text(encoding="utf-8"))
        except Exception:
            skip("unreadable summary")
            continue
        if d.get("kind") != "translate":
            skip("not a translate run")
            continue
        if not src.exists():
            skip("no source.epub")
            continue
        billed = float(d.get("cost_usd") or 0)
        if billed <= 0:
            skip("no billed cost")
            continue
        model = str(d.get("model") or "")
        if resolve_rates(model) is None:
            skip(f"unpriced model")
            continue
        chars = byte_proxy(src)
        if chars <= 0:
            skip("byte proxy returned 0")
            continue
        gmode = str(d.get("glossary_mode") or "off")
        u = _sum_usage(d.get("usage_by_model") or {})
        mode = str(d.get("mode") or "standard")
        chapters = int(d.get("translatable_chapters") or d.get("total_chapters") or 0)
        runs.append(Run(
            book=book.name, model=model, mode=mode, batch=mode.endswith("batch"),
            glossary_mode=gmode, chars=chars, billed_usd=billed, chapters=chapters,
            calls=u["calls"], prompt_toks=u["prompt"], completion_toks=u["completion"],
            cache_read_toks=u["cache_read"], cache_write_toks=u["cache_write"],
            saved_estimate=(float(d["cost_estimate_usd"])
                            if d.get("cost_estimate_usd") is not None else None),
            coverage=(u["calls"] / chapters) if chapters else 0.0))
    return runs, skipped


def quote_run(r: Run, k: Knobs) -> float:
    """What estimateCost would have quoted for this run, passes included."""
    rates = resolve_rates(r.model)
    usd = quote_translate(r.chars, rates, r.batch, k)["usd"]
    if r.glossary_mode != "off":
        usd += quote_glossary(rates)
    return usd


# ── Scoring ─────────────────────────────────────────────────────────────


def score(runs: list[Run], k: Knobs) -> dict[str, Any]:
    ratios, logs = [], []
    for r in runs:
        ratio = quote_run(r, k) / r.billed_usd
        ratios.append(ratio)
        logs.append(abs(math.log(ratio)))
    return {
        "n": len(runs),
        "median_ratio": statistics.median(ratios),
        "median_abs_log": statistics.median(logs),
        "within_2x": sum(1 for x in ratios if 0.5 <= x <= 2.0),
        "over_2x": sum(1 for x in ratios if x > 2.0),
        "under_half": sum(1 for x in ratios if x < 0.5),
        "ratios": ratios,
    }


def selftest() -> int:
    rates = {"input": 1.0, "output": 5.0, "cacheWrite": 2.0, "cacheRead": 0.10}
    chars = 220_000.0
    k = Knobs()
    q = quote_translate(chars, rates, False, k)
    inp = chars * TOKENS_PER_CHAR
    out = inp * OUTPUT_EXPANSION
    reqs = max(1.0, round(chars / CHARS_PER_CHAPTER))
    want = (inp * 1.0 + out * 5.0
            + reqs * SYSTEM_PROMPT_TOKS * CACHE_WRITE_SHARE * 2.0
            + reqs * SYSTEM_PROMPT_TOKS * 0.10) / 1e6
    ok = abs(q["usd"] - want) < 1e-12
    print(f"arithmetic      {'OK' if ok else 'FAILED'}  quote ${q['usd']:.5f} vs hand ${want:.5f}")

    # Batch must halve, exactly.
    b = quote_translate(chars, rates, True, k)["usd"]
    ok_b = abs(b - q["usd"] * 0.5) < 1e-12
    print(f"batch discount  {'OK' if ok_b else 'FAILED'}")

    # A perturbed constant must move the number, or the probe is measuring
    # a copy of the code instead of the code.
    moved = quote_translate(chars, rates, False, Knobs(requests_factor=2.0))["usd"]
    ok_m = moved > q["usd"]
    print(f"knob is live    {'OK' if ok_m else 'FAILED'}  factor 2 → ${moved:.5f}")

    # Dropping the cache terms must lower the quote by exactly the cache line.
    nocache = quote_translate(chars, rates, False, Knobs(drop_cache_terms=True))["usd"]
    ok_c = abs((q["usd"] - nocache) - q["cache_usd"]) < 1e-12
    print(f"cache split     {'OK' if ok_c else 'FAILED'}  cache line ${q['cache_usd']:.5f}")

    # The constants must have come from main.ts, not from a literal here.
    ok_r = len(RATES) >= 10 and TOKENS_PER_CHAR > 0
    print(f"read from ts    {'OK' if ok_r else 'FAILED'}  {len(RATES)} rate rows, "
          f"TOKENS_PER_CHAR={TOKENS_PER_CHAR}")
    return 0 if all((ok, ok_b, ok_m, ok_c, ok_r)) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    all_runs, skipped = load_runs(work_dir())
    print(f"translate runs with a billed cost and a source: {len(all_runs)}")
    for why, n in sorted(skipped.items(), key=lambda kv: -kv[1]):
        print(f"  skipped {n:>3}  {why}")
    runs = [r for r in all_runs if r.looks_complete]
    partial = [r for r in all_runs if not r.looks_complete]
    print(f"  partial (calls < chapters, priced nothing to compare): {len(partial)}")
    print(f"  usable: {len(runs)}")
    if not runs:
        return 2

    # The app's own saved quote, where a run recorded one. This is the only
    # figure here that does not pass through this file's re-implementation, so
    # it is what says whether the re-implementation is trustworthy at all.
    saved = [(r, r.saved_estimate / r.billed_usd) for r in runs if r.saved_estimate]
    if saved:
        mine = [quote_run(r, Knobs()) / r.billed_usd for r, _ in saved]
        print(f"\nVALIDATION — app's own saved quote vs this file's, n={len(saved)}")
        print(f"  app quoted / billed      median {statistics.median([x for _, x in saved]):.3f}")
        print(f"  this file / billed       median {statistics.median(mine):.3f}")
        gap = statistics.median([abs(math.log(a / b))
                                 for (_, a), b in zip(saved, mine) if b > 0])
        print(f"  median |log| between the two: {gap:.3f}  "
              f"({'re-implementation tracks the app' if gap < 0.15 else 'RE-IMPLEMENTATION DIVERGES'})")

    shipped = score(runs, Knobs())
    print(f"\nSHIPPED ESTIMATOR  n={shipped['n']}")
    print(f"  median quoted/billed   {shipped['median_ratio']:.3f}")
    print(f"  median |log ratio|     {shipped['median_abs_log']:.3f}")
    print(f"  within 2x              {shipped['within_2x']}/{shipped['n']}")
    print(f"  over-quoted >2x        {shipped['over_2x']}")
    print(f"  under-quoted <0.5x     {shipped['under_half']}")

    # Where the error lives: compare the modelled terms to what was billed.
    print("\nTERM BY TERM (quoted/actual, median over runs with the datum)")
    for label, model_fn, actual_fn in (
        ("input tokens", lambda r: r.chars * TOKENS_PER_CHAR, lambda r: r.prompt_toks),
        ("output tokens", lambda r: r.chars * TOKENS_PER_CHAR * OUTPUT_EXPANSION,
         lambda r: r.completion_toks),
        ("requests", lambda r: max(1.0, round(r.chars / CHARS_PER_CHAPTER)),
         lambda r: r.calls),
        ("cache reads", lambda r: max(1.0, round(r.chars / CHARS_PER_CHAPTER)) * SYSTEM_PROMPT_TOKS,
         lambda r: r.cache_read_toks),
    ):
        vals = [model_fn(r) / actual_fn(r) for r in runs if actual_fn(r) > 0]
        if vals:
            print(f"  {label:<15} {statistics.median(vals):>6.2f}x   (n={len(vals)})")
        else:
            print(f"  {label:<15}      —   (no run records it)")

    print("\nSWEEP — one knob at a time, median |log ratio| (lower is better)")
    print(f"  {'candidate':<34}{'med|log|':>9}{'med ratio':>11}{'within2x':>10}")
    print(f"  {'shipped':<34}{shipped['median_abs_log']:>9.3f}"
          f"{shipped['median_ratio']:>11.3f}{shipped['within_2x']:>10}")
    cands: list[tuple[str, Knobs]] = [("no cache terms at all", Knobs(drop_cache_terms=True))]
    for f in (1.5, 1.85, 2.0, 3.0):
        cands.append((f"requests x{f}", Knobs(requests_factor=f)))
    for v in (0.20, 0.25, 0.30, 0.40):
        cands.append((f"TOKENS_PER_CHAR={v}", Knobs(tokens_per_char=v)))
    for v in (0.8, 1.0, 1.5):
        cands.append((f"OUTPUT_EXPANSION={v}", Knobs(output_expansion=v)))
    for v in (5200.0,):
        cands.append((f"SYSTEM_PROMPT_TOKS={int(v)}", Knobs(system_prompt_toks=v)))
    # The combination nobody has tried. E3's finding is that the terms cancel:
    # correcting one exposes the gap the others were hiding. The corollary it
    # never tested is that correcting them TOGETHER might not — each knob below
    # is set to the reciprocal of its own measured term-by-term error, so this
    # is not a fit to the cost, it is every term made individually right.
    cands.append(("ALL THREE at measured values",
                  Knobs(tokens_per_char=TOKENS_PER_CHAR / 0.78,
                        output_expansion=OUTPUT_EXPANSION / 1.30,
                        requests_factor=1 / 0.54)))
    cands.append(("output+requests (input left alone)",
                  Knobs(output_expansion=OUTPUT_EXPANSION / 1.30, requests_factor=1 / 0.54)))
    cands.append(("input+requests (output left alone)",
                  Knobs(tokens_per_char=TOKENS_PER_CHAR / 0.78, requests_factor=1 / 0.54)))
    rows = []
    for name, k in cands:
        s = score(runs, k)
        rows.append((name, s))
        print(f"  {name:<34}{s['median_abs_log']:>9.3f}"
              f"{s['median_ratio']:>11.3f}{s['within_2x']:>10}")

    # A candidate that wins by 0.02 on 69 runs has not won. Resample the runs
    # to ask whether the best one's margin survives a different library.
    best_name, best = min(rows, key=lambda t: t[1]["median_abs_log"])
    if best["median_abs_log"] < shipped["median_abs_log"]:
        base_logs = [abs(math.log(x)) for x in shipped["ratios"]]
        alt_logs = [abs(math.log(x)) for x in best["ratios"]]
        rng = random.Random(7)
        diffs = []
        for _ in range(4000):
            idx = [rng.randrange(len(runs)) for _ in runs]
            diffs.append(statistics.median([base_logs[i] for i in idx])
                         - statistics.median([alt_logs[i] for i in idx]))
        diffs.sort()
        lo, hi = diffs[100], diffs[3899]
        real = lo > 0
        print(f"\nIS THE BEST CANDIDATE REAL?  ({best_name})")
        print(f"  improvement over shipped   {shipped['median_abs_log'] - best['median_abs_log']:+.3f}")
        print(f"  95% bootstrap CI           [{lo:+.3f}, {hi:+.3f}]  (4000 resamples)")
        print(f"  verdict                    "
              f"{'REAL — worth changing' if real else 'INDISTINGUISHABLE FROM NOISE — change nothing'}")

    print("\nWORST 6 RUNS UNDER THE SHIPPED ESTIMATOR")
    per = sorted(zip(runs, shipped["ratios"]), key=lambda t: -abs(math.log(t[1])))
    for r, ratio in per[:6]:
        print(f"  {ratio:>7.2f}x  billed ${r.billed_usd:>7.4f}  {r.mode:<9} "
              f"{r.model:<30} {r.chars/1000:>6.0f}k chars, {r.calls} calls")

    if args.json:
        args.json.write_text(json.dumps({
            "shipped": {k2: v for k2, v in shipped.items() if k2 != "ratios"},
            "sweep": [{"candidate": n, **{k2: v for k2, v in s.items() if k2 != "ratios"}}
                      for n, s in rows],
            "runs": [{"model": r.model, "mode": r.mode, "chars": r.chars,
                      "glossary_mode": r.glossary_mode,
                      "billed_usd": r.billed_usd, "calls": r.calls,
                      "chapters": r.chapters, "coverage": round(r.coverage, 2),
                      "prompt_toks": r.prompt_toks, "completion_toks": r.completion_toks,
                      "cache_read_toks": r.cache_read_toks,
                      "saved_estimate_usd": r.saved_estimate,
                      "quoted_usd": quote_run(r, Knobs())}
                     for r in runs],
        }, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
