"""Where a month of translation money went, and how far the app's own quote was off.

Asked in session 403: "look through tokens, cache — everything that decides
what a translation costs — for the books I translated in September; is there
anything to calibrate so it gets cheaper, or so the estimate gets better?"

`estimator_error.py` answers the second half by RE-IMPLEMENTING the estimator,
and its own validation (docs/ESTIMATOR_ERROR_INVESTIGATION.md §2) showed that
re-implementation disagrees with the app per book by a median |log| of 0.43.
This probe does not re-implement anything. It reads, per run:

  * `production_summary.json.cost_estimate_usd` — the quote the APP showed on
    the start screen, stored at run start. Only newer runs carry it.
  * `production_summary.json.cost_usd` — what the run cost (includes the
    glossary; see the memory note on DeepSeek reasoning share — compared
    total to total here, which is what the quote also covers).
  * `usage_log.jsonl` — one line per model call with its pass, tokens,
    reasoning tokens and cache reads. That is the only place the money can be
    split by pass and by reasoning.

and `app.pricing` for rates. Nothing else from the pipeline.

Reported:
  1. quote / billed per run, and the median by provider — the calibration half;
  2. hidden reasoning as a share of output tokens and of dollars — the
     cheaper half (D-534/D-547 found 63–89 % on DeepSeek before);
  3. cache reads as a share of input tokens, per provider;
  4. the realtime runs that a batch-capable provider would have done at half
     price — dollars left on the table by the speed choice, not by the code.

READ-ONLY and OFFLINE: opens files under WORK_DIR, writes nothing there, reads
no key, makes no request.

    .venv/bin/python scripts/diag/month_cost_audit.py               # September 2026
    .venv/bin/python scripts/diag/month_cost_audit.py --month 2026-08
    .venv/bin/python scripts/diag/month_cost_audit.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.diag._common import work_dir  # noqa: E402

from app.pricing import (  # noqa: E402
    DEEPSEEK_OFF_PEAK_MULTIPLIER,
    compute_cost_usd,
    deepseek_rate_window,
    normalize_model_name,
    resolve_pricing,
)

BATCHLESS_PREFIXES = ("deepseek/", "openrouter/", "custom/")


def provider_of(model: str) -> str:
    m = model or ""
    if m.startswith("claude") or m.startswith("anthropic/"):
        return "anthropic"
    for p in ("gemini", "mistral", "deepseek", "openrouter", "custom"):
        if m.startswith(p + "/"):
            return p
    if m.startswith(("gpt", "o3", "o4", "openai/")):
        return "openai"
    return "other"


def month_bounds(month: str) -> tuple[float, float]:
    y, mo = (int(x) for x in month.split("-"))
    start = datetime(y, mo, 1, tzinfo=timezone.utc)
    end = datetime(y + (mo == 12), mo % 12 + 1, 1, tzinfo=timezone.utc)
    return start.timestamp(), end.timestamp()


def output_rate(model: str, at: float) -> float | None:
    """USD per output token at the realtime rate in force at `at`."""
    canonical = normalize_model_name(model)
    if canonical == "unknown":      # a zero-rate row; unpriced, not free
        return None
    when = datetime.fromtimestamp(at, tz=timezone.utc)
    row = resolve_pricing(canonical, at=when)
    if row is None:
        return None
    rate = row.output_per_mtok / 1_000_000
    # DeepSeek bills half outside its peak windows. Without this the first run
    # of the probe priced one run's reasoning at $2.44 against $1.50 billed for
    # the whole run — impossible, and caught only because it was.
    if canonical.startswith("deepseek/") and deepseek_rate_window(when) == "offpeak":
        rate *= DEEPSEEK_OFF_PEAK_MULTIPLIER
    return rate


def read_usage_log(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def audit_run(book: Path, s: dict) -> dict:
    usage = s.get("usage_by_model") or {}
    started = float(s.get("started_at") or 0)
    log = read_usage_log(book / "usage_log.jsonl")
    # Keep only the calls inside this run's window: usage_log accumulates
    # across runs of the same book.
    end = float(s.get("finished_at") or started + 7 * 86400)
    log = [r for r in log if started - 60 <= float(r.get("ts") or 0) <= end + 60]

    tok = defaultdict(int)
    for bucket in usage.values():
        for k, v in bucket.items():
            if isinstance(v, int):
                tok[k] += v
    prompt = sum(v for k, v in tok.items()
                 if k.startswith("prompt_tokens"))
    completion = sum(v for k, v in tok.items()
                     if k.startswith("completion_tokens"))
    cache_read = sum(v for k, v in tok.items()
                     if k.startswith("cache_read_input_tokens"))
    reasoning = tok.get("reasoning_tokens", 0)

    # Dollars per pass and per reasoning, priced at the realtime output rate
    # in force when the call was made. Batch calls are not in usage_log per
    # call for every provider, so pass shares are reported only where the log
    # covers the run.
    by_pass: dict[str, int] = defaultdict(int)
    reasoning_usd = 0.0
    for r in log:
        by_pass[r.get("pass") or "?"] += int(r.get("completion_tokens") or 0)
        rate = output_rate(r.get("model") or "", float(r.get("ts") or started))
        if rate is not None:
            reasoning_usd += int(r.get("reasoning_tokens") or 0) * rate

    model = s.get("model") or ""
    mode = s.get("mode") or ""
    # A batch run's calls are not in usage_log one per line, so the loop above
    # prices none of its reasoning. Fall back to the summary's total at the
    # batch rate — the first run of this probe showed $0.00 for five batch runs
    # that had reasoned for 130 k tokens.
    if not log and reasoning:
        rate = output_rate(model, started)
        if rate is not None:
            batch = mode in ("batch", "polish-batch")
            reasoning_usd = reasoning * rate * (0.5 if batch else 1.0)
    return {
        "book": book.name,
        "date": datetime.fromtimestamp(started, tz=timezone.utc).strftime("%m-%d"),
        "kind": s.get("kind") or "translate",
        "model": model,
        "provider": provider_of(model),
        "mode": mode,
        "glossary": s.get("glossary_mode") or "off",
        "chapters": s.get("translatable_chapters") or s.get("total_chapters") or 0,
        "calls": sum(int(b.get("calls") or 0) for b in usage.values()),
        "prompt": prompt,
        "cache_read": cache_read,
        "completion": completion,
        "reasoning": reasoning,
        "billed": float(s.get("cost_usd") or 0),
        "repriced": compute_cost_usd(usage, mode=mode),
        "quote": s.get("cost_estimate_usd"),
        "reasoning_usd": reasoning_usd,
        "log_calls": len(log),
        "log_passes": dict(by_pass),
        "batchable_realtime": (mode not in ("batch", "polish-batch")
                               and not model.startswith(BATCHLESS_PREFIXES)),
    }


def runs_in(month: str) -> list[dict]:
    lo, hi = month_bounds(month)
    out = []
    for p in sorted(work_dir().glob("*/production_summary.json")):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        t = float(s.get("started_at") or 0)
        if lo <= t < hi:
            out.append(audit_run(p.parent, s))
    return out


def lg(x: float) -> float:
    return abs(math.log(x))


def report(runs: list[dict]) -> None:
    print(f"{len(runs)} runs")
    print(f"{'date':5} {'kind':9} {'model':30} {'mode':8} {'gl':4} {'ch':>3} "
          f"{'billed':>7} {'quote':>7} {'q/b':>5} {'reas%':>5} {'reas$':>6} {'cache%':>6}")
    for r in sorted(runs, key=lambda r: r["date"]):
        q = r["quote"]
        qb = f"{q / r['billed']:.2f}" if q and r["billed"] > 0 else "  -  "
        rs = f"{100 * r['reasoning'] / r['completion']:.0f}" if r["completion"] else "-"
        cr = (f"{100 * r['cache_read'] / (r['prompt'] + r['cache_read']):.0f}"
              if (r["prompt"] + r["cache_read"]) else "-")
        print(f"{r['date']:5} {r['kind'][:9]:9} {r['model'][-30:]:30} {r['mode'][:8]:8} "
              f"{r['glossary'][:4]:4} {r['chapters']:>3} {r['billed']:7.3f} "
              f"{(q or 0):7.3f} {qb:>5} {rs:>5} {r['reasoning_usd']:6.3f} {cr:>6}")

    total = sum(r["billed"] for r in runs)
    print(f"\nbilled total: ${total:.2f}")

    quoted = [r for r in runs if r["quote"] and r["billed"] > 0]
    if quoted:
        ratios = [r["quote"] / r["billed"] for r in quoted]
        print(f"\nQUOTE vs BILLED (app's own stored quote), n={len(quoted)}")
        print(f"  median quote/billed {statistics.median(ratios):.2f}   "
              f"median |log| {statistics.median(lg(x) for x in ratios):.3f}   "
              f"within 1.5x: {sum(1 for x in ratios if 1/1.5 <= x <= 1.5)}/{len(ratios)}")
        byp = defaultdict(list)
        for r in quoted:
            byp[(r["provider"], r["kind"])].append(r["quote"] / r["billed"])
        for (p, k), xs in sorted(byp.items()):
            print(f"  {p:10} {k:9} n={len(xs):2}  median {statistics.median(xs):.2f}  "
                  f"range {min(xs):.2f}–{max(xs):.2f}")

    reas = sum(r["reasoning_usd"] for r in runs)
    print(f"\nHIDDEN REASONING: ${reas:.2f} of ${total:.2f} billed "
          f"({100 * reas / total:.0f} %) — priced at realtime output rate")
    byp = defaultdict(lambda: [0, 0, 0.0])
    for r in runs:
        b = byp[r["provider"]]
        b[0] += r["reasoning"]; b[1] += r["completion"]; b[2] += r["reasoning_usd"]
    for p, (rs, comp, usd) in sorted(byp.items()):
        if comp:
            print(f"  {p:10} {100 * rs / comp:5.1f} % of output tokens   ${usd:.2f}")

    print("\nCACHE READS as share of input tokens, by provider")
    byc = defaultdict(lambda: [0, 0])
    for r in runs:
        byc[r["provider"]][0] += r["cache_read"]; byc[r["provider"]][1] += r["prompt"]
    for p, (c, pr) in sorted(byc.items()):
        if c + pr:
            print(f"  {p:10} {100 * c / (c + pr):5.1f} %   ({c:,} cached / {pr:,} uncached)")

    rt = [r for r in runs if r["batchable_realtime"]]
    left = sum(r["billed"] for r in rt) / 2
    print(f"\nREALTIME on a batch-capable provider: {len(rt)} runs, ${sum(r['billed'] for r in rt):.2f} "
          f"— batch would have saved ≈ ${left:.2f} (flat 50 %)")

    drift = [r for r in runs if r["billed"] > 0.05
             and abs(r["repriced"] - r["billed"]) / r["billed"] > 0.02]
    print(f"\nREPRICE CHECK: {len(drift)} runs whose stored cost differs >2 % from "
          f"re-pricing their own usage today")
    for r in drift[:10]:
        print(f"  {r['date']} {r['model']:30} stored {r['billed']:.3f} repriced {r['repriced']:.3f}")


def selftest() -> None:
    # The quote ratio and the reasoning share must move when their inputs do,
    # or the table above is decoration.
    base = {"book": "x", "date": "09-01", "kind": "translate", "model": "gpt-5.4",
            "provider": "openai", "mode": "standard", "glossary": "off",
            "chapters": 1, "calls": 1, "prompt": 100, "cache_read": 0,
            "completion": 100, "reasoning": 50, "billed": 1.0, "repriced": 1.0,
            "quote": 2.0, "reasoning_usd": 0.5, "log_calls": 1, "log_passes": {},
            "batchable_realtime": True}
    assert lg(base["quote"] / base["billed"]) > 0.69
    assert provider_of("deepseek/deepseek-v4-pro") == "deepseek"
    assert provider_of("claude-sonnet-4-6") == "anthropic"
    assert provider_of("gemini/gemini-3.8-flash") == "gemini"
    lo, hi = month_bounds("2026-12")
    assert hi > lo and datetime.fromtimestamp(hi, tz=timezone.utc).year == 2027
    assert output_rate("gpt-5.4", 1790000000) and output_rate("no-such-model", 0) is None
    for r in runs_in("2026-09"):
        assert r["reasoning_usd"] <= r["billed"] * 1.001 + 1e-9, (r["book"], r["reasoning_usd"], r["billed"])
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2026-09")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    if a.selftest:
        selftest(); sys.exit(0)
    rs = runs_in(a.month)
    report(rs)
    if a.json:
        a.json.write_text(json.dumps(rs, indent=1), encoding="utf-8")
