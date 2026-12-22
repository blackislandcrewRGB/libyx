#!/usr/bin/env python3
"""Are the deterministic QA checks worth taking in?

Pass 2 put the QA rule engine at the top of the build shortlist — it was the
only idea the external sweep found three separate times, from three different
competitors (docs/IDEATION_PASS_2_CONVERGENCE.md, track B). But the project has
shipped a checker of this family once before: `app/glossary_check.py` went out
without filters, produced ~4 false alarms per chapter, and had to be gated off.
A checker that cries wolf is worse than no checker, so the question to answer
BEFORE building is not "can we" but "how loud is each candidate, and how much of
what it says is true".

This measures each candidate check over the real library, source against the
DELIVERED epub, block by block. It reports findings per book and per thousand
paragraphs, and prints samples so precision can be read rather than assumed.

Candidates, cheapest first:

  numbers    a digit sequence in the source with no counterpart in the target
  quotes     unbalanced quotation marks inside one paragraph
  spaces     doubled spaces
  ellipsis   a source ellipsis that vanished

Deliberately NOT measured: dash style. There is no target-language-independent
rule for when a hyphen should have become an en dash, and inventing one here
would measure the invention.

Offline, no API calls. Read-only.

    python scripts/measure_qa_checks.py [--limit N] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.paths import work_dir                       # noqa: E402
from measure_term_drift import aligned               # noqa: E402

# A digit run plus its INTERNAL separators only — a separator must have digits
# on both sides. The first version allowed a trailing separator and so welded
# "October 29, 1890" into one 291890, then reported it missing from a target
# that reads "29 oktober 1890". Half the first sweep's number findings were that
# bug, which is the argument for measuring a check before shipping it.
_NUM = re.compile(r"\d+(?:[ .,\u00a0\u202f]\d+)*")

# Below this many digits, the target language routinely spells the number out
# and a missing digit run means nothing: "the 1990s" becomes "nittiotalet",
# "8:30 p.m." becomes "halv nio". Measured in the first sweep, where those two
# were the dominant false class.
_NUM_MIN_DIGITS = 3


def numbers(text: str) -> Counter:
    """Digit sequences, normalised so 1,000 / 1 000 / 1.000 are one token."""
    out: Counter = Counter()
    for m in _NUM.findall(text):
        digits = re.sub(r"\D", "", m)
        if len(digits) >= _NUM_MIN_DIGITS:
            out[digits] += 1
    return out


def check_numbers(src: str, tgt: str) -> list[str]:
    a, b = numbers(src), numbers(tgt)
    return sorted(k for k, n in a.items() if b.get(k, 0) < n)


def _quote_imbalance(text: str) -> list[str]:
    bad = []
    if text.count('"') % 2:
        bad.append("straight")
    for a, b in (("\u00ab", "\u00bb"), ("\u201e", "\u201c"), ("\u201c", "\u201d")):
        if text.count(a) != text.count(b):
            bad.append(f"{a}{b}")
    return bad


def check_quotes(src: str, tgt: str) -> list[str]:
    """Quotation marks the TRANSLATION unbalanced — controlled against the source.

    Absolute balance is the wrong question and the first sweep proved it: 91.5
    paragraphs per book, and every sample was a drop-cap artifact where the
    source itself opens without a quote ("Y ou can't just go like that," — the
    capital lives in its own element). The translation reproduced the source's
    own imbalance faithfully and was reported for it. Only an imbalance the
    source does not already have can be the translation's doing.
    """
    if _quote_imbalance(src):
        return []
    return _quote_imbalance(tgt)


def check_spaces(_src: str, tgt: str) -> list[str]:
    return ["double"] if "  " in tgt else []


def check_ellipsis(src: str, tgt: str) -> list[str]:
    s = src.count("…") + len(re.findall(r"\.\.\.", src))
    t = tgt.count("…") + len(re.findall(r"\.\.\.", tgt))
    return ["lost"] if s > t else []


CHECKS = {
    "numbers": check_numbers,
    "quotes": check_quotes,
    "spaces": check_spaces,
    "ellipsis": check_ellipsis,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json")
    args = ap.parse_args()

    books = sorted(d for d in work_dir().iterdir()
                   if d.is_dir() and len(d.name) == 12)
    totals: Counter = Counter()
    books_hit: dict[str, set[str]] = defaultdict(set)
    per_book: dict[str, dict] = {}
    samples: dict[str, list] = defaultdict(list)
    blocks_total = 0
    scanned = 0

    for d in books:
        if args.limit and scanned >= args.limit:
            break
        pairs = aligned(d)
        if len(pairs) < 200:
            continue
        scanned += 1
        blocks_total += len(pairs)
        counts: Counter = Counter()
        for _ch, s, t in pairs:
            for name, fn in CHECKS.items():
                hits = fn(s, t)
                if hits:
                    counts[name] += 1
                    if len(samples[name]) < 12:
                        samples[name].append({
                            "book": d.name, "detail": hits[:3],
                            "src": s[:150], "tgt": t[:150],
                        })
        for name, n in counts.items():
            totals[name] += n
            books_hit[name].add(d.name)
        per_book[d.name] = {"blocks": len(pairs), **dict(counts)}
        print(f"[{scanned}] {d.name} blocks={len(pairs):5d}  "
              + "  ".join(f"{k}={counts[k]}" for k in CHECKS), flush=True)

    print(f"\n=== {scanned} books, {blocks_total:,} paragraphs ===")
    print(f"{'check':<10} {'paragraphs':>11} {'per 1k':>8} {'books':>7} {'per book':>9}")
    for name in CHECKS:
        n = totals[name]
        print(f"{name:<10} {n:>11,} {1000*n/blocks_total:>8.2f} "
              f"{len(books_hit[name]):>7} {n/scanned:>9.1f}")

    for name in CHECKS:
        if not samples[name]:
            continue
        print(f"\n=== {name} — samples ===")
        for s in samples[name][:6]:
            print(f"  [{s['book']}] {s['detail']}")
            print(f"    SRC {s['src']}")
            print(f"    TGT {s['tgt']}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"per_book": per_book, "totals": dict(totals),
             "blocks": blocks_total, "books": scanned,
             "samples": {k: v for k, v in samples.items()}},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
