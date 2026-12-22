#!/usr/bin/env python3
"""Score an extractor against the hand-marked sheets from structure_truth.py.

Step 2 of docs/PDF_STRUCTURE_CLEANUP_INVESTIGATION.md §6. Answers the question
the census could not: how often is today's extraction wrong, per class — and
later, with --column, whether a model's column is better on the SAME sheets.

    python scripts/diag/structure_score.py work/truth-*.jsonl
    python scripts/diag/structure_score.py --column kind_model work/truth-*.jsonl

`kind_now` is collapsed onto the marking vocabulary before comparing: the
extractor has four kinds and the sheet has seven, so scoring them raw would
count a correct "paragraph" as wrong wherever the truth is the more specific
"verse". The mapping is stated in COLLAPSE below and is the one judgement call
in this file — everything else is counting.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

# The extractor's vocabulary, in the sheet's. "crosshead" is a heading for this
# purpose: both are "not prose", and the defect under study is prose promoted
# to a heading, not the heading's level.
COLLAPSE = {"paragraph": "para", "heading": "heading",
            "crosshead": "heading", "table": "listitem"}
# What the extractor CANNOT say today. Marking a block `verse` and getting
# `para` is not a miss by the extractor — it has no verse kind — so these are
# reported apart rather than mixed into the error rate.
UNREACHABLE = {"verse", "caption", "front", "junk", "listitem", "scrambled"}


def load(paths: list[Path], column: str) -> list[dict]:
    rows = []
    for p in paths:
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("truth"):
                continue                       # unmarked: not evidence either way
            r["_src"] = f"{p.name}:{n}"
            r["_said"] = COLLAPSE.get(r.get(column, ""), r.get(column, ""))
            rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="+", type=Path)
    ap.add_argument("--column", default="kind_now",
                    help="which column to score (kind_now, or a model's)")
    ap.add_argument("--show", type=int, default=6, help="example misses to print")
    args = ap.parse_args()

    rows = load(args.sheets, args.column)
    if not rows:
        print("no marked rows — fill in the `truth` field first")
        return 1

    books = {r["book"] for r in rows}
    reachable = [r for r in rows if r["truth"] not in UNREACHABLE]
    print(f"marked blocks: {len(rows)}  books: {len(books)}  "
          f"column: {args.column}")
    print(f"of those, decidable by today's four kinds: {len(reachable)}\n")

    # ── the headline: prose promoted to a heading, and the reverse ──────────
    promoted = [r for r in rows if r["_said"] == "heading" and r["truth"] != "heading"]
    demoted = [r for r in rows if r["_said"] != "heading" and r["truth"] == "heading"]
    true_heads = [r for r in rows if r["truth"] == "heading"]
    said_heads = [r for r in rows if r["_said"] == "heading"]
    print("HEADINGS")
    print(f"  truly headings          : {len(true_heads)}")
    print(f"  called headings          : {len(said_heads)}")
    print(f"  NOT a heading but called one : {len(promoted)}"
          f"{f'  ({100*len(promoted)/len(said_heads):.0f}% of those called)' if said_heads else ''}")
    print(f"  a heading but missed         : {len(demoted)}"
          f"{f'  ({100*len(demoted)/len(true_heads):.0f}% of real ones)' if true_heads else ''}")
    if promoted:
        by = collections.Counter(r["truth"] for r in promoted)
        print(f"  what the false ones really are: {dict(by)}")

    # ── class S: a sentence split across two blocks ────────────────────────
    marked_cont = [r for r in rows if r.get("continues_prev") is not None]
    cont = [r for r in marked_cont if r["continues_prev"]]
    print(f"\nSPLIT SENTENCES\n  marked: {len(marked_cont)}  of which split: {len(cont)}"
          f"{f'  ({100*len(cont)/len(marked_cont):.1f}%)' if marked_cont else ''}")
    if marked_cont:
        # The mechanical rule from the report §6, scored on the same sheets, so
        # "would a regex do?" is answered with a number rather than a hunch.
        END = tuple('.!?"”’')
        by_src: dict[str, list[dict]] = collections.defaultdict(list)
        for r in sorted(rows, key=lambda r: (r["book"], r["i"])):
            by_src[r["book"]].append(r)
        tp = fp = fn = 0
        for seq in by_src.values():
            for prev, cur in zip(seq, seq[1:]):
                if cur.get("continues_prev") is None:
                    continue
                guess = (not prev["text"].rstrip().endswith(END)
                         and cur["text"][:1].islower())
                if guess and cur["continues_prev"]:
                    tp += 1
                elif guess:
                    fp += 1
                elif cur["continues_prev"]:
                    fn += 1
        if tp or fp or fn:
            prec = 100 * tp / (tp + fp) if tp + fp else 0
            rec = 100 * tp / (tp + fn) if tp + fn else 0
            print(f"  the mechanical rule alone: precision {prec:.0f}%  recall {rec:.0f}%"
                  f"   (tp {tp} / fp {fp} / fn {fn})")

    # ── the full confusion, for anything the collapse cannot express ────────
    print("\nCONFUSION (truth → what it was called)")
    conf = collections.Counter((r["truth"], r["_said"]) for r in rows)
    for (truth, said), n in sorted(conf.items(), key=lambda kv: -kv[1]):
        flag = "" if truth == said else "   <-"
        print(f"  {truth:9} -> {said:9} {n:5}{flag}")

    if args.show and promoted:
        print(f"\nfalse headings, first {args.show}:")
        for r in promoted[:args.show]:
            print(f"  [{r['truth']}] {r['text'][:72]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
