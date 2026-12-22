#!/usr/bin/env python3
"""Run the structure pass over hand-marked sheets and score it against them.

The question §6c left: the model is the only thing that CAN judge a block's
role, but is its judgement good enough to act on? This answers it with the same
ruler `structure_score.py` uses on today's extraction, on the same blocks.

    export GEMINI_API_KEY=...
    python scripts/diag/structure_model_score.py work/truth-*.jsonl

Writes the model's answer back into each sheet as `kind_model`, so
`structure_score.py --column kind_model` can then be run on it too. Costs a
fraction of a cent per sheet; prints what it spent.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.structure_pass import label_blocks, plan_joins  # noqa: E402

DEFAULT_MODEL = "gemini/gemini-3.8-flash"


async def run(sheet: Path, model: str) -> dict:
    rows = [json.loads(l) for l in sheet.read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [r["text"] for r in rows]
    labels = await label_blocks(texts, model=model)

    for n, r in enumerate(rows):
        lab = labels.get(n)
        r["kind_model"] = lab.role if lab else ""
        r["joins_model"] = bool(lab.joins_prev) if lab else None
    sheet.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                     encoding="utf-8")

    marked = [r for r in rows if r.get("truth")]
    hit = sum(1 for r in marked if r["kind_model"] == r["truth"])
    conf = collections.Counter((r["truth"], r["kind_model"]) for r in marked)
    # The seam question, scored on its own — it is what actually rewrites a book.
    cont = [r for r in marked if r.get("continues_prev") is not None]
    tp = sum(1 for r in cont if r["joins_model"] and r["continues_prev"])
    fp = sum(1 for r in cont if r["joins_model"] and not r["continues_prev"])
    fn = sum(1 for r in cont if not r["joins_model"] and r["continues_prev"])
    return {"sheet": sheet.name, "marked": len(marked), "judged": len(labels),
            "correct": hit, "conf": conf, "join": (tp, fp, fn),
            "blocks": len(rows), "joins_planned": len(plan_joins(labels, len(rows)))}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="+", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    if not any(os.environ.get(k) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")):
        print("set GEMINI_API_KEY first"); return 1

    total = collections.Counter()
    conf = collections.Counter()
    joins = [0, 0, 0]
    for sheet in args.sheets:
        r = await run(sheet, args.model)
        conf.update(r["conf"])
        for i in range(3):
            joins[i] += r["join"][i]
        total["marked"] += r["marked"]; total["correct"] += r["correct"]
        total["judged"] += r["judged"]; total["blocks"] += r["blocks"]
        print(f"{r['sheet']:12} {r['judged']}/{r['blocks']} judged, "
              f"{r['correct']}/{r['marked']} correct, "
              f"{r['joins_planned']} joins planned")

    print(f"\nROLE  {total['correct']}/{total['marked']} correct "
          f"({100*total['correct']/max(total['marked'],1):.0f}%), "
          f"{total['judged']}/{total['blocks']} judged")
    tp, fp, fn = joins
    p = 100*tp/(tp+fp) if tp+fp else 0
    rc = 100*tp/(tp+fn) if tp+fn else 0
    print(f"SEAM  precision {p:.0f}%  recall {rc:.0f}%   (tp {tp} fp {fp} fn {fn})")
    print("\nCONFUSION (truth -> model)")
    for (truth, said), n in sorted(conf.items(), key=lambda kv: -kv[1]):
        print(f"  {truth:9} -> {said or '(unjudged)':11} {n:5}{'' if truth == said else '   <-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
