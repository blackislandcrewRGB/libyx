#!/usr/bin/env python3
"""M1: run the PDF classifier over a corpus and report how it separates.

This is the measurement the thresholds in `app/pdf_classify.py` were chosen
from, kept runnable so a later change to them has to face the same corpus.
It drives `classify_pdf` itself — not a copy of its logic — so the numbers
describe what ships.

    .venv/bin/python scripts/measure_pdf_classification.py ~/Books

What to read in the output: the SEPARATION section. Every threshold in the
module sits in an empty gap between the two groups it divides, and the report
prints the edge of each gap. A threshold whose gap has closed is a threshold
that has stopped working, and that shows up here before it shows up as a user
paying to translate a watermark.

Optional: `--json out.json` writes every per-book verdict for inspection.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pdf_classify import (  # noqa: E402
    MAX_BOILERPLATE_SHARE,
    MIN_CONTENT_CHARS_PER_PAGE,
    MIN_TEXT_PAGE_SHARE,
    classify_pdf,
)

# Below this a PDF is a map, a form or a character sheet — not a book, and not
# what the thresholds were calibrated to separate.
MIN_PAGES_TO_COUNT = 20


def _span(values: list[float]) -> str:
    if not values:
        return "—"
    return (f"min={min(values):.2f} median={statistics.median(values):.2f} "
            f"max={max(values):.2f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory to scan for *.pdf")
    parser.add_argument("--json", type=Path, help="write per-book verdicts here")
    parser.add_argument("--min-pages", type=int, default=MIN_PAGES_TO_COUNT)
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")

    paths = sorted(args.root.rglob("*.pdf"))
    if not paths:
        print(f"No PDFs under {args.root}", file=sys.stderr)
        return 1
    print(f"Scanning {len(paths)} PDFs under {args.root}…", file=sys.stderr)

    rows: list[dict] = []
    durations: list[float] = []
    for index, path in enumerate(paths, 1):
        started = time.perf_counter()
        try:
            verdict = classify_pdf(path)
            row = {"name": path.name, "path": str(path), "kind": verdict.kind,
                   "reason": verdict.reason, **verdict.signals}
        except Exception as exc:  # a crash is itself a result worth reporting
            row = {"name": path.name, "path": str(path), "kind": "EXCEPTION",
                   "reason": f"{type(exc).__name__}: {exc}"[:200]}
        durations.append(time.perf_counter() - started)
        rows.append(row)
        if index % 25 == 0:
            print(f"  {index}/{len(paths)}", file=sys.stderr, flush=True)

    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        print(f"\nWrote {args.json}", file=sys.stderr)

    books = [r for r in rows if r.get("pages", 0) >= args.min_pages]
    crashes = [r for r in rows if r["kind"] == "EXCEPTION"]

    print(f"\n{'=' * 72}\nVERDICTS  ({len(rows)} files, {len(books)} of them "
          f"≥{args.min_pages} pages)\n{'=' * 72}")
    for reason, count in Counter(r["reason"] for r in books).most_common():
        print(f"  {reason:22s} {count:4d}")
    if crashes:
        print(f"\n  !! {len(crashes)} file(s) raised instead of returning a verdict:")
        for row in crashes[:5]:
            print(f"     {row['name'][:50]!r}: {row['reason']}")

    accepted = [r for r in books if r["kind"] == "digital"]

    print(f"\n{'=' * 72}\nSEPARATION — every threshold must sit in an empty gap\n{'=' * 72}")

    # A threshold is compared only against the books IT decides. Lumping every
    # refusal together makes the report lie: the `unmappable_glyphs` book is
    # dense, text-bearing prose refused on a font signal, and counting it as
    # "refused" for the volume rules closes a gap that is in fact wide open.
    for label, key, threshold, decides, accept_is_high in (
        ("content chars/page", "content_chars_per_page", MIN_CONTENT_CHARS_PER_PAGE,
         ("no_text_layer", "watermark_only"), True),
        ("text-page share", "text_page_share", MIN_TEXT_PAGE_SHARE,
         ("no_text_layer", "watermark_only", "mostly_image_pages"), True),
        ("boilerplate share", "boilerplate_share", MAX_BOILERPLATE_SHARE,
         ("watermark_only",), False),
    ):
        yes = [r[key] for r in accepted if key in r]
        no = [r[key] for r in books if r.get("reason") in decides and key in r]
        if not yes or not no:
            continue
        if accept_is_high:
            gap_lo, gap_hi = max(no), min(yes)
        else:
            gap_lo, gap_hi = max(yes), min(no)
        verdict = "OK" if gap_lo < threshold < gap_hi else "!! THRESHOLD NOT IN A GAP"
        print(f"\n  {label}  (threshold {threshold})  vs {'/'.join(decides)}")
        print(f"    accepted: {_span(yes)}")
        print(f"    refused:  {_span(no)}")
        print(f"    gap:      {gap_lo:.2f} … {gap_hi:.2f}   {verdict}")

    durations.sort()
    print(f"\n{'=' * 72}\nCOST — this gate runs before a book is registered\n{'=' * 72}")
    print(f"  median {statistics.median(durations) * 1000:.0f} ms   "
          f"p90 {durations[int(len(durations) * 0.9)] * 1000:.0f} ms   "
          f"max {durations[-1] * 1000:.0f} ms")
    largest = max((r for r in books if "pages" in r), key=lambda r: r["pages"], default=None)
    if largest:
        print(f"  largest book: {largest['pages']} pages → {largest['reason']}")

    return 1 if crashes else 0


if __name__ == "__main__":
    raise SystemExit(main())
