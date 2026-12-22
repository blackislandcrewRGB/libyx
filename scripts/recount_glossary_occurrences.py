"""Recompute `glossary_occurrences.json` for every book in the library.

    python3 scripts/recount_glossary_occurrences.py            # dry run
    python3 scripts/recount_glossary_occurrences.py --apply     # write

The counts are computed once, when the glossary is built, and nothing refreshes
them. They rank the review editor's lists, so a stale count only mis-ORDERS a
screen — the render floor reads a fresh count every run. That makes this a
convenience, not a correctness fix, and it is why the app ships a per-book button
(`count-occurrences`) rather than a migration.

Run it after anything that changes what a probe is counted against:

  * the probe — an entry rewritten by `backfill_glossary_annotations.py`;
  * the text — a change to `_item_to_text`, which is what motivated this script:
    repairing the inline join turned `Candrak ī rti` back into `Candrakīrti`, and
    11 probes recorded as zero across the library are simply no longer zero.

Read-the-book, write-one-sibling-file. No model call, nothing billed. The
glossary itself is never touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.epub import extract_book_chapters                  # noqa: E402
from app.glossary_occurrences import (OCCURRENCES_FILENAME,  # noqa: E402
                                      compute_occurrences,
                                      write_occurrences)
from app.paths import work_dir                              # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    root = work_dir()
    books = [d for d in sorted(root.iterdir()) if d.is_dir()
             and (d / "glossary.json").exists() and (d / "source.epub").exists()]
    print(f"{len(books)} book(s) with a glossary and a source EPUB\n")

    changed = rescued = buried = written = 0
    for d in books:
        title = "?"
        if (d / "meta.json").exists():
            title = json.loads((d / "meta.json").read_text(
                encoding="utf-8")).get("title", "?")
        glossary = json.loads((d / "glossary.json").read_text(encoding="utf-8"))
        old = {}
        op = d / OCCURRENCES_FILENAME
        if op.exists():
            old = json.loads(op.read_text(encoding="utf-8"))

        chapters = extract_book_chapters(d / "source.epub")
        new = compute_occurrences(glossary, chapters)

        moved = []
        for sec in ("terms", "names"):
            o, n = old.get(sec) or {}, new.get(sec) or {}
            for k, v in n.items():
                if k in o and o[k] != v:
                    moved.append((sec, k, o[k], v))
                    if o[k] == 0:
                        rescued += 1
                    elif v == 0:
                        buried += 1
        if not moved and old:
            continue
        changed += 1
        head = ", ".join(f"{k} {a}→{b}" for _s, k, a, b in moved[:3])
        print(f"  {title[:40]:40s} {len(moved):3d} count(s) moved   {head}")

        if args.apply:
            write_occurrences(d, glossary, chapters)
            written += 1

    verb = "recounted" if args.apply else "would recount"
    print(f"\n{verb}: {changed} book(s)")
    print(f"  probes leaving zero: {rescued}   probes falling to zero: {buried}")
    if not args.apply:
        print("\nDRY RUN — nothing written. Re-run with --apply.")


if __name__ == "__main__":
    main()
