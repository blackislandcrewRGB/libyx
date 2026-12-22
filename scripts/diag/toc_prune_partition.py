"""One row per book: which prune class it lands in, and what the guard calls it.

Every figure the TOC batch's decisions rest on was stated as part of an
enumeration, and two of those enumerations did not close — `16 + 0 + 41 + 114`
summed to 171 where 155 was meant, and a heading count of 36 stood against a
139 + 53 split that predicted 33. Both turned out to be right numbers counted
over different sets, but nothing in the reports said which set, because the
cells were reported as differences rather than as predicates.

So this evaluates a predicate per cell. `docs/TOC_NORMALISATION_INVESTIGATION.md`
§11 is its output, and the six cells sum to the corpus in both columns.

Six cells, mutually exclusive:

  * `read-error`            `safe_read_epub` raises
  * `no-translatable-chapters`  `spine_documents_from_book` raises
  * `no-spine-document`     the book has no documents to preview
  * `already-empty`         `navigation_is_empty(book.toc)` at read
  * `emptied-by-prune`      non-empty at read, empty after `prune_toc_to_href`
  * `keeps-toc`             everything else

For the two cells that reach `_synthesise_minimal_toc`, `_toc_entry_title`'s
chain is decomposed into which link answers — `title`, `heading` or `generic`.
**The spine is restricted to the previewed chapter first**, because `jobs.py`
does that before writing a preview and `_first_spine_document` reads the spine:
asking it against the full spine answers for the book's first document instead,
which moved the heading count from 36 to 1 the first time this was run.

`title_map_knows` is recorded alongside and is NOT part of the partition: it
asks whether `_build_toc_title_map` already names the previewed chapter, which
cuts across all three title sources. Adding it to them is how 171 happened.

Read-only: books are opened and nothing is written.

Usage — `--repo` so the same probe can be run against a worktree at an older
commit, which is what makes the two columns comparable:

    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/toc_prune_partition.py \
        --repo . --out /tmp/partition-head.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--repo", required=True, type=Path,
                help="the tree to measure — the repo root, or a worktree")
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--target", default="Swedish",
                help="the harness target language, for parity with the "
                     "fingerprint (default Swedish)")
args = ap.parse_args()
sys.path.insert(0, str(args.repo.resolve()))
sys.path.insert(0, str((args.repo / "scripts").resolve()))

import corpus  # noqa: E402
from app.epub import (  # noqa: E402
    _build_toc_title_map, _extract_title, _first_spine_document,
    navigation_is_empty, prune_toc_to_href, safe_read_epub,
    spine_documents_from_book,
)
from app.jobs import select_preview_chapter  # noqa: E402


def title_source(item) -> str:
    """Which link of `_toc_entry_title`'s chain fires — decomposed, not inferred."""
    if item is None:
        return "no-spine-document"
    if (getattr(item, "title", "") or "").strip():
        return "title"
    if _extract_title(item):
        return "heading"
    return "generic"


def main() -> None:
    rows: dict[str, dict] = {}
    books = corpus.epubs()
    for i, path in enumerate(books, 1):
        row: dict = {}
        try:
            book = safe_read_epub(path)
        except Exception as exc:  # noqa: BLE001 — the failure IS the cell
            rows[path.name] = {"class": "read-error", "exc": type(exc).__name__}
            continue
        try:
            doc_items, landmarks, _m, _f = spine_documents_from_book(book)
            row["before_n"] = (len(book.toc)
                               if isinstance(book.toc, (list, tuple)) else None)
            row["read_nav_empty"] = bool(navigation_is_empty(book.toc))
            if not doc_items:
                row["class"] = "no-spine-document"
                rows[path.name] = row
                continue
            (cid, name, _c), _why, _w = select_preview_chapter(doc_items, landmarks)
            row["href"] = name
            row["title_map_knows"] = bool(_build_toc_title_map(book).get(name))
            pruned = prune_toc_to_href(book.toc, name)
            row["pruned_n"] = len(pruned)
            empty_after = bool(navigation_is_empty(pruned))
            row["class"] = ("already-empty" if row["read_nav_empty"]
                            else "emptied-by-prune" if empty_after
                            else "keeps-toc")
            row["reaches_guard"] = empty_after
            if empty_after:
                book.toc = pruned
                book.spine = [e for e in book.spine
                              if (e[0] if isinstance(e, tuple) else e) == cid]
                row["title_source"] = title_source(_first_spine_document(book))
        except Exception as exc:  # noqa: BLE001
            row["class"] = ("no-translatable-chapters"
                            if "No translatable chapters" in str(exc)
                            else "preview-error")
            row["exc"] = type(exc).__name__
        rows[path.name] = row
        if i % 250 == 0:
            print(f"  {i}/{len(books)}", file=sys.stderr)

    args.out.write_text(
        json.dumps(rows, ensure_ascii=False, sort_keys=True, indent=0),
        encoding="utf-8")
    cells = Counter(r.get("class") for r in rows.values())
    titles = Counter(r.get("title_source")
                     for r in rows.values() if r.get("reaches_guard"))
    print(json.dumps({"corpus": len(rows), "cells": dict(cells),
                      "sums_to_corpus": sum(cells.values()) == len(rows),
                      "reaching_the_guard": sum(titles.values()),
                      "title_source": dict(titles)}, indent=1))
    print(f"full detail → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
