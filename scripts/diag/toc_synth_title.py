"""What the synthesised one-entry table of contents ends up being called.

`toc_prune_partition.py` answers *which* link of `_toc_entry_title`'s chain
fires by re-implementing the chain's conditions. That was fine while the chain
was two links long; it is not fine now that D-635 put a predicate in the middle
and D-636 is about to add a link, because a probe that reimplements the
predicate cannot be used to predict a change to the predicate.

So this one runs **production code** and reads the answer off the book:
`_synthesise_minimal_toc` is called exactly as `epub_safe_write` calls it, and
the title it minted is read back out of `book.toc[0]`. Run it in two trees and
diff — the books whose `title` hash moves are the predicted set, arrived at
without a second implementation of anything.

The classification columns (`has_item_title`, `heading`, `heading_plausible`,
`dc_title`) are recorded alongside so the *reason* a book moved is legible, but
the partition is the production string, not the columns.

**No book text.** Titles are chapter prose and `dc:title` is a book's identity,
so both are recorded as a truncated SHA-256 and a length (D-610). A hash is
enough to answer "did it change" and "do two books share it", which is all the
prediction needs.

Read-only: every book is opened, mutated in memory, and never written back.

Usage (repo root, the venv interpreter):

    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/toc_synth_title.py \
        --repo . --out /tmp/synth-before.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
ap.add_argument("--full-spine", action="store_true",
                help="model the FULL-book write instead of the one-chapter "
                     "preview: no prune, no spine restriction, so "
                     "`_first_spine_document` returns the book's first "
                     "document. The two paths reach the guard with DIFFERENT "
                     "items and therefore move as different sets — modelling "
                     "only the preview is how session 369 under-predicted a "
                     "fingerprint by three books")
ap.add_argument("--jobs", type=int, default=4,
                help="worker processes (default 4; ebooklib holds every "
                     "manifest item in memory, so this is a RAM knob)")
args = ap.parse_args()

REPO = args.repo.resolve()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def one(path_str: str) -> tuple[str, dict]:
    """One book's row. Imports live here so each worker binds `--repo`'s tree."""
    import corpus  # noqa: F401  (path side effect parity with the parent)
    from app.epub import (
        _extract_title, _first_spine_document, _synthesise_minimal_toc,
        navigation_is_empty, prune_toc_to_href, safe_read_epub,
        spine_documents_from_book,
    )
    from app.jobs import select_preview_chapter

    path = Path(path_str)
    row: dict = {}
    try:
        book = safe_read_epub(path)
    except Exception as exc:  # noqa: BLE001 — the failure IS the cell
        return path.name, {"class": "read-error", "exc": type(exc).__name__}
    try:
        doc_items, landmarks, _m, _f = spine_documents_from_book(book)
        if not doc_items:
            return path.name, {"class": "no-spine-document"}
        if args.full_spine:
            # The full-book write: `epub_safe_write` reaches the guard only if
            # the book arrived with no navigation at all, and then
            # `_first_spine_document` answers over the WHOLE spine.
            if not navigation_is_empty(book.toc):
                return path.name, {"class": "keeps-toc"}
            row["class"] = "already-empty"
        else:
            (cid, name, _c), _why, _w = select_preview_chapter(
                doc_items, landmarks)
            pruned = prune_toc_to_href(book.toc, name)
            if not navigation_is_empty(pruned):
                return path.name, {"class": "keeps-toc"}
            row["class"] = ("already-empty" if navigation_is_empty(book.toc)
                            else "emptied-by-prune")
            # Exactly what `jobs.py` hands the writer for a one-chapter preview.
            book.toc = pruned
            book.spine = [e for e in book.spine
                          if (e[0] if isinstance(e, tuple) else e) == cid]

        # The columns, before production mints anything.
        first = _first_spine_document(book)
        row["has_spine_doc"] = first is not None
        if first is not None:
            item_title = (getattr(first, "title", "") or "").strip()
            heading = _extract_title(first) or ""
            row["has_item_title"] = bool(item_title)
            row["heading_len"] = len(heading)
            try:
                from app.epub import names_a_chapter
                row["heading_plausible"] = bool(heading) and names_a_chapter(heading)
            except ImportError:  # a tree older than D-635
                row["heading_plausible"] = bool(heading)
        meta = book.get_metadata("DC", "title")
        raw = (meta[0][0] if meta and meta[0] and meta[0][0] is not None else None)
        row["dc_title"] = ("absent" if raw is None
                           else "empty" if raw == ""
                           else "whitespace" if not raw.strip()
                           else "present")
        if row["dc_title"] == "present":
            row["dc_title_sha"] = sha12(raw.strip())
            row["dc_title_len"] = len(raw.strip())

        # Production. Not a reimplementation of it.
        _synthesise_minimal_toc(book, path, args.target)
        minted = (getattr(book.toc[0], "title", "") or "") if book.toc else ""
        row["title_sha"] = sha12(minted)
        row["title_len"] = len(minted)
        row["title_is_dc"] = bool(row.get("dc_title_sha")
                                  and row["dc_title_sha"] == sha12(minted.strip()))
    except Exception as exc:  # noqa: BLE001
        row["class"] = ("no-translatable-chapters"
                        if "No translatable chapters" in str(exc)
                        else "preview-error")
        row["exc"] = type(exc).__name__
    return path.name, row


def main() -> None:
    import corpus

    books = corpus.epubs()
    rows: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (name, row) in enumerate(
                pool.map(one, [str(p) for p in books], chunksize=4), 1):
            rows[name] = row
            if i % 250 == 0:
                print(f"  {i}/{len(books)}", file=sys.stderr)

    args.out.write_text(
        json.dumps(rows, ensure_ascii=False, sort_keys=True, indent=0),
        encoding="utf-8")
    guard = {k: v for k, v in rows.items() if "title_sha" in v}
    print(json.dumps({
        "corpus": len(rows),
        "cells": dict(Counter(r.get("class") for r in rows.values())),
        "reaching_the_guard": len(guard),
        "dc_title": dict(Counter(r.get("dc_title") for r in guard.values())),
        "minted_is_dc_title": sum(1 for r in guard.values() if r.get("title_is_dc")),
        "distinct_minted": len({r["title_sha"] for r in guard.values()}),
    }, indent=1))
    print(f"full detail → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
