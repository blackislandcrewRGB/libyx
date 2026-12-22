"""Which books lose their harvested TOC titles, and at which of the two reads.

`harvest_toc_titles` re-reads the **delivered** EPUB to seed `toc_titles.json`.
When that read raises it returns 0 and the book silently re-translates its
table of contents on the next rebuild (D-637). Three books were known to do
this because their manifest carries an href that climbs out of the OPF
directory; the open question was whether anything else reaches the same path
for an unrelated reason, and that cannot be answered from the deep fingerprint
sample — it is a question about all 1 003 books.

So this replays step 6b of `toc_fingerprint.py` over the whole corpus: read the
source, write it with the production writer as its own delivery, hand both to
production `harvest_toc_titles`, and record what came back. The book is its own
delivery on purpose — the two trees then match by construction, so a zero is a
*read* failure and never a shape mismatch.

`learned == 0` is not by itself the defect: a book with no TOC titles at all
legitimately learns none. The three cells are separated: `read-error-source`,
`read-error-delivered`, `shape-mismatch`, `no-titles`, `ok`.

**No book text.** Titles are chapter prose (D-610), so only counts and
exception *types* are recorded — never an exception message, which for
ebooklib carries the path it failed to find.

Read-only with respect to the corpus: every write goes to a private temporary
directory that is deleted.

Usage (repo root, the venv interpreter):

    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/harvest_reread.py \
        --repo . --out /tmp/harvest.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--repo", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--target", default="Swedish")
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--limit", type=int, default=0, help="first N books, for timing")
args = ap.parse_args()

REPO = args.repo.resolve()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))


def one(path_str: str) -> tuple[str, dict]:
    import tempfile

    from app.epub import epub_safe_write, safe_read_epub
    from app.rebuild import harvest_toc_titles
    from app.translator import _collect_toc_items

    path = Path(path_str)
    try:
        src = safe_read_epub(path)
    except Exception as exc:  # noqa: BLE001
        return path.name, {"cell": "read-error-source", "exc": type(exc).__name__}
    n_src = len(_collect_toc_items(src.toc))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        out = tmp / "delivered.epub"
        try:
            epub_safe_write(safe_read_epub(path), out, target_language=args.target)
        except Exception as exc:  # noqa: BLE001
            return path.name, {"cell": "write-error", "exc": type(exc).__name__}
        try:
            safe_read_epub(out)
        except Exception as exc:  # noqa: BLE001
            return path.name, {"cell": "read-error-delivered",
                               "exc": type(exc).__name__, "src_entries": n_src}
        cache = tmp / "toc_titles.json"
        learned = harvest_toc_titles(
            type("P", (), {"source": path, "toc_titles": cache})(),
            out, args.target)
    return path.name, {
        "cell": ("ok" if learned else "no-titles"),
        "learned": learned, "src_entries": n_src,
    }


def main() -> None:
    import corpus

    books = corpus.epubs()
    if args.limit:
        books = books[:args.limit]
    rows: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (name, row) in enumerate(
                pool.map(one, [str(p) for p in books], chunksize=2), 1):
            rows[name] = row
            if i % 100 == 0:
                print(f"  {i}/{len(books)}", file=sys.stderr)
    args.out.write_text(
        json.dumps(rows, ensure_ascii=False, sort_keys=True, indent=0),
        encoding="utf-8")
    cells = Counter(r["cell"] for r in rows.values())
    print(json.dumps({
        "corpus": len(rows),
        "cells": dict(cells),
        "delivered_read_failures": sorted(
            (k, v["exc"]) for k, v in rows.items()
            if v["cell"] == "read-error-delivered"),
        "learned_zero_with_entries": sorted(
            k for k, v in rows.items()
            if v.get("learned") == 0 and v.get("src_entries", 0) > 0),
    }, indent=1, ensure_ascii=False))
    print(f"full detail → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
