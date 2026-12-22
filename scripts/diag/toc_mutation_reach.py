"""How many books does each in-place TOC mutation actually change?

Five sites write back onto the objects `book.toc` holds, by identity:

  1. `ensure_toc_uids`            → `node.uid`
  2. `_fix_toc_titles_from_nav`   → `node.title`
  3. `translate_book_toc`         → `obj.title` (via `_collect_toc_items`)
  4. `_apply_cached_toc`          → `obj.title` (the same, from cache)
  5. `prune_toc_to_href`          → rebuilds rather than mutates (control)

Converting any of them to fresh owned objects before the read/write flip would
land the mutation on a copy that is then discarded — silently, with no
exception. A corpus fingerprint DOES catch that, because changed titles and
uids reach the written bytes. But it only catches it where there was a change
to lose: a book whose title already equals the translated title, or whose uid
was already set, returns a true and empty "identical".

So a zero-diff over 1 003 books is only as strong as the number of books each
site actually fires on. This counts that, so the proof can say which sites the
corpus exercises and how hard.

Read-only: books are opened and mutated in memory only; nothing is written.

Usage:

    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/toc_mutation_reach.py \
        --out /tmp/mutation-reach.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from collections import Counter
from pathlib import Path
from unittest.mock import patch

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts import corpus  # noqa: E402
from app.epub import (  # noqa: E402
    _fix_toc_titles_from_nav, ensure_toc_uids, prune_toc_to_href,
    safe_read_epub, spine_documents_from_book)
from app.jobs import select_preview_chapter  # noqa: E402


def snapshot(toc) -> list[tuple]:
    """(title, uid) for every node, in walk order — what a mutation changes."""
    out: list[tuple] = []
    for n in toc:
        if isinstance(n, tuple):
            head, kids = n[0], n[1]
            out.append((getattr(head, "title", None), getattr(head, "uid", None)))
            out.extend(snapshot(kids))
        else:
            out.append((getattr(n, "title", None), getattr(n, "uid", None)))
    return out


def changed(before: list, after: list) -> int:
    return sum(1 for x, y in zip(before, after) if x != y)


async def _echo(blocks_payload, system_text, model, caller):
    """A model that always answers differently, so the write-back has an effect
    to lose. Measuring reach, not fidelity."""
    return [{"id": b["id"], "html": "SV: " + b["html"]} for b in blocks_payload]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    import asyncio

    from app.translator import translate_book_toc

    books = corpus.epubs()
    if args.limit:
        books = books[:args.limit]

    fires = Counter()
    nodes = Counter()
    read_errors = 0
    for i, p in enumerate(books, 1):
        try:
            book = safe_read_epub(p)
        except Exception:                                    # noqa: BLE001
            read_errors += 1
            continue

        # 1. ensure_toc_uids
        try:
            before = snapshot(book.toc)
            ensure_toc_uids(book)
            n = changed(before, snapshot(book.toc))
            if n:
                fires["ensure_toc_uids"] += 1
                nodes["ensure_toc_uids"] += n
        except Exception:                                    # noqa: BLE001
            fires["ensure_toc_uids:error"] += 1

        # 2. _fix_toc_titles_from_nav — on a fresh read, it patches truncated
        #    titles from the nav document's raw bytes.
        try:
            b2 = safe_read_epub(p)
            before = snapshot(b2.toc)
            _fix_toc_titles_from_nav(b2)
            n = changed(before, snapshot(b2.toc))
            if n:
                fires["_fix_toc_titles_from_nav"] += 1
                nodes["_fix_toc_titles_from_nav"] += n
        except Exception:                                    # noqa: BLE001
            fires["_fix_toc_titles_from_nav:error"] += 1

        # 3. translate_book_toc's write-back, with the model replaced.
        try:
            b3 = safe_read_epub(p)
            before = snapshot(b3.toc)
            with patch("app.translator._post_blocks_to_llm", _echo), \
                 patch("app.epub._fix_toc_titles_from_nav"):
                asyncio.run(translate_book_toc(
                    b3, "Swedish", "claude-sonnet-5", {}, cache_path=None))
            n = changed(before, snapshot(b3.toc))
            if n:
                fires["translate_book_toc"] += 1
                nodes["translate_book_toc"] += n
        except Exception:                                    # noqa: BLE001
            fires["translate_book_toc:error"] += 1

        # 5. prune_toc_to_href — the control: it rebuilds, so nothing it does
        #    depends on identity. Counted to show the contrast.
        try:
            di, lm, _m, _f = spine_documents_from_book(book)
            if di:
                (_cid, name, _c), _why, _w = select_preview_chapter(di, lm)
                if len(prune_toc_to_href(book.toc, name)) != len(book.toc):
                    fires["prune_toc_to_href (rebuilds)"] += 1
        except Exception:                                    # noqa: BLE001
            pass

        if i % 100 == 0:
            print(f"  {i}/{len(books)}", file=sys.stderr)

    out = {
        "corpus": len(books), "read_errors": read_errors,
        "books_each_site_changes_something_on": dict(fires.most_common()),
        "nodes_changed_in_total": dict(nodes.most_common()),
        "note": "_apply_cached_toc shares translate_book_toc's write-back loop "
                "and its reach is bounded by it; it is not run separately "
                "because it needs a cache file seeded from a paid pass.",
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False),
                            encoding="utf-8")


if __name__ == "__main__":
    main()
