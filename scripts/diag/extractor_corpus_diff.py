"""What did a change to the extractor do to every book in the library?

One JSON line per EPUB: leaf count, characters the batch extractor sends, a
hash of the exact marker payload, how many leaves sit inside another leaf (the
double-send the leaf rule exists to prevent), how many characters stay
stranded, and how many block elements the realtime selector finds. Run it
twice — once with `--repo` pointing at a checkout of the baseline commit, once
at the working tree — and diff the two files: how many books are IDENTICAL is
the number, then which gained text and which lost any.

    python3 scripts/diag/extractor_corpus_diff.py <dir> --repo <checkout> > out.jsonl
    python3 scripts/diag/extractor_corpus_diff.py --compare before.jsonl after.jsonl

READ-ONLY. Opens EPUBs, writes nothing but stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def _scan(directory: Path, limit: int) -> int:
    from lxml import etree  # noqa: F401  (import check before the app)

    from app.batch_marker import extract_chapter_markers
    from app.epub import _read_spine_documents
    from app.translator import _find_paragraphs, _parse_xhtml

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from stranded_text_census import _body_text_chars, stranded_passages

    books = sorted(directory.rglob("*.epub"))
    if limit:
        books = books[:limit]
    for epub in books:
        try:
            docs, *_ = _read_spine_documents(epub)
        except Exception:
            print(json.dumps({"book": epub.name, "error": "unreadable"}))
            continue
        h = hashlib.sha256()
        leaves = chars = nested = stranded = total = rt_blocks = 0
        for _cid, _name, content in docs:
            try:
                elements, marked, root = extract_chapter_markers(content)
            except Exception:
                continue
            if root is None:
                continue
            h.update(marked.encode("utf-8"))
            leaves += len(elements)
            chars += sum(len("".join(el.itertext())) for el in elements)
            ids = {id(el) for el in elements}
            nested += sum(
                1 for el in elements
                if any(id(a) in ids for a in el.iterancestors())
            )
            stranded += sum(len("".join(p.split())) for p in stranded_passages(content))
            total += _body_text_chars(root)
            rt_root = _parse_xhtml(content)
            if rt_root is not None:
                rt_blocks += len(_find_paragraphs(rt_root))
        print(json.dumps({
            "book": epub.name, "leaves": leaves, "chars": chars,
            "payload": h.hexdigest()[:16], "nested": nested,
            "stranded": stranded, "total": total, "rt_blocks": rt_blocks,
        }, ensure_ascii=False))
    return 0


def _compare(before: Path, after: Path) -> int:
    def load(p: Path) -> dict:
        out = {}
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["book"]] = r
        return out

    a, b = load(before), load(after)
    identical = gained = lost = 0
    changed = []
    for book, ra in a.items():
        rb = b.get(book)
        if rb is None or "error" in ra or "error" in rb:
            continue
        if ra["payload"] == rb["payload"]:
            identical += 1
            continue
        d = rb["chars"] - ra["chars"]
        if d > 0:
            gained += 1
        elif d < 0:
            lost += 1
        changed.append((d, book, ra, rb))
    print(f"books compared : {identical + len(changed)}")
    print(f"identical      : {identical}")
    print(f"gained text    : {gained}")
    print(f"lost text      : {lost}")
    nested_after = sum(1 for _d, _b, _ra, rb in changed if rb["nested"])
    print(f"nested leaves after, among changed: {nested_after}")
    rt_disagree = sum(1 for _d, _b, _ra, rb in changed if rb["leaves"] != rb["rt_blocks"])
    print(f"changed books where batch leaves != realtime blocks: {rt_disagree}")
    changed.sort(key=lambda t: -abs(t[0]))
    for d, book, ra, rb in changed[:25]:
        print(f"  {d:+9d} chars  leaves {ra['leaves']:5d}->{rb['leaves']:5d}  "
              f"stranded {ra['stranded']:7d}->{rb['stranded']:7d}  {book}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", nargs="?")
    ap.add_argument("--repo", help="checkout whose app/ to import (default: this one)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = ap.parse_args()
    if args.compare:
        return _compare(Path(args.compare[0]), Path(args.compare[1]))
    if not args.directory:
        ap.error("give a directory or --compare")
    repo = Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    return _scan(Path(args.directory), args.limit)


if __name__ == "__main__":
    sys.exit(main())
