"""The cheapest books in the corpus that still exercise the hard TOC shapes.

Criterion 5 needs a real translation through the replacement on a book whose
navigation is structurally difficult — deep nesting, or an EPUB 3 nav document
with many entries. The obvious candidates are the biggest books in the library,
which is exactly backwards: the model bill scales with the prose and the
navigation does not. A 30 000-word book with a three-level TOC proves the same
thing as a 200 000-word one and costs a seventh as much.

**It ranks by MARKUP, not by prose, and that distinction is the whole
measurement.** The pipeline sends a chapter's XHTML, so the bill tracks the
bytes of markup and not the words in it. Measured on two real books: Tell
Nobody is 1.28 MB of markup for 1.06 MB of text (ratio 1.2), and Object
Describer is **12.7 MB of markup for 0.46 MB of text (ratio 27.5)** — a
fixed-layout picture book, where almost everything sent is positioning. That
is why it is the expensive one despite having a *third* of Tell Nobody's prose,
and why ranking by word count would have recommended it.

So this ranks by **markup characters**, ascending, within each shape:

  * `deep`   — TOC nesting depth >= 3
  * `epub3`  — a nav document (EPUB 3) with >= 40 entries

Read-only: it opens each book with the adapter and counts. Nothing is written
and no model is called.

    LIBYX_CORPUS=... .venv/bin/python scripts/diag/cheapest_hard_books.py \
        [--backend libyx] [--top N] [--jobs N]
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import corpus  # noqa: E402

#: Below this the book is a pamphlet and proves nothing about a long run.
MIN_CHARS = 20_000

#: Ratio above which a book is markup-heavy — a fixed-layout or
#: heavily-illustrated title whose bill has little to do with its prose.
FAT_MARKUP = 3.0


def _depth(entries, level: int = 1) -> int:
    deepest = level
    for entry in entries or ():
        children = getattr(entry, "children", None)
        if children:
            deepest = max(deepest, _depth(children, level + 1))
    return deepest


def _leaves(entries) -> int:
    total = 0
    for entry in entries or ():
        children = getattr(entry, "children", None)
        total += 1 if not children else _leaves(children) + 1
    return total


def _one(path_str: str) -> dict | None:
    warnings.filterwarnings("ignore")
    from app.epub_backend import documents, is_nav, read_book
    from app.translator import _parse_xhtml

    path = Path(path_str)
    try:
        book = read_book(path, ignore_ncx=True)
    except Exception:  # noqa: BLE001 — a book we cannot open is not a candidate
        return None

    chars = markup = 0
    for item in documents(book):
        if is_nav(item):
            continue
        content = item.get_content()
        markup += len(content)
        try:
            root = _parse_xhtml(content)
        except Exception:  # noqa: BLE001
            continue
        if root is None:      # a document the parser could make nothing of
            continue
        chars += len("".join(root.itertext()))

    try:
        with zipfile.ZipFile(path) as zf:
            size = sum(i.file_size for i in zf.infolist())
    except Exception:  # noqa: BLE001
        size = 0

    return {
        "path": str(path),
        "name": path.name,
        "chars": chars,
        "markup": markup,
        "ratio": round(markup / max(chars, 1), 1),
        "mb": round(size / 1_048_576, 1),
        "version": getattr(book, "version", "") or "?",
        "depth": _depth(book.toc),
        "entries": _leaves(book.toc),
        "has_nav": any(is_nav(i) for i in book.get_items()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--books", type=int, default=0)
    args = ap.parse_args()

    books = [str(p) for p in corpus.epubs()]
    if args.books:
        books = books[: args.books]

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(_one, books, chunksize=8):
            if row and row["chars"] >= MIN_CHARS:
                rows.append(row)

    print(f"opened {len(rows)} of {len(books)} books "
          f"(backend={args.backend}, floor {MIN_CHARS:,} chars)\n")

    def show(title: str, keep, note: str) -> None:
        picks = sorted((r for r in rows if keep(r)), key=lambda r: r["markup"])
        print(f"── {title} — {len(picks)} match, cheapest {args.top}")
        print(f"   {note}")
        print(f"   {'markup':>10}  {'text':>9}  {'x':>5}  {'ver':>4}  "
              f"{'depth':>5}  {'entries':>7}  name")
        for r in picks[: args.top]:
            fat = " ← markup-heavy" if r["ratio"] >= FAT_MARKUP else ""
            print(f"   {r['markup']:>10,}  {r['chars']:>9,}  {r['ratio']:>5}  "
                  f"{r['version']:>4}  {r['depth']:>5}  {r['entries']:>7}  "
                  f"{r['name'][:46]}{fat}")
        print()

    show("deep TOC (nesting >= 3)", lambda r: r["depth"] >= 3,
         "what a large illustrated cookbook was going to test, without its images")
    show("EPUB 3 nav, >= 40 entries",
         lambda r: r["has_nav"] and r["version"].startswith("3")
         and r["entries"] >= 40,
         "what a long interview collection was going to test")
    show("both at once", lambda r: r["depth"] >= 3 and r["has_nav"]
         and r["version"].startswith("3") and r["entries"] >= 40,
         "one book instead of two, if the library has one")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
