"""Where does each epubcheck finding come from: the publisher, ebooklib, or us?

**The replay feeds the replacement ebooklib's output.** A work directory's
`chapters/*.xhtml` were written by a translate run, and that run got its markup
from whichever backend it used — ebooklib, for every book translated before the
replacement existed. So replaying such a directory measures the replacement's
handling of ebooklib's rebuilt markup, not the replacement's own pipeline. This
probe removes that confound by going back to the source.

For every content document of every book it renders three things and compares:

  * **raw** — the bytes in the source archive, which is what the publisher
    shipped;
  * **ebooklib** — `item.get_content()` on the default backend, which is what a
    past translate run saved to disk;
  * **libyx** — `item.get_content()` on the replacement, which is what a fresh
    run would save.

A marker present in `libyx` and absent from `raw` is the replacement's doing. A
marker present in `ebooklib` and absent from both is ebooklib's. A marker in
`raw` is the publisher's. No model is called and nothing is written.

    .venv/bin/python scripts/diag/fresh_read_attribution.py [--jobs N]
        [--root DIR] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

_DOC = (".xhtml", ".html", ".htm")

#: What each epubcheck class looks like in the bytes. Deliberately literal:
#: a marker that needed parsing would be measuring a parser.
MARKERS = {
    "epub:prefix": re.compile(rb"epub:prefix\s*="),
    "<section>": re.compile(rb"<section[\s>]"),
    "bad id": re.compile(rb'\sid\s*=\s*"[^"]*[^A-Za-z0-9_:.\-"][^"]*"'),
    "fragment href": re.compile(rb'href\s*=\s*"[^"]*#'),
    "data-epyx-*": re.compile(rb"data-epyx-"),
    "epub:type": re.compile(rb"epub:type\s*="),
    "<u>": re.compile(rb"<u[\s>]"),
    "itemprop": re.compile(rb"itemprop\s*="),
    #: `element "head" incomplete; missing "title"` — an EPUB 2 content
    #: document must carry one. Measured as ABSENCE, so the column reads
    #: "documents whose head has no <title>".
    "head w/o title": re.compile(rb"<head[^>]*>(?:(?!<title)(?!</head>).)*</head>",
                                 re.S),
}


def raw_documents(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        return {n: zf.read(n) for n in zf.namelist()
                if n.lower().endswith(_DOC)}


def one(job: tuple[str, str]) -> dict:
    path_str, backend = job          # `backend` is a label now — one backend since D-671
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    from app.epub_backend import documents, read_book

    path = Path(path_str)
    row: dict = {"book": path.name, "backend": backend, "docs": 0,
                 "identical_to_raw": 0}
    row.update({f"m:{k}": 0 for k in MARKERS})
    try:
        book = read_book(path, ignore_ncx=True)
    except Exception as exc:  # noqa: BLE001
        row["error"] = type(exc).__name__
        return row
    raw = raw_documents(path)
    raw_by_tail = {Path(n).name: v for n, v in raw.items()}
    for item in documents(book):
        data = item.get_content()
        row["docs"] += 1
        tail = Path(item.get_name() or "").name
        if tail in raw_by_tail and raw_by_tail[tail] == data:
            row["identical_to_raw"] += 1
        for label, pattern in MARKERS.items():
            if pattern.search(data):
                row[f"m:{label}"] += 1
    close = getattr(book, "close", None)
    if close:
        close()
    return row


def raw_row(path: Path) -> dict:
    row: dict = {"book": path.name, "backend": "raw", "docs": 0,
                 "identical_to_raw": 0}
    row.update({f"m:{k}": 0 for k in MARKERS})
    try:
        docs = raw_documents(path)
    except Exception:  # noqa: BLE001
        row["error"] = "unreadable"
        return row
    for data in docs.values():
        row["docs"] += 1
        row["identical_to_raw"] += 1
        for label, pattern in MARKERS.items():
            if pattern.search(data):
                row[f"m:{label}"] += 1
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(
        Path.home() / "Library/Application Support/Libyx"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    books = [d / "source.epub" for d in sorted(root.iterdir())
             if (d / "source.epub").is_file() and (d / "meta.json").is_file()
             and any((d / "chapters").glob("*.xhtml"))]
    if not books:
        sys.exit(f"no replayable work directories under {root}")

    started = time.time()
    out: dict[str, list[dict]] = {}
    out["raw"] = [raw_row(b) for b in books]
    for backend in ("libyx",):
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            out[backend] = list(pool.map(
                one, [(str(b), backend) for b in books], chunksize=2))
    elapsed = time.time() - started

    print(f"_meta.sample: {len(books)} work-directory source books (named "
          f"sample, not the 1 003-book corpus), jobs={args.jobs}, "
          f"{elapsed:.0f}s\n")
    print(f"{'':10s} {'books':>6s} {'docs':>7s} {'=raw':>7s}  " +
          "  ".join(f"{k:>14s}" for k in MARKERS))
    for arm in ("raw", "libyx"):
        rows = [r for r in out[arm] if "error" not in r]
        line = (f"{arm:10s} {len(rows):6d} {sum(r['docs'] for r in rows):7d} "
                f"{sum(r['identical_to_raw'] for r in rows):7d}  ")
        line += "  ".join(
            f"{sum(r['m:' + k] for r in rows):6d}/"
            f"{sum(1 for r in rows if r['m:' + k]):<7d}"
            for k in MARKERS)
        print(line)
    print("\n(cells are documents/books carrying the marker)")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"meta": {"sample": len(books), "elapsed_s": round(elapsed, 1),
                      "jobs": args.jobs}, "arms": out}, indent=1),
            encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
