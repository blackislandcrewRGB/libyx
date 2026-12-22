"""Write the whole corpus through one backend and say what happened.

The question this answers is **"does it write"**, not "is it better". The
comparison between the two backends is a separate measurement with its own
predictions (`docs/EPUB_BACKEND_CONTRACT.md` §1); running it before the writer
is known to produce a file for every book would only measure which books it
crashes on.

Deliberately **not** through `app.epub.epub_safe_write`: that wrapper carries
the compensations ebooklib needs (`ensure_toc_uids`, `_strip_proprietary_meta`,
`_fix_nav_path_separators` and the rest), and which of them a second backend
needs is exactly what the comparison is for. This calls the adapter's
`read_book` / `write_book` pair, which is the contract's surface.

Reports, per the proof standard:

  * how many of the corpus write at all, with one named reason per failure,
    grouped into classes;
  * `<package version>` in the source against the written file, naming any
    book whose version changed — reshipping an EPUB 2 as an EPUB 3 is one of
    the defects the replacement exists to stop reproducing;
  * whether the navigation documents the source carried are still there.

    LIBYX_CORPUS=... .venv/bin/python scripts/diag/backend_write.py \
        [--books N] [--jobs N] [--keep DIR]

`--keep` writes the outputs to a directory instead of a temporary one, so
epubcheck can be pointed at them afterwards.
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import re
import sys
import tempfile
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import corpus  # noqa: E402

TARGET = "Swedish"
_VERSION = re.compile(rb'<package[^>]*\bversion="([^"]*)"')
_OPF = re.compile(rb'full-path="([^"]+)"')


def package_version(path: Path) -> str:
    """`<package version>` read from the bytes, not from a parsed book.

    Read from the archive on purpose: asking a backend would measure the
    backend's opinion of the file, and the question is what the file says.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            match = _OPF.search(zf.read("META-INF/container.xml"))
            if not match:
                return ""
            found = _VERSION.search(zf.read(match.group(1).decode("utf-8", "replace")))
            return found.group(1).decode("utf-8", "replace") if found else ""
    except Exception:  # noqa: BLE001
        return ""


def navigation(path: Path) -> tuple[bool, bool]:
    try:
        with zipfile.ZipFile(path) as zf:
            names = [n.lower() for n in zf.namelist()]
        return (any(n.endswith(".ncx") for n in names),
                any(n.endswith(("nav.xhtml", "nav.html", "toc.xhtml")) for n in names))
    except Exception:  # noqa: BLE001
        return (False, False)


    from app.epub_backend import read_book, write_book
    if wrapper:
        # The production pair instead of the adapter's: `safe_read_epub` adds
        # the read repairs and `epub_safe_write` the write compensations, which
        # is the path a translation actually takes. It is the only way to ask
        # whether a backend can be used by the pipeline rather than by a probe.
        from app.epub import epub_safe_write, safe_read_epub

    path = Path(path_str)
    row: dict = {"book": path.name, "source_version": package_version(path)}
    holder = Path(keep) if keep else None
    with tempfile.TemporaryDirectory() as td:
        out = (holder / f"{path.stem}.epub") if holder else (Path(td) / "out.epub")
        try:
            book = safe_read_epub(path) if wrapper else read_book(path, ignore_ncx=True)
            row["toc_entries"] = len(book.toc)
            if wrapper:
                epub_safe_write(book, out, target_language=TARGET)
            else:
                write_book(book, out)
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {str(exc)[:100]}"
            # **The partial file goes.** The previous backend opened the
            # archive, wrote entries, and could then raise from its NCX writer
            # — leaving a zip on disk that is a valid archive and a fraction of
            # the book. Measured
            # on one 4 445-entry book: 13 entries, 63 KB, and every consumer
            # downstream treated it as this backend's output. A failed write
            # must leave nothing, or the next measurement silently compares
            # against a stump.
            if holder is not None:
                out.unlink(missing_ok=True)
            return row
        finally:
            close = getattr(locals().get("book", None), "close", None)
            if close:
                close()
        row["written_version"] = package_version(out)
        row["source_nav"] = navigation(path)
        row["written_nav"] = navigation(out)
        row["bytes"] = out.stat().st_size
        if holder is None:
            out.unlink(missing_ok=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--books", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--keep", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--wrapper", action="store_true",
                    help="go through `app.epub.safe_read_epub` and "
                         "`epub_safe_write` — the production pair, with every "
                         "repair and compensation — instead of the adapter's "
                         "raw read/write")
    args = ap.parse_args()

    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=True)
    books = corpus.epubs()
    picked = books[:args.books] if args.books else books
    jobs = [(str(p), str(args.keep) if args.keep else None,
             args.wrapper) for p in picked]
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(one, jobs, chunksize=4))
    elapsed = time.time() - started

    ok = [r for r in rows if "error" not in r]
    failed = [r for r in rows if "error" in r]
    classes = collections.Counter(r["error"].split(":")[0] for r in failed)
    version_moved = [r for r in ok
                     if r["source_version"] != r["written_version"]]
    nav_lost = [r for r in ok if any(
        s and not w for s, w in zip(r["source_nav"], r["written_nav"]))]

    result = {
        "_meta": {"corpus": len(books), "sample": len(picked),
                  "backend": "libyx", "wrapper": args.wrapper,
                  "jobs": args.jobs,
                  "seconds": round(elapsed, 1)},
        "wrote": len(ok), "failed": len(failed),
        "failure_classes": dict(classes),
        "failures": [{"book": r["book"], "error": r["error"]} for r in failed],
        "version_changed": [{"book": r["book"], "from": r["source_version"],
                             "to": r["written_version"]} for r in version_moved],
        "navigation_lost": [r["book"] for r in nav_lost],
        "source_versions": dict(collections.Counter(
            r["source_version"] for r in rows)),
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=0, ensure_ascii=False,
                                       sort_keys=True), encoding="utf-8")
    print(f"backend libyx{' (wrapper)' if args.wrapper else ''} · "
          f"books {len(picked)} of {len(books)} · "
          f"wrote {len(ok)} · failed {len(failed)} {dict(classes) or ''} · "
          f"version changed in {len(version_moved)} · "
          f"navigation lost in {len(nav_lost)} · "
          f"{elapsed:.0f} s on {args.jobs} processes")
    for r in failed[:20]:
        print(f"   {r['book'][:50]:52s} {r['error'][:80]}")


if __name__ == "__main__":
    main()
