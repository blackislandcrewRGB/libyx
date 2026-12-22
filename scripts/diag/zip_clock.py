"""Does a book's archive clock survive two writes of the same tree?

The written EPUB's per-entry `date_time` is in the header of every file Libyx
ships — `unzip -l` and Finder's archive preview both show it. Nothing reads it:
epubcheck, ebooklib and reading systems all ignore the archive clock. But it is
delivered bytes, and delivered bytes that differ between two runs of an
unchanged tree are a determinism defect whether or not anything reads them.

`zip_fingerprint` did not record the field, so the fingerprint could not see it
(D-645, and rule 3 of `docs/FINGERPRINT_INSTRUMENT_AUDIT.md`). This probe looks
at it directly: read each book, write it twice, and compare the two archives'
timestamps entry by entry.

Run it against a tree with the pin and against one without; the difference
between the two numbers is the size of what the pin fixed.

**Two gaps are measured, and the difference between them is the finding.** The
audit's 12-book probe wrote each book twice 1.2 s apart and reported 8 of 12,
which reads like a property of the books. It is not: DOS time stores seconds in
two-second units, so two writes differ exactly when they straddle a two-second
boundary. Back to back they mostly agree; a real before/after pair is two full
corpus runs minutes apart, and then every book differs. So this probe writes the
whole corpus, then writes it again, and reports both the immediate re-write and
the pass-to-pass comparison.

    LIBYX_CORPUS=... .venv/bin/python scripts/diag/zip_clock.py [--books N]
                                                                [--jobs N]

Exit status is 0 either way — this measures, it does not judge.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import corpus  # noqa: E402

TARGET = "Swedish"


class _FixedDT(datetime):
    """`dcterms:modified` pinned, exactly as `toc_fingerprint` pins it."""

    @classmethod
    def now(cls, tz=None):  # noqa: D102
        return datetime(2026, 1, 2, 3, 4, 5, tzinfo=tz)


def _stamps(path: Path) -> dict[str, tuple]:
    with zipfile.ZipFile(path) as zf:
        return {i.filename: i.date_time for i in zf.infolist()}


def _crcs(path: Path) -> dict[str, int]:
    with zipfile.ZipFile(path) as zf:
        return {i.filename: i.CRC for i in zf.infolist()}


def one(path_str: str) -> dict:
    """One book, written twice back to back. Returns the first write's stamps
    for the caller to compare against a later pass."""
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    from app import epub as appepub
    from app.epub import epub_safe_write, safe_read_epub

    # `dcterms:modified` is the OTHER clock in the file, and it is content
    # rather than header: left alone it changes `content.opf`'s bytes between
    # two writes and every CRC comparison here reports it. Measured before it
    # was pinned: 113 books moved a CRC on an immediate re-write and 1 000
    # between two passes — all of it this one field. The fingerprint pins it
    # the same way (`_FixedDT`), so pinning it here asks the question this
    # probe is actually for.
    appepub.datetime = _FixedDT

    path = Path(path_str)
    out: dict = {"book": path.name}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        try:
            a, b = tmp / "a.epub", tmp / "b.epub"
            epub_safe_write(safe_read_epub(path), a, target_language=TARGET)
            epub_safe_write(safe_read_epub(path), b, target_language=TARGET)
            sa, sb = _stamps(a), _stamps(b)
            ca, cb = _crcs(a), _crcs(b)
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
            return out
    out["entries"] = len(sa)
    out["names_differ"] = sorted(set(sa) ^ set(sb))
    shared = set(sa) & set(sb)
    out["clock_moved"] = sorted(n for n in shared if sa[n] != sb[n])
    out["crc_moved"] = sorted(n for n in shared if ca[n] != cb[n])
    out["distinct_stamps"] = len({v for v in sa.values()})
    out["stamps"] = {n: list(v) for n, v in sa.items()}
    out["crcs"] = ca
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--books", type=int, default=0,
                    help="how many books (default 0 = the whole corpus)")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    books = corpus.epubs()
    picked = books[:args.books] if args.books else books
    names = [str(p) for p in picked]
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        first = list(pool.map(one, names, chunksize=4))
    mid = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        second = list(pool.map(one, names, chunksize=4))
    elapsed = time.time() - started

    ok = [r for r in first if "error" not in r]
    later = {r["book"]: r for r in second if "error" not in r}
    immediate = [r for r in ok if r["clock_moved"]]
    crc = [r for r in ok if r["crc_moved"]]
    names_moved = [r for r in ok if r["names_differ"]]
    one_stamp = [r for r in ok if r["distinct_stamps"] == 1]

    across, across_crc = [], []
    for r in ok:
        other = later.get(r["book"])
        if other is None:
            continue
        shared = set(r["stamps"]) & set(other["stamps"])
        if any(r["stamps"][n] != other["stamps"][n] for n in shared):
            across.append(r["book"])
        if any(r["crcs"][n] != other["crcs"][n] for n in shared):
            across_crc.append(r["book"])

    result = {
        "_meta": {"corpus": len(books), "sample": len(picked),
                  "jobs": args.jobs, "seconds": round(elapsed, 1),
                  "pass_gap_seconds": round(mid - started, 1)},
        "wrote": len(ok),
        "failed": len(first) - len(ok),
        "immediate_rewrite_clock_moved_books": len(immediate),
        "pass_to_pass_clock_moved_books": len(across),
        "crc_moved_books_immediate": len(crc),
        "crc_moved_books_pass_to_pass": len(across_crc),
        "entry_names_moved_books": len(names_moved),
        "books_with_one_stamp_throughout": len(one_stamp),
        "pass_to_pass_clock_moved": sorted(across),
        "crc_moved": sorted({*(r["book"] for r in crc), *across_crc}),
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=0, ensure_ascii=False,
                                       sort_keys=True), encoding="utf-8")
    print(f"books {len(picked)} of {len(books)} · wrote {len(ok)} · "
          f"clock moved: {len(immediate)} on an immediate re-write, "
          f"{len(across)} between two passes {mid - started:.0f} s apart · "
          f"CRC moved {len(crc)}/{len(across_crc)} · "
          f"entry names moved {len(names_moved)} · "
          f"one stamp throughout {len(one_stamp)} · "
          f"{elapsed:.0f} s on {args.jobs} processes")


if __name__ == "__main__":
    main()
