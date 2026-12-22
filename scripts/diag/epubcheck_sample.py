"""What epubcheck says about what Libyx writes, per book and per code.

Zero-diff stops being the gate the moment two EPUB backends are compared: the
replacement is *supposed* to produce different bytes (D-644, §9 Q1). What
cannot get worse is validity, so this is the instrument for that half — it
writes a deterministic sample of the corpus through `epub_safe_write` and
records epubcheck's message ids per book.

Compare two runs with `--baseline`: a code whose count rises for any book is a
regression, and a code that disappears is an improvement worth naming. Counting
per code and per book, not in total, is deliberate — a total hides one book
gaining three errors while another loses three.

    LIBYX_CORPUS=... .venv/bin/python scripts/diag/epubcheck_sample.py \
        --books 30 --out before.json
    ... --books 30 --out after.json --baseline before.json

Needs `epubcheck` on PATH (`brew install epubcheck`). Exit status is 1 only
when a comparison finds a code that rose.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import corpus  # noqa: E402

TARGET = "Swedish"
#: How many baselines to keep before the run says so. Never automatic — the
#: same policy as D-641, on a different shelf and for the same reason: losing
#: an artefact between the run that made it and the question that needed it is
#: the failure this directory exists to prevent.
KEEP_TOTAL = 8
#: `ERROR(RSC-005): file.epub/OEBPS/x.xhtml(3,7): message`
_MESSAGE = re.compile(r"^(ERROR|WARNING|FATAL)\(([A-Z]+-\d+)\)")


def retained_dir() -> Path:
    """Where a baseline is kept so the comparison step need not re-run it.

    **Its own shelf, not `.fingerprints/` (D-650).** The obvious place was the
    fingerprint directory, and it is the wrong one: `toc_fingerprint.py
    --prune` cuts that directory to a total cap oldest-first, so a 19-minute
    full-corpus baseline could be deleted by the same batch that produced it.
    A retention policy that can eat the thing it is retaining is not one.
    """
    override = os.environ.get("LIBYX_EPUBCHECK", "").strip()
    out = Path(override).expanduser() if override else REPO / ".epubcheck"
    out.mkdir(parents=True, exist_ok=True)
    return out


def retention_pressure(where: Path, keep_total: int = KEEP_TOTAL) -> str:
    """One line at the END of a run, when the shelf is over the cap."""
    files = sorted(where.glob("*.json"))
    if len(files) <= keep_total:
        return ""
    mb = sum(f.stat().st_size for f in files) / 1e6
    return (f"  retention: {len(files)} baselines / {mb:.0f} MB in "
            f"{where.name}/ — over the cap of {keep_total}. Nothing is deleted "
            f"automatically; remove the spent ones by hand.")


def head_sha() -> str:
    proc = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=12", "HEAD"],
                          capture_output=True, text=True, encoding="utf-8")
    return proc.stdout.strip() or "nogit"


def _codes(proc: subprocess.CompletedProcess) -> dict:
    codes: Counter = Counter()
    for line in (proc.stderr + proc.stdout).splitlines():
        m = _MESSAGE.match(line.strip())
        if m:
            codes[f"{m.group(1)}:{m.group(2)}"] += 1
    return dict(sorted(codes.items()))


def existing(path_str: str) -> dict:
    """Check a file that is already on disk, instead of writing one.

    `--dir` mode. It exists so the same instrument can measure output a
    *backend* produced (`scripts/diag/backend_write.py --keep`) rather than
    output this script produced — the comparison step needs both arms measured
    by one tool, and a second epubcheck runner would be a second set of
    parsing bugs.
    """
    path = Path(path_str)
    proc = subprocess.run(["epubcheck", "-q", str(path)],
                          capture_output=True, text=True)
    return {"book": path.name, "codes": _codes(proc)}


def one(path_str: str) -> dict:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    from app.epub import epub_safe_write, safe_read_epub

    path = Path(path_str)
    row: dict = {"book": path.name}
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.epub"
        try:
            epub_safe_write(safe_read_epub(path), out, target_language=TARGET)
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
            return row
        proc = subprocess.run(["epubcheck", "-q", str(out)],
                              capture_output=True, text=True)
    codes: Counter = Counter()
    for line in (proc.stderr + proc.stdout).splitlines():
        m = _MESSAGE.match(line.strip())
        if m:
            codes[f"{m.group(1)}:{m.group(2)}"] += 1
    row["codes"] = dict(sorted(codes.items()))
    return row


def compare(before: dict, after: dict) -> tuple[list[str], list[str]]:
    """(regressions, improvements), each a human line."""
    up, down = [], []
    b, a = before["books"], after["books"]
    for name in sorted(set(b) | set(a)):
        bc = Counter((b.get(name) or {}).get("codes") or {})
        ac = Counter((a.get(name) or {}).get("codes") or {})
        for code in sorted(set(bc) | set(ac)):
            if ac[code] > bc[code]:
                up.append(f"{name}: {code} {bc[code]} → {ac[code]}")
            elif ac[code] < bc[code]:
                down.append(f"{name}: {code} {bc[code]} → {ac[code]}")
    return up, down


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--books", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 4))
    ap.add_argument("--out", type=Path,
                    help="where to write the baseline; defaults to a retained "
                         "path named for HEAD and --label")
    ap.add_argument("--label", default="epubcheck",
                    help="what this run IS — `ebooklib`, `libyx`, `sources`")
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--sources", action="store_true",
                    help="check the corpus's own files, unmodified — the "
                         "attribution arm: an error the source already has is "
                         "the book's, not Libyx's")
    ap.add_argument("--dir", type=Path,
                    help="check the .epub files already in this directory "
                         "instead of writing the corpus through the pipeline")
    args = ap.parse_args()

    if args.dir:
        books = sorted(args.dir.glob("*.epub"))
        worker = existing
    elif args.sources:
        books = corpus.epubs()
        worker = existing
    else:
        books = corpus.epubs()
        worker = one
    step = max(1, len(books) // args.books)
    picked = books[::step][:args.books]
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(worker, [str(p) for p in picked], chunksize=1))
    elapsed = time.time() - started

    result = {"_meta": {"corpus": len(books), "sample": len(picked),
                        "jobs": args.jobs, "seconds": round(elapsed, 1),
                        "source": str(args.dir) if args.dir else "pipeline"},
              "books": {r["book"]: r for r in rows}}
    total = Counter()
    for r in rows:
        total.update(r.get("codes") or {})
    result["_meta"]["totals"] = dict(sorted(total.items()))
    result["_meta"]["failed_to_write"] = sorted(
        r["book"] for r in rows if "error" in r)
    if args.out is None:
        args.out = retained_dir() / f"{head_sha()}_{args.label}.json"
    args.out.write_text(json.dumps(result, indent=0, ensure_ascii=False,
                                   sort_keys=True), encoding="utf-8")
    print(f"  out {args.out}")
    pressure = retention_pressure(retained_dir())
    if pressure:
        print(pressure, file=sys.stderr)
    print(f"books {len(picked)} · wrote {len(rows) - len(result['_meta']['failed_to_write'])} · "
          f"codes {dict(total) or '{}'} · {elapsed:.0f} s on {args.jobs} processes")

    if args.baseline:
        up, down = compare(json.loads(args.baseline.read_text()), result)
        for line in down:
            print(f"  improved  {line}")
        for line in up:
            print(f"  REGRESSED {line}")
        print(f"  {len(up)} regressions, {len(down)} improvements")
        raise SystemExit(1 if up else 0)


if __name__ == "__main__":
    main()
