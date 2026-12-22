"""Which writing systems the corpus actually covers — and a gate that says no.

**Why this exists.** On 2026-09-09 the eight EPUB-backend switch criteria in
`docs/EPUB_BACKEND_CONTRACT.md` §6 were seven-of-eight met, on numbers like
"1 006 books / 0 differences" and "3 080 of 3 183 documents byte-identical".
Every one of those runs used a shelf holding **zero** non-Latin-script books
(`docs/NONLATIN_BACKEND_INVESTIGATION.md` §1). Nothing was measured wrong; the
measurements simply could not see what the shelf did not hold, and a reader had
no way to tell a corpus-wide number from an English one.

So a run can now state its own coverage, and `--require` turns the statement
into a stop.

    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/corpus_script_coverage.py
    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/corpus_script_coverage.py --require

`--require` exits 1 when any of `corpus.REQUIRED_SYSTEMS` has no book, naming
the ones missing. Put it in front of a backend measurement whose result will be
read as a statement about the library rather than about English.

Read-only: books are opened, never written. The per-book result is cached, so
the first run over a thousand books costs a minute and later ones cost nothing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import corpus  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require", action="store_true",
                    help="exit 1 if a required writing system has no book")
    ap.add_argument("--quiet", action="store_true",
                    help="print only the verdict")
    args = ap.parse_args()

    census = corpus.script_census()
    total = sum(n for s, n in census.items() if s != "latin-vi")

    if not args.quiet:
        print(f"corpus: {total} books under LIBYX_CORPUS\n")
        width = max((len(s) for s in census), default=8)
        for system, n in sorted(census.items(), key=lambda kv: -kv[1]):
            mark = "  <- required" if system in corpus.REQUIRED_SYSTEMS else ""
            print(f"  {system:{width}}  {n:5}  {100 * n / total:5.1f}%{mark}")

        bad = corpus.mislabelled()
        print(f"\nmislabelled dc:language: {len(bad)}")
        for name, tag, actual in bad:
            print(f"  claims {tag!r}, text is {actual}: {name[:58]}")

    missing = corpus.missing_systems()
    print()
    if missing:
        print("MISSING: " + ", ".join(missing))
        print("This corpus cannot support a claim about those writing systems. "
              "Any number a backend measurement produces on it is a statement "
              "about the systems listed above and nothing else.")
    else:
        print("OK — every required writing system has at least one book.")

    return 1 if (missing and args.require) else 0


if __name__ == "__main__":
    raise SystemExit(main())
