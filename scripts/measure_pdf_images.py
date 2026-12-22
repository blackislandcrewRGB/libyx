#!/usr/bin/env python3
"""M-I: what do the picture rules keep, and what do they throw away?

The gate for `app/pdf_extract.read_page_images`, in the same spirit as
`measure_pdf_paragraphs.py` (M2) and `measure_pdf_classification.py`. Run it
before and after any change to the image rules.

    .venv/bin/python scripts/measure_pdf_images.py ~/Downloads/Ebooks\\ PDFs/*.pdf

What to read, in order of how much it matters:

  * **discard reasons.** `sliced illustration` and `it IS the page` are the two
    rules that were measured into existence; if a new reason starts dominating,
    the rules are meeting a kind of book they were not calibrated on.
  * **not a JPEG.** The cost of refusing to depend on Pillow: 118 of 1442
    pictures across the 55-book corpus, on 18 books Libyx would happily
    translate. Read that number with its composition, not on its own — 90 of the
    118 are **JBIG2**, which Pillow cannot decode either, so adding the
    dependency would recover roughly a sixth of what this line reports. It is
    the FlateDecode and CMYK counts that Pillow would actually buy.
  * **kept per book.** Zero on a plain novel is correct, not a failure — 26 of
    50 corpus books have no body illustrations at all (§16.3).

The thresholds are in `app/pdf_extract.py`. Two of them sit in genuinely empty
gaps in the corpus (cluster size: 2 against 44; page share: 40% against 90%) and
one does not (the small end is a smooth continuum), which is why that one's
casualties are printed individually below.
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pdf_extract import extract_book  # noqa: E402

# Strip the "p12 300x200pt: " prefix and the varying numbers, so reasons group.
_WHERE_RE = re.compile(r"^p\d+ [\d.]+x[\d.]+pt: ")
_NUM_RE = re.compile(r"\d+(\.\d+)?%")
_TILE_RE = re.compile(r"one of \d+ tiles")


def _reason(detail: str) -> str:
    text = _WHERE_RE.sub("", detail)
    text = _NUM_RE.sub("N%", text)
    return _TILE_RE.sub("one of N tiles", text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="+", type=Path)
    parser.add_argument("--pages", type=int, default=0,
                        help="sample only the first N pages (faster, rougher)")
    parser.add_argument("--verbose-small", action="store_true",
                        help="list every picture dropped as decoration")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")

    page_numbers = list(range(args.pages)) if args.pages else None
    reasons: Counter[str] = Counter()
    small: list[str] = []
    total_kept = total_dropped = total_bytes = 0
    books_with = books_without = 0

    print(f"{'book':<46} {'kept':>5} {'dropped':>8} {'KB':>8}")
    print("-" * 72)
    for path in args.pdfs:
        try:
            book = extract_book(path, page_numbers=page_numbers)
        except Exception as exc:
            print(f"{path.name[:46]:<46} FAILED {type(exc).__name__}: {exc}"[:100])
            continue
        kept, dropped = len(book.images), len(book.discarded_images)
        size = book.stats.get("image_bytes", 0)
        total_kept += kept
        total_dropped += dropped
        total_bytes += size
        books_with += bool(kept)
        books_without += not kept
        for detail in book.discarded_images:
            reasons[_reason(detail)] += 1
            if "decoration" in detail:
                small.append(f"{path.name[:28]:<30} {detail}")
        print(f"{path.name[:46]:<46} {kept:>5} {dropped:>8} {size / 1024:>8.0f}")

    print("-" * 72)
    print(f"{'total':<46} {total_kept:>5} {total_dropped:>8} {total_bytes / 1024:>8.0f}")
    print(f"\nbooks carrying pictures: {books_with}   without: {books_without}")

    print("\nwhy pictures were discarded:")
    for reason, count in reasons.most_common():
        share = 100 * count / max(total_dropped, 1)
        print(f"  {count:>5} ({share:>5.1f}%)  {reason}")

    not_jpeg = sum(c for r, c in reasons.items() if r.startswith("not a JPEG"))
    cmyk = sum(c for r, c in reasons.items() if "CMYK" in r)
    print(f"\nthe price of not depending on Pillow: {not_jpeg + cmyk} picture(s) "
          f"({not_jpeg} non-JPEG, {cmyk} CMYK) out of "
          f"{total_kept + total_dropped} found")

    if args.verbose_small and small:
        print(f"\nthe judgement call — {len(small)} dropped as decoration:")
        for line in small[:60]:
            print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
