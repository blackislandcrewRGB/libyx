#!/usr/bin/env python3
"""How much longer is the translation than the source — and does it still fit?

Two questions, one pass over the real work dir. Both are asked of finished
translations Libyx itself produced, block by block, using the pipeline's own
block definition (`translator._find_paragraphs`) so the unit measured is the
unit that gets billed and rendered.

**E — expansion.** `docs/PDF_TRANSLATION_INVESTIGATION.md` §5 rejects a
PDF-preserving output partly on "translated text expands (Swedish ~10-15%
longer than English)". That number is a citation, not a measurement, and it is
the load-bearing half of the rejection. This measures it.

**F — fit.** Expansion alone does not say whether anything breaks. What breaks
a layout-preserving PDF is a paragraph needing one more LINE than the box it
was printed in. Set the source at C characters per line: it occupies
N = ceil(len(source)/C) lines, so the overlay has exactly N*C characters of
room. Ask whether the translation fits. C is swept rather than assumed, because
no two books are set to the same measure (§15.2: there are no constants).

    .venv/bin/python scripts/measure_translation_expansion.py

Reads the work dir (`app.paths.work_dir`, or --work-dir). Only books that have
BOTH `source.epub` and `chapters/` are measured, and only chapters whose two
sides yield the same block count — an unequal count means the alignment is
unknown, and a guessed alignment would compare unrelated paragraphs.

What to read: the `p50` row of the ratio table, and the `overflow %` column at
whatever measure the books in question are set to. See
`docs/PDF_OUTPUT_INVESTIGATION.md` §4-§5 for the run this script produced.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import math
import statistics
import sys
import warnings
from pathlib import Path
from app.epub_backend import read_book, documents

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# A book whose source EPUB is malformed is a fact about that book, not about
# this measurement — ebooklib and lxml both narrate on stderr and would bury
# the table under a few hundred lines of it.
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

# Below this a ratio is noise: a two-word heading that gains one character
# reads as +25% growth and would drag the distribution around.
_MIN_SOURCE_CHARS = 40

# The measures swept in the fit table, in characters per line. A trade paperback
# sets 60-70; a two-column journal page sets closer to 40.
_MEASURES = (40, 50, 60, 65, 70, 80, 90)


def _blocks(data: bytes) -> list[str]:
    """The pipeline's own blocks, as plain text, in document order."""
    from app.translator import _find_paragraphs, _parse_xhtml

    try:
        root = _parse_xhtml(data)
    except Exception:
        return []
    return [" ".join("".join(el.itertext()).split())
            for el in _find_paragraphs(root)]


def _pairs(work_dir: Path) -> tuple[list[tuple[int, int]], list[tuple], dict]:
    """`(source_len, translated_len)` for every aligned block in every book."""


    from app.storage import safe_id

    pairs: list[tuple[int, int]] = []
    per_book: list[tuple] = []
    counts = {"books": 0, "chapters_aligned": 0, "chapters_mismatched": 0,
              "unreadable": 0}

    for folder in sorted(p for p in work_dir.iterdir() if p.is_dir()):
        meta_file = folder / "meta.json"
        source = folder / "source.epub"
        chapters = folder / "chapters"
        if not (meta_file.exists() and source.exists() and chapters.is_dir()):
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        target = (meta.get("target_language") or "").strip()
        if not target:
            continue
        try:
            # ebooklib narrates on stderr for every EPUB2 book it opens.
            with contextlib.redirect_stderr(io.StringIO()):
                book = read_book(source, ignore_ncx=True)
        except Exception:
            counts["unreadable"] += 1
            continue

        book_ratios: list[float] = []
        for item in documents(book):
            translated = chapters / f"{safe_id(item.get_id())}.xhtml"
            if not translated.exists():
                continue
            left = _blocks(item.get_content())
            right = _blocks(translated.read_bytes())
            if not left or len(left) != len(right):
                counts["chapters_mismatched"] += 1
                continue
            counts["chapters_aligned"] += 1
            for src, tgt in zip(left, right):
                if len(src) < _MIN_SOURCE_CHARS or not tgt:
                    continue
                pairs.append((len(src), len(tgt)))
                book_ratios.append(len(tgt) / len(src))
        if book_ratios:
            counts["books"] += 1
            per_book.append((folder.name, target, len(book_ratios),
                             statistics.median(book_ratios),
                             sum(book_ratios) / len(book_ratios)))
    return pairs, per_book, counts


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default=None,
                        help="Defaults to app.paths.work_dir().")
    parser.add_argument("--per-book", action="store_true",
                        help="Also print one line per book.")
    args = parser.parse_args()

    if args.work_dir:
        work_dir = Path(args.work_dir).expanduser()
    else:
        from app.paths import work_dir as resolve_work_dir
        work_dir = resolve_work_dir()
    if not work_dir.is_dir():
        sys.exit(f"no work dir at {work_dir}")

    pairs, per_book, counts = _pairs(work_dir)
    if not pairs:
        sys.exit(f"no aligned translations under {work_dir}")

    ratios = [tgt / src for src, tgt in pairs]
    total_src = sum(src for src, _ in pairs)
    total_tgt = sum(tgt for _, tgt in pairs)

    print(f"work dir: {work_dir}")
    print(f"books {counts['books']}  chapters aligned {counts['chapters_aligned']}"
          f"  block-count mismatch {counts['chapters_mismatched']}"
          f"  unreadable source {counts['unreadable']}")
    print(f"block pairs compared: {len(pairs)}")
    print()

    print("E — translated/source characters, per block")
    for pct in (5, 10, 25, 50, 75, 90, 95, 99):
        print(f"    p{pct:<3} {_percentile(ratios, pct):.3f}")
    print(f"    mean {sum(ratios) / len(ratios):.3f}")
    print(f"    whole corpus, characters: {total_tgt / total_src:.4f}")
    print()
    for threshold in (1.00, 1.05, 1.10, 1.20, 1.50):
        grown = sum(1 for r in ratios if r > threshold)
        print(f"    blocks growing >{(threshold - 1) * 100:>2.0f}%: "
              f"{grown:>6}  ({100 * grown / len(ratios):.1f}%)")
    print()

    print("F — does the translation still fit the lines the source occupied?")
    print(f"    {'chars/line':>10} {'overflows':>10} {'overflow %':>11}"
          f" {'2+ extra lines':>15}")
    for measure in _MEASURES:
        over = big = 0
        for src, tgt in pairs:
            room = math.ceil(src / measure) * measure
            if tgt > room:
                over += 1
                if tgt > room + measure:
                    big += 1
        print(f"    {measure:>10} {over:>10} {100 * over / len(pairs):>10.1f}%"
              f" {100 * big / len(pairs):>14.1f}%")
    print()

    # Longer paragraphs carry proportionally less slack — the half-empty last
    # line is the only give there is, and it is shared over more text.
    measure = 65
    buckets: dict[int, list[int]] = {}
    for src, tgt in pairs:
        lines = math.ceil(src / measure)
        key = 1 if lines == 1 else 2 if lines == 2 else \
            3 if lines <= 4 else 5 if lines <= 8 else 9
        row = buckets.setdefault(key, [0, 0])
        row[0] += 1
        if tgt > lines * measure:
            row[1] += 1
    names = {1: "1 line", 2: "2 lines", 3: "3-4 lines",
             5: "5-8 lines", 9: "9+ lines"}
    print(f"    overflow by paragraph length, at {measure} chars/line:")
    for key in sorted(buckets):
        total, over = buckets[key]
        print(f"      {names[key]:<10} n={total:<6} {100 * over / total:>5.1f}%")

    if args.per_book:
        print()
        print("per book (median ratio, ascending):")
        for name, target, n, median, mean in sorted(per_book, key=lambda r: r[3]):
            print(f"    {name}  {target:<12} n={n:<6}"
                  f" median={median:.3f} mean={mean:.3f}")


if __name__ == "__main__":
    main()
