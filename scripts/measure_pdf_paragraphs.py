#!/usr/bin/env python3
"""M2: does PDF paragraph reconstruction produce a book, or a book's lines?

The measurement §4.2 of docs/PDF_TRANSLATION_INVESTIGATION.md asks for. One `<p>`
per LINE instead of per paragraph costs roughly 5x the LLM calls and strips the
model of sentence context, and it is invisible in the output — the text is all
there, just cut in the wrong places. So it has to be counted, against a book
whose real paragraphing is known.

The gold standard is the same book as a genuine EPUB. Both sides are counted with
the pipeline's own block definition (`translator._find_paragraphs`), which is
what the payload is built from and therefore what gets billed.

    .venv/bin/python scripts/measure_pdf_paragraphs.py pairs.json

where pairs.json is `[[score, pdf_path, epub_path], ...]`. Build one with
--discover to match a PDF directory against an EPUB directory by filename.

What to read: `ratio`. 1.0 means the PDF produced as many blocks as the real
book. Much above 1 is the failure this measures — the book has been shredded.
Below 1 means paragraphs were run together, which costs less but loses breaks.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pdf_extract import extract_book  # noqa: E402
from app.epub_backend import documents

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def epub_blocks(path: Path) -> tuple[int, int]:
    """``(block count, word count)`` for a real EPUB, by the pipeline's own rule."""
    from lxml import etree

    from app.epub import safe_read_epub
    from app.translator import _find_paragraphs

    book = safe_read_epub(path)
    blocks = 0
    words = 0
    for item in documents(book):
        try:
            root = etree.fromstring(item.get_content(), etree.HTMLParser())
        except Exception:
            continue
        if root is None:
            continue
        found = _find_paragraphs(root)
        blocks += len(found)
        for element in found:
            words += len(_WORD_RE.findall(element.xpath("string()")))
    return blocks, words


def discover(pdf_root: Path, epub_roots: list[Path]) -> list[list]:
    """Match PDFs to EPUBs of the same book by filename word overlap."""
    def key(name: str) -> frozenset[str]:
        stem = re.sub(r"\.(pdf|epub)$", "", name.lower())
        return frozenset(w for w in re.sub(r"[^a-z0-9]+", " ", stem).split() if len(w) > 2)

    epubs: dict[frozenset[str], Path] = {}
    for root in epub_roots:
        for path in root.rglob("*.epub"):
            epubs.setdefault(key(path.name), path)

    pairs: list[list] = []
    for pdf in sorted(pdf_root.rglob("*.pdf")):
        pdf_key = key(pdf.name)
        if len(pdf_key) < 3:
            continue
        best, score = None, 0
        for epub_key, epub in epubs.items():
            if len(epub_key) < 3:
                continue
            overlap = len(pdf_key & epub_key)
            if overlap >= max(3, min(len(pdf_key), len(epub_key)) * 0.7) and overlap > score:
                best, score = epub, overlap
        if best is not None:
            pairs.append([score, str(pdf), str(best)])
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, nargs="?", help="JSON of [score, pdf, epub]")
    parser.add_argument("--discover", nargs="+", type=Path, metavar="DIR",
                        help="PDF_DIR EPUB_DIR [EPUB_DIR…] — build the pair list")
    parser.add_argument("--out", type=Path, help="write the pair list here (with --discover)")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")

    if args.discover:
        pairs = discover(args.discover[0], list(args.discover[1:]))
        target = args.out or Path("pairs.json")
        target.write_text(json.dumps(pairs, indent=1, ensure_ascii=False))
        print(f"Discovered {len(pairs)} pairs → {target}", file=sys.stderr)
        if not args.pairs:
            return 0

    if not args.pairs:
        parser.error("give a pairs file, or --discover PDF_DIR EPUB_DIR")
    pairs = json.loads(args.pairs.read_text())
    if args.limit:
        pairs = pairs[: args.limit]

    print(f"{'book':44s} {'pdf blk':>8s} {'epub blk':>9s} {'ratio':>6s} "
          f"{'ln/blk':>7s} {'1-line':>7s}  signals")
    print("-" * 104)

    rows = []
    for _, pdf_path, epub_path in pairs:
        pdf, epub = Path(pdf_path), Path(epub_path)
        try:
            book = extract_book(pdf)
        except Exception as exc:
            print(f"{pdf.name[:44]:44s} EXTRACT FAILED {type(exc).__name__}: {exc}"[:100])
            continue
        try:
            reference, ref_words = epub_blocks(epub)
        except Exception as exc:
            print(f"{pdf.name[:44]:44s} EPUB FAILED {type(exc).__name__}: {exc}"[:100])
            continue
        if not reference or not book.blocks:
            print(f"{pdf.name[:44]:44s} SKIP (empty side: pdf={len(book.blocks)} epub={reference})")
            continue

        paragraphs = [b for b in book.blocks if b.kind == "paragraph"]
        one_line = sum(1 for b in paragraphs if len(b.text) < 60)
        # Count the two sides in the SAME unit. A table is one `Block` here and
        # one `<td>` per cell in the delivered EPUB — and `epub_blocks` counts
        # the reference book's cells, because `_find_paragraphs` matches
        # `//x:td`. Counting the block would compare 1 against 144 on a book
        # with seven tables and read the difference as shredding.
        pdf_side = sum(max(sum(len(row) for row in b.cells), 1)
                       if b.kind == "table" else 1 for b in book.blocks)
        ratio = pdf_side / reference
        row = {
            "name": pdf.name, "pdf_blocks": pdf_side, "epub_blocks": reference,
            "ratio": round(ratio, 2), "lines_per_block": book.stats["lines_per_block"],
            "short_share": round(one_line / max(len(paragraphs), 1), 2),
            "signals": ",".join(book.typography.signals) or "NONE",
            "headings": book.stats["headings"], "furniture": book.stats["furniture_lines"],
        }
        rows.append(row)
        print(f"{pdf.name[:44]:44s} {row['pdf_blocks']:8d} {row['epub_blocks']:9d} "
              f"{row['ratio']:6.2f} {row['lines_per_block']:7.2f} {row['short_share']:7.2f}"
              f"  {row['signals']}")

    if not rows:
        return 1
    ratios = sorted(r["ratio"] for r in rows)
    print("-" * 104)
    print(f"\nn={len(rows)}   ratio: median {statistics.median(ratios):.2f}   "
          f"min {ratios[0]:.2f}   max {ratios[-1]:.2f}")
    print(f"  within ±25% of the real book: {sum(1 for r in ratios if 0.75 <= r <= 1.25)}/{len(rows)}")
    print(f"  shredded (>2x the real book): {sum(1 for r in ratios if r > 2)}/{len(rows)}")
    print(f"  run together (<0.5x):         {sum(1 for r in ratios if r < 0.5)}/{len(rows)}")
    worst = sorted(rows, key=lambda r: abs(r["ratio"] - 1), reverse=True)[:5]
    print("\n  furthest from the real book:")
    for row in worst:
        print(f"    ratio={row['ratio']:5.2f} ln/blk={row['lines_per_block']:5.2f} "
              f"[{row['signals']}] {row['name'][:52]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
