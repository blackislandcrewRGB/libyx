#!/usr/bin/env python3
"""Emit a marking sheet for one PDF: every block, its features, and a blank label.

Step 1 of docs/PDF_STRUCTURE_CLEANUP_INVESTIGATION.md §6. The census there could
not be trusted because two independent heuristics for "a heading that is not a
heading" each conflated the defect with legitimate typography, and nothing said
so until the strings were read. This produces the thing that settles it: a
hand-marked ground truth, against which today's extraction and any model can be
scored with the same ruler.

    python scripts/diag/structure_truth.py --pdf <file> --out work/truth-x.jsonl
    # …fill in "truth" by reading the "text" field, then:
    python scripts/diag/structure_score.py work/truth-*.jsonl

THE SHEET IS LOCAL, NEVER COMMITTED (D-610: no text from a real book, and no
paths out of one machine). It carries `text` so a human can mark it. The
committed artefact is the SCORE, and `structure_score.py --redact` writes a
copy with the prose replaced by its shape, should a case ever need pinning in a
test.

Labels, deliberately few — a taxonomy nobody can apply consistently measures the
marker, not the extractor:

    para      running prose
    heading   a chapter or section title
    verse     a line of poetry, or a line of dialogue set as its own block
    listitem  one item of a list
    caption   a picture or table caption
    front     title page, copyright, contents, running head — matter a reader
              does not read as prose
    junk      OCR debris that is not words
    scrambled words from two columns, or from a caption and the body, interleaved
              into one block. A class of its own because NOTHING downstream can
              repair it: the damage happened before blocks existed, so no
              relabelling and no model reading blocks can put the columns back.
              A book with many of these is one Libyx should decline, not clean.

Plus `continues_prev: true` when this block finishes a sentence the previous one
started — class S in the report, scored separately from the label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.pdf_extract import extract_book  # noqa: E402

LABELS = ("para", "heading", "verse", "listitem", "caption", "front",
          "junk", "scrambled")


def book_id(path: Path) -> str:
    """A stable name for the book that is not its title (D-610)."""
    return hashlib.sha1(path.read_bytes()[:1_000_000]).hexdigest()[:12]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pages", default="", help="e.g. 20-140; default whole book")
    ap.add_argument("--stride", type=int, default=1,
                    help="keep every Nth block — sample a long book without "
                         "marking all of it")
    args = ap.parse_args()

    pages = None
    if args.pages:
        lo, _, hi = args.pages.partition("-")
        pages = list(range(int(lo), int(hi) + 1))

    book = extract_book(args.pdf, page_numbers=pages, with_images=False)
    bid = book_id(args.pdf)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for i, b in enumerate(book.blocks):
            if i % args.stride:
                continue
            text = (b.text or "").strip()
            if not text:
                continue
            fh.write(json.dumps({
                "book": bid,
                "i": i,
                "page": b.page,
                "size": round(b.size, 2),
                "chars": len(text),
                "aside": bool(b.aside),
                "kind_now": b.kind,      # what the extractor says today
                "truth": "",             # ← fill this in, one of LABELS
                "continues_prev": None,  # ← true when it finishes the previous sentence
                "text": text,
            }, ensure_ascii=False) + "\n")
            kept += 1

    print(f"{args.out}: {kept} blocks from {bid} "
          f"({len(book.blocks)} extracted, stride {args.stride})")
    print(f"labels: {' '.join(LABELS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
