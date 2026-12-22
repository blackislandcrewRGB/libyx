"""Snapshot what `extract_book` makes of a PDF corpus, for a before/after diff.

The PDF variant of the corpus-baseline method: run it once from a tree at
HEAD (`git archive HEAD app cli | tar -x -C BASE`, then `PYTHONPATH=BASE`) and
once from the working tree, then `--diff` the two. The load-bearing number is
the WORD MULTISET per book — blocks may split or merge, words may not change.

    python scripts/diag/pdf_corpus_snapshot.py OUT.json PDF_DIR [--shard i/n]
    python scripts/diag/pdf_corpus_snapshot.py --diff BEFORE.json AFTER.json

Book-mode flags only. Per book: blocks, inset blocks, and the word counts
(kept in the JSON, which lives in the scratchpad — never in the repo).
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from collections import Counter
from pathlib import Path


def snapshot(out: Path, pdf_dir: Path, shard: tuple[int, int]) -> None:
    from app.pdf_extract import extract_book

    i, n = shard
    pdfs = sorted(pdf_dir.rglob("*.pdf"))
    result = {}
    for k, pdf in enumerate(pdfs):
        if k % n != i:
            continue
        try:
            book = extract_book(pdf, with_images=False)
        except Exception as exc:  # noqa: BLE001
            result[str(k)] = {"error": type(exc).__name__}
            continue
        result[str(k)] = {
            "blocks": len(book.blocks),
            "inset": sum(1 for b in book.blocks if b.inset),
            "words": Counter(w for b in book.blocks for w in b.text.split()),
        }
        print(f"{k}", flush=True)
    out.write_text(json.dumps(result))


def diff(before: Path, after: Path) -> None:
    a, b = json.loads(before.read_text()), json.loads(after.read_text())
    same_words = changed_blocks = 0
    for key in sorted(a, key=int):
        x, y = a[key], b.get(key, {})
        if "error" in x or "error" in y:
            print(f"book {key}: error {x.get('error')} / {y.get('error')}")
            continue
        lost = Counter(x["words"]) - Counter(y["words"])
        gained = Counter(y["words"]) - Counter(x["words"])
        same_words += not lost and not gained
        if x["blocks"] != y["blocks"] or x["inset"] != y["inset"] or lost or gained:
            changed_blocks += x["blocks"] != y["blocks"]
            print(f"book {key}: blocks {x['blocks']} → {y['blocks']}  inset "
                  f"{x['inset']} → {y['inset']}  words lost {sum(lost.values())} "
                  f"gained {sum(gained.values())}")
    print(f"{len(a)} books: words identical in {same_words}, block count changed in "
          f"{changed_blocks}")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "--diff":
        diff(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        shard = (0, 1)
        if "--shard" in sys.argv:
            i, n = sys.argv[sys.argv.index("--shard") + 1].split("/")
            shard = (int(i), int(n))
        snapshot(Path(sys.argv[1]), Path(sys.argv[2]).expanduser(), shard)
