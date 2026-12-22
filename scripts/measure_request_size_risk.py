"""How big does one batch REQUEST get, and what predicts it?

Offline, no API calls. The companion to `measure_sub_batch_split.py`, which
counts sub-batches; this one measures their SIZE, which is the quantity D-342's
Mistral failure was about.

Replays `translate_book_batch_job`'s split loop (app/jobs.py:8149-8168) and
`polish_book_batch_job`'s block chunking (app/jobs.py:6250-6255) over every
library book with a `source.epub`, and reports three things:

  1. per book — largest request, how many exceed 50 000 chars, and whether book
     size or chapter size predicts it
  2. per (block cap, char budget) config — request count and size distribution,
     so the cost of a lower ceiling is a number rather than a guess
  3. the polish path's own geometry, which D-342 assumed never approaches the
     budget

Every book is measured at the 80 000-char budget shared by every selectable
Gemini and Mistral model (64 000-token cap x 1.25) — the risky configuration.
The Anthropic gate is deliberately ignored here: the question is what the
uncached providers send, not what the library averages.

See docs/BATCH_REQUEST_SIZE_INVESTIGATION.md.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.paths import work_dir  # noqa: E402

from app.batch_marker import (
    _chunk_by_count_and_size, _find_leaves, _inner_html, _parse_xhtml,
    _split_marked_text, extract_chapter_markers,
)
from app.batch_providers import _sub_batch_char_budget
from app.epub import chapter_is_non_translatable, safe_read_epub, spine_documents_from_book

# WORK_DIR the way the app resolves it (app/paths.py) rather than one
# machine's absolute path — LIBYX_WORK_DIR still overrides (D-610).
LIB = work_dir()

# The risky configuration: any Gemini model, or Mistral before D-342.
MODEL = "mistral/mistral-large-latest"
TARGET = "Swedish"
# PINNED, not read from `_sub_batch_char_budget` — this script is the receipt for
# the geometry that FAILED, and D-346 has since capped the live budget at
# _MAX_REQUEST_CHARS. Reading the shipped value would make section 1 report "no
# risk anywhere" and quietly delete the evidence for the fix. The shipped value
# is checked against the table in section 2 instead.
BUDGET = 80_000
CAP_RAISED, CAP_LEGACY = 256, 64
BIG = 50_000            # the size class the failing Mistral requests were in

SHIPPED = _sub_batch_char_budget(MODEL, TARGET)   # D-346: _MAX_REQUEST_CHARS

CONFIGS = [
    ("64 blk / 80k   (Mistral, D-342, pre-ceiling)", 64, 80_000),
    ("256 blk / 80k  (Gemini, D-313, the failure)", 256, 80_000),
    ("256 blk / 50k",                               256, 50_000),
    ("256 blk / 40k  (gpt-4.1's known-safe size)",  256, 40_000),
    ("256 blk / 30k",                               256, 30_000),
    ("64 blk / 40k   (Anthropic under D-346)",       64, 40_000),
    (f"256 blk / {SHIPPED // 1000}k  <- SHIPPED",   256, SHIPPED),
]


def read_book(book_dir: Path):
    """(marked_texts, polish_block_sizes) for every translatable chapter."""
    book = safe_read_epub(book_dir / "source.epub")
    doc_items, landmarks_map, toc_map, _fixed = spine_documents_from_book(book)
    marked: list[str] = []
    polish: list[list[int]] = []
    for chapter_id, name, content in doc_items:
        skip, _ = chapter_is_non_translatable(
            content, landmark_type=landmarks_map.get(chapter_id),
            filename=name, toc_title=toc_map.get(name), skip_boilerplate=True)
        if skip:
            continue
        try:
            elements, marked_text, _root = extract_chapter_markers(content)
        except Exception:
            continue
        if not elements or not marked_text.strip():
            continue
        marked.append(marked_text)
        root = _parse_xhtml(content)
        if root is not None:
            sizes = [len(h) for h in (_inner_html(el) for el in _find_leaves(root))
                     if h.strip()]
            if sizes:
                polish.append(sizes)
    return marked, polish


def main() -> None:
    books: dict[str, tuple[list[str], list[list[int]]]] = {}
    for d in sorted(LIB.iterdir()):
        if not d.is_dir() or not (d / "source.epub").exists():
            continue
        try:
            marked, polish = read_book(d)
        except Exception as exc:
            print(f"  skip {d.name}: {exc}", file=sys.stderr)
            continue
        if marked:
            books[d.name] = (marked, polish)
            print(f"  {d.name} {len(marked):3d}ch", file=sys.stderr)

    # ---- 1. per book -------------------------------------------------------
    rows = []
    for name, (marked, _polish) in books.items():
        raised = [len(s) for t in marked
                  for s in _split_marked_text(t, CAP_RAISED, max_chars_per_sub=BUDGET)]
        legacy = [len(s) for t in marked
                  for s in _split_marked_text(t, CAP_LEGACY, max_chars_per_sub=BUDGET)]
        chapter_chars = [len(t) for t in marked]
        rows.append({
            "book": name, "chapters": len(marked),
            "book_chars": sum(chapter_chars), "max_chapter": max(chapter_chars),
            "median_chapter": int(statistics.median(chapter_chars)),
            "n_raised": len(raised), "n_legacy": len(legacy),
            "max_raised": max(raised), "max_legacy": max(legacy),
            "big_raised": sum(1 for s in raised if s > BIG),
            "big_legacy": sum(1 for s in legacy if s > BIG),
        })

    hit = [r for r in rows if r["big_raised"]]
    safe = [r for r in rows if not r["big_raised"]]
    print(f"\n=== 1. per book ===   {len(rows)} books, char budget {BUDGET:,}\n")
    print(f"books with a request over {BIG:,} chars at cap {CAP_RAISED}: "
          f"{len(hit)} of {len(rows)}")
    print(f"                                    at cap {CAP_LEGACY}:  "
          f"{sum(1 for r in rows if r['big_legacy'])} of {len(rows)}")
    print(f"\nDOES BOOK SIZE PREDICT IT?  risky books run from "
          f"{min(r['book_chars'] for r in hit):,} to "
          f"{max(r['book_chars'] for r in hit):,} chars;\n"
          f"                            safe  books run from "
          f"{min(r['book_chars'] for r in safe):,} to "
          f"{max(r['book_chars'] for r in safe):,} chars — the ranges overlap almost fully.")
    print(f"DOES CHAPTER SIZE?          smallest max-chapter among risky books: "
          f"{min(r['max_chapter'] for r in hit):,}\n"
          f"                            largest  max-chapter among safe books:  "
          f"{max(r['max_chapter'] for r in safe):,} "
          f"({sum(1 for r in safe if r['max_chapter'] > BIG)} safe books have a "
          f">{BIG:,} chapter whose blocks are dense enough that the count cap splits it first)")

    print(f"\n{'book':14s} {'ch':>4s} {'book chars':>11s} {'max ch':>8s} "
          f"{'reqs':>5s} {'>50k':>5s} {'max req':>8s}")
    for r in sorted(hit, key=lambda r: -r["max_raised"])[:20]:
        print(f"{r['book']:14s} {r['chapters']:4d} {r['book_chars']:11,d} "
              f"{r['max_chapter']:8,d} {r['n_raised']:5d} {r['big_raised']:5d} "
              f"{r['max_raised']:8,d}")
    print("  … plus", max(0, len(hit) - 20), "more")

    print(f"\nstill oversized at cap {CAP_LEGACY} (i.e. D-342 does not cover them):")
    for r in sorted(rows, key=lambda r: -r["max_legacy"]):
        if r["big_legacy"]:
            print(f"  {r['book']:14s} {r['n_legacy']:3d} reqs, "
                  f"{r['big_legacy']:2d} over {BIG:,}, max {r['max_legacy']:,}")

    # ---- 2. what a lower ceiling costs -------------------------------------
    all_marked = [t for marked, _ in books.values() for t in marked]
    print(f"\n=== 2. cost of a ceiling ===   {len(all_marked)} chapters, "
          f"{sum(len(t) for t in all_marked):,} chars\n")
    print(f"{'config':44s} {'requests':>9s} {'max req':>9s} {'>50k':>6s} {'>40k':>6s}")
    for label, cap, budget in CONFIGS:
        sizes = [len(s) for t in all_marked
                 for s in _split_marked_text(t, cap, max_chars_per_sub=budget)]
        print(f"{label:44s} {len(sizes):9d} {max(sizes):9,d} "
              f"{sum(1 for s in sizes if s > 50_000):6d} "
              f"{sum(1 for s in sizes if s > 40_000):6d}")

    # ---- 3. the polish path ------------------------------------------------
    psizes, pbooks = [], 0
    for _name, (_marked, polish) in books.items():
        worst = 0
        for block_sizes in polish:
            for chunk in _chunk_by_count_and_size(
                block_sizes, block_sizes, CAP_RAISED, BUDGET,
            ):
                n = sum(chunk)
                psizes.append(n)
                worst = max(worst, n)
        pbooks += 1 if worst > BIG else 0
    print(f"\n=== 3. the polish path, same caps ===\n")
    print(f"requests: {len(psizes)}   largest: {max(psizes):,}   "
          f"over {BIG:,}: {sum(1 for s in psizes if s > BIG)}   "
          f"books affected: {pbooks} of {len(books)}")
    print("(source chapters stand in for translated ones — same blocks, same "
          "structure, only the prose differs)")


if __name__ == "__main__":
    main()
