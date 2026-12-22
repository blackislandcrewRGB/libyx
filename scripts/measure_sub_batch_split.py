"""Which cap splits a translate batch — the 64-block legacy cap, or the char budget?

Offline, no API calls. Replicates `translate_book_batch_job`'s own split loop
(app/jobs.py, `extract_chapter_markers` -> `_split_marked_text`) over every
library book that has a `source.epub`, and counts sub-batches twice:

  * BEFORE — the bare 64-block constant, for every provider
  * AFTER  — `_translate_sub_batch_max_blocks(model)`, the shipped D-313 gate

**The gate, not a flat raise, and the difference is not cosmetic.** Anthropic
keeps 64 because it already caches the prefix (~90%), so an Anthropic book must
show no change at all. An earlier version of this script assumed the raised cap
for every model and reported a library-wide saving that the shipped code does
not deliver — each book is now measured against the cap its own recorded model
would actually get.

The difference is how many times the run-stable system prefix (task + voice +
glossary, ~19700 chars on a glossary run) is re-billed on a provider that does
not cache it.

See docs/PREFIX_REBILLING_INVESTIGATION.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.paths import work_dir  # noqa: E402

from app.batch_marker import _split_marked_text, extract_chapter_markers
from app.batch_providers import _sub_batch_char_budget
from app.epub import _read_spine_documents, chapter_is_non_translatable, _build_toc_title_map
from app.epub import safe_read_epub, spine_documents_from_book
from app.jobs import _translate_sub_batch_max_blocks
from app.translator import _MAX_BLOCKS_PER_BATCH

# WORK_DIR the way the app resolves it (app/paths.py) rather than one
# machine's absolute path — LIBYX_WORK_DIR still overrides (D-610).
LIB = work_dir()
DEFAULT_MODEL = "mistral/mistral-large-latest"
DEFAULT_TARGET = "Swedish"


def run_for_book(book_dir: Path):
    src = book_dir / "source.epub"
    if not src.exists():
        return None

    model, target = DEFAULT_MODEL, DEFAULT_TARGET
    meta_path = book_dir / "batch_metadata.json"
    if meta_path.exists():
        try:
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            model = m.get("model") or model
            target = m.get("target_language") or target
        except Exception:
            pass

    book = safe_read_epub(src)
    doc_items, landmarks_map, toc_map, _fixed = spine_documents_from_book(book)
    budget = _sub_batch_char_budget(model, target)

    chapters = shipped = raised = 0
    biggest_sub = 0
    for chapter_id, name, content in doc_items:
        skip, _ = chapter_is_non_translatable(
            content,
            landmark_type=landmarks_map.get(chapter_id),
            filename=name,
            toc_title=toc_map.get(name),
            skip_boilerplate=True,
        )
        if skip:
            continue
        try:
            elements, marked_text, _root = extract_chapter_markers(content)
        except Exception:
            continue
        if not elements or not marked_text.strip():
            continue
        chapters += 1
        a = _split_marked_text(marked_text, _MAX_BLOCKS_PER_BATCH,
                               max_chars_per_sub=budget)
        b = _split_marked_text(marked_text,
                               _translate_sub_batch_max_blocks(model),
                               max_chars_per_sub=budget)
        shipped += len(a)
        raised += len(b)
        biggest_sub = max(biggest_sub, max((len(s) for s in b), default=0))

    if not chapters:
        return None
    return {
        "book": book_dir.name, "model": model.split("/")[-1], "target": target,
        "chapters": chapters, "before": shipped, "after": raised,
        "budget": budget, "biggest_sub": biggest_sub,
    }


def main() -> None:
    rows = []
    for d in sorted(LIB.iterdir()):
        if not d.is_dir():
            continue
        try:
            r = run_for_book(d)
        except Exception as exc:
            print(f"  skip {d.name}: {exc}", file=sys.stderr)
            continue
        if r:
            rows.append(r)
            print(f"  {r['book']} {r['chapters']:3d}ch "
                  f"{r['before']:4d}->{r['after']:4d}", file=sys.stderr)

    print(f"\nbooks measured: {len(rows)}\n")
    print(f"{'book':14s} {'model':22s} {'ch':>4s} {'before':>7s} {'after':>6s} "
          f"{'calls/ch':>9s} {'cut':>6s} {'max sub chars':>14s} {'budget':>8s}")
    for r in sorted(rows, key=lambda r: -(r["before"] - r["after"])):
        cut = r["before"] / r["after"] if r["after"] else 1
        print(f"{r['book']:14s} {r['model']:22s} {r['chapters']:4d} "
              f"{r['before']:7d} {r['after']:6d} "
              f"{r['before']/r['chapters']:8.2f}x {cut:5.2f}x "
              f"{r['biggest_sub']:14,d} {r['budget']:8,d}")

    tot_s = sum(r["before"] for r in rows)
    tot_r = sum(r["after"] for r in rows)
    tot_c = sum(r["chapters"] for r in rows)
    print(f"\ntotals: {tot_c} chapters, {tot_s} sub-batches before, "
          f"{tot_r} after")
    print(f"  prefix sends removed: {tot_s - tot_r} "
          f"({(tot_s - tot_r) / tot_s * 100:.1f}%)")
    print(f"  calls per chapter: {tot_s / tot_c:.2f}x -> {tot_r / tot_c:.2f}x")
    over = [r for r in rows if r["biggest_sub"] > r["budget"]]
    print(f"  books where an after-gate sub-batch exceeds the char budget: "
          f"{len(over)}  <- must be 0")
    unaffected = [r for r in rows if r["before"] == r["after"]]
    print(f"  books unaffected by the change: {len(unaffected)} of {len(rows)}")


if __name__ == "__main__":
    main()
