#!/usr/bin/env python3
"""Layer A of the structure-fidelity audit: what did each pass lose *inside*
a block?

Block-level structure (which elements exist, their classes, their ids, images,
nesting) cannot be lost by construction — the pipeline edits the source DOM in
place and only replaces the inner HTML of each block (translator._find_paragraphs
-> _set_inner_html). What the model CAN drop is everything inside: footnote
markers, navigation anchors, inline emphasis, <br/>, and the attributes on them.

Two independent comparisons per book, so the blame lands on the right pass:

    source.epub  ->  chapters/          what translate did
    chapters/    ->  polish_chapters/   what polish did

Everything runs offline against the library already on disk. No API calls.

Pairing is by block INDEX within a chapter, which is the same contract the
pipeline itself uses (block_id == position in _find_paragraphs order). When the
two sides disagree on block count the chapter is reported as `count_mismatch`
and skipped for block-level metrics — that is drift, and D-364's detector owns
it, not this script.

Usage:
    python scripts/measure_structure_fidelity.py [--work-dir PATH]
                                                 [--book ID [ID ...]]
                                                 [--limit N]
                                                 [--json OUT.json]
                                                 [--samples N]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.epub import _read_spine_documents  # noqa: E402

# The matching primitives live in app/ and not here: `scripts/` is not bundled
# into the sidecar, and the receipt the app writes at finalize must score a book
# exactly the way this harness does — a second copy of the equivalence tables
# would be a second vocabulary to hold in sync. This file keeps what is
# measurement-only: the corpus walk, the per-book accounting and the samples.
from app.fidelity import blocks_of, block_findings  # noqa: E402
from app.jobs import _resolve_translated_chapter_path  # noqa: E402
from app.translator import (  # noqa: E402
    _has_translatable_text,
    _inner_html,
)

class Findings:
    """Per-pass tally. One instance for translate, one for polish."""

    def __init__(self, pass_name: str) -> None:
        self.pass_name = pass_name
        self.books: set[str] = set()
        self.chapters = 0
        self.blocks = 0
        self.count_mismatch_chapters: list[str] = []
        self.parse_failures: list[str] = []
        # category -> count of affected blocks
        self.hits: Counter = Counter()
        # category -> set of book ids
        self.hit_books: dict[str, set[str]] = defaultdict(set)
        # book -> category -> count (dating a finding against the commit that
        # was supposed to prevent it needs the counts split per book)
        self.per_book: dict[str, Counter] = defaultdict(Counter)
        self.per_book_blocks: Counter = Counter()
        # category -> which concrete thing was lost, how often. Separates a
        # defect class from a noise class without hand-reading every hit.
        self.detail_kinds: dict[str, Counter] = defaultdict(Counter)
        self.samples: list[dict] = []

    def record(
        self,
        category: str,
        book: str,
        chapter: str,
        index: int,
        detail,
        before: str,
        after: str,
        max_samples: int,
    ) -> None:
        self.hits[category] += 1
        self.hit_books[category].add(book)
        self.per_book[book][category] += 1
        if isinstance(detail, dict):
            for k in detail:
                self.detail_kinds[category][k] += 1
        elif isinstance(detail, list):
            self.detail_kinds[category]["|".join(sorted(
                d.split("#")[0].rsplit("/", 1)[-1] for d in detail
            ))[:60]] += 1
        if sum(1 for s in self.samples if s["category"] == category) < max_samples:
            self.samples.append({
                "category": category,
                "book": book,
                "chapter": chapter,
                "block": index,
                "detail": detail,
                "before": before[:400],
                "after": after[:400],
            })

    def as_dict(self) -> dict:
        return {
            "pass": self.pass_name,
            "books": len(self.books),
            "chapters": self.chapters,
            "blocks": self.blocks,
            "count_mismatch_chapters": len(self.count_mismatch_chapters),
            "parse_failures": len(self.parse_failures),
            "hits": {
                cat: {
                    "blocks": n,
                    "books": len(self.hit_books[cat]),
                    "pct_of_blocks": round(100.0 * n / self.blocks, 4)
                    if self.blocks else 0.0,
                }
                for cat, n in self.hits.most_common()
            },
            "detail_kinds": {
                cat: dict(c.most_common(15))
                for cat, c in self.detail_kinds.items()
            },
            "per_book": {
                b: {"blocks": self.per_book_blocks[b], **dict(c)}
                for b, c in sorted(self.per_book.items())
            },
            "samples": self.samples,
        }


def compare_chapter(
    findings: Findings,
    book: str,
    chapter: str,
    before_blocks: list,
    after_blocks: list,
    max_samples: int,
) -> None:
    if len(before_blocks) != len(after_blocks):
        findings.count_mismatch_chapters.append(
            f"{book}/{chapter} ({len(before_blocks)} -> {len(after_blocks)})"
        )
        return
    findings.chapters += 1
    for i, (b_el, a_el) in enumerate(zip(before_blocks, after_blocks)):
        if a_el.get("data-epyx-untranslated") == "true":
            continue
        before = _inner_html(b_el)
        after = _inner_html(a_el)
        if not _has_translatable_text(before):
            continue
        findings.blocks += 1
        findings.per_book_blocks[book] += 1
        if before == after:
            continue

        # Every category and its detail come from app.fidelity, which is what
        # the app itself writes into a book's receipt. This harness reports the
        # full set including the `lost_br` noise class; the receipt filters to
        # app.fidelity.CATEGORIES.
        for category, detail in block_findings(before, after).items():
            findings.record(category, book, chapter, i, detail,
                            before, after, max_samples)


def _find_output_epub(book_dir: Path, meta: dict) -> Path | None:
    """The delivered book, if this one got that far."""
    for key in ("polish_output_filename", "output_filename"):
        name = meta.get(key)
        if name and (book_dir / name).exists():
            return book_dir / name
    candidates = [p for p in book_dir.glob("*.epub") if p.name != "source.epub"]
    return candidates[0] if len(candidates) == 1 else None


def run_book_final(
    book_dir: Path,
    delivered: Findings,
    max_samples: int,
) -> dict | None:
    """Compare the source against the DELIVERED epub, not the intermediate.

    `chapters/` is a pre-normalisation artifact: `_try_normalize_asterisks`
    rewrites `*text*` back into the source's own markup at EPUB-write time
    (jobs.py:2547 and three sibling callsites), so a `<em>` measured as lost
    on the chapter file is often present in the book the reader gets. This
    mode is the one that can make a claim about the library.
    """
    book = book_dir.name
    source = book_dir / "source.epub"
    if not source.exists():
        return None
    try:
        meta = json.loads((book_dir / "meta.json").read_text("utf-8"))
    except Exception:  # noqa: BLE001
        meta = {}
    out_epub = _find_output_epub(book_dir, meta)
    if out_epub is None:
        return None
    try:
        src_items, _l, _t, _f = _read_spine_documents(source)
        out_items, _l2, _t2, _f2 = _read_spine_documents(out_epub)
    except Exception as exc:  # noqa: BLE001
        return {"book": book, "error": f"{type(exc).__name__}: {exc}"}

    out_by_id = {cid: content for cid, _name, content in out_items}
    seen = 0
    for chapter_id, name, content in src_items:
        if chapter_id not in out_by_id:
            continue
        src_blocks = blocks_of(content)
        out_blocks = blocks_of(out_by_id[chapter_id])
        if src_blocks is None or out_blocks is None:
            delivered.parse_failures.append(f"{book}/{name}")
            continue
        delivered.books.add(book)
        seen += 1
        compare_chapter(delivered, book, name, src_blocks, out_blocks, max_samples)
    return {
        "book": book,
        "title": meta.get("title"),
        "target_language": meta.get("target_language"),
        "delivered_chapters": seen,
        "output": out_epub.name,
    }


def run_book(
    book_dir: Path,
    translate: Findings,
    polish: Findings,
    max_samples: int,
) -> dict | None:
    book = book_dir.name
    source = book_dir / "source.epub"
    chapters = book_dir / "chapters"
    polished = book_dir / "polish_chapters"
    if not source.exists() or not chapters.is_dir():
        return None

    try:
        doc_items, _landmarks, _toc, _fixed = _read_spine_documents(source)
    except Exception as exc:  # noqa: BLE001 — a corrupt book must not stop the sweep
        return {"book": book, "error": f"{type(exc).__name__}: {exc}"}

    seen_t = seen_p = 0
    for chapter_id, name, content in doc_items:
        t_path = _resolve_translated_chapter_path(chapters, chapter_id)
        if t_path is None:
            continue
        src_blocks = blocks_of(content)
        t_blocks = blocks_of(t_path.read_bytes())
        if src_blocks is None or t_blocks is None:
            translate.parse_failures.append(f"{book}/{name}")
            continue
        translate.books.add(book)
        seen_t += 1
        compare_chapter(translate, book, name, src_blocks, t_blocks, max_samples)

        if not polished.is_dir():
            continue
        p_path = _resolve_translated_chapter_path(polished, chapter_id)
        if p_path is None:
            continue
        p_blocks = blocks_of(p_path.read_bytes())
        if p_blocks is None:
            polish.parse_failures.append(f"{book}/{name}")
            continue
        polish.books.add(book)
        seen_p += 1
        compare_chapter(polish, book, name, t_blocks, p_blocks, max_samples)

    meta = {}
    for fname in ("meta.json", "production_summary.json", "polish_summary.json"):
        try:
            meta[fname] = json.loads((book_dir / fname).read_text("utf-8"))
        except Exception:  # noqa: BLE001
            meta[fname] = {}
    return {
        "book": book,
        "title": meta["meta.json"].get("title"),
        "target_language": meta["meta.json"].get("target_language"),
        "translate_model": meta["production_summary.json"].get("model"),
        "translate_mode": meta["production_summary.json"].get("mode"),
        "translate_finished_at": meta["production_summary.json"].get("finished_at"),
        "polish_model": meta["polish_summary.json"].get("model"),
        "polish_mode": meta["polish_summary.json"].get("mode"),
        "polish_finished_at": meta["polish_summary.json"].get("finished_at"),
        "translate_chapters": seen_t,
        "polish_chapters": seen_p,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--book", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--samples", type=int, default=12,
                    help="max stored examples per category")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--final", action="store_true",
                    help="compare source against the DELIVERED epub instead of "
                         "the intermediate chapter files")
    args = ap.parse_args()

    work_dir = args.work_dir
    if work_dir is None:
        from app.paths import work_dir as _work_dir
        work_dir = Path(_work_dir())

    dirs = sorted(d for d in work_dir.iterdir() if d.is_dir())
    if args.book:
        wanted = set(args.book)
        dirs = [d for d in dirs if d.name in wanted]
    if args.limit:
        dirs = dirs[: args.limit]

    translate = Findings("translate")
    polish = Findings("polish")
    delivered = Findings("delivered")
    book_rows: list[dict] = []

    for i, d in enumerate(dirs, 1):
        if args.final:
            row = run_book_final(d, delivered, args.samples)
            counts = f"n={row.get('delivered_chapters', 0):>3}" if row else ""
        else:
            row = run_book(d, translate, polish, args.samples)
            counts = (f"t={row.get('translate_chapters', 0):>3} "
                      f"p={row.get('polish_chapters', 0):>3}") if row else ""
        if row is None:
            continue
        book_rows.append(row)
        print(
            f"[{i}/{len(dirs)}] {d.name} "
            f"{(row.get('title') or '?')[:44]:<44} {counts}",
            flush=True,
        )

    passes = [delivered] if args.final else [translate, polish]
    report = {
        "work_dir": str(work_dir),
        "books_scanned": len(book_rows),
        **{f.pass_name: f.as_dict() for f in passes},
        "books": book_rows,
    }

    for f in passes:
        d = f.as_dict()
        print(f"\n=== {f.pass_name.upper()} "
              f"({d['books']} books, {d['chapters']} chapters, "
              f"{d['blocks']} blocks compared)")
        if d["count_mismatch_chapters"]:
            print(f"  block-count mismatch (skipped): "
                  f"{d['count_mismatch_chapters']} chapters")
        if d["parse_failures"]:
            print(f"  parse failures: {d['parse_failures']}")
        if not d["hits"]:
            print("  no findings")
        for cat, info in d["hits"].items():
            print(f"  {cat:<20} {info['blocks']:>6} blocks "
                  f"({info['pct_of_blocks']:.3f}%) in {info['books']} books")

    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                             "utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
