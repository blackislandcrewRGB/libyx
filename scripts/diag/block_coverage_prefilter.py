"""How many blocks would a cheap length-ratio coverage prefilter send to a model?

A user asked for an optional check after translation that flags blocks where
information may have been omitted — a modifier, a short clause, a sensory
detail. A model asked to read every block against its source is not cheap, so
the only affordable shape is a deterministic prefilter in front of it. The
existing `_looks_like_omission` gate (translator.py:5593) fires at ratio < 0.60
and is a REJECT gate, not a review one.

This measures the population: per-block target/source character ratios over the
translated books in WORK_DIR, and how much of a book a prefilter would forward
at each threshold. Read-only; no model call, no network.

    python3 scripts/diag/block_coverage_prefilter.py [--max-books N]

Pairing is by block id: Libyx writes the translation of source block `id` under
the same id, so the two sides are directly comparable without alignment.
"""

from __future__ import annotations

import os
import re
import statistics
import sys
import zipfile
from pathlib import Path

from lxml import etree, html as lhtml

WORK_DIR = Path(
    os.environ.get("LIBYX_WORK_DIR")
    or (Path.home() / "Library/Application Support/Libyx"))

# Only blocks with enough source text to say anything. The shipped reject gate
# uses the same idea (_OMISSION_MIN_SOURCE_CHARS).
MIN_SOURCE_CHARS = 120
THRESHOLDS = (0.60, 0.70, 0.75, 0.80, 0.85)


def _blocks(xhtml: bytes) -> dict[str, str]:
    """{id: text} for every element carrying an id, lowest level that has one."""
    try:
        root = lhtml.fromstring(xhtml)
    except (etree.XMLSyntaxError, ValueError):
        return {}
    out: dict[str, str] = {}
    for el in root.iter():
        eid = el.get("id")
        if not eid:
            continue
        text = re.sub(r"\s+", " ", el.text_content() or "").strip()
        if text:
            out[eid] = text
    return out


def _source_blocks(epub: Path) -> dict[str, dict[str, str]]:
    """{document name: {id: text}} for the source EPUB."""
    out: dict[str, dict[str, str]] = {}
    try:
        with zipfile.ZipFile(epub) as z:
            for name in z.namelist():
                if not name.lower().endswith((".xhtml", ".html", ".htm")):
                    continue
                b = _blocks(z.read(name))
                if b:
                    out[name.rsplit("/", 1)[-1]] = b
    except (zipfile.BadZipFile, OSError):
        pass
    return out


def main() -> int:
    max_books = 0
    if "--max-books" in sys.argv:
        max_books = int(sys.argv[sys.argv.index("--max-books") + 1])

    ratios: list[float] = []
    books = 0
    for book_dir in sorted(WORK_DIR.iterdir()):
        chapters = book_dir / "chapters"
        source = book_dir / "source.epub"
        if not chapters.is_dir() or not source.exists():
            continue
        src = _source_blocks(source)
        if not src:
            continue
        # One id map for the whole book: chapter file names are rewritten
        # (safe_id), so match on ids, which are unique per book in practice.
        src_flat: dict[str, str] = {}
        for doc in src.values():
            src_flat.update(doc)
        seen = 0
        for ch in chapters.glob("*.xhtml"):
            try:
                tgt = _blocks(ch.read_bytes())
            except OSError:
                continue
            for bid, ttext in tgt.items():
                stext = src_flat.get(bid)
                if not stext or len(stext) < MIN_SOURCE_CHARS:
                    continue
                ratios.append(len(ttext) / len(stext))
                seen += 1
        if seen:
            books += 1
            if max_books and books >= max_books:
                break

    if not ratios:
        print(f"no paired blocks found under {WORK_DIR}")
        return 1

    n = len(ratios)
    print(f"books paired        {books}")
    print(f"blocks compared     {n}")
    print(f"ratio median        {statistics.median(ratios):.3f}")
    print(f"ratio mean          {statistics.fmean(ratios):.3f}")
    for t in THRESHOLDS:
        k = sum(1 for r in ratios if r < t)
        print(f"  below {t:.2f}        {k:>7}  ({100*k/n:.2f} % of blocks)")
    over = sum(1 for r in ratios if r > 1.5)
    print(f"  above 1.50        {over:>7}  ({100*over/n:.2f} %)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
