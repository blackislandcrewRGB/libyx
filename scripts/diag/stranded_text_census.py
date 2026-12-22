"""How much text does the translator never see, because it sits outside every
translatable element?

`extract_chapter_markers` collects LEAF elements — `<p>`, `<h1>`-`<h6>`,
`<li>`, `<blockquote>`, `<div>`, `<td>`, `<th>` — and wraps each one's inner
HTML in a marker. Text that belongs to no such element gets no marker, is never
sent to a model, never comes back, and is never counted: not as a missing
chapter, not as an EPYX-UNTRANSLATED block, not in `untranslated_blocks`. It is
simply copied into the finished book in the source language.

A reported book (docs/CJK_SOURCE_LENGTH_GUARD_INVESTIGATION.md) turned out to
have 52 such passages — sentences whose `<p>` wrapper the source EPUB had lost,
left as bare text between paragraphs:

    <p>「なんか、凄く失礼な視線を感じる気がするわね？」</p>
    <ruby>綺麗<rt>きれい</rt></ruby>っていうより可愛い。      <- no wrapper
    <p>　オーバーオールの服装も…</p>

This census answers whether that is one broken book or a hole in the pipeline.

METHOD. Nothing here re-implements the rule — that is how the first attempt at
measuring this missed it. It calls the real `extract_chapter_markers` on the
real spine (`_read_spine_documents`) and then asks, of every text node in the
document, whether it lies inside one of the elements the extractor returned.
Whitespace-only nodes, and anything under <head>/<script>/<style>, do not count.

READ-ONLY. Opens EPUBs, writes nothing.

    python3 scripts/diag/stranded_text_census.py <dir-of-epubs> [--limit N]
    python3 scripts/diag/stranded_text_census.py --workdirs
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lxml import etree  # noqa: E402

from app.batch_marker import extract_chapter_markers  # noqa: E402
from app.epub import _read_spine_documents  # noqa: E402

SKIP_CONTAINERS = {"head", "title", "script", "style", "meta", "link"}


def _local(el) -> str | None:
    return el.tag.split("}")[-1] if isinstance(el.tag, str) else None


def _under_skipped(el) -> bool:
    node = el
    while node is not None:
        if _local(node) in SKIP_CONTAINERS:
            return True
        node = node.getparent()
    return False


def stranded_passages(xhtml: bytes) -> list[str]:
    """Text runs in this document that the extractor emits no marker for."""
    elements, _marked, root = extract_chapter_markers(xhtml)
    if root is None:
        return []
    covered = {id(el) for el in elements}

    def is_covered(node) -> bool:
        cur = node
        while cur is not None:
            if id(cur) in covered:
                return True
            cur = cur.getparent()
        return False

    out: list[str] = []
    for el in root.iter():
        if not isinstance(el.tag, str) or _under_skipped(el):
            continue
        # `el.text` lives inside el; `el.tail` lives in el's PARENT's flow.
        if el.text and el.text.strip() and not is_covered(el):
            out.append(el.text.strip())
        if el.tail and el.tail.strip() and not is_covered(el.getparent()):
            out.append(el.tail.strip())
    return out


def _body_text_chars(root) -> int:
    """Every non-whitespace character of prose in the document."""
    total = 0
    for el in root.iter():
        if not isinstance(el.tag, str) or _under_skipped(el):
            continue
        for txt in (el.text, el.tail):
            if txt:
                total += len("".join(txt.split()))
    return total


def scan(epub: Path) -> tuple[int, int, int, list[str]]:
    """(passages, stranded chars, total text chars, samples) for one book."""
    try:
        doc_items, _lm, _toc, _fx = _read_spine_documents(epub)
    except Exception:
        return -1, -1, -1, []      # unreadable — reported separately
    passages: list[str] = []
    total = 0
    for _cid, _name, content in doc_items:
        try:
            passages.extend(stranded_passages(content))
            _els, _marked, root = extract_chapter_markers(content)
            if root is not None:
                total += _body_text_chars(root)
        except Exception:
            continue
    stranded = sum(len("".join(p.split())) for p in passages)
    return len(passages), stranded, total, passages[:3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", nargs="?", help="directory to walk for .epub")
    ap.add_argument("--workdirs", action="store_true",
                    help="scan every source.epub under the Libyx work dir")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    if args.workdirs:
        root = Path(os.environ.get("LIBYX_WORK_DIR") or
                    (Path.home() / "Library/Application Support/Libyx"))
        books = sorted(root.glob("*/source.epub"))
    elif args.directory:
        books = sorted(Path(args.directory).rglob("*.epub"))
    else:
        ap.error("give a directory or --workdirs")
    if args.limit:
        books = books[: args.limit]

    print(f"scanning {len(books)} book(s)\n", flush=True)
    rows: list[tuple[float, int, int, str, list[str]]] = []   # (coverage, …)
    unreadable = clean = 0
    for i, b in enumerate(books, 1):
        n, stranded, total, samples = scan(b)
        if n < 0:
            unreadable += 1
        else:
            cov = 1.0 if total == 0 else (total - stranded) / total
            if n == 0:
                clean += 1
            rows.append((cov, stranded, n, b.parent.name + "/" + b.name, samples))
        if i % 100 == 0:
            print(f"  ...{i}/{len(books)}", file=sys.stderr, flush=True)

    total_books = len(books)
    affected = [r for r in rows if r[2] > 0]
    print(f"books scanned      {total_books}")
    print(f"  clean            {clean}")
    print(f"  with stranded    {len(affected)}"
          + (f"  ({len(affected) / total_books:.1%})" if total_books else ""))
    print(f"  unreadable       {unreadable}")

    # Coverage is the number that matters: the share of a book's prose that the
    # extractor actually hands to the model. A book at 3 % is not "a book with a
    # few stray lines", it is a book that will come back untranslated and be
    # reported as finished.
    if rows:
        buckets = [(0.0, 0.10), (0.10, 0.50), (0.50, 0.90), (0.90, 0.99),
                   (0.99, 1.01)]
        print("\ncoverage — share of prose the extractor sends to the model:")
        for lo, hi in buckets:
            n = sum(1 for c, *_ in rows if lo <= c < hi)
            print(f"  {lo:5.0%} - {min(hi, 1.0):4.0%}   {n:5d} books"
                  f"  ({n / len(rows):5.1%})")
        worst = sorted(rows)[: args.top]
        print(f"\nlowest coverage ({len(worst)} shown):")
        for cov, stranded, n, title, samples in worst:
            print(f"  {cov:6.1%}  {stranded:8d} chars stranded  {n:5d} passages"
                  f"  {title[:60]}")
            for s in samples[:1]:
                print(f"          e.g. {s[:66]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
