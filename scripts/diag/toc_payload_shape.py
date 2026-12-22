"""What `translate_book_toc` actually sends the model, per book.

`translate_book_toc` keys its cache on `obj.title.strip()` and sends
`obj.title`. When the two disagree the book pays for a title the cache will
never match on its own terms, and the fingerprint's `translate.payload` is the
only place that shows it. This probe isolates that one question over the whole
corpus so the affected set can be named before the change rather than read out
of a diff afterwards.

It runs **production** `translate_book_toc` with `_post_blocks_to_llm`
replaced by a recorder — the same substitution `toc_fingerprint.py` makes, and
for the same reason: the payload is the measurement, the model is not. Nothing
is written back to disk and no cache path is passed, so the pass is pure.

**No book text.** A TOC title is a chapter's name, so the payload is recorded
as a SHA-256 over the id/title pairs plus counts (D-610). `unstripped` counts
the entries whose title is not equal to its own `.strip()` — that is a property
of the title, not the title.

Usage (repo root, the venv interpreter):

    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/toc_payload_shape.py \
        --repo . --out /tmp/payload-before.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--repo", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--target", default="Swedish")
ap.add_argument("--jobs", type=int, default=4)
args = ap.parse_args()

REPO = args.repo.resolve()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

GLOSSARY: dict = {}


def one(path_str: str) -> tuple[str, dict]:
    import asyncio
    from unittest.mock import patch

    from app.epub import safe_read_epub
    from app.translator import _collect_toc_items, translate_book_toc

    path = Path(path_str)
    sent: list = []

    async def recorder(blocks_payload, system_text, model, caller):
        sent.append([[b["id"], b["html"]] for b in blocks_payload])
        return [{"id": b["id"], "html": f"SV: {b['html']}"} for b in blocks_payload]

    try:
        book = safe_read_epub(path)
    except Exception as exc:  # noqa: BLE001
        return path.name, {"error": type(exc).__name__}
    try:
        items = _collect_toc_items(book.toc)
        with patch("app.translator._post_blocks_to_llm", recorder):
            asyncio.run(translate_book_toc(
                book, args.target, "claude-sonnet-5", GLOSSARY, cache_path=None))
        # Counted off the RECORDED payload, not off `items`: `translate_book_toc`
        # calls `_fix_toc_titles_from_nav` first, so a title read before that
        # call is not the title the model is handed. Measuring the wrong one is
        # how "17 books" was carried into this batch.
        unstripped = sum(1 for batch in sent for _i, t in batch
                         if t != (t or "").strip())
        blob = json.dumps(sent, ensure_ascii=False, sort_keys=True)
        return path.name, {
            "entries": len(items),
            "unstripped": unstripped,
            "sent": sum(len(b) for b in sent),
            "payload_sha": hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16],
            "after_sha": hashlib.sha256(json.dumps(
                [(o.title or "") for o in _collect_toc_items(book.toc)],
                ensure_ascii=False).encode("utf-8")).hexdigest()[:16],
        }
    except Exception as exc:  # noqa: BLE001
        return path.name, {"error": type(exc).__name__}


def main() -> None:
    import corpus

    books = corpus.epubs()
    rows: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (name, row) in enumerate(
                pool.map(one, [str(p) for p in books], chunksize=4), 1):
            rows[name] = row
            if i % 250 == 0:
                print(f"  {i}/{len(books)}", file=sys.stderr)
    args.out.write_text(
        json.dumps(rows, ensure_ascii=False, sort_keys=True, indent=0),
        encoding="utf-8")
    with_un = [k for k, v in rows.items() if v.get("unstripped")]
    print(json.dumps({
        "corpus": len(rows),
        "errors": sum(1 for v in rows.values() if "error" in v),
        "books_with_unstripped_titles": len(with_un),
        "unstripped_titles": sum(v.get("unstripped", 0) for v in rows.values()),
        "total_titles": sum(v.get("entries", 0) for v in rows.values()),
    }, indent=1))
    print(f"full detail → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
