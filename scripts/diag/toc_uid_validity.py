"""Are the uids `ensure_toc_uids` synthesises legal XML ids?

`ensure_toc_uids` builds `toc_<stem>_<n>` where `<stem>` is the TOC href's
filename without its extension (`app/epub.py`). That value is written straight
into the NCX as `<navPoint id="...">`, and an NCX id is an XML `ID`: it must be
a Name — a letter or `_` or `:` first, then letters, digits, `.`, `-`, `_`, `:`
and a few Unicode ranges. A filename may contain none of that discipline, and
D-623 measured one book whose delivered EPUB carried 80 epubcheck errors of
exactly this shape.

That book was found by accident. This asks how far it goes: how many books, how
many ids, and whether the space is the only character that breaks it.

`--preview` measures the OTHER path to the same mint, and it is the one the
defect actually lives on: a one-chapter preview prunes `book.toc` to the
auto-selected chapter first, and D-623's conversion spells that entry's href
`quote(keep_href, safe="/")` — so a chapter whose filename carries a space
reaches `ensure_toc_uids` with a `%` in it, and `%` is not a Name character.
The plain sweep cannot see this: it mints from the book's own hrefs, which are
not percent-encoded by us.

Read-only. Books are opened and `ensure_toc_uids` is run against the in-memory
tree; nothing is written, and the uid backfill mutates only the copy this
process holds.

Usage (repo root, the venv interpreter):

    LIBYX_CORPUS=~/Books .venv/bin/python scripts/diag/toc_uid_validity.py \
        --out /tmp/uid-validity.json
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts import corpus  # noqa: E402
from app.epub import (  # noqa: E402
    ensure_toc_uids, prune_toc_to_href, safe_read_epub,
    spine_documents_from_book)
from app.epub_backend import TocHeading  # noqa: E402
from app.jobs import select_preview_chapter  # noqa: E402

#: XML 1.0 Name, restricted to what an NCX `id` may hold. The full production
#: allows several Unicode ranges; this covers the ASCII core plus letters,
#: which is what a filename-derived stem can plausibly land in.
_START = re.compile(r"[A-Za-z_:]")
_REST = re.compile(r"[A-Za-z0-9_:.\-]")


def is_xml_name(value: str) -> bool:
    if not value:
        return False
    if not (_START.match(value[0]) or unicodedata.category(value[0]).startswith("L")):
        return False
    return all(_REST.match(ch) or unicodedata.category(ch).startswith("L")
               for ch in value[1:])


def offenders(value: str) -> set[str]:
    """The characters in `value` that an XML Name may not hold."""
    bad = set()
    for i, ch in enumerate(value):
        ok = (_REST.match(ch) or unicodedata.category(ch).startswith("L")) \
            if i else (_START.match(ch) or unicodedata.category(ch).startswith("L"))
        if not ok:
            bad.add(ch)
    return bad


def uids(entries) -> list[str]:
    """Every uid in the tree, in walk order.

    Only leaves have one: a `TocHeading` carries no `uid` field, because
    `ensure_toc_uids` must never spend a counter number on a heading (its NCX
    navPoint id is `sep_N`, minted by the writer). Walking the heading's
    children is therefore the whole of what a heading contributes — the shape
    this walker used to reach through `isinstance(n, tuple)`.
    """
    out: list[str] = []
    for entry in entries:
        if isinstance(entry, TocHeading):
            out.extend(uids(entry.children))
        elif entry.uid:
            out.append(entry.uid)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--preview", action="store_true",
                    help="prune to the auto-selected preview chapter before "
                         "minting, which is the path D-623's percent-encoding "
                         "reaches")
    ap.add_argument("--preview-all", action="store_true",
                    help="the same, over EVERY previewable chapter rather "
                         "than the one the selector picks — the auto-selected "
                         "chapter is not where the defect sits")
    args = ap.parse_args()

    books = corpus.epubs()
    if args.limit:
        books = books[:args.limit]

    chars = Counter()
    bad_books: dict[str, Any] = {}
    tot_ids = tot_bad = synth = pre_bad = 0
    errors = 0
    for i, p in enumerate(books, 1):
        try:
            book = safe_read_epub(p)
            if args.preview_all:
                doc_items, _lm, _m, _f = spine_documents_from_book(book)
                source = list(book.toc)
                before, after = set(), []
                for _cid, name, _c in doc_items:
                    book.toc = prune_toc_to_href(source, name)
                    before |= set(uids(book.toc))
                    ensure_toc_uids(book)
                    after.extend(uids(book.toc))
            else:
                if args.preview:
                    doc_items, landmarks, _m, _f = spine_documents_from_book(book)
                    if not doc_items:
                        continue
                    (_cid, name, _c), _why, _w = select_preview_chapter(
                        doc_items, landmarks)
                    book.toc = prune_toc_to_href(book.toc, name)
                before = set(uids(book.toc))
                ensure_toc_uids(book)
                after = uids(book.toc)
        except Exception:                                # noqa: BLE001
            errors += 1
            continue
        # Only the ids `ensure_toc_uids` MINTED are this measurement's business.
        # A book's own NCX ids are its own problem and are counted separately
        # for context — several libraries ship ids starting with a digit.
        minted = [u for u in after if u not in before]
        synth += len(minted)
        tot_ids += len(after)
        pre_bad += sum(1 for u in after if u in before and not is_xml_name(u))
        bad = [u for u in minted if not is_xml_name(u)]
        tot_bad += len(bad)
        if bad:
            for u in bad:
                chars.update(offenders(u))
            bad_books[p.name] = {"ids": len(after), "minted": len(minted),
                                 "invalid": len(bad), "sample": sorted(bad)[:2]}
        if i % 250 == 0:
            print(f"  {i}/{len(books)}", file=sys.stderr)

    out = {
        "corpus": len(books), "read_errors": errors,
        "toc_ids_total": tot_ids,
        "ids_synthesised_by_ensure_toc_uids": synth,
        "invalid_synthesised_ids": tot_bad,
        "books_affected": len(bad_books),
        "invalid_ids_the_books_shipped_themselves": pre_bad,
        "offending_characters": dict(chars.most_common()),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps({**out, "books": bad_books},
                                       indent=0, ensure_ascii=False),
                            encoding="utf-8")
        print(f"\nfull detail → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
