"""Which books does ebooklib's rebuild change the text of?

`EpubHtml.get_content()` does not return the chapter: it parses the source
bytes with an HTML parser, moves the body's children into a fresh template and
pretty-prints the result. Every chapter the translator has ever seen came out
of that function, and a backend that serialises the source bytes instead
changes what the model is asked to translate.

The investigation measured **51 books of 1 000** where the text differs after
`<head>` children are accounted for, and reported the count without the names.
The comparison gate needs the names: a text difference outside this set is a
regression, and one inside it is the known `pretty_print` residue. So this
enumerates the set from the sources, independently of anything either backend
writes — which is what makes it usable as a prediction rather than an excuse.

The view is the pipeline's own: `translator._parse_xhtml` then
`_find_paragraphs`, the definition of a block for translation, polish, drift,
rescue and the estimate alike.

Two arms are reported separately because they are two different things:

  * **body text** — blocks outside `<head>`. This is what a reader sees and
    what the model translates, and a difference here is the one that matters.
  * **head-title blocks** — `_BLOCK_SELECTOR_NS` includes
    `//x:title[ancestor::x:head]`, and ebooklib strips the head, so that arm of
    the selector has been dead for every uploaded book. A backend that keeps
    the head revives it. That is a decision to take, not a regression to fix,
    and it is counted apart so it cannot be mistaken for one.

    LIBYX_CORPUS=... .venv/bin/python scripts/diag/text_rebuild_diff.py \
        [--books N] [--jobs N] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import posixpath
import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import corpus  # noqa: E402

_WS = re.compile(r"\s+")


def _blocks(raw: bytes) -> tuple[list[str], list[str]]:
    """(body block texts, head-title block texts) for one document."""
    from app.translator import _find_paragraphs, _parse_xhtml

    root = _parse_xhtml(raw)
    if root is None:
        return ([], [])
    body, head = [], []
    for element in _find_paragraphs(root):
        text = _WS.sub(" ", "".join(element.itertext())).strip()
        tag = etree_localname(element)
        (head if tag == "title" else body).append(text)
    return (body, head)


def etree_localname(element) -> str:
    tag = getattr(element, "tag", "")
    return str(tag).rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


def one(path_str: str) -> dict:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    from app.epub import safe_read_epub, spine_documents_from_book

    path = Path(path_str)
    row: dict = {"book": path.name, "documents": 0,
                 "body_differs": 0, "head_blocks_gained": 0,
                 "whitespace_only": 0, "substantive": 0, "examples": []}
    try:
        book = safe_read_epub(path)
        # `(chapter_id, name, content)` triples, nav already excluded — the
        # pipeline's own spine view, so this measures what the translator sees
        # rather than what the manifest happens to hold.
        docs = spine_documents_from_book(book)[0]
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            # The OPF's own directory, resolved once. **Not a basename guess.**
            # A fallback that matched the first entry with the same basename
            # anywhere in the archive is what made this disagree with the
            # comparison by one book in each direction: a library with 4 067
            # spine documents has more than one `part0001.html`, and the wrong
            # one reads as a text difference that is not there.
            opf_dir = ""
            try:
                found = re.search(rb'full-path="([^"]+)"',
                                  zf.read("META-INF/container.xml"))
                if found:
                    opf_dir = posixpath.dirname(
                        found.group(1).decode("utf-8", "replace"))
            except Exception:  # noqa: BLE001
                pass
            for _cid, name, rebuilt in docs:
                joined = posixpath.normpath(
                    posixpath.join(opf_dir, name)) if opf_dir else name
                target = joined if joined in names else (
                    name if name in names else None)
                if target is None:
                    row["unresolved"] = row.get("unresolved", 0) + 1
                    continue
                raw = zf.read(target)
                row["documents"] += 1
                raw_body, raw_head = _blocks(raw)
                new_body, _new_head = _blocks(rebuilt)
                row["head_blocks_gained"] += len(raw_head)
                if raw_body != new_body:
                    row["body_differs"] += 1
                    squashed_a = "".join(raw_body).replace(" ", "")
                    squashed_b = "".join(new_body).replace(" ", "")
                    if squashed_a == squashed_b:
                        row["whitespace_only"] += 1
                    else:
                        row["substantive"] += 1
                        if len(row["examples"]) < 2:
                            row["examples"].append(_first_diff(raw_body, new_body))
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
    return row


def _first_diff(a: list[str], b: list[str]) -> str:
    for x, y in zip(a, b):
        if x != y:
            return f"raw={x[:60]!r} rebuilt={y[:60]!r}"
    return f"block count {len(a)} vs {len(b)}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--books", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    books = corpus.epubs()
    picked = books[:args.books] if args.books else books
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(one, [str(p) for p in picked], chunksize=4))
    elapsed = time.time() - started

    ok = [r for r in rows if "error" not in r]
    changed = [r for r in ok if r["body_differs"]]
    ws_only = [r for r in changed if r["substantive"] == 0]
    substantive = [r for r in changed if r["substantive"]]
    head = [r for r in ok if r["head_blocks_gained"]]
    result = {
        "_meta": {"corpus": len(books), "sample": len(picked),
                  "jobs": args.jobs, "seconds": round(elapsed, 1)},
        "read": len(ok), "failed": len(rows) - len(ok),
        "documents": sum(r["documents"] for r in ok),
        "books_whose_body_text_changes": len(changed),
        "of_which_whitespace_only": len(ws_only),
        "of_which_substantive": len(substantive),
        "books_with_head_title_blocks": len(head),
        "head_title_blocks": sum(r["head_blocks_gained"] for r in ok),
        "whitespace_only": sorted(r["book"] for r in ws_only),
        "substantive": sorted(r["book"] for r in substantive),
        "substantive_examples": [e for r in substantive for e in r["examples"]][:12],
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=0, ensure_ascii=False,
                                       sort_keys=True), encoding="utf-8")
    print(f"books {len(picked)} · read {len(ok)} · documents {result['documents']} · "
          f"body text changes in {len(changed)} books "
          f"({len(ws_only)} whitespace-only, {len(substantive)} substantive) · "
          f"head-title blocks in {len(head)} books "
          f"({result['head_title_blocks']} blocks) · "
          f"{elapsed:.0f} s on {args.jobs} processes")


if __name__ == "__main__":
    main()
