#!/usr/bin/env python3
"""Measure the `"index"` filename substring skip (bug-hunt finding E1).

`_FILENAME_SUBSTRINGS` in `app/epub.py` contains `"index"` to catch
back-of-book *sakregister* pages. It is applied as a bare **substring** test
against the basename, which also matches the near-universal HTML->EPUB
convention of naming the main content document `index.html` / `index.xhtml`.

This script walks a corpus and reports every spine document whose basename
contains `index`, with the signals that could discriminate a real sakregister
from real prose:

  * spine position (a sakregister is back matter; a converted single-file
    book's `index.html` is the whole book)
  * whether it is the sole spine document
  * body text characters
  * `<a href>` count and link density (index entries are almost all links)
  * whether any layer OTHER than the filename layer would already skip it
    (epub:type, landmark, boilerplate title)

Usage:
    python scripts/measure_index_filename_skip.py "<corpus dir>" [--limit N]
    python scripts/measure_index_filename_skip.py --json out.json "<corpus dir>"
"""
from __future__ import annotations

import argparse
import json
import posixpath
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.epub_backend import documents
from lxml import etree  # noqa: E402

from app.epub import (  # noqa: E402
    _build_toc_title_map,
    chapter_is_non_translatable,
    read_nav_landmarks,
    safe_read_epub,
)


def _body_signals(xhtml: bytes) -> tuple[int, int, int]:
    """(text_chars, a_href_count, block_count) for the <body>."""
    try:
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        root = etree.fromstring(xhtml, parser)
    except Exception:
        return 0, 0, 0
    if root is None:
        return 0, 0, 0
    bodies = root.xpath("//*[local-name()='body']")
    if not bodies:
        return 0, 0, 0
    body = bodies[0]
    # Same element-boundary join as app.epub._body_looks_like_index, so the
    # density reported here is the density the classifier actually sees.
    text = " ".join(t.strip() for t in body.itertext() if t and t.strip())
    hrefs = body.xpath(".//*[local-name()='a'][@href]")
    blocks = body.xpath(
        ".//*[local-name()='p' or local-name()='div' or local-name()='li']"
    )
    return len(text), len(hrefs), len(blocks)


def scan_book(path: Path) -> list[dict]:
    """Return one row per spine document whose basename contains 'index'."""
    book = safe_read_epub(str(path))
    docs = list(documents(book))
    landmarks = read_nav_landmarks(book)
    toc_titles = _build_toc_title_map(book)

    rows: list[dict] = []
    for pos, item in enumerate(docs):
        name = item.file_name or ""
        base = posixpath.basename(name).lower()
        if "index" not in base:
            continue

        content = item.get_content() or b""
        chars, hrefs, blocks = _body_signals(content)
        landmark_type = landmarks.get(item.get_id())
        toc_title = toc_titles.get(item.get_id())

        skip_all, reason_all = chapter_is_non_translatable(
            content,
            landmark_type=landmark_type,
            filename=name,
            toc_title=toc_title,
        )
        # Same call WITHOUT the filename layer: tells us whether any other
        # signal independently classifies this document as non-translatable.
        skip_nofile, reason_nofile = chapter_is_non_translatable(
            content,
            landmark_type=landmark_type,
            filename=None,
            toc_title=toc_title,
        )

        rows.append(
            {
                "book": path.name,
                "item": name,
                "spine_pos": pos,
                "spine_len": len(docs),
                "sole_doc": len(docs) == 1,
                "text_chars": chars,
                "a_href": hrefs,
                "blocks": blocks,
                "link_density": round(hrefs / chars, 5) if chars else 0.0,
                "landmark_type": landmark_type,
                "toc_title": toc_title,
                "skip": skip_all,
                "reason": reason_all,
                "skip_without_filename_layer": skip_nofile,
                "reason_without_filename_layer": reason_nofile,
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", help="directory to walk for .epub files")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", dest="json_out", default="")
    args = ap.parse_args()

    files = sorted(Path(args.corpus).rglob("*.epub"))
    if args.limit:
        files = files[: args.limit]
    print(f"scanning {len(files)} EPUBs", flush=True)

    rows: list[dict] = []
    errors = 0
    for i, f in enumerate(files, 1):
        try:
            rows.extend(scan_book(f))
        except Exception as exc:  # corpus scan: a broken book is data, not a stop
            errors += 1
            rows.append({"book": f.name, "error": f"{type(exc).__name__}: {exc}"})
        if i % 100 == 0:
            print(f"  {i}/{len(files)} …", flush=True)

    hits = [r for r in rows if "error" not in r]
    print(f"\n{len(hits)} 'index'-named spine documents in {len(files)} books "
          f"({errors} unreadable)\n")

    # The two failure shapes from E1.
    sole = [r for r in hits if r["sole_doc"]]
    only_filename = [
        r for r in hits if r["skip"] and not r["skip_without_filename_layer"]
    ]
    print(f"sole spine document (=> AllChaptersSkippedError, book refused): {len(sole)}")
    print(f"skipped ONLY because of the filename layer: {len(only_filename)}\n")

    for r in sorted(only_filename, key=lambda r: -r["text_chars"]):
        pos = f"{r['spine_pos'] + 1}/{r['spine_len']}"
        print(
            f"  {r['text_chars']:>8} chars  {r['a_href']:>5} <a>  "
            f"dens={r['link_density']:<8} spine {pos:<8} "
            f"{r['item']:<34} {r['book'][:52]}"
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
