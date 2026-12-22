"""Do embedded fonts, their CSS and `encryption.xml` survive Libyx's writer?

Read-only probe for `docs/SCRIPT_COVERAGE_INVESTIGATION.md` (Q4b/c, Q5).
Two measurements, both from bytes on disk rather than from reading the writer:

  1. **The production pair over a book list** — `app.epub.safe_read_epub` →
     `app.epub.epub_safe_write(target_language=…)`, which is the path every
     translation takes minus the translated text. For each book: are the font
     entries byte-identical, the CSS entries byte-identical, is
     `META-INF/encryption.xml` still there and unchanged, did the identifier
     the OPF names move.
  2. **Delivered outputs already on disk** — every work directory under the
     app's data dir that holds both `source.epub` and a delivered `*.epub`.
     Same comparisons, plus: which stylesheet the colophon links, and which
     backend `production_summary.json` says wrote the file.

Runs under the project venv. Writes go to a temporary directory and are
deleted; nothing is kept but the JSON summary.

    LIBYX_CORPUS=<shelf> .venv/bin/python scripts/diag/font_survival.py \
        --list <file with one path per line> --out <file.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import posixpath
import re
import sys
import tempfile
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FONT_EXT = (".ttf", ".otf", ".woff", ".woff2", ".ttc")
ENC = "META-INF/encryption.xml"
_UID_ATTR = re.compile(rb'unique-identifier\s*=\s*"([^"]*)"')
_IDENT = re.compile(rb"<dc:identifier([^>]*)>([^<]*)</dc:identifier>", re.I)


def _opf_bytes(zf: zipfile.ZipFile) -> tuple[str, bytes]:
    container = zf.read("META-INF/container.xml").decode("utf-8", "replace")
    m = re.search(r'full-path="([^"]+)"', container)
    name = m.group(1) if m else ""
    return name, (zf.read(name) if name in zf.namelist() else b"")


def _named_identifier(opf: bytes) -> str:
    m = _UID_ATTR.search(opf)
    wanted = m.group(1).decode("utf-8", "replace") if m else ""
    for attrs, value in _IDENT.findall(opf):
        idm = re.search(rb'id\s*=\s*"([^"]*)"', attrs)
        if idm and idm.group(1).decode("utf-8", "replace") == wanted:
            return value.decode("utf-8", "replace").strip()
    return ""


def _digests(zf: zipfile.ZipFile, pred) -> dict[str, str]:
    return {n: hashlib.sha256(zf.read(n)).hexdigest()
            for n in zf.namelist() if pred(n)}


def compare(source: Path, output: Path) -> dict:
    row: dict = {}
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(output) as b:
        # Matched by BASENAME, not by zip name: the previous backend re-rooted
        # every book under `EPUB/`, so a name-keyed comparison reports every
        # entry of an ebooklib-era output as missing (measured on the first
        # run of this probe). Identity is then a content question.
        fa = _digests(a, lambda n: n.lower().endswith(FONT_EXT))
        fb = _digests(b, lambda n: n.lower().endswith(FONT_EXT))
        fb_by_base = {posixpath.basename(n): h for n, h in fb.items()}
        row["fonts_source"] = len(fa)
        row["fonts_output"] = len(fb)
        row["fonts_identical"] = sum(1 for n, h in fa.items()
                                     if fb_by_base.get(posixpath.basename(n)) == h)
        row["fonts_missing"] = sorted(posixpath.basename(n) for n in fa
                                      if posixpath.basename(n) not in fb_by_base)
        row["fonts_same_name_other_bytes"] = sum(
            1 for n, h in fa.items()
            if posixpath.basename(n) in fb_by_base and fb_by_base[posixpath.basename(n)] != h)
        row["fonts_renamed"] = sum(1 for n in fa if n not in fb and posixpath.basename(n) in fb_by_base)
        ca = _digests(a, lambda n: n.lower().endswith(".css"))
        cb = _digests(b, lambda n: n.lower().endswith(".css"))
        cb_by_base = {posixpath.basename(n): h for n, h in cb.items()}
        row["css_source"] = len(ca)
        row["css_identical"] = sum(1 for n, h in ca.items()
                                   if cb_by_base.get(posixpath.basename(n)) == h)
        row["css_missing"] = sum(1 for n in ca if posixpath.basename(n) not in cb_by_base)
        row["css_changed"] = sorted(posixpath.basename(n) for n, h in ca.items()
                                    if posixpath.basename(n) in cb_by_base
                                    and cb_by_base[posixpath.basename(n)] != h)
        row["css_added"] = sorted(bn for bn in cb_by_base
                                  if bn not in {posixpath.basename(n) for n in ca})
        row["enc_source"] = ENC in a.namelist()
        row["enc_output"] = ENC in b.namelist()
        row["enc_identical"] = (row["enc_source"] and row["enc_output"]
                                and a.read(ENC) == b.read(ENC))
        _, oa = _opf_bytes(a)
        _, ob = _opf_bytes(b)
        row["uid_source"] = _named_identifier(oa)
        row["uid_output"] = _named_identifier(ob)
        row["uid_moved"] = row["uid_source"] != row["uid_output"]
        # the colophon, if the output carries one
        col = [n for n in b.namelist() if "colophon" in n.lower() and n.lower().endswith((".xhtml", ".html"))]
        row["colophon"] = None
        if col:
            doc = b.read(col[0]).decode("utf-8", "replace")
            links = re.findall(r'<link[^>]+href="([^"]+)"', doc)
            styles = re.findall(r"font-family\s*:\s*([^;}<]+)", doc)
            row["colophon"] = {"entry": posixpath.basename(col[0]), "links": links,
                               "inline_font_family": styles[:3],
                               "links_book_css": any(posixpath.basename(l) in {posixpath.basename(c) for c in ca} for l in links)}
        # every content document carries a lang / xml:lang on <html>? (D-187)
        docs = [n for n in b.namelist() if n.lower().endswith((".xhtml", ".html")) and "nav" not in n.lower()]
        stamped = 0
        for n in docs:
            head = b.read(n)[:2000]
            if re.search(rb"<html[^>]*\slang=", head) or re.search(rb"<html[^>]*xml:lang=", head):
                stamped += 1
        row["docs"] = len(docs)
        row["docs_lang_stamped"] = stamped
    return row


def one(path_str: str) -> dict:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    from app.epub import epub_safe_write, safe_read_epub

    path = Path(path_str)
    row: dict = {"book": path.name}
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.epub"
        try:
            book = safe_read_epub(path)
            epub_safe_write(book, out, target_language="Tamil")
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {str(exc)[:100]}"
            return row
        row.update(compare(path, out))
    return row


def delivered(root: Path) -> list[dict]:
    rows = []
    for d in sorted(root.iterdir()):
        src = d / "source.epub"
        outs = [p for p in d.glob("*.epub") if p.name != "source.epub"]
        if not src.is_file() or not outs:
            continue
        summary = d / "production_summary.json"
        backend = "?"
        if summary.is_file():
            try:
                backend = json.loads(summary.read_text()).get("epub_backend", "unrecorded")
            except Exception:  # noqa: BLE001
                backend = "unreadable"
        for out in outs:
            try:
                row = compare(src, out)
            except Exception as exc:  # noqa: BLE001
                row = {"error": f"{type(exc).__name__}: {str(exc)[:80]}"}
            row["work_dir"] = d.name
            row["backend"] = backend
            rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", type=Path, help="books for the production-pair arm, one path per line")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--data-dir", type=Path,
                    default=Path.home() / "Library/Application Support/Libyx")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    started = time.time()
    result: dict = {"meta": {}}
    if args.list:
        books = [l.strip() for l in args.list.read_text().splitlines() if l.strip()]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            result["production_pair"] = list(pool.map(one, books, chunksize=2))
        result["meta"]["production_pair_books"] = len(books)
    result["delivered"] = delivered(args.data_dir)
    result["meta"]["delivered_outputs"] = len(result["delivered"])
    result["meta"]["elapsed_s"] = round(time.time() - started, 1)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=0))
    print(f"production-pair {result['meta'].get('production_pair_books', 0)} books, "
          f"delivered {len(result['delivered'])} outputs, {result['meta']['elapsed_s']}s → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
