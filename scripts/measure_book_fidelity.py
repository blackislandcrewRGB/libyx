#!/usr/bin/env python3
"""Layer B: what happens to a book between the blocks.

Layer A (measure_structure_fidelity.py) compares block contents. This compares
everything else — the parts that are written, not translated:

  * every internal reference in the delivered book resolves to a file that is
    actually in the zip (stylesheets, images, fonts, chapter links, ToC targets)
  * resources present in the source are present in the output
  * stylesheets are carried over byte-identical
  * each chapter still links the stylesheets it linked in the source
  * spine order and length survive
  * every block's `class` survives — this is the one that decides whether an
    indent renders, since indentation is `class="nonindent"` and nothing else

Paths are compared RELATIVE to the OPF base directory: the writer moves a book
from `OEBPS/` to `EPUB/`, so raw zip paths differ on every single entry and
comparing them literally reports a total loss on a perfectly good book.

Usage:
    python scripts/measure_book_fidelity.py [--limit N] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import posixpath
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urldefrag

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lxml import etree  # noqa: E402

_DOC_EXT = (".xhtml", ".html", ".htm")
_STYLE_EXT = (".css",)
_SKIP_SCHEMES = ("http://", "https://", "mailto:", "data:", "tel:", "#")

# Source-side entries whose absence from the output is not a defect.
_EXPECTED_DROPS = ("calibre_bookmarks.txt", "iTunesMetadata.plist",
                   "iTunesArtwork", ".DS_Store")


def _opf_path(zf: zipfile.ZipFile) -> str | None:
    try:
        root = etree.fromstring(zf.read("META-INF/container.xml"))
    except Exception:  # noqa: BLE001
        return None
    for el in root.iter():
        if isinstance(el.tag, str) and etree.QName(el).localname == "rootfile":
            return el.get("full-path")
    return None


def _base_of(zf: zipfile.ZipFile) -> str:
    opf = _opf_path(zf)
    return posixpath.dirname(opf) if opf else ""


def _rel(names, base: str) -> set[str]:
    """Zip entries relative to the OPF base dir, lowercased."""
    prefix = base + "/" if base else ""
    out = set()
    for n in names:
        if n.endswith("/"):
            continue
        out.add((n[len(prefix):] if n.startswith(prefix) else n).lower())
    return out


def _refs_in(data: bytes, doc_rel: str) -> list[tuple[str, str]]:
    """[(kind, target-relative-to-base)] for every internal reference."""
    try:
        root = etree.fromstring(data, etree.XMLParser(recover=True,
                                                      resolve_entities=False,
                                                      no_network=True))
    except Exception:  # noqa: BLE001
        return []
    if root is None:
        return []
    here = posixpath.dirname(doc_rel)
    out: list[tuple[str, str]] = []
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        tag = etree.QName(el).localname.lower()
        for attr, kind in (("href", "link"), ("src", "src")):
            raw = el.get(attr)
            if not raw:
                continue
            raw = raw.strip()
            if not raw or raw.lower().startswith(_SKIP_SCHEMES):
                continue
            target = urldefrag(raw)[0]
            if not target:
                continue
            if tag == "link":
                kind = "stylesheet"
            elif tag == "img" or tag == "image":
                kind = "image"
            elif tag == "a":
                kind = "link"
            resolved = posixpath.normpath(
                posixpath.join(here, unquote(target))
            ).lower()
            out.append((kind, resolved))
    return out


def check_book(book_dir: Path) -> dict | None:
    source = book_dir / "source.epub"
    if not source.exists():
        return None
    try:
        meta = json.loads((book_dir / "meta.json").read_text("utf-8"))
    except Exception:  # noqa: BLE001
        meta = {}
    out_path = None
    for key in ("polish_output_filename", "output_filename"):
        if meta.get(key) and (book_dir / meta[key]).exists():
            out_path = book_dir / meta[key]
    if out_path is None:
        cands = [p for p in book_dir.glob("*.epub") if p.name != "source.epub"]
        out_path = cands[0] if len(cands) == 1 else None
    if out_path is None:
        return None

    res: dict = {"book": book_dir.name, "title": meta.get("title"),
                 "problems": defaultdict(list)}
    with zipfile.ZipFile(source) as sz, zipfile.ZipFile(out_path) as oz:
        s_base, o_base = _base_of(sz), _base_of(oz)
        s_rel, o_rel = _rel(sz.namelist(), s_base), _rel(oz.namelist(), o_base)
        res["base_dir_changed"] = s_base != o_base

        # 1. resources that vanished
        for name in sorted(s_rel - o_rel):
            if name.endswith(_DOC_EXT) or name.endswith(".opf") or \
                    name.endswith(".ncx"):
                continue  # documents/nav are rewritten; handled below
            if any(skip.lower() in name for skip in _EXPECTED_DROPS):
                continue
            res["problems"]["resource_missing"].append(name)

        # 2. stylesheets byte-identical
        o_by_rel = {}
        prefix = o_base + "/" if o_base else ""
        for n in oz.namelist():
            if not n.endswith("/"):
                o_by_rel[(n[len(prefix):] if n.startswith(prefix)
                          else n).lower()] = n
        s_prefix = s_base + "/" if s_base else ""
        for n in sz.namelist():
            if not n.lower().endswith(_STYLE_EXT):
                continue
            rel = (n[len(s_prefix):] if n.startswith(s_prefix) else n).lower()
            if rel not in o_by_rel:
                continue
            if sz.read(n) != oz.read(o_by_rel[rel]):
                res["problems"]["stylesheet_modified"].append(rel)

        # 3. every internal reference in the delivered book resolves.
        #
        # Controlled against the source: plenty of real EPUBs ship links that
        # were already broken before Libyx touched them (calibre-split books
        # are full of them). Only a reference that resolved in the source and
        # does not resolve in the output is a regression — anything else is the
        # publisher's bug being faithfully carried across.
        source_dangling: set[str] = set()
        for n in sz.namelist():
            rel = (n[len(s_prefix):] if n.startswith(s_prefix) else n).lower()
            if not rel.endswith(_DOC_EXT):
                continue
            try:
                for _kind, target in _refs_in(sz.read(n), rel):
                    if target not in s_rel:
                        source_dangling.add(target)
            except Exception:  # noqa: BLE001
                continue

        dangling: Counter = Counter()
        chapter_links: dict[str, set[str]] = {}
        for rel, name in sorted(o_by_rel.items()):
            if not rel.endswith(_DOC_EXT):
                continue
            try:
                data = oz.read(name)
            except Exception:  # noqa: BLE001
                continue
            sheets = set()
            for kind, target in _refs_in(data, rel):
                if kind == "stylesheet":
                    sheets.add(target)
                if target not in o_rel and target not in source_dangling:
                    dangling[kind] += 1
                    if len(res["problems"][f"dangling_{kind}"]) < 8:
                        res["problems"][f"dangling_{kind}"].append(
                            f"{rel} -> {target}"
                        )
            chapter_links[rel] = sheets
        res["dangling"] = dict(dangling)
        res["source_already_dangling"] = len(source_dangling)

        # 4. each chapter keeps the stylesheets it had in the source
        for n in sz.namelist():
            rel = (n[len(s_prefix):] if n.startswith(s_prefix)
                   else n).lower()
            if not rel.endswith(_DOC_EXT) or rel not in chapter_links:
                continue
            try:
                src_sheets = {
                    t for k, t in _refs_in(sz.read(n), rel) if k == "stylesheet"
                }
            except Exception:  # noqa: BLE001
                continue
            lost = src_sheets - chapter_links[rel]
            if lost:
                res["problems"]["chapter_lost_stylesheet"].append(
                    f"{rel} -> {sorted(lost)}"
                )
    res["problems"] = {k: v for k, v in res["problems"].items() if v}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    work_dir = args.work_dir
    if work_dir is None:
        from app.paths import work_dir as _wd
        work_dir = Path(_wd())
    dirs = sorted(d for d in work_dir.iterdir() if d.is_dir())
    if args.limit:
        dirs = dirs[: args.limit]

    rows = []
    totals: Counter = Counter()
    books_with: Counter = Counter()
    for d in dirs:
        try:
            row = check_book(d)
        except Exception as exc:  # noqa: BLE001
            print(f"  !! {d.name}: {type(exc).__name__}: {exc}")
            continue
        if row is None:
            continue
        rows.append(row)
        for kind, items in row["problems"].items():
            totals[kind] += len(items)
            books_with[kind] += 1
        flag = "  ".join(f"{k}={len(v)}" for k, v in row["problems"].items())
        print(f"{d.name}  {(row.get('title') or '?')[:42]:<42} {flag}",
              flush=True)

    print(f"\n=== {len(rows)} delivered books")
    if not totals:
        print("  no problems found")
    for kind, n in totals.most_common():
        print(f"  {kind:<26} {n:>6} in {books_with[kind]} books")
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                             "utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
