#!/usr/bin/env python3
"""Scan a corpus of EPUBs against the Libyx translation preflight.

Drives the REAL pipeline functions (app.epub) so results match exactly what
a job would do at preflight time. Emits a JSON report + a human summary.

Categories (mirrors jobs.py preflight at jobs.py:1573-1656):
  - parse_error          -> EpubParseError (ebooklib can't open; HARD FAIL)
  - empty_book           -> EmptyBookError (no ITEM_DOCUMENT; HARD FAIL)
  - all_skipped          -> AllChaptersSkippedError (HARD FAIL)
  - unreachable_prose    -> UnreachableProseError (HARD FAIL, silent-loss guard)
  - fixed_layout         -> warning only (layout lost)
  - large_chapters       -> warning only (cost/latency/truncation risk)
Extra diagnostics (not in preflight, but translation-relevant):
  - drm / encryption     -> encryption.xml present (DRM or font obfuscation)
  - mathml               -> top-level <math> count (pass-through, not translated)
  - ncx_only / no_nav    -> navigation source
"""
from __future__ import annotations

import json
import sys
import traceback
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.epub_backend import documents

from app.epub import (  # noqa: E402
    EpubParseError,
    chapter_is_non_translatable,
    find_chapters_with_unreachable_prose,
    find_large_chapters,
    is_fixed_layout,
    read_nav_landmarks,
    safe_read_epub,
    _build_toc_title_map,
)


def _encryption_info(path: Path) -> tuple[bool, bool]:
    """(has_encryption_xml, looks_like_full_drm).

    META-INF/encryption.xml is used both for Adobe/font obfuscation AND
    real DRM. We can't fully tell apart without parsing, but a heuristic:
    if encryption.xml references a content document (not just fonts) it is
    likely DRM. Keep it simple: report presence + whether any .xhtml/.html
    is named inside.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            if "META-INF/encryption.xml" not in names:
                return False, False
            data = zf.read("META-INF/encryption.xml").decode("utf-8", "replace").lower()
            drm = (".xhtml" in data or ".html" in data or ".htm" in data
                   or "content" in data)
            return True, drm
    except Exception:
        return False, False


def _mathml_count(doc_items: list[tuple[str, str, bytes]]) -> int:
    n = 0
    for _cid, _name, content in doc_items:
        # Cheap byte scan; good enough for a flag.
        n += content.count(b"<math") + content.count(b"<m:math")
    return n


def scan_one(path: Path) -> dict:
    rec: dict = {"path": str(path), "name": path.name, "flags": []}

    has_enc, drm = _encryption_info(path)
    if has_enc:
        rec["flags"].append("drm_or_obfuscation" if drm else "font_obfuscation")
        rec["encryption_xml"] = True

    try:
        book = safe_read_epub(path)
    except EpubParseError as exc:
        rec["flags"].append("parse_error")
        rec["error"] = f"{type(exc.original).__name__}: {exc.original}"
        return rec
    except Exception as exc:  # defensive: anything safe_read_epub didn't wrap
        rec["flags"].append("parse_error")
        rec["error"] = f"UNWRAPPED {type(exc).__name__}: {exc}"
        return rec

    try:
        nav_order = {item_id: pos for pos, (item_id, _) in enumerate(book.spine)}
        landmarks_map = read_nav_landmarks(book)
        toc_map = _build_toc_title_map(book)

        if is_fixed_layout(book):
            rec["flags"].append("fixed_layout")

        doc_items: list[tuple[str, str, bytes]] = []
        for item in sorted(
            documents(book),
            key=lambda it: nav_order.get(it.get_id(), 999),
        ):
            doc_items.append((item.get_id(), item.get_name(), item.get_content()))

        rec["n_docs"] = len(doc_items)

        if not doc_items:
            rec["flags"].append("empty_book")
            return rec

        skip_classifications = [
            chapter_is_non_translatable(
                content,
                landmark_type=landmarks_map.get(cid),
                filename=name,
                toc_title=toc_map.get(name),
                skip_boilerplate=True,
            )
            for cid, name, content in doc_items
        ]
        n_skipped = sum(1 for s, _ in skip_classifications if s)
        rec["n_skipped"] = n_skipped

        if n_skipped == len(doc_items):
            rec["flags"].append("all_skipped")
            return rec

        unreachable = find_chapters_with_unreachable_prose(doc_items, landmarks_map)
        if unreachable:
            rec["flags"].append("unreachable_prose")
            rec["unreachable"] = [
                {"name": name, "chars": chars} for _cid, name, chars in unreachable
            ]

        large = find_large_chapters(doc_items, landmarks_map)
        if large:
            rec["flags"].append("large_chapters")
            rec["large_chapters"] = [
                {"name": name, "kb": kb, "batches": batches}
                for _cid, name, kb, batches in large
            ]
            rec["max_chapter_kb"] = max(kb for _c, _n, kb, _b in large)

        mc = _mathml_count(doc_items)
        if mc:
            rec["flags"].append("mathml")
            rec["mathml_count"] = mc

    except Exception as exc:
        rec["flags"].append("scan_crash")
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()

    return rec


def main() -> None:
    root = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("corpus_scan.json")
    epubs = sorted(root.rglob("*.epub"))
    print(f"Scanning {len(epubs)} EPUBs under {root} ...", file=sys.stderr)

    records = []
    for i, p in enumerate(epubs, 1):
        records.append(scan_one(p))
        if i % 50 == 0:
            print(f"  {i}/{len(epubs)}", file=sys.stderr)

    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=1))
    print(f"Wrote {out_path} ({len(records)} records)", file=sys.stderr)

    # Console summary
    from collections import Counter
    flag_counts: Counter = Counter()
    for r in records:
        for f in r["flags"]:
            flag_counts[f] += 1
    print("\n=== FLAG SUMMARY ===", file=sys.stderr)
    for flag, n in flag_counts.most_common():
        print(f"  {flag:24s} {n}", file=sys.stderr)
    clean = sum(1 for r in records if not r["flags"])
    print(f"  {'(no flags)':24s} {clean}", file=sys.stderr)


if __name__ == "__main__":
    main()
