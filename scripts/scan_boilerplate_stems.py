#!/usr/bin/env python3
"""R1's gate: would adding copyright/marketing stems to the fallback skip
vocabularies catch real pages, and would it ever eat a real chapter?

Protocol copied from the "praise for" extension (app/epub.py:151-157): drive the
REAL classifier, look only at pages it currently KEEPS, and require zero false
positives before a stem ships.

Read-only. Writes one JSON report; touches no EPUB.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

from app.epub_backend import documents

from app.epub import (  # noqa: E402
    EpubParseError,
    _build_toc_title_map,
    chapter_is_non_translatable,
    read_nav_landmarks,
    safe_read_epub,
)
from app.translatability import _chapter_text_info, _resolve_label  # noqa: E402

CORPORA = corpus.roots()
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/copyright_scan.json")

# Candidate stems, EXACT match after normalize — mirrors _BOILERPLATE_TITLE_STEMS'
# own rule. A substring rule here would catch "The Copyright Wars" (a real book).
CANDIDATE_STEMS = {
    "copyright", "copyright page", "copyright notice", "copyright information",
    "copyrights", "imprint", "impressum",
}
# Prefix candidates, for the "{stem} {year/holder}" pattern publishers use.
CANDIDATE_PREFIXES = ("copyright ©", "copyright (c)", "copyright 19", "copyright 20")

# Marketing / house-ad pages. NOTE the filename list below still holds the bare
# "discover" that this scan REJECTED (41 hits, median 2161 words, 22 real
# chapters — books titled "…Rediscovering America", and a chapter called
# "Discover Mode on the Old Playground"). It is kept here deliberately, as
# the regression case: any future edit to these lists should re-run and see it
# fail again. What shipped is the hyphenated "discover-page".
MARKETING_STEMS = {
    "about the publisher", "newsletter", "newsletter signup", "sign up",
    "discover more", "discover", "back ad", "backad", "ad card", "also available",
    "an invitation from the publisher", "join our mailing list",
}
MARKETING_FILENAME_SUBSTRINGS = (
    "discover", "newsletter", "backad", "back_ad", "back-ad", "signup", "sign_up",
    "housead", "house_ad", "promo",
)
COPYRIGHT_FILENAME_SUBSTRINGS = ("copyright", "copyrite", "imprint", "_cop.", "cop.x")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


# Textual fingerprints of a genuine rights page — used ONLY to sanity-check the
# matches, never to classify. If a title match has none of these AND runs long,
# it is a suspected false positive and gets reported individually.
RIGHTS_MARKERS = (
    "all rights reserved", "no part of this", "work of fiction",
    "isbn", "published by", "first published", "penguin", "harpercollins",
    "reproduced", "without permission", "©", "(c)", "library of congress",
)


def main() -> None:
    files: list[Path] = []
    for root in CORPORA:
        if root.exists():
            files.extend(sorted(root.rglob("*.epub")))
    # Same book can sit in both trees; scan each path once.
    seen_names: set[str] = set()
    uniq: list[Path] = []
    for f in files:
        if f.name not in seen_names:
            seen_names.add(f.name)
            uniq.append(f)
    files = uniq
    print(f"scanning {len(files)} EPUBs…", flush=True)

    stats = Counter()
    # Pages the classifier KEEPS today, bucketed by normalized title.
    kept_titles = Counter()
    kept_examples: dict[str, list[dict]] = defaultdict(list)
    hits = {"copyright_title": [], "copyright_prefix": [], "copyright_filename": [],
            "marketing_title": [], "marketing_filename": []}
    suspects: list[dict] = []
    rule_counts = Counter()
    rule_fp = Counter()   # per-rule suspected false positives

    for n, path in enumerate(files, 1):
        if n % 100 == 0:
            print(f"  {n}/{len(files)}…", flush=True)
        try:
            book = safe_read_epub(path)
        except (EpubParseError, Exception):
            stats["parse_error"] += 1
            continue
        stats["books"] += 1
        try:
            nav_order = {iid: pos for pos, (iid, _) in enumerate(book.spine)}
            landmarks_map = read_nav_landmarks(book)
            toc_map = _build_toc_title_map(book)
            docs = sorted(documents(book),
                          key=lambda it: nav_order.get(it.get_id(), 999))
        except Exception:
            stats["nav_error"] += 1
            continue

        for item in docs:
            cid, name = item.get_id(), item.get_name()
            try:
                content = item.get_content()
            except Exception:
                continue
            stats["docs"] += 1
            try:
                skip, reason = chapter_is_non_translatable(
                    content, landmark_type=landmarks_map.get(cid), filename=name,
                    toc_title=toc_map.get(name), skip_boilerplate=True)
            except Exception:
                continue
            if skip:
                stats["already_skipped"] += 1
                continue
            stats["kept"] += 1

            # What the picker would SHOW for this row.
            try:
                heading, preview, words = _chapter_text_info(content)
                label = _resolve_label(cid, name, toc_map.get(name), heading)
            except Exception:
                continue
            t = norm(label)
            kept_titles[t] += 1
            if len(kept_examples[t]) < 3:
                kept_examples[t].append(
                    {"book": path.name, "file": name, "words": words,
                     "preview": (preview or "")[:160]})

            body = content.decode("utf-8", "ignore").lower()
            marks = [m for m in RIGHTS_MARKERS if m in body]
            rec = {"book": path.name, "file": name, "title": label, "words": words,
                   "markers": len(marks), "preview": (preview or "")[:200]}

            fired: list[str] = []
            if t in CANDIDATE_STEMS:
                fired.append(f"stem:{t}")
                hits["copyright_title"].append(rec)
            for pre in CANDIDATE_PREFIXES:
                if t.startswith(pre):
                    fired.append(f"prefix:{pre}")
                    hits["copyright_prefix"].append(rec)
                    break
            for sub in COPYRIGHT_FILENAME_SUBSTRINGS:
                if sub in name.lower():
                    fired.append(f"copfile:{sub}")
                    hits["copyright_filename"].append(rec)
                    break
            if t in MARKETING_STEMS:
                fired.append(f"mktstem:{t}")
                hits["marketing_title"].append(rec)
            for sub in MARKETING_FILENAME_SUBSTRINGS:
                if sub in name.lower():
                    fired.append(f"mktfile:{sub}")
                    hits["marketing_filename"].append(rec)
                    break
            rec["rules"] = fired
            matched = bool(fired)
            for r in fired:
                rule_counts[r] += 1
                if words > 800 and len(marks) < 2:
                    rule_fp[r] += 1

            # A match that reads like a real chapter is the thing that must be
            # zero: long, and carrying none of the rights-page fingerprints.
            if matched and words > 800 and len(marks) < 2:
                suspects.append(rec)

    report = {
        "stats": dict(stats),
        "hits": {k: len(v) for k, v in hits.items()},
        "suspected_false_positives": suspects,
        "rule_counts": dict(rule_counts),
        "rule_false_positives": dict(rule_fp),
        "all_hits": hits,
        "top_kept_titles": kept_titles.most_common(60),
        "top_kept_examples": {t: kept_examples[t] for t, _ in kept_titles.most_common(30)},
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n── stats ──")
    for k, v in stats.items():
        print(f"  {k:18} {v}")
    print("\n── candidate hits (pages currently KEPT) ──")
    for k, v in hits.items():
        print(f"  {k:22} {len(v)}")
    print("\n── per rule: hits / suspected false positives ──")
    for r, c in rule_counts.most_common():
        fp = rule_fp.get(r, 0)
        flag = "  ← UNSAFE" if fp else ""
        print(f"  {r:28} {c:5}   fp={fp}{flag}")
    print(f"\n  suspected false positives: {len(suspects)}")
    for s in suspects[:15]:
        print(f"    ! {s['title']!r} — {s['words']}w, {s['markers']} markers — {s['book']}")
    print(f"\nreport → {OUT}")


if __name__ == "__main__":
    main()
