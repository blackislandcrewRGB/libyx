#!/usr/bin/env python3
"""Can the frontend predict which chapter Preview will translate?

R3 wants a price on the Preview button. The price depends entirely on WHICH
chapter the job picks, and the frontend would have to reproduce that rule from
the assess report. Two known differences make that a question rather than an
assumption:

  * select_preview_chapter classifies WITHOUT toc_title; the assess report
    (and the picker) classifies WITH it. Different skip sets.
  * the assess report coalesces Calibre split fragments into one row; the
    preview job walks raw spine items.

So: simulate the frontend's prediction from exactly the fields the report
carries, and compare it against what the real select_preview_chapter returns.
Disagreement rate decides whether R3 ships.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

from app.epub_backend import documents

from app.epub import (  # noqa: E402
    _build_toc_title_map, chapter_is_non_translatable, read_nav_landmarks, safe_read_epub,
)
from app.jobs import select_preview_chapter  # noqa: E402
from app.translatability import build_chapter_entries  # noqa: E402

THRESHOLD = 1500


def frontend_prediction(entries):
    """What the TS would compute from `lastAssessReport.chapters`: the first
    row the DEFAULTS keep with >= THRESHOLD words, else the longest such row."""
    live = [e for e in entries if not e.default_skip]
    if not live:
        return None
    for e in live:
        if e.words >= THRESHOLD:
            return e
    return max(live, key=lambda e: e.words)


def main():
    uniq = corpus.epubs()[:400]          # 400 books is plenty to see a rate
    print(f"comparing on {len(uniq)} EPUBs…", flush=True)

    res = Counter()
    examples = []
    for n, path in enumerate(uniq, 1):
        if n % 100 == 0:
            print(f"  {n}…", flush=True)
        try:
            book = safe_read_epub(path)
            nav = {i: p for p, (i, _) in enumerate(book.spine)}
            lm = read_nav_landmarks(book)
            toc = _build_toc_title_map(book)
            docs = sorted(documents(book),
                          key=lambda it: nav.get(it.get_id(), 999))
            items = [(it.get_id(), it.get_name(), it.get_content()) for it in docs]
            if not items:
                continue
            classifications = [
                chapter_is_non_translatable(c, landmark_type=lm.get(cid), filename=nm,
                                            toc_title=toc.get(nm), skip_boilerplate=True)
                for cid, nm, c in items
            ]
            entries = build_chapter_entries(items, classifications, toc_map=toc,
                                            toc_tree=book.toc)
            actual, _why, _wc = select_preview_chapter(items, lm)
        except Exception:
            res["error"] += 1
            continue

        pred = frontend_prediction(entries)
        if pred is None:
            res["no prediction possible"] += 1
            continue
        # The prediction names a row; the job names a raw spine item. A row can
        # cover several ids (Calibre splits), so a match is "the job's item is
        # one of the row's ids".
        if actual[0] in pred.ids:
            res["AGREE"] += 1
        else:
            res["DISAGREE"] += 1
            if len(examples) < 12:
                examples.append((path.name, pred.label, pred.words, actual[1]))

    print()
    total = res["AGREE"] + res["DISAGREE"]
    for k, v in res.most_common():
        print(f"  {k:24} {v}")
    if total:
        print(f"\n  agreement: {res['AGREE']}/{total} = {100*res['AGREE']/total:.1f}%")
    if examples:
        print("\n  disagreements:")
        for bk, plabel, pw, afile in examples:
            print(f"    {bk[:44]:46} predicted {plabel!r} ({pw}w) — job took {afile!r}")


if __name__ == "__main__":
    main()
