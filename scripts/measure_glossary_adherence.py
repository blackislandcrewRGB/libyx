#!/usr/bin/env python3
"""Did a finished translation use the target forms its glossary specified?

Block-aligns a source EPUB against its Libyx translation, then measures, per
OCCURRENCE, whether each glossary term's suggested form reached the page. A
book-level "does the Swedish form appear anywhere" count cannot tell a term
rendered consistently from one rendered right twice and wrong nine times.

The natural control comes free from `min_term_occurrences`: terms at or above
the threshold were SENT to the model, terms below it were filtered out of the
prompt by `translator.prune_and_rank_glossary`. Both groups carry a suggested
form in storage, from the same extraction of the same book. The only difference
is whether the model was told.

    python scripts/measure_glossary_adherence.py <epub_id> <source.epub> <translated.epub>

Reads glossary.json + glossary_occurrences.json from the book's work dir.

KNOWN LIMITS, and they all push the measured rate DOWN:

* Adherence is not consistency. `The Crimson Guard` scored 0/25 against the
  suggested `Det karmosinröda gardet` because the model chose `Scharlakansgardet`
  — every single time. Correct, consistent, and counted as a failure here.
* Terms that are also ordinary words (`Blade`, `Chance`, `soul`) match every
  ordinary use in the source, and those blocks have no reason to carry the
  proper-noun rendering.
* Target matching is stem-based (Swedish inflects by suffix), so a multi-word
  form the model reordered or compounded can be missed.

Treat the output as a floor and a magnitude, never a precise rate.
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.epub_backend import documents
from lxml import etree                                       # noqa: E402

from app.epub import safe_read_epub                          # noqa: E402
from app.paths import work_dir                               # noqa: E402

# Block-level elements. A container that holds other blocks is skipped so a
# <div> wrapping <p>s cannot double-count its children's text.
_BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "div"}

# Function words that must not drive a stem match on their own.
_STOP = {"the", "a", "an", "of", "och", "en", "ett", "den", "det", "de", "i", "av"}

_WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)


def blocks(path: str) -> dict[str, list[str]]:
    """{document name: [block text, ...]} in document order."""
    book = safe_read_epub(path)
    out: dict[str, list[str]] = {}
    for item in documents(book):
        try:
            root = etree.fromstring(item.get_content(), etree.HTMLParser())
        except Exception:
            continue
        texts = []
        for el in root.iter():
            if el.tag is etree.Comment:
                continue
            if etree.QName(el).localname.lower() not in _BLOCK_TAGS:
                continue
            if any(c.tag is not etree.Comment
                   and etree.QName(c).localname.lower() in _BLOCK_TAGS
                   for c in el.iter() if c is not el):
                continue
            txt = " ".join("".join(el.itertext()).split())
            if txt:
                texts.append(txt)
        out[item.get_name()] = texts
    return out


def align(src: str, tgt: str) -> tuple[list[tuple[str, str]], list[tuple[str, int, int]]]:
    """Block pairs from documents whose block counts match, plus the mismatches."""
    s, t = blocks(src), blocks(tgt)
    shared = [k for k in s if k in t]
    ok = [k for k in shared if len(s[k]) == len(t[k])]
    bad = [(k, len(s[k]), len(t[k])) for k in shared if len(s[k]) != len(t[k])]
    return [(s[k][i], t[k][i]) for k in ok for i in range(len(s[k]))], bad


def stem(word: str) -> str:
    """Leading 75 % of a word, floor 4. Swedish inflects by suffix."""
    w = word.lower()
    return w[:max(4, int(len(w) * 0.75))]


def form_present(text: str, form: str) -> bool:
    low = text.lower()
    words = [w for w in re.findall(r"[^\W\d_]+", form) if w.lower() not in _STOP]
    return bool(words) and all(stem(w) in low for w in words)


def term_in(text: str, term: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I) is not None


def alignment_quality(pairs, names) -> tuple[int, int]:
    """Character names survive translation nearly verbatim, so they are a
    language-independent anchor for whether a pair really corresponds."""
    anchors = [n for n in names if len(n) >= 5 and " " not in n]
    hit = tot = 0
    for s, t in pairs:
        present = [n for n in anchors if term_in(s, n)]
        tot += len(present)
        hit += sum(1 for n in present if n.lower() in t.lower())
    return hit, tot


def measure(pairs, entries, occ) -> list[tuple]:
    rows = []
    for e in entries:
        term = (e.get("term") or "").strip()
        form = (e.get("suggested_translation") or "").strip()
        if not term or not form:
            continue
        hits = tot = kept_en = 0
        for src, tgt in pairs:
            if not term_in(src, term):
                continue
            tot += 1
            if form_present(tgt, form):
                hits += 1
            elif term_in(tgt, term):
                kept_en += 1
        if tot:
            rows.append((term, form, hits, kept_en, tot, occ.get(term, 0)))
    return rows


def report(label: str, rows: list[tuple]) -> None:
    if not rows:
        print(f"\n=== {label}: nothing measurable ===")
        return
    hit = sum(r[2] for r in rows)
    en = sum(r[3] for r in rows)
    tot = sum(r[4] for r in rows)
    print(f"\n=== {label} ===")
    print(f"  terms with a target form and >=1 aligned occurrence: {len(rows)}")
    print(f"  used the glossary form : {hit:>5}/{tot} = {hit/tot:6.1%}")
    print(f"  kept the ENGLISH term  : {en:>5}/{tot} = {en/tot:6.1%}")
    print(f"  something else         : {tot-hit-en:>5}/{tot} = {(tot-hit-en)/tot:6.1%}")
    print(f"  rendered as specified EVERY time: "
          f"{sum(1 for r in rows if r[2] == r[4])} of {len(rows)}")
    print(f"  form never appears at all       : "
          f"{sum(1 for r in rows if r[2] == 0)} of {len(rows)}")


def by_frequency(pairs, entries, occ, threshold) -> None:
    """Controls the obvious confound: is it the glossary, or just that sent terms
    are the frequent ones? Flat bins mean the glossary."""
    bins = [(4, 5), (6, 9), (10, 19), (20, 49), (50, 10 ** 9)]
    agg = {b: [0, 0, 0] for b in bins}
    for e in entries:
        term = (e.get("term") or "").strip()
        form = (e.get("suggested_translation") or "").strip()
        n = occ.get(term, 0)
        if not term or not form or n < threshold:
            continue
        b = next((b for b in bins if b[0] <= n <= b[1]), None)
        if b is None:
            continue
        for s, t in pairs:
            if term_in(s, term):
                agg[b][1] += 1
                agg[b][0] += int(form_present(t, form))
        agg[b][2] += 1
    print("\n=== Adherence by occurrence count, WITHIN the sent group ===")
    for b in bins:
        h, tt, n = agg[b]
        if tt:
            lab = f"{b[0]}-{b[1]}x" if b[1] < 10 ** 9 else f"{b[0]}x+"
            print(f"  {lab:>8}: {n:>3} terms  {h:>4}/{tt:<4} = {h/tt:6.1%}")


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    epub_id, src, tgt = sys.argv[1], sys.argv[2], sys.argv[3]
    root = work_dir() / epub_id
    gloss = json.loads((root / "glossary.json").read_text(encoding="utf-8"))
    occ = json.loads(
        (root / "glossary_occurrences.json").read_text(encoding="utf-8"))["terms"]
    threshold = int(gloss.get("min_term_occurrences") or 2)

    pairs, bad = align(src, tgt)
    hit, tot = alignment_quality(pairs, gloss.get("names", []))
    print(f"aligned block pairs: {len(pairs):,}")
    for k, a, b in bad:
        print(f"  UNALIGNED {k}: {a} source blocks -> {b}")
    print(f"alignment quality (name anchors recovered): "
          f"{hit}/{tot} = {hit/tot:.1%}" if tot else "no anchors")
    print(f"threshold in force: terms occurring >={threshold}x were sent")

    terms = gloss["terms"]
    sent = [e for e in terms if occ.get((e.get("term") or "").strip(), 0) >= threshold]
    held = [e for e in terms
            if 2 <= occ.get((e.get("term") or "").strip(), 0) < threshold]
    report("SENT to the model", measure(pairs, sent, occ))
    report("HELD BACK by the threshold (control)", measure(pairs, held, occ))
    by_frequency(pairs, terms, occ, threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
