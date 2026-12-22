#!/usr/bin/env python3
"""Did a term change form PART-WAY THROUGH the book?

The shipped adherence panel (`src/compare-glossary.ts`) already answers two
questions: did the model use the glossary's form, and did the book settle on one
form of its own. Both are book-wide shares. Neither can say *when* — a term that
was right for twenty chapters and then slid drowns in an average that still
looks respectable, and "a character's name changes half-way through" is the most
retold complaint in the community corpus (docs/IDEATION_PASS_1B_EXTERNAL.md S1).

This measures whether that failure is real in the library, and where a threshold
would have to sit. It is deliberately a MEASUREMENT and not the feature: the
rule it sweeps is the rule the frontend would implement, so the numbers below
decide the constants before any of it ships. That order is what the four filters
in compare-glossary.ts were built by, and what `app/glossary_check.py` skipped
(it shipped unfiltered and had to be gated off at ~4 false alarms per chapter).

Method, per book:

  1. Align source against the DELIVERED epub per chapter, block by block, so
     every occurrence keeps the chapter it came from. Chapters whose block
     counts disagree are dropped — that is drift of a different kind and
     D-364's detector owns it.
  2. Probes are the same population the panel scores: `terms` and
     `name_renderings` carrying a target form that differs from the source.
  3. For each probe, take the blocks whose SOURCE carries the form. Candidate
     renderings are tokens rare in the book at large but common in those blocks
     (lift >= 5) — the same test the panel uses, which needs no stopword list.
  4. Sweep every chapter boundary. A split is drift when the dominant token
     before differs from the dominant token after, both sides hold at least
     MIN_SIDE occurrences, and both are dominant within themselves.

Offline, no API calls. Read-only.

    python scripts/measure_term_drift.py [--limit N] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.epub import _read_spine_documents          # noqa: E402
from app.fidelity import blocks_of                  # noqa: E402
from app.paths import work_dir                      # noqa: E402
from app.translator import _inner_html              # noqa: E402

_TOKEN = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
_TAG = re.compile(r"<[^>]+>")

# Same constants the shipped panel uses, so this measures the rule that would
# ship rather than a nearby one.
MIN_BLOCKS = 5      # GLOSS_MIN_BLOCKS
MIN_LIFT = 5.0      # GLOSS_MIN_LIFT

# The two the sweep is for.
SIDES = (3, 4, 5)
SHARES = (0.5, 0.6, 0.7, 0.8)


def stem(word: str) -> str:
    w = word.lower()
    return w[: max(4, int(len(w) * 0.75))]


def plain(html: str) -> str:
    return " ".join(_TAG.sub(" ", html).split())


def tokens(text: str) -> set[str]:
    return {stem(w) for w in _TOKEN.findall(text)}


def whole_word(text: str, form: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(form)}(?!\w)", text, re.I) is not None


def aligned(book_dir: Path) -> list[tuple[int, str, str]]:
    """(chapter_index, source_text, target_text) for every comparable block."""
    src = book_dir / "source.epub"
    outs = [p for p in book_dir.glob("*.epub") if p.name != "source.epub"]
    if not src.exists() or not outs:
        return []
    try:
        s_items, _l, _t, _f = _read_spine_documents(src)
        o_items, _l2, _t2, _f2 = _read_spine_documents(outs[0])
    except Exception:
        return []
    o_by_id = {cid: c for cid, _n, c in o_items}
    out: list[tuple[int, str, str]] = []
    ch = 0
    for cid, _name, content in s_items:
        if cid not in o_by_id:
            continue
        sb, ob = blocks_of(content), blocks_of(o_by_id[cid])
        if sb is None or ob is None or len(sb) != len(ob):
            continue
        for a, b in zip(sb, ob):
            st, tt = plain(_inner_html(a)), plain(_inner_html(b))
            if st and tt:
                out.append((ch, st, tt))
        ch += 1
    return out


def probes_of(gloss: dict) -> list[tuple[str, str, str]]:
    """(kind, source, target) — the panel's population: a target form that
    differs from the source."""
    out, seen = [], set()

    def add(kind, s, t):
        if not isinstance(s, str) or not isinstance(t, str):
            return
        s, t = s.strip(), t.strip()
        if not s or not t or s.lower() == t.lower():
            return
        k = f"{s.lower()} {t.lower()}"
        if k in seen:
            return
        seen.add(k)
        out.append((kind, s, t))

    for e in gloss.get("terms") or []:
        if isinstance(e, dict):
            add("term", e.get("term"), e.get("suggested_translation"))
    for e in gloss.get("name_renderings") or []:
        if isinstance(e, dict):
            add("name", e.get("source"), e.get("target_rendering"))
    for e in gloss.get("idiomatic_phrases") or []:
        if isinstance(e, dict):
            add("phrase", e.get("phrase"), e.get("suggested_translation"))
    return out


def dominant(block_tokens: list[set[str]], df: Counter, n_all: int) -> tuple[str, float]:
    """Strongest lift-passing token across these blocks, and its share."""
    if not block_tokens:
        return ("", 0.0)
    local: Counter = Counter()
    for toks in block_tokens:
        local.update(toks)
    best, best_tok = 0.0, ""
    n = len(block_tokens)
    for tok, cnt in local.items():
        share = cnt / n
        if share <= best:
            continue
        bg = df.get(tok, 0) / n_all
        if bg == 0 or share / bg >= MIN_LIFT:
            best, best_tok = share, tok
    return (best_tok, best)


def drift_of(occ: list[tuple[int, set[str]]], df: Counter, n_all: int,
             min_side: int, min_share: float):
    """Best changepoint for one entry, or None.

    `occ` is (chapter, token set) per occurrence, in book order. A split is a
    chapter boundary; drift is a split whose two sides are each dominated by a
    DIFFERENT token.
    """
    chapters = sorted({c for c, _ in occ})
    if len(chapters) < 2:
        return None
    best = None
    for cut in chapters[1:]:
        before = [t for c, t in occ if c < cut]
        after = [t for c, t in occ if c >= cut]
        if len(before) < min_side or len(after) < min_side:
            continue
        tb, sb = dominant(before, df, n_all)
        ta, sa = dominant(after, df, n_all)
        if not tb or not ta or tb == ta:
            continue
        if sb < min_share or sa < min_share:
            continue
        strength = min(sb, sa)
        if best is None or strength > best["strength"]:
            best = {"cut": cut, "before": tb, "after": ta,
                    "share_before": sb, "share_after": sa,
                    "n_before": len(before), "n_after": len(after),
                    "strength": strength}
    return best


def drift_one_sided(occ: list[tuple[int, set[str]]], df: Counter, n_all: int,
                    min_side: int, hi: float, lo: float):
    """Rule B. Let the WHOLE book decide which token is the rendering, then find
    where it stops being used.

    Rule A (`drift_of`) asks each half of a split for its own dominant token,
    and that is what breaks it: split the occurrences and the rendering loses
    its volume advantage, so whatever topical noun happens to run through those
    chapters wins instead — measured, it returns 'from' and 'make' and the name
    of the town the book is set in. Fixing the token book-wide cannot be
    hijacked that way, because the candidate is chosen over every occurrence at
    once, which is the same computation the shipped panel already trusts.

    Drift is then one-sided and much easier to state: the book used this word
    for N paragraphs and then stopped.
    """
    tok, overall = dominant([t for _c, t in occ], df, n_all)
    if not tok or overall < lo:
        return None
    chapters = sorted({c for c, _ in occ})
    if len(chapters) < 2:
        return None
    best = None
    for cut in chapters[1:]:
        before = [t for c, t in occ if c < cut]
        after = [t for c, t in occ if c >= cut]
        if len(before) < min_side or len(after) < min_side:
            continue
        sb = sum(1 for t in before if tok in t) / len(before)
        sa = sum(1 for t in after if tok in t) / len(after)
        if sb < hi or sa > lo:
            continue
        gap = sb - sa
        if best is None or gap > best["gap"]:
            best = {"cut": cut, "token": tok, "share_before": sb,
                    "share_after": sa, "n_before": len(before),
                    "n_after": len(after), "gap": gap, "overall": overall}
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json")
    args = ap.parse_args()

    w = work_dir()
    books = sorted(d for d in w.iterdir() if d.is_dir() and len(d.name) == 12)
    grid: dict[tuple[int, float], Counter] = defaultdict(Counter)
    gridB: dict[tuple, Counter] = defaultdict(Counter)
    examplesB: list[dict] = []
    B_GRID = [(hi, lo) for hi, lo in ((0.8, 0.2), (0.8, 0.0), (0.9, 0.1), (0.9, 0.0))]
    per_book: dict[str, dict] = {}
    examples: list[dict] = []
    scanned = 0

    for d in books:
        if args.limit and scanned >= args.limit:
            break
        gpath = d / "glossary.json"
        if not gpath.exists():
            continue
        pairs = aligned(d)
        if len(pairs) < 200:
            continue
        try:
            gloss = json.loads(gpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        probes = probes_of(gloss)
        if not probes:
            continue
        scanned += 1

        df: Counter = Counter()
        for _c, _s, t in pairs:
            df.update(tokens(t))
        n_all = len(pairs)
        tok_cache = [tokens(t) for _c, _s, t in pairs]

        scoreable = 0
        flagged_at: dict[tuple[int, float], int] = defaultdict(int)
        flaggedB: dict[tuple, int] = defaultdict(int)
        book_cuts: list[dict] = []
        for kind, s_, t_ in probes:
            occ = [(pairs[i][0], tok_cache[i])
                   for i in range(n_all) if whole_word(pairs[i][1], s_)]
            if len(occ) < MIN_BLOCKS:
                continue
            scoreable += 1
            for ms in SIDES:
                for hi, lo in B_GRID:
                    rb = drift_one_sided(occ, df, n_all, ms, hi, lo)
                    if rb:
                        flaggedB[(ms, hi, lo)] += 1
                        if (ms, hi, lo) == (4, 0.8, 0.2) and len(examplesB) < 20:
                            examplesB.append({"book": d.name, "kind": kind,
                                              "source": s_, "glossary_target": t_, **rb})
            for ms in SIDES:
                for sh in SHARES:
                    r = drift_of(occ, df, n_all, ms, sh)
                    if r:
                        flagged_at[(ms, sh)] += 1
                        if (ms, sh) == (4, 0.6):
                            book_cuts.append(r)
                            if len(examples) < 25:
                                examples.append({
                                    "book": d.name, "kind": kind,
                                    "source": s_, "glossary_target": t_, **r,
                                })
        for ms in SIDES:
            for sh in SHARES:
                grid[(ms, sh)][ "books" ] += 1 if flagged_at[(ms, sh)] else 0
                grid[(ms, sh)][ "entries" ] += flagged_at[(ms, sh)]
            for hi, lo in B_GRID:
                gridB[(ms, hi, lo)]["books"] += 1 if flaggedB[(ms, hi, lo)] else 0
                gridB[(ms, hi, lo)]["entries"] += flaggedB[(ms, hi, lo)]
        # Where the flagged cuts fall. If a book's findings pile onto ONE
        # chapter boundary, the signal is not "this term drifted" but "the book
        # changed wholesale here" — untranslated back matter reverting to the
        # source language moves every term's vocabulary at once.
        cuts = Counter(c["cut"] for c in book_cuts)
        top = cuts.most_common(1)[0] if cuts else (None, 0)
        per_book[d.name] = {"scoreable": scoreable,
                            "flagged_4_60": flagged_at[(4, 0.6)],
                            "blocks": n_all,
                            "cut_histogram": dict(cuts),
                            "top_cut": top[0], "top_cut_share":
                                (top[1] / len(book_cuts)) if book_cuts else 0.0}
        print(f"[{scanned}] {d.name}  blocks={n_all:5d}  scoreable={scoreable:3d}  "
              f"drift(4,0.60)={flagged_at[(4,0.6)]:3d}  "
              f"top cut={top[0]} carries {top[1]}/{len(book_cuts)}", flush=True)

    print(f"\n=== {scanned} books scanned ===")
    print(f"{'min_side':>9} {'min_share':>10} {'books flagging':>15} {'entries':>9}"
          f" {'entries/book':>13}")
    for ms in SIDES:
        for sh in SHARES:
            g = grid[(ms, sh)]
            per = g["entries"] / scanned if scanned else 0
            print(f"{ms:>9} {sh:>10.2f} {g['books']:>15} {g['entries']:>9} {per:>13.2f}")

    print("\n=== RULE B (book-wide token, one-sided) ===")
    print(f"{'min_side':>9} {'hi':>6} {'lo':>6} {'books':>7} {'entries':>9} {'per book':>9}")
    for ms in SIDES:
        for hi, lo in ((0.8, 0.2), (0.8, 0.0), (0.9, 0.1), (0.9, 0.0)):
            g = gridB[(ms, hi, lo)]
            per = g["entries"] / scanned if scanned else 0
            print(f"{ms:>9} {hi:>6.2f} {lo:>6.2f} {g['books']:>7} {g['entries']:>9} {per:>9.2f}")
    print("\n=== Rule B examples (min_side=4, hi=0.80, lo=0.20) ===")
    for e in examplesB[:14]:
        print(f"  {e['book']} {e['kind']:<6} {e['source'][:28]:<28} "
              f"-> glossary said {e['glossary_target'][:22]}")
        print(f"      book used {e['token']!r} in {e['share_before']:.0%} of "
              f"{e['n_before']} paragraphs up to chapter {e['cut']}, then "
              f"{e['share_after']:.0%} of {e['n_after']}")

    print("\n=== Examples at min_side=4, min_share=0.60 ===")
    for e in examples[:20]:
        print(f"  {e['book']} {e['kind']:<6} {e['source'][:26]:<26} "
              f"-> glossary said {e['glossary_target'][:20]:<20}")
        print(f"      book used {e['before']!r} x{e['n_before']} "
              f"({e['share_before']:.0%}) until chapter {e['cut']}, then "
              f"{e['after']!r} x{e['n_after']} ({e['share_after']:.0%})")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"per_book": per_book, "examples": examples,
             "grid": {f"{ms}|{sh}": dict(grid[(ms, sh)]) for ms in SIDES for sh in SHARES}},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
