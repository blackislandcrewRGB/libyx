#!/usr/bin/env python3
"""Does a term come out the SAME way every time — with and without a glossary?

`measure_glossary_adherence.py` answers a different question: did the model use
*our* suggested form? A term can score 0 % there and still be perfect, because
the model picked its own word and used it 25 times out of 25 (`The Crimson
Guard` → `Scharlakansgardet`). Consistency is what the glossary actually exists
to produce, and it is measurable without knowing the intended word.

Method, per term, per arm:

  1. B(T) = the aligned block pairs whose SOURCE contains the term. Identical
     across arms — the source and the alignment are the same — so the two arms
     are scored over exactly the same population.
  2. Candidate renderings = tokens in those target blocks that are rare in the
     book at large but common inside B(T). Lift against the global document
     frequency is what kills stopwords, so no hand-built stopword list is
     needed (and none would be trustworthy across 40 target languages).
  3. Coverage = the share of B(T) carrying the single strongest candidate.
     One form used everywhere → coverage ~1.0. Two competing forms → ~0.5.

    python scripts/measure_glossary_consistency.py <epub_id> <source.epub> \
        <arm-a.epub> <arm-b.epub>

LIMITS, and they apply equally to both arms (which is the point — this is a
comparison, not an absolute score):

* Swedish compounds the rendering into a longer word about as often as it
  leaves it standalone; stemming catches most but not all of that.
* A term whose translation is an ordinary Swedish word has no lift and drops
  out of the sample entirely. The measurement therefore covers distinctive
  vocabulary, which is also the vocabulary the glossary exists for.
* Coverage is not correctness. A term rendered wrongly but identically every
  time scores 1.0, deliberately.
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from measure_glossary_adherence import align, stem, term_in  # noqa: E402
from app.paths import work_dir                               # noqa: E402

_TOKEN = re.compile(r"[^\W\d_]{4,}", re.UNICODE)

MIN_BLOCKS = 5        # a term needs this many occurrences to be scored
MIN_SHARE = 0.20      # a candidate must appear in this share of B(T)
MIN_LIFT = 5.0        # ...and be this many times rarer in the book at large


def tokenise(text: str) -> set[str]:
    return {stem(w) for w in _TOKEN.findall(text)}


def global_df(pairs) -> tuple[Counter, int]:
    df = Counter()
    for _, tgt in pairs:
        df.update(tokenise(tgt))
    return df, len(pairs)


def coverage(pairs, df_all: Counter, n_all: int, probe: str) -> tuple[float, int, list]:
    """Strongest candidate rendering for `probe`, and the share of its blocks
    that carry it. Returns (coverage, n_blocks, [(token, share), ...])."""
    blocks = [tgt for src, tgt in pairs if term_in(src, probe)]
    if len(blocks) < MIN_BLOCKS:
        return (-1.0, len(blocks), [])
    local = Counter()
    for b in blocks:
        local.update(tokenise(b))
    n = len(blocks)
    scored = []
    for tok, cnt in local.items():
        share = cnt / n
        if share < MIN_SHARE:
            continue
        background = df_all.get(tok, 0) / n_all
        lift = share / background if background else float("inf")
        if lift >= MIN_LIFT:
            scored.append((tok, share, lift))
    if not scored:
        return (-1.0, n, [])
    scored.sort(key=lambda r: (-r[1], -r[2]))
    return (scored[0][1], n, [(t, s) for t, s, _ in scored[:4]])


def run(label: str, pairs, probes: list[str]) -> dict[str, tuple]:
    df_all, n_all = global_df(pairs)
    out = {}
    for p in probes:
        cov, n, cands = coverage(pairs, df_all, n_all, p)
        if cov >= 0:
            out[p] = (cov, n, cands)
    return out


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    epub_id, src, arm_a, arm_b = sys.argv[1:5]
    root = work_dir() / epub_id
    gloss = json.loads((root / "glossary.json").read_text(encoding="utf-8"))
    occ = json.loads(
        (root / "glossary_occurrences.json").read_text(encoding="utf-8"))
    threshold = int(gloss.get("min_term_occurrences") or 2)

    term_occ = occ["terms"]
    sent = [(e.get("term") or "").strip() for e in gloss["terms"]
            if term_occ.get((e.get("term") or "").strip(), 0) >= threshold]
    held = [(e.get("term") or "").strip() for e in gloss["terms"]
            if 2 <= term_occ.get((e.get("term") or "").strip(), 0) < threshold]
    # A name that is ALSO one of the sent terms is not a placebo — arm A was
    # given a target form for it. Verified against the recorded prompt
    # (translate_prompt.json): arm A carried 148 term lines and no NAMES line at
    # all, so every other name reached neither prompt.
    sent_low = {t.lower() for t in sent}
    def _is_sent(n: str) -> bool:
        nl = n.lower()
        return any(nl == s or nl in s or s in nl for s in sent_low)
    names_all = [n for n in gloss.get("names", []) if len(n) >= 5]
    names = [n for n in names_all if not _is_sent(n)]
    print(f"names: {len(names_all)} total, {len(names_all)-len(names)} also sent "
          f"as terms (excluded), {len(names)} kept as placebo")

    pairs_a, _ = align(src, arm_a)
    pairs_b, _ = align(src, arm_b)
    print(f"aligned pairs: arm A {len(pairs_a):,} · arm B {len(pairs_b):,}")

    for group, probes in (("TERMS SENT to the model (arm A only)", sent),
                          ("TERMS HELD BACK — in neither prompt (placebo)", held),
                          ("NAMES not among the sent terms — in neither "
                           "prompt (placebo)", names)):
        a = run("A", pairs_a, probes)
        b = run("B", pairs_b, probes)
        shared = sorted(set(a) & set(b))
        if not shared:
            print(f"\n=== {group}: nothing scorable ===")
            continue
        ca = sum(a[t][0] for t in shared) / len(shared)
        cb = sum(b[t][0] for t in shared) / len(shared)
        one_a = sum(1 for t in shared if a[t][0] >= 0.9)
        one_b = sum(1 for t in shared if b[t][0] >= 0.9)
        print(f"\n=== {group} ===")
        print(f"  scorable in both arms: {len(shared)}")
        print(f"  mean coverage of the dominant form   "
              f"A {ca:6.1%}   B {cb:6.1%}   Δ {100*(ca-cb):+5.1f} pp")
        print(f"  one form used in >=90% of its blocks "
              f"A {one_a:>4}/{len(shared)}   B {one_b:>4}/{len(shared)}")

    # Concrete cases: the terms where the two arms disagree most.
    a = run("A", pairs_a, sent)
    b = run("B", pairs_b, sent)
    shared = [t for t in sorted(set(a) & set(b))]
    shared.sort(key=lambda t: (b[t][0] - a[t][0]))
    print("\n=== Widest per-term gaps (arm A steadier) ===")
    for t in shared[:8]:
        print(f"  {t:<26} n={a[t][1]:<4} A {a[t][0]:5.0%} {[c[0] for c in a[t][2]][:3]}")
        print(f"  {'':<26}        B {b[t][0]:5.0%} {[c[0] for c in b[t][2]][:3]}")
    print("\n=== Widest per-term gaps (arm B steadier) ===")
    for t in shared[-4:]:
        print(f"  {t:<26} n={a[t][1]:<4} A {a[t][0]:5.0%} {[c[0] for c in a[t][2]][:3]}")
        print(f"  {'':<26}        B {b[t][0]:5.0%} {[c[0] for c in b[t][2]][:3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
