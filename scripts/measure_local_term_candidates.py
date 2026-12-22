"""Can local code propose the lowercase terms the term pass currently buys?

Silver standard: the terms already stored in the library's glossaries, which
were produced by the paid chain. Recall-at-budget, per signal, with a control
arm — raw in-book frequency — because if keyness does not beat "the commonest
words in this book", the reference list is buying nothing.

Read-only. No model calls. Needs `wordfreq` + `simplemma` in the dev venv;
neither is a shipped dependency (see docs/GLOSSARY_RESEARCH_TRIAGE.md §8.6).

RESULT (session 223, 50 books, median recall per book, single-word lowercase):

       k    frequency    keyness      ortho   combined
     300        15.5%      85.7%      21.1%      84.5%
     500        43.9%     100.0%      42.7%      95.8%

Two fairness rules are load-bearing and must not be relaxed if this is re-run:
the gold set is restricted to entries meeting the generator's OWN floor (≥3
occurrences), and both sides are lemmatised. Without them the same measurement
reports 50.0% at k=300 — the base-form-wordlist failure of
FORMLESS_TERMS_INVESTIGATION §8, reproduced inside the measuring instrument.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wordfreq import zipf_frequency, top_n_list          # noqa: E402
import simplemma                                          # noqa: E402
from app.epub_backend import read_book, is_document

_LEMMA_CACHE: dict = {}
def lem(w):
    v = _LEMMA_CACHE.get(w)
    if v is None:
        try: v = simplemma.lemmatize(w, lang='en')
        except Exception: v = w
        _LEMMA_CACHE[w] = v
    return v

from app.glossary import Glossary                        # noqa: E402
from app.glossary_candidates import _TOKEN_RE            # noqa: E402  (the shipped tokeniser)

ROOT = Path.home() / "Library/Application Support/Libyx"
KS = (100, 300, 500, 1000)

# ── The orthographic model: character trigrams over ordinary English ─────────
# Trained from wordfreq's own vocabulary, so it costs no extra data file.
_ORTHO_N = 3


def build_char_model(vocab_size: int = 50_000) -> tuple[Counter, Counter]:
    ctx: Counter = Counter()
    nxt: Counter = Counter()
    for w in top_n_list("en", vocab_size):
        s = "^" * (_ORTHO_N - 1) + w.lower() + "$"
        for i in range(len(s) - _ORTHO_N + 1):
            g = s[i:i + _ORTHO_N]
            ctx[g[:-1]] += 1
            nxt[g] += 1
    return ctx, nxt


def ortho_surprisal(word: str, ctx: Counter, nxt: Counter) -> float:
    """Mean negative log-probability per character. High = orthographically odd."""
    s = "^" * (_ORTHO_N - 1) + word.lower() + "$"
    total, n = 0.0, 0
    for i in range(len(s) - _ORTHO_N + 1):
        g = s[i:i + _ORTHO_N]
        c = ctx.get(g[:-1], 0)
        p = (nxt.get(g, 0) + 0.5) / (c + 0.5 * 30)      # add-k smoothing
        total += -math.log(p)
        n += 1
    return total / max(n, 1)


def epub_text(path: Path) -> str:
    from lxml import html as lhtml
    book = read_book(path, ignore_ncx=False)
    out = []
    for item in book.get_items():
        if not is_document(item):
            continue
        try:
            tree = lhtml.fromstring(item.get_content())
            out.append(tree.text_content())
        except Exception:
            continue
    return "\n".join(out)


def stored_lowercase_terms(g: Glossary) -> tuple[set[str], set[str]]:
    """(single-word, multiword) lowercase-initial stored terms, lowercased."""
    single, multi = set(), set()
    for t in (getattr(g, "terms", None) or []):
        key = (getattr(t, "term", None) or "").strip()
        if not key or not key[0].islower():
            continue
        k2 = " ".join(lem(x) for x in key.lower().split())
        (multi if " " in k2 else single).add(k2)
    return single, multi


def main() -> None:
    ctx, nxt = build_char_model()
    print("character model built\n")

    rows = []
    books = sorted(p.parent for p in ROOT.glob("*/glossary.json")
                   if (p.parent / "source.epub").exists())

    for i, d in enumerate(books, 1):
        try:
            g = Glossary.model_validate_json((d / "glossary.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        gold_single, gold_multi = stored_lowercase_terms(g)
        if not gold_single and not gold_multi:
            continue
        try:
            text = epub_text(d / "source.epub")
        except Exception:
            continue
        if len(text) < 20_000:
            continue

        tokens = [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]
        if not tokens:
            continue
        counts = Counter(tokens)
        total = sum(counts.values())

        # ── Signals over single word types ──
        lt = [lem(t) for t in tokens]
        counts = Counter(lt)
        total = sum(counts.values())
        cand = {w: c for w, c in counts.items() if c >= 3 and len(w) >= 3}
        lemma_bigrams = Counter(zip(lt, lt[1:]))
        # FAIRNESS: a term the generator is structurally forbidden to propose
        # cannot count against it.
        gold_single = {t for t in gold_single if counts.get(t, 0) >= 3 and len(t) >= 3}
        gold_multi = {t for t in gold_multi
                      if len(t.split()) != 2 or lemma_bigrams.get(tuple(t.split()), 0) >= 3}
        if not gold_single and not gold_multi:
            continue
        fpm = {w: 1e6 * c / total for w, c in cand.items()}
        ref = {w: 10 ** zipf_frequency(w, "en") for w in cand}      # per-billion → relative
        # Kilgarriff simple maths, N=1
        keyness = {w: (fpm[w] + 1.0) / (ref[w] / 1000.0 + 1.0) for w in cand}
        ortho = {w: ortho_surprisal(w, ctx, nxt) for w in cand}
        freq = dict(fpm)                                            # the control arm

        # combined: rank-fusion of keyness and orthography
        def ranks(d_):
            order = sorted(d_, key=lambda w: -d_[w])
            return {w: r for r, w in enumerate(order)}
        rk, ro = ranks(keyness), ranks(ortho)
        combo = {w: min(rk[w], ro[w]) for w in cand}
        combo_rank = sorted(combo, key=lambda w: combo[w])

        # ── Collocations for the multiword class: bigram log-likelihood ──
        bigrams = Counter(lemma_bigrams)
        bigrams = {b: c for b, c in bigrams.items() if c >= 3}
        colloc = {}
        for (a, b), c in bigrams.items():
            if len(a) < 3 or len(b) < 3:
                continue
            pmi = math.log((c / total) / ((counts[a] / total) * (counts[b] / total)))
            colloc[f"{a} {b}"] = pmi * math.log(c + 1)              # PMI × log-freq
        colloc_rank = sorted(colloc, key=lambda p: -colloc[p])

        row = {"book": d.name, "gold_single": len(gold_single), "gold_multi": len(gold_multi)}
        for k in KS:
            top_key = set(sorted(keyness, key=lambda w: -keyness[w])[:k])
            top_frq = set(sorted(freq, key=lambda w: -freq[w])[:k])
            top_ort = set(sorted(ortho, key=lambda w: -ortho[w])[:k])
            top_cmb = set(combo_rank[:k])
            top_col = set(colloc_rank[:k])
            if gold_single:
                row[f"key@{k}"] = len(gold_single & top_key) / len(gold_single)
                row[f"frq@{k}"] = len(gold_single & top_frq) / len(gold_single)
                row[f"ort@{k}"] = len(gold_single & top_ort) / len(gold_single)
                row[f"cmb@{k}"] = len(gold_single & top_cmb) / len(gold_single)
            if gold_multi:
                row[f"col@{k}"] = len(gold_multi & top_col) / len(gold_multi)
        rows.append(row)
        if i % 10 == 0:
            print(f"  {i}/{len(books)} …", flush=True)

    print(f"\n{len(rows)} books measured\n")

    def med(key):
        vals = [r[key] for r in rows if key in r]
        return (statistics.median(vals) if vals else float("nan")), len(vals)

    print("SINGLE-WORD lowercase terms — median recall per book")
    print(f"{'k':>6} {'frequency':>12} {'keyness':>10} {'ortho':>10} {'combined':>10}   n")
    for k in KS:
        f, n = med(f"frq@{k}"); kk, _ = med(f"key@{k}")
        o, _ = med(f"ort@{k}"); c, _ = med(f"cmb@{k}")
        print(f"{k:>6} {f:>12.1%} {kk:>10.1%} {o:>10.1%} {c:>10.1%}   {n}")

    print("\nMULTIWORD lowercase terms — median recall per book (bigram PMI)")
    print(f"{'k':>6} {'colloc':>10}   n")
    for k in KS:
        c, n = med(f"col@{k}")
        print(f"{k:>6} {c:>10.1%}   {n}")

    out = Path(__file__).with_name("keyness_results_fair.json")
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\nper-book rows → {out}")


if __name__ == "__main__":
    main()
