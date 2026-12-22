"""What would each candidate widening of `_occurrences` buy, and what would it cost?

Backs docs/GLOSSARY_ZERO_COUNTS_INVESTIGATION.md §3. Read-only, no model call.

    python3 scripts/diag/glossary_zero_rules.py

Each rule is measured ON ITS OWN over EVERY probe in the library, not only over
the ones counting zero. That second population is the point: a widened pattern
also inflates counts that were already non-zero, and those move the render floor
(D-253, app/translator.py:2499) and the review editor's ranking for entries
nobody complained about. Rescues without the collateral number are unreadable.

The rules are built by rewriting the SHIPPED pattern rather than by writing a
new one, so what is measured is the delta the rule adds and nothing else.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.epub import extract_book_chapters                      # noqa: E402
from app.paths import work_dir                                  # noqa: E402
from app.translator import (_FINAL_WORD_RE, _occurrences,       # noqa: E402
                            _plural_forms, _tolerant)

# The mirror of _plural_forms: the glossary stored the plural and the book
# prints the singular (`lictors` in a book titled *The Sword of the Bailiff*).
SINGULARS = (("ies", "y"), ("ves", "f"), ("ves", "fe"), ("es", ""), ("s", ""))


def singular_forms(word: str) -> list[str]:
    low = word.lower()
    return [word[: -len(suf)] + repl for suf, repl in SINGULARS
            if low.endswith(suf) and len(word) - len(suf) >= 3]


def build(probe: str, *, singular=False, possessive=False, initials=False,
          comma=False, hyphen=False) -> str:
    tail = _FINAL_WORD_RE.search(probe)
    if tail:
        forms = _plural_forms(tail.group(0))
        if singular:
            forms = sorted(dict.fromkeys(forms + singular_forms(tail.group(0))),
                           key=len, reverse=True)
        alt = "|".join(_tolerant(f) for f in forms)
        pattern = f"{_tolerant(probe[:tail.start()])}(?:{alt})" + r"\b"
    else:
        pattern = _tolerant(probe)

    if possessive:      # an apostrophe the glossary dropped: Assassins' Guild
        pattern = re.sub(r"(?<=\w)(\\ | )", r"['’ʼ]?s?\1", pattern)
    if initials:        # a single-letter word may be printed with a period
        pattern = re.sub(r"(?<![\w\]])([A-Za-z])(\\ | )", r"\1\\.?\2", pattern)
    if comma:           # New College, Oxford — Carmel, California
        pattern = re.sub(r"(\\ | )", r",?\1", pattern)
    if hyphen:          # Near-Earth Object vs Near-Earth-Object
        pattern = re.sub(r"(\\ | |\\-)", r"[\\s\\-‐-―]", pattern)

    if probe[0].isalnum() or probe[0] == "_":
        pattern = r"\b" + pattern
    return pattern


def count(probe: str, text: str, **kw) -> int:
    probe = (probe or "").strip()
    if not probe:
        return 0
    if not any(kw.values()):
        return _occurrences(probe, text)
    try:
        return len(re.findall(build(probe, **kw), text, re.IGNORECASE))
    except re.error:
        return -1


def fold_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s)
                   if not unicodedata.combining(c))


def space_optional(probe: str, text: str) -> int:
    parts = [re.escape(p) for p in probe.split(" ") if p]
    if len(parts) < 2:
        return -1
    return len(re.findall(r"\b" + r"\s*".join(parts), text, re.IGNORECASE))


RULES = {
    "comma": dict(comma=True),
    "possessive": dict(possessive=True),
    "singular": dict(singular=True),
    "initials": dict(initials=True),
    "hyphen/space": dict(hyphen=True),
}
EXTRA = ("accents", "space-optional")


def main() -> None:
    w = work_dir()
    stats = {n: {"rescued": 0, "moved": 0, "examples": []}
             for n in list(RULES) + list(EXTRA)}
    union: set[tuple[str, str]] = set()
    total = zeros = 0

    for d in sorted(p for p in w.iterdir() if p.is_dir()):
        occ_p, src_p = d / "glossary_occurrences.json", d / "source.epub"
        if not (occ_p.exists() and src_p.exists()):
            continue
        occ = json.loads(occ_p.read_text(encoding="utf-8"))
        probes = [(k, v) for sec in ("terms", "names")
                  for k, v in (occ.get(sec) or {}).items()]
        if not probes:
            continue
        text = "\n\n".join(extract_book_chapters(src_p))
        text_bare = fold_accents(text)

        def record(name: str, probe: str, was: int, now: int) -> None:
            if now < 0:
                return
            if was == 0 and now > 0:
                stats[name]["rescued"] += 1
                if name in RULES:
                    union.add((d.name, probe))
                if len(stats[name]["examples"]) < 10:
                    stats[name]["examples"].append((probe, now))
            elif was > 0 and now != was:
                stats[name]["moved"] += 1

        for probe, was in probes:
            total += 1
            zeros += was == 0
            for name, kw in RULES.items():
                record(name, probe, was, count(probe, text, **kw))
            record("accents", probe, was,
                   _occurrences(fold_accents(probe), text_bare))
            record("space-optional", probe, was, space_optional(probe, text))
        print(f"  {d.name} {len(probes):4d} probes", file=sys.stderr)

    print(f"\n{total} probes, {zeros} of them zero\n")
    print(f"{'rule':16s} {'rescues':>8s} {'% of zeros':>11s} {'counts moved':>13s}")
    for name, s in stats.items():
        print(f"{name:16s} {s['rescued']:8d} "
              f"{s['rescued'] / max(zeros, 1) * 100:10.1f}% {s['moved']:13d}")
    print(f"{'UNION of the 5':16s} {len(union):8d} "
          f"{len(union) / max(zeros, 1) * 100:10.1f}% {'':>13s}")
    print()
    for name, s in stats.items():
        print(f"{name}: {s['examples'][:6]}")


if __name__ == "__main__":
    main()
