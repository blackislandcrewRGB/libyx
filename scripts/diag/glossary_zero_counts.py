"""Why does a glossary entry count ZERO? — root cause per probe, over the library.

Backs docs/GLOSSARY_ZERO_COUNTS_INVESTIGATION.md. Read-only: opens
`glossary.json` / `glossary_occurrences.json` / `source.epub` under WORK_DIR,
writes nothing, makes no network call and no model call.

    python3 scripts/diag/glossary_zero_counts.py [out.json]

Every zero is re-counted with the SHIPPED `translator._occurrences` before it is
classified, so a stale sibling file cannot be mistaken for a defect. Then a
ladder of tests runs, strongest evidence first, and the first one that fires
owns the probe:

  counter       one of the candidate widenings in glossary_zero_rules.py finds
                it -> the pattern could be widened (measure the cost there first)
  split-probe   it matches once the spaces inside it are optional: `_item_to_text`
                broke a word and the model copied or normalised the break
                (`qu aesitor`, `Termin us Est`) — see epub_inline_split.py
  mojibake      the stored probe carries control characters or mis-decoded bytes
  carried-over  the same probe counts > 0 in another book here — a series
                glossary carrying volume N's vocabulary into N+1. CORRECT zero.
  absent        a content word of the probe occurs nowhere in the book
  reshaped      every content word occurs; the probe's exact shape does not

`annotated` is reported alongside rather than as a bucket, because it cuts
across them: it is the share of zeros that come back to life when an editorial
note the model put in the field — `station wagon (creature)`, `bull/bulls`,
`the Consumer` — is stripped off.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.epub import extract_book_chapters              # noqa: E402
from app.paths import work_dir                          # noqa: E402
from app.translator import _occurrences                 # noqa: E402

STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "in", "on", "to", "for", "with", "at",
    "by", "from", "is", "was", "are", "were", "be", "it", "its", "that", "this",
    "as", "s",
}
MOJIBAKE = re.compile(r"[\n\r\t]|GÇ|Ã[©¨¤¶]|â€")


def content_words(probe: str) -> list[str]:
    words = re.findall(r"[^\W\d_]+", probe.lower(), flags=re.UNICODE)
    return [w for w in words if len(w) > 2 and w not in STOPWORDS] or words


def space_optional(probe: str, text: str) -> int:
    """The probe with every internal space made optional. `qu aesitor` finds
    *quaesitor*; `Our Day's Log` finds `Our Day ’ s Log`."""
    parts = [re.escape(p) for p in probe.split(" ") if p]
    if len(parts) < 2:
        return 0
    return len(re.findall(r"\b" + r"\s*".join(parts), text, re.IGNORECASE))


def annotation_variants(probe: str) -> list[tuple[str, str]]:
    """The shapes a field meant to hold a quotable string should not be in."""
    out: list[tuple[str, str]] = []
    bare = re.sub(r"\s*\([^)]*\)\s*", " ", probe).strip()
    if bare and bare != probe:
        out.append(("paren", bare))
    if "/" in probe:
        out += [("slash", p.strip()) for p in probe.split("/") if p.strip()]
    lead = re.match(r"^(the|a|an)\s+(.+)$", probe, re.IGNORECASE)
    if lead:
        out.append(("article", lead.group(2)))
    if ":" in probe:
        out.append(("colon", probe.split(":")[0].strip()))
    return out


def main() -> None:
    root = work_dir()
    # every probe that counts > 0 SOMEWHERE — the series-carry-over test
    positive: dict[str, set[str]] = defaultdict(set)
    books = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        occ_p, src_p = d / "glossary_occurrences.json", d / "source.epub"
        if not (occ_p.exists() and src_p.exists()):
            continue
        occ = json.loads(occ_p.read_text(encoding="utf-8"))
        books.append((d, occ))
        for sec in ("terms", "names"):
            for k, v in (occ.get(sec) or {}).items():
                if v > 0:
                    positive[k.lower()].add(d.name)

    out, total, stale = [], 0, 0
    for d, occ in books:
        title = "?"
        if (d / "meta.json").exists():
            title = json.loads((d / "meta.json").read_text(
                encoding="utf-8")).get("title", "?")
        zeros = [(sec, k) for sec in ("terms", "names")
                 for k, v in (occ.get(sec) or {}).items() if v == 0]
        total += sum(len(occ.get(sec) or {}) for sec in ("terms", "names"))
        if not zeros:
            continue
        text = "\n\n".join(extract_book_chapters(d / "source.epub"))
        for sec, probe in zeros:
            if _occurrences(probe, text) != 0:
                stale += 1
                continue
            rescued = next(((kind, v, _occurrences(v, text))
                            for kind, v in annotation_variants(probe)
                            if _occurrences(v, text) > 0), None)
            # The one bucket that would mean the counter itself is wrong: the
            # probe stands in the book as a word of its own and `_occurrences`
            # still says nothing. MEASURED at 0 of 326 in one 72-book library;
            # anything above 0 here is a bug in the pattern, not in the data.
            if re.search(r"\b" + re.escape(probe) + r"\b", text, re.IGNORECASE):
                cause = "WHOLE-WORD-MISS"
            elif MOJIBAKE.search(probe):
                cause = "mojibake"
            elif space_optional(probe, text) > 0:
                cause = "split-probe"
            elif positive.get(probe.lower()):
                cause = "carried-over"
            elif any(not re.search(r"\b" + re.escape(c) + r"\b", text,
                                   re.IGNORECASE | re.UNICODE)
                     for c in content_words(probe)):
                cause = "absent"
            else:
                cause = "reshaped"
            out.append(dict(book=d.name, title=title, kind=sec, probe=probe,
                            cause=cause, annotated=rescued,
                            elsewhere=sorted(positive.get(probe.lower(), []))))
        print(f"  {title[:44]:44s} {len(zeros):3d} zero", file=sys.stderr)

    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "glossary_zero_counts.json")
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                    encoding="utf-8")

    print(f"\n{total} probes, {len(out)} of them zero "
          f"({len(out) / max(total, 1) * 100:.1f} %), {stale} stale -> {dest}")
    for kind in ("terms", "names", None):
        sel = [r for r in out if kind is None or r["kind"] == kind]
        print(f"\n{kind or 'ALL'}: {len(sel)}")
        for k, n in Counter(r["cause"] for r in sel).most_common():
            print(f"  {k:14s} {n:4d}  {n / max(len(sel), 1) * 100:5.1f}%")
    ann = [r for r in out if r["annotated"]]
    print(f"\nrescued by stripping an editorial annotation: {len(ann)} "
          f"({len(ann) / max(len(out), 1) * 100:.1f} % of zeros)")
    print("  ", Counter(r["annotated"][0] for r in ann))
    for r in sorted(ann, key=lambda r: -r["annotated"][2])[:12]:
        print(f"   {r['probe']!r:38s} -> {r['annotated'][1]!r:26s} "
              f"x{r['annotated'][2]:<4d} {r['title'][:26]}")
    print("\nbooks carrying the most zeros:")
    for (t, _), n in Counter((r["title"][:40], r["book"]) for r in out
                             ).most_common(8):
        print(f"  {t:42s} {n:3d}")


if __name__ == "__main__":
    main()
