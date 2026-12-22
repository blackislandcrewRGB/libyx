"""What the term `description` costs in the translation prompt, offline.

Uses the shipped render path — `prune_and_rank_glossary` over the book's own
prose — so the count is the block that actually reaches the model, not the
stored list.
"""
import json
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.paths import work_dir  # noqa: E402

import tiktoken

from app.epub import extract_book_chapters
from app.translator import _RENDER_MAX_TERMS, prune_and_rank_glossary

ENC = tiktoken.get_encoding("o200k_base")
# WORK_DIR the way the app resolves it (app/paths.py) rather than one
# machine's absolute path — LIBYX_WORK_DIR still overrides (D-610).
LIB = work_dir()


MODES = ("today", "strip_all", "strip_when_answered")


def term_lines(terms, mode: str) -> str:
    """Three renderings of the same terms block.

      today               — what shipped before D-314
      strip_all           — the naive form: -68.9%, but it leaves the 34.7% of
                            terms that carry no target form as bare words with
                            no instruction at all (the §2.3 failure shape)
      strip_when_answered — SHIPPED: the arrow is the instruction where there is
                            one, the description stays where it is the entry's
                            only content. -47.6%, no entry left without content.
    """
    out = []
    for t in terms[:_RENDER_MAX_TERMS]:
        rendering = (t.get("suggested_translation") or "").strip()
        if mode == "today":
            line = f"  {t.get('term', '')}: {t.get('description', '')}"
        elif mode == "strip_all":
            line = f"  {t.get('term', '')}"
        else:
            line = (f"  {t.get('term', '')}" if rendering
                    else f"  {t.get('term', '')}: {t.get('description', '')}")
        if rendering:
            line += f"  →  {rendering}"
        out.append(line)
    return "\n".join(out)


# Per-book translate call counts, so the prefix can be priced per run rather
# than per call from a global average.
calls_by_epub = {}
for p in glob.glob(str(LIB / "*" / "calibration_*.json")):
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception:
        continue
    t = (d.get("per_pass_usage") or {}).get("translate") or {}
    if d.get("epub_id") and t.get("calls"):
        calls_by_epub.setdefault(d["epub_id"], []).append(t["calls"])

rows = []
for gpath in sorted(LIB.glob("*/glossary.json")):
    book = gpath.parent.name
    epub = gpath.parent / "source.epub"
    if not epub.exists():
        continue
    try:
        g = json.loads(gpath.read_text(encoding="utf-8"))
    except Exception:
        continue
    if not (g.get("terms") or []):
        continue
    meta = {}
    try:
        meta = json.loads((gpath.parent / "meta.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    target = meta.get("target_language") or "Swedish"
    try:
        chapters = extract_book_chapters(str(epub))
    except Exception as exc:
        print(f"  skip {book}: {exc}", file=sys.stderr)
        continue
    source_text = "\n\n".join(chapters)
    ranked = prune_and_rank_glossary(g, source_text, target) or {}
    terms = ranked.get("terms") or []
    if not terms:
        continue
    counts = {m: len(ENC.encode(term_lines(terms, m))) for m in MODES}
    with_d = counts["today"]
    without_d = counts["strip_when_answered"]
    calls = max(calls_by_epub.get(book, [0])) or None
    rows.append((book, len(g.get("terms") or []), len(terms),
                 with_d, without_d, calls, target, counts))

rows.sort(key=lambda r: -(r[3] - r[4]))
print(f"books priced: {len(rows)}\n")
print(f"{'book':14s} {'stored':>6s} {'sent':>5s} {'with':>6s} {'without':>8s} "
      f"{'saved':>6s} {'calls':>6s}")
tot_w = tot_wo = 0
for book, stored, sent, w, wo, calls, target, _c in rows:
    tot_w += w
    tot_wo += wo
    print(f"{book:14s} {stored:6d} {sent:5d} {w:6d} {wo:8d} {w-wo:6d} "
          f"{calls if calls else '-':>6}")

n = len(rows)
saved = [r[3] - r[4] for r in rows]
saved.sort()
by_mode = {m: sum(r[7][m] for r in rows) for m in MODES}
base = by_mode["today"]
print("\nterms-block tokens across the library, per rendering:")
for m in MODES:
    v = by_mode[m]
    mark = "  <- SHIPPED (D-314)" if m == "strip_when_answered" else ""
    print(f"  {m:22s} {v:8,d}   saved {base - v:7,d} "
          f"({(base - v) / base * 100:5.1f}%){mark}")
print(f"per book saved: median {saved[n // 2]:,}  mean {sum(saved) // n:,}  "
      f"max {saved[-1]:,}")

# Money. The block sits in the cached prefix, so price both worlds: the cache
# working (write once at 1.25x, read at 0.1x) and the D-290 observation that it
# is re-billed per sub-batch call.
print("\nper-run saving on the books that also have a call count "
      "($3/Mtok input, Sonnet-class):")
priced = [r for r in rows if r[5]]
for book, stored, sent, w, wo, calls, target, _c in sorted(priced, key=lambda r: -(r[3] - r[4]))[:10]:
    d = w - wo
    broken = d * calls * 3e-6
    cached = d * 1.25 * 3e-6 + d * (calls - 1) * 0.1 * 3e-6
    print(f"  {book}  {d:5d} tok x {calls:4d} calls -> "
          f"uncached ${broken:.4f}   cached ${cached:.4f}")
