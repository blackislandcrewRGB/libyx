#!/usr/bin/env python3
"""How often would "N things worth a look" be wrong?

Proof & Fix can point at the paragraphs a PDF import probably broke, using shape
rules rather than comprehension — a paragraph that starts lower-case is usually
the second half of a word the page break tore in two. The rules are cheap; what
is not obvious is whether they are ACCURATE enough to be worth showing. A flag
that is wrong often enough stops being read, and then it is worse than nothing:
a badge saying "look here" over forty sound paragraphs teaches the reader to
ignore the one that matters.

That is measurable rather than arguable, because 31 books in the library exist as
BOTH a PDF and a real EPUB (see scripts/measure_pdf_paragraphs.py --discover).
Two independent readings come out of the same pair:

  NOISE FLOOR — run the rule over the real EPUB. That book is correctly
  typeset, so every flag it raises there is a flag the rule would raise wrongly.
  No matching needed, and it is directly comparable between rules.

  VERDICT — run the rule over the converted PDF, then look each flagged
  paragraph up in the EPUB twin:
    * its text sits INSIDE a larger EPUB paragraph  → the converter tore it.
      CONFIRMED.
    * an EPUB paragraph says exactly the same thing → the real book has this
      paragraph too, so the rule fired on sound text. REFUTED.
    * neither                                       → the two editions differ,
      or (for the furniture rules) the real book does not contain this at all.
      UNMATCHED, and read differently per rule — see below.

The two furniture rules invert the last case on purpose. "61" alone in a
paragraph, absent from the real book entirely, IS the finding: a page number the
folio pass missed. For the two tear rules an unmatched flag says nothing, and is
reported as its own column rather than folded into either verdict.

    .venv/bin/python scripts/measure_proof_hints.py pairs.json

What to read: `noise` per rule. That is the false-positive rate the reader will
actually experience, in flags per 1000 paragraphs of a book with nothing wrong
with it.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
import unicodedata
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pdf_extract import extract_book  # noqa: E402
from app.epub_backend import documents

# Terminal punctuation, generously: a paragraph may legitimately end on a closing
# quote, a bracket or an ellipsis, and counting those as "unfinished" would make
# the rule fire on every line of dialogue in a novel.
_TERMINAL = set('.!?:;…"\'”’»›)]}*')
_HYPHENS = ("-", "‐", "‑", "–", "­")
_WORDY = re.compile(r"[^\W\d_]", re.UNICODE)


@dataclass
class Blk:
    text: str
    heading: bool


def _norm(text: str) -> str:
    """Comparable across two typesettings: case, spacing and punctuation all
    differ between a PDF's text layer and a publisher's EPUB, and none of those
    differences means the paragraph is a different paragraph."""
    folded = unicodedata.normalize("NFKD", text).lower()
    return re.sub(r"[^a-z0-9]+", "", folded)


def _first_letter(text: str) -> str | None:
    for ch in text:
        if _WORDY.match(ch):
            return ch
    return None


# ── the rules ────────────────────────────────────────────────────────────────
# Each answers one question about one block, given its neighbours. Kept separate
# rather than combined into a score because the whole point is to be able to
# drop the ones that measure badly WITHOUT dropping the feature.

def r1_starts_lower(b: Blk, prev: Blk | None, nxt: Blk | None) -> bool:
    """The second half of a word the page break tore in two — "ment of state"."""
    if b.heading:
        return False
    ch = _first_letter(b.text)
    return ch is not None and ch.islower()


def r2a_ends_hyphen(b: Blk, prev: Blk | None, nxt: Blk | None) -> bool:
    """The same tear, seen from the other side: "depart-" left hanging."""
    if b.heading:
        return False
    return b.text.rstrip().endswith(_HYPHENS)


def r2b_ends_unfinished(b: Blk, prev: Blk | None, nxt: Blk | None) -> bool:
    """No terminal punctuation at all. Much broader than 2a, and the rule most
    likely to be drowned by list items and table cells."""
    if b.heading:
        return False
    tail = b.text.rstrip()
    return bool(tail) and tail[-1] not in _TERMINAL and not tail.endswith(_HYPHENS)


def r3_digits_only(b: Blk, prev: Blk | None, nxt: Blk | None) -> bool:
    """A page number the folio pass missed."""
    if b.heading:
        return False
    return bool(re.fullmatch(r"[\s\d]{1,6}", b.text.strip())) and any(
        c.isdigit() for c in b.text)


def r4_short_between_long(b: Blk, prev: Blk | None, nxt: Blk | None) -> bool:
    """A running head or a footer promoted to body text: a scrap of a line
    stranded between two full paragraphs."""
    if b.heading or prev is None or nxt is None:
        return False
    return (len(b.text.strip()) < 60
            and len(prev.text.strip()) > 200
            and len(nxt.text.strip()) > 200)


# A torn paragraph is a PAIR, and neither half is evidence on its own. An index
# is hundreds of lines that start lower-case; a list is dozens that end without
# a full stop. What no correctly-typeset book contains is a LONG paragraph that
# stops mid-sentence followed by one that opens lower-case — that shape is only
# produced by something cutting a paragraph in half.
_LONG = 200


def _torn_seam(upper: Blk | None, lower: Blk | None) -> bool:
    if upper is None or lower is None or upper.heading or lower.heading:
        return False
    tail = upper.text.rstrip()
    if not tail or len(tail) < _LONG:
        return False
    if tail[-1] in _TERMINAL:
        return False
    head = _first_letter(lower.text)
    return head is not None and head.islower()


def r1n_orphan_half(b: Blk, prev: Blk | None, nxt: Blk | None) -> bool:
    """The pair, flagged on the half a reader SEES — the orphan underneath."""
    return _torn_seam(prev, b)


def r2n_stopped_short(b: Blk, prev: Blk | None, nxt: Blk | None) -> bool:
    """The same pair, flagged on the half that was cut off."""
    return _torn_seam(b, nxt)


# Two rules that need more than the block and its neighbours. `repeats` is the
# book's own bag of short blocks: a running head is not remarkable in itself,
# only in that it says the same thing forty times.
_REPEATS: dict[str, int] = {}


def r6_says_it_again(b: Blk, prev: Blk | None, nxt: Blk | None) -> bool:
    """A running head or a footer, caught by the one property furniture has and
    prose does not: it repeats verbatim, page after page."""
    if b.heading or len(b.text.strip()) > 80:
        return False
    return _REPEATS.get(_norm(b.text), 0) >= 3


# A page number the extractor did not lift OUT of the line but welded INTO it —
# D-459's case, and the one fault in this list that leaves no block boundary
# behind to notice. "the cause to its effect, 61 by positing finite modes".
_WELD = re.compile(r"(?<=[^\W\d_]{2}[ ,;])\s*\d{1,3}\s(?=[^\W\d_])", re.UNICODE)


def r9_number_welded_in(b: Blk, prev: Blk | None, nxt: Blk | None) -> bool:
    if b.heading or len(b.text.strip()) < 80:
        return False
    return bool(_WELD.search(b.text))


RULES = [
    ("R1 starts lower-case", r1_starts_lower, "tear"),
    ("R1n orphan of a seam", r1n_orphan_half, "seam"),
    ("R2a ends on a hyphen", r2a_ends_hyphen, "tear"),
    ("R2b ends unfinished", r2b_ends_unfinished, "tear"),
    ("R2n cut off at a seam", r2n_stopped_short, "seam"),
    ("R3 digits only", r3_digits_only, "furniture"),
    ("R4 short between long", r4_short_between_long, "furniture"),
    ("R6 repeats verbatim", r6_says_it_again, "furniture"),
    ("R9 number welded in", r9_number_welded_in, "welded"),
]


def _load_repeats(blocks: list[Blk]) -> None:
    _REPEATS.clear()
    for b in blocks:
        if not b.heading and len(b.text.strip()) <= 80:
            _REPEATS[_norm(b.text)] = _REPEATS.get(_norm(b.text), 0) + 1


def lower_of(prev: Blk | None, flag: Blk, nxt: Blk | None) -> Blk:
    """Which half of a seam the flag was raised on. R1n flags the orphan
    underneath (so the pair is prev+flag); R2n flags the half that was cut off
    (so it is flag+next). Told apart by which side actually forms a seam."""
    return flag if _torn_seam(prev, flag) else (nxt if nxt is not None else flag)


def _flags(blocks: list[Blk], rule) -> list[int]:
    out = []
    for i, b in enumerate(blocks):
        prev = blocks[i - 1] if i else None
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        if rule(b, prev, nxt):
            out.append(i)
    return out


# ── the two sides ────────────────────────────────────────────────────────────

def epub_blocks(path: Path) -> list[Blk]:
    """The real book, by the pipeline's own block rule — the same partition the
    payload is built from, so the counts mean what they mean everywhere else."""
    from lxml import etree

    from app.epub import safe_read_epub
    from app.translator import _find_paragraphs

    book = safe_read_epub(path)
    out: list[Blk] = []
    for item in documents(book):
        try:
            root = etree.fromstring(item.get_content(), etree.HTMLParser())
        except Exception:
            continue
        if root is None:
            continue
        for el in _find_paragraphs(root):
            tag = etree.QName(el).localname.lower() if el.tag else ""
            out.append(Blk(text=el.xpath("string()").strip(),
                           heading=tag in {"h1", "h2", "h3", "h4", "h5", "h6"}))
    return [b for b in out if b.text]


def converted_blocks(pdf: Path, cache: Path) -> list[Blk]:
    """The book AS THE READER WILL SEE IT.

    Deliberately the whole conversion and not `extract_book`: Proof & Fix opens
    on `source.epub`, which is downstream of folio dropping, hyphen repair and
    section cutting. Measuring the extractor's blocks instead would credit the
    rules with finding faults the conversion has already fixed — and two of them
    turned out to be exactly that.

    `repair_hyphens=False` because the repair is the conversion's one network
    call. It only ever JOINS words the rule already guessed at, so leaving it off
    can make the tear rules look better than they are, never worse — and it keeps
    a 31-book run free and repeatable.
    """
    from app.pdf_epub import convert

    out = cache / f"{pdf.stem}.epub"
    if not out.exists():
        cache.mkdir(parents=True, exist_ok=True)
        convert(pdf, out, mode="book", repair_hyphens=False)
    return epub_blocks(out)


def verdict(flag: Blk, epub_norm: list[str], kind: str,
            prev: Blk | None = None, nxt: Blk | None = None) -> str:
    """CONFIRMED / REFUTED / UNMATCHED for one flagged block.

    Block-by-block rather than against one concatenated string: joining the real
    book's paragraphs end to end invents substrings that span a boundary, and
    those would read as confirmations of tears that never happened.
    """
    if kind == "seam":
        # The direct test, and the only honest one for a tear: if these two
        # halves were ONE paragraph in the real book, then joining them back
        # together should reproduce it. Asking instead whether the orphan alone
        # appears inside some paragraph answers a much weaker question and sends
        # most of its evidence to "unmatched" — which is what the first run of
        # this script did.
        upper, lower = (prev, flag) if flag is lower_of(prev, flag, nxt) else (flag, nxt)
        if upper is None or lower is None:
            return "unmatched"
        joined = _norm(upper.text) + _norm(lower.text)
        if len(joined) < 40:
            return "unmatched"
        if any(joined == block for block in epub_norm):
            return "confirmed"
        if any(joined in block for block in epub_norm):
            return "confirmed"
        # …and the counter-evidence: both halves standing alone in the real book
        # means the real book breaks there too, so nothing was torn.
        if (_norm(upper.text) in epub_norm) and (_norm(lower.text) in epub_norm):
            return "refuted"
        return "unmatched"
    if kind == "welded":
        # The test that fits this fault and no other: take the digits out of both
        # sides. If the paragraph then matches the real book exactly, the only
        # difference between them WAS the number — which is the finding.
        bare = re.sub(r"[0-9]+", "", _norm(flag.text))
        if len(bare) < 40:
            return "unmatched"
        for block in epub_norm:
            if re.sub(r"[0-9]+", "", block) == bare:
                return "refuted" if block == _norm(flag.text) else "confirmed"
        return "unmatched"
    text = _norm(flag.text)
    if len(text) < 4:
        # Too short to look up either way — "61" is a substring of half a book.
        # For the furniture rules that is the point, and handled below.
        return "confirmed" if kind == "furniture" and text not in epub_norm else "unmatched"
    if text in epub_norm:
        return "refuted"
    if any(text in block for block in epub_norm):
        return "confirmed" if kind == "tear" else "refuted"
    return "confirmed" if kind == "furniture" else "unmatched"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", type=Path, help="JSON of [score, pdf, epub]")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", type=Path, help="write the per-book rows here")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/libyx-proof-hints"),
                    help="where converted EPUBs are kept between runs")
    args = ap.parse_args()

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")

    pairs = json.loads(args.pairs.read_text())
    if args.limit:
        pairs = pairs[: args.limit]

    seam_detail: list[tuple[str, int, int, int, int]] = []
    noise: dict[str, list[float]] = defaultdict(list)     # per-book flags/1000
    yield_: dict[str, list[float]] = defaultdict(list)
    tally: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    rows = []
    epub_total = pdf_total = 0

    print(f"{'book':34s} {'conv':>6s} {'real':>6s}   "
          + " ".join(f"{name.split()[0]:>5s}" for name, _, _ in RULES))
    print("-" * 100)

    for _, pdf_path, epub_path in pairs:
        pdf, epub = Path(pdf_path), Path(epub_path)
        try:
            pb = converted_blocks(pdf, args.cache)
            eb = epub_blocks(epub)
        except Exception as exc:
            print(f"{pdf.name[:34]:34s} FAILED {type(exc).__name__}: {exc}"[:98])
            continue
        if not pb or not eb:
            print(f"{pdf.name[:34]:34s} SKIP (conv={len(pb)} real={len(eb)})")
            continue
        epub_total += len(eb)
        pdf_total += len(pb)
        epub_norm = [_norm(b.text) for b in eb]

        cells = []
        row = {"name": pdf.name, "pdf_blocks": len(pb), "epub_blocks": len(eb)}
        for name, rule, kind in RULES:
            # The book-level rules read their own side's bag, never the other's.
            _load_repeats(eb)
            e_hits = _flags(eb, rule)
            _load_repeats(pb)
            p_hits = _flags(pb, rule)
            n = 1000 * len(e_hits) / len(eb)
            y = 1000 * len(p_hits) / len(pb)
            noise[name].append(n)
            yield_[name].append(y)
            for i in p_hits:
                tally[name][verdict(
                    pb[i], epub_norm, kind,
                    pb[i - 1] if i else None,
                    pb[i + 1] if i + 1 < len(pb) else None)] += 1
            if name.startswith("R1n") and p_hits:
                torn = sound = none = 0
                for i in p_hits:
                    v = verdict(pb[i], epub_norm, kind,
                                pb[i - 1] if i else None,
                                pb[i + 1] if i + 1 < len(pb) else None)
                    torn += v == "confirmed"
                    sound += v == "refuted"
                    none += v == "unmatched"
                seam_detail.append((pdf.name, len(p_hits), torn, sound, none))
            cells.append(f"{n:5.0f}")
            row[name] = {"noise": round(n, 1), "yield": round(y, 1),
                         "epub_hits": len(e_hits), "pdf_hits": len(p_hits)}
        rows.append(row)
        print(f"{pdf.name[:34]:34s} {len(pb):6d} {len(eb):6d}   " + " ".join(cells))

    if not rows:
        return 1

    print("-" * 100)
    print(f"\nn={len(rows)} books · {pdf_total} converted blocks · {epub_total} real blocks")
    print("\nNOISE FLOOR — flags per 1000 paragraphs of a book with nothing wrong")
    print(f"  {'rule':24s} {'median':>7s} {'mean':>7s} {'worst':>7s} {'books>1%':>9s}")
    for name, _, _ in RULES:
        vals = sorted(noise[name])
        over = sum(1 for v in vals if v > 10)
        print(f"  {name:24s} {statistics.median(vals):7.1f} "
              f"{statistics.mean(vals):7.1f} {vals[-1]:7.1f} {over:6d}/{len(vals)}")

    print("\nYIELD — flags per 1000 paragraphs of the CONVERTED book")
    print(f"  {'rule':24s} {'median':>7s} {'mean':>7s}")
    for name, _, _ in RULES:
        vals = sorted(yield_[name])
        print(f"  {name:24s} {statistics.median(vals):7.1f} {statistics.mean(vals):7.1f}")

    print("\nVERDICT on every flag raised on the converted side")
    print(f"  {'rule':24s} {'flags':>7s} {'confirmed':>10s} {'refuted':>9s} {'unmatched':>10s}")
    for name, _, _ in RULES:
        t = tally[name]
        total = sum(t.values()) or 1
        print(f"  {name:24s} {sum(t.values()):7d} "
              f"{100*t['confirmed']/total:9.0f}% {100*t['refuted']/total:8.0f}% "
              f"{100*t['unmatched']/total:9.0f}%")

    # ── the seam rule, book by book ──────────────────────────────────────────
    # Printed separately because its headline is not readable without it. Three
    # of these books dominate the totals for reasons that are facts about the
    # TWIN rather than about the rule: two whose EPUB paginates so differently
    # that nothing matches, and one whose EPUB is itself a PDF conversion
    # carrying the same tears. A rule judged on the aggregate alone is judged
    # mostly on those three.
    print("\nSEAM RULE, PER BOOK — flags · torn · sound · no answer")
    print(f"  {'book':42s} {'flags':>5s} {'torn':>5s} {'sound':>5s} {'none':>5s}")
    grand = [0, 0, 0, 0]
    clean = [0, 0, 0]
    for row in sorted(seam_detail, key=lambda r: -r[1]):
        name, hits, torn, sound, none = row
        print(f"  {name[:42]:42s} {hits:5d} {torn:5d} {sound:5d} {none:5d}")
        grand[0] += hits; grand[1] += torn; grand[2] += sound; grand[3] += none
        # A twin that answers almost nothing, or that agrees with every flag, is
        # not a gold standard for this question — it is a second conversion.
        if none < hits * 0.9 and sound < hits * 0.9:
            clean[0] += hits; clean[1] += torn; clean[2] += sound
    judged = grand[1] + grand[2]
    print(f"  {'ALL':42s} {grand[0]:5d} {grand[1]:5d} {grand[2]:5d} {grand[3]:5d}")
    if judged:
        print(f"\n  of the {judged} flags the twin can judge: "
              f"{100*grand[1]/judged:.0f}% torn, {100*grand[2]/judged:.0f}% sound")
    cj = clean[1] + clean[2]
    if cj:
        print(f"  excluding twins that cannot answer or that carry the same "
              f"breaks: {cj} judged, {100*clean[1]/cj:.0f}% torn")

    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        print(f"\nrows → {args.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
