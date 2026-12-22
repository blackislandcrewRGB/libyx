"""Would space above/below and a right indent find the quotations the indent rule misses?

docs/PDF_TYPOGRAPHY_INVESTIGATION.md §7c. `indented_runs` needs three lines
in a row pulled in from the margin, so a one- or two-line quotation is
invisible to it — it looks exactly like the first line of a paragraph. A reader
sees it anyway, by two more signals the typesetter gave it: extra space above
and below, and a right edge pulled in as well as the left.

For every block the import did NOT mark inset, this measures those signals from
the block's own lines, and scores candidate rules against the publisher's EPUB
(the same truth as `inset_precision_probe.py`: blockquote, or an
extract/quote/epigraph/verse/list class, counts as set off).

    ONLY=10,13,17 python scripts/diag/inset_gap_probe.py PDF_DIR EPUB_DIR…
    python scripts/diag/inset_gap_probe.py --book BOOK.pdf   # no truth: counts only

Counts only; no book text is printed. Free — no model is called.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import pdf_extract as PX  # noqa: E402

_REAL_RUNS = PX.indented_runs


def extract_with_lines(pdf: Path):
    """The book, plus each non-inset paragraph block's own lines and neighbours."""
    seen: dict[int, list] = {}

    def spy(page, previous=None, following=None):
        if page:
            seen.setdefault(page[0].page, page)
        return _REAL_RUNS(page, previous, following)

    PX.indented_runs = spy
    try:
        book = PX.extract_book(pdf, with_images=False)
    finally:
        PX.indented_runs = _REAL_RUNS
    flat = [l for n in sorted(seen) for l in seen[n] if not l.aside]
    where = {(l.page, round(l.y1, 3), round(l.x0, 3)): k for k, l in enumerate(flat)}
    starts = []
    for b in book.blocks:
        k = where.get((b.page, round(b.top, 3), round(b.left, 3)))
        starts.append(k)
    out = []
    for n, b in enumerate(book.blocks):
        k = starts[n]
        if k is None:
            continue
        end = next((s for s in starts[n + 1:] if s is not None), len(flat))
        if end <= k:
            continue
        out.append((b, flat[k:end], flat[k - 1] if k else None,
                    flat[end] if end < len(flat) else None, seen))
    return book, out


def features(block, lines, above, below, seen, typo):
    page = seen.get(lines[0].page) or lines
    margin = PX.inset_margin(page)
    if margin is None:
        return None
    ends = sorted(l.x1 for l in page)
    right = ends[int(len(ends) * 0.95)]
    step = PX.INDENT_MIN_DELTA
    left_in = all(l.x0 >= margin + step for l in lines)
    body = lines[:-1] if len(lines) > 1 else []
    right_in = bool(body) and all(right - l.x1 >= step for l in body) and \
        max(l.x1 for l in body) - min(l.x1 for l in body) <= PX.INSET_MEASURE_TOLERANCE
    lead = typo.leading or 0
    threshold = typo.para_gap if typo.para_gap else max(
        lead * PX.PARA_GAP_FACTOR, lead + PX.PARA_GAP_MIN_HEADROOM)

    def gap(a, b):
        if a is None or b is None or a.page != b.page:
            return None
        return PX._leading_gap(a, b)

    g_above, g_below = gap(above, lines[0]), gap(lines[-1], below)
    return {
        "lines": len(lines),
        "left_in": left_in,
        "right_in": right_in,
        "air_above": g_above is not None and g_above > threshold,
        "air_below": g_below is not None and g_below > threshold,
        "page_turn": g_above is None or g_below is None,
    }


RULES = {
    "left+air both": lambda f: f["left_in"] and f["air_above"] and f["air_below"],
    "left+air one": lambda f: f["left_in"] and (f["air_above"] or f["air_below"]),
    "left+right": lambda f: f["left_in"] and f["right_in"],
    "left+(air both|right)": lambda f: f["left_in"] and (
        (f["air_above"] and f["air_below"]) or f["right_in"]),
    "air both (any indent)": lambda f: f["air_above"] and f["air_below"],
}


def score_book(pdf: Path, index) -> dict[str, Counter]:
    from inset_precision_probe import verdict
    from structure_quote_probe import truth_of

    book, rows = extract_with_lines(pdf)
    tally = {name: Counter() for name in RULES}
    missed = Counter()
    for b, lines, above, below, seen in rows:
        if b.inset or b.kind != "paragraph":
            continue
        f = features(b, lines, above, below, seen, book.typography)
        if f is None:
            continue
        truth = truth_of(b.text, index) if index is not None else None
        setoff = None if truth is None else truth in ("quote", "verse", "list")
        if setoff:
            missed["publisher set-off, not inset"] += 1
        for name, rule in RULES.items():
            fires = rule(f)
            if index is None:
                tally[name]["fires"] += fires
                continue
            if setoff is None:
                tally[name]["fires, no truth"] += fires
            elif fires:
                tally[name]["tp" if setoff else "fp"] += 1
            elif setoff:
                tally[name]["fn"] += 1
    tally["_"] = missed
    return tally


def main() -> int:
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "--book":
        t = score_book(Path(sys.argv[2]), None)
        for name in RULES:
            print(f"{name:24}: fires {t[name]['fires']}")
        return 0
    from measure_pdf_paragraphs import discover
    from structure_quote_probe import publisher_truth

    only = {int(x) for x in os.environ.get("ONLY", "").split(",") if x}
    total = {name: Counter() for name in RULES}
    total_missed = Counter()
    pairs = discover(Path(sys.argv[1]).expanduser(), [Path(p).expanduser() for p in sys.argv[2:]])
    for n, (_s, pdf, epub) in enumerate(pairs, 1):
        if only and n not in only:
            continue
        t = score_book(Path(pdf), publisher_truth(Path(epub)))
        total_missed.update(t.pop("_"))
        print(f"book {n:2}: " + "  ".join(
            f"{name}: tp{c['tp']} fp{c['fp']} fn{c['fn']}" for name, c in t.items()), flush=True)
        for name, c in t.items():
            total[name].update(c)
    print(f"\npublisher set-off blocks the import did not mark: {sum(total_missed.values())}")
    for name, c in total.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        print(f"{name:24}: tp {tp:4} fp {fp:4} fn {fn:4}  precision {prec:.0%}  "
              f"recall {rec:.0%}  (fires without truth: {c['fires, no truth']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
