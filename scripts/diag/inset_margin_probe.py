"""Why are some block quotations not found — and would a different margin find them?

Read-only probe for docs/PDF_TYPOGRAPHY_INVESTIGATION.md §7. `page_margin`
answers with the left edge most of a page's lines share; on a page that is
mostly quotation that is the QUOTATION's edge, nothing on the page is then
"pulled in", and the quotation arrives as a paragraph (its docstring says so).

The variant asked here: the LEFTMOST left edge that at least
`INDENTED_BLOCK_MIN_LINES` lines share, when it lies a whole indent step left
of the commonest one. Nothing can be set left of a page's margin except an
outdent, so on a page of prose-plus-quotation that is the prose's edge. The
override that FELL (see `page_margin`) used the book's `body_left`, which is
the wrong frame on half the pages of a two-frame book; this reads the page.

    python scripts/diag/inset_margin_probe.py BOOK.pdf            # one book
    python scripts/diag/inset_margin_probe.py --pairs PDF_DIR EPUB_DIR…

Per book: blocks and inset blocks under each rule, and — with --pairs — the
M2 ratio against the publisher's EPUB under each, which is the gate every
change to paragraphing has to pass (memory: dual-format corpus).
"""

from __future__ import annotations

import logging
import statistics
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import pdf_extract as PX  # noqa: E402

_ORIGINAL = PX.page_margin


def _rep(counts, edge):
    """The most common raw edge within a point of `edge` — a cluster's own value."""
    return max((x for x in counts if abs(x - edge) <= 1), key=lambda x: (counts[x], -x))


def jitter_mode(page):
    """Variant A: the commonest left edge with one point of jitter pooled.

    `page_margin` counts `round(x0)`, so a margin that wanders between 61.4 and
    62.7 is split across three buckets and a quotation set cleanly at 74 can
    outnumber each of them — measured on one book's page 108.

    Only a WHOLE STEP overrides the raw answer. Moving a margin by a point on a
    scanned page puts the lines beside it past `INSET_MEASURE_TOLERANCE`, and
    one scanned book lost 970 paragraphs to exactly that (corpus run 1).
    """
    raw = _ORIGINAL(page)
    if raw is None:
        return None
    lines = [l for l in page if not l.aside]
    counts = Counter(round(l.x0) for l in lines)
    best = max(counts, key=lambda e: (sum(n for x, n in counts.items() if abs(x - e) <= 1),
                                      counts[e], -e))
    rep = _rep(counts, best)
    return float(rep) if abs(rep - raw) >= PX.INDENT_MIN_DELTA else raw


_BASE = None  # which mode function variant B builds on


def leftmost_margin(page):
    """The variant: leftmost well-populated edge, if a whole step left of the mode.

    Guarded, because a page with two left edges is not always prose plus a
    quotation. It is also a two-column index (the left column is not the
    margin of the right one) and a page of notes set with hanging indents
    (the continuation lines are full measure). So the override needs BOTH:
    the leftmost edge carries lines that run the page's full measure, and the
    lines at the commonest edge mostly stop short of it — a quotation is set to
    a narrower measure than the page.
    """
    mode = (_BASE or _ORIGINAL)(page)
    if mode is None:
        return None
    lines = [l for l in page if not l.aside]
    counts = Counter(round(l.x0) for l in lines)
    left = None
    for edge in sorted(counts):
        near = sum(n for x, n in counts.items() if abs(x - edge) <= 1)
        if near >= PX.INDENTED_BLOCK_MIN_LINES:
            left = edge
            break
    if left is None:
        return mode
    left = _rep(counts, left)
    if left > mode - PX.INDENT_MIN_DELTA:
        return mode
    ends = sorted(l.x1 for l in lines)
    right = ends[int(len(ends) * 0.95)]
    full_at_left = sum(1 for l in lines if abs(round(l.x0) - left) <= 1
                       and right - l.x1 <= PX.JUSTIFIED_TOLERANCE)
    at_mode = [l for l in lines if abs(round(l.x0) - mode) <= 1]
    short = sum(1 for l in at_mode if right - l.x1 > PX.INSET_MEASURE_TOLERANCE)
    # …and the indented lines stand in a FEW unbroken runs. An index sets its
    # entries at the left edge and their turnovers indented, so the two edges
    # alternate all down the page; a quotation is one run, two at most.
    runs, inside = 0, False
    for l in lines:
        here = abs(round(l.x0) - mode) <= 1
        if here and not inside:
            runs += 1
        inside = here
    if full_at_left >= 2 and short >= 0.8 * len(at_mode) and runs <= MAX_RUNS:
        return float(left)
    return mode


MAX_RUNS = 3


_ORIGINAL_RUNS = PX.indented_runs


def _edge_run(page, runs, last: bool) -> bool:
    """Does this run hold the page's last (or first) body line?"""
    lines = [l for l in page if not l.aside]
    if not lines or not runs:
        return False
    return (runs[-1][-1] is lines[-1]) if last else (runs[0][0] is lines[0])


def seam_by_depth(page, previous=None, following=None):
    """Variant C: also join a run across the page turn by INDENT DEPTH.

    A book printed on two frames sets the same quotation 74pt in on one page
    and 70.8pt on the next, against margins of 62 and 58. The seam rule
    compares the two absolute edges and refuses a 3.2pt difference; measured
    from each page's own margin the depths are 12.0 and 12.8. Joined only when
    the run really is at the seam: the last line of one page and the first of
    the next.
    """
    joined = _ORIGINAL_RUNS(page, previous, following)
    runs = PX._raw_indented_runs(page)
    if not runs:
        return joined
    margin = PX.page_margin(page)
    if margin is None:
        return joined
    tol = PX.INSET_MEASURE_TOLERANCE
    changed = False
    if previous:
        pm = PX.page_margin(previous)
        before = PX._raw_indented_runs(previous, pm) if pm is not None else []
        if (before and _edge_run(previous, before, last=True)
                and _edge_run(page, runs, last=False)
                and abs(before[-1][0].x0 - runs[0][0].x0) > tol
                and abs((before[-1][0].x0 - pm) - (runs[0][0].x0 - margin)) <= tol):
            runs[0] = [*before[-1], *runs[0]]
            changed = True
    if following:
        fm = PX.page_margin(following)
        after = PX._raw_indented_runs(following, fm) if fm is not None else []
        if (after and _edge_run(following, after, last=False)
                and _edge_run(page, runs, last=True)
                and abs(after[0][0].x0 - runs[-1][0].x0) > tol
                and abs((after[0][0].x0 - fm) - (runs[-1][0].x0 - margin)) <= tol):
            runs[-1] = [*runs[-1], *after[0]]
            changed = True
    if not changed:
        return joined
    # Whatever the original joined at the other seam still counts.
    extra = [r for r in runs if len(r) >= PX.INDENTED_BLOCK_MIN_LINES]
    seen = {id(l) for r in extra for l in r}
    return extra + [r for r in joined if not any(id(l) in seen for l in r)]


VARIANTS = ("today", "a", "b", "ab", "c", "abc")
# After the fixes shipped in `pdf_extract` (D-713), "today" IS A+B+C and the
# variants would apply it twice. `VARIANTS=today` re-runs the gate on the code
# as it is; compare against the abc column of a run made before the change.
import os as _os
if _os.environ.get("VARIANTS"):
    VARIANTS = tuple(_os.environ["VARIANTS"].split(","))


_ORIGINAL_RAW = PX._raw_indented_runs


def _scoped(fn, margin_fn):
    """`fn` with `page_margin` swapped for `margin_fn` only while it runs.

    The margin is also what `page_frames` clusters to decide whether a book is
    printed on two frames — a book-wide verdict. Patching it globally moved that
    verdict on a scanned book and cost 970 paragraphs (corpus run 2), so the
    variants are confined to the one question they answer: is this run of lines
    pulled in?
    """
    def wrapped(*args, **kwargs):
        saved = PX.page_margin
        PX.page_margin = margin_fn
        try:
            return fn(*args, **kwargs)
        finally:
            PX.page_margin = saved
    return wrapped


def _install(variant: str) -> None:
    global _BASE
    _BASE = jitter_mode if variant in ("ab", "abc") else None
    PX.page_margin = _ORIGINAL
    margin_fn = {"today": _ORIGINAL, "a": jitter_mode, "c": _ORIGINAL,
                 "b": leftmost_margin, "ab": leftmost_margin,
                 "abc": leftmost_margin}[variant]
    runs_fn = seam_by_depth if "c" in variant else _ORIGINAL_RUNS
    if variant == "today":
        PX._raw_indented_runs = _ORIGINAL_RAW
        PX.indented_runs = _ORIGINAL_RUNS
    else:
        PX._raw_indented_runs = _scoped(_ORIGINAL_RAW, margin_fn)
        PX.indented_runs = _scoped(runs_fn, margin_fn)


def run(pdf: Path, variant: str):
    _install(variant)
    try:
        book = PX.extract_book(pdf, with_images=False)
    finally:
        _install("today")
    blocks = book.blocks
    side = sum(max(sum(len(r) for r in b.cells), 1) if b.kind == "table" else 1
               for b in blocks)
    words = Counter(w for b in blocks for w in b.text.split())
    return {"blocks": side, "inset": sum(1 for b in blocks if b.inset),
            "words": words, "book": book}


def one(pdf: Path) -> None:
    import os

    base = run(pdf, "today")
    before = {bl.text[:60] for bl in base["book"].blocks if bl.inset}
    print(f"today : {base['blocks']} blocks, {base['inset']} inset")
    for v in VARIANTS[1:]:
        r = run(pdf, v)
        gained = [bl for bl in r["book"].blocks if bl.inset and bl.text[:60] not in before]
        now = {bl.text[:60] for bl in r["book"].blocks if bl.inset}
        lost = len(before - now)
        print(f"{v:6}: {r['blocks']} blocks, {r['inset']} inset, +{len(gained)} -{lost}, "
              f"words same={r['words'] == base['words']}")
        for bl in gained[:int(os.environ.get("SHOW", "0"))]:
            print(f"    p{bl.page:<4} {bl.text[:60]!r}")


def pairs(pdf_dir: str, epub_dirs: list[str]) -> None:
    import os

    from measure_pdf_paragraphs import discover, epub_blocks

    only = {int(x) for x in os.environ.get("ONLY", "").split(",") if x}
    rows = []
    for n, (_s, pdf, epub) in enumerate(discover(Path(pdf_dir).expanduser(),
                                                 [Path(d).expanduser() for d in epub_dirs]), 1):
        if only and n not in only:
            continue
        try:
            ref, _w = epub_blocks(Path(epub))
            res = {v: run(Path(pdf), v) for v in VARIANTS}
        except Exception as exc:  # noqa: BLE001
            print(f"book {n:2}: failed ({type(exc).__name__})", flush=True)
            continue
        if not ref:
            continue
        rows.append({v: res[v]["blocks"] / ref for v in VARIANTS})
        base = res["today"]
        cells = "  ".join(
            f"{v}: {res[v]['blocks']:5}/{res[v]['inset']:4}"
            f"{'' if res[v]['words'] == base['words'] else ' WORDS!'}"
            for v in VARIANTS)
        print(f"book {n:2}: ref {ref:5}  {cells}", flush=True)
    for v in VARIANTS:
        rs = [r[v] for r in rows]
        print(f"{v:6}: median {statistics.median(rs):.3f}  within ±25% "
              f"{sum(1 for r in rs if 0.75 <= r <= 1.25)}/{len(rs)}  "
              f"books changed {sum(1 for r in rows if r[v] != r.get('today', r[v]))}")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "--pairs":
        pairs(sys.argv[2], sys.argv[3:])
    else:
        one(Path(sys.argv[1]))
