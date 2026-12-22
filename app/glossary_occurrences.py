"""How often each glossary entry occurs in the book — for the review editor.

The editor shows every entry the extraction produced, unsorted, in whatever
order the model returned them. MEASURED on the 67-book library: a median book
has 18 terms and **64 names**, the worst has 405 terms — and with the term pass
on, 58 % of the terms occur once or not at all
(LONG_SERIES_SCALE_INVESTIGATION.md §17). So the reviewer's attention is spent
mostly on entries that cannot affect this book's translation, because an entry
occurring once cannot be rendered inconsistently — which is the reason the
render-side floor (D-253) drops them from the prompt in the first place.

This computes the counts so the editor can put the entries that matter first and
fold the tail away. Two deliberate choices:

**Not stored in `glossary.json`.** That file's shape is load-bearing —
`merge_series_glossary`, `dedupe_glossary_entries` and the editor's own save path
all operate on it, and a count is a fact about *this volume* that would be wrong
the moment the glossary carries into the next one. It goes in a sibling file the
editor reads and nothing else depends on.

**Computed where the chapters are already in memory**, at the end of the glossary
phase, so no EPUB is re-opened for it. MEASURED: 77 probes over a 529 000-char
book is 0.29 s, ~3.7 ms per probe — about a second at 300 entries. That is not
the O(entries x book) ranking that takes 62 s at 1 000 entries on a doorstopper;
the same cost applies, but the editor's lists are two orders of magnitude
smaller.

Best-effort throughout: a book whose glossary was built before this shipped has
no sibling file, and the editor falls back to the flat list it always showed.

**Counts written before session 231 are LOW.** The probe gained English plural
tolerance then (see `translator._plural_forms`); 7.4 % of the 10 001 probes in a
72-book library counted differently afterwards. Nothing migrates the sibling
files, because a stale count only mis-ORDERS the editor — the prompt reads a
fresh count every run. `count_glossary_occurrences` (the backfill in
cli/sidecar.py) rewrites one on request.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

OCCURRENCES_FILENAME = "glossary_occurrences.json"


def compute_occurrences(glossary: dict, chapters: list[str]) -> dict:
    """`{"terms": {term: n}, "names": {name: n}}` over the whole book.

    Word-boundary, case-insensitive, tolerant of the English plural —
    `translator._occurrences`, the same probe the render-side floor and the
    ranking use, so the editor's ordering and the prompt's filtering can never
    disagree about what is rare.
    """
    from app.translator import _occurrences

    text = "\n\n".join(chapters)
    if not text.strip():
        return {"terms": {}, "names": {}}

    terms: dict[str, int] = {}
    for entry in (glossary.get("terms") or []):
        probe = (entry.get("term") or "").strip() if isinstance(entry, dict) else ""
        if probe and probe not in terms:
            terms[probe] = _occurrences(probe, text)

    names: dict[str, int] = {}
    for value in (glossary.get("names") or []):
        probe = value.strip() if isinstance(value, str) else ""
        if probe and probe not in names:
            names[probe] = _occurrences(probe, text)

    return {"terms": terms, "names": names}


def write_occurrences(root: Path, glossary: dict, chapters: list[str]) -> None:
    """Write the sibling file. Never raises — this is a display aid, and a book
    whose glossary was paid for must not fail because a convenience did."""
    from app.storage import write_text_atomic

    try:
        data = compute_occurrences(glossary, chapters)
        write_text_atomic(
            root / OCCURRENCES_FILENAME,
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rare = sum(1 for n in data["terms"].values() if n <= 1)
        logger.info(
            "Glossary occurrences: %d term(s), %d name(s) counted "
            "(%d term(s) occur at most once and will not reach the prompt)",
            len(data["terms"]), len(data["names"]), rare,
        )
    except Exception as exc:                      # belt and braces
        logger.warning("Glossary occurrence count failed (%s) — the editor "
                       "falls back to an unsorted list", exc)
