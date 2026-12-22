"""What actually happened to each chapter of a book that has already been run.

The chapter picker is rebuilt from `source.epub` on every assess pass and has
never looked at `chapters/`, so it cannot tell the user which chapters came back
translated and which came back in the source language. This module supplies that
missing half.

The distinction that matters, and the reason this is not a one-line check: a
chapter the user **chose to skip** and a chapter that was **selected and came
back untranslated anyway** are byte-identical on disk — both are the source
XHTML written through verbatim. Nothing in the file separates them.

The discriminator is what the RUN ACTUALLY DID, and the only record of that is
`production_summary.json`'s `skipped_chapters`. An earlier version of this module
reconstructed the intent from the preflight classifier plus the user's saved
`chapter_overrides` instead, on the reasoning that `skipped_chapters` decays
across resumes (P5). Measured against the real library, that was wrong twice
over: **0 of 75 books carry `chapter_overrides`** (absence is ambiguous anyway —
it means either "kept every default" or "translated before the picker existed"),
while 49 carry `skipped_chapters`. So the reconstruction silently degraded into
"whatever the heuristic thinks today", and reported it as the user's decision:
The Reckoning's bibliography, credits and back-matter card were all skipped by the
run and every one was labelled "was selected".

Hierarchy now, strongest evidence first:
  1. the run's own `skipped_chapters` names it            → the user skipped it
  2. a persisted `chapter_overrides` entry covers it      → believe it
  3. the run record exists and does NOT name it           → it was selected
  4. no record of either kind                             → UNKNOWN, and say so

P5 still applies to step 3: a resume rewrites the list shorter, so a chapter
skipped in run 1 can go unlisted in run 2 and be read as "selected". That is a
narrower error than the one it replaces, and it is a limitation of the artifact,
not of the inference.

See docs/ECHO_UNTRANSLATED_OUTPUT_INVESTIGATION.md §6b for why detection stops
here and hands over to the user: no content-blind rule separates "the model gave
up" from "this text should stay in the source language" — measured at 4 true
positives in 85 flags — because the distinction is semantic and the pipeline has
no semantic layer. This module reports; it never decides.

Facts only. Never raises on book content, never writes.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from lxml import etree

from app.batch_marker import _find_leaves, _inner_html, _strip_empty_page_anchors
from app.storage import safe_id

logger = logging.getLogger(__name__)

# Same letter test as count_untranslated_blocks (storage.py) — a block with no
# letter carries no translatable content, so its being identical to the source
# means nothing. Keeping the two in step matters: a discrepancy would let the
# gap count and this view disagree about the same chapter.
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_TAG_RE = re.compile(r"<[^>]+>")

# The five states a chapter can be in after a run.
STATE_TRANSLATED = "translated"
STATE_GAPS = "gaps"
STATE_UNCHANGED_SKIPPED = "unchanged_skipped"
STATE_UNCHANGED_SELECTED = "unchanged_selected"
# Came back identical to the source and there is NO record of whether that was
# intended. Distinct from the two above on purpose: claiming either without
# evidence is exactly the defect this state exists to stop.
STATE_UNCHANGED_UNKNOWN = "unchanged_unknown"
# The chapter holds no letter-bearing text at all — a cover, a title-page image,
# a blank plate. Nothing was translated because there was nothing TO translate,
# which is neither an outcome nor a choice; it is a property of the chapter.
# 200 of 2 962 chapters on this machine (6.8%), and every one of them used to
# report "translated".
STATE_NO_TEXT = "no_text"
# The file exists but could not be lined up against its source (unparseable, or
# the block count moved). Rare — 1 chapter in 2 962 — and the honest answer is
# that we do not know, not "translated".
STATE_UNKNOWN = "unknown"
STATE_MISSING = "missing"


@dataclass(frozen=True)
class ChapterStatus:
    """One chapter's outcome. `unchanged_blocks` / `total_blocks` are None when
    the two sides could not be compared (unparseable, or the block count moved
    because the chapter's structure changed) — reported as unknown rather than
    guessed at."""
    state: str
    unchanged_blocks: int | None
    total_blocks: int | None

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "unchanged_blocks": self.unchanged_blocks,
            "total_blocks": self.total_blocks,
        }


def _blocks(raw: bytes) -> list[str] | None:
    """The chapter's translatable blocks, extracted exactly as the pipeline
    extracts them, so "block" here means what it means everywhere else."""
    try:
        root = etree.fromstring(
            raw, etree.XMLParser(resolve_entities=False, no_network=True,
                                 recover=True, huge_tree=True),
        )
        if root is None:
            return None
        return [_inner_html(_strip_empty_page_anchors(el))
                for el in _find_leaves(root)]
    except Exception:
        return None


def _has_letters(html: str) -> bool:
    return bool(_LETTER_RE.search(_TAG_RE.sub("", html)))


def compute_chapter_states(
    doc_items: list[tuple[str, str, bytes]],
    *,
    chapters_dir: Path,
    overrides: dict[str, bool] | None = None,
    skipped_names: set[str] | None = None,
) -> dict[str, ChapterStatus]:
    """Map chapter_id → what happened to it on the last run.

    `skipped_names` is `production_summary.json`'s `skipped_chapters` — the run's
    own record of what it passed through untranslated, keyed by the same
    `item.get_name()` the spine yields. `None` means the book has no such record
    (a pre-feature run), which is a different thing from an empty list and is why
    the parameter is nullable. `overrides` is the user's persisted picker
    deviations, believed only where the run record is silent.

    The classifier's verdict is deliberately NOT consulted: it describes what the
    heuristic would do *today*, which is not evidence of what a past run did, and
    presenting it as such is the defect this signature was changed to fix.

    Returns {} when the book has no chapters directory — a book that was never
    run has no outcome to report.
    """
    try:
        # An EMPTY chapters/ is a book that was never run, not a book whose every
        # chapter went missing. The directory can exist without a run having
        # written anything, and reporting 188 chapters as "not translated" for a
        # book nobody translated is a fabricated defect. No prior run → no prior
        # state → the picker renders exactly as it does on a fresh drop.
        if not chapters_dir.is_dir() or not any(chapters_dir.glob("*.xhtml")):
            return {}
    except OSError:
        return {}

    ov = {str(k): bool(v) for k, v in (overrides or {}).items()}
    out: dict[str, ChapterStatus] = {}

    for chapter_id, name, source_bytes in doc_items:
        path = chapters_dir / f"{safe_id(chapter_id)}.xhtml"
        try:
            if not path.exists():
                out[chapter_id] = ChapterStatus(STATE_MISSING, None, None)
                continue
            written = path.read_bytes()
        except OSError:
            out[chapter_id] = ChapterStatus(STATE_MISSING, None, None)
            continue

        # A marker beats everything below it: the chapter was translated, and
        # some blocks are stamped as "we tried and could not". That is the
        # existing gap signal, and Recover already knows how to act on it.
        if b"EPYX-UNTRANSLATED" in written:
            out[chapter_id] = ChapterStatus(STATE_GAPS, *_count(written, source_bytes))
            continue

        unchanged, total = _count(written, source_bytes)
        if total is None:
            # The two sides could not be lined up. Say so; do not call it
            # translated on the strength of a file existing.
            out[chapter_id] = ChapterStatus(STATE_UNKNOWN, None, None)
            continue
        if total == 0:
            # No letter-bearing blocks: a cover, a title-page image, a blank
            # plate. Not translated, not skipped — nothing to translate.
            out[chapter_id] = ChapterStatus(STATE_NO_TEXT, 0, 0)
            continue

        if unchanged == total:
            out[chapter_id] = ChapterStatus(
                _unchanged_intent(chapter_id, name, ov, skipped_names),
                unchanged, total,
            )
            continue

        # Partly unchanged is reported through the numbers, not through a sixth
        # state: measured precision on "some blocks identical" is ~5% (the
        # population is dominated by foreign-language verse and citations that
        # are correctly identical), so it must inform, never accuse.
        out[chapter_id] = ChapterStatus(STATE_TRANSLATED, unchanged, total)

    return out


def _unchanged_intent(
    chapter_id: str,
    name: str,
    overrides: dict[str, bool],
    skipped_names: set[str] | None,
) -> str:
    """Was this chapter left in the source language on purpose? Strongest
    evidence first — see the module docstring for why the order is this way and
    what it costs to get it wrong."""
    if skipped_names is not None and name in skipped_names:
        return STATE_UNCHANGED_SKIPPED          # the run says it skipped this
    if chapter_id in overrides:
        return (STATE_UNCHANGED_SELECTED if overrides[chapter_id]
                else STATE_UNCHANGED_SKIPPED)   # the user's own recorded choice
    if skipped_names is not None:
        return STATE_UNCHANGED_SELECTED         # record exists, does not name it
    return STATE_UNCHANGED_UNKNOWN              # nothing to go on — say so


def _count(written: bytes, source: bytes) -> tuple[int | None, int | None]:
    """(letter-bearing blocks identical to source, letter-bearing blocks).

    (None, None) when the two sides cannot be lined up — an unparseable file, or
    a block count that moved, which means the comparison would be off-by-N and
    silently wrong rather than merely unavailable.
    """
    wb, sb = _blocks(written), _blocks(source)
    if wb is None or sb is None or len(wb) != len(sb):
        return None, None
    unchanged = total = 0
    for w, s in zip(wb, sb):
        if not _has_letters(s):
            continue
        total += 1
        if w == s:
            unchanged += 1
    return unchanged, total
