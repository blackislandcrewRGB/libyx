"""Pre-flight translatability assessment for the EPUB-drop UI.

Pure, side-effect-free aggregation of the load-time structural signals that
Libyx already computes (`find_large_chapters`,
`find_chapters_with_unreachable_prose`, `is_fixed_layout`,
`chapter_is_non_translatable`) into a single green / yellow / red report the
UI can show *before* Start — instead of surfacing each signal as a hard error
mid-job.

This module computes facts only. It never raises on book content, never
touches disk beyond the single parse in `assess_epub`, and makes no network or
LLM calls. The job paths in `app.jobs` keep their own raise / set_state
behaviour (they legitimately diverge — translate raises AllChaptersSkipped here
while batch handles skips later); this is the shared source of truth for what
is *measurable* at load.

Phase 1 covers the five structural signals below. Model-fit + cost ranking
(`rank_models`) and the new density/cast signals are layered on in later phases
— see docs/TRANSLATABILITY_ASSESSMENT_INVESTIGATION.md.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional
from urllib.parse import unquote

from app.epub_backend import (
    Book, TocEntry, TocHeading, TocLeaf, documents, from_backend)
from lxml import etree

from app.epub import (
    _CALIBRE_SPLIT_RE,
    assess_unreachable_prose,
    chapter_is_non_translatable,
    find_large_chapters,
    safe_read_epub,
    spine_documents_from_book,
)

# Severity ranks. "red" = a known data-loss / crash characteristic; "yellow" =
# degraded quality or high cost/latency the user should see but which never
# blocks Start. The overall verdict is the max severity across all signals.
SEVERITY_RED = "red"
SEVERITY_YELLOW = "yellow"

_SEVERITY_RANK = {SEVERITY_YELLOW: 1, SEVERITY_RED: 2}

# Rough source-chars-per-token and translation-expansion factors used to
# estimate the output tokens a single sub-batch will need. Deliberately
# conservative (slightly over-estimating) so the model-fit check warns rather
# than misses — these drive an advisory ⚠, never a hard block. Calibrated
# against the D-117 incident (245 KB / 164-block chapter → ~25k output per
# sub-batch, which truncated at the 16k fallback cap but not at 32k/64k).
_CHARS_PER_TOKEN = 3.5
_OUTPUT_EXPANSION = 1.3
# Polish rewrites already-translated prose at ~equal length (no translation
# expansion), so a polish sub-batch's output budget is lower than translate's. A
# small margin above 1.0 keeps the truncation warning on the warn-rather-than-
# miss side. Used by assess_polishable_book; the translate path keeps 1.3.
_POLISH_OUTPUT_EXPANSION = 1.1

# ── Phase-3 content signals ──────────────────────────────────────────────────
# Named-entity proxy: capitalised tokens that appear *mid*-sentence (sentence-
# initial capitals carry no signal), keeping only those that *recur* — one-off
# mentions (a place named once, front-matter) aren't established entities and
# add only noise. Contractions/possessives are stripped to their stem and a
# small stoplist drops titles + function words that leak past the first-word
# drop on dialogue/paragraph boundaries. This is an established-named-entity
# proxy (people, places, terms — what the glossary extracts), NOT a head-count
# of characters, and it is Latin-script only — under-counts non-Latin books.
_PROPER_NOUN_RE = re.compile(r"[A-ZÀ-Þ][\wÀ-ÿ'’-]*[a-zà-ÿ]")
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?][\"'”’)\]]?\s+")
_CONTRACTION_SUFFIX_RE = re.compile(r"['’](?:s|m|ll|ve|re|d|t)$")
_PROPER_NOUN_STOPWORDS = frozenset({
    "Mr", "Mrs", "Ms", "Miss", "Dr", "Sir", "Lady", "Madam", "Mister",
    "Inspector", "Officer", "Captain", "Sergeant", "Doctor", "Professor",
    "The", "He", "She", "You", "We", "They", "It", "His", "Her", "Their",
    "Its", "When", "Then", "But", "And", "If", "As", "So", "Or", "Nor",
    "Yet", "Now", "Here", "There", "This", "That", "These", "Those",
    "What", "Why", "How", "Who", "Where",
})
_RECURRING_MIN = 5   # a token must recur this often to count as an entity

_OPS_NS = "http://www.idpf.org/2007/ops"
_NONPROSE_TAGS = {"table", "pre", "math"}

# Signal thresholds (calibratable — investigation doc, Open decisions #4).
_NONPROSE_RATIO_THRESHOLD = 0.15   # >15% of content in tables / code / math
_MANY_NOTES_THRESHOLD = 40         # heavily foot/endnoted
# Batch reaches less of the book than realtime does.
#
# These no longer separate real books: with the extractor's two coverage gaps
# closed (empty nested blocks, `aside`/`figcaption` — see batch_marker) and the
# double-counting removed from the denominator below, all 1 000 books in the
# reference library measure exactly 1.000. The first draft of this constant WAS
# corpus-derived and the corpus was wrong: the realtime selector matches a `<td>`
# and a `<div>` inside it both, so The Eternal Braid inflated 1.99x and read as
# "batch loses half the book" when the two paths reach the same characters.
#
# So this is a drift detector, not a survey, and the lines are set where a
# divergence would start to matter to someone paying for the run: degraded at
# 5 %, not worth starting below half. docs/STRANDED_TEXT_INVESTIGATION.md.
_BATCH_REACH_WARN_RATIO = 0.95
_BATCH_REACH_RED_RATIO = 0.50

# Mirror of app.glossary._PASS1A_MAX_INPUT_CHARS — the char budget the fast
# glossary (Pass 1a) samples a book down to. Kept local so the lightweight
# assess one-shot doesn't import app.glossary (which pulls litellm). Keep in sync.
_PASS1A_MAX_INPUT_CHARS = 150_000


@dataclass(frozen=True)
class ChapterRef:
    """A chapter implicated by a signal, with a short human-readable detail.
    `detail` is an English fallback; `detail_key` + `detail_params` let the
    frontend render a localized version (i18n lives in the frontend, D-216)."""
    chapter_id: str
    name: str
    detail: str = ""
    detail_key: str = ""
    detail_params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chapter_id": self.chapter_id,
            "name": self.name,
            "detail": self.detail,
            "detail_key": self.detail_key,
            "detail_params": dict(self.detail_params),
        }


@dataclass(frozen=True)
class Signal:
    """One assessment finding. `key` is a stable identifier the UI can switch
    on. `title`/`detail` are English fallbacks; the frontend renders localized
    text via `title_key`/`detail_key` + `params` (i18n lives in the frontend,
    D-216). `detail_key` defaults to `assess.signal.<key>.detail`; override it
    only when one `key` has several detail variants (e.g. unreachable prose)."""
    key: str
    severity: str
    title: str
    detail: str
    detail_key: str = ""
    params: dict = field(default_factory=dict)
    chapters: tuple[ChapterRef, ...] = ()

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "title_key": f"assess.signal.{self.key}.title",
            "detail_key": self.detail_key or f"assess.signal.{self.key}.detail",
            "params": dict(self.params),
            "chapters": [c.to_dict() for c in self.chapters],
        }


@dataclass(frozen=True)
class ChapterEntry:
    """One selectable row in the drop-time chapter-selection panel. Represents a
    *logical* chapter — `ids` holds one spine chapter_id normally, or several when
    Calibre `_split_N` fragments were coalesced into a single row. `ids` are the
    keys the frontend uses in the `chapter_overrides` map it sends back to the job
    (one user toggle expands to every member id)."""
    ids: tuple[str, ...]       # spine chapter_ids this row covers (>1 = coalesced)
    label: str                 # toc title → heading → humanized filename → id
    order: int                 # spine index of the first member
    default_skip: bool         # the heuristic's decision (skip → unchecked)
    skip_reason: str | None    # short reason when default_skip (e.g. "cover")
    section: str               # "front" | "body" | "back"
    part: str | None           # Part-header overlay (None unless confidently in one)
    chars: int                 # summed content bytes — drives the cost estimate
    preview: str               # first prose line, for the picker (recognise the chapter)
    words: int                 # word count (summed over members), shown in the picker
    # What happened to this chapter on the last run, when the book has one.
    # None on a fresh drop — the picker then renders exactly as it always has.
    # Coalesced rows report the WORST member state (see _worst_state): a split
    # chapter is one row and one checkbox, so a problem in any fragment has to
    # reach the user through the row that re-runs it.
    prior_state: str | None = None       # app.chapter_status.STATE_*
    unchanged_blocks: int | None = None  # summed over members; None = not comparable
    total_blocks: int | None = None

    def to_dict(self) -> dict:
        return {
            "ids": list(self.ids),
            "label": self.label,
            "order": self.order,
            "default_skip": self.default_skip,
            "skip_reason": self.skip_reason,
            "section": self.section,
            "part": self.part,
            "chars": self.chars,
            "preview": self.preview,
            "words": self.words,
            "prior_state": self.prior_state,
            "unchanged_blocks": self.unchanged_blocks,
            "total_blocks": self.total_blocks,
        }


@dataclass(frozen=True)
class TranslatabilityReport:
    """Aggregated drop-time verdict. `verdict` is the max signal severity, or
    "green" when there are no signals."""
    verdict: str
    signals: tuple[Signal, ...]
    n_chapters: int
    n_translatable: int
    total_bytes: int
    # Estimated output tokens the densest single sub-batch will need, across all
    # translatable chapters. The frontend compares this against each model's
    # batch output cap to flag truncation risk (e.g. GPT-4.1's 32k). 0 when
    # there is nothing translatable.
    required_output_tokens: int = 0
    # Phase-3 content metrics (rough DOM heuristics; advisory only).
    proper_noun_estimate: int = 0       # recurring (≥5×) named entities, noise-filtered
    nonprose_ratio: float = 0.0         # share of text in tables / code / math
    note_ref_count: int = 0             # EPUB noterefs (foot/endnote density)
    # Phase-4: fraction of prose the fast glossary (Pass 1a) samples (1.0 = full
    # coverage). Below 1.0 means the book is sampled; a large cast + low coverage
    # is the glossary-recall risk the UI surfaces. 1.0 when nothing translatable.
    glossary_coverage: float = 1.0
    # Share of the reachable prose that BATCH reaches, against what REALTIME
    # reaches. 1.0 when the two agree — 98 % of the books measured on this
    # machine's library.
    #
    # They can disagree because they do not share a definition of a translatable
    # block: batch uses `batch_marker._TRANSLATABLE_TAGS` plus a strict
    # no-translatable-descendant rule, realtime uses `translator._BLOCK_SELECTOR_NS`,
    # which includes `aside` and `figcaption` and matches `<p>` unconditionally.
    # Measured consequence on a real book (Umbra, whose markup nests `<p>` inside
    # `<p>`): realtime reaches 100 % of it, batch reaches 0 %. The existing
    # `unreachable_prose` preflight cannot see this — it asks only whether the
    # REALTIME selector finds anything, so a book that is whole for realtime and
    # empty for batch passes it silently. See
    # docs/STRANDED_TEXT_INVESTIGATION.md.
    batch_reachable_ratio: float = 1.0
    # Base64 data URL of the EPUB cover, attached by `assess_epub` for the
    # drop-time translate UI (None when there is no cover or extraction failed).
    # `assess_book` always leaves it None — the cover is EPUB-path-specific.
    cover_data_url: str | None = None
    # Book author from the EPUB's DC metadata, attached by `assess_epub`
    # alongside the cover. Used by the series picker to group candidate seed
    # books by author — a hint only: measured on four same-author stories with
    # no shared world, name overlap was 1%, so the app groups by author and must
    # never filter on it. None when the EPUB records no creator.
    author: str | None = None
    # Per-chapter selection rows for the chapter-selection panel (spine order,
    # split-fragments coalesced). Empty for an empty book. The job never reads
    # this — it is UI-only; the user's choices come back as `chapter_overrides`.
    chapters: tuple[ChapterEntry, ...] = ()
    # D-196: the book is a monolith (whole body in one document, no per-chapter
    # spine granularity) that intra-document detection could re-split. The
    # frontend uses these to offer the "detect chapters" flow. `monolith_boundaries`
    # is the free heuristic first guess (list of {block_index, title, kind, anchor});
    # `monolith_ids` are the spine ids of the monolith body (to send to re-split).
    is_monolith: bool = False
    monolith_boundaries: tuple[dict, ...] = ()
    monolith_ids: tuple[str, ...] = ()
    # Cheap trustworthiness verdict for the heuristic guess (no LLM): "high" (looks
    # reliable, AI optional), "low" (AI recommended), "none" (no pattern). Tells the
    # user whether they need to spend an AI call without reading the book.
    monolith_confidence: str = "none"
    monolith_confidence_reason: str = ""            # English fallback
    monolith_confidence_reason_key: str = ""        # i18n key (frontend renders)
    monolith_confidence_reason_params: dict = field(default_factory=dict)
    # How many requests the whole-book term pass will make on this book — the
    # ONLY glossary line whose cost scales with book length, and the one the
    # estimate got most wrong. Computed by the pass's own slicer rather than
    # estimated, because the number is cheap to know exactly and expensive to
    # guess: `chunk_prose` packs whole chapters, so it is not a function of the
    # character total at all. `None` when the book could not be read for it —
    # the estimate then falls back to its own arithmetic, as it did before this
    # existed.
    term_pass_slices: int | None = None

    @property
    def is_blocking(self) -> bool:
        """True when at least one red signal is present. The UI may still let
        the user proceed — blocking is the *job path's* decision, not ours."""
        return self.verdict == SEVERITY_RED

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "signals": [s.to_dict() for s in self.signals],
            "n_chapters": self.n_chapters,
            "n_translatable": self.n_translatable,
            "total_bytes": self.total_bytes,
            "required_output_tokens": self.required_output_tokens,
            "proper_noun_estimate": self.proper_noun_estimate,
            "nonprose_ratio": self.nonprose_ratio,
            "note_ref_count": self.note_ref_count,
            "glossary_coverage": self.glossary_coverage,
            "batch_reachable_ratio": self.batch_reachable_ratio,
            "cover_data_url": self.cover_data_url,
            "author": self.author,
            "chapters": [c.to_dict() for c in self.chapters],
            "is_monolith": self.is_monolith,
            "monolith_boundaries": [dict(b) for b in self.monolith_boundaries],
            "monolith_ids": list(self.monolith_ids),
            "monolith_confidence": self.monolith_confidence,
            "monolith_confidence_reason": self.monolith_confidence_reason,
            "monolith_confidence_reason_key": self.monolith_confidence_reason_key,
            "monolith_confidence_reason_params": dict(self.monolith_confidence_reason_params),
            "term_pass_slices": self.term_pass_slices,
        }


def _verdict_for(signals: list[Signal]) -> str:
    if not signals:
        return "green"
    worst = max(_SEVERITY_RANK.get(s.severity, 0) for s in signals)
    return SEVERITY_RED if worst >= _SEVERITY_RANK[SEVERITY_RED] else SEVERITY_YELLOW


@dataclass(frozen=True)
class _ContentScan:
    """Metrics from a single parse pass over the translatable chapters."""
    required_output_tokens: int
    proper_noun_estimate: int
    nonprose_ratio: float
    note_ref_count: int
    glossary_coverage: float
    # Share of the prose the REALTIME selector reaches that the BATCH extractor
    # also reaches. 1.0 when the two agree, which is the ordinary case. See
    # `batch_reachable_ratio` on Assessment for why the two can disagree at all.
    batch_reachable_ratio: float = 1.0


def _local_name(tag: object) -> str:
    """lxml tags are namespaced (`{ns}table`); return the lowercased local part.
    Returns "" for comments / processing instructions (tag is not a str)."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def _scan_translatable_content(
    doc_items: list[tuple[str, str, bytes]],
    skipped: set[int],
    *,
    output_expansion: float = _OUTPUT_EXPANSION,
) -> _ContentScan:
    """Single parse pass over translatable chapters computing the Phase 2/3
    metrics:

    - required_output_tokens — the largest single block's estimated output
      budget. Post-D-146, the pipeline sub-splits a chapter by char budget as
      well as block count, so a multi-block sub-batch never overflows a model's
      cap; only a single block too large to translate in one request can. The
      densest block's prose scaled by the chars/token and expansion factors is
      that chapter's figure, and the max over chapters is what a model's batch
      output cap must clear to avoid truncation.
    - proper_noun_estimate — count of *recurring* (≥5×) capitalised mid-sentence
      tokens after stripping contractions and titles/function words (established-
      named-entity proxy; feeds the Phase 4 glossary-coverage recommendation).
    - nonprose_ratio — share of chapter text inside tables / code / math.
    - note_ref_count — EPUB noterefs (foot/endnote density).

    All figures are deliberately rough DOM heuristics — they drive advisory
    signals, never a hard block.
    """
    from app.batch_marker import _find_leaves
    from app.stranded_runs import is_run
    from app.translator import _find_paragraphs, _parse_xhtml

    worst_output = 0
    proper_nouns: Counter[str] = Counter()
    nonprose_chars = 0
    total_chars = 0
    prose_total = 0
    batch_prose_total = 0
    realtime_body_total = 0
    note_refs = 0

    for i, (_chapter_id, _name, content) in enumerate(doc_items):
        if i in skipped:
            continue
        root = _parse_xhtml(content)
        if root is None:
            continue

        # What each path would reach in this chapter, for the batch-vs-realtime
        # comparison. Same already-parsed root and each path's own rule, so
        # neither side can drift from what a run actually sends the way a
        # re-implementation would.
        #
        # `<title>` is excluded from the realtime side: the selector carries
        # `title[ancestor::head]` so chapter titles get translated, but it is not
        # body prose and batch never sees it — counted, it would report every
        # ordinary book as a few tenths short of agreement. `_scan_unreachable_prose`
        # filters it for the same reason (app/epub.py:1249).
        batch_prose_total += sum(
            len("".join(el.itertext())) for el in _find_leaves(root)
        )
        # Three exclusions on the realtime side, all of them to make it count
        # the same characters `_find_leaves` counts rather than a different set.
        #
        #  * `<title>` — the selector carries `title[ancestor::head]` so chapter
        #    titles get translated, but it is not body prose and batch never
        #    sees it (`_scan_unreachable_prose` drops it for the same reason,
        #    app/epub.py:1249).
        #  * content-free blocks — the `<p>` and `<li>` arms match empty
        #    elements, so a decorative spacer (`<p>&#160;</p>`) would read as
        #    prose realtime reaches and batch does not (app/epub.py:1256).
        #  * blocks that CONTAIN another selected block. `_find_leaves` is a
        #    leaf rule and this selector is not: its `td[not(.//p)]` and
        #    `li[not(.//p) and not(.//li)]` arms happily match a cell that wraps
        #    a `<div>` the same pass also matches, so the text inside is summed
        #    twice. Measured before this filter existed: The Eternal Braid
        #    inflated 1.99x and The 3-Day Workweek 1.20x, which is exactly what
        #    made both of them look like batch was losing half the book when the
        #    two paths in fact reach the same characters.
        rt_blocks = [el for el in _find_paragraphs(root)
                     if _local_name(el.tag) != "title"]
        rt_ids = {id(el) for el in rt_blocks}
        realtime_body_total += sum(
            len(text)
            for el in rt_blocks
            if not any(id(d) in rt_ids for d in el.iterdescendants())
            and (text := "".join(el.itertext())).strip()
        )

        blocks = _find_paragraphs(root)
        if blocks:
            block_chars = [len("".join(el.itertext())) for el in blocks]
            prose_chars = sum(block_chars)
            prose_total += prose_chars
            # Truncation metric, post-D-146: the pipeline splits a chapter's
            # blocks into sub-batches bounded by BOTH count (≤ 64) AND a char
            # budget (min(cap × 1.25, _MAX_REQUEST_CHARS) chars, D-346;
            # app.batch_providers._sub_batch_char_budget),
            # so a multi-block sub-batch's output stays under the model's cap by
            # construction. The only unit that can still overflow a cap is a
            # single block whose own translation exceeds it — that block cannot
            # be split without breaking its markup. So the densest *single block*
            # is the post-split truncation predictor, not the densest 64-block
            # chunk (which the size budget now sub-splits). A dense chapter of
            # many medium blocks is no longer a truncation risk — it splits.
            densest_block = max(block_chars)
            out_tokens = int(densest_block / _CHARS_PER_TOKEN * output_expansion)
            worst_output = max(worst_output, out_tokens)

            # Named-entity proxy: drop each sentence's first word (sentence-
            # initial capitals aren't proper-noun evidence), strip contraction/
            # possessive suffixes (Iran's→Iran, I'm→I), and skip stoplisted
            # titles/function words. Frequencies are tallied so one-off mentions
            # can be filtered out below.
            prose = " ".join("".join(el.itertext()) for el in blocks)
            for sentence in _SENTENCE_BOUNDARY_RE.split(prose):
                parts = sentence.split(None, 1)
                if len(parts) != 2:
                    continue
                for tok in _PROPER_NOUN_RE.findall(parts[1]):
                    stem = _CONTRACTION_SUFFIX_RE.sub("", tok)
                    if len(stem) >= 2 and stem not in _PROPER_NOUN_STOPWORDS:
                        proper_nouns[stem] += 1

        for el in root.iter():
            name = _local_name(el.tag)
            if name in _NONPROSE_TAGS:
                # A `<pre>` the stranded-run wrapper has split into paragraphs
                # (the finders above already ran on this root) is a novel
                # typeset in `<pre>`, judged prose by the gate in
                # app/stranded_runs.py — the same pass must not then call it
                # code and warn that the book is mostly non-prose.
                if name == "pre" and any(is_run(d) for d in el.iterdescendants()):
                    continue
                nonprose_chars += len("".join(el.itertext()))
            elif name == "a":
                etype = (el.get(f"{{{_OPS_NS}}}type") or "").lower()
                role = (el.get("role") or "").lower()
                if etype == "noteref" or role == "doc-noteref":
                    note_refs += 1
        total_chars += len("".join(root.itertext()))

    coverage = (
        round(min(1.0, _PASS1A_MAX_INPUT_CHARS / prose_total), 3)
        if prose_total else 1.0
    )
    recurring_entities = sum(1 for c in proper_nouns.values() if c >= _RECURRING_MIN)
    # Capped at 1.0: the batch extractor can legitimately reach slightly MORE
    # than the realtime selector on some shapes, and "batch reaches 104 %" is
    # not a sentence anyone should have to read.
    batch_ratio = (
        round(min(1.0, batch_prose_total / realtime_body_total), 3)
        if realtime_body_total else 1.0
    )
    return _ContentScan(
        required_output_tokens=worst_output,
        proper_noun_estimate=recurring_entities,
        nonprose_ratio=round(nonprose_chars / total_chars, 3) if total_chars else 0.0,
        note_ref_count=note_refs,
        glossary_coverage=coverage,
        batch_reachable_ratio=batch_ratio,
    )


# ── Chapter-selection panel: per-chapter rows ────────────────────────────────
#
# Builds the `ChapterEntry` list the drop-time selection UI renders. Reuses the
# exact skip classification the job preflight computes (chapter_is_non_translatable)
# so the panel's defaults match what translation would do. See
# docs/CHAPTER_SELECTION_INVESTIGATION.md.

_XHTML_NS = "http://www.w3.org/1999/xhtml"

def _split_base(name: str) -> str:
    """Group key collapsing a chapter and its Calibre `_split_N` fragments to one
    logical unit. The extension is dropped too, so a head file (`chapter1.xhtml`)
    and its fragments (`chapter1_split_001.xhtml`) share a base."""
    m = _CALIBRE_SPLIT_RE.search(name)
    if m:
        return name[:m.start()]
    return re.sub(r"\.(?:x?html?|xml)$", "", name, flags=re.IGNORECASE)


def _href_base(href: str) -> str:
    """Bare file path of a TOC href — fragment dropped, leading slash trimmed."""
    return (href or "").split("#")[0].lstrip("/")


def _toc_target_names(toc_map: dict[str, str]) -> frozenset[str]:
    """Every document name the book's TOC points at, in both spellings.

    Used by `build_chapter_entries` to end a Calibre-split coalesce run: a
    fragment the TOC names is a chapter start, an unnamed one is overflow from
    the fragment before it.

    Percent-decoded as well as raw, because a TOC href is a URI and the document
    name is a literal ZIP path — the book that motivated this spells the same
    file `CR%21…` in `toc.ncx` and `CR!…` in the manifest. `_build_toc_title_map`
    already registers both spellings, so this is belt-and-braces for a `toc_map`
    assembled some other way; decoding here rather than per-fragment also keeps
    it one pass over the TOC instead of one per document.

    Deliberately NOT reduced to basenames: two directories can hold the same
    filename, and a boundary invented from that coincidence is worse than one
    missed.
    """
    names: set[str] = set()
    for key in toc_map or ():
        if not key:
            continue
        names.add(key)
        try:
            names.add(unquote(key))
        except Exception:  # noqa: BLE001 — a bad escape costs one spelling, not the key
            pass
    return frozenset(names)


def _parse_xhtml_root(content: bytes):
    """Parse chapter bytes with the strict XML parser, falling back to lenient
    HTML. Returns the root element or None. Shared by heading/preview/word
    extraction so a chapter is parsed once."""
    if not content:
        return None
    for parser in (etree.XMLParser(resolve_entities=False, no_network=True),
                   etree.HTMLParser()):
        try:
            root = etree.fromstring(content, parser)
        except Exception:
            continue
        if root is not None:
            return root
    return None


def _heading_from_root(root) -> str | None:
    for tag in ("h1", "h2", "h3"):
        nodes = root.xpath(f"//x:{tag}", namespaces={"x": _XHTML_NS}) \
            or root.xpath(f"//{tag}")
        if nodes:
            text = re.sub(r"\s+", " ", "".join(nodes[0].itertext())).strip()
            if text:
                return text[:80]
    return None


def _preview_from_root(root) -> str:
    """First substantial prose paragraph, trimmed — lets the user recognise a
    chapter whose title is just a number ("His job, as always, bored him…")."""
    nodes = root.xpath("//x:p", namespaces={"x": _XHTML_NS}) or root.xpath("//p")
    for el in nodes:
        text = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
        if len(text) >= 20:
            return text[:90]
    return ""


def _extract_heading_title(content: bytes) -> str | None:
    """First <h1/h2/h3> text in a chapter, whitespace-collapsed. Mirrors
    app.epub._extract_title but works on raw bytes (the assess path has no
    EpubItem). Returns None when nothing usable is found."""
    root = _parse_xhtml_root(content)
    return _heading_from_root(root) if root is not None else None


def _chapter_text_info(content: bytes) -> tuple[str | None, str, int]:
    """Parse a chapter once and return (heading, preview, word_count)."""
    root = _parse_xhtml_root(content)
    if root is None:
        return None, "", 0
    words = len("".join(root.itertext()).split())
    return _heading_from_root(root), _preview_from_root(root), words


def _humanize_filename(name: str) -> str | None:
    """Last-resort label from a filename: strip path, extension and split suffix,
    turn separators into spaces. Returns None when nothing readable remains."""
    base = _split_base(name).rsplit("/", 1)[-1]
    base = re.sub(r"\.(?:x?html?|xml)$", "", base, flags=re.IGNORECASE)
    base = re.sub(r"[_\-]+", " ", base).strip()
    return base or None


def _looks_codey(s: str) -> bool:
    """True when a string is an opaque code, not a human label: an id-like token
    (id116, cvi1), an ISBN / long-number dump, or too few letters to be words."""
    if sum(ch.isalpha() for ch in s) < 3:
        return True
    if re.search(r"\d{4,}", s):                       # ISBN / long numeric code
        return True
    if re.fullmatch(r"[a-z]{0,6}\d+", s.strip().lower()):   # id116, cvi1, c12
        return True
    return False


def _short_title(prose: str, limit: int = 56) -> str:
    """First few words of a prose line, used as a title for a headingless section
    (e.g. a "PRAISE FOR …" page whose only identifier is an opaque manifest id)."""
    out = ""
    for w in prose.split():
        if out and len(out) + 1 + len(w) > limit:
            return out + "…"
        out = f"{out} {w}".strip()
    return out


def _resolve_label(chapter_id: str, name: str, toc_title: str | None,
                   heading: str | None) -> str:
    """Best human label from already-extracted parts: TOC title → heading →
    humanized filename → manifest id. A bare chapter number (1–999) is rendered
    "Chapter N" so a numeric heading reads as a chapter, not a stray digit; a
    year-like 4-digit title (1984, 2001) is left untouched."""
    if toc_title:
        cand = toc_title
    elif heading:
        cand = heading
    else:
        human = _humanize_filename(name)
        # Only trust a filename label if it reads like words — not a hash/opaque
        # id and not an ISBN/code dump ("Dick 9780307496744 epub cvi r1").
        cand = human if (human and re.search(r"[A-Za-zÀ-ÿ]{3,}", human)
                         and not re.fullmatch(r"[a-z0-9]+", human)
                         and not _looks_codey(human)) else chapter_id
    if re.fullmatch(r"\d{1,3}", cand):
        return f"Chapter {cand}"
    return cand


def _chapter_label(chapter_id: str, name: str, content: bytes,
                   toc_title: str | None) -> str:
    """Best human label for a chapter (parses for the heading). Empirically cuts
    unreadable id-labels from ~20% to ~9%."""
    return _resolve_label(chapter_id, name, toc_title, _extract_heading_title(content))


def _derive_sections(skip_flags: list[bool]) -> list[str]:
    """Assign each spine item a coarse section by position relative to the
    translatable span: leading skipped → front, trailing skipped → back, and
    everything from the first to the last translatable chapter → body. This makes
    the three groups contiguous by construction (no row ever leaves spine order)
    while a skipped page *inside* the span (e.g. an image divider) correctly stays
    'body', greyed inline, rather than scattering into a front/back group.

    Empirically tested against the library: a landmark-first scheme mislabelled
    front-positioned 'bibliography'/'about' pages as back; pure position doesn't."""
    n = len(skip_flags)
    translatable = [i for i in range(n) if not skip_flags[i]]
    if not translatable:
        # All-skipped is a red error state (the user must override to proceed);
        # group them flat rather than inventing front/back boundaries.
        return ["body"] * n
    first, last = translatable[0], translatable[-1]
    return [
        "front" if i < first else "back" if i > last else "body"
        for i in range(n)
    ]


def _walk_toc_parts(toc) -> list[tuple[str | None, list[str]]]:
    """Top-level TOC structure as [(part_title | None, [member hrefs])]. A
    `TocHeading` is a Part; a top-level `TocLeaf` is a loose entry (title None).

    Walks the owned entries (`from_backend`), so this function no longer knows
    what shape the backend hands back — §7 of the TOC normalisation. The
    conversion is the whole change: `toc` is still `book.toc` in backend
    shapes, the return value is still titles and hrefs, and nothing about
    `book.toc` is written back.

    **A heading's own href is not a member href, and that is deliberate rather
    than an oversight of the rewrite.** Both of ebooklib's parsers give a
    heading the `src`/`href` of its own landing page (`Section(label,
    href=content)` from the NCX, `Section(title, href=href)` from the nav), and
    counting it would put the Part divider inside the Part's member list, where
    `_derive_part_map` would then take it as a chapter start. The pre-owned
    walker reached the same place from the other side: it collected the head's
    href only when the head was a `Link`, and neither parser nor any Libyx
    producer builds a `(Link, children)` tuple, so the branch never fired on a
    real book. The owned type has no way to express that shape at all — a
    tuple becomes a `TocHeading` whatever its head was — so the branch is gone
    rather than preserved.
    """
    def hrefs_under(node: TocEntry, acc: list[str]) -> None:
        if isinstance(node, TocLeaf):
            acc.append(_href_base(node.href))
        else:
            for k in node.children:
                hrefs_under(k, acc)

    parts: list[tuple[str | None, list[str]]] = []
    for node in from_backend(toc):
        if isinstance(node, TocHeading):
            acc: list[str] = []
            for k in node.children:
                hrefs_under(k, acc)
            parts.append((node.title, acc))
        else:
            parts.append((None, [_href_base(node.href)]))
    return parts


def _norm_label(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _derive_part_map(
    toc, doc_items: list[tuple[str, str, bytes]], skip_flags: list[bool],
    labels: list[str] | None = None,
) -> dict[int, str]:
    """Confidence-gated Part overlay: spine index → Part title, but ONLY when the
    TOC's named sections map cleanly and near-completely onto the body span.
    Returns {} (flat fallback) otherwise — never a partial/misleading set.

    Empirically only ~8% of nested books map ≥95%, so the gate matters: a wrong
    Part header is worse than none.

    `toc` is `book.toc` in backend shapes or `None`; it is converted once here
    and every shape decision below is made on owned entries. The `None` case
    needs no branch of its own — `from_backend(None)` is the empty list, which
    fails the two-Parts gate the same way an unnested book does."""
    named = [(t, hs) for t, hs in _walk_toc_parts(from_backend(toc)) if t and hs]
    if len(named) < 2:
        return {}
    # Exact file first, split base second. The base lookup exists for a TOC
    # that names a Calibre head file whose text now lives in `_split_N`
    # fragments. But when Calibre split the WHOLE book out of one source file,
    # every fragment shares one base, every Part would start at the first
    # fragment, and the last Part title would cover the entire book — measured
    # on 8 of 429 library books, every one showing a single Part over
    # everything (D-722). The TOC of such a book names the fragments
    # themselves, so an exact match is available and is the truth.
    exact_to_idx: dict[str, int] = {}
    name_to_idx: dict[str, int] = {}
    for i, (_cid, name, _c) in enumerate(doc_items):
        exact_to_idx.setdefault(_href_base(name), i)
        name_to_idx.setdefault(_split_base(_href_base(name)), i)

    def _idx_for(href: str) -> int | None:
        if href in exact_to_idx:
            return exact_to_idx[href]
        return name_to_idx.get(_split_base(href))
    # A Part is often introduced by a divider spine page the TOC references only
    # by Section title (no href), so it isn't in name_to_idx. Find it by label so
    # the divider belongs to its own Part, not the previous one's range.
    label_to_idx: dict[str, int] = {}
    if labels:
        for i, lab in enumerate(labels):
            label_to_idx.setdefault(_norm_label(lab), i)
    starts: list[tuple[int, str]] = []
    for title, hrefs in named:
        idxs = [x for x in (_idx_for(h) for h in hrefs) if x is not None]
        start = min(idxs) if idxs else None
        divider = label_to_idx.get(_norm_label(title))
        if divider is not None and (start is None or divider <= start):
            start = divider
        if start is not None:
            starts.append((start, title))
    starts.sort()
    if len(starts) < 2:
        return {}
    n = len(doc_items)
    part_by_idx: dict[int, str] = {}
    for k, (start, title) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else n
        for i in range(start, end):
            part_by_idx[i] = title
    # Confidence gate: the Part ranges run contiguously from the first Part to the
    # end, so coverage hinges on how many body chapters precede the first Part. If
    # >10% of body sits outside any Part, the TOC isn't a clean Part/Chapter tree.
    body = [i for i in range(n) if not skip_flags[i]]
    if not body:
        return {}
    lo = starts[0][0]
    covered = sum(1 for i in body if i >= lo)
    if covered / len(body) < 0.9:
        return {}
    return part_by_idx


# Worst-first: a coalesced row shows the state that most needs the user's
# attention, because one checkbox re-runs every member.
_STATE_SEVERITY = {
    "missing": 6,
    "unchanged_selected": 5,
    "unchanged_unknown": 4,
    "gaps": 3,
    "unknown": 2,
    "unchanged_skipped": 1,
    "translated": 0,
    # A no-text member (a cover coalesced into a split chapter) must never
    # outrank a real outcome — it is the absence of one.
    "no_text": -1,
}


def _worst_state(states: list[str]) -> str | None:
    present = [s for s in states if s]
    if not present:
        return None
    return max(present, key=lambda s: _STATE_SEVERITY.get(s, 0))


def build_chapter_entries(
    doc_items: list[tuple[str, str, bytes]],
    classifications: list[tuple[bool, str | None]],
    *,
    toc_map: dict[str, str],
    toc_tree=None,
    chapter_states: dict | None = None,
) -> tuple[ChapterEntry, ...]:
    """Assemble the chapter-selection rows from primitives the caller already has.
    `classifications` is the spine-aligned (skip, reason) list — the same one the
    job preflight builds — so panel defaults match the run exactly.

    `chapter_states` is an optional {chapter_id: ChapterStatus} map from
    `app.chapter_status.compute_chapter_states`, supplied only when the book has
    already been run. Passed in rather than computed here so this module keeps
    its "never touches disk" contract — the caller owns the read."""
    n = len(doc_items)
    skip_flags = [s for s, _r in classifications]
    reasons = [r for _s, r in classifications]
    # Parse each chapter once → (heading, preview, words); reused for the label.
    infos = [_chapter_text_info(content) for _cid, _name, content in doc_items]
    # Heading-based labels first — the Part-divider matcher keys on these.
    base_labels = [
        _resolve_label(cid, name, toc_map.get(name), infos[k][0])
        for k, (cid, name, _c) in enumerate(doc_items)
    ]
    sections = _derive_sections(skip_flags)
    part_by_idx = _derive_part_map(toc_tree, doc_items, skip_flags, base_labels)
    # Built once per book, not once per fragment — see `_toc_target_names`.
    toc_targets = _toc_target_names(toc_map)

    entries: list[ChapterEntry] = []
    i = 0
    while i < n:
        base = _split_base(doc_items[i][1])
        j = i + 1
        # Coalesce only true consecutive split fragments sharing a base — and
        # stop at any fragment the book's own TOC names.
        #
        # Calibre auto-splits a source document over ~260 KB into
        # `{stem}_split_NNN.html` parts (app/epub.py:639-650), so `chapter1.xhtml`
        # and `chapter1_split_001.xhtml` are one chapter that must not become two
        # rows. That is what the base test is for, and it is still the rule.
        #
        # What it could not survive is a book where Calibre split the WHOLE book:
        # every fragment then shares one base, the loop finds no boundary
        # anywhere, and 27 of 28 spine documents collapsed into a single 456 811-
        # character row — a picker reading "1 of 2" over a badge reading
        # "Chapters checked: 22". 231 of the reference library's 1 003 books have
        # that shape; the worst collapses 900 of 901.
        #
        # A TOC entry pointing INTO the run is the book stating a boundary the
        # filenames cannot. Overflow continuations are not named by the TOC —
        # only the chapter head is — so the original case is untouched and this
        # only ever splits where the book itself asked for a split. Measured over
        # the same library: 169 of the 231 recover real boundaries this way, and
        # the 698 unaffected books are byte-identical (pinned by
        # test_coalescing_is_a_no_op_where_it_was_already_right).
        # See docs/CHAPTER_COALESCING_INVESTIGATION.md.
        while (j < n and _split_base(doc_items[j][1]) == base
               and _CALIBRE_SPLIT_RE.search(doc_items[j][1])
               and doc_items[j][1] not in toc_targets):
            j += 1
        members = range(i, j)
        ids = tuple(doc_items[m][0] for m in members)
        default_skip = all(skip_flags[m] for m in members)
        # Section of the first member that is actually going to be translated,
        # not of whichever page happens to sit at the front of the group.
        #
        # `_derive_sections` calls a leading skipped page "front", which is right
        # about that PAGE. Read off the group head it became a claim about the
        # whole row: a book whose fragments begin with its cover produced one row
        # carrying 22 body chapters and 68 650 words, filed as front matter.
        #
        # That is not cosmetic. `detect_monolith` only considers `section ==
        # "body"` rows (chapter_detect.py:174-177), so the row disappeared from
        # its view, the book reported `is_monolith=False`, and the re-split offer
        # built for exactly this shape never appeared — with both its thresholds
        # already passed (1 row ≤ 2, 68 650 words ≥ 15 000). For the 62 books of
        # the reference library whose TOC names no fragments, that offer is the
        # only way back to per-chapter granularity.
        #
        # `default_skip` rows keep the head's section: an all-skipped group has no
        # translated member to take one from, and front/back is what it is.
        section = sections[i]
        if not default_skip:
            section = next(
                (sections[m] for m in members if not skip_flags[m]), sections[i],
            )
        # When the label fell through to the opaque manifest id but the chapter
        # has prose, promote the first line to the title (and drop it as the
        # excerpt so it isn't shown twice). Text-less id pages (covers, blank
        # plates) keep the id — the frontend renders their reason instead.
        label, preview = base_labels[i], infos[i][1]
        if label == doc_items[i][0] and preview:
            label, preview = _short_title(preview), ""
        prior_state = unchanged_blocks = total_blocks = None
        if chapter_states:
            member_states = [chapter_states.get(cid) for cid in ids]
            present = [s for s in member_states if s is not None]
            if present:
                prior_state = _worst_state([s.state for s in present])
                # Sum only when every member could be compared — a partial sum
                # would understate the chapter and read as "mostly fine".
                if all(s.total_blocks is not None for s in present):
                    unchanged_blocks = sum(s.unchanged_blocks or 0 for s in present)
                    total_blocks = sum(s.total_blocks or 0 for s in present)
        entries.append(ChapterEntry(
            ids=ids,
            label=label,
            order=i,
            default_skip=default_skip,
            skip_reason=reasons[i] if default_skip else None,
            section=section,
            part=part_by_idx.get(i) if section == "body" else None,
            chars=sum(len(doc_items[m][2]) for m in members),
            preview=preview,
            words=sum(infos[m][2] for m in members),
            prior_state=prior_state,
            unchanged_blocks=unchanged_blocks,
            total_blocks=total_blocks,
        ))
        i = j
    return tuple(entries)


def assess_book(
    doc_items: list[tuple[str, str, bytes]],
    landmarks_map: dict[str, str],
    *,
    toc_map: Optional[dict[str, str]] = None,
    skip_boilerplate: bool = True,
    fixed_layout: bool = False,
    toc_tree=None,
    chapter_states: dict | None = None,
) -> TranslatabilityReport:
    """Assess a parsed book from its primitives and return a structured report.

    Operates on the same `(doc_items, landmarks_map, toc_map)` primitives the
    job preflight already has in hand, so the assessment and the eventual job
    see identical inputs. `fixed_layout` is passed in because it requires the
    `EpubBook` object (computed once by `_read_spine_documents`); the
    `assess_epub` wrapper supplies it.
    """
    toc_map = toc_map or {}
    signals: list[Signal] = []
    n_chapters = len(doc_items)
    total_bytes = sum(len(content) for _id, _name, content in doc_items)

    # ── Empty book ────────────────────────────────────────────────────────
    if not doc_items:
        signals.append(Signal(
            key="empty_book",
            severity=SEVERITY_RED,
            title="No readable chapters",
            detail="This EPUB has no document chapters to translate.",
        ))
        return TranslatabilityReport(
            verdict=SEVERITY_RED, signals=tuple(signals),
            n_chapters=0, n_translatable=0, total_bytes=0,
        )

    # ── Non-translatable classification (mirrors jobs.py translate preflight)
    classifications = [
        chapter_is_non_translatable(
            content,
            landmark_type=landmarks_map.get(chapter_id),
            filename=name,
            toc_title=toc_map.get(name),
            skip_boilerplate=skip_boilerplate,
        )
        for chapter_id, name, content in doc_items
    ]
    skipped = {i for i, (skip, _r) in enumerate(classifications) if skip}
    n_translatable = n_chapters - len(skipped)
    scan = _scan_translatable_content(doc_items, skipped)
    # Per-chapter rows for the selection panel (UI-only; defaults mirror the run).
    chapters = build_chapter_entries(
        doc_items, classifications, toc_map=toc_map, toc_tree=toc_tree,
        chapter_states=chapter_states,
    )

    # ── Monolith (no per-chapter granularity) — D-196 ─────────────────────
    # A book whose whole body sits in one document can't offer chapter selection.
    # Detect it and compute a free heuristic first-guess of the chapter boundaries;
    # the frontend offers to re-split (optionally refined by an LLM) before Start.
    from app import chapter_detect as _cd
    _mono = _cd.detect_monolith(doc_items, chapters)
    _mono_boundaries: tuple[dict, ...] = ()
    _mono_conf, _mono_conf_reason = "none", ""
    _mono_conf_key, _mono_conf_params = "", {}
    if _mono.is_monolith:
        _mono_items = _cd.monolith_doc_items(doc_items, _mono)
        _blocks = _cd.flatten_content_blocks(_mono_items)
        # The document's own ranked headings first, when it has them. A Libyx
        # PDF conversion has already read the book's type, checked the answer
        # against the corpus gate and written the chapter openings as `<h1>`, so
        # there is nothing left to guess: `ranked_heading_boundaries` reads them
        # back. It returns nothing for every other monolith — a Calibre
        # conversion has no headings at all, which is why this module exists —
        # and the wording guess below is what those still get.
        _ranked = _cd.ranked_heading_boundaries(_blocks)
        _guess = _ranked or _cd.heuristic_boundaries(_cd.extract_candidates(_blocks))
        _sizes = _cd.segment_word_counts(_guess, _blocks)
        _mono_boundaries = tuple(
            {"block_index": b.block_index, "title": b.title, "kind": b.kind,
             "anchor": b.anchor, "words": w}
            for b, w in zip(_guess, _sizes))
        if _ranked:
            # Not scored by `boundary_confidence`. That function asks whether a
            # GUESS looks trustworthy — does the numbering run from 1, are the
            # cuts spread out — and every one of its tests is a proxy for the
            # question the type has already answered here. Worse, it would
            # answer "low, the chapter numbering looks incomplete" for a book
            # whose chapters are named rather than numbered, which is most of
            # them, and send the reader to pay for an AI pass to re-derive what
            # is already on the page.
            _mono_conf = "high"
            _mono_conf_key = "detect.confidence.fromTypography"
            _mono_conf_params = {"count": len(_ranked)}
            _mono_conf_reason = (
                f"{len(_ranked)} chapters read from the book's own headings — "
                "this is what the page says, not a guess."
            )
        else:
            _verdict = _cd.boundary_confidence(_guess, len(_blocks))
            _mono_conf, _mono_conf_reason = _verdict.level, _verdict.reason_en
            _mono_conf_key, _mono_conf_params = _verdict.reason_key, _verdict.reason_params
        signals.append(Signal(
            key="monolith_no_chapters",
            severity=SEVERITY_YELLOW,
            title="No chapter divisions",
            detail=(
                "This book has no chapter structure — its whole text is one "
                "document, so you can’t pick individual chapters. Libyx can "
                "detect the chapters inside it and split them out; you’ll review "
                "the result before anything is translated."
            ),
        ))

    if len(skipped) == n_chapters:
        signals.append(Signal(
            key="all_chapters_skipped",
            severity=SEVERITY_RED,
            title="All chapters skipped",
            detail=(
                f"All {n_chapters} chapters are classified as non-translatable "
                "(cover, copyright, notes, index, …). Turn off “skip front/back "
                "matter” if this looks wrong."
            ),
            params={"count": n_chapters},
        ))

    # ── Unreachable prose (bare <div>) ────────────────────────────────────
    # Proportional severity: RED (blocks Start) only when the unreachable
    # share is dominant — a real data-loss risk. A negligible tail (footnotes
    # page, split fragment) is passed through verbatim by the run loop, so it
    # is a YELLOW advisory, not a blocker — mirrors the job preflight gate.
    unreachable, _reach, _unreach, refuse_unreachable = assess_unreachable_prose(
        doc_items, landmarks_map, toc_map=toc_map, skip_boilerplate=skip_boilerplate,
    )
    if unreachable:
        _total = _reach + _unreach
        _pct = (100.0 * _unreach / _total) if _total else 0.0
        if refuse_unreachable:
            detail = (
                f"{len(unreachable)} chapter(s) hold prose in containers Libyx "
                f"can't reach (bare <div>) — ~{_pct:.0f}% of body text. Re-convert "
                "the file with Calibre’s heuristic processing before translating, "
                "or content will be lost."
            )
            _detail_key = "assess.signal.unreachable_prose.detailRefuse"
            _pct_str = f"{_pct:.0f}"
        else:
            detail = (
                f"{len(unreachable)} minor section(s) hold prose Libyx can't reach "
                f"(bare <div>), but only ~{_pct:.1f}% of body text. The book "
                "translates fine; these sections stay in the original language."
            )
            _detail_key = "assess.signal.unreachable_prose.detailPass"
            _pct_str = f"{_pct:.1f}"
        signals.append(Signal(
            key="unreachable_prose",
            severity=SEVERITY_RED if refuse_unreachable else SEVERITY_YELLOW,
            title="Unreachable prose",
            detail=detail,
            detail_key=_detail_key,
            params={"count": len(unreachable), "pct": _pct_str},
            chapters=tuple(
                ChapterRef(cid, name, f"{chars:,} chars, 0 blocks",
                           detail_key="assess.chapterDetail.unreachable",
                           detail_params={"chars": f"{chars:,}"})
                for cid, name, chars in unreachable
            ),
        ))

    # ── Batch would skip text Realtime reaches ────────────────────────────
    #
    # The signal above asks whether the REALTIME selector finds anything. It
    # cannot see a book that is whole for realtime and empty for batch, and such
    # books exist: Umbra nests <p> inside <p>, so every outer paragraph has a
    # translatable descendant, fails batch's leaf rule, and batch reaches 0 % of
    # a book realtime reaches entirely. Nothing warned, because nothing was
    # asking the question.
    #
    # Silent on every book in the reference library, by design: the two gaps it
    # was built to report are fixed in the extractor, so this now exists to
    # catch the definitions drifting apart again. See the threshold constants
    # for why they are not corpus-derived any more.
    if scan.batch_reachable_ratio < _BATCH_REACH_WARN_RATIO:
        _batch_pct = round(scan.batch_reachable_ratio * 100)
        _skipped_pct = 100 - _batch_pct
        _useless = scan.batch_reachable_ratio < _BATCH_REACH_RED_RATIO
        if _useless:
            detail = (
                f"Batch mode can reach only about {_batch_pct}% of this book's "
                "text — the rest would come back in the original language, and "
                "you would still pay for the run. Realtime reads all of it. "
                "Choose Realtime for this book."
            )
        else:
            detail = (
                f"Batch mode reaches about {_batch_pct}% of this book's text, so "
                f"roughly {_skipped_pct}% would stay in the original language. "
                "Realtime reads all of it. The two modes read this book's markup "
                "differently; only Realtime handles the shape it uses."
            )
        signals.append(Signal(
            key="batch_skips_text",
            severity=SEVERITY_RED if _useless else SEVERITY_YELLOW,
            title="Batch would skip part of this book",
            detail=detail,
            detail_key=("assess.signal.batch_skips_text.detailUseless" if _useless
                        else "assess.signal.batch_skips_text.detailPartial"),
            params={"pct": _batch_pct, "skipped": _skipped_pct},
        ))

    # ── Large chapters (truncation / cost outliers) ───────────────────────
    large = find_large_chapters(
        doc_items, landmarks_map, toc_map=toc_map, skip_boilerplate=skip_boilerplate,
    )
    if large:
        signals.append(Signal(
            key="large_chapters",
            severity=SEVERITY_YELLOW,
            title="Large chapters",
            detail=(
                f"{len(large)} chapter(s) over 200 KB. They split into more "
                "sub-batches (higher cost and latency). Output truncation is "
                "prevented by size-aware splitting, so large chapters are no "
                "longer a truncation risk on their own."
            ),
            params={"count": len(large)},
            chapters=tuple(
                ChapterRef(cid, name, f"{kb:g} KB · ~{batches} batch(es)",
                           detail_key="assess.chapterDetail.large",
                           detail_params={"kb": f"{kb:g}", "batches": batches})
                for cid, name, kb, batches in large
            ),
        ))

    # ── Fixed layout (pre-paginated) ──────────────────────────────────────
    if fixed_layout:
        signals.append(Signal(
            key="fixed_layout",
            severity=SEVERITY_YELLOW,
            title="Fixed-layout book",
            detail=(
                "This is a pre-paginated (fixed-layout) EPUB. Libyx outputs "
                "reflowable EPUB, so the original page layout will not be "
                "preserved. The text is still translated."
            ),
        ))

    # ── Table / code / math-heavy content (Phase 3) ───────────────────────
    if scan.nonprose_ratio >= _NONPROSE_RATIO_THRESHOLD:
        signals.append(Signal(
            key="nonprose_heavy",
            severity=SEVERITY_YELLOW,
            title="Table / code-heavy book",
            detail=(
                f"About {round(scan.nonprose_ratio * 100)}% of the content is "
                "tables, code, or math. Libyx passes these through rather than "
                "translating them, and dense tabular layout may not survive "
                "the rebuild cleanly."
            ),
            params={"pct": round(scan.nonprose_ratio * 100)},
        ))

    # ── Heavily foot/endnoted (Phase 3) ───────────────────────────────────
    if scan.note_ref_count >= _MANY_NOTES_THRESHOLD:
        signals.append(Signal(
            key="many_notes",
            severity=SEVERITY_YELLOW,
            title="Heavily footnoted",
            detail=(
                f"{scan.note_ref_count} note references detected. Foot/endnotes "
                "are translated, but if they live in a separate notes section "
                "verify it came through after the run."
            ),
            params={"count": scan.note_ref_count},
        ))

    return TranslatabilityReport(
        verdict=_verdict_for(signals),
        signals=tuple(signals),
        n_chapters=n_chapters,
        n_translatable=n_translatable,
        total_bytes=total_bytes,
        required_output_tokens=scan.required_output_tokens,
        proper_noun_estimate=scan.proper_noun_estimate,
        nonprose_ratio=scan.nonprose_ratio,
        note_ref_count=scan.note_ref_count,
        glossary_coverage=scan.glossary_coverage,
        batch_reachable_ratio=scan.batch_reachable_ratio,
        chapters=chapters,
        is_monolith=_mono.is_monolith,
        monolith_boundaries=_mono_boundaries,
        monolith_ids=_mono.monolith_ids,
        monolith_confidence=_mono_conf,
        monolith_confidence_reason=_mono_conf_reason,
        monolith_confidence_reason_key=_mono_conf_key,
        monolith_confidence_reason_params=_mono_conf_params,
    )


def assess_epub(
    source_path: Path | str,
    *,
    skip_boilerplate: bool = True,
    chapters_dir: Path | None = None,
    chapter_overrides: dict[str, bool] | None = None,
    skipped_names: set[str] | None = None,
) -> TranslatabilityReport:
    """Parse an EPUB once and assess it. Convenience wrapper for the sidecar /
    drop-time path. Reuses `app.epub.spine_documents_from_book` — the same
    primitive `_read_spine_documents` is built on — so the assessment derives
    its inputs exactly like the job preflight does, off a single parse.

    `chapters_dir` (a registered book's `chapters/`) turns on the prior-run
    outcome per chapter — what came back translated, what came back in the
    source language, and whether that was the user's choice. Omitted on a fresh
    drop, where there is no prior run and every row reports `prior_state=None`.
    `skipped_names` is the run's own `skipped_chapters` record and is what
    separates a deliberate skip from a chapter that was selected and came back
    untranslated anyway; `chapter_overrides` is the user's saved picker
    selection, believed where that record is silent."""
    # ONE open, three uses. The nested TOC tree (for confidence-gated Part
    # headers) isn't part of the shared primitives, but re-opening the book to
    # read one attribute costs a second full copy in RAM: measured 541 MB →
    # 1 054 MB on a 501 MB illustrated book, for `book.toc` alone (D-273).
    # Fail-open on the TOC so a hiccup never breaks the assessment (the Part
    # overlay just falls back to flat).
    book = safe_read_epub(Path(source_path))
    doc_items, landmarks_map, toc_map, fixed_layout_flag = spine_documents_from_book(book)
    try:
        toc_tree = book.toc
    except Exception:
        toc_tree = None
    # Prior-run outcome, when this is a book that has already been run. The
    # disk read lives in app.chapter_status, not here — this module computes
    # facts from primitives it is handed. Fail-open: a hiccup reading chapters/
    # costs the status column, never the assessment.
    chapter_states = None
    if chapters_dir is not None:
        try:
            from app.chapter_status import compute_chapter_states
            chapter_states = compute_chapter_states(
                doc_items,
                chapters_dir=Path(chapters_dir),
                overrides=chapter_overrides,
                skipped_names=skipped_names,
            )
        except Exception:
            chapter_states = None

    report = assess_book(
        doc_items,
        landmarks_map,
        toc_map=toc_map,
        skip_boilerplate=skip_boilerplate,
        fixed_layout=fixed_layout_flag,
        toc_tree=toc_tree,
        chapter_states=chapter_states,
    )
    # Attach the cover for the drop-time UI. Lazy import avoids a module cycle;
    # fail-open so a cover-extraction hiccup never breaks the assessment. Both
    # read from the book opened above rather than re-opening it — see the
    # one-open note there.
    try:
        from app.storage import read_epub_cover_data_url
        cover = read_epub_cover_data_url(Path(source_path), book=book)
    except Exception:
        cover = None
    try:
        from app.storage import extract_epub_metadata
        author = extract_epub_metadata(Path(source_path), book=book).get("author")
    except Exception:
        author = None
    # The term pass's real request count, from the pass's own slicer. Same
    # one-open rule as the two above: `chapters_from_book` reuses the book
    # already in memory rather than costing a second full copy (D-273).
    # Measured at ~36 ms per book over the 90-book library, against an
    # assessment that has already parsed every document.
    #
    # Fail-open to None, which the estimate reads as "no exact figure" and
    # answers with the arithmetic it used before this existed — a hiccup here
    # must cost a better number, never the assessment.
    try:
        from app.epub import chapters_from_book
        from app.term_pass import term_pass_slices
        slices = len(term_pass_slices(chapters_from_book(book))) or None
    except Exception:
        slices = None
    return replace(report, cover_data_url=cover, author=author,
                   term_pass_slices=slices)


def assess_polishable_book(
    chapters_dir: Path | str,
    *,
    output_expansion: float = _POLISH_OUTPUT_EXPANSION,
) -> int:
    """Estimate the densest single polish sub-batch's output-token budget for an
    already-translated book, parsing its translated chapter XHTML directly.

    Polish re-batches the translated chapters with the same count- and
    size-bounded sub-batching translate uses (app.jobs.polish_book_batch_job),
    so the truncation metric is identical to translate's `required_output_tokens`
    — only the expansion factor differs (polish rewrites at ~equal length). The
    figure the frontend compares
    against each model's per-request batch output cap (`_batch_max_tokens`:
    32768 for GPT-4.1, 64000 otherwise) — polish batch shares translate's cap.

    Worst-case basis: scans every translated chapter as a full-chapter polish.
    With the critic on, polish sends only flagged blocks, so this over-estimates
    — deliberately, to warn rather than miss (the critic outcome is unknowable at
    drop time).

    Pure + fail-open: reads only the chapter files, never raises on content, and
    returns 0 when the directory is missing or holds no readable chapters.
    """
    chapters_dir = Path(chapters_dir)
    try:
        files = sorted(chapters_dir.glob("*.xhtml"))
    except OSError:
        return 0

    doc_items: list[tuple[str, str, bytes]] = []
    for f in files:
        try:
            doc_items.append((f.stem, f.name, f.read_bytes()))
        except OSError:
            continue
    if not doc_items:
        return 0

    scan = _scan_translatable_content(
        doc_items, set(), output_expansion=output_expansion
    )
    return scan.required_output_tokens


def polish_translatable_chars(
    chapters_dir: Path | str,
    source_path: Path | str,
) -> int:
    """Sum the byte sizes of the chapter files polish will ACTUALLY rewrite,
    excluding the source-language passthrough chapters it skips at runtime.

    Polish analogue of translate's selectedCharsFactor scope fix (D-168). The
    Rust scan's `total_chapter_chars` sums EVERY .xhtml byte in chapters/ —
    including the non-translatable apparatus (notes, index, bibliography, cover,
    toc) translate wrote through unchanged (app.jobs writes skipped chapters to
    chapters/ so the rebuild finds them). Polish skips exactly those at runtime
    (app.jobs polish loop: heuristic non-translatable + the byte-equality
    untranslated guard), so for a scholarly book the polish quote ran
    ~apparatus-fraction high. This returns the translatable-only byte total so
    the estimate can scope out what never reaches the model.

    Signal: a chapter file byte-identical to a source EPUB item is a passthrough
    (both are ebooklib `item.get_content()` bytes — the same equality the polish
    loop keys off; a real translation never equals its source). One test catches
    BOTH skip classes: apparatus and any chapter the user deselected at translate
    time, both of which were written through as source bytes.

    Same byte proxy as `total_chapter_chars` (raw file length, not itertext char
    count) so the POLISH_*_TPC densities — calibrated against `total_chapter_chars`
    — stay valid. Pure + fail-open: returns 0 when chapters/ is missing/empty, and
    counts everything (== the unscoped total) when source.epub can't be read, so
    callers safely fall back to the old behaviour.
    """
    chapters_dir = Path(chapters_dir)
    source_path = Path(source_path)
    try:
        files = sorted(chapters_dir.glob("*.xhtml"))
    except OSError:
        return 0
    if not files:
        return 0

    # Set of source document bytes. Membership (O(1) on hash) flags a chapter
    # file as passthrough without depending on the chapter-id → filename mapping.
    source_blobs: set[bytes] = set()
    try:


        book = safe_read_epub(source_path)
        for item in documents(book):
            source_blobs.add(item.get_content())
    except Exception:  # noqa: BLE001 — no source → count everything (unscoped total)
        source_blobs = set()

    total = 0
    for f in files:
        try:
            content = f.read_bytes()
        except OSError:
            continue
        if content in source_blobs:
            continue  # byte-identical to a source item → polish skips it
        total += len(content)
    return total
