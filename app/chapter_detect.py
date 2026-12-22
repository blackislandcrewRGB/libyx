"""Intra-document chapter detection for monolithic EPUBs (D-196).

Some EPUBs — typically Calibre re-conversions — put the entire book body in ONE
logical HTML document that Calibre then split into ~200 KB size-fragments. There
are no per-chapter spine documents, so the chapter chooser can only offer the
whole book as a single unit (see
docs/INTRA_DOCUMENT_CHAPTER_DETECTION_INVESTIGATION.md). This module detects
chapter boundaries *inside* such a monolith so it can be re-split into real spine
documents (app/epub_resplit.py, Fas 1b).

Two stages, mirroring the investigation:

  1. ``extract_candidates`` — deterministic; heading-shaped standalone blocks with
     context (following line, occurrence count, bold). Cheap; runs on the one-shot
     assess path with no LLM and no book registration.
  2. ``classify_boundaries_llm`` — an LLM judges which candidates are genuine
     chapter/part openers (rejecting page numbers, running headers, quoted
     headlines, speaker labels) and pairs a number with its title. Opt-in.

``heuristic_boundaries`` gives a free first guess from the candidates for the UI
to show before the user opts into the LLM pass.

Everything operates on ``doc_items`` (the ``(chapter_id, name, bytes)`` spine list
the pipeline already has), and on the *flattened top-level content blocks* of the
monolith. A ``Boundary.block_index`` indexes into ``flatten_content_blocks`` — the
exact partition points ``epub_resplit`` will cut at, so detection and materialise
share one coordinate system.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import NamedTuple

from lxml import html as LH

logger = logging.getLogger(__name__)

# ── Tuning ──────────────────────────────────────────────────────────────────
# At/below this many logical documents (after Calibre-split coalescing) a book
# has degraded chapter granularity.
MONOLITH_MAX_BODY_DOCS = 2
# …but only flag it if the single body carries a real book's worth of text, so a
# genuinely short 1-chapter document isn't offered a pointless re-split.
MONOLITH_MIN_WORDS = 15_000
# Cap the O(n·m) word-LCS the resolver never runs here, but bound candidate text.
_MAX_HEADING_LEN = 55

_SPLIT_RE = re.compile(r"_split_\d+")
_MARKER_RE = re.compile(
    r"^(chapter|part|prologue|epilogue|introduction|appendix|conclusion|"
    r"preface|foreword|afterword|book)\b",
    re.I,
)
# Words a title-case heading may leave lowercase ("The City of the Saints").
_TITLE_SMALL = {"a", "an", "and", "as", "at", "but", "by", "for", "from", "in",
                "of", "on", "or", "the", "to", "with", "nor", "over", "per", "via", "vs"}
# Content block tags whose top-level occurrences are the partition units.
_CONTENT_ROOT_DESCENT = {"div", "section", "article"}
#: Set by the producer of a document on every block that opens a chapter, when
#: the producer READ that off the page rather than inferring it. Written by
#: `pdf_epub.blocks_to_xhtml` for a book whose type stated its structure and
#: whose answer passed the corpus gate; nothing else writes it.
CHAPTER_MARK_ATTR = "data-libyx-chapter"


@dataclass
class Block:
    """One top-level content element of the monolith, in global reading order."""

    index: int
    doc_id: str
    text: str
    bold: bool
    #: The element's own tag, lowercased. Empty when it has no usable tag.
    tag: str = ""
    #: Whether the producer marked this block as a chapter opening it read off
    #: the page — `CHAPTER_MARK_ATTR`. A Libyx PDF conversion in book mode reads
    #: the book's own type (`pdf_epub.accepted_book_sections`), checks the
    #: answer against the corpus gate, and stamps what survives. That is the
    #: page's own statement about which line opens a chapter, and until this
    #: field existed it was flattened away here and then guessed at from
    #: wording — which is how a book whose chapters are NAMED came to have its
    #: boundaries found in its endnotes, where "Chapter 1"…"Chapter 11" are
    #: printed.
    chapter_mark: bool = False


@dataclass
class Candidate:
    """A heading-shaped block offered to the heuristic / LLM for judging."""

    block_index: int
    text: str
    count: int          # how many times this exact line appears book-wide
    bold: bool
    next: str           # preview of the following non-empty block


@dataclass
class Boundary:
    """A confirmed chapter/part start. ``block_index`` indexes flatten_content_blocks."""

    block_index: int
    title: str
    kind: str = "chapter"   # chapter | part | frontmatter | backmatter
    anchor: str = ""


@dataclass
class MonolithReport:
    is_monolith: bool
    body_docs: int
    total_words: int
    monolith_ids: tuple[str, ...] = field(default_factory=tuple)


# ── Structural helpers ──────────────────────────────────────────────────────
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _content_root(root):
    """Resolve the element whose direct children are the partition units: descend
    through a lone wrapper ``<div>``/``<section>`` (Calibre wraps the whole body in
    one ``<div class="calibreN">``) so we partition real blocks, not the wrapper."""
    node = root.find(".//body")
    node = node if node is not None else root
    while True:
        children = [c for c in node if isinstance(c.tag, str)]
        if len(children) == 1 and children[0].tag.lower() in _CONTENT_ROOT_DESCENT:
            node = children[0]
            continue
        return node


def _is_bold(el) -> bool:
    if el.find(".//b") is not None:
        return True
    for span in el.iter("span"):
        if "bold" in (span.get("class") or ""):
            return True
    return False


def iter_content_children(doc_items: list[tuple[str, str, bytes]]):
    """Yield ``(global_index, doc_id, element)`` for every top-level content child
    of the monolith, in reading order. The single source of truth for the block
    coordinate system — both detection (``flatten_content_blocks``) and the re-split
    (``epub_resplit``) iterate through this so ``boundary.block_index`` means the
    same thing to both. Re-parses the fragment bytes, so callers get fresh, mutable
    elements."""
    idx = 0
    for chapter_id, _name, content in doc_items:
        try:
            root = LH.fromstring(content)
        except Exception as exc:
            # Skipping keeps the coordinate system consistent between detection
            # and the re-split — both walk this function, so both agree on what
            # block 17 is. What it must NOT be is silent: the re-split deletes
            # every monolith id from the manifest and spine afterwards, so a
            # fragment that contributed no blocks is a fragment whose text
            # leaves the book. `unreadable_fragment_ids` is how the re-split
            # asks about this before it cuts anything.
            logger.warning(
                "chapter fragment %s could not be parsed and contributes no "
                "blocks: %s", chapter_id, exc,
            )
            continue
        container = _content_root(root)
        for child in container:
            if not isinstance(child.tag, str):
                continue
            yield idx, chapter_id, child
            idx += 1


def unreadable_fragment_ids(doc_items: list[tuple[str, str, bytes]]) -> list[str]:
    """The chapter_ids in `doc_items` whose bytes the parser rejects.

    One definition of "unreadable", asked the same way `iter_content_children`
    asks it, so the two cannot disagree about which fragments are missing from
    the block stream. `lxml.html.fromstring` is permissive but not infinitely:
    an empty document, a whitespace-only one, and one carrying nothing but an
    XML declaration all raise — and all three are ordinary output from a
    converter or a hand-assembled EPUB.
    """
    bad: list[str] = []
    for chapter_id, _name, content in doc_items:
        try:
            LH.fromstring(content)
        except Exception:
            bad.append(chapter_id)
    return bad


def flatten_content_blocks(doc_items: list[tuple[str, str, bytes]]) -> list[Block]:
    """Global, reading-order list of the monolith's top-level content children —
    the coordinate system for boundaries and for the eventual re-split."""
    return [Block(index=idx, doc_id=did, text=_norm(el.text_content()),
                  bold=_is_bold(el),
                  tag=el.tag.lower() if isinstance(el.tag, str) else "",
                  chapter_mark=el.get(CHAPTER_MARK_ATTR) is not None)
            for idx, did, el in iter_content_children(doc_items)]


# ── Monolith detection ──────────────────────────────────────────────────────
def _split_base(name: str) -> str:
    import posixpath
    return _SPLIT_RE.sub("", posixpath.basename(name or ""))


def detect_monolith(
    doc_items: list[tuple[str, str, bytes]],
    entries,
) -> MonolithReport:
    """Decide whether a book has degraded chapter granularity. ``entries`` is the
    ``build_chapter_entries`` output (already coalesced). A monolith = at most
    ``MONOLITH_MAX_BODY_DOCS`` body entries, whose largest carries a full book's
    worth of words."""
    body = [e for e in entries if getattr(e, "section", None) == "body"]
    total_words = sum(getattr(e, "words", 0) for e in body)
    biggest = max((getattr(e, "words", 0) for e in body), default=0)
    is_mono = len(body) <= MONOLITH_MAX_BODY_DOCS and biggest >= MONOLITH_MIN_WORDS
    mono_ids: tuple[str, ...] = ()
    if is_mono and body:
        # ids of the largest body entry (the monolith itself; may be several
        # coalesced Calibre fragments).
        big = max(body, key=lambda e: getattr(e, "words", 0))
        mono_ids = tuple(getattr(big, "ids", ()))
    return MonolithReport(is_monolith=is_mono, body_docs=len(body),
                          total_words=total_words, monolith_ids=mono_ids)


def monolith_doc_items(doc_items, report: MonolithReport):
    """The subset of ``doc_items`` that make up the monolith body, in spine order."""
    ids = set(report.monolith_ids)
    return [d for d in doc_items if d[0] in ids]


# ── Candidate extraction ────────────────────────────────────────────────────
def _heading_like(text: str, bold: bool, count: int) -> bool:
    t = text.strip()
    if not t or len(t) > _MAX_HEADING_LEN:
        return False
    if t[0] in "•-–—*·" or t[:1].islower():
        return False
    if re.fullmatch(r"\d{1,4}", t):            # bare page number
        return False
    if t.endswith((",", ";", ":")):
        return False
    if _MARKER_RE.match(t):
        return True
    letters = [c for c in t if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.85:
        return True
    if bold or count >= 3:
        return True
    # Title-case line: every word is either capitalized or a small word that
    # titles conventionally leave lowercase, and at least one is capitalized.
    words = t.split()

    def _ok(w: str) -> bool:
        w2 = w.strip(".,;:!?“”\"'()")
        return bool(w2) and (w2[:1].isupper() or w2.lower() in _TITLE_SMALL)

    def _cap(w: str) -> bool:
        return w.strip(".,;:!?“”\"'()")[:1].isupper()

    if words and len(words) <= 8 and t[:1].isupper() \
            and all(_ok(w) for w in words) and any(_cap(w) for w in words):
        return True
    return False


def extract_candidates(blocks: list[Block]) -> list[Candidate]:
    """Heading-shaped candidates, one per text, with an occurrence count.

    Deduped because a running header repeats and would otherwise be offered as a
    chapter opening once per page. WHICH copy survives is the part that had to be
    measured: keeping the first one — which is what this did — hands a book that
    prints a table of contents nothing but its contents list, because every
    chapter title is printed there before it is printed at its own opening.
    Measured at 11 of 49 monoliths in the corpus, and on one of them all 35
    openings were unreachable; the model then correctly identified 42 chapter
    titles and every boundary landed inside the contents list, leaving 41
    chapters of one line each and one holding the whole book.

    So the copy kept is the first one FOLLOWED BY PROSE. A contents-list line is
    followed by another contents-list line; a real chapter opening is followed by
    its chapter. Local, needs no notion of what a contents list is, and it leans
    on `_heading_like` rejecting a bare number — which is what lets a chapter
    that opens on its numeral (`PART I` → `1` → `Some Background`) still count as
    followed by prose.

    Falling back to the first occurrence is not a formality: it is what keeps
    this from ever DROPPING a candidate. A running header whose every copy is
    followed by another heading, and a title printed only in a contents list that
    the body never reaches, both come out exactly as they did before. Measured
    across the corpus: 454 of 8 207 candidates move, 0 are added or lost, and the
    free heuristic guess changes on 2 books of 49 — both read by hand, both
    corrections. See docs/PDF_CONTENTS_LIST_INVESTIGATION.md.
    """
    counts: dict[str, int] = {}
    at: dict[str, list[int]] = {}
    for b in blocks:
        if b.text:
            counts[b.text] = counts.get(b.text, 0) + 1
            at.setdefault(b.text, []).append(b.index)

    def _follower(index: int) -> Block | None:
        """The next block with text, within the same reach the payload uses."""
        for j in range(index + 1, min(index + 4, len(blocks))):
            if blocks[j].text:
                return blocks[j]
        return None

    def _opens_a_chapter(index: int) -> bool:
        nxt = _follower(index)
        return nxt is not None and not _heading_like(
            nxt.text, nxt.bold, counts.get(nxt.text, 1))

    seen: set[str] = set()
    out: list[Candidate] = []
    for b in blocks:
        if not b.text or b.text in seen:
            continue
        if not _heading_like(b.text, b.bold, counts[b.text]):
            continue
        seen.add(b.text)
        index = next((i for i in at[b.text] if _opens_a_chapter(i)), b.index)
        nxt = _follower(index)
        out.append(Candidate(block_index=index, text=b.text,
                             count=counts[b.text], bold=b.bold,
                             next=(nxt.text[:60] if nxt else "")))
    # Ascending, which the old walk got for free by keeping the index it was
    # standing on. Everything downstream assumes it: `heuristic_boundaries`
    # emits Boundary objects in candidate order, and `segment_word_counts`
    # measures each segment from one boundary to the next — hand those two a
    # list that goes 30, 1139, 556 and the middle chapter comes out negative.
    out.sort(key=lambda c: c.block_index)
    return out


# ── Heuristic first guess ───────────────────────────────────────────────────
_ONES = {w: i for i, w in enumerate(
    "ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN "
    "FOURTEEN FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN".split(), start=1)}
_TENS = {"TWENTY": 20, "THIRTY": 30, "FORTY": 40, "FIFTY": 50, "SIXTY": 60}


def _word2num(t: str):
    t = t.strip().upper().replace("–", "-").replace("—", "-")
    if t in _ONES:
        return _ONES[t]
    if t in _TENS:
        return _TENS[t]
    m = re.fullmatch(r"(TWENTY|THIRTY|FORTY|FIFTY|SIXTY)[- ]"
                     r"(ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE)", t)
    if m:
        return _TENS[m.group(1)] + _ONES[m.group(2)]
    m = re.fullmatch(r"CHAPTER\s+(\d{1,3})", t)
    return int(m.group(1)) if m else None


#: How many marked openings a monolith needs before they are read as its chapter
#: list. Two, for the same reason `pdf_epub.section_starts` requires two members
#: at a size before it calls that size a rank: a rank a document uses once is not
#: a rank, and one opening is a title page.
MIN_RANKED_HEADINGS = 2


def ranked_heading_boundaries(blocks: list[Block]) -> list[Boundary]:
    """The chapter openings the document itself declares, or `[]`.

    Not a guess. A Libyx PDF conversion in book mode reads the type off the page
    (`pdf_epub.accepted_book_sections`), checks the answer against a corpus gate,
    and stamps what survives with `CHAPTER_MARK_ATTR`. When that has happened
    the boundaries are already known and there is nothing left to infer — this
    reads them back.

    Returns `[]` for everything else, and that is most books: a Calibre monolith
    has no headings at all, which is why this module exists.

    The mark is read, not the ``<h1>``/``<h2>`` rank the same pass writes. The
    rank is for the reader and for `epub._chapter_title_from_content`, and it is
    a WEAKER signal than it looks: a book whose every heading opens a chapter
    demotes nothing, so its markup is indistinguishable from a conversion that
    ranked nothing at all — and inferring from that would refuse a perfectly
    good chapter list because of a missing ``<h2>``. Found by a test before it
    was found by a book.

    A chapter can also open on its NUMBER, which is a boundary and not a title —
    so where the marked block carries no letters the title is taken from the
    block below it, exactly as `heuristic_boundaries` does for the same shape.
    """
    marked = [b for b in blocks if b.chapter_mark]
    if len(marked) < MIN_RANKED_HEADINGS:
        return []
    below = {b.index - 1: b for b in blocks}
    out = []
    for b in marked:
        text = b.text
        if not any(c.isalpha() for c in text):
            text = getattr(below.get(b.index), "text", "") or text
        out.append(Boundary(block_index=b.index, title=_norm(text),
                            kind="chapter", anchor=b.text))
    return out


def heuristic_boundaries(candidates: list[Candidate]) -> list[Boundary]:
    """Conservative first guess: number-word / PART / PROLOGUE openers only. Cheap
    and shown before the LLM pass; unreliable alone (page-number traps) so the UI
    frames it as a guess to be confirmed."""
    out: list[Boundary] = []
    for i, c in enumerate(candidates):
        v = _word2num(c.text)
        upper = c.text.upper()
        if v is not None:
            title = candidates[i + 1].text if i + 1 < len(candidates) else c.text
            out.append(Boundary(block_index=c.block_index, title=_norm(title),
                                kind="chapter", anchor=c.text))
        elif re.match(r"^PART\s+[IVXLC]+\b", upper) or upper in ("PROLOGUE", "EPILOGUE"):
            out.append(Boundary(block_index=c.block_index, title=_norm(c.text),
                                kind="part" if upper.startswith("PART") else "frontmatter",
                                anchor=c.text))
    return out


def _run_from_one(nums: list[int]) -> list[int]:
    """Longest consecutive run 1,2,3,… present in ``nums`` (page numbers, which
    start high, yield an empty run — the key discriminator)."""
    s = set(nums)
    if 1 not in s:
        return []
    k = 1
    while k in s:
        k += 1
    return list(range(1, k))


def segment_word_counts(boundaries: list[Boundary], blocks: list[Block]) -> list[int]:
    """Words in the segment each boundary starts — its block_index up to the next
    boundary's (or the end). The SAME partition epub_resplit cuts at, so the
    per-chapter counts the UI shows match the chapters it will produce (no more
    fake even-split). Returned in the input order of ``boundaries``."""
    if not boundaries:
        return []
    order = sorted(range(len(boundaries)), key=lambda k: boundaries[k].block_index)
    cuts = [boundaries[k].block_index for k in order]
    counts = [0] * len(boundaries)
    for pos, k in enumerate(order):
        start = cuts[pos]
        end = cuts[pos + 1] if pos + 1 < len(cuts) else len(blocks)
        counts[k] = sum(len(blocks[j].text.split()) for j in range(start, end))
    return counts


class ConfidenceVerdict(NamedTuple):
    """Trustworthiness verdict for a heuristic guess. `reason_en` is an English
    fallback; `reason_key` + `reason_params` let the frontend render a localized
    version (i18n lives in the frontend, D-216)."""
    level: str                 # "high" | "low" | "none"
    reason_key: str            # i18n key under `detect.confidence.*`
    reason_params: dict        # interpolation values
    reason_en: str             # English fallback


def boundary_confidence(boundaries: list[Boundary], total_blocks: int) -> ConfidenceVerdict:
    """Cheap trustworthiness verdict for a HEURISTIC guess — no LLM.
    Returns a ConfidenceVerdict; level ∈ {"high", "low", "none"}.

    Rationale (see D-196 investigation): real chapter numbering starts at 1 and runs
    in order; the page-number trap (Network State: 199, 204, 219…) starts high and
    has no 1-based run. So a clean 1..N run, a sane count, and boundaries spread
    across the book ⇒ "high"; anything else ⇒ "low" (AI recommended); nothing ⇒ "none".
    """
    n = len(boundaries)
    if n < 2:
        return ConfidenceVerdict(
            "none", "detect.confidence.none", {},
            "No chapter pattern found in the text — try AI, or translate as one piece.")
    nums = [v for b in boundaries if (v := _word2num(b.anchor)) is not None]
    run = _run_from_one(nums)
    idxs = sorted(b.block_index for b in boundaries)
    span = (idxs[-1] - idxs[0]) / total_blocks if total_blocks else 0.0
    count_ok = 3 <= n <= 80

    if len(run) >= 3 and count_ok and span >= 0.3:
        return ConfidenceVerdict(
            "high", "detect.confidence.high", {"last": run[-1]},
            f"Chapters 1–{run[-1]} found in order — this guess looks reliable.")
    if nums and min(nums) > 2:
        return ConfidenceVerdict(
            "low", "detect.confidence.lowPageNumbers", {},
            "The numbering doesn’t start at 1 (these may be page numbers "
            "or a partial match) — AI recommended.")
    if not nums:
        return ConfidenceVerdict(
            "low", "detect.confidence.lowNoNumbering", {},
            "No chapter numbering found to check — AI recommended.")
    return ConfidenceVerdict(
        "low", "detect.confidence.lowIncomplete", {},
        "The chapter numbering looks incomplete — AI recommended.")


# ── LLM classifier ──────────────────────────────────────────────────────────
_LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "chapters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "anchor": {"type": "string"},
                    "title": {"type": "string"},
                    "kind": {"type": "string",
                             "enum": ["part", "chapter", "frontmatter", "backmatter"]},
                },
                "required": ["anchor", "title", "kind"],
            },
        }
    },
    "required": ["chapters"],
}

_LLM_INSTRUCTIONS = (
    "You are given candidate heading lines extracted from an EPUB whose entire "
    "body is ONE flat HTML document (a Calibre conversion with no chapter "
    "structure). Each candidate has: text, count (times this exact line appears "
    "book-wide), bold, and next (the following line).\n\n"
    "Identify the GENUINE chapter and part boundaries so the book can be re-split "
    "into real chapters. Return them in reading order.\n\n"
    "Rules:\n"
    "- A real opener is a title/number that begins a section (\"PROLOGUE\", "
    "\"PART II\", \"ONE / THE CITY OF THE SAINTS\", \"Chapter 4: Decentralization\", "
    "\"Introduction\").\n"
    "- REJECT: bare page numbers (often followed by a dot-leader or a running-"
    "header preview), running headers (a title repeating with high count — the "
    "boundary is its FIRST occurrence only), quoted newspaper headlines, epigraph "
    "attributions, interview speaker labels (\"DAN LAFFERTY:\"), and table-of-"
    "contents dot-leader lines.\n"
    "- If a chapter number and its title are separate consecutive lines, merge "
    "them into one title.\n"
    "- Prefer under-detection over splitting mid-chapter. If the text has no real "
    "chapter markers, return an empty list rather than inventing boundaries.\n"
    "- 'anchor' MUST be the exact text of the boundary line as given.\n\n"
    "Return ONLY this JSON object, no prose or markdown: "
    '{"chapters": [{"anchor": "<exact boundary line>", "title": "<clean title>", '
    '"kind": "part|chapter|frontmatter|backmatter"}]}'
)


def _slim(candidates: list[Candidate]) -> list[dict]:
    return [{"text": c.text, "count": c.count, "bold": c.bold, "next": c.next}
            for c in candidates]


async def classify_boundaries_llm(
    candidates: list[Candidate],
    blocks: list[Block],
    *,
    model: str,
    book_title: str = "",
    max_tokens: int = 4000,
) -> list[Boundary]:
    """Ask the model which candidates are genuine boundaries, then resolve each
    returned anchor back to a concrete ``block_index``. Reuses the app's litellm
    path (semaphore, backoff, structured output) exactly like glossary extraction.
    The model only LOCATES boundaries — it never rewrites prose.

    THE CEILING AND THE REASONING LEVEL SHIP TOGETHER, which is the rule
    `_extraction_thinking_kwargs` states in its own docstring and the reason this
    call now borrows both. It is an extraction-shaped call in every way that
    matters — a short structured answer naming lines, no prose written — and it
    was sending neither, at a flat 4 000-token ceiling. On a reasoning model that
    is the configuration that returns nothing at all: measured on a real book,
    DeepSeek spent 4 000 of 4 000 output tokens on hidden reasoning, was cut off
    before writing a character of the answer, and the empty string parsed to zero
    boundaries — so the dialog reported "no chapters found" for a book with 35 of
    them. 4 000 is lower than either of the two ceilings that had already failed
    this way in production (8 000 and 16 000, `_extraction_thinking_kwargs`).

    `max_tokens` stays the caller's parameter for every other model. Only the
    provider that reasons INSIDE the answer's budget gets the raised floor, and
    it gets it through the same helper the glossary passes use so there is one
    place to change it.
    """
    from app.translator import (_acompletion_with_backoff,
                                _extraction_max_tokens,
                                _extraction_thinking_kwargs)

    prompt = (
        f"{_LLM_INSTRUCTIONS}\n\nBook: {book_title}\n\n"
        f"Candidates (JSON):\n{json.dumps(_slim(candidates), ensure_ascii=False)}"
    )
    result = await _acompletion_with_backoff(
        _caller="chapter_detect",
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=_extraction_max_tokens(model, max_tokens),
        **_extraction_thinking_kwargs(model),
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "chapter_boundaries",
                            "schema": _LLM_SCHEMA, "strict": False},
        },
    )
    raw = result.choices[0].message.content or "{}"
    parsed = _first_json_object(raw)
    # The candidates go WITH the answer: the model was shown their text and
    # asked to quote it back, so the list that decided where each of those texts
    # lives is the one that can turn an anchor into a position again.
    return resolve_boundaries(parsed.get("chapters", []), blocks, candidates)


def _first_json_object(text: str) -> dict:
    """First balanced ``{...}`` object, string-aware — robust to any prose/markdown
    fences a provider wraps around structured output."""
    start = text.find("{")
    if start < 0:
        return {}
    depth = 0
    instr = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
        elif ch == '"':
            instr = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return {}
    return {}


def resolve_boundaries(raw_chapters: list[dict], blocks: list[Block],
                       candidates: list[Candidate] | None = None) -> list[Boundary]:
    """Turn the model's anchors back into block indices, strictly increasing.

    An anchor is a STRING — the payload the model classifies carries `text`,
    `count`, `bold` and `next`, and no position at all (`_slim`), and the prompt
    asks for "the exact text of the boundary line as given". So this has to find
    the line again, and `candidates` is where it should ask: `extract_candidates`
    has already decided which copy of a repeated heading is the real one, and
    that decision is measured (11 of 49 corpus monoliths print a contents list
    that shadows their own openings; see
    docs/PDF_CONTENTS_LIST_INVESTIGATION.md).

    Until this took `candidates`, it threw that away and re-derived a position by
    scanning raw blocks from the last boundary forward — which is a SECOND,
    contradictory answer to the same question, and on a book with a printed
    contents list it is the wrong one every time: with the candidate list already
    corrected, a real book still resolved all 41 of its chapters into blocks
    26-40, its contents page. Fixing one door and not the other fixed nothing,
    and that is the whole reason this parameter exists.

    The forward scan survives as the fallback, for an anchor no candidate
    carries: the model is asked to merge a chapter's number and title into one
    line, and a model that paraphrases instead of quoting lands here too.

    Strictly increasing is kept in both paths. A candidate hit behind the cursor
    is refused and re-sought forward, because a chapter that opens before the one
    above it is not a chapter — `segment_word_counts` measures from one boundary
    to the next and would report it as negative.

    Anchors that match nothing are dropped with a log line rather than guessed.
    """
    by_index = {b.index: b for b in blocks}
    #: The candidate list's own answer, by anchor text. `setdefault` because one
    #: text is one candidate by construction — this is a lookup, not a merge.
    decided: dict[str, int] = {}
    for c in candidates or ():
        decided.setdefault(c.text.lower(), c.block_index)

    out: list[Boundary] = []
    cursor = 0
    # A `chapters` that is not a list at all — a bare string, or the object the
    # model wrapped its list in. Iterating a string would hand the loop one
    # CHARACTER per turn, each a perfectly valid `str` anchor matching nothing,
    # which is a silent nothing rather than a loud one.
    if not isinstance(raw_chapters, list):
        logger.info("chapter_detect: chapters is %s, not a list — no boundaries",
                    type(raw_chapters).__name__)
        return []
    for ch in raw_chapters:
        # The schema asks for objects and `strict` is False, which makes it a
        # request rather than a contract — so a model answering "list the
        # chapters" with the bare list of names it was asked for is not
        # misbehaving, and `{"chapters": ["INTRODUCTION", …]}` came back from a
        # real book. `ch.get` on a `str` then raised through the whole detection
        # and the user was told "Couldn't detect with AI: 'str' object has no
        # attribute 'get'. Keeping the guess", which was every chapter thrown
        # away over the shape of the envelope rather than the content.
        #
        # A bare string IS its own anchor — the model quoted the heading, which
        # is the one thing this function needs. Anything else is skipped rather
        # than guessed at, and skipped ONE AT A TIME: a single unusable entry
        # must not cost the boundaries either side of it.
        if isinstance(ch, str):
            ch = {"anchor": ch}
        elif not isinstance(ch, dict):
            logger.info("chapter_detect: ignoring %s entry in chapters",
                        type(ch).__name__)
            continue
        anchor = _norm(ch.get("anchor", ""))
        if not anchor:
            continue
        target = anchor.lower()
        found = None
        settled = decided.get(target)
        if settled is not None and settled >= cursor:
            found = by_index.get(settled)
        if found is None:
            for b in blocks:
                if b.index < cursor:
                    continue
                bt = b.text.lower()
                if bt == target or bt.startswith(target) or target.startswith(bt) and len(bt) > 3:
                    found = b
                    break
        if found is None:
            logger.info("chapter_detect: anchor not found, dropping: %r", anchor)
            continue
        out.append(Boundary(block_index=found.index,
                            title=_norm(ch.get("title", "")) or found.text,
                            kind=ch.get("kind", "chapter"), anchor=found.text))
        cursor = found.index + 1
    return out
