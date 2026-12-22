"""Asterisk-normalisation core: align translated paragraphs to the
original EPUB and rewrite each `*text*` pair into the markup the source
actually had — `<span class="i">`, `"…"` quotes, or plain text.

Two consumers:

  - `tools/normalize_asterisks_against_original.py` — CLI for manual
    backfill on already-published EPUBs.
  - `app/jobs.py:_try_normalize_asterisks` — the auto-step in the
    translation pipeline (translate, batch-finalise, source-aware
    polish; standalone polish is skipped — see `auto_mode`).

Strategy (per paragraph)

  1. Original has neither italic nor quotes
     → asterisks are hallucinated emphasis; strip them.
  2. Original has italic but no quotes → all asterisks → <span class="i">
  3. Original has quotes but no italic → all asterisks → "…" (raka)
  4. Original has both, count(italic+quotes) == count(asterisks)
     → map by document order. Positional sanity check: if the i-th
       original marker and the i-th asterisk differ by more than 40
       percentage points, fall through to step 5.
  5. Counts mismatch → per-pair content heuristic (?/! → quote;
     1-3 words → italic; 4+ words → quote; ambiguous → review).

`auto_mode` parameter
  Pipeline integration runs with `auto_mode=True`: a pair that would
  have been REVIEW is instead STRIPPED, with a distinct reason string
  ("auto-fallback after content-heuristic returned review") so the
  decision is traceable in logs. The CLI keeps the default
  `auto_mode=False` so review entries surface in the report for
  human inspection.

Idempotent: a second run on a normalised EPUB produces no decisions.
Never mutates the input files. Empty `**` (would-be Markdown bold) is
defensive — empirically not observed in Living Unbound, but logged
and left alone if encountered.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from app.epub_backend import Book, documents

from lxml import etree

from app.epub import safe_read_epub

logger = logging.getLogger(__name__)


_XHTML_NS = "http://www.w3.org/1999/xhtml"
_NS = {"x": _XHTML_NS}


# ── Regexes ────────────────────────────────────────────────────────────────
#
# Asterisk-pair: two `*` flanking non-`*` non-newline content. Non-greedy
# match so `*foo* *bar*` produces two pairs, not one. Empty `**` is matched
# separately and excluded.
_ASTERISK_PAIR_RE = re.compile(r"\*([^*\n]+?)\*")
_DOUBLE_ASTERISK_RE = re.compile(r"\*\*")  # empty bold-rest, defensive

# Quote-pair counters for the original-side analysis. We accept curly
# (“..”), straight ("..."), or single-curly (‘..’) — the
# Singer book uses curly doubles; defensive coverage of the others.
_CURLY_DOUBLE_OPEN = "“"
_CURLY_DOUBLE_CLOSE = "”"
_CURLY_SINGLE_OPEN = "‘"
_CURLY_SINGLE_CLOSE = "’"


# ── Italic / bold tag detection ────────────────────────────────────────────
#
# EPUBs vary on which tag carries italic semantics:
#   <em>                    — semantic emphasis (Awareness, many modern books)
#   <i>                     — typographic italic (older typesetters)
#   <span class="i">…</span> — Adobe InDesign export convention (Living Unbound)
# All three render as italic in any EPUB reader. The classifier treats any
# of them as "italic" when reading the original side; the mutation side
# wraps newly-recovered italic content in whichever convention the
# original book uses MOST, detected via `detect_book_convention`.
#
# Same logic for bold: <strong>, <b>, <span class="b">.


def _local_tag(node: etree._Element) -> str:
    """Tag name without xmlns prefix; "" for Comment/PI nodes whose .tag
    is a callable, not a string (H14 — a single <!-- comment --> inside a
    compared paragraph used to AttributeError and abort normalization for
    the whole book)."""
    if not isinstance(node.tag, str):
        return ""
    return etree.QName(node).localname if node.tag.startswith("{") else node.tag


def _is_italic_element(node: etree._Element) -> bool:
    tag = _local_tag(node)
    if tag in ("em", "i"):
        return True
    if tag == "span" and (node.get("class") or "").strip() == "i":
        return True
    return False


@dataclass(frozen=True)
class BookConvention:
    """Italic / bold tag convention detected for a book.

    `italic_tag` is one of "em", "i", or "span_i".
    `bold_tag`   is one of "strong", "b", or "span_b".

    Used when wrapping a recovered asterisk pair so the new element
    matches what the rest of the book uses. Defaults to "span_i" /
    "span_b" if no italic/bold markup exists anywhere in the book.
    """
    italic_tag: str = "span_i"
    bold_tag: str = "span_b"


def detect_book_convention(book: Book) -> BookConvention:
    """Walk every chapter, count italic/bold tag variants, return the
    most common. Idempotent and side-effect free.
    """
    italic_counts: dict[str, int] = {"em": 0, "i": 0, "span_i": 0}
    bold_counts: dict[str, int] = {"strong": 0, "b": 0, "span_b": 0}
    for fn, doc_bytes in _load_translatable_documents(book).items():
        root = _parse_xhtml(doc_bytes)
        if root is None:
            continue
        for elem in root.iter():
            if not isinstance(elem.tag, str):
                continue  # skip Comment/PI nodes
            tag = _local_tag(elem)
            if tag == "em":
                italic_counts["em"] += 1
            elif tag == "i":
                italic_counts["i"] += 1
            elif tag == "strong":
                bold_counts["strong"] += 1
            elif tag == "b":
                bold_counts["b"] += 1
            elif tag == "span":
                cls = (elem.get("class") or "").strip()
                if cls == "i":
                    italic_counts["span_i"] += 1
                elif cls == "b":
                    bold_counts["span_b"] += 1
    italic_tag = max(italic_counts, key=lambda k: italic_counts[k]) if any(italic_counts.values()) else "span_i"
    bold_tag = max(bold_counts, key=lambda k: bold_counts[k]) if any(bold_counts.values()) else "span_b"
    logger.info(
        "Book convention detected: italic=%s (counts %r), bold=%s (counts %r)",
        italic_tag, italic_counts, bold_tag, bold_counts,
    )
    return BookConvention(italic_tag=italic_tag, bold_tag=bold_tag)


# ── Classification result types ────────────────────────────────────────────


class Action(str, Enum):
    """What to do with one asterisk pair."""
    STRIP = "strip"            # original is plain → remove asterisks, keep text
    WRAP_QUOTES = "quotes"     # original had quotes → "..."
    WRAP_ITALIC = "italic"     # original had italic span → <span class="i">...</span>
    REVIEW = "review"          # ambiguous → leave asterisks, log for human review
    LEAVE_DOUBLE = "double"    # `**` — defensive, empirically unused


@dataclass
class AsteriskDecision:
    """One asterisk pair's classification + the change it implies."""
    action: Action
    content: str                       # what was inside the asterisks
    para_index_in_chapter: int
    chapter_file_name: str
    # Snippets for the report. Trimmed at apply-time to <= 200 chars per side.
    before_snippet: str
    after_snippet: str
    reason: str = ""                   # short human-readable explanation


@dataclass
class ReportData:
    """Aggregated normalisation outcome for one EPUB pair."""
    decisions: list[AsteriskDecision] = field(default_factory=list)
    chapters_compared: int = 0
    paragraphs_compared: int = 0
    skipped_chapter_files: list[str] = field(default_factory=list)  # not in original
    structural_errors: list[str] = field(default_factory=list)
    # Detected book convention; populated by `normalize_epub` for context in
    # the report. Default placeholder until detection runs.
    convention: "BookConvention | None" = None


# ── Original-side analysis ─────────────────────────────────────────────────


def _markers_with_positions(
    orig_p: etree._Element,
) -> tuple[list[tuple[str, float]], int, int]:
    """Walk the original paragraph in document order and emit a list of
    (marker_kind, relative_position) tuples. marker_kind is one of:
      "italic" — any italic element (<em>, <i>, or <span class="i">)
                 opened at this offset
      "quote"  — a curly/straight opening quote at this offset

    Italic detection accepts ALL three common conventions because real
    EPUBs vary: Living Unbound uses <span class="i">, Awareness uses
    <em>, older typesetters use <i>. Counting only one of these (as the
    pre-fix code did) makes the classifier think a paragraph has no
    italic and routes asterisks to "quotes" — a silent regression that
    rewrites italic-leakage as fake quotation marks. Catch all three
    here; the OUTPUT convention is decided separately by
    `detect_book_convention`.

    relative_position is offset_in_paragraph_text / total_text_length, in
    [0.0, 1.0]. Returns also the total counts of (italic, quote) for
    quick step-2 dispatch.
    """
    full_text = "".join(orig_p.itertext())
    total = max(len(full_text), 1)

    markers: list[tuple[str, float]] = []
    # Re-walk to find offsets. We build position-by-element by accumulating
    # text length as we go, in document order.
    offset = 0
    italic_count = 0

    def visit(node: etree._Element, parent_offset: int) -> int:
        """Return offset after this subtree."""
        nonlocal italic_count
        if _is_italic_element(node):
            markers.append(("italic", parent_offset / total))
            italic_count += 1
        # Scan node.text for opening quotes
        text = node.text or ""
        for i, ch in enumerate(text):
            if ch in (_CURLY_DOUBLE_OPEN, _CURLY_SINGLE_OPEN):
                markers.append(("quote", (parent_offset + i) / total))
        cursor = parent_offset + len(text)
        for child in node:
            # Comment/PI children: itertext() excludes their text, so
            # recursing would both crash (callable .tag) and drift the
            # offsets. Their tail is real text and is handled below (H14).
            if isinstance(child.tag, str):
                cursor = visit(child, cursor)
            tail = child.tail or ""
            for i, ch in enumerate(tail):
                if ch in (_CURLY_DOUBLE_OPEN, _CURLY_SINGLE_OPEN):
                    markers.append(("quote", (cursor + i) / total))
            cursor += len(tail)
        return cursor

    visit(orig_p, 0)

    # Straight-quote pairs: count " in text and emit one "quote" marker per
    # pair at the position of every other quote (the opening one). This is
    # a heuristic; mixed straight/curly is rare.
    straight_quote_positions: list[float] = []
    pos = 0
    seen_open = False
    walk_text = full_text
    for i, ch in enumerate(walk_text):
        if ch == '"':
            if not seen_open:
                straight_quote_positions.append(i / total)
            seen_open = not seen_open
    for p in straight_quote_positions:
        markers.append(("quote", p))

    # Sort markers by document order (relative position).
    markers.sort(key=lambda m: m[1])

    italic_total = sum(1 for kind, _ in markers if kind == "italic")
    quote_total = sum(1 for kind, _ in markers if kind == "quote")
    return markers, italic_total, quote_total


# ── Translation-side analysis ──────────────────────────────────────────────


def _find_asterisk_pairs_with_positions(
    trans_p: etree._Element,
) -> list[tuple[etree._Element, str, int, int, str, float]]:
    """Find every asterisk pair in the translated paragraph's text content.

    Returns a list of:
      (text_owner, slot, start_in_node, end_in_node, content, relative_position)

    where slot is "text" or "tail" — which side of text_owner the pair
    lives on. start/end are character offsets in that string. content is
    the text between the asterisks. relative_position is the pair's
    opening-asterisk offset / total_paragraph_length.

    Skips text that lives inside <code> or <pre> (defensive — not
    expected in literary EPUBs).
    """
    full_text = "".join(trans_p.itertext())
    total = max(len(full_text), 1)

    results: list[tuple[etree._Element, str, int, int, str, float]] = []
    cursor = 0  # running offset into the paragraph's text

    def is_inside_code_or_pre(node: etree._Element) -> bool:
        cur = node
        while cur is not None:
            # Comment/PI ancestors can't occur, but the start node itself
            # may be one — its .tag is callable, not a string (H14).
            if isinstance(cur.tag, str):
                tag = etree.QName(cur).localname if cur.tag.startswith("{") else cur.tag
                if tag in ("code", "pre"):
                    return True
            cur = cur.getparent()
        return False

    def collect_pairs(s: str) -> list[tuple[int, int, str]]:
        """Return [(start, end, content)] of each `\\*[^*]+?\\*` pair in s,
        excluding double-asterisk runs."""
        # Mask `**` so they don't pair as `*` `*` `*` `*` weirdly. We
        # report doubles separately at apply-time.
        pairs: list[tuple[int, int, str]] = []
        for m in _ASTERISK_PAIR_RE.finditer(s):
            # Skip if either asterisk is part of a double `**`. A pair
            # starting at index i has neighbours at i-1 and m.end().
            if m.start() > 0 and s[m.start() - 1] == "*":
                continue
            if m.end() < len(s) and s[m.end()] == "*":
                continue
            content = m.group(1)
            if not content.strip():
                continue
            # CommonMark's flanking rule: an emphasis opener is not followed by
            # whitespace and a closer is not preceded by it. Without it the
            # regex happily BRIDGES two unrelated single asterisks into one
            # fake pair — a book's pseudonym convention (`Amber* och Tony*`), a
            # footnote marker, a `* * *` scene break — and the span between
            # them is a whole sentence or paragraph. That is not a cosmetic
            # miss: when the aligned original carries any italic, rule 2 wraps
            # the entire bridged span in <span class="i"> and deletes both
            # markers (verified by construction).
            #
            # MEASURED over the 2511 translated chapters in one real library:
            # of the 1 842 pairs this filter accepted, **12 were bridged and
            # 1 830 were real emphasis** — every one of the 12 spanned two
            # unrelated markers, and none of the 1 830 is affected (P4).
            if content[:1].isspace() or content[-1:].isspace():
                continue
            pairs.append((m.start(), m.end(), content))
        return pairs

    def visit(node: etree._Element, parent_offset: int) -> int:
        nonlocal cursor
        # Process node.text (the text immediately inside this element,
        # before any child).
        text = node.text or ""
        if text and not is_inside_code_or_pre(node):
            for start, end, content in collect_pairs(text):
                results.append((
                    node, "text", start, end, content,
                    (parent_offset + start) / total,
                ))
        offset = parent_offset + len(text)
        for child in node:
            # Comment/PI children: skip recursion (callable .tag would
            # crash, and itertext() excludes their text) but keep the
            # tail handling — tails are real paragraph text (H14).
            if isinstance(child.tag, str):
                offset = visit(child, offset)
            tail = child.tail or ""
            if tail and not is_inside_code_or_pre(child.getparent()):
                # Tail belongs to child's parent, but we filter by child
                # since `tail` text isn't inside the child element itself.
                # We use the parent's code/pre status (which is the same
                # as node's) — node is the parent here.
                if not is_inside_code_or_pre(node):
                    for start, end, content in collect_pairs(tail):
                        results.append((
                            child, "tail", start, end, content,
                            (offset + start) / total,
                        ))
            offset += len(tail)
        return offset

    visit(trans_p, 0)
    return results


def _count_double_asterisks(trans_p: etree._Element) -> int:
    """Count `**...**`-shape runs (defensive; empirically zero in Living
    Unmoored). Used to surface a warning in the report so future
    bold-leakage gets flagged."""
    full_text = "".join(trans_p.itertext())
    return len(_DOUBLE_ASTERISK_RE.findall(full_text))


# ── Classification per paragraph ───────────────────────────────────────────


_POSITIONAL_TOLERANCE = 0.40  # 40 percentage points


def _content_heuristic(content: str) -> Action:
    """Fallback classifier for one asterisk pair when paragraph-level
    mapping was inconclusive (counts mismatch).

    Rules (per the spec discussion):
      - contains '?' or '!' → quote (likely a quoted utterance)
      - 1-3 words           → italic (single term, technical/foreign)
      - 4+ words            → quote (likely a sentence or phrase)
      - ambiguous default   → REVIEW
    """
    stripped = content.strip()
    if not stripped:
        return Action.REVIEW
    if "?" in stripped or "!" in stripped:
        return Action.WRAP_QUOTES
    word_count = len(stripped.split())
    if 1 <= word_count <= 3:
        return Action.WRAP_ITALIC
    if word_count >= 4:
        return Action.WRAP_QUOTES


def classify_paragraph(
    orig_p: etree._Element,
    trans_p: etree._Element,
    *,
    chapter_file_name: str,
    para_index: int,
    auto_mode: bool = False,
) -> list[AsteriskDecision]:
    """Decide what to do with each asterisk pair in trans_p, given orig_p.

    Returns one decision per pair. Returns empty list if no asterisks.

    `auto_mode=True`: pairs that would be REVIEW (ambiguous mixed-case
    where the content heuristic has no signal) are upgraded to STRIP
    with a distinct reason string. Used by the pipeline auto-step where
    leaving asterisks visible to the end user is worse than guessing the
    least-intrusive default. The CLI keeps `auto_mode=False` so review
    entries surface for human inspection.
    """
    pairs = _find_asterisk_pairs_with_positions(trans_p)
    if not pairs:
        return []

    markers, italic_count, quote_count = _markers_with_positions(orig_p)
    asterisk_count = len(pairs)
    decisions: list[AsteriskDecision] = []

    full_orig_text = "".join(orig_p.itertext())
    full_trans_text = "".join(trans_p.itertext())

    def make_decision(content: str, action: Action, reason: str, idx: int) -> AsteriskDecision:
        return AsteriskDecision(
            action=action,
            content=content,
            para_index_in_chapter=para_index,
            chapter_file_name=chapter_file_name,
            before_snippet=full_trans_text,
            after_snippet="",  # filled by mutator at apply-time
            reason=reason,
        )

    # Step 1 trivial cases
    if italic_count == 0 and quote_count == 0:
        for idx, (_, _, _, _, content, _) in enumerate(pairs):
            decisions.append(make_decision(
                content, Action.STRIP,
                "original has no italic/quote markers — hallucinated emphasis",
                idx,
            ))
        return decisions

    if italic_count > 0 and quote_count == 0:
        for idx, (_, _, _, _, content, _) in enumerate(pairs):
            decisions.append(make_decision(
                content, Action.WRAP_ITALIC,
                f"original has {italic_count} italic span(s), 0 quotes",
                idx,
            ))
        return decisions

    if quote_count > 0 and italic_count == 0:
        for idx, (_, _, _, _, content, _) in enumerate(pairs):
            decisions.append(make_decision(
                content, Action.WRAP_QUOTES,
                f"original has {quote_count} quote pair(s), 0 italic",
                idx,
            ))
        return decisions

    # Step 2 — original has both. Try count-match + order mapping.
    if italic_count + quote_count == asterisk_count:
        # Positional sanity check: |orig_pos[i] - trans_pos[i]| ≤ tolerance
        ok = True
        for i in range(asterisk_count):
            orig_kind, orig_pos = markers[i]
            _, _, _, _, _, trans_pos = pairs[i]
            if abs(orig_pos - trans_pos) > _POSITIONAL_TOLERANCE:
                ok = False
                break
        if ok:
            for idx, (_, _, _, _, content, _) in enumerate(pairs):
                kind, _ = markers[idx]
                action = Action.WRAP_ITALIC if kind == "italic" else Action.WRAP_QUOTES
                decisions.append(make_decision(
                    content, action,
                    f"count-matched (orig has {italic_count}+{quote_count}, "
                    f"trans has {asterisk_count}); marker {idx+1} is {kind}",
                    idx,
                ))
            return decisions
        # else fall through to step 3

    # Step 3 — counts mismatch or positional sanity failed.
    for idx, (_, _, _, _, content, _) in enumerate(pairs):
        action = _content_heuristic(content)
        if action is Action.REVIEW:
            reason = "ambiguous (orig has both italic+quotes, content heuristic inconclusive)"
            if auto_mode:
                # Auto-fallback: REVIEW → STRIP. Strip is the least
                # intrusive default — leaves clean prose rather than
                # gambling on italic/quotes. Distinct reason string so
                # logs can separate "definitely hallucinated" strips
                # from "fallback under uncertainty" strips.
                action = Action.STRIP
                reason = (
                    "auto-fallback after content-heuristic returned review "
                    "(orig has both italic+quotes; pair-content gives no signal)"
                )
        else:
            reason = (
                f"content heuristic on '{content[:30]}': "
                f"{action.value} "
                f"(orig: {italic_count} italic + {quote_count} quote pairs)"
            )
        decisions.append(make_decision(content, action, reason, idx))

    return decisions


# ── Mutation ───────────────────────────────────────────────────────────────


def _make_italic_element(convention: BookConvention) -> etree._Element:
    """Create a fresh italic element in the XHTML namespace, matching the
    book's detected convention.

    Awareness uses <em> (276 occurrences); Living Unbound uses
    <span class="i">. Choosing the right output keeps the polished EPUB's
    markup consistent with the rest of the book.
    """
    if convention.italic_tag == "em":
        return etree.Element(f"{{{_XHTML_NS}}}em")
    if convention.italic_tag == "i":
        return etree.Element(f"{{{_XHTML_NS}}}i")
    # Default: span_i (Living Unbound convention)
    span = etree.Element(f"{{{_XHTML_NS}}}span")
    span.set("class", "i")
    return span


def _replace_pair_in_string(s: str, start: int, end: int, action: Action,
                            content: str) -> tuple[str, str | None]:
    """Replace one asterisk pair in a plain string. For STRIP and
    WRAP_QUOTES the result is just the new string; for WRAP_ITALIC we
    can't represent the span as plain text — caller must split the
    text node. Returns (new_string_or_prefix, suffix_for_italic_split).

    Layout:
      strip:        prefix + content + suffix
      quote:        prefix + '"' + content + '"' + suffix
      italic:       caller splits — return (prefix, suffix); span carries content
    """
    prefix = s[:start]
    suffix = s[end:]
    if action is Action.STRIP:
        return prefix + content + suffix, None
    if action is Action.WRAP_QUOTES:
        return prefix + '"' + content + '"' + suffix, None
    if action is Action.WRAP_ITALIC:
        # Caller handles via _split_for_italic.
        return prefix, suffix
    # REVIEW / LEAVE_DOUBLE — caller shouldn't reach here.
    return s, None


def apply_decisions_to_paragraph(
    trans_p: etree._Element,
    decisions: list[AsteriskDecision],
    convention: BookConvention | None = None,
) -> None:
    """Mutate trans_p in place, applying every actionable decision.

    `convention` controls which italic element is emitted for WRAP_ITALIC
    decisions — defaults to span_i if not supplied (matches the
    pre-multi-tag-detection behaviour). Pipeline integration always
    passes a convention detected from the original book.

    Re-finds the pairs (positions can shift as we mutate, so we always
    operate on the freshest pair-list and process right-to-left within
    each text node — that way earlier offsets don't move when a later
    pair is replaced first).

    REVIEW and LEAVE_DOUBLE actions are no-ops.
    """
    if convention is None:
        convention = BookConvention()  # span_i default
    # LEAVE_DOUBLE is a paragraph-level report placeholder for `**` runs, not a
    # single-asterisk pair — the caller appends it purely so the report counts
    # it. Drop it here so it can't inflate the decision count: otherwise a
    # paragraph that has BOTH a real *foo* pair and a `**` run trips the
    # pair↔decision count guard below and the whole paragraph is skipped,
    # leaving the hallucinated asterisks visible in the output.
    decisions = [d for d in decisions if d.action is not Action.LEAVE_DOUBLE]
    actionable = [d for d in decisions if d.action in (
        Action.STRIP, Action.WRAP_QUOTES, Action.WRAP_ITALIC,
    )]
    if not actionable:
        return

    # We don't bind decisions to specific pair-positions because (a) the
    # pair list and the decision list have the same length and order
    # within a paragraph, and (b) mutating the tree from the back forward
    # keeps offsets stable.
    pairs = _find_asterisk_pairs_with_positions(trans_p)
    if len(pairs) != len(decisions):
        # Paranoia: don't apply on shape mismatch — the caller's
        # paragraph-level analysis disagrees with what's actually there.
        logger.warning(
            "apply skipped on chapter %s para %d: pair-count drift "
            "(decisions=%d, pairs=%d)",
            decisions[0].chapter_file_name, decisions[0].para_index_in_chapter,
            len(decisions), len(pairs),
        )
        return

    # Group pairs by (text_owner, slot) so we can reverse them per-string.
    groups: dict[tuple[Any, str], list[int]] = {}
    for i, (owner, slot, _, _, _, _) in enumerate(pairs):
        groups.setdefault((id(owner), slot), []).append(i)

    # Process each group right-to-left so earlier offsets remain valid as
    # we mutate the string.
    for (owner_id, slot), indices in groups.items():
        owner = pairs[indices[0]][0]
        # Process in reverse order
        for i in reversed(indices):
            owner_now, slot_now, start, end, content, _ = pairs[i]
            decision = decisions[i]
            if decision.action is Action.STRIP:
                cur = owner_now.text if slot_now == "text" else owner_now.tail
                new, _ = _replace_pair_in_string(cur, start, end, Action.STRIP, content)
                if slot_now == "text":
                    owner_now.text = new
                else:
                    owner_now.tail = new
            elif decision.action is Action.WRAP_QUOTES:
                cur = owner_now.text if slot_now == "text" else owner_now.tail
                new, _ = _replace_pair_in_string(cur, start, end, Action.WRAP_QUOTES, content)
                if slot_now == "text":
                    owner_now.text = new
                else:
                    owner_now.tail = new
            elif decision.action is Action.WRAP_ITALIC:
                _wrap_pair_in_italic(owner_now, slot_now, start, end, content, convention)


def _wrap_pair_in_italic(
    owner: etree._Element, slot: str, start: int, end: int, content: str,
    convention: BookConvention,
) -> None:
    """Replace a single asterisk pair on `owner.{text|tail}` with an italic
    element (the kind matching the book's convention) carrying the content
    as inner text.

    The element structure changes: we insert a child or sibling element,
    splitting the text/tail string at the pair's offsets.
    """
    span = _make_italic_element(convention)
    span.text = content

    if slot == "text":
        cur = owner.text or ""
        prefix = cur[:start]
        suffix = cur[end:]
        owner.text = prefix
        # Insert as first child
        owner.insert(0, span)
        span.tail = suffix
    else:  # tail
        cur = owner.tail or ""
        prefix = cur[:start]
        suffix = cur[end:]
        owner.tail = prefix
        # Insert as next sibling. owner's parent is the <p>; addnext on
        # owner inserts span right after owner in parent's child list.
        owner.addnext(span)
        span.tail = suffix


# ── EPUB iteration / loading ───────────────────────────────────────────────


def _load_translatable_documents(
    book: Book,
) -> dict[str, bytes]:
    """Return file_name → raw XHTML bytes for every ITEM_DOCUMENT in the
    book's spine. Excludes the colophon by file_name.
    """
    out: dict[str, bytes] = {}
    for item in documents(book):
        fn = item.get_name()
        if "epyx_colophon" in fn:  # match epyx_colophon.xhtml and _v2 variants
            continue
        out[fn] = item.get_content()
    return out


def _parse_xhtml(data: bytes) -> etree._Element | None:
    try:
        return etree.fromstring(data, etree.XMLParser(resolve_entities=False, no_network=True))
    except etree.XMLSyntaxError:
        return None


def _find_paragraphs(root: etree._Element) -> list[etree._Element]:
    paras = root.xpath("//x:p", namespaces=_NS)
    if not paras:
        paras = root.xpath("//p")
    return paras


# ── Top-level run ──────────────────────────────────────────────────────────


def normalize_epub(
    *,
    original_path: Path,
    translated_path: Path,
    apply: bool,
    output_path: Path | None,
    auto_mode: bool = False,
) -> tuple[ReportData, Book | None]:
    """Run the full classification + (optionally) mutation pipeline.

    Returns (report, mutated_book_or_none). Mutated book is returned
    when apply=True so the caller can write it.

    `auto_mode=True` (pipeline integration): REVIEW pairs are upgraded
    to STRIP. See `classify_paragraph` docstring for rationale.
    """
    orig_book = safe_read_epub(original_path)
    trans_book = safe_read_epub(translated_path)

    orig_docs = _load_translatable_documents(orig_book)
    trans_docs = _load_translatable_documents(trans_book)

    # Detect the book's italic/bold convention up-front so every WRAP_ITALIC
    # decision in this run produces the same element type as the rest of
    # the book. Awareness → <em>; Living Unbound → <span class="i">;
    # other typesetters → <i>.
    convention = detect_book_convention(orig_book)

    report = ReportData()
    report.convention = convention

    # Build a mapping of trans file_name → mutated etree root for write-back.
    # We only build the etree once per chapter even though we iterate twice
    # (analyse + apply) — apply-time uses the same root.
    mutated_roots: dict[str, etree._Element] = {}
    #: Documents this run could not parse. Reported once at the end rather than
    #: only into `structural_errors`, which reaches the colophon and no log —
    #: which is how a book shipped its markdown emphasis literally (D-658).
    unparsable: list[str] = []

    for fn, trans_bytes in trans_docs.items():
        if fn not in orig_docs:
            report.skipped_chapter_files.append(fn)
            continue

        orig_root = _parse_xhtml(orig_docs[fn])
        trans_root = _parse_xhtml(trans_bytes)
        if orig_root is None or trans_root is None:
            unparsable.append(fn)
            report.structural_errors.append(
                f"Could not parse XHTML for chapter {fn!r}"
            )
            continue

        orig_paras = _find_paragraphs(orig_root)
        trans_paras = _find_paragraphs(trans_root)
        if len(orig_paras) != len(trans_paras):
            report.structural_errors.append(
                f"Paragraph count mismatch in chapter {fn!r}: "
                f"original has {len(orig_paras)}, translated has {len(trans_paras)}"
            )
            continue

        report.chapters_compared += 1
        report.paragraphs_compared += len(trans_paras)
        mutated_roots[fn] = trans_root

        for idx, (orig_p, trans_p) in enumerate(zip(orig_paras, trans_paras)):
            decisions = classify_paragraph(
                orig_p, trans_p,
                chapter_file_name=fn,
                para_index=idx,
                auto_mode=auto_mode,
            )
            # Defensive: log double-asterisks for human attention even
            # though we never expect any (Living Unbound: 0).
            doubles = _count_double_asterisks(trans_p)
            if doubles:
                logger.info(
                    "Chapter %s para %d: %d **...** run(s) — defensive log "
                    "(empirically not observed; left untouched)",
                    fn, idx, doubles,
                )
                # Emit a placeholder decision so the report counts it.
                full_text = "".join(trans_p.itertext())
                decisions.append(AsteriskDecision(
                    action=Action.LEAVE_DOUBLE,
                    content="**",
                    para_index_in_chapter=idx,
                    chapter_file_name=fn,
                    before_snippet=full_text,
                    after_snippet=full_text,
                    reason="`**` run encountered (defensive; never modified)",
                ))
            if not decisions:
                continue

            # Snapshot before-text for report.
            before_text = "".join(trans_p.itertext())

            if apply:
                apply_decisions_to_paragraph(trans_p, decisions, convention)
                after_text = "".join(trans_p.itertext())
            else:
                # Dry-run: show what the after-text would be by mutating
                # a deep copy then discarding it. Input is a serialized
                # in-memory tree (trusted), so no XXE hardening needed.
                clone_root = etree.fromstring(etree.tostring(trans_root))
                clone_paras = _find_paragraphs(clone_root)
                clone_p = clone_paras[idx]
                # Re-classify on clone is unnecessary — decisions match
                # by index. Apply to clone:
                clone_decisions = classify_paragraph(
                    orig_paras[idx], clone_p,
                    chapter_file_name=fn, para_index=idx,
                    auto_mode=auto_mode,
                )
                apply_decisions_to_paragraph(clone_p, clone_decisions, convention)
                after_text = "".join(clone_p.itertext())

            for d in decisions:
                d.before_snippet = before_text
                d.after_snippet = after_text
                report.decisions.append(d)

    from app.epub import log_skipped_documents
    log_skipped_documents("asterisk normalisation", translated_path, unparsable)

    if apply:
        # Write mutated XHTML back into the EPUB items.
        for item in documents(trans_book):
            fn = item.get_name()
            if fn in mutated_roots:
                item.set_content(etree.tostring(mutated_roots[fn], xml_declaration=True, encoding="utf-8"))
        # Caller writes via epub_safe_write(trans_book, output_path).
        return report, trans_book
    return report, None


# Module is import-only. `normalize_epub` is called from app/jobs.py; the
# Markdown/JSON report renderers that used to live here served a CLI
# (`tools/normalize_asterisks_against_original.py`) that was never part of
# Libyx.
