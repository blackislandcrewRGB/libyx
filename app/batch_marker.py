"""Marker-based chapter extraction and reinsertion for batch translation.

Each translatable leaf element (<p>, <h1>-<h6>, <li>, <blockquote>, <td>, <th>)
gets wrapped with ⟦Pn⟧...⟦/Pn⟧ markers around its inner HTML. The full chapter
becomes one batch request (vs. ~80 batches per chapter in real-time mode).

Key difference from the reference implementation in TranslateBooksWithLLMs:
we send INNER HTML, not just text. That preserves <em>/<strong>/<span class="...">
formatting on the round-trip, matching what the realtime JSON-batch flow
already gives us. Empty inline anchors (<a id="pageXX"/>) are stripped because
they have no translatable content; they would only confuse the model.

Round-trip:
    extract_chapter_markers(raw)  ->  (elements, marked_text, root)
    submit + receive translated marked_text from provider
    parse_marked_response(text)   ->  {idx: translated_inner_html}
    reinsert_translations(...)    ->  (translated_root, new_elements, missing)

`missing` lists indices that need a recovery per-block call (handled by the
finalize job using translator._translate_single_block).
"""

from __future__ import annotations

import logging
import re
from copy import deepcopy

from lxml import etree

# Reuse helpers from the realtime translator so batch and realtime apply the
# *same* validation: xmlns stripping, ampersand fix, quote normalisation,
# hallucination check, set_inner_html with malformed-XML fallback. Keeps the
# two paths in sync without duplicating logic.
from app.stranded_runs import (
    is_leaf_text_element as _is_leaf_text_element,
    wrap_stranded_runs,
)
from app.translator import (
    _fix_loose_ampersands,
    _resolve_named_entities_bytes,
    _has_translatable_text,
    _inner_html,
    _looks_like_hallucination,
    _lost_link_text,
    _normalize_quotes,
    _set_inner_html,
    _set_inner_html_recover,
    restore_lost_emphasis,
    restore_missing_anchors,
)

logger = logging.getLogger(__name__)

# `_TRANSLATABLE_TAGS` and `_is_leaf_text_element` live in app/stranded_runs.py,
# where the stranded-run wrapper needs the same leaf rule to know where NOT to
# wrap — imported above under their old names so callers and tests keep
# reading the same way.

# Marker format using Unicode mathematical brackets U+27E6 / U+27E7. Chosen
# because they're virtually nonexistent in natural text, so they survive
# translation without being mistaken for content.
_MARKER_OPEN_FMT = "⟦P{i}⟧"
_MARKER_CLOSE_FMT = "⟦/P{i}⟧"
_MARKER_RE = re.compile(r"⟦P(\d+)⟧(.*?)⟦/P\1⟧", re.DOTALL)

_MARKER_BOUNDARY_RE = re.compile(r'(?=⟦P\d+⟧)')


def _chunk_by_count_and_size(
    items: list,
    sizes: list[int],
    max_count: int,
    max_chars: int | None,
) -> list[list]:
    """Greedily group items into chunks bounded by both count and size.

    A chunk holds at most `max_count` items and (when `max_chars` is given) at
    most `max_chars` total size, where `sizes[i]` is item i's char size. An
    item whose own size already exceeds `max_chars` becomes its own chunk —
    we never drop an item or emit an empty chunk, but a single oversized item
    cannot be split further here.

    Returns `[items]` (a single chunk) when everything fits both budgets, so
    callers need not special-case small inputs.
    """
    if len(items) <= max_count and (
        max_chars is None or sum(sizes) <= max_chars
    ):
        return [items]
    chunks: list[list] = []
    cur: list = []
    cur_chars = 0
    for item, size in zip(items, sizes):
        if cur and (
            len(cur) >= max_count
            or (max_chars is not None and cur_chars + size > max_chars)
        ):
            chunks.append(cur)
            cur, cur_chars = [], 0
        cur.append(item)
        cur_chars += size
    if cur:
        chunks.append(cur)
    return chunks


def _split_marked_text(
    marked_text: str,
    max_per_sub: int,
    max_chars_per_sub: int | None = None,
) -> list[str]:
    """Split marked_text into sub-batches bounded by marker count and, when
    `max_chars_per_sub` is given, by character count.

    Splits on ⟦P{n}⟧ boundaries, not on integer ID ranges — marker IDs can
    have gaps (image-only elements advance i without emitting a marker).
    Marker IDs are chapter-global and assigned before this split, so *where* a
    chapter is cut has no effect on reinsertion (parse_marked_response keys on
    the ID); the boundaries only bound per-request output size.

    The char budget guards dense chapters whose translated output would exceed
    the model's output-token cap even within `max_per_sub` markers: a 64-block
    sub-batch of long literary paragraphs hit Haiku's 64000-token cap
    mid-stream and aborted the whole batch (D-146). A single marker larger
    than the budget becomes its own (over-budget) sub-batch — it cannot be
    split without breaking the ⟦Pn⟧…⟦/Pn⟧ pair.

    Returns a single-element list when the text fits both budgets, so the
    caller need not special-case small chapters.
    """
    parts = [p for p in _MARKER_BOUNDARY_RE.split(marked_text) if p.strip()]
    fits_count = len(parts) <= max_per_sub
    fits_chars = max_chars_per_sub is None or len(marked_text) <= max_chars_per_sub
    if fits_count and fits_chars:
        return [marked_text]
    sizes = [len(p) for p in parts]
    return [
        "".join(chunk)
        for chunk in _chunk_by_count_and_size(
            parts, sizes, max_per_sub, max_chars_per_sub,
        )
    ]


def _localname(el) -> str:
    """Return the tag name without any namespace prefix."""
    tag = el.tag if isinstance(el.tag, str) else ""
    return tag.split("}")[-1] if "}" in tag else tag


def _strip_empty_page_anchors(el):
    """Return a deep copy of `el` with empty <a id="pageXX"/> children removed.

    Calibre-produced EPUBs litter every paragraph with these inline anchors;
    they have no text content and only bloat the marker payload. We preserve
    the previous sibling's tail so spacing isn't lost. Operates on a copy so
    the caller's tree stays intact.
    """
    clone = deepcopy(el)
    for child in list(clone):
        if (
            _localname(child) == "a"
            and child.get("id")
            and not "".join(child.itertext()).strip()
        ):
            tail = child.tail or ""
            prev = child.getprevious()
            if tail:
                if prev is not None:
                    prev.tail = (prev.tail or "") + tail
                else:
                    clone.text = (clone.text or "") + tail
            clone.remove(child)
    return clone


def _parse_xhtml(xhtml_bytes: bytes):
    """Parse XHTML defensively — recover=True to tolerate calibre quirks.

    Named character references are resolved first, exactly as on the realtime
    path (`translator._parse_xhtml`): the batch payload would otherwise carry
    `&nbsp;` into the marker text and back out again.
    """
    xhtml_bytes = _resolve_named_entities_bytes(xhtml_bytes)
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    try:
        return etree.fromstring(xhtml_bytes, parser)
    except Exception as exc:
        logger.warning("batch_marker._parse_xhtml failed: %s", exc)
        return None


def _find_leaves(root) -> list:
    """Collect every leaf-text element in document order.

    Iterates the whole tree (not just <body>) so chapters without a body
    wrapper still work. Non-translatable tags are filtered by
    _is_leaf_text_element so head/title/script never sneak in.

    Stranded runs are wrapped FIRST (`app.stranded_runs`), in place, so text
    that belongs to no block — the outer item's own words above a nested
    list, a sentence between two paragraphs, a `<pre>` novel — gets a leaf of
    its own. Every consumer that pairs source against translation goes through
    this function on both sides, which is what keeps their counts equal.
    """
    wrap_stranded_runs(root)
    return [el for el in root.iter() if _is_leaf_text_element(el)]


def extract_chapter_markers(xhtml_bytes: bytes):
    """Wrap every leaf element's inner HTML in ⟦Pn⟧...⟦/Pn⟧ markers.

    Returns (elements, marked_text, root):
      elements    — leaf elements in document order; index = marker number
      marked_text — full marker-wrapped chapter, ready to send to the LLM
      root        — parsed XHTML root (or None if parsing failed entirely)

    If the chapter has no leaf elements with translatable text, marked_text
    is empty — callers should write through the original content unchanged.
    """
    root = _parse_xhtml(xhtml_bytes)
    if root is None:
        return [], "", None

    elements = _find_leaves(root)
    parts: list[str] = []
    for i, el in enumerate(elements):
        cleaned = _strip_empty_page_anchors(el)
        inner = _inner_html(cleaned)
        if not inner.strip():
            # Element has only structural children (img, br) after cleanup.
            # Still track it in `elements` so indices stay aligned, but emit
            # no marker so the model doesn't see something it can't translate.
            continue
        parts.append(
            f"{_MARKER_OPEN_FMT.format(i=i)}{inner}{_MARKER_CLOSE_FMT.format(i=i)}"
        )

    return elements, "\n".join(parts), root


def parse_marked_response(text: str) -> dict[int, str]:
    """Parse ⟦Pn⟧...⟦/Pn⟧ markers from a model response into {idx: html}.

    Markers can arrive in any order; duplicates keep the last occurrence.
    Markers that don't appear in the response simply aren't in the result —
    finalize_batch_job recovers those via per-block real-time calls.
    """
    out: dict[int, str] = {}
    for match in _MARKER_RE.finditer(text):
        try:
            idx = int(match.group(1))
        except (ValueError, TypeError):
            continue
        out[idx] = match.group(2).strip()
    return out


def get_original_inner_html(elements: list, idx: int) -> str:
    """Inner HTML for a leaf at index `idx`, with page anchors stripped.

    Used by the recovery pass to reconstruct the input it would have sent to
    the model in the first place.
    """
    if idx < 0 or idx >= len(elements):
        return ""
    return _inner_html(_strip_empty_page_anchors(elements[idx]))


def reinsert_translations(
    root,
    elements: list,
    translations: dict[int, str],
    *,
    chapter: str = "?",
):
    """Apply translations back to a deep copy of `root` and report misses.

    Validation for each block matches the realtime path:
      * normalise typographic quotes
      * reject empty translations of non-empty originals
      * reject hallucinations (translation >> original length)
      * reject a block that dropped a link's visible text (footnote markers)
      * try _set_inner_html, with a fallback that escapes loose ampersands

    Returns (translated_root, new_elements, missing_indices).
    `new_elements` is the leaf list of the *copy* — useful when the caller
    wants to run a recovery pass and write directly into them. `missing` is
    every index whose translation was absent, rejected, or failed XML parse.

    `chapter` is forwarded to _set_inner_html so any "not well-formed XML"
    warnings emitted for this chapter's blocks can be traced back to the
    chapter id.
    """
    root_copy = deepcopy(root)
    new_elements = _find_leaves(root_copy)

    # Sanity: same leaf count in copy and original. If not, something mutated
    # the tree between extract and reinsert; treat the whole chapter as a miss.
    if len(new_elements) != len(elements):
        logger.warning(
            "reinsert_translations: leaf count mismatch (copy=%d, original=%d) — "
            "marking all blocks as missing",
            len(new_elements), len(elements),
        )
        return root_copy, new_elements, list(range(len(elements)))

    missing: list[int] = []
    for i, el in enumerate(new_elements):
        translated = translations.get(i)
        if translated is None or not translated.strip():
            missing.append(i)
            continue
        # One block's reply must never fail the chapter — and with it a whole
        # paid batch book. Every check below reads the model's output, which
        # can be malformed in ways no check was written for: an unbound tag
        # prefix raised out of `_lost_link_text` and failed two books at
        # finalize (D-723). A block that cannot be checked is treated like one
        # that failed its check: `missing`, so rescue re-translates it.
        try:
            applied = _apply_block_translation(
                el, elements[i], translated, chapter=chapter, block_id=i,
            )
        except Exception:  # noqa: BLE001 — see above; logged with traceback
            logger.warning(
                "reinsert_translations: block %d of chapter %s could not be "
                "checked — sent to rescue", i, chapter, exc_info=True,
            )
            applied = False
        if not applied:
            missing.append(i)

    return root_copy, new_elements, missing


def _apply_block_translation(
    el, original_el, translated: str, *, chapter: str, block_id: int,
) -> bool:
    """Validate one block's translation and write it into `el`.

    True when it was applied; False when a check rejected it or no parse
    strategy could place it — the caller routes that block to rescue.
    """
    i = block_id
    translated = _normalize_quotes(translated)
    original_inner = _inner_html(_strip_empty_page_anchors(original_el))

    if (
        _has_translatable_text(original_inner)
        and not _has_translatable_text(translated)
    ):
        return False
    if _looks_like_hallucination(original_inner, translated):
        return False
    if _lost_link_text(original_inner, translated):
        # Footnote marker dropped — `<a href="…#e12">12</a>` came back empty
        # or gone. `missing` routes the block to rescue, so this costs one
        # retry rather than the reference. Mirror of the realtime main-pass
        # guard; see docs/STRUCTURE_FIDELITY_INVESTIGATION.md §4.1.
        return False

    # Put back the navigation anchors this path removed on the way OUT.
    # `_strip_empty_page_anchors` drops them from the payload so the model
    # doesn't pay tokens for markup it can't translate — a token
    # optimisation, never a decision to delete them from the book. Nothing
    # restored them afterwards, so every inline page anchor in a
    # batch-translated book was silently lost: measured at 4.86 % of blocks
    # across 45 batch books against 0.74 % across 9 realtime ones, which
    # restore via _try_apply_translation. d5df90d fixed realtime and polish
    # and did not reach here. docs/STRUCTURE_FIDELITY_INVESTIGATION.md §4.3.
    #
    # Compared against the UNSTRIPPED element on purpose: `original_inner`
    # above is the stripped payload, which by construction has no anchors
    # to miss.
    translated = restore_missing_anchors(_inner_html(original_el), translated)
    translated = restore_lost_emphasis(original_inner, translated)
    if _set_inner_html(el, translated, chapter=chapter, block_id=i):
        return True
    fixed = _fix_loose_ampersands(translated)
    if fixed != translated and _set_inner_html(
        el, fixed, chapter=chapter, block_id=i
    ):
        return True
    if _set_inner_html_recover(el, translated, chapter=chapter, block_id=i):
        return True
    return False
