"""Structure fidelity — did the source's markup survive into the delivered book?

Every tool in this category claims the format is preserved and none of them show
it. This module produces the evidence: a per-book comparison of the source EPUB
against the EPUB the reader actually gets, counted by what a reader would
notice — italics, footnote markers, link destinations, navigation anchors, line
breaks in verse, inline images.

**Block-level structure is safe by construction and is therefore not measured.**
The pipeline parses the source chapter, selects blocks with `_find_paragraphs`
and replaces only each block's *inner* HTML via `_set_inner_html`. Which
elements exist, their `class`, their `id`, their nesting and every image outside
a block survive untouched. Indentation is a class on the block, so it cannot be
lost by translation either. What the model *can* drop is everything inside the
block, and that is what this counts.

**The comparison is source → DELIVERED, never source → `chapters/`.** The
intermediate chapter files are a pre-normalisation artifact: `normalize_epub`
rewrites `*text*` back into the source's own markup at EPUB-write time, so an
`<em>` measured as lost on a chapter file is often present in the book the
reader gets. Measuring the intermediate would systematically over-report the one
category that matters most.

The primitives here are the ones `scripts/measure_structure_fidelity.py` was
built on and which produced the library-wide numbers in
`docs/STRUCTURE_FIDELITY_INVESTIGATION.md`. They live in `app/` rather than in
the script because `scripts/` is not bundled into the sidecar, and because a
second copy of the equivalence tables would be a second vocabulary to hold in
sync. The script imports them from here.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

from app.translator import (
    _empty_anchors,
    _find_paragraphs,
    _has_translatable_text,
    _inner_html,
    _lost_link_text,
    _parse_fragment_lenient,
    _parse_xhtml,
)
from app.xml_names import local_name

logger = logging.getLogger(__name__)

#: Schema version of a persisted record. Bump when a category is added or its
#: meaning changes, so a reader can tell an old receipt from a new one rather
#: than silently comparing two different measurements.
FIDELITY_SCHEMA_VERSION = 1

#: Inline elements whose loss changes what the reader sees. Counted as a
#: multiset keyed by MEANING, so a dropped `<span class="small">` is not masked
#: by a surviving `<span class="dropcaps">`.
_INLINE_TAGS = frozenset({
    "a", "b", "br", "em", "i", "img", "small", "span", "strong",
    "sub", "sup", "u",
})

#: Markup that means the same thing to a reader however it is spelled. Without
#: this the measurement is dominated by two renames that lose nothing: `<i>` /
#: `<em>` / `<span class="italic">` all become one `italic` key, and the same
#: for bold. Keying on the literal tag counts every re-spelling as a loss —
#: which is precisely what `normalize_epub` writes back on purpose.
_EQUIV = {
    "i": "italic", "em": "italic",
    "b": "bold", "strong": "bold",
}
_CLASS_EQUIV = {"i": "italic", "italic": "italic", "b": "bold", "bold": "bold"}

#: The categories a receipt reports, worst-understood first. `lost_br` is
#: deliberately ABSENT: a heading that re-typesets across a different number of
#: lines in the target language drops a `<br/>` and loses nothing, and measuring
#: it over the library showed it to be noise. Its real half — the model
#: answering with literal newlines *instead of* the breaks, which collapses a
#: poem into a prose paragraph because XHTML renders a newline as a space — is
#: `lost_br_newline` and is reported.
CATEGORIES: tuple[str, ...] = (
    "lost_inline_markup",
    "lost_link_text",
    "lost_link_target",
    "lost_anchor",
    "lost_br_newline",
    "lost_img",
)


def _local(el: Any) -> str:
    return local_name(el).lower()


def inline_shape(html: str) -> Counter:
    """Multiset of inline elements in a fragment, keyed by what they MEAN.

    Empty elements are excluded on purpose: an empty `<span id="page4"/>` is a
    navigation anchor and `lost_anchor` already owns that failure. Counting it
    here too would report one dropped page marker as two findings.
    """
    root = _parse_fragment_lenient(html)
    if root is None:
        return Counter()
    out: Counter = Counter()
    for el in root.iter():
        if el is root:
            continue
        tag = _local(el)
        if tag not in _INLINE_TAGS:
            continue
        if tag == "a":
            continue  # links are lost_link_target / lost_link_text's business
        cls = (el.get("class") or "").strip()
        if tag not in ("br", "img") and not "".join(el.itertext()).strip():
            continue  # empty -> anchor, not markup
        if tag == "img":
            out["img"] += 1  # a dropped image is a dropped image
            continue
        key = _EQUIV.get(tag) or _CLASS_EQUIV.get(cls)
        if key is None:
            key = f"{tag}.{cls}" if cls else tag
        out[key] += 1
    return out


def link_targets(html: str) -> Counter:
    """Multiset of href values, regardless of whether the link carries text.

    `_lost_link_text` answers "did the marker text vanish"; this answers the
    blunter "did the destination vanish", which also catches an `<a>` the model
    rewrote into plain prose.
    """
    root = _parse_fragment_lenient(html)
    if root is None:
        return Counter()
    out: Counter = Counter()
    for el in root.iter():
        if el is not root and _local(el) == "a" and el.get("href"):
            out[el.get("href")] += 1
    return out


def anchor_ids(html: str) -> set[str]:
    return {ident for ident, _s, _e in _empty_anchors(html)}


def blocks_of(xhtml_bytes: bytes) -> list | None:
    root = _parse_xhtml(xhtml_bytes)
    if root is None:
        return None
    return _find_paragraphs(root)


def block_findings(before: str, after: str) -> dict[str, Any]:
    """Which categories this one block lost, and what concretely went.

    Pure and side-effect free so both the receipt and the corpus harness can be
    checked against the same expectations without a book on disk.
    """
    out: dict[str, Any] = {}

    lost_text = _lost_link_text(before, after)
    if lost_text:
        out["lost_link_text"] = lost_text

    tgt_before, tgt_after = link_targets(before), link_targets(after)
    lost_targets = sorted(k for k, n in tgt_before.items() if tgt_after.get(k, 0) < n)
    if lost_targets:
        out["lost_link_target"] = lost_targets

    lost_anchors = sorted(anchor_ids(before) - anchor_ids(after))
    if lost_anchors:
        out["lost_anchor"] = lost_anchors

    shape_before, shape_after = inline_shape(before), inline_shape(after)
    lost_inline = {
        k: n - shape_after.get(k, 0)
        for k, n in shape_before.items()
        if shape_after.get(k, 0) < n
    }
    br_lost = lost_inline.pop("br", 0)
    if br_lost:
        # Two very different things hide under a dropped <br/>. A heading that
        # legitimately re-typesets over a different number of lines in the
        # target language is not a defect. A block where the model answered with
        # literal newlines *instead of* the breaks is — XHTML renders a newline
        # as a space, so a poem collapses into a prose paragraph. Both are
        # reported here and `CATEGORIES` keeps only the second; the corpus
        # harness wants the noise class, a user-facing receipt does not.
        newline_substituted = "\n" in after.strip() and "\n" not in before.strip()
        out["lost_br_newline" if newline_substituted else "lost_br"] = br_lost
    img_lost = lost_inline.pop("img", 0)
    if img_lost:
        out["lost_img"] = img_lost
    if lost_inline:
        out["lost_inline_markup"] = dict(sorted(lost_inline.items()))

    return out


class _Tally:
    """Book-level accumulator. Chapter-keyed, never block-keyed on purpose.

    A block index is not portable between the three partitions this app holds
    (the pipeline's `_find_paragraphs`, the compare viewer's own, and the
    exporter's), so a receipt that travelled block ids would be pointing at a
    different paragraph by the time anything rendered it. The chapter NAME is
    portable, and an excerpt anchors itself. That is D-404's rule applied to a
    second feature.
    """

    def __init__(self) -> None:
        self.chapters = 0
        self.blocks = 0
        self.skipped_chapters: list[str] = []
        self.hits: Counter = Counter()
        self.chapters_hit: dict[str, set[str]] = {}
        self.samples: list[dict[str, Any]] = []

    def record(self, category: str, chapter: str, before: str, after: str,
               max_samples: int) -> None:
        self.hits[category] += 1
        self.chapters_hit.setdefault(category, set()).add(chapter)
        if sum(1 for s in self.samples if s["category"] == category) < max_samples:
            self.samples.append({
                "category": category,
                "chapter": chapter,
                # An excerpt, not an id: the reader of this receipt anchors it in
                # whatever partition they happen to hold.
                "before": before[:300],
                "after": after[:300],
            })


def _compare_chapter(tally: _Tally, chapter: str, before_blocks: list,
                     after_blocks: list, max_samples: int) -> None:
    if len(before_blocks) != len(after_blocks):
        # Drift, not loss — a merged-and-renumbered response is D-364's
        # detector's business. Pairing by index through a mismatch would report
        # every block after the seam as broken.
        tally.skipped_chapters.append(chapter)
        return
    tally.chapters += 1
    for b_el, a_el in zip(before_blocks, after_blocks):
        if a_el.get("data-epyx-untranslated") == "true":
            continue  # the model gave up here and said so; not a fidelity fault
        before = _inner_html(b_el)
        after = _inner_html(a_el)
        if not _has_translatable_text(before):
            continue
        tally.blocks += 1
        if before == after:
            continue
        for category in block_findings(before, after):
            if category in CATEGORIES:
                tally.record(category, chapter, before, after, max_samples)


def compare_epubs(source_path: Path, delivered_path: Path,
                  max_samples: int = 3) -> dict[str, Any]:
    """Compare a source EPUB against the delivered one, chapter by chapter.

    Chapters are matched on spine `chapter_id`, which survives the write; a
    chapter present in one and not the other (the colophon, the afterword) is
    simply not compared. Returns a JSON-able record; raises nothing the caller
    has to handle beyond what opening a file can raise.
    """
    from app.epub import _read_spine_documents, chapter_is_non_translatable

    src_items, landmarks, toc_map, _f = _read_spine_documents(source_path)
    out_items, _l2, _t2, _f2 = _read_spine_documents(delivered_path)
    out_by_id = {cid: content for cid, _name, content in out_items}

    tally = _Tally()
    parse_failures = 0
    for chapter_id, name, content in src_items:
        if chapter_id not in out_by_id:
            continue
        # Measure the set the pipeline itself translated, using the pipeline's
        # own rule rather than a second one invented here. Without it the
        # navigation document is compared like prose: its links ARE rewritten
        # (translated titles, a new colophon entry), so it contributes either a
        # block-count mismatch or a handful of findings about a file no model
        # ever saw. Cover, index, copyright page and the rest go the same way.
        skip, _reason = chapter_is_non_translatable(
            content,
            landmark_type=landmarks.get(chapter_id),
            filename=name,
            toc_title=toc_map.get(name),
        )
        if skip:
            continue
        src_blocks = blocks_of(content)
        out_blocks = blocks_of(out_by_id[chapter_id])
        if src_blocks is None or out_blocks is None:
            parse_failures += 1
            continue
        _compare_chapter(tally, name, src_blocks, out_blocks, max_samples)

    return {
        "schema_version": FIDELITY_SCHEMA_VERSION,
        "chapters_compared": tally.chapters,
        "chapters_skipped": len(tally.skipped_chapters),
        "parse_failures": parse_failures,
        "blocks_compared": tally.blocks,
        "findings": {
            cat: {
                "blocks": tally.hits[cat],
                "chapters": len(tally.chapters_hit.get(cat, ())),
            }
            for cat in CATEGORIES if tally.hits.get(cat)
        },
        "samples": tally.samples,
    }


def clean(record: dict[str, Any] | None) -> bool:
    """Did this receipt find nothing? A receipt with no comparable blocks is
    NOT clean — it is unmeasured, and saying "everything survived" about zero
    blocks is the one sentence this feature exists to avoid."""
    if not record or record.get("blocks_compared", 0) <= 0:
        return False
    return not record.get("findings")
