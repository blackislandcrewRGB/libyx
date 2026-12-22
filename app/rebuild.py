"""Rebuild a book's output EPUB from what is already on disk.

The four job functions that build an EPUB (`_run_translate_chapter_loop_and_build`,
`_run_polish_chapter_loop_and_build`, `finalize_batch_job`,
`finalize_polish_batch_job`) all assemble one from a LIVE run: the chapter files
plus an in-memory usage aggregator, a job-state row, and critic results held in
that task's variables. None of them can be called again afterwards, so until now
there was no way to say "build this book's EPUB again" — which is what an edited
translation needs, and what a bilingual EPUB asked for after the fact needs.

This module is that path, and the reason it can exist is a fact worth stating
plainly: **everything those four assemble from the live run is also written to
disk.** `production_summary.json` / `polish_summary.json` carry the model, mode,
intensity, glossary strategy, timings, cost, per-model usage, chapter counts,
`include_colophon` and `bilingual`; the critic verdicts are in `critic.json`
files; the translated table of contents is in `toc_titles.json`. A rebuild
therefore needs no job runner, no aggregator and no network.

**Offline by construction.** `translate_book_toc` is never called here. It is the
one step in the original build that can spend money, and a rebuild that quietly
billed the user for a table of contents they already paid for would be the worst
kind of surprise — behind a button that looks free. Titles come from the cache,
and `harvest_toc_titles` can seed that cache from an EPUB the user already has,
so a book translated before the cache existed still gets its own TOC back.

Not a fifth copy of the build: the four live paths differ in what they *feed* the
build (which aggregator, which job state, which critic dict), and this one reads
all of it from disk instead. What genuinely IS common — swapping chapter contents
into the spine, and the write/reinject/normalise tail — is called from here
through the same helpers those four use, so there is one implementation of each.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.epub_backend import documents

from app.bilingual import (
    apply_bilingual_expansion,
    css_href_for_chapter,
    make_bilingual_css_item,
)
from app.epub import (
    epub_safe_write,
    reinject_heads_in_output_epub,
    safe_read_epub,
)
from app.path_redact import redact_paths
from app.storage import BookPaths, safe_id, write_text_atomic

logger = logging.getLogger(__name__)

PASS_TRANSLATE = "translate"
PASS_POLISH = "polish"

_EDIT_SCHEMA = 1


# ── the edit overlay ─────────────────────────────────────────────────────────

@dataclass
class BlockEdit:
    """One paragraph a person rewrote.

    `was` is the block's plain TEXT as it stood when the edit was made — the
    staleness fingerprint. Text and not HTML on purpose: a rebuild that
    re-serialises identical markup differently must not invalidate a good edit,
    while a polish pass that actually rewrote the sentence must.
    """
    index: int
    html: str
    was: str
    edited_at: float | None = None


@dataclass
class ChapterEdits:
    chapter_id: str
    blocks: dict[int, BlockEdit] = field(default_factory=dict)


@dataclass
class EditReport:
    applied: int = 0
    stale: int = 0
    unparsable: int = 0
    chapters_touched: int = 0
    stale_detail: list[str] = field(default_factory=list)


# Inline elements an edit may keep. Everything else contributes its text and
# loses its shell.
#
# Deliberately NOT the same list `app/editor_export.py` renders with, and the
# difference is the destination. The export is a standalone file: its anchors
# would point at chapter files that are not beside it, so there an `<a>` becomes
# a marked span — a live link to nowhere is worse than visible text. An edit goes
# back INTO the book, where the target still exists. Stripping the anchor there
# does not neutralise a dead link; it deletes a working footnote from a paragraph
# whose only crime was having a comma fixed. 17.55% of the reference library's
# blocks carry an `<a>`, so that is the common case, not an edge one.
_EDIT_INLINE_KEEP = frozenset({
    "em", "i", "strong", "b", "sup", "sub", "small", "u", "s", "strike",
    "code", "cite", "q", "abbr", "span", "mark", "a",
})
_EDIT_DROP_SUBTREE = frozenset({"script", "style", "head", "title", "noscript"})

# Attributes an edit may keep. A whitelist and not a blocklist: it is what makes
# `on*` handlers, `style` and the next attribute nobody has thought of safe by
# construction rather than by enumeration.
#
# These are the ones a BOOK's own markup carries and whose loss a reader can see.
# `id` is a link TARGET — without it a footnote system dies in the return
# direction as well as the outbound one — and `epub:type` is what tells a reading
# system that an anchor is a noteref at all. `class` is the publisher's styling,
# `lang`/`dir` carry pronunciation and writing direction.
_EDIT_ATTR_KEEP = frozenset({
    "id", "class", "title", "lang", "xml:lang", "dir", "epub:type",
})
# Two tags need more, and both extras name a resource — so both go through
# `_safe_href` rather than being copied across.
_EDIT_ATTR_KEEP_BY_TAG = {
    "a": _EDIT_ATTR_KEEP | {"href"},
    "img": _EDIT_ATTR_KEEP | {"src", "alt", "width", "height"},
}
_EDIT_URL_ATTRS = frozenset({"href", "src"})

# Void elements: no children, so they are written closed. `img` is here for the
# same reason `a` is in the keep list — an illustration sitting inside a
# paragraph is part of the book, and deleting it because someone fixed a word in
# the caption beside it is not a formatting choice, it is a missing picture.
_EDIT_VOID_KEEP = frozenset({"br", "img"})

# Schemes an `href` may name. A `#fragment` or a relative path — the shape every
# footnote in every EPUB uses — carries no scheme and is always allowed.
_EDIT_HREF_SCHEMES = frozenset({"http", "https", "mailto"})
_EDIT_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*):")
_EDIT_HREF_NOISE_RE = re.compile(r"[\s\x00-\x1f\x7f]")

# Declared for the validation parse below only. An edit that legitimately
# carries `epub:type` came out of a chapter that declares the prefix, and
# `_build_wrap_str` re-supplies it from the real element at rebuild time — but
# the bare `<w>` used here would reject it as an undeclared prefix and send a
# perfectly good paragraph down the plain-text fallback.
_EDIT_VALIDATE_NS = ' xmlns:epub="http://www.idpf.org/2007/ops"'


def _safe_href(value: str) -> str | None:
    """The href if a book may carry it, None if it has to be dropped.

    `javascript:` is why this exists. The user pastes a corrected sentence from
    somewhere, the anchor comes with it, and the EPUB ships whatever it said.
    """
    v = value.strip()
    if not v:
        return None
    # Browsers ignore whitespace and control characters INSIDE a scheme, so
    # `java\nscript:alert(1)` still runs. The scheme is therefore matched against
    # a stripped probe, while the value itself is kept exactly as written.
    match = _EDIT_SCHEME_RE.match(_EDIT_HREF_NOISE_RE.sub("", v))
    if match:
        return v if match.group(1).lower() in _EDIT_HREF_SCHEMES else None
    return v


def _attr_escape(value: str) -> str:
    return (value.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _edit_attrs(tag: str, el) -> str:
    """The whitelisted attributes of one inline element, serialised."""
    allowed = _EDIT_ATTR_KEEP_BY_TAG.get(tag, _EDIT_ATTR_KEEP)
    out: list[str] = []
    for name, value in el.attrib.items():
        if not isinstance(name, str):
            continue
        key = name.lower()
        if key not in allowed:
            continue
        if key in _EDIT_URL_ATTRS:
            safe = _safe_href(str(value))
            if safe is None:
                logger.warning("edits: dropped a %s with an unusable scheme", key)
                continue
            value = safe
        out.append(f' {key}="{_attr_escape(str(value))}"')
    return "".join(out)


def normalise_edit_html(raw: str) -> str:
    """Turn what a browser's `contenteditable` produced into XHTML a chapter can
    actually hold.

    Three problems this solves, all of which would otherwise surface much later
    as a rejected edit at rebuild time:

      1. **HTML is not XHTML.** A contenteditable emits `<br>`, unclosed and
         perfectly legal in HTML; `_set_inner_html` parses XML and would reject
         the whole paragraph for it.
      2. **Paste carries the source's markup.** Copying a sentence from a web
         page brings classes, styles, ids and sometimes a `<script>`. An EPUB
         that ships those is at best dirty and at worst invalid.
      3. **Entities.** `&nbsp;` is undefined in XML; it becomes the character.

    Attributes are filtered against `_EDIT_ATTR_KEEP`, not dropped wholesale.
    Dropping them all is safer to reason about and was what this did first, but
    it is not safe in the sense that matters: the paragraph being normalised is
    mostly the BOOK's own markup, not the user's typing, so a blanket drop
    deleted footnote anchors, link targets and `epub:type` from any paragraph
    someone corrected a word in.
    """
    import lxml.html
    from lxml import etree

    if not raw or not raw.strip():
        return ""
    try:
        frag = lxml.html.fragment_fromstring(raw, create_parent="div")
    except Exception:  # noqa: BLE001 — unparseable even by the lenient parser
        logger.warning("edits: could not parse edited HTML — keeping it as text")
        from html import escape
        return escape(raw)

    def walk(el) -> str:
        out: list[str] = []
        if el.text:
            out.append(_xml_escape(el.text))
        for child in el:
            # Comments and processing instructions carry their body in `.text`,
            # so walking them the way an element is walked PROMOTES that body
            # into the paragraph's visible prose. Measured over the library: 273
            # blocks, every one of them a block the pipeline had stamped
            # `<!-- EPYX-UNTRANSLATED-n -->`. Correcting such a paragraph by hand
            # is exactly what a person does, and it would have printed
            # "EPYX-UNTRANSLATED-36" into the finished book.
            if not isinstance(child.tag, str):
                if child.tail:
                    out.append(_xml_escape(child.tail))
                continue
            tag = child.tag.lower()
            if tag in _EDIT_DROP_SUBTREE:
                if child.tail:
                    out.append(_xml_escape(child.tail))
                continue
            if tag in _EDIT_VOID_KEEP:
                out.append(f"<{tag}{_edit_attrs(tag, child)}/>")
            elif tag in _EDIT_INLINE_KEEP:
                out.append(f"<{tag}{_edit_attrs(tag, child)}>{walk(child)}</{tag}>")
            else:
                out.append(walk(child))
            if child.tail:
                out.append(_xml_escape(child.tail))
        return "".join(out)

    cleaned = walk(frag)
    # Prove it: anything that will not parse as XML now would be rejected at
    # rebuild time instead, long after the user stopped looking at it.
    try:
        etree.fromstring(f"<w{_EDIT_VALIDATE_NS}>{cleaned}</w>")
    except etree.XMLSyntaxError:
        logger.warning("edits: normalised HTML still will not parse — falling "
                       "back to plain text")
        from html import escape
        return escape("".join(frag.itertext()))
    return cleaned


def _xml_escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def edits_path(paths: BookPaths, pass_kind: str, sid: str) -> Path:
    return paths.edits(pass_kind) / f"{sid}.json"


def load_chapter_edits(paths: BookPaths, pass_kind: str, sid: str) -> ChapterEdits | None:
    """Read one chapter's overlay, or None when there is none.

    A malformed overlay is treated as absent rather than as an error: the user's
    translation is still on disk and intact, and refusing to build the book
    because a side-car file went bad would be the wrong trade."""
    p = edits_path(paths, pass_kind, sid)
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("edits: unreadable overlay %s (%s) — ignoring", p, exc)
        return None
    if not isinstance(raw, dict) or raw.get("schema") != _EDIT_SCHEMA:
        logger.warning("edits: unknown overlay schema in %s — ignoring", p)
        return None
    blocks: dict[int, BlockEdit] = {}
    for key, val in (raw.get("blocks") or {}).items():
        try:
            idx = int(key)
            blocks[idx] = BlockEdit(
                index=idx,
                html=str(val["html"]),
                was=str(val.get("was") or ""),
                edited_at=val.get("edited_at"),
            )
        except (TypeError, ValueError, KeyError):
            logger.warning("edits: bad block entry %r in %s — ignoring", key, p)
    if not blocks:
        return None
    return ChapterEdits(chapter_id=str(raw.get("chapter_id") or ""), blocks=blocks)


def save_chapter_edits(
    paths: BookPaths, pass_kind: str, sid: str, chapter_id: str,
    blocks: dict[int, BlockEdit],
) -> None:
    """Persist (or delete) one chapter's overlay, atomically.

    An empty block map DELETES the file rather than writing `{"blocks": {}}` —
    "the user reverted everything" and "there is an overlay here" must not look
    the same to the rebuild or to the UI's edited-chapter markers.
    """
    p = edits_path(paths, pass_kind, sid)
    if not blocks:
        try:
            p.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("edits: could not remove %s (%s)", p, exc)
        return
    payload = {
        "schema": _EDIT_SCHEMA,
        "pass": pass_kind,
        "chapter_id": chapter_id,
        "blocks": {
            str(b.index): {"html": b.html, "was": b.was, "edited_at": b.edited_at}
            for b in blocks.values()
        },
    }
    write_text_atomic(p, json.dumps(payload, ensure_ascii=False, indent=2))


def count_edits(paths: BookPaths, pass_kind: str) -> tuple[int, int]:
    """(blocks edited, chapters touched) across the whole book."""
    d = paths.edits(pass_kind)
    if not d.is_dir():
        return 0, 0
    blocks = chapters = 0
    for p in sorted(d.glob("*.json")):
        ce = load_chapter_edits(paths, pass_kind, p.stem)
        if ce and ce.blocks:
            blocks += len(ce.blocks)
            chapters += 1
    return blocks, chapters


def clear_all_edits(paths: BookPaths, pass_kind: str) -> tuple[int, int]:
    """Remove every human edit for one pass. Returns what was removed.

    The counterpart to a book-wide replacement, and the reason it exists: undoing
    one chapter at a time is fine for a paragraph someone typed, and useless
    after a replacement that touched forty chapters. An action that wide needs an
    undo of the same width.

    Only ever deletes the OVERLAY. The machine's chapters were never written, so
    "undo everything" is a directory removal rather than a restore — there is
    nothing to put back.
    """
    directory = paths.edits(pass_kind)
    if not directory.is_dir():
        return 0, 0
    blocks, chapters = count_edits(paths, pass_kind)
    for p in sorted(directory.glob("*.json")):
        try:
            p.unlink()
        except OSError as exc:
            logger.warning("edits: could not remove %s (%s)", p, exc)
    try:
        directory.rmdir()
    except OSError:
        # Something else lives here, or it is already gone. Either way the
        # overlays are what mattered and they are removed.
        pass
    return blocks, chapters


def _clear_untranslated_marker(elem) -> None:
    """Un-stamp a block a person has now translated by hand.

    The pipeline marks a block it could not translate two ways
    (`_mark_untranslated`, app/translator.py): an `EPYX-UNTRANSLATED-n` comment
    INSIDE the block, and `data-epyx-untranslated` / `data-epyx-block-id`
    attributes ON it. Replacing the block's children takes the comment with them;
    the attributes sit on the element itself and survive.

    Left alone, a paragraph the user rescued personally keeps counting as a
    failure for the rest of the book's life — in the statistics, in the chapter
    grid, and in anything else that reads the marker. The block is translated
    now. It just was not a model that did it.
    """
    for attr in ("data-epyx-untranslated", "data-epyx-block-id"):
        if elem.get(attr) is not None:
            del elem.attrib[attr]


def apply_edits_to_chapter(
    xhtml: bytes, edits: ChapterEdits, *, chapter_label: str, report: EditReport,
) -> bytes:
    """Return the chapter with the human edits laid over it.

    Blocks are addressed by their index in the pipeline's OWN partition
    (`_find_paragraphs`, body only) — the same partition the export numbers its
    rows with, so an index means the same thing on both sides.

    Two guards, both of which REPORT rather than guess:

      * an index that no longer exists (the chapter was re-split, or the overlay
        predates a structural change) is counted as stale, never applied to
        whichever paragraph now sits at that position;
      * a block whose text has changed since the edit was made — a later polish
        rewrote it — is counted as stale. Applying it would silently undo the
        polish the user paid for, on a paragraph they never looked at again.

    A block whose replacement HTML will not parse leaves the original in place;
    `_set_inner_html` is the same validating writer the translate path uses.
    """
    from app.translator import _find_paragraphs, _parse_xhtml, _set_inner_html
    from lxml import etree

    root = _parse_xhtml(xhtml)
    if root is None:
        logger.warning("edits: %s does not parse — leaving it untouched", chapter_label)
        report.stale += len(edits.blocks)
        report.stale_detail.append(f"{chapter_label}: chapter did not parse")
        return xhtml

    # Same partition the save side anchors in (`_resolve_and_save_chapter`), and
    # for the same reason: a carry-verbatim block is a paragraph the reader can
    # see, point at and correct, and it ships in the book. The two must agree or
    # every edit after one is off by however many the other side subtracted.
    blocks = [b for b in _find_paragraphs(root, include_verbatim=True)
              if not b.xpath("ancestor::*[local-name()='head']")]
    touched = 0
    for idx in sorted(edits.blocks):
        edit = edits.blocks[idx]
        if idx < 0 or idx >= len(blocks):
            report.stale += 1
            report.stale_detail.append(
                f"{chapter_label} ¶{idx}: no longer exists "
                f"({len(blocks)} paragraphs now)")
            continue
        elem = blocks[idx]
        current = "".join(elem.itertext()).strip()
        if edit.was and current != edit.was:
            report.stale += 1
            report.stale_detail.append(
                f"{chapter_label} ¶{idx}: the text changed after the edit was made")
            continue
        if not _set_inner_html(elem, edit.html, chapter=chapter_label, block_id=idx):
            report.unparsable += 1
            report.stale_detail.append(
                f"{chapter_label} ¶{idx}: the edit was not well-formed")
            continue
        _clear_untranslated_marker(elem)
        report.applied += 1
        touched += 1

    if touched:
        report.chapters_touched += 1
        return etree.tostring(
            root, encoding="unicode", method="xml", pretty_print=False,
        ).encode("utf-8")
    return xhtml


# ── the table of contents, without paying for it twice ───────────────────────

def _log_harvest_read_failure(which: str, path: Path, exc: Exception) -> None:
    """Say which book lost its harvested titles, and why (D-637).

    The failure this reports used to be one line — `could not read a book (%s)`
    — with no book named and no distinction between the two reads. That is how a
    book that harvests 0 titles against a corpus median of 22 stayed invisible:
    the delivered EPUB carried a manifest href climbing out of the OPF directory,
    ebooklib's literal lookup missed it, and the warning said nothing that could
    be matched to a book. Naming `which` matters more than it looks — a failed
    **source** read is the user's book being malformed, while a failed
    **delivered** read is Libyx unable to read back what Libyx just wrote, and
    only the second is our defect.

    Deliberately not raised. A harvest failure costs a re-translation of the
    table of contents, not the book; aborting the rebuild over it would trade a
    cheap loss for an expensive one. The defect was the silence.

    Redacted per D-610: the path and the exception message both go through
    `redact_paths`, because this line is meant to survive into a bug report and
    an ebooklib error carries the path it could not find.
    """
    logger.warning(
        "toc harvest: could not read the %s EPUB %s (%s: %s) — this book keeps "
        "no harvested TOC titles, so a rebuild will re-translate them",
        which, redact_paths(str(path)), type(exc).__name__,
        redact_paths(str(exc))[:200],
    )


def harvest_toc_titles(
    paths: BookPaths, delivered_epub: Path, target_language: str,
) -> int:
    """Seed `toc_titles.json` from an EPUB this book already produced.

    `translate_book_toc` serves a fully-cached TOC without an LLM call, but the
    cache only landed in August 2026 — 65 of the 74 translated books in the
    reference library predate it. Without this, rebuilding one of those books
    would either ship a source-language table of contents or send a paid request
    behind a button the user has every reason to think is free.

    The titles are matched by POSITION in the two TOC trees, which is sound for
    the case that matters: the delivered EPUB was built from this very source, by
    a pass that translates titles in place and never adds or removes entries. A
    tree of a different shape is refused outright rather than mapped by guesswork.

    Returns how many titles were learned; 0 means nothing was written.
    """
    from app.translator import _collect_toc_items

    if not delivered_epub.exists():
        return 0
    try:
        src_book = safe_read_epub(paths.source)
    except Exception as exc:  # noqa: BLE001 — a bad EPUB is "no titles", not a crash
        _log_harvest_read_failure("source", paths.source, exc)
        return 0
    try:
        out_book = safe_read_epub(delivered_epub)
    except Exception as exc:  # noqa: BLE001 — same: no titles, not a crash
        _log_harvest_read_failure("delivered", delivered_epub, exc)
        return 0

    src_items = _collect_toc_items(src_book.toc)
    out_items = _collect_toc_items(out_book.toc)
    if not src_items or len(src_items) != len(out_items):
        logger.info(
            "toc harvest: tree shapes differ (source=%d, delivered=%d) — skipping",
            len(src_items), len(out_items),
        )
        return 0

    titles: dict[str, str] = {}
    for s_obj, o_obj in zip(src_items, out_items):
        s_title = (s_obj.title or "").strip()
        o_title = (o_obj.title or "").strip()
        if s_title and o_title:
            titles[s_title] = o_title
    if not titles:
        return 0

    existing: dict[str, str] = {}
    if paths.toc_titles.exists():
        try:
            prior = json.loads(paths.toc_titles.read_text(encoding="utf-8"))
            if prior.get("target_language") == target_language:
                existing = dict(prior.get("titles") or {})
        except (OSError, json.JSONDecodeError):
            existing = {}
    # What is already cached was PAID for against this exact language; a harvest
    # is inference from a file on disk. The cache wins where the two overlap.
    merged = {**titles, **existing}
    write_text_atomic(
        paths.toc_titles,
        json.dumps({"target_language": target_language, "titles": merged},
                   ensure_ascii=False, indent=2),
    )
    return len(titles)


def _apply_cached_toc(book, paths: BookPaths, target_language: str) -> tuple[int, int]:
    """Apply the cached TOC titles in place. Never calls an LLM.

    Returns (applied, total). A title with no cache entry keeps its source-language
    text, which is exactly what the paid pass does when the model returns nothing
    for it.
    """
    from app.translator import _collect_toc_items, _fix_toc_titles_from_nav, _load_toc_cache

    _fix_toc_titles_from_nav(book)
    items = _collect_toc_items(book.toc)
    if not items:
        return 0, 0
    cached = _load_toc_cache(paths.toc_titles, target_language)
    if not cached:
        return 0, len(items)
    applied = 0
    for obj in items:
        new_title = (cached.get((obj.title or "").strip()) or "").strip()
        if new_title:
            obj.title = new_title
            applied += 1
    return applied, len(items)


# ── the rebuild itself ───────────────────────────────────────────────────────

@dataclass
class RebuildResult:
    output_path: Path
    pass_kind: str
    chapters_written: int = 0
    chapters_missing: int = 0
    toc_applied: int = 0
    toc_total: int = 0
    colophon: bool = False
    afterword: bool = False
    edits: EditReport = field(default_factory=EditReport)


def _load_summary(path: Path) -> dict[str, Any] | None:
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _stamp_human_edits(
    translate_stats: dict[str, Any] | None,
    polish_stats: dict[str, Any] | None,
    *,
    applied: int,
    chapters: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Record the human's contribution where the colophon will actually read it.

    The colophon lists every model that touched the book; once a person has
    rewritten paragraphs in it, listing only the models is incomplete rather
    than false.

    The stamp has to land on the dict `_render_summary_section` treats as
    canonical, and its precedence is `translate_stats or polish_stats` — the
    translation's record wins even on a polished book, because polish runs on
    translate's output and the chapter counts live there. Stamping the other one
    put the row somewhere nothing reads it, which is exactly the bug this
    function exists to make untestable-by-inspection no longer.

    Copies rather than mutates: the summary JSON on disk keeps recording what
    the RUN did, which is a different question and must stay answerable.

    Counted from what was APPLIED, never from what the overlay holds — a stale
    edit did not reach the page and must not be claimed on it.
    """
    if not applied:
        return translate_stats, polish_stats
    if translate_stats:
        stamped = dict(translate_stats)
        stamped["human_edits"] = applied
        stamped["human_edit_chapters"] = chapters
        return stamped, polish_stats
    if polish_stats:
        stamped = dict(polish_stats)
        stamped["human_edits"] = applied
        stamped["human_edit_chapters"] = chapters
        return translate_stats, stamped
    return translate_stats, polish_stats


def rebuild_output_epub(
    paths: BookPaths,
    *,
    pass_kind: str,
    output_path: Path,
    target_language: str,
    bilingual_mode: bool = False,
    bilingual_order: str = "translation_first",
    apply_edits: bool = True,
    include_colophon: bool | None = None,
) -> RebuildResult:
    """Build the output EPUB again from disk, optionally with human edits laid on.

    `pass_kind` selects which chapter directory is authoritative — `chapters/`
    for a translation, `polish_chapters/` for a polished book. It is the same
    choice the export's pairing makes, and for the same reason: on a polished
    book it is the polished text that ships, so an edit to the draft would never
    reach the reader.

    `include_colophon` defaults to whatever the run itself recorded, so a rebuild
    reproduces the book the user actually has rather than imposing a new policy
    on it.
    """
    if pass_kind not in (PASS_TRANSLATE, PASS_POLISH):
        raise ValueError(f"unknown pass_kind: {pass_kind}")

    from app.jobs import (
        _post_normalize_finalise,
        _try_inject_analysis_afterword,
        _try_inject_colophon,
        _try_normalize_asterisks,
    )

    chapters_dir = paths.chapters if pass_kind == PASS_TRANSLATE else paths.polish_chapters
    summary_path = (paths.production_summary if pass_kind == PASS_TRANSLATE
                    else paths.polish_summary)
    stats = _load_summary(summary_path)
    if include_colophon is None:
        include_colophon = bool((stats or {}).get("include_colophon"))

    result = RebuildResult(output_path=output_path, pass_kind=pass_kind)

    book = safe_read_epub(paths.source)
    if bilingual_mode and not book.get_item_with_href("libyx-bilingual.css"):
        book.add_item(make_bilingual_css_item())

    for item in documents(book):
        sid = safe_id(item.get_id())
        saved = chapters_dir / f"{sid}.xhtml"
        if not saved.exists():
            result.chapters_missing += 1
            continue
        content = saved.read_bytes()

        if apply_edits:
            overlay = load_chapter_edits(paths, pass_kind, sid)
            if overlay and overlay.blocks:
                content = apply_edits_to_chapter(
                    content, overlay, chapter_label=item.get_name() or sid,
                    report=result.edits,
                )

        if bilingual_mode:
            content = apply_bilingual_expansion(
                item.get_content(), content, order=bilingual_order,
                css_href=css_href_for_chapter(item.get_name()),
            )
        item.set_content(content)
        result.chapters_written += 1

    # TOC from the cache only — see the module docstring. Deliberately before the
    # colophon, matching the polish path's own ordering (F12c): the colophon's own
    # TOC entry is already written in the target language and must not be
    # re-translated on top of itself.
    result.toc_applied, result.toc_total = _apply_cached_toc(
        book, paths, target_language)

    translate_stats = _load_summary(paths.production_summary)
    polish_stats = _load_summary(paths.polish_summary) if pass_kind == PASS_POLISH else None

    translate_stats, polish_stats = _stamp_human_edits(
        translate_stats, polish_stats,
        applied=result.edits.applied, chapters=result.edits.chapters_touched)

    if include_colophon:
        # What happened, not what was asked for (D-657). This recorded `True`
        # whenever a colophon was *requested*, so a rebuild whose injection
        # failed reported one it had not written — which is exactly how the
        # replacement's missing `add_item` stayed invisible for four batches.
        result.colophon = _try_inject_colophon(
            book, paths=paths, target_language=target_language,
            translate_stats=translate_stats, polish_stats=polish_stats,
        )

    critic_results = _load_critic_results(paths, book)
    if critic_results:
        doc_items = [(it.get_id(), it.get_name(), b"")
                     for it in documents(book)]
        _try_inject_analysis_afterword(
            book, doc_items=doc_items, critic_results=critic_results,
            target_language=target_language,
        )
        result.afterword = True

    epub_safe_write(book, output_path, target_language=target_language)
    reinject_heads_in_output_epub(
        output_path, paths.source,
        extra_css_hrefs=["libyx-bilingual.css"] if bilingual_mode else [],
    )
    norm_result = _try_normalize_asterisks(
        original_path=paths.source, output_path=output_path)
    _post_normalize_finalise(
        paths=paths, output_path=output_path, target_language=target_language,
        translate_stats=translate_stats, polish_stats=polish_stats,
        norm_result=norm_result, bilingual_mode=bilingual_mode,
        # Both summaries are loaded off disk here, so the default derivation
        # would call a translate rebuild "polish" on any book that had also been
        # polished. This path knows which pass it just wrote.
        pass_kind=pass_kind,
    )
    return result


def _load_critic_results(paths: BookPaths, book) -> dict[str, Any]:
    """The critic verdicts this book already has on disk, keyed by safe id.

    Best-effort in both directions: no verdicts means no afterword, which is
    exactly what a run with the review switched off produced.
    """
    try:
        from app.critic import load_persisted_critic
    except Exception:  # noqa: BLE001 — no critic module, no afterword
        return {}
    out: dict[str, Any] = {}
    for item in documents(book):
        sid = safe_id(item.get_id())
        try:
            verdict = load_persisted_critic(paths, sid)
        except Exception:  # noqa: BLE001 — one bad file must not sink the build
            verdict = None
        if verdict is not None:
            out[sid] = verdict
    return out
