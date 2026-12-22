import hashlib
import logging
import os
import posixpath
import re
import sys
import tempfile
import unicodedata
import zipfile
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Collection
from urllib.parse import quote, unquote

from app.epub_backend import (
    BackendError, Book, Resource, TocHeading, TocLeaf, documents,
    from_backend, images, is_nav, is_ncx, navigation_is_empty, new_ncx,
    ncname_safe, read_book, stylesheets, write_book,
)

from lxml import etree

logger = logging.getLogger(__name__)


_EPUB_NS = "http://www.idpf.org/2007/ops"
_XHTML_NS = "http://www.w3.org/1999/xhtml"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_OPF_NS = "http://www.idpf.org/2007/opf"

# Translator-row identity. Single fixed string regardless of which LLM
# actually performed the translation — model identity belongs in the
# colophon page, not in OPF metadata. Idempotency of
# `apply_translation_metadata` relies on this exact value matching to
# detect a previously-added row.
_TRANSLATOR_NAME = "Libyx EPUB Translator"
_TRANSLATOR_ROLE = "trl"

# EPUB2 OPF `<guide>` `type` values, mapped to the EPUB3 epub:type tokens
# `chapter_is_non_translatable` already understands. EPUB2 used a smaller,
# less-standardized vocabulary in `<reference type="...">`; EPUB3 replaced
# the guide with `<nav epub:type="landmarks">` and a richer SSV vocabulary.
# Mapping here covers the common publisher conventions seen in the
# scan-of-999-epubs survey (see Fix D backlog item).
#
# Unmapped types (returned as None below) fall into three buckets:
#   1. `other.*` — OPF 2.0.1 explicitly allows custom types prefixed with
#      "other."; semantically opaque, ignored.
#   2. Kindle-specific extras (thumbimagestandard, coverimagestandard) —
#      not in any public EPUB spec.
#   3. Anything else — logged as a warning the first time we see it, then
#      ignored.
_GUIDE_TYPE_TO_LANDMARK_TYPE: dict[str, str] = {
    # Body-matter aliases
    "text":             "bodymatter",
    "start":            "bodymatter",

    # Mechanical metadata pages
    "cover":            "cover",
    "toc":              "toc",
    "title-page":       "titlepage",
    "copyright-page":   "copyright-page",
    "copyright":        "copyright-page",
    "index":            "index",
    "bibliography":     "bibliography",
    "glossary":         "glossary",

    # Front-/back-matter prose (translatable)
    "acknowledgements": "acknowledgments",  # UK spelling normalised to US
    "acknowledgments":  "acknowledgments",
    "dedication":       "dedication",
    "foreword":         "foreword",
    "preface":          "preface",
    "epigraph":         "epigraph",

    # Lists / notes
    "loi":              "loi",
    "lot":              "lot",
    "notes":            "notes",
}

# Kindle-specific guide types and OPF 2.0.1 "other.*" namespace are
# recognised explicitly so the unknown-type warning fires only for
# values we genuinely don't know how to interpret.
_GUIDE_TYPES_IGNORED: frozenset[str] = frozenset({
    "thumbimagestandard",
    "coverimagestandard",
})

# Track unknown guide-type values we've already warned about so a
# 600-page index doesn't produce 600 identical warnings. Module-level
# set is fine — process-wide dedup is exactly what we want.
_warned_unknown_guide_types: set[str] = set()

# EPUB 3 Structural Semantics Vocabulary values that should pass through
# untranslated. Source: https://www.w3.org/TR/epub-ssv-11/
#   - Indexes point at source-language page references; translating breaks
#     them.
#   - Notes (foot/end/rear) are conventionally kept in the source language
#     in published translations.
#   - Bibliography / works-cited entries are language-neutral citations.
#   - Copyright / imprint / page-list / landmarks are mechanical metadata.
#   - Cover / title / half-title / series-page / lists-of-illustrations|
#     tables: trivially small or pure metadata — safe defaults.
# `glossary` is intentionally NOT included — some readers want translated
# glossaries; revisit if a publisher requests the change.
# `backmatter` / `frontmatter` / `bodymatter` are coarse buckets that
# may CONTAIN translatable prose (e.g. acknowledgments live in
# backmatter). They are NOT in this set; backmatter has special-case
# handling in `chapter_is_non_translatable` when seen via landmarks
# (skip + ambiguous-flag in reason for caller-side warning).
NON_TRANSLATABLE_EPUB_TYPES: frozenset[str] = frozenset({
    "index",
    "rearnotes",
    "endnotes",
    "footnotes",
    "bibliography",
    "copyright-page",
    "afterword",      # Libyx analysis afterword (translation_notes.py)
    "toc",
    "landmarks",
    "page-list",
    "cover",
    "halftitlepage",
    "titlepage",
    "seriespage",
    "loi",
    "lot",
})

# Boilerplate epub:type values skipped when skip_boilerplate=True (the user
# default). Kept separate from NON_TRANSLATABLE_EPUB_TYPES because they are
# opt-out rather than always-skip — a user may deliberately want acknowledgments
# or contributors translated.
_BOILERPLATE_EPUB_TYPES: frozenset[str] = frozenset({
    "acknowledgments",
    "acknowledgements",
})

# TOC titles that identify front/back matter rarely worth translating.
# Exact match after strip+lowercase — no substring — to avoid false positives
# like "About the Author's Craft" (a real chapter).
_BOILERPLATE_TITLE_STEMS: frozenset[str] = frozenset({
    "acknowledgments",
    "acknowledgements",
    "about the author",
    "about the authors",
    "about the writer",
    "contributors",
    "by the same author",
    "by the same authors",
    "praise",
    # Rights pages. `copyright-page` is already in NON_TRANSLATABLE_EPUB_TYPES,
    # but that route needs the publisher to have tagged the page — and when they
    # have not, nothing else looked. The result was a book's legal text being
    # machine-rewritten while the picker's own summary said it was skipping the
    # apparatus. Scanned over 1011 EPUBs / 45,579 documents: 386 hits on these
    # four stems, zero false positives (docs/CHOOSE_CHAPTERS_UX_INVESTIGATION.md
    # §7, scripts/scan_boilerplate_stems.py).
    "copyright",
    "copyright page",
    "copyright notice",
    "copyright information",
    # Publisher house ads. Same scan, same bar: 81 hits, zero false positives,
    # median 21-76 words — "Discover Your Next Great Read" cards and imprint
    # address blocks, never prose anyone bought the book for.
    "about the publisher",
    "discover more",
    "newsletter",
    "back ad",
    "an invitation from the publisher",
})

# TOC-title prefixes for the "{stem} {name}" pattern: real books title
# these "Also by K. Ashgrove", "Praise for <book>", "Other Books by
# <author>" — exact match misses all of them. A scan of 357 EPUBs found
# 74 distinct titles on these prefixes, every one a blurb / also-by page
# (zero false positives), and no realistic translatable chapter title
# begins with them. about-author stays exact-only — a prefix there would
# wrongly catch "About the Author's Craft".
_BOILERPLATE_TITLE_PREFIXES: tuple[str, ...] = (
    "praise for",
    "advance praise for",
    "acclaim for",
    "also by",
    "other books by",
)

# Filename substrings for publishers that omit epub:type + TOC title but use
# consistent file naming. Applied to the basename after Calibre-split exemption.
_BOILERPLATE_FILENAME_SUBSTRINGS: tuple[str, ...] = (
    "acknowledgment",
    "acknowledgement",
    "aboutauthor",
    "about_author",
    "about-author",
    "abouttheauthor",
    "about_the_author",
    "about-the-author",
    "also_by",
    "also-by",
    "alsoby",
    "praise_for",
    "praise-for",
    "praisefor",
    "_contributors",
    # See the stem list above for the scan. The filename route matters on its
    # own: the house-ad page in the report that started this (13 words,
    # "Explore book giveaways, sneak peeks, deals, and more") carries NO TOC
    # title and NO heading, so the filename is the only thing that identifies
    # it. 231 of the 546 affected pages are reachable this way.
    "copyright",
    "imprint",
    "signup",
    "newsletter",
    "backad",
    # HYPHENATED, and that is the whole point. Bare "discover" was scanned and
    # REJECTED: it matched inside ordinary words — "A_walk_in_the_pines_
    # rediscoveri_split_006.html" — taking 22 real chapters of 2,000-8,000
    # words with it, out of 41 hits whose median length was 2,161 words. The
    # hyphen is what makes it a publisher's filename rather than a word stem.
    "discover-page",
)


class EpubParseError(Exception):
    """Raised by safe_read_epub when ebooklib fails to open an EPUB.

    Wraps the original exception (preserved as __cause__) so callers get a
    single type to catch while retaining the underlying detail for logging.
    Attributes:
        path: filesystem path that was being opened.
        original: the original exception instance.
    """

    def __init__(self, path: Path | str, original: Exception) -> None:
        self.path = Path(path)
        self.original = original
        super().__init__(
            f"Failed to open EPUB '{self.path}': "
            f"{type(original).__name__}: {original}"
        )


class UnreachableProseError(Exception):
    """Raised at job preflight when chapters contain prose Libyx cannot see.

    The pipeline's translatable-block selector matches <p>, <h1>-<h6>,
    <li>, <blockquote>, <figcaption>, <title>, <td>/<th>, leaf <div>
    (text-divs with no block children — the common publisher-EPUB body
    format) and, since D-563, every stranded run of text between blocks —
    loose text in <section>/<body>, an item's own words above a nested list,
    a novel typeset in <pre> — which `app.stranded_runs` wraps in an inline
    span of its own. What is left outside is text the wrapper deliberately
    leaves alone: <svg>/<math>, and a <pre> that reads as a code listing
    rather than prose. A book whose body text sits there would translate to
    near-empty output. Detecting this at job start lets the user re-wrap or
    re-convert the source before retrying, rather than discovering data
    loss after the run.

    `chapters` is a list of (chapter_id, name, text_chars) tuples for the
    affected chapters in spine order.
    """

    def __init__(self, chapters: list[tuple[str, str, int]]) -> None:
        self.chapters = list(chapters)
        bullets = "\n".join(
            f"  - {name} ({chars} chars of prose, 0 translatable blocks)"
            for _cid, name, chars in self.chapters
        )
        super().__init__(
            f"{len(self.chapters)} chapter(s) contain prose Libyx cannot "
            f"translate. Libyx translates paragraphs, headings, list items, "
            f"blockquotes, table cells, text <div>s and any loose text "
            f"between them; these chapters keep their body text where it "
            f"does not look — in a <pre> that reads as code, or inside "
            f"<svg>/<math>:\n"
            f"{bullets}\n"
            f"\nWorkaround: open the source EPUB in Calibre and run "
            f"'Heuristic processing' (or a Transform HTML rule) to wrap the "
            f"prose in <p> tags, then retry."
        )


class EmptyBookError(Exception):
    """Raised at job preflight when the EPUB contains no document items.

    `safe_read_epub` succeeded but `documents(book)`
    returned an empty sequence — the OPF manifest has no XHTML/HTML entries.
    A translation job against this book would write a body-less EPUB with
    status=complete.
    """

    def __init__(self) -> None:
        super().__init__(
            "This EPUB contains no readable chapters (no document items in "
            "the OPF manifest). The file may be a stub, an image-only "
            "fixed-layout book, or built with non-standard media types. "
            "There is nothing to translate."
        )


class AllChaptersSkippedError(Exception):
    """Raised at job preflight when every chapter is classified non-translatable.

    `doc_items` is non-empty but the classifier tagged every chapter as
    cover, copyright-page, index, boilerplate, etc. Running the translation
    loop would produce an unmodified copy of the source EPUB with
    status=complete and zero translated text.
    """

    def __init__(self, total_chapters: int) -> None:
        self.total_chapters = total_chapters
        super().__init__(
            f"All {total_chapters} chapter(s) in this EPUB were classified "
            "as non-translatable (cover, copyright page, index, boilerplate, "
            "etc.). No translatable body text was found. If this is "
            "unexpected, try disabling 'Skip boilerplate sections' and retry."
        )


def safe_read_epub(
    path: Path | str,
    *,
    options: dict | None = None,
) -> Book:
    """Open an EPUB file, raising EpubParseError on any parse failure.

    Wraps the backend's `read_book` and catches the full range of exceptions
    it can raise (BackendError for bad-zip/missing-entry, AttributeError
    for malformed OPF XML, and any other implementation leak) and converts
    them to a single EpubParseError that callers — and job-level error
    handlers — can catch cleanly.

    The original exception is always available as __cause__ and in the
    .original attribute for structured logging.

    Also repairs a mis-declared NCX before handing the book back — see
    `_coerce_mislabeled_ncx` — drops the phantom spine entries an XML comment
    produces — see `_drop_phantom_spine_entries` — and gives back the
    identifier an empty `<dc:identifier/>` took away, see
    `_backfill_missing_uid`.
    """
    _opts = {"ignore_ncx": True}
    if options:
        _opts.update(options)
    try:
        book = read_book(path, ignore_ncx=_opts["ignore_ncx"])
    except Exception as exc:
        raise EpubParseError(path, exc) from exc
    _coerce_mislabeled_ncx(book, path)
    _drop_phantom_spine_entries(book, path)
    _backfill_missing_uid(book, path)
    return book


def _drop_phantom_spine_entries(book: Book, path: Path | str) -> None:
    """Remove spine entries that name no item — an XML comment inside
    `<spine>`, read as if it were an `<itemref>`.

    `_load_spine` builds the spine with
    `[(t.get('idref'), t.get('linear', 'yes')) for t in spine]`
    (`ebooklib/epub.py:1653`), iterating **every child node**. lxml yields
    comment nodes there too, and a comment has no `idref`, so each one becomes
    `(None, None)`.

    Harmless on the way in — nothing dereferences a None idref — and fatal on
    the way out: `_write_opf_spine` calls
    `etree.SubElement(spine, 'itemref', opts)` with `idref=None` and lxml
    raises `TypeError: Argument must be bytes or unicode, got 'NoneType'`.

    The shape of that failure is what makes it worth repairing rather than
    reporting. The book reads, registers, detects chapters and translates
    perfectly; it dies at the final write, after the whole run has been paid
    for. One book in 1 018 in the reference library carries such a comment
    (7 of them) — rare, and a total loss when it happens.

    Dropping the entry loses nothing: a comment is not a document, and the
    reading order of the real entries is unchanged.
    """
    spine = getattr(book, "spine", None)
    if not spine:
        return
    kept = [e for e in spine
            if isinstance(e, str) or (e and e[0] is not None)]
    dropped = len(spine) - len(kept)
    if dropped:
        book.spine = kept
        logger.info(
            "%s: dropped %d phantom spine entr%s (XML comment inside <spine>); "
            "%d real entries kept",
            path, dropped, "y" if dropped == 1 else "ies", len(kept),
        )


def _backfill_missing_uid(book: Book, path: Path | str) -> None:
    """Give the book an identifier its own file actually declares (D-639).

    `EpubBook.__init__` seeds `self.uid` with `str(uuid.uuid4())`
    (`ebooklib/epub.py:589`), and the reader overwrites it **only** when some
    `<dc:identifier>` carries the id that `<package unique-identifier>` names
    (`:1487-1488`). Three shapes escape that, and all three reach the delivered
    file through `dtb:uid` in the NCX (`:1258`):

    | shape | books | what it costs |
    |---|---:|---|
    | the element is present but **empty** — `<dc:identifier id="…"/>` — so `.text` is `None` | 1 | **the write raises.** `etree.SubElement(head, 'meta', {'content': None…})` gives `TypeError: Argument must be bytes or unicode, got 'NoneType'` |
    | the book declares **no identifier at all** | 1 | the constructor's UUID is written, **freshly generated on every read** |
    | it declares identifiers, but none has the id `unique-identifier` names | 1 | same: a new UUID in the delivered bytes every run |

    `[measured 2026-09-08 over all 1 003 books; 997 declare a usable one and 3
    fail to read at all]`

    The first shape is the same failure as `_drop_phantom_spine_entries`: the
    book reads, registers, detects chapters and translates perfectly, and dies
    at the final write after the whole run has been paid for. The other two are
    worse in a quieter way — nothing fails, and two runs of the same book
    produce different bytes. A `dtb:uid` minted per run is one of the three
    determinism bugs this project has had (`4627030b`), and it went unseen here
    because neither book was in a 249-book sample.

    **The predicate is one line and covers all three:** `book.uid` is
    trustworthy iff it is a non-blank string that appears among the values the
    book itself declared. Anything else was invented by the constructor.

    **The replacement is derived from the book, never minted.** Three sources,
    in order:

      1. any `<dc:identifier>` in the same book that does carry a value — this
         is what the third shape lands on, and it is the book's real identity;
      2. the `unique-identifier` attribute itself. For the first shape that
         string is `isbn_<the ISBN>`: the book's identity spelled in the
         attribute instead of in the element. Excluded when it is ebooklib's
         default `'id'`, which would hand two different books the same one;
      3. `urn:libyx:` plus a digest of the manifest's file names and the title
         — stable across runs of the same file, distinct between books. This is
         what the second shape lands on, because it declares nothing at all.

    The value is written back into the empty entry rather than through
    `set_identifier`: that calls `set_unique_metadata`, which replaces the whole
    identifier list with one row and would silently drop a book's other
    identifiers.
    """
    uid = getattr(book, "uid", None)
    try:
        entries = list(book.get_metadata("DC", "identifier") or [])
    except Exception:  # noqa: BLE001 — a book with no metadata is still a book
        entries = []
    declared = {v.strip() for v, _o in entries
                if isinstance(v, str) and v.strip()}
    if isinstance(uid, str) and uid.strip() and uid.strip() in declared:
        return

    wanted_id = (getattr(book, "IDENTIFIER_ID", "") or "").strip()
    new_uid = next(iter(sorted(declared)), "")
    if not new_uid and wanted_id and wanted_id != "id":
        new_uid = wanted_id
    if not new_uid:
        names = sorted(i.get_name() or "" for i in book.get_items())
        title = (book.get_metadata("DC", "title") or [("", None)])[0][0] or ""
        digest = hashlib.sha256(
            ("\n".join(names) + "\x00" + str(title)).encode("utf-8")).hexdigest()
        new_uid = f"urn:libyx:{digest[:32]}"

    book.uid = new_uid
    # Repair the entry that should have carried it; leave every other
    # identifier alone. A book with no identifier row gains one, so the written
    # OPF declares what its `unique-identifier` points at.
    ns_key = next((k for k in getattr(book, "metadata", {})
                   if (book.metadata[k] or {}).get("identifier")), None)
    if ns_key is None:
        book.add_metadata("DC", "identifier", new_uid,
                          {"id": wanted_id or book.IDENTIFIER_ID})
    else:
        rows = book.metadata[ns_key]["identifier"]
        patched = False
        for i, (value, others) in enumerate(rows):
            if (others or {}).get("id") == wanted_id and not (
                    isinstance(value, str) and value.strip()):
                rows[i] = (new_uid, others)
                patched = True
        if not patched:
            rows.append((new_uid, {"id": wanted_id or book.IDENTIFIER_ID}))
        book.metadata[ns_key]["identifier"] = rows
    logger.info(
        "%s: no <dc:identifier> carried the id %r that <package "
        "unique-identifier> names, so the book's identifier was ebooklib's "
        "per-read UUID — backfilled from the book itself",
        path, wanted_id,
    )


def _coerce_mislabeled_ncx(book: Book, path: Path | str) -> None:
    """Promote a raw `.ncx` manifest item to `EpubNcx` (C3).

    ebooklib decides what an item *is* purely from the OPF's declared media
    type (`ebooklib/epub.py`: `if media_type == 'application/x-dtbncx+xml'`).
    Publishers get this wrong — one book in the reference library declares
    its NCX as `text/xml` — and the consequence is silent and total: the
    item loads as a plain `EpubItem`, and `write_epub` then copies the
    SOURCE bytes verbatim instead of regenerating the NCX from `book.toc`.
    Every mutation of `book.toc` is discarded, including the colophon's
    entry and the whole of `translate_book_toc`'s *paid* output, so the book
    ships with a table of contents still in the source language.

    Matching is by `.ncx` extension rather than media type — the media type
    is the field already known to be untrustworthy here. A book that already
    has a real `EpubNcx` is left alone: promoting a second `.ncx` would make
    `_write_items` regenerate two tables of contents.

    Best-effort. A failure here must not stop a book from opening, so
    anything unexpected is logged and the book returned as ebooklib built it.
    """
    try:
        ncx_like = [
            item for item in book.get_items()
            if str(getattr(item, "file_name", "")).lower().endswith(".ncx")
        ]
        if not ncx_like or any(is_ncx(i) for i in ncx_like):
            return

        stray = ncx_like[0]
        promoted = new_ncx(
            uid=getattr(stray, "id", None) or "ncx",
            file_name=stray.file_name,
        )
        promoted.content = stray.content
        book.items = [promoted if i is stray else i for i in book.items]
        logger.info(
            "%s declares its NCX as %r rather than application/x-dtbncx+xml — "
            "promoted to EpubNcx so the table of contents is regenerated on "
            "write (without this, TOC edits are silently discarded)",
            path, getattr(stray, "media_type", "?"),
        )
    except Exception as exc:
        logger.warning(
            "Could not normalise the NCX item of %s (%s) — continuing with "
            "the book as read", path, exc,
        )


def _resolve_href_to_chapter_id(book: Book, href: str) -> str | None:
    """Resolve a landmark / guide href to its manifest chapter id.

    Strips any fragment, then matches the href path against every
    `item.file_name` of the book's ITEM_DOCUMENTs. Real-world publishers
    use mixed conventions — landmarks-href "html/ch30.xhtml" while
    item.file_name is "OEBPS/html/ch30.xhtml", or vice versa — so the
    match accepts a suffix in either direction, but ONLY at a path
    boundary: "front-cover.xhtml" must not match href "cover.xhtml"
    (H15 — unanchored matching could bind a cover/toc landmark to a body
    chapter, silently classifying it non-translatable). Exact matches
    always win over suffix matches.

    Matching is case-insensitive to handle publishers that mix cases
    (e.g. landmark href "cover" vs manifest file_name "Cover.xhtml").
    When multiple items suffix-match (e.g. "OEBPS/ch1.xhtml" and
    "extras/ch1.xhtml" for href "ch1.xhtml"), the item with the longest
    file_name wins, giving deterministic results independent of
    ebooklib's iteration order.
    """
    if not href:
        return None
    path = href.split("#", 1)[0]
    if not path:
        return None
    path_lower = path.lower()

    exact: list[tuple[int, Resource]] = []
    suffix: list[tuple[int, Resource]] = []
    for item in documents(book):
        fn_lower = (item.file_name or "").lower()
        if not fn_lower:
            continue
        if fn_lower == path_lower:
            exact.append((len(item.file_name), item))
        elif (
            fn_lower.endswith("/" + path_lower)
            or path_lower.endswith("/" + fn_lower)
        ):
            suffix.append((len(item.file_name), item))

    candidates = exact or suffix
    if not candidates:
        return None

    # Longest file_name wins among same-tier candidates — stable
    # regardless of ebooklib's manifest iteration order.
    candidates.sort(key=lambda c: -c[0])
    return candidates[0][1].get_id()


def _read_opf_guide(book: Book) -> dict[str, str]:
    """EPUB 2 fallback for `read_nav_landmarks`.

    EPUB 2 books typically don't ship a `<nav epub:type="landmarks">`,
    but ~99% of them do ship `<guide>` in the OPF — same purpose, older
    name. ebooklib parses the guide automatically and exposes it as
    `book.guide`, a list of dicts with `type` / `href` / `title`.

    Returns the same shape as `read_nav_landmarks`: dict[chapter_id,
    landmark-type-token]. Type values are mapped from EPUB 2 guide
    vocabulary to the EPUB 3 SSV-equivalent token via
    `_GUIDE_TYPE_TO_LANDMARK_TYPE` so downstream consumers
    (`chapter_is_non_translatable`) can treat both sources uniformly.

    Unknown / kindle-specific / `other.*` types are silently dropped.
    Each genuinely-unknown type produces one warning per process via
    `_warned_unknown_guide_types` so a 600-entry guide doesn't emit 600
    duplicate warnings.
    """
    out: dict[str, str] = {}
    guide = getattr(book, "guide", None) or []
    for entry in guide:
        if not isinstance(entry, dict):
            continue
        gtype_raw = (entry.get("type") or "").strip()
        href = (entry.get("href") or "").strip()
        if not gtype_raw or not href:
            continue
        gtype = gtype_raw.lower()

        if gtype.startswith("other."):
            # OPF 2.0.1 publisher-specific extension — semantically opaque.
            continue
        if gtype in _GUIDE_TYPES_IGNORED:
            # Kindle-specific extras — not in any public EPUB spec.
            continue
        landmark_type = _GUIDE_TYPE_TO_LANDMARK_TYPE.get(gtype)
        if landmark_type is None:
            if gtype not in _warned_unknown_guide_types:
                _warned_unknown_guide_types.add(gtype)
                logger.warning(
                    "Unknown <guide> type=%r — dropping. (One warning per "
                    "type per process.)",
                    gtype_raw,
                )
            continue

        chapter_id = _resolve_href_to_chapter_id(book, href)
        if chapter_id is not None:
            # First occurrence wins — guide entries shouldn't duplicate,
            # but defend against publisher quirks.
            out.setdefault(chapter_id, landmark_type)
    return out


def read_nav_landmarks(book: Book) -> dict[str, str]:
    """Return a dict mapping chapter id → landmark-type token, sourced
    from EPUB 3 `<nav epub:type="landmarks">` if present, else from the
    EPUB 2 OPF `<guide>` element as fallback.

    EPUB 3 publishers commonly put semantic classification ONLY in the
    nav document's landmarks section, not directly on each chapter's
    `<body>`. EPUB 2 books don't have nav.xhtml at all but ~99% ship
    a `<guide>` in the OPF with equivalent semantic markers. A scan of
    999 user-collection EPUBs found 16% with EPUB 3 landmarks and 82%
    with EPUB 2 guide — combined coverage 97.9%. `chapter_is_non_translatable`
    consults the per-chapter markup; this helper supplies the parallel
    publisher-classified view from whichever metadata source the book
    provides.

    Returns an EMPTY dict (graceful degradation) when:
      - The book has no nav document AND no `<guide>` (rare, ~2% of
        the survey)
      - The nav document has no `<nav epub:type="landmarks">` AND
        the OPF has no `<guide>`
      - Either source fails to parse
      - No href in either source can be resolved to a manifest item

    Caller behavior: empty dict means "fall through to existing
    body/section markup or default-translate" — same as if landmarks
    didn't classify a particular chapter.

    Source priority: EPUB 3 landmarks first (richer SSV vocabulary,
    explicit semantics), then EPUB 2 guide (mapped via
    `_GUIDE_TYPE_TO_LANDMARK_TYPE`). Both normalise to the same dict
    shape so downstream consumers don't care which source data came
    from.

    Note on key shape: returns chapter ids (matching `item.get_id()` /
    spine entries). Resolves hrefs back to ids by suffix-matching
    against `item.file_name` of every ITEM_DOCUMENT in the book — see
    `_resolve_href_to_chapter_id`.

    TODO: Lager 3 (filename heuristic) and Lager 4 (content heuristic
    for index detection via <a href> density) belong in a separate
    classification function called WHEN landmarks/guide-lookup returns
    no type for a chapter. Tracked in
    docs/SKIP_BACKMATTER_INVESTIGATION.md.
    """
    out: dict[str, str] = {}

    # Find the nav document. Three-step priority:
    #
    # 1. isinstance(EpubNav): ebooklib creates this subclass for any
    #    manifest item with properties="nav" in the OPF. This is the
    #    EPUB 3 spec-authoritative approach and avoids any content
    #    reading. Covers ~42% of EPUB 3 books in the user's library.
    #
    # 2. Filename heuristic: catches EPUB 3 books where ebooklib didn't
    #    create an EpubNav (shouldn't happen often, but defensive).
    #    Broadened to include toc.xhtml/toc.html in addition to nav.*
    #    because some publishers name their nav document "toc".
    #
    # 3. Content sniffing: last resort — reads every ITEM_DOCUMENT until
    #    one containing <nav epub:type="landmarks"> is found. O(n) zip
    #    decompressions; only triggered for edge-case EPUB 3 books that
    #    have non-standard nav filenames and no EpubNav in the manifest.
    nav_item = None
    for item in documents(book):
        if is_nav(item):
            nav_item = item
            break
    if nav_item is None:
        for item in documents(book):
            fn_lower = (item.file_name or "").lower()
            base = fn_lower.split("/")[-1]
            if base in ("nav.xhtml", "nav.html", "toc.xhtml", "toc.html"):
                nav_item = item
                break
    if nav_item is None:
        # Expensive fallback: peek at content for any doc that has the
        # landmarks <nav> tag. Only triggered on first call per book.
        for item in documents(book):
            content = item.get_content() or b""
            if b'epub:type="landmarks"' in content or b"epub:type='landmarks'" in content:
                nav_item = item
                break

    if nav_item is not None:
        nav_bytes = nav_item.get_content()
        if nav_bytes:
            try:
                parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
                root = etree.fromstring(nav_bytes, parser)
            except Exception:
                root = None

            if root is not None:
                # Find <nav epub:type="landmarks">. Match without
                # namespace strictness.
                landmarks_navs = [
                    nav for nav in root.xpath("//*[local-name()='nav']")
                    if "landmarks" in (nav.get(f"{{{_EPUB_NS}}}type") or "").split()
                ]
                if landmarks_navs:
                    landmarks = landmarks_navs[0]
                    # Parse <a epub:type="X" href="Y">…</a> entries.
                    for a in landmarks.xpath(".//*[local-name()='a']"):
                        a_type = (a.get(f"{{{_EPUB_NS}}}type") or "").strip()
                        href = (a.get("href") or "").strip()
                        if not a_type or not href:
                            continue
                        # epub:type may be a token list ("bodymatter chapter");
                        # take the first token (publisher convention is
                        # most-specific-first).
                        first_tok = a_type.split()[0]
                        chapter_id = _resolve_href_to_chapter_id(book, href)
                        if chapter_id is not None:
                            # First occurrence wins — landmarks rarely list
                            # the same href twice, but be defensive.
                            out.setdefault(chapter_id, first_tok)

    if out:
        return out

    # Fix D — EPUB 2 fallback. Landmarks reading produced nothing (no nav,
    # no landmarks-section, all hrefs unresolved); try the OPF `<guide>`.
    return _read_opf_guide(book)


_FILENAME_SUBSTRINGS: tuple[str, ...] = (
    "endnotes", "footnotes", "biblio", "feedbooks",
)
# "index" is NOT in the list above — it needs corroboration. See
# _INDEX_FILENAME_SUBSTRING / _body_looks_like_index below (E1).
# Separator-anchored abbreviations: require _X_ or _X. so that words
# containing the letters (e.g. "contents") never match.
# _nts_ / _nts. = Penguin Random House / Random House convention for notes.
_FILENAME_ANCHORED: tuple[str, ...] = ("_nts_", "_nts.")
# Exact stem matches — only when the whole basename (minus extension) IS the
# keyword. "notes" is excluded from _FILENAME_SUBSTRINGS because it would
# false-match "authors-notes.xhtml", "translators-notes.xhtml" etc. (prose
# that must be translated). A bare Notes.xhtml is virtually always an
# endnotes/references section (verified on 999-EPUB survey: 0 false positives).
_FILENAME_EXACT_STEMS: frozenset[str] = frozenset({"notes"})

# Calibre's HTML→EPUB pipeline auto-splits large source documents into
# "{stem}_split_NNN.html" parts (default threshold ~260 KB). When the input
# stem is "index" (Calibre's default name for the intermediate document
# produced by many of its input converters), the split parts inherit the
# "index" prefix and would otherwise false-match the index sakregister
# substring above — breaking every translation for affected books.
# The split pattern is distinctive enough to exempt outright; a sakregister
# file is virtually never large enough to be auto-split.
# The trailing [a-z]* is not cosmetic: Calibre appends a letter when it
# splits a part again ("index_split_001a.html", "…001b.html"). Quietness
# Speaks ships two such parts, and without the letter class they matched
# the index substring and shipped untranslated (E1 corpus scan).
_CALIBRE_SPLIT_RE = re.compile(r"_split_\d+[a-z]*\.x?html?$", re.IGNORECASE)

# --- E1: the "index" filename heuristic, corroborated -----------------------
#
# "index" used to sit in _FILENAME_SUBSTRINGS as a bare substring. It is a
# genuine back-of-book *sakregister* marker, but it collides head-on with the
# near-universal HTML→EPUB convention of naming the main content document
# "index.html" / "index.xhtml". A skip writes the chapter's source bytes
# verbatim and marks it done, so the collision either refuses a valid
# single-file book outright (AllChaptersSkippedError) or ships a chapter in
# the source language inside a "100 % complete" book.
#
# Measured on the 1003-EPUB corpus (scripts/measure_index_filename_skip.py):
# 2298 spine documents have "index" in the basename; 143 of them were skipped
# by *nothing but* this substring. **32 of those 143 were real prose — 1.56
# million characters across 23 books** shipping untranslated: whole M. Calder
# and Redmond novels whose spine documents are "index.html"/"index2.html",
# four Pratchell short stories, Silence Speaks' Calibre split parts. The
# other 111 were real indexes, so simply dropping the keyword would have
# started paying to translate all of them.
#
# Two independent signals separate the classes, either one sufficient. Both
# pull weight: 88 of the 111 indexes are caught by density, 23 by the word.
#
#   1. Hyperlink density — a hyperlinked index is almost all <a href>.
#      Measured range on the 88: 0.0335–0.1036 links per character. Measured
#      range on the 32 prose chapters: 0.0000–0.00001 (one book has a single
#      <a> in 122 kB). The threshold sits 1.7× below the lowest index and
#      three orders of magnitude above the highest prose.
#   2. Leading word — print-derived indexes carry no links at all ("Page
#      numbers listed correspond to the print edition of this book"), but
#      every one of the 23 opens with its own name, optionally after an A–Z
#      jump bar. No prose chapter in the corpus does.
#
# The rule is strictly narrower than the old substring: it can only ever
# translate something that used to skip, never the reverse. Verified by
# re-running the scan against this code — 32 verdicts flipped to translate,
# 0 to skip.
_INDEX_FILENAME_SUBSTRING = "index"
_INDEX_LINK_DENSITY_MIN = 0.02
_INDEX_LEADING_WORDS: frozenset[str] = frozenset({
    "index", "register", "sakregister", "personregister", "titelregister",
    "namnregister", "ortregister", "ämnesregister", "stichwortverzeichnis",
    "indice", "índice", "indeks", "hakemisto", "registro",
})
# Word tokens only: no digits, no underscores. Single letters are dropped so
# an "A B C D …" jump bar or a hanging drop-cap doesn't consume the budget.
_WORD_TOKEN_RE_EPUB = re.compile(r"[^\W\d_]+", re.UNICODE)


def _body_looks_like_index(body: etree._Element) -> bool:
    """Corroborate an `index`-named file as a real back-of-book index.

    Returns True only when the body carries independent evidence of being a
    sakregister; a bare `index.xhtml` full of prose returns False and is
    translated. See the _INDEX_FILENAME_SUBSTRING comment block for the
    corpus measurements behind both signals and their thresholds.
    """
    # Join on element boundaries, not by concatenation: itertext() runs
    # "<h1>Index</h1><p>Page numbers…" together into "IndexPage numbers…",
    # which hides the leading word in any minified EPUB.
    text = " ".join(t.strip() for t in body.itertext() if t and t.strip())
    if not text:
        return False

    # Signal 1 — hyperlink density (a linked index is mostly <a href>).
    hrefs = body.xpath(".//*[local-name()='a'][@href]")
    if len(hrefs) / len(text) >= _INDEX_LINK_DENSITY_MIN:
        return True

    # Signal 2 — the page names itself, within the first few word tokens so
    # that a leading "ABCDEFGHIJKLMNOPQRSTUVWXYZ" jump bar doesn't hide it.
    head_tokens = [
        t.lower() for t in _WORD_TOKEN_RE_EPUB.findall(text[:120]) if len(t) > 1
    ][:3]
    return any(t in _INDEX_LEADING_WORDS for t in head_tokens)

# D-096 — heading-based skip-override constants.
#
# Publishers occasionally mislabel prose chapters with epub:type values that
# belong to navigation/notes elements. Three confirmed failure modes from
# the 357-EPUB survey:
#   • Living Unbound: entire body labeled epub:type="toc"
#   • Art of Statistics Introduction: epub:type="footnotes"
#   • Science Frauds Epilogue: epub:type="rearnotes" (all body chapters)
#
# The heading is the decisive signal: genuine nav/notes documents carry
# navigation-flavoured headings ("Contents", "Notes") while mislabeled
# prose chapters carry prose headings ("Foreword", "Introduction", etc.).

# Headings that identify genuine TOC/navigation documents. A toc-labeled
# chapter is overridden to *translatable* when body > 10 K chars AND its
# first heading is NOT in this whitelist. Survey: all genuine TOC files
# carry one of these headings; all mislabeled prose files do not.
_TOC_NAV_HEADING_WHITELIST: frozenset[str] = frozenset({
    "",
    "contents",
    "table of contents",
    "navigation",
    "guide",
    "index",
})

# Prose-section headings that identify chapters mislabeled footnotes/rearnotes.
# Confirmed FP-free on the 357-EPUB survey (3 rescues, 0 wrong flips).
_PROSE_SECTION_HEADINGS: tuple[str, ...] = (
    "introduction",
    "foreword",
    "preface",
    "prologue",
    "epilogue",
    "afterword",
    "author's note",
    "authors' note",
)

# Heading prefixes for "A Note on Sources" sections that carry the PRH _nts_
# filename but are narrative prose, not citation lists. Confirmed on 3 _nts_
# files in the survey (Stray Men and two others); 0 wrong flips.
_SOURCE_NOTE_HEADING_PREFIXES: tuple[str, ...] = (
    "a note on the sources",
    "a note on sources",
    "note on the sources",
    "note on sources",
    "sources and notes",
)


def _local_tag_name(node) -> str:
    """Namespace-stripped local name of an lxml node.

    Returns "" for non-element nodes (comments, processing instructions)
    whose ``.tag`` is a callable rather than a string, and strips both the
    ``{namespace}`` prefix and any literal-colon prefix (e.g. "svg:svg"
    left behind by recover=True parsing of malformed namespace decls).
    etree.QName raises ValueError on both of those; this does not.
    """
    tag = node.tag
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        tag = tag.rsplit("}", 1)[-1]
    if ":" in tag:
        tag = tag.rsplit(":", 1)[-1]
    return tag


def _first_heading_text(body) -> str:
    """Lowercase stripped text of the first h1/h2/h3 in body, or ''."""
    for el in body.iter():
        if _local_tag_name(el) in ("h1", "h2", "h3"):
            return "".join(el.itertext()).strip().lower()
    return ""


def _toc_is_mislabeled(body) -> bool:
    """True when a toc-labeled chapter is almost certainly mislabeled.

    Condition: body text > 10 000 chars AND first heading not in the
    navigation whitelist. Genuine TOC documents are short and carry
    navigation headings; mislabeled prose chapters are long with prose
    headings.
    """
    text = " ".join("".join(body.itertext()).split())
    if len(text) <= 10_000:
        return False
    return _first_heading_text(body) not in _TOC_NAV_HEADING_WHITELIST


def _notes_type_is_mislabeled(body) -> bool:
    """True when a footnotes/rearnotes chapter has a prose section heading.

    Matches Introduction, Foreword, Preface, Prologue, Epilogue, Afterword,
    Author's Note. FP-free on the 357-EPUB survey.
    """
    h = _first_heading_text(body)
    return any(h.startswith(stem) for stem in _PROSE_SECTION_HEADINGS)


def _nts_filename_is_source_note(body) -> bool:
    """True when a _nts_-named chapter is a narrative 'Note on Sources'.

    The PRH/RH _nts_ convention covers both citation-list endnotes (skip)
    and discursive source-notes (translate). The heading distinguishes them.
    """
    h = _first_heading_text(body)
    return any(h.startswith(pfx) for pfx in _SOURCE_NOTE_HEADING_PREFIXES)


def chapter_is_non_translatable(
    xhtml_bytes: bytes,
    *,
    landmark_type: str | None = None,
    filename: str | None = None,
    toc_title: str | None = None,
    skip_boilerplate: bool = True,
) -> tuple[bool, str | None]:
    """Detect whether a chapter should be passed through verbatim instead
    of translated, based on epub:type markup and filename heuristics.

    Returns (skip, reason) where reason is the matched token or heuristic,
    or (False, None) if no skip-marker is found.

    Classification priority (highest first):

      1. **landmark_type** (caller-supplied, from `read_nav_landmarks`).
         Publisher's landmarks-section assignment for this specific
         chapter document. Most authoritative when present — covers
         books like Peepshow where ALL semantic markup lives in
         nav.xhtml landmarks and nothing on the per-chapter body.
         Checks both NON_TRANSLATABLE_EPUB_TYPES and (when
         skip_boilerplate=True) _BOILERPLATE_EPUB_TYPES.
         Special case: a `landmark_type == "backmatter"` is too coarse
         (could be acknowledgments-prose OR an "about-the-author"-blurb).
         Returns (True, "backmatter (ambiguous — see TODO)") so the
         caller can log a warning. Per a deliberate policy decision in
         the implementation prompt, we skip-by-default for landmarks-
         backmatter, but this is the place to revisit if a specific
         book proves to lose meaningful prose.
      2. **`<body epub:type="...">`** — direct on the body element.
         Less common but valid; some publishers put it here.
      3. **First `<section>` / `<nav>` / `<aside>` inside body** —
         where many publishers attach the specific semantic marker.
         Don't recurse past the first container: nested sections
         shouldn't override the parent's purpose.
      4. **Filename heuristic** — catches publishers (e.g. Penguin Random
         House) that omit epub:type entirely but use consistent naming.
         Safe full-word substrings (0% false-positive rate, 999 EPUBs):
         endnotes, footnotes, biblio. Separator-anchored: _nts_,
         _nts. (PRH/RH notes convention). Applied to the basename only.
         **index** is handled separately: the substring alone had a 36%
         false-positive rate on the 1003-EPUB corpus, so it now requires
         body corroboration — see `_body_looks_like_index` (E1).
      4b. **Boilerplate detection** (active when skip_boilerplate=True) —
         TOC title exact match against _BOILERPLATE_TITLE_STEMS, TOC title
         prefix match against _BOILERPLATE_TITLE_PREFIXES (the "{stem}
         {name}" pattern, e.g. "Also by K. Ashgrove"), and filename
         substring match against _BOILERPLATE_FILENAME_SUBSTRINGS. Catches
         acknowledgments, about-the-author, contributors, praise, and
         "also by" sections from publishers that don't use epub:type.

    A token list like `epub:type="bodymatter footnotes"` matches on the
    first token in NON_TRANSLATABLE_EPUB_TYPES — both attributes and
    space-separated multi-token values are common in real EPUBs.
    """
    # Layer 1: landmarks (highest priority — caller pre-resolved this).
    # toc/footnotes/rearnotes are deferred: parse first, apply heading
    # override below (D-096). All other non-translatable types return early.
    if landmark_type:
        if landmark_type in NON_TRANSLATABLE_EPUB_TYPES:
            if landmark_type not in ("toc", "footnotes", "rearnotes"):
                return True, landmark_type
            # else: fall through to parse + heading check
        elif skip_boilerplate and landmark_type in _BOILERPLATE_EPUB_TYPES:
            return True, landmark_type
        elif landmark_type == "backmatter":
            # Coarse type — could contain translatable prose. Default-skip
            # per current policy, but signal ambiguity so caller logs
            # warning. Specific sub-types (acknowledgments inside
            # backmatter) would have been classified by the publisher
            # with their own landmark; this only fires for raw
            # epub:type="backmatter" with no specifier.
            return True, "backmatter (ambiguous — TODO: more specific classification)"

    try:
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        root = etree.fromstring(xhtml_bytes, parser)
    except Exception:
        return False, None
    if root is None:
        return False, None

    # Find body element regardless of namespace.
    bodies = root.xpath("//*[local-name()='body']")
    if not bodies:
        return False, None
    body = bodies[0]

    # Layer 1 deferred: heading override for toc/footnotes/rearnotes landmarks
    # (D-096). Deferred from Layer 1 so the heading can be inspected.
    if landmark_type in ("toc", "footnotes", "rearnotes"):
        if landmark_type == "toc":
            if not _toc_is_mislabeled(body):
                return True, landmark_type
            # Mislabeled: fall through and translate.
        else:
            if not _notes_type_is_mislabeled(body):
                return True, landmark_type
            # Mislabeled: fall through and translate.

    # Layer 2: Body's own epub:type — direct hit (rare but valid).
    body_type = body.get(f"{{{_EPUB_NS}}}type") or ""
    for tok in body_type.split():
        if tok in NON_TRANSLATABLE_EPUB_TYPES:
            if tok == "toc" and _toc_is_mislabeled(body):
                continue
            if tok in ("footnotes", "rearnotes") and _notes_type_is_mislabeled(body):
                continue
            return True, tok
        if skip_boilerplate and tok in _BOILERPLATE_EPUB_TYPES:
            return True, tok

    # Layer 3: First section / nav / aside inside body — where most
    # publishers actually attach the specific semantic marker. Don't
    # recurse past the first container: nested sections shouldn't
    # override the parent's purpose.
    for child in body.iter():
        local = _local_tag_name(child)
        if local in ("section", "nav", "aside"):
            child_type = child.get(f"{{{_EPUB_NS}}}type") or ""
            for tok in child_type.split():
                if tok in NON_TRANSLATABLE_EPUB_TYPES:
                    if tok == "toc" and _toc_is_mislabeled(body):
                        continue
                    if tok in ("footnotes", "rearnotes") and _notes_type_is_mislabeled(body):
                        continue
                    return True, tok
                if skip_boilerplate and tok in _BOILERPLATE_EPUB_TYPES:
                    return True, tok
            break

    # Layer 4: Filename heuristic — publishers that omit epub:type but use
    # consistent file naming (e.g. Penguin Random House *_nts_* for notes).
    if filename:
        basename = os.path.basename(filename).lower()
        # Exempt Calibre's auto-split parts: they inherit the input stem
        # (often "index_split_NNN.html") and are body content, not sakregister.
        if not _CALIBRE_SPLIT_RE.search(basename):
            for substr in _FILENAME_SUBSTRINGS:
                if substr in basename:
                    return True, f"filename:{substr}"
            # "index" alone is not enough — the body has to corroborate it,
            # or a converted single-file book named index.xhtml is refused
            # and an index-named prose page ships untranslated (E1).
            if _INDEX_FILENAME_SUBSTRING in basename and _body_looks_like_index(body):
                return True, "filename:index"
            for pat in _FILENAME_ANCHORED:
                if pat in basename:
                    if _nts_filename_is_source_note(body):
                        break  # D-096: rescue "A Note on Sources" chapters
                    return True, "filename:nts"
            stem = os.path.splitext(basename)[0]
            if stem in _FILENAME_EXACT_STEMS:
                return True, f"filename:exact:{stem}"

    # Layer 4b: Boilerplate — TOC title + filename patterns.
    # Only active when skip_boilerplate=True (user default).
    if skip_boilerplate:
        if toc_title:
            norm = toc_title.strip().lower()
            if norm in _BOILERPLATE_TITLE_STEMS:
                return True, f"boilerplate:title:{norm}"
            for prefix in _BOILERPLATE_TITLE_PREFIXES:
                if norm.startswith(prefix):
                    return True, f"boilerplate:title-prefix:{prefix}"
        if filename:
            basename_b = os.path.basename(filename).lower()
            if not _CALIBRE_SPLIT_RE.search(basename_b):
                for substr in _BOILERPLATE_FILENAME_SUBSTRINGS:
                    if substr in basename_b:
                        return True, f"boilerplate:filename:{substr}"

    # Layer 5: image-only-with-trivial-text. Catches cover/colophon/
    # branding-page chapters that lack epub:type, lack a recognised
    # filename, but contain an <img> (or SVG <image>) and almost no
    # body text. The library scan found 116 books with at least one
    # image-only chapter — most are auto-classified as cover via
    # landmarks, but Feedbooks-style "www.feedbooks.com / Food for
    # the mind" branding pages (45 chars of bare-<div> text + logo
    # image) slipped through the prior layers.
    #
    # Threshold of 50 chars keeps legitimate short illustrated chapters
    # safe — a single sentence with a closing illustration ("She
    # turned the key and the door opened. <img/>") is 50+ chars and
    # therefore translates as normal.
    has_image = bool(
        body.xpath(".//*[local-name()='img' or local-name()='image']")
    )
    if has_image:
        text = " ".join("".join(body.itertext()).split())
        if len(text) < 50:
            return True, "image-only-trivial-text"

    return False, None


def _body_text_chars(xhtml_bytes: bytes) -> int:
    """Return character count of concatenated text inside <body>.

    Used by `find_chapters_with_unreachable_prose` to distinguish chapters
    that have real prose from near-empty stubs (about-the-author boxes,
    section breaks, etc.). Whitespace is collapsed before counting so
    formatting differences don't affect the threshold check.

    Returns 0 on parse failure, on missing <body>, and for chapters whose
    text content is purely whitespace.
    """
    try:
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        root = etree.fromstring(xhtml_bytes, parser)
    except Exception:
        return 0
    if root is None:
        return 0
    bodies = root.xpath("//*[local-name()='body']")
    if not bodies:
        return 0
    return len(" ".join("".join(bodies[0].itertext()).split()))


def is_fixed_layout(book: Book) -> bool:
    """Return True if the book declares `rendition:layout = pre-paginated`
    in the OPF metadata.

    Fixed-layout EPUBs (comics, manga, illustrated children's books,
    Apple Books picture-books) lock content to specific page sizes via
    pre-rendered viewports per chapter. Libyx's rebuild emits reflowable
    XHTML, so the original page layout will not be preserved — readers
    see plain reflowed text instead of the publisher's page design.

    Used at job start to surface a structured warning. Never refuses
    translation; the user may still want the text content even without
    the layout.

    Two OPF forms are recognised:

      1. **EPUB 3 spec form** — `<meta property="rendition:layout">
         pre-paginated</meta>`. ebooklib stores this under
         `book.metadata[OPF_NS][None]` as `("pre-paginated",
         {"property": "rendition:layout"})`.
      2. **Legacy ibooks form** — `<meta name="rendition:layout"
         content="pre-paginated"/>`. ebooklib parses the `name=` prefix
         as a namespace and stores this under
         `book.metadata["rendition"]["layout"]` as `(None,
         {"name": "rendition:layout", "content": "pre-paginated"})`.
         The value-channel is None; the `pre-paginated` token lives in
         the `content` attribute.
    """
    # Form 1 — EPUB 3 spec, under OPF namespace.
    opf_meta = book.metadata.get(_OPF_NS, {}).get(None) or []
    for val, attrs in opf_meta:
        if not attrs:
            continue
        if attrs.get("property", "") == "rendition:layout":
            if (val or "").strip().lower() == "pre-paginated":
                return True

    # Form 2 — legacy ibooks, ebooklib re-buckets under "rendition" ns.
    rendition_layout = book.metadata.get("rendition", {}).get("layout") or []
    for val, attrs in rendition_layout:
        if (val or "").strip().lower() == "pre-paginated":
            return True
        if attrs:
            content = (attrs.get("content") or "").strip().lower()
            if content == "pre-paginated":
                return True
    return False


# Per-chapter size threshold for the large-chapter preflight warning.
# At 200 KB raw XHTML a chapter typically requires 5-15 LLM batches and
# is the dominant per-job cost+latency outlier. The library scan found
# 27/180 books with at least one chapter past this threshold (15% of
# sample); the largest in the survey was Sapolsky's *Determined* at
# 449 KB. The threshold is intentionally conservative — flagging is
# informational only, not refusal.
LARGE_CHAPTER_THRESHOLD_BYTES = 200 * 1024


def find_large_chapters(
    doc_items: list[tuple[str, str, bytes]],
    landmarks_map: dict[str, str],
    *,
    toc_map: dict[str, str] | None = None,
    skip_boilerplate: bool = True,
    threshold_bytes: int = LARGE_CHAPTER_THRESHOLD_BYTES,
    max_blocks: int | None = None,
) -> list[tuple[str, str, float, int]]:
    """Return list of (chapter_id, name, size_kb, estimated_batches) for
    translatable chapters whose raw XHTML byte size exceeds
    `threshold_bytes` (default 200 KB).

    Non-translatable chapters (cover, copyright, notes, index, …) are
    excluded so the warning doesn't fire on a large endnotes file that
    the pipeline will pass through verbatim anyway. `toc_map` /
    `skip_boilerplate` are threaded into `chapter_is_non_translatable`
    so this gate classifies boilerplate IDENTICALLY to the run loop
    (jobs.py:1606) — without them a large TOC-titled "Also by …" page
    would be flagged as a cost outlier the run would actually skip.

    `estimated_batches` = `ceil(translatable_block_count / max_blocks)`,
    defaulting to `app.translator._MAX_BLOCKS_PER_BATCH` (64) — the realtime
    cap, imported at call time so it stays in sync with the translator without
    a module-level dependency. A chapter with no parseable blocks returns
    `estimated_batches = 1` (the pipeline will still try once before
    rescue paths kick in).

    **`max_blocks` is not optional in spirit for the batch path.** Since D-313
    the batch loop splits on `_translate_sub_batch_max_blocks(model)`, which is
    4× the default on a provider that does not cache the system prefix. Leaving
    this at 64 there would tell the user a 300-block chapter costs 5 batches
    when the run will make 2 — a warning that over-reports is how a real one
    stops being read. The realtime caller passes nothing and keeps 64, which is
    what realtime actually does.

    The return shape is consumed by `app.jobs.translate_book_job` and
    `translate_book_batch_job` to emit a single structured log entry
    plus a `large_chapters` field via the job-runner state. UI surfacing
    is the runner's responsibility.
    """
    from app.translator import _MAX_BLOCKS_PER_BATCH, _find_paragraphs, _parse_xhtml

    cap = max_blocks or _MAX_BLOCKS_PER_BATCH
    toc_map = toc_map or {}
    out: list[tuple[str, str, float, int]] = []
    for chapter_id, name, content in doc_items:
        if len(content) < threshold_bytes:
            continue
        skip, _reason = chapter_is_non_translatable(
            content,
            landmark_type=landmarks_map.get(chapter_id),
            filename=name,
            toc_title=toc_map.get(name),
            skip_boilerplate=skip_boilerplate,
        )
        if skip:
            continue
        root = _parse_xhtml(content)
        if root is None:
            block_count = 0
        else:
            block_count = len(_find_paragraphs(root))
        size_kb = round(len(content) / 1024, 1)
        estimated_batches = max(1, (block_count + cap - 1) // cap)
        out.append((chapter_id, name, size_kb, estimated_batches))
    return out


# Fraction of a book's translatable body text that must be unreachable
# before the preflight HARD-REFUSES the job (see `assess_unreachable_prose`).
# Below this ratio the unreachable chapters are passed through verbatim
# (kept in the source language by translate_chapter — translator.py:2389)
# and the job proceeds with a warning: refusing an entire 3 MB book over a
# 1 KB footnotes fragment or split artifact is worse than leaving that
# fragment untranslated. Calibrated on a 1003-book user survey — this ratio
# still refuses every whole-book unreachable case (reachable≈0 → ratio≈1.0;
# prose loose in <section>/inline tags, no leaf blocks at all) and every
# genuinely-mixed loss (≥30% of body unreachable), while clearing books whose
# unreachable tail is a negligible front/back-matter page. NB: bare-<div>
# bodies are now reachable (leaf text-divs are blocks) and no longer refused.
UNREACHABLE_PROSE_REFUSE_RATIO = 0.30


def _scan_unreachable_prose(
    doc_items: list[tuple[str, str, bytes]],
    landmarks_map: dict[str, str],
    *,
    toc_map: dict[str, str] | None = None,
    skip_boilerplate: bool = True,
    min_text_chars: int = 500,
) -> tuple[list[tuple[str, str, int]], int, int]:
    """Single pass over `doc_items` returning
    `(unreachable, reachable_chars, unreachable_chars)`.

    `unreachable` is the list of (chapter_id, name, text_chars) for
    non-skipped chapters with `>= min_text_chars` of body text but zero
    translatable blocks per Libyx's `_find_paragraphs` selector.
    `reachable_chars` / `unreachable_chars` are the summed body-text char
    counts of the reachable and unreachable non-skipped chapters — the
    inputs to the proportional refuse decision in `assess_unreachable_prose`.

    Classification mirrors the run loop EXACTLY: `toc_map` /
    `skip_boilerplate` are threaded into `chapter_is_non_translatable`
    (jobs.py:1606), so a front/back-matter page the run would skip (by TOC
    title — "Praise", "Also by …", etc.) is not mistaken for unreachable
    body prose.
    """
    # Lazy import: keep this module load-time independent of app.translator.
    from app.translator import _find_paragraphs, _parse_xhtml

    toc_map = toc_map or {}
    unreachable: list[tuple[str, str, int]] = []
    reachable_chars = 0
    unreachable_chars = 0
    for chapter_id, name, content in doc_items:
        skip, _reason = chapter_is_non_translatable(
            content,
            landmark_type=landmarks_map.get(chapter_id),
            filename=name,
            toc_title=toc_map.get(name),
            skip_boilerplate=skip_boilerplate,
        )
        if skip:
            continue
        root = _parse_xhtml(content)
        if root is None:
            continue
        # Filter out <title> from <head> — the selector includes it for
        # chapter-title translation but it tells us nothing about whether
        # body prose is reachable. Without this filter, a chapter that has
        # <head><title>...</title></head> + an unreachable body (loose text
        # in <section>, inline-only) returns 1 block and would be
        # incorrectly considered fine.
        #
        # The same argument applies to content-free blocks. Only the <div>
        # arm of the selector carries a normalize-space() predicate; the <p>,
        # <li> and <td> arms match empty elements too, so a single decorative
        # spacer (`<p class="sep">&#160;</p>`, `<p><br/></p>`, an empty <td>)
        # made body_blocks non-empty, attributed the whole chapter to
        # reachable_chars and silently defeated this preflight — the loose
        # <section> prose it exists to catch then shipped untranslated.
        # Scene-break spacers are common, so require real text (E4).
        body_blocks = [
            b for b in _find_paragraphs(root)
            if not b.xpath("ancestor::*[local-name()='head']")
            and "".join(b.itertext()).strip()
        ]
        chars = _body_text_chars(content)
        if body_blocks:
            reachable_chars += chars
        elif chars >= min_text_chars:
            unreachable.append((chapter_id, name, chars))
            unreachable_chars += chars
    return unreachable, reachable_chars, unreachable_chars


def find_chapters_with_unreachable_prose(
    doc_items: list[tuple[str, str, bytes]],
    landmarks_map: dict[str, str],
    *,
    toc_map: dict[str, str] | None = None,
    skip_boilerplate: bool = True,
    min_text_chars: int = 500,
) -> list[tuple[str, str, int]]:
    """Return list of (chapter_id, name, text_chars) for chapters with
    `>= min_text_chars` of body text but zero translatable blocks per
    Libyx's `_find_paragraphs` selector.

    The translatable-block selector (see the rationale in
    `app.translator._BLOCK_SELECTOR_NS`) matches <p>, <h1>-<h6>, bare
    <li>/<blockquote>/<figcaption>, <title>, <td>/<th>, leaf <div>
    (text-divs) and the spans `app.stranded_runs` wraps around any loose
    text between blocks. A chapter is unreachable only when its prose sits
    outside all of those — a code-shaped <pre>, <svg>/<math> — so it would
    translate to ~empty output (silent data loss). Bare <div> bodies and
    loose <section>/<body> text are NO LONGER unreachable.

    Chapters already classified as non-translatable
    (`chapter_is_non_translatable`) are skipped so this preflight doesn't
    flag legitimate cover / copyright / index chapters that have body
    text but are correctly passed through verbatim. Pass `toc_map` /
    `skip_boilerplate` to classify boilerplate identically to the run loop.

    `min_text_chars` defaults to 500 — high enough to exempt "About the
    Author" boxes and section-break stubs (typically 50-300 chars), low
    enough to catch a single short chapter of genuinely-unreachable prose.

    NOTE: this returns the raw chapter list; the *decision* to refuse a
    job belongs to `assess_unreachable_prose`, which weighs the unreachable
    volume against the reachable volume.
    """
    unreachable, _reach, _unreach = _scan_unreachable_prose(
        doc_items,
        landmarks_map,
        toc_map=toc_map,
        skip_boilerplate=skip_boilerplate,
        min_text_chars=min_text_chars,
    )
    return unreachable


def assess_unreachable_prose(
    doc_items: list[tuple[str, str, bytes]],
    landmarks_map: dict[str, str],
    *,
    toc_map: dict[str, str] | None = None,
    skip_boilerplate: bool = True,
    min_text_chars: int = 500,
    refuse_ratio: float = UNREACHABLE_PROSE_REFUSE_RATIO,
) -> tuple[list[tuple[str, str, int]], int, int, bool]:
    """Return `(unreachable, reachable_chars, unreachable_chars, refuse)`.

    `refuse` is True when unreachable body text is a dominant share
    (`>= refuse_ratio`) of the book's total translatable body text — a real
    data-loss risk warranting a hard `UnreachableProseError`. It is False
    when the unreachable prose is a negligible tail (a footnotes page, a
    Calibre split-artifact fragment): the translation loop passes such
    chapters through verbatim (translator.py:2389), so refusing the whole
    book would be disproportionate. Callers should warn-and-list in that
    case but proceed.

    `unreachable` is always the full list regardless of `refuse`, so the
    caller can surface the affected chapters either way.
    """
    unreachable, reachable_chars, unreachable_chars = _scan_unreachable_prose(
        doc_items,
        landmarks_map,
        toc_map=toc_map,
        skip_boilerplate=skip_boilerplate,
        min_text_chars=min_text_chars,
    )
    if not unreachable:
        return unreachable, reachable_chars, unreachable_chars, False
    total = reachable_chars + unreachable_chars
    refuse = total == 0 or (unreachable_chars / total) >= refuse_ratio
    return unreachable, reachable_chars, unreachable_chars, refuse


def _toc_href_keys(href: str) -> tuple[str, ...]:
    """Every spelling of a TOC href a document name might arrive as.

    A TOC href is a URI, so a book is entitled to percent-encode any character
    in it, while `item.get_name()` is the literal ZIP path. One real book spells
    the same file `CR%21R3HC…_split_009.html` in `toc.ncx` and
    `CR!R3HC…_split_009.html` in the manifest — a legal encoding, so the miss was
    ours. Every one of its 25 TOC titles was lost, and with them the only
    evidence that its 27 Calibre fragments are separate chapters (see
    docs/CHAPTER_COALESCING_INVESTIGATION.md).

    Returns BOTH spellings rather than replacing one with the other. Decoding
    alone would be a regression for the pathological book whose file is
    *literally* named `a%21b.html` and whose TOC says so verbatim: that matches
    today and must keep matching. Registering both means this can only ever add
    hits, never move one.
    """
    keys = [href]
    try:
        decoded = unquote(href)
    except Exception:  # noqa: BLE001 — a malformed escape must not lose the raw key
        return (href,)
    if decoded and decoded != href:
        keys.append(decoded)
    return tuple(keys)


def _build_toc_title_map(book: Book) -> dict[str, str]:
    """Return a dict mapping EPUB filename → TOC title for all TOC entries.

    Walks `book.toc` recursively (handles nested sections). The key is the
    bare href without fragment (e.g. "text/Chapter01.xhtml") so callers can
    look up a chapter by `item.get_name()`. A percent-encoded href is also
    registered under its decoded spelling — see `_toc_href_keys`. Returns an
    empty dict when the book has no TOC entries.
    """
    result: dict[str, str] = {}

    def _walk(entries) -> None:
        for entry in entries:
            # One branch, because the owned type gives a heading and a leaf the
            # same two attributes. The heading is still visited BEFORE its
            # children, which `setdefault` makes load-bearing: a part and a
            # chapter that share an href keep the part's title, as they do now.
            href = (entry.href or "").split("#")[0]
            if href and entry.title:
                for key in _toc_href_keys(href):
                    result.setdefault(key, entry.title)
            if isinstance(entry, TocHeading):
                _walk(entry.children)

    try:
        _walk(from_backend(book.toc))
    except Exception:
        pass
    return result


def _read_spine_documents(source_path: Path):
    """Open the EPUB once and return (doc_items, landmarks_map,
    toc_map, fixed_layout_flag) where:
      - doc_items is [(chapter_id, name, content_bytes), ...] in spine order
      - landmarks_map is dict[chapter_id, epub_type] from nav.xhtml landmarks
        (Lager 1 of chapter classification; empty when book has no
        landmarks)
      - toc_map is dict[item_name, toc_title] from the EPUB table of contents
      - fixed_layout_flag is True when the OPF declares
        rendition:layout=pre-paginated (Step 4 preflight)

    Spine ordering, landmarks lookup, TOC map, and the fixed-layout check
    share the same EPUB-open so callers don't pay for multiple file reads.

    Canonical single-parse helper shared by app.jobs (translate/batch
    preflight) and app.translatability (the drop-time assessment), so both
    see identical spine ordering and classification inputs.

    Callers that need anything ELSE off the same book (e.g. `book.toc`) should
    open it themselves and call `spine_documents_from_book` — opening a second
    time costs a full copy of the book in RAM, which on a 500 MB illustrated
    book is half a gigabyte for one attribute (D-273).
    """
    return spine_documents_from_book(safe_read_epub(source_path))


def spine_documents_from_book(book: Book):
    """`_read_spine_documents` against an already-open book. See its docstring.

    **The EPUB 3 navigation document is not a chapter and is left out.** It was
    counted as one, because this walks every ``ITEM_DOCUMENT`` and a nav
    document is one of those — so a book got an extra row in Compare's chapter
    column, an extra "chapter with no right-hand side", and a chapter count one
    too high. Measured over the 1003-EPUB library [re-measured 2026-09-08; this said
    161/142 and the drift was two books]: **159 books (15 %) carry a document
    that is not in the reading order at all, and 140 of those are the nav
    document**; 27 more books put theirs IN the spine, where it surfaced as the
    FIRST chapter, wearing the book's own title.

    ``is_nav(item)`` is not a filename guess. ebooklib builds that
    class for exactly one reason on read — the manifest declares
    ``properties="nav"`` (`epub.py:1516`) — which is the publisher's own
    statement that this document is the navigation, and the same predicate the
    corpus was measured on. What it can cost was measured rather than assumed:
    across all 169 nav documents in the library the most prose standing OUTSIDE
    any ``<nav>`` element is **31 words**, and none carries more than 50. The
    document that looked most dangerous — a 37 269-word ``nav.xhtml`` in a
    collected-works volume — has zero: it is one enormous table of contents.

    Nothing durable moves. Chapter files are named from the EPUB's own manifest
    id (`storage.safe_id(chapter_id)`) and the user's per-chapter selections are
    keyed the same way, so a book translated before this does not renumber; and
    the delivered EPUB is rebuilt by walking the book itself, not this list, so
    the nav document still ships in the output.
    """
    fixed_layout_flag = is_fixed_layout(book)
    nav_order = {item_id: pos for pos, (item_id, _) in enumerate(book.spine)}
    landmarks_map = read_nav_landmarks(book)
    toc_map = _build_toc_title_map(book)
    out = []
    # A manifest id is an XML ID and a conforming EPUB cannot repeat one, but a
    # malformed book can — and the consequence is silent. Chapter files are named
    # `storage.safe_id(chapter_id)`, which defends against ids differing only in
    # punctuation by hashing the original; two items carrying the SAME id hash
    # the same, so both chapters resolve to one filename and the second
    # overwrites the first. The book then ships with one chapter's text standing
    # in for another's and nothing reports it.
    #
    # Measured over the 1003-EPUB library: 1 book repeats an id, and it repeats
    # `ncx`, which is not an ITEM_DOCUMENT and never reaches here. No book
    # collides on a document today; this is a guard, not a repair.
    #
    # The FIRST occurrence keeps its id. Chapter files already on disk and the
    # user's per-chapter selections are both keyed by these ids, so renaming
    # every duplicate would renumber books that have already been translated.
    # The suffix is derived from the item's name rather than a counter because
    # the href is unique where the id was not, which keeps the rename stable
    # across re-imports — a resume has to find the files the first run wrote.
    seen_ids: set[str] = set()
    for item in sorted(
        (i for i in documents(book)
         if not is_nav(i)),
        key=lambda it: nav_order.get(it.get_id(), 999),
    ):
        chapter_id = item.get_id()
        if chapter_id in seen_ids:
            digest = hashlib.md5(
                (item.get_name() or "").encode("utf-8")
            ).hexdigest()[:6]
            chapter_id = f"{chapter_id}-{digest}"
        seen_ids.add(chapter_id)
        out.append((chapter_id, item.get_name(), item.get_content()))
    return out, landmarks_map, toc_map, fixed_layout_flag


@contextmanager
def _as_epub_path(source: bytes | Path | str):
    """Yield a filesystem path for `source`, spooling only when it has to.

    A `Path`/`str` is yielded unchanged — nothing is copied. Raw `bytes` are
    written to a temp file (the original shape, kept for tests and the
    diagnostic scripts that hold EPUBs in memory) and cleaned up on exit.

    Passing a path avoids two whole-file copies on every call: the caller's
    `read_bytes()` and the temp file written back out here. On a 500 MB
    illustrated book that is the difference between ~3.5x and ~1.1x peak RSS —
    measured 1 753 MB vs the ~540 MB a plain `safe_read_epub` costs
    (docs/LARGE_EPUB_MAGAZINE_INVESTIGATION.md §4, D-273). Irrelevant on a 2 MB
    novel, which is why the byte-shaped API survived this long.
    """
    if isinstance(source, (str, Path)):
        yield Path(source)
        return
    with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as tmp:
        tmp.write(source)
        tmp_path = Path(tmp.name)
    try:
        yield tmp_path
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            # Windows may keep the file locked briefly; temp dir cleans up eventually
            pass


def extract_book_text(source: bytes | Path | str) -> str:
    """Return all chapter text as a single string, chapters separated by headings."""
    return "\n\n".join(extract_book_chapters(source))


def extract_book_chapters(
    source: bytes | Path | str,
    only_ids: "Collection[str] | None" = None,
) -> list[str]:
    """Return one plain-text string per spine document, in spine order.

    Used by sample-selection code that needs to pick first/middle/last chapter
    independently. Chapters with no text content are filtered out.

    `only_ids` keeps just those spine documents (manifest ids, the same ids
    `spine_documents_from_book` yields and the chapter picker sends). None
    means the whole book. A glossary scoped to the chosen chapters reads
    through this, so it and the translate job agree on what a chapter is.

    `source` is a path or the file's bytes. Prefer the path: see `_as_epub_path`
    for why it matters on large books.
    """
    with _as_epub_path(source) as path:
        return chapters_from_book(safe_read_epub(path), only_ids=only_ids)


def chapters_from_book(book, only_ids: "Collection[str] | None" = None) -> list[str]:
    """`extract_book_chapters` for a book that is ALREADY open.

    Its own function so a caller holding an `EpubBook` can get the same text
    without re-reading the file. That is not a micro-optimisation: D-273
    measured a second `safe_read_epub` of the same EPUB at 541 MB → 1 054 MB on
    a 501 MB illustrated book, which is why `assess_epub` opens once and passes
    the object around.
    """
    nav_order = _nav_order(book)
    items = sorted(
        documents(book),
        key=lambda it: nav_order.get(it.get_id(), 999),
    )
    parts: list[str] = []
    for item in items:
        if only_ids is not None and item.get_id() not in only_ids:
            continue
        text = _item_to_text(item)
        if text.strip():
            parts.append(text)
    return parts


# Block-level elements that become one line each in _item_to_text. The
# newline boundaries matter: glossary sampling
# (select_representative_samples) classifies paragraphs by splitting on
# "\n" — the old single-line-per-chapter output made its
# dialogue/narrative selection dead code (H16).
_TEXT_BLOCK_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6",
    "li", "blockquote", "td", "dd", "dt",
})

# Where the markup implies a gap in the text stream. Everything NOT listed here
# is INLINE, and inline text is concatenated with no separator at all.
#
# This existed as `" ".join(el.itertext())`, which put a space at EVERY child
# boundary — so any element wrapping part of a word split that word in two.
# MEASURED over 93 books (docs/GLOSSARY_ZERO_COUNTS_INVESTIGATION.md §6): 42.3 %
# of leaf blocks rendered differently under the correct join, and the three
# dominant shapes are all mid-word:
#
#   * a drop cap — `<span>T</span>he house` came out as `T he house`;
#   * an accent in its own span — `Candrak<span class="accent">ī</span>rti`
#     came out as `Candrak ī rti`, which is why that name counted 0 in a book
#     that prints it 41 times;
#   * a ligature in its own span — `o<span>ff</span>` came out as `o ff`.
#
# The glossary is extracted from this text and every occurrence probe is counted
# against it, so a broken word is invisible to both. It is NOT what the
# translator reads — that path keeps the XHTML and never comes through here.
#
# DELIBERATELY A SEPARATE SET from _TEXT_BLOCK_TAGS above, which decides where a
# LINE ends. Those newlines are load-bearing for select_representative_samples
# and are not this fix's business; widening them would silently re-shape glossary
# sampling. This set only decides where a SPACE goes.
#
# `br` is the reason a naive `"".join` is wrong rather than merely different:
# `<em>Rumour Born</em><br/>Fisher` is a real line in *Orchards of the Moon*, and
# concatenating it yields `BornFisher`.
_TEXT_BREAK_TAGS = _TEXT_BLOCK_TAGS | frozenset({
    "br", "hr", "div", "section", "article", "aside", "header", "footer",
    "nav", "main", "figure", "figcaption", "pre", "table", "thead", "tbody",
    "tfoot", "tr", "th", "caption", "colgroup", "ul", "ol", "dl", "address",
    "form", "fieldset", "legend", "details", "summary", "hgroup", "body",
    "html", "head", "title",
})


def _local_name(el) -> str:
    """An element's tag without its namespace, lowercased."""
    return (etree.QName(el).localname.lower()
            if isinstance(el.tag, str) and el.tag.startswith("{")
            else str(el.tag).lower())


def _text_with_breaks(el) -> str:
    """The element's text as the markup reads it, whitespace collapsed.

    Inline children contribute nothing but their text; a break-level child
    contributes a space on each side. Comments and processing instructions are
    skipped but their tails are not — a tail is the text that follows the node,
    and dropping it would lose prose.
    """
    parts: list[str] = []

    def walk(node) -> None:
        if node.text:
            parts.append(node.text)
        for child in node:
            if isinstance(child.tag, str):
                breaks = _local_name(child) in _TEXT_BREAK_TAGS
                if breaks:
                    parts.append(" ")
                walk(child)
                if breaks:
                    parts.append(" ")
            if child.tail:
                parts.append(child.tail)

    walk(el)
    return " ".join("".join(parts).split())


def _item_to_text(item: Resource) -> str:
    """Plain text for a chapter: one line per outermost block element,
    whitespace collapsed within each line. Falls back to the legacy
    single-line collapse when block extraction would drop loose text
    living outside recognized block elements.
    """
    content = item.get_content()
    if not content:
        return ""
    for parser in (etree.XMLParser(resolve_entities=False, no_network=True), etree.HTMLParser()):
        try:
            root = etree.fromstring(content, parser)
        except Exception:
            continue
        full = _text_with_breaks(root)

        _local = _local_name

        def _has_block_ancestor(el) -> bool:
            cur = el.getparent()
            while cur is not None:
                if isinstance(cur.tag, str) and _local(cur) in _TEXT_BLOCK_TAGS:
                    return True
                cur = cur.getparent()
            return False

        lines: list[str] = []
        for el in root.iter():
            if not isinstance(el.tag, str):
                continue  # Comment/PI
            if _local(el) not in _TEXT_BLOCK_TAGS:
                continue
            # Outermost block only — a <p> inside a <blockquote> would
            # otherwise duplicate its text.
            if _has_block_ancestor(el):
                continue
            text = _text_with_breaks(el)
            if text:
                lines.append(text)
        if not lines:
            return full
        joined = "\n".join(lines)
        # Loss guard: text outside recognized blocks (bare divs, body
        # text) must not silently vanish from glossary input.
        if len(joined) < 0.8 * len(full):
            return full
        return joined
    return ""


def _nav_order(book: Book) -> dict[str, int]:
    order: dict[str, int] = {}
    for pos, (item_id, _) in enumerate(book.spine):
        order[item_id] = pos
    return order


def _extract_title(item: Resource) -> str | None:
    content = item.get_content()
    if not content:
        return None

    # Try strict XML parser first, fall back to lenient HTML parser
    for parser in (etree.XMLParser(resolve_entities=False, no_network=True), etree.HTMLParser()):
        try:
            root = etree.fromstring(content, parser)
        except Exception:
            continue

        for tag in ("h1", "h2", "h3"):
            # With namespace (XHTML)
            nodes = root.xpath(f"//x:{tag}", namespaces={"x": "http://www.w3.org/1999/xhtml"})
            # Without namespace (HTML5-style or missing declaration)
            if not nodes:
                nodes = root.xpath(f"//{tag}")
            if nodes:
                text = "".join(nodes[0].itertext()).strip()
                if text:
                    return _normalize_title(text)

    return None


def _normalize_title(text: str) -> str:
    # Only reformat when a digit runs straight into an uppercase letter: "1REPRESENTATION"
    m = re.match(r"^(\d+)([A-ZÅÄÖ].*)$", text)
    if m:
        number, rest = m.group(1), m.group(2)
        return f"{number} — {rest[0].upper()}{rest[1:].lower()}"
    return text


# ── EPUB write helpers ──────────────────────────────────────────────────────
#
# Why these live here: ebooklib's NCX generator calls
# `etree.SubElement(itm, 'navPoint', {'id': item.uid})` on every TOC entry
# and crashes with `TypeError: Argument must be bytes or unicode, got
# 'NoneType'` when a TOC item has no `uid` set. EPUB 3 books built without
# an explicit NCX (the modern default) end up with TOC items that have
# `uid=None`, which means write_epub blows up on save.
#
# `ensure_toc_uids` does the backfill and `epub_safe_write` wraps it +
# `epub.write_epub` so call sites can't forget the backfill. Migrate every
# call site to `epub_safe_write` and the bug class is gone.


def prune_toc_to_href(toc, keep_href: str) -> list:
    """Return `toc` with every entry that doesn't point at `keep_href` removed.

    Used by the one-chapter preview, whose spine is pruned to a single
    document while `book.toc` still described the whole book — so the mini
    -EPUB shipped a table of contents listing chapters it does not contain,
    and the paid TOC-translation pass was billed for all of them (F12d).

    Sections are kept only when something survives beneath them, so an empty
    part-title doesn't linger. Fragment identifiers are ignored when matching
    (`ch3.xhtml#sec2` belongs to `ch3.xhtml`).

    **A section whose own page is the previewed chapter comes back as a leaf,
    not as a heading** (D-623). Emitting the `Section` bare was emitting an
    entry the backend's writers have no case for, so it reached the file in no
    form (D-620) — and the entry being dropped pointed at exactly the one
    chapter the preview contains. 1 096 of them across 252 books, every one
    carrying an href, because matching that href is why the section was kept.
    Converting also removes the shape at its only producer, which is what lets
    a normalised TOC type stop distinguishing `(Section, [])` from a bare
    `Section`.

    An untitled section is dropped rather than converted. An untitled leaf
    writes a navPoint with an empty `<text>`: it reaches navigation while having
    nothing to translate, which is the asymmetry D-621 pinned, and manufacturing
    one here would be a worse entry than none. 29 of the 1 096, over 7 books.

    **Matching goes through `_toc_href_keys`, so an encoded href and a decoded
    one are the same destination** (D-628). `keep_href` is `item.get_name()`,
    the literal ZIP path (D-480); a TOC href is a URI and a book may
    percent-encode any character in it. Comparing the two raw dropped every
    entry for the previewed chapter in **16** books of the reference library,
    which emptied their table of contents outright and sent them to
    `_synthesise_minimal_toc` for a generic title the book had already named.
    `_build_toc_title_map` learned this years ago and this function never did.
    Both spellings are compared on both sides, so the match can only ever gain
    a hit, never move one.

    Owned entries in, owned entries out. The returned tree is REBUILT rather
    than spliced: a kept heading is a new
    heading over the surviving children rather than the source object, so
    nothing that later writes a title into the pruned tree reaches back into
    the book it was pruned from. Both are discarded together at the one
    production call site (`jobs.py` assigns the result straight over
    `book.toc`), which is why that aliasing was never load-bearing.
    """
    keep = set(_toc_href_keys(keep_href))

    def _match(href: str) -> bool:
        return bool(keep & set(_toc_href_keys((href or "").split("#")[0])))

    def _walk(entries: list) -> list:
        out: list = []
        for entry in entries:
            if isinstance(entry, TocHeading):
                kids = _walk(entry.children)
                if kids:
                    out.append(TocHeading(title=entry.title, href=entry.href,
                                          children=kids))
                elif _match(entry.href) and (entry.title or "").strip():
                    # The TITLE is the section's own — this deliberately
                    # does NOT go through `_synthesise_minimal_toc`'s
                    # fallback chain (D-619), which exists for books that
                    # have no title to use. The HREF is spelled the way
                    # that function spells it, because both name the same
                    # single chapter and two producers of the same
                    # destination should not disagree: fragment dropped
                    # (the preview contains one file, and 441 of these
                    # sections carry a fragment whose target need not
                    # survive the prune — measured, it produced RSC-012),
                    # and percent-encoded, because a TOC href is a URI and
                    # 5 of them carry a literal space. Measured: no href in
                    # the set is already encoded, so this cannot double-
                    # encode, and it is a no-op for 1 062 of the 1 067.
                    # uid stays None — `ensure_toc_uids` is the only thing
                    # that mints toc_ ids.
                    out.append(TocLeaf(quote(keep_href, safe="/"),
                                       entry.title, None))
            elif _match(entry.href):
                # The uid comes across unless it is one the writer cannot
                # spell. A pruned tree is a table of contents LIBYX builds —
                # one chapter, from parts of the book's own — and D-627 left
                # the books' own ids alone on the grounds that rewriting them
                # would change bytes to fix nothing Libyx broke. That reason
                # does not reach here: carrying an invalid id into a file we
                # assemble is Libyx emitting the error, and dropping it lets
                # `ensure_toc_uids` mint a valid one, exactly as the D-623
                # conversion above already does. Measured: 4 of the 16 books
                # D-628 gains an entry for carry an id that is not an XML
                # Name, and every one produced a fresh RSC-005.
                out.append(entry if _is_xml_name(entry.uid or "")
                           else TocLeaf(entry.href, entry.title, None))
        return out

    return _walk(from_backend(toc))


#: What an NCX `<navPoint id>` may hold after its first character. The
#: attribute is an XML `ID`, so its value must be a Name; this is the ASCII
#: core, and `_id_safe` adds Unicode letters, which is what a filename-derived
#: stem can plausibly land in.
_ID_CHAR = re.compile(r"[A-Za-z0-9_:.\-]")
#: …and what it may hold as its FIRST character. A Name may not start with a
#: digit, which is what most of the library's own invalid ids do (D-627).
_ID_START = re.compile(r"[A-Za-z_:]")


def _is_xml_name(value: str) -> bool:
    """Whether `value` may be written as an NCX `<navPoint id>` unchanged.

    A first character that is a letter, `_` or `:`, and thereafter letters,
    digits, `.`, `-`, `_`, `:`.

    **It is deliberately looser than `_id_safe` since D-649, and the asymmetry
    is measured rather than assumed.** `_id_safe` spells an id Libyx *invents*
    and now excludes the colon, because an `ID` is an NCName. This predicate
    asks about an id a *book* declared, and D-627's rule for those is to leave
    them alone unless carrying one into a file Libyx assembles would emit the
    error itself. Measured over all 1 003 books: **one book of 1 000 carries
    leaf uids that are Names and not NCNames** (`urn:orm:book:…`), so
    tightening this would drop them, mint replacements, and change that book's
    delivered bytes `[measured 2026-09-08]`. Whether it should is a decision
    about the books' own ids, and it has not been taken.
    """
    if not value:
        return False
    if not (_ID_START.match(value[0])
            or unicodedata.category(value[0]).startswith("L")):
        return False
    return all(_ID_CHAR.match(ch) or unicodedata.category(ch).startswith("L")
               for ch in value)


def _id_safe(stem: str) -> str:
    """`stem` with every character an NCName may not hold replaced by `_`.

    **The rule itself moved to `app.epub_backend.ncname_safe` (D-649)**, so the
    second backend's NCX writer spells an id the same way this one does rather
    than carrying a second copy. This name stays because the call sites read
    better with it and because the *reason it is applied here* is local:

    Applied ONLY to the ids `ensure_toc_uids` mints. The 2 462 invalid ids the
    reference library ships in its own NCX files are the books' own — mostly
    UUIDs that start with a digit — and rewriting them would change bytes
    across the corpus to fix nothing Libyx broke.

    What Libyx broke is narrow and recent: D-623 spells the converted
    preview entry's href `quote(keep_href, safe="/")`, because a TOC href is a
    URI and 5 chapters in the library carry a literal space. `ensure_toc_uids`
    then builds its stem out of that href, so the `%` of the encoding lands in
    an id, and `%` is not a Name character. Measured over every previewable
    chapter of all 1 003 books: 5 minted ids of 11 419, in one book, and `%`
    is the only offending character in the set.

    The colon now goes too, which it did not before — see `ncname_safe` for
    the measurement that says the corpus does not move, and for why
    `_is_xml_name` deliberately does not follow.
    """
    return ncname_safe(stem)


def ensure_toc_uids(book: Book) -> None:
    """Backfill missing `uid` attributes on TOC leaves so the write does not
    crash on EPUB 3 books that lack NCX-style identifiers.

    Walks `book.toc` recursively and assigns a stable synthetic uid based
    on the leaf's filename (or its position) to every leaf that's missing
    one. Leaves that already have a uid are untouched — the function is
    idempotent and safe to call multiple times.

    The synthesized uid is only used by the (otherwise unused) NCX file
    in the output. EPUB 3 readers ignore NCX entirely; EPUB 2 readers
    get a valid (if synthetic) navigation map. The slug-from-href
    convention keeps uids stable across rebuilds, so resumed jobs
    produce byte-identical output structure.

    **A heading never consumes a counter number**, and that is the reason
    `TocHeading` carries no `uid` field. The two `hasattr` probes this walker
    used to make are gone with the shapes they discriminated: a `Section` had
    no `uid` attribute, which is what kept the counter off it, and a bare
    `Section` reaching the leaf branch is what made the second probe live
    (`prune_toc_to_href` produced that shape until D-623). The type now says
    both things by construction. Give the heading type a uid field and every
    later leaf's synthesised `toc_<stem>_<n>` shifts: of the 167 books where
    anything is minted at all, 95 would have their NCX bytes change (72 of the
    167 are flat, so no heading precedes a minted leaf in them).
    """
    counter = [0]  # mutable closure for the recursive walker

    def _walk(entries) -> None:
        for entry in entries:
            if isinstance(entry, TocHeading):
                _walk(entry.children)
            elif not entry.uid:
                counter[0] += 1
                href = entry.href or ""
                if href:
                    # Strip fragment; keep the file-portion as a slug.
                    stem = href.split("#", 1)[0].rsplit("/", 1)[-1]
                    stem = _id_safe(stem.rsplit(".", 1)[0])
                    entry.uid = (
                        f"toc_{stem}_{counter[0]}" if stem else f"toc_{counter[0]}"
                    )
                else:
                    entry.uid = f"toc_{counter[0]}"

    _walk(book.toc)


# Clark-notation key for the opf:role attribute. ebooklib's reader stores
# `<dc:contributor opf:role="bkp">` from source EPUBs as
# `{'{http://www.idpf.org/2007/opf}role': 'bkp'}` in the metadata's
# `others` dict. We use this constant to detect pre-existing rows so
# the idempotency check in apply_translation_metadata works correctly.
# We do NOT write this attribute on our own contributor row: EPUB 3.3
# only allows `dir`, `id`, and `xml:lang` on dc:contributor; `opf:role`
# is an EPUB 2 construct that epubcheck 5+ rejects.
_OPF_ROLE_ATTR = f"{{{_OPF_NS}}}role"


# Maps English language names (as used throughout the pipeline) to BCP-47
# codes required by the EPUB 3 spec for dc:language.
_ENGLISH_TO_BCP47: dict[str, str] = {
    "English": "en",
    "Swedish": "sv",
    # Bokmål and Nynorsk are two written standards of EQUAL official status, not
    # a default and a variant — so both carry their own primary subtag and bare
    # "Norwegian" leaves the target picker. "no" is the macrolanguage code: it
    # names neither, and in practice a model asked for "Norwegian" answers in
    # Bokmål, so a Nynorsk reader had no way to ask for what they read. The bare
    # value stays mapped for the SOURCE picker and for books translated before
    # the split.
    "Norwegian (Bokmål)": "nb",
    "Norwegian (Nynorsk)": "nn",
    "Norwegian": "no",
    "Danish": "da",
    "German": "de",
    "French": "fr",
    "Spanish": "es",
    "Italian": "it",
    "Dutch": "nl",
    # Both variants are offered in the picker and carry their region subtag into
    # the output EPUB's `lang=`, which is what a reading system uses for
    # hyphenation and font selection. Bare "Portuguese" is no longer selectable
    # but stays mapped: books translated before the split still name it, and
    # dropping the key would silently mislabel them.
    "Portuguese (Brazil)": "pt-BR",
    "Portuguese (Portugal)": "pt-PT",
    "Portuguese": "pt",
    "Russian": "ru",
    "Polish": "pl",
    "Turkish": "tr",
    "Ukrainian": "uk",
    "Czech": "cs",
    "Hungarian": "hu",
    "Hindi": "hi",
    "Arabic": "ar",
    "Japanese": "ja",
    "Korean": "ko",
    # Both Han scripts are offered and both carry their SCRIPT subtag. A bare
    # "zh" is ambiguous, and the ambiguity is not cosmetic: the two scripts
    # share codepoints whose glyph forms differ, so a reading system that
    # guesses picks wrong forms for one of them. Simplified moved from bare
    # "zh" to "zh-Hans" when Traditional was added — every reading system
    # resolves "zh-Hans" the way it already resolved "zh", and leaving one
    # half of the pair guessable would have made the split pointless.
    "Mandarin (Simplified)": "zh-Hans",
    "Mandarin (Traditional)": "zh-Hant",
    "Finnish": "fi",
    "Romanian": "ro",
    "Greek": "el",
    "Bulgarian": "bg",
    "Slovak": "sk",
    "Slovenian": "sl",
    "Croatian": "hr",
    "Lithuanian": "lt",
    "Latvian": "lv",
    "Estonian": "et",
    "Catalan": "ca",
    "Malay": "ms",
    "Indonesian": "id",
    "Vietnamese": "vi",
    "Hebrew": "he",
    "Persian": "fa",
    "Bengali": "bn",
    "Thai": "th",
    "Marathi": "mr",
    "Galician": "gl",
    "Filipino": "tl",
    "Swahili": "sw",
    "Albanian": "sq",
    "Belarusian": "be",
    "Bosnian": "bs",
    "Icelandic": "is",
    "Macedonian": "mk",
    # Serbian is written in both alphabets inside Serbia, so unlike Portuguese
    # this is not a regional choice — it is a choice the translator makes for the
    # edition, and the output has to say which one it made. Bare "Serbian" is
    # offered on the SOURCE side only, where the alphabet changes nothing the
    # pipeline reads, and is kept mapped for that.
    "Serbian (Cyrillic)": "sr-Cyrl",
    "Serbian (Latin)": "sr-Latn",
    "Serbian": "sr",
    "Urdu": "ur",
    "Tamil": "ta",
    "Telugu": "te",
    "Malayalam": "ml",
}

# BCP-47 codes whose scripts read right-to-left. Drives the spine's
# `page-progression-direction` (below); the per-document `dir="rtl"` on
# <html> is set separately in app.translator._apply_output_language.
_RTL_BCP47_CODES: frozenset[str] = frozenset({"ar", "he", "fa", "ur"})

# An element carrying `dir="rtl"` anywhere inside a start tag. Anchored to the
# tag opening so the same three characters in prose cannot match.
_INNER_DIR_RTL_RE = re.compile(
    rb"""(<[a-zA-Z][^>]*?)\s+dir\s*=\s*(["'])rtl\2""", re.I,
)

# The three CSS properties that carry reading direction, and what each becomes
# when an RTL book is translated into an LTR language.
#
#   direction      — bidi base direction. Means nothing else; safe to flip.
#   text-align     — `start` rather than `left`: the rule meant "the edge the
#                    reader starts at", which is what `start` says literally.
#                    A rule that genuinely wanted the far edge said `end` or
#                    was already mirrored by the same flip.
#   writing-mode   — `rl-tb` is horizontal RTL. NOT `vertical-rl`, which is
#                    vertical CJK typesetting and has nothing to do with bidi
#                    (D-599); it is deliberately absent from this table.
_RTL_CSS_FLIPS: tuple[tuple[re.Pattern[bytes], bytes], ...] = (
    (re.compile(rb"(direction\s*:\s*)rtl", re.I), rb"\1ltr"),
    (re.compile(rb"(text-align\s*:\s*)right", re.I), rb"\1start"),
    (re.compile(rb"(writing-mode\s*:\s*)rl-tb", re.I), rb"\1lr-tb"),
)


# Targets whose script can be set in vertical columns. A vertical source keeps
# its spine progression (D-599) and its `writing-mode` (below) only into one
# of these; into anything else both are undone.
_VERTICAL_CAPABLE = ("ja", "zh-Hans", "zh-Hant")

# `writing-mode` set to a vertical value, under any of the three spellings a
# Japanese or Chinese stylesheet carries it in (unprefixed, `-epub-` for
# EPUB 3.0 readers, `-webkit-` for Apple Books/Kobo). `tb-rl`/`tb-lr`/`tb` are
# the SVG 1.1 aliases WebKit still honours as vertical-rl/-lr.
_VERTICAL_WRITING_MODE_RE = re.compile(
    rb"((?:-epub-|-webkit-)?writing-mode\s*:\s*)"
    rb"(?:vertical-rl|vertical-lr|tb-rl|tb-lr|tb)(?![\w-])",
    re.I,
)


def _horizontalize(content: bytes) -> bytes:
    """Rewrite every vertical `writing-mode` in a stylesheet or document to
    `horizontal-tb`. Works on the bytes for the same reason
    `_flip_rtl_source_to_ltr` does: the value can sit in a .css file, a
    `<style>` block in a head that `reinject_original_head` restores
    verbatim, or a `style=""` attribute, and one substitution reaches all
    three without a parse/serialise round-trip."""
    return _VERTICAL_WRITING_MODE_RE.sub(rb"\1horizontal-tb", content)


def _read_language_from_zip(zf: zipfile.ZipFile) -> str | None:
    """The first `dc:language` of the OPF in an open EPUB zip, or None."""
    try:
        container = etree.fromstring(zf.read("META-INF/container.xml"))
        ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
        rootfile = container.xpath("string(//c:rootfile/@full-path)", namespaces=ns)
        opf = etree.fromstring(zf.read(rootfile))
    except (KeyError, zipfile.BadZipFile, etree.XMLSyntaxError, ValueError):
        return None
    value = opf.xpath("string(//dc:language[1])", namespaces={"dc": _DC_NS})
    return value.strip() or None


def _target_sets_vertically(language: str | None) -> bool:
    """Can a book declaring `language` keep vertical columns? Unknown → yes,
    so a book whose OPF cannot be read is left exactly as it was."""
    if not language:
        return True
    code = language.replace("_", "-")
    base = code.split("-", 1)[0].lower()
    return code in _VERTICAL_CAPABLE or base in ("ja", "zh")


def _source_is_rtl(book: Book) -> bool:
    """Did this book arrive written right-to-left?

    Read BEFORE `dc:language` is replaced with the target — after that the
    source language is gone from the object entirely.
    """
    entries = (book.metadata.get(_DC_NS) or {}).get("language") or []
    for value, _attrs in entries:
        code = str(value or "").strip().lower().replace("_", "-")
        if code.split("-", 1)[0] in _RTL_BCP47_CODES:
            return True
    return False


def _flip_rtl_source_to_ltr(book: Book) -> tuple[int, int]:
    """Neutralise the SOURCE's reading direction in a book being translated
    into a left-to-right language. Returns (documents, stylesheets) changed.

    Called only when the source is RTL and the target is not — see
    `apply_translation_metadata`. Every other combination is left alone, which
    is what keeps this away from the CJK, Korean and Vietnamese books whose
    stylesheets also say `text-align: right` for reasons that have nothing to
    do with bidi (measured 6/6 in docs/RTL_AND_POLISH_GATE_INVESTIGATION.md).

    Direction does not live in one place. `apply_translation_metadata` handles
    the spine and the root `<html>`; those were fixed in D-599 and were not
    enough. A real Hebrew novel carries `dir="rtl"` on **2 236 individual
    `<p>` elements**, which survive translation untouched because only the root
    is rebuilt on write; a real Arabic novel carries no `dir` and no spine
    direction at all and instead holds **~180 `direction: rtl` rules** in a
    stylesheet that `reinject_heads_in_output_epub` restores verbatim. Either
    one alone right-justifies the finished English text.

    The document pass strips the attribute rather than setting `dir="ltr"`:
    LTR is already the default, and an absent attribute cannot disagree with
    the root. It is a regex on the serialised bytes, not a parse — a
    parse/serialise round-trip over every chapter would put entity handling
    (D-600) and whitespace at risk to remove one attribute.

    Physical box properties (`float: right`, `margin-left`, `padding-right`)
    are deliberately NOT flipped. They mirror layout, not text direction, and
    a wrong guess moves images and drop-caps in a book whose prose is by then
    already correct.
    """
    docs_changed = 0
    for item in documents(book):
        content = item.get_content()
        if not content:
            continue
        flipped, n = _INNER_DIR_RTL_RE.subn(rb"\1", content)
        if n:
            item.set_content(flipped)
            docs_changed += 1

    styles_changed = 0
    for item in stylesheets(book):
        content = item.get_content()
        if not content:
            continue
        flipped = content
        for pattern, repl in _RTL_CSS_FLIPS:
            flipped = pattern.sub(repl, flipped)
        if flipped != content:
            item.set_content(flipped)
            styles_changed += 1

    if docs_changed or styles_changed:
        logger.info(
            "RTL source -> LTR target: neutralised direction in %d document(s) "
            "and %d stylesheet(s)", docs_changed, styles_changed,
        )
    return docs_changed, styles_changed


def apply_translation_metadata(
    book: Book, target_language: str
) -> None:
    """Update output-EPUB DC metadata to reflect the translation.

    Two DC fields are written so the rebuilt EPUB declares itself
    correctly to readers, screen readers, and validators:

      * `<dc:language>` — replaced with `target_language`. Existing
        language entries (typically the source language inherited from
        ebooklib's read-pass) are dropped. Without this, readers apply
        wrong-language hyphenation, screen readers pick the wrong voice,
        and epubcheck flags inconsistency between declared language and
        content.
      * `<dc:contributor>Libyx</dc:contributor>` — appended
        once without an `opf:role` attribute (EPUB 3.3 only allows `dir`,
        `id`, `xml:lang` on dc:contributor; the role is implicit from
        context and explicit in the colophon page). Existing
        creator/contributor entries are preserved (a multilingual source
        may already carry a previous human translator). Identity of the
        specific LLM is intentionally NOT encoded here: model attribution
        belongs in the colophon page, not in OPF metadata where downstream
        tools may parse it.

    A third field, `<meta property="dcterms:modified">`, is mandated by
    EPUB 3 spec. ebooklib's `write_epub` always emits exactly one such
    row from its own `mtime` option (or `datetime.datetime.now()` if
    unset) and *skips* any dcterms:modified entry it finds in
    `book.metadata` (see `EpubWriter._write_opf_metadata`). Manipulating
    the dict for that field would therefore be dead code — instead,
    `epub_safe_write` passes `mtime=datetime.now(timezone.utc)` so the
    auto-emitted row is a correct UTC timestamp regardless of worker
    timezone.

    Idempotent: running this twice on the same book yields exactly one
    Libyx contributor and the same single language row. Safe
    to call multiple times during the same write cycle.

    `book.language` (the convenience attribute on EpubBook) is also set
    so any ebooklib helper that reads it directly sees the new value.
    """
    # 0. Source direction, read while `dc:language` still holds it. A Hebrew
    #    or Arabic source translated into an LTR language ships its own
    #    reading direction on individual elements and in its stylesheet, and
    #    neither is reached by the spine/root work below — see
    #    `_flip_rtl_source_to_ltr`. Runs first because step 1 overwrites the
    #    only record of what the source language was.
    lang_code = _ENGLISH_TO_BCP47.get(target_language, target_language)
    if _source_is_rtl(book) and lang_code not in _RTL_BCP47_CODES:
        _flip_rtl_source_to_ltr(book)

    # 1. dc:language — replace, not append. ebooklib's set_language()
    #    appends, which would leave both source and target language in
    #    the OPF and let readers pick whichever they encounter first.
    #    EPUB 3 spec requires a BCP-47 code ("ar", "sv", …), not the
    #    English name used internally. Fall back to the English name for
    #    any language not yet in the map (graceful degradation).
    book.metadata.setdefault(_DC_NS, {})["language"] = [
        (lang_code, {})
    ]
    book.language = lang_code

    # 1b. Spine reading direction for RTL targets. ebooklib serialises
    #     `book.direction` as the spine's `page-progression-direction`
    #     (write option `spine_direction` defaults True). This is the
    #     book-level counterpart to the per-document `dir="rtl"` on <html>;
    #     both are needed for correct RTL rendering (EPUB 3.3 §5.7.1).
    #
    #     The per-document half does NOT survive on its own: ebooklib's
    #     `EpubHtml.get_content()` rebuilds the root <html> on write and only
    #     re-emits `dir` from `item.direction`, so the attribute
    #     `_apply_output_language` set on the chapter tree was dropped from
    #     every shipped document (docs/I18N_INVESTIGATION.md F3.2). Setting the
    #     item attribute here is what actually reaches the file.
    #
    #     An LTR target CLEARS the spine direction, because ebooklib reads the
    #     SOURCE spine's page-progression-direction into `book.direction` on
    #     open and an Arabic book translated into Swedish shipped with an RTL
    #     spine (F3.3).
    #
    #     …with one carve-out, measured rather than assumed. `rtl` page
    #     progression has a SECOND meaning that has nothing to do with bidi:
    #     vertical CJK typesetting, where the columns run right to left. Of
    #     seven real non-Latin books, three carry `page-progression-direction`
    #     — and two of them are the Traditional-Chinese and Japanese ones,
    #     whose stylesheets say `writing-mode: vertical-rl`. Their CSS is
    #     restored verbatim by `reinject_heads_in_output_epub`, so clearing the
    #     spine would leave vertical columns paging the wrong way. The source's
    #     own direction is therefore kept when the target is a script that can
    #     be set vertically, and only then.
    if lang_code in _RTL_BCP47_CODES:
        direction = "rtl"
    elif lang_code in _VERTICAL_CAPABLE:
        direction = book.direction          # inherit: may be vertical rtl
    else:
        direction = None
    book.set_direction(direction)
    # `lang` on the same root comes from `item.lang or book.language`; an item
    # that carries its own source `lang` would ship it, so it is set alongside
    # — but only to a real code: the unmapped fallback above is the English
    # name, and "lang=Swedish" is exactly what one pre-map book shipped with.
    #
    # `dir` on a document is BIDI base direction, which is not what the
    # vertical carve-out above is about — a vertical Japanese page is still
    # ltr text. So the per-document attribute follows the SCRIPT, never the
    # inherited spine value.
    code_known = lang_code in _ENGLISH_TO_BCP47.values()
    doc_direction = "rtl" if lang_code in _RTL_BCP47_CODES else None
    for item in documents(book):
        item.direction = doc_direction
        if code_known:
            item.lang = lang_code

    # 2. dc:contributor — idempotent add. Preserve every existing entry,
    #    including ones that came in from the source EPUB (e.g. the
    #    original publisher's translator on a multilingual book).
    contributors = book.metadata.setdefault(_DC_NS, {}).setdefault(
        "contributor", []
    )
    already_present = any(
        value == _TRANSLATOR_NAME
        for value, _others in contributors
    )
    if not already_present:
        contributors.append((_TRANSLATOR_NAME, {}))


# Prefix-vocabularies that ebooklib declares in the serialised output:
# - xmlns:dc and xmlns:opf are emitted as namespace declarations on <metadata>
# - rendition: is declared via prefix="rendition: ..." on <package>
# - dcterms:, marc:, schema:, a11y:, media:, xsd: are EPUB 3.3 registered
#   vocabularies (listed in the spec's "prefix attribute" section); epubcheck
#   accepts them without an explicit declaration.
# Any other prefix (calibre:, ibooks:, tdm:, ...) is proprietary. ebooklib
# drops the source EPUB's `prefix="..."` declaration on rewrite, so these
# show up as OPF-028 "Undeclared prefix" errors in epubcheck.
_EPUB3_KNOWN_PREFIXES: frozenset[str] = frozenset({
    "dc", "dcterms", "opf", "rendition",
    "marc", "schema", "a11y", "media", "xsd",
})


def _strip_proprietary_meta(book: Book) -> None:
    """Remove OPF meta properties whose prefix ebooklib does not declare,
    and strip EPUB 2-style opf: namespace attributes from DC elements.

    Source EPUBs may carry `<meta property="calibre:...">`, `<meta
    property="ibooks:...">`, `<meta property="tdm:...">`, etc. whose
    prefixes are declared on `<package prefix="...">`. ebooklib drops
    that `prefix` attribute when re-serialising, leaving the properties
    undeclared. epubcheck OPF-028 fires for each undeclared prefix.

    EPUB 2 source books may also carry attributes like `opf:file-as` and
    `opf:role` on `<dc:creator>` / `<dc:contributor>` elements. EPUB 3.3
    only allows `dir`, `id`, and `xml:lang` on DC elements; epubcheck
    RSC-005 fires for each such attribute in the output.

    Called unconditionally from epub_safe_write before every write.
    """
    # 1. Strip undeclared <meta property="prefix:..."> entries.
    opf_meta = book.metadata.get(_OPF_NS, {}).get(None)
    if opf_meta:
        def _keep(attrs: dict) -> bool:
            prop = (attrs or {}).get("property", "")
            if ":" not in prop:
                return True  # bareword property — always safe
            prefix = prop.split(":", 1)[0]
            return prefix in _EPUB3_KNOWN_PREFIXES

        book.metadata[_OPF_NS][None] = [
            (val, attrs) for val, attrs in opf_meta if _keep(attrs)
        ]

    # 2. Strip opf:-namespace attributes from DC elements. ebooklib stores
    #    EPUB 2 attributes like opf:file-as / opf:role as Clark-notation
    #    keys in the attrs dict; they are invalid on DC elements in EPUB 3.3.
    _opf_prefix = f"{{{_OPF_NS}}}"
    dc_meta = book.metadata.get(_DC_NS, {})
    for field_items in dc_meta.values():
        for i, (val, attrs) in enumerate(field_items):
            if attrs and any(k.startswith(_opf_prefix) for k in attrs):
                field_items[i] = (val, {
                    k: v for k, v in attrs.items()
                    if not k.startswith(_opf_prefix)
                })


def _fix_toc_titles_from_nav(book: Book) -> None:
    """Recover full TOC titles lost when nav.xhtml uses inline HTML inside <a>.

    Some publishers style chapter headings with inline elements for typographic
    effects, e.g. C<small>HAPTER</small> 1. ebooklib's nav parser only reads
    the direct text node of each <a> ("C"), so book.toc ends up with truncated
    titles. The nav item's raw bytes are still intact; we re-parse them with
    lxml itertext() to get the full concatenated text and patch book.toc in
    place before writing.

    Safe no-op when: no nav item exists (EPUB2-only books), nav bytes are
    empty, or all titles already match (no inline children present).
    """
    nav_item = None
    for item in book.get_items():
        if is_nav(item):
            nav_item = item
            break
    if nav_item is None:
        return

    nav_bytes = nav_item.get_content()
    if not nav_bytes:
        return

    try:
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        root = etree.fromstring(nav_bytes, parser)
    except Exception:
        return
    if root is None:
        return

    # Build lookup: nav-href → full text.
    # Two keys per entry so we can match against book.toc hrefs that have a
    # different directory prefix (ebooklib prepends the nav item's folder,
    # e.g. nav.xhtml stores "ch1.xhtml#a" but book.toc has "text/ch1.xhtml#a").
    #   key 1 — href as-is from nav ("ch1.xhtml#anchor")
    #   key 2 — basename + fragment  ("ch1.xhtml#anchor")  ← same when no dir
    # Deliberately NOT indexing by bare basename (without fragment): that would
    # map every anchor in the same file to the chapter title and clobber
    # sub-section entries.
    href_to_text: dict[str, str] = {}
    for a in root.xpath("//*[local-name()='a']"):
        href = (a.get("href") or "").strip()
        if not href:
            continue
        full = "".join(a.itertext()).strip()
        if not full:
            continue
        href_to_text[href] = full
        base_frag = href.rsplit("/", 1)[-1]   # keeps fragment
        href_to_text.setdefault(base_frag, full)

    if not href_to_text:
        return

    def _lookup(href: str) -> str | None:
        if not href:
            return None
        # 1. Exact match (same path convention)
        if href in href_to_text:
            return href_to_text[href]
        # 2. Basename+fragment match (different dir prefix — the common case)
        base_frag = href.rsplit("/", 1)[-1]
        if base_frag in href_to_text:
            return href_to_text[base_frag]
        # 3. No-fragment fallback — only when the toc href itself has no
        #    fragment (avoids clobbering anchored sub-section entries with
        #    the wrong chapter title).
        if "#" not in href:
            return href_to_text.get(href.rsplit("/", 1)[-1])
        return None

    def _fix(entries) -> None:
        for entry in entries:
            full = _lookup(entry.href or "")
            if full and full != entry.title:
                entry.title = full
            if isinstance(entry, TocHeading):
                _fix(entry.children)

    _fix(book.toc)


def _fix_nav_path_separators(epub_path: Path) -> None:
    """Fix Windows backslashes in nav.xhtml href attributes.

    ebooklib calls os.path.relpath() when building the nav.xhtml TOC, which
    returns backslashes on Windows. These are invalid URI separators per the
    EPUB spec (RFC 3986) and break chapter navigation on Kobo and other readers.
    toc.ncx is unaffected — this is specific to the EPUB3 nav document.
    """
    with zipfile.ZipFile(epub_path, "r") as zf:
        nav_name = next(
            (info.filename for info in zf.infolist()
             if info.filename.lower().endswith("nav.xhtml")),
            None,
        )
        if nav_name is None:
            return
        original = zf.read(nav_name)

    fixed = re.sub(
        rb'href="([^"]*)"',
        lambda m: b'href="' + m.group(1).replace(b"\\", b"/") + b'"',
        original,
    )
    if fixed == original:
        return

    tmp_path = epub_path.with_suffix(epub_path.suffix + ".nav.tmp")
    try:
        with zipfile.ZipFile(epub_path, "r") as zf_in, \
             zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf_out:
            for info in zf_in.infolist():
                if info.filename == "mimetype":
                    # `date_time` carried like every other entry's: the pin
                    # in `write_book` stamps the whole archive, and a rewriter
                    # that re-mints this one header puts the wall clock back
                    # into one entry of every book it touches (D-645).
                    zf_out.writestr(
                        zipfile.ZipInfo("mimetype", date_time=info.date_time),
                        zf_in.read("mimetype"),
                        compress_type=zipfile.ZIP_STORED,
                    )
                    break
            for info in zf_in.infolist():
                if info.filename == "mimetype":
                    continue
                data = fixed if info.filename == nav_name else zf_in.read(info.filename)
                out_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                out_info.compress_type = info.compress_type
                out_info.external_attr = info.external_attr
                zf_out.writestr(out_info, data)
        os.replace(tmp_path, epub_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _first_spine_document(book: Book) -> Any | None:
    """The document a synthesised table of contents should point at.

    Spine order, not manifest order, because that is the order the reader will
    meet the book in. The spine holds `(idref, linear)` tuples after a read and
    bare ids or items on a book we built (`pdf_epub.py`), so both are resolved;
    a document the spine does not mention falls to the end rather than out.
    """
    order: dict[str, int] = {}
    for pos, entry in enumerate(getattr(book, "spine", []) or []):
        raw = entry[0] if isinstance(entry, tuple) else entry
        key = raw if isinstance(raw, str) else getattr(raw, "id", None)
        if key is not None:
            order.setdefault(key, pos)
    docs = [d for d in documents(book) if not is_nav(d)]
    if not docs:
        return None
    return min(docs, key=lambda d: order.get(d.get_id(), len(order) + 1))


def names_a_chapter(heading: str) -> bool:
    """Whether a body heading is plausibly the chapter's name (D-635).

    The rule is one clause: **a heading containing no letter, in any script, is
    not a chapter name.** It was derived from the 36 books whose synthesised
    entry currently takes a heading, not invented and then asserted. Classified
    by hand, those 36 are 21 real chapter or section titles, 9 bare numerals, 3
    structural labels (`Part 1`, `Chapter 1`, `ACT I`), 2 short words and one
    typographic ornament — a scene-break asterism that is, today, the entire
    table of contents of that book's preview.

    Against that classification the rule rejects **10 of 36 with 0 false
    positives and 0 false negatives** [measured 2026-09-08]. It keeps every
    structural label, which is deliberate: the fallback is a string that names
    nothing at all, so `Part 1` is worth more than `Start of book` and a
    mediocre real title is worth more than either.

    **Language-agnostic by construction.** The test is Unicode category `L`,
    which is true of CJK ideographs (`Lo`), Arabic and Hebrew letters (`Lo`),
    Cyrillic, Greek and Devanagari alike — so a one-character Chinese chapter
    title such as 序 passes, while `263` and `*   *   *` do not, in any target.
    A length threshold would not have this property and is deliberately not
    used: the shortest legitimate heading in the sample is three characters in
    Latin script and could be one in CJK.

    **What is deliberately NOT rejected: a bare roman numeral.** It fires on 0
    of the 36, so it would ship on no evidence, and the letters it is made of
    spell ordinary words — `CIVIL`, `MIX`, `MILD`, `DIM` and `LID` are all
    made only of I, V, X, L, C, D and M, and each would be discarded as a
    numeral. A rule with a measurable false-positive rate and a measured
    true-positive rate of zero is not worth having.
    """
    return any(unicodedata.category(ch).startswith("L") for ch in heading)


def book_title_of(book: Book) -> str:
    """The book's own `dc:title`, stripped, or `""` if it has none worth using.

    Separate from `app.storage`'s metadata reader because that one opens the
    file when handed no book and returns a three-field dict; this is called
    from inside the writer, where the book is already parsed and the only
    question is whether there is a usable string. Absent, empty and
    whitespace-only all answer `""`, so the caller has one falsy case rather
    than three.
    """
    try:
        meta = book.get_metadata("DC", "title")
    except Exception:  # noqa: BLE001 — no title is "no title", not a failed write
        return ""
    if not meta or not meta[0] or meta[0][0] is None:
        return ""
    return str(meta[0][0]).strip()


def _toc_entry_title(
    item: Any, target_language: str | None, book_title: str = "",
) -> str:
    """What to call the one entry in a synthesised table of contents.

    The document's own `<title>` first, then its first heading **if that heading
    plausibly names a chapter** (D-635, `names_a_chapter`), then the book's own
    `dc:title` (D-636), then a localised generic. **Never the file name**:
    `chapter_0007.xhtml` as the only line of a book's table of contents is worse
    than a generic word, and it is what a naive fallback would have shipped to
    every preview this guard fires on.

    Measured over the 192 books that reach the guard [2026-09-08, all 1 003]:
    the `<title>` never survives ebooklib's read (0 books — `EpubHtml.title` is
    empty unless a nav document named it), a plausible heading is found in 26,
    and the remaining **166** reach `dc:title`, which is present and non-blank
    for 192 of 192. The `<title>` link is kept as the first of the chain anyway
    because a book we built ourselves does set it, and because the order is the
    one a reader would expect rather than the one today's parser happens to
    fill.

    **Why `dc:title` beats the generic, given that it names the book and not
    the chapter.** Because the string is not confined to the table of contents.
    A one-entry TOC maps *every* page to that entry, so KOReader reads it back
    out for the chapter of every highlight, bookmark, annotation and search hit,
    and — for a reader who has enabled the footer item — on every page
    (`docs/READER_BEHAVIOUR_INVESTIGATION.md`). "Start of book" is therefore
    false from page two onward, where the book's own name is true throughout.
    The generic is not the honest option; it is the wrong one worn plainly.

    The generic stays as the last link, for a book with no `dc:title` at all.
    None exists in today's corpus, which is exactly why the link is kept:
    an empty entry title is what D-619 was built to prevent.
    """
    title = (getattr(item, "title", "") or "").strip()
    if title:
        return title
    heading = _extract_title(item)
    if heading and names_a_chapter(heading):
        return heading
    if book_title:
        return book_title
    from app.colophon import _get_l10n, _label

    return _label(_get_l10n(target_language or "English"), "toc_start")


def _synthesise_minimal_toc(
    book: Book, path: Path, target_language: str | None,
) -> None:
    """Give a book with no table of contents a one-entry one, and say so.

    A falsy `book.toc` is not a book without navigation — it is a book whose
    navigation the writer is about to emit as `<navMap/>` and an empty `<ol/>`.
    epubcheck rejects both (`element "navMap" incomplete`, `element "ol"
    incomplete`), and re-reading that file yields the bare `Link` of D-618, so
    the next write of it used to die. Measured on an EPUB 3 source: today's
    output has 2 errors, dropping the NCX leaves 1 (the nav document is
    mandatory, so removing the NCX cannot reach its empty `<ol/>`), and a
    single real entry is the only variant that reaches 0.

    Not silent. The one-chapter preview empties the TOC for 139 of 1 003 books
    through `prune_toc_to_href` (re-measured 2026-09-08; a further 53 arrive
    with empty navigation already, for 192 reaching this guard), which is
    legitimate, but a table of contents
    that empties itself is otherwise a bug in whoever emptied it — and a guard
    that quietly repaired it would hide the next one. The caller's frame is
    named because "which code path emptied it" is the only question worth
    asking when this fires.
    """
    first = _first_spine_document(book)
    if first is None:
        logger.warning(
            "%s reached the writer with no table of contents AND no spine "
            "document to point one at — writing an empty navigation, which "
            "epubcheck rejects", path,
        )
        return
    caller = sys._getframe(2)
    # `get_name()` is the DECODED zip path (D-480), and a TOC href is a URI: a
    # book whose file names carry a space would otherwise gain one more RSC-020
    # from the entry we minted. Measured: 2 of 15 sampled previews did, both
    # already carrying dozens of the same error from their own manifest — ours
    # is the one we can spell correctly.
    book.toc = [TocLeaf(quote(first.get_name(), safe="/"),
                        _toc_entry_title(first, target_language,
                                         book_title_of(book)),
                        "libyx_toc_start")]
    logger.warning(
        "%s had an empty table of contents at write time (emptied by %s:%d in "
        "%s) — synthesised a single entry pointing at %r, because an empty "
        "<navMap/> is invalid EPUB and re-reads as a malformed TOC",
        path, Path(caller.f_code.co_filename).name, caller.f_lineno,
        caller.f_code.co_name, first.get_name(),
    )


#: The DOCTYPE an EPUB 2 content document must carry. EPUB 3 uses the HTML5
#: `<!DOCTYPE html>`; OPF 2.0.1 books are XHTML 1.1 and epubcheck rejects the
#: short form with `HTM-004`.
_XHTML11_DOCTYPE = ('<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
                    '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">')


def log_skipped_documents(step: str, target: object, skipped: list[str]) -> None:
    """Say out loud that a step skipped documents it could not parse.

    **A skip that nobody hears is how `*text*` reached a reader** (D-658).
    `app.translator._parse_xhtml` is strict XML and returns `None`, and three
    post-write steps treated that as "nothing to do here": asterisk
    normalisation, quote typography and the fidelity receipt. One book of 85
    had every chapter skipped by the asterisk pass and shipped its markdown
    emphasis as literal asterisks, with nothing in the log.

    **Repairing the markup was declined** — it is the publisher's, and
    rewriting it has been turned down three times. So the content passes
    through untouched and the skip is announced instead: the book, the step,
    the count, and up to three document names. Once per book per step, not
    once per document, because a book with 400 unparsable chapters should cost
    one line and still be legible.
    """
    if not skipped:
        return
    shown = ", ".join(skipped[:3]) + ("…" if len(skipped) > 3 else "")
    logger.warning(
        "%s: %s skipped %d document(s) that are not well-formed XML — their "
        "content is delivered unchanged, not repaired: %s",
        target, step, len(skipped), shown,
    )


def fit_injected_page(xhtml: str, book: Book) -> str:
    """Rewrite a page Libyx generated into the source book's EPUB version.

    **The rule this enforces is one line: everything Libyx injects must be
    written in the version the source declares.** Libyx adds three pages and a
    stylesheet to books it delivers — the colophon, the translation-notes
    afterword, the bilingual CSS — and every one of them was authored as EPUB
    3. That was invisible while the backend silently rewrote `<package
    version>` to `3.0` on the way out, because the EPUB 3 page then sat in an
    EPUB 3 book. Keeping the publisher's version is the point of the
    replacement (D-649), and it makes the mismatch real: epubcheck reports
    `HTM-004` on the colophon in 30 of 85 replayed books
    `[measured 2026-09-08]`.

    Only the DOCTYPE differs today, which is why this function is small. It is
    a function rather than three inline branches so that the *rule* has a name
    and one place to grow — `docs/EPUB_BACKEND_CONTRACT.md` carries the table
    of every injection site and whether it is version-aware.

    A book with no `version` attribute is one nobody read from a file (the
    PDF builders construct theirs), and those are EPUB 3 by construction, so
    the EPUB 3 form is the right default.
    """
    if not str(getattr(book, "version", "") or "").startswith("2"):
        return xhtml
    return xhtml.replace("<!DOCTYPE html>", _XHTML11_DOCTYPE, 1)


def epub_safe_write(
    book: Book,
    path: str | Path,
    *,
    target_language: str | None = None,
    page_list: bool = True,
) -> None:
    """Write `book` to `path`, ensuring TOC uids exist first.

    NOTE: ebooklib's write_epub() strips <head> children (title, link,
    meta) from every chapter as it writes. Any caller that produces an
    EPUB intended for end-user delivery must call
    `reinject_heads_in_output_epub(path, source_epub_path, ...)` after
    this returns to restore those elements. Without it, stylesheets and
    metadata are silently dropped. See commit 67de2b9 for the original
    fix; subsequent commits closed gaps in batch/preview/post-normalize
    paths.

    Single source of truth for "save an EpubBook safely" — every
    production write site should call this instead of
    `epub.write_epub(...)` directly. Without the ensure_toc_uids step,
    ebooklib's NCX writer crashes on books with TOC items missing uids
    (common on EPUB-3 outputs that lack an explicit NCX).

    The write is atomic: ebooklib first writes the EPUB to a sibling
    `.tmp` path, then `os.replace` swaps it into place. A worker crash
    mid-write therefore leaves either the previous version or no file at
    all — never a half-written zip that fails on subsequent reads. Same
    pattern as `app.storage.write_bytes_atomic`.

    `path` may be a Path or a str; both are accepted because the call
    sites are mixed.

    `target_language` (optional, kw-only): when given, calls
    `apply_translation_metadata(book, target_language)` immediately
    before writing — sets `<dc:language>`, adds the translator
    `<dc:contributor>` row, and refreshes `dcterms:modified`. All four
    production write sites (translate / batch / polish / post-normalize)
    pass this argument; callers that write a non-translation EPUB
    (test fixtures, future intermediate-state dumps) omit it and the
    metadata stays unchanged. Idempotent regardless of how many times
    `epub_safe_write` is invoked on the same in-memory book.
    """
    if target_language is not None:
        apply_translation_metadata(book, target_language)
    _strip_proprietary_meta(book)
    # Before the uid backfill, which walks what this may have just created.
    # `navigation_is_empty`, not `not book.toc`: a list holding only bare
    # Sections is non-empty and still writes <navMap/> (D-621).
    if navigation_is_empty(book.toc):
        _synthesise_minimal_toc(book, Path(path), target_language)
    ensure_toc_uids(book)
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    # Pass `mtime` so ebooklib's auto-emitted dcterms:modified is a
    # correct UTC timestamp. Without this, ebooklib falls back to a
    # naive `datetime.datetime.now()` formatted with a trailing 'Z' —
    # which mislabels local time as UTC on any worker not running in
    # UTC. Always passed (not gated on target_language) because the
    # mislabel is a bug regardless of whether we wrote translation
    # metadata.
    write_options = {"mtime": datetime.now(timezone.utc)}
    # `page_list=False` for a book Libyx SYNTHESIZED, which has no pagebreaks in
    # it at all. ebooklib builds its page-list nav from every element carrying an
    # `epub:type` AND an `id` (`ebooklib/utils.py:95`) without ever reading which
    # type — so the moment a converted paper's footnotes became real
    # `<aside epub:type="footnote" id="fn3">` elements, all 65 of them were
    # written into nav.xhtml as pages, and the navigation document went from a
    # six-line table of contents to 18 KB. A delivered translation keeps the
    # default: a real book's pagebreak spans are the thing that list is FOR, and
    # dropping them would take a reader's page numbers away.
    write_options["epub3_pages"] = page_list
    write_book(book, tmp, modified=write_options["mtime"], page_list=page_list)
    # The check that used to stand here is inside `write_book` now (D-631):
    # ebooklib swallows every write failure, so a missing output folder
    # surfaced as a zipfile error inside a function whose job is fixing nav
    # path separators. Raising at the backend means every caller gets it, not
    # just this one — the behaviour here is unchanged, including the message
    # and the errno.
    _fix_nav_path_separators(tmp)
    os.replace(tmp, path)


# ── <head> reinjection (ebooklib drops <head> children on read_epub) ────────


@lru_cache(maxsize=8)
def _opf_base_dir(source_epub_path_str: str) -> str:
    """Read META-INF/container.xml and return the OPF directory prefix
    (e.g. "OEBPS/" or "" when the OPF sits at the zip root).

    ebooklib's `item.get_name()` returns the manifest-relative href
    (e.g. "Text/cover.xhtml"); zip namelist uses the absolute path
    inside the archive (e.g. "OEBPS/Text/cover.xhtml"). To map between
    them we need the OPF directory.

    Cached because every rebuild calls `reinject_original_head` once
    per chapter against the same source EPUB.
    """
    try:
        with zipfile.ZipFile(source_epub_path_str) as zf:
            container = zf.read("META-INF/container.xml")
    except (zipfile.BadZipFile, KeyError, OSError):
        return ""
    try:
        tree = etree.fromstring(container)
    except etree.XMLSyntaxError:
        return ""
    ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
    rootfile = tree.xpath("string(//c:rootfile/@full-path)", namespaces=ns)
    if not rootfile or "/" not in rootfile:
        return ""
    return rootfile.rsplit("/", 1)[0] + "/"


def _parse_xhtml_for_head(data: bytes) -> etree._Element | None:
    """Parse XHTML bytes for head-reinjection. Strict XML first, HTML
    fallback. Returns None if neither parser succeeds.

    Intentionally duplicated from `app.translator._parse_xhtml` to keep
    `app.epub` independent of the translator module.

    **The HTML fallback is told the encoding, and the missing argument
    corrupted delivered books** (D-658). `etree.HTMLParser()` with no encoding
    guesses, and on a chapter with no declaration it guesses latin-1: the
    UTF-8 bytes of `–` (`e2 80 93`) come back as three characters and are
    re-serialised as six. Measured over the replay: **6 of 85 books, 827
    occurrences; the other backend's arm has 0** `[measured 2026-09-08]`.

    It was invisible for as long as it existed, because the fallback only runs
    on markup the strict parser rejects, and until D-657 the other backend
    re-serialised every document on read — so what reached this function had
    already been through a parser that normalised it. The replacement hands
    over the publisher's bytes, and the guess started happening.
    """
    try:
        return etree.fromstring(
            data, etree.XMLParser(resolve_entities=False, no_network=True),
        )
    except Exception:
        pass
    try:
        return etree.fromstring(
            data, etree.HTMLParser(encoding="utf-8"),
        )
    except Exception:
        return None


def reinject_original_head(
    translated_xhtml: bytes,
    source_epub_path: Path | str,
    item_name: str,
) -> bytes:
    """Restore the source EPUB's `<head>` children into a translated chapter.

    `ebooklib.epub.read_epub()` normalizes XHTML on load and drops the
    contents of `<head>` (title, link, meta). Chapters round-tripped
    through `item.get_content()` therefore have `<head/>` empty, and the
    rebuild loop writes that empty head into the output EPUB — losing
    every linked stylesheet and breaking original typography.

    This helper opens the source EPUB as a raw zip, reads the matching
    chapter, parses both XHTMLs, and copies the source's `<head>`
    children onto the translated chapter's `<head>` element (preserving
    any attributes the translated `<head>` already has). Returns
    serialized bytes.

    Returns `translated_xhtml` unchanged (no logging) when:
      * the source item is absent from the zip (e.g. colophon and other
        generated chapters)
      * the source `<head>` is empty (nothing to inject)

    Logs WARNING and returns `translated_xhtml` unchanged when:
      * the zip is unreadable
      * either XHTML fails to parse
      * the translated XHTML has no `<head>` element
    """
    source_path = str(source_epub_path)
    opf_base = _opf_base_dir(source_path)
    candidates = []
    if opf_base:
        candidates.append(opf_base + item_name)
    candidates.append(item_name)

    source_bytes: bytes | None = None
    try:
        with zipfile.ZipFile(source_path) as zf:
            for cand in candidates:
                try:
                    source_bytes = zf.read(cand)
                    break
                except KeyError:
                    continue
            if source_bytes is None:
                # Last-resort suffix match — handles unusual manifests where
                # the OPF base doesn't account for the full nesting.
                needle = "/" + item_name
                for n in zf.namelist():
                    if n.endswith(needle):
                        source_bytes = zf.read(n)
                        break
    except (zipfile.BadZipFile, OSError) as exc:
        logger.warning(
            "reinject_original_head: zip access failed for %s: %s",
            source_path, exc,
        )
        return translated_xhtml

    if source_bytes is None:
        # Generated chapter (e.g. colophon) — no source to copy from.
        return translated_xhtml

    source_root = _parse_xhtml_for_head(source_bytes)
    if source_root is None:
        logger.warning(
            "reinject_original_head: failed to parse source XHTML for %r",
            item_name,
        )
        return translated_xhtml

    ns = {"x": _XHTML_NS}
    source_heads = (
        source_root.xpath("//x:head", namespaces=ns)
        or source_root.xpath("//head")
    )
    if not source_heads or len(source_heads[0]) == 0:
        # Source itself has no head content — nothing useful to inject.
        return translated_xhtml
    source_head = source_heads[0]

    translated_root = _parse_xhtml_for_head(translated_xhtml)
    if translated_root is None:
        logger.warning(
            "reinject_original_head: failed to parse translated XHTML for %r",
            item_name,
        )
        return translated_xhtml

    translated_heads = (
        translated_root.xpath("//x:head", namespaces=ns)
        or translated_root.xpath("//head")
    )
    if not translated_heads:
        logger.warning(
            "reinject_original_head: translated XHTML has no <head> for %r",
            item_name,
        )
        return translated_xhtml
    translated_head = translated_heads[0]

    # Swap children: keep the translated head's own attributes, replace
    # its content with deep-copies of the source head's children.
    for child in list(translated_head):
        translated_head.remove(child)
    translated_head.text = source_head.text
    for child in source_head:
        translated_head.append(deepcopy(child))

    return etree.tostring(
        translated_root,
        encoding="utf-8",
        method="xml",
        pretty_print=False,
        xml_declaration=False,
    )


_XHTML_EXTENSIONS = (".xhtml", ".html", ".htm")


def _inject_extra_css_links(
    xhtml_bytes: bytes,
    css_hrefs: list[str],
) -> bytes:
    """Append `<link rel="stylesheet">` elements to `<head>`, idempotent
    against existing hrefs. Returns input unchanged on parse failure or
    missing `<head>`."""
    root = _parse_xhtml_for_head(xhtml_bytes)
    if root is None:
        return xhtml_bytes
    ns = {"x": _XHTML_NS}
    heads = root.xpath("//x:head", namespaces=ns) or root.xpath("//head")
    if not heads:
        return xhtml_bytes
    head = heads[0]
    ns_uri = head.nsmap.get(None, "")
    tag = f"{{{ns_uri}}}link" if ns_uri else "link"
    existing = {
        link.get("href")
        for link in (
            head.xpath("x:link[@rel='stylesheet']", namespaces=ns)
            or head.xpath("link[@rel='stylesheet']")
        )
    }
    added = False
    for href in css_hrefs:
        if href in existing:
            continue
        link = etree.SubElement(head, tag)
        link.set("rel", "stylesheet")
        link.set("type", "text/css")
        link.set("href", href)
        existing.add(href)
        added = True
    if not added:
        return xhtml_bytes
    return etree.tostring(
        root, encoding="utf-8", method="xml",
        pretty_print=False, xml_declaration=False,
    )


def _read_opf_base_from_zip(zf: zipfile.ZipFile) -> str | None:
    """Resolve OPF directory prefix (e.g. "EPUB/", "OEBPS/", or "") from
    an already-open zip's META-INF/container.xml. Returns None when the
    container is missing or malformed."""
    try:
        container = zf.read("META-INF/container.xml")
    except (KeyError, zipfile.BadZipFile):
        return None
    try:
        tree = etree.fromstring(container)
    except etree.XMLSyntaxError:
        return None
    ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
    rootfile = tree.xpath("string(//c:rootfile/@full-path)", namespaces=ns)
    if not rootfile:
        return None
    return rootfile.rsplit("/", 1)[0] + "/" if "/" in rootfile else ""


def reinject_heads_in_output_epub(
    output_epub_path: Path,
    source_epub_path: Path | str,
    *,
    extra_css_hrefs: list[str] | None = None,
) -> None:
    """Post-write zip patch — restore `<head>` contents in every chapter
    of `output_epub_path` from the matching source EPUB entries.

    `ebooklib.write_epub()` strips `<head>` children unconditionally
    when writing chapters. This wrapper undoes that loss by opening the
    just-written output zip, re-injecting the source's original `<head>`
    children into each chapter via `reinject_original_head`, and
    optionally appending extra `<link rel="stylesheet">` tags (e.g. the
    bilingual stylesheet) on top.

    `extra_css_hrefs` items are interpreted as OPF-relative paths
    (e.g. "libyx-bilingual.css"). The wrapper computes a chapter-
    relative href via posixpath.relpath against each chapter's
    directory, matching the convention `app.bilingual.css_href_for_chapter`
    already uses.

    Write is atomic: a tempfile in the output's directory is filled and
    then `os.replace`-d into place. On unrecoverable problems
    (missing container.xml, corrupt zip), logs ERROR and returns the
    output unchanged — never leaves a partial file on disk.

    Logs WARNING and continues for individual-chapter failures so a
    single malformed chapter cannot abort the whole patch.
    """
    extras = list(extra_css_hrefs or [])
    src_path = str(source_epub_path)
    # A vertical Japanese or Chinese source translated into English kept its
    # `writing-mode: vertical-rl`, so the English ran down the page in
    # columns. The spine half was already undone (D-599); the stylesheet half
    # is undone here, after the head restore, because that restore is what
    # writes the source's `<style>` blocks back — a fix on the book object
    # would reach the .css files but not those. Gated on the OUTPUT's
    # language, which is the target.
    horizontal = False

    try:
        with zipfile.ZipFile(output_epub_path, "r") as zf_in:
            opf_base = _read_opf_base_from_zip(zf_in)
            if opf_base is None:
                logger.error(
                    "reinject_heads_in_output_epub: cannot resolve OPF base "
                    "for %s — output left unchanged", output_epub_path,
                )
                return
            entries: list[zipfile.ZipInfo] = list(zf_in.infolist())
            patched_bytes: dict[str, bytes] = {}
            patched = 0
            horizontal = not _target_sets_vertically(_read_language_from_zip(zf_in))
            for info in entries:
                name = info.filename
                if horizontal and name.lower().endswith(".css"):
                    css = zf_in.read(name)
                    flipped = _horizontalize(css)
                    if flipped != css:
                        patched_bytes[name] = flipped
                    continue
                if not name.lower().endswith(_XHTML_EXTENSIONS):
                    continue
                if opf_base and not name.startswith(opf_base):
                    continue
                item_name = name[len(opf_base):] if opf_base else name
                try:
                    original_bytes = zf_in.read(name)
                except (KeyError, zipfile.BadZipFile) as exc:
                    logger.warning(
                        "reinject_heads_in_output_epub: cannot read %s: %s",
                        name, exc,
                    )
                    continue
                injected = reinject_original_head(
                    original_bytes, source_epub_path, item_name,
                )
                if extras:
                    chapter_dir = posixpath.dirname(item_name) or "."
                    rel_hrefs = [
                        posixpath.relpath(href, chapter_dir) for href in extras
                    ]
                    injected = _inject_extra_css_links(injected, rel_hrefs)
                if horizontal:
                    injected = _horizontalize(injected)
                if injected != original_bytes:
                    patched_bytes[name] = injected
                    patched += 1
    except (zipfile.BadZipFile, OSError) as exc:
        logger.error(
            "reinject_heads_in_output_epub: cannot open output %s: %s",
            output_epub_path, exc,
        )
        return

    if not patched_bytes:
        logger.info(
            "reinject_heads_in_output_epub: nothing to patch for %s "
            "(source heads empty or all chapters generated)",
            output_epub_path,
        )
        return

    # Atomic rewrite: same dir, replace via os.replace.
    output_epub_path = Path(output_epub_path)
    tmp_path = output_epub_path.with_suffix(output_epub_path.suffix + ".head.tmp")
    try:
        with zipfile.ZipFile(output_epub_path, "r") as zf_in, \
             zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf_out:
            # First entry must be `mimetype`, stored uncompressed, no extras —
            # required by the EPUB spec for magic-byte detection.
            for info in zf_in.infolist():
                if info.filename == "mimetype":
                    # `date_time` carried like every other entry's: the pin
                    # in `write_book` stamps the whole archive, and a rewriter
                    # that re-mints this one header puts the wall clock back
                    # into one entry of every book it touches (D-645).
                    zf_out.writestr(
                        zipfile.ZipInfo("mimetype", date_time=info.date_time),
                        zf_in.read("mimetype"),
                        compress_type=zipfile.ZIP_STORED,
                    )
                    break
            for info in zf_in.infolist():
                if info.filename == "mimetype":
                    continue
                data = patched_bytes.get(info.filename) or zf_in.read(info.filename)
                # Preserve compression flag of original where possible; default
                # to DEFLATE for patched entries.
                out_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                out_info.compress_type = info.compress_type
                out_info.external_attr = info.external_attr
                zf_out.writestr(out_info, data)
    except (zipfile.BadZipFile, OSError) as exc:
        logger.error(
            "reinject_heads_in_output_epub: write failed for %s: %s — "
            "leaving original output untouched", output_epub_path, exc,
        )
        try:
            tmp_path.unlink()
        except OSError:
            pass
        return

    os.replace(tmp_path, output_epub_path)
    logger.info(
        "reinject_heads_in_output_epub: patched %d chapter(s) in %s",
        patched, output_epub_path,
    )
