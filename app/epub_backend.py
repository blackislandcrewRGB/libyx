"""The single seam between the pipeline and the EPUB backend.

Libyx read and wrote EPUBs through ebooklib (AGPL-3.0) until 2026-09-09.
`docs/EBOOKLIB_REPLACEMENT_INVESTIGATION.md` measured that the library was a
correctness problem as well as a licence one, `docs/EPUB_BACKEND_CONTRACT.md`
wrote down what a backend has to do, and `app/epub_libyx.py` — a reader and
writer of our own on `zipfile` + `lxml` — met it stage by stage (D-615 →
D-670). This module was the switch between the two while both existed; now it
is the one door to the one backend, and ebooklib is not installed (D-671).

Everything that opens, builds, inspects or saves a book still goes through
the names below rather than importing `app.epub_libyx` directly. That is not
ceremony: the seam is where `book.toc` is guaranteed to hold owned entries,
where the vocabulary for what a manifest item is lives (`ItemKind`, D-648),
and where a second backend would plug in again if one were ever wanted. Every
function here is a one-line delegation, so the routing itself cannot change
behaviour.

What the names mean:

* `read_book` / `write_book` — open a file into a `Book`, save a `Book`.
  `app.epub.safe_read_epub` / `epub_safe_write` wrap these with the repairs
  and guards production needs; call those from pipeline code, and these only
  from the wrappers, tests and probes that want the raw backend.
* `new_book`, `new_document`, `new_resource`, `new_ncx`, `new_nav` — the
  constructors a from-scratch book or a test fixture needs.
* `ItemKind`, `item_kind`, `items_of_kind`, `documents`, `stylesheets`,
  `cover_images`, `images` and the `is_*` predicates — selection. `ItemKind`
  is Libyx's own vocabulary for what a manifest item is (D-648); the backend
  speaks it directly, so no caller knows a class hierarchy or an integer.
* `TocLeaf` / `TocHeading` / `TocEntry` and `from_backend` — the owned table
  of contents. `book.toc` holds these from `read_book` to `write_book`;
  `from_backend` normalises the shapes a stub or an older caller may still
  hand in (tuples, bare nodes, `None`). `TocLink` / `TocSection` are the two
  types under their pre-D-615 names, kept for the tests that spell them.
* `_entry_list` / `navigation_is_empty` — `book.toc` as a list, and whether
  anything in it will reach the written navigation (D-618, D-621).
* `BackendError` — what the backend raises for a bad or incomplete file.
* `pin_zip_timestamps` / `_pinned_date_time` — the archive clock (D-645),
  derived from the book so two runs of one book give one set of bytes.

The `Book`, `Document` and `Resource` Protocols at the bottom describe the
objects the backend returns, attribute by attribute, as the codebase uses
them. `tests/test_epub_libyx_backend.py` checks the backend against them,
because no type checker runs in CI.
"""
from __future__ import annotations

import errno
import hashlib
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterator, Protocol, runtime_checkable

# ── errors ──────────────────────────────────────────────────────────────────

class BackendError(Exception):
    """A backend refused a file: a bad zip, a missing container or OPF, a
    manifest entry the archive lacks.

    **A real class, not an alias** (D-668). It was an alias of ebooklib's
    exception, which made the one type callers are asked to catch a property
    of which backend happened to be selected. `app.epub_libyx.LibyxEpubError`
    inherits from it, so `except BackendError` is the seam's promise and not
    the backend's.
    """

# ── how an id is spelled ────────────────────────────────────────────────────

#: What an NCX `<navPoint id>` may hold after its first character. The
#: attribute is an XML `ID`, whose value must be an **NCName** — a Name with no
#: colon. `ncname_safe` adds Unicode letters on top of this ASCII core, which
#: is what a filename-derived stem can plausibly land in.
_NCNAME_CHAR = re.compile(r"[A-Za-z0-9_.\-]")


def ncname_safe(stem: str) -> str:
    """`stem` with every character an NCName may not hold replaced by `_`.

    **The spelling rule lives here so both backends use one** (D-649). It was
    in `app.epub`, next to the wrapper that mints ids for ebooklib's NCX
    writer, and a second backend that writes its own NCX would otherwise have
    needed its own copy — two rules for one question, drifting apart the first
    time either was touched.

    **`:` is excluded, and used not to be.** A Name may contain a colon; an
    `ID` may not, because it is an NCName. The old rule kept it with the note
    that no minted stem in the library contains one, so excluding it would
    change no bytes and prove nothing — *"it is the replacement backend's
    business"*. This is the replacement backend, and the measurement still
    holds: over all 1 003 books, **0 of 38 458 table-of-contents leaves would
    mint a stem containing a colon** `[measured 2026-09-08]`. So the rule is
    now correct and the corpus does not move.

    The related predicate `app.epub._is_xml_name` deliberately does **not**
    follow, and the asymmetry is measured rather than assumed: it asks whether
    a *book's own* id may be carried into a file Libyx assembles, and one book
    of 1 000 carries `urn:orm:book:…:chapter:cover.xhtml` ids that are Names
    and not NCNames. Tightening that predicate would drop those and mint
    replacements, changing one book's delivered bytes — a decision about the
    books' own ids (D-627), not about how Libyx spells the ones it invents.
    """
    return "".join(
        ch if (_NCNAME_CHAR.match(ch) or unicodedata.category(ch).startswith("L"))
        else "_"
        for ch in stem)


# ── which backend ───────────────────────────────────────────────────────────

#: The name of the backend in force, as `production_summary.json` and the
#: sidecar's startup line record it (D-665). There is one backend now, so the
#: name is a constant — but it is still reported, because a bug report about a
#: delivered file three weeks from now has to say what wrote it, and the
#: books translated before D-671 say `ebooklib` in the same field.
BACKEND_NAME = "libyx"


def backend_name() -> str:
    """Which backend `read_book` and `write_book` use.

    Kept as a function rather than exposing the constant: the two callers that
    record it (`app.jobs`, `cli/sidecar.py`) were written against a switch
    that was read fresh per call (D-647, D-665), and a value that was once
    dynamic is more honestly asked for than assumed."""
    return BACKEND_NAME


def _impl():
    """The backend module, imported on first use.

    Lazy because `app.epub_libyx` imports `BackendError`, `ItemKind` and
    `ncname_safe` from here at module level; importing it at the top of this
    file would be a cycle."""
    from app import epub_libyx
    return epub_libyx


# ── open / save ─────────────────────────────────────────────────────────────


# ── the owned table of contents ─────────────────────────────────────────────


@dataclass(slots=True)
class TocLeaf:
    """A destination in the table of contents: one entry, one href.

    `title` may be `None` and that survives: the backend writes `<a href="…"/>`
    for `None` and `<a href="…"></a>` for `''`, so the two are different bytes
    in 28 books of the reference library.

    `uid` is a WRITE-side artefact. It is `None` on read for every nav-bearing
    book, synthesised by `app.epub.ensure_toc_uids` before a write, and `None`
    again when the output is re-read (Phase 0 §3).
    """

    href: str
    title: str | None
    uid: str | None = None


@dataclass(slots=True)
class TocHeading:
    """A heading with entries under it — the backend's `(Section, [children])`.

    **It carries no `uid` field, and that is load-bearing rather than tidy.**
    `ensure_toc_uids` numbers what it mints, and a heading that consumed a
    number would shift every later leaf's `toc_<stem>_<n>`. Measured over the
    library: of the 167 books where anything is minted at all, **95** would
    have their NCX bytes change (Phase 0 §8.1 says 167 — that figure counts
    every minting book, but 72 of them are flat, with no heading before a
    minted leaf, so the true blast radius is 95).

    `children` may be empty. The backend writes that as `<li><a>T</a><ol/></li>`
    in the nav and a `sep_N` navPoint in the NCX — it IS written, unlike the
    bare `Section` that D-623 removed from the one place Libyx produced it.
    That is why this type needs no third state: the shape that reached the file
    in no form no longer exists (§10.3).
    """

    title: str | None
    href: str = ""
    children: list["TocEntry"] = field(default_factory=list)


#: An entry in `book.toc`. Always one of these two, never a tuple, never bare.
TocEntry = TocLeaf | TocHeading


def from_backend(toc: Any) -> list["TocEntry"]:
    """Any table-of-contents shape as a list of owned entries.

    The backend builds owned entries itself, so on a production read this is
    the identity. It stays because the walkers in `app.epub` and
    `app.translatability` call it on whatever `book.toc` holds, and tests and
    older callers still hand in the pre-D-615 shapes: a `(heading, [children])`
    tuple, a bare node with `href`/`title`, a content document sitting
    directly in the list, or `None`. Each of those has one owned reading and
    gets it here, so no walker needs a case for it.

    Duck-typed on `href`/`title` rather than `isinstance`, because two test
    modules stand in for the entry types with their own stubs and the
    conversion has to accept them. A tuple is the only structural signal that
    something is a heading.

    **A content document in the list becomes a leaf** — its destination read
    from `file_name` and its id from `get_id()`, which is what the pre-D-615
    writers did with it. Nothing in Libyx produces that shape; one test does.
    """
    def leaf(node: Any) -> TocLeaf:
        if getattr(node, "href", None) is None and hasattr(node, "file_name"):
            return TocLeaf(
                href=(node.file_name or ""),
                title=getattr(node, "title", None),
                uid=node.get_id() if hasattr(node, "get_id") else None,
            )
        return TocLeaf(
            href=(getattr(node, "href", "") or ""),
            title=getattr(node, "title", None),
            uid=getattr(node, "uid", None),
        )

    out: list[TocEntry] = []
    for node in _entry_list(toc):
        if isinstance(node, (tuple, list)):
            head = node[0] if len(node) else None
            kids = node[1] if len(node) > 1 else []
            out.append(TocHeading(
                title=getattr(head, "title", None),
                href=leaf(head).href if head is not None else "",
                children=from_backend(kids),
            ))
        elif isinstance(node, (TocLeaf, TocHeading)):
            out.append(node)
        else:
            out.append(leaf(node))
    return out


def _entry_list(toc: Any) -> list:
    """`book.toc` as a list of entries, whatever it holds.

    The backend always hands back a list. The other cases are the shapes the
    previous backend produced and that callers and tests may still build:
    a tuple container, `None`, and a single bare node standing in for the
    whole table of contents (D-618 — 53 of the 1 003 reference books opened
    that way, and four call sites iterate the container directly, so a
    non-list here was a `TypeError` at EPUB assembly, after the run was paid
    for).

    A bare node carrying a real destination is wrapped rather than dropped: a
    named destination is not ours to discard. One that is empty in href and
    title alike is the parser's base case leaking out, and becomes `[]`.
    """
    if isinstance(toc, list):
        return toc
    if isinstance(toc, tuple):
        return list(toc)
    if toc is None:
        return []
    if (getattr(toc, "href", "") or "").strip() or (getattr(toc, "title", "") or "").strip():
        return [toc]
    return []


def read_book(path: str | Path, *, ignore_ncx: bool) -> "Book":
    """Open `path` with the backend, no repairs.

    `ignore_ncx=True` makes the EPUB 3 nav document win over the NCX for
    `book.toc`; every production read passes it (through
    `app.epub.safe_read_epub`, which adds the repairs). It is required rather
    than defaulted so each call site says which table of contents it wants.

    `book.toc` holds owned entries on return (`TocLeaf` / `TocHeading`), read
    from the nav or the NCX by the backend itself.
    """
    return _impl().read_book(path, ignore_ncx=ignore_ncx)


def write_book(
    book: "Book",
    path: str | Path,
    *,
    modified: datetime | None = None,
    page_list: bool = True,
) -> None:
    """Save `book` to `path`.

    `modified` becomes the OPF's `dcterms:modified` (the backend uses local
    `now()` when unset — pass UTC). `page_list=False` suppresses the EPUB 3
    page-list nav, for books Libyx synthesised (see `epub_safe_write`).

    **Raises `OSError` when the write produced no file** (D-631). The previous
    backend swallowed `IOError` inside its writer, so a missing folder, a
    read-only target or a full disk returned normally and the caller saw
    success; `epub_safe_write` checked afterwards and nothing else did. The
    backend of our own raises, and the check stays at the seam so the promise
    is the seam's: existence and a non-empty file, which is what can be asked
    without re-opening the archive. A write that produced a corrupt zip is
    not this function's to catch; a write that produced nothing is.

    Every entry's archive timestamp is pinned by the backend as it writes
    (D-645) — see `_pinned_date_time` for the derivation.
    """
    _impl().write_book(book, path, modified=modified, page_list=page_list)
    out = Path(path)
    if not out.exists() or out.stat().st_size == 0:
        raise OSError(
            errno.ENOENT,
            "EPUB write produced no file (output folder missing, read-only, "
            "or the disk is full)",
            str(out),
        )


# ── the archive clock ───────────────────────────────────────────────────────

#: The first instant a zip archive can name. DOS date/time cannot express
#: anything earlier, so this is the floor of the window, not a taste.
_PIN_EPOCH = datetime(1980, 1, 1, 0, 0, 0)
#: Thirty years of it. Confined to the past on purpose — see `_pinned_date_time`.
_PIN_SPAN_SECONDS = 30 * 365 * 24 * 3600


def _pinned_date_time(uid: Any) -> tuple[int, int, int, int, int, int]:
    """The archive timestamp for a book, derived from the book (D-645).

    `zipfile.writestr` given a *string* name builds its `ZipInfo` with
    `date_time=time.localtime(time.time())[:6]` (`cpython/zipfile/__init__.py`),
    which is what the previous backend did for every entry. So the delivered
    EPUB's per-entry timestamps were the wall clock at write time: they are in
    the header of every file Libyx ships, `unzip -l` and Finder both show
    them, and they differed between two runs of an unchanged tree.

    **The derivation is one pure function of one string.** `book.uid` is the
    book's own identifier, and D-639 is what makes it usable here: before that
    fix three shapes of book got a fresh `uuid4` per read, and a timestamp
    derived from those would have drifted exactly as the wall clock did. Now
    the uid is either declared by the book or derived from its manifest and
    title, so it is the same on every run and on every machine.

    sha256 of that string picks a second inside a thirty-year window starting
    at the DOS epoch. **The window is in the past deliberately.** A synthesised
    timestamp in the future sorts a translated book ahead of the reader's real
    files and makes backup tools complain; one in the past does neither. It is
    also, honestly, an arbitrary date — it is a fingerprint of the book's
    identity, not a claim about when anything happened, and nothing reads it:
    epubcheck and every reading system ignore the archive clock.

    **Why it cannot drift.** Nothing outside the argument is read — no clock,
    no timezone, no locale, no environment, no filesystem. Two runs on two
    machines with two timezones give the same six numbers for the same book.
    The seconds field is floored to even because DOS time stores it in two-
    second units, so the value survives the round trip through the header.
    """
    digest = hashlib.sha256(str(uid or "").encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "big") % _PIN_SPAN_SECONDS
    stamp = _PIN_EPOCH + timedelta(seconds=offset)
    return (stamp.year, stamp.month, stamp.day,
            stamp.hour, stamp.minute, stamp.second - stamp.second % 2)


def _dos_stamp(date_time: tuple[int, int, int, int, int, int]) -> bytes:
    """The four header bytes: little-endian DOS time then DOS date."""
    y, mo, d, h, mi, s = date_time
    dostime = (h << 11) | (mi << 5) | (s // 2)
    dosdate = ((y - 1980) << 9) | (mo << 5) | d
    return dostime.to_bytes(2, "little") + dosdate.to_bytes(2, "little")


def pin_zip_timestamps(
    path: str | Path, date_time: tuple[int, int, int, int, int, int]
) -> int:
    """Set every entry's archive timestamp to `date_time`, in place.

    Returns the number of entries stamped.

    **Why the headers are patched instead of the archive rewritten.** The
    obvious shape — read every member and write a new archive with pinned
    `ZipInfo`s — costs a full re-deflate of the book: measured over 20 corpus
    books, median 28 ms and 1.8 s for the largest, about 210 s per pass over
    1 003 books `[measured 2026-09-08]`. The fingerprint writes each book
    twice, so it would have added some 420 s to a 391 s run, and it is real
    production cost on every translation. Patching writes 4 bytes per entry per
    header and reads nothing back.

    It is also the *safer* of the two: the compressed bytes are never touched,
    so the CRC of every member is unchanged by construction rather than by
    argument, and no member can be lost to a writer that disagrees with the
    reader about an extra field.

    The DOS date/time sits at a fixed offset in both places it appears: byte 10
    of a local file header (after signature, version, flags, method) and byte
    12 of a central directory entry (one extra 2-byte version field). Both are
    rewritten; a reader that trusts either one then sees the same value.

    Written as a post-write patch because the previous backend owned its
    `ZipInfo`s; `app.epub_libyx._write_archive` still calls it, so the
    derivation and the stamping live in one place whichever writer runs.
    """
    path = Path(path)
    stamp = _dos_stamp(date_time)
    with zipfile.ZipFile(path) as zf:
        local_offsets = [i.header_offset for i in zf.infolist()]
        central_start = zf.start_dir
    stamped = 0
    with path.open("r+b") as fh:
        for offset in local_offsets:
            fh.seek(offset)
            if fh.read(4) != b"PK\x03\x04":
                raise BackendError(
                    f"{path}: local header {offset} is not a zip entry")
            fh.seek(offset + 10)
            fh.write(stamp)
            stamped += 1
        fh.seek(central_start)
        while True:
            head = fh.read(46)
            if len(head) < 46 or head[:4] != b"PK\x01\x02":
                break
            name_len = int.from_bytes(head[28:30], "little")
            extra_len = int.from_bytes(head[30:32], "little")
            comment_len = int.from_bytes(head[32:34], "little")
            here = fh.tell() - 46
            fh.seek(here + 12)
            fh.write(stamp)
            fh.seek(here + 46 + name_len + extra_len + comment_len)
    return stamped


# ── construct ───────────────────────────────────────────────────────────────


def new_book() -> "Book":
    """An empty book: no items, default language `en`, a random identifier.

    A book built from nothing has no publisher version to preserve, so it is
    EPUB 3 and everything it emits is EPUB 3 shaped (§3f's rule resolved for
    the from-scratch case, D-663), and D-652's regenerate branch always
    applies — there are no inherited `playOrder` values or entry ids, so the
    NCX is numbered by our own rule every time.
    """
    return _impl().LibyxBook.empty()


def new_document(
    *,
    uid: str | None = None,
    file_name: str = "",
    title: str = "",
    lang: str | None = None,
    direction: str | None = None,
) -> "Document":
    """A content document (XHTML chapter). Set its bytes with `set_content`.

    On the path of a book that was READ as well as one built from nothing:
    the colophon, the translation notes and the bilingual stylesheet each
    construct an item and hand it to `add_item` (D-657).
    """
    return _impl().LibyxItem(
        uid=uid or "", file_name=file_name,
        media_type="application/xhtml+xml",
        title=title, lang=lang, direction=direction,
    )


def new_resource(
    *,
    uid: str | None = None,
    file_name: str = "",
    media_type: str = "",
    content: bytes = b"",
) -> "Resource":
    """A non-document manifest item — CSS, image, font. Copied through verbatim on write."""
    item = _impl().LibyxItem(uid=uid or "", file_name=file_name,
                             media_type=media_type)
    item.set_content(content)
    return item


def new_ncx(uid: str = "ncx", file_name: str = "toc.ncx") -> "Resource":
    """An NCX item. The backend regenerates its navMap from `book.toc` on write."""
    return _impl().LibyxItem(uid=uid, file_name=file_name,
                             media_type="application/x-dtbncx+xml", is_ncx=True)


def new_nav(uid: str = "nav", file_name: str = "nav.xhtml", title: str = "") -> "Document":
    """An EPUB 3 navigation document. Its toc `<ol>` is regenerated from `book.toc` on write."""
    return _impl().LibyxItem(uid=uid, file_name=file_name,
                             media_type="application/xhtml+xml",
                             properties=["nav"], is_nav=True, title=title)


#: The owned types under their pre-D-615 names. `TocLink(href, title, uid)`
#: and `TocSection(title, href="")` were the previous backend's classes, and
#: a `(TocSection, [children])` tuple its heading shape; `from_backend` still
#: reads the tuple, so a test written against either spelling reads the same.
TocLink = TocLeaf
TocSection = TocHeading

# ── what kind of thing a manifest item is ───────────────────────────────────


class ItemKind(StrEnum):
    """Libyx's own vocabulary for manifest item types (D-648).

    **This used to be the previous backend's integers, passed through.**
    `documents()` asked for `ITEM_DOCUMENT` — the number 9 — so every backend
    Libyx would ever have had to agree that a content document is a 9. The
    seam is supposed to be the place a backend's encoding stops, and this was
    the one place it leaked through it.

    **Strings rather than an int enum**, for one reason that matters and one
    that is convenience: a value that reaches a log line, a JSON artefact or a
    debugger says `document` instead of `9`, and there is no arithmetic anyone
    can do on it by accident. Nothing is ordered, nothing is a bitmask; these
    are names.

    The members are what EPUB itself distinguishes. `UNKNOWN` is not a
    failure — a manifest may declare a media type the backend has no opinion
    about, and dropping such an item would be worse than naming it.
    """

    DOCUMENT = "document"
    STYLE = "style"
    IMAGE = "image"
    COVER = "cover"
    VECTOR = "vector"
    FONT = "font"
    SCRIPT = "script"
    AUDIO = "audio"
    VIDEO = "video"
    NAVIGATION = "navigation"
    SMIL = "smil"
    UNKNOWN = "unknown"


def item_kind(item: Any) -> ItemKind:
    """What this manifest item is, in Libyx's vocabulary.

    The backend's `get_type()` answers in `ItemKind` already. Anything else —
    a stub in a test, a stale integer — is `UNKNOWN` rather than a guess, so
    a foreign encoding cannot quietly classify a chapter as a stylesheet.
    """
    raw = item.get_type()
    return raw if isinstance(raw, ItemKind) else ItemKind.UNKNOWN


#: A book that answers `get_items_of_type` in `ItemKind` says so by carrying
#: this. Kept as the declaration the backend makes (`LibyxBook.item_vocabulary`)
#: so a second backend, if one is ever wanted, has to say which vocabulary it
#: speaks rather than be assumed to (D-648).
ITEM_VOCABULARY = ItemKind.__name__


def items_of_kind(book: "Book", kind: ItemKind) -> Iterator["Resource"]:
    """Every manifest item of one kind, in manifest order."""
    return book.get_items_of_type(kind)


# ── select ──────────────────────────────────────────────────────────────────


def documents(book: "Book") -> Iterator["Document"]:
    """Every content document in manifest order — the nav document included."""
    return items_of_kind(book, ItemKind.DOCUMENT)


def stylesheets(book: "Book") -> Iterator["Resource"]:
    return items_of_kind(book, ItemKind.STYLE)


def cover_images(book: "Book") -> Iterator["Resource"]:
    """Images the manifest marks `properties="cover-image"`."""
    return items_of_kind(book, ItemKind.COVER)


def images(book: "Book") -> Iterator["Resource"]:
    """Raster images by extension (`.jpg`, `.png`, `.gif`, …), cover excluded."""
    return items_of_kind(book, ItemKind.IMAGE)


def is_document(item: Any) -> bool:
    return item_kind(item) == ItemKind.DOCUMENT


def is_nav(item: Any) -> bool:
    """The EPUB 3 navigation document — a document that is not a chapter.

    An attribute rather than a class check (D-647): the item says what it is,
    so no caller — and no stub in a test — needs the backend's classes.
    """
    return bool(getattr(item, "is_nav", False))


def is_ncx(item: Any) -> bool:
    return bool(getattr(item, "is_ncx", False))


def is_toc_link(node: Any) -> bool:
    """A leaf in `book.toc`."""
    return isinstance(node, TocLeaf)


def is_toc_section(node: Any) -> bool:
    """A heading in `book.toc`."""
    return isinstance(node, TocHeading)


def navigation_is_empty(toc: Any) -> bool:
    """True when nothing in `toc` will reach the written navigation.

    The condition the writer's empty-TOC guard needs (D-619), and the same
    condition as `not toc`. D-621 once widened it, because the previous
    backend's writers dropped a bare `Section` in silence and a list holding
    only those was non-empty and still wrote `<navMap/>` — 943 of 43 942
    (book, chapter) pairs pruned to exactly that shape. The owned type cannot
    express it: every `TocLeaf` and every `TocHeading`, childless or not, is
    written (§10.3), so every entry that exists is an entry that reaches the
    file.

    Kept as a named function rather than inlined: the call site reads better
    than `not toc`, and the name is where the reason is written down.
    """
    return not _entry_list(toc)


# ── what the backend returns ────────────────────────────────────────────────
#
# Attribute-by-attribute record of how the codebase uses the objects. Checked
# against the backend's real objects in tests/test_epub_libyx_backend.py and
# tests/test_epub_backend.py.


@runtime_checkable
class Resource(Protocol):
    """A manifest item that is not a content document (CSS, image, font, NCX)."""

    file_name: str
    media_type: str
    content: Any

    def get_id(self) -> str | None: ...
    def get_name(self) -> str: ...
    #: The backend's own encoding. Read it through `item_kind`, never
    #: directly — that is what makes the vocabulary the adapter's (D-648).
    def get_type(self) -> Any: ...
    def get_content(self, default: Any = ...) -> bytes: ...
    def set_content(self, content: bytes) -> None: ...


@runtime_checkable
class Document(Resource, Protocol):
    """A content document. NOTE: `get_content()` is the backend's REBUILD of the
    source bytes, not the bytes themselves (investigation §3.3)."""

    title: str
    lang: str | None
    direction: str | None
    links: list[dict[str, str]]

    def add_link(self, **attrs: str) -> None: ...


@runtime_checkable
class Book(Protocol):
    toc: Any                      # a list of TocLeaf / TocHeading entries
    spine: list[Any]              # (idref, linear) tuples after read; ids or items when built
    metadata: dict[Any, Any]      # {namespace: {name: [(value, attrs)]}}
    guide: list[dict[str, str]]
    language: str
    direction: str | None
    title: str
    uid: str
    # `book.version` (the OPF `version` attribute) exists only on a book the
    # backend has READ; a constructed one has no such attribute, so it is not
    # part of the checked surface.

    def get_items(self) -> Iterator[Any]: ...
    def get_items_of_type(self, item_type: int) -> Iterator[Any]: ...
    def get_item_with_href(self, href: str) -> Any: ...
    def get_item_with_id(self, uid: str) -> Any: ...
    def add_item(self, item: Any) -> Any: ...
    def get_metadata(self, namespace: str, name: str) -> list[Any]: ...
    def add_metadata(self, namespace: Any, name: str, value: Any, others: Any = ...) -> None: ...
    def set_title(self, title: str) -> None: ...
    def set_identifier(self, uid: str) -> None: ...
    def set_language(self, lang: str) -> None: ...
    def set_direction(self, direction: str | None) -> None: ...
    def add_author(self, author: str, file_as: Any = ..., role: Any = ..., uid: str = ...) -> None: ...


__all__ = [
    "BackendError", "Book", "Document", "Resource",
    "read_book", "write_book",
    "new_book", "new_document", "new_resource", "new_ncx", "new_nav",
    "TocLink", "TocSection",
    "documents", "stylesheets", "cover_images", "images",
    "is_document", "is_nav", "is_ncx", "is_toc_link", "is_toc_section",
    "navigation_is_empty",
    "TocEntry", "TocLeaf", "TocHeading", "from_backend",
    "ItemKind", "item_kind", "items_of_kind",
    "backend_name", "BACKEND_NAME",
    "pin_zip_timestamps",
]
