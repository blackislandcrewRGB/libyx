"""The EPUB backend: `zipfile` + `lxml`, and nothing else.

Written as the replacement for ebooklib (D-615, D-644,
`docs/EPUB_BACKEND_CONTRACT.md`), selectable beside it while it was measured
(D-647 → D-670), and the only backend since D-671. Reach it through
`app.epub_backend`, never directly — the seam is where `book.toc` is promised
to hold owned entries and where `ItemKind` lives.

It is the investigation's 274-line prototype (`§7.1` of
`docs/EBOOKLIB_REPLACEMENT_INVESTIGATION.md`) brought inside the adapter and
grown to the contract, gap by named gap; the list below is kept as the record
of what each gap cost when it was open, because every one of them was silent.

## What it does

* opens a container, resolves the OPF, and exposes manifest, spine, metadata
  and identifier;
* builds `book.toc` as owned `TocLeaf` / `TocHeading` entries, from the EPUB 3
  nav when `ignore_ncx=True` and from the NCX otherwise, falling back to the
  other when the preferred one is absent;
* writes the book back: every entry it did not touch is copied
  **byte-for-byte**, the OPF is re-serialised from its tree, `mimetype` goes
  first and stored, and every entry's archive clock is pinned by the same
  derivation the other backend uses (D-645);
* rebuilds the navigation the source carries — an NCX for a book with one, the
  toc `<nav>`'s `<ol>` for a book with a nav document — from `book.toc`,
  without touching `<package version>` and without adding a navigation
  document the source did not have (D-649).

## Named gaps — what the contract asks for and this does not do yet

0. **A book that was read cannot usefully be CHANGED (D-655).** Three
   separate holes, all silent, all on the path every translation takes:

   * `set_content` stores on the item (`LibyxItem.set_content`) and
     `write_book` reads `book._replaced` — which **nothing writes to**. Every
     translated chapter is discarded and the source bytes are delivered.
     Measured by replaying 85 finished work directories through both
     backends: 2 242 documents whose translation ebooklib delivered and this
     backend dropped, in 81 of 85 books
     (`docs/EPUB_BACKEND_CONTRACT.md` §3d).
   * there is no `add_item`, so the colophon (39 of 39 books), the
     translation notes and the bilingual CSS are dropped. All three
     injections are best-effort, so each failure is a warning and the
     delivered book simply lacks the page.
   * there is no `guide`, and `app.epub._read_opf_guide` reads it through
     `getattr(book, "guide", None) or []`, so the EPUB 2 landmark fallback
     returns empty on 814 of 1 000 books — which decides what is carried
     untranslated instead of paid for as prose.

   None of this was visible before, because every measurement so far wrote an
   **unchanged** book: a writer that ignores content is indistinguishable
   from a correct one until something changes the content.

1. ~~**Construction from scratch.**~~ **Closed by D-663.** `LibyxBook.empty()`
   and the seam's `new_*` constructors build a book from nothing — the two PDF
   builders and the test fixtures need `set_identifier`, `set_title`,
   `set_language`, `add_author`, `add_metadata`, item creation and a spine —
   and it is written as EPUB 3 with the NCX numbered by our own rule.
2. ~~**Regenerating nav and NCX from a mutated `book.toc`.**~~ **Closed by
   D-649.** Both are rebuilt from the owned entries, and only the parts that
   describe the table of contents: the NCX keeps its `<head>`, `<docTitle>`
   and any `<pageList>`, and the nav document keeps every other `<nav>` it
   carries. A document whose rebuilt form is byte-identical to the source's is
   not rewritten at all, so a book nothing changed comes out unchanged.
3. ~~**The integer item vocabulary.**~~ **Closed by D-648:** the adapter owns
   `ItemKind` and this backend speaks it directly. ebooklib's integers are
   translated at the ebooklib boundary and nowhere else.
4. **Everything the compensations in §3 of the contract cover.** None is
   ported. Whether each is still needed is a measurement the comparison step
   makes, not an assumption this module bakes in.

**The production wrapper runs on this backend for METADATA only (D-653,
corrected by D-655).** It completes and produces a valid file; the chapters
written into the book do not reach that file. See gap 3.

**What D-653 measured, which stays true:**
`app.epub.epub_safe_write` needed `metadata` — the Clark-notation dict it
mutates in place — plus `language`, `direction`, `set_direction` and
`add_metadata`. All five are here; the dict is built from the OPF on read and
serialised back **only when it differs from what was read**, so a pass-through
leaves the publisher's `<metadata>` element alone and a translation pays for
the rewrite. Measured over the corpus through the production pair: **1 003 of
1 003 written, 0 failures, 0 books whose `<package version>` changed**, against
ebooklib's 1 000 of 1 003 and 835.
"""
from __future__ import annotations

import copy
import errno
import io
import posixpath
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import unquote

from lxml import etree

from app.epub_backend import BackendError, ItemKind, ncname_safe

NS = {
    "c": "urn:oasis:names:tc:opendocument:xmlns:container",
    "opf": "http://www.idpf.org/2007/opf",
    "dc": "http://purl.org/dc/elements/1.1/",
    "ncx": "http://www.daisy.org/z3986/2005/ncx/",
    "x": "http://www.w3.org/1999/xhtml",
    "epub": "http://www.idpf.org/2007/ops",
}

_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True)

#: This backend speaks `ItemKind` (D-648) and translates nothing: the adapter's
#: vocabulary is Libyx's, so a backend written for Libyx uses it directly.
_BY_MEDIA_TYPE = {
    "application/xhtml+xml": ItemKind.DOCUMENT,
    "text/html": ItemKind.DOCUMENT,
    "application/x-dtbncx+xml": ItemKind.NAVIGATION,
    "text/css": ItemKind.STYLE,
    "image/jpeg": ItemKind.IMAGE, "image/png": ItemKind.IMAGE,
    "image/gif": ItemKind.IMAGE, "image/webp": ItemKind.IMAGE,
    "image/svg+xml": ItemKind.VECTOR,
    "application/javascript": ItemKind.SCRIPT,
    "text/javascript": ItemKind.SCRIPT,
    "application/font-sfnt": ItemKind.FONT, "font/otf": ItemKind.FONT,
    "font/ttf": ItemKind.FONT, "application/vnd.ms-opentype": ItemKind.FONT,
    "audio/mpeg": ItemKind.AUDIO, "video/mp4": ItemKind.VIDEO,
    "application/smil+xml": ItemKind.SMIL,
}


DC_NS = "http://purl.org/dc/elements/1.1/"
OPF_NS = NS["opf"]
XHTML_NS = NS["x"]


def _read_metadata(opf) -> dict:
    """The OPF's `<metadata>` as the Clark-notation dict the wrapper expects.

    `{namespace: {name: [(text, attrs), …]}}`, with `<meta name="x:y">` filed
    under the prefix's namespace and `<meta property=…>` under `None`. It is
    ebooklib's shape, matched deliberately: `app.epub`'s
    `apply_translation_metadata`, `_strip_proprietary_meta` and `_source_is_rtl`
    all read and mutate it, and D-615 lists it as shape debt the replacement
    resolves rather than reproduces. Resolving it means changing those three
    functions, which is a different change from making this backend usable by
    them — so the shape is matched here and the debt is left where D-615 put it.
    """
    element = opf.find("opf:metadata", NS)
    out: dict = {}
    if element is None:
        return out
    for node in element:
        if not isinstance(node.tag, str):
            continue                      # comments and processing instructions
        attrs = dict(node.items())
        local = node.tag.rsplit("}", 1)[-1]
        if node.tag == "{%s}meta" % OPF_NS or node.tag == "meta":
            name = node.get("name")
            prefix, _, rest = (name or "").partition(":")
            if name and rest:
                namespace = node.nsmap.get(prefix, prefix)
                key = rest
            else:
                # **A `<meta property=…>` is filed under the OPF namespace,
                # not under `None`** — the element's own namespace, which is
                # what ebooklib files it under and what three readers in
                # `app.epub` look it up by. Filing it under `None` put
                # `rendition:layout` and `dcterms:modified` somewhere
                # `book.metadata[OPF_NS][None]` could not see, so
                # `is_fixed_layout` answered False for every EPUB 3
                # spec-form declaration and the modified timestamp read back
                # as absent. One line, six tests (D-668).
                namespace = (node.tag[1:node.tag.index("}")]
                             if node.tag.startswith("{") else None)
                key = name
            out.setdefault(namespace, {}).setdefault(key, []).append((node.text, attrs))
            continue
        namespace = node.tag[1:node.tag.index("}")] if node.tag.startswith("{") else None
        out.setdefault(namespace, {}).setdefault(local, []).append((node.text, attrs))
    return out


def _write_metadata(opf, metadata: dict) -> None:
    """Serialise the dict back into `<metadata>`, replacing its children.

    Called **only when the dict differs from what was read** — see
    `LibyxBook.metadata_changed`. A pass-through write leaves the publisher's
    element untouched, prefixes, comments, ordering and all; a translation
    changes `dc:language` and adds a contributor and pays for the rewrite.
    That is the same rule the navigation documents follow (D-651).
    """
    element = opf.find("opf:metadata", NS)
    if element is None:
        element = etree.SubElement(opf, "{%s}metadata" % OPF_NS)
        opf.insert(0, element)
    # **Comments and processing instructions are children too**, and rebuilding
    # the element dropped them: 16 comments in 9 books of the corpus, measured
    # before the fix `[measured 2026-09-08]`. The dict has nowhere to put one,
    # so they are carried across rather than round-tripped, and they land at
    # the top of the rebuilt element rather than where the publisher had them.
    # That is a real change to their position and the honest trade: a comment
    # in the wrong place is recoverable, a comment that is gone is not.
    carried = [child for child in element
               if isinstance(child, (etree._Comment, etree._ProcessingInstruction))]
    for child in list(element):
        element.remove(child)
    for child in carried:
        element.append(child)
    for namespace, names in metadata.items():
        for name, rows in names.items():
            for text, attrs in rows:
                attrs = dict(attrs or {})
                if (namespace is None or name is None
                        or "name" in attrs or "property" in attrs):
                    node = etree.SubElement(element, "{%s}meta" % OPF_NS)
                else:
                    node = etree.SubElement(element, "{%s}%s" % (namespace, name))
                node.text = text
                for key, value in attrs.items():
                    node.set(key, value)


class LibyxEpubError(BackendError):
    """A container this backend cannot open or cannot understand."""


@dataclass(eq=False)
class LibyxItem:
    """One manifest entry. Reads its bytes lazily from the archive.

    **`eq=False`, so an item is equal to itself and hashable** (D-668). A
    dataclass with the default `eq=True` gets `__hash__ = None`, and the first
    caller to build a `set` of items met `TypeError: unhashable type` on the
    path every read takes. Identity is also the right comparison here: the
    book owns its items and hands the same object back every time (D-655), so
    two items are the same item exactly when they are the same object.
    """

    uid: str
    file_name: str
    media_type: str
    properties: list[str] = field(default_factory=list)
    _book: "LibyxBook | None" = None
    _content: bytes | None = None
    is_nav: bool = False
    is_ncx: bool = False
    #: The `Document` half of the surface. A manifest entry carries none of
    #: these — they are what a CONSTRUCTED document is given and what the
    #: delivered `<head>` is built from — so a read item starts empty and the
    #: three callers that build a page (`colophon`, `translation_notes`,
    #: `bilingual`) fill them in.
    title: str = ""
    lang: str | None = None
    direction: str | None = None
    links: list[dict] = field(default_factory=list)

    # The adapter's Resource protocol.
    def get_id(self) -> str: return self.uid
    def get_name(self) -> str: return unquote(self.file_name.split("#")[0])

    def get_type(self) -> "ItemKind":
        if self.is_ncx:
            return ItemKind.NAVIGATION
        if "cover-image" in self.properties:
            return ItemKind.COVER
        return _BY_MEDIA_TYPE.get(self.media_type.lower(), ItemKind.UNKNOWN)

    def get_content(self, default: Any = b"") -> bytes:
        if self._content is not None:
            return self._content
        if self._book is None:
            return default
        try:
            return self._book.read_entry(self.file_name)
        except KeyError:
            return default

    def set_content(self, content: bytes) -> None:
        """Replace this item's bytes, and have the writer deliver them.

        **This used to store the bytes and lose them** (D-655). It set
        `self._content` on an item the book rebuilt from the OPF on the next
        `get_items()` call, and `write_book` read a `_replaced` dict nothing
        ever wrote to — so every translated chapter was discarded and the
        publisher's original was delivered under the translation's metadata.
        The book now owns its items (`LibyxBook._items`), so an item is the
        same object every time and this assignment survives to the write.
        """
        self._content = content

    #: The Protocol spells the bytes as an attribute as well as a pair of
    #: methods, and the difference was not cosmetic: `app.epub`'s NCX repairs
    #: reach for `item.content`, so its absence raised `AttributeError` inside
    #: a best-effort `except` and degraded to a warning in 53 books (D-656).
    @property
    def content(self) -> bytes:
        return self.get_content()

    @content.setter
    def content(self, value: bytes) -> None:
        self.set_content(value)

    def add_link(self, **attrs: str) -> None:
        """Record a `<link>` for this document's `<head>`.

        Kept as item state rather than written into the markup, which is what
        the other backend does and what `_attach_colophon_assets` expects: the
        colophon's stylesheet is attached this way so it survives a `<head>`
        rebuild.
        """
        self.links.append(dict(attrs))


class LibyxBook:
    """A book opened from a file. See the module docstring for the gaps."""

    #: This backend answers `get_items_of_type` in `ItemKind` (D-648).
    item_vocabulary = ItemKind.__name__

    #: The OPF a book built from nothing starts from. **EPUB 3, and that is a
    #: statement rather than a default (D-663):** a document built from nothing
    #: has no publisher version to preserve, so D-658's rule — everything Libyx
    #: writes is written in the source's version — resolves to 3.0 here, and
    #: everything this book emits is EPUB 3 shaped. For the same reason D-652's
    #: regenerate branch always applies: there are no publisher `playOrder`
    #: values or entry ids to inherit, so the NCX is numbered by our own rule
    #: every time.
    _EMPTY_OPF = (
        b'<?xml version="1.0" encoding="utf-8"?>\n'
        b'<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
        b'unique-identifier="id">'
        b'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"/>'
        b'<manifest/><spine/></package>')

    @classmethod
    def empty(cls) -> "LibyxBook":
        """A book with no source archive — `new_book()` on this backend.

        Everything `LibyxBook` does elsewhere reads from `self._zip`; here
        there is none, and `write_book` branches on that rather than on a
        flag. The OPF is a real tree from the first moment, so the same
        `_write_metadata`, `_write_spine` and `add_item` that serve a book read
        from a file serve this one — a second construction path would be the
        divergence this project has spent six batches removing.
        """
        book = cls.__new__(cls)
        book.path = ""
        book._zip = None
        book._names = []
        book._replaced = {}
        book.opf_path = "EPUB/content.opf"
        book.opf_dir = "EPUB"
        book.opf = etree.fromstring(cls._EMPTY_OPF, _PARSER)
        book.version = "3.0"
        book.uid = ""
        book.title = ""
        book.IDENTIFIER_ID = "id"
        book._guide = None
        book._language = None
        book.metadata = _read_metadata(book.opf)
        book._metadata_read = copy.deepcopy(book.metadata)
        book.direction = None
        book.toc = []
        book.spine = []
        book._spine_read = []
        book._items = []
        return book

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        # The archive is read into memory and the file closed at once. A book
        # holds its zip for as long as it lives, and an open handle is a lock
        # on Windows: writing the book back over its own path (os.replace) is
        # "Access is denied", and deleting it is "used by another process".
        # macOS and Linux allow both, so only the Windows CI gate saw it (the
        # 0.4.2 tag, 15 failures). Cost: the compressed file's size in memory.
        self._zip = zipfile.ZipFile(io.BytesIO(Path(self.path).read_bytes()))
        self._names = self._zip.namelist()
        self._replaced: dict[str, bytes] = {}
        try:
            container = etree.fromstring(
                self._zip.read("META-INF/container.xml"), _PARSER)
        except KeyError as exc:
            raise LibyxEpubError("no META-INF/container.xml") from exc
        roots = (container.xpath(
            "//c:rootfile[@media-type='application/oebps-package+xml']/@full-path",
            namespaces=NS) or container.xpath("//c:rootfile/@full-path", namespaces=NS))
        if not roots:
            raise LibyxEpubError("the container names no rootfile")
        self.opf_path = str(roots[0])
        self.opf_dir = posixpath.dirname(self.opf_path)
        try:
            self.opf = etree.fromstring(self._zip.read(self.opf_path), _PARSER)
        except KeyError as exc:
            raise LibyxEpubError("the OPF the container names is not in the zip") from exc
        self.version = self.opf.get("version") or ""
        self.uid = self._identifier()
        self.title = self._first_text("title")
        self.IDENTIFIER_ID = self.opf.get("unique-identifier") or ""
        #: Set only when the wrapper assigns `guide`; `None` means "read the
        #: `<guide>` element", which is the normal case.
        self._guide: list[dict] | None = None
        #: The wrapper mutates this in place; `write_book` serialises it back
        #: only if it differs from what was read (see `_write_metadata`).
        self._language: str | None = None
        self.metadata = _read_metadata(self.opf)
        self._metadata_read = copy.deepcopy(self.metadata)
        self.direction = (self.opf.find("opf:spine", NS).get(
            "page-progression-direction")
            if self.opf.find("opf:spine", NS) is not None else None)
        self.toc: list = []
        self.spine = [(r.get("idref"), r.get("linear", "yes"))
                      for r in self.opf.findall("opf:spine/opf:itemref", NS)]
        self._spine_read = list(self.spine)
        #: **The manifest, built once and owned.** `get_items()` used to be a
        #: generator that constructed a fresh `LibyxItem` per call, so
        #: `item.set_content(…)` wrote to an object the next call discarded —
        #: the deeper half of D-655. Everything that mutates an item now
        #: mutates the book's own, and `write_book` reads the same objects.
        self._items: list[LibyxItem] = self._build_items()

    def _build_items(self) -> list["LibyxItem"]:
        out: list[LibyxItem] = []
        for element in self.opf.findall("opf:manifest/opf:item", NS):
            properties = (element.get("properties") or "").split()
            media_type = element.get("media-type") or ""
            out.append(LibyxItem(
                uid=element.get("id") or "",
                file_name=element.get("href") or "",
                media_type=media_type,
                properties=properties,
                _book=self,
                is_nav="nav" in properties,
                # By media type OR by extension. One book of the reference
                # library declares its NCX `text/xml`, and the backend being
                # replaced then types it as a plain item and copies the SOURCE
                # bytes verbatim on write, silently discarding every mutation
                # of `book.toc` (contract W-4). That compensation is not ported
                # — the defect is not reproduced in the first place, and D-656
                # measured that its body is reached in 0 of 1 003 books.
                is_ncx=(media_type == "application/x-dtbncx+xml"
                        or element.get("href", "").lower().endswith(".ncx")),
            ))
        return out

    # ── the archive ─────────────────────────────────────────────────────────

    def zip_name(self, opf_relative: str) -> str:
        href = unquote(opf_relative.split("#")[0])
        joined = posixpath.join(self.opf_dir, href) if self.opf_dir else href
        for candidate in (posixpath.normpath(joined), href, opf_relative):
            if candidate in self._names:
                return candidate
        raise KeyError(opf_relative)

    def read_entry(self, opf_relative: str) -> bytes:
        name = self.zip_name(opf_relative)
        if self._zip is None:
            raise KeyError(opf_relative)
        return self._replaced.get(name) or self._zip.read(name)

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()

    # ── the manifest ────────────────────────────────────────────────────────

    def get_items(self) -> Iterator[LibyxItem]:
        """The manifest, in order. The SAME objects on every call (D-657)."""
        return iter(list(self._items))

    def add_item(self, item: "LibyxItem") -> "LibyxItem":
        """Put a new document or resource into the book.

        **The colophon, the translation notes and the bilingual stylesheet all
        arrive here**, and until D-657 this method did not exist: `LibyxBook`
        answered `add_item` with `AttributeError`, all three injections are
        best-effort, and the delivered book simply lacked the page — 39 of 39
        books lost their colophon in silence (D-655).

        The item is added to the owned manifest AND to the OPF's `<manifest>`,
        because the OPF is what the writer serialises. A new item carries its
        bytes in `_content` and has no entry in the source archive, so
        `write_book` creates one for it.
        """
        item._book = self
        if not item.uid:
            # **ebooklib mints an id here and the callers rely on it** — the
            # two PDF builders call `new_document(title=…, file_name=…)` with
            # no uid at all, and an item with an empty id cannot be named by a
            # spine `itemref`, which makes every nav and NCX entry pointing at
            # it "a reference to a resource that is not a spine item"
            # (measured: 15 epubcheck errors across 5 PDF-built books before
            # this, against 0 from the other backend — D-663).
            #
            # Minted from the href's stem rather than `chapter_N`: it is
            # stable, it is legible in a manifest, and `ncname_safe` is
            # already the one place that knows how Libyx spells an id.
            stem = ncname_safe(posixpath.basename(item.file_name).rsplit(".", 1)[0])
            candidate = stem or "item"
            taken = {i.uid for i in self._items}
            n = 2
            while candidate in taken:
                candidate = f"{stem or 'item'}_{n}"
                n += 1
            item.uid = candidate
        existing = next((i for i in self._items if i.uid == item.uid), None)
        if existing is not None:
            self._items[self._items.index(existing)] = item
        else:
            self._items.append(item)
        manifest = self.opf.find("opf:manifest", NS)
        if manifest is None:
            manifest = etree.SubElement(self.opf, "{%s}manifest" % OPF_NS)
        for element in manifest.findall("opf:item", NS):
            if element.get("id") == item.uid:
                manifest.remove(element)
        element = etree.SubElement(manifest, "{%s}item" % OPF_NS)
        element.set("id", item.uid)
        element.set("href", item.file_name)
        element.set("media-type", item.media_type)
        if item.properties:
            element.set("properties", " ".join(item.properties))
        return item

    def get_items_of_type(self, item_type: int) -> Iterator[LibyxItem]:
        return (i for i in self.get_items() if i.get_type() == item_type)

    def get_item_with_id(self, uid: str) -> LibyxItem | None:
        return next((i for i in self.get_items() if i.uid == uid), None)

    def get_item_with_href(self, href: str) -> LibyxItem | None:
        return next((i for i in self.get_items() if i.get_name() == unquote(href)), None)

    @property
    def guide(self) -> list[dict]:
        """The EPUB 2 `<guide>`, as the list of dicts the wrapper reads.

        **Its absence was silent and expensive** (D-655). `app.epub`'s
        `_read_opf_guide` reads it as `getattr(book, "guide", None) or []`, so
        a backend without the attribute answers "this book has no guide"
        rather than raising — and 814 of 1 000 books lost their landmarks
        entirely. Landmarks feed `chapter_is_non_translatable`, which decides
        what is carried over untranslated instead of being paid for as prose,
        so the quiet answer cost money as well as fidelity.

        `type` and `href` are what the reader needs; `title` is carried
        because ebooklib carries it and the shape is the wrapper's.
        """
        if self._guide is not None:
            return self._guide
        out: list[dict] = []
        for reference in self.opf.findall("opf:guide/opf:reference", NS):
            entry = {"type": reference.get("type") or "",
                     "href": reference.get("href") or ""}
            if reference.get("title") is not None:
                entry["title"] = reference.get("title") or ""
            out.append(entry)
        return out

    @guide.setter
    def guide(self, value: list[dict]) -> None:
        """Assignable, because the wrapper assigns it.

        `Book` writes `guide` down as a plain list and `_read_opf_guide`'s
        fallback path replaces it wholesale on a book whose `<guide>` the
        backend could not read. A read-only property raised `AttributeError`
        there — inside a repair, which is the quietest place for one.
        The assignment shadows the tree for reads; the `<guide>` element
        itself is not rewritten, because nothing downstream of the assignment
        writes the book back out expecting it to be.
        """
        self._guide = list(value)

    # ── metadata ────────────────────────────────────────────────────────────

    #: The shorthands the wrapper passes as a namespace, and what they mean.
    #: ebooklib resolves them out of its `NAMESPACES` table; these are the two
    #: members of it the codebase actually uses.
    _NAMESPACE_SHORTHANDS = {"DC": DC_NS, "OPF": OPF_NS}

    def get_metadata(self, namespace: str, name: str) -> list[tuple[str, dict]]:
        """Metadata rows, read from `self.metadata` and never from the tree.

        **It read the OPF tree, and that made two sources of truth** (D-668).
        The dict is what `apply_translation_metadata` and
        `_backfill_missing_uid` edit and what `_write_metadata` serialises, so
        a tree read answered with the publisher's values for the whole span
        between the edit and the write. Two consequences were live, not
        theoretical: `app.storage`'s cover lookup asks
        `get_metadata("OPF", "cover")`, which the tree route could not answer
        at all because it looked for an `<opf:cover>` element rather than the
        `<meta name="cover">` the dict files under that key — so **no book
        opened with this backend had a cover** — and the identifier backfill
        could not see the row it had just filled in.

        Reading the dict makes the two agree by construction, which is the
        same reason ebooklib does it: there, the dict IS the store.
        """
        key = self._NAMESPACE_SHORTHANDS.get(namespace, namespace)
        return list(self.metadata.get(key, {}).get(name, []))

    @property
    def language(self) -> str | None:
        """The book's `dc:language`, read from the tree.

        Settable because `apply_translation_metadata` assigns it — ebooklib
        carries a plain attribute there, and the wrapper sets both it and the
        `metadata` dict so the two cannot disagree. Assignment here records the
        value and leaves the tree to `metadata`, which is the authority: a
        setter that wrote the element too would put the target language in the
        file twice.
        """
        if self._language is not None:
            return self._language
        return self._first_text("language")

    @language.setter
    def language(self, value: str | None) -> None:
        self._language = value

    def set_direction(self, direction: str | None) -> None:
        """Reading direction, on the spine where an EPUB keeps it."""
        self.direction = direction
        spine = self.opf.find("opf:spine", NS)
        if spine is None:
            return
        if direction:
            spine.set("page-progression-direction", direction)
        else:
            spine.attrib.pop("page-progression-direction", None)

    def add_metadata(self, namespace: Any, name: str, value: Any,
                     others: dict | None = None) -> None:
        """Append a metadata row, in the wrapper's own vocabulary.

        `"DC"` and `None` are ebooklib's spellings for "the Dublin Core
        namespace" and "a bare `<meta>`", and `app.epub._backfill_missing_uid`
        and `app.pdf_epub` both use them. Matched rather than improved: the
        callers are production code and this backend's job is to be usable by
        them unchanged.
        """
        key = DC_NS if namespace in ("DC", DC_NS) else namespace
        self.metadata.setdefault(key, {}).setdefault(name, []).append(
            (value, dict(others or {})))

    def set_title(self, title: str) -> None:
        """Replace `dc:title`. Through the dict, which is the authority.

        `self.title` is kept in step because the navigation seeder reads it —
        it was set only in `__init__` from the OPF, so a constructed book's nav
        got an empty `<title>`, which epubcheck rejects (D-663).
        """
        self.metadata.setdefault(DC_NS, {})["title"] = [(title, {})]
        self.title = title

    def set_language(self, lang: str) -> None:
        """Replace `dc:language`, and keep the plain attribute in step."""
        self.metadata.setdefault(DC_NS, {})["language"] = [(lang, {})]
        self._language = lang

    def set_identifier(self, uid: str) -> None:
        """Replace `dc:identifier` with one row, and become that identifier.

        One row, not an appended one, because that is what the name means to
        the callers and what ebooklib does — `app.epub._backfill_missing_uid`
        documents the consequence (it deliberately writes the value into the
        empty element instead of calling this, so a book's other identifiers
        survive) and that reasoning only holds if this behaves as described.
        """
        attrs = {"id": self.IDENTIFIER_ID} if self.IDENTIFIER_ID else {}
        self.metadata.setdefault(DC_NS, {})["identifier"] = [(uid, attrs)]
        self.uid = uid

    def add_author(self, author: str, file_as: Any = None,
                   role: Any = None, uid: str = "creator") -> None:
        """Append a `dc:creator`, with the refinements EPUB 2 spells inline."""
        attrs: dict = {}
        if uid:
            attrs["id"] = uid
        if file_as:
            attrs["{%s}file-as" % OPF_NS] = file_as
        if role:
            attrs["{%s}role" % OPF_NS] = role
        self.metadata.setdefault(DC_NS, {}).setdefault(
            "creator", []).append((author, attrs))

    def metadata_changed(self) -> bool:
        return self.metadata != self._metadata_read

    def spine_changed(self) -> bool:
        return list(self.spine) != self._spine_read

    def archive_name(self, opf_relative: str) -> str:
        """Where an item's href lives in the archive, existing or not.

        `zip_name` answers only for entries the source already has, which is
        the right question when reading and the wrong one when writing an item
        that was just added.
        """
        href = unquote(opf_relative.split("#")[0])
        joined = posixpath.join(self.opf_dir, href) if self.opf_dir else href
        return posixpath.normpath(joined)

    def _first_text(self, name: str) -> str | None:
        element = self.opf.find(f"opf:metadata/dc:{name}", NS)
        return (element.text or "").strip() if element is not None else None

    def _identifier(self) -> str:
        wanted = self.opf.get("unique-identifier") or ""
        declared = self.opf.findall("opf:metadata/dc:identifier", NS)
        for element in declared:
            if element.get("id") == wanted and (element.text or "").strip():
                return element.text.strip()
        for element in declared:
            if (element.text or "").strip():
                return element.text.strip()
        return wanted


def _nav_toc(book: LibyxBook, item: LibyxItem) -> list:
    from app.epub_backend import TocHeading, TocLeaf

    # **XML first, and the HTML fallback is told the encoding.** lxml's HTML
    # parser guesses Latin-1 when a document declares its encoding only in an
    # XML declaration, so `1\xa0\xa0A Feline Feeding` came back as
    # `1Â\xa0Â\xa0A Feline Feeding` — mojibake in the owned table of contents,
    # which the writer then puts in the delivered file. A nav document is
    # XHTML; parsing it as XML is both correct and what fixes this.
    data = item.get_content()
    try:
        root = etree.fromstring(data, _PARSER)
    except etree.XMLSyntaxError:
        root = etree.fromstring(data, etree.HTMLParser(encoding="utf-8"))
    base = posixpath.dirname(item.get_name())

    def resolve(href: str) -> str:
        return posixpath.normpath(posixpath.join(base, href)) if base else href

    # An XML parse keeps the XHTML namespace; an HTML fallback does not. The
    # walker asks for both spellings rather than branching on which parser won.
    ns = etree.QName(root).namespace if isinstance(root.tag, str) else None

    def tag(name: str) -> str:
        return "{%s}%s" % (ns, name) if ns else name

    def first_child(parent, name: str):
        found = parent.find(tag(name))
        return found if found is not None else parent.find(name)

    def walk(ol) -> list:
        out: list = []
        items = ol.findall(tag("li")) or ol.findall("li")
        for li in items:
            # `or` on an lxml element is a truth test on its child count, so
            # `li.find("a") or li.find("span")` skips an `<a>` with no children
            # — which is every ordinary TOC link.
            anchor = first_child(li, "a")
            if anchor is None:
                anchor = first_child(li, "span")
            title = "".join(anchor.itertext()).strip() if anchor is not None else None
            href = (anchor.get("href") if anchor is not None else None) or ""
            nested = first_child(li, "ol")
            if nested is not None:
                out.append(TocHeading(title=title, href=resolve(href) if href else "",
                                      children=walk(nested)))
            elif href:
                out.append(TocLeaf(href=resolve(href), title=title))
        return out

    for nav in root.iter(tag("nav"), "nav"):
        if (nav.get("{%s}type" % NS["epub"]) or nav.get("type")) == "toc":
            first = first_child(nav, "ol")
            return walk(first) if first is not None else []
    first = root.find(".//" + tag("ol"))
    if first is None:
        first = root.find(".//ol")
    return walk(first) if first is not None else []


def _ncx_toc(book: LibyxBook, item: LibyxItem) -> list:
    from app.epub_backend import TocHeading, TocLeaf

    root = etree.fromstring(item.get_content(), _PARSER)
    base = posixpath.dirname(item.get_name())

    def resolve(href: str) -> str:
        return posixpath.normpath(posixpath.join(base, href)) if base else href

    def walk(parent) -> list:
        out: list = []
        for point in parent.findall("ncx:navPoint", NS):
            label = point.find("ncx:navLabel/ncx:text", NS)
            title = (label.text or "").strip() if label is not None else None
            content = point.find("ncx:content", NS)
            href = (content.get("src") if content is not None else "") or ""
            children = walk(point)
            if children:
                out.append(TocHeading(title=title,
                                      href=resolve(href) if href else "",
                                      children=children))
            else:
                out.append(TocLeaf(href=resolve(href), title=title,
                                   uid=point.get("id")))
        return out

    nav_map = root.find("ncx:navMap", NS)
    return walk(nav_map) if nav_map is not None else []


# ── writing the navigation back ─────────────────────────────────────────────


def _relative_to(item: "LibyxItem", opf_relative_href: str) -> str:
    """An OPF-relative href, respelled relative to `item`'s own directory.

    Owned entries hold OPF-relative hrefs — that is the one coordinate space
    the reader resolves everything into. A navigation document points at its
    targets relative to *itself*, so the two differ for any book that keeps its
    nav in a subdirectory.
    """
    base = posixpath.dirname(item.get_name())
    if not base:
        return opf_relative_href
    path, _, fragment = opf_relative_href.partition("#")
    out = posixpath.relpath(path, base) if path else ""
    return f"{out}#{fragment}" if fragment else out


def _minted_uid(href: str, position: int) -> str:
    """A deterministic id for a leaf that arrived without one.

    `app.epub.ensure_toc_uids` mints these before every production write, so
    this fires only for a caller that used the backend raw. It is here anyway
    because **the requirement is genuine and the wrapper's mechanism is a
    workaround** (contract W-5): an NCX needs an id per navPoint, and a backend
    that raises on a missing one — which is what ebooklib does, and the whole
    reason the wrapper exists — is a backend with a hole in it.

    The shape matches the wrapper's on purpose, so two ids for one book cannot
    read as coming from two different schemes — including the number, which is
    the entry's POSITION and not a count of how many ids have been minted so
    far. A counter would make every later id move the moment an earlier leaf
    gained one of its own.
    """
    stem = ncname_safe(href.split("#")[0].rsplit("/", 1)[-1].rsplit(".", 1)[0])
    return f"toc_{stem}_{position}" if stem else f"toc_{position}"


def _depth(entries: list, level: int = 1) -> int:
    deepest = level
    for entry in entries:
        if getattr(entry, "children", None):
            deepest = max(deepest, _depth(entry.children, level + 1))
    return deepest


def _build_navmap(book: "LibyxBook", ncx: "LibyxItem") -> "etree._Element":
    """`<navMap>` rebuilt from `book.toc`.

    **Ids are made unique here, and they have to be** (D-670). Two synthesisers
    write into one namespace and they count different populations:

      * a leaf's uid comes from `app.epub.ensure_toc_uids`, `toc_{stem}_{n}`
        where `n` counts LEAVES — a heading deliberately consumes no number;
      * a heading has no uid at all, so `_minted_uid` builds `toc_{stem}_{p}`
        where `p` is its position among ALL navPoints, headings included.

    A heading with no href of its own borrows its first descendant's, so it
    shares that leaf's `stem`; when the two counters happen to agree on the
    number the ids are equal, and epubcheck reports `RSC-005`. Measured over
    the reference shelf with every uid synthesised — which is the state every
    *translated* book reaches, because the cached-TOC path drops the
    publisher's ids — **98 of 1 003 books collided, 330 ids in total.**

    The fix is a uniqueness guarantee rather than a third numbering scheme,
    because a scheme can collide again for a reason nobody predicted. An entry
    that actually carries a uid keeps it and the minted heading id yields, so
    the bytes move only where they were invalid: the other 905 books are
    untouched.
    """
    from app.epub_backend import TocHeading

    nav_map = etree.Element("{%s}navMap" % NS["ncx"])
    order = [0]

    #: Every uid the TOC actually carries. A minted id must avoid all of them,
    #: not merely the ones emitted so far — the colliding leaf is usually
    #: emitted *after* the heading that borrowed its href.
    owned: set[str] = set()

    def collect(entries):
        for entry in entries:
            uid = getattr(entry, "uid", None)
            if uid:
                owned.add(uid)
            collect(getattr(entry, "children", None) or [])

    collect(book.toc)
    used: set[str] = set()

    def unique(candidate: str, *, minted: bool) -> str:
        # `_2`, `_3`… keeps the result an NCName and keeps the shape readable
        # next to its neighbours. A minted id also avoids `owned`; a real uid
        # only has to avoid what is already on the page, which it does unless
        # one leaf object appears twice in the tree.
        avoid = (used | owned) if minted else used
        out, n = candidate, 2
        while out in avoid:
            out = f"{candidate}_{n}"
            n += 1
        used.add(out)
        return out

    def emit(parent, entries):
        for entry in entries:
            children = getattr(entry, "children", None) or []
            href = entry.href or ""
            # A heading with no href still needs one: an NCX `<content src>` is
            # required. It borrows its first descendant's, which is what a
            # reader would land on anyway.
            if not href and children:
                href = _first_href(children)
            order[0] += 1
            point = etree.SubElement(parent, "{%s}navPoint" % NS["ncx"])
            uid = getattr(entry, "uid", None)
            point.set("id", unique(uid, minted=False) if uid
                      else unique(_minted_uid(href, order[0]), minted=True))
            # `playOrder` is NOT set here: it is one sequence over the whole
            # NCX, and only `_number_play_order` can see the whole document.
            label = etree.SubElement(point, "{%s}navLabel" % NS["ncx"])
            text = etree.SubElement(label, "{%s}text" % NS["ncx"])
            text.text = entry.title if entry.title is not None else ""
            content = etree.SubElement(point, "{%s}content" % NS["ncx"])
            content.set("src", _relative_to(ncx, href))
            if isinstance(entry, TocHeading) or children:
                emit(point, children)

    emit(nav_map, book.toc)
    # Indented rather than emitted as one line: the rest of the document keeps
    # the publisher's formatting, and a navMap that is a single 40 KB line next
    # to it is a diff nobody can read. `etree.indent` touches only this
    # subtree, so no other element's whitespace moves — which is the difference
    # from `pretty_print`, whose reformatting of inline runs inside chapter
    # markup is one of the defects this backend exists to stop reproducing.
    etree.indent(nav_map, space="  ", level=1)
    return nav_map


def _first_href(entries: list) -> str:
    for entry in entries:
        if entry.href:
            return entry.href
        nested = getattr(entry, "children", None) or []
        found = _first_href(nested)
        if found:
            return found
    return ""


def _borrowed(projection: list) -> list:
    """Fill an entry's empty href from its first descendant's.

    Both sides of the comparison have to be normalised the same way. A heading
    with no destination of its own is written with its first child's — an NCX
    `<content src>` is required and a nav `<a>` without one is a dead entry —
    so a publisher's markup that already spells it out and one that leaves it
    empty describe the same table of contents and must compare equal.
    """
    out = []
    for href, title, children in projection:
        kids = _borrowed(children)
        if not href:
            href = next((h for h, _t, _c in kids if h), "")
        out.append((href, title, kids))
    return out


def _owned_projection(entries: list, item: "LibyxItem") -> list:
    """`book.toc` as (href-relative-to-`item`, title, children) triples."""
    out = []
    for entry in entries:
        children = getattr(entry, "children", None) or []
        href = entry.href or (_first_href(children) if children else "")
        out.append((_relative_to(item, href),
                    (entry.title or ""),
                    _owned_projection(children, item)))
    return out


def _ol_projection(ol, xhtml: str) -> list:
    """A publisher's `<ol>` in the same shape, so the two can be compared."""
    out = []
    for li in ol.findall("{%s}li" % xhtml):
        anchor = li.find("{%s}a" % xhtml)
        if anchor is None:
            anchor = li.find("{%s}span" % xhtml)
        nested = li.find("{%s}ol" % xhtml)
        out.append(((anchor.get("href") or "") if anchor is not None else "",
                    "".join(anchor.itertext()).strip() if anchor is not None else "",
                    _ol_projection(nested, xhtml) if nested is not None else []))
    return out


def _navmap_projection(parent) -> list:
    out = []
    for point in parent.findall("ncx:navPoint", NS):
        label = point.find("ncx:navLabel/ncx:text", NS)
        content = point.find("ncx:content", NS)
        out.append(((content.get("src") or "") if content is not None else "",
                    (label.text or "").strip() if label is not None else "",
                    _navmap_projection(point)))
    return out


#: The three element types that share the NCX's single `playOrder` sequence.
_ORDERED = ("navPoint", "navTarget", "pageTarget")


def _ordered_nodes(root) -> list:
    """Every `playOrder`-bearing element, in document order."""
    return [e for e in root.iter()
            if isinstance(e.tag, str) and e.tag.rsplit("}", 1)[-1] in _ORDERED]


def _play_target(node) -> str | None:
    content = node.find("{%s}content" % NS["ncx"])
    return content.get("src") if content is not None else None


def _play_order_is_valid(root) -> bool:
    """Do this document's `playOrder` values satisfy all three spec rules?

    Contiguous from 1 across the whole NCX; one target never carries two
    values; one value never covers two targets. Asked of the tree the writer is
    **about to emit**, not of the source — pruning and the synthesised entries
    (D-623, D-628, D-635, D-636) add and remove navPoints, so a numbering that
    was valid in the file can be broken by the time we write it.
    """
    nodes = _ordered_nodes(root)
    if not nodes:
        return True
    values = [node.get("playOrder") for node in nodes]
    if not all(v and v.isdigit() and int(v) > 0 for v in values):
        return False
    numbers = [int(v) for v in values]
    if sorted(set(numbers)) != list(range(1, max(numbers) + 1)):
        return False
    by_target: dict[object, set[str]] = {}
    by_value: dict[str, set[object]] = {}
    for node, value in zip(nodes, values):
        target = _play_target(node)
        key = target if target is not None else id(node)
        by_target.setdefault(key, set()).add(value)
        by_value.setdefault(value, set()).add(key)
    return (all(len(v) == 1 for v in by_target.values())
            and all(len(t) == 1 for t in by_value.values()))


def _renumber_play_order(root) -> None:
    """Assign `playOrder` across the WHOLE NCX, by distinct target.

    Numbering by **distinct target in document order** satisfies all three
    conditions by construction, which is the reason to do it that way rather
    than patch whichever one epubcheck happened to report. It is applied across
    the whole document because a `<pageList>` shares the sequence: repairing
    the navMap alone cannot close a gap that spans both.
    """
    numbers: dict[object, int] = {}
    for node in _ordered_nodes(root):
        target = _play_target(node)
        key = target if target is not None else id(node)
        if key not in numbers:
            numbers[key] = len(numbers) + 1
        node.set("playOrder", str(numbers[key]))


def _apply_play_order(root, inherited: dict[str, str] | None) -> None:
    """`playOrder` for the document about to be written (D-652).

    **Preserve valid publisher values; regenerate only what is broken.** The
    same principle as `ncname_safe`'s "mint strictly, preserve what the book
    shipped", and it is the third time it has decided a question here.

    A blanket renumber was implemented first and rejected. It was measured
    harmless — none of the 12 books with a `<pageList>` validated worse for it
    — but harmless is not necessary: those books' numbering was already valid,
    and rewriting a publisher's values for no gain is the same thing ebooklib's
    markup rewrite was rejected for. epubcheck is the validity gate, not the
    fidelity gate.

    So each regenerated navPoint takes back the value the source gave that
    target, the untouched `<pageList>` keeps its own, and the composite is
    audited. Only if THAT is invalid is the whole document renumbered — which
    is unavoidable once both sections share the number space, because there is
    no piecewise repair that keeps the sequence contiguous.

    `inherited=None` means the source used no `playOrder` at all: it is
    `#IMPLIED` in the DTD, and a publisher who left it out does not get it back
    from us.
    """
    nodes = _ordered_nodes(root)
    if inherited is None:
        for node in nodes:
            node.attrib.pop("playOrder", None)
        return
    for node in nodes:
        if node.get("playOrder"):
            continue
        target = _play_target(node)
        value = inherited.get(target) if target is not None else None
        if value:
            node.set("playOrder", value)
    if not _play_order_is_valid(root):
        _renumber_play_order(root)


def _rewrite_ncx(book: "LibyxBook", ncx: "LibyxItem") -> bytes | None:
    """The source NCX with its `<navMap>` replaced. `None` when unchanged.

    **The rest of the document is left alone**, and that is the difference from
    the backend being replaced: `<head>`, `<docTitle>`, `<docAuthor>` and any
    `<pageList>` survive because nothing here regenerates them. `dtb:depth` is
    corrected, because it describes the navMap and would otherwise lie.

    Returning `None` for an unchanged document is what lets an untouched book
    come out byte-for-byte identical: a writer that always re-serialises makes
    every book differ, and then a comparison cannot see which ones it changed.
    """
    try:
        root = etree.fromstring(ncx.get_content(), _PARSER)
    except etree.XMLSyntaxError:
        return None
    # What the source said, captured before the navMap is replaced: the
    # regenerated navPoints inherit their targets' values from here.
    inherited: dict[str, str] | None = {}
    for node in _ordered_nodes(root):
        value, target = node.get("playOrder"), _play_target(node)
        if value and target is not None:
            inherited.setdefault(target, value)
    if not any(e.get("playOrder") for e in _ordered_nodes(root)):
        inherited = None
    old_map = root.find("ncx:navMap", NS)
    if old_map is not None:
        # **Compared as a table of contents, not as bytes.** Serialising the
        # rebuild and diffing the strings says "differs" for every book,
        # because the publisher's markup carries attributes the owned entries
        # have no room for — and then the rewrite lands even where nothing
        # changed, taking those attributes with it. Measured: chapter files
        # linking back to `toc.xhtml#toc-prologue` lost their targets in 15
        # books, 702 broken fragments, because the rebuilt list dropped the
        # publisher's ids.
        if (_borrowed(_navmap_projection(old_map))
                == _borrowed(_owned_projection(book.toc, ncx))):
            return None
        root.replace(old_map, _build_navmap(book, ncx))
    else:
        root.append(_build_navmap(book, ncx))
    for meta in root.findall("ncx:head/ncx:meta", NS):
        if meta.get("name") == "dtb:depth":
            meta.set("content", str(_depth(book.toc)))
    _apply_play_order(root, inherited)
    return etree.tostring(root, xml_declaration=True, encoding="utf-8")


def _build_ol(book: "LibyxBook", nav: "LibyxItem", entries: list, xhtml: str):
    ol = etree.Element("{%s}ol" % xhtml)
    for entry in entries:
        children = getattr(entry, "children", None) or []
        li = etree.SubElement(ol, "{%s}li" % xhtml)
        href = entry.href or (_first_href(children) if children else "")
        if href:
            anchor = etree.SubElement(li, "{%s}a" % xhtml)
            anchor.set("href", _relative_to(nav, href))
        else:
            anchor = etree.SubElement(li, "{%s}span" % xhtml)
        # **`None` and `''` are different titles and must stay different
        # bytes** (D-668). `None` leaves the element empty, which lxml writes
        # as `<a href="…"/>`; `''` sets empty text, which it writes as
        # `<a href="…"></a>`. Collapsing both to `""` erased a distinction the
        # contract records in 28 books of the reference library, and byte
        # identity against the source is the measurement this backend is
        # judged on.
        anchor.text = entry.title
        if children:
            li.append(_build_ol(book, nav, children, xhtml))
    return ol


#: A nav document with nothing in it but the toc `<nav>` the writer fills.
#: EPUB 3 by construction (D-663) — a book built from nothing has no publisher
#: version to preserve, so §3f's rule resolves to 3.0 and this is 3.0 shaped.
_EMPTY_NAV = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml" '
    'xmlns:epub="http://www.idpf.org/2007/ops" lang="{lang}" '
    'xml:lang="{lang}"><head><title>{title}</title></head><body>'
    '<nav epub:type="toc" id="toc"><ol/></nav></body></html>')

#: An NCX with an empty `<navMap>`, likewise.
_EMPTY_NCX = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
    '<head><meta name="dtb:uid" content="{uid}"/></head>'
    '<docTitle><text>{title}</text></docTitle><navMap/></ncx>')


#: The one file an EPUB must have at a fixed path, written for a book that has
#: no source archive to copy it from.
_CONTAINER = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<container version="1.0" '
    'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
    '<rootfiles><rootfile full-path="{opf}" '
    'media-type="application/oebps-package+xml"/></rootfiles></container>')


def _seed_navigation(book: "LibyxBook", item: "LibyxItem") -> None:
    """Give a constructed nav or NCX a document for the writer to fill.

    **The writer patches; it does not generate** — that is D-649's shape and it
    is why an untouched book comes out byte-identical. A book built from
    nothing has no document to patch, so one is seeded here and the same
    `_rewrite_nav` / `_rewrite_ncx` then does the only job it knows. The
    alternative — a second, generating code path inside the writer — would be
    two ways of producing a navigation document, which is the divergence this
    project keeps finding at the bottom of its bugs.

    Only ever called for an item with no content of its own.
    """
    from xml.sax.saxutils import escape

    # Never empty: epubcheck rejects `<title/>`, and a book with no title is a
    # book whose builder has not called `set_title` yet.
    title = escape(book.title or book.uid or "Untitled")
    if item.is_ncx:
        item.set_content(_EMPTY_NCX.format(
            uid=escape(book.uid or ""), title=title).encode("utf-8"))
    else:
        item.set_content(_EMPTY_NAV.format(
            lang=escape(book.language or "en"), title=title).encode("utf-8"))


def _rewrite_nav(book: "LibyxBook", nav: "LibyxItem") -> bytes | None:
    """The source nav document with the toc `<nav>`'s `<ol>` replaced.

    **Only that one `<ol>`.** A landmarks nav, a page-list nav, the document's
    own `<head>`, its stylesheets and anything else the publisher put there are
    not this function's business — and regenerating the whole document is how
    the backend being replaced turned a six-line table of contents into 18 KB
    of page list (contract W-... the `page_list` flag exists for exactly that).
    Copying what you did not touch is the rule; this is it applied inside a
    document instead of across an archive.
    """
    try:
        root = etree.fromstring(nav.get_content(), _PARSER)
    except etree.XMLSyntaxError:
        return None
    xhtml = etree.QName(root).namespace or NS["x"]
    toc_nav = None
    for candidate in root.iter("{%s}nav" % xhtml):
        if candidate.get("{%s}type" % NS["epub"]) == "toc":
            toc_nav = candidate
            break
    if toc_nav is None:
        for candidate in root.iter("{%s}nav" % xhtml):
            toc_nav = candidate
            break
    if toc_nav is None:
        return None
    old_ol = toc_nav.find("{%s}ol" % xhtml)
    if old_ol is not None and (_borrowed(_ol_projection(old_ol, xhtml))
                               == _borrowed(_owned_projection(book.toc, nav))):
        # Unchanged as a table of contents: the publisher's list stays, ids and
        # all. See `_rewrite_ncx` for what replacing it unconditionally cost.
        return None
    new_ol = _build_ol(book, nav, book.toc, xhtml)
    etree.indent(new_ol, space="  ", level=3)
    if old_ol is not None:
        toc_nav.replace(old_ol, new_ol)
    else:
        toc_nav.append(new_ol)
    return etree.tostring(root, xml_declaration=True, encoding="utf-8")


def read_book(path: str | Path, *, ignore_ncx: bool) -> LibyxBook:
    """Open `path`. `ignore_ncx=True` makes the EPUB 3 nav win, as elsewhere."""
    try:
        book = LibyxBook(path)
    except LibyxEpubError:
        raise
    except Exception as exc:  # noqa: BLE001 — a bad zip is a bad book
        raise LibyxEpubError(f"cannot open {Path(path).name}: {exc}") from exc

    nav = next((i for i in book.get_items() if i.is_nav), None)
    ncx = next((i for i in book.get_items() if i.is_ncx), None)
    order = (nav, ncx) if ignore_ncx else (ncx, nav)
    for item in order:
        if item is None:
            continue
        try:
            entries = _nav_toc(book, item) if item.is_nav else _ncx_toc(book, item)
        except Exception:  # noqa: BLE001 — a TOC we cannot parse is an empty one
            continue
        if entries:
            book.toc = entries
            break
    return book


_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


def _stamp_root_attributes(item: "LibyxItem", data: bytes) -> bytes:
    """Put `item.direction` and `item.lang` on the document's root `<html>`.

    **Storing the two attributes is not delivering them** (D-668). ebooklib
    rebuilds every document's root element on write and re-emits `dir` and
    `lang` from these two fields, which is why `apply_translation_metadata`
    sets them on the item rather than on the chapter tree
    (`app/epub.py`, step 1b). This backend does not rebuild anything, so both
    were stored and neither shipped: a Hebrew or Arabic translation went out
    with no `dir="rtl"` on any page, which is half of what EPUB 3.3 §5.7.1
    requires for right-to-left rendering — the spine's
    `page-progression-direction` was already correct, so the book paged the
    right way and every page inside it read the wrong way.

    **A document with neither field set is returned untouched**, bytes and
    all. Only `apply_translation_metadata` sets them, and only on a
    translation, so a pass-through write still copies the publisher's
    documents through unchanged — the property the corpus measurements rest
    on.

    A document this cannot parse is returned as it came. The alternative is
    to fail a book's write over an attribute, and the attribute is a rendering
    hint on markup we did not author.
    """
    if item.direction is None and not item.lang and not item.links:
        return data
    try:
        root = etree.fromstring(data, _PARSER)
    except etree.XMLSyntaxError:
        return data
    if etree.QName(root).localname.lower() != "html":
        return data
    if item.direction:
        root.set("dir", item.direction)
    else:
        # An LTR target on an RTL source: the attribute has to GO, not stay.
        root.attrib.pop("dir", None)
    if item.lang:
        root.set("lang", item.lang)
        root.set(_XML_LANG, item.lang)
    if item.links:
        _emit_head_links(root, item.links)
    return etree.tostring(root, xml_declaration=True, encoding="utf-8")


def _emit_head_links(root, links: list[dict]) -> None:
    """Write `item.links` into `<head>` as `<link>` elements, once each.

    The colophon's stylesheet is attached with `add_link` rather than written
    into the page, because the `<head>` is rebuilt around it
    (`app/colophon.py`, `_attach_colophon_assets`). ebooklib emits those on
    write; this backend stored them and emitted nothing, so **every shipped
    colophon carried its markup and none of its styling** — the failure the
    inline-`<style>` era was fixed to end.

    **Keyed by `href`, and that is what makes it idempotent.**
    `_finalise_colophon_after_normalize` re-reads a written EPUB and writes it
    again, and `replace_colophon_in_book` re-attaches the stylesheet because a
    read does not parse `<head>` back into `item.links`. Without the check the
    second write would leave two identical `<link>` rows in the page.
    """
    head = root.find("{%s}head" % XHTML_NS)
    if head is None:
        head = etree.SubElement(root, "{%s}head" % XHTML_NS)
        root.insert(0, head)
    present = {
        (node.get("href") or "")
        for node in head.findall("{%s}link" % XHTML_NS)
    }
    for attrs in links:
        href = attrs.get("href") or ""
        if href in present:
            continue
        present.add(href)
        node = etree.SubElement(head, "{%s}link" % XHTML_NS)
        for key, value in attrs.items():
            node.set(key, str(value))


def write_book(book: Any, path: str | Path, *, modified: datetime | None = None,
               page_list: bool = True) -> None:
    """Copy the book back out, byte-for-byte where nothing touched it.

    Raises `LibyxEpubError` for a book this backend did not read — see gap 1.
    `page_list` is accepted and ignored: this backend does not regenerate the
    navigation documents at all (gap 2), so it has no page list to suppress.
    """
    if not isinstance(book, LibyxBook):
        raise LibyxEpubError(
            "the libyx backend can only write a book it read (named gap 1 in "
            "app/epub_libyx.py) — this book was built by another backend")
    # Metadata first, then the clock: `_write_metadata` rebuilds `<metadata>`
    # from the dict, so a `dcterms:modified` written before it would be wiped
    # by it. Measured the hard way — the element was simply absent.
    if book.metadata_changed():
        _write_metadata(book.opf, book.metadata)
    if book.spine_changed():
        _write_spine(book)
    if modified is not None:
        _set_modified(book, modified)
    out = Path(path)
    opf_bytes = etree.tostring(book.opf, xml_declaration=True, encoding="utf-8")
    # The navigation documents the SOURCE has, regenerated from `book.toc`;
    # never one it lacks, and `<package version>` is not touched at all. An
    # EPUB 2 stays an EPUB 2 — reshipping one as `version="3.0"` is among the
    # defects this backend exists to stop reproducing.
    rewritten: dict[str, bytes] = {}
    for item in book.get_items():
        if not (item.is_ncx or item.is_nav):
            continue
        if not item.get_content():
            # Built from nothing: seed a document so the patching writer has
            # something to patch (D-663).
            _seed_navigation(book, item)
        if item.is_ncx:
            data = _rewrite_ncx(book, item)
        else:
            data = _rewrite_nav(book, item)
        if data is not None:
            try:
                rewritten[book.zip_name(item.file_name)] = data
            except KeyError:
                # No source entry — a constructed book's navigation. It goes
                # out with the other new items.
                item.set_content(data)

    # **The content anyone set, keyed by where it goes in the archive.** This
    # is what D-655 was missing: the writer copied every entry from the source
    # zip and read a `_replaced` dict nothing wrote to, so a translated
    # chapter never reached the file. The navigation rewrites above take
    # precedence — they are built from `book.toc`, which is the later word on
    # what the navigation says.
    edited: dict[str, bytes] = {}
    fresh: list[tuple[str, bytes]] = []
    #: Content documents carrying a `dir` or `lang` to stamp on their root,
    #: keyed by archive name. A document with neither is not in here at all,
    #: which is what keeps a pass-through write byte-identical.
    stamp: dict[str, LibyxItem] = {}
    for item in book.get_items():
        if item.get_type() is ItemKind.DOCUMENT and (
                item.direction is not None or item.lang or item.links):
            try:
                stamp[book.zip_name(item.file_name)] = item
            except KeyError:
                pass
        if item._content is None:
            continue
        try:
            name = book.zip_name(item.file_name)
        except KeyError:
            # An item the source archive has no entry for — one that was
            # added to the book rather than read from it. It needs a new
            # entry, at the path its href names relative to the OPF.
            fresh.append((book.archive_name(item.file_name),
                          _stamp_root_attributes(item, item._content)))
            continue
        edited[name] = item._content

    try:
        _write_archive(book, out, opf_bytes, rewritten, edited, fresh, stamp)
    except OSError as exc:
        # **The same sentence for every way the write can end with no file**
        # (D-631, D-668). The guard below says "produced no file" when the
        # writer ran and left nothing; an unwritable destination never gets
        # that far, and reported the OS's own wording instead — so one
        # promise had two spellings depending on how it was broken. `errno`
        # is carried through, and the original stays as `__cause__`.
        raise OSError(
            exc.errno,
            f"EPUB write produced no file: {out}: {exc.strerror or exc}",
        ) from exc
    if not out.exists() or out.stat().st_size == 0:
        raise OSError(errno.ENOENT, f"EPUB write produced no file: {out}")
    # The archive clock, by the same derivation the other backend uses (D-645).
    from app.epub_backend import _pinned_date_time, pin_zip_timestamps
    pin_zip_timestamps(out, _pinned_date_time(getattr(book, "uid", None)))


def _write_archive(book, out: Path, opf_bytes: bytes, rewritten: dict,
                   edited: dict, fresh: list, stamp: dict) -> None:
    """Serialise the book into the archive at `out`. See `write_book`."""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo("mimetype"), b"application/epub+zip",
                    compress_type=zipfile.ZIP_STORED)
        written = {"mimetype"}
        if book._zip is None:
            # Built from nothing (D-663): there is no source archive to copy,
            # so the container and the OPF are written here. Everything else
            # falls through to the `fresh` loop below, which is the same loop
            # an added item goes through on a book that WAS read — one path
            # for "an item with bytes and no source entry", not two.
            zf.writestr(zipfile.ZipInfo("META-INF/container.xml"),
                        _CONTAINER.format(opf=book.opf_path).encode("utf-8"))
            zf.writestr(zipfile.ZipInfo(book.opf_path), opf_bytes)
            written |= {"META-INF/container.xml", book.opf_path}
        for info in (book._zip.infolist() if book._zip is not None else ()):
            name = info.filename
            if name in written or name.endswith("/"):
                continue
            written.add(name)
            if name == book.opf_path:
                data = opf_bytes
            elif name in rewritten:
                data = rewritten[name]
            elif name in edited:
                data = edited[name]
            else:
                data = book._replaced.get(name) or book._zip.read(name)
            if name in stamp and name not in rewritten:
                data = _stamp_root_attributes(stamp[name], data)
            entry = zipfile.ZipInfo(name)
            entry.compress_type = info.compress_type
            entry.external_attr = info.external_attr
            zf.writestr(entry, data)
        # Items the book gained after it was read, in manifest order.
        for name, data in fresh:
            if name in written:
                continue
            written.add(name)
            entry = zipfile.ZipInfo(name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(entry, data)


def _write_spine(book: LibyxBook) -> None:
    """Serialise `book.spine` back into the OPF's `<spine>`.

    Called only when it differs from what was read — the same rule
    `<metadata>` and the navigation documents follow, so a pass-through leaves
    the publisher's element alone. The three pages Libyx injects
    (colophon, translation notes, bilingual CSS) each insert an idref here,
    and without this the item reached the manifest and the archive and was
    never in the reading order.

    `toc` and `page-progression-direction` are attributes of `<spine>` itself
    and are preserved: only the `<itemref>` children are replaced.
    """
    spine = book.opf.find("opf:spine", NS)
    if spine is None:
        spine = etree.SubElement(book.opf, "{%s}spine" % OPF_NS)
    # `toc` names the NCX, and an EPUB with an NCX must set it. Written only
    # when this book actually has one, which is the inverse of the defect
    # D-654 measured in the other backend: `<spine toc="ncx">` in 4 books that
    # ship no NCX at all.
    ncx = next((i for i in book.get_items() if i.is_ncx), None)
    if ncx is not None and ncx.get_id():
        spine.set("toc", ncx.get_id())
    for child in list(spine):
        spine.remove(child)
    for entry in book.spine:
        # Three shapes, because the callers use three. A read book gives
        # `(idref, linear)`; `app.colophon` inserts the same; the PDF builders
        # write `["nav", *documents]` — bare id strings and **item objects**
        # side by side. ebooklib accepts all three, so this does too rather
        # than making two builders speak a different spine from everyone else.
        if isinstance(entry, tuple):
            idref, linear = entry
        elif hasattr(entry, "get_id"):
            idref, linear = entry.get_id(), "yes"
        else:
            idref, linear = entry, "yes"
        if not idref:
            continue
        element = etree.SubElement(spine, "{%s}itemref" % OPF_NS)
        element.set("idref", str(idref))
        if linear and linear != "yes":
            element.set("linear", str(linear))


def _set_modified(book: LibyxBook, when: datetime) -> None:
    """Stamp the modification time, **in the source's own EPUB version**.

    EPUB 3 spells it `<meta property="dcterms:modified">TEXT</meta>`; OPF 2.0.1
    has no `property` attribute at all and spells a `<meta>` as
    `name`/`content`. Writing the EPUB 3 form into an EPUB 2 package is invalid
    and epubcheck says so three times per book — **`RSC-005` in 57 of the 85
    replayed books, every one of them ours** `[measured 2026-09-08]`: none of
    those 57 sources carried the element before Libyx wrote it.

    It went unseen because the other backend does not have the problem for the
    worst possible reason: it rewrites `<package version>` to `3.0` on the way
    out, so its EPUB 3 metadata is valid in the EPUB 3 it silently created.
    Keeping the version is the point of this backend (D-649), and keeping it
    means everything Libyx *injects* has to be written in that version — see
    the injection-site table in `docs/EPUB_BACKEND_CONTRACT.md`.
    """
    metadata = book.opf.find("opf:metadata", NS)
    if metadata is None:
        return
    stamp = when.strftime("%Y-%m-%dT%H:%M:%SZ")
    epub2 = str(getattr(book, "version", "") or "").startswith("2")
    for element in metadata.findall("opf:meta", NS):
        if element.get("property") == "dcterms:modified":
            element.text = stamp
            return
        if element.get("name") == "dcterms:modified":
            element.set("content", stamp)
            return
    element = etree.SubElement(metadata, "{%s}meta" % NS["opf"])
    if epub2:
        element.set("name", "dcterms:modified")
        element.set("content", stamp)
    else:
        element.set("property", "dcterms:modified")
        element.text = stamp
