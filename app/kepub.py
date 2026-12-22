"""EPUB → KEPUB, Kobo's flavour of EPUB.

A KEPUB is an ordinary EPUB whose content documents carry three additions
that Kobo's own reader uses for page numbers, per-chapter progress, highlights
and its faster page turns: a ``<span class="koboSpan" id="kobo.N.M">`` around
every sentence, a ``div#book-columns > div#book-inner`` pair around the body's
content, and one small stylesheet. Nothing is removed and no prose changes —
a KEPUB opens as a plain EPUB everywhere else. The file is named
``.kepub.epub``; the double extension is how the device knows.

The rules are kepubify's (pgaskin/kepubify, MIT, ``kepub/transform.go``),
ported rather than bundled: the binary is 6–8 MB per platform and a third
thing to fetch, sign and notarize in CI, for ~150 lines of lxml over an EPUB
writer this project already owns (D-671). Every rule below names the function
it comes from so a divergence can be checked against the source.

Read-only on the input; the output is written atomically. A content document
that cannot be parsed is copied through unchanged and counted, never dropped:
a chapter without spans loses Kobo's page positions for that chapter, a
missing chapter loses the book.
"""
from __future__ import annotations

import io
import logging
import posixpath
import re
import zipfile
from html.entities import name2codepoint
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

from app.storage import write_bytes_atomic

logger = logging.getLogger(__name__)

XHTML_NS = "http://www.w3.org/1999/xhtml"
OPF_NS = "http://www.idpf.org/2007/opf"

#: Elements whose text keeps its shape — no spans inside
#: (``transformContentKoboSpans``, the ``atom.Script … atom.Math`` case).
_KEEP_AS_IS = frozenset({"script", "style", "pre", "audio", "video", "svg", "math"})

#: Elements that start a new paragraph number — but only once they turn out to
#: contain a span (``incParaNext``), so an empty ``<p/>`` does not burn a number.
_PARAGRAPH = frozenset({"p", "ol", "ul", "table", "h1", "h2", "h3", "h4", "h5", "h6"})

#: Files no reader wants and kepubify drops (``TransformFileFilter``).
_JUNK_NAMES = frozenset({
    "calibre_bookmarks.txt", "iTunesMetadata.plist", "iTunesArtwork.plist",
    ".DS_STORE", ".DS_Store", "thumbs.db", "Thumbs.db",
})

_STYLE_CLASS = "kobostylehacks"
_STYLE_CSS = "div#book-inner { margin-top: 0; margin-bottom: 0;}"


# ── sentence splitting ──────────────────────────────────────────────────────

_PUNCT = ".!?"
_EXTRA = "'\"”’“…"   # ' " ” ’ “ …
_SPACE = "\t\n\f\r "                     # \s in the Go regexp: ASCII only

_DEFAULT, _AFTER_PUNCT, _AFTER_EXTRA, _AFTER_SPACE = range(4)


def split_sentences(text: str) -> list[str]:
    """Split ``text`` where a koboSpan ends: sentence punctuation, at most one
    closing quote or ellipsis, then whitespace — the whitespace stays with the
    sentence it follows. A faithful port of kepubify's ``splitSentences``
    state machine; the original regexp it replaced was
    ``((?ms).*?[\\.\\!\\?]['"”’“…]?\\s+)``.

    Always returns at least one piece, so a caller can wrap the result and
    never lose text: ``split_sentences("")`` is ``[""]``.
    """
    out: list[str] = []
    start = 0
    state = _DEFAULT
    for i, ch in enumerate(text):
        if ch in _PUNCT:
            inp = 0
        elif ch in _EXTRA:
            inp = 1
        elif ch in _SPACE:
            inp = 2
        else:
            inp = 3

        if state == _DEFAULT:
            state = _AFTER_PUNCT if inp == 0 else _DEFAULT
        elif state == _AFTER_PUNCT:
            state = (_AFTER_PUNCT, _AFTER_EXTRA, _AFTER_SPACE, _DEFAULT)[inp]
        elif state == _AFTER_EXTRA:
            state = (_AFTER_PUNCT, _DEFAULT, _AFTER_SPACE, _DEFAULT)[inp]
        else:  # _AFTER_SPACE: the sentence ended before this rune
            if inp == 2:
                continue
            out.append(text[start:i])
            start = i
            state = _AFTER_PUNCT if inp == 0 else _DEFAULT
    rest = text[start:]
    if rest or not out:
        out.append(rest)
    return out


# ── content documents ───────────────────────────────────────────────────────

def _local(el: etree._Element) -> str:
    tag = el.tag
    if not isinstance(tag, str):
        return ""            # comment, PI, entity
    return etree.QName(tag).localname.lower()


def _find(root: etree._Element, local: str) -> etree._Element | None:
    for el in root.iter():
        if _local(el) == local:
            return el
    return None


@dataclass
class _Counter:
    para: int = 0
    seg: int = 0
    inc_next: bool = False
    spans: int = field(default=0)


def _is_space(s: str) -> bool:
    return s.strip() == ""   # Go: unicode.IsSpace over every rune


class _Spanner:
    """One pass of ``transformContentKoboSpans`` over a body."""

    def __init__(self, ns: str | None) -> None:
        self.c = _Counter()
        self._span_tag = f"{{{ns}}}span" if ns else "span"

    def _span(self) -> etree._Element:
        c = self.c
        if c.inc_next:
            c.para += 1
            c.seg = 0
            c.inc_next = False
        c.seg += 1
        c.spans += 1
        el = etree.Element(self._span_tag)
        el.set("class", "koboSpan")
        el.set("id", f"kobo.{c.para}.{c.seg}")
        return el

    def _emit(self, parent: etree._Element, anchor: etree._Element | None,
              text: str) -> None:
        """Replace one text node — ``parent.text`` when ``anchor`` is None,
        else ``anchor.tail`` — by its sentences, each in a span. Whitespace
        between sentences stays bare text unless the parent is a ``<p>``
        (kepubify's one exception, kept for parity)."""
        wrap_space = _local(parent) == "p"
        if anchor is None:
            parent.text = None
            pos = 0
        else:
            anchor.tail = None
            pos = parent.index(anchor) + 1
        last = anchor
        for piece in split_sentences(text):
            if _is_space(piece) and not wrap_space:
                if last is None:
                    parent.text = (parent.text or "") + piece
                else:
                    last.tail = (last.tail or "") + piece
                continue
            span = self._span()
            span.text = piece
            parent.insert(pos, span)
            pos += 1
            last = span

    def walk(self, parent: etree._Element) -> None:
        # Snapshot the children BEFORE emitting: the spans `_emit` inserts are
        # new children of `parent`, and walking into one would wrap its text in
        # a span of its own, and that one's, without end.
        children = list(parent)
        if parent.text:
            self._emit(parent, None, parent.text)
        for child in children:
            local = _local(child)
            node = child
            if local == "img":
                # A picture is a paragraph of its own, wrapped in a span so the
                # reader can position on it (the ``atom.Img`` case).
                c = self.c
                c.para += 1
                c.seg = 0
                c.inc_next = False
                span = self._span()
                idx = parent.index(child)
                span.tail, child.tail = child.tail, None
                parent.insert(idx, span)
                span.append(child)     # lxml moves the element
                node = span
            elif local in _KEEP_AS_IS or not local:
                pass                   # opaque: no descent, tail still counts
            else:
                if local in _PARAGRAPH:
                    self.c.inc_next = True
                self.walk(child)
            if node.tail:
                self._emit(parent, node, node.tail)


def _has_kobo_spans(body: etree._Element) -> bool:
    for el in body.iter():
        if _local(el) == "span" and "koboSpan" in (el.get("class") or "").split():
            return True
    return False


def _add_divs(body: etree._Element, ns: str | None) -> None:
    """``transformContentKoboDivs``: ``body > div#book-columns > div#book-inner``."""
    for c in body:
        if _local(c) == "div" and c.get("id") == "book-columns":
            for ci in c:
                if _local(ci) == "div" and ci.get("id") == "book-inner":
                    return
    div_tag = f"{{{ns}}}div" if ns else "div"
    inner = etree.Element(div_tag)
    inner.set("id", "book-inner")
    columns = etree.Element(div_tag)
    columns.set("id", "book-columns")
    inner.text, body.text = body.text, None
    for child in list(body):
        inner.append(child)
    columns.append(inner)
    body.append(columns)


def _add_style(head: etree._Element, ns: str | None) -> None:
    for el in head:
        if _local(el) == "style" and el.get("class") == _STYLE_CLASS:
            return
    style = etree.SubElement(head, f"{{{ns}}}style" if ns else "style")
    style.set("type", "text/css")
    style.set("class", _STYLE_CLASS)
    style.text = _STYLE_CSS


_NAMED_ENTITY = re.compile(r"&([A-Za-z][A-Za-z0-9]*);")
_XML_OWN = frozenset({"amp", "lt", "gt", "quot", "apos"})


def _resolve_named_entities(data: bytes) -> bytes:
    """``&nbsp;`` → U+00A0 and the rest of HTML's named set, for a document
    whose DOCTYPE would define them if the DTD were fetched — which it is not
    (``no_network``). Only the five XML defines itself are left alone. Same
    move as the translator's ``_resolve_named_entities_bytes``, kept local so
    this module does not import the pipeline to convert a finished book."""
    def sub(m: re.Match[str]) -> str:
        name = m.group(1)
        if name in _XML_OWN or name not in name2codepoint:
            return m.group(0)
        return chr(name2codepoint[name])
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    return _NAMED_ENTITY.sub(sub, text).encode("utf-8")


def transform_content(data: bytes) -> tuple[bytes, int]:
    """Transform one XHTML content document. Returns the new bytes and the
    number of spans added (0 when the document already had koboSpans).

    Raises ``etree.XMLSyntaxError`` (or ``ValueError`` for a document with no
    body) — the caller decides that a bad document is copied through.
    """
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    try:
        tree = etree.parse(io.BytesIO(data), parser)
    except etree.XMLSyntaxError:
        # XHTML 1.1 books lean on the DTD for &nbsp; & co. Resolve them to the
        # characters they stand for and try once more; anything else is the
        # caller's copied-through case.
        resolved = _resolve_named_entities(data)
        if resolved == data:
            raise
        tree = etree.parse(io.BytesIO(resolved), parser)
    root = tree.getroot()
    body = _find(root, "body")
    if body is None:
        raise ValueError("no <body>")
    ns = etree.QName(body).namespace
    head = _find(root, "head")
    # kepubify's order: styles, divs, spans. The divs are plain <div>s, which
    # the span walk descends without counting, so the order does not change a
    # single id — it is kept so the two outputs compare line for line.
    if head is not None:
        _add_style(head, ns)
    _add_divs(body, ns)
    spans = 0
    if not _has_kobo_spans(body):
        spanner = _Spanner(ns)
        spanner.walk(body)
        spans = spanner.c.spans
    out = etree.tostring(tree, xml_declaration=True, encoding="utf-8")
    return out, spans


# ── the package ─────────────────────────────────────────────────────────────

def _opf_path(zf: zipfile.ZipFile) -> str | None:
    try:
        container = zf.read("META-INF/container.xml")
        tree = etree.fromstring(container)
    except (KeyError, etree.XMLSyntaxError):
        return None
    ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
    rootfile = tree.xpath("string(//c:rootfile/@full-path)", namespaces=ns)
    return rootfile or None


def transform_opf(data: bytes) -> tuple[bytes, set[str]]:
    """``transformOPFCoverImage``: Kobo finds the cover only through
    ``manifest > item[properties~=cover-image]``; older books point at it with
    ``<meta name="cover" content="{id}">`` or just call the item ``cover``.
    Also returns the set of content-document hrefs (``application/xhtml+xml``)
    so the caller knows which zip entries to transform.
    """
    root = etree.fromstring(data, etree.XMLParser(resolve_entities=False, no_network=True))
    ns = {"o": OPF_NS}
    cover_id = "cover"
    meta = root.xpath("//o:meta[@name='cover']", namespaces=ns) or root.xpath("//meta[@name='cover']")
    if meta:
        cover_id = meta[0].get("content") or cover_id
    items = root.xpath("//o:manifest/o:item", namespaces=ns) or root.xpath("//manifest/item")
    if not any("cover-image" in (it.get("properties") or "").split() for it in items):
        for it in items:
            # Only an image can carry the property. kepubify sets it on whatever
            # the id names; one book in 35 named its cover PAGE (an XHTML
            # document) and epubcheck flagged the result (OPF-012). A page is
            # left alone — Kobo then finds no cover, which is what it found
            # before, rather than an invalid manifest.
            if it.get("id") == cover_id and (it.get("media-type") or "").startswith("image/"):
                props = (it.get("properties") or "").split()
                it.set("properties", " ".join(props + ["cover-image"]))
                break
    docs = {
        it.get("href") for it in items
        if it.get("media-type") == "application/xhtml+xml" and it.get("href")
    }
    return etree.tostring(root, xml_declaration=True, encoding="utf-8"), docs


@dataclass
class KepubReport:
    documents: int = 0      # content documents transformed
    spans: int = 0          # koboSpans added in total
    skipped: list[str] = field(default_factory=list)   # copied through unchanged


def convert_epub_to_kepub(src: Path, dst: Path) -> KepubReport:
    """Write ``dst`` (a ``.kepub.epub``) from ``src``. ``mimetype`` stays first
    and stored, as the container spec demands; every other entry is deflated.
    """
    report = KepubReport()
    buf = io.BytesIO()
    with zipfile.ZipFile(src) as zin, \
            zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        names = zin.namelist()
        if "mimetype" in names:
            zout.writestr(zipfile.ZipInfo("mimetype"), zin.read("mimetype"),
                          compress_type=zipfile.ZIP_STORED)
        opf_name = _opf_path(zin)
        opf_dir = posixpath.dirname(opf_name) if opf_name else ""
        content: set[str] = set()
        if opf_name and opf_name in names:
            try:
                opf_bytes, hrefs = transform_opf(zin.read(opf_name))
                zout.writestr(opf_name, opf_bytes)
                content = {posixpath.normpath(posixpath.join(opf_dir, h.split("#")[0]))
                           for h in hrefs}
            except etree.XMLSyntaxError as exc:
                logger.warning("kepub: OPF not parseable, copied through: %s", exc)
                zout.writestr(opf_name, zin.read(opf_name))
                report.skipped.append(opf_name)
        for name in names:
            if name == "mimetype" or name == opf_name:
                continue
            base = posixpath.basename(name)
            if base in _JUNK_NAMES or name.startswith("__MACOSX/") or name.endswith("/"):
                continue
            data = zin.read(name)
            is_doc = name in content or (not content and base.lower().endswith((".xhtml", ".html", ".htm")))
            if is_doc:
                try:
                    data, spans = transform_content(data)
                    report.documents += 1
                    report.spans += spans
                except (etree.XMLSyntaxError, ValueError) as exc:
                    logger.warning("kepub: %s copied through unchanged: %s", name, exc)
                    report.skipped.append(name)
            zout.writestr(name, data)
    write_bytes_atomic(dst, buf.getvalue())
    return report


def kepub_path_for(epub: Path) -> Path:
    """``Author - Title (Swedish).epub`` → ``Author - Title (Swedish).kepub.epub``,
    beside the original. Idempotent on a name that already is one."""
    name = epub.name
    if name.endswith(".kepub.epub"):
        return epub
    if name.lower().endswith(".epub"):
        name = name[:-5]
    return epub.with_name(f"{name}.kepub.epub")
