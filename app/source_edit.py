"""Correcting a book's SOURCE text, before anything has been translated.

The reading view (D-446) shows what an import produced, and until now that was
all it could do. A reader who sees a page number welded into a sentence, or a
paragraph broken in the middle of a word, could see it and nothing else.

**Why this is not the third editing pass D-446 refused.** The editor's overlay is
keyed by pass — `edits/translate/{sid}.json`, `edits/polish/{sid}.json` — and a
source edit has no pass to be keyed by, which is what made it look expensive. It
does not need one. The reading view opens on books that have never been RUN, and
for those there is nothing downstream to keep in step: no `chapters/`, no
`polish_chapters/`, no overlay, no delivered EPUB. So an edit here simply
rewrites `source.epub`, which is Libyx's own working copy and never the user's
file, and the pipeline reads the corrected book exactly as it always read the
uncorrected one. Not one line below this had to change.

**That is also the whole safety argument, and it has a gate.** The moment a
translation exists, every artifact keyed to the source's shape — chapter files
named from the manifest id, edit overlays keyed by block index, the harvested
TOC — is invalidated by an edit here. `refuse_reason` is that gate, and the
caller must consult it: this module writes what it is told to write.

**Blocks are addressed by their TEXT, never by an index.** There are three block
partitions in this app and they are not the same list (D-404): the pipeline's
`_find_paragraphs`, the compare viewer's `COMPARE_BLOCK_SELECTOR`, and
`chapter_status`'s. An index from the viewer does not name the same paragraph
here. So an op carries the text it was looking at plus an `occurrence`, exactly
as `_resolve_and_save_chapter` already does for the translation editor, and this
module anchors it in the partition that owns the file.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lxml import etree

logger = logging.getLogger(__name__)

#: Every op this module knows. The four that stay inside one document, then the
#: three that touch the spine.
BLOCK_OPS = ("set_block", "delete_block", "split_block", "merge_block",
             "insert_block", "set_kind")
CHAPTER_OPS = ("rename_chapter", "split_chapter", "merge_chapter")
KNOWN_OPS = BLOCK_OPS + CHAPTER_OPS

#: The journal, beside the source. See `_journal`.
JOURNAL_NAME = "source_edits.json"
#: The book as it was imported, kept from the first correction onwards. See
#: `_backup` — this is what "undo everything" undoes to.
BACKUP_NAME = "source.imported.epub"
#: The book as it was just before the last structure pass — what that pass's
#: Undo puts back. One file, overwritten by each run: the pass is one step on
#: the undo stack like any other correction, and a stack has one top.
STRUCTURE_SNAPSHOT_NAME = "source.before-structure.epub"


class SourceEditError(Exception):
    """An op that cannot be carried out. The message is written for a reader."""


@dataclass
class OpReport:
    """What one op did, for the receipt and for the journal."""

    op: str
    chapter_id: str
    ok: bool
    detail: str = ""
    was: str = ""
    now: str = ""


@dataclass
class EditResult:
    epub_bytes: bytes
    reports: list[OpReport] = field(default_factory=list)

    @property
    def applied(self) -> int:
        return sum(1 for r in self.reports if r.ok)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.reports if not r.ok)


# ── the gate ─────────────────────────────────────────────────────────────────

def refuse_reason(paths) -> str | None:
    """Why this book's source must NOT be edited, or None when it may be.

    One question, asked once, so the command and the UI cannot disagree about
    it. A translated book's chapter files are named from the source's own
    manifest ids and its edit overlays are keyed by block index; an edit here
    moves both out from under them, silently. `glossary.json` is keyed by term
    text and survives, which is why a book with a glossary and no translation is
    still editable.

    ``paths`` is a `BookPaths`; a conversion folder that is not a registered
    book has neither directory and is therefore always editable.
    """
    for directory, what in ((getattr(paths, "chapters", None), "translated"),
                            (getattr(paths, "polish_chapters", None), "polished")):
        try:
            if directory is not None and directory.is_dir() and any(directory.glob("*.xhtml")):
                return (f"This book has already been {what}. Correcting its "
                        "source now would leave the existing chapters pointing "
                        "at text that no longer exists.")
        except OSError:  # noqa: PERF203 — an unreadable dir is not a yes
            return "This book's working folder could not be read."
    return None


# ── the document side ────────────────────────────────────────────────────────

def _blocks_of(root: etree._Element) -> list[etree._Element]:
    """The chapter's blocks in the partition that OWNS the file.

    `_find_paragraphs` is that partition — the one translate, polish, drift,
    rescue, fidelity and the estimate all share. `<head>` is excluded for the
    same reason `_resolve_and_save_chapter` excludes it: a `<title>` is not a
    paragraph a reader can point at.

    **With the carry-verbatim blocks put back**, which is the one place this
    partition and the translator's have to differ. That subtraction answers "what
    does the model get sent"; this module answers "what can the reader point at",
    and the reading view draws a verbatim block like any other — same paragraph
    bar, same Remove. Addressed through the translator's partition, a paper's DOI
    line, the masthead above its title and every entry of its reference list were
    invisible to `locate`, so each op on one came back as "that paragraph is no
    longer in the chapter — it may have been changed by an earlier edit" on a
    paragraph sitting in plain view, unedited. It also keeps `occurrence` honest:
    the view counts repeats over the blocks it drew, and only a list holding the
    same blocks counts to the same number.
    """
    from app.translator import _find_paragraphs

    return [b for b in _find_paragraphs(root, include_verbatim=True)
            if not b.xpath("ancestor::*[local-name()='head']")]


def _text_of(elem: etree._Element) -> str:
    return "".join(elem.itertext()).strip()


def locate(blocks: list[etree._Element], was: str, occurrence: int = 0) -> int:
    """Which block carries ``was``, counting repeats. -1 when none does.

    The same resolution `_resolve_and_save_chapter` makes, and deliberately the
    same shape of answer: a book that prints "* * *" between every scene has
    dozens of identical blocks, and `occurrence` is what separates them.
    """
    hits = [i for i, b in enumerate(blocks) if _text_of(b) == was]
    if not hits:
        return -1
    return hits[occurrence] if 0 <= occurrence < len(hits) else hits[0]


def _clone_empty(elem: etree._Element) -> etree._Element:
    """A sibling of ``elem``: same tag, same attributes, no content.

    Attributes carried, `id` dropped. The tag and its class are what make the
    new half look like the old one; the id is what a footnote link points at,
    and two elements answering to one id is a broken book.
    """
    twin = etree.Element(elem.tag, nsmap=elem.nsmap)
    for key, value in elem.attrib.items():
        if etree.QName(key).localname if key.startswith("{") else key:
            twin.set(key, value)
    twin.attrib.pop("id", None)
    return twin


def _drop_with_tail(elem: etree._Element) -> None:
    """Remove ``elem``, keeping the whitespace that followed it attached.

    lxml holds the text between two elements on the FIRST one's ``tail``, so
    removing an element removes the newline after it too — which on a chapter
    edited a few times leaves every remaining block on one line.
    """
    parent = elem.getparent()
    if parent is None:
        return
    tail = elem.tail
    previous = elem.getprevious()
    if tail:
        if previous is not None:
            previous.tail = (previous.tail or "") + tail
        else:
            parent.text = (parent.text or "") + tail
    parent.remove(elem)


def _split_text(elem: etree._Element, offset: int) -> tuple[etree._Element, etree._Element]:
    """Cut ``elem`` in two at character ``offset`` of its own text.

    Deliberately TEXT-level and not markup-level. A paragraph the extractor
    welded together is plain prose in every case this exists for — a sentence
    that ran on across a page break, a heading that fell into the paragraph
    under it — and a split that tried to carry inline markup across the seam
    would have to decide what to do with a `<em>` the cut falls inside. Where a
    block carries markup, the two halves keep the markup that lies wholly in
    each of them and lose the rest; the guard below is what stops that from
    being silent.
    """
    whole = _text_of(elem)
    if offset <= 0 or offset >= len(whole):
        raise SourceEditError("The split point is not inside the paragraph.")
    head, tail = whole[:offset].rstrip(), whole[offset:].lstrip()
    if not head or not tail:
        raise SourceEditError("A split has to leave text on both sides.")

    twin = _clone_empty(elem)
    twin.text = tail
    twin.tail = elem.tail
    # The head keeps the element the book already had, so anything pointing at
    # its id still resolves. Its children go — they belonged to the whole.
    for child in list(elem):
        elem.remove(child)
    elem.text = head
    elem.tail = "\n"
    parent = elem.getparent()
    parent.insert(parent.index(elem) + 1, twin)
    return elem, twin


def _merge_into(first: etree._Element, second: etree._Element) -> None:
    """Join ``second`` onto the end of ``first`` and remove it.

    A space at the seam unless the first half ends on a hyphen — the shape of a
    word the typesetter broke, which is the commonest reason a reader reaches
    for this at all. Then the hyphen goes with it: "depart-" + "ment" is one
    word, and joining them with the hyphen still in the middle repairs nothing.
    """
    head, tail = _text_of(first), _text_of(second)
    if head.endswith("-") and tail[:1].islower():
        joined = head[:-1] + tail
    elif head and tail:
        joined = f"{head} {tail}"
    else:
        joined = head or tail
    for child in list(first):
        first.remove(child)
    first.text = joined
    _drop_with_tail(second)


# ── applying ops to one document ─────────────────────────────────────────────

def _apply_block_op(root: etree._Element, op: dict[str, Any]) -> OpReport:
    """Carry out one within-document op. Raises `SourceEditError` on refusal."""
    from app.rebuild import normalise_edit_html
    from app.translator import _set_inner_html

    kind = str(op.get("op") or "")
    chapter_id = str(op.get("chapter_id") or "")
    # An op that never carried a `was` is malformed. An op whose `was` is EMPTY
    # is a different thing: it points at a block that has no text — `<p><img/></p>`
    # is what a pasted article opens with, and the reading view draws it, gives it
    # a paragraph bar and offers to remove it like any other. Refusing the empty
    # string turned that Remove into "an edit arrived without the text it applies
    # to", which is true and useless: the reader can see there is no text, and is
    # pointing at the picture.
    #
    # Nothing else has to change, because `locate` already answers this: every
    # textless block reads as "" and `occurrence` separates them, exactly as it
    # separates the dozens of identical "* * *" in a book of scenes. The two ops
    # that genuinely need words refuse it on their own terms — `_split_text` says
    # a split has to leave text on both sides, and `split_chapter` says a split
    # needs a paragraph to start the new chapter at.
    if "was" not in op:
        raise SourceEditError("An edit arrived without the text it applies to.")
    was = str(op.get("was") or "").strip()

    blocks = _blocks_of(root)
    index = locate(blocks, was, int(op.get("occurrence") or 0))
    if index < 0:
        raise SourceEditError(
            "That paragraph is no longer in the chapter — it may have been "
            "changed by an earlier edit.")
    elem = blocks[index]

    if kind == "set_block":
        html = normalise_edit_html(str(op.get("html") or ""))
        if not html.strip():
            raise SourceEditError("An empty paragraph is a deletion — use that.")
        if not _set_inner_html(elem, html, chapter=chapter_id, block_id=index):
            raise SourceEditError("That edit was not well-formed and was not applied.")
        return OpReport(kind, chapter_id, True, was=was, now=_text_of(elem))

    if kind == "delete_block":
        _drop_with_tail(elem)
        return OpReport(kind, chapter_id, True, was=was)

    if kind == "insert_block":
        # The primitive a delete had no inverse without. `was` addresses the
        # ANCHOR — the paragraph the new one goes beside — because there is by
        # definition no text yet at the place being filled, and every other op
        # here is addressed by the text it acts on.
        html = normalise_edit_html(str(op.get("html") or ""))
        if not html.strip():
            raise SourceEditError("There is nothing to put back.")
        where = str(op.get("where") or "after")
        if where not in ("before", "after"):
            raise SourceEditError(
                "An insert has to say which side of the anchor it goes on.")
        # The anchor's own shell by default — same tag, same class, no id — so a
        # paragraph put back beside its neighbours is set like them. A caller
        # that knows better (an undo restoring a heading beside a paragraph)
        # names the tag, and then the anchor's attributes are NOT carried: a
        # class that styles a body paragraph is wrong on a heading.
        tag = str(op.get("tag") or "").strip().lower()
        qname = etree.QName(elem)
        if tag and tag != qname.localname:
            twin = etree.Element(
                f"{{{qname.namespace}}}{tag}" if qname.namespace else tag,
                nsmap=elem.nsmap)
        else:
            twin = _clone_empty(elem)
        if not _set_inner_html(twin, html, chapter=chapter_id, block_id=index):
            raise SourceEditError(
                "That paragraph was not well-formed and was not put back.")
        parent = elem.getparent()
        if where == "before":
            twin.tail = "\n"
            parent.insert(parent.index(elem), twin)
        else:
            twin.tail = elem.tail
            elem.tail = "\n"
            parent.insert(parent.index(elem) + 1, twin)
        return OpReport(kind, chapter_id, True, was=was, now=_text_of(twin))

    if kind == "split_block":
        offset = op.get("offset")
        if not isinstance(offset, int):
            raise SourceEditError("A split needs a place to split at.")
        head, tail = _split_text(elem, offset)
        return OpReport(kind, chapter_id, True, was=was,
                        now=f"{_text_of(head)} ⏎ {_text_of(tail)}")

    if kind == "merge_block":
        if index + 1 >= len(blocks):
            raise SourceEditError("There is no paragraph after this one to join it to.")
        following = blocks[index + 1]
        if following.getparent() is not elem.getparent():
            raise SourceEditError(
                "Those two paragraphs are not side by side in the book's markup.")
        _merge_into(elem, following)
        return OpReport(kind, chapter_id, True, was=was, now=_text_of(elem))

    if kind == "set_kind":
        target = str(op.get("kind") or "")
        if target not in BLOCK_KINDS:
            raise SourceEditError(f"Unknown paragraph type: {target!r}")
        before = kind_of(elem)
        _set_kind(elem, target)
        return OpReport(kind, chapter_id, True, was=was, now=f"{before} → {target}")

    raise SourceEditError(f"Unknown edit: {kind}")


# ── what a paragraph IS ──────────────────────────────────────────────────────
#
# The reader's own answer to the question the import and the structure pass
# guess at: is this a quotation, a line of verse, a list item, a caption, or
# prose? Neither guess is good enough everywhere — the import finds a quotation
# only by its indent, and the pass's measured precision on quotations is below
# what a book can live with (docs/PDF_TYPOGRAPHY_INVESTIGATION.md §7b–7c) — and a
# person looking at the page knows at a glance. The markup is the pass's own, so
# the book's stylesheet sets it the same way whoever made the call.

#: The types a reader can give a paragraph, and the class each is set with.
#: A quotation is a TAG, not a class: `blockquote` is a block to the translator
#: (`//x:blockquote[not(.//x:p)]`), and a reader's EPUB indents it with no
#: stylesheet at all.
BLOCK_KINDS = ("para", "quote", "verse", "listitem", "caption")
_KIND_CLASS = {"verse": "libyx-verse", "listitem": "libyx-listitem",
               "caption": "libyx-caption"}


def _local(elem: etree._Element) -> str:
    return etree.QName(elem).localname.lower()


def _classes(elem: etree._Element) -> list[str]:
    return (elem.get("class") or "").split()


def kind_of(elem: etree._Element) -> str:
    """The type this paragraph is set as today."""
    parent = elem.getparent()
    if _local(elem) == "blockquote" or (
            parent is not None and _local(parent) == "blockquote"):
        return "quote"
    for name, cls in _KIND_CLASS.items():
        if cls in _classes(elem):
            return name
    return "para"


def _retag(elem: etree._Element, tag: str) -> None:
    qname = etree.QName(elem)
    elem.tag = f"{{{qname.namespace}}}{tag}" if qname.namespace else tag


def _set_class(elem: etree._Element, extra: str | None) -> None:
    kept = [c for c in _classes(elem) if not c.startswith("libyx-")]
    if extra:
        kept.append(extra)
    if kept:
        elem.set("class", " ".join(kept))
    elif "class" in elem.attrib:
        del elem.attrib["class"]


def _set_kind(elem: etree._Element, target: str) -> None:
    """Give one block the type ``target``, editing only its own element.

    The text is never touched — the tag and the class are the whole change —
    so every existing address (`was`, `occurrence`) still names this block
    afterwards, and the undo is the same op with the old type.
    """
    parent = elem.getparent()
    wrapped = (parent is not None and _local(parent) == "blockquote"
               and _local(elem) != "blockquote")
    if wrapped and target != "quote":
        # A publisher's quotation is often `<blockquote><p>…</p></blockquote>`.
        # Taking one paragraph out of a longer quotation would split the
        # quotation around it — not what "this is not a quotation" means.
        if len([c for c in parent if isinstance(c.tag, str)]) > 1:
            raise SourceEditError(
                "This paragraph is part of a longer quotation. Change the whole "
                "quotation, or split it first.")
        grand = parent.getparent()
        elem.tail = parent.tail
        grand.replace(parent, elem)
    if target == "quote":
        if not wrapped:
            _retag(elem, "blockquote")
        _set_class(elem, None)
        return
    if _local(elem) != "p":
        _retag(elem, "p")
    _set_class(elem, _KIND_CLASS.get(target))


# ── the chapter side ─────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    return " ".join((text or "").split())


def _toc_documents(epub_bytes: bytes) -> list[str]:
    """The zip paths of the files that NAME this book's chapters.

    The NCX and the EPUB 3 navigation document, and nothing else. Read off the
    OPF — the NCX by its media type or the spine's own `toc` attribute, the nav
    by `properties="nav"` — because "any file that mentions this chapter's
    filename" is a much larger set and includes the wrong things.

    That is not a hypothetical. On a real book the first file naming a chapter
    was the PREVIOUS chapter, which carries a "next" link to it; renaming by
    scanning every document would have rewritten the words inside that link, and
    reading the current title that way returned the link's own text.
    """
    import posixpath

    from app.epub_resplit import _find_opf_path, _q

    out: list[str] = []
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        try:
            opf_path = _find_opf_path(zin)
        except (KeyError, ValueError):
            return []
        opf_dir = posixpath.dirname(opf_path)
        opf = etree.fromstring(zin.read(opf_path))
        manifest = opf.find(_q("manifest"))
        spine = opf.find(_q("spine"))
        ncx_id = spine.get("toc") if spine is not None else None
        names = set(zin.namelist())
        for item in (manifest.iter(_q("item")) if manifest is not None else ()):
            href = item.get("href") or ""
            is_ncx = (item.get("media-type") == "application/x-dtbncx+xml"
                      or (ncx_id and item.get("id") == ncx_id))
            is_nav = "nav" in (item.get("properties") or "").split()
            if not (is_ncx or is_nav):
                continue
            full = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href
            if full in names:
                out.append(full)
    return out


def _relabel_ncx(data: bytes, basename: str, title: str) -> bytes | None:
    """Rename this chapter's entry in an NCX table of contents.

    Returns None when the file holds no entry pointing at this chapter — which
    is normal and not a fault: measured over the reference library, 850 of 2,816
    spine documents (30%) have no TOC entry at all.
    """
    from app.epub_resplit import NCX_NS

    try:
        tree = etree.fromstring(data)
    except etree.XMLSyntaxError:
        return None
    touched = False
    for point in tree.iter(f"{{{NCX_NS}}}navPoint"):
        content = point.find(f"{{{NCX_NS}}}content")
        src = (content.get("src", "") if content is not None else "").split("#")[0]
        if src.rsplit("/", 1)[-1] != basename:
            continue
        label = point.find(f"{{{NCX_NS}}}navLabel")
        if label is None:
            label = etree.SubElement(point, f"{{{NCX_NS}}}navLabel")
        text = label.find(f"{{{NCX_NS}}}text")
        if text is None:
            text = etree.SubElement(label, f"{{{NCX_NS}}}text")
        # Children as well as text: a navLabel may wrap its words in markup, and
        # leaving those behind would show the old title beside the new one.
        for child in list(text):
            text.remove(child)
        text.text = title
        touched = True
    if not touched:
        return None
    return etree.tostring(tree, xml_declaration=True, encoding="utf-8")


def _relabel_nav(data: bytes, basename: str, title: str) -> bytes | None:
    """The same rename in an EPUB 3 navigation document.

    Both are patched, not one: a book may carry an NCX for older readers and a
    nav for newer ones, and `_build_toc_title_map` reads whichever ebooklib
    resolved. Renaming one and not the other would give the same chapter two
    names depending on who is asking.
    """
    from lxml import html as LH

    try:
        tree = LH.fromstring(data)
    except Exception:  # noqa: BLE001 — a nav that will not parse is not a fault
        return None
    touched = False
    for link in tree.iter("a"):
        href = (link.get("href") or "").split("#")[0]
        if href.rsplit("/", 1)[-1] != basename:
            continue
        for child in list(link):
            link.remove(child)
        link.text = title
        touched = True
    if not touched:
        return None
    return LH.tostring(tree, encoding="utf-8")


def _rename_chapter(epub_bytes: bytes, chapter_id: str, title: str) -> tuple[bytes, str]:
    """Give a chapter a new name, wherever this book keeps chapter names.

    Three places, in the order they are believed. `_chapter_label` prefers the
    TOC over everything, so a rename that only touched the heading would not
    change the name the chooser, the rail and the delivered book use. And a
    chapter with NO TOC entry — 30% of the reference library's spine documents —
    is named after its own first heading instead, which is why the heading is
    the fallback rather than an extra.
    """
    import posixpath

    title = _norm(title)
    if not title:
        raise SourceEditError("A chapter needs a name.")
    name = _href_of(epub_bytes, chapter_id)
    basename = posixpath.basename(name)
    current = epub_bytes
    where: list[str] = []

    for entry in _toc_documents(current):
        with zipfile.ZipFile(io.BytesIO(current)) as zin:
            data = zin.read(entry)
        if basename.encode() not in data:
            continue
        patched = (_relabel_ncx(data, basename, title) if entry.lower().endswith(".ncx")
                   else _relabel_nav(data, basename, title))
        if patched is not None:
            current = _replace_entry(current, entry, patched)
            where.append(entry)

    if where:
        return current, ", ".join(where)

    # No table of contents names this chapter, so the book names it by its own
    # first heading. Writing one where there is none is deliberate: the reader
    # asked for this chapter to be called something, and a rename that silently
    # did nothing is the worst of the three outcomes.
    from app.translator import _parse_xhtml

    with zipfile.ZipFile(io.BytesIO(current)) as zin:
        raw = zin.read(name)
    root = _parse_xhtml(raw)
    if root is None:
        raise SourceEditError("That chapter could not be read.")
    heading = next((el for el in root.iter()
                    if isinstance(el.tag, str)
                    and etree.QName(el).localname.lower() in
                    ("h1", "h2", "h3", "h4", "h5", "h6")), None)
    if heading is None:
        raise SourceEditError(
            "This book keeps no table of contents and this chapter has no "
            "heading to rename.")
    for child in list(heading):
        heading.remove(child)
    heading.text = title
    return _replace_entry(current, name, _serialise(root, raw)), "its own heading"


def _content_child_index(doc_items, was: str, occurrence: int) -> int:
    """Which top-level content child holds the block addressed by ``was``.

    Two coordinate systems meet here. A correction is addressed in
    `_find_paragraphs`' partition — the one that owns the file and the one the
    reading view's other corrections use. `resplit_epub` cuts at an index into
    `chapter_detect.iter_content_children`, which is the document's TOP-LEVEL
    children and therefore a coarser list: a `<div>` holding six paragraphs is
    one of these and six of those.

    Translating between them by counting would be a third partition and a third
    thing to keep true. So the target is found by its text, in the coarser list,
    exactly as it is found in the finer one — and the cut lands at the top-level
    element the paragraph lives inside, which is the only place a spine document
    CAN be cut.
    """
    from app.chapter_detect import iter_content_children

    hits = [index for index, _doc, el in iter_content_children(doc_items)
            if was in _norm(el.text_content())]
    if not hits:
        return -1
    return hits[occurrence] if 0 <= occurrence < len(hits) else hits[0]


def _split_chapter(epub_bytes: bytes, chapter_id: str, was: str,
                   occurrence: int, title: str) -> bytes:
    """Start a new chapter at this paragraph.

    Built on `resplit_epub`, which already replaces a set of spine documents
    with one document per segment and rewrites the OPF manifest, the spine, the
    NCX labels and every internal reference that used to resolve inside them.
    It was written for D-196's monolith and is called only from there, but
    nothing in it is about monoliths: a chapter split in two is the same
    operation with one document in and two out.
    """
    from app.chapter_detect import Boundary
    from app.epub_resplit import resplit_epub

    name = _href_of(epub_bytes, chapter_id)
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        content = zin.read(name)
    doc_items = [(chapter_id, name, content)]
    index = _content_child_index(doc_items, _norm(was), occurrence)
    if index < 0:
        raise SourceEditError(
            "That paragraph is no longer in the chapter — it may have been "
            "changed by an earlier edit.")
    if index == 0:
        raise SourceEditError(
            "This paragraph already opens the chapter. Splitting here would "
            "leave nothing above it.")
    # Two cuts, not one: the first keeps everything above as the chapter it
    # already was, the second opens the new one. `resplit_epub` reads a leading
    # run before the first cut as a front segment and titles it "", which would
    # take this chapter's own name away.
    result = resplit_epub(epub_bytes, doc_items, [
        Boundary(block_index=0, title=_current_title(epub_bytes, name) or "", kind="chapter", anchor=""),
        Boundary(block_index=index, title=_norm(title), kind="chapter", anchor=""),
    ])
    return result.epub_bytes


def _current_title(epub_bytes: bytes, name: str) -> str:
    """What this book currently calls the chapter at ``name``, from its TOC."""
    import posixpath

    basename = posixpath.basename(name)
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        for entry in _toc_documents(epub_bytes):
            low = entry.lower()
            data = zin.read(entry)
            if basename.encode() not in data:
                continue
            try:
                if low.endswith(".ncx"):
                    from app.epub_resplit import NCX_NS

                    tree = etree.fromstring(data)
                    for point in tree.iter(f"{{{NCX_NS}}}navPoint"):
                        content = point.find(f"{{{NCX_NS}}}content")
                        src = (content.get("src", "") if content is not None else "").split("#")[0]
                        if src.rsplit("/", 1)[-1] == basename:
                            label = point.find(f"{{{NCX_NS}}}navLabel")
                            text = label.find(f"{{{NCX_NS}}}text") if label is not None else None
                            if text is not None and _norm(text.text or ""):
                                return _norm(text.text or "")
                else:
                    from lxml import html as LH

                    tree = LH.fromstring(data)
                    for link in tree.iter("a"):
                        href = (link.get("href") or "").split("#")[0]
                        if href.rsplit("/", 1)[-1] == basename and _norm(link.text_content()):
                            return _norm(link.text_content())
            except Exception:  # noqa: BLE001 — an unreadable aux file is not a title
                continue
    return ""


def _merge_chapter(epub_bytes: bytes, chapter_id: str, previous_id: str) -> bytes:
    """Join this chapter onto the one before it — one document out of two.

    The same primitive as the split, run the other way: both documents go in,
    one boundary comes out, and `resplit_epub` writes a single segment carrying
    the earlier chapter's name.
    """
    from app.chapter_detect import Boundary
    from app.epub_resplit import resplit_epub

    first_name = _href_of(epub_bytes, previous_id)
    second_name = _href_of(epub_bytes, chapter_id)
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        doc_items = [(previous_id, first_name, zin.read(first_name)),
                     (chapter_id, second_name, zin.read(second_name))]
    title = _current_title(epub_bytes, first_name)
    result = resplit_epub(epub_bytes, doc_items, [
        Boundary(block_index=0, title=title, kind="chapter", anchor="")])
    return result.epub_bytes


# ── the archive side ─────────────────────────────────────────────────────────

def _href_of(epub_bytes: bytes, chapter_id: str) -> str:
    """The zip path of the document with this manifest id.

    Read off the OPF rather than guessed from the id: an EPUB is free to name
    its files anything, and `chapter_id` is a manifest id, not a filename.
    """
    import posixpath

    from app.epub_resplit import _find_opf_path, _q

    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        opf_path = _find_opf_path(zin)
        opf_dir = posixpath.dirname(opf_path)
        opf = etree.fromstring(zin.read(opf_path))
        manifest = opf.find(_q("manifest"))
        for item in manifest.iter(_q("item")):
            if item.get("id") == chapter_id:
                href = item.get("href") or ""
                full = posixpath.join(opf_dir, href) if opf_dir else href
                return posixpath.normpath(full)
    raise SourceEditError(f"This book has no chapter with the id {chapter_id!r}.")


def _serialise(root: etree._Element, original: bytes) -> bytes:
    """The edited document, wearing the prolog the book had.

    `etree.tostring` on an Element drops everything BEFORE the root — the XML
    declaration and the doctype — and both are part of the file the publisher
    shipped. `apply_edits_to_chapter` can drop them because it writes a fresh
    chapter file into Libyx's own working directory; this writes back into the
    book itself, where a document that loses its `<!DOCTYPE html>` is a document
    a strict reader may render in quirks mode.

    Taken from the original bytes rather than rebuilt, so a book with an unusual
    prolog keeps it exactly.
    """
    body = etree.tostring(root, encoding="unicode", method="xml",
                          pretty_print=False).encode("utf-8")
    cut = original.find(b"<html")
    if cut <= 0:
        cut = original.find(b"<" + root.tag.split("}")[-1].encode())
    prolog = original[:cut] if cut > 0 else b""
    # Only the declaration and the doctype travel; a stray comment before the
    # root is markup the tree already carries and would then appear twice.
    keep = b"".join(
        part for part in (prolog,) if b"<?xml" in part or b"<!DOCTYPE" in part.upper())
    return keep + body if keep else body


def _replace_entry(epub_bytes: bytes, name: str, data: bytes) -> bytes:
    """Rewrite one file inside the EPUB, leaving every other byte alone.

    `mimetype` first and stored uncompressed — the OCF requirement `resplit_epub`
    observes for the same reason: a reader that checks it rejects the book
    outright, and the check is the first thing some of them do.
    """
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin, \
            zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        names = zin.namelist()
        if name not in names:
            raise SourceEditError(f"This book has no file called {name!r}.")
        if "mimetype" in names:
            zout.writestr("mimetype", zin.read("mimetype"),
                          compress_type=zipfile.ZIP_STORED)
        for entry in names:
            if entry == "mimetype":
                continue
            zout.writestr(entry, data if entry == name else zin.read(entry))
    return out.getvalue()


def _apply_chapter_op(epub_bytes: bytes, op: dict[str, Any]) -> tuple[bytes, OpReport]:
    """Carry out one op that changes the SPINE, and return the whole new book.

    Unlike a block op these cannot be batched: each rewrites the manifest, the
    spine and every internal reference, so the next one has to see the book the
    last one produced.
    """
    kind = str(op.get("op") or "")
    chapter_id = str(op.get("chapter_id") or "")

    if kind == "rename_chapter":
        title = str(op.get("title") or "")
        data, where = _rename_chapter(epub_bytes, chapter_id, title)
        return data, OpReport(kind, chapter_id, True, detail=where,
                              was=_current_title(epub_bytes, _href_of(epub_bytes, chapter_id)),
                              now=_norm(title))

    if kind == "split_chapter":
        was = str(op.get("was") or "").strip()
        if not was:
            raise SourceEditError("A split needs a paragraph to start the new chapter at.")
        data = _split_chapter(epub_bytes, chapter_id, was,
                              int(op.get("occurrence") or 0),
                              str(op.get("title") or ""))
        return data, OpReport(kind, chapter_id, True, was=was,
                              now=_norm(str(op.get("title") or "")))

    if kind == "merge_chapter":
        previous_id = str(op.get("previous_id") or "")
        if not previous_id:
            raise SourceEditError("There is no chapter before this one to join it to.")
        data = _merge_chapter(epub_bytes, chapter_id, previous_id)
        return data, OpReport(kind, chapter_id, True, was=chapter_id, now=previous_id)

    raise SourceEditError(f"Unknown edit: {kind}")


def apply_source_ops(epub_bytes: bytes, ops: list[dict[str, Any]]) -> EditResult:
    """Carry out ``ops`` against the source EPUB and return the new bytes.

    Applied in the order they were made. Consecutive corrections to the same
    chapter are grouped, so a chapter is parsed and serialised once however many
    it carries; a spine-level op ends the group, because it rewrites the whole
    archive and the next correction has to see what it produced.

    An op that cannot be carried out is REPORTED and skipped, never guessed at —
    the same discipline `apply_edits_to_chapter` follows, and for the same
    reason: the alternative is a person's correction landing on a paragraph they
    never looked at.
    """
    from app.translator import _parse_xhtml

    reports: list[OpReport] = []
    current = epub_bytes
    pending: list[dict[str, Any]] = []
    pending_chapter = ""

    def flush() -> None:
        nonlocal current, pending, pending_chapter
        if not pending:
            return
        group, chapter_id = pending, pending_chapter
        pending, pending_chapter = [], ""
        try:
            name = _href_of(current, chapter_id)
        except SourceEditError as exc:
            reports.extend(OpReport(str(o.get("op")), chapter_id, False, detail=str(exc))
                           for o in group)
            return
        with zipfile.ZipFile(io.BytesIO(current)) as zin:
            raw = zin.read(name)
        root = _parse_xhtml(raw)
        if root is None:
            reports.extend(OpReport(str(o.get("op")), chapter_id, False,
                                    detail="That chapter could not be read.")
                           for o in group)
            return
        touched = False
        for one in group:
            try:
                reports.append(_apply_block_op(root, one))
                touched = True
            except SourceEditError as exc:
                reports.append(OpReport(str(one.get("op")), chapter_id, False,
                                        detail=str(exc),
                                        was=str(one.get("was") or "")))
            except Exception as exc:  # noqa: BLE001 — one bad op, not a lost book
                logger.exception("source edit failed: %s", one)
                reports.append(OpReport(str(one.get("op")), chapter_id, False,
                                        detail=f"That edit could not be applied ({exc})."))
        if touched:
            current = _replace_entry(current, name, _serialise(root, raw))

    for op in ops:
        kind = str(op.get("op") or "")
        chapter_id = str(op.get("chapter_id") or "")
        if kind not in KNOWN_OPS:
            flush()
            reports.append(OpReport(kind or "?", chapter_id, False,
                                    detail=f"Unknown edit: {kind!r}"))
            continue
        if kind in BLOCK_OPS:
            if pending and chapter_id != pending_chapter:
                flush()
            pending_chapter = chapter_id
            pending.append(op)
            continue
        flush()
        try:
            current, report = _apply_chapter_op(current, op)
            reports.append(report)
        except SourceEditError as exc:
            reports.append(OpReport(kind, chapter_id, False, detail=str(exc)))
        except Exception as exc:  # noqa: BLE001 — one bad op, not a lost book
            logger.exception("source edit failed: %s", op)
            reports.append(OpReport(kind, chapter_id, False,
                                    detail=f"That edit could not be applied ({exc})."))
    flush()
    return EditResult(epub_bytes=current, reports=reports)


# ── writing it back ──────────────────────────────────────────────────────────

def write_source(root_dir: Path, epub_bytes: bytes) -> None:
    """Write the corrected book back, to EVERY name that book answers to.

    A PDF conversion leaves its folder holding `{stem}.epub` and `source.epub`
    **hard-linked to the same inode** — one file, two names — because the
    reading view reads the second and the run registers the first. And
    `write_bytes_atomic` is a write-then-`os.replace`, which BREAKS that link:
    the new bytes land on a new inode under one name while the other still
    points at the old one.

    Left alone, that is the worst failure this feature could have: the reading
    view would show the correction and the translated book would not contain it,
    with nothing anywhere saying so. So every `.epub` in the folder that shared
    an inode with `source.epub` is written too, and re-linked afterwards so the
    folder is one file again rather than two copies.
    """
    from app.storage import write_bytes_atomic

    source = root_dir / "source.epub"
    twins: list[Path] = []
    try:
        target = source.stat().st_ino
        for candidate in sorted(root_dir.glob("*.epub")):
            if candidate.name != "source.epub" and candidate.stat().st_ino == target:
                twins.append(candidate)
    except OSError:
        twins = []

    write_bytes_atomic(source, epub_bytes)
    for twin in twins:
        try:
            twin.unlink()
            twin.hardlink_to(source)
        except OSError:
            # A filesystem that refuses the link gets a second copy rather than
            # a stale one. Correct either way; this is only about disk.
            try:
                write_bytes_atomic(twin, epub_bytes)
            except OSError:
                logger.warning("source edit: could not update %s", twin)


def _journal(root_dir: Path, reports: list[OpReport]) -> None:
    """Append what was corrected to `source_edits.json`, beside the source.

    D-446's objection to source editing was not architectural, and it survives:
    for a PDF import the source EPUB is OURS, so a fault in it is a fault in
    `app/pdf_extract.py` — and a hand-edit repairs one book while hiding the
    evidence that would have repaired the rest. The mid-word paragraph break
    found in one afternoon was 299 occurrences across eleven books.

    This is the answer to that, and it costs a few lines: the correction is
    recorded with the text as it was. A hand-edit stops being a fault that
    disappears and becomes a report about the extractor, written by a person
    reading a real book — which is the route every extraction fix this month was
    found by. Best-effort: a journal that cannot be written must never cost the
    user their correction.
    """
    path = root_dir / JOURNAL_NAME
    try:
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        if not isinstance(existing, list):
            existing = []
    except (OSError, json.JSONDecodeError):
        existing = []
    stamp = datetime.now(timezone.utc).isoformat()
    for report in reports:
        if not report.ok:
            continue
        existing.append({"at": stamp, "op": report.op,
                         "chapter_id": report.chapter_id,
                         "was": report.was, "now": report.now})
    try:
        from app.storage import write_text_atomic

        write_text_atomic(path, json.dumps(existing, ensure_ascii=False, indent=1))
    except OSError:
        logger.warning("source edit: could not write the journal at %s", path)


def _backup(root_dir: Path) -> bool:
    """Keep the book as it was IMPORTED, from the first correction onwards.

    A correction here writes the file the whole pipeline reads, and deleting a
    paragraph has no inverse op to undo it with. One copy taken before the first
    edit is a smaller and more honest answer than an undo stack that has to
    model every op backwards: whatever went wrong, the imported book is still
    there.

    Written once and never again, so it is the IMPORT and not the last save.

    Returns whether a copy is now on disk — and that answer is load-bearing, not
    advisory. This was best-effort until the failing branch was followed all the
    way to the user: the copy was skipped, the overwrite went ahead anyway, and
    "Put the book back" then found no backup and reported **"This book has not
    been corrected."** That sentence is false in both halves. The correction WAS
    applied, and the reason it cannot be taken back is the one thing the message
    does not mention. `edit_source` refuses the write instead.
    """
    backup = root_dir / BACKUP_NAME
    source = root_dir / "source.epub"
    if backup.exists():
        return True
    if not source.exists():
        return False
    try:
        from app.storage import write_bytes_atomic

        write_bytes_atomic(backup, source.read_bytes())
    except OSError:
        logger.warning("source edit: could not keep a copy of the imported book")
        return False
    return True


def revert_source(root_dir: Path) -> bool:
    """Put the imported book back. False when there is nothing to put back.

    The journal is kept, not cleared: what a reader corrected is evidence about
    the extractor whether or not they then changed their mind, and a reverted
    correction is the strongest kind — it says the repair did not work.
    """
    backup = root_dir / BACKUP_NAME
    if not backup.exists():
        return False
    write_source(root_dir, backup.read_bytes())
    # A structure pass's Undo would otherwise put that pass back over the
    # imported book the reader just asked for.
    try:
        (root_dir / STRUCTURE_SNAPSHOT_NAME).unlink(missing_ok=True)
    except OSError:
        logger.warning("source edit: could not remove the structure snapshot")
    return True


def restore_structure_snapshot(root_dir: Path) -> bool:
    """Undo the last structure pass. False when there is nothing to undo.

    The snapshot is consumed: a second Undo must not put the same book back
    over whatever the reader has done since.
    """
    snapshot = root_dir / STRUCTURE_SNAPSHOT_NAME
    if not snapshot.exists():
        return False
    write_source(root_dir, snapshot.read_bytes())
    try:
        snapshot.unlink()
    except OSError:
        logger.warning("source edit: could not remove the structure snapshot")
    return True


def write_structured(root_dir: Path, epub_bytes: bytes) -> None:
    """Write a structure pass's result, keeping both ways back first.

    The import backup (`_backup`) is what "Put the book back" restores; the
    snapshot is what the pass's own Undo restores. Neither is optional — a pass
    that rewrites every chapter is the last change a reader should be unable to
    take back — so either copy failing refuses the write.
    """
    source = root_dir / "source.epub"
    if not _backup(root_dir):
        raise SourceEditError(
            "The structure was not changed: Libyx could not first keep a copy "
            "of the book as it was imported. Check that the disk has room and "
            "try again.")
    try:
        from app.storage import write_bytes_atomic

        write_bytes_atomic(root_dir / STRUCTURE_SNAPSHOT_NAME, source.read_bytes())
    except OSError as exc:
        raise SourceEditError(
            "The structure was not changed: Libyx could not keep a copy to undo "
            f"it with ({exc}).") from exc
    write_source(root_dir, epub_bytes)


def edit_source(root_dir: Path, ops: list[dict[str, Any]]) -> EditResult:
    """Read the source, apply ``ops``, write it back, journal what changed.

    The one entry point. ``root_dir`` is a book's working folder or the temp
    folder a PDF conversion left; both hold `source.epub` and that is the only
    thing this needs from either.
    """
    source = root_dir / "source.epub"
    if not source.exists():
        raise SourceEditError("This book's source could not be found.")
    result = apply_source_ops(source.read_bytes(), ops)
    if result.applied:
        # No copy, no correction. The alternative is an irreversible overwrite
        # the user is then told did not happen — see `_backup`. Raised BEFORE
        # `write_source`, so refusing costs nothing: the change exists only in
        # `result.epub_bytes` and the book on disk is untouched.
        if not _backup(root_dir):
            raise SourceEditError(
                "That correction was not saved: Libyx could not first keep a "
                "copy of the book as it was imported, and without one there "
                "would be no way to undo it. Check that the disk has room and "
                "that the book's folder can be written to, then try again.")
        write_source(root_dir, result.epub_bytes)
        _journal(root_dir, result.reports)
    return result
