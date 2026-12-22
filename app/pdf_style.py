"""The stylesheet a book Libyx built from a PDF carries.

Until this existed an imported book had no stylesheet at all, so every reader
set it in its own defaults: a blank line between paragraphs in one, an indent in
another, and never the form the printed book had. It also meant the structure
pass's marks — verse, caption, list item — were styled nowhere, so a reader
could not see them. See docs/PDF_TYPOGRAPHY_INVESTIGATION.md.

**The paragraph form follows the PDF.** `pdf_extract.measure_typography`
already decides, per book, whether paragraphs open with an indent. Over the 34
books that exist both as a PDF and as the publisher's EPUB, that answer matched
the publisher's own EPUB in 17 of the 24 where both could be read (§4); the
rest were publishers who reset the book for screens. The question asked was
"the same form as the original", and the original is the PDF.

**Only a PDF import gets a paragraph form.** The structure pass also runs on a
reader's own EPUB that has never been translated, and a rule on `p` there would
overrule the publisher. Such a book gets the class rules alone, every one of
them scoped to a `libyx-` class.

**The indent is dropped after a heading by sibling selectors**, not by a class
on the first paragraph: `apply_labels` sets a paragraph's class outright, and a
join or a promoted heading changes which paragraph comes first. Kobo and Apple
Books read `+`; Kindle after Send to Kindle is unverified (§5, test T5).
"""

from __future__ import annotations

import io
import posixpath
import re
import zipfile

#: One name, next to the documents it styles — every document a PDF import
#: writes sits in the package's own directory, and a chapter split keeps its new
#: documents beside the one it cut.
STYLESHEET_NAME = "libyx.css"
STYLESHEET_ID = "libyx-css"

#: The OPF meta that records which form a book was given, so a later pass that
#: adds the stylesheet to an older import does not have to guess twice.
FORM_META = "libyx:paragraph-form"

FORMS = ("indent", "gap")

#: The marks `structure_pass.apply_labels` writes, and the quotation the import
#: writes itself. Scoped to classes and to `blockquote`, so it is safe on a book
#: whose paragraphs are the publisher's.
_MARKS = """\
p.libyx-verse { text-indent: 0; margin: 0 0 0 1.5em; }
p.libyx-verse + p:not(.libyx-verse) { margin-top: .8em; }
p.libyx-caption { text-indent: 0; margin: .5em 0; font-size: .88em; }
p.libyx-listitem { text-indent: -1.2em; margin: .15em 0 .15em 1.2em; }
"""

_QUOTE = """\
blockquote { margin: .8em 1.5em; text-indent: 0; }
"""

_INDENT = """\
p { margin: 0; text-indent: 1.2em; }
h1 + p, h2 + p, h3 + p, h4 + p, h5 + p, h6 + p,
blockquote + p, hr + p, table + p, ul + p, ol + p, aside + p,
body > p:first-child, div > p:first-child { text-indent: 0; }
p[data-libyx-verbatim] { text-indent: 0; }
"""

_GAP = """\
p { margin: 0 0 .8em; text-indent: 0; }
"""


def css_for(form: str | None) -> str:
    """The stylesheet for a paragraph form, or the class rules alone for None."""
    head = "/* Written by Libyx. See docs/PDF_TYPOGRAPHY_INVESTIGATION.md. */\n"
    if form == "indent":
        return head + _INDENT + _QUOTE + _MARKS
    if form == "gap":
        return head + _GAP + _QUOTE + _MARKS
    return head + _MARKS


def form_for(signals: tuple[str, ...] | list[str]) -> str:
    """Indent when the PDF's paragraphs open with one; otherwise a gap.

    A book whose typography named no rule at all is set with gaps: a gap cannot
    make two paragraphs look like one, and an indent on a book that had none
    would be a form the original never had.
    """
    return "indent" if "indent" in signals else "gap"


def attach(epub_book, documents, form: str) -> None:
    """Add the stylesheet to a book being BUILT, and link every document to it."""
    from app.epub_backend import new_resource

    epub_book.add_item(new_resource(
        uid=STYLESHEET_ID, file_name=STYLESHEET_NAME, media_type="text/css",
        content=css_for(form).encode("utf-8")))
    epub_book.add_metadata(None, "meta", "", {"name": FORM_META, "content": form})
    for document in documents:
        document.add_link(href=STYLESHEET_NAME, rel="stylesheet", type="text/css")


# ── an EPUB that already exists ─────────────────────────────────────────────

_OPF_NS = "http://www.idpf.org/2007/opf"
_XHTML_NS = "http://www.w3.org/1999/xhtml"


def _opf_path(z: zipfile.ZipFile) -> str:
    from lxml import etree

    root = etree.fromstring(z.read("META-INF/container.xml"))
    for el in root.iter():
        if isinstance(el.tag, str) and el.tag.endswith("rootfile") and el.get("full-path"):
            return el.get("full-path")
    raise ValueError("container.xml has no rootfile")


def _meta_value(opf, name: str) -> str | None:
    for el in opf.iter("{%s}meta" % _OPF_NS):
        if el.get("name") == name:
            return el.get("content")
    return None


def ensure(epub_bytes: bytes) -> bytes:
    """Give an existing book the stylesheet, once. Returns the input if it has one.

    For the structure pass, which writes into books imported before this module
    existed and into readers' own untranslated EPUBs. A PDF import without a
    recorded form is given the indent: it is what the PDF said in 29 of the 34
    pair books (§4). Anything else gets the class rules alone.

    Every content document in the spine gets the link, and a document that
    already has it is left byte-for-byte alone.
    """
    from lxml import etree

    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        opf_path = _opf_path(zin)
        opf_dir = posixpath.dirname(opf_path)
        opf = etree.fromstring(zin.read(opf_path))
        manifest = opf.find("{%s}manifest" % _OPF_NS)
        spine = opf.find("{%s}spine" % _OPF_NS)
        if manifest is None or spine is None:
            return epub_bytes
        items = list(manifest.iter("{%s}item" % _OPF_NS))
        if any(it.get("id") == STYLESHEET_ID for it in items):
            return epub_bytes

        is_pdf = _meta_value(opf, "libyx:source-format") == "pdf"
        form = _meta_value(opf, FORM_META) if is_pdf else None
        if is_pdf and form not in FORMS:
            form = "indent"

        by_id = {it.get("id"): it for it in items}
        replaced: dict[str, bytes] = {}
        for ref in spine.iter("{%s}itemref" % _OPF_NS):
            item = by_id.get(ref.get("idref"))
            if item is None or item.get("media-type") != "application/xhtml+xml":
                continue
            if "nav" in (item.get("properties") or "").split():
                continue
            href = item.get("href") or ""
            # Libyx's own colophon carries its own stylesheet.
            if "colophon" in href.lower() or "colophon" in (item.get("id") or "").lower():
                continue
            name = posixpath.normpath(posixpath.join(opf_dir, href) if opf_dir else href)
            if name not in zin.namelist():
                continue
            rel = posixpath.relpath(
                posixpath.join(opf_dir, STYLESHEET_NAME) if opf_dir else STYLESHEET_NAME,
                posixpath.dirname(name) or ".")
            linked = _link_document(zin.read(name), rel)
            if linked is not None:
                replaced[name] = linked

        item = etree.SubElement(manifest, "{%s}item" % _OPF_NS)
        item.set("id", STYLESHEET_ID)
        item.set("href", STYLESHEET_NAME)
        item.set("media-type", "text/css")
        replaced[opf_path] = etree.tostring(opf, xml_declaration=True, encoding="utf-8")
        css_name = posixpath.join(opf_dir, STYLESHEET_NAME) if opf_dir else STYLESHEET_NAME

        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
            names = zin.namelist()
            if "mimetype" in names:
                zout.writestr("mimetype", zin.read("mimetype"),
                              compress_type=zipfile.ZIP_STORED)
            for entry in names:
                if entry == "mimetype":
                    continue
                zout.writestr(entry, replaced.get(entry, zin.read(entry)))
            if css_name not in names:
                zout.writestr(css_name, css_for(form).encode("utf-8"))
    return out.getvalue()


_HEAD_CLOSE = re.compile(rb"</(?:[A-Za-z_][\w.-]*:)?head\s*>", re.I)


def _link_document(data: bytes, href: str) -> bytes | None:
    """The document with a `<link>` before `</head>`, or None to leave it alone.

    A text insertion rather than a re-serialisation: the document's prolog, its
    entities and every byte the pass did not mean to touch stay as they were.
    The result is parsed before it is returned, and a document that would not
    parse afterwards is left alone.
    """
    from lxml import etree

    if href.encode() in data:
        return None
    match = _HEAD_CLOSE.search(data)
    if match is None:
        return None
    link = f'<link href="{href}" rel="stylesheet" type="text/css"/>'.encode()
    out = data[:match.start()] + link + data[match.start():]
    try:
        etree.fromstring(out)
    except etree.XMLSyntaxError:
        return None
    return out
