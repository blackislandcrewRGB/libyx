"""Bilingual EPUB chapter expansion.

Inserts source-language originals alongside translated blocks so readers can
see both languages. Expansion always happens in the EPUB rebuild phase — the
intermediate chapters/*.xhtml files are always monolingual so polish/critic
see only translated text.

Contract: source and translated XHTML must have the same number of block
elements (as returned by _find_paragraphs). The pipeline preserves this:
_set_inner_html mutates element content only, never adds or removes blocks.
"""

import logging
import posixpath
from copy import deepcopy

from app.epub_backend import Resource, new_resource
from lxml import etree

from app.translator import _find_paragraphs, _parse_xhtml

logger = logging.getLogger(__name__)

_XHTML_NS = "http://www.w3.org/1999/xhtml"

# Relative to OEBPS root — inserted once per bilingual EPUB.
CSS_FILE_NAME = "libyx-bilingual.css"

BILINGUAL_CSS = """\
.libyx-original {
  color: #888;
  opacity: 0.85;
  font-style: normal;
  margin-bottom: 0.3em;
}
.libyx-original i,
.libyx-original em {
  font-style: italic;
  color: #555;
}
.libyx-translation {
  color: inherit;
  font-style: normal;
  margin-bottom: 1em;
}
"""


def make_bilingual_css_item() -> Resource:
    item = new_resource(
        uid="libyx-bilingual-css",
        file_name=CSS_FILE_NAME,
        media_type="text/css",
        content=BILINGUAL_CSS.encode("utf-8"),
    )
    return item


def css_href_for_chapter(chapter_file_name: str) -> str:
    """Return the CSS href relative to a chapter's location inside OEBPS.

    ebooklib item.get_name() returns paths like "Text/chapter01.xhtml" or
    "chapter01.xhtml" (relative to OEBPS). The CSS sits at OEBPS root, so
    the relative path is computed from the chapter's directory.

    Uses `posixpath`, not `os.path`: this href is written into EPUB XHTML,
    and EPUB hrefs are always "/"-separated. On Windows `os.path.relpath`
    would emit backslashes and produce a broken link.
    """
    chapter_dir = posixpath.dirname(chapter_file_name) or "."
    return posixpath.relpath(CSS_FILE_NAME, chapter_dir)


def apply_bilingual_expansion(
    source_xhtml: bytes,
    translated_xhtml: bytes,
    order: str = "translation_first",
    css_href: str = CSS_FILE_NAME,
) -> bytes:
    """Expand a translated chapter into a bilingual chapter.

    For each translated block element, inserts a copy of the source-language
    original alongside it. Order controls which comes first.

    EPYX-UNTRANSLATED blocks (where translation failed and the block kept
    source content) are not duplicated — they receive class="libyx-original"
    to visually indicate the untranslated state without showing the same
    text twice.

    Returns translated_xhtml unchanged (as bytes) if parsing fails or
    block counts don't match.
    """
    source_root = _parse_xhtml(source_xhtml)
    translated_root = _parse_xhtml(translated_xhtml)

    if source_root is None or translated_root is None:
        logger.warning("bilingual_expansion: failed to parse XHTML — returning translated as-is")
        return translated_xhtml

    # `_find_paragraphs` matches `<title>` inside `<head>` on purpose — the
    # chapter title is translated too — but a bilingual chapter must not grow a
    # SECOND `<title>`: `<head>` takes exactly one, so the output was invalid
    # XHTML carrying the source-language title after the target-language one,
    # wearing a `libyx-original` class meant for grey body text. Usually masked
    # downstream, because `reinject_original_head` replaces the whole head — but
    # only for chapters whose source head is readable and non-empty, so the
    # duplicate ships whenever that bails (see E5). Same head filter the other
    # two consumers of this selector already carry (P3).
    def _body_blocks(root):
        return [b for b in _find_paragraphs(root)
                if not b.xpath("ancestor::*[local-name()='head']")]

    source_blocks = _body_blocks(source_root)
    translated_blocks = _body_blocks(translated_root)

    if len(source_blocks) != len(translated_blocks):
        # Pipeline invariant violated — block counts must match because
        # _set_inner_html never adds/removes block elements. If this fires,
        # a translation fallback or a future feature broke the invariant.
        logger.error(
            "bilingual_expansion: block count mismatch (source=%d, translated=%d) "
            "— chapter skipped, returning monolingual translation",
            len(source_blocks), len(translated_blocks),
        )
        return translated_xhtml

    for src_elem, trans_elem in zip(source_blocks, translated_blocks):
        if trans_elem.get("data-epyx-untranslated") == "true":
            # Translation failed — content is already the source language.
            # Style it as "original" (grey/italic) to indicate the untranslated
            # state visually; don't duplicate the element.
            trans_elem.set("class", _add_class(trans_elem.get("class"), "libyx-original"))
            continue

        original_elem = deepcopy(src_elem)
        # Drop the duplicated id: deepcopy keeps the source element's id, and
        # _find_paragraphs matches headings/li/td/etc — so without this the
        # output XHTML has two elements with the same id (invalid), and any
        # in-book anchor/TOC link resolves to whichever the reader hits first.
        # The translated element keeps the canonical id so links land on it.
        original_elem.attrib.pop("id", None)
        original_elem.set("class", _add_class(original_elem.get("class"), "libyx-original"))
        trans_elem.set("class", _add_class(trans_elem.get("class"), "libyx-translation"))

        if order == "original_first":
            trans_elem.addprevious(original_elem)
        else:
            trans_elem.addnext(original_elem)

    _inject_css_link(translated_root, css_href)

    return etree.tostring(
        translated_root, encoding="unicode", method="xml", pretty_print=False
    ).encode("utf-8")


def _add_class(existing: str | None, new_class: str) -> str:
    if not existing:
        return new_class
    classes = existing.split()
    if new_class not in classes:
        classes.append(new_class)
    return " ".join(classes)


def _inject_css_link(root: etree._Element, css_href: str) -> None:
    """Add <link rel="stylesheet"> to <head>. Idempotent: skips if href already present."""
    ns = {"x": _XHTML_NS}
    heads = root.xpath("//x:head", namespaces=ns) or root.xpath("//head")
    if not heads:
        return
    head = heads[0]

    existing_links = (
        head.xpath("x:link[@rel='stylesheet']", namespaces=ns)
        or head.xpath("link[@rel='stylesheet']")
    )
    for link in existing_links:
        if link.get("href") == css_href:
            return  # already present

    # Determine namespace for the new element.
    ns_uri = head.nsmap.get(None, "")
    tag = f"{{{ns_uri}}}link" if ns_uri else "link"
    link = etree.SubElement(head, tag)
    link.set("rel", "stylesheet")
    link.set("type", "text/css")
    link.set("href", css_href)
