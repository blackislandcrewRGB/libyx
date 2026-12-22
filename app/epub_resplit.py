"""Materialise detected chapter boundaries into real spine documents (D-196, Fas 1b).

Given a monolithic EPUB (whole body in one logical document) and the boundaries
found by ``app.chapter_detect``, produce a NEW EPUB where the monolith is replaced
by one spine document per chapter. The rest of the pipeline (chapter chooser,
translate, resume, output rebuild, compare) then treats it as an ordinary
multi-chapter book — no downstream changes ("Approach A").

Never touches the user's file: the caller runs this on Libyx's internal working
copy only, and only after the user confirms the detected chapters.

What it does:
  1. Re-derives the monolith's block stream via ``chapter_detect.iter_content_children``
     (the SAME coordinate system the boundaries index into) and partitions it at the
     boundary block indices.
  2. Writes each segment as a standalone XHTML doc reusing the monolith's <head>
     (CSS links) and body/wrapper structure, so styling survives.
  3. Rewrites the OPF manifest + spine, replacing the monolith items with the new
     ones in place.
  4. Rewrites internal ``<a href>`` / NCX ``src`` references (footnotes, cross-links)
     that used to point within the monolith so they resolve to the new file that now
     holds the target id.

If an internal reference can't be resolved to a segment it is left as-is and logged;
the split still proceeds (the reference was already only as good as the flat doc).
"""

from __future__ import annotations

import io
import logging
import posixpath
import re
import zipfile
from dataclasses import dataclass
from xml.sax.saxutils import quoteattr

from lxml import etree, html as LH

from app.chapter_detect import (Boundary, _content_root, iter_content_children,
                               unreadable_fragment_ids)

logger = logging.getLogger(__name__)

OPF_NS = "http://www.idpf.org/2007/opf"
CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"
NCX_NS = "http://www.daisy.org/z3986/2005/ncx/"
XHTML_NS = "http://www.w3.org/1999/xhtml"
OPS_NS = "http://www.idpf.org/2007/ops"
_XHTML_MEDIA = "application/xhtml+xml"


class ResplitFragmentUnreadable(Exception):
    """A monolith document could not be parsed, so the split would delete it.

    The re-split rebuilds the book from `iter_content_children`'s stream and
    then removes EVERY monolith id from the OPF manifest and spine. A fragment
    the parser rejects contributes no blocks, so its text never enters a new
    segment — and its manifest item and itemref go with the rest. The text is
    not untranslated or empty afterwards; it is absent.

    Refusing rather than partially applying is deliberate. Leaving the
    unreadable fragment in the spine while cutting the others around it puts an
    orphan document at an arbitrary position in a book whose chapter boundaries
    the reader has just confirmed — a wrong book that looks like a right one.
    The callers fall back to the uncut original, which still has all of its
    text; a distinct type is what lets them say WHY, instead of logging one
    more indistinguishable hiccup.
    """


@dataclass
class ResplitResult:
    epub_bytes: bytes
    new_ids: list[str]
    new_hrefs: list[str]
    titles: list[str]
    unresolved_refs: int


def boundaries_from_payload(raw) -> list[Boundary]:
    """Parse the frontend's confirmed-boundary payload (list of dicts) into
    Boundary objects, defensively. Skips malformed entries."""
    out: list[Boundary] = []
    if not isinstance(raw, list):
        return out
    for b in raw:
        if not isinstance(b, dict) or not isinstance(b.get("block_index"), int):
            continue
        out.append(Boundary(
            block_index=b["block_index"],
            title=str(b.get("title", "")),
            kind=str(b.get("kind", "chapter")),
            anchor=str(b.get("anchor", "")),
        ))
    return out


def resplit_uploaded_epub(epub_bytes: bytes, boundaries_payload) -> bytes:
    """High-level entry for the Start path: given uploaded EPUB bytes + the user's
    confirmed boundary dicts, detect the monolith and return the re-split EPUB. If
    the book isn't a monolith or no valid boundaries are given, returns the input
    unchanged (best-effort — a re-split hiccup must never block a translation)."""
    import tempfile
    from pathlib import Path

    from app import chapter_detect as cd

    bounds = boundaries_from_payload(boundaries_payload)
    if not bounds:
        return epub_bytes
    tmp = tempfile.NamedTemporaryFile(suffix=".epub", delete=False)
    try:
        tmp.write(epub_bytes)
        tmp.close()
        from app.epub import _read_spine_documents
        from app.translatability import build_chapter_entries, chapter_is_non_translatable
        doc_items, lm, tm, _fx = _read_spine_documents(Path(tmp.name))
        classifications = [
            chapter_is_non_translatable(c, landmark_type=lm.get(i), filename=n,
                                        toc_title=tm.get(n), skip_boilerplate=True)
            for i, n, c in doc_items]
        entries = build_chapter_entries(doc_items, classifications, toc_map=tm, toc_tree=None)
        rep = cd.detect_monolith(doc_items, entries)
        if not rep.is_monolith:
            return epub_bytes
        mono = cd.monolith_doc_items(doc_items, rep)
        return resplit_epub(epub_bytes, mono, bounds).epub_bytes
    finally:
        import os
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ── OPF plumbing ────────────────────────────────────────────────────────────
def _find_opf_path(zf: zipfile.ZipFile) -> str:
    root = etree.fromstring(zf.read("META-INF/container.xml"))
    rf = root.find(f".//{{{CONTAINER_NS}}}rootfile")
    if rf is None or not rf.get("full-path"):
        raise ValueError("container.xml has no rootfile")
    return rf.get("full-path")


def _q(el) -> str:
    return f"{{{OPF_NS}}}{el}"


# ── Segment document building ───────────────────────────────────────────────
def _attrs(el) -> str:
    return "".join(f" {k}={quoteattr(v)}" for k, v in el.attrib.items())


def _head_inner(root) -> str:
    head = root.find(".//head")
    if head is None:
        return "<title>Chapter</title>"
    return "".join(_xhtml(c) for c in head)


def _xhtml(el) -> str:
    """One element as XHTML. The tree came from the HTML parser, and the HTML
    serialiser writes a void element unclosed — `<link …>`, `<img …>`, `<br>` —
    which is not well-formed in the `.xhtml` document it lands in. The XML
    method writes the same markup with those closed, and nothing else differs.
    Found when a PDF import's stylesheet link made every split chapter
    unparseable (docs/PDF_TYPOGRAPHY_INVESTIGATION.md §3)."""
    return etree.tostring(el, encoding="unicode", method="xml", with_tail=True)


def _first_line(elements: list) -> str:
    for el in elements:
        t = re.sub(r"\s+", " ", (el.text_content() or "").strip())
        if t:
            return t[:60]
    return ""


def _patch_ncx(ncx_bytes: bytes, mono_basenames: set[str],
               seg_hrefs: list[str], seg_labels: list[str]) -> bytes | None:
    """Drop the monolith's navPoints and append one per new chapter (titled), so the
    output has a real TOC and Libyx's chooser gets readable labels on re-assess.

    ``ncx_bytes`` arrives *after* the reference-rewriting pass, which has
    already re-pointed every mono-targeting ``content/@src`` at a segment
    href. So the drop-check has to recognise both spellings: the original
    mono basename (when the rewrite skipped the file) and the segment
    basenames it was rewritten to. Matching only the former left every old
    navPoint in place and appended the new ones on top, shipping a doubled
    TOC whose stale half all pointed at chapter 1 (E3). Nothing but the
    rewrite can produce a pre-existing reference to a segment href — those
    files did not exist until this split — so widening the match is safe.
    """
    try:
        tree = etree.fromstring(ncx_bytes)
    except Exception:
        return None
    navmap = tree.find(f"{{{NCX_NS}}}navMap")
    if navmap is None:
        return None
    stale = set(mono_basenames) | {posixpath.basename(h) for h in seg_hrefs}
    for np in list(tree.iter(f"{{{NCX_NS}}}navPoint")):
        content = np.find(f"{{{NCX_NS}}}content")
        src = content.get("src", "") if content is not None else ""
        if posixpath.basename(src.split("#")[0]) in stale:
            parent = np.getparent()
            if parent is not None:
                parent.remove(np)
    for href, label in zip(seg_hrefs, seg_labels):
        if not label:
            continue
        np = etree.SubElement(navmap, f"{{{NCX_NS}}}navPoint")
        nl = etree.SubElement(np, f"{{{NCX_NS}}}navLabel")
        etree.SubElement(nl, f"{{{NCX_NS}}}text").text = label
        etree.SubElement(np, f"{{{NCX_NS}}}content").set("src", href)
    for i, np in enumerate(navmap.iter(f"{{{NCX_NS}}}navPoint"), start=1):
        np.set("playOrder", str(i))
        np.set("id", f"np{i}")
    return etree.tostring(tree, xml_declaration=True, encoding="utf-8")


def _patch_nav(nav_bytes: bytes, nav_href_rel: str, mono_basenames: set[str],
               seg_hrefs: list[str], seg_labels: list[str]) -> bytes | None:
    """The EPUB 3 half of `_patch_ncx`, and the half that actually gets read.

    WHY THIS EXISTS. The split used to patch the NCX alone. That looked
    sufficient — the NCX came out with one correct navPoint per chapter — but
    the production read path opens books with ``ignore_ncx=True``
    (`app/epub.py:347`), so the EPUB 3 nav wins and the NCX is never consulted.
    The stale one-entry nav therefore became `book.toc`, and the write
    regenerated BOTH documents from it, throwing the split's own work away. A
    PDF-imported book that had been through Detect chapters reached the reader's
    device with two TOC entries for fifteen chapters, and the NCX patch was
    effectively dead code on the only path that matters.

    Hrefs arrive relative to the OPF, which is the coordinate space the rest of
    this module works in. A nav document points at its targets relative to
    ITSELF, and the two differ whenever the nav sits in a subdirectory — so
    they are respelled here rather than written through. (`_patch_ncx` does not
    do this and is wrong for the same shape of book; it is left alone because
    fixing it needs its own test and nothing reads it.)

    Returns None when the nav cannot be parsed or has no list to patch, which
    leaves the document untouched — the same contract as `_patch_ncx`.
    """
    try:
        tree = etree.fromstring(nav_bytes)
    except Exception:
        return None
    toc = None
    for nav in tree.iter(f"{{{XHTML_NS}}}nav"):
        if nav.get(f"{{{OPS_NS}}}type") == "toc":
            toc = nav
            break
    ol = (toc if toc is not None else tree).find(f".//{{{XHTML_NS}}}ol")
    if ol is None:
        return None

    base = posixpath.dirname(nav_href_rel)

    def relative(href: str) -> str:
        return posixpath.relpath(href, base) if base else href

    stale = set(mono_basenames) | {posixpath.basename(h) for h in seg_hrefs}
    # Every `li` whose link points at the monolith or at a segment, at any depth
    # — a nested `ol` is legal here and its entries target the same documents.
    for li in list(tree.iter(f"{{{XHTML_NS}}}li")):
        link = li.find(f".//{{{XHTML_NS}}}a")
        src = link.get("href", "") if link is not None else ""
        if posixpath.basename(src.split("#")[0]) in stale:
            parent = li.getparent()
            if parent is not None:
                parent.remove(li)
    for href, label in zip(seg_hrefs, seg_labels):
        if not label:
            continue
        li = etree.SubElement(ol, f"{{{XHTML_NS}}}li")
        a = etree.SubElement(li, f"{{{XHTML_NS}}}a")
        a.set("href", relative(href))
        a.text = label
    return etree.tostring(tree, xml_declaration=True, encoding="utf-8")


def _build_segment_doc(head_inner: str, body_attrs: str,
                       container_tag: str, container_attrs: str,
                       elements: list) -> bytes:
    body_open = f"<body{body_attrs}>"
    wrap_open = f"<{container_tag}{container_attrs}>" if container_tag != "body" else ""
    wrap_close = f"</{container_tag}>" if container_tag != "body" else ""
    inner = "".join(_xhtml(el) for el in elements)
    doc = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        # `epub:` declared whether or not it is used: a note reference or a
        # footnote carries `epub:type`, and a prefix with no declaration makes
        # the whole document unparseable.
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">\n'
        f"<head>{head_inner}</head>\n"
        f"{body_open}{wrap_open}{inner}{wrap_close}</body>\n</html>\n"
    )
    return doc.encode("utf-8")


# ── Reference rewriting ─────────────────────────────────────────────────────
def _split_href(href: str) -> tuple[str, str]:
    if "#" in href:
        path, frag = href.split("#", 1)
        return path, frag
    return href, ""


def _rewrite_refs_in_tree(tree, doc_dir: str, id_to_href: dict[str, str],
                          mono_basenames: set[str], first_seg_href: str,
                          xpath: str, attr: str) -> int:
    """Rewrite ``attr`` of every ``xpath`` node that pointed into the monolith so it
    resolves to the new segment file. Returns count left unresolved."""
    unresolved = 0
    for node in tree.iter():
        tag = node.tag
        if not isinstance(tag, str):
            continue
        local = tag.split("}")[-1]
        if local != xpath:
            continue
        href = node.get(attr)
        if not href or "://" in href or href.startswith("mailto:"):
            continue
        path, frag = _split_href(href)
        base = posixpath.basename(path) if path else ""
        targets_mono = (frag in id_to_href) or (base in mono_basenames)
        if not targets_mono:
            continue
        if frag and frag in id_to_href:
            target_full = id_to_href[frag]
        elif base in mono_basenames:
            target_full = first_seg_href
        else:
            unresolved += 1
            continue
        rel = posixpath.relpath(target_full, doc_dir) if doc_dir else target_full
        node.set(attr, f"{rel}#{frag}" if frag else rel)
    return unresolved


# ── Main entry point ────────────────────────────────────────────────────────
def resplit_epub(
    original_bytes: bytes,
    monolith_doc_items: list[tuple[str, str, bytes]],
    boundaries: list[Boundary],
) -> ResplitResult:
    """Return a new EPUB with the monolith replaced by one document per chapter.

    ``monolith_doc_items`` are the exact ``(chapter_id, name, bytes)`` tuples the
    detector saw (so block indexing is identical). ``boundaries`` index into
    ``iter_content_children(monolith_doc_items)``."""
    if not monolith_doc_items:
        raise ValueError("no monolith documents to split")
    unreadable = unreadable_fragment_ids(monolith_doc_items)
    if unreadable:
        raise ResplitFragmentUnreadable(
            "cannot split this book: "
            + ", ".join(unreadable)
            + " could not be parsed, and splitting would drop "
            + ("it" if len(unreadable) == 1 else "them")
            + " from the book entirely"
        )
    bounds = sorted(boundaries, key=lambda b: b.block_index)
    if not bounds:
        raise ValueError("no boundaries to split at")

    zin = zipfile.ZipFile(io.BytesIO(original_bytes))
    opf_path = _find_opf_path(zin)
    opf_dir = posixpath.dirname(opf_path)
    opf = etree.fromstring(zin.read(opf_path))

    manifest = opf.find(_q("manifest"))
    spine = opf.find(_q("spine"))
    id_to_href = {it.get("id"): it.get("href") for it in manifest.iter(_q("item"))}

    mono_ids = [cid for cid, _n, _c in monolith_doc_items]
    mono_id_set = set(mono_ids)
    # Full zip paths of the monolith fragments (to drop them from the archive).
    mono_hrefs_rel = [id_to_href[i] for i in mono_ids if i in id_to_href]
    mono_full = {posixpath.normpath(posixpath.join(opf_dir, h)) if opf_dir else h
                 for h in mono_hrefs_rel}
    mono_basenames = {posixpath.basename(h) for h in mono_hrefs_rel}
    # New files live in the monolith's directory; hrefs are relative to the OPF.
    mono_dir_rel = posixpath.dirname(mono_hrefs_rel[0]) if mono_hrefs_rel else ""
    stem = re.sub(r"_split_\d+", "",
                  posixpath.splitext(posixpath.basename(mono_hrefs_rel[0]))[0])

    # Template (head + body/container structure) from the first fragment.
    first_root = LH.fromstring(monolith_doc_items[0][2])
    head_inner = _head_inner(first_root)
    body_el = first_root.find(".//body")
    body_attrs = _attrs(body_el) if body_el is not None else ""
    container = _content_root(first_root)
    container_tag = container.tag.split("}")[-1].lower() if isinstance(container.tag, str) else "body"
    container_attrs = _attrs(container) if container_tag != "body" else ""

    # Ordered element stream (fresh, mutable) — same indexing the boundaries use.
    stream = [el for _idx, _did, el in iter_content_children(monolith_doc_items)]

    # Partition at cut points; a non-empty leading run becomes a front segment.
    cuts = [b.block_index for b in bounds]
    starts = ([0] if cuts[0] > 0 else []) + cuts
    seg_titles = ([""] if cuts[0] > 0 else []) + [b.title for b in bounds]
    seg_kinds = (["frontmatter"] if cuts[0] > 0 else []) + [b.kind for b in bounds]
    segments = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(stream)
        segments.append(stream[start:end])

    # Unique new ids/hrefs.
    def _uniq_id(i: int) -> str:
        cand = f"libyxch{i:03d}"
        while cand in id_to_href:
            cand += "x"
        return cand

    new_ids = [_uniq_id(i) for i in range(len(segments))]
    new_names = [f"{stem}_ch{i:03d}.xhtml" for i in range(len(segments))]
    new_hrefs_rel = [posixpath.join(mono_dir_rel, n) if mono_dir_rel else n for n in new_names]
    new_full = [posixpath.normpath(posixpath.join(opf_dir, h)) if opf_dir else h
                for h in new_hrefs_rel]

    # id → new segment href (relative to OPF), for reference rewriting.
    id_to_seg_href: dict[str, str] = {}
    for seg_href, seg_els in zip(new_hrefs_rel, segments):
        for el in seg_els:
            for node in el.iter():
                if isinstance(node.tag, str) and node.get("id"):
                    id_to_seg_href[node.get("id")] = seg_href

    unresolved = 0
    # Rewrite refs inside the segments themselves (footnotes within the monolith).
    for seg_href, seg_els in zip(new_hrefs_rel, segments):
        doc_dir = posixpath.dirname(seg_href)
        wrapper = etree.Element("div")
        for el in seg_els:
            wrapper.append(el)
        unresolved += _rewrite_refs_in_tree(
            wrapper, doc_dir, id_to_seg_href, mono_basenames,
            new_hrefs_rel[0], "a", "href")
        # detach children back (they keep their mutations)
        for el in list(wrapper):
            wrapper.remove(el)

    # Build the segment documents.
    seg_bytes = [_build_segment_doc(head_inner, body_attrs, container_tag,
                                    container_attrs, els) for els in segments]

    # ── Rewrite the OPF manifest + spine ────────────────────────────────────
    for it in list(manifest.iter(_q("item"))):
        if it.get("id") in mono_id_set:
            manifest.remove(it)
    for nid, nhref in zip(new_ids, new_hrefs_rel):
        item = etree.SubElement(manifest, _q("item"))
        item.set("id", nid)
        item.set("href", nhref)
        item.set("media-type", _XHTML_MEDIA)

    itemrefs = list(spine.iter(_q("itemref")))
    insert_pos = None
    for pos, ir in enumerate(itemrefs):
        if ir.get("idref") in mono_id_set and insert_pos is None:
            insert_pos = list(spine).index(ir)
    for ir in itemrefs:
        if ir.get("idref") in mono_id_set:
            spine.remove(ir)
    if insert_pos is None:
        insert_pos = len(list(spine))
    for offset, nid in enumerate(new_ids):
        ir = etree.Element(_q("itemref"))
        ir.set("idref", nid)
        spine.insert(insert_pos + offset, ir)

    new_opf_bytes = etree.tostring(opf, xml_declaration=True, encoding="utf-8", standalone=None)

    # Chapter labels: the boundary title, else the segment's first line of text.
    seg_labels = [(t.strip() or _first_line(els))
                  for t, els in zip(seg_titles, segments)]

    # ── Rewrite references in other spine docs + NCX ────────────────────────
    rewritten: dict[str, bytes] = {}
    for name in zin.namelist():
        if name in mono_full or name == opf_path:
            continue
        low = name.lower()
        if not low.endswith((".html", ".xhtml", ".htm", ".ncx")):
            continue
        data = zin.read(name)
        # Cheap prefilter: only parse docs that mention a monolith fragment.
        if not any(bn.encode() in data for bn in mono_basenames):
            continue
        doc_dir = posixpath.dirname(name[len(opf_dir) + 1:] if opf_dir and name.startswith(opf_dir) else name)
        try:
            if low.endswith(".ncx"):
                tree = etree.fromstring(data)
                unresolved += _rewrite_refs_in_tree(
                    tree, doc_dir, id_to_seg_href, mono_basenames,
                    new_hrefs_rel[0], "content", "src")
                rewritten[name] = etree.tostring(tree, xml_declaration=True, encoding="utf-8")
            else:
                tree = LH.fromstring(data)
                unresolved += _rewrite_refs_in_tree(
                    tree, doc_dir, id_to_seg_href, mono_basenames,
                    new_hrefs_rel[0], "a", "href")
                rewritten[name] = LH.tostring(tree, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 — a bad aux file must not sink the split
            logger.warning("resplit: could not rewrite refs in %s: %s", name, exc)

    # ── Give the new chapters a real TOC (readable chooser labels) ──────────
    ncx_id = spine.get("toc")
    ncx_href = id_to_href.get(ncx_id) if ncx_id else None
    if not ncx_href:
        for it in manifest.iter(_q("item")):
            if it.get("media-type") == "application/x-dtbncx+xml":
                ncx_href = it.get("href")
                break
    if ncx_href:
        ncx_full = posixpath.normpath(posixpath.join(opf_dir, ncx_href)) if opf_dir else ncx_href
        if ncx_full in zin.namelist():
            base_ncx = rewritten.get(ncx_full) or zin.read(ncx_full)
            patched = _patch_ncx(base_ncx, mono_basenames, new_hrefs_rel, seg_labels)
            if patched is not None:
                rewritten[ncx_full] = patched

    # …and the EPUB 3 nav beside it, which is the one the app actually reads
    # (`app/epub.py:347` opens with ignore_ncx=True). Patching only the NCX left
    # the stale one-entry nav to become `book.toc` on the next open, and the
    # write regenerated both documents from it — so the NCX work above was
    # thrown away before it reached a reader. See `_patch_nav`.
    nav_href = next((it.get("href") for it in manifest.iter(_q("item"))
                     if "nav" in (it.get("properties") or "").split()), None)
    if nav_href:
        nav_full = posixpath.normpath(posixpath.join(opf_dir, nav_href)) if opf_dir else nav_href
        if nav_full in zin.namelist():
            base_nav = rewritten.get(nav_full) or zin.read(nav_full)
            patched = _patch_nav(base_nav, nav_href, mono_basenames,
                                 new_hrefs_rel, seg_labels)
            if patched is not None:
                rewritten[nav_full] = patched

    # ── Repackage ───────────────────────────────────────────────────────────
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        # mimetype first, stored uncompressed (EPUB OCF requirement).
        if "mimetype" in zin.namelist():
            zout.writestr("mimetype", zin.read("mimetype"), compress_type=zipfile.ZIP_STORED)
        for name in zin.namelist():
            if name == "mimetype" or name in mono_full:
                continue
            if name == opf_path:
                zout.writestr(name, new_opf_bytes)
            elif name in rewritten:
                zout.writestr(name, rewritten[name])
            else:
                zout.writestr(name, zin.read(name))
        for full, data in zip(new_full, seg_bytes):
            zout.writestr(full, data)

    if unresolved:
        logger.info("resplit: %d internal reference(s) could not be re-pointed", unresolved)
    return ResplitResult(epub_bytes=out.getvalue(), new_ids=new_ids,
                         new_hrefs=new_hrefs_rel, titles=seg_labels,
                         unresolved_refs=unresolved)
