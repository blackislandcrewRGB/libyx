"""Bind several single-article EPUBs into one book.

The user converts each web article to its own EPUB with whatever tool suits the
site, drops them into Libyx, and asks for one book. Everything below the door is
untouched: what comes out is an ordinary EPUB, and assess, glossary, translate,
polish, Compare, the colophon and Send never learn that it was assembled. Same
placement, and the same payoff, as the PDF conversion in `cli.sidecar`.

**The merge happens at the ZIP level, not through ebooklib**, and that is a
measured choice rather than a stylistic one. `epub_safe_write` strips `<head>`
children from every document as it writes — stylesheets included — and the
repair for that, `reinject_heads_in_output_epub`, takes exactly ONE source EPUB
to restore them from. A merge has N. Copying bytes damages nothing, so nothing
needs repairing.

**Why no href needs rewriting.** Each source's subtree below its own OPF is
copied intact under a per-source prefix. Every relative link inside those
documents — the stylesheet, the images, internal anchors, footnote links — was
relative to a directory that moved as one piece, so it still resolves. Only the
new OPF's own manifest hrefs gain the prefix, and they are relative to the OPF.

See `docs/EPUB_MERGE_INVESTIGATION.md` for the measurement this was built from.
"""
from __future__ import annotations

import logging
import posixpath
import re
import uuid
import zipfile
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from urllib.parse import quote, unquote

from lxml import etree

logger = logging.getLogger(__name__)

OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"
XHTML_MEDIA = "application/xhtml+xml"
NCX_MEDIA = "application/x-dtbncx+xml"

# A front page carrying nothing but the article's own title is furniture once
# the article is a chapter of something larger — the reader gets the title from
# the table of contents.
#
# The error here is not symmetric. A missed title page is a stray 12-word
# chapter, which the reader can see and delete; a false positive DELETES
# somebody's article, which nothing downstream can notice. Every guard below is
# therefore set to fail towards keeping the document.
#
# Three of them, and the middle one is what a word count alone gets wrong. The
# first draft dropped a one-paragraph article: 21 words in total, under any
# sensible ceiling. Counting only the prose OUTSIDE headings separates them —
# a title page's non-heading text is the converter's own footer ("Converted
# by …", "For personal use only"), 4 and 8 words in the two specimens measured,
# against 18 for the shortest real article tested.
#
# The populations have not been separated over a real spread of converters yet
# (`docs/EPUB_MERGE_INVESTIGATION.md` §4), which is why `drop_title_pages`
# exists as a switch and every drop is reported to the caller by name.
#: The cover's three names inside the book. One id, said in two places — the
#: EPUB3 manifest property and the EPUB2 metadata pointer — so both of the
#: strategies `read_epub_cover_data_url` tries land on the same item.
COVER_ID = "cover-image"
COVER_HREF = "cover.jpg"
COVER_MEDIA = "image/jpeg"

TITLE_PAGE_MAX_WORDS = 40
TITLE_PAGE_MAX_PROSE_WORDS = 15
HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6", "title"})


@dataclass(frozen=True)
class SourceReport:
    """What one input contributed, and what was left out of it."""

    path: str
    title: str
    author: str
    language: str
    chapters: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    words: int = 0
    #: Raw document bytes of the documents that were KEPT — the same proxy the
    #: pre-run cost estimate is calibrated against (`total_chapter_chars` sums
    #: every .xhtml file's length, markup included), so the pile's estimate and
    #: the scorecard's are the same arithmetic on the same kind of number. A
    #: word count cannot stand in for it: the ratio moves with the markup.
    chars: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MergeReport:
    title: str
    language: str
    chapter_count: int
    words: int
    sources: list[SourceReport] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class MergeError(Exception):
    """The inputs cannot be bound — a refusal written for a reader."""


def _parse(raw: bytes):
    return etree.fromstring(raw, etree.XMLParser(recover=True, resolve_entities=False))


def _text_of(root, tag: str) -> str:
    el = root.find(f".//{{{DC_NS}}}{tag}")
    return (el.text or "").strip() if el is not None and el.text else ""


def _zip_name(opf_dir: str, href: str) -> str:
    """The zip entry a manifest href points at.

    An OPF href is a URI, so a file named ``a b.jpg`` is written ``a%20b.jpg``
    there and ``a b.jpg`` in the archive. Unquoting is not optional: without it
    every source whose filenames carry a space loses those files silently.
    """
    return posixpath.normpath(posixpath.join(opf_dir, unquote(href)))


def _out_href(prefix: str, opf_dir: str, href: str) -> str:
    """The bound book's href for one source href, encoded exactly once.

    The href arriving here is already a URI — a file named ``a b.jpg`` reaches
    us as ``a%20b.jpg`` — while the entry this merge writes carries the DECODED
    name, because the copy loop names its entries from the archive and not from
    the OPF. Quoting the href as it stands escapes its ``%`` a second time
    (``a%2520b.jpg``), and every reader then resolves the manifest and the table
    of contents to files that are not in the book. Decoding first makes the two
    ends agree whether or not the source bothered to encode.
    """
    rel = posixpath.relpath(_zip_name(opf_dir, href), opf_dir or ".")
    return f"{prefix}/{quote(rel)}"


def _body_of(root):
    """The document's ``<body>``, namespace or not; the root if it has none."""
    for el in root.iter():
        if isinstance(el.tag, str) and el.tag.rsplit("}", 1)[-1] == "body":
            return el
    return root


def _words_in(raw: bytes) -> int:
    """Words a reader would see — the BODY only.

    Counting the whole document counts `<title>` out of the `<head>` too, which
    is the chapter's name repeated. It inflated every chapter by a few words and
    made an empty document look like it had two.
    """
    try:
        root = _parse(raw)
    except Exception:
        return 0
    return len(" ".join(_body_of(root).itertext()).split())


def _looks_like_title_page(raw: bytes) -> bool:
    """Is this document front matter rather than an article? See the constants.

    Asked only of a source's FIRST document in the reading order, and never of
    its only one — both by the caller.
    """
    try:
        root = _parse(raw)
    except Exception:
        return False
    body = _body_of(root)
    if len(" ".join(body.itertext()).split()) >= TITLE_PAGE_MAX_WORDS:
        return False
    prose = 0
    for el in body.iter():
        if not isinstance(el.tag, str):
            continue
        if el.tag.rsplit("}", 1)[-1] in HEADING_TAGS:
            continue
        for text in (el.text, el.tail):
            if text:
                prose += len(text.split())
    return prose < TITLE_PAGE_MAX_PROSE_WORDS


def _read_source(path: Path) -> tuple[str, dict, list, dict, list[str], list[str]]:
    """(opf_dir, manifest, spine, metadata, zip_names, warnings) for one EPUB."""
    warnings: list[str] = []
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if "META-INF/encryption.xml" in names:
                # Font obfuscation uses the same file, so this is a warning and
                # not a refusal; a genuinely DRM-locked book fails on the OPF
                # below, which is a clearer message than guessing here.
                warnings.append("carries META-INF/encryption.xml "
                                "(DRM or obfuscated fonts)")
            try:
                container = _parse(z.read("META-INF/container.xml"))
            except KeyError:
                raise MergeError(f"{path.name} is not an EPUB "
                                 "(no META-INF/container.xml).") from None
            rootfile = container.find(f".//{{{CONTAINER_NS}}}rootfile")
            opf_path = rootfile.get("full-path") if rootfile is not None else None
            if not opf_path:
                raise MergeError(f"{path.name} does not say where its package "
                                 "file is.")
            try:
                opf = _parse(z.read(opf_path))
            except KeyError:
                raise MergeError(f"{path.name} names a package file "
                                 f"({opf_path}) that is not in the archive.") from None
    except zipfile.BadZipFile:
        raise MergeError(f"{path.name} is not a readable EPUB "
                         "(the file is not a valid archive).") from None

    manifest: dict[str, tuple[str, str, str]] = {}
    for item in opf.findall(f".//{{{OPF_NS}}}manifest/{{{OPF_NS}}}item"):
        item_id, href = item.get("id"), item.get("href")
        if item_id and href:
            manifest[item_id] = (href, item.get("media-type") or "",
                                 item.get("properties") or "")
    spine = [r.get("idref") for r
             in opf.findall(f".//{{{OPF_NS}}}spine/{{{OPF_NS}}}itemref")
             if r.get("idref")]
    if not spine:
        raise MergeError(f"{path.name} has no reading order — "
                         "there is nothing to add.")

    layout = opf.xpath("//*[local-name()='meta'][@property='rendition:layout']")
    if layout and (layout[0].text or "").strip() == "pre-paginated":
        warnings.append("is fixed-layout; its pages will reflow as plain text")

    meta = {"title": _text_of(opf, "title"),
            "creator": _text_of(opf, "creator"),
            "language": _text_of(opf, "language")}
    return posixpath.dirname(opf_path), manifest, spine, meta, names, warnings


def _select_prose(path: Path, zsrc: zipfile.ZipFile, opf_dir: str,
                  manifest: dict, spine: list, warnings: list[str], *,
                  drop_title_pages: bool = True):
    """The documents of one source that are the article. Shared by both callers.

    `inspect_epub` and `merge_epubs` must agree exactly: a file that would be
    refused at bind time has to be refused when it is ADDED, while the user is
    still looking at it, rather than weeks later when the pile is bound.
    """
    readable: list[tuple[str, str, bytes]] = []
    for idref in spine:
        href, media, props = manifest.get(idref, ("", "", ""))
        if not href or media != XHTML_MEDIA:
            continue
        if "nav" in props.split():
            continue
        try:
            raw = zsrc.read(_zip_name(opf_dir, href))
        except KeyError:
            warnings.append(f"{href} is listed but not in the archive")
            continue
        readable.append((idref, href, raw))

    # Only the FIRST document can be front matter, and only when something
    # follows it. A converter that puts the article first keeps its title page
    # as a stray chapter — visible and deletable, unlike an article guessed away.
    prose: list[tuple[str, str]] = []
    dropped: list[str] = []
    for position, (idref, href, raw) in enumerate(readable):
        if (drop_title_pages and position == 0 and len(readable) > 1
                and _looks_like_title_page(raw)):
            dropped.append(href)
            continue
        prose.append((idref, href))
    if not prose:
        raise MergeError(
            f"{path.name} has no readable article in it — every document in "
            "its reading order is empty or a title page.")

    kept = {href for _, href in prose}
    words = sum(_words_in(raw) for _i, href, raw in readable if href in kept)
    chars = sum(len(raw) for _i, href, raw in readable if href in kept)
    if words == 0:
        raise MergeError(f"{path.name} has no readable article in it — its "
                         "reading order holds no words.")
    return prose, dropped, words, chars


def inspect_epub(path: str | Path, *, drop_title_pages: bool = True) -> SourceReport:
    """What one article EPUB would contribute, without writing anything.

    Used at the door of the pile: an EPUB that cannot be bound is refused when
    it is added, with the same message it would have given at bind time.
    """
    source = Path(path)
    if not source.is_file():
        raise MergeError(f"{source.name} is not there.")
    opf_dir, manifest, spine, meta, _names, warnings = _read_source(source)
    with zipfile.ZipFile(source) as zsrc:
        prose, dropped, words, chars = _select_prose(
            source, zsrc, opf_dir, manifest, spine, warnings,
            drop_title_pages=drop_title_pages)
    return SourceReport(
        path=str(source), title=meta["title"] or source.stem,
        author=meta["creator"], language=meta["language"],
        chapters=[meta["title"] or source.stem] * len(prose),
        dropped=dropped, words=words, chars=chars, warnings=warnings)


def merge_epubs(
    sources: list[str | Path],
    output_path: str | Path,
    *,
    title: str,
    language: str | None = None,
    titles: list[str | None] | None = None,
    drop_title_pages: bool = True,
    cover: str | Path | None = None,
) -> MergeReport:
    """Write `sources` as one EPUB at `output_path`, one chapter per article.

    `titles` overrides each source's chapter name positionally; ``None`` in a
    slot keeps the EPUB's own `dc:title`. The chapter name is written into the
    merged navigation rather than into the documents, because that is where the
    app reads it from: `app.translatability._resolve_label` prefers the table of
    contents over a document's own first heading, and a converter's first
    heading is routinely the byline or a numbered site heading rather than the
    article's name.

    `cover` is a JPEG to put on the front. It is written under BOTH conventions
    — an EPUB3 `properties="cover-image"` manifest item and an EPUB2
    `<meta name="cover">` — because those are precisely the first two of the
    three strategies `app.storage.read_epub_cover_data_url` tries, and a book
    Libyx made whose cover Libyx could not find would be an odd thing to ship.
    It is deliberately NOT in the spine: a cover that is also a document comes
    back as a chapter, which is the fault D-458 measured in 161 books.
    """
    paths = [Path(p) for p in sources]
    if not paths:
        raise MergeError("No EPUBs were given.")
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise MergeError("These files are missing: " + ", ".join(missing))
    names = [(titles[i] if titles and i < len(titles) else None)
             for i in range(len(paths))]

    manifest_out: list[tuple[str, str, str]] = []
    spine_out: list[str] = []
    toc_out: list[tuple[str, str]] = []
    reports: list[SourceReport] = []
    book_warnings: list[str] = []
    languages: set[str] = set()
    total_words = 0
    used_ids: set[str] = set()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        # The mimetype entry must be first and stored, or strict readers reject
        # the file before they open anything else.
        zout.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
        zout.writestr("META-INF/container.xml",
                      '<?xml version="1.0" encoding="UTF-8"?>'
                      f'<container version="1.0" xmlns="{CONTAINER_NS}">'
                      '<rootfiles><rootfile full-path="OEBPS/content.opf" '
                      'media-type="application/oebps-package+xml"/>'
                      '</rootfiles></container>')

        for index, path in enumerate(paths, start=1):
            prefix = f"a{index:03d}"
            opf_dir, manifest, spine, meta, zip_names, warnings = _read_source(path)
            languages.add(meta["language"])

            with zipfile.ZipFile(path) as zsrc:
                prose, dropped, source_words, source_chars = _select_prose(
                    path, zsrc, opf_dir, manifest, spine, warnings,
                    drop_title_pages=drop_title_pages)
                keep = {_zip_name(opf_dir, href) for _, href in prose}
                # Copy the subtree below this source's OPF, intact — except for
                # documents. A document left in the archive is still a document
                # in the manifest, and the app walks every document rather than
                # the spine (`app.epub.spine_documents_from_book`), so a dropped
                # title page would return as a chapter with no place in the
                # reading order — the exact fault D-458 measured in 161 books.
                for name in zip_names:
                    if name == "mimetype" or name.startswith("META-INF/"):
                        continue
                    if name.endswith("/"):
                        continue
                    rel = posixpath.relpath(name, opf_dir) if opf_dir else name
                    if rel.startswith(".."):
                        warnings.append(f"{name} sits outside the package folder "
                                        "and was left out")
                        continue
                    low = rel.lower()
                    if low.endswith((".opf", ".ncx")):
                        continue
                    if low.endswith((".xhtml", ".html", ".htm")) and name not in keep:
                        continue
                    zout.writestr(f"OEBPS/{prefix}/{rel}", zsrc.read(name))

            for idref, (href, media, props) in manifest.items():
                if "nav" in props.split() or media == NCX_MEDIA:
                    continue                    # each source's navigation is not ours
                if media == XHTML_MEDIA and _zip_name(opf_dir, href) not in keep:
                    continue                    # …nor its front matter
                new_id = f"{prefix}_{re.sub(r'[^A-Za-z0-9_.-]', '_', idref)}"
                if new_id in used_ids:          # cannot happen across prefixes,
                    continue                    # but a source may repeat an id
                used_ids.add(new_id)
                manifest_out.append(
                    (new_id, _out_href(prefix, opf_dir, href), media))

            for idref, _href in prose:
                spine_out.append(f"{prefix}_{re.sub(r'[^A-Za-z0-9_.-]', '_', idref)}")

            chapter_name = (names[index - 1] or meta["title"] or path.stem).strip()
            toc_out.append((chapter_name,
                            _out_href(prefix, opf_dir, prose[0][1])))
            if len(prose) > 1:
                warnings.append(f"{len(prose)} documents in the reading order, "
                                "so it becomes that many chapters")
            total_words += source_words
            reports.append(SourceReport(
                path=str(path), title=meta["title"], author=meta["creator"],
                language=meta["language"], chapters=[chapter_name],
                dropped=dropped, words=source_words, chars=source_chars,
                warnings=warnings))

        spoken = sorted(lang for lang in languages if lang)
        book_language = (language or (spoken[0] if spoken else "en")).strip() or "en"
        if len(spoken) > 1:
            book_warnings.append(
                "the articles do not agree on a language (" + ", ".join(spoken)
                + f"); the book is marked {book_language}")

        # The cover, if one was chosen. Read here rather than earlier so a
        # picture that has gone missing costs a warning and not the book.
        cover_item = ""
        cover_meta = ""
        if cover is not None:
            try:
                cover_bytes = Path(cover).read_bytes()
            except OSError:
                book_warnings.append("the cover picture could not be read and "
                                     "was left out")
                cover_bytes = b""
            if cover_bytes:
                zout.writestr(f"OEBPS/{COVER_HREF}", cover_bytes)
                cover_item = (f'<item id="{COVER_ID}" href="{COVER_HREF}" '
                              f'media-type="{COVER_MEDIA}" properties="cover-image"/>')
                cover_meta = f'<meta name="cover" content="{COVER_ID}"/>'

        uid = f"urn:uuid:{uuid.uuid4()}"
        items = "".join(
            f'<item id="{i}" href="{escape(h, quote=True)}" media-type="{m}"/>'
            for i, h, m in manifest_out)
        refs = "".join(f'<itemref idref="{i}"/>' for i in spine_out)
        zout.writestr("OEBPS/content.opf",
                      '<?xml version="1.0" encoding="UTF-8"?>'
                      f'<package version="3.0" xmlns="{OPF_NS}" '
                      'unique-identifier="bookid">'
                      f'<metadata xmlns:dc="{DC_NS}">'
                      f'<dc:identifier id="bookid">{uid}</dc:identifier>'
                      f'<dc:title>{escape(title)}</dc:title>'
                      f'<dc:language>{escape(book_language)}</dc:language>'
                      '<meta property="dcterms:modified">'
                      '1970-01-01T00:00:00Z</meta>'
                      '<meta name="libyx:source-format" content="epub-merge"/>'
                      f'{cover_meta}'
                      '</metadata><manifest>'
                      '<item id="nav" href="nav.xhtml" '
                      f'media-type="{XHTML_MEDIA}" properties="nav"/>'
                      f'<item id="ncx" href="toc.ncx" media-type="{NCX_MEDIA}"/>'
                      f'{cover_item}{items}</manifest>'
                      f'<spine toc="ncx">{refs}</spine></package>')

        entries = "".join(
            f'<li><a href="{escape(h, quote=True)}">{escape(t)}</a></li>'
            for t, h in toc_out)
        zout.writestr("OEBPS/nav.xhtml",
                      '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE html>'
                      '<html xmlns="http://www.w3.org/1999/xhtml" '
                      'xmlns:epub="http://www.idpf.org/2007/ops">'
                      f'<head><title>{escape(title)}</title></head><body>'
                      f'<nav epub:type="toc" id="toc"><ol>{entries}</ol></nav>'
                      '</body></html>')
        points = "".join(
            f'<navPoint id="np{n}" playOrder="{n}"><navLabel>'
            f'<text>{escape(t)}</text></navLabel>'
            f'<content src="{escape(h, quote=True)}"/></navPoint>'
            for n, (t, h) in enumerate(toc_out, start=1))
        zout.writestr("OEBPS/toc.ncx",
                      '<?xml version="1.0" encoding="UTF-8"?>'
                      '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" '
                      'version="2005-1"><head>'
                      f'<meta name="dtb:uid" content="{uid}"/></head>'
                      f'<docTitle><text>{escape(title)}</text></docTitle>'
                      f'<navMap>{points}</navMap></ncx>')

    tmp.replace(out)
    logger.info("epub_merge: wrote %s — %d articles, %d words, language %s",
                out.name, len(toc_out), total_words, book_language)
    return MergeReport(title=title, language=book_language,
                       chapter_count=len(spine_out), words=total_words,
                       sources=reports, warnings=book_warnings)
