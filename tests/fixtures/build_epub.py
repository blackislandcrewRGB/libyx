"""Build minimal EPUB 3 zip files for tests, without going through
ebooklib's writer.

Why this exists: ebooklib's `EpubBook.write_epub` regenerates `nav.xhtml`
content from `book.toc` and discards anything set via
`EpubNav.set_content(...)`. Tests that need to exercise nav-document
parsing — specifically the `<nav epub:type="landmarks">` section that
real publishers ship — therefore can't construct the fixture through
ebooklib at all. We build the zip directly.

The structure mirrors the Sideshow EPUB (d1dfb9c55418) that triggered
the 2026-05-06/07 finalize hang:
  - chapters live under `html/` (subdirectory inside OEBPS/)
  - `<nav epub:type="landmarks">` is nested inside `<body>`,
    sibling to `<nav epub:type="toc">`
  - landmark entries are `<li><a epub:type="X" href="html/ch.xhtml">…</a></li>`
  - hrefs may carry a fragment (`#Ind1`) and may sit at the package root
    (no `html/` prefix) or under a subdirectory — both must resolve
    via suffix-matching against `item.file_name`.

Reusable: any future test that needs a controlled landmarks-section can
call `build_epub_with_landmarks(...)`. Body content for each chapter is
a neutral stub with no `epub:type` markup, so `chapter_is_non_translatable`
necessarily falls through to its Layer 1 (landmark_type) decision when
classifying — which is what we want to verify.
"""

from __future__ import annotations

import io
import zipfile

_CONTAINER_XML = """<?xml version="1.0" encoding="utf-8"?>
<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

_CHAPTER_TEMPLATE = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>{title}</title></head>
<body><p>{body}</p></body>
</html>
"""


def _build_nav_xhtml(landmarks: list[tuple[str, str, str]]) -> str:
    """Build nav.xhtml. Mirrors Peepshow's structure:
    <body>
      <nav epub:type="toc">…</nav>
      <nav epub:type="landmarks"><ol>…</ol></nav>
    </body>
    Pass [] to omit the landmarks-section entirely (still emits a toc-only
    nav so the EPUB remains valid)."""
    landmarks_block = ""
    if landmarks:
        li_lines = "\n".join(
            f'        <li><a epub:type="{etype}" href="{href}">{title}</a></li>'
            for etype, href, title in landmarks
        )
        landmarks_block = (
            '\n  <nav epub:type="landmarks">\n'
            "    <ol>\n"
            f"{li_lines}\n"
            "    </ol>\n"
            "  </nav>"
        )

    if landmarks:
        first_href, first_title = landmarks[0][1], landmarks[0][2]
        toc_li = f'<li><a href="{first_href}">{first_title}</a></li>'
    else:
        toc_li = '<li><a href="html/stub.xhtml">Stub</a></li>'

    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">\n'
        "<head><title>Nav</title></head>\n"
        "<body>\n"
        '  <nav epub:type="toc">\n'
        f"    <ol>{toc_li}</ol>\n"
        "  </nav>"
        f"{landmarks_block}\n"
        "</body>\n"
        "</html>\n"
    )


def _build_content_opf(
    chapter_paths: list[tuple[str, str]],
    guide_entries: list[tuple[str, str, str]] | None = None,
) -> str:
    """chapter_paths: list of (item_id, href_without_fragment) for the manifest+spine.
    nav.xhtml is added separately with properties="nav".

    guide_entries: optional list of (type, href, title) entries for the
    OPF `<guide>` element — EPUB 2's pre-landmarks classification
    mechanism. Used by `read_nav_landmarks` as fallback when no
    `<nav epub:type="landmarks">` is present (Fix D).
    """
    manifest_lines = [
        '    <item id="nav" href="nav.xhtml" '
        'media-type="application/xhtml+xml" properties="nav"/>'
    ]
    spine_lines = []
    for item_id, href in chapter_paths:
        manifest_lines.append(
            f'    <item id="{item_id}" href="{href}" '
            'media-type="application/xhtml+xml"/>'
        )
        spine_lines.append(f'    <itemref idref="{item_id}"/>')

    manifest = "\n".join(manifest_lines)
    spine = "\n".join(spine_lines)

    guide_block = ""
    if guide_entries:
        ref_lines = "\n".join(
            f'    <reference type="{gtype}" href="{href}" title="{title}"/>'
            for gtype, href, title in guide_entries
        )
        guide_block = (
            "  <guide>\n"
            f"{ref_lines}\n"
            "  </guide>\n"
        )

    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
        'unique-identifier="bookid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        '    <dc:identifier id="bookid">test-epub</dc:identifier>\n'
        "    <dc:title>Test EPUB</dc:title>\n"
        "    <dc:language>en</dc:language>\n"
        '    <meta property="dcterms:modified">2026-05-07T00:00:00Z</meta>\n'
        "  </metadata>\n"
        "  <manifest>\n"
        f"{manifest}\n"
        "  </manifest>\n"
        "  <spine>\n"
        f"{spine}\n"
        "  </spine>\n"
        f"{guide_block}"
        "</package>\n"
    )


def build_epub_with_landmarks(
    landmarks: list[tuple[str, str, str]],
    *,
    extra_files: dict[str, bytes] | None = None,
    guide_entries: list[tuple[str, str, str]] | None = None,
) -> bytes:
    """Build a minimal valid EPUB 3 zip with the given landmarks in
    `nav.xhtml`. Returns the zip bytes.

    Parameters
    ----------
    landmarks : list of (epub_type, href, title)
        Each entry creates a stub chapter at `OEBPS/{href}` (fragment in
        href is stripped for the file path) and registers a corresponding
        `<li><a epub:type=...>` in the landmarks-section. Pass `[]` to
        produce an EPUB with no landmarks-section (useful for the
        "graceful-empty" path of `read_nav_landmarks`).

    extra_files : dict, optional
        Additional files relative to `OEBPS/`, given as path -> bytes.
        Use this to override a stub chapter with content that has its
        own `epub:type` markup (e.g. for testing Layer 2/3 classification).

    guide_entries : list of (type, href, title), optional
        Adds an EPUB 2 OPF `<guide>` element with these references. Used
        for testing the EPUB 2 fallback path of `read_nav_landmarks`
        (Fix D). Each entry creates a stub chapter at `OEBPS/{href}`
        if it isn't already present from `landmarks` or `extra_files`.

    EPUB structure produced
    -----------------------
        mimetype                    (uncompressed, must be first)
        META-INF/container.xml
        OEBPS/content.opf           (with optional <guide>)
        OEBPS/nav.xhtml             (toc + optional landmarks)
        OEBPS/{href for each landmark / guide entry}   (stub chapters)
        OEBPS/{extra_files entries}
    """
    extra_files = dict(extra_files or {})
    guide_entries = list(guide_entries or [])

    # Resolve chapter paths (strip fragments) and build manifest entries.
    chapter_paths: list[tuple[str, str]] = []
    seen_paths: set[str] = set()
    for i, (_etype, href, _title) in enumerate(landmarks, 1):
        path = href.split("#", 1)[0]
        if path in seen_paths:
            continue
        chapter_paths.append((f"chap{i}", path))
        seen_paths.add(path)

    # Guide entries that point at chapters not already in `landmarks`
    # need their own manifest items so the spine + zip stay self-consistent.
    for j, (_gtype, href, _title) in enumerate(guide_entries, 1):
        path = href.split("#", 1)[0]
        if path in seen_paths:
            continue
        chapter_paths.append((f"guide{j}", path))
        seen_paths.add(path)

    if not chapter_paths:
        # Need at least one spine item for a valid EPUB.
        chapter_paths.append(("stub", "html/stub.xhtml"))

    container_xml = _CONTAINER_XML
    nav_xhtml = _build_nav_xhtml(landmarks)
    content_opf = _build_content_opf(chapter_paths, guide_entries)

    # Generate stub chapter files (caller can override via extra_files).
    chapter_files: dict[str, bytes] = {}
    for _item_id, path in chapter_paths:
        if path in extra_files:
            continue
        chapter_files[path] = _CHAPTER_TEMPLATE.format(
            title=path, body=f"stub for {path}"
        ).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        # mimetype must be the first entry, uncompressed (EPUB spec).
        info = zipfile.ZipInfo("mimetype")
        info.compress_type = zipfile.ZIP_STORED
        zf.writestr(info, "application/epub+zip")
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", content_opf)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml)
        for path, data in chapter_files.items():
            zf.writestr(f"OEBPS/{path}", data)
        for path, data in extra_files.items():
            zf.writestr(f"OEBPS/{path}", data)

    return buf.getvalue()
