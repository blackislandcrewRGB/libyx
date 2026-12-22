"""Unit tests for app.epub_resplit (D-196, Fas 1b).

Builds tiny synthetic monolith EPUBs in memory and asserts the round-trip:
re-split → valid EPUB → real spine documents, byte-identical text, correct OPF
spine, NCX labels, and — the tricky bit — footnote/cross-reference rewriting when
the target id lands in a different segment than the link."""

import io
import re
import zipfile

import pytest
from lxml import etree
from lxml import html as LH

from app.chapter_detect import Boundary, flatten_content_blocks
from app.epub_resplit import boundaries_from_payload, resplit_epub, resplit_uploaded_epub

CONTAINER = (
    '<?xml version="1.0"?>'
    '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
    '<rootfiles><rootfile full-path="content.opf" '
    'media-type="application/oebps-package+xml"/></rootfiles></container>'
)
OPF = (
    '<?xml version="1.0"?>'
    '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="id">'
    '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
    '<dc:title>Test</dc:title><dc:identifier id="id">urn:test</dc:identifier></metadata>'
    "<manifest>"
    '<item id="body" href="body.html" media-type="application/xhtml+xml"/>'
    '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
    "</manifest>"
    '<spine toc="ncx"><itemref idref="body"/></spine></package>'
)
NCX = (
    '<?xml version="1.0"?>'
    '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
    "<head/><docTitle><text>Test</text></docTitle>"
    '<navMap><navPoint id="np1" playOrder="1"><navLabel><text>Body</text></navLabel>'
    '<content src="body.html"/></navPoint></navMap></ncx>'
)


def _make_epub(body_inner: str) -> tuple[bytes, list]:
    body = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>b</title>'
        '<link rel="stylesheet" href="s.css"/></head>'
        f'<body class="calibre"><div class="calibre1">{body_inner}</div></body></html>'
    ).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("content.opf", OPF)
        z.writestr("toc.ncx", NCX)
        z.writestr("s.css", "p{}")
        z.writestr("body.html", body)
    doc_items = [("body", "body.html", body)]
    return buf.getvalue(), doc_items


def _text(html) -> str:
    if isinstance(html, str):
        html = html.encode("utf-8")           # avoid the XML-declaration decode error
    root = LH.fromstring(html)
    body = root.find(".//body")
    node = body if body is not None else root
    return re.sub(r"\s+", " ", node.text_content()).strip()


def _read_zip(epub_bytes: bytes) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(epub_bytes))


BODY_3CH = (
    '<p><span class="bold">ONE</span></p>'
    '<p>First chapter body.</p>'
    '<p><span class="bold">TWO</span></p>'
    '<p>Second chapter body.</p>'
    '<p><span class="bold">THREE</span></p>'
    '<p>Third chapter body.</p>'
)


def test_resplit_produces_one_doc_per_chapter():
    epub, doc_items = _make_epub(BODY_3CH)
    bounds = [Boundary(0, "One", "chapter", "ONE"),
              Boundary(2, "Two", "chapter", "TWO"),
              Boundary(4, "Three", "chapter", "THREE")]
    res = resplit_epub(epub, doc_items, bounds)
    assert len(res.new_ids) == 3            # 3 chapters, no leading segment (cut[0]==0)
    z = _read_zip(res.epub_bytes)
    for href in res.new_hrefs:
        assert href in z.namelist()
    assert "body.html" not in z.namelist()  # monolith fragment removed


def test_resplit_preserves_text_exactly():
    epub, doc_items = _make_epub(BODY_3CH)
    bounds = [Boundary(0, "One", "chapter", "ONE"),
              Boundary(2, "Two", "chapter", "TWO"),
              Boundary(4, "Three", "chapter", "THREE")]
    res = resplit_epub(epub, doc_items, bounds)
    z = _read_zip(res.epub_bytes)
    joined = "".join(_text(z.read(h)) for h in res.new_hrefs)
    assert joined == _text(doc_items[0][2])


def test_resplit_leading_segment_kept():
    # Content before the first boundary becomes a front segment (not dropped).
    body = '<p>Front title page.</p>' + BODY_3CH
    epub, doc_items = _make_epub(body)
    bounds = [Boundary(1, "One", "chapter", "ONE"),
              Boundary(3, "Two", "chapter", "TWO"),
              Boundary(5, "Three", "chapter", "THREE")]
    res = resplit_epub(epub, doc_items, bounds)
    assert len(res.new_ids) == 4            # leading + 3
    z = _read_zip(res.epub_bytes)
    assert "Front title page." in _text(z.read(res.new_hrefs[0]))


def test_resplit_opf_spine_replaced_in_place():
    epub, doc_items = _make_epub(BODY_3CH)
    bounds = [Boundary(0, "One", "chapter", "ONE"), Boundary(2, "Two", "chapter", "TWO")]
    res = resplit_epub(epub, doc_items, bounds)
    opf = _read_zip(res.epub_bytes).read("content.opf").decode()
    assert 'idref="body"' not in opf         # monolith itemref gone
    assert 'id="body"' not in opf            # monolith manifest item gone
    for nid in res.new_ids:
        assert f'idref="{nid}"' in opf
        assert f'id="{nid}"' in opf


def test_resplit_rewrites_cross_segment_footnote():
    # Link in chapter ONE points to an id that lands in chapter THREE.
    body = (
        '<p><span class="bold">ONE</span></p>'
        '<p>See <a href="#fn1">note</a> here.</p>'
        '<p><span class="bold">TWO</span></p>'
        '<p>Second.</p>'
        '<p><span class="bold">THREE</span></p>'
        '<p id="fn1">The footnote text.</p>'
    )
    epub, doc_items = _make_epub(body)
    bounds = [Boundary(0, "One", "chapter", "ONE"),
              Boundary(2, "Two", "chapter", "TWO"),
              Boundary(4, "Three", "chapter", "THREE")]
    res = resplit_epub(epub, doc_items, bounds)
    assert res.unresolved_refs == 0
    z = _read_zip(res.epub_bytes)
    # chapter ONE's <a href> must now target chapter THREE's file, keeping #fn1.
    ch1 = z.read(res.new_hrefs[0]).decode()
    third = res.new_hrefs[2]
    assert f'href="{third}#fn1"' in ch1
    assert 'href="#fn1"' not in ch1


def test_resplit_ncx_gets_chapter_labels():
    epub, doc_items = _make_epub(BODY_3CH)
    bounds = [Boundary(0, "One", "chapter", "ONE"),
              Boundary(2, "Two", "chapter", "TWO"),
              Boundary(4, "Three", "chapter", "THREE")]
    res = resplit_epub(epub, doc_items, bounds)
    ncx = _read_zip(res.epub_bytes).read("toc.ncx").decode()
    assert "One" in ncx and "Two" in ncx and "Three" in ncx
    assert 'src="body.html"' not in ncx       # old monolith navPoint removed


def test_resplit_ncx_drops_the_monolith_navpoints(monkeypatch):
    """E3. The reference-rewriting pass runs over the NCX *before*
    _patch_ncx sees it, re-pointing the monolith's navPoints at a segment
    href. _patch_ncx used to look for the mono basename only, so it removed
    nothing and appended the new navPoints on top — the output shipped a
    doubled TOC whose stale half all pointed at chapter 1.

    `'src="body.html"' not in ncx` is exactly the assertion that missed it:
    it holds either way, because the rewrite had already changed the src.
    Count the navPoints instead."""
    epub, doc_items = _make_epub(BODY_3CH)
    bounds = [Boundary(0, "One", "chapter", "ONE"),
              Boundary(2, "Two", "chapter", "TWO"),
              Boundary(4, "Three", "chapter", "THREE")]
    res = resplit_epub(epub, doc_items, bounds)
    ncx = _read_zip(res.epub_bytes).read("toc.ncx")

    tree = etree.fromstring(ncx)
    ncx_ns = "http://www.daisy.org/z3986/2005/ncx/"
    navpoints = list(tree.iter(f"{{{ncx_ns}}}navPoint"))
    labels = ["".join(np.find(f"{{{ncx_ns}}}navLabel").itertext()).strip()
              for np in navpoints]
    srcs = [np.find(f"{{{ncx_ns}}}content").get("src") for np in navpoints]

    assert labels == ["One", "Two", "Three"], (
        f"expected exactly the three new navPoints, got {labels}"
    )
    assert srcs == res.new_hrefs
    # The monolith's own navLabel must be gone, not merely re-pointed.
    assert "Body" not in labels
    # And no two navPoints may share a target — the doubled-TOC symptom.
    assert len(set(srcs)) == len(srcs)


def test_resplit_requires_boundaries():
    epub, doc_items = _make_epub(BODY_3CH)
    with pytest.raises(ValueError):
        resplit_epub(epub, doc_items, [])


def test_boundaries_from_payload_parses_and_filters():
    raw = [
        {"block_index": 0, "title": "One", "kind": "chapter", "anchor": "ONE"},
        {"block_index": "bad"},          # non-int index → skip
        {"title": "no index"},           # missing index → skip
        "not a dict",                    # wrong type → skip
        {"block_index": 4, "title": "Two"},   # defaults for kind/anchor
    ]
    out = boundaries_from_payload(raw)
    assert [b.block_index for b in out] == [0, 4]
    assert out[1].kind == "chapter"       # default


def test_resplit_uploaded_epub_passthrough_when_no_boundaries():
    epub, _ = _make_epub(BODY_3CH)
    assert resplit_uploaded_epub(epub, []) is epub


def test_resplit_uploaded_epub_passthrough_when_not_monolith():
    # A tiny book (few words) is not a monolith → returned unchanged even with
    # boundaries, since re-splitting a pamphlet is pointless.
    epub, _ = _make_epub(BODY_3CH)
    out = resplit_uploaded_epub(epub, [{"block_index": 0, "title": "One"}])
    assert out == epub


def test_resplit_uploaded_epub_splits_a_real_monolith():
    # Body large enough to trip the monolith word threshold.
    filler = " ".join(["word"] * 90)
    blocks = []
    for i, name in enumerate(["ONE", "TWO", "THREE"]):
        blocks.append(f'<p><span class="bold">{name}</span></p>')
        blocks += [f"<p>{filler}</p>" for _ in range(60)]
    epub, _ = _make_epub("".join(blocks))
    # ONE at block 0, TWO/THREE at 61/122 (60 filler paras each).
    payload = [{"block_index": 0, "title": "One", "kind": "chapter"},
               {"block_index": 61, "title": "Two", "kind": "chapter"},
               {"block_index": 122, "title": "Three", "kind": "chapter"}]
    out = resplit_uploaded_epub(epub, payload)
    assert out != epub
    z = zipfile.ZipFile(io.BytesIO(out))
    docs = [n for n in z.namelist() if n.endswith(".xhtml")]
    assert len(docs) == 3           # three chapters materialised
    assert "body.html" not in z.namelist()


def test_resplit_block_indexing_matches_detection():
    # The block a boundary indexes must be the block resplit starts a chapter at.
    epub, doc_items = _make_epub(BODY_3CH)
    blocks = flatten_content_blocks(doc_items)
    assert blocks[2].text == "TWO"           # detection sees TWO at index 2
    res = resplit_epub(epub, doc_items,
                       [Boundary(0, "One", "chapter", "ONE"),
                        Boundary(2, "Two", "chapter", "TWO")])
    z = _read_zip(res.epub_bytes)
    # chapter 2 (index 1 of new docs) must begin with the TWO heading.
    assert _text(z.read(res.new_hrefs[1])).startswith("TWO")
