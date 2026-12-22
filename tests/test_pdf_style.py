"""A PDF import carries a stylesheet, and the stylesheet survives the chain.

docs/PDF_TYPOGRAPHY_INVESTIGATION.md §5–§6. Pinned here:

  * T1 — a conversion writes `libyx.css`, every content document links it, and
    the paragraph form follows the PDF's own measured signal;
  * T2 — a chapter split keeps the link in every document it makes;
  * T3 — a translation keeps the link and the structure pass's classes;
  * T4 — an older import gets the stylesheet from the structure pass, once, and
    a reader's own EPUB gets the class rules only — never a rule on `p`.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import pdf_style  # noqa: E402
from app.pdf_epub import build_epub, convert  # noqa: E402
from app.pdf_extract import Block, ExtractedBook, Typography  # noqa: E402

pytest.importorskip("pdfminer", reason="pdfminer.six drives the PDF chain")

XHTML = "{http://www.w3.org/1999/xhtml}"
LINK = '<link href="libyx.css" rel="stylesheet" type="text/css"/>'


def _typo(*signals: str) -> Typography:
    return Typography(0.0, 0.0, False, None, 0.0, None, 0.0, tuple(signals))


def _book(signals=("indent",)) -> ExtractedBook:
    blocks = [Block("heading", "Chapter One", 0),
              Block("paragraph", "It began on a Tuesday, as these things do.", 0),
              Block("paragraph", "Nobody noticed until the Thursday.", 0),
              Block("heading", "Chapter Two", 1),
              Block("paragraph", "The second chapter opened with rain.", 1),
              Block("paragraph", "And it went on raining.", 1)]
    return ExtractedBook(blocks=blocks, typography=_typo(*signals),
                         furniture=[], pages=2, stats={})


def _zip(path_or_bytes) -> zipfile.ZipFile:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return zipfile.ZipFile(io.BytesIO(path_or_bytes))
    return zipfile.ZipFile(path_or_bytes)


def _content_docs(z: zipfile.ZipFile) -> list[str]:
    return [n for n in z.namelist()
            if n.endswith(".xhtml") and not n.endswith("nav.xhtml")]


def _links_stylesheet(data: bytes) -> bool:
    root = etree.fromstring(data)
    head = root.find(f"{XHTML}head")
    return head is not None and any(
        l.get("href", "").endswith("libyx.css") and l.get("rel") == "stylesheet"
        for l in head.findall(f"{XHTML}link"))


def _opf(z: zipfile.ZipFile) -> str:
    return z.read(next(n for n in z.namelist() if n.endswith(".opf"))).decode()


# ── T1: the conversion ──────────────────────────────────────────────────────

@pytest.mark.parametrize("signals,form", [(("indent", "gap"), "indent"),
                                          (("gap",), "gap"),
                                          ((), "gap")])
def test_the_form_follows_the_pdf(tmp_path, signals, form):
    out = tmp_path / "out.epub"
    build_epub(tmp_path / "src.pdf", _book(signals), out)
    with _zip(out) as z:
        css = z.read(next(n for n in z.namelist() if n.endswith("libyx.css"))).decode()
        opf = _opf(z)
        docs = _content_docs(z)
        assert docs and all(_links_stylesheet(z.read(n)) for n in docs)
    assert f'content="{form}"' in opf and pdf_style.FORM_META in opf
    assert 'media-type="text/css"' in opf
    assert css == pdf_style.css_for(form)


def test_a_real_conversion_carries_it(tmp_path):
    from fixtures.build_pdf import book_pages, build_pdf

    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(build_pdf(book_pages(12, heading_every=4)))
    out = tmp_path / "book.epub"
    convert(pdf, out, repair_hyphens=False)
    with _zip(out) as z:
        assert any(n.endswith("libyx.css") for n in z.namelist())
        assert all(_links_stylesheet(z.read(n)) for n in _content_docs(z))


def test_the_indent_form_drops_the_indent_after_a_heading():
    css = pdf_style.css_for("indent")
    assert "text-indent: 1.2em" in css
    assert re.search(r"h2 \+ p[^{]*\{ text-indent: 0; \}", css, re.S)
    assert "blockquote + p" in css


def test_every_mark_the_structure_pass_writes_has_a_rule():
    from app import structure_pass

    classes = set(structure_pass._CLASS_FOR.values()) | {"libyx-listitem"}
    for form in (None, "indent", "gap"):
        css = pdf_style.css_for(form)
        for cls in classes:
            assert f"p.{cls} {{" in css, (form, cls)


def test_the_class_rules_alone_never_touch_a_bare_paragraph():
    css = pdf_style.css_for(None)
    for selector in re.findall(r"([^{}]+)\{", css):
        for part in selector.split(","):
            last = part.strip().split()[-1]
            assert "libyx-" in part or last != "p", part


@pytest.mark.skipif(shutil.which("epubcheck") is None, reason="epubcheck not installed")
def test_epubcheck_accepts_it(tmp_path):
    out = tmp_path / "out.epub"
    build_epub(tmp_path / "src.pdf", _book(), out)
    res = subprocess.run(["epubcheck", str(out)], capture_output=True, text=True,
                         encoding="utf-8")
    assert "0 errors" in res.stdout + res.stderr, res.stdout + res.stderr


# ── T2: the chapter split ───────────────────────────────────────────────────

def test_a_split_chapter_with_a_note_is_still_xml():
    """The segment template declared only the XHTML namespace, so a footnote's
    `epub:type` made the whole chapter unparseable after a split."""
    from app.chapter_detect import Boundary
    from app.epub_resplit import resplit_epub

    body = ('<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>b</title></head>'
            '<body><h1>One</h1><p>A<a epub:type="noteref" href="#fn1">1</a></p>'
            '<h1>Two</h1><p>B</p><aside epub:type="footnote" id="fn1">n</aside>'
            '</body></html>').encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?><container version="1.0" '
                   'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                   '<rootfile full-path="content.opf" '
                   'media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("content.opf",
                   '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" '
                   'version="3.0"><metadata/><manifest><item id="b" href="b.xhtml" '
                   'media-type="application/xhtml+xml"/></manifest>'
                   '<spine><itemref idref="b"/></spine></package>')
        z.writestr("b.xhtml", body)
    res = resplit_epub(buf.getvalue(), [("b", "b.xhtml", body)],
                       [Boundary(0, "One", "chapter", ""), Boundary(2, "Two", "chapter", "")])
    with _zip(res.epub_bytes) as z:
        for name in res.new_hrefs:
            etree.fromstring(z.read(name))


def test_a_chapter_split_keeps_the_link(tmp_path):
    from app.source_edit import apply_source_ops

    out = tmp_path / "out.epub"
    build_epub(tmp_path / "src.pdf", _book(), out)
    data = out.read_bytes()
    with _zip(data) as z:
        opf = _opf(z)
    chapter_id = re.search(r'<item[^>]*id="([^"]+)"[^>]*href="book\.xhtml"', opf)
    chapter_id = chapter_id.group(1) if chapter_id else re.search(
        r'<item[^>]*href="book\.xhtml"[^>]*id="([^"]+)"', opf).group(1)
    result = apply_source_ops(data, [{
        "op": "split_chapter", "chapter_id": chapter_id,
        "was": "Chapter Two", "title": "Chapter Two"}])
    assert result.applied == 1, [r.detail for r in result.reports]
    with _zip(result.epub_bytes) as z:
        docs = _content_docs(z)
        assert len(docs) == 2
        for name in docs:
            assert _links_stylesheet(z.read(name)), name


# ── T3: the translation ─────────────────────────────────────────────────────

def test_a_translated_block_keeps_its_class():
    from app.translator import _set_inner_html

    root = etree.fromstring(
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title>'
        f'{LINK}</head><body><p class="libyx-verse">A line</p></body></html>')
    p = root.find(f".//{XHTML}p")
    assert _set_inner_html(p, "En rad")
    assert p.get("class") == "libyx-verse"
    assert "".join(p.itertext()) == "En rad"


def test_setting_the_target_language_keeps_the_link(tmp_path):
    from app.epub_libyx import LibyxItem, _stamp_root_attributes

    data = ('<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title>'
            f'{LINK}</head><body><p>x</p></body></html>').encode()
    item = LibyxItem(uid="c", file_name="c.xhtml",
                     media_type="application/xhtml+xml", lang="sv")
    out = _stamp_root_attributes(item, data)
    assert _links_stylesheet(out)
    assert b'lang="sv"' in out


# ── T4: an existing book ────────────────────────────────────────────────────

def _old_import(tmp_path, *, pdf=True) -> bytes:
    """A conversion as it was before the stylesheet: no CSS, no form meta."""
    out = tmp_path / "old.epub"
    build_epub(tmp_path / "src.pdf", _book(), out)
    buf = io.BytesIO()
    with _zip(out) as zin, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.filename.endswith("libyx.css"):
                continue
            data = zin.read(info)
            if info.filename.endswith(".opf"):
                text = data.decode()
                text = re.sub(r'<item[^>]*id="libyx-css"[^>]*(?:/>|></item>)', "", text)
                text = re.sub(r'<meta[^>]*libyx:paragraph-form[^>]*(?:/>|></meta>)', "", text)
                if not pdf:
                    text = re.sub(r'<meta[^>]*libyx:source-format[^>]*(?:/>|></meta>)', "", text)
                data = text.encode()
            elif info.filename.endswith(".xhtml"):
                data = re.sub(rb'<link[^>]*libyx\.css[^>]*/>', b"", data)
            zout.writestr(info, data, compress_type=(
                zipfile.ZIP_STORED if info.filename == "mimetype" else zipfile.ZIP_DEFLATED))
    return buf.getvalue()


def test_an_old_import_gets_the_indent_form_once(tmp_path):
    old = _old_import(tmp_path)
    with _zip(old) as z:
        assert not any(n.endswith("libyx.css") for n in z.namelist())
        assert 'libyx-css' not in _opf(z) and "paragraph-form" not in _opf(z)
    once = pdf_style.ensure(old)
    with _zip(once) as z:
        css = z.read(next(n for n in z.namelist() if n.endswith("libyx.css"))).decode()
        assert css == pdf_style.css_for("indent")
        assert all(_links_stylesheet(z.read(n)) for n in _content_docs(z))
        assert 'id="libyx-css"' in _opf(z)
    assert pdf_style.ensure(once) == once


def test_a_readers_own_epub_gets_the_class_rules_only(tmp_path):
    once = pdf_style.ensure(_old_import(tmp_path, pdf=False))
    with _zip(once) as z:
        css = z.read(next(n for n in z.namelist() if n.endswith("libyx.css"))).decode()
    assert css == pdf_style.css_for(None)


def test_the_link_is_inserted_without_touching_anything_else():
    doc = ('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
           '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head>'
           '<body><p>x</p></body></html>').encode()
    out = pdf_style._link_document(doc, "libyx.css")
    assert out == doc.replace(b"</head>", LINK.encode() + b"</head>")
    assert pdf_style._link_document(out, "libyx.css") is None
