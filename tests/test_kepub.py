"""EPUB → KEPUB (`app/kepub.py`) — the port of kepubify's rules.

The rules come from pgaskin/kepubify `kepub/transform.go`; every expectation
below is what that code produces for the same input, so a green run here is
parity with the binary the project chose not to bundle. The span ids are the
whole point — Kobo positions bookmarks and page numbers on them — so the tests
check ids, not just presence.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from lxml import etree

from app.kepub import (
    convert_epub_to_kepub,
    kepub_path_for,
    split_sentences,
    transform_content,
    transform_opf,
)

# ── sentence splitting ──────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("", [""]),
    ("Hello", ["Hello"]),
    ("One. Two.", ["One. ", "Two."]),
    ("One.  Two", ["One.  ", "Two"]),
    # An ellipsis alone does not end a sentence — only . ! ? do.
    ("Wait… what? Really!", ["Wait… what? ", "Really!"]),
    # One closing quote after the punctuation belongs to the sentence.
    ('"Go." She left.', ['"Go." ', 'She left.']),
    ("He said “no.” Then “yes.”", ["He said “no.” ", "Then “yes.”"]),
    # Two extras: the second is not consumed, so no split until whitespace.
    ("Hm.”’ Next", ["Hm.”’ Next"]),
    # Punctuation without following whitespace never splits (3.14, e.g.URL).
    ("Pi is 3.14 today.", ["Pi is 3.14 today."]),
    ("Yes!!! No", ["Yes!!! ", "No"]),
    # Trailing whitespace stays with the last sentence; no empty tail piece.
    ("End. ", ["End. "]),
    ("   ", ["   "]),
    # Unicode whitespace is NOT a split point (\\s in the Go regexp is ASCII).
    ("One. Two", ["One. Two"]),
    ("One.\nTwo", ["One.\n", "Two"]),
])
def test_split_sentences_matches_kepubify(text, expected):
    assert split_sentences(text) == expected
    assert "".join(split_sentences(text)) == text, "no character may be lost"


# ── content documents ───────────────────────────────────────────────────────

def _doc(body: str, head: str = "") -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title>'
        f'{head}</head><body>{body}</body></html>'
    ).encode()


_PARSER = etree.XMLParser(resolve_entities=False, no_network=True)


def _spans(out: bytes) -> list[tuple[str, str]]:
    root = etree.fromstring(out, _PARSER)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    return [(s.get("id"), s.text or "") for s in root.xpath("//x:span[@class='koboSpan']", namespaces=ns)]


def _text(out: bytes) -> str:
    root = etree.fromstring(out, _PARSER)
    return "".join(root.xpath("//*[local-name()='body']")[0].itertext())


def test_paragraph_numbering_and_segment_ids():
    out, n = transform_content(_doc("<p>One. Two.</p><p>Three.</p><div>Loose</div>"))
    assert n == 4
    assert _spans(out) == [
        ("kobo.1.1", "One. "), ("kobo.1.2", "Two."),
        ("kobo.2.1", "Three."),
        # A <div> is not a paragraph starter: it continues paragraph 2.
        ("kobo.2.2", "Loose"),
    ]


def test_an_empty_paragraph_burns_no_number():
    out, _ = transform_content(_doc("<p></p><p>A.</p><h2>Head</h2><p>B</p>"))
    assert [i for i, _ in _spans(out)] == ["kobo.1.1", "kobo.2.1", "kobo.3.1"]


def test_inline_markup_keeps_its_place_and_its_text():
    body = "<p>He said <em>no</em>. She <b>left</b>.</p>"
    out, _ = transform_content(_doc(body))
    assert _text(out) == "He said no. She left."
    ids = _spans(out)
    # "He said " | em:"no" | ". " | "She " | b:"left" | "."
    assert ids == [
        ("kobo.1.1", "He said "), ("kobo.1.2", "no"), ("kobo.1.3", ". "),
        ("kobo.1.4", "She "), ("kobo.1.5", "left"), ("kobo.1.6", "."),
    ]
    root = etree.fromstring(out)
    em = root.xpath("//*[local-name()='em']")[0]
    assert em[0].get("class") == "koboSpan", "the span is INSIDE the <em>, so the emphasis is kept"


def test_whitespace_between_blocks_is_bare_but_inside_p_it_is_wrapped():
    out, _ = transform_content(_doc("<div>\n  <p>A.</p>\n  <p>B.</p>\n</div>"))
    root = etree.fromstring(out)
    div = root.xpath("//*[local-name()='div' and not(@id)]")[0]
    assert div.text == "\n  ", "whitespace under a div stays text"
    assert [i for i, _ in _spans(out)] == ["kobo.1.1", "kobo.2.1"]
    # …but under a <p> even a whitespace-only run gets a span (kepubify parity).
    out, _ = transform_content(_doc("<p> </p><p>x</p>"))
    assert _spans(out)[0] == ("kobo.1.1", " ")


def test_img_is_its_own_paragraph_wrapped_in_a_span():
    out, _ = transform_content(_doc('<p>Before.</p><img src="a.jpg" alt=""/><p>After.</p>'))
    root = etree.fromstring(out)
    img = root.xpath("//*[local-name()='img']")[0]
    parent = img.getparent()
    assert parent.get("class") == "koboSpan" and parent.get("id") == "kobo.2.1"
    assert [i for i, _ in _spans(out)] == ["kobo.1.1", "kobo.2.1", "kobo.3.1"]


def test_pre_svg_script_keep_their_text_but_their_tails_count():
    body = ("<pre>code.  here</pre>tail one. tail two"
            '<svg xmlns="http://www.w3.org/2000/svg"><text>no. span</text></svg>'
            "<script>x = 1. y;</script>")
    out, n = transform_content(_doc(body))
    texts = [t for _, t in _spans(out)]
    assert texts == ["tail one. ", "tail two"]
    assert "code.  here" in out.decode() and "no. span" in out.decode()


def test_divs_and_style_are_added_once_and_idempotent():
    out, n1 = transform_content(_doc("<p>A.</p>"))
    root = etree.fromstring(out)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    body = root.xpath("//x:body", namespaces=ns)[0]
    assert [c.get("id") for c in body] == ["book-columns"]
    assert [c.get("id") for c in body[0]] == ["book-inner"]
    assert body[0][0][0].tag.endswith("}p")
    styles = root.xpath("//x:head/x:style[@class='kobostylehacks']", namespaces=ns)
    assert len(styles) == 1 and "book-inner" in styles[0].text
    # Run again over the output: no second wrapper, no second style, no new spans.
    again, n2 = transform_content(out)
    assert n2 == 0
    r2 = etree.fromstring(again)
    assert len(r2.xpath("//x:div[@id='book-inner']", namespaces=ns)) == 1
    assert len(r2.xpath("//x:style[@class='kobostylehacks']", namespaces=ns)) == 1
    assert _spans(again) == _spans(out)


def test_body_text_before_the_first_element_moves_into_book_inner():
    out, _ = transform_content(_doc("Bare text. <p>P.</p>"))
    assert _text(out) == "Bare text. P."
    assert [i for i, _ in _spans(out)] == ["kobo.0.1", "kobo.1.1"], (
        "text before any paragraph is paragraph 0, as in kepubify")


def test_named_entities_and_declaration_survive():
    data = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
        '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">\n'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head>'
        '<body><p>A&nbsp;b. C</p></body></html>'
    ).encode()
    out, n = transform_content(data)
    s = out.decode()
    assert s.startswith("<?xml version='1.0' encoding='utf-8'?>") or s.startswith('<?xml version="1.0" encoding="utf-8"?>')
    assert "DOCTYPE html PUBLIC" in s
    # With a DOCTYPE naming a DTD, lxml keeps the (unfetched) entity as an
    # opaque node and it is written back as it came: text before it and after
    # it are separate spans, the way kepubify's HTML parser sees it too.
    assert "&nbsp;" in s
    assert [t for _, t in _spans(out)] == ["A", "b. ", "C"]
    assert n == 3


def test_named_entity_without_a_doctype_is_resolved_not_fatal():
    """No DOCTYPE, no DTD: `&nbsp;` is a hard parse error. The chapter is
    re-read with the entity resolved to its character instead of being copied
    through span-less."""
    data = (b'<?xml version="1.0" encoding="utf-8"?>'
            b'<html xmlns="http://www.w3.org/1999/xhtml"><head/><body><p>A&nbsp;b. C</p></body></html>')
    out, n = transform_content(data)
    assert n == 2
    assert [t for _, t in _spans(out)] == ["A\u00a0b. ", "C"]


def test_a_document_without_a_body_is_refused_to_the_caller():
    with pytest.raises(ValueError):
        transform_content(b'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head/></html>')


# ── OPF ──────────────────────────────────────────────────────────────────────

_OPF = '''<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="id">x</dc:identifier>{meta}
  </metadata>
  <manifest>
    <item id="{cover_id}" href="cover.jpg" media-type="image/jpeg"{props}/>
    <item id="c1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="css" href="style.css" media-type="text/css"/>
  </manifest>
  <spine><itemref idref="c1"/></spine>
</package>'''


def _opf(cover_id="cover", meta="", props=""):
    return _OPF.format(cover_id=cover_id, meta=meta, props=props).encode()


def _props(out: bytes, item_id: str) -> str | None:
    root = etree.fromstring(out)
    it = root.xpath(f"//*[local-name()='item' and @id='{item_id}']")[0]
    return it.get("properties")


def test_opf_cover_image_property_from_id_meta_and_untouched_when_present():
    out, docs = transform_opf(_opf())
    assert _props(out, "cover") == "cover-image"
    assert docs == {"text/ch1.xhtml", "nav.xhtml"}

    out, _ = transform_opf(_opf(cover_id="img7", meta='<meta name="cover" content="img7"/>'))
    assert _props(out, "img7") == "cover-image"

    # Already declared (EPUB3): nothing added, nothing doubled.
    out, _ = transform_opf(_opf(props=' properties="cover-image"'))
    assert _props(out, "cover") == "cover-image"

    # Nothing to point at: no property invented.
    out, _ = transform_opf(_opf(cover_id="jacket"))
    assert _props(out, "jacket") is None

    # `cover` naming the cover PAGE, not the picture: the property is not for
    # an XHTML item (epubcheck OPF-012 — seen on one of 35 real books).
    page = _OPF.replace('<item id="{cover_id}" href="cover.jpg" media-type="image/jpeg"{props}/>',
                        '<item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>'
                        '<item id="img" href="cover.jpg" media-type="image/jpeg"/>')
    out, _ = transform_opf(page.format(cover_id="", meta="", props="").encode())
    assert _props(out, "cover") is None and _props(out, "img") is None


# ── the package ─────────────────────────────────────────────────────────────

def _epub(path: Path, extra: dict[str, bytes] | None = None) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(zipfile.ZipInfo("mimetype"), b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
                   '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("OEBPS/content.opf", _opf())
        z.writestr("OEBPS/cover.jpg", b"\xff\xd8jpeg")
        z.writestr("OEBPS/text/ch1.xhtml", _doc("<p>First. Second.</p>"))
        z.writestr("OEBPS/nav.xhtml", _doc('<nav epub:type="toc" xmlns:epub="http://www.idpf.org/2007/ops"><ol><li><a href="text/ch1.xhtml">One</a></li></ol></nav>'))
        z.writestr("OEBPS/style.css", b"p{margin:0}")
        z.writestr("__MACOSX/._junk", b"x")
        z.writestr("OEBPS/.DS_Store", b"x")
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return path


def test_convert_writes_a_valid_container_with_spans_and_without_junk(tmp_path):
    src = _epub(tmp_path / "Author - Title (Swedish).epub")
    dst = kepub_path_for(src)
    assert dst.name == "Author - Title (Swedish).kepub.epub"
    report = convert_epub_to_kepub(src, dst)
    assert report.documents == 2 and report.skipped == []
    assert report.spans == 3  # "First. ", "Second." and the nav's "One"
    with zipfile.ZipFile(dst) as z:
        names = z.namelist()
        assert names[0] == "mimetype"
        assert z.getinfo("mimetype").compress_type == zipfile.ZIP_STORED
        assert not any(n.startswith("__MACOSX") or n.endswith(".DS_Store") for n in names)
        assert z.read("OEBPS/style.css") == b"p{margin:0}", "non-documents are byte-identical"
        assert z.read("OEBPS/cover.jpg") == b"\xff\xd8jpeg"
        ch1 = z.read("OEBPS/text/ch1.xhtml")
        assert _spans(ch1) == [("kobo.1.1", "First. "), ("kobo.1.2", "Second.")]
        assert b'properties="cover-image"' in z.read("OEBPS/content.opf")
    assert not (tmp_path / "Author - Title (Swedish).kepub.epub.tmp").exists()


def test_a_broken_chapter_is_copied_through_and_reported(tmp_path):
    src = _epub(tmp_path / "b.epub", extra={"OEBPS/text/ch1.xhtml": b"<html><body><p>unclosed"})
    # zipfile keeps both entries; the last written wins on read, so the broken
    # bytes are what the converter sees for ch1.
    report = convert_epub_to_kepub(src, tmp_path / "b.kepub.epub")
    assert "OEBPS/text/ch1.xhtml" in report.skipped
    with zipfile.ZipFile(tmp_path / "b.kepub.epub") as z:
        assert z.read("OEBPS/text/ch1.xhtml") == b"<html><body><p>unclosed"


def test_kepub_path_for_is_idempotent_and_case_tolerant(tmp_path):
    assert kepub_path_for(Path("/x/A.epub")).name == "A.kepub.epub"
    assert kepub_path_for(Path("/x/A.EPUB")).name == "A.kepub.epub"
    assert kepub_path_for(Path("/x/A.kepub.epub")).name == "A.kepub.epub"
    assert kepub_path_for(Path("/x/A")).name == "A.kepub.epub"
