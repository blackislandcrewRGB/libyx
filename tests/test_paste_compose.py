"""Tests for `app.paste_compose` — a pasted article becoming an EPUB.

The shapes here are taken from a real measured paste (a browser selection of a
Substack article), not invented: the article's pictures sat inside
`figure > a > div > picture > (source, img)` with two icon `<button>`s after
them, 88% of the payload was inline `style=`, and there was no `lang` anywhere.
See `docs/PASTE_TO_CLIPPING_INVESTIGATION.md` §1.

Network is never touched: every test either leaves `fetch_pictures` off or uses
a `data:` URL, which is the picture path that needs no network by construction.
The one test that must prove the fetch is wired stubs `httpx` rather than
reaching a real host — a test suite that needs the internet is a test suite that
fails on a train.
"""
from __future__ import annotations

import io
import zipfile

import pytest

from app.paste_compose import (
    ComposeError,
    compose_bytes,
    resolve_pictures,
    sanitize_fragment,
)


def _png(width: int, height: int) -> bytes:
    """A real PNG of a given size, built without an image library.

    The size matters to these tests: `MIN_PICTURE_EDGE` drops anything under
    100px as furniture, so a 1x1 placeholder — the obvious thing to reach for —
    tests the furniture gate rather than the picture path.
    """
    import struct
    import zlib

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x7f\x7f\x7f" * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _data_url(width: int = 200, height: int = 150) -> str:
    import base64
    return "data:image/png;base64," + base64.b64encode(_png(width, height)).decode()


def _doc(data: bytes) -> str:
    return zipfile.ZipFile(io.BytesIO(data)).read("OEBPS/article.xhtml").decode("utf-8")


def _names(data: bytes) -> list[str]:
    return zipfile.ZipFile(io.BytesIO(data)).namelist()


# ── sanitising ───────────────────────────────────────────────────────────────

def test_a_picture_inside_picture_source_survives():
    """The trap that ate every picture on every modern site, and its fix.

    `<source>` is an HTML5 VOID element, but lxml's parser is of the HTML4 era
    and reads `<source srcset=…><img src=…>` — correct markup — as `<source>`
    CONTAINING the `<img>`. While `source` was dropped with its contents, the
    picture went with it and did not even leave a marker.

    This is the exact shape the measured article used, and `<picture>` is what
    every responsive site emits, so the population this protects is "most of
    them".
    """
    html = ('<figure><a href="#"><div>'
            '<picture><source srcset="a.png 1x"><img src="https://x.test/a.png"></picture>'
            '</div></a></figure>')
    root = sanitize_fragment(html)
    assert len(list(root.iter("img"))) == 1, "the picture was swallowed by <source>"
    assert list(root.iter("img"))[0].get("src") == "https://x.test/a.png"
    assert not list(root.iter("source")), "the <source> itself should be gone"


def test_the_websites_furniture_is_dropped_but_its_words_are_not():
    """Buttons and icon SVGs go; an unknown tag is unwrapped, never deleted.

    The asymmetry is the point, and it is the same one `epub_merge`'s title-page
    guards are built on: a stray unwrapped `<span>` is invisible, a deleted
    sentence is not.
    """
    html = ('<div><section><span>Real words.</span></section>'
            '<button><svg><path d="M0 0"/></svg></button>'
            '<script>alert(1)</script></div>')
    root = sanitize_fragment(html)
    text = " ".join(t.strip() for t in root.itertext() if t.strip())
    assert "Real words." in text
    assert not list(root.iter("button")) and not list(root.iter("svg"))
    assert not list(root.iter("script"))


def test_inline_styling_is_stripped():
    """88% of the measured paste was `style=`. None of it may be stored."""
    html = '<p style="color: rgb(1,2,3); --tw-rotate: 0" class="x y z">Text</p>'
    root = sanitize_fragment(html)
    para = list(root.iter("p"))[0]
    assert dict(para.attrib) == {}
    assert (para.text or "").strip() == "Text"


def test_a_link_keeps_its_href_and_nothing_else():
    root = sanitize_fragment('<p><a href="https://x.test" target="_blank" '
                             'rel="noopener" data-track="1">go</a></p>')
    link = list(root.iter("a"))[0]
    assert dict(link.attrib) == {"href": "https://x.test"}


def test_text_left_loose_by_an_unwrap_gets_a_paragraph():
    """A bare text node is not a block, and everything downstream counts blocks.

    Unwrapping a `<div>` routinely leaves its sentence parentless; without this
    the reading view cannot make it editable and `chapter_status` cannot count
    it.
    """
    root = sanitize_fragment("<div>Loose sentence.</div><p>In a block.</p>")
    texts = [" ".join(t.strip() for t in p.itertext() if t.strip())
             for p in root.iter("p")]
    assert "Loose sentence." in texts
    assert "In a block." in texts


def test_an_empty_paste_is_refused_in_words_a_reader_understands():
    with pytest.raises(ComposeError):
        sanitize_fragment("   ")
    with pytest.raises(ComposeError):
        compose_bytes("<div><button>Share</button></div>", fetch_pictures=False)


# ── pictures ─────────────────────────────────────────────────────────────────

def test_a_data_url_picture_is_stored_without_any_network():
    """The local picture path: a pasted screenshot already carries its bytes."""
    data, report = compose_bytes(
        f'<p>Text</p><figure><img src="{_data_url()}"></figure>', fetch_pictures=False)
    assert report.pictures == 1 and report.pictures_missing == 0
    assert any(n.startswith("OEBPS/images/") for n in _names(data))
    assert 'src="images/img001.png"' in _doc(data)


def test_a_remote_picture_left_unfetched_becomes_a_visible_marker():
    """Never a silent loss — the failure mode the whole feature argues against."""
    data, report = compose_bytes(
        '<p>Text</p><img src="https://x.test/a.png" alt="A chart">',
        fetch_pictures=False)
    assert report.pictures == 0 and report.pictures_missing == 1
    document = _doc(data)
    assert "libyx-missing-picture" in document
    assert "A chart" in document, "the alt text says WHICH picture is missing"
    assert "<img" not in document, "a broken picture must not reach the reader"
    assert report.warnings and "switched off" in report.warnings[0]


def test_an_unreachable_scheme_is_a_marker_even_when_fetching_is_on():
    """`blob:` and a relative path point at nothing this process can reach."""
    _data, report = compose_bytes('<p>t</p><img src="blob:1234">', fetch_pictures=True)
    assert report.pictures == 0 and report.pictures_missing == 1


def test_the_media_type_comes_from_the_response_not_the_address(monkeypatch):
    """Measured: all four addresses ended `.png` and two answered with JPEG.

    The CDN serves `f_auto`, so trusting the path mislabels half the pictures —
    and a browser refuses a data URL whose declared type is wrong.
    """
    import app.paste_compose as pc

    monkeypatch.setattr(pc, "_fetch", lambda url: (b"\xff\xd8\xff\x00body", "image/jpeg"))
    data, report = compose_bytes('<p>t</p><img src="https://x.test/photo.png">',
                                 fetch_pictures=True)
    assert report.pictures == 1 and report.pictures_missing == 0
    assert 'src="images/img001.jpg"' in _doc(data)
    opf = zipfile.ZipFile(io.BytesIO(data)).read("OEBPS/content.opf").decode()
    assert 'media-type="image/jpeg"' in opf


def test_the_same_picture_twice_is_stored_once():
    same = _data_url()
    data, report = compose_bytes(
        f'<p>t</p><img src="{same}"><p>u</p><img src="{same}">',
        fetch_pictures=False)
    assert report.pictures == 1
    assert len([n for n in _names(data) if n.startswith("OEBPS/images/")]) == 1
    assert _doc(data).count('src="images/img001.png"') == 2


def test_fetching_off_makes_no_call_at_all(monkeypatch):
    """The switch has to be the thing that decides, not a happy accident."""
    import app.paste_compose as pc

    def _boom(url):  # pragma: no cover — the point is that it never runs
        raise AssertionError(f"the network was touched for {url}")

    monkeypatch.setattr(pc, "_fetch", _boom)
    compose_bytes('<p>t</p><img src="https://x.test/a.png">', fetch_pictures=False)


# ── the EPUB it writes ───────────────────────────────────────────────────────

def test_the_composed_epub_is_one_the_pile_accepts():
    """The door is `inspect_epub`, the same one a dropped file goes through."""
    from app.epub_merge import inspect_epub

    data, _report = compose_bytes("<h1>An Article</h1><p>Body text here.</p>",
                                  fetch_pictures=False)
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "composed.epub"
        path.write_bytes(data)
        info = inspect_epub(path)
    assert info.title == "An Article"
    assert info.words > 0
    assert info.dropped == [] and info.warnings == []


def test_the_document_href_is_a_real_zip_entry():
    """The reading view resolves a picture's `src` against this path.

    Same invariant `test_sidecar_compare` pins for a registered book: an OPF that
    sits in a subfolder makes the manifest href a non-entry, and pictures vanish.
    """
    from app.epub import _opf_base_dir, _read_spine_documents
    import tempfile
    from pathlib import Path

    data, _r = compose_bytes("<h1>T</h1><p>Body.</p>", fetch_pictures=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "composed.epub"
        path.write_bytes(data)
        with zipfile.ZipFile(path) as z:  # an open zip keeps Windows from removing tmp
            entries = set(z.namelist())
        base = _opf_base_dir(str(path))
        docs, _lm, _toc, _fx = _read_spine_documents(path)
        for _cid, name, _content in docs:
            assert base + name in entries


def test_the_mimetype_entry_is_first_and_stored():
    """Or a strict reader rejects the file before opening anything else."""
    data, _r = compose_bytes("<p>Body.</p>", fetch_pictures=False)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        first = z.infolist()[0]
    assert first.filename == "mimetype"
    assert first.compress_type == zipfile.ZIP_STORED


def test_a_given_title_beats_the_guess_and_the_guess_beats_nothing():
    data, report = compose_bytes("<h2>Guessed</h2><p>Body.</p>",
                                 title="Chosen", fetch_pictures=False)
    assert report.title == "Chosen"
    assert "<dc:title>Chosen</dc:title>" in \
        zipfile.ZipFile(io.BytesIO(data)).read("OEBPS/content.opf").decode()

    _d2, report2 = compose_bytes("<h2>Guessed</h2><p>Body.</p>", fetch_pictures=False)
    assert report2.title == "Guessed"

    _d3, report3 = compose_bytes("<p>Just a sentence. And another.</p>",
                                 fetch_pictures=False)
    assert report3.title == "Just a sentence."


def test_the_source_url_is_recorded_when_it_is_known():
    data, _r = compose_bytes("<p>Body.</p>", source_url="https://x.test/a",
                             fetch_pictures=False)
    opf = zipfile.ZipFile(io.BytesIO(data)).read("OEBPS/content.opf").decode()
    assert "<dc:source>https://x.test/a</dc:source>" in opf


# ── the furniture gate ───────────────────────────────────────────────────────

def test_pixel_size_reads_every_format_it_claims_to():
    """No image library is involved, so the header walk is the whole contract."""
    from app.paste_compose import pixel_size

    assert pixel_size(_png(200, 150)) == (200, 150)
    assert pixel_size(b"GIF89a" + __import__("struct").pack("<HH", 64, 32)) == (64, 32)
    # A JPEG's size lives behind a marker walk, not at a fixed offset.
    import struct
    jpeg = (b"\xff\xd8\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
            + b"\xff\xc0" + struct.pack(">H", 17) + b"\x08"
            + struct.pack(">HH", 480, 640) + b"\x03" + b"\x00" * 9)
    assert pixel_size(jpeg) == (640, 480)


def test_an_avatar_is_dropped_and_an_illustration_is_kept():
    """Measured on the article this was built against: the body carried an
    author avatar at 40x40 and then nothing until 959x476, a 24x gap."""
    data, report = compose_bytes(
        f'<p>Words.</p><img src="{_data_url(40, 40)}">'
        f'<figure><img src="{_data_url(1280, 720)}"></figure>',
        fetch_pictures=False)
    assert report.pictures == 1, "the illustration should be the one that stays"
    assert report.pictures_missing == 0, "an icon is not a MISSING picture"
    document = _doc(data)
    assert "libyx-missing-picture" not in document, \
        "an icon that was never content must not leave a marker"
    assert document.count("<img") == 1


def test_a_picture_whose_header_is_unfamiliar_is_kept():
    """An unknown size is never a reason to throw a picture away."""
    from app.paste_compose import _is_furniture

    assert _is_furniture(b"not an image at all", "image/jpeg") is False


def test_an_svg_is_never_judged_on_its_size():
    """It has no pixel size to read, and a vector chart is a small file."""
    from app.paste_compose import _is_furniture

    assert _is_furniture(b"<svg xmlns='http://www.w3.org/2000/svg'/>",
                         "image/svg+xml") is False
