"""Turn a pasted article into a one-document EPUB the pile can hold.

The user selects an article in a browser, copies it, and pastes it into Collect.
What arrives is the clipboard's `text/html` flavour, and this module turns that
into an EPUB byte-for-byte equivalent to one the user had converted themselves —
so `app.clippings` stores it, `app.epub_merge` binds it, and nothing downstream
learns it was ever a paste. Same placement as the PDF conversion and the merge:
everything happens at the DOOR.

**Three facts, all measured on a real pasted article** (the analysis is in
`docs/PASTE_TO_CLIPPING_INVESTIGATION.md` §1):

1. **The clipboard carries no pictures.** Six pasteboard types on the specimen,
   not one of them an image; the four pictures in the article were four `<img>`
   tags pointing at a CDN. Bringing a picture along therefore means requesting
   it, which is why `fetch_pictures` exists and why `PRIVACY.md` had to say so.
2. **88% of the payload is styling.** 289 103 of 328 407 characters were inline
   `style=` attributes. Sanitising is not a safety afterthought here — it is the
   bulk of the work, and without it a 10 KB article is stored as 328 KB.
3. **A copy brings the page's furniture with it.** The specimen carried 13
   `<svg>`, 13 `<button>` and 31 `<div>` — share buttons and icons that are part
   of the website, not the article. Every `<figure>` in it was shaped
   `figure > a > div > picture > (source, img)` followed by two icon buttons.

**The tag rules are asymmetric on purpose**, the same way `epub_merge`'s
title-page guards are: an unknown tag is UNWRAPPED (its text survives) rather
than dropped, because a stray `<span>`'s worth of markup is invisible while a
silently deleted sentence is not. Only a small, named set — the furniture above —
is removed with its contents.
"""
from __future__ import annotations

import logging
import posixpath
import re
import struct
import uuid
import zipfile
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlparse

from lxml import html as lxml_html
from lxml import etree

logger = logging.getLogger(__name__)

OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"
XHTML_MEDIA = "application/xhtml+xml"
NCX_MEDIA = "application/x-dtbncx+xml"

DOC_NAME = "article.xhtml"
IMAGE_DIR = "images"

# Kept, with the attributes named in `ATTRS_KEPT` and no others.
ALLOWED_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6",
    "em", "strong", "i", "b", "u", "s", "sub", "sup", "small",
    "a", "br", "hr", "img", "figure", "figcaption",
    "ul", "ol", "li", "blockquote", "pre", "code",
    "table", "thead", "tbody", "tfoot", "tr", "td", "th", "caption",
})

# Removed WITH their contents — the only place this module deletes anything the
# user might have meant to keep, so the set is short and every member is
# website furniture rather than article text (`svg` and `button` because a
# copied article brings the site's icon set and its share buttons along).
#
# **`source` and `track` are deliberately NOT here, and that is a measured
# correction rather than an oversight.** They are HTML5 void elements, but
# lxml's parser is of the HTML4 era and does not know it — so it reads
# `<source srcset="…"><img src="…">`, which is correct markup, as `<source>`
# CONTAINING the `<img>`. Dropping the subtree therefore took the picture with
# it, and every picture on every site that uses `<picture>` (which is most of
# them) vanished without even leaving a marker. They are unwrapped instead: the
# element and its attributes go, the `<img>` inside survives.
#
# The distinction was measured over this whole set, not guessed. `area` and
# `input` are HTML4 voids, which the parser does know, so they are safe here;
# `button` and `form` swallow a following sibling only when left unclosed, which
# a browser does too, so dropping them matches what the user actually saw.
DROP_WITH_CONTENTS = frozenset({
    "script", "style", "noscript", "template", "head", "title",
    "svg", "math", "canvas", "video", "audio", "object", "embed", "iframe",
    "form", "input", "select", "option", "textarea", "button", "label",
    "map", "area",
})

ATTRS_KEPT: dict[str, frozenset[str]] = {
    "a": frozenset({"href"}),
    "img": frozenset({"src", "alt"}),
    "td": frozenset({"colspan", "rowspan"}),
    "th": frozenset({"colspan", "rowspan"}),
}

# An element that ends up holding nothing is dropped, unless it IS the content.
_EMPTY_KEEP = frozenset({"img", "br", "hr", "td", "th"})
_BLOCK_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "blockquote",
    "pre", "table", "figure", "hr",
})
_HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")

# Mirrors the reading view's own ceilings (`src-tauri/src/lib.rs`
# `read_chapter_images`): a picture the composer stores but the reader refuses
# to display would be a picture that exists and cannot be seen.
MAX_ONE_IMAGE = 4 * 1024 * 1024
MAX_ALL_IMAGES = 32 * 1024 * 1024
FETCH_TIMEOUT_S = 20.0

# The media types a picture may have. Taken from the RESPONSE, never from the
# URL: the measured article's four pictures were served through a CDN with
# `f_auto`, so all four addresses ended `.png` while two of them answered with
# JPEG. Trusting the path would mislabel half of them, and a browser refuses an
# image whose declared type is wrong.
_MEDIA_EXT = {
    "image/jpeg": ".jpg", "image/png": ".png", "image/gif": ".gif",
    "image/svg+xml": ".svg", "image/webp": ".webp", "image/bmp": ".bmp",
    "image/tiff": ".tif", "image/avif": ".avif",
}


# A picture smaller than this in EITHER direction is furniture — an avatar, a
# share icon, a tracking pixel — not an illustration, and it is dropped rather
# than stored.
#
# **Not a tuned threshold: a floor across a 24× gap.** Measured on the article
# this was built against, whose body carried five pictures: an author avatar at
# **40×40**, and then nothing until **959×476**. Anything between 41 and 958
# would behave identically on that page, so the number is not sitting on a
# boundary where a small change flips a verdict.
#
# The obvious alternative — "keep only what is inside a `<figure>`" — was
# measured and is WORSE: it is right about the avatar and wrong about an
# embedded picture that sat in a plain `<div>` and is real content.
MIN_PICTURE_EDGE = 100


class ComposeError(Exception):
    """The paste cannot become an article — a refusal written for a reader."""


@dataclass(frozen=True)
class ComposeReport:
    """What the paste became, and what it cost."""

    title: str
    language: str
    words: int
    pictures: int = 0
    # Pictures that could not be brought along. Each left a marker in the text
    # rather than vanishing — a silent loss is the failure mode this whole
    # feature is one long argument against.
    pictures_missing: int = 0
    fetched: bool = False
    warnings: list[str] = field(default_factory=list)


# ── sanitising ───────────────────────────────────────────────────────────────

def sanitize_fragment(source: str) -> lxml_html.HtmlElement:
    """Parse pasted HTML and return a `<body>` holding only allowed markup.

    Unknown tags are unwrapped rather than dropped (see the module docstring);
    only `DROP_WITH_CONTENTS` takes its subtree with it.
    """
    text = (source or "").strip()
    if not text:
        raise ComposeError("There was nothing to paste.")
    try:
        root = lxml_html.fragment_fromstring(text, create_parent="body")
    except (etree.ParserError, etree.XMLSyntaxError) as exc:
        raise ComposeError("That paste could not be read as text.") from exc

    for el in list(root.iter()):
        if el is root or el.getparent() is None:
            continue
        tag = el.tag
        if not isinstance(tag, str):        # comments, processing instructions
            el.drop_tree()
            continue
        tag = tag.lower()
        if tag in DROP_WITH_CONTENTS:
            el.drop_tree()
            continue
        if tag not in ALLOWED_TAGS:
            el.drop_tag()                   # keeps the text and the children
            continue
        el.tag = tag
        keep = ATTRS_KEPT.get(tag, frozenset())
        for name in list(el.attrib):
            if name.lower() not in keep:
                del el.attrib[name]

    _drop_empties(root)
    _wrap_loose_text(root)
    return root


def _drop_empties(root: lxml_html.HtmlElement) -> None:
    """Remove elements left holding nothing once the furniture went.

    Bottom-up, because emptying a `<button>`'s parent `<div>` is what makes the
    div empty — one pass top-down would keep every wrapper whose only child was
    dropped later in the same pass.
    """
    for el in reversed(list(root.iter())):
        if el is root or el.getparent() is None:
            continue
        tag = el.tag if isinstance(el.tag, str) else ""
        if tag in _EMPTY_KEEP or len(el):
            continue
        if (el.text or "").strip():
            continue
        el.drop_tag()                       # keeps any tail text it carried


def _wrap_loose_text(root: lxml_html.HtmlElement) -> None:
    """Give text sitting directly in the body a paragraph to live in.

    Unwrapping a `<div>` routinely leaves its sentence as a bare text node, and
    a bare text node is not a block — `app.chapter_status` counts blocks, the
    reading view makes blocks editable, and a paragraph outside one is a
    paragraph nothing downstream can address.
    """
    # Collect first: the tree is rewritten as we go and index-based insertion
    # into a list being mutated is how off-by-one bugs are born.
    pending: list = []
    if (root.text or "").strip():
        pending.append(root.text)
        root.text = None
    for child in list(root):
        tag = child.tag if isinstance(child.tag, str) else ""
        tail = child.tail
        if tag in _BLOCK_TAGS:
            if pending:
                _emit(root, pending, child)
                pending = []
            if (tail or "").strip():
                child.tail = None
                pending.append(tail)
            continue
        child.tail = None
        pending.append(child)
        if (tail or "").strip():
            pending.append(tail)
    if pending:
        _emit(root, pending, None)


def _emit(root: lxml_html.HtmlElement, nodes: list, before) -> None:
    """Wrap `nodes` (text and inline elements) in a `<p>` placed before `before`."""
    if not any((n.strip() if isinstance(n, str) else True) for n in nodes):
        return
    para = etree.Element("p")
    for node in nodes:
        if isinstance(node, str):
            if len(para):
                last = para[-1]
                last.tail = (last.tail or "") + node
            else:
                para.text = (para.text or "") + node
        else:
            para.append(node)
    if before is None:
        root.append(para)
    else:
        before.addprevious(para)


# ── pictures ─────────────────────────────────────────────────────────────────

def _decode_data_url(src: str) -> tuple[bytes, str] | None:
    """Bytes and media type out of a `data:` URL, or None if it is not one.

    This is the picture path that needs no network at all — a pasted screenshot
    and an inline chart arrive already carrying their bytes.
    """
    if not src.lower().startswith("data:"):
        return None
    header, _, payload = src[5:].partition(",")
    if not payload:
        return None
    media = (header.split(";")[0] or "image/png").strip().lower()
    try:
        if "base64" in header.lower():
            import base64
            return base64.b64decode(payload, validate=False), media
        return unquote(payload).encode("utf-8"), media
    except (ValueError, UnicodeEncodeError):
        return None


def _fetch(url: str) -> tuple[bytes, str] | None:
    """One picture over the network, or None with the reason logged.

    Never raises: a picture that will not come is a marker in the text, never a
    refused article. `PRIVACY.md` describes exactly this call.
    """
    import httpx

    try:
        with httpx.Client(timeout=FETCH_TIMEOUT_S, follow_redirects=True) as client:
            with client.stream("GET", url) as response:
                if response.status_code != 200:
                    logger.info("paste: picture %s answered %s",
                                url[:80], response.status_code)
                    return None
                media = (response.headers.get("content-type") or "")
                media = media.split(";")[0].strip().lower()
                if not media.startswith("image/"):
                    logger.info("paste: %s is not a picture (%s)", url[:80], media)
                    return None
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_ONE_IMAGE:
                        logger.info("paste: picture %s is over the ceiling", url[:80])
                        return None
                return bytes(body), media
    except Exception as exc:                # noqa: BLE001 — never sink an article
        logger.info("paste: picture %s could not be fetched: %s", url[:80], exc)
        return None


def pixel_size(data: bytes) -> tuple[int, int] | None:
    """A picture's dimensions, straight out of its file header.

    Written by hand rather than with an image library, and that is a dependency
    decision rather than a preference. The original reason was an asymmetry:
    Pillow arrived in the FROZEN app with the PDF pipeline, through the system
    interpreter `build_app.sh` builds against, while being in neither
    `pyproject.toml` nor the venv — so a module importing it would pass every
    test and then be the only thing in the pile that behaved differently once
    built. **D-669 stopped shipping it** (`"PIL"` in `libyx-sidecar.spec`'s
    excludes), so the asymmetry is gone and an import would now fail in both
    places. The decision stands on what is left of it: four formats, a few
    dozen bytes each, and no import at all.

    Returns None when the header is unfamiliar or truncated — an unknown size is
    never a reason to throw a picture away.
    """
    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
            width, height = struct.unpack(">II", data[16:24])
            return int(width), int(height)
        if data[:3] == b"\xff\xd8\xff":                  # JPEG: walk the markers
            i = 2
            while i + 9 < len(data):
                if data[i] != 0xFF:
                    i += 1
                    continue
                marker = data[i + 1]
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                length = struct.unpack(">H", data[i + 2:i + 4])[0]
                # SOF0..SOF15, minus the ones that are not start-of-frame at all.
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    height, width = struct.unpack(">HH", data[i + 5:i + 9])
                    return int(width), int(height)
                i += 2 + length
            return None
        if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
            width, height = struct.unpack("<HH", data[6:10])
            return int(width), int(height)
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
            kind = data[12:16]
            if kind == b"VP8X":
                return (int.from_bytes(data[24:27], "little") + 1,
                        int.from_bytes(data[27:30], "little") + 1)
            if kind == b"VP8 ":
                width, height = struct.unpack("<HH", data[26:30])
                return int(width) & 0x3FFF, int(height) & 0x3FFF
            if kind == b"VP8L":
                bits = int.from_bytes(data[21:25], "little")
                return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    except (struct.error, IndexError):
        return None
    return None


def _is_furniture(data: bytes, media: str) -> bool:
    """Is this an icon rather than an illustration?

    SVG is never judged: it has no pixel size to read, and a vector chart is
    exactly the kind of small file this would otherwise throw away.
    """
    if media == "image/svg+xml":
        return False
    size = pixel_size(data)
    if size is None:
        return False
    return min(size) < MIN_PICTURE_EDGE


def _marker_for(img) -> None:
    """Replace an `<img>` that cannot be shown with something the reader sees.

    A picture that quietly disappears leaves a text that reads as though it was
    never illustrated. A marker says what happened and where, so it can be put
    back by hand.
    """
    alt = (img.get("alt") or "").strip()
    para = etree.Element("p")
    para.set("class", "libyx-missing-picture")
    para.text = f"[Picture not included: {alt}]" if alt else "[Picture not included]"
    para.tail = img.tail
    parent = img.getparent()
    if parent is None:
        return
    parent.replace(img, para)


def resolve_pictures(root, *, fetch: bool) -> tuple[list[tuple[str, bytes, str]], int, int]:
    """Turn every `<img>` into a stored file, a marker, or nothing.

    Returns `(stored, missing, dropped)` where `stored` is
    `[(name, bytes, media), …]` relative to the OPF folder. `fetch` decides only
    the remote case: a `data:` picture is already bytes and is kept either way.

    The three outcomes are three different facts, which is why they are counted
    apart. **Stored**: it is in the book. **Missing**: it should have been and
    is not, so the reader gets a marker saying so. **Dropped**: it was never
    content — an avatar, an icon — and there is nothing to tell anyone about.
    """
    stored: list[tuple[str, bytes, str]] = []
    seen: dict[str, str] = {}
    missing = 0
    dropped = 0
    budget = MAX_ALL_IMAGES
    for img in list(root.iter("img")):
        if img.getparent() is None:
            continue
        src = (img.get("src") or "").strip()
        if not src:
            _marker_for(img)
            missing += 1
            continue
        if src in seen:                     # the same picture twice costs once
            img.set("src", seen[src])
            continue

        got = _decode_data_url(src)
        if got is None:
            scheme = urlparse(src).scheme.lower()
            if scheme in ("http", "https") and fetch:
                got = _fetch(src)
            elif scheme in ("http", "https"):
                got = None                  # fetching is off; it stays a marker
            else:
                got = None                  # relative, blob:, cid: — unreachable
        if got is None or not got[0] or len(got[0]) > MAX_ONE_IMAGE or len(got[0]) > budget:
            _marker_for(img)
            missing += 1
            continue

        data, media = got
        # An avatar or a share icon is not an illustration. Removed outright
        # rather than marked: a marker exists to say "something is missing
        # here", and nothing is missing where the site drew its own furniture.
        if _is_furniture(data, media):
            parent = img.getparent()
            if parent is not None:
                parent.remove(img)
            dropped += 1
            continue
        name = f"{IMAGE_DIR}/img{len(stored) + 1:03d}{_MEDIA_EXT.get(media, '.jpg')}"
        stored.append((name, data, media))
        budget -= len(data)
        seen[src] = name
        img.set("src", name)
        if not (img.get("alt") or "").strip():
            img.attrib.pop("alt", None)
    return stored, missing, dropped


# ── composing ────────────────────────────────────────────────────────────────

def _text_of(root) -> str:
    return " ".join(t.strip() for t in root.itertext() if t and t.strip())


def _guess_title(root) -> str:
    """The article's own name, if it pasted one.

    A heading first; failing that the opening sentence, trimmed. Never the first
    LINE unconditionally — a copied article routinely opens with a byline, and a
    clipping wearing its author's name as a chapter title is the fault D-478
    already met from the other direction.
    """
    for tag in _HEADING_TAGS:
        for el in root.iter(tag):
            text = " ".join(t.strip() for t in el.itertext() if t and t.strip())
            if text:
                return text[:120].strip()
    for el in root.iter("p"):
        text = " ".join(t.strip() for t in el.itertext() if t and t.strip())
        if text:
            sentence = re.split(r"(?<=[.!?])\s", text)[0]
            return (sentence if len(sentence) <= 80 else text[:80]).strip()
    return ""


def _serialise_body(root) -> str:
    return "".join(
        etree.tostring(child, encoding="unicode", method="xml")
        for child in root
    ).strip()


def compose_epub(
    source_html: str,
    output_path: str | Path,
    *,
    title: str = "",
    language: str = "",
    author: str = "",
    source_url: str = "",
    fetch_pictures: bool = True,
) -> ComposeReport:
    """Write a pasted article to `output_path` as a one-document EPUB.

    Written at the ZIP level for the same reason `epub_merge` is: `epub_safe_write`
    strips `<head>` children as it writes, and there is no reason to write markup
    only to repair it afterwards.
    """
    root = sanitize_fragment(source_html)
    pictures, missing, dropped = resolve_pictures(root, fetch=fetch_pictures)

    body = _serialise_body(root)
    if not body:
        raise ComposeError("That paste held no text.")
    text = _text_of(root)
    words = len(text.split())
    if not words and not pictures:
        raise ComposeError("That paste held no text.")

    name = (title or _guess_title(root) or "Pasted article").strip()
    # A caller that knows the language says so (a fetch reads the page's own).
    # One that does not used to get "en" — every paste in the pile was recorded
    # as English whatever it was, which made the language useless for the one
    # question the pile now asks of it: is this already in the target language?
    if not (language or "").strip():
        from app.language_check import detect_language
        language = detect_language(text) or "en"
    lang = language.strip() or "en"
    warnings: list[str] = []
    if missing:
        warnings.append(
            f"{missing} picture(s) could not be included" +
            ("" if fetch_pictures else " because fetching pictures is switched off"))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    uid = f"urn:uuid:{uuid.uuid4()}"

    document = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        f'xml:lang="{escape(lang, quote=True)}" lang="{escape(lang, quote=True)}">'
        f'<head><meta charset="utf-8"/><title>{escape(name)}</title></head>'
        f'<body>{body}</body></html>'
    )

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        # Stored and first, or a strict reader rejects the file unopened.
        zout.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
        zout.writestr("META-INF/container.xml",
                      '<?xml version="1.0" encoding="UTF-8"?>'
                      f'<container version="1.0" xmlns="{CONTAINER_NS}">'
                      '<rootfiles><rootfile full-path="OEBPS/content.opf" '
                      'media-type="application/oebps-package+xml"/>'
                      '</rootfiles></container>')
        zout.writestr(f"OEBPS/{DOC_NAME}", document)
        for picture_name, data, _media in pictures:
            zout.writestr(f"OEBPS/{picture_name}", data)

        items = "".join(
            f'<item id="img{n}" href="{escape(pname, quote=True)}" '
            f'media-type="{escape(media, quote=True)}"/>'
            for n, (pname, _d, media) in enumerate(pictures, start=1))
        creator = (f'<dc:creator>{escape(author)}</dc:creator>' if author.strip() else "")
        origin = (f'<dc:source>{escape(source_url)}</dc:source>'
                  if source_url.strip() else "")
        zout.writestr("OEBPS/content.opf",
                      '<?xml version="1.0" encoding="UTF-8"?>'
                      f'<package version="3.0" xmlns="{OPF_NS}" '
                      'unique-identifier="bookid">'
                      f'<metadata xmlns:dc="{DC_NS}">'
                      f'<dc:identifier id="bookid">{uid}</dc:identifier>'
                      f'<dc:title>{escape(name)}</dc:title>'
                      f'<dc:language>{escape(lang)}</dc:language>'
                      f'{creator}{origin}'
                      '<meta property="dcterms:modified">'
                      '1970-01-01T00:00:00Z</meta>'
                      '<meta name="libyx:source-format" content="paste"/>'
                      '</metadata><manifest>'
                      '<item id="nav" href="nav.xhtml" '
                      f'media-type="{XHTML_MEDIA}" properties="nav"/>'
                      f'<item id="ncx" href="toc.ncx" media-type="{NCX_MEDIA}"/>'
                      f'<item id="article" href="{DOC_NAME}" '
                      f'media-type="{XHTML_MEDIA}"/>'
                      f'{items}</manifest>'
                      '<spine toc="ncx"><itemref idref="article"/></spine>'
                      '</package>')
        zout.writestr("OEBPS/nav.xhtml",
                      '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE html>'
                      '<html xmlns="http://www.w3.org/1999/xhtml" '
                      'xmlns:epub="http://www.idpf.org/2007/ops">'
                      f'<head><title>{escape(name)}</title></head><body>'
                      f'<nav epub:type="toc" id="toc"><ol><li>'
                      f'<a href="{DOC_NAME}">{escape(name)}</a>'
                      '</li></ol></nav></body></html>')
        zout.writestr("OEBPS/toc.ncx",
                      '<?xml version="1.0" encoding="UTF-8"?>'
                      '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" '
                      'version="2005-1"><head>'
                      f'<meta name="dtb:uid" content="{uid}"/></head>'
                      f'<docTitle><text>{escape(name)}</text></docTitle>'
                      '<navMap><navPoint id="np1" playOrder="1"><navLabel>'
                      f'<text>{escape(name)}</text></navLabel>'
                      f'<content src="{DOC_NAME}"/></navPoint></navMap></ncx>')

    tmp.replace(out)
    logger.info("paste: composed %s — %d words, %d picture(s), %d missing, "
                "%d icon(s) dropped", out.name, words, len(pictures), missing, dropped)
    return ComposeReport(title=name, language=lang, words=words,
                         pictures=len(pictures), pictures_missing=missing,
                         fetched=fetch_pictures, warnings=warnings)


def compose_bytes(source_html: str, **kwargs) -> tuple[bytes, ComposeReport]:
    """`compose_epub` into memory — what `app.clippings` wants.

    An article is tens of kilobytes; spooling it through a temp file only to read
    it straight back would buy nothing.
    """
    import tempfile

    with tempfile.TemporaryDirectory(prefix="libyx-paste-") as tmpdir:
        target = Path(tmpdir) / "composed.epub"
        report = compose_epub(source_html, target, **kwargs)
        return target.read_bytes(), report


__all__ = [
    "ComposeError", "ComposeReport", "compose_bytes", "compose_epub",
    "resolve_pictures", "sanitize_fragment",
]
