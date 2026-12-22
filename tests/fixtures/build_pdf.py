"""Build minimal PDF files for tests, byte by byte.

Why this exists: the PDF classifier's whole job is to tell apart files that
differ in ways no PDF *writer* library exposes as a knob — a page whose text
sits inside a Form XObject, a page that is nothing but an image, a font that
declines to say which characters it draws. Generating those with a high-level
writer means fighting it; writing the objects directly is shorter and says
exactly what the fixture is testing.

The structure is the smallest thing pdfminer will parse: catalog → pages →
page(s), each page carrying a content stream and, when asked for, a Form
XObject or an Image XObject in its resources. Base-14 Helvetica is referenced
rather than embedded, so no font file is needed for the healthy cases.

`build_pdf` covers the shapes the corpus showed:
  - normal text pages                        (digital)
  - image-only pages                         (scanned)
  - one repeated line over image pages       (the watermark liar)
  - text nested in a Form XObject            (the recursion regression)
"""

from __future__ import annotations

# A 1x1 black PNG-ish raw image: 1 sample, 8 bpc, DeviceGray. Uncompressed so
# the fixture needs no filter support.
_IMAGE_BYTES = b"\x00"


def jpeg_bytes(channels: int = 3, width: int = 8, height: int = 8) -> bytes:
    """A JPEG carrying a real frame header and nothing else.

    Enough, and deliberately no more: the extractor never decodes a JPEG — it
    lifts the bytes out of the PDF unchanged — so what a fixture has to get
    right is the frame header, which is where the channel count lives. Four
    channels means CMYK, the case that must be refused.
    """
    # SOF0: precision, height, width, component count, then 3 bytes per
    # component (id, sampling factors, quantisation table).
    frame = (b"\x08" + height.to_bytes(2, "big") + width.to_bytes(2, "big")
             + bytes([channels]))
    for component in range(1, channels + 1):
        frame += bytes([component, 0x11, 0x00])
    segment = (len(frame) + 2).to_bytes(2, "big") + frame
    return b"\xff\xd8" + b"\xff\xc0" + segment + b"\xff\xd9"


def _escape(text: str) -> str:
    """PDF literal-string escaping for the three characters that end one."""
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


# A page is 612 x 792 pt and the body margin is 72, so the measure is 468 pt.
# Courier at 12 pt is exactly 7.2 pt per character, so a full line is 65
# characters. Fixture text longer than that runs off the page —
# and a book whose lines all overflow has no right margin, no indent and uniform
# leading, i.e. NO paragraph signals at all. A first version of this file did
# exactly that, and the end-to-end tests passed vacuously: everything merged into
# one block, which satisfies "not one block per line" without exercising a single
# rule.
BODY_LEFT = 72
MEASURE = 540
LINE_HEIGHT = 14


def _text_stream(lines, *, font: str = "F1", size: int = 12) -> bytes:
    """Draw `lines` down the page.

    A line may be a plain string, or ``(x_offset, text)`` to set it in from the
    body margin — which is how a fixture expresses a paragraph indent, the
    single most common paragraph signal in real books.
    """
    if not lines:
        return b""
    out = ["BT"]
    y = 720
    for line in lines:
        offset, text = line if isinstance(line, tuple) else (0, line)
        out.append(f"/{font} {size} Tf 1 0 0 1 {BODY_LEFT + offset} {y} Tm")
        out.append(f"({_escape(text)}) Tj")
        y -= LINE_HEIGHT
    out.append("ET")
    return "\n".join(out).encode("latin-1", "replace")


def build_pdf(
    pages: list[list[str]],
    *,
    image_pages: set[int] | None = None,
    form_xobject: bool = False,
    broken_font: bool = False,
    pictures: dict[int, list[tuple[float, float, float, float]]] | None = None,
    picture_channels: int = 3,
) -> bytes:
    """Assemble a PDF.

    Args:
        pages: one list of text lines per page. An empty list draws no text.
        image_pages: page indices that additionally carry an Image XObject —
            what a scan looks like structurally.
        form_xobject: put each page's text inside a Form XObject instead of the
            page's own content stream. This is how the corpus's watermark is
            stored, and reading it requires descending into the figure.
        broken_font: reference a Type0/Identity-H font with no ToUnicode CMap,
            so the extractor cannot map glyph codes to characters and emits
            `(cid:N)` — the "unmappable glyphs" case.
        pictures: ``{page_index: [(x, y, width, height), …]}`` in points —
            JPEG photographs placed on the page, which is what the image stage
            is meant to carry. Separate from ``image_pages`` because that one
            models a scan (a raw bitmap covering the whole leaf) and this models
            an illustration inside a page of text.
        picture_channels: 3 for RGB, 4 to make them CMYK — the case the
            extractor must refuse because e-readers render it wrong.
    """
    image_pages = image_pages or set()
    pictures = pictures or {}
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        """Append an object, return its 1-based number."""
        objects.append(body)
        return len(objects)

    # Reserve 1 = catalog, 2 = pages tree; both need child numbers first.
    objects.append(b"")  # 1, filled in below
    objects.append(b"")  # 2, filled in below

    if broken_font:
        # Identity-H with a CIDFont descendant and deliberately NO /ToUnicode.
        desc = add(
            b"<< /Type /FontDescriptor /FontName /BrokenFont /Flags 4 "
            b"/FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 "
            b"/CapHeight 700 /StemV 80 >>"
        )
        cid_font = add(
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /BrokenFont "
            b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
            b"/FontDescriptor " + str(desc).encode() + b" 0 R /DW 1000 >>"
        )
        font_num = add(
            b"<< /Type /Font /Subtype /Type0 /BaseFont /BrokenFont "
            b"/Encoding /Identity-H /DescendantFonts [" + str(cid_font).encode() + b" 0 R] >>"
        )
    else:
        # WinAnsiEncoding, not the base-14 default. Helvetica's StandardEncoding
        # does not carry å/ä/ö or ©, so latin-1 bytes for them decode to
        # `(cid:N)` — which is genuinely an unmappable glyph, and the classifier
        # rightly calls such a file damaged. Real PDFs carrying western European
        # text declare WinAnsiEncoding for exactly this reason.
        # Courier, not Helvetica: it is monospaced, so a fixture can make a
        # genuinely JUSTIFIED right edge by giving its full lines the same
        # character count. With a proportional face the line ends scatter, the
        # extractor correctly reports the book as ragged-right, and the measure
        # rule — the one most real books rely on — is never exercised.
        # WinAnsiEncoding because Courier's StandardEncoding has no å/ä/ö or ©,
        # and latin-1 bytes for them would decode to `(cid:N)`, which the
        # classifier rightly calls a damaged file.
        font_num = add(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier "
            b"/Encoding /WinAnsiEncoding >>"
        )

    image_num = None
    if image_pages:
        image_num = add(
            b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 "
            b"/ColorSpace /DeviceGray /BitsPerComponent 8 /Length "
            + str(len(_IMAGE_BYTES)).encode()
            + b" >>\nstream\n"
            + _IMAGE_BYTES
            + b"\nendstream"
        )

    picture_num = None
    if pictures:
        data = jpeg_bytes(picture_channels)
        colour = b"/DeviceCMYK" if picture_channels == 4 else b"/DeviceRGB"
        picture_num = add(
            b"<< /Type /XObject /Subtype /Image /Width 8 /Height 8 "
            b"/ColorSpace " + colour + b" /BitsPerComponent 8 /Filter /DCTDecode "
            b"/Length " + str(len(data)).encode() + b" >>\nstream\n"
            + data + b"\nendstream"
        )

    page_nums: list[int] = []
    for index, lines in enumerate(pages):
        drawn = _text_stream(lines)
        xobjects: list[bytes] = []

        if form_xobject and drawn:
            form = add(
                b"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] "
                b"/Resources << /Font << /F1 " + str(font_num).encode() + b" 0 R >> >> "
                b"/Length " + str(len(drawn)).encode() + b" >>\nstream\n"
                + drawn + b"\nendstream"
            )
            xobjects.append(b"/Fm0 " + str(form).encode() + b" 0 R")
            page_stream_body = b"/Fm0 Do"
        else:
            page_stream_body = drawn

        if index in image_pages and image_num is not None:
            xobjects.append(b"/Im0 " + str(image_num).encode() + b" 0 R")
            # q/Q around the placement so it does not disturb the text matrix.
            page_stream_body = b"q 612 0 0 792 0 0 cm /Im0 Do Q\n" + page_stream_body

        if picture_num is not None and pictures.get(index):
            xobjects.append(b"/Pic0 " + str(picture_num).encode() + b" 0 R")
            placements = b""
            for x, y, width, height in pictures[index]:
                # The cm matrix scales the unit image square to the rectangle,
                # which is how a PDF states where a picture sits and how big it
                # is — the numbers the size rules are measured against.
                placements += (
                    f"q {width} 0 0 {height} {x} {y} cm /Pic0 Do Q\n".encode()
                )
            page_stream_body = placements + page_stream_body

        contents = add(
            b"<< /Length " + str(len(page_stream_body)).encode() + b" >>\nstream\n"
            + page_stream_body + b"\nendstream"
        )
        resources = b"<< /Font << /F1 " + str(font_num).encode() + b" 0 R >>"
        if xobjects:
            resources += b" /XObject << " + b" ".join(xobjects) + b" >>"
        resources += b" >>"
        page_nums.append(
            add(
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
                + resources
                + b" /Contents " + str(contents).encode() + b" 0 R >>"
            )
        )

    kids = b" ".join(str(n).encode() + b" 0 R" for n in page_nums)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = (
        b"<< /Type /Pages /Kids [" + kids + b"] /Count "
        + str(len(page_nums)).encode() + b" >>"
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += str(number).encode() + b" 0 obj\n" + body + b"\nendobj\n"

    xref_at = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n"
    out += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        b"trailer\n<< /Size " + str(len(objects) + 1).encode()
        + b" /Root 1 0 R >>\nstartxref\n" + str(xref_at).encode() + b"\n%%EOF\n"
    )
    return bytes(out)


# ── Shorthands the tests actually call ──────────────────────────────────────

# Every page must carry DIFFERENT words, not the same words behind a different
# page number. The classifier normalises digits away precisely so that a folio
# counts as one repeating line rather than twelve unique ones, which means a
# "book" whose pages differ only numerically is, correctly, all boilerplate.
# A first draft of this fixture made that mistake and read as a watermark.
_VOCABULARY = [
    "harbour", "lantern", "meridian", "quarry", "sextant", "thicket", "vellum",
    "windlass", "alcove", "bramble", "cistern", "dovetail", "escarpment",
    "furrow", "granary", "hawser", "inkwell", "jetty", "keystone", "lintel",
    "marshland", "nightjar", "orchard", "parapet", "quicklime", "rampart",
    "saltmarsh", "trellis", "undertow", "vestibule", "wheelwright", "yardarm",
]


# 65 characters at 12 pt Courier reaches the measure exactly; a full line is
# padded to this, and a paragraph's last line is deliberately shorter.
FULL_LINE_CHARS = 65


def _fill(words: list[str]) -> str:
    """A line padded to the measure, so the book reads as justified."""
    text = " ".join(words)
    if len(text) >= FULL_LINE_CHARS:
        return text[:FULL_LINE_CHARS]
    return text + " " + "x" * (FULL_LINE_CHARS - len(text) - 1)


def prose_pages(n: int, lines_per_page: int = 6) -> list[list[str]]:
    """`n` pages of prose whose words genuinely differ from page to page."""
    pages: list[list[str]] = []
    cursor = 0
    for _page in range(n):
        lines = []
        for _ in range(lines_per_page):
            words = [_VOCABULARY[(cursor + step) % len(_VOCABULARY)] for step in range(6)]
            cursor += 5  # co-prime-ish stride, so lines do not recur across pages
            lines.append(_fill(words))
        pages.append(lines)
    return pages


def book_pages(n_pages: int, *, indent: int = 18, paragraphs_per_page: int = 3,
               heading_every: int = 0) -> list[list]:
    """Pages of a justified, indented book — the shape most real books have.

    Each paragraph is an indented opening line, two full lines, and a SHORT tail.
    That gives the extractor both an indent signal and a measure signal to find,
    so a test built on this exercises the paragraph rules rather than bypassing
    them: a fixture with neither merges into one block, which satisfies "not one
    block per line" without proving anything.
    """
    body = prose_pages(n_pages * paragraphs_per_page * 3)
    flat = [line for page in body for line in page]
    cursor = 0
    pages: list[list] = []
    for page_no in range(n_pages):
        lines: list = []
        if heading_every and page_no % heading_every == 0:
            lines.append((160, f"Chapter {page_no // heading_every + 1}"))
        for _ in range(paragraphs_per_page):
            lines.append((indent, flat[cursor % len(flat)][:FULL_LINE_CHARS - 3]))
            lines.append(flat[(cursor + 1) % len(flat)])
            lines.append(flat[(cursor + 2) % len(flat)])
            lines.append(f"and there it ended {page_no}.")
            cursor += 3
        pages.append(lines)
    return pages
