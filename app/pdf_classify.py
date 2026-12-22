"""Can this PDF be translated at all — decided before a single call is paid for.

Step 1 of docs/PDF_TRANSLATION_INVESTIGATION.md §13.3. A PDF is not a book; it is
a description of where to put ink. Three kinds arrive, and only one of them can
enter the pipeline:

  * **digital**    — real characters in the file. Extractable, free, exact.
  * **scanned**    — photographs of pages. Needs OCR, which is phase 2 and gated
                     on a measurement that has not been made (§13.5).
  * **unreliable** — *the liar*: the file HAS text, and the text is not the book.
                     Broken font encodings, an old bad OCR layer, or a copyright
                     watermark stamped over page images. The naive check ("is
                     there text?") answers yes, and we would spend the user's
                     money translating nonsense.

The liar is why this module exists. Everything else here is in service of
catching it.

**What the corpus said, and what it killed.** Calibrated against 220 real book
PDFs (6 GB, mixed Swedish/English, digital-born and scanned). The external
research report's E1 heuristics were three: unmappable-glyph share, printable
character share, and dictionary-hit frequency. On real books, **two of the three
are inert**:

    signal          watermark-only books    real books
    printable       1.000                   1.000  (median)
    alpha share     0.786                   0.785  (median)
    avg word len    4.833                   4.910  (median)
    language id     "sv", confident         "sv", confident

A watermark reading "Drakar och Demoner är © RiotMinds AB" is well-formed
Swedish. It passes every character test, every dictionary test and every language
test, because it is real text — it is just not the book's text. 81 of 178 books
in the corpus are exactly this case, so it is the dominant failure mode, not a
corner.

**The signal that does work is repetition.** Content differs from page to page;
boilerplate does not. ``_boilerplate_share`` measures what fraction of the
extracted characters appear on nearly every sampled page, and the verdict is
driven by what is left over (``content_chars_per_page``). That also separates the
two neighbours a volume threshold alone confuses: a watermarked scan at 350
chars/page and a real novel at 392 chars/page sit on opposite sides of it.

The third E1 signal — unmappable glyphs, surfacing as pdfminer's ``(cid:N)`` —
survived, but it is narrow: it fired on 2 of 178 books. Kept because when it does
fire the file is genuinely undecodable, not because it carries the workload.

**Why pdfminer.six and not pypdf.** Measured head-to-head on the corpus. pypdf is
BSD, pure Python and has zero dependencies, which made it the obvious pick until
the same books were read with both:

    5002_spelarens_handbok.pdf
      pypdf     'SPäLxRäNSNûxNÖyOK RNONLNLNPNäNRNSNONNNäNNSéÖ–uNJ–JSTYYJTÅûYJPSY…'
      pdfminer  'S P E L A R E N S   H A N D B O K\\n\\nR O L L P E R S O N E N…'

pypdf mis-decodes subsetted font encodings that pdfminer resolves. Classifying
with pypdf would have refused two perfectly healthy books as "unreliable" — a
false refusal caused entirely by the tool. pdfminer also carries the layout
coordinates step 2 (paragraph reconstruction) needs, so the choice is not
re-litigated later. Its dependency cost is ``charset-normalizer`` (pure Python)
and ``cryptography``, which the bundle already ships.

Encryption is not an edge case: **91 of the 220 corpus books are encrypted**,
almost all with an empty owner password and a "do not extract text" flag.
pdfminer opens them. A PDF needing a real password is ``unreadable``.

**Fail closed.** Every uncertain answer refuses. This is the opposite of
``app/language_check.py``, and deliberately: there, a false alarm blocks a good
run and the bad run is still visible to the reader, so it fails open. Here a
false *accept* silently bills the user for translating a watermark. Refusing a
good book costs an apology; accepting a bad one costs money.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

PdfKind = Literal["digital", "scanned", "unreliable", "unreadable"]

# ── Tuning ──────────────────────────────────────────────────────────────────
# Pages read to decide. Ten is enough to make the repetition signal meaningful
# (a line must recur across most of them) while keeping a 1500-page book under a
# second — the whole point of this gate is that it is cheap enough to run at drop
# time, before anything is registered.
SAMPLE_PAGES = 10
# Sample the middle 80%. Front matter (title, copyright, blank leaves) and end
# matter (index, ads) are unlike the body in both volume and repetition, and a
# sample drawn from them describes the wrong part of the book.
_SAMPLE_MARGIN = 0.10

# Below this, after boilerplate is removed, there is no book here to translate.
# The corpus is sharply bimodal: the scanned/watermarked cluster sits at 0-50
# content chars/page and the thinnest real book measured 392. The threshold is
# placed at the bottom of the empty gap between them, not in its middle, because
# the cost of the two errors is not symmetric (see "fail closed" above).
MIN_CONTENT_CHARS_PER_PAGE = 120
# A page carrying nothing but the same stamp every other page carries is not a
# page of text. Real books do repeat running heads and folios, but they are a few
# percent of the page; the corpus watermark books are at 1.00.
MAX_BOILERPLATE_SHARE = 0.75
# Share of glyph slots pdfminer could not map to a character at all. Anything
# above a trace means the font's encoding is broken, not that one ligature is
# missing.
MAX_CID_RATIO = 0.05
# Control characters, private-use codepoints and U+FFFD, as a share of all
# extracted characters. Distinct from the CID ratio: this catches a text layer
# that decodes to *something* which is not writing.
MAX_BAD_CHAR_RATIO = 0.05
# Under this many characters there is nothing to judge, whatever the ratios say.
# Mirrors the reasoning behind language_check.MIN_CHARS: below it the signal is
# noise, and a confident verdict on noise is worse than no verdict.
MIN_CHARS_TO_JUDGE = 400
# A page carrying at least this much non-repeating text counts as a page of the
# book, rather than a plate, a divider or a scan.
MIN_PAGE_CONTENT_CHARS = 100
# …and at least this share of sampled pages must be such pages. An AVERAGE hides
# the hybrid: the corpus holds a scanned book whose ten sampled pages measured
# [0, 0, 0, 0, 0, 0, 0, 0, 0, 2881] — one page of real text carrying nine empty
# ones to a healthy-looking 312 chars/page. It classified as digital until this
# existed. The threshold sits in an empty gap: that book scores 0.10, and the
# lowest-scoring genuine book (a heavily illustrated one) scores 0.70.
MIN_TEXT_PAGE_SHARE = 0.5

_CID_RE = re.compile(r"\(cid:\d+\)")
_DIGITS_RE = re.compile(r"\d+")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class PdfVerdict:
    """``kind`` decides; ``reason`` is stable for tests and logs; ``detail`` is shown.

    ``signals`` carries the raw numbers the verdict was computed from. They are
    kept because a refusal the user disagrees with is otherwise unanswerable —
    support needs to see what the file measured, not just what it was called.
    """

    kind: PdfKind
    reason: str
    detail: str
    signals: dict = field(default_factory=dict)

    @property
    def translatable(self) -> bool:
        """Phase 1 admits exactly one kind. Everything else is a polite no."""
        return self.kind == "digital"


def _sample_indices(n_pages: int, k: int = SAMPLE_PAGES) -> list[int]:
    """Evenly spread page numbers across the middle of the book."""
    if n_pages <= 0:
        return []
    lo = int(n_pages * _SAMPLE_MARGIN)
    hi = max(int(n_pages * (1 - _SAMPLE_MARGIN)), 1)
    if hi <= lo:
        lo, hi = 0, max(n_pages - 1, 0)
    span = max(hi - lo, 1)
    wanted = {lo + int(i * span / max(k - 1, 1)) for i in range(k)}
    return sorted(wanted & set(range(n_pages)))


def _normalise_line(line: str) -> str:
    """Collapse a line to what would make it the SAME line on another page.

    Digits become ``#`` so a folio ("page 12" / "page 13") and a numbered running
    head count as one recurring line rather than ten distinct ones — otherwise
    the most reliably repeating furniture in a book would score as content.
    """
    return _WS_RE.sub(" ", _DIGITS_RE.sub("#", line)).strip().lower()


@dataclass(frozen=True)
class _ContentProfile:
    """What is left of each page once the furniture is subtracted."""

    boilerplate_share: float
    per_page_chars: list[int]
    examples: list[str]


def _content_profile(pages: list[str]) -> _ContentProfile:
    """Separate the book's own text from what every page repeats.

    ``boilerplate_share`` is the fraction of extracted characters that recur on
    nearly every sampled page. ``per_page_chars`` is what survives that
    subtraction, per page — the two answer different questions, and the corpus
    showed that only asking the first one is not enough (see
    ``MIN_TEXT_PAGE_SHARE``).

    ``examples`` are the recurring lines themselves. Step 2 has to strip exactly
    this furniture from the text before it can rebuild paragraphs, so they are
    returned rather than discarded.

    Needs at least three pages to mean anything; with fewer, "appears on most
    pages" is not a statement about the book, so nothing is called boilerplate.
    """
    if len(pages) < 3:
        return _ContentProfile(0.0, [len(p) for p in pages], [])

    per_page: list[set[str]] = []
    for page in pages:
        per_page.append({n for n in (_normalise_line(l) for l in page.splitlines()) if n})
    counts: Counter[str] = Counter()
    for lines in per_page:
        counts.update(lines)
    # "Nearly every page", not "every": a watermark can be absent from a plate or
    # a chapter opener without ceasing to be a watermark.
    threshold = max(int(len(per_page) * 0.8), 2)
    recurring = {line for line, seen in counts.items() if seen >= threshold}

    total = 0
    boiler = 0
    per_page_chars: list[int] = []
    for page in pages:
        page_content = 0
        for raw in page.splitlines():
            norm = _normalise_line(raw)
            if not norm:
                continue
            total += len(norm)
            if norm in recurring:
                boiler += len(norm)
            else:
                page_content += len(norm)
        per_page_chars.append(page_content)

    share = (boiler / total) if total else 0.0
    examples = sorted(recurring, key=len, reverse=True)[:5]
    return _ContentProfile(share, per_page_chars, examples)


def _bad_char_ratio(text: str) -> float:
    """Share of characters that decoded to something that is not writing."""
    if not text:
        return 0.0
    bad = 0
    for ch in text:
        if ch in "\n\r\t":
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Co") or ch == "�":
            bad += 1
    return bad / len(text)


def _collect(element, chunks: list[str], counter: list[int]) -> None:
    """Walk a pdfminer layout tree, gathering text and counting images.

    **Recursion is load-bearing, not tidiness.** A Form XObject arrives as an
    ``LTFigure`` whose text lives in its children, and a top-level-only loop
    reads such a page as empty. The corpus proved how that fails: the watermark
    stamped on 81 scanned books sits in exactly such a figure, and a flat loop
    scored those books as "no text at all" — right answer, wrong reason. A book
    that typesets its body inside a form would have gone the same way, and been
    called a scan.

    The bare-``LTChar`` branch is the same lesson one level down. It is
    unreachable with the ``all_texts=True`` this module passes, and kept anyway:
    without that flag pdfminer skips layout analysis inside figures and hands
    back loose characters instead of text boxes, so a caller who ever changes
    the parameters silently loses exactly the text this gate exists to find.
    """
    from pdfminer.layout import LTChar, LTFigure, LTImage, LTTextContainer

    if isinstance(element, LTTextContainer):
        # Its own children are the lines and characters of this same text.
        chunks.append(element.get_text())
        return
    if isinstance(element, LTChar):
        chunks.append(element.get_text())
        return
    if isinstance(element, LTImage):
        counter[0] += 1
        return
    if isinstance(element, LTFigure):
        for child in element:
            _collect(child, chunks, counter)
        return
    if hasattr(element, "__iter__"):
        for child in element:
            _collect(child, chunks, counter)


def _read_sample(path: Path, sample_pages: int) -> tuple[list[str], int, int]:
    """``(page texts, total page count, image objects seen)``.

    Raises whatever pdfminer raises; ``classify_pdf`` turns that into a verdict.
    """
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LAParams
    from pdfminer.pdfpage import PDFPage

    with path.open("rb") as fh:
        n_pages = sum(1 for _ in PDFPage.get_pages(fh))

    indices = _sample_indices(n_pages, sample_pages)
    if not indices:
        return [], n_pages, 0

    # all_texts=True is not a tuning preference. Without it pdfminer skips layout
    # analysis inside Form XObjects, on the reasonable assumption that a caller
    # extracting prose does not want decoration — but this gate's entire question
    # is "is there text here", and the answer must include text someone chose to
    # draw as decoration. It is how the corpus watermark becomes visible at all.
    pages: list[str] = []
    counter = [0]
    laparams = LAParams(all_texts=True)
    for layout in extract_pages(str(path), page_numbers=indices, laparams=laparams):
        chunks: list[str] = []
        _collect(layout, chunks, counter)
        pages.append("".join(chunks))
    return pages, n_pages, counter[0]


def classify_pdf(path: str | Path, *, sample_pages: int = SAMPLE_PAGES) -> PdfVerdict:
    """Decide whether ``path`` is a PDF phase 1 can translate.

    Never raises for a bad PDF — a file that cannot be opened, decrypted or read
    comes back as ``unreadable`` with the reason, because every caller wants one
    verdict object rather than a verdict plus an exception table. A missing file
    still raises, since that is a bug in the caller, not a property of the book.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    try:
        pages, n_pages, images = _read_sample(path, sample_pages)
    except Exception as exc:  # noqa: BLE001 — every failure mode is a verdict
        name = type(exc).__name__
        if "Password" in name:
            return PdfVerdict(
                "unreadable", "password_protected",
                "This PDF is password-protected, so its text cannot be read.",
                {"error": f"{name}: {exc}"[:200]},
            )
        logger.info("pdf_classify: cannot read %s — %s: %s", path.name, name, exc)
        return PdfVerdict(
            "unreadable", "unreadable_file",
            "This PDF could not be opened — it may be corrupted or incomplete.",
            {"error": f"{name}: {exc}"[:200]},
        )

    if n_pages <= 0:
        return PdfVerdict(
            "unreadable", "no_pages", "This PDF contains no pages.",
            {"pages": n_pages},
        )

    text = "\n".join(pages)
    sampled = max(len(pages), 1)
    chars_per_page = len(text) / sampled
    profile = _content_profile(pages)
    content_cpp = chars_per_page * (1.0 - profile.boilerplate_share)
    with_text = sum(1 for n in profile.per_page_chars if n >= MIN_PAGE_CONTENT_CHARS)
    text_page_share = with_text / sampled
    cid = len(_CID_RE.findall(text))
    words = len(_WORD_RE.findall(_CID_RE.sub("", text)))
    cid_ratio = cid / max(cid + words, 1)
    bad_ratio = _bad_char_ratio(text)

    signals = {
        "pages": n_pages,
        "sampled": len(pages),
        "chars": len(text),
        "chars_per_page": round(chars_per_page, 1),
        "boilerplate_share": round(profile.boilerplate_share, 3),
        "content_chars_per_page": round(content_cpp, 1),
        "text_page_share": round(text_page_share, 2),
        "cid_ratio": round(cid_ratio, 4),
        "bad_char_ratio": round(bad_ratio, 4),
        "images": images,
        "boilerplate_examples": profile.examples,
    }

    # Order matters. "Undecodable" is checked before "empty", because a file
    # whose every glyph failed to map looks empty for the wrong reason and the
    # user needs the right explanation: OCR will not help a broken encoding, and
    # nothing will help a page image except OCR.
    if len(text) >= MIN_CHARS_TO_JUDGE and cid_ratio > MAX_CID_RATIO:
        return PdfVerdict(
            "unreliable", "unmappable_glyphs",
            "This PDF's text layer is damaged — its fonts do not say which "
            "characters they draw, so the text cannot be read reliably.",
            signals,
        )
    if len(text) >= MIN_CHARS_TO_JUDGE and bad_ratio > MAX_BAD_CHAR_RATIO:
        return PdfVerdict(
            "unreliable", "undecodable_text",
            "This PDF's text layer does not decode to readable characters.",
            signals,
        )
    if profile.boilerplate_share > MAX_BOILERPLATE_SHARE and content_cpp < MIN_CONTENT_CHARS_PER_PAGE:
        return PdfVerdict(
            "scanned", "watermark_only",
            "This PDF's pages are images. The only text in the file is a stamp "
            "repeated on every page, not the book itself.",
            signals,
        )
    if content_cpp < MIN_CONTENT_CHARS_PER_PAGE:
        return PdfVerdict(
            "scanned", "no_text_layer",
            "This PDF's pages are images rather than text, so there is nothing "
            "to read without character recognition.",
            signals,
        )
    # Checked after the volume rules, because a book that fails both should be
    # explained by the simpler one. This catches only what an average hides:
    # enough text overall, concentrated on too few pages to be a book.
    if text_page_share < MIN_TEXT_PAGE_SHARE:
        return PdfVerdict(
            "scanned", "mostly_image_pages",
            "Most of this PDF's pages are images. Only a few carry text, so most "
            "of the book cannot be read without character recognition.",
            signals,
        )
    return PdfVerdict(
        "digital", "text_layer_ok",
        "This PDF has a readable text layer.",
        signals,
    )
