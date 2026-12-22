"""Packing reconstructed prose into a book Libyx can already open.

Step 3 of docs/PDF_TRANSLATION_INVESTIGATION.md §13.3, and per §7 the point where
new code stops. Steps 1 and 2 answer "may this PDF be read" and "what are its
paragraphs"; this turns the answer into an EPUB, and everything downstream —
assess, glossary, translation, polish, Compare, the colophon, Send — proceeds
without knowing a PDF was ever involved.

**A BOOK is deliberately a monolith: one XHTML document, no chapters.** Not a
shortcut. The chain "one enormous document → real chapters" is already built,
tested and UI-exposed for Calibre re-conversions (`app/chapter_detect.py` +
`app/epub_resplit.py`, D-196, the *Detect chapters* button), and a PDF converts
naturally into exactly the input it expects. Splitting a book here would mean
writing a second, worse chapter detector and leaving the good one unused.

**A PAPER is cut, and it is cut HERE, because a paper is the one document whose
divisions are legible without a detector.** A book's chapter openers have to be
told apart from running heads, page numbers and quoted headlines, which is what
D-196's LLM pass is for; a paper prints its sections in a type of their own and
says so on every page. `section_starts` reads that, and `_write_sections` hands
the app the chapters the whole UI counts in — the grid, the per-chapter cost,
Compare's left-hand column, resume-after-abort, Choose chapters. When a paper
states no structure this can read, the answer is empty and the monolith below is
written unchanged, so nothing here can make an import worse than not running it.

Two structural details are what make the BOOK handoff work, and both are easy to
break by tidying:

  * blocks are **direct children of ``<body>``**, because
    ``chapter_detect.iter_content_children`` partitions on exactly those. Wrap
    them in a styling ``<div>`` per paragraph and the whole book becomes one
    block;
  * headings are written as ``<h1>``, not styled paragraphs, because
    ``extract_candidates`` looks for heading-shaped blocks and step 2 already
    knows which ones those are. Discarding that knowledge here would make the
    chapter detector rediscover it from text alone, worse.

**Metadata is not trusted, and that is measured.** Across 20 corpus books whose
titles were read from the PDF's own info dictionary, 8 were empty and several
more were mojibake or an artefact of the typesetting file:

    raw Title field                     what it should say
    (empty) × 8                         —
    '桔⁥敒⁤畑敥…'             The Crimson Queen
    '潒敢瑲䰠畯獩匠整敶獮湯' (Author)     Robert Lewis Stanton
    'Cover'                             Antibrittle

The mojibake is one specific bug worth naming: PDF text strings are UTF-16BE, and
decoding them as plain ``utf-16`` without a byte-order mark gives little-endian —
every pair of bytes swapped. ``_decode_pdf_text`` handles the mark, and scores
both endiannesses when there is none. Even decoded correctly, roughly 40% of the
corpus carries no title at all, so ``_clean_metadata_value`` rejects what is
obviously not a book title and the filename is the fallback.

**Source language is detected, not assumed.** The pipeline needs to know what it
is translating from, and the book's own text answers it — ``py3langid`` is
already a dependency for the wrong-language guard (`app/language_check.py`).

**Pictures come across, and they cost nothing downstream.** A JPEG inside a PDF
is already a complete JPEG file, so it is lifted out byte for byte and written
into the manifest; ebooklib copies manifest items through verbatim, and the
translator's block selector never matches ``<img>``, so a picture is never sent
to a model. What is left behind is recorded rather than silently dropped — see
`pdf_extract.read_page_images` for which pictures are refused and why, and §20 of
the investigation for the measurements those rules came from.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace as _replace
from pathlib import Path
from xml.sax.saxutils import escape

from app.pdf_extract import (
    INSET_MEASURE_TOLERANCE,
    NOTE_MARK_CLOSE,
    NOTE_MARK_OPEN,
    Block,
    ExtractedBook,
    PageImage,
    is_apparatus_text,
    strip_note_marks,
)
from app.epub_backend import (
    Document, TocLeaf, documents, images, new_book, new_document, new_ncx,
    new_nav, new_resource)

logger = logging.getLogger(__name__)

# Below this many characters the language detector's answer is noise rather than
# signal — the same reasoning, and the same number, as language_check.MIN_CHARS.
_MIN_CHARS_FOR_LANGUAGE = 200
# Titles shorter than this are not titles. "Cover" survives the check below on
# length alone, which is why there is also a junk list.
_MIN_TITLE_CHARS = 3
_MAX_TITLE_CHARS = 200
# Values that are the typesetter's filename or the exporting program talking,
# not the book's title. Matched case-insensitively against the whole value.
_JUNK_TITLES = {
    "cover", "untitled", "document", "unknown", "microsoft word", "pdf",
    "book", "layout", "final", "draft", "print", "proof", "index", "title",
    "title page", "new document", "output",
}
# A value ending in a producer's file extension is that file's name.
_FILENAME_SUFFIXES = (".pdf", ".doc", ".docx", ".qxp", ".qxd", ".indd", ".tex",
                      ".rtf", ".txt", ".pages", ".fm", ".p65", ".pmd")
_WS_RE = re.compile(r"\s+")
# Filename decoration to strip when falling back to it: a trailing "(1234)",
# bracketed tags, and the underscore libraries use for a colon.
_FILENAME_NOISE_RE = re.compile(r"\s*[\(\[][^)\]]*[\)\]]\s*$")


@dataclass(frozen=True)
class BookMetadata:
    """What the container will say the book is.

    ``title_source`` and ``language_source`` record where each value came from,
    because "the PDF said so" and "we guessed from the filename" deserve
    different confidence in the UI, and a colophon that cannot tell them apart
    would state a guess as a fact.
    """

    title: str
    author: str
    language: str
    title_source: str
    language_source: str
    # How many broken words `app/hyphen_repair.py` put back together. Reported
    # rather than silent: it is the only step of the conversion that costs money
    # and reaches the network, and a reader who is told nothing cannot tell a
    # repair that ran from one that quietly fell back to the rule.
    hyphens_repaired: int = 0
    # How many blocks of the journal's own apparatus were carried across rather
    # than translated — masthead, identifiers, licence. See `carry_verbatim`.
    apparatus_carried: int = 0
    # How many page numbers were REMOVED. The only deletion the conversion makes,
    # so it is the one number that must never be silent — see `_is_folio`.
    folios_dropped: int = 0
    # How many RUNNING HEADS were removed, which is a second deletion and needs
    # its own number for exactly that reason. `folios_dropped` is a stray page
    # number; this is a head — "Democracy 5", "For Stability 21" — that no
    # recurrence rule could see because it changes with the chapter. See
    # `pdf_extract.folio_series`.
    running_heads_dropped: int = 0
    # …and how many of the PUBLISHER's own marks were removed — a per-chapter
    # DOI, a copyright line, an image credit repeated under every figure. A
    # third deletion and a third number, because the evidence is a third kind:
    # a margin line that recurs while saying something no author's prose says.
    # See `pdf_extract._is_publisher_mark`.
    publisher_marks_dropped: int = 0
    # How many blocks the reference list took with it — see `bibliography_start`.
    # Reported for the mirror-image reason: this is the one step of a conversion
    # that DECIDES SOMETHING WILL NOT BE TRANSLATED, and a rule that quietly
    # carries the second half of a paper across is indistinguishable, from the
    # outside, from a translation that stopped early.
    references_carried: int = 0
    # How many chapters a paper was cut into, or 0 when it was written as the
    # single document it has always been written as. Reported because the split
    # is read off the paper's own typography (`section_starts`) and the number
    # is the one place a reader can see that the reading succeeded — a paper
    # that arrives as one chapter did not fail, it stated no structure.
    sections_written: int = 0
    # How many blocks magazine mode threw away: chart labels, captions, boxed
    # inserts, contents listings, and any article too short to be one. A fourth
    # deletion needing a fourth number, and the largest of them by far — the
    # measured issue kept 60 articles and discarded the rest of an 80-page
    # magazine. `app/pdf_magazine.py` calls this the one irreversible choice in
    # the PDF chain and keeps the count for exactly this purpose; until now the
    # count stopped at `MagazineIssue.stats` and never reached the reader.
    blocks_discarded: int = 0


def _decode_pdf_text(value) -> str:
    """Decode a PDF text string, byte order and all.

    PDF text strings are UTF-16BE when they are not PDFDocEncoding, and the
    byte-order mark is optional. Decoding as plain ``utf-16`` without one gives
    little-endian — which is how "The Crimson Queen" became '桔⁥敒⁤畑敥',
    every pair of bytes swapped. Real corpus values, not a hypothetical.
    """
    if value is None:
        return ""
    if not isinstance(value, bytes):
        return str(value)
    if value[:2] == b"\xfe\xff":
        return value[2:].decode("utf-16-be", "replace")
    if value[:2] == b"\xff\xfe":
        return value[2:].decode("utf-16-le", "replace")
    if b"\x00" in value:
        # No mark. The spec says big-endian, but files disagree with the spec,
        # so decode both ways and keep whichever yields more ordinary text.
        big = value.decode("utf-16-be", "replace")
        little = value.decode("utf-16-le", "replace")

        def readable(text: str) -> int:
            return sum(1 for c in text if c.isascii() and c.isprintable())

        return big if readable(big) >= readable(little) else little
    return value.decode("latin-1", "replace")


def _clean_metadata_value(raw: str) -> str:
    """Return the value if it could be a book's title or author, else "".

    Rejects what measurement showed the field actually contains: nothing at all,
    the name of the typesetting file, or a word from the exporting program's
    vocabulary.
    """
    text = _WS_RE.sub(" ", (raw or "").replace("\x00", "")).strip()
    if len(text) < _MIN_TITLE_CHARS or len(text) > _MAX_TITLE_CHARS:
        return ""
    if text.lower() in _JUNK_TITLES:
        return ""
    if text.lower().endswith(_FILENAME_SUFFIXES):
        return ""
    # A value with no letters at all is a number, a date or leftover encoding.
    if not any(c.isalpha() for c in text):
        return ""
    return text


def _title_from_filename(path: Path) -> str:
    """Best effort from the filename, which is usually what a library named it."""
    stem = _FILENAME_NOISE_RE.sub("", path.stem)
    stem = stem.replace("_", " ").strip()
    return _WS_RE.sub(" ", stem) or path.stem


def read_pdf_metadata(path: str | Path) -> tuple[str, str]:
    """``(title, author)`` from the PDF's info dictionary, cleaned. Either may be "".

    Never raises: a document whose metadata cannot be read is a document with no
    metadata, which is the same case as 40% of the corpus.
    """
    from pdfminer.pdfdocument import PDFDocument
    from pdfminer.pdfparser import PDFParser

    path = Path(path)
    try:
        with path.open("rb") as handle:
            document = PDFDocument(PDFParser(handle))
            info = document.info[0] if document.info else {}
    except Exception as exc:  # noqa: BLE001 — absent metadata is not an error
        logger.info("pdf_epub: no readable metadata in %s (%s)", path.name, exc)
        return "", ""
    title = _clean_metadata_value(_decode_pdf_text(info.get("Title")))
    author = _clean_metadata_value(_decode_pdf_text(info.get("Author")))
    return title, author


def detect_language(blocks: list[Block]) -> str:
    """The book's own language, from its own text. ``""`` when unknown."""
    # Crossheads count. They are prose in the book's own language, and they were
    # paragraphs until `Block.kind` learned to name them — leaving them out here
    # would have changed the language guess for books that carry hundreds of
    # them, which is not something a naming change is allowed to do.
    #
    # Tables count for the same reason and no other: their text was in this
    # sample before `kind` learned to name them too. A grid of symbols is poor
    # evidence of a language and dropping it might well READ better — but that
    # is a change to language detection, to be argued and measured as one,
    # not a side effect of teaching the extractor about cells.
    text = " ".join(b.text for b in blocks
                    if b.kind in ("paragraph", "crosshead", "table"))
    text = _WS_RE.sub(" ", text).strip()[:5000]
    if len(text) < _MIN_CHARS_FOR_LANGUAGE:
        return ""
    try:
        import py3langid

        code, _score = py3langid.classify(text)
        return str(code)
    except Exception as exc:  # noqa: BLE001 — a guess that fails is just a blank
        logger.info("pdf_epub: language detection unavailable (%s)", exc)
        return ""


# The longest a title read off page one may run. A paper's own three are 127,
# 118 and 140 characters; a body paragraph on the same page is 400-900. The
# bound is there so a page whose largest type IS its body type — a typescript,
# a letter — offers its first paragraph and is refused, not so a long title is.
PAGE_ONE_TITLE_MAX_CHARS = 300


def page_one_title(book: ExtractedBook) -> str:
    """The title as the paper itself prints it, or ``""``.

    **The first block on page one set in the largest type that page uses.** One
    sentence, and it is right on all three of the measured papers even though
    they agree on nothing else: two set their title far above the body (24pt
    against 9.8, 16.9 against 9.5) and the third sets it at the body size in
    bold, above a masthead in 10pt — so "largest on the page" finds it there
    too, while "larger than the body" would not.

    Only offered for a paper, and only when the PDF's own Title field is empty.
    That field is a deliberate statement by the producer and outranks a reading
    of the page; measured across 20 corpus books, though, 8 carried nothing at
    all — and a paper then landed in the library named after its filename, which
    for one of these was `91714AD4-9AE6-11F1-8E16-D2BA22A280F5`.
    """
    block = page_one_title_block(book)
    return _WS_RE.sub(" ", block.text).strip() if block else ""


def page_one_title_block(book: ExtractedBook) -> Block | None:
    """The block `page_one_title` reads, so the container can also mark it up."""
    first_page = [b for b in book.blocks if b.page == book.blocks[0].page] \
        if book.blocks else []
    if not first_page:
        return None
    largest = max(b.size for b in first_page)
    if not largest:
        return None
    for block in first_page:
        if abs(block.size - largest) > 0.6:
            continue
        text = _WS_RE.sub(" ", block.text).strip()
        # The same two refusals a heading gets: something with no letters in it
        # is a folio or a rule, and something the length of a paragraph is one.
        if not any(c.isalpha() for c in text):
            continue
        return block if len(text) <= PAGE_ONE_TITLE_MAX_CHARS else None
    return None


# A reference list is carried across untranslated, and this is the whole of how
# it is found: a block whose ENTIRE text is one of these labels. Exact match on
# the normalised block, never a substring — `jtph` says "two philosophical
# references" in its body, and a paper that discusses bibliographies would lose
# its second half to a substring rule.
#
# Written flat rather than per-language because the match has to survive being
# wrong about the source language, and an exact match on a one-to-three-word
# label does not collide across languages. Absent on purpose: "notes",
# "anmerkungen", "noter" and their kin — endnotes carry an author's prose, not
# citations, and are worth paying to translate. "Further reading" likewise: it
# is a recommendation, and the sentence around each title is the author's.
_BIBLIOGRAPHY_LABELS: frozenset[str] = frozenset({
    # English
    "references", "reference list", "list of references", "bibliography",
    "select bibliography", "selected bibliography", "works cited",
    "literature cited", "cited literature",
    # Swedish / Danish / Norwegian
    "referenser", "referanser", "referencer", "källor", "kilder",
    "källförteckning", "litteraturförteckning", "litteraturlista",
    "litteraturliste", "litteratur", "bibliografi",
    # German
    "literaturverzeichnis", "quellen", "quellenverzeichnis",
    "quellen und literatur", "bibliographie", "bibliografie",
    # French
    "références", "références bibliographiques", "ouvrages cités",
    "bibliographie sélective",
    # Spanish / Portuguese
    "referencias", "referencias bibliográficas", "bibliografía",
    "obras citadas", "referências", "referências bibliográficas",
    # Italian
    "bibliografia", "riferimenti", "riferimenti bibliografici", "opere citate",
    # Dutch
    "referenties", "literatuur", "geraadpleegde literatuur",
    # Finnish
    "lähteet", "lähdeluettelo", "kirjallisuus",
    # Polish / Czech / Slovak
    "piśmiennictwo", "literatura", "seznam literatury", "zoznam literatúry",
    "použitá literatura",
    # Russian / Ukrainian
    "литература", "библиография", "список литературы", "источники",
    "література", "бібліографія", "список літератури",
    # Hungarian / Romanian / Turkish / Greek
    "irodalom", "irodalomjegyzék", "hivatkozások",
    "bibliografie şi referinţe", "referințe", "kaynakça", "kaynaklar",
    "βιβλιογραφία", "αναφορές",
    # CJK / Korean / Arabic / Hebrew / Indonesian
    "参考文献", "參考文獻", "引用文献", "참고문헌",
    "المراجع", "قائمة المراجع", "ביבליוגרפיה", "מקורות",
    "daftar pustaka", "referensi",
})

# A numbered paper writes "6. References"; a Roman-numbered one "VI. References".
_LABEL_LEAD_RE = re.compile(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.):]?\s+")
_LABEL_TRAIL_RE = re.compile(r"[\s.:;·—–\-]+$")

# Above this share of the paper's words, the label was not a reference list.
#
# The backstop for the one failure that is silent. Every other way this rule can
# be wrong shows itself — a missed list is a bill, an over-long one is visible in
# the receipt — but a label matched in the MIDDLE of a paper ships everything
# after it untranslated, and a reader who opens the book sees a translation that
# simply stops. Measured on the three papers the rule was written against, the
# reference list is 15.0%, 10.1% and 17.7% of the document's words, so half the
# paper is 2.8x the largest real case and still refuses anything that would
# carry most of it.
MAX_VERBATIM_WORD_SHARE = 0.5


def _normalize_label(text: str) -> str:
    """A block's text reduced to what `_BIBLIOGRAPHY_LABELS` is written in."""
    label = _WS_RE.sub(" ", text).strip()
    label = _LABEL_LEAD_RE.sub("", label)
    return _LABEL_TRAIL_RE.sub("", label).casefold()


def bibliography_start(book: ExtractedBook) -> int | None:
    """Index of the first block the reference list owns, or ``None``.

    **Everything from there to the end of the document**, not to the next
    heading. Measured on all three papers: `jtph` ends at its last entry, and
    the other two carry a handful of publisher blocks after theirs — an "How To
    Cite This Article" citation, a CC-BY notice, a "Publisher's note". Stopping
    at the next heading would rescue four blocks in one paper and three in
    another, and both are apparatus the app already declines to translate
    elsewhere (`_BOILERPLATE_TITLE_STEMS` covers exactly this text when a
    publisher gives it its own chapter). Running to the end is the simpler rule
    and its errors all fall on the same side.

    Stopping at a heading is also the more DANGEROUS rule, which is the real
    reason. A humanities bibliography routinely subdivides — "Primary Sources",
    "Secondary Literature", "Archival Material" — and a rule that stops at the
    first of those carries one group and bills the rest, on exactly the papers
    with the longest reference lists. Across the three measured papers there is
    not one heading or crosshead inside a reference list; the only two that occur
    anywhere after a list are `agatheos`'s publisher apparatus, and one of those
    two is itself a citation. What running to the end does cost is an appendix
    printed AFTER the references: it would ship untranslated. None of the three
    papers has one, and the receipt (`references_carried`) is where that would
    show.

    The label block ITSELF is not included, and that is the point of returning
    the index after it: "References" is a signpost in the reader's language, and
    a Swedish translation whose last section is headed *References* has stopped
    one block too early. The entries under it are titles of works that exist
    under those titles; the word above them is not.

    ``None`` when no label matches, when the label is the last block, or when
    the tail would exceed `MAX_VERBATIM_WORD_SHARE`.
    """
    return _bibliography_start_of(book.blocks)


def _bibliography_start_of(blocks: list[Block]) -> int | None:
    """`bibliography_start` over a bare block list — see it for the rules."""
    hits = [i for i, b in enumerate(blocks)
            if _normalize_label(b.text) in _BIBLIOGRAPHY_LABELS]
    if not hits:
        return None
    # The LAST match, not the first. A paper that discusses bibliographies can
    # head a section "Bibliography" halfway down and still end with its own
    # reference list; the list is the one at the bottom.
    start = hits[-1] + 1
    if start >= len(blocks):
        return None
    total = sum(len(b.text.split()) for b in blocks)
    carried = sum(len(b.text.split()) for b in blocks[start:])
    if not total or carried / total > MAX_VERBATIM_WORD_SHARE:
        logger.info(
            "pdf_epub: refusing bibliography at block %d — %d of %d words "
            "(%.0f%%) is over the %.0f%% ceiling",
            start, carried, total, 100 * carried / max(total, 1),
            100 * MAX_VERBATIM_WORD_SHARE,
        )
        return None
    return start


# A journal's own apparatus, matched on what the block SAYS rather than where it
# sits, for the ones that sit inside the body flow. Each pattern names a thing
# that is never the author's prose: an identifier, a licence, a date stamp.
#
# The patterns themselves live in `pdf_extract.APPARATUS_PATTERNS`, because the
# note deferral needs the same answer one stage earlier — see `is_apparatus_text`
# for the argument that lets a list of patterns decide anything here at all.

# A folio is a block with no letters in it. Bounded by length and by digits-only
# so it cannot reach a table cell or an equation — `bmc` carries rows like
# "60.2 69.7", which are neither.
_FOLIO_MAX_CHARS = 4


def _is_folio(block: Block) -> bool:
    """A page number that survived as a block of its own.

    Dropped rather than carried, and that is the one deletion in this module, so
    here is the argument for it. `find_furniture` already DELETES exactly these:
    digits normalise to ``#`` in `_normalise_furniture`, so a folio is one
    recurring line and gets struck with the running heads. On the measured paper
    it strikes 17 of 23, and the six survivors are pages where the folio stands
    1.8-2.2pt clear of the last footnote against a margin band of 6.0pt — the gap
    test misses, not the concept. So this is not a new policy about page numbers;
    it is the existing one reaching the pages where its geometry misfired.

    An aside is exempt because a deferred table arrives as one block per cell.
    """
    text = block.text.strip()
    return (bool(text) and not block.aside
            and len(text) <= _FOLIO_MAX_CHARS and text.isdigit())


def _masthead_end(blocks: list[Block]) -> int:
    """How many blocks stand above the paper's own title on page one.

    Everything printed above a paper's title is the journal speaking, not the
    author: the publication's name, the volume and page range, an ISSN, a DOI, a
    copyright line, a section label, an access badge. Measured on the three
    papers, what sits above the title is 5 blocks, 2 and 1 — and the only one of
    those eight that is the author's is a byline, whose name should not be
    translated either.

    The title is the anchor for the reason `page_one_title_block` exists: a paper
    has exactly one title and it is the largest type on its first page. A book
    has a title PAGE with no body on it, which is why this is offered only to a
    paper.
    """
    if not blocks:
        return 0
    first_page = blocks[0].page
    page_one = [b for b in blocks if b.page == first_page]
    largest = max((b.size for b in page_one), default=0.0)
    if not largest:
        return 0
    for i, b in enumerate(blocks):
        if b.page != first_page:
            break
        if abs(b.size - largest) > 0.6:
            continue
        text = _WS_RE.sub(" ", b.text).strip()
        if not any(c.isalpha() for c in text):
            continue
        return i if len(text) <= PAGE_ONE_TITLE_MAX_CHARS else 0
    return 0


def _is_apparatus(block: Block) -> bool:
    """Whether this block is the journal's apparatus rather than the paper."""
    return is_apparatus_text(block.text)


def carry_verbatim(blocks: list[Block]) -> frozenset[int]:
    """Every block index a paper must not pay to have translated.

    Three sources, one answer, because the container only needs to know whether a
    block is translated — not which of the three said so:

      * the masthead above the title (`_masthead_end`),
      * the journal's apparatus wherever it sits (`_is_apparatus`),
      * everything from the reference list on (`bibliography_start`).
    """
    out = set(range(_masthead_end(blocks)))
    out.update(i for i, b in enumerate(blocks) if _is_apparatus(b))
    start = _bibliography_start_of(blocks)
    if start is not None:
        out.update(range(start, len(blocks)))
    return frozenset(out)


# Slack, in points, when two blocks are asked whether they are set in the same
# type. Same number `_masthead_end` compares a title's size with, and for the
# same reason: a typesetter's 12.96pt and 13pt are one size.
SECTION_SIZE_TOLERANCE = 0.6
# "1.1", "2.3.4", "1.1)" — a number with more than one component is the author
# saying, on the page, that this heading sits UNDER another one. A single
# component ("2. INTRODUCING THE SOLUTION") says nothing about depth and is not
# read either way; size answers that question better than a full stop does.
_SUBSECTION_RE = re.compile(r"^\d+(?:\.\d+)+[.)]?\s")
# The longest a block may be and still be offered as a section opener, matching
# the cap `pdf_extract._looks_like_heading` allows a display-face heading.
SECTION_MAX_CHARS = 135


def _section_offerable(blocks: list[Block], masthead: int,
                       title_index: int | None,
                       verbatim: frozenset[int]) -> "Callable[[int, Block], bool]":
    """Whether a block may be offered as a section start at all.

    Returned as a predicate rather than a list because `section_starts` asks it
    of PARAGRAPHS too, in the sweep that recovers a heading the extractor could
    not see. One definition, two readers — `heading_levels` must not be able to
    call something a heading that `section_starts` would refuse.

    The BYLINE is never one. It stands directly under the title and it carries
    the author's affiliation mark — a raised digit, which is what separates it
    from a section heading that merely happens to be numbered: `jtph` sets its
    sections "1 …", "2 …" and `thesis` its "1. BACKGROUND", and none of those
    digits is raised, while both papers with a byline raise theirs ("Jacques J.
    Rozenberg¹", "Alida Naudé¹* and Juan Bornman¹").

    One of those bylines is set at the body size, alone on its line and centred,
    which is a heading by every test `pdf_extract._looks_like_heading` has — so
    it opened a chapter of its own holding nothing but the author's name.
    Position alone would not do: a paper whose first section really does begin
    under its title would lose it.
    """
    from app.pdf_extract import note_references

    byline = None
    if title_index is not None and title_index + 1 < len(blocks) \
            and note_references(blocks[title_index + 1].text):
        byline = title_index + 1

    def offerable(index: int, block: Block) -> bool:
        text = _WS_RE.sub(" ", block.text).strip()
        return (index >= masthead and index != title_index and index != byline
                and index not in verbatim
                and bool(text) and len(text) <= SECTION_MAX_CHARS
                and any(c.isalpha() for c in text)
                and not _SUBSECTION_RE.match(text))

    return offerable


def _section_candidates(blocks: list[Block], masthead: int,
                        title_index: int | None,
                        verbatim: frozenset[int]) -> list[int]:
    """Every block that could open a section, in order."""
    offerable = _section_offerable(blocks, masthead, title_index, verbatim)
    return [i for i, b in enumerate(blocks)
            if b.kind in ("heading", "crosshead") and offerable(i, b)]


def section_starts(blocks: list[Block], *, masthead: int = 0,
                   title_index: int | None = None,
                   verbatim: frozenset[int] = frozenset(),
                   bibliography: int | None = None,
                   level: float | None = None) -> list[int]:
    """Block indices that open a TOP-LEVEL section of a paper, in order.

    Empty when the paper states no section structure this can read — and an
    empty answer is what keeps `build_epub` writing the single document it has
    always written. Nothing here guesses at a level; every branch reads
    something the typesetter put on the page.

    **Rank comes from SIZE, and the level-1 size is the largest one that more
    than one heading shares.** Measured across the four papers on disk, that
    single sentence separates them all. `thesis` sets its numbered sections at
    13pt over a 12pt body and its subsections at the body size, so 13pt has four
    members and 12pt has eight: the four are the chapters. `bmc` sets IMRaD at
    10.3 and its subheadings at 9.2 — Background/Methods/Results/Discussion
    against "Study design and participants", "Data analysis" — with no numbering
    anywhere to read instead. `jtph` and `agatheos` set every section heading at
    one size, which is the truth about those papers: they have one level, and
    all of them are chapters.

    The "more than one" is not decoration. A paper's title is the largest type
    on page one and it is EXCLUDED by index — but `thesis` prints its title
    twice, once in Swedish, and the second one is a heading at the title's own
    size that no index excludes. Alone at 16pt it would have been the only
    level-1 heading in the document and the paper would have come out in two
    chapters, both of them wrong. A rank a document uses once is not a rank.

    Two signals correct the size where size cannot speak:

      * **the author's own numbering**, which outranks it. A heading numbered
        "1.1" is under "1" whatever it is set in, so it is dropped from the
        candidates before sizes are counted — cheap insurance against a paper
        that sets both levels alike, which none of the four does;
      * **the reference list**, which Libyx has already located for its own
        reasons (`bibliography_start`). `thesis` sets "References" at the body
        size, one rank below its other sections, and it is a section all the
        same. It is added rather than measured.

    Then one sweep back over the prose. A block set in a size this document
    reserves for its section headings, short and standing alone, is a section
    heading that the extractor could not see — and there is exactly one shape
    that produces those: a section heading printed directly above its own first
    SUBSECTION heading, where `pdf_extract._crosshead_ends` cannot fire because
    its whole test is that the body resumes on the next line. That is how "1.
    BACKGROUND" was delivered as a paragraph while "2. INTRODUCING THE SOLUTION"
    and "3. THE ANSWER", set identically, were not. The sweep is fenced by the
    same evidence that made the rank: it can only promote INTO a size at least
    two confirmed headings already occupy, and only when that size is above the
    body's, so a document whose headings are set at the body size — `agatheos` —
    is never swept at all. On `bmc` it recovers "Results", the one IMRaD heading
    the extractor had missed.

    Finally, a start whose whole section is its own opening block is dropped: a
    section with nothing in it is not a section, it is a line the sweep read too
    generously. That is `bmc`'s "Keywords Ethical sensitivity, …", set in the
    heading size because the journal sets it there, which rejoins the abstract
    it was printed under.
    """
    offerable = _section_offerable(blocks, masthead, title_index, verbatim)
    candidates = _section_candidates(blocks, masthead, title_index, verbatim)
    if not candidates:
        return []
    ranks: dict[float, list[int]] = {}
    for i in candidates:
        ranks.setdefault(round(blocks[i].size, 1), []).append(i)
    shared = [size for size, members in ranks.items() if len(members) >= 2]
    if not shared:
        return []
    # `level` lets a caller that can JUDGE the answer ask for a level other than
    # the top one. Nothing that reads a paper passes it — a paper's rank is the
    # largest shared size and four papers say so. `accepted_book_sections` does,
    # because a book has a cover: see its own note.
    level_one = max(shared) if level is None else level
    starts = {i for i in candidates
              if abs(blocks[i].size - level_one) <= SECTION_SIZE_TOLERANCE}
    body_size = _dominant_size(blocks)
    if level_one > body_size + SECTION_SIZE_TOLERANCE:
        starts.update(i for i, b in enumerate(blocks)
                      if b.kind == "paragraph" and offerable(i, b)
                      and abs(b.size - level_one) <= SECTION_SIZE_TOLERANCE)
    if bibliography is not None and bibliography - 1 >= 0:
        starts.add(bibliography - 1)
    ordered = sorted(starts)
    return [i for k, i in enumerate(ordered)
            if k + 1 >= len(ordered) or ordered[k + 1] > i + 1]


def heading_levels(blocks: list[Block], *, masthead: int = 0,
                   title_index: int | None = None,
                   verbatim: frozenset[int] = frozenset()) -> list[float]:
    """The heading sizes more than one heading shares, largest first.

    The ranks `section_starts` builds, offered to a caller that wants to try
    more than the top one. Same candidate rule, so the two cannot disagree
    about what a heading is — which is the whole reason this is not a second
    copy of the filter.
    """
    candidates = _section_candidates(blocks, masthead, title_index, verbatim)
    ranks: dict[float, list[int]] = {}
    for i in candidates:
        ranks.setdefault(round(blocks[i].size, 1), []).append(i)
    return sorted((size for size, members in ranks.items() if len(members) >= 2),
                  reverse=True)


# ── The same reading, offered to a BOOK ─────────────────────────────────────
#
# `section_starts` was written for papers and calibrated on four of them. A book
# is a different document and the answer has to be checked before it is used, so
# the gate below is the calibration — measured over the 55 readable book PDFs on
# disk, in book mode, with `section_starts` asked what it saw:
#
#   accepted 27 · rejected 28 (of which 15 proposed 0 or 1 section, which is
#   today's answer anyway, so the gate changes nothing for them)
#
# Every rejection is a real one. Three ways a paper's rule fails on a book:
#
#   n too high      — 306 sections on a 126 000-word book, 148 of them under
#                     200 words: the book sets its sub-sub-headings at the size
#                     its chapters use, and every one of them became a chapter.
#                     Also 123 and 108.
#   tiny share      — 77% of one book's "chapters" are under 200 words. A
#                     200-word chapter is a subheading with a paragraph under
#                     it, whatever size it is printed at.
#   head share      — 84% of one book sits BEFORE its first proposed cut. A
#                     split that leaves most of the book in one lump has not
#                     read the book's structure; it has found three headings
#                     near the end.
#
# The thresholds sit in the gap the corpus actually leaves. Accepted books run
# 2–53 sections with at most 16% tiny and at most 7% before the first cut;
# rejected ones start at 22% tiny, 25% head and 108 sections. Nothing lands
# between, so no book is decided by a rounding.
MAX_BOOK_SECTIONS = 80
MAX_BOOK_HEAD_SHARE = 0.20
MAX_BOOK_TINY_SHARE = 0.20
#: A section shorter than this is a subheading with a paragraph under it.
BOOK_TINY_SECTION_WORDS = 200


def accepted_book_sections(blocks: list[Block]) -> list[int]:
    """`section_starts` for a BOOK, or `[]` when its answer cannot be trusted.

    Empty is the ordinary answer and costs nothing: the conversion writes the
    single document it has always written, and Detect chapters asks its own
    question afterwards. What this adds is the case where the book states its
    structure in type — which is most of a printed book — and Libyx was
    throwing that away and then guessing at it from wording.

    Read `MAX_BOOK_*` above for what the thresholds are and what each of them
    rejects. They are a corpus measurement, not a taste.

    **A book has a COVER, and a paper does not.** That is the one place the
    paper's rank fails on a book for a reason the gate cannot see: `Gödel's
    Proof` sets its author over two lines in 82pt, so 82pt is a size two
    headings share and it wins the rank outright — and its two members are
    adjacent blocks, so the collapse inside `section_starts` reduced them to a
    single start and the book was refused for proposing fewer than two. Its
    title page then offers 40pt, twice, and those two open a four-word section.
    The book's real level is 18pt, shared by ten headings, and nothing ever
    reached it. An author's name set on two lines is not an unusual cover.

    So the levels are tried in turn, largest first, and the FIRST one that
    passes every gate below is the answer. That is not a new judgement: each
    level is judged by the same three measured thresholds the single answer was
    always judged by. A book whose top level already passes is decided on the
    first turn and cannot change; only a book that was being refused outright
    can now find a level further down.
    """
    words = [len(b.text.split()) for b in blocks]
    total = sum(words)
    if not total:
        return []

    def accepts(starts: list[int]) -> bool:
        if len(starts) < 2 or len(starts) > MAX_BOOK_SECTIONS:
            return False
        if sum(words[: starts[0]]) / total > MAX_BOOK_HEAD_SHARE:
            return False
        tiny = 0
        for k, start in enumerate(starts):
            end = starts[k + 1] if k + 1 < len(starts) else len(blocks)
            if sum(words[start:end]) < BOOK_TINY_SECTION_WORDS:
                tiny += 1
        return tiny / len(starts) <= MAX_BOOK_TINY_SHARE

    for level in heading_levels(blocks):
        starts = section_starts(blocks, level=level)
        if accepts(starts):
            return starts
    return []


#: A chapter number is a numeral and nothing else. Bounded the way `_is_folio`
#: is bounded, and for the same reason: so it cannot reach a table cell.
_CHAPTER_NUMBER_RE = re.compile(r"\d{1,3}")


def chapter_openings(blocks: list[Block], starts: list[int]) -> list[int]:
    """Where each accepted section OPENS, which is not always its title.

    A printed book commonly sets the chapter NUMBER above the chapter's name, in
    the largest type on the page — and a numeral is not a heading, because
    `_looks_like_heading` refuses a block with no letters in it (a folio, a page
    number and a rule of dots all meet every other test a heading has). So the
    numeral arrives as an ordinary paragraph standing immediately above the
    title, and the cut, which is made AT the title, leaves it as the last
    paragraph of the chapter before: Marlow's *Rule by Many* ends its Democracy
    chapter on a paragraph reading "2", eleven times over.

    The numeral is claimed only where all four things hold — it is the block
    directly above the title, on the same page, nothing but digits, and set no
    smaller than the title it stands over. That last one is what keeps this off
    a stray folio: a page number that survived is set in the body's size or
    under it, never in the chapter title's.

    Returned as the place the boundary is MARKED, separately from the title that
    is ranked `<h1>`, because the two are different questions and the readers
    downstream ask them separately — see `blocks_to_xhtml` and
    `chapter_detect.ranked_heading_boundaries`.
    """
    out = []
    for start in starts:
        above = blocks[start - 1] if start else None
        if above is not None and above.page == blocks[start].page \
                and _CHAPTER_NUMBER_RE.fullmatch(above.text.strip()) \
                and above.size >= blocks[start].size:
            out.append(start - 1)
        else:
            out.append(start)
    return out


def _dominant_size(blocks: list[Block]) -> float:
    """The size most of this document is set in — its body."""
    tally: dict[float, int] = {}
    for block in blocks:
        tally[round(block.size, 1)] = tally.get(round(block.size, 1), 0) + 1
    return max(tally, key=lambda size: tally[size]) if tally else 0.0


# ── The notes ───────────────────────────────────────────────────────────────

def note_groups(blocks: list[Block]) -> list[tuple[str | None, list[int]]]:
    """Every footnote in the paper as ``(number, block indices)``, in order.

    A note is one note however many blocks the page broke it into. A new one
    begins where a note-kind block opens with a label and nowhere else, so the
    block quote that runs on inside note 40 stays inside note 40 instead of
    becoming a nameless fragment at the foot of the chapter — 9 of `thesis`'s 70
    note blocks and 1 of `agatheos`' 18 are continuations of the note above.

    …and a fragment that opens with a NUMBER can be a continuation too, where
    the paper sets its labels at the note's own size and there is nothing to
    tell the two apart in the text. See `_unnumbered_run_on` for the two things
    that do.

    Reads `Block.aside_kind`, not `Block.aside`. Three different rules defer a
    line and they all set the same flag; on the two-column journal article 30 of
    36 aside blocks are table cells and figure captions, and carrying those to
    the foot of the chapter would take the paper's tables with them.
    """
    from app.pdf_extract import note_label

    by_page: dict[int, list[int]] = {}
    for index, block in enumerate(blocks):
        if block.aside_kind == "note":
            by_page.setdefault(block.page, []).append(index)

    groups: list[tuple[str | None, list[int]]] = []
    for index, block in enumerate(blocks):
        if block.aside_kind != "note":
            continue
        label = note_label(block.text)
        previous = groups[-1][1][-1] if groups else None
        turned = previous is not None and \
            _over_the_page_turn(blocks, by_page, previous, index)
        if previous is not None and (
                (label is None
                 and (_adjacent_note(blocks, previous, index) or turned))
                or (turned and _unnumbered_run_on(blocks[previous], block))):
            groups[-1][1].append(index)
        else:
            groups.append((label, [index]))
    return groups


def _unnumbered_run_on(prev: Block, block: Block) -> bool:
    """Is `block`'s opening number the rest of `prev`'s sentence, not a label?

    Asked only across the page turn, where `_over_the_page_turn` has already
    established the shape and the column. A paper that raises its note labels
    answers this by itself — a run-on opens with an ordinary word and
    `note_label` returns None, which is the path above. The paper that does not
    raise them cannot: its note 18 runs off page 8 with "…see the letter to
    Husserl dated" and page 9's note area opens "24 December 1911, in which
    Lask states…", which has exactly the shape of note 24 and reads as it.

    Two things say otherwise, and neither is the number.

    * `prev` was still FULL when the page ran out. Every one of that paper's
      other fourteen page turns leaves a note ended short — a citation, a page
      range, a closing full stop — and this one leaves a line 4.0pt off a
      383.9pt measure.
    * and the number is not RAISED. That is the whole of the safety here,
      because the geometry alone cannot do it: the other paper ends a note
      4.6pt short of ITS measure at one page turn and the next page really does
      open with note 17. 4.0 against 4.6 — there is no threshold between them,
      and the typesetter's own raised 17 is what settles it.
    """
    from app.pdf_extract import _RAISED_LABEL_RE

    return prev.ends_full and not _RAISED_LABEL_RE.match(block.text.lstrip())


def _adjacent_note(blocks: list[Block], previous: int, index: int) -> bool:
    """Is `index` still inside the note run that `previous` belongs to?

    Only the blocks between them are consulted — a note-kind block separated
    from the last one by prose is a new note whose label went unread, not the
    continuation of something a page and a half earlier.
    """
    return all(blocks[i].aside_kind == "note" for i in range(previous + 1, index))


def _over_the_page_turn(blocks: list[Block], by_page: dict[int, list[int]],
                        previous: int, index: int) -> bool:
    """…or is `index` the rest of `previous`, printed on the next page?

    A note that does not fit runs on into the next page's note area, and the
    deferral puts each page's notes at the end of THAT page — so the two halves
    arrive with a whole page of prose between them and `_adjacent_note` says no.
    The second half then became a note of its own with no number, standing at
    the foot of the chapter with nothing linking to it. One in each of three
    papers.

    Three things have to hold, and the third is what stops it being a guess:

    * the second half is the FIRST note on its page and the first half is the
      LAST note on the page before, which is the only shape a run-on can have;
    * the pages are consecutive — never "something a page and a half earlier",
      which is what `_adjacent_note` exists to refuse;
    * and the second half stands in its own page's NOTE COLUMN. That is the
      measurement that decides it. One paper's note area opens with a displayed
      quotation the deferral swallowed out of the body — same size, same page,
      nameless, and continuing nothing — and it is set 17pt inside the column
      its page's real notes are set to (76.5 against 59.5), while both genuine
      run-ons match their column exactly (70.8 and 70.9, to the point).
    """
    prev, block = blocks[previous], blocks[index]
    if block.page != prev.page + 1:
        return False
    here, before = by_page.get(block.page, []), by_page.get(prev.page, [])
    if here[:1] != [index] or before[-1:] != [previous]:
        return False
    # Its own page's other notes, and the note it would continue only when there
    # are none — a page whose margin has shifted says more about the column than
    # the page before it does.
    column = [blocks[i].left for i in here[1:]] or [prev.left]
    return any(abs(block.left - edge) <= INSET_MEASURE_TOLERANCE for edge in column)


def split_adjacent_refs(blocks: list[Block],
                        groups: list[tuple[str | None, list[int]]]) -> list[Block]:
    """Two markers set side by side, with nothing between them, are two notes.

    The typesetter of one paper cites notes 33 and 34 at the same point and sets
    them touching — four raised digits, and measured on the glyphs the gaps
    between them are −0.03, −0.03 and −0.03 points. There is no geometry to read
    here; the only evidence that "3334" is two numbers is that the paper has a
    note 33 and a note 34 and nothing else pointing at either.

    So that is what is read. A fenced run that is not itself a note's number is
    split when it can be partitioned into note numbers **that no other reference
    claims**, and only when exactly one such partition exists. Restricting the
    parts to unclaimed notes is what makes the answer unique: "3334" also reads
    as 3-3-3-4 and as 3-33-4, but notes 3, 4 and 33 are already spoken for, and
    only 33 and 34 are waiting for a marker. The rule can therefore only ever
    link a note that would otherwise have no link at all, and can never take a
    reference away from another note.

    Left alone otherwise, which is the behaviour this replaces: the fence is
    stripped downstream and the reader sees the digits as printed.
    """
    from app.pdf_extract import _NOTE_MARK_RUN_RE, note_references

    labels = [label for label, _members in groups if label]
    once = {label for label in labels if labels.count(label) == 1}
    inside = {i for _label, members in groups for i in members}
    claimed = {number for index, block in enumerate(blocks) if index not in inside
               for number in note_references(block.text)}
    orphans = once - claimed
    if not orphans:
        return blocks

    def one(match: "re.Match[str]") -> str:
        run = match.group(1)
        if run in once:
            return match.group(0)
        found = _partitions(run, orphans)
        if len(found) != 1:
            return match.group(0)
        return "".join(f"{NOTE_MARK_OPEN}{part}{NOTE_MARK_CLOSE}"
                       for part in found[0])

    out = list(blocks)
    for index, block in enumerate(blocks):
        if index in inside:
            continue
        text = _NOTE_MARK_RUN_RE.sub(one, block.text)
        if text != block.text:
            out[index] = _replace(block, text=text)
    return out


def _partitions(run: str, allowed: set[str]) -> list[list[str]]:
    """Every way to read ``run`` as two or more of ``allowed``, up to two.

    Stops at two because the caller only asks whether the answer is unique, and
    a run of six digits has more readings than are worth enumerating.
    """
    found: list[list[str]] = []

    def walk(rest: str, so_far: list[str]) -> None:
        if len(found) > 1:
            return
        if not rest:
            if len(so_far) >= 2:
                found.append(list(so_far))
            return
        for take in (1, 2, 3):
            head = rest[:take]
            if len(head) == take and head in allowed:
                walk(rest[take:], [*so_far, head])

    walk(run, [])
    return found


def note_anchors(blocks: list[Block],
                 groups: list[tuple[str | None, list[int]]]) -> dict[int, int]:
    """Which prose block each note hangs off — its group index to that block.

    The reference decides, not the page: a note printed at the foot of page 12
    belongs to the section its MARKER stands in, because an EPUB pops a footnote
    up only when the note and the link that opens it are in the same document.

    A number that the prose raises exactly once is a match. Measured across the
    three papers that have footnotes at all: **95 of 98 numbered notes** are
    referred to exactly once — `thesis` 61/63, `agatheos` 17/17, `jtph` 17/17.
    Anything else — no marker, or the same number raised twice — falls back to
    where the note was printed, which is the behaviour this replaces and cannot
    be worse than.
    """
    from app.pdf_extract import note_references

    seen: dict[str, list[int]] = {}
    inside = {i for _label, members in groups for i in members}
    for index, block in enumerate(blocks):
        if index in inside:
            continue
        for number in note_references(block.text):
            seen.setdefault(number, []).append(index)
    out: dict[int, int] = {}
    for position, (label, members) in enumerate(groups):
        where = seen.get(label or "", [])
        out[position] = where[0] if len(where) == 1 else members[0]
    return out


def build_metadata(path: str | Path, book: ExtractedBook,
                   mode: str = "book") -> BookMetadata:
    """Decide what the synthesized EPUB will claim to be."""
    path = Path(path)
    title, author = read_pdf_metadata(path)
    title_source = "pdf_metadata"
    if not title and mode == "article":
        title = page_one_title(book)
        title_source = "page_one" if title else title_source
    if not title:
        title = _title_from_filename(path)
        title_source = "filename"
    language = detect_language(book.blocks)
    language_source = "detected" if language else "unknown"
    return BookMetadata(title=title, author=author, language=language or "und",
                        title_source=title_source, language_source=language_source)


def image_hrefs(images: list[PageImage]) -> dict[int, str]:
    """Where each picture will live inside the EPUB, keyed by object identity.

    Computed once and handed to both the manifest and the markup, so the two can
    never disagree about a filename.
    """
    return {id(image): f"images/img{n:04d}{image.extension}"
            for n, image in enumerate(images)}


def interleave(blocks: list[Block], images: list[PageImage]) -> list:
    """Blocks with each page's pictures at the head of that page's text.

    **Pictures go at the top of their page rather than at their exact height,
    and that is a decision, not an approximation to tidy up later.** The blocks
    arrive already in reading order, and on a multi-column page that order is
    not the same as top-to-bottom: a block at the top of column two sits higher
    on the page than one at the foot of column one, yet is read after it.
    Re-sorting by height to place a picture precisely would therefore scramble
    the very column order §17 was built to get right. The output is reflowable,
    where "the top of the page" is only a position in a stream anyway, so the
    precision that would cost that is not worth having.

    A picture on a page carrying no text at all — a full-page plate — still
    appears, in page order, rather than being dropped.
    """
    pending = sorted(images, key=lambda i: (i.page, -i.top))
    out: list = []
    seen_pages: set[int] = set()
    k = 0
    for block in blocks:
        while k < len(pending) and pending[k].page < block.page:
            out.append(pending[k])
            k += 1
        if block.page not in seen_pages:
            seen_pages.add(block.page)
            while k < len(pending) and pending[k].page == block.page:
                out.append(pending[k])
                k += 1
        out.append(block)
    out.extend(pending[k:])
    return out


def blocks_to_xhtml(blocks: list[Block], title: str,
                    images: list[PageImage] | None = None,
                    hrefs: dict[int, str] | None = None,
                    crosshead_tag: str = "p",
                    inset_tag: str = "p",
                    verbatim: frozenset[int] = frozenset(),
                    notes: "list[tuple[str | None, list[Block]]] | None" = None,
                    chapter_starts: frozenset[int] = frozenset(),
                    chapter_marks: frozenset[int] | None = None) -> str:
    """One XHTML document whose body children ARE the blocks.

    Flat on purpose. ``chapter_detect.iter_content_children`` partitions on the
    direct children of ``<body>``, so a per-paragraph wrapper would collapse the
    whole book into a single partition unit and the chapter detector would have
    nothing to cut at. A picture is written as a bare ``<img>`` at that same
    level for the same reason — and, usefully, because the translator's block
    selector does not match ``<img>`` at all, so a picture is never a block, is
    never sent to a model, and is never paid for.

    ``inset_tag`` is the same question about a block whose every line was pulled
    in from the page's margin — a quotation set as its own block. It is refused
    on a block already carried verbatim, where the shape is a bibliography's
    hanging indent rather than a quotation, and where the tag would decorate
    something no reader is meant to read as somebody's quoted words.

    A book asks for ``<blockquote>`` as a paper does, and that is a CHANGE: the
    tag waited on a measurement that a reader's report finally forced. A book
    set an epigraph of seven one-line clauses in italic, indented, and got seven
    sentences of running prose — the words all present and the shape gone, which
    reads as text missing even though the word count is exact. `<p>` is what
    made it read that way, because `<p>` is what the prose around it uses.
    Bare ``<blockquote>`` is a block to `translator._find_paragraphs`
    (``//x:blockquote[not(.//x:p)]``), so the quotation is translated and billed
    exactly as the `<p>` was.

    ``crosshead_tag`` is the caller's answer to what a subheading inside a piece
    should be, and it defaults to the ``<p>`` this has always written. Magazine
    mode raises it to ``<h2>``: an issue arrives already divided into articles,
    so nothing downstream has to rediscover its structure from the markup.
    A book stays on ``<p>`` until that is measured — the monolith is the one
    document `chapter_detect` reads, and `epub._chapter_title_from_content`
    takes the FIRST h1/h2/h3 in a document as its title, so a book whose own
    chapter titles are not headings would start naming chapters after their
    subheadings. Same block, same index, same text either way; only the tag
    differs, and both are in the translator's block selector, so neither the
    payload nor the bill changes.

    ``verbatim`` is the set of block indices that are NOT to be translated —
    `carry_verbatim`'s answer. Those blocks keep their tag, their place and
    their position among ``<body>``'s children, and gain one attribute:
    ``data-libyx-verbatim``. An attribute rather than a wrapper element, for the
    reason the two structural details in this module's docstring are documented
    — a ``<section>`` around the reference list would collapse it into ONE
    top-level child, and `chapter_detect.iter_content_children` partitions on
    those. It would also be read by `epub.chapter_is_non_translatable`, whose
    layer 3 takes the first ``<section>`` in a body as the whole document's
    type: a paper is a single document, so an ``epub:type="bibliography"``
    section at its foot would have marked the entire paper non-translatable and
    skipped it whole.
    """
    notes = list(notes or ())
    # Only the notes that ARE in this document can be linked to. An EPUB reader
    # pops a footnote up by following the link; a href into another document is
    # a page turn, which is the thing this exists to stop.
    #
    # …and only the ones whose number is theirs alone. One paper reads the same
    # label off two different notes — a note whose text opens with a figure of
    # its own is indistinguishable from a note whose label it is — and writing
    # both produced two `id="fn24"` in one document: an invalid XHTML id, and a
    # link that would have opened whichever the reader happened to reach first.
    # An ambiguous number is left unlinked; the note is still at the foot of the
    # chapter, which is where it would have been anyway.
    tally: dict[str, int] = {}
    for label, _members in notes:
        if label:
            tally[label] = tally.get(label, 0) + 1
    linkable = {label for label, count in tally.items() if count == 1}
    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<html xmlns="http://www.w3.org/1999/xhtml"'
        ' xmlns:epub="http://www.idpf.org/2007/ops">',
        f"<head><title>{escape(title)}</title></head>",
        "<body>",
    ]
    hrefs = hrefs or {}
    block_index = -1
    # Whether a `<ul>` is currently open. A drawn-bullet list arrives as a run
    # of consecutive blocks each carrying `Block.bullet` — see
    # `pdf_extract.bullet_columns` — and the wrapper has to be opened on the
    # first and closed on whatever ends the run, including the end of the
    # document. Tracked rather than pre-grouped because the run can be
    # interrupted by a picture, which is emitted from the same loop.
    in_list = False

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            parts.append("</ul>")
            in_list = False

    for item in interleave(blocks, images or []):
        if isinstance(item, PageImage):
            close_list()
            href = hrefs.get(id(item))
            if href:
                # Inline, not a stylesheet. A picture lifted out of a PDF keeps
                # its printed pixel size — 94 to 1009 px wide across one
                # magazine issue — and an EPUB reader that does not fit images
                # to the page by itself would run the wide ones off the screen.
                # The rule lives on the element. It was put there because
                # ebooklib rebuilt each document's <head> on write; that
                # backend is gone (D-671) and a book now carries `libyx.css`
                # (app/pdf_style.py), but an inline rule also survives a
                # reader that ignores publisher styles, so it stays.
                parts.append(f'<img src="{escape(href)}" alt=""'
                             f' style="max-width:100%;height:auto"/>')
            continue
        # Counted before the empty-text skip below, so the index means the same
        # thing here as it does in `book.blocks`, which is what indexed it.
        block_index += 1
        text = escape(item.text)
        if not text:
            continue
        # A table is written as one, and it is written BEFORE the heading ranking
        # below because none of that applies: a grid is not a chapter opening, a
        # crosshead or an inset, and `chapter_detect` must not be offered one as
        # a boundary. Each cell is a bare `<td>` with no `<p>` inside, which is
        # what makes `translator._find_paragraphs` see it —
        # `//x:td[not(.//x:p)]` — so the cells are translated one by one exactly
        # as a real publisher's EPUB table is, with no new translator code.
        #
        # The first row becomes `<th>` only when the block has more than one row
        # to be a header OF. Percentage widths and a smaller size are left to the
        # stylesheet: Kobo's own EPUB guidance asks for relative widths and warns
        # that tables past four columns may not be readable on eInk, and a fixed
        # width here would be the thing it warns about.
        if item.kind == "table" and item.cells:
            rows = []
            for row_index, row in enumerate(item.cells):
                tag = "th" if row_index == 0 and len(item.cells) > 1 else "td"
                cells = "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in row)
                rows.append(f"<tr>{cells}</tr>")
            # Inline, for the same reason the picture above is inline.
            # One declaration only — a relative width, which is the single thing
            # Kobo's guidance actually asks for. Type size is deliberately not
            # set: shrinking a table on eInk is a judgement that should be made
            # against a device, not guessed here.
            parts.append('<table class="libyx-table" style="width:100%">'
                         f'{"".join(rows)}</table>')
            continue
        mark = ' data-libyx-verbatim="apparatus"' if block_index in verbatim else ""
        # `chapter_starts` RANKS the headings. Empty (a paper, a magazine, a
        # book whose type said nothing) leaves every heading at `<h1>`, which is
        # the markup this has always written. Non-empty means the type has been
        # read and checked: the openings it names are `<h1>` and every other
        # heading drops to `<h2>`, so `chapter_detect` can tell a chapter title
        # from a sub-sub-heading without re-deriving from wording what the page
        # already said in type.
        #
        # A named opening is `<h1>` whatever its `kind` — `section_starts` can
        # promote a block the geometry read as a paragraph (a chapter title
        # printed directly above its own first subheading, where
        # `pdf_extract._crosshead_ends` cannot fire), and a start that came out
        # as a `<p>` would be a boundary the detector could not see, which is
        # the whole defect this exists to close.
        #
        # `chapter_marks` is where the boundary is STAMPED, and it defaults to
        # the same set. It differs only for a book that prints the chapter
        # number above the chapter's name: the number is where the chapter
        # opens, the name is the chapter's title, and putting both answers on
        # one block costs one of them. Marked as `<h1>`, the numeral becomes the
        # chapter's title everywhere `epub._extract_title` reads one — a library
        # card and a reading view listing "2", "3", "4". Left unmarked, it stays
        # the last paragraph of the chapter before, which is the defect. So the
        # numeral takes the mark and keeps its own tag, and the title keeps the
        # `<h1>`. `chapter_detect.ranked_heading_boundaries` reads the mark and
        # says in its own docstring that it reads the mark and not the rank.
        if block_index in chapter_starts:
            tag = "h1"
        else:
            heading_tag = "h2" if chapter_starts else "h1"
            tag = heading_tag if item.kind == "heading" else \
                crosshead_tag if item.kind == "crosshead" else \
                inset_tag if item.inset and not mark else "p"
        # SAID, not inferred. The demotion above is the visible half of the
        # ranking and it is what a reader benefits from — but a book whose
        # every heading opens a chapter demotes nothing, and a reader of the
        # markup could not then tell it apart from a conversion that never
        # ranked anything. `chapter_detect` would refuse a perfectly good
        # chapter list on the strength of a missing `<h2>`. The attribute
        # says it outright, for the same reason and in the same vocabulary
        # as `data-libyx-verbatim` beside it, and it survives ebooklib's
        # round-trip the way that one does.
        if block_index in (chapter_starts if chapter_marks is None
                           else chapter_marks):
            mark += ' data-libyx-chapter="typography"'
        # A list item is a `<li>` inside a `<ul>`, and both are only ever
        # written for a bullet the typesetter DREW. The mark itself is not put
        # back into the text: `<li>` says "item" in markup, and a printed bullet
        # re-inserted as a character would be translated, counted and paid for
        # as a word. A bare `<li>` is a block to `translator._find_paragraphs`
        # (`//x:li[not(.//x:p) and not(.//x:li)]`), so the item is translated
        # exactly as the `<p>` it used to be welded into was.
        if item.bullet and item.kind == "paragraph" \
                and block_index not in chapter_starts:
            if not in_list:
                parts.append("<ul>")
                in_list = True
            parts.append(f"<li{mark}>{_note_refs(text, linkable)}</li>")
            continue
        close_list()
        parts.append(f"<{tag}{mark}>{_note_refs(text, linkable)}</{tag}>")
    close_list()
    if notes:
        # A rule, not a heading. A heading would be a word Libyx wrote into
        # somebody's paper, in English, in a book being translated into
        # something else; a rule says "what follows is apparatus" in every
        # language there is.
        parts.append("<hr/>")
        for label, members in notes:
            for n, member in enumerate(members):
                ident = (f' id="fn{label}"'
                         if label in linkable and n == 0 else "")
                parts.append(f'<aside epub:type="footnote"{ident}>'
                             f"{_strip_marks(escape(member.text))}</aside>")
    parts.append("</body></html>")
    return "\n".join(parts)


def _note_refs(text: str, linkable: set[str]) -> str:
    """Turn each fenced superscript into a real note reference.

    Runs on text that has ALREADY been escaped: the fences are private-use
    characters, so they pass through `escape` untouched and the markup written
    here is the only markup in the string.
    """
    from app.pdf_extract import _NOTE_MARK_RE

    def one(match: "re.Match[str]") -> str:
        number = match.group(1)
        if number not in linkable:
            return number
        return (f'<a epub:type="noteref" href="#fn{number}">{number}</a>')

    # The second call is not belt and braces: a fence whose partner was lost to a
    # column break or a page turn never matches the pair, and a private-use
    # character printed in somebody's book is the one failure here that a reader
    # would see and could not explain.
    return _strip_marks(_NOTE_MARK_RE.sub(one, text))


def _strip_marks(text: str) -> str:
    """The text as a reader sees it. Nothing may carry a fence out of here."""
    from app.pdf_extract import strip_note_marks

    return strip_note_marks(text)


def add_image_items(epub_book, images: list[PageImage],
                    hrefs: dict[int, str]) -> None:
    """Put the picture files into the EPUB's manifest.

    ebooklib copies non-XHTML manifest items through verbatim on write, and the
    translation pipeline never touches them, so a picture added here survives
    all the way to the delivered book.
    """

    for n, image in enumerate(images):
        href = hrefs[id(image)]
        epub_book.add_item(new_resource(
            uid=f"img{n:04d}", file_name=href,
            media_type=image.media_type, content=image.data,
        ))


def build_epub(
    source_pdf: str | Path,
    book: ExtractedBook,
    output_path: str | Path,
    *,
    metadata: BookMetadata | None = None,
    mode: str = "book",
) -> BookMetadata:
    """Write ``book`` as an EPUB at ``output_path``; return its metadata.

    ``metadata`` may be supplied to override what the PDF claims — the UI will
    want that, since a title read from a filename is a guess the user can
    correct.

    ``mode`` is ``"book"`` or ``"article"``, and it decides the SHAPE. A book is
    one document whose blocks are `<body>`'s own children, because that is what
    `chapter_detect` was built to cut and what the translator's block selector
    reads. A paper is that same document cut HERE, at the sections its own
    typography names (`section_starts` → `_write_sections`), because a paper is
    the one document whose divisions are legible without a detector. Both parts
    of that are conditional on evidence: a paper that names no sections falls
    back to the book's single document, and a book's subheadings stay ``<p>``
    while a paper's become ``<h2>`` (see `blocks_to_xhtml`).
    """


    from app.epub import epub_safe_write

    source_pdf = Path(source_pdf)
    # Refuse here rather than let it through. ebooklib's nav writer re-parses
    # every document's body while saving, and an empty body raises lxml's
    # "Document is empty" from inside the nav generator — an error that names
    # neither this book nor the reason. A book with no blocks is also a paid
    # translation of nothing.
    if not any(block.text.strip() for block in book.blocks):
        raise ValueError("No text could be read from this PDF.")
    meta = metadata or build_metadata(source_pdf, book, mode)

    epub_book = new_book()
    epub_book.set_identifier(f"libyx-pdf-{uuid.uuid4()}")
    epub_book.set_title(meta.title)
    epub_book.set_language(meta.language)
    if meta.author:
        epub_book.add_author(meta.author)
    # Provenance, so nothing downstream has to infer it from the shape of the
    # book. §10 risk 2 of the investigation turns on this: the assess scorecard
    # grades a book on its chapter structure, landmarks and TOC, and here Libyx
    # synthesized all three — the score would describe the conversion rather
    # than the book, and only a caller that KNOWS the source was a PDF can say
    # so. It also tells the colophon not to claim the source was an EPUB.
    epub_book.add_metadata("DC", "source", source_pdf.name)
    epub_book.add_metadata(None, "meta", "", {
        "name": "libyx:source-format", "content": "pdf",
    })
    epub_book.add_metadata(None, "meta", "", {
        "name": "libyx:title-source", "content": meta.title_source,
    })
    # Recorded rather than inferred, for the reason the magazine path records
    # its own: anything downstream that grades a book on its chapter structure
    # is grading a conversion, and only a caller that knows which conversion can
    # say so. A paper has no chapters to grade at all.
    epub_book.add_metadata(None, "meta", "", {
        "name": "libyx:source-mode", "content": mode,
    })

    document = new_document(title=meta.title, file_name="book.xhtml",
                             lang=meta.language)
    blocks = book.blocks
    book_sections: frozenset[int] = frozenset()
    book_marks: frozenset[int] = frozenset()
    if mode == "article":
        # Everything below is a paper's, and none of it is offered to a book.
        # A book's apparatus is normally its own chapter, which
        # `epub.chapter_is_non_translatable` already carries verbatim off
        # epub:type or filename; a book that is NOT marked that way has a far
        # wider vocabulary of section headings, and "Litteratur" over a chapter
        # of prose is a real thing in a way it is not over a paper's last page.
        blocks = [b for b in blocks if not _is_folio(b)]
        # Both stages counted. `pdf_extract._drop_folios` takes the page numbers
        # out of the LINE flow, where they were severing paragraphs; this keeps
        # the block-level rule as the backstop it has always been. A receipt that
        # reported only what was left over would say 0 and mean "none found".
        folios_dropped = (len(book.blocks) - len(blocks)
                          + int(book.stats.get("folios_dropped", 0) or 0))
        # The paper's own title, marked up as one. `_looks_like_heading` cannot
        # reach it: it refuses anything over two lines or 80 characters, and
        # these run to three lines and 140. It does not have to — a paper has
        # exactly one title and `page_one_title_block` has already found it,
        # which a book, with a title page and no body on it, does not.
        title_block = page_one_title_block(book)
        # The INDEX, taken before any replacement: `_replace` returns a new
        # object, so an identity test made afterwards finds nothing, and
        # `section_starts` would then read the paper's own title as its first
        # section heading.
        title_index = next((i for i, b in enumerate(blocks) if b is title_block),
                           None) if title_block is not None else None
        if title_block is not None and title_block.kind != "heading":
            blocks = [_replace(b, kind="heading") if b is title_block else b
                      for b in blocks]
        # Nothing above the title outranks the title, so nothing above it is a
        # heading. One journal sets its section label and access badge at 13pt
        # against a 9.8pt body, which is a heading by every geometric test —
        # and it would then be the FIRST h1 in the document, which is what
        # `epub._chapter_title_from_content` reads if anyone ever runs Detect
        # chapters on a converted paper.
        masthead = _masthead_end(blocks)
        blocks = [_replace(b, kind="paragraph") if i < masthead and b.kind != "paragraph"
                  else b for i, b in enumerate(blocks)]
        verbatim = carry_verbatim(blocks)
        references_from = _bibliography_start_of(blocks)
        references_carried = (len(blocks) - references_from
                              if references_from is not None else 0)
        apparatus_carried = len(verbatim) - references_carried
        sections = section_starts(blocks, masthead=masthead,
                                  title_index=title_index, verbatim=verbatim,
                                  bibliography=references_from)
        # The notes leave the prose here and come back at the foot of the
        # chapter their marker stands in. Taken out BEFORE anything indexes the
        # blocks, so `verbatim` and the section bounds are re-based against the
        # list a reader will actually read.
        groups = note_groups(blocks)
        # Before the anchors are read: a marker that is two markers has to come
        # apart while the reference is still text, because everything after this
        # asks which block a NUMBER stands in.
        blocks = split_adjacent_refs(blocks, groups)
        anchors = note_anchors(blocks, groups)
        in_a_note = {i for _label, members in groups for i in members}
        notes_at: dict[int, list[tuple[str | None, list[Block]]]] = {}
        for position, (label, members) in enumerate(groups):
            notes_at.setdefault(anchors[position], []).append(
                (label, [blocks[i] for i in members]))
        notes_moved = len(groups)
    else:
        verbatim, folios_dropped = frozenset(), 0
        references_carried = apparatus_carried = 0
        sections = []
        in_a_note, notes_at, notes_moved = set(), {}, 0
        # A BOOK keeps its single document — Detect chapters is the step that
        # cuts it, and cutting here would take that choice away from the reader.
        # What it stops throwing away is which of its headings are CHAPTER
        # openings. `pdf_extract` marks a heading by geometry and cannot rank
        # two of them, so a book's chapter titles and its sub-sub-headings both
        # came out `<h1>` — 112 of them in one 11-chapter book — and
        # `chapter_detect`, which reads the flattened text and not the type,
        # then had nothing to tell them apart with. It guessed from wording
        # instead, understood only NUMBERED openings, and on a book whose
        # chapters are named ("For Stability", "Against Stability") found its
        # eleven boundaries in the ENDNOTES, where "Chapter 1"…"Chapter 11" are
        # printed.
        #
        # `accepted_book_sections` re-reads the same type `section_starts` reads
        # for a paper and refuses its answer unless it looks like a book's
        # chapter list. What survives is written as `<h1>`; every other heading
        # drops to `<h2>`. Same blocks, same indices, same text, same bill —
        # both tags are in the translator's block selector — and the reader
        # gains a real hierarchy in the reading view either way.
        section_list = accepted_book_sections(blocks)
        book_sections = frozenset(section_list)
        # …and where each of them OPENS, which is the numeral above the title
        # where the book prints one. See `chapter_openings`.
        book_marks = frozenset(chapter_openings(blocks, section_list))
    hrefs = image_hrefs(book.images)
    # What a reader reads, in order, with the notes lifted out. Positions in the
    # ORIGINAL list travel alongside, because `verbatim` and `sections` both
    # index that one.
    prose = [(i, b) for i, b in enumerate(blocks) if i not in in_a_note]
    if sections:
        documents = _write_sections(epub_book, prose, sections, meta,
                                    book.images, hrefs, verbatim, notes_at)
    else:
        # set_content with BYTES, not an assignment to .content with a str.
        # ebooklib's nav writer re-parses every document's body while saving,
        # and lxml refuses a str it expected to be bytes — the failure surfaces
        # as "Document is empty" from inside the nav generator, naming neither
        # this document nor the type.
        document.set_content(
            blocks_to_xhtml([b for _i, b in prose], meta.title, book.images, hrefs,
                            # …and a book's subheading is `<h3>` once its
                            # chapter titles are `<h1>` — which is exactly the
                            # condition `blocks_to_xhtml` names for keeping it
                            # a `<p>` until then. Without it one book's own
                            # section headings are split between two
                            # appearances for no reason a reader can see: 64 of
                            # Marlow's 85 are `heading` and reach `<h2>`, and
                            # the 21 that happen to fit on ONE line offer no
                            # axis to be judged on, come out `crosshead`, and
                            # were being set as body text beside their
                            # siblings. Same block, same index, same text, same
                            # bill — h3 is in the translator's block selector
                            # too — and `ranked_heading_boundaries` reads the
                            # mark, not the rank.
                            crosshead_tag="h2" if mode == "article" else
                            ("h3" if book_sections else "p"),
                            inset_tag="blockquote",
                            verbatim=frozenset(n for n, (i, _b) in enumerate(prose)
                                               if i in verbatim),
                            notes=[g for anchor in sorted(notes_at)
                                   for g in notes_at[anchor]],
                            # Re-based onto `prose`, like `verbatim` beside it:
                            # the notes have been lifted out, so the index a
                            # section start carries is no longer its position
                            # here. Empty for a paper and for a book whose type
                            # said nothing — and empty means "rank nothing",
                            # which is exactly the markup this always wrote.
                            chapter_starts=frozenset(
                                n for n, (i, _b) in enumerate(prose)
                                if i in book_sections),
                            chapter_marks=frozenset(
                                n for n, (i, _b) in enumerate(prose)
                                if i in book_marks),
                            ).encode("utf-8"))
        epub_book.add_item(document)
        add_image_items(epub_book, book.images, hrefs)
        epub_book.toc = [TocLeaf("book.xhtml", meta.title, "book")]
        documents = [document]
    # The form the printed book had — indent or gap — read off the PDF itself.
    # See app/pdf_style.py.
    from app.pdf_style import attach, form_for

    attach(epub_book, documents, form_for(book.typography.signals))
    epub_book.add_item(new_ncx())
    epub_book.add_item(new_nav())
    epub_book.spine = ["nav", *documents]

    epub_safe_write(epub_book, output_path, page_list=False)
    logger.info(
        "pdf_epub: wrote %s — %d blocks in %d document(s), title from %s, "
        "language %s (%s), %d references + %d apparatus carried verbatim, "
        "%d folios and %d running heads dropped",
        Path(output_path).name, len(blocks), len(documents), meta.title_source,
        meta.language, meta.language_source, references_carried,
        apparatus_carried, folios_dropped,
        book.stats.get("running_heads_dropped", 0),
    )
    return _replace(meta, references_carried=references_carried,
                    apparatus_carried=apparatus_carried,
                    folios_dropped=folios_dropped,
                    running_heads_dropped=int(
                        book.stats.get("running_heads_dropped", 0) or 0),
                    publisher_marks_dropped=int(
                        book.stats.get("publisher_marks_dropped", 0) or 0),
                    sections_written=len(documents) if sections else 0)


def _write_sections(epub_book, prose: "list[tuple[int, Block]]", starts: list[int],
                    meta: BookMetadata, images: list[PageImage],
                    hrefs: dict[int, str], verbatim: frozenset[int],
                    notes_at: "dict[int, list[tuple[str | None, list[Block]]]]"
                    ) -> list:
    """One XHTML document per top-level section — `section_starts`' answer.

    The shape `build_magazine_epub` writes, reached from the opposite direction.
    An issue arrives already divided and the divisions are handed over; a paper
    arrives undivided and the divisions are read off its own typography, but
    what the two produce is the same thing, because that is what every screen
    downstream of here is built to read. A chapter is Libyx's unit of work: the
    grid, the per-chapter cost, Compare's left-hand column, resume-after-abort
    and Choose chapters all count in chapters, and a paper delivered as one
    document had exactly one of everything.

    Everything above the first section is a document of its own — the title, the
    byline, the abstract — and it takes the paper's own title, since that is
    what the first ``<h1>`` inside it says.

    Three things are re-based rather than reused, and all three are index-shaped:
    ``verbatim`` is a set of positions in the WHOLE block list and
    `blocks_to_xhtml` counts from the list it is given; the pictures are shared
    out by which section reaches their page first, exactly as a magazine's are;
    and the opening block of each section is raised to a heading so it writes
    the document's ``<h1>``, which is what `epub._chapter_title_from_content`
    reads when the app puts a name on the chapter.
    """


    bounds = ([0] if starts[0] > 0 else []) + list(starts)
    limits = list(zip(bounds, bounds[1:] + [len(prose) and prose[-1][0] + 1]))
    pieces = [[(i, b) for i, b in prose if a <= i < z] for a, z in limits]
    per_section = assign_images_to_chunks([[b for _i, b in p] for p in pieces],
                                          list(images))

    documents = []
    for n, ((low, high), piece) in enumerate(zip(limits, pieces), 1):
        if not piece:
            continue
        chunk = [b for _i, b in piece]
        opens_section = low in starts
        title = (_WS_RE.sub(" ", chunk[0].text).strip() if opens_section
                 else meta.title)
        if opens_section and chunk[0].kind != "heading":
            chunk = [_replace(chunk[0], kind="heading"), *chunk[1:]]
        document = new_document(title=strip_note_marks(title) or meta.title,
                                 file_name=f"section_{n:03d}.xhtml",
                                 lang=meta.language)
        document.set_content(
            blocks_to_xhtml(chunk, title or meta.title, per_section[n - 1],
                            hrefs, crosshead_tag="h2", inset_tag="blockquote",
                            verbatim=frozenset(k for k, (i, _b) in enumerate(piece)
                                               if i in verbatim),
                            notes=[g for anchor in sorted(notes_at)
                                   if low <= anchor < high
                                   for g in notes_at[anchor]],
                            ).encode("utf-8"))
        epub_book.add_item(document)
        documents.append(document)
    # Only the pictures that found a section go into the manifest — an item
    # nothing references is dead weight in the file and a validator warning.
    add_image_items(epub_book, [i for group in per_section for i in group], hrefs)
    epub_book.toc = [
        TocLeaf(d.file_name, d.title, f"section{i}")
        for i, d in enumerate(documents)
    ]
    return documents


def assign_images_to_articles(articles, images: list[PageImage]) -> list[list[PageImage]]:
    """One picture list per article: the first article that reaches its page.

    A magazine page is often shared — the tail of one article and the opening of
    the next — so a page number alone does not name an owner. Reading order
    breaks the tie: the article that gets to that page first is the one the
    reader meets the picture in. Placing it twice, or in the later article,
    would move a photograph away from the story it belongs to.
    """
    return assign_images_to_chunks([a.blocks for a in articles], images)


def assign_images_to_chunks(chunks: list[list[Block]],
                            images: list[PageImage]) -> list[list[PageImage]]:
    """`assign_images_to_articles` over bare block lists — see it for the rule.

    A paper's sections are cut out of ONE reading order, so a page shared by the
    foot of one section and the head of the next raises exactly the question a
    magazine page does, and gets the same answer.
    """
    owners: list[list[PageImage]] = [[] for _ in chunks]
    first_on_page: dict[int, int] = {}
    for index, blocks in enumerate(chunks):
        for block in blocks:
            first_on_page.setdefault(block.page, index)
    for image in images:
        owner = first_on_page.get(image.page)
        if owner is not None:
            owners[owner].append(image)
    return owners


def build_magazine_epub(
    source_pdf: str | Path,
    issue,
    output_path: str | Path,
    *,
    metadata: BookMetadata | None = None,
    images: list[PageImage] | None = None,
    stats: dict | None = None,
    form: str = "gap",
) -> BookMetadata:
    """Write a magazine issue as one XHTML document PER ARTICLE.

    The opposite shape from ``build_epub``, and for the opposite reason. A book
    arrives as one undivided document because Libyx already has a good chapter
    detector to run on it (D-196). A magazine arrives already divided — the
    issue told us where each article starts — so handing that structure to a
    detector that would have to rediscover it from text alone throws away
    knowledge we were given for free.

    ``issue`` is an ``app.pdf_magazine.MagazineIssue``; it is not imported at
    module scope so the book path never loads the magazine code.

    ``stats`` is the EXTRACTION's stats dict (``ExtractedBook.stats``). It is
    passed rather than re-derived because the two deletions it records —
    running heads and publisher's marks — are struck by `_strip_furniture`,
    which is not mode-gated and therefore runs here exactly as it does for a
    book. Without it those numbers were counted and then dropped on the floor.
    """


    from app.epub import epub_safe_write

    source_pdf = Path(source_pdf)
    if not issue.articles:
        raise ValueError("No articles could be found in this PDF.")
    meta = metadata or _magazine_metadata(source_pdf, issue, stats=stats)

    epub_book = new_book()
    epub_book.set_identifier(f"libyx-pdf-{uuid.uuid4()}")
    epub_book.set_title(meta.title)
    epub_book.set_language(meta.language)
    if meta.author:
        epub_book.add_author(meta.author)
    epub_book.add_metadata("DC", "source", source_pdf.name)
    epub_book.add_metadata(None, "meta", "", {
        "name": "libyx:source-format", "content": "pdf",
    })
    # The mode is recorded, not inferred. A magazine-derived book has chapters
    # Libyx created from an issue's own headlines, and anything downstream that
    # grades chapter structure (§10 risk 2) needs to know that before it judges.
    epub_book.add_metadata(None, "meta", "", {
        "name": "libyx:source-mode", "content": "magazine",
    })
    epub_book.add_metadata(None, "meta", "", {
        "name": "libyx:title-source", "content": meta.title_source,
    })

    all_images = list(images or [])
    hrefs = image_hrefs(all_images)
    per_article = assign_images_to_articles(issue.articles, all_images)

    documents = []
    for index, article in enumerate(issue.articles):
        document = new_document(title=article.title or f"Article {index + 1}",
                                 file_name=f"article_{index + 1:03d}.xhtml",
                                 lang=meta.language)
        # The headline goes in AFTER the pictures have been placed among the
        # article's own blocks, so it stays the document's first element. Put it
        # in before, and the opening page's photograph is interleaved ahead of
        # it — which means a reader following the table of contents lands on a
        # picture with no title above it.
        body = blocks_to_xhtml(article.blocks, article.title,
                               per_article[index], hrefs, crosshead_tag="h2")
        heading = f"<h1>{escape(article.title)}</h1>"
        document.set_content(body.replace("<body>", f"<body>\n{heading}", 1)
                             .encode("utf-8"))
        epub_book.add_item(document)
        documents.append(document)

    # Only the pictures that found an article go into the manifest — an item
    # nothing references is dead weight in the file and a validator warning.
    add_image_items(epub_book, [i for group in per_article for i in group], hrefs)

    epub_book.toc = [
        TocLeaf(d.file_name, d.title, f"article{i}")
        for i, d in enumerate(documents)
    ]
    from app.pdf_style import attach

    attach(epub_book, documents, form)
    epub_book.add_item(new_ncx())
    epub_book.add_item(new_nav())
    epub_book.spine = ["nav", *documents]

    epub_safe_write(epub_book, output_path, page_list=False)
    logger.info("pdf_epub: wrote %s — %d articles, language %s",
                Path(output_path).name, len(issue.articles), meta.language)
    return meta


def _magazine_metadata(path: Path, issue, *, stats: dict | None = None) -> BookMetadata:
    """Title, language and the receipt for an issue.

    The receipt half was missing entirely, and this is the one mode where that
    hurts most: magazine mode is the only conversion that DISCARDS text outright
    rather than carrying it verbatim, and it discards an unbounded share of the
    issue. With every count left at its default the "What the import did" card
    fell through to **"Nothing was recorded about this import."** — for a
    conversion that had just thrown away a third of the pages. A reader could
    not tell a clean import from one that lost half the magazine.

    Every number here already existed; none of them reached this far. The
    discard is `pdf_magazine.segment`'s own tally, and the two furniture
    deletions are the extraction's, struck by a rule that does not care which
    mode asked.
    """
    title, author = read_pdf_metadata(path)
    title_source = "pdf_metadata"
    if not title:
        title = _title_from_filename(path)
        title_source = "filename"
    blocks = [b for article in issue.articles for b in article.blocks]
    language = detect_language(blocks)
    issue_stats = getattr(issue, "stats", None) or {}
    stats = stats or {}

    def _count(source: dict, key: str) -> int:
        try:
            return max(0, int(source.get(key, 0) or 0))
        except (TypeError, ValueError):
            return 0

    return BookMetadata(title=title, author=author, language=language or "und",
                        title_source=title_source,
                        language_source="detected" if language else "unknown",
                        # One document per article, so the article count IS the
                        # chapter count — read off the issue rather than the
                        # written list, which is the same number.
                        sections_written=len(issue.articles),
                        blocks_discarded=_count(issue_stats, "discarded_blocks"),
                        running_heads_dropped=_count(stats, "running_heads_dropped"),
                        publisher_marks_dropped=_count(stats, "publisher_marks_dropped"))


def convert(source_pdf: str | Path, output_path: str | Path, *,
            mode: str = "book", repair_hyphens: bool = True,
            hyphen_model: str | None = None,
            on_progress: "Callable[[int, int], None] | None" = None,
            ) -> BookMetadata:
    """PDF in, EPUB out — steps 1 to 3 in one call.

    ``on_progress`` is handed ``(pages_read, pages_total)`` while the PDF is
    being read, and is the only window there is into a call that takes 4 to 23
    seconds on the measured corpus with nothing on screen. It covers the reading
    loop and not the whole call because that is where the time is — see
    `pdf_extract.extract_book`.

    ``mode`` is the user's answer to a question no heuristic should be trusted
    with: is this a book, a single article, or a magazine? They produce different
    EPUBs — one undivided document for Detect chapters, the same document with
    its section headings marked up, or one document per article — and guessing
    wrong is worse than asking. Measured on three real journal articles: magazine
    mode discards two of them ENTIRELY (0 articles, 0% of the text) because a
    paper has no headline set 1.6x the body, or because its title page carries
    too few body lines to look like anything but an advertisement. See
    docs/SCIENTIFIC_ARTICLE_INVESTIGATION.md §1.

    Refuses anything ``app/pdf_classify.py`` will not pass, and for the same
    reason that module exists: the refusal has to happen before a book is
    registered and before any of this is paid for.
    """
    from app.pdf_classify import classify_pdf
    from app.pdf_extract import extract_book

    if mode not in ("book", "article", "magazine"):
        raise ValueError(
            f"Unknown mode {mode!r} — expected 'book', 'article' or 'magazine'.")
    verdict = classify_pdf(source_pdf)
    if not verdict.translatable:
        raise ValueError(verdict.detail)
    # A paper is allowed to keep its centred, multi-line title in one block; a
    # book is not, and that is measured rather than cautious — see
    # `pdf_extract._continues_display_run`.
    extracted = extract_book(source_pdf,
                             join_display_runs=(mode == "article"),
                             defer_footnotes=(mode == "article"),
                             hoist_masthead=(mode == "article"),
                             on_progress=on_progress)
    if not extracted.blocks:
        raise ValueError("No text could be read from this PDF.")
    # The one network call in the conversion, and it is allowed to fail: a book
    # writes neither form of about 69 broken words, the rule guesses, and the
    # guess is right 64.7% of the time. See `app/hyphen_repair.py` — no key, no
    # eligible model or no answer all leave the rule's answers exactly as they
    # are, so this cannot make an import worse than not running it.
    repaired = 0
    if repair_hyphens:
        from app.hyphen_repair import repair

        blocks, repaired = repair(extracted, preferred=hyphen_model)
        if repaired:
            extracted = _replace(extracted, blocks=blocks)
    if mode in ("book", "article"):
        # `hyphens_repaired` only — `references_carried` is build_epub's own
        # answer and is already on the metadata it returns.
        return _replace(build_epub(source_pdf, extracted, output_path, mode=mode),
                        hyphens_repaired=repaired)

    from app.pdf_magazine import segment
    from app.pdf_style import form_for

    issue = segment(extracted)
    return _replace(build_magazine_epub(source_pdf, issue, output_path,
                                        images=extracted.images,
                                        stats=extracted.stats,
                                        form=form_for(extracted.typography.signals)),
                    hyphens_repaired=repaired)
