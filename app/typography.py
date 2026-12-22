"""Target-language quotation typography (feature N1a).

Deterministic, opt-in post-processing pass that renders quotation marks in the
convention of the *target* language, instead of leaving the pipeline's canonical
ASCII straight quotes. Runs at finalize as a post-write patch over the output
EPUB — next to ``_try_normalize_asterisks`` — and is gated per book by
``meta.json["quote_typography"]`` (so a polish run inherits exactly what the
translation used; see ``app.storage.resolve_book_quote_typography``).

Scope (v1a):
  * DOUBLE-quote family only (``" “ ” „ « »``). Each is treated as a generic
    double-quote delimiter and re-emitted by adjacency + nesting depth **per
    block**, so the pass is self-canonicalising: any stray smart quotes that
    leaked through ``translator._normalize_quotes`` are handled uniformly
    (empirically, ~2% of quotes leak on some books). The (open, close) glyphs
    come from a per-language pair — they are NOT one alternating symbol (German
    „…“ uses two distinct glyphs; Swedish ”…” uses the same on both sides).
  * Open-vs-close is decided by the standard smart-quote adjacency rule (open
    after a space / dash / block start, close after a letter/punctuation), which
    lets a NESTED double quote be recognised as a second opener instead of a
    premature close. Depth ≥ 1 emits the language's inner pair
    (``_INNER_QUOTE_STYLES``; Russian/Ukrainian „…“). This replaced the v1 flat
    open/close parity, which read every inner opener as a close and so reversed
    the inner guillemets (»…« for Russian). Languages without a verified inner
    pair reuse their primary pair for depth ≥ 1 (never reversed).
  * Single quotes / apostrophes (``' ‘ ’``) are left untouched — ``'`` is
    ambiguous (apostrophe vs quote), so a nested SINGLE-level quote stays as-is
    (consistent, not half-localised). A language whose inner convention is single
    quotes (German ‚…', Swedish ’…’) therefore falls back to its primary pair.
  * French ``: ; ! ?`` spacing: an existing regular space before the mark is
    retyped to the correct no-break space; we never *insert* one (avoids
    corrupting times/URLs).
  * Em-dash dialogue (Spanish/Russian/etc.) is explicitly NOT handled — it needs
    reliable dialogue detection, which is not deterministic (see
    ``docs/DIALOGUE_DETECTION_INVESTIGATION.md``). Those languages fall back to
    guillemets/quotes here, which is correct for FR/PL and tolerated for ES/RU.

Languages not in ``_QUOTE_STYLES`` are left as canonical ASCII (current
behaviour) — the table is intentionally conservative; extend it as each locale
is verified against a target-language style manual.
"""

from __future__ import annotations

import logging
import os
import re
import zipfile
from pathlib import Path

from lxml import etree

from app.xml_names import local_name

logger = logging.getLogger(__name__)


# ── Per-language quotation style ──────────────────────────────────────────────
#
# (open, close) for the PRIMARY (double-quote-level) marks, keyed by the
# lowercased English target-language name used in meta.json / the UI select.
# French carries a no-break space inside the guillemets (typeset, not inserted
# by regex, so parity stays simple).

_NNBSP = " "  # narrow no-break space (before ; ! ?)
_NBSP = " "   # no-break space (before : and inside French guillemets)

_QUOTE_STYLES: dict[str, tuple[str, str]] = {
    # Guillemets «…»
    "french": ("«" + _NBSP, _NBSP + "»"),
    "spanish": ("«", "»"),
    "italian": ("«", "»"),
    "portuguese (portugal)": ("«", "»"),
    # Bare "portuguese" predates the pt-BR/pt-PT split in the picker. It kept the
    # European pair, which is why Brazilian books were getting guillemets no
    # Brazilian publisher uses — the reason the split happened. Left as-is so an
    # older book re-finalizes exactly as it was first typeset; new runs cannot
    # reach it, since the value is no longer selectable.
    "portuguese": ("«", "»"),
    "russian": ("«", "»"),
    "ukrainian": ("«", "»"),
    "belarusian": ("«", "»"),
    "greek": ("«", "»"),
    "norwegian (bokmål)": ("«", "»"),
    "norwegian (nynorsk)": ("«", "»"),
    # Retired from the picker by the Bokmål/Nynorsk split; kept so a book
    # typeset before it re-finalizes exactly as it was.
    "norwegian": ("«", "»"),
    "catalan": ("«", "»"),
    # Low-high „…“ (German family)
    "german": ("„", "“"),
    "czech": ("„", "“"),
    "slovak": ("„", "“"),
    "slovenian": ("„", "“"),
    "croatian": ("„", "“"),
    "bosnian": ("„", "“"),
    "serbian (cyrillic)": ("„", "“"),
    "serbian (latin)": ("„", "“"),
    "macedonian": ("„", "“"),
    "icelandic": ("„", "“"),
    # Low-9 open, right-double close „…”
    "polish": ("„", "”"),
    "hungarian": ("„", "”"),
    "romanian": ("„", "”"),
    # Right-double both sides ”…”
    "swedish": ("”", "”"),
    "finnish": ("”", "”"),
    # Albanian is deliberately NOT here. Sources split between „…“ and «…» and
    # this repo has no style manual to settle it, so it takes the table's stated
    # default (canonical ASCII) rather than a guess — the same company as Danish,
    # Bulgarian, Korean, Hebrew and Arabic, which are also unresolved.
    # Curly “…” (English-style)
    "dutch": ("“", "”"),
    "turkish": ("“", "”"),
    "portuguese (brazil)": ("“", "”"),  # Brazil uses curly quotes, not guillemets
    # CJK
    "japanese": ("「", "」"),
    "mandarin (simplified)": ("“", "”"),  # simplified Chinese uses fullwidth “…”
    # Taiwan/Hong Kong typesetting uses the corner brackets, not the fullwidth
    # curly pair — the same marks Japanese uses. This is the typographic half of
    # why the two Han scripts are separate targets at all.
    "mandarin (traditional)": ("「", "」"),
}

# (open, close) for the SECOND-level (nested) double quote, keyed like above.
# Only languages with a well-established double-quote inner convention are listed
# — Russian/Ukrainian nest «…» primary as „…“ ("лапки"). Languages ABSENT here
# reuse their primary pair for the inner level (never reversed; refine per locale
# as each is verified). Languages whose inner level is SINGLE quotes (German ‚…',
# Swedish ’…’, etc.) are intentionally omitted: we don't retypeset single quotes,
# so the primary-pair fallback is the correct conservative behaviour for them.
_INNER_QUOTE_STYLES: dict[str, tuple[str, str]] = {
    "russian": ("„", "“"),
    "ukrainian": ("„", "“"),
    "belarusian": ("„", "“"),
    # Traditional Chinese nests the white corner brackets inside the black ones.
    # Japanese shares the convention but is deliberately NOT listed: it is a
    # shipped target, and changing how an existing book nests its quotes is a
    # measured change, not a free one. Listed here only because the language is
    # new, so there is no earlier typesetting to move.
    "mandarin (traditional)": ("『", "』"),
}

# Every double-quote delimiter we canonicalise + retypeset. Single quotes and
# apostrophes are deliberately absent.
_DOUBLE_QUOTE_CHARS = frozenset('"“”„«»')

# Characters that, immediately before a double-quote delimiter, mark it as an
# OPENING quote (whitespace is handled separately via ``str.isspace()``). An
# opening bracket introduces a quotation at any nesting level — ``("citat")``
# reads the same inside a quote as outside it — so these apply unconditionally.
#
# The CJK half exists because **CJK text has no space after punctuation**, and a
# space is what every other language uses to mark an opener. ``他說："…"`` put the
# delimiter after a fullwidth colon, which was neither whitespace nor listed
# here, so the most ordinary sentence in the language — someone says something —
# opened with a CLOSING mark, and the depth counter then had every later quote in
# the block wrong too. Japanese and both Mandarin targets were affected.
#
# Only the unambiguously opening-side marks are here. The fullwidth colon
# introduces speech and is not a mark a quotation ends on; the CJK brackets are
# the ideographic ``([{``. The SENTENCE-ENDING marks are the ambiguous ones and
# live in ``_OPEN_BEFORE_OUTSIDE_QUOTE`` instead — see there for why. Note that
# the ideographic space U+3000 needs no entry: ``str.isspace()`` already has it.
_OPEN_BEFORE = frozenset(
    "([{¡¿"
    "：（［｛"      # fullwidth colon and brackets (U+FF1A, U+FF08, U+FF3B, U+FF5B)
    "【〔〖《〈"     # CJK bracket family (U+3010, U+3014, U+3016, U+300A, U+3008)
    "「『"         # corner brackets, which are themselves quotation openers
)

# Dashes and the ellipsis are different, and the difference is the whole of P1.
# They introduce a quotation only from OUTSIDE one (``—"Hello"``). Immediately
# before a delimiter while a quote is already open they mean the opposite: the
# interrupted-speech convention, where a line breaks off mid-sentence and the
# quote closes — ``"Är det verkligen så annorlunda än—"``. That is one of the
# most common shapes in translated fiction, and treating it as an opener emitted
# an INNER OPENING glyph where the reader expects the line to end, then left the
# block's depth stuck at 1 so every later quote in it was wrong too.
#
# MEASURED over the 2511 translated chapters in one real library (153 398
# double-quote delimiters): with these in the unconditional set, **1 513
# delimiters were misread as inner openers against 3 that genuinely opened a
# nested quote** — a ratio of 504 to 1. 1 697 of 53 209 quote-carrying blocks
# ended unbalanced despite holding an even number of delimiters.
#
# At depth 0 the rule still earns its place: the fallback there is "close", which
# would emit a stray closing glyph with no opener and mirror the quotation.
#
# CJK sentence-ending punctuation is the same shape and belongs here for exactly
# the same reason, not in the unconditional set above. Outside a quote it ends
# the previous sentence and the next one may open with speech —
# ``他走了。"我不知道"`` — so it opens. INSIDE a quote it is the far more common
# thing: the punctuation that CJK convention places *within* the quotation,
# immediately before the closing mark — ``"我不知道，"她說`` and
# ``"我讀過那本書。"``. Putting these in the unconditional set would have broken
# the ordinary closing shape to fix the opening one.
_OPEN_BEFORE_OUTSIDE_QUOTE = frozenset(
    "—–-…"
    "。、"         # ideographic full stop and comma (U+3002, U+3001)
    "！？，；"      # fullwidth ! ? , ; (U+FF01, U+FF1F, U+FF0C, U+FF1B)
)

# Block-level tags — used to stop the per-block text walk from descending into a
# nested block (which is processed as its own entry), so parity is never applied
# twice to the same run of text.
_BLOCK_LEVEL_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote",
    "aside", "figcaption", "title", "td", "div",
})

_FRENCH_LANGS = frozenset({"french"})


def has_style(target_language: str) -> bool:
    """True iff we have a quotation style for this target language."""
    return (target_language or "").strip().lower() in _QUOTE_STYLES


def _style_for(target_language: str) -> tuple[str, str] | None:
    return _QUOTE_STYLES.get((target_language or "").strip().lower())


# ── Pure text transforms ──────────────────────────────────────────────────────


# Per-block state threaded across text nodes: (depth, prev_char, prev_was_quote).
# depth = open double-quotes not yet closed; prev_char = last non-quote char seen
# (feeds the next mark's adjacency, even across inline-tag boundaries); the flag
# marks whether the immediately preceding char was itself a quote delimiter.
_QState = tuple[int, "str | None", bool]
_INITIAL_QSTATE: _QState = (0, None, False)


# A delimiter sitting on a space is the one genuinely ambiguous slot: it opens
# in `sa han: "hej"` and closes in `" 'Botten.' "`, and lookbehind alone cannot
# tell them apart. When one of these follows, the quotation is ending.
_CLOSE_AFTER = frozenset(",.;:!?)]}»”’'")


def _quote_is_open(prev_char: "str | None", prev_was_quote: bool, depth: int,
                   next_char: "str | None" = None,
                   at_block_end: bool = False) -> bool:
    """Decide whether a double-quote delimiter opens (True) or closes (False).

    Standard smart-quote adjacency: a quote OPENS at the start of the run or
    after a space / opening bracket, and CLOSES after a letter, digit, or
    closing punctuation. When two delimiters are adjacent (`prev_was_quote`) the
    adjacency signal is meaningless, so we fall back to open/close parity on the
    nesting `depth` (open only when not already inside a quote). Recognising the
    inner opener as an OPEN — rather than parity's premature close — is what keeps
    a nested quote from reversing (v1 emitted »…« for a Russian inner quote).

    A dash or ellipsis before the mark opens only from OUTSIDE a quote; inside
    one it is interrupted speech and the quote closes. See
    `_OPEN_BEFORE_OUTSIDE_QUOTE` for the measurement (P1).

    `next_char` / `at_block_end` resolve the one slot lookbehind cannot: a mark
    on a space *inside* an open quote, which opens in `sa han: "hej"` and closes
    in `" 'Botten.' "`. Padding a quotation with spaces is a real convention and
    it appeared in 20 of 74 books; the narrow lookahead below re-decided 176
    delimiters of 153 398 and balanced 176 blocks without unbalancing one (P2).
    """
    if prev_was_quote:
        return depth == 0
    if prev_char is not None and prev_char.isspace() and depth > 0:
        # Ambiguous slot. Only a closing signal overrides the space's "open":
        # end of the block, closing punctuation, or another space.
        if at_block_end and next_char is None:
            return False
        if next_char is not None and (next_char in _CLOSE_AFTER
                                      or next_char.isspace()):
            return False
        return True
    if prev_char is None or prev_char.isspace() or prev_char in _OPEN_BEFORE:
        return True
    if depth == 0 and prev_char in _OPEN_BEFORE_OUTSIDE_QUOTE:
        return True
    return False


def _transform_quotes(
    text: str, state: _QState, glyphs: tuple[str, str, str, str],
    is_last_node: bool = True,
) -> tuple[str, _QState]:
    """Re-emit every double-quote delimiter in `text` by adjacency + nesting depth.

    `state` is ``(depth, prev_char, prev_was_quote)`` carried across the text
    nodes of one block; `glyphs` is ``(primary_open, primary_close, inner_open,
    inner_close)``. Returns the rewritten string and the updated state. Any of
    ``" “ ” „ « »`` counts as a delimiter, so mixed/leaked smart quotes are
    canonicalised in the same pass; single quotes/apostrophes are left alone.
    """
    depth, prev_char, prev_was_quote = state
    p_open, p_close, i_open, i_close = glyphs
    if not any(ch in _DOUBLE_QUOTE_CHARS for ch in text):
        # No delimiters here, but the last char still feeds the next node's
        # adjacency (e.g. a closing quote that starts the following tail node).
        return text, (depth, text[-1] if text else prev_char, False)
    out: list[str] = []
    for i, ch in enumerate(text):
        if ch in _DOUBLE_QUOTE_CHARS:
            # Running out of THIS node is only end-of-block on the last one;
            # elsewhere the flow continues into inline markup, and guessing
            # "close" there would reverse `He said "<em>hej</em>"`.
            nxt = text[i + 1] if i + 1 < len(text) else None
            if _quote_is_open(prev_char, prev_was_quote, depth, nxt,
                              at_block_end=is_last_node and nxt is None):
                out.append(p_open if depth == 0 else i_open)
                depth += 1
            elif depth <= 1:
                # Closing the outermost quote (or a stray close with no open).
                out.append(p_close)
                depth = 0
            else:
                out.append(i_close)
                depth -= 1
            prev_was_quote = True
        else:
            out.append(ch)
            prev_char = ch
            prev_was_quote = False
    return "".join(out), (depth, prev_char, prev_was_quote)


def _apply_french_spacing(text: str) -> str:
    """Retype an existing space before French 'high' punctuation to a no-break
    space. Never inserts a space where none exists (keeps times/URLs intact)."""
    text = re.sub(r" ([;!?])", _NNBSP + r"\1", text)
    text = re.sub(r" (:)", _NBSP + r"\1", text)
    return text


def _localname(el) -> str:
    return local_name(el).lower()  # "" for a comment / PI


def _text_positions(el):
    """Yield ``(node, attr)`` for every non-empty text/tail string under `el` in
    document order, WITHOUT descending into nested block-level elements (those
    are processed as their own blocks). ``el``'s own ``.text`` and each child's
    ``.tail`` (which belong to `el`'s flow) are always visited."""
    if el.text:
        yield el, "text"
    for child in el:
        if _localname(child) not in _BLOCK_LEVEL_TAGS:
            yield from _text_positions(child)
        if child.tail:
            yield child, "tail"


def _retypeset_block(block, glyphs: tuple[str, str, str, str], french: bool) -> bool:
    """Apply quote typesetting (and French spacing) to one block element in place.
    State resets per block, so each block pairs its own quotes independently.
    Returns True if anything changed."""
    state = _INITIAL_QSTATE
    changed = False
    # Materialised so the last text node can be recognised: only there does
    # running out of characters mean the block has ended (see _quote_is_open).
    positions = [(n, a) for n, a in _text_positions(block) if getattr(n, a)]
    for idx, (node, attr) in enumerate(positions):
        s = getattr(node, attr)
        new_s, state = _transform_quotes(
            s, state, glyphs, is_last_node=idx == len(positions) - 1)
        if french:
            new_s = _apply_french_spacing(new_s)
        if new_s != s:
            setattr(node, attr, new_s)
            changed = True
    return changed


def apply_target_typography_to_tree(root, target_language: str) -> int:
    """Retypeset quotation marks in every prose block of an XHTML tree.

    Returns the number of blocks changed. No-op (returns 0) for languages
    without a style. Blocks carrying ``class="libyx-original"`` (the untranslated
    source half of a bilingual chapter) are skipped so source-language quotes are
    left alone.
    """
    style = _style_for(target_language)
    if style is None:
        return 0
    # Imported lazily: app.translator pulls in litellm etc.; this module is also
    # imported by lightweight unit tests that exercise only the pure transforms.
    from app.translator import _find_paragraphs

    open_q, close_q = style
    lang = (target_language or "").strip().lower()
    inner = _INNER_QUOTE_STYLES.get(lang, (open_q, close_q))
    glyphs = (open_q, close_q, inner[0], inner[1])
    french = lang in _FRENCH_LANGS
    changed = 0
    for block in _find_paragraphs(root):
        classes = (block.get("class") or "").split()
        if "libyx-original" in classes:
            continue
        if _retypeset_block(block, glyphs, french):
            changed += 1
    return changed


def retypeset_xhtml(xhtml: bytes, target_language: str, *,
                    unparsable: list[str] | None = None) -> bytes | None:
    """Parse one chapter, retypeset its quotes, and return new bytes — or None if
    nothing changed / it could not be parsed. Input must be bytes (lxml rejects a
    str carrying an XML encoding declaration).

    `unparsable`, when given, has the document appended to it if the parse
    failed — the two `None`s mean different things and only one of them is
    worth a log line (D-658)."""
    from app.translator import _parse_xhtml

    root = _parse_xhtml(xhtml)
    if root is None:
        # Distinguished from "nothing to change", which is the other `None`:
        # the caller announces a skip and stays silent about a no-op (D-658).
        if unparsable is not None:
            unparsable.append("?")
        return None
    if apply_target_typography_to_tree(root, target_language) == 0:
        return None
    return etree.tostring(root, encoding="utf-8", method="xml", xml_declaration=True)


# ── EPUB-level pass (finalize) ────────────────────────────────────────────────


def apply_typography_to_epub(epub_path: Path, target_language: str) -> int:
    """Post-write zip patch: retypeset quotation marks in every chapter of the
    output EPUB. Mirrors ``epub.reinject_heads_in_output_epub`` — atomic tempfile
    rewrite with the ``mimetype`` entry first. Best-effort: returns the number of
    chapters changed (0 on any failure), never leaves a partial file.
    """
    if not has_style(target_language):
        return 0
    from app.epub import _XHTML_EXTENSIONS, _read_opf_base_from_zip

    epub_path = Path(epub_path)
    try:
        with zipfile.ZipFile(epub_path, "r") as zf_in:
            opf_base = _read_opf_base_from_zip(zf_in)
            if opf_base is None:
                logger.error("typography: cannot resolve OPF base for %s — skipped",
                             epub_path)
                return 0
            patched_bytes: dict[str, bytes] = {}
            unparsable: list[str] = []
            for info in zf_in.infolist():
                name = info.filename
                if not name.lower().endswith(_XHTML_EXTENSIONS):
                    continue
                if opf_base and not name.startswith(opf_base):
                    continue
                try:
                    original = zf_in.read(name)
                except (KeyError, zipfile.BadZipFile) as exc:
                    logger.warning("typography: cannot read %s: %s", name, exc)
                    continue
                before = len(unparsable)
                new_bytes = retypeset_xhtml(
                    original, target_language, unparsable=unparsable)
                if len(unparsable) > before:
                    unparsable[-1] = name
                if new_bytes is not None and new_bytes != original:
                    patched_bytes[name] = new_bytes
    except (zipfile.BadZipFile, OSError) as exc:
        logger.error("typography: cannot open output %s: %s", epub_path, exc)
        return 0

    from app.epub import log_skipped_documents
    log_skipped_documents("quote typography", epub_path, unparsable)

    if not patched_bytes:
        return 0

    tmp_path = epub_path.with_suffix(epub_path.suffix + ".typo.tmp")
    try:
        with zipfile.ZipFile(epub_path, "r") as zf_in, \
             zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf_out:
            # mimetype first, stored uncompressed (EPUB magic-byte requirement).
            for info in zf_in.infolist():
                if info.filename == "mimetype":
                    # `date_time` carried like every other entry's: the pin in
                    # `write_book` stamps the whole archive, and a rewriter that
                    # re-mints this one header puts the wall clock back (D-645).
                    zf_out.writestr(
                        zipfile.ZipInfo("mimetype", date_time=info.date_time),
                        zf_in.read("mimetype"),
                        compress_type=zipfile.ZIP_STORED)
                    break
            for info in zf_in.infolist():
                if info.filename == "mimetype":
                    continue
                data = patched_bytes.get(info.filename) or zf_in.read(info.filename)
                out_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                out_info.compress_type = info.compress_type
                out_info.external_attr = info.external_attr
                zf_out.writestr(out_info, data)
    except (zipfile.BadZipFile, OSError) as exc:
        logger.error("typography: write failed for %s: %s — output untouched",
                     epub_path, exc)
        try:
            tmp_path.unlink()
        except OSError:
            pass
        return 0

    os.replace(tmp_path, epub_path)
    logger.info("typography: retypeset quotes in %d chapter(s) of %s (%s)",
                len(patched_bytes), epub_path, target_language)
    return len(patched_bytes)
