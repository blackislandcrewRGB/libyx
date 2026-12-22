"""Which script the source is written in, and how much of it survived.

A Japanese book translated into English should contain no Japanese. Nothing
checked. `count_untranslated_blocks` (app/storage.py) sees only blocks the
translator itself stamped, and `app/language_check.py` is a per-chapter
aggregate that is deliberately too coarse to notice a handful of words — its own
docstring records why per-paragraph checking was rejected ("a stream of false
alarms").

Between them sits the class of defect this module measures: text that reaches
the finished book in the source language without anything having gone wrong that
the pipeline can see. Two of them turned up in one session on one book:

  * 52 passages living outside every translatable block, never sent to any model
    (docs/STRANDED_TEXT_INVESTIGATION.md) — 144 text nodes of Japanese in a
    delivered EPUB;
  * a few `<ruby>` bases the model left alone
    (docs/RUBY_FURIGANA_INVESTIGATION.md).

## What it is, and what it is deliberately not

It **counts**. It does not judge, threshold, or block. The library holds zero
CJK-source books, so any cut-off would be a number chosen rather than measured —
and the precedent is `language_check`, which found 24 of its 29 "wrong language"
flags were correct and still ships as a warning rather than a gate.

## Three rules that keep the count honest

**The script is read off the SOURCE text, never off metadata.** The book that
motivated this declares `"language": "en"` in its OPF for a wholly Japanese
novel. Same ranges and same 0.30 share threshold as `_expansion_ceiling`
(app/translator.py), imported rather than copied, so the two cannot disagree
about what a Japanese book is.

**Only scripts the target does not use.** Han in a Japanese→Chinese translation
is not residue. `_TARGETS_USING` names, per script, the target languages that
write in it; anything else is checked.

**Text inside `<rt>` does not count.** Furigana above an English word is the
model using ruby as a translator's gloss — `<ruby>soy sauce<rt>shōyu</rt></ruby>`
— and 73 of the 82 surviving ruby elements in the one Japanese book here are
exactly that. Counting them would make the number mostly noise about a thing
that is not wrong.

## Measured

On that book: **144 text nodes** in the delivered EPUB, **1** in the repaired
one — and that one is a stray `ー` present in the Japanese source too, so the
translation is faithful and the floor is not zero. Across the 114-book library,
which is entirely Latin-source: every book reports 0, which is the negative
control this is allowed to ship on.
"""

from __future__ import annotations

import logging

from lxml import etree

from app.translator import (
    _COMPACT_SCRIPT_MIN_SHARE,
    _HAN_KANA_RANGES,
    _HANGUL_RANGES,
    _in_ranges,
)

logger = logging.getLogger(__name__)

HAN_KANA = "han_kana"
HANGUL = "hangul"

_RANGES = {HAN_KANA: _HAN_KANA_RANGES, HANGUL: _HANGUL_RANGES}

#: Target languages that legitimately write in each script. A Japanese book
#: rendered into Chinese keeps its Han; only a target that does NOT use the
#: script can have residue of it. Lower-cased, matched after strip().
_TARGETS_USING: dict[str, frozenset[str]] = {
    HAN_KANA: frozenset({
        "japanese", "chinese", "mandarin", "mandarin chinese", "cantonese",
        "simplified chinese", "traditional chinese",
    }),
    HANGUL: frozenset({"korean"}),
}

#: Never counted, whatever script it is in. `rt` is furigana; the rest are
#: elements with no reader-visible prose.
_SKIP_ELEMENTS = frozenset({
    "rt", "rp", "head", "title", "script", "style", "meta", "link",
})

_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, recover=True)


def _local(el) -> str:
    tag = el.tag
    return tag.rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


def _under_skipped(el) -> bool:
    """Is this element inside (or itself) one of `_SKIP_ELEMENTS`?

    Walked rather than pre-computed into a set of `id()`s, and that is not a
    style choice. lxml builds element proxies on demand: `{id(d) for d in
    el.iter()}` stores the identities of objects that are garbage the moment the
    generator moves on, CPython reuses those addresses, and a later element then
    collides with a dead one and is silently treated as skipped. The first draft
    of this module did exactly that and reported **0 residue** for a file that
    has one — a green number that measured nothing.
    """
    node = el
    while node is not None:
        if isinstance(node.tag, str) and _local(node) in _SKIP_ELEMENTS:
            return True
        node = node.getparent()
    return False


def _visible_text(root):
    """Every text node a reader sees, skipping furigana and non-prose elements.

    `el.text` lives inside `el`; `el.tail` lives in the PARENT's flow — so the
    reading inside an `<rt>` is skipped while the prose that follows `</rt>`,
    which is the rest of the sentence, is counted.
    """
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if el.text and not _under_skipped(el):
            yield el.text
        parent = el.getparent()
        if el.tail and (parent is None or not _under_skipped(parent)):
            yield el.tail


def script_of(source_documents: list[bytes]) -> str | None:
    """`HAN_KANA`, `HANGUL`, or None for everything else (Latin included).

    None is not "unknown" but "nothing to check": the residue idea only means
    something for a source script the target cannot legitimately contain, and
    the two compact scripts are the ones whose ranges are already calibrated
    here (D-560, from FLORES-200). Cyrillic and Greek would each need their own
    false-positive measurement before joining them.
    """
    letters: list[str] = []
    for raw in source_documents:
        try:
            root = etree.fromstring(raw, _PARSER)
        except (etree.XMLSyntaxError, ValueError):
            continue
        if root is None:
            continue
        for text in _visible_text(root):
            letters.extend(c for c in text if c.isalpha())
        if len(letters) >= 20000:
            break
    if not letters:
        return None
    for name, ranges in _RANGES.items():
        share = sum(1 for c in letters if _in_ranges(ord(c), ranges)) / len(letters)
        if share >= _COMPACT_SCRIPT_MIN_SHARE:
            return name
    return None


def residue_in_documents(
    output_documents: list[bytes],
    script: str | None,
    target_language: str | None,
) -> tuple[int, int]:
    """(characters, text nodes) of `script` left in the output.

    `(0, 0)` when there is nothing to check — a Latin source, or a target that
    writes in the same script. Fail-open per document: an unparseable chapter
    contributes nothing rather than raising, because this is a report and must
    never be able to fail a run.
    """
    if not script:
        return 0, 0
    if (target_language or "").strip().lower() in _TARGETS_USING.get(
            script, frozenset()):
        return 0, 0
    ranges = _RANGES[script]
    chars = nodes = 0
    for raw in output_documents:
        try:
            root = etree.fromstring(raw, _PARSER)
        except (etree.XMLSyntaxError, ValueError):
            continue
        if root is None:
            continue
        for text in _visible_text(root):
            hits = sum(1 for c in text if _in_ranges(ord(c), ranges))
            if hits:
                chars += hits
                nodes += 1
    return chars, nodes


# ── The one call the pipeline makes ─────────────────────────────────────────

#: Below this many separate text nodes the count is reported but not warned
#: about. PROVISIONAL, and derived from two observations rather than a corpus:
#: the delivered book carried residue in 132 nodes and its repaired twin in 1 —
#: and that 1 is a stray `ー` present in the Japanese source too, so a faithful
#: translation's floor is not zero. Any cut between 2 and 131 separates them;
#: 3 leaves room for a name and a quoted word without approaching the defect.
#:
#: The test that would replace this guess with a measurement: run a second and
#: third CJK-source book end to end and read `source_script_residue.nodes` off
#: their summaries. Until then the NUMBER is the product and this is only the
#: line at which the completed screen mentions it.
RESIDUE_WARN_NODES = 3


def residue_for_book(
    chapters_dir,
    chapters_source_dir,
    source_epub,
    target_language: str | None,
) -> dict | None:
    """`{"script", "chars", "nodes"}` for a finished book, or None.

    None means there is nothing to check — a Latin source, a target that writes
    in the same script, or no readable source. Never raises: this is a
    diagnostic on the save path and must not be able to fail a run that
    otherwise succeeded.

    The source is read from `chapters/source/` when it exists and from
    `source.epub` otherwise. The first is what the extractor actually saw; the
    second is the fallback for books translated before that directory existed,
    and it is the same bytes.
    """
    try:
        source_docs = _read_dir(chapters_source_dir)
        if not source_docs:
            source_docs = _read_epub(source_epub)
        if not source_docs:
            return None
        script = script_of(source_docs)
        if not script:
            return None
        chars, nodes = residue_in_documents(
            _read_dir(chapters_dir), script, target_language)
        return {"script": script, "chars": chars, "nodes": nodes}
    except Exception:  # noqa: BLE001 — a report may never fail a run
        logger.debug("source-script residue check raised", exc_info=True)
        return None


def _read_dir(d) -> list[bytes]:
    from pathlib import Path
    d = Path(d)
    if not d.is_dir():
        return []
    return [p.read_bytes() for p in sorted(d.glob("*.xhtml"))]


def _read_epub(p) -> list[bytes]:
    import zipfile
    from pathlib import Path
    p = Path(p)
    if not p.is_file():
        return []
    try:
        # Closed on the way out: an open zip locks the file on Windows.
        with zipfile.ZipFile(p) as z:
            return [z.read(n) for n in sorted(z.namelist())
                    if n.endswith((".xhtml", ".html"))]
    except (zipfile.BadZipFile, OSError):
        return []
