"""Deterministic glossary-adherence post-check (flag-only).

For each glossary entry that carries an anchored (source → target) form,
verify that *when the source form appears in the source chapter, the
expected target form appears in the translated chapter*. If the source
form is present but the expected target form is not → emit a flag.

This is a string-level backstop, not an AI judgement and not an
acceptance gate:

  • The pipeline already has an LLM-driven `glossary_violation` critic
    category (app/critic.py), but it rests on the model's opinion and
    only runs in the polish / preview phases — a plain *translate* run
    gets no glossary check at all. This module runs cheaply on every
    chapter regardless of phase.

  • The expected (source → target) semantics mirror exactly what
    `app.polish_prompts._format_glossary_freeze_list` already tells the
    model in prose:
        - names                          → "preserve exactly"  (target == source)
        - terms with suggested ≠ term    → "term → suggested"   (target == suggested)
        - terms without a distinct target→ "preserve exactly"  (target == source)
        - idiomatic_phrases              → "phrase → suggested"

Inflection caveat — why this is advisory, not a hard gate
---------------------------------------------------------
Swedish (and German, later) inflect nouns: a glossary anchor
``Keramiklagare`` legitimately surfaces as ``Keramiklagaren`` /
``Keramiklagares`` in running prose. Exact-equality matching would
false-positive on every inflected occurrence. So matching is
**left-word-boundary anchored with an open right edge**: a form counts
as present if it begins a word and may carry any suffix. That catches
suffix inflection for free; the residual (umlaut plurals, irregular
stems) is accepted noise. The existing critic prompt deliberately
"allows for grammatical inflection where the target language requires
it" precisely because a string check cannot model morphology — which is
why the result is a *flag to review*, never a veto on an otherwise good
translation.

Pure and side-effect-free: callers pass plain text (tags already
stripped, e.g. via ``translator._strip_tags_safe``) plus the glossary
dict, and receive a list of :class:`GlossaryViolation`. No disk, no
network, no model calls.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

# Mirror of app.translator._QUOTE_NORMALIZE — kept local so this module
# stays dependency-light (no heavy translator import for a string check).
_QUOTE_NORMALIZE = str.maketrans({
    "„": '"',
    "“": '"',
    "”": '"',
    "«": '"',
    "»": '"',
    "‘": "'",
    "’": "'",
    " ": " ",   # non-breaking space → ordinary space
})

# Forms shorter than this (after normalisation) are skipped: a 1-character
# anchor matches almost anything and yields pure noise.
_MIN_FORM_LEN = 2

_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Canonicalise for matching: NFC, quote/NBSP fold, casefold, collapse
    whitespace. Applied identically to glossary forms and chapter text so the
    comparison is symmetric.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_QUOTE_NORMALIZE)
    text = text.casefold()
    return _WS_RE.sub(" ", text).strip()


def _appears(needle_norm: str, haystack_norm: str) -> bool:
    """True if ``needle_norm`` begins a word in ``haystack_norm``.

    Left edge is anchored to a word boundary (``(?<!\\w)``) so short anchors
    don't match mid-word ("ash" won't hit "crash"); the right edge is left
    open so suffix inflection still matches ("keramiklagare" hits
    "keramiklagaren"). Both arguments must already be normalised.
    """
    if not needle_norm or not haystack_norm:
        return False
    return re.search(r"(?<!\w)" + re.escape(needle_norm), haystack_norm) is not None


@dataclass(frozen=True)
class GlossaryViolation:
    """One anchored glossary form that was present in the source chapter but
    whose expected target form was absent from the translation.

    `kind` is "name" | "term" | "idiom" so a consumer can weight them
    (idioms carry the highest false-positive risk; names the lowest).
    `preserve_exactly` flags identity anchors (target form == source form),
    which are the most reliable signals.
    """
    kind: str               # "name" | "term" | "idiom"
    source_form: str        # the glossary source string (as authored)
    expected_target: str    # the target form that should have appeared
    preserve_exactly: bool  # True when the anchor is identity (target == source)
    detail: str             # human-readable explanation


def _iter_terms(glossary: dict) -> Iterable[tuple[str, str | None]]:
    """Yield (term, suggested_translation) from glossary['terms'], tolerating
    both dict entries and bare strings (defensive, like _format_glossary_freeze_list).
    """
    for entry in glossary.get("terms") or []:
        if isinstance(entry, dict):
            term = entry.get("term")
            sug = entry.get("suggested_translation")
        else:
            term = str(entry) if entry else None
            sug = None
        if term:
            yield term, sug


def _iter_idioms(glossary: dict) -> Iterable[tuple[str, str | None]]:
    """Yield (phrase, suggested_translation) from glossary['idiomatic_phrases']."""
    for entry in glossary.get("idiomatic_phrases") or []:
        if isinstance(entry, dict):
            phrase = entry.get("phrase")
            sug = entry.get("suggested_translation")
        else:
            phrase = str(entry) if entry else None
            sug = None
        if phrase:
            yield phrase, sug


def check_chapter_glossary(
    source_text: str,
    target_text: str,
    glossary: dict | None,
    *,
    include_idioms: bool = True,
) -> list[GlossaryViolation]:
    """Flag anchored glossary forms present in the source but missing from the
    translation.

    Parameters
    ----------
    source_text:
        Plain text of the source chapter (tags stripped by the caller).
    target_text:
        Plain text of the translated chapter (tags stripped by the caller).
    glossary:
        The per-book glossary dict (``glossary.json`` shape). ``None`` or
        empty → no checks, empty result.
    include_idioms:
        Whether to check ``idiomatic_phrases``. Idioms match a multi-word
        source phrase literally and are the most false-positive-prone class,
        so callers that want only the high-confidence signals can disable
        them.

    Returns
    -------
    A list of :class:`GlossaryViolation`, de-duplicated by
    (kind, source_form, expected_target). Order: names, then terms, then
    idioms; within each, glossary order. Never raises on malformed entries —
    they're skipped.
    """
    if not glossary:
        return []

    src = _normalize(source_text)
    tgt = _normalize(target_text)
    if not src:
        # No source text to gate on → nothing is provably missing.
        return []

    violations: list[GlossaryViolation] = []
    seen: set[tuple[str, str, str]] = set()

    def _flag(kind: str, source_form: str, expected_target: str,
              preserve_exactly: bool, detail: str) -> None:
        key = (kind, source_form, expected_target)
        if key in seen:
            return
        seen.add(key)
        violations.append(GlossaryViolation(
            kind=kind,
            source_form=source_form,
            expected_target=expected_target,
            preserve_exactly=preserve_exactly,
            detail=detail,
        ))

    def _check(kind: str, source_form: str, expected_target: str,
               preserve_exactly: bool) -> None:
        src_n = _normalize(source_form)
        exp_n = _normalize(expected_target)
        if len(src_n) < _MIN_FORM_LEN or len(exp_n) < _MIN_FORM_LEN:
            return
        if not _appears(src_n, src):
            return  # source anchor not in this chapter → nothing to enforce
        if _appears(exp_n, tgt):
            return  # expected target form is present → adherence confirmed
        if preserve_exactly:
            detail = (
                f"{kind} {source_form!r} occurs in the source chapter but its "
                f"preserve-exactly form is absent from the translation"
            )
        else:
            detail = (
                f"{kind} {source_form!r} occurs in the source chapter but its "
                f"anchored target {expected_target!r} is absent from the translation"
            )
        _flag(kind, source_form, expected_target, preserve_exactly, detail)

    # ── Names: preserve-exactly (target form == source form) ──
    for name in glossary.get("names") or []:
        if not isinstance(name, str) or not name.strip():
            continue
        _check("name", name, name, preserve_exactly=True)

    # ── Terms: suggested target when distinct, else preserve-exactly ──
    for term, sug in _iter_terms(glossary):
        if sug and sug.strip() and _normalize(sug) != _normalize(term):
            _check("term", term, sug, preserve_exactly=False)
        else:
            _check("term", term, term, preserve_exactly=True)

    # ── Idiomatic phrases: phrase → suggested_translation ──
    if include_idioms:
        for phrase, sug in _iter_idioms(glossary):
            if sug and sug.strip():
                _check("idiom", phrase, sug, preserve_exactly=False)

    return violations


def summarize(violations: list[GlossaryViolation]) -> dict[str, int]:
    """Count violations by kind plus a total. Stable keys for surfacing to
    job state / logs: ``{"name": N, "term": N, "idiom": N, "total": N}``.
    """
    counts = {"name": 0, "term": 0, "idiom": 0}
    for v in violations:
        if v.kind in counts:
            counts[v.kind] += 1
    counts["total"] = len(violations)
    return counts
