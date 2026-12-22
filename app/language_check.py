"""Is this text in the target language, or is it still the source?

The one semantic guard in the pipeline. Everything else Libyx checks is
structural — lxml parses every fragment before it can enter the EPUB, so a model
cannot corrupt the markup. It can only fail to translate it, and until now
nothing noticed: a model that answered in the wrong language produced a
well-formed, fully-shipped EPUB, and `_apply_output_language` then stamped
`lang="sv"` onto it, actively mislabelling the result as correct.

That risk was bounded by the model registry being frozen to known-competent
frontier models. A user-supplied endpoint removes the bound, which is why this
module exists (D-237).

**Why binary, not open-set.** Libyx knows both languages before the call, so the
question is never "what language is this?" but "is it the target, or still the
source?". Restricting the candidate set to two is free accuracy.

**Why `py3langid` and not `lingua-py`.** Measured head-to-head on 705 paragraphs
of this app's own real translated output (49 Swedish books, 3 Slovenian, 1
Russian, plus their English sources):

    task                                py3langid   lingua-py
    binary, known pair (what we do)     634/705     634/705     identical
    short confusable sentences          12/12       12/12       identical
      (sv/da/no, cs/sk/pl, nl/de/fi)
    open-set (what we do NOT do)        88.4%       89.8%       lingua +1.4

lingua-py costs **293 MB** — a single monolithic compiled `.so` with the models
linked in, so it cannot be trimmed per language. py3langid is 768 KB of pure
Python (a `py3-none-any` wheel, so no cross-compile risk for the arm64 / x86_64 /
Windows builds) plus numpy. It covers all 43 of Libyx's target languages.

**Why aggregate, and why only translated chapters.** Two findings from the same
measurement decide how this must be called:

  1. Accuracy is a function of length. On the real corpus: 0-100 chars 78%,
     100-300 chars 93%, 300+ chars 94%. Per-paragraph checking would produce a
     stream of false alarms; per-chapter aggregation does not. Hence
     ``MIN_CHARS`` and a caller that passes a whole chapter.
  2. Apparatus is legitimately in the source language. Of 29 chapters flagged as
     English across 187 real Swedish chapters, **24 were correct** — copyright
     pages, indexes, acknowledgements, author bios, back-cover blurbs, which are
     deliberately not translated. Only 5 were false alarms (2.7%). So this must
     run on content the job actually translated, never on a whole book blindly.

On the negative case it is unambiguous: 43 of 43 untranslated English chapters
were flagged, 100%.

**Fail-open.** Every uncertain answer is ``unknown`` and callers must treat it as
"no signal". A guard that blocks a good run is worse than one that misses a bad
one, because the bad one is still visible to the reader.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

from app.epub import _ENGLISH_TO_BCP47

logger = logging.getLogger(__name__)

# Below this, the detector's answer is noise rather than signal — measured at
# 78% on 0-100 char samples against 94% on 300+. Callers aggregate a chapter, so
# real content clears this easily; what falls below it is a stub chapter or a
# heading, where there is nothing to judge anyway.
MIN_CHARS = 200

_lock = threading.Lock()
# `None` is a cached refusal for ONE pair (see `_identifier`) — distinct from
# `_unavailable`, which is the whole detector being absent from the build.
_identifiers: dict[tuple[str, str], object | None] = {}
_unavailable = False


_open_identifier: object | None = None


def detect_language(text: str) -> str | None:
    """Which language `text` is in, with no candidates given — or None.

    The OPEN-SET call the module docstring says it does not make, and it is not
    used where that warning applies: nothing here judges a translation. It
    labels an article the user brought (a pasted text, a dropped `.md`) so the
    pile can record something truer than the "en" it used to assume, and so the
    UI can SUGGEST that an article is already in the target language. A
    suggestion the user confirms can afford the measured 88 % — a verdict could
    not.

    Fail-open like everything else here: too little text, a missing model or a
    weak answer is None, and the caller keeps its own default.
    """
    global _open_identifier, _unavailable
    sample = " ".join((text or "").split())[:20000]
    if len(sample) < MIN_CHARS:
        return None
    with _lock:
        if _unavailable:
            return None
        if _open_identifier is None:
            try:
                from py3langid.langid import LanguageIdentifier, MODEL_FILE
                _open_identifier = LanguageIdentifier.from_pickled_model(
                    MODEL_FILE, norm_probs=True)
            except Exception as exc:  # noqa: BLE001 — missing dep must never fail an add
                logger.warning("language_check unavailable (%s) — no detection",
                               type(exc).__name__)
                _unavailable = True
                return None
        ident = _open_identifier
    try:
        code, prob = ident.classify(sample)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return None
    return str(code) if float(prob) >= 0.8 else None


@dataclass(frozen=True)
class LanguageVerdict:
    """``state`` is ``ok`` | ``source`` | ``unknown``.

    ``source`` means the text was identified as the SOURCE language — which
    covers both failure modes worth catching in one test: the model answered in
    the wrong language, and the model echoed the input untranslated. Telling
    those two apart would need the source text and buys nothing: the action is
    the same either way.
    """

    state: str
    detected: str | None = None
    reason: str = ""

    @property
    def is_wrong_language(self) -> bool:
        return self.state == "source"


def language_code(name_or_code: str | None) -> str | None:
    """A language name **or** a BCP-47 code → the ISO code the detector speaks.

    Both forms are needed because the two ends of the comparison are stored
    differently: the target arrives as Libyx's English name ("Swedish", from the
    UI), while the source lives in `meta.json` as a BCP-47 code ("en", extracted
    from the EPUB). Accepting either keeps that asymmetry out of every caller.

    Names resolve through `_ENGLISH_TO_BCP47`, the same map the EPUB writer uses
    to stamp `lang=`, so the check and the label can never disagree about what
    language was asked for. Region subtags are dropped ("pt-BR" → "pt"): the
    detector classifies languages, not locales.
    """
    raw = (name_or_code or "").strip()
    if not raw:
        return None
    code = _ENGLISH_TO_BCP47.get(raw)
    if code:
        return code.split("-")[0].lower()
    # Already a code? Accept 2-3 letter primary subtags ("en", "sv", "en-US").
    primary = raw.split("-")[0].lower()
    if primary.isalpha() and 2 <= len(primary) <= 3:
        return primary
    return None


def _identifier(source_code: str, target_code: str):
    """A detector restricted to the two candidate languages.

    Built per pair and cached. Deliberately an *instance* rather than the
    module-level `py3langid.set_languages`, which mutates global state — under
    asyncio two chapters can be checked concurrently, and a shared mutable
    candidate set would let one chapter's language pair silently decide the
    other's verdict.
    """
    global _unavailable
    key = (source_code, target_code)
    with _lock:
        if key in _identifiers:
            return _identifiers[key]
        if _unavailable:
            return None
        # Two failures reach this function and only one of them is global.
        #
        # Loading the model can fail because py3langid or its model file is not
        # in the build — a property of the binary that will be just as true on
        # the next call, so it latches and every later pair is refused without
        # paying the import again.
        try:
            from py3langid.langid import LanguageIdentifier, MODEL_FILE
            ident = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
        except Exception as exc:  # noqa: BLE001 — missing dep must never fail a job
            logger.warning("language_check unavailable (%s) — guard disabled",
                           type(exc).__name__)
            _unavailable = True
            return None
        # Restricting it to a pair can fail for THIS pair alone: `set_languages`
        # raises `Unknown language code eng` for anything outside the model's
        # vocabulary, and `language_code` accepts any 2-3 letter primary subtag,
        # so a book whose dc:language carries an ISO 639-2 code lands here. That
        # used to latch `_unavailable` as well, which disarmed the guard for
        # every pair not already cached — silently, because the guard fails open,
        # and invisibly, because en/sv stays cached from the startup probe and
        # goes on working. Cache the refusal against this pair instead.
        try:
            ident.set_languages([source_code, target_code])
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "language_check: no detector for %s→%s (%s) — this pair is "
                "unjudgeable; the guard stays armed for every other pair",
                source_code, target_code, type(exc).__name__,
            )
            _identifiers[key] = None
            return None
        _identifiers[key] = ident
        return ident


def check_text(
    text: str, *, target_language: str | None, source_language: str | None,
) -> LanguageVerdict:
    """Decide whether ``text`` is in the target language or still the source.

    Pass an aggregated chapter, not a paragraph — see the module docstring.
    Never raises: every failure path returns ``unknown``.
    """
    target = language_code(target_language)
    source = language_code(source_language)
    if not target or not source:
        return LanguageVerdict("unknown", reason="language not in the code map")
    if target == source:
        # Nothing to discriminate — the caller already blocks same-language runs.
        return LanguageVerdict("unknown", reason="source and target are the same language")

    stripped = " ".join((text or "").split())
    if len(stripped) < MIN_CHARS:
        return LanguageVerdict(
            "unknown", reason=f"too short to judge ({len(stripped)} < {MIN_CHARS} chars)")

    ident = _identifier(source, target)
    if ident is None:
        return LanguageVerdict("unknown", reason="detector unavailable")
    try:
        detected = ident.classify(stripped)[0]
    except Exception as exc:  # noqa: BLE001 — never fail a job on the guard
        logger.warning("language_check failed (%s)", type(exc).__name__)
        return LanguageVerdict("unknown", reason="detector error")

    if detected == target:
        return LanguageVerdict("ok", detected, "in the target language")
    if detected == source:
        return LanguageVerdict(
            "source", detected,
            f"reads as {source_language}, not {target_language}")
    # With a two-language candidate set this is unreachable, but a future caller
    # might widen it; treat anything unexpected as no signal rather than guess.
    return LanguageVerdict("unknown", detected, f"detected {detected!r}")


def chapter_plain_text(xhtml: str | bytes, limit: int = 20000) -> str:
    """Aggregate a translated chapter's prose into one string for the check.

    Body text only (`<p>`, `<li>`, `<blockquote>`, headings): attributes, ids and
    class names are Latin-alphabet noise that drags a short chapter toward
    English. Capped because accuracy plateaus long before a whole chapter is
    consumed and there is no reason to pay for the rest.
    """
    from lxml import etree

    try:
        parser = etree.XMLParser(recover=True, resolve_entities=False)
        root = etree.fromstring(
            xhtml.encode("utf-8") if isinstance(xhtml, str) else xhtml, parser)
    except Exception:  # noqa: BLE001 — the guard never fails a job
        return ""
    if root is None:
        return ""
    wanted = {"p", "li", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "td"}
    parts: list[str] = []
    total = 0
    for el in root.iter():
        try:
            tag = etree.QName(el).localname
        except ValueError:
            continue
        if tag not in wanted:
            continue
        text = " ".join("".join(el.itertext()).split())
        if not text:
            continue
        parts.append(text)
        total += len(text)
        if total >= limit:
            break
    return " ".join(parts)


def detector_available() -> bool:
    """True when the detector can actually load — i.e. the guard is armed.

    Exists because every other path in this module fails open: if `py3langid` or
    its model file is missing, checks silently return ``unknown`` forever and
    nothing looks wrong. In a frozen build the model ships as package data, so it
    is present only if the PyInstaller spec collected it; without this, losing it
    would be invisible until a wrong-language book reached a reader.
    """
    return _identifier("en", "sv") is not None


def reset_cache() -> None:
    """Drop cached identifiers (tests)."""
    global _unavailable
    with _lock:
        _identifiers.clear()
        _unavailable = False
