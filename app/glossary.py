"""Pass 1: book-level glossary + voice profile generation.

Schema 2.0 captures more than names/terms/notes: it adds a structured
voice profile, character speech traits, recurring idioms with locked
translations, exemplary source-target pairs, and cultural notes. All
new fields are optional so old (1.x) glossaries continue to validate
and translate without changes.
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from collections.abc import Awaitable
from typing import Any, Callable, Iterable, Optional, Type, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.custom_endpoint import endpoint_config, tuning_for
from app.translator import (
    GatewayTimeoutError,
    _acompletion_with_backoff,
    _build_system_message,
    _extraction_max_tokens,
    _extraction_thinking_kwargs,
    _persist_usage_log,
    _usage_log_ctx,
)

T = TypeVar("T", bound=BaseModel)

logger = logging.getLogger(__name__)


class GlossaryOutputTruncated(RuntimeError):
    """The model hit its output ceiling mid-JSON.

    Distinct from the ordinary parse/validation failures because retrying is
    futile against a hard cap — see the raise site in _call_json_schema.

    Raised for EVERY provider since 2026-08-11. It used to fire only for custom
    endpoints, on the reasoning that a local model would take minutes to prove
    the retry pointless. The reasoning was right and the scope was wrong: a
    reasoning model spends the same ceiling on its chain of thought, so a
    built-in model reaches the identical dead end. Measured on a DeepSeek run at
    `high` — the term pass burned 15 688 of 16 000 tokens thinking, was cut off,
    retried with the truncated reply appended (a LONGER prompt against the SAME
    ceiling) and burned a full 16 000 the second time. Two paid calls, no output,
    exactly as the raise site's own comment predicted.
    """

class GlossaryPassCancelled(RuntimeError):
    """The user cancelled while a glossary pass was between calls.

    Its own type rather than a bare RuntimeError so the phase handler can tell a
    cancel apart from a failure: a cancelled run must not raise the "voice &
    style couldn't be built" banner, which describes a fault the user did not
    cause and did not choose.
    """


_MODEL = "claude-haiku-4-5-20251001"

# Pass 1a input cap: books larger than this are sampled before being sent to
# the fast model.  Haiku's effective output ceiling (~8 k tokens ≈ 32 k chars)
# is the binding constraint, not the input window; sending 600 k chars of input
# causes a truncated JSON response for large books.
#
# 150 k chars (~37 k input tokens) is chosen so that the resulting glossary JSON
# stays comfortably under Haiku's output ceiling even for dense nonfiction.
# Sampling is spread proportionally across all chapters (see
# select_pass1a_samples) so names that appear only in later chapters are still
# captured.  This is deliberately lower than the 50 % intuition: the binding
# constraint is output tokens, not input tokens — a spread 25 % sample yields
# roughly the same output as 50 % because diminishing returns kick in fast for
# repeated proper nouns.
_PASS1A_MAX_INPUT_CHARS = 150_000

# Pass 1b (voice/style): send the full book when it is short enough that
# strategic sampling would miss meaningful portions. 150k matches Pass 1a
# so both passes see 100 % of any book under ~37 500 words.
_PASS1B_FULL_BOOK_MAX = 150_000

_SYSTEM = """\
You are a senior literary analyst preparing a translator's brief for a novel.
Your output is a JSON object that the translator will reference for every
chapter. Quality of analysis directly affects translation quality.

Extract:

NAMES — proper nouns that work as LABELS, which the translation must render
consistently across chapters: characters, plus the places and organisations
of the story. Include nicknames and variant spellings. Trademarks and company
names ("Burger King", "Apple") are labels and belong here. Do NOT include
titles of published works (books, plays, poems, films) or the names of real,
widely known public figures and authors — those are localized by normal
translation convention, not frozen.

TERMS — anything that must read the same way every time AND carries a meaning
the reader is supposed to receive. Two kinds: (a) recurring domain-specific or
stylistically important words, especially invented or author-coined terms (a
fantasy/sci-fi neologism, a concept unique to the book); (b) proper nouns built
from ordinary words whose sense matters — an inn called "The Black Swan", a
place called "Bear Tower", a group called "the Silent Order". Put those in
TERMS, not NAMES: only a TERM can carry the target rendering that keeps them
consistent, and leaving them in NAMES means every chapter re-decides them. For
each: term, brief description, and (if confident) a suggested target-language
translation that should be used consistently.

VOICE PROFILE — the author's narrative voice as a structured object:
- tone: 2-4 adjectives (e.g. "wry, comedic, affectionate")
- register: social/historical class of language ("high-class British 1930s")
- narrator_pov: who narrates and from what stance
- humor_type: only if humor is central — type of comedy used
- sentence_rhythm: typical sentence shape and pacing
- signature_devices: 3-6 specific techniques (e.g. "mock-heroic descriptions",
  "literary allusions", "comic understatement")
- period_markers: archaisms or period slang that defines the era
- pacing: overall narrative pace

IDIOMATIC PHRASES — recurring author phrases that should translate
consistently throughout the book. For each: the phrase, a suggested
target-language translation, frequency in the book ("frequent" if 10+ times,
"occasional" if 3-9, "rare" otherwise), context (when/by whom).
Aim for 8-20 entries for a typical novel. Focus on phrases that translate
poorly when handled inconsistently.

CHARACTER VOICES — for the 3-8 most prominent speaking characters: how they
speak distinctively. speech_traits in 2-4 adjectives, register, signature
phrases (their verbal tics), and gender for target-language grammatical
agreement ("masculine" / "feminine" / "nonbinary" / "unknown"). Infer gender
from the text; use "unknown" only when genuinely ambiguous.

STYLE EXAMPLES — 3-5 representative source passages from different parts of
the book, each with an exemplary target-language translation that
demonstrates the desired style. Cover at least: one dialogue exchange, one
descriptive passage, one humorous/distinctive passage. Include a brief
why_this_works note explaining the translation choices. These act as
few-shot anchors for the translator.

CULTURAL NOTES — period or culturally specific references the translator
must handle consciously (currencies, institutions, slang). Include
handling_advice for each.

STYLE_NOTES — kept for backwards compat. Leave empty list if voice_profile
covers everything.

Return ONLY valid JSON matching the provided schema. No prose outside the JSON.
Quality bar: imagine handing this to a professional translator who has not
read the book. Could they produce a stylistically consistent translation
using only your output? If yes, you've done the job.
"""


# ─── Schema ────────────────────────────────────────────────────────────────

class TermEntry(BaseModel):
    term: str
    description: str
    suggested_translation: Optional[str] = None


class IdiomaticPhrase(BaseModel):
    """Recurring author phrases that should translate consistently."""
    phrase: str
    suggested_translation: str
    frequency: str            # "frequent" | "occasional" | "rare"
    context: str
    notes: Optional[str] = None


class CharacterVoice(BaseModel):
    """How a specific character speaks. Critical for dialogue-heavy fiction.

    The field exposed to the LLM and to disk is named "register"; the
    Python attribute is "language_register" because `register` is a
    classmethod on Pydantic's BaseModel (via ABCMeta), and shadowing it
    with a field corrupts model_json_schema() — Anthropic then receives
    a malformed tool spec and silently returns {}.
    """
    model_config = {"populate_by_name": True}

    name: str
    speech_traits: str
    language_register: str = Field(alias="register")
    # N3a — grammatical gender for target-language agreement (adjective /
    # participle / pronoun inflection). "masculine" | "feminine" |
    # "nonbinary" | "unknown". Optional + defaulted so 1.x/2.0 glossaries
    # without it still validate. Note: published gender-control metrics are
    # binary; "nonbinary" is exposed but unbacked by the literature.
    gender: Optional[str] = None
    signature_phrases: list[str] = Field(default_factory=list)
    notes: Optional[str] = None

    @field_validator("speech_traits", mode="before")
    @classmethod
    def _join_trait_list(cls, v):
        """Accept a LIST of adjectives, which is what the prompt asks for.

        THE SCHEMA AND THE PROMPT DISAGREE HERE, AND THE PROMPT IS THE ONE THE
        MODEL READS. `_build_style_system_prompt` says "speech_traits in 2-4
        adjectives"; every other plural in this schema is already a `list[str]`
        (`signature_phrases`, `signature_devices`, `period_markers`), so a model
        that answers `["cynical", "weary", "morally conflicted"]` is following
        both the wording and the surrounding pattern. This is the one leaf where
        doing so is a validation error.

        MEASURED, on a live chain (*Do Machines Dream of Electric Herds*, EN→SV,
        `mistral-large-latest`, batch `aef60b84b7fd`): the answer was COMPLETE —
        voice profile, eight character voices, style examples, cultural notes —
        and every one of the eight failures was this field. Realtime survives it
        by paying for a self-correction retry; a batch cannot retry at all, so
        the entire voice pass was billed and discarded. On the app's default
        voice model that is the single most expensive line in the chain (D-322
        measured it at 62-85% of the glossary bill).

        Joining rather than raising loses nothing: the declared type is a
        human-readable adjective phrase, and ", ".join is exactly the string the
        model would have produced if it had read the type instead of the
        sentence. Blanks are dropped and non-strings stringified so one odd
        element cannot fail the whole voice.

        `mode="before"` leaves `model_json_schema()` untouched — the wire format
        stays `"type": "string"`, so no provider sees a different schema and no
        prompt hash moves. Pinned by
        `tests/test_character_voice_trait_list.py`.
        """
        if isinstance(v, (list, tuple)):
            # `x is not None` before stringifying, not after: `str(None)` is the
            # truthy word "None", which would land in a user-visible voice
            # description as if the model had written it.
            parts = [str(x).strip() for x in v
                     if x is not None and str(x).strip()]
            joined = ", ".join(parts)
            logger.info(
                "CharacterVoice.speech_traits arrived as a %d-item list — "
                "joined to %r (the prompt asks for '2-4 adjectives')",
                len(parts), joined[:80],
            )
            return joined
        return v


class VoiceProfile(BaseModel):
    """Structured author voice. Replaces freeform style_notes."""
    model_config = {"populate_by_name": True}

    tone: str
    language_register: str = Field(alias="register")
    narrator_pov: str
    humor_type: Optional[str] = None
    sentence_rhythm: str
    signature_devices: list[str] = Field(default_factory=list)
    period_markers: list[str] = Field(default_factory=list)
    pacing: Optional[str] = None


class StyleExample(BaseModel):
    """Exemplary source-target pair for few-shot guidance in Pass 2."""
    source_passage: str
    exemplary_translation: str
    why_this_works: str
    category: str             # "dialogue" | "narration" | "humor" | "description"


class CulturalNote(BaseModel):
    """Period/cultural references the translator must handle consciously."""
    reference: str
    category: str             # "currency" | "institution" | "slang" | ...
    handling_advice: str


class NameRendering(BaseModel):
    """N2 — a proper name's locked target-script spelling.

    Populated only when the target uses a non-Latin script (Cyrillic, CJK,
    Devanagari, …), where the professional convention is practical transcription
    into the target script. The real risk in a book-length work is inconsistent
    transcription across chapters, so we freeze one rendering per name. Additive
    to `names: list[str]` — that legacy list is NOT migrated.
    """
    source: str
    target_rendering: str
    # Leave the Latin form untouched (brands, codes, real widely-known figures).
    keep_latin: bool = False
    # Translate the name's *sense* (significant/allegorical names in children's/
    # fantasy fiction) rather than transcribe it phonetically.
    translate_meaning: bool = False
    notes: Optional[str] = None


class Glossary(BaseModel):
    # Legacy fields — kept for backwards compat with 1.x glossaries.
    names: list[str]
    terms: list[TermEntry]
    style_notes: list[str] = Field(default_factory=list)

    # New 2.0 fields — all optional so old glossaries still validate.
    voice_profile: Optional[VoiceProfile] = None
    idiomatic_phrases: list[IdiomaticPhrase] = Field(default_factory=list)
    character_voices: list[CharacterVoice] = Field(default_factory=list)
    style_examples: list[StyleExample] = Field(default_factory=list)
    cultural_notes: list[CulturalNote] = Field(default_factory=list)

    # N2 — locked target-script name spellings (populated only for non-Latin
    # targets; empty for Latin targets). Additive; `names` above is unchanged.
    name_renderings: list[NameRendering] = Field(default_factory=list)

    # N3b — user-set translation control (NOT extracted: the English source
    # doesn't grammatically encode formality, so the user tells the translator).
    # "formal" | "informal" | "neutral" | None (=auto: model's own judgment,
    # reproduces pre-N3b behaviour exactly). Book-level default; a per-relationship
    # override matrix is deferred (see docs/N3_N2_INVESTIGATION.md).
    formality: Optional[str] = None

    # User-set, never extracted — the sibling of `formality`, for the one question
    # about names that has no universal right answer: does an invented name built
    # from ordinary words keep its source form, or carry its meaning across?
    # Tolkien wrote a whole guide because he expected translators to disagree, and
    # Swedish is the textbook case of the argument (Ohlmarks localized nearly
    # everything; Andersson's 2004 retranslation revisited much of it).
    #
    # "domesticate" | "preserve" | None (=auto: the model judges, exactly as
    # before this field existed).
    #
    # The larger half of its value is NOT the glossary: the directive sits in the
    # system prompt and therefore governs every name in the book, including the
    # recurring ones the extraction never captured — measured at 34 of 64 books
    # (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §4.1, §8.4). A per-entry
    # rendering always outranks it; see _format_name_policy.
    name_policy: Optional[str] = None

    # User-set, never extracted — how often a term must occur in THIS book before
    # it is worth spending prompt on. The list exists to stop one thing: the same
    # recurring term arriving two different ways in two chapters. A term used
    # twice in a 660 000-character novel can still do that, but the reader is far
    # less likely to notice, and every entry is paid for in every chapter's cached
    # prefix — so where the line sits is a judgement, not a fact.
    #
    # The number is what the USER means by it: "at least N times". The renderer
    # converts to its own drop-at-or-below form. Minimum 2, because 1 would send
    # entries that cannot be rendered inconsistently at all (D-253 measured that
    # class at ~25 % of everything reaching the prompt).
    #
    # None = 2, which is exactly the behaviour before this field existed.
    #
    # NOT applied to `names` or `name_renderings`. Names are dropped wholesale on
    # a Latin-script target anyway (D-244/D-267), and name_renderings is the one
    # channel MEASURED to change translation output (+12.2 pp, §5c) — narrowing
    # that on an unmeasured threshold trades a known gain for a guess.
    #
    # UNMEASURED, and the UI says so: nobody has established how well any model
    # follows a longer or shorter glossary, so this is a dial the user is trusted
    # with rather than a setting with a right answer.
    min_term_occurrences: Optional[int] = None

    # Which extraction fields this book's glossary is built to collect. User-set,
    # never extracted — the same kind of field as `name_policy` above, and it
    # lives here for the same reason: it has to travel with the glossary into the
    # editor, the series carry-over and polish, not sit in a toggle.
    #
    # **None means every field**, which is every glossary that existed before
    # this was added, so there is no migration and no book changes behaviour.
    #
    # It is stored rather than re-derived because the Continue path cannot
    # re-derive it. `GlossaryInfo.extract_model` falls back from `names` to
    # `terms` (src-tauri/src/lib.rs), so a terms-only glossary makes the reuse
    # prefill tick Auto-glossary on — and the idempotency rule would then find
    # `names` missing and bill a Pass 1a the user explicitly declined. That is
    # D-299 in a new field, reported once already on a real book. The recorded
    # decision is the only thing that can tell "the user wants names now" apart
    # from "a checkbox was ticked on their behalf".
    collect_fields: Optional[list[str]] = None

    # Provenance — track which model produced which fields.
    schema_version: str = "2.0"
    extracted_by: dict[str, str] = Field(default_factory=dict)

    # The other half of provenance: entries a HUMAN put here. Keyed by field
    # ("names" | "terms" | "name_renderings") → the entry keys (the name string,
    # the term string, the rendering's source name).
    #
    # It exists to exempt those entries from the occurrence filter, and the
    # reason is that the filter's justification does not cover them. D-253
    # removed entries occurring 0–1 times because a term used once cannot be
    # rendered *inconsistently* — true, and the right call for a list a model
    # produced by guessing at what mattered. But consistency is not the only
    # thing a glossary buys: D-290 measured adherence at 89.0 % with the list
    # against 58.7 % without, and found that what the model does without it is
    # not leave the term in English — it picks a *different* target word. So a
    # once-occurring term still comes out wrong, just consistently wrong, and an
    # entry a person typed is a decision about which word is right rather than an
    # observation about how often it appears.
    #
    # Acute on short texts. A 2 000-word article's house terminology sits at 1–2
    # occurrences almost entirely, i.e. on the wrong side of a floor calibrated
    # against full-length books.
    #
    # A parallel list rather than a flag on the entry because `names` is a
    # `list[str]` with nowhere to put one. Written by the glossary editor, which
    # rebuilds it from the whole screen on every save (the same read that already
    # makes hiding an entry safe), so it cannot drift from the entries it names.
    user_authored: dict[str, list[str]] = Field(default_factory=dict)


# ─── N2 — non-Latin target-script gate ───────────────────────────────────────
#
# Proper-name transliteration (name_renderings) is only relevant when the target
# language is written in a non-Latin script — there the professional convention
# is practical transcription into the target script, and the book-length risk is
# inconsistent spelling across chapters. Latin-script targets keep names as-is,
# so the extraction instruction is gated off (name_renderings stays empty).
#
# Deliberately lowercase; membership is tested case-insensitively. Conservative:
# a language absent here falls through to "Latin" (no instruction) rather than
# guessing — mirrors the _QUOTE_STYLES "unknown → ASCII" stance in typography.py.
_NON_LATIN_SCRIPT_LANGUAGES: frozenset[str] = frozenset({
    # Cyrillic
    "russian", "ukrainian", "belarusian", "bulgarian", "serbian", "macedonian",
    "kazakh", "kyrgyz", "tajik", "mongolian", "tatar", "bashkir", "rusyn",
    "abkhaz", "chuvash", "udmurt",
    # Serbian is the one language here whose SCRIPT is the user's choice rather
    # than a property of the language: only the Cyrillic edition is non-Latin,
    # and "serbian (latin)" must stay out of this set for the gate to mean
    # anything. Bare "serbian" above is the source-side value.
    "serbian (cyrillic)",
    # CJK
    "chinese", "mandarin", "mandarin chinese", "cantonese",
    "simplified chinese", "traditional chinese", "japanese", "korean",
    # The five spellings above were plausible names for Chinese; none of them is
    # the name Libyx itself uses, so the gate was OFF for the only Chinese target
    # that existed — a Han-script book got no transliteration instruction at all,
    # which is precisely the case N2 was built for. Found while adding the
    # Traditional target, which would have inherited the same silence.
    "mandarin (simplified)", "mandarin (traditional)",
    # Indic (Brahmic)
    "hindi", "bengali", "bangla", "tamil", "telugu", "marathi", "gujarati",
    "kannada", "malayalam", "punjabi", "panjabi", "odia", "oriya", "assamese",
    "sinhala", "sinhalese", "nepali",
    # Arabic script
    "arabic", "persian", "farsi", "urdu", "pashto", "dari", "sindhi", "uyghur",
    # Other non-Latin scripts
    "hebrew", "yiddish", "greek", "thai", "lao", "khmer", "cambodian",
    "burmese", "myanmar", "tibetan", "georgian", "armenian", "amharic",
    "tigrinya",
})


# ─── One answer per entry ────────────────────────────────────────────────────
#
# A `suggested_translation` is a VALUE, not a comment — the whole point of the
# field is that every chapter renders the entry the same way. Measured across the
# library, 8 % of the answers that exist are not answers at all but glosses or
# choices, and the consequence is visible in the output: The Shadow of the
# Warden came back with 7 terms rendered inconsistently against 6 consistent
# ones, and every inconsistent one had a suggestion of this shape:
#
#     exultant  → "exultant (eller: 'upphöjd' som beskrivande ledord)"
#     oubliette → "oubliette (eller: 'glömskekällare')"
#     carnifex  → "karnifex (bödel)"
#
# A prompt that says "either X or Y" cannot enforce consistency. So the gloss is
# split off deterministically — no retry, no second call — and moved to
# `description`, which is the field that exists to hold exactly that. The first
# form wins, which is also the model's own preferred reading.
# See docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §8.2 / §8.5.
_ANSWER_SPLIT = re.compile(
    r"\s*[(（\[]"                      # a parenthetical gloss
    r"|\s+(?:eller|or|alt\.?|alternativt)\s+"   # an explicit choice
    r"|\s+/\s+",                       # a slash-separated choice (spaced only:
    re.IGNORECASE,                     # an unspaced slash can be part of a term)
)


def split_single_answer(value: str | None) -> tuple[str, str]:
    """Split a suggested rendering into (the one form, the commentary).

    Returns ``("", value)`` when there is no form at the front — a value that is
    only a gloss ("(mörksvart ton)") carries no answer, and saying so is more
    honest than inventing one.
    """
    raw = (value or "").strip()
    if not raw:
        return "", ""
    parts = _ANSWER_SPLIT.split(raw, maxsplit=1)
    head = parts[0].strip().strip("\"'“”‘’ ")
    if not head:
        # Nothing before the separator: the value is only commentary.
        return "", raw
    if len(parts) == 1:
        return head, ""
    # Splitting on the pattern already consumed the separator itself, so the
    # tail needs only its closing bracket removed.
    tail = parts[1].strip().rstrip(")]）").strip()
    return head, tail


def normalize_term_answers(terms: list["TermEntry"]) -> int:
    """Reduce every term's suggestion to one form, folding the rest into
    `description`. Returns how many entries were changed."""
    fixed = 0
    for entry in terms:
        head, extra = split_single_answer(entry.suggested_translation)
        if not extra:
            continue
        entry.suggested_translation = head or None
        if extra:
            entry.description = (
                f"{entry.description.rstrip('. ')}. {extra}".strip(". ").strip()
                if entry.description else extra
            )
        fixed += 1
    return fixed


def dedupe_glossary_entries(result) -> dict[str, int]:
    """Drop repeated entries from `names`, `terms` and `name_renderings`.

    MEASURED across the 65 glossaries in a real library: **72 duplicate names
    and 23 duplicate terms over 19 books**, one book carrying 16. The extraction
    simply returns the same entity twice — `Tomas Bergen` at index 0 and 41,
    `Marnock` at 75 and 77 — and nothing downstream removed it, so the review
    editor showed the user the same chip twice and the prompt spent its budget
    saying a name once per copy.

    Case-insensitive and whitespace-trimmed, the same matching D-235 needed for
    the series merge, where the conflicts were "mostly a capital letter apart".

    FIRST occurrence wins, WHOLE entry, never field-wise. That is D-235's rule
    and it is load-bearing for the same reason: filling an empty
    `suggested_translation` from a later copy looks like a free improvement and
    silently flips the polish pass's "(preserve exactly)" into "translate as X".

    Returns a per-field count of what was removed.
    """
    removed: dict[str, int] = {}

    names = getattr(result, "names", None)
    if isinstance(names, list):
        seen, kept = set(), []
        for n in names:
            key = (n or "").strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            kept.append(n)
        if len(kept) != len(names):
            removed["names"] = len(names) - len(kept)
            result.names = kept

    for field, attr in (("terms", "term"), ("name_renderings", "source")):
        entries = getattr(result, field, None)
        if not isinstance(entries, list):
            continue
        seen, kept = set(), []
        for e in entries:
            key = (getattr(e, attr, "") or "").strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            kept.append(e)
        if len(kept) != len(entries):
            removed[field] = len(entries) - len(kept)
            setattr(result, field, kept)

    return removed


# ─── One quotable string per entry ───────────────────────────────────────────
#
# The mirror of "one answer per entry" above, on the SOURCE side. `term` and each
# `names` string are matched against the book verbatim — by the render floor
# (translator._RENDER_OCCURRENCE_FLOOR), by the review editor's ranking and by
# every consistency check — so an entry carrying an editorial note is an entry
# that matches nothing at all.
#
# MEASURED over a 72-book library (docs/GLOSSARY_ZERO_COUNTS_INVESTIGATION.md §5):
# 203 of 8 097 entries carry a note, and **48 of them count zero** against 4.1 %
# of the library as a whole — an annotated entry is ~6x more likely to fall under
# the floor. What falls is not the tail: `station wagon (creature)` is the
# antagonist of *Mile 81* and occurs 46 times; `Zip (Charlie)` occurs 292 times.
#
# TWO rules ship and THREE were measured and refused. The refusals matter more
# than the rules, because each of them looks obviously right until it is counted:
#
#   * An UNSPACED slash — `bull/bulls`, `social media/Instagram` — is 13 of the
#     40 rescues and would be the biggest single win. Refused: 2 of the 12 such
#     entries in the library ALREADY count above zero, and one of them is
#     `07/14/89`, a K. Ashgrove novel named inside another Ashgrove story. Splitting
#     a title is a data error, not a normalisation. `_ANSWER_SPLIT` reached the
#     same conclusion on the answer side ("an unspaced slash can be part of a
#     term") before this had numbers behind it.
#   * A LEADING ARTICLE — `the Consumer` — is worth 5 entries and cannot be told
#     apart from `The Drawing` or `The Black Swan`, where the article is the name.
#   * A COLON TAIL is worth exactly 1 entry in the library, and a subtitle is
#     part of a work's title.
_TRAILING_NOTE = re.compile(r"\s*[(（\[]([^)）\]]*)[)）\]]\s*$")
_SPACED_SLASH = re.compile(r"\s+/\s+")
# A parenthetical after a NAME is as often a second name as it is a gloss —
# `Zip (Charlie)`, `Artificial Intelligence (AI)` — and `names` is a list[str]
# with nowhere to file commentary, so the choice is promote or discard. Promoted
# only when the note is shaped like a name: it starts with a capital and is short
# enough not to be a sentence. `(creature)` and `("house of chains")` fail on the
# first test, `(as opposed to Romantic)` on both.
_NAME_SHAPED = re.compile(r"^[^\W\da-z_][^\s]*(?:\s+\S+){0,2}$", re.UNICODE)


def _split_source_note(value: str) -> tuple[str, list[str]]:
    """Split an entry's source string into (the quotable string, the notes).

    Returns the value unchanged with no notes when neither rule fires, so an
    entry this cannot improve is byte-identical afterwards — which is what makes
    the whole pass safe to run unconditionally at the end of every extraction.
    """
    raw = (value or "").strip()
    if not raw:
        return raw, []
    notes: list[str] = []
    trailing = _TRAILING_NOTE.search(raw)
    if trailing and raw[: trailing.start()].strip():
        raw = raw[: trailing.start()].strip()
        note = trailing.group(1).strip().strip("\"'“”‘’ ")
        if note:
            notes.append(note)
    parts = [p.strip() for p in _SPACED_SLASH.split(raw) if p.strip()]
    if len(parts) > 1:
        raw, extra = parts[0], parts[1:]
        notes = extra + notes
    return raw, notes


def strip_entry_annotations(result) -> dict[str, int]:
    """Reduce `terms` and `names` to the string the book actually prints.

    A term keeps its head and the note joins its `description`, exactly as
    `normalize_term_answers` does on the answer side. A name keeps its head and
    the note becomes a SECOND name when it is name-shaped, or is discarded when
    it is not — `names` has no field for commentary, and an entry that matches
    nothing is worth less than a note that is lost.

    Never touches `name_renderings`. Its entries are keep-vs-translate decisions
    and D-256 measured a manufactured instruction there as WORSE than none
    (0.068 → 0.153); a rule that has not been measured on that field does not get
    to run on it just because the shape looks similar.

    Returns a per-field count of what changed.
    """
    changed: dict[str, int] = {}

    terms = getattr(result, "terms", None)
    if isinstance(terms, list):
        n = 0
        for entry in terms:
            head, notes = _split_source_note(getattr(entry, "term", "") or "")
            if not notes or not head:
                continue
            entry.term = head
            extra = "; ".join(notes)
            entry.description = (
                f"{entry.description.rstrip('. ')}. {extra}".strip(". ").strip()
                if getattr(entry, "description", "") else extra
            )
            n += 1
        if n:
            changed["terms"] = n

    names = getattr(result, "names", None)
    if isinstance(names, list):
        # Rebuilt rather than edited in place: a promoted note becomes a new
        # entry, and it has to be deduped against names that already exist —
        # `Artificial Intelligence (AI)` beside a plain `AI` is the common case,
        # not the exotic one.
        seen = {(s or "").strip().lower() for s in names}
        rebuilt: list[str] = []
        n = 0
        for value in names:
            head, notes = _split_source_note(value if isinstance(value, str) else "")
            if not head:
                rebuilt.append(value)
                continue
            if notes:
                n += 1
            rebuilt.append(head)
            seen.add(head.lower())
            for note in notes:
                if note.lower() in seen or not _NAME_SHAPED.match(note):
                    continue
                seen.add(note.lower())
                rebuilt.append(note)
        if n:
            changed["names"] = n
            result.names = rebuilt

    return changed


def _log_answer_normalisation(caller: str, result) -> None:
    """Apply both normalisers to whatever the extraction returned, and say so.
    Silent repair of model output is how a defect stays invisible for a year."""
    terms = getattr(result, "terms", None) or []
    renderings = getattr(result, "name_renderings", None) or []
    n_terms = normalize_term_answers(terms)
    n_rend = normalize_rendering_answers(renderings)
    if n_terms or n_rend:
        logger.info(
            "[%s] reduced %d term suggestion(s) and %d name form(s) to a single "
            "form; the commentary moved to description/notes",
            caller, n_terms, n_rend,
        )
    # Here as well as at the end of the extraction, and both are needed. This one
    # reaches `build_glossary_with_model`, which has NO supplements — its Pass 1a
    # answer is the finished glossary and it writes straight to disk, so the
    # closing pass in `build_glossary_fast` never sees it. Running here first also
    # means the candidate pass and the term pass are handed a clean exclusion
    # list: `station wagon (creature)` used to exclude nothing, so the term pass
    # was free to propose `station wagon` again as if it were new.
    #
    # Safe to run twice because `_split_source_note` returns its input unchanged
    # when neither rule fires, which is exactly what an already-stripped entry
    # looks like.
    stripped = strip_entry_annotations(result)
    if stripped:
        logger.info(
            "[%s] removed an editorial note from %s", caller,
            ", ".join(f"{k} ×{v}" for k, v in sorted(stripped.items())),
        )
    # Runs on both Pass 1a paths because it hangs off this helper rather than
    # off the call sites — the same reason the two supplements live inside
    # build_glossary_fast (D-240's mirrored-by-hand shape).
    dropped = dedupe_glossary_entries(result)
    if dropped:
        logger.info(
            "[%s] removed duplicate entries: %s",
            caller, ", ".join(f"{k} −{v}" for k, v in sorted(dropped.items())),
        )


class _AnswerRejected(Exception):
    """An answer that satisfies the schema and is still not good enough.

    Its own type so it cannot be confused with `ValidationError`: the two take
    the same retry path but end differently. A schema failure that runs out of
    retries RAISES, because an unparseable answer is nothing. A rejected answer
    that runs out of retries is RETURNED, because a third of a glossary beats
    none and the downstream supplements can still work with it.
    """


def pass1a_answer_rejection(
    result, *, asked_names: bool, asked_terms: bool, asked_idioms: bool,
) -> "str | None":
    """Why this Pass 1a answer is not good enough, or None if it is.

    THE RULE: any requested field that came back empty rejects the answer.

    That is deliberately aggressive, and the aggression is measured rather than
    assumed. The investigation's own first draft said "reject only when NO
    requested field came back" — which would not have fired on the case it was
    written for, because the collapse that started all this returned 15 idioms
    and nothing else. A rule that misses its own motivating example is the wrong
    rule.

    The cost of being wrong in each direction was measured before choosing:

      * FALSE POSITIVE — a book that genuinely has none of some field pays for
        one extra call. `idiomatic_phrases` is written by Pass 1a alone (the
        candidate pass writes names and terms; the term pass writes terms), so
        the stored library measures this directly: **1 of 69 glossaries has no
        idioms, 0 have no terms**. Roughly a 1.4 % retry rate for a real reason.
      * FALSE NEGATIVE — the names and terms of a whole book are lost, rescued
        only partially and only by accident, by a candidate pass that exists for
        a different purpose. Measured at 11 of 15 calls on the default
        extraction model.

    One extra call against most of a book's glossary is not a close call.

    Bounded by `max_validation_retries` at the call site, so the worst case is
    one extra Pass 1a per run, and the answer is kept either way.
    """
    empty = [
        f for f, on in (("names", asked_names), ("terms", asked_terms),
                        ("idiomatic_phrases", asked_idioms))
        if on and not (getattr(result, f, None) or [])
    ]
    if not empty:
        return None
    return (
        f"the answer came back with no {', '.join(empty)} although the prompt "
        f"asked for {'them' if len(empty) > 1 else 'it'} — return every "
        f"requested field, non-empty"
    )


def log_pass1a_field_coverage(
    caller: str, result, *,
    asked_names: bool, asked_terms: bool, asked_idioms: bool,
) -> list[str]:
    """Say so when Pass 1a answered in fewer fields than it was asked for.

    Returns the requested-but-empty field names (empty list = nothing to say),
    so a caller can act on it; today every caller only logs.

    WHY THIS EXISTS. Measured over 15 calls on `claude-haiku-4-5`
    (`docs/PASS1A_FIELD_COLLAPSE_INVESTIGATION.md`): 11 of them populated
    exactly ONE of the three fields the prompt asked for — 0 names, 0 terms, 15
    idiomatic phrases on a book whose cast the candidate pass then recovered in
    full. Not a truncation and not a refusal; `stop_reason=tool_use` with ~900
    output tokens of 32 000 allowed. Batch and realtime returned the same shape
    on the same input, so it is a property of the extraction call rather than of
    either path.

    It went unseen for a year because nothing could see it. Every `FastGlossary`
    field carries a default — deliberately, so a model that answers exactly what
    a narrowed prompt asked for does not fail validation (D-316) — so a
    one-field answer VALIDATES, `_call_json_schema`'s self-correction retry
    fires only on `ValidationError` and is therefore unreachable, and
    `classify_candidates` writes into the same `names` list afterwards and
    covers the damage. The library's reassuring "30 of 30 Haiku glossaries carry
    names" is equally consistent with routine collapse plus a free generator
    carrying it; nothing on disk separates the two writers.

    WARNING rather than INFO: this is a paid pass returning a fraction of what
    was bought. The completion-token count that separates the two outcomes
    cleanly (complete 2 437–3 608, collapsed 802–1 467, no overlap) is already
    on the adjacent `LLM response from {caller}` line, so it is not repeated
    here.

    `name_renderings` is deliberately NOT checked. It is a prompt SUFFIX rather
    than one of the three blocks, it is gated on the target language, and
    `drop_inert_name_renderings` empties it legitimately on a Latin target
    (117 of 118 on the run that prompted D-256) — so a name-form check would
    warn on ordinary healthy runs, which is how a warning stops being read.
    """
    asked = [f for f, on in (("names", asked_names), ("terms", asked_terms),
                             ("idiomatic_phrases", asked_idioms)) if on]
    empty = [f for f in asked if not (getattr(result, f, None) or [])]
    if empty and len(empty) < len(asked):
        logger.warning(
            "[%s] Pass 1a asked for %s but %s came back empty — the model "
            "answered in %s only. See PASS1A_FIELD_COLLAPSE_INVESTIGATION.md",
            caller, ", ".join(asked), ", ".join(empty),
            ", ".join(f for f in asked if f not in empty),
        )
    elif empty:
        logger.warning(
            "[%s] Pass 1a asked for %s and returned none of them — this book "
            "has no glossary from this pass. See "
            "PASS1A_FIELD_COLLAPSE_INVESTIGATION.md",
            caller, ", ".join(asked),
        )
    return empty


def normalize_rendering_answers(renderings: list["NameRendering"]) -> int:
    """Same rule for name renderings: one form, no parentheticals. A rendering
    that reduces to nothing falls back to the source, which is `keep_latin`
    behaviour and the safe default."""
    fixed = 0
    for entry in renderings:
        head, extra = split_single_answer(entry.target_rendering)
        if not extra:
            continue
        entry.target_rendering = head or entry.source
        entry.notes = f"{entry.notes}. {extra}".strip(". ") if entry.notes else extra
        fixed += 1
    return fixed


def rendering_is_keep_as_is(entry: "NameRendering") -> bool:
    """True when a name form says "leave it exactly as written" — `keep_latin`,
    an empty form, or a form identical to the source.

    ONE predicate, two callers, deliberately. The top-up (D-255) already
    declined answers of this shape; the extraction's own entries were left
    alone because the cell that measured it showed only 6 of 61. Extending the
    rule to extraction meant either a second copy of the test or this — and a
    rule mirrored by hand into two places is the shape that produced D-240.

    NOTE the asymmetry this does NOT capture: on a non-Latin target the same
    entry is meaningful ("keep this brand in Latin script inside Cyrillic"),
    which is the case N2 was built for. The script gate belongs to the caller,
    not here, so that this stays a statement about the entry alone.
    """
    source = (entry.source or "").strip()
    rendering = (entry.target_rendering or "").strip()
    return bool(entry.keep_latin) or not rendering or rendering.lower() == source.lower()


def drop_inert_name_renderings(result, target_language: str | None) -> int:
    """On a Latin-script target, drop name forms that carry no decision.

    MEASURED on a real run before this existed (*Crows Discover Fire*, EN→SV,
    `gpt-5.4-mini`): 117 of 118 name forms said "keep as written" — every
    person name and every real place, `Wallace`, `Owensboro`, `Indianapolis`.
    Exactly one carried a change, `Ireland → Irland`. After the occurrence
    filter, 55 of the 56 that reached the translation prompt were inert.

    That is the class D-255 measured as actively harmful: told to leave a name
    in English the translator obeys about two times in three, and a
    partly-obeyed instruction is worse than none — without it the model renders
    the name the same way every time. D-255 fixed the top-up and left this half
    open (the `KL` blocker) because its own cell showed 6 of 61; at 117 of 118
    the same mechanism is simply much larger than the sample suggested.

    Runs at extraction, not at prompt-render, so the entries never reach the
    review editor either — unlike the occurrence filter (D-253), which must keep
    its dropped entries in storage for the next volume of a series. These carry
    nothing to keep: a form identical to its source is what happens by default,
    and the form was generated for *this* target language anyway.

    Returns how many were dropped. Never raises: a glossary is still a glossary
    without this.
    """
    if target_uses_non_latin_script(target_language):
        return 0
    entries = getattr(result, "name_renderings", None) or []
    kept = [e for e in entries if not rendering_is_keep_as_is(e)]
    dropped = len(entries) - len(kept)
    if dropped:
        result.name_renderings = kept
        logger.info(
            "Dropped %d keep-as-is name form(s) of %d (Latin target — a form "
            "equal to its source instructs nothing and measured worse than "
            "silence); %d carrying a real change kept",
            dropped, len(entries), len(kept),
        )
    return dropped


def target_uses_non_latin_script(target_language: str | None) -> bool:
    """True when the target language is written in a non-Latin script and so
    benefits from N2 name transliteration. Case/whitespace-insensitive."""
    return (target_language or "").strip().lower() in _NON_LATIN_SCRIPT_LANGUAGES


def _name_policy_extraction_instruction(policy: str | None) -> str:
    """Tell the extractor which way the user wants invented names to go.

    Without this the policy would only reach the translate prompt, and the
    extraction would fill `name_renderings` to its own taste — so a user who
    asked for "translate their meaning" would get a list of keep-as-is forms and
    have to overrule every row by hand. The two must agree.

    Empty for "auto", which is the pre-policy behaviour.
    """
    level = (policy or "").strip().lower()
    if level == "domesticate":
        return (
            "\n\nNAMING POLICY FOR THIS BOOK — the reader should receive the "
            "meaning of invented names. A name built from ordinary words (an inn "
            "called \"The Black Swan\", a place called \"Bear Tower\") belongs in "
            "TERMS with a target-language rendering, not in NAMES. Trademarks, "
            "company names, product codes, ship names and the names of real "
            "people are the exception: those stay in NAMES, unchanged."
        )
    if level == "preserve":
        return (
            "\n\nNAMING POLICY FOR THIS BOOK — invented names keep their source "
            "form, even when built from ordinary words (\"The Black Swan\", "
            "\"Bear Tower\"). Put them in NAMES and repeat the source form as "
            "their rendering. Only names with an established target-language "
            "form (countries, major places, well-known institutions) get a "
            "different rendering."
        )
    return ""


def _name_rendering_extraction_instruction(target_language: str | None) -> str:
    """Ask the extractor to decide one form per proper name.

    Two variants of the same question, because the question differs by script:

    * **Non-Latin target** — how is this name *spelled* in the target script?
      The book-length risk is inconsistent transcription across chapters.
    * **Latin target** — does this name change *at all*, and into what? This was
      gated off entirely until session 197, on the reasoning that Latin-script
      targets keep names as-is. Measured, that reasoning was wrong twice over:
      the finished Swedish translation of one library book renders *Amazon* as
      *Amazon* 85 times and *Amazonas* 170 times in the same volume, and a bare
      name list scores 81.4 % on using one agreed form against 93.5 % for a list
      that states the form — 65 % of the errors removed
      (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §5c).

    The Latin variant deliberately does NOT mention `translate_meaning`. Whether
    an invented name carries its sense across is the book-level policy question
    (`name_policy`), not a per-name one the extractor should answer unprompted —
    it runs before the user has stated a preference.
    """
    lang = (target_language or "").strip()
    if target_uses_non_latin_script(target_language):
        return (
            f"\n\nNAME RENDERINGS — {lang} uses a non-Latin script. For each proper "
            f"name in NAMES, add a `name_renderings` entry giving its practical "
            f"transcription into the {lang} script: {{source, target_rendering}}. "
            f"Use the established {lang} exonym for well-known place names where one "
            f"exists. Set keep_latin=true only for names conventionally left in "
            f"Latin (brands, product codes, real widely-known figures). Set "
            f"translate_meaning=true only for significant/allegorical names whose "
            f"sense should be translated (children's/fantasy fiction). Keep each "
            f"rendering consistent — exactly one spelling per name."
        )
    if not lang:
        return ""
    return (
        f"\n\nNAME FORMS — for each proper name in NAMES, add a `name_renderings` "
        f"entry stating the single form that must appear throughout the {lang} "
        f"translation: {{source, target_rendering, keep_latin}}.\n"
        f"- Set keep_latin=true, and repeat the source in target_rendering, for "
        f"names that conventionally stay exactly as written: trademarks and "
        f"company names, product codes, ship and vessel names, and the names of "
        f"real people.\n"
        f"- Otherwise give the established {lang} form where one exists (countries, "
        f"major places, well-known institutions), and the source form again when "
        f"there is none.\n"
        f"- Give the dictionary (base) form, never an inflected one.\n"
        f"- Exactly one entry per name, and exactly ONE form per entry. Never an "
        f"alternative, a slash, or a parenthetical gloss — a form that offers a "
        f"choice cannot keep the book consistent, which is the only reason this "
        f"list exists."
    )


# ─── Builder ───────────────────────────────────────────────────────────────

def _persist_failure_log(
    log_path: Optional[Path],
    caller: str,
    attempt: int,
    raw_response: str,
    errors: str,
) -> None:
    """Append a failure record to the per-book log. Best-effort; never raises.

    Failure logs accumulate forever today — Pass 1b reliability is enough of
    an unknown that we want every raw bad response captured for later review.
    GC / rotation can land later if log files ever get unwieldy.
    """
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n{'=' * 70}\n")
            fh.write(f"[{timestamp}] {caller} attempt {attempt} failed\n")
            fh.write(f"{'=' * 70}\n")
            fh.write(f"VALIDATION ERRORS:\n{errors}\n\n")
            fh.write(f"RAW RESPONSE:\n{raw_response}\n")
    except Exception as exc:
        logger.warning(
            "Could not write failure log to %s: %s", log_path, exc,
        )


def _extract_json_payload(message, caller: str) -> str:
    """Pull the JSON-schema payload out of a chat completion Message,
    trying every plausible LiteLLM-internal location in order. Returns
    a JSON-parseable string ("{}" if nothing valid is found).

    Why this exists: LiteLLM's Anthropic adapter has two output modes
    for `response_format={"type": "json_schema", ...}`:

    1. "JSON-mode magic" (the happy path): when Anthropic returns a
       single tool_use block with name == RESPONSE_FORMAT_TOOL_NAME,
       LiteLLM rewrites the message via _convert_tool_response_to_message
       so `message.content` is the inner JSON string. Most calls take
       this path; reading content directly works.

    2. "Tool-mode passthrough": if the magic doesn't activate (multiple
       tool_use blocks, mismatched tool name, parse error on arguments),
       the Message comes back with content=None and the actual payload
       is in `message.tool_calls[0].function.arguments`.

    Empirically observed in this codebase: ~75% of Pass 1b first-attempts
    on Anthropic models (Awareness/Stoic Opus + Wodehouse Haiku, 3/4
    historical samples) ended up in mode 2. Reading content gave "{}",
    which Pydantic rejected as missing voice_profile, which triggered
    the strict-validation retry that doubled Pass 1b cost. tool_calls
    behaviour was non-reproducible at fix time (2 fresh runs both
    landed in text-mode), so the extractor is built defensively against
    both modes plus a couple of speculative fallbacks rather than
    relying on a single reproducer.

    Paths checked, in order of likelihood:
      1. message.content — text mode (most common)
      2. message.tool_calls[0].function.arguments — tool-use mode
         (Anthropic json_schema fallback). function may be dict or
         object depending on LiteLLM version; both are handled.
      3. message.provider_specific_fields[...] — defensive against
         future LiteLLM versions that move payloads into the provider
         passthrough field. Skips keys that aren't strings or aren't
         JSON-parseable.

    If every path fails, dumps the full message structure to the
    worker log so the next occurrence is diagnostic instead of silent,
    and returns "{}" so downstream behaves the same as the old code —
    Pydantic raises, normal retry cascade kicks in.
    """
    def _get(obj, key):
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    # Path 1: text mode (content is a string)
    content = getattr(message, "content", None) or ""
    if isinstance(content, str) and content.strip():
        return content

    # Path 2: tool-use mode (Anthropic + json_schema, magic-miss case)
    tool_calls = getattr(message, "tool_calls", None) or []
    for call in tool_calls:
        function = _get(call, "function")
        if function is None:
            continue
        arguments = _get(function, "arguments")
        if isinstance(arguments, str) and arguments.strip():
            try:
                json.loads(arguments)
            except json.JSONDecodeError:
                continue
            return arguments

    # Path 3: provider_specific_fields (defensive against future LiteLLM
    # versions that surface the payload here instead of on tool_calls).
    psf = getattr(message, "provider_specific_fields", None)
    if isinstance(psf, dict):
        for key in ("raw_response", "tool_use", "tool_calls", "json_payload"):
            value = psf.get(key)
            if isinstance(value, str) and value.strip():
                try:
                    json.loads(value)
                except json.JSONDecodeError:
                    continue
                return value

    # All known paths empty — log the message shape so next occurrence
    # is diagnostic rather than silent.
    try:
        dump = (
            message.model_dump()
            if hasattr(message, "model_dump")
            else dict(vars(message))
        )
    except Exception as exc:
        dump = {"_dump_error": str(exc), "_repr": repr(message)}
    logger.warning(
        "[%s] _extract_json_payload found no JSON in any known path. "
        "Message structure follows; please add the new path to "
        "_extract_json_payload:\n%s",
        caller, json.dumps(dump, default=str, indent=2)[:6000],
    )
    return "{}"


def _schema_allows_string(field_schema: dict) -> bool:
    """Return True if a Pydantic-generated JSON sub-schema accepts string
    values. Used by _coerce_string_encoded_objects to decide whether a
    string value in the response is legitimate or a sign of LLM-side
    over-escaping. Recurses into anyOf/oneOf so Optional[str] is detected.
    """
    if field_schema.get("type") == "string":
        return True
    for key in ("anyOf", "oneOf"):
        for option in field_schema.get(key, []):
            if isinstance(option, dict) and _schema_allows_string(option):
                return True
    return False


def _coerce_string_encoded_objects(
    data: dict, schema: dict, caller: str,
) -> int:
    """Re-parse top-level string values that the schema expects to be
    objects or arrays. Returns the number of fields fixed.

    Catches the Opus-4.7 quirk where the model returns
    `{"voice_profile": "{\"tone\": …}"}` instead of nesting the object.
    Generalised — any nested-model or list field benefits, not just
    voice_profile.

    Conservative: only top-level fields, only fields whose schema
    forbids strings, only values that look like JSON (start with `{` or
    `[`). Anything else is left alone for Pydantic to complain about
    normally.
    """
    if not isinstance(data, dict):
        return 0
    properties = schema.get("properties", {})
    fixed = 0
    for field_name, field_schema in properties.items():
        if not isinstance(field_schema, dict):
            continue
        value = data.get(field_name)
        if not isinstance(value, str):
            continue
        if _schema_allows_string(field_schema):
            # Field legitimately accepts a string (e.g. tone is `str`).
            # Don't second-guess.
            continue
        stripped = value.strip()
        if not stripped or stripped[0] not in "{[":
            continue
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            # Not actually JSON — let Pydantic raise its normal
            # "expected dict, got string" so the failure log captures it.
            continue
        # Only replace if parse gave us a structured value matching
        # the schema's spirit (dict for object schemas, list for arrays).
        # Strings-that-parse-to-numbers etc. don't help here.
        if isinstance(parsed, (dict, list)):
            data[field_name] = parsed
            fixed += 1
            logger.debug(
                "[%s] coerced %r from JSON-encoded string to %s",
                caller, field_name, type(parsed).__name__,
            )
    return fixed


# LiteLLM adapters sometimes wrap the real json_schema payload in a single-key
# envelope instead of returning it at top level:
#   Anthropic tool-use   → {"parameter": {...}}
#   Sonnet 5 json_schema → {"json_value": {...}}, {"value": {...}},
#                          {"$PARAMETER_NAME": {...}}, {"params": {...}}
#                          (all four observed 2026-07-02, Pass 1b, same model —
#                          a NEW key can appear on any call, so a whitelist can
#                          never keep up)
# Left unpeeled, Pydantic validates the wrapper and reports every real field as
# "missing" — which for StyleAnalysis means voice_profile is absent, the strict
# path retries and fails, and Pass 1b degrades to a fast-only glossary (no
# character_voices, so no N3 gender). Worse, an all-optional schema
# (StyleAnalysisPermissive) VALIDATES the bare wrapper as an empty object, so
# the envelope silently erases the entire payload instead of failing loudly.
# Known keys are always peeled; beyond that, _unwrap_envelope peels ANY single
# unknown key whose dict value contains at least one of the schema's own
# top-level properties (schema-aware tier — see `expected_keys`).
_ENVELOPE_WRAPPER_KEYS: frozenset[str] = frozenset(
    {"parameter", "json_value", "value"}
)


def _unwrap_envelope(data, expected_keys=None):
    """Peel single-key LLM response envelopes so validation sees the real object.

    Two tiers:
      1. Known LiteLLM wrapper keys (`_ENVELOPE_WRAPPER_KEYS`) always peel.
      2. Schema-aware: with `expected_keys` (the schema's top-level property
         names), any single key that is NOT itself an expected property but
         wraps a dict containing at least one expected property peels too —
         this catches novel wrapper keys without ever peeling a legitimate
         single-field payload.

    Returns `data` unchanged if it isn't a recognised envelope. Loops so a
    doubly-wrapped payload is fully unwrapped."""
    expected = frozenset(expected_keys or ())
    while isinstance(data, dict) and len(data) == 1:
        key = next(iter(data))
        value = data[key]
        if not isinstance(value, dict):
            break
        if key in _ENVELOPE_WRAPPER_KEYS:
            data = value
            continue
        if expected and key not in expected and any(k in expected for k in value):
            data = value
            continue
        break
    return data


async def _call_json_schema(
    *,
    model: str,
    system_prompt: str,
    user_content: str,
    schema: dict,
    schema_name: str,
    max_tokens: int,
    caller: str,
    validate_with: Optional[Type[T]] = None,
    max_validation_retries: int = 1,
    failure_log_path: Optional[Path] = None,
    attempts_counter: Optional[list[int]] = None,
    cap_thinking: bool = True,
    accept: "Callable[[Any], str | None] | None" = None,
) -> "dict | T":
    """Call the LLM with a json_schema response format and return the parsed
    payload, with the LiteLLM Anthropic-tool-use envelope unwrapped.

    Centralises the shared concerns: semaphore, response logging, max_tokens
    truncation warning, and the {"parameter": {...}} unwrap quirk.

    If `validate_with` is supplied, the function returns an instance of that
    class and retries up to `max_validation_retries` times on ValidationError.

    `accept` is an optional second gate for answers the SCHEMA cannot reject:
    it receives the validated object and returns a reason string to reject it,
    or None to keep it. A rejection retries exactly like a schema failure, but
    the last attempt RETURNS the answer rather than raising — see the handler.
    Callers use it for "the model answered somewhere else", which is a quality
    judgement only the caller can make.

    `cap_thinking` applies the same reasoning cap translate and polish use. ON
    by default because every other caller here is an EXTRACTION step — a
    structured-output task where thinking is what D-166 measured it to be on
    translate: neutral-to-harmful, and billed as output. Pass 1b opts out: voice
    and style analysis is a judgement task, closer to the critic (which D-166
    deliberately left uncapped) than to extraction, and nothing has measured
    which way it goes. Capping it blind is the move
    `feedback_empirical_model_params` exists to prevent.
    The retry prompt includes the previous bad response and the specific
    validation errors so the model can self-correct.

    On every validation failure (including the final one), the raw model
    response is written to `failure_log_path` (if supplied) so a human can
    inspect what the model actually returned.

    When `validate_with` is None, behaviour is identical to the previous
    version: returns a `dict`, no retries, no validation. External callers
    that still pass dicts continue to work unchanged.

    `attempts_counter`, when provided, is a single-element mutable list whose
    [0] index is incremented before each LLM call. Lets `build_style_analysis_realtime`
    (and other callers that wrap multiple `_call_json_schema` invocations)
    report total provider calls back to job state for cost calibration —
    see docs/CALIBRATION.md "Pass 1b retry-frekvens".
    """
    last_raw: str = ""
    last_errors: str = ""
    # The best answer seen so far that was merely REJECTED (short) rather than
    # invalid. Survives the retry so an unparseable second attempt cannot
    # destroy a usable first one — see the ValidationError handler below.
    rejected: "T | None" = None

    # A custom endpoint gets the ceiling its mode was tuned for. Every caller
    # here asks for 24–32k, which an unknown server may reject outright rather
    # than simply return less — and on a local model every output token is
    # wall-clock time. Clamping is safe for Pass 1a specifically because
    # _PASS1A_MAX_INPUT_CHARS was itself calibrated against an ~8k-token output
    # ceiling (see its comment), which is exactly the local mode's cap; the
    # input side therefore needs no second adjustment. Built-in models are
    # untouched — tuning_for returns None for every non-custom id.
    # Direct DeepSeek gets a raised ceiling — its thinking is billed against the
    # same budget as the answer (see _extraction_max_tokens), and its answers
    # alone have been measured to overrun the smaller pass constants. Applied
    # here rather than at each call site so every extraction pass that routes
    # through this helper is covered by one rule; the batch request builders
    # call the same function so the two paths keep quoting the same room.
    max_tokens = _extraction_max_tokens(model, max_tokens)

    # A custom endpoint gets the ceiling its mode was tuned for, and does so
    # AFTER the raise above: an unknown local server is the one case that cannot
    # absorb a 64000-token request, so its clamp must have the last word.
    #
    # Unless the user chose "Longest answer" themselves. Its text promises "the
    # most one request may write, thinking included", and the clamp used to
    # turn that into min(pass, chosen): a choice could lower a glossary ceiling
    # but never raise one. A reasoning model behind a gateway then hit Pass 1a's
    # 32000 with 128000 chosen, six paid runs in a row (field report
    # 2026-11-23). A chosen value is the room for every pass — raised for a
    # model that thinks, lowered for a server that refuses large requests — and
    # Automatic keeps the clamp exactly as it was.
    endpoint_tuning = tuning_for(model)
    if endpoint_tuning is not None:
        endpoint = endpoint_config()
        if endpoint is not None and endpoint.max_output_tokens is not None:
            max_tokens = endpoint_tuning.max_output_tokens
        else:
            max_tokens = min(max_tokens, endpoint_tuning.max_output_tokens)

    for attempt in range(max_validation_retries + 1):
        if attempts_counter is not None:
            attempts_counter[0] += 1
        # Build the messages: on retry, prepend a self-correction message
        # showing the model what it returned and what was wrong.
        # _build_system_message wraps with cache_control on Anthropic/Gemini
        # so the stable system prefix gets cached across validation retries
        # within the same _call_json_schema invocation, and across separate
        # _call_json_schema calls within the same book run that share the
        # same system prompt.
        messages: list[dict] = [_build_system_message(system_prompt, model)]
        if attempt > 0 and last_raw:
            correction = (
                f"Your previous response did not satisfy the schema.\n\n"
                f"PREVIOUS RESPONSE:\n{last_raw[:4000]}\n\n"
                f"VALIDATION ERRORS:\n{last_errors[:2000]}\n\n"
                f"Please return a complete JSON object that satisfies the "
                f"schema. Required fields must be present and non-empty. "
                f"Return the object itself at the top level — do NOT wrap "
                f"it under an envelope key such as \"params\", \"value\", "
                f"or a placeholder like \"$PARAMETER_NAME\". "
                f"If you genuinely cannot extract a value for a required "
                f"field, provide a reasonable placeholder rather than "
                f"omitting it."
            )
            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": last_raw or "{}"})
            messages.append({"role": "user", "content": correction})
        else:
            messages.append({"role": "user", "content": user_content})

        # _acompletion_with_backoff handles per-provider semaphore, adaptive
        # delay, retry/backoff for rate-limit and transient errors, and
        # response diagnostics logging. The validation-retry loop above is a
        # separate concern (schema-fail self-correction) and stacks on top.
        print(
            f'[{time.time():.3f}] LLM call from {caller} '
            f'(validation attempt {attempt + 1}/'
            f'{max_validation_retries + 1})'
        )
        result = await _acompletion_with_backoff(
            _caller=caller,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            # Thinking, capped. `_acompletion_with_backoff` does NOT apply a
            # cap — its callers do — and this one never did, so every extraction
            # call ran at the provider's default. On `gemini-3.6-flash` that is
            # 851/917/816 completion tokens for a 199-token prompt asking for
            # five names; with the cap, 51/51/50. Output on that model bills at
            # five times flash-lite's rate, two of the four Gemini entries in the
            # extraction picker are affected, and the term pass multiplies the
            # call count by up to twelve.
            #
            # NOT `_translate_thinking_kwargs` — that was tried and measured
            # wrong, because `low` is a floor on Gemini 3 and would have made the
            # DEFAULT extraction model 6× worse. See `_extraction_thinking_kwargs`.
            #
            # The comment at `_translate_thinking_kwargs` justified the omission
            # with "glossary doesn't route through _acompletion_with_backoff".
            # It does — this call, right here. The reason was stale; the cost
            # was not.
            **(_extraction_thinking_kwargs(model) if cap_thinking else {}),
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema,
                    "strict": False,
                },
            },
        )
        _ctx = _usage_log_ctx.get()
        if _ctx is not None:
            _persist_usage_log(_ctx[0], _ctx[1], caller, model, result.usage)

        finish_reason = result.choices[0].finish_reason
        if finish_reason in ("length", "max_tokens"):
            completion_tokens = getattr(result.usage, "completion_tokens", "?")
            logger.error(
                "%s truncated by max_tokens limit "
                "(completion=%s, finish_reason=%s). "
                "Increase max_tokens or simplify schema.",
                caller, completion_tokens, finish_reason,
            )
            # Stop instead of retrying — for EVERY provider, not just custom
            # endpoints. The retry prompt appends the truncated reply plus a
            # correction, so it asks for the same JSON from a LONGER prompt
            # against the same hard ceiling: it cannot succeed. That was written
            # for local models, where it costs minutes to prove; a reasoning
            # model reaches the same dead end for a different reason, because
            # the ceiling covers its chain of thought as well as its answer.
            #
            # Every caller degrades rather than dying, so widening this cannot
            # turn a thin glossary into a failed run: the term pass skips the
            # slice and keeps the others, the candidate pass keeps Pass 1a's
            # names, Pass 1b falls through to `voice_degraded`. The one caller
            # that does abort is Pass 1a — deliberately, per D-209: a truncated
            # Pass 1a means no glossary at all, and translating a whole book
            # without the glossary the user paid for is the outcome D-209 exists
            # to prevent.
            raise GlossaryOutputTruncated(
                f"the model stopped at its {max_tokens}-token output limit "
                f"before the answer was complete"
                + (
                    f" ({completion_tokens} tokens produced). Raise Longest "
                    f"answer in your endpoint's advanced options, turn off "
                    f"Auto-glossary, or choose one of the built-in models for "
                    f"the glossary step."
                    if endpoint_tuning is not None else
                    f" ({completion_tokens} tokens produced). If this model "
                    f"reasons before answering, its thinking is billed against "
                    f"that same limit — turn the reasoning setting off."
                )
            )

        raw = _extract_json_payload(result.choices[0].message, caller)
        last_raw = raw

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            last_errors = f"JSON decode failed: {exc}"
            logger.warning(
                "[%s] attempt %d: invalid JSON response (%s)",
                caller, attempt + 1, exc,
            )
            if attempt >= max_validation_retries:
                _persist_failure_log(
                    failure_log_path, caller, attempt + 1, raw, last_errors,
                )
                raise
            continue

        logger.debug(
            "[%s] raw response keys: %s",
            caller, list(data.keys()) if isinstance(data, dict) else type(data).__name__,
        )
        # Peel any single-key LiteLLM envelope ({"parameter": …} tool-use;
        # {"json_value"/"value"/"params"/"$PARAMETER_NAME": …} Sonnet-5
        # json_schema, key varies per call) so the real object is validated.
        # The schema's own property names let the unwrap recognise novel keys.
        data = _unwrap_envelope(data, expected_keys=schema.get("properties") or ())

        if validate_with is None:
            # Legacy path — caller wanted dict, no validation.
            return data

        # Defensive: some LLM responses (observed empirically on Opus 4.7
        # for Pass 1b) JSON-encode a nested object as a string instead of
        # nesting it as a dict — e.g. {"voice_profile": "{\"tone\": …}", …}
        # instead of {"voice_profile": {"tone": …}, …}. Without this fix,
        # Pydantic rejects the string at type-check ("Input should be a
        # valid dictionary or instance of …"), the strict path retries,
        # and the user pays double Pass 1b cost. _coerce_string_encoded_objects
        # walks the schema's top-level properties and re-parses any string
        # value where the schema doesn't allow strings. Generalised so any
        # nested-model field benefits — not voice_profile-specific.
        coerce_count = _coerce_string_encoded_objects(data, schema, caller)
        if coerce_count:
            logger.info(
                "[%s] coerced %d JSON-encoded-string field(s) to dict/list "
                "before Pydantic validation — saved a strict-retry round trip",
                caller, coerce_count,
            )

        try:
            parsed = validate_with.model_validate(data)
            # A SECOND acceptance gate, for answers the schema cannot reject.
            #
            # The schema is the wrong instrument for "the model answered in one
            # field instead of three": every Pass 1a field carries a default on
            # purpose (D-316 — a required field the narrowed prompt never
            # mentions would fail on the first well-behaved model), so a
            # one-field answer is structurally VALID. That is why the collapse
            # measured in PASS1A_FIELD_COLLAPSE_INVESTIGATION.md ran for a year
            # with the self-correction retry sitting right here, unreachable.
            #
            # `accept` lets the caller — which knows what it asked for, as this
            # generic function cannot — reject an answer without making the
            # schema lie about which fields are required. The rejection then
            # takes the SAME path as a schema failure: the correction prompt
            # already shows the model its own output and says required fields
            # must be present and non-empty, which is the correction this needs.
            if accept is not None:
                reason = accept(parsed)
                if reason:
                    raise _AnswerRejected(reason)
            return parsed
        except _AnswerRejected as exc:
            last_errors = str(exc)
            logger.warning(
                "[%s] attempt %d: %s", caller, attempt + 1, exc)
            _persist_failure_log(
                failure_log_path, caller, attempt + 1, raw, last_errors,
            )
            # Held across attempts, because the retry can come back WORSE than
            # what it was correcting. MEASURED: a rejected Pass 1a whose retry
            # returned `idiomatic_phrases` as a JSON-encoded string raised out
            # of here and destroyed a usable answer — 20 names and 0 idioms
            # thrown away because the second attempt was unparseable. "A third
            # of a glossary beats none" has to hold across the retry, not only
            # at the end of it.
            rejected = parsed
            if attempt >= max_validation_retries:
                # Out of retries. The answer is POOR, not invalid — returning it
                # is strictly better than raising, because the caller's
                # alternative is no glossary at all and the supplements
                # downstream can still work with what came back. The warning
                # above is what makes the shortfall visible; that is the whole
                # of the improvement when the retry does not rescue it.
                logger.warning(
                    "[%s] keeping the incomplete answer after %d attempt(s)",
                    caller, attempt + 1)
                return parsed
            continue
        except ValidationError as exc:
            last_errors = str(exc)
            logger.warning(
                "[%s] attempt %d: validation failed against %s — %s",
                caller, attempt + 1, validate_with.__name__,
                exc.errors()[:3],  # first 3 errors only; full text in failure log
            )
            _persist_failure_log(
                failure_log_path, caller, attempt + 1, raw, last_errors,
            )
            if attempt >= max_validation_retries:
                if rejected is not None:
                    # An earlier attempt produced a SHORT answer and this one
                    # produced no answer at all. Raising would discard the paid,
                    # usable one to report the unusable one — the opposite of
                    # the trade every other degrade path here makes.
                    logger.warning(
                        "[%s] the retry came back unparseable — keeping the "
                        "incomplete answer from attempt %d", caller, attempt)
                    return rejected
                # Out of retries — re-raise so the caller can decide whether
                # to fall back further (e.g., to a more permissive schema).
                raise
            # Loop continues with a corrective prompt.

    # Unreachable under normal flow; satisfies static analysis.
    raise RuntimeError(f"[{caller}] retry loop exited unexpectedly")


async def build_glossary_with_model(
    book_text: str,
    model: str,
    target_language: str,
    failure_log_path: Optional[Path] = None,
) -> Glossary:
    """Run Pass 1 with the given model. Returns the parsed Glossary; does NOT
    persist to disk — the caller decides where to save it (per-book vs. global).

    target_language is included in the system prompt so the model writes
    style_examples and idiomatic_phrases.suggested_translation in the right
    language.
    """
    glossary = await _call_json_schema(
        model=model,
        system_prompt=(
            _SYSTEM
            + f"\n\nTarget language for translations: {target_language}"
            + _name_rendering_extraction_instruction(target_language)
        ),
        user_content=book_text,
        schema=Glossary.model_json_schema(),
        schema_name="Glossary",
        # 32k leaves comfortable headroom for the 2.0 schema on a large
        # novel (typically lands ~10-15k completion tokens). Sonnet 4.6
        # supports up to 64k output; capping below that bounds runaway
        # hallucinations while keeping the JSON whole.
        max_tokens=32000,
        caller="build_glossary_with_model",
        validate_with=Glossary,
        max_validation_retries=1,
        failure_log_path=failure_log_path,
    )
    _log_answer_normalisation("build_glossary_with_model", glossary)
    # Every field this single call is responsible for, stamped with the one
    # model that produced them.
    #
    # The comment here used to read "for any field that came back populated",
    # which described a check the comprehension has never had — it stamps all
    # nine regardless. Corrected rather than implemented: making it true would
    # withhold provenance from a field that legitimately came back empty, and
    # the idempotency rule would then re-run the whole pass for that book on
    # every job. That is D-283's empty-list probe by another route.
    if not glossary.extracted_by:
        glossary.extracted_by = {f: model for f in _SINGLE_CALL_FIELD_NAMES}
    return glossary



# ─── Phase 2: two-pass strategy ─────────────────────────────────────────────
#
# Pass 1a (fast model — typically Haiku): mechanical extraction of names,
# terms, idiomatic_phrases. Cheap, fast, runs on full text.
#
# Pass 1b (style model — typically Opus or Sonnet): voice_profile,
# character_voices, style_examples, cultural_notes. More expensive,
# optionally runs on representative samples to keep cost down.
#
# The two outputs are merged into a single Glossary (schema 2.0) with the
# `extracted_by` provenance map pointing each field at its source model.

# Pass 1a's system prompt, in ONE body with two slots — the shape Pass 1b uses
# below, and for the same reason: two copies of a prompt drift.
#
# THE SLOTS ARE THE SAME DECISION ASKED TWICE. When the chunked term pass will
# run (`deep_terms`, which is every app-initiated run — `DEEP_TERMS_ALWAYS_ON`),
# Pass 1a does not ask for TERMS at all. The term pass reads 100 % of the prose
# in slices and asks for terms alone, which is the shape MEASURED to return
# nearly double (38 → 73, `app/term_pass.py`); Pass 1a's contribution is 7–20 %
# of the final list and arrives from a 5.7–30 % head-biased sample.
#
# WHAT THAT COSTS, AND WHY THE NAMES SLOT MOVES WITH IT. Deleting the TERMS
# block alone would be a data bug, not a simplification: `The Black Swan` is a
# proper noun, and with TERMS gone its only home is NAMES — where it loses the
# target-rendering channel, and on a Latin-script target leaves the prompt
# entirely (`translator.prune_and_rank_glossary`). So NAMES widens to take it
# deliberately, and `run_term_pass` promotes it back out when it earns a form.
# 46.3 % of the reference library's 2 404 stored terms are proper-noun-shaped,
# so this is the majority case, not a tail
# (docs/PASS1A_TERM_SCOPE_INVESTIGATION.md §2, §7D).
_FAST_NAMES_LABELS_ONLY = """\
NAMES — proper nouns that work as LABELS: the reader does not need to
        understand what the words mean. Characters, story places and
        organisations, nicknames, variant spellings. Trademarks and company
        names ("Burger King", "Apple") are labels and belong here.
        EXCLUDE titles of published works and names of real public
        figures/authors — those are localized normally, not frozen."""

_FAST_NAMES_ALL_PROPER = """\
NAMES — every proper noun the translation has to keep consistent. Characters,
        story places and organisations, nicknames, variant spellings.
        Trademarks and company names ("Burger King", "Apple") belong here.
        Names built from ordinary words belong here TOO — an inn called "The
        Black Swan", a place called "Bear Tower", a group called "the Silent
        Order" — even though their words carry a meaning. A later pass decides
        which of those to translate; your job is to miss none of them.
        EXCLUDE titles of published works and names of real public
        figures/authors — those are localized normally, not frozen."""

_FAST_IDIOMS_BLOCK = """\
IDIOMATIC PHRASES — recurring author phrases (8-20 entries). For each:
        phrase, suggested_translation, frequency ("frequent" if 10+ times,
        "occasional" if 3-9, "rare" otherwise), context.
"""

_FAST_TERMS_BLOCK = """\
TERMS — anything that needs ONE fixed rendering every time AND carries a
        meaning the reader is supposed to receive:
        (a) recurring domain-specific words, especially invented or
            author-coined ones (a fantasy/sci-fi neologism, a concept unique
            to the book);
        (b) proper nouns built from ordinary words whose sense matters — an
            inn called "The Black Swan", a place called "Bear Tower", a group
            called "the Silent Order". Put these in TERMS, not NAMES: only a
            TERM can carry the target rendering that keeps them consistent,
            and leaving them in NAMES means every chapter re-decides them.
        For each: term, brief description, and (if confident) a suggested
        target-language translation.
"""

_SYSTEM_FAST_BODY = """\
You are a literary analyst. Extract from the book:

{names}{terms}{idioms}
Return ONLY valid JSON. Do not produce voice_profile, character_voices,
style_examples, or cultural_notes — those are handled by a second pass.
"""


def build_fast_system_prompt(
    *, include_terms: bool, include_names: bool = True,
    include_idioms: bool = True,
) -> str:
    """Pass 1a's system prompt, one block per field it is asked for.

    `include_terms` iff the term pass will NOT run. Not a constant, because
    there is no single right answer: whether terms are Pass 1a's job depends on
    whether a later step is going to do it better, and that is the caller's
    configuration rather than this module's opinion. The same reasoning keeps
    `build_glossary_fast(deep_terms=False)` as the library default while the app
    always passes True.

    `include_names` and `include_idioms` are the user's extraction selection
    (`Glossary.collect_fields`). They default to True, so every existing caller
    renders the prompt it rendered before — asserted byte-for-byte in
    `tests/test_collect_fields_extraction.py`, because a whitespace change here
    would invalidate every measurement taken against this prompt.

    Asking for nothing is a caller error, not a prompt: `build_glossary_fast`
    skips the call entirely in that case, which is where the saving comes from.
    """
    blocks: list[str] = []
    if include_names:
        blocks.append(
            _FAST_NAMES_LABELS_ONLY if include_terms else _FAST_NAMES_ALL_PROPER)
    if include_terms:
        blocks.append(_FAST_TERMS_BLOCK)
    if include_idioms:
        blocks.append(_FAST_IDIOMS_BLOCK)
    body = "".join(b.rstrip("\n") + "\n" for b in blocks)
    return _SYSTEM_FAST_BODY.format(names=body, terms="", idioms="")


# Pass 1b's system prompt, in one body with four slots.
#
# TWO CALLERS, and until now only one of them was told the truth. With
# Auto-glossary off and Voice & style on, `_upgrade_glossary_voice_style` hands
# this pass an EMPTY FastGlossary (cli/sidecar.py — the synthetic base
# `{"names": [], "terms": [], ...}`), and the prompt then opened by asserting
# "You have already received a glossary of names, terms, and idiomatic phrases
# (provided below)", pointed the character-voice instruction at that glossary,
# and forbade duplicating entries that did not exist.
#
# The measurement says the model copes — it finds its characters in the sample
# text, 3/3 books, first attempt (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md
# §4). That is not the argument for fixing it. D-255 is: an instruction the
# model obeys only partly measured WORSE than no instruction at all, and an
# instruction that refers to something absent is the same class of ask.
#
# ONE body with slots rather than two templates. Two copies of a prompt is how
# the TOC prompt ended up stating a third version of the names rule
# (translator.py `_NAMES_INSTRUCTION`); everything that is not the difference
# has to stay literally shared.
_SYSTEM_STYLE = """\
You are a master literary translator.{glossary_preamble} Your task is to
characterise the author's voice and style for the translator's brief.

Focus on:
- VOICE PROFILE: tone, register, narrator_pov, humor_type (only if humor is
  central), sentence_rhythm, signature_devices (3-6), period_markers,
  pacing.
- CHARACTER VOICES: 3-8 most prominent speaking characters. {name_source} speech_traits (2-4 adjectives), register,
  signature_phrases, and gender ("masculine" / "feminine" / "nonbinary" /
  "unknown") for target-language grammatical agreement — infer from the text,
  use "unknown" only when genuinely ambiguous.
- STYLE EXAMPLES: 3-5 source passages with exemplary {target_language}
  translations. Cover dialogue, description, humor/distinctive passages.
  Each entry: source_passage, exemplary_translation, why_this_works (1-2
  sentences), category ("dialogue" | "narration" | "humor" | "description").
- CULTURAL NOTES: period or culturally specific references the translator
  must handle consciously. Each: reference, category, handling_advice.

{no_duplicates}Return ONLY valid JSON.
{existing_block}
Target language: {target_language}
"""

# ── The with-glossary slots (Pass 1a ran; the usual case) ───────────────────
_STYLE_PREAMBLE_WITH_GLOSSARY = (
    " You have already received a glossary\n"
    "of names, terms, and idiomatic phrases (provided below)."
)
_STYLE_NAMES_FROM_GLOSSARY = "Use names from\n  the existing glossary."
_STYLE_NO_DUPLICATES = (
    "Do NOT duplicate names, terms, or idiomatic phrases — those are handled\n"
    "separately. "
)

# ── The voice-only slots (no Pass 1a; nothing to refer to) ──────────────────
# The character-voice instruction is pointed at the sample text, which is where
# the model was finding them anyway. It deliberately does NOT try to close the
# one measured gap — a character the narration never names comes back described
# ("The Curator") rather than named ("Ulver"). Closing that would mean running
# something name-like before this pass, which is Pass 1a, which is the thing the
# user switched off (VOICE_PASS_DECOUPLING_INVESTIGATION.md §6 P4). The honest
# place for that limit is the help text, where it already is.
_STYLE_NAMES_FROM_TEXT = "Take their names from the\n  sample text itself."


# Sub-schemas for the two passes. Both reuse the nested types defined above.

class FastGlossary(BaseModel):
    """Pass 1a output — mechanical fields only."""
    # Optional for the same reason `terms` below is, one field over: with the
    # NAMES block out of the prompt, a model that answers exactly what it was
    # asked returns no `names` key, and a REQUIRED field the prompt does not
    # mention is a validation failure waiting for the first well-behaved model.
    names: list[str] = Field(default_factory=list)
    # Optional since the TERMS block became conditional: when the term pass is
    # going to run, the prompt never mentions terms, and a REQUIRED field the
    # prompt does not ask for is a validation failure waiting for the first
    # model that answers exactly what it was asked. The field itself stays —
    # the candidate pass, the term pass and its name promotions all write here.
    terms: list[TermEntry] = Field(default_factory=list)
    idiomatic_phrases: list[IdiomaticPhrase] = Field(default_factory=list)
    # N2 — filled only when Pass 1a runs against a non-Latin target (the
    # extraction instruction is gated on target script). Empty otherwise.
    name_renderings: list[NameRendering] = Field(default_factory=list)


from app.glossary_candidates import classify_candidates   # noqa: E402


class _NameRenderingTopUp(BaseModel):
    """Schema for the follow-up call that fills the name forms Pass 1a skipped."""
    name_renderings: list[NameRendering] = Field(default_factory=list)


class _TermFormTopUp(BaseModel):
    """Schema for the follow-up call that fills the term forms Pass 1a skipped."""
    terms: list[TermEntry] = Field(default_factory=list)


# Same shape and same thresholds as the name top-up above, for the same reason:
# below a handful of gaps a second call costs more than it closes, and an
# unbounded ask pays for entries the render cap discards anyway.
_TERM_TOPUP_MIN_MISSING = 3
_TERM_TOPUP_MAX_TERMS = 120


# Below this many missing forms, a second call costs more (latency, another
# failure surface) than the gap is worth.
_RENDERING_TOPUP_MIN_MISSING = 3
# Bound the ask. A book that came back with 286 names would otherwise pay for
# forms that _format_name_renderings' 80-entry cap discards anyway; the overflow
# is logged rather than dropped silently.
_RENDERING_TOPUP_MAX_NAMES = 200


def missing_name_renderings(result) -> list[str]:
    """Names carrying no `name_renderings` entry, in extraction order.

    Case-insensitive, because the model routinely answers "Bear tower" for a
    name it listed as "Bear Tower" and that is the same decision.
    """
    have = {
        (r.source or "").strip().lower()
        for r in (getattr(result, "name_renderings", None) or [])
        if (r.source or "").strip()
    }
    out, seen = [], set()
    for name in (getattr(result, "names", None) or []):
        key = (name or "").strip().lower()
        if not key or key in have or key in seen:
            continue
        seen.add(key)
        out.append(name.strip())
    return out


async def top_up_name_renderings(
    result,
    model: str,
    target_language: str,
    name_policy: Optional[str] = None,
    failure_log_path: Optional[Path] = None,
) -> int:
    """Ask again for the name forms the extraction was told to produce and didn't.

    MEASURED (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §9.9, 12 production
    Pass-1a calls over 2 books): the instruction says "for each proper name in
    NAMES, add a `name_renderings` entry" and exactly one model in six obeys it
    on both books. Coverage swings 15-97 percentage points on nothing but a
    change of book — `claude-haiku-4-5` goes 97.2 % to 0.0 %. So D-249's option
    H, the only intervention measured to change translation output (+12.2 pp,
    65 % of errors removed, §5c), was landing at somewhere between 0 % and 100 %
    of its intended coverage depending on which book and model a user happened
    to have, with nothing anywhere saying so.

    This is a top-up, NOT a retry: the input is the list of unanswered names
    (~1 k tokens) rather than the 30 k-token book sample, and re-running the
    whole extraction would re-roll the names and terms that already came back
    fine — the same coin toss that produced the gap.

    Best-effort by design. A book whose extraction succeeded must never fail
    because the follow-up did, so every error path returns 0 and leaves `result`
    untouched. That matches Pass 1b's degrade rather than D-209's abort: the
    user asked for a glossary and got one.

    Mutates `result.name_renderings` in place; returns how many were added.
    """
    plan = prepare_name_form_topup(result, target_language,
                                   name_policy=name_policy)
    if plan is None:
        return 0

    try:
        out = await _call_json_schema(
            model=model,
            system_prompt=plan.system_prompt,
            user_content=plan.user_content,
            schema=_NameRenderingTopUp.model_json_schema(),
            schema_name="NameRenderingTopUp",
            max_tokens=TOPUP_MAX_TOKENS,
            caller="top_up_name_renderings",
            validate_with=_NameRenderingTopUp,
            max_validation_retries=1,
            failure_log_path=failure_log_path,
        )
    except Exception as exc:
        logger.warning(
            "Name-form top-up failed (%s) — keeping the %d forms Pass 1a produced",
            exc, len(getattr(result, "name_renderings", None) or []),
        )
        return 0

    return absorb_name_form_topup(plan, out, result, target_language)


TOPUP_MAX_TOKENS = 8000

# The custom_ids the top-up stage's two requests carry. Named for the same
# reason every other custom_id in this chain is: a mismatch between submit and
# fetch loses a paid answer in silence.
NAME_TOPUP_CUSTOM_ID = "topup_name_forms"
TERM_TOPUP_CUSTOM_ID = "topup_term_forms"


class TopUpPlan:
    """A top-up's question, with the list it will be filtered against.

    `asked` is not a convenience: both top-ups accept only answers for entries
    they actually asked about, because the extractor invents entities elsewhere
    in this pipeline and a supplement is not a place to widen the glossary. The
    prepare/absorb split therefore has to carry it — an absorb that recomputed
    the list from a glossary an earlier stage has since written into would filter
    against a different set than the model was given.
    """

    __slots__ = ("asked", "missing", "system_prompt", "user_content")

    def __init__(self, asked, missing, system_prompt: str, user_content: str):
        self.asked = asked
        self.missing = missing
        self.system_prompt = system_prompt
        self.user_content = user_content


def prepare_name_form_topup(
    result, target_language: str, name_policy: Optional[str] = None,
) -> "TopUpPlan | None":
    """The name-form top-up's question, or None when there is nothing to ask.

    Three conditions return None, and all three are the shipped `return 0`
    before any call: no target language (nothing was asked for in the first
    place), fewer missing forms than the floor, and — implicitly — a result with
    no names at all.
    """
    instruction = _name_rendering_extraction_instruction(target_language)
    if not instruction:
        return None                   # no target language → nothing was asked for

    missing = missing_name_renderings(result)
    if len(missing) < _RENDERING_TOPUP_MIN_MISSING:
        return None

    asked = missing[:_RENDERING_TOPUP_MAX_NAMES]
    if len(missing) > len(asked):
        logger.info(
            "Name-form top-up: %d names missing a form, asking for the first %d",
            len(missing), len(asked),
        )

    return TopUpPlan(
        asked=asked, missing=missing,
        system_prompt=(
            "You are a literary analyst completing a book's glossary. The "
            "name forms below were requested and not supplied. Return one "
            "entry for every name listed, and nothing else."
            + _name_policy_extraction_instruction(name_policy)
            + instruction
        ),
        user_content="Names still needing a form:\n" + "\n".join(asked),
    )


def absorb_name_form_topup(plan: "TopUpPlan", out, result,
                           target_language: str) -> int:
    """Merge the answered forms into `result`. Returns how many were added."""
    asked, missing = plan.asked, plan.missing
    # Only accept forms for names we actually asked about: the model has been
    # observed inventing entities elsewhere in this pipeline (a 0-occurrence
    # `Nassim Tabet` in a book that never names him), and a top-up is not a
    # place to widen the glossary.
    # For a LATIN target the top-up fills in a *form*; it does not decide
    # keep-vs-translate. MEASURED end to end (§9.14): shipped without this
    # narrowing it made the default configuration worse on a real book — mixed
    # renderings 0.080 → 0.153 against a 0.011 noise floor — and the mechanism
    # was specific. Nine entities went from consistently translated to half-kept,
    # and seven of them carried a `keep_latin=true` this step had manufactured:
    # `House Absolute`, `Botanic Gardens`, `Atrium of Time`, `Great Keep`,
    # `Garden of Vines`. Mourn's invented names, told to stay English, and the
    # translator then obeyed about two-thirds of the time.
    #
    # A partially-obeyed instruction is worse than no instruction: without it the
    # model rendered those names the same way every time.
    #
    # And the deeper error is whose decision it was. D-249 built `name_policy`
    # precisely because "does an invented name keep its source form or carry its
    # meaning across" has no universal right answer and belongs to the user. With
    # the policy left at auto this step was answering it for them, silently,
    # dozens of times per book, on the model tier least equipped to judge.
    #
    # NON-Latin targets are untouched: there "keep the Latin form" is a real
    # instruction with real content — a brand left in Latin script inside
    # Cyrillic — which is the case N2 was built for in the first place.
    latin_target = not target_uses_non_latin_script(target_language)

    wanted = {n.strip().lower(): n for n in asked}
    added, seen, declined = [], set(), 0
    for entry in (out.name_renderings or []):
        key = (entry.source or "").strip().lower()
        if key not in wanted or key in seen:
            continue
        seen.add(key)
        entry.source = wanted[key]          # keep the extraction's own spelling
        rendering = (entry.target_rendering or "").strip()
        if latin_target and rendering_is_keep_as_is(entry):
            # "leave it as it is" — a policy answer, not a form. Dropping it
            # returns the name to name_policy and the model's own judgement,
            # which is what the OFF arm did and what stayed consistent.
            declined += 1
            continue
        if not rendering:
            entry.target_rendering = entry.source
        added.append(entry)

    if declined:
        logger.info(
            "Name-form top-up: declined %d keep-as-is answers (Latin target — "
            "keep-vs-translate is name_policy's call, not this step's)", declined)

    if not added:
        logger.info(
            "Name-form top-up: nothing to add for %d names "
            "(%d were keep-as-is answers)", len(asked), declined)
        return 0

    normalize_rendering_answers(added)
    result.name_renderings = list(result.name_renderings or []) + added
    logger.info(
        "Name-form top-up: +%d forms (%d asked, %d missing) → %d/%d names covered",
        len(added), len(asked), len(missing),
        len(result.name_renderings), len(result.names or []),
    )
    return len(added)


def missing_term_forms(result) -> list["TermEntry"]:
    """Terms carrying no `suggested_translation`, in extraction order."""
    return [
        t for t in (getattr(result, "terms", None) or [])
        if (getattr(t, "term", "") or "").strip()
        and not (getattr(t, "suggested_translation", None) or "").strip()
    ]


async def top_up_term_forms(
    result,
    model: str,
    target_language: str,
    name_policy: Optional[str] = None,
    failure_log_path: Optional[Path] = None,
) -> int:
    """Ask again for the term renderings Pass 1a left blank.

    The sibling of `top_up_name_renderings`, on the field that actually carries
    the instruction. A target form is the only glossary channel measured to
    change translation output — 93.5 % against 81.4 % for a bare list, 65 % of
    the errors removed, on the cheapest tier (§5c) — and it was going unfilled at
    scale with nothing anywhere saying so:

      * across the 67-book library, **681 of 1 778 terms (38.3 %) carry no
        form**, and 483 of those occur often enough to reach the prompt anyway,
        where they render as a bare term with no answer attached;
      * six books have a form on **zero** of their terms;
      * measured on *Orchards of the Moon* (session 209), `claude-haiku-4-5` —
        the Anthropic default extraction model — returned **110 terms and 0
        forms**, at every input size tried. `gpt-5.4-mini` and `mistral-small`
        filled 100 % of theirs on the same book. This is not a long-book
        concern; it is every Anthropic user, every book.

    **A blank is meaningful, so this must not fill every blank.**
    `polish_prompts` renders a term with no form as "(preserve exactly)"
    (`polish_prompts.py:515`), so writing one in flips "keep the source form"
    into "translate it as X" — which is why `merge_series_glossary` refuses to
    fill blanks field-by-field.

    The rule that makes it safe is D-256's, applied one function over: **an
    answer identical to the source is declined, not stored.** That answer is a
    keep-vs-translate decision, and D-249 established that decision is
    `name_policy`'s and the user's. Shipping the name top-up without that
    narrowing made the default configuration measurably worse (§9.14: mixed
    renderings 0.080 → 0.153, nine entities turned from consistent to half-kept
    by manufactured keep instructions). A blank left blank is exactly the
    behaviour that stayed consistent.

    Best-effort, like its sibling: a book whose extraction succeeded must never
    fail because the follow-up did. Every error path returns 0 and leaves
    `result` untouched.

    Mutates the entries in place; returns how many gained a form.
    """
    plan = prepare_term_form_topup(result, target_language,
                                   name_policy=name_policy)
    if plan is None:
        return 0

    try:
        out = await _call_json_schema(
            model=model,
            system_prompt=plan.system_prompt,
            user_content=plan.user_content,
            schema=_TermFormTopUp.model_json_schema(),
            schema_name="TermFormTopUp",
            max_tokens=TOPUP_MAX_TOKENS,
            caller="top_up_term_forms",
            validate_with=_TermFormTopUp,
            max_validation_retries=1,
            failure_log_path=failure_log_path,
        )
    except Exception as exc:
        logger.warning(
            "Term-form top-up failed (%s) — keeping the %d forms Pass 1a produced",
            exc, sum(1 for t in (getattr(result, "terms", None) or [])
                     if (t.suggested_translation or "").strip()),
        )
        return 0

    return absorb_term_form_topup(plan, out, result)


def prepare_term_form_topup(
    result, target_language: str, name_policy: Optional[str] = None,
) -> "TopUpPlan | None":
    """The term-form top-up's question, or None when there is nothing to ask.

    `asked` holds the live TermEntry objects, not copies — `absorb_term_form_
    topup` fills the rendering in place on exactly those, which is how the answer
    reaches the caller's glossary. A plan whose entries came from a different
    object than the one being written would fill nothing, silently.
    """
    missing = missing_term_forms(result)
    if len(missing) < _TERM_TOPUP_MIN_MISSING:
        return None

    asked = missing[:_TERM_TOPUP_MAX_TERMS]
    if len(missing) > len(asked):
        logger.info(
            "Term-form top-up: %d terms missing a form, asking for the first %d",
            len(missing), len(asked),
        )

    # The description is sent with the term: `finish` in a woodworking book and
    # `finish` in a novel are different questions, and the extraction already
    # wrote down which one this is.
    listing = "\n".join(
        f"{t.term} — {(t.description or '').strip() or 'no description'}"
        for t in asked
    )

    return TopUpPlan(
        asked=asked, missing=missing,
        system_prompt=(
            "You are a literary analyst completing a book's glossary. Each "
            "term below was extracted from the book but left without a "
            f"target-language rendering. Give the {target_language} "
            "rendering that the translation should use consistently for "
            "each one, as a single form with no alternatives or commentary.\n"
            "If a term should keep its source form, repeat the source "
            "exactly — do not invent a rendering to fill the slot.\n"
            "Return one entry per term listed, and nothing else."
            + _name_policy_extraction_instruction(name_policy)
        ),
        user_content="Terms still needing a rendering:\n" + listing,
    )


def absorb_term_form_topup(plan: "TopUpPlan", out, result) -> int:
    """Fill the answered renderings in place. Returns how many gained a form."""
    asked, missing = plan.asked, plan.missing
    # Only terms we actually asked about: the extractor invents entities
    # elsewhere in this pipeline, and a top-up is not a place to widen the
    # glossary.
    wanted = {t.term.strip().lower(): t for t in asked}
    filled, declined, seen = 0, 0, set()
    for entry in (out.terms or []):
        key = (entry.term or "").strip().lower()
        if key not in wanted or key in seen:
            continue
        seen.add(key)
        rendering, extra = split_single_answer(entry.suggested_translation)
        rendering = (rendering or "").strip()
        if not rendering or rendering.casefold() == key:
            # "leave it as written" — a policy answer, not a form. Declining it
            # returns the term to the blank that polish reads as "preserve
            # exactly", which is what stayed consistent in §9.14's OFF arm.
            declined += 1
            continue
        target = wanted[key]
        target.suggested_translation = rendering
        if extra:
            target.description = (
                f"{(target.description or '').strip()}. {extra}".strip(". ")
            )
        filled += 1

    if declined:
        logger.info(
            "Term-form top-up: declined %d keep-as-written answer(s) "
            "(a term that keeps its source form is name_policy's call, not this "
            "step's)", declined,
        )
    if not filled:
        logger.info("Term-form top-up: nothing to add for %d terms", len(asked))
        return 0

    logger.info(
        "Term-form top-up: +%d form(s) (%d asked, %d missing) → %d/%d terms carry one",
        filled, len(asked), len(missing),
        sum(1 for t in (result.terms or []) if (t.suggested_translation or "").strip()),
        len(result.terms or []),
    )
    return filled


class StyleAnalysis(BaseModel):
    """Pass 1b output — voice and style fields only."""
    voice_profile: VoiceProfile
    character_voices: list[CharacterVoice] = Field(default_factory=list)
    style_examples: list[StyleExample] = Field(default_factory=list)
    cultural_notes: list[CulturalNote] = Field(default_factory=list)


class StyleAnalysisPermissive(BaseModel):
    """Fallback schema accepted when the strict StyleAnalysis fails twice.

    Identical to StyleAnalysis except every field is optional. Used so a
    partial response (e.g., character_voices populated but voice_profile
    missing) still yields some signal rather than a full degradation to
    fast-only.
    """
    voice_profile: Optional[VoiceProfile] = None
    character_voices: list[CharacterVoice] = Field(default_factory=list)
    style_examples: list[StyleExample] = Field(default_factory=list)
    cultural_notes: list[CulturalNote] = Field(default_factory=list)

    def to_strict(self) -> Optional[StyleAnalysis]:
        """Promote to a strict StyleAnalysis only if voice_profile is present.
        Returns None otherwise so the caller can decide whether to merge or
        skip. The merge path in generate_glossary_two_pass_job needs to
        handle None.
        """
        if self.voice_profile is None:
            return None
        return StyleAnalysis(
            voice_profile=self.voice_profile,
            character_voices=self.character_voices,
            style_examples=self.style_examples,
            cultural_notes=self.cultural_notes,
        )


# ─── Sample selection ──────────────────────────────────────────────────────

# Phrases a copyright / imprint page uses about itself. Deliberately boring and
# literal — this replaces a *ratio* that guessed wrong on half a real library
# with something the page states outright. Each is checked only against the
# chapter's opening, where a real copyright page front-loads all of them.
_PARATEXT_MARKERS = [re.compile(p, re.I) for p in (
    r"all rights reserved",
    r"copyright ©",
    r"©\s*\d{4}",
    r"\bISBN\b",
    r"no part of this (?:book|publication) may be reproduced",
    r"a division of",
    r"printed in the united states",
    r"first (?:published|edition)",
    r"library of congress",
    r"cataloging-in-publication",
    r"\bimprint\b",
)]


def _is_prose_chapter(text: str, min_chars: int = 500) -> bool:
    """Return True if the chapter looks like narrative/prose worth sampling.

    Filters out:
    - Very short chapters (dedications, publisher promo pages)
    - Index chapters: high digit ratio from page numbers ("Smith, John 23, 45")
    - Table-of-contents chapters reproduced at the back of some EPUBs
    - Publisher imprint / copyright pages (addresses, ISBNs, zip codes)

    Note: epub text extraction emits one line per block element (H16);
    the heuristics here are deliberately newline-agnostic (length, digit
    ratio, prefix) so they work on both old single-line and new
    line-per-paragraph chapter strings.

    Intentionally keeps:
    - Notes / endnotes (prose + important names, even if citation-heavy; d<0.08)
    - Acknowledgments (prose, mentions real people)
    - Epilogue / appendix prose

    Threshold 0.08 (8%) is chosen empirically: prose chapters in tested books
    have <3% digits even with inline dates ("August 11, 2017"); publisher/
    imprint pages land at 9-10%; indexes at 15%+.
    """
    if len(text) < min_chars:
        return False

    # High digit ratio -> index, ToC, or publisher/imprint page.
    digits = sum(1 for c in text if c.isdigit())
    if digits / len(text) > 0.08:
        return False

    # A copyright page announces itself in words. The digit ratio above was
    # calibrated on TERSE imprint pages (9-10 % digits) and misses wordy ones:
    # measured, the page that prompted this sits at 5.3 % because "All rights
    # reserved" and "registered trademarks of LanternStory.com, Inc." dilute the
    # ISBNs. It slipped through on 38 of 85 books in a real library, feeding the
    # extraction `ISBN`, `ES`, `S&S`, `Tor Books`, `Baen Books`.
    #
    # TWO markers, not one, and calibrated rather than guessed: across every
    # chapter in that library, chapters with >=2 markers have a median length of
    # ~1-2k chars and were paratext in every one sampled by hand, while chapters
    # with exactly one have a median of 4.6k and are real prose — a biography
    # mentioning "first published", a novel chapter, an introduction. Erring
    # towards keeping a copyright page is the cheap direction; erring towards
    # dropping a chapter costs the book its names.
    if sum(1 for pat in _PARATEXT_MARKERS if pat.search(text[:1200])) >= 2:
        return False

    # Known back-matter sections with no value for name/style extraction.
    # Check the opening words only (the section heading is always first).
    #
    # The publisher's own catalogue is the same page under many headings, and
    # only "also by" was covered. MEASURED across 87 library books / 3 103 spine
    # documents: `books by` (3 chapters), `novels by` (4) and `praise for` (5)
    # were kept, and every one of the twelve is paratext — no prose chapter in
    # the library opens with any of them. Serenin's *The Watcher* is the clearest
    # case: two catalogue pages put ELEVEN of his novel titles into that book's
    # `names`, and the novel itself contains none of them.
    #
    # That last fact is why this is a filter and not a routing question.
    # §9.4 of docs/GLOSSARY_EXTRACTION_INVESTIGATION.md argues a published work
    # should be LISTED with its established target title rather than excluded,
    # because an omitted entry leaves the model re-deciding per chapter. That
    # argument needs the title to occur in the prose. These do not occur there at
    # all, so there is nothing to decide and nothing to be inconsistent about —
    # they are dead weight in storage, in the review editor, and in a series
    # carry-over. A title genuinely referenced in the text (*Grey Pill* cites
    # `Night of the Long Knives` in a real chapter) is untouched by this.
    #
    # `other books by` and `by the same author` are added without a hit in the
    # library. They are safe by construction rather than by measurement: both are
    # strictly more specific than a pattern already here, so they cannot admit a
    # false positive that `books by` does not already admit, and no English prose
    # sentence opens with either. Phrasings with neither a measurement nor that
    # property are deliberately left out.
    prefix = text[:80].lower().lstrip()
    if prefix.startswith((
        "acknowledgment", "acknowledgement", "about the author",
        "also by", "other books by", "books by", "novels by",
        "by the same author", "praise for",
    )):
        return False

    return True

def select_representative_samples(
    chapters: list[str],
    max_chars: int = 60000,
) -> str:
    """Pick representative passages so the style model sees a useful slice
    of the book without being charged for the whole thing.

    Strategy (in order; each section may be truncated to fit max_chars):
      [CHAPTER 1]      — first chapter, full
      [CHAPTER MIDDLE] — middle chapter, full
      [CHAPTER LAST]   — last chapter, first ~40% (avoids endings spoilers
                         dominating the sample but still picks up late-book
                         stylistic shifts)
      [DIALOGUE]       — 5 longest dialogue paragraphs across the book
      [NARRATIVE]      — 3 longest non-dialogue paragraphs

    For books whose total length is already under max_chars, returns the
    full concatenated text unchanged (with the same section markers).
    """
    if not chapters:
        return ""

    full = "\n\n".join(chapters)
    if len(full) <= max(_PASS1B_FULL_BOOK_MAX, max_chars):
        return full

    parts: list[str] = []
    used = 0

    def take(label: str, text: str, max_section_chars: int) -> None:
        nonlocal used
        if used >= max_chars or not text.strip():
            return
        snippet = text.strip()
        room = max_chars - used - len(label) - 4
        if room <= 0:
            return
        snippet = snippet[: min(max_section_chars, room)]
        parts.append(f"[{label}]\n{snippet}")
        used += len(snippet) + len(label) + 4

    # Prose-only view: strip index, ToC, publisher pages, very short chapters.
    prose = [ch for ch in chapters if _is_prose_chapter(ch)]
    if not prose:
        prose = chapters  # fallback: nothing filtered, use all

    # Per-section budget so no single chapter eats the whole quota.
    chapter_budget = max_chars // 4
    take("CHAPTER 1", prose[0], chapter_budget)
    if len(prose) > 2:
        mid = prose[len(prose) // 2]
        take("CHAPTER MIDDLE", mid, chapter_budget)
    if len(prose) > 1:
        # Walk backward to find the last prose chapter (avoids ToC / index
        # reproduced at the end of some EPUBs).
        last = prose[-1]
        take("CHAPTER LAST", last[: int(len(last) * 0.4)], chapter_budget)

    # Paragraph-level scan: dialogue (lines starting with quote / em-dash /
    # guillemet) gets a lower length threshold since exchanges are often
    # short; narrative needs more length to be useful as a style anchor.
    # Scan prose chapters only so index entries don't pollute the paragraph pool.
    # Char set includes CURLY quotes (U+201C/D, U+2018/9) — professionally
    # typeset EPUBs use them exclusively; the old set had only straight
    # ASCII quotes, which kept dialogue detection dead even after the
    # paragraph-boundary fix (H16).
    is_dialogue = lambda p: bool(p) and p[0] in "\"“”'‘’—–«»"
    dialogue: list[str] = []
    narrative: list[str] = []
    for ch in prose:
        for para in ch.split("\n"):
            p = para.strip()
            if not p:
                continue
            if is_dialogue(p) and len(p) >= 40:
                dialogue.append(p)
            elif len(p) >= 200:
                narrative.append(p)
    dialogue.sort(key=len, reverse=True)
    narrative.sort(key=len, reverse=True)

    for d in dialogue[:5]:
        if used >= max_chars:
            break
        take("DIALOGUE", d, 4000)
    for n in narrative[:3]:
        if used >= max_chars:
            break
        take("NARRATIVE", n, 6000)

    # Final defensive cap (the per-section accounting can drift by a few
    # chars when sections are joined; we never want to exceed the budget).
    return "\n\n".join(parts)[:max_chars]


def select_pass1a_samples(
    chapters: list[str],
    max_chars: int = _PASS1A_MAX_INPUT_CHARS,
) -> str:
    """Proportional spread sample across all chapters for Pass 1a name/term extraction.

    Unlike select_representative_samples (which is tuned for voice/style with
    hand-picked dialogue and narrative paragraphs), this function gives every
    chapter an equal character budget so that names and terms that appear only
    in later chapters — including notes sections — are still represented in the
    glossary.

    Strategy:
      - Every chapter gets an equal share of `max_chars`, and a chapter too
        short to spend its share hands the remainder back to the ones that can
        use it. Repeat until no chapter is under its share.
      - For books already under max_chars the full text is returned unchanged.

    The redistribution is not a refinement, it is the difference between the
    docstring and the code. This used to award `max_chars // n` to every
    chapter unconditionally, so a book of uneven chapters simply left the
    difference unspent — the old text even claimed the opposite ("earlier
    chapters naturally get a slightly larger slice if later ones are very
    short"), which nothing implemented. MEASURED over 34 real books above the
    cap: **a median 8 221 characters and a maximum of 55 731 went unsent — 37 %
    of the whole sampling budget on the worst book** (bug-hunt finding G3).
    That is coverage given away at no saving: the run pays for what is sent,
    and the cap is what the caller already decided to spend.

    Notes/bibliography chapters are intentionally included: they often contain
    the same proper nouns referenced throughout the narrative, and a 5 k-char
    slice of a notes section rarely distorts the glossary.
    """
    if not chapters:
        return ""

    # Filter out index, ToC, publisher pages, and other non-prose chapters.
    # Notes/endnotes are intentionally kept: they contain real proper nouns
    # and are written in prose (even if citation-heavy).
    prose = [ch for ch in chapters if _is_prose_chapter(ch)]
    if not prose:
        prose = chapters  # fallback: nothing filtered

    full = "\n\n".join(prose)
    if len(full) <= max_chars:
        return full

    # Water-filling: settle the chapters that cannot spend their share, then
    # re-divide what they left among the rest. Terminates because each round
    # either settles at least one chapter or gives every survivor the same
    # (now larger) share and stops.
    budget = max_chars
    unsettled = list(range(len(prose)))
    take: dict[int, int] = {}
    while unsettled:
        share = budget // len(unsettled)
        if share <= 0:
            # More unsettled chapters than characters left. An equal share
            # rounds to zero, so spend what remains from the front instead of
            # returning nothing — which is what a flat `max_chars // n` did
            # here too, in both directions: a 10-char budget over 50 chapters
            # sampled the book as the empty string.
            for i in unsettled:
                if budget <= 0:
                    break
                take[i] = min(len(prose[i]), budget)
                budget -= take[i]
            break
        short = [i for i in unsettled if len(prose[i]) <= share]
        if not short:
            for i in unsettled:
                take[i] = share
            break
        for i in short:
            take[i] = len(prose[i])
            budget -= len(prose[i])
        unsettled = [i for i in unsettled if len(prose[i]) > share]

    parts: list[str] = []
    used = 0
    for i, ch in enumerate(prose):
        room = max_chars - used
        if room <= 0:
            break
        chunk = ch[:min(take.get(i, 0), room)].strip()
        if chunk:
            parts.append(chunk)
            used += len(chunk) + 2  # +2 for the "\n\n" separator

    return "\n\n".join(parts)[:max_chars]


# ─── Pass 1a / Pass 1b builders ─────────────────────────────────────────────

# How many times Pass 1a halves its sample after a gateway timeout before giving
# up: 150 000 → 75 000 → 37 500 characters. Two, because the chain after Pass 1a
# (the candidate pass over the whole book, the term pass, the top-ups) is what
# recovers names a smaller sample misses, and below ~40 000 characters a long
# book's sample is thin enough that the loss is no longer the chain's to make up.
_PASS1A_GATEWAY_SHRINKS = 2


async def _ask_pass1a_shrinking_on_gateway_timeout(
    ask: Callable[[str], Awaitable[Any]],
    sample: str,
    chapters: list[str] | None,
) -> Any:
    """Run Pass 1a, asking again on a smaller sample when a gateway times out.

    A 524 means the reply did not arrive inside the gateway's window (125 s on
    Cloudflare by default). Pass 1a is the one extraction request that cannot be
    split like a translation batch — it is a single question over a sample — so
    before this a 524 there aborted the job (D-209), after four identical
    requests. The sample is the lever instead: half the text is roughly half
    the reply. A user's log is the evidence the window, not the book, decides:
    the same book's Pass 1a timed out four times on one model and finished in 30
    seconds on another (D-689).

    Only a `GatewayTimeoutError` shrinks. Anything else propagates as before,
    and so does the timeout once the shrinks are spent or there is nothing to
    re-sample from.
    """
    for shrink in range(_PASS1A_GATEWAY_SHRINKS + 1):
        try:
            return await ask(sample)
        except GatewayTimeoutError as exc:
            if shrink == _PASS1A_GATEWAY_SHRINKS or not chapters:
                raise
            smaller = select_pass1a_samples(chapters, max_chars=len(sample) // 2)
            if len(smaller) >= len(sample):
                raise
            logger.warning(
                "Pass 1a: the gateway timed out on a %d-character sample — asking "
                "again on %d characters. The candidate and term passes read the "
                "whole book and recover most of what a smaller sample misses: %s",
                len(sample), len(smaller), exc,
            )
            sample = smaller
    raise AssertionError("unreachable")  # the loop returns or raises


async def build_glossary_fast(
    book_text: str,
    model: str,
    target_language: str,
    failure_log_path: Optional[Path] = None,
    name_policy: Optional[str] = None,
    chapters: Optional[list[str]] = None,
    book_title: str = "",
    deep_terms: bool = False,
    audit_exclusions: bool = False,
    route_names: bool = False,
    collect_fields: Optional[list[str]] = None,
    should_stop: Optional[Callable[[], Awaitable[bool]]] = None,
) -> FastGlossary:
    """Pass 1a: mechanical extraction with the fast model.

    Callers are expected to pre-sample large books with select_pass1a_samples()
    before calling this function.  As a safety net, input longer than
    _PASS1A_MAX_INPUT_CHARS is hard-truncated here (head only) so a forgotten
    sampling step never sends a 600 k-char blob to the model.

    `deep_terms` runs the chunked term pass (`app.term_pass`) over the whole
    book, after the candidate pass and before the two top-ups. MEASURED to
    roughly double the terms and to fill the target-form channel almost
    completely — 38 terms / 21 forms became 73 / 71 on *Orchards of the Moon* —
    but it costs one call per ~130 k characters, so a doorstopper is ten.
    **Default off**: whether to spend that is the caller's decision, not this
    function's (docs/LONG_SERIES_SCALE_INVESTIGATION.md §11).

    `route_names` asks the NAMES/TERMS question separately, over the finished
    names list (`app.name_routing`). Only meaningful under
    `name_policy="domesticate"`, and a no-op otherwise. **Default off** until
    measured (§16.2).

    `audit_exclusions` enforces the prompt's own `EXCLUDE titles of published
    works and names of real public figures` clause, which is measured inert —
    13/13 forbidden entries returned across twelve runs, including three with
    the clause rewritten (§14). Three agreeing audits of the finished names list
    remove them without touching a single invented entry across five works of
    fiction. **Default off**: three extra calls, and it is the one step here
    that DELETES.

    `should_stop` is checked between every paid step. This function is not one
    call, it is up to seven — Pass 1a, the candidate pass, name routing, the
    term pass (itself one call per 130 k characters), two top-ups and the audit
    — and until G1 none of them read a cancel flag: `jobs.py` carried a note
    saying the phase was uncancellable "until Tauri cancel controls are wired
    up", long after they were. MEASURED on 40 real books: a median 4 and a
    maximum of 11 term-pass slices, so a cancel could pay for ~15 calls with
    deep terms on. Returning early is safe at every point because every step
    after Pass 1a is a supplement the result is already valid without — the
    same reason each is wrapped in "belt and braces". The caller gets the
    partial glossary rather than an exception: what has been paid for is worth
    keeping, and the job's own cancel handling decides the run's fate.
    """
    if len(book_text) > _PASS1A_MAX_INPUT_CHARS:
        logger.warning(
            "build_glossary_fast: received %d chars but expected pre-sampled "
            "input (≤%d chars); falling back to head truncation. "
            "Call select_pass1a_samples() before this function for spread coverage.",
            len(book_text), _PASS1A_MAX_INPUT_CHARS,
        )
        book_text = book_text[:_PASS1A_MAX_INPUT_CHARS]
    # The one condition below decides Pass 1a's shape, and it is deliberately
    # the SAME expression that gates the term pass further down rather than a
    # second copy of it — a prompt that stops asking for terms while the pass
    # meant to supply them does not run is a book with no terms at all.
    # The user's extraction selection. None means every field, which is every
    # run before `Glossary.collect_fields` existed. Shared with the stored-side
    # reader and with every provenance stamp rather than spelled out again:
    # what this run ASKS for and what it later CLAIMS to have produced have to
    # be the same set, and two copies of that are how they stop being.
    #
    # It is not a pure refactor in one corner, deliberately. A selection naming
    # only unknown fields used to reduce to the empty set here and skip Pass 1a
    # silently; it now falls back to every field, which is the rule
    # `collect_fields_of` already stated for the same malformed input.
    # Resolved by the shared owner, not derived here. `glossary_batch.plan_for`
    # reads the same function, which is what stops a batched run from doing a
    # different set of passes than this one — it already had, on every field
    # selection except the default. See `GlossaryPasses`.
    _passes = glossary_passes_for(
        collect_fields=collect_fields, deep_terms=deep_terms,
        has_chapters=bool(chapters))
    wanted = set(_passes.wanted)
    term_pass_will_run = _passes.run_term_pass
    asks_names = _passes.asks_names
    asks_terms = _passes.asks_terms
    asks_idioms = _passes.asks_idioms

    if not _passes.run_pass1a:
        # THE SAVING. Pass 1a's whole output was deselected, so the call is not
        # made — and on a book under the 150 k-char sample cap that is half the
        # extraction's input, because Pass 1a and the term pass each read the
        # whole text once. Library median 26 % of input across 89 books.
        #
        # The term pass mutates a FastGlossary in place, so it still needs one;
        # it just starts empty instead of starting from a paid call.
        logger.info(
            "Pass 1a: nothing requested (collect_fields=%s) — skipping the call",
            sorted(wanted),
        )
        result = FastGlossary()
    else:
        logger.info(
            "Pass 1a: asking for %s (term pass %s)",
            ", ".join(x for x in ("names" if asks_names else "",
                                  "terms" if asks_terms else "",
                                  "phrases" if asks_idioms else "") if x),
            "will not run" if not term_pass_will_run else "will run",
        )
        async def _ask(sample: str) -> FastGlossary:
            return await _call_json_schema(
                model=model,
                system_prompt=build_fast_prompt(
                    include_terms=asks_terms, include_names=asks_names,
                    include_idioms=asks_idioms,
                    target_language=target_language, name_policy=name_policy,
                ),
                user_content=sample,
                schema=FastGlossary.model_json_schema(),
                schema_name="FastGlossary",
                max_tokens=PASS1A_MAX_TOKENS,
                caller="build_glossary_fast",
                validate_with=FastGlossary,
                max_validation_retries=1,
                failure_log_path=failure_log_path,
                # The gate the schema cannot be. See `pass1a_answer_rejection`.
                accept=lambda r: pass1a_answer_rejection(
                    r, asked_names=asks_names, asked_terms=asks_terms,
                    asked_idioms=asks_idioms),
            )

        # A gateway timeout asks again on a smaller sample instead of ending
        # the job (D-689); every other failure propagates exactly as before.
        result = await _ask_pass1a_shrinking_on_gateway_timeout(_ask, book_text, chapters)
    _log_answer_normalisation("build_glossary_fast", result)

    async def _cancelled(step: str) -> bool:
        """True when the job asked to stop. Logs the step it stopped before so
        a cancelled run's spend is explainable from the log alone."""
        if should_stop is None:
            return False
        try:
            if not await should_stop():
                return False
        except Exception:  # noqa: BLE001 — a broken flag must not sink the pass
            logger.debug("should_stop raised; continuing", exc_info=True)
            return False
        logger.info(
            "build_glossary_fast: cancelled before %s — keeping what is paid "
            "for (%d name(s), %d term(s))", step,
            len(getattr(result, "names", None) or []),
            len(getattr(result, "terms", None) or []),
        )
        return True

    # BEFORE the candidate pass and the term pass, and that is the whole point:
    # both write into `names` and `terms`, so measuring coverage after them
    # reports what the SUPPLEMENTS achieved rather than what this call returned.
    # A defect the free generator covers is still a defect, and covering it is
    # exactly why this one went a year without being seen.
    log_pass1a_field_coverage(
        "build_glossary_fast", result,
        asked_names=asks_names, asked_terms=asks_terms,
        asked_idioms=asks_idioms,
    )

    # Coverage supplement. `book_text` above is a ~30 % sample; `chapters` is the
    # whole book, which is the point — 76 % of the recurring entities the model
    # misses were inside the text it did read, so reading more of the book is
    # only a quarter of the fix and this is the rest (§4.1, §9.7).
    #
    # BEFORE the name-form top-up, so names this adds get a form too.
    #
    # Gated on NAMES specifically, not on "names or terms".
    #
    # This is the names instrument: it ranks capitalised n-grams, which is why
    # its own docstring records that it recovers just 78 % of the frequent
    # entries Pass 1a finds — a large share of terms are lowercase coinages it
    # structurally cannot see. For a terms-only run the whole-book term pass is
    # the stronger tool and already asks for proper-noun terms by name.
    #
    # And running it anyway would be worse than merely wasteful: its classifier
    # writes into `names`, so a glossary whose `collect_fields` says terms-only
    # would come back holding names the user declined — the marker and the
    # contents disagreeing, which is the defect this whole chain guards against.
    if _passes.run_candidates:
        if await _cancelled("the candidate pass"):
            return result
        try:
            await classify_candidates(
                chapters, result, model, target_language,
                book_title=book_title,
                failure_log_path=failure_log_path,
                # The classifier's NAME/TERM split is the keep-vs-translate
                # decision, so it needs the same policy Pass 1a was given —
                # see classify_candidates' docstring.
                name_policy=name_policy,
            )
        except Exception as exc:                      # belt and braces
            logger.warning("Candidate pass raised (%s) — continuing", exc)
    else:
        logger.info(
            "build_glossary_fast: no chapters supplied — candidate pass skipped "
            "(the caller has them; pass chapters= to enable it)")

    # AFTER everything that ADDS a name — Pass 1a and the candidate pass — and
    # before the term pass, so that pass sees the corrected classification in the
    # exclusion list it is handed rather than the one being corrected.
    if route_names and asks_names:
        if await _cancelled("name routing"):
            return result
        from app.name_routing import route_sense_bearing_names
        try:
            await route_sense_bearing_names(
                result, model, target_language,
                name_policy=name_policy, book_title=book_title,
                failure_log_path=failure_log_path,
            )
        except Exception as exc:                      # belt and braces
            logger.warning("Name routing raised (%s) — continuing", exc)

    # AFTER the candidate pass and BEFORE both top-ups, and that second half is
    # load-bearing. This pass exists to ADD terms — 288 against 38 on the
    # measured book — and 67 of those arrived carrying no target rendering.
    # Placed after the top-up, as it was when it shipped, those blanks were
    # unreachable: the one glossary channel measured to change translation
    # output (§5c, +12.2 pp, 65 % of the errors removed) stayed empty on
    # precisely the entries this pass was built to contribute.
    #
    # Moving it up is safe against the exclusion list it is handed. That list is
    # `names` + `terms` (`term_pass._display_exclusions`), and neither top-up
    # widens it: `top_up_name_renderings` writes only to `name_renderings`, and
    # `top_up_term_forms` only fills a field on terms that already exist. The
    # candidate pass DOES add to both, which is why this still runs after it.
    if _passes.run_term_pass:
        if await _cancelled("the term pass"):
            return result
        from app.term_pass import run_term_pass
        try:
            await run_term_pass(
                chapters, result, model, target_language,
                name_policy=name_policy, book_title=book_title,
                failure_log_path=failure_log_path,
                collects_names=asks_names,
                # Between slices, not just before the pass: this is the one
                # step that is itself a loop of paid calls (G1).
                should_stop=should_stop,
            )
        except Exception as exc:                      # belt and braces
            logger.warning("Term pass raised (%s) — continuing", exc)

    # The name-form instruction is obeyed by one model in six (§9.9), so verify
    # rather than assume. Both supplements live here, not at the call sites,
    # because Pass 1a is invoked from three places — cli/sidecar.py's translate
    # phase, the standalone job, and the preview path — and a fix mirrored by
    # hand into three of anything is the shape that drifted in D-240.
    # Structurally inert without names — `missing_name_renderings` enumerates
    # names lacking a form — but gated explicitly so the skip is a decision
    # rather than a coincidence, and so the log line below stops appearing for
    # a run that asked for neither.
    if _passes.run_name_topup:
        if await _cancelled("the name-form top-up"):
            return result
        await top_up_name_renderings(
            result, model, target_language,
            name_policy=name_policy,
            failure_log_path=failure_log_path,
        )

    # AFTER every step that adds terms — the candidate pass, which gives a
    # rendering only "when confident", and the term pass above, which left 67 of
    # 288 blank on the run that motivated it. Same placement rationale as the
    # name top-up: Pass 1a has three call sites, and a supplement mirrored by
    # hand into three places is the shape that drifted in D-240.
    if _passes.run_term_topup:
        if await _cancelled("the term-form top-up"):
            return result
        await top_up_term_forms(
            result, model, target_language,
            name_policy=name_policy,
            failure_log_path=failure_log_path,
        )

    # AFTER everything that can ADD a name — Pass 1a, the candidate pass — so
    # the audit sees the final list rather than one that is about to grow.
    if audit_exclusions:
        if await _cancelled("the exclusion audit"):
            return result
        from app.glossary_audit import audit_names
        try:
            await audit_names(result, model, book_title=book_title,
                              failure_log_path=failure_log_path)
        except Exception as exc:                      # belt and braces
            logger.warning("Glossary audit raised (%s) — continuing", exc)

    # AFTER every pass that can ADD a term or a name — Pass 1a, the candidate
    # step, the term pass — because each of them can write an annotated entry and
    # a normaliser that ran earlier would simply miss the later ones.
    #
    # The price of standing here rather than before the top-ups is that a name
    # promoted out of a parenthetical arrives too late to be given a target form.
    # That is the cheaper side of the trade in both directions: on a Latin target
    # name forms are dropped from the prompt anyway (D-244/D-267), and on a
    # non-Latin one the alternative was not a form without an entry — it was no
    # entry at all, because the annotated string matched nothing.
    stripped = strip_entry_annotations(result)
    if stripped:
        logger.info(
            "[build_glossary_fast] removed an editorial note from %s; the "
            "entry now reads as the book prints it",
            ", ".join(f"{k} ×{v}" for k, v in sorted(stripped.items())),
        )

    # AFTER the top-up, which can add entries of its own. The top-up already
    # declines keep-as-is answers it would have created; this catches the ones
    # Pass 1a and the candidate step produced, which on a Latin target is nearly
    # all of them (117 of 118 on the run that prompted this).
    drop_inert_name_renderings(result, target_language)
    return result


def _build_style_system_prompt(
    fast_glossary: "FastGlossary",
    target_language: str,
) -> str:
    """Pass 1b's system prompt, in the variant that is true of this run.

    Keyed on what the glossary actually CONTAINS, not on a flag the caller
    passes. Three call paths reach Pass 1b — a normal two-pass run, the
    voice-only run, and `_upgrade_glossary_voice_style`'s upgrade of an existing
    glossary that lacks a voice — and only the middle one is empty. A flag would
    have to be threaded correctly through all three; the content answers for
    itself, and the upgrade path (which DOES have names and terms) keeps the
    with-glossary wording without anyone remembering to say so.

    Empty means all three lists are empty. Any one of them present is something
    real to refer to and to avoid duplicating.
    """
    has_glossary = bool(
        fast_glossary.names
        or fast_glossary.terms
        or fast_glossary.idiomatic_phrases
    )
    if not has_glossary:
        return _SYSTEM_STYLE.format(
            glossary_preamble="",
            name_source=_STYLE_NAMES_FROM_TEXT,
            no_duplicates="",
            existing_block="",
            target_language=target_language,
        )
    existing = json.dumps(
        fast_glossary.model_dump(by_alias=True), ensure_ascii=False, indent=2,
    )
    return _SYSTEM_STYLE.format(
        glossary_preamble=_STYLE_PREAMBLE_WITH_GLOSSARY,
        name_source=_STYLE_NAMES_FROM_GLOSSARY,
        no_duplicates=_STYLE_NO_DUPLICATES,
        # Passed as an ARGUMENT, never interpolated into the template: a
        # glossary dump is full of braces and would be re-scanned as format
        # syntax if it were part of the format string.
        existing_block=(
            "\nExisting glossary (names + terms + idioms from Pass 1a):\n"
            f"{existing}\n"
        ),
        target_language=target_language,
    )


# Pass 1b's output ceiling. Named rather than repeated so the batch request and
# the realtime call cannot quote different room to the same model — a batch that
# truncates where realtime did not would look like a quality difference caused
# by batching, which is the one thing this feature must never introduce.
PASS1B_MAX_TOKENS = 24000

# How much of the book Pass 1b reads. Was a bare 60000 at four call sites; named
# for the same reason as the ceiling above, and with more at stake — the sample
# IS the input, so a batch that sampled differently would be asking about a
# different book and any output difference would be unattributable.
PASS1B_SAMPLE_CHARS = 60_000

# The custom_id Pass 1b's batch request carries. One request, so the id only has
# to be stable across submit and fetch — but it is a constant rather than a
# literal in two places, because a mismatch there loses a paid answer silently:
# fetch would simply not find the id it was looking for.
PASS1B_CUSTOM_ID = "pass1b_style"


def build_style_batch_request(
    samples_text: str,
    fast_glossary: "FastGlossary",
    model: str,
    target_language: str,
) -> "SchemaRequest":
    """Pass 1b as a batch request — the same call `build_style_analysis_realtime`
    makes, addressed to the queue instead of the wire.

    Everything that decides the ANSWER is shared with the realtime path rather
    than re-derived: `_build_style_system_prompt` builds the prompt (including
    its keyed-on-content choice between the with-glossary and from-text
    variants), `StyleAnalysis.model_json_schema()` is the same schema object, and
    the token ceiling is the same named constant. A second copy of any of those
    is how a batch answer would start differing from a realtime one for reasons
    nobody could see.

    What is NOT shared is the retry ladder. Realtime gets three attempts —
    strict, a self-correction pass that shows the model its own bad output, then
    a permissive schema — and none of them can happen inside a batch: each is a
    new request built from the previous answer. The strict attempt is what this
    submits; deciding what to do when it comes back unusable belongs to the
    collector, which can re-submit or fall back to realtime. Pass 1b is one call
    and the permissive fallback is rare, so paying full price for a rare retry
    is the cheaper trade than a second multi-hour round trip — but that is the
    collector's decision to make, not this function's to prejudge.
    """
    from app.batch_schema import SchemaRequest

    return SchemaRequest(
        custom_id=PASS1B_CUSTOM_ID,
        model=model,
        system_prompt=_build_style_system_prompt(fast_glossary, target_language),
        user_content=samples_text,
        schema=StyleAnalysis.model_json_schema(),
        schema_name="StyleAnalysis",
        max_tokens=PASS1B_MAX_TOKENS,
        # The same opt-out the realtime call makes below (`cap_thinking=False`):
        # voice and style is a judgement task, closer to the critic than to
        # extraction, and nothing has measured which way capping it goes. On
        # Anthropic and OpenAI this changes nothing — neither sends thinking on
        # extraction either — but on Gemini the extraction steps DO get a cap,
        # so without this line the queue would silently cap a pass realtime
        # leaves alone.
        cap_thinking=False,
    )


# How much of the book Pass 1a reads. Named for the same reason
# `PASS1B_SAMPLE_CHARS` is — the sample IS the input, so a batch that sampled
# differently would be asking about a different book and any output difference
# would be unattributable. Bound to the truncation safety net inside
# `build_glossary_fast` rather than repeating its number, because a sample above
# that net would be silently head-truncated: the batch would then read the first
# 150 k characters where realtime read a spread across the whole book.
PASS1A_SAMPLE_CHARS = _PASS1A_MAX_INPUT_CHARS

# What Pass 1a is allowed to answer with. Shared by the realtime call and the
# batch request rather than written twice: a batch with a lower ceiling would
# truncate answers realtime returns whole, which is a quality difference
# introduced by batching — the one thing this feature must not do.
PASS1A_MAX_TOKENS = 32000

# The custom_id Pass 1a's batch request carries. One request, and a constant
# rather than two literals for the same reason as `PASS1B_CUSTOM_ID`: a mismatch
# between submit and fetch loses a paid answer silently, because the fetch simply
# does not find the id it looked for.
PASS1A_CUSTOM_ID = "pass1a_extract"


def build_fast_prompt(
    *, include_terms: bool, include_names: bool, include_idioms: bool,
    target_language: str, name_policy: "str | None",
) -> str:
    """Pass 1a's complete system prompt — the whole string, not just the body.

    Extracted from `build_glossary_fast` so the batch submitter can send the
    IDENTICAL prompt rather than reassemble it from the same four parts. That
    distinction is the point: `build_fast_system_prompt` was already shared, but
    the target-language line and the two instruction suffixes were concatenated
    at the call site, so a batch builder would have had to repeat the
    concatenation — and every glossary measurement in this repo is taken against
    the exact resulting string, not against its ingredients. Pinned by hash in
    `tests/test_pass1a_batch_stage.py`, the same guard `term_pass`'s split
    carries (D-322).

    It lives DOWN HERE, below the Pass 1b prompt block, and not next to
    `build_fast_system_prompt` where it belongs by subject. The reason is
    mechanical: `test_collect_fields_extraction._prompt_at` renders the shipped
    prompt from an old revision by slicing this file between
    `_FAST_NAMES_LABELS_ONLY` and the Pass 1b comment and `exec`-ing the segment
    in an empty namespace. Anything added inside that window has to be
    self-contained, and this function is not — it reaches for two instruction
    helpers defined far above it.

    Note the order: target language, then name policy, then name renderings.
    Reordering them is a prompt change even though nothing reads them
    positionally.
    """
    return (
        build_fast_system_prompt(include_terms=include_terms,
                                 include_names=include_names,
                                 include_idioms=include_idioms)
        + f"\n\nTarget language: {target_language}"
        + _name_policy_extraction_instruction(name_policy)
        + _name_rendering_extraction_instruction(target_language)
    )


def build_fast_batch_request(
    book_text: str,
    model: str,
    *,
    target_language: str,
    include_terms: bool,
    include_names: bool,
    include_idioms: bool,
    name_policy: "str | None" = None,
) -> "SchemaRequest":
    """Pass 1a as a batch request — the same call `build_glossary_fast` makes.

    Everything that decides the ANSWER comes from the shared owners:
    `build_fast_prompt` for the prompt, `FastGlossary.model_json_schema()` for
    the schema, `PASS1A_MAX_TOKENS` for the ceiling. Nothing here re-derives any
    of them, which is what makes "the same request in another queue" a checkable
    claim rather than an intention.

    The three `include_*` flags are NOT this function's to compute, and that is
    the sharp edge. `build_glossary_fast` derives them from the user's
    `collect_fields` AND from whether the term pass will run — a run whose terms
    come from the whole-book pass must not also ask Pass 1a for them. Inside a
    chain that second half is a property of the PLAN, not of the book, so the
    caller reads it off the row; deriving it here from the glossary on disk would
    answer differently before and after any stage wrote into it.

    Same retry story as Pass 1b: realtime gets a validation retry
    (`max_validation_retries=1`) that no batch can perform, since the retry is a
    new request built from the previous answer. This submits the strict attempt;
    what to do with an unusable one belongs to the collector, which can see the
    whole chain.
    """
    from app.batch_schema import SchemaRequest

    return SchemaRequest(
        custom_id=PASS1A_CUSTOM_ID,
        model=model,
        system_prompt=build_fast_prompt(
            include_terms=include_terms, include_names=include_names,
            include_idioms=include_idioms,
            target_language=target_language, name_policy=name_policy,
        ),
        user_content=book_text,
        schema=FastGlossary.model_json_schema(),
        schema_name="FastGlossary",
        max_tokens=PASS1A_MAX_TOKENS,
    )


def validate_batch_payload(payload: dict, model_cls: "Type[T]", *,
                           caller: str) -> T:
    """Unwrap a batch answer's envelope, then validate it. Every stage's door.

    THE ENVELOPE IS NOT A BATCH QUIRK, AND THAT IS THE POINT.

    Realtime has peeled it since D-… — `_call_json_schema` calls
    `_unwrap_envelope` on every answer, and that function's own docstring names
    `{"parameter": {...}}` as the Anthropic tool-use case. The batch path
    validated the raw payload instead, so the two paths disagreed about what a
    wrapped answer means: realtime saw through it, the queue did not.

    MEASURED, on a live run (*Bone Music*, EN→SV, batch
    `msgbatch_01ExamplePass1a`). Pass 1a answered
    `{"parameter": {names: 42, name_renderings: 40, terms: 12,
    idiomatic_phrases: 12}}` — a complete, good answer, 3 627 output tokens,
    billed $0.0823 — and the collector wrote nothing at all. Every `FastGlossary`
    field carries a default (D-316), so validating the WRAPPER does not raise:
    it returns four empty lists and passes. The answer was not rejected. It was
    silently replaced by an empty one.

    Idioms have no second writer, so they were the total loss; the candidate and
    term passes partly covered names and terms, which is what kept it invisible
    — and the candidate pass then capped itself against "an extraction of 0" and
    threw away 78 of 93 classified entries on top.

    `expected_keys` comes from the model's own schema, so the schema-aware tier
    catches a wrapper key nobody has seen yet — a new one has appeared before
    (four in one day on Pass 1b, per `_ENVELOPE_WRAPPER_KEYS`), which is why a
    whitelist alone is not enough.

    Raises `pydantic.ValidationError` on a payload the strict schema rejects,
    deliberately the same exception realtime's strict attempt raises, so the
    collector has one failure mode to handle rather than two.
    """
    properties = model_cls.model_json_schema().get("properties") or ()
    unwrapped = _unwrap_envelope(payload, expected_keys=properties)
    if unwrapped is not payload:
        # Worth an INFO rather than a debug: this is the shape that cost a run
        # its glossary, and the next time it happens someone will want to know
        # it was caught rather than have to infer it from an entry count.
        logger.info(
            "[%s] peeled a single-key envelope (%s) off the batch answer "
            "before validating", caller,
            ", ".join(payload) if isinstance(payload, dict) else "?",
        )
    return model_cls.model_validate(unwrapped)


def parse_fast_batch_payload(payload: dict) -> "FastGlossary":
    """Validate a Pass 1a batch answer into the type realtime returns.

    `_log_answer_normalisation` is called for the same reason the realtime path
    calls it: pydantic silently repairs some shapes, and a batch that skipped the
    log would hide a class of answer drift that only shows up in production.
    """
    result = validate_batch_payload(payload, FastGlossary,
                                    caller="parse_fast_batch_payload")
    _log_answer_normalisation("parse_fast_batch_payload", result)
    return result


def parse_style_batch_payload(payload: dict) -> "StyleAnalysis":
    """Validate a Pass 1b batch answer into the same type realtime returns."""
    return validate_batch_payload(payload, StyleAnalysis,
                                  caller="parse_style_batch_payload")


async def build_style_analysis_realtime(
    samples_text: str,
    fast_glossary: FastGlossary,
    model: str,
    target_language: str,
    failure_log_path: Optional[Path] = None,
    should_stop: "Callable[[], Awaitable[bool]] | None" = None,
) -> tuple[StyleAnalysis, int]:
    """Pass 1b: voice/style extraction with the style model.

    Strategy:
      Attempts 1+2: strict StyleAnalysis with one self-correction retry.
      Attempt 3:    permissive StyleAnalysisPermissive (single attempt).
                    If voice_profile is present, promote to strict.
                    If voice_profile is missing, raise — we genuinely got
                    nothing useful and the caller should fall back to
                    fast-only as before.

    `should_stop` is checked before each of the three attempts. Pass 1a has taken
    one since G1; this one had none, and the gap was found the hard way — a user
    cancelled a run and watched it start Pass 1b anyway, which is the single most
    expensive call in the chain. The comment at Pass 1a's call site claimed
    "every paid step of the extraction now honours this"; it does now.

    Checked BETWEEN attempts rather than during: an in-flight request is already
    billed the moment it is sent, so tearing one down saves nothing and only
    risks losing a usable answer that was about to arrive.

    Failures at every stage are written to failure_log_path so the data
    is preserved for diagnostic review.

    The fast glossary is included in the system prompt so the style model
    uses the same names rather than reinventing them.

    Returns `(style_analysis, attempts)` where `attempts` is the total
    number of LLM calls made — 1 in the happy path (strict-first-shot),
    2 when self-correction was needed, 3 when the permissive fallback
    fired. The caller writes this to job state under `pass1b_attempts`
    so cost-calibration can separate normal-case datapoints from
    retry-contaminated ones (see docs/CALIBRATION.md). On exception
    (raise path: permissive without voice_profile) the count is lost —
    the failure path is rare and not used for calibration.
    """
    counter: list[int] = [0]
    system_prompt = _build_style_system_prompt(fast_glossary, target_language)

    if should_stop is not None and await should_stop():
        raise GlossaryPassCancelled("Pass 1b cancelled before it started")

    # ─ Attempts 1+2: strict schema with self-correction retry ─
    try:
        result = await _call_json_schema(
            model=model,
            system_prompt=system_prompt,
            user_content=samples_text,
            schema=StyleAnalysis.model_json_schema(),
            schema_name="StyleAnalysis",
            # Pass 1b is a judgement task, not an extraction — the critic
            # carve-out in D-166, one pass over. Uncapped until measured.
            cap_thinking=False,
            # Style output is roomy: voice_profile + 3-8 character voices +
            # 3-5 style examples (each with a source passage and translation)
            # + cultural notes. 24k is comfortable; 64k is the Sonnet/Opus
            # ceiling. Named, because the batch request quotes the same ceiling
            # and a divergence would read as batching having changed the answer.
            max_tokens=PASS1B_MAX_TOKENS,
            caller="build_style_analysis_realtime[strict]",
            validate_with=StyleAnalysis,
            max_validation_retries=1,
            failure_log_path=failure_log_path,
            attempts_counter=counter,
        )
        return result, counter[0]
    except (ValidationError, json.JSONDecodeError) as strict_exc:
        # Both strict failure modes must fall through to the permissive
        # last-chance attempt: _call_json_schema re-raises ValidationError when
        # the JSON parses but fails the schema, and json.JSONDecodeError when
        # the final attempt's response isn't valid JSON at all. Catching only
        # ValidationError let a malformed-JSON final attempt escape, skipping
        # the salvage and losing the voice_profile entirely.
        logger.warning(
            "Strict StyleAnalysis failed twice; falling back to permissive "
            "schema. Most recent error: %s",
            str(strict_exc)[:300],
        )

    # ─ Attempt 3: permissive schema (no retry — last chance) ─
    # A cancel that arrived while the strict attempts were running stops here
    # rather than buying a third call for a run the user has already abandoned.
    if should_stop is not None and await should_stop():
        raise GlossaryPassCancelled("Pass 1b cancelled after the strict attempts")

    permissive = await _call_json_schema(
        model=model,
        system_prompt=system_prompt + (
            "\n\nNOTE: A previous attempt at this task produced an incomplete "
            "response. Please ensure voice_profile is populated with at least "
            "tone, register, narrator_pov, and sentence_rhythm. The other "
            "fields (character_voices, style_examples, cultural_notes) are "
            "valuable but optional."
        ),
        user_content=samples_text,
        schema=StyleAnalysisPermissive.model_json_schema(),
        schema_name="StyleAnalysisPermissive",
        cap_thinking=False,          # same reason as the strict attempt
        max_tokens=PASS1B_MAX_TOKENS,
        caller="build_style_analysis_realtime[permissive]",
        validate_with=StyleAnalysisPermissive,
        max_validation_retries=0,  # one attempt only at the permissive level
        failure_log_path=failure_log_path,
        attempts_counter=counter,
    )

    promoted = permissive.to_strict()
    if promoted is None:
        # voice_profile is still missing even with the permissive schema.
        # Genuinely no useful signal — let the caller fall back to fast-only
        # via its existing degradation path.
        logger.warning(
            "Permissive StyleAnalysis still has no voice_profile — Pass 1b "
            "will degrade to fast-only glossary",
        )
        raise ValidationError.from_exception_data(
            title="StyleAnalysisPermissive",
            line_errors=[{
                "type": "missing",
                "loc": ("voice_profile",),
                "input": permissive.model_dump(),
            }],
        )

    logger.info(
        "Pass 1b succeeded via permissive fallback: voice_profile=yes, "
        "character_voices=%d, style_examples=%d, cultural_notes=%d",
        len(promoted.character_voices),
        len(promoted.style_examples),
        len(promoted.cultural_notes),
    )
    return promoted, counter[0]


# ─── Merge ──────────────────────────────────────────────────────────────────

def merge_glossaries(
    fast: FastGlossary,
    style: StyleAnalysis,
    fast_model: str,
    style_model: str,
    name_policy: Optional[str] = None,
    collect_fields: Optional[list[str]] = None,
) -> Glossary:
    """Combine Pass 1a (mechanical) and Pass 1b (style) into a single Glossary
    with the `extracted_by` provenance map populated for each field.

    `collect_fields` rides along for the same reason `name_policy` does: this
    builds a Glossary from scratch, so a user-set field not passed here is
    silently reset the moment Pass 1b succeeds.
    """
    return Glossary(
        names=fast.names,
        terms=fast.terms,
        style_notes=[],   # superseded by voice_profile in 2.0
        voice_profile=style.voice_profile,
        idiomatic_phrases=fast.idiomatic_phrases,
        character_voices=style.character_voices,
        style_examples=style.style_examples,
        cultural_notes=style.cultural_notes,
        name_renderings=fast.name_renderings,   # N2 — from Pass 1a (names concern)
        # User-set, never extracted — dropping it here would silently reset the
        # user's choice the moment Pass 1b succeeded.
        name_policy=name_policy,
        collect_fields=collect_fields,
        schema_version="2.0",
        extracted_by={
            # Only the fields this run was asked for. Stamping all four on a
            # terms-only run tells every later run that names were extracted,
            # and `glossary_work_owed` reads exactly this key to decide whether
            # the book still owes a Pass 1a. `collect_fields` currently catches
            # that through `request_grew`, which puts the false claim and the
            # thing that neutralises it in two different fields — so a glossary
            # that loses the selection (an older writer, a hand edit) is frozen
            # on names for ever, silently. Honest here, belt and braces there.
            **pass1a_provenance(
                fast_model, produced=pass1a_fields_requested(collect_fields)),
            **pass1b_provenance(style_model),
        },
    )


# ─── Series merge (docs/SERIES_GLOSSARY_INVESTIGATION.md §4 B) ───────────────
#
# Translating volume two builds a brand-new glossary and throws volume one's
# away, so every recurring term is re-decided from scratch. Measured across the
# three distinct volumes of one real series: 5 of the 5 terms that appeared in
# more than one volume came back with DIFFERENT target renderings — "Increate"
# was "Den Oskapade" in one volume and left untranslated in the next.
#
# The merge carries the earlier volume's glossary forward as a seed and folds
# this volume's own fresh extraction into it. Two rules do all the work:
#
#   1. Entries match on a normalised key (case- and whitespace-insensitive).
#      Without that, "Exultanter" and "exultanter" survive as two entries and
#      the merge accomplishes nothing — which is exactly the shape the measured
#      conflicts took.
#   2. The seed wins, whole-entry, on every collision. Even when the earlier
#      rendering is the worse one: it is what the reader has already read, and a
#      saga that renames things in book three is worse than one that is
#      consistently imperfect. This volume's own finds are added, never
#      substituted in.
#
# Whole-entry, not field-by-field. Filling a blank `suggested_translation` from
# the fresh entry looks like a free improvement but isn't: an absent or empty
# suggested_translation is MEANINGFUL downstream — polish_prompts renders that
# term as "(preserve exactly)". Filling it would silently flip "keep the source
# form" into "translate it as X".


def _merge_key(value: str | None) -> str:
    """Normalise an entry's identity for matching: case-folded, whitespace-collapsed."""
    return " ".join((value or "").split()).casefold()


# ─── Pass 1a over a glossary a person wrote ──────────────────────────────────
#
# The four fields Pass 1a owns, each with the key that identifies an entry.
# `names` is a list of bare strings, so an entry is its own key. Mirrors
# `_RANKABLE_FIELDS` in app/translator.py, which ranks these same entries by
# these same probes.
_PASS1A_FIELDS: tuple[tuple[str, str], ...] = (
    ("names", ""),
    ("terms", "term"),
    ("idiomatic_phrases", "phrase"),
    ("name_renderings", "source"),
)

# ── Provenance: one owner for the map the idempotency rule trusts ───────────
#
# `extracted_by` says which model produced which field, and
# `glossary_work_owed` below reads it to decide whether a book still owes a
# pass. A map claiming a field the run never produced therefore does not merely
# misreport: it tells every later run the work is done, and no flow re-runs an
# extraction on the same epub_id (D-283).
#
# Eight sites used to spell these field lists out by hand. That was harmless
# while a pass that runs always produces all of its fields — and stops being
# harmless the moment fields become individually selectable, because then every
# hand-written literal is a place that re-claims a field the user turned off.
# `tests/test_glossary_field_freeze.py` enumerates the sites and fails when one
# appears that this module does not know about.
#
# ORDER IS LOAD-BEARING: these dicts are serialised into glossary.json, so a
# reordering rewrites every book's file for no reason. Each tuple below is in
# the order the literal it replaced used.
PASS1A_FIELD_NAMES: tuple[str, ...] = tuple(f for f, _ in _PASS1A_FIELDS)
PASS1B_FIELD_NAMES: tuple[str, ...] = (
    "voice_profile", "character_voices", "style_examples", "cultural_notes",
)
# The single-call legacy path stamps a ninth field and in its own order; kept
# verbatim rather than folded into the two above, which would reorder it.
_SINGLE_CALL_FIELD_NAMES: tuple[str, ...] = (
    "names", "terms", "style_notes",
    "voice_profile", "idiomatic_phrases", "character_voices",
    "style_examples", "cultural_notes", "name_renderings",
)


def empty_glossary_base(name_policy: "str | None" = None) -> dict:
    """The base a voice-only run writes its style fields onto.

    `Glossary` REQUIRES `names` and `terms`, so a run with no Pass 1a cannot
    start from `{}` — the merge would produce a dict that fails validation and
    be discarded as invalid, which is precisely how the batch collector failed
    its first test. The realtime path has always known this; it just knew it as
    a dict literal at one call site, which is the shape that gets copied wrong
    the second time someone needs it.

    `name_policy` rides along because it is user-set and reaches every name in
    the book, including the ones no list ever captured (D-249) — so it belongs
    on a voice-only glossary exactly as much as on a full one.
    """
    return {
        "names": [],
        "terms": [],
        "schema_version": "2.0",
        "name_policy": name_policy,
    }


def merge_style_into_glossary(
    existing: dict, style: "StyleAnalysis", style_model: str,
) -> dict:
    """Fold Pass 1b's four fields into a glossary dict, provenance and all.

    Extracted from `cli/sidecar.py::_upgrade_glossary_voice_style` when the
    batch collector needed the identical merge. The pull is one direction only:
    `app/` is the library and `cli/` the entry point, so a collector in `app/`
    importing the sidecar would be backwards — and a second hand-written copy of
    a merge is how two paths start writing subtly different glossaries. D-240 is
    the standing receipt for what hand-mirroring costs this repo.

    Only the four style fields are touched, which is what makes it safe on a
    glossary that already has names, terms and hand edits: everything else in
    `existing` is carried through untouched, including `user_authored` marks and
    a formality the user set in the editor.

    Pure — validates nothing and writes nothing. The caller decides what to do
    with an invalid result, because the two callers decide differently: the
    upgrade path keeps the existing glossary, and a voice-only run has none to
    keep.
    """
    upgraded = dict(existing)
    style_dump = style.model_dump(by_alias=True)
    for field in PASS1B_FIELD_NAMES:
        upgraded[field] = style_dump.get(field)
    extracted_by = dict(existing.get("extracted_by") or {})
    for field in PASS1B_FIELD_NAMES:
        extracted_by[field] = style_model
    upgraded["extracted_by"] = extracted_by
    return upgraded


def pass1a_provenance(model: str, *, produced: "Iterable[str] | None" = None) -> dict[str, str]:
    """The Pass 1a half of `extracted_by`.

    `produced` is the fields this run actually asked for and received. None
    means all four, which is every caller today — the parameter exists so that
    per-field extraction has one place to become honest instead of eight
    (docs/EXTRACTION_FIELD_SELECTION_INVESTIGATION.md §3C). Unknown names are
    dropped rather than trusted: a caller that invents a field would otherwise
    write provenance for something no pass can ever satisfy, which is the
    freeze in its purest form.
    """
    wanted = PASS1A_FIELD_NAMES if produced is None else tuple(produced)
    return {f: model for f in PASS1A_FIELD_NAMES if f in set(wanted)}


def pass1b_provenance(model: str, *, produced: "Iterable[str] | None" = None) -> dict[str, str]:
    """The Pass 1b half. Same contract as `pass1a_provenance`."""
    wanted = PASS1B_FIELD_NAMES if produced is None else tuple(produced)
    return {f: model for f in PASS1B_FIELD_NAMES if f in set(wanted)}


def pass1a_fields_requested(
    collect_fields: "Iterable[str] | None",
) -> tuple[str, ...]:
    """The Pass 1a fields a run carrying this selection owns.

    One owner for a question asked of two shapes: `collect_fields_of` reads it
    out of a glossary already on disk, every provenance stamp reads it out of a
    live run's argument. It existed inline in three places — here, in
    `build_glossary_fast`, and implicitly in every site that stamped all four
    fields regardless — and the third copy is the one that wrote provenance for
    names on a terms-only book.

    Absent, empty and malformed all mean **every field**: that is what a run
    predating `Glossary.collect_fields` did, so an old book and a hand-edited
    one both behave exactly as they did. Tolerant on purpose, for the reason
    `user_authored_keys` is — a hand-edited glossary.json must not be able to
    break a paid run.

    Unknown names are dropped, and a selection that reduces to nothing falls
    back to every field rather than to none — "collect nothing" is a state no
    UI can currently ask for, and guessing it from a malformed file would
    silently stop extracting for that book. Dropping unknowns is also
    `pass1a_provenance`'s rule, and for its reason: provenance for a field no
    pass can ever satisfy is the freeze in its purest form.
    """
    if not isinstance(collect_fields, (list, tuple, set, frozenset)):
        return PASS1A_FIELD_NAMES
    wanted = {str(f) for f in collect_fields if isinstance(f, str)}
    kept = tuple(f for f in PASS1A_FIELD_NAMES if f in wanted)
    return kept or PASS1A_FIELD_NAMES


@dataclass(frozen=True)
class GlossaryPasses:
    """Which passes a glossary configuration runs, and what Pass 1a asks for.

    ONE OWNER for a question that was being answered in two places, and the two
    had already drifted. `build_glossary_fast` derived these conditions inline;
    `glossary_batch.plan_for` built its chain without them. The result was a
    batched run that did not match the realtime one whenever the user touched
    the extraction field picker:

      * terms only — realtime skips the Pass 1a call entirely (that IS D-316's
        saving). The batch plan still began with a `pass1a` stage, which then
        refused because it had nothing to ask, and the refusal fell the WHOLE
        chain back to realtime. So the one shape that most wants a discount
        could never get one, deterministically, while being quoted for it.
      * names only — realtime does not run the whole-book term pass (`"terms"`
        is not in `wanted`). The batch plan ran it anyway: up to twelve paid
        calls for a field the user deselected, writing terms into a glossary
        whose marker says names-only. That is the marker-and-contents
        disagreement D-316 exists to prevent.

    Mirroring the conditions into `plan_for` would have fixed today's symptom
    and left the shape that caused it — the defect class D-240, D-274 and D-315
    have each already cost this repo. So both callers read this instead.

    `has_chapters` is a real input, not a formality: `build_glossary_fast` is a
    library function whose caller may pass no chapters, and the candidate pass
    and term pass both need them. The batch builders always have them.
    """

    wanted: frozenset
    asks_names: bool
    asks_terms: bool
    asks_idioms: bool
    run_pass1a: bool
    run_candidates: bool
    run_term_pass: bool
    run_name_topup: bool
    run_term_topup: bool


def glossary_passes_for(
    *,
    collect_fields: "Iterable[str] | None",
    deep_terms: bool,
    has_chapters: bool = True,
) -> GlossaryPasses:
    """Resolve a configuration into the set of passes it runs.

    The interlock worth naming: `asks_terms` is false when the whole-book term
    pass will run, because a run whose terms come from reading every page must
    not also pay Pass 1a to guess at them from a 30 % sample. That single
    condition is why the app's Pass 1a asks only for names and idioms —
    `DEEP_TERMS_ALWAYS_ON` in the frontend means the term pass always runs.
    """
    wanted = frozenset(pass1a_fields_requested(collect_fields))
    run_term_pass = bool(deep_terms and has_chapters) and "terms" in wanted
    asks_names = "names" in wanted
    asks_terms = "terms" in wanted and not run_term_pass
    asks_idioms = "idiomatic_phrases" in wanted
    return GlossaryPasses(
        wanted=wanted,
        asks_names=asks_names,
        asks_terms=asks_terms,
        asks_idioms=asks_idioms,
        run_pass1a=bool(asks_names or asks_terms or asks_idioms),
        run_candidates=bool(has_chapters and asks_names),
        run_term_pass=run_term_pass,
        run_name_topup="name_renderings" in wanted,
        run_term_topup="terms" in wanted,
    )


def collect_fields_of(glossary: "dict | None") -> tuple[str, ...]:
    """The Pass 1a fields this glossary is built to collect.

    Reads the stored selection; `pass1a_fields_requested` owns what it means.
    """
    return pass1a_fields_requested((glossary or {}).get("collect_fields"))


def glossary_work_owed(
    existing: dict, *, run_fast_pass: bool, run_style_pass: bool,
    requested_fields: "Iterable[str] | None" = None,
) -> tuple[bool, bool]:
    """`(needs_names, needs_voice)` for a book that already has a glossary file.

    The single owner of the idempotency decision, which used to be two inline
    expressions in `_run_glossary_as_phase`.

    **The two halves ask different questions on purpose.** Names is answered by
    PROVENANCE, never by an empty list — a real extraction that legitimately
    found no proper nouns is indistinguishable from no extraction if the list is
    the probe, and every such book would re-extract on every run (D-283). Voice
    is answered by the ARTEFACT (`voice_profile`), because a Pass 1b that failed
    leaves a valid glossary with no voice in it, and that is exactly the state
    the upgrade exists to repair.

    `requested_fields` is what THIS run asks Pass 1a for. **None means "whatever
    this book was built to collect"** — the stored selection — which is what a
    reuse run must use, because a Continue cannot tell a deliberate request
    apart from a checkbox ticked on the user's behalf (see
    `Glossary.collect_fields`). Passing an explicit set is how "the user has now
    asked for names as well" is expressed, and that correctly comes out as owed.

    **The probe is two questions, and it took a failing test to find the
    second.** The obvious rule — "a requested field is missing from the map" —
    is wrong, measured: over the 69 glossaries in the reference library, 49
    carry `names`, `terms` and `idiomatic_phrases` but not `name_renderings`, a
    partial stamp from an older writer. Under "any missing" those 49 books each
    report an outstanding Pass 1a and are re-extracted and re-billed on their
    next run.

    The obvious repair — "none of the requested fields carries provenance" — is
    identical to the shipped rule on all 69 and closes the Continue trap, but
    cannot express the one thing a user must be able to do: *add* a field to a
    book that already has some. A terms-only glossary carries `terms`
    provenance, so "none present" is false and asking for names as well would
    be silently refused, for ever.

    So both:

      * **nothing recorded** — no requested field carries provenance at all.
        This is a fresh book, a voice-only glossary, or a hand-written one.
      * **the request grew** — a requested field lies outside what this book was
        built to collect. This is the user changing their mind, and it is the
        only case where a book with a perfectly good glossary should pay again.

    A partial stamp satisfies neither, which is why the 49 stay untouched.

    And a third, which is simply the shipped rule kept intact: `names` is the
    field the whole pass has always been keyed on, and a book that asks for it
    without carrying its provenance is owed one regardless of what else is in
    the map. Dropping this clause changed one synthetic shape — provenance for
    `terms` but not `names`, which the reuse prefill's own `names ?? terms`
    fallback exists to read — from owed to frozen, and a tripwire caught it.
    Being billed costs money; being frozen costs the feature.
    """
    eb = existing.get("extracted_by") or {}
    stored = collect_fields_of(existing)
    wanted = stored if requested_fields is None else tuple(requested_fields)

    # The shipped rule, unchanged: asked for names, no names provenance.
    names_unproven = "names" in wanted and "names" not in eb
    # A fresh book, a voice-only glossary, or a hand-written one — nothing this
    # run asks for has ever been produced.
    nothing_recorded = not any(f in eb for f in wanted)
    # The user changed their mind and added a field this book was not built to
    # collect. The only case where a book with a good glossary should pay again.
    request_grew = any(f not in set(stored) for f in wanted)

    needs_names = run_fast_pass and (
        names_unproven or nothing_recorded or request_grew)
    needs_voice = run_style_pass and not existing.get("voice_profile")
    return needs_names, needs_voice


def user_authored_keys(glossary: dict, field_name: str) -> set[str]:
    """The entry keys a human typed in this field — see `Glossary.user_authored`.

    Tolerant of anything: a hand-edited glossary.json must not be able to break a
    paid run, so a malformed block degrades to "nothing is user-authored", which
    is exactly the behaviour from before the field existed.
    """
    block = glossary.get("user_authored")
    if not isinstance(block, dict):
        return set()
    keys = block.get(field_name)
    if not isinstance(keys, list):
        return set()
    return {k.strip() for k in keys if isinstance(k, str) and k.strip()}


def _entry_key(entry, key_field: str) -> str:
    """An entry's identity string: the entry itself for `names`, else its key field."""
    if key_field:
        return entry.get(key_field, "") if isinstance(entry, dict) else ""
    return entry if isinstance(entry, str) else ""


def merge_pass1a_preserving_authored(existing: dict, fresh: dict) -> dict:
    """Fold a fresh Pass 1a into an existing glossary without deleting what a
    person wrote. Returns only the four Pass 1a fields, ready to assign.

    The names upgrade used to assign `upgraded[field] = fresh[field]` outright.
    For a glossary built by an earlier extraction that is right — the same pass
    re-run replaces its own output. For a glossary a person typed it is not:
    `user_authored` exists to record that these entries are *decisions about
    which word is right*, and the one code path that destroyed them was the one
    that never read it. The user's intent when they tick Auto-glossary on a list
    they wrote is "extract as well", and the outcome was "replace, and bill me".

    An authored entry wins its key whole — same rule as `merge_series_glossary`,
    and for the same reason: a rendering somebody chose outranks one a model
    proposed, and filling a blank `suggested_translation` from the fresh entry
    would silently flip "keep the source form" into "translate it as X".
    Collisions match on `_merge_key`, so an extractor's "flange" cannot slip past
    a user's "Flange" and put both spellings in the prompt.

    With no marks — every glossary written before session 216, and every one an
    extraction built — this is byte-for-byte the old assignment.
    """
    out: dict[str, list] = {}
    for field, key_field in _PASS1A_FIELDS:
        fresh_entries = list(fresh.get(field) or [])
        authored = user_authored_keys(existing, field)
        if not authored:
            out[field] = fresh_entries
            continue
        kept = [
            e for e in (existing.get(field) or [])
            if _entry_key(e, key_field).strip() in authored
        ]
        kept_keys = {_merge_key(_entry_key(e, key_field)) for e in kept}
        out[field] = kept + [
            e for e in fresh_entries
            if _merge_key(_entry_key(e, key_field)) not in kept_keys
        ]
    return out


def surviving_authored_marks(existing: dict, merged: dict) -> dict[str, list[str]]:
    """`user_authored`, narrowed to the entries still present in `merged`.

    A mark naming an entry that is gone is not harmless bookkeeping: the render
    filter exempts by key, so a stale mark is an exemption with nothing behind
    it, and the editor would carry it forward into the next save forever. Marks
    for fields outside Pass 1a's four are passed through untouched — nothing
    here has an opinion about them.
    """
    block = existing.get("user_authored")
    if not isinstance(block, dict):
        return {}
    pass1a = dict(_PASS1A_FIELDS)
    out: dict[str, list[str]] = {}
    for field, keys in block.items():
        if field not in pass1a:
            if isinstance(keys, list):
                out[field] = keys
            continue
        if not isinstance(keys, list):
            continue
        present = {
            _entry_key(e, pass1a[field]).strip()
            for e in (merged.get(field) or [])
        }
        alive = [k for k in keys if isinstance(k, str) and k.strip() in present]
        if alive:
            out[field] = alive
    return out


@dataclass(frozen=True)
class SeriesMergeConflict:
    """One entry the two volumes rendered differently. The seed's value was kept."""
    field: str        # "terms" | "idiomatic_phrases" | "name_renderings" | "names"
    key: str          # the source-side entry, as the seed spells it
    kept: str         # the rendering carried over from the earlier book
    found: str        # the rendering this book's extraction proposed


@dataclass(frozen=True)
class SeriesMergeOverride:
    """A book-level setting where the seed's value won over this run's.

    Separate from SeriesMergeConflict because it is not an entry: there is no
    key, and the value the user set for THIS run is not an extraction the seed
    outranks by being hand-edited — it is a preference they expressed minutes
    ago on the translate screen. Carrying the seed's is still right (a series
    that switches naming policy between volumes is the drift this merge exists
    to stop), but it is the one thing the merge overrules that the user did not
    guess at, so it cannot be the one thing it does not mention.
    """
    field: str        # "name_policy" | "formality" | "voice_profile"
    kept: str         # the value carried from the earlier volume
    found: str        # what this run asked for


@dataclass(frozen=True)
class SeriesMergeReport:
    """What the merge did, in the terms the UI needs to describe it."""
    carried: dict[str, int] = dataclass_field(default_factory=dict)
    added: dict[str, int] = dataclass_field(default_factory=dict)
    conflicts: list[SeriesMergeConflict] = dataclass_field(default_factory=list)
    overrides: list[SeriesMergeOverride] = dataclass_field(default_factory=list)

    @property
    def total_carried(self) -> int:
        return sum(self.carried.values())

    @property
    def total_added(self) -> int:
        return sum(self.added.values())


# field name -> (key within an entry, rendering field to compare for conflicts).
# A rendering field of None means the section is merged but never reported as
# conflicting: character_voices and cultural_notes hold free prose that differs
# verbatim on every re-extraction, so reporting them would bury the handful of
# real disagreements under noise.
_SERIES_LIST_FIELDS: tuple[tuple[str, str, str | None], ...] = (
    ("terms",             "term",      "suggested_translation"),
    ("idiomatic_phrases", "phrase",    "suggested_translation"),
    ("character_voices",  "name",      None),
    ("cultural_notes",    "reference", None),
    ("name_renderings",   "source",    "target_rendering"),
)


def _override_text(value) -> str:
    """A single-value field as one short string for the report.

    `formality` and `name_policy` are already plain strings; `voice_profile` is
    a dict, and dumping it into a UI line would be noise — the field name alone
    tells the user which of the two books' voice analysis is in force.
    """
    return value if isinstance(value, str) else ""


def merge_series_glossary(
    seed: dict,
    fresh: dict | None,
) -> tuple[dict, SeriesMergeReport]:
    """Fold this volume's fresh glossary into the previous volume's, seed-wins.

    `seed` is an earlier volume's glossary (possibly user-edited — that is
    precisely why it outranks a fresh extraction). `fresh` is this volume's own,
    and may be partial: when Pass 1b is inherited rather than re-run it carries
    only the Pass 1a sections, and every absent section simply contributes
    nothing.

    Returns the merged glossary and a report of what came from where, including
    the entries the two volumes rendered differently. The conflicts are already
    resolved in favour of the seed; the report exists so the glossary editor can
    show them rather than leave "the earlier book wins" an invisible rule.
    """
    merged = dict(seed)
    report_carried: dict[str, int] = {}
    report_added: dict[str, int] = {}
    conflicts: list[SeriesMergeConflict] = []
    fresh = fresh or {}

    # names: bare strings. The seed's spelling is authoritative, so a fresh
    # "house absolute" is dropped in favour of the seed's "House Absolute" —
    # and reported, because a case difference in a proper noun is exactly the
    # kind of drift this feature exists to stop.
    seed_names = [n for n in (seed.get("names") or []) if isinstance(n, str)]
    seen_names = {}
    ordered_names: list[str] = []
    for name in seed_names:
        key = _merge_key(name)
        if key and key not in seen_names:
            seen_names[key] = name
            ordered_names.append(name)
    added_names = 0
    for name in (fresh.get("names") or []):
        if not isinstance(name, str):
            continue
        key = _merge_key(name)
        if not key:
            continue
        if key in seen_names:
            if seen_names[key] != name:
                conflicts.append(SeriesMergeConflict(
                    field="names", key=seen_names[key],
                    kept=seen_names[key], found=name,
                ))
            continue
        seen_names[key] = name
        ordered_names.append(name)
        added_names += 1
    merged["names"] = ordered_names
    report_carried["names"] = len(ordered_names) - added_names
    report_added["names"] = added_names

    for field_name, key_field, rendering_field in _SERIES_LIST_FIELDS:
        seed_entries = [e for e in (seed.get(field_name) or []) if isinstance(e, dict)]
        by_key: dict[str, dict] = {}
        ordered: list[dict] = []
        for entry in seed_entries:
            key = _merge_key(entry.get(key_field))
            if key and key not in by_key:
                by_key[key] = entry
                ordered.append(entry)
        added = 0
        for entry in (fresh.get(field_name) or []):
            if not isinstance(entry, dict):
                continue
            key = _merge_key(entry.get(key_field))
            if not key:
                continue
            kept_entry = by_key.get(key)
            if kept_entry is not None:
                if rendering_field:
                    kept = (kept_entry.get(rendering_field) or "").strip()
                    found = (entry.get(rendering_field) or "").strip()
                    # Both sides must actually propose a rendering. A blank on
                    # either side is not a disagreement about how to translate
                    # something — it is one side declining to, which the seed
                    # rule settles without the user needing to look.
                    if kept and found and kept != found:
                        conflicts.append(SeriesMergeConflict(
                            field=field_name,
                            key=(kept_entry.get(key_field) or "").strip(),
                            kept=kept, found=found,
                        ))
                continue
            by_key[key] = entry
            ordered.append(entry)
            added += 1
        merged[field_name] = ordered
        report_carried[field_name] = len(ordered) - added
        report_added[field_name] = added

    # style_examples has no lookup key — its entries are passages. Deduped on
    # the source passage so a re-run of the same book can't double them up.
    seed_examples = [e for e in (seed.get("style_examples") or []) if isinstance(e, dict)]
    seen_passages = {_merge_key(e.get("source_passage")) for e in seed_examples}
    extra_examples = [
        e for e in (fresh.get("style_examples") or [])
        if isinstance(e, dict) and _merge_key(e.get("source_passage")) not in seen_passages
    ]
    merged["style_examples"] = seed_examples + extra_examples
    report_carried["style_examples"] = len(seed_examples)
    report_added["style_examples"] = len(extra_examples)

    # Single-value fields: the seed's stand unless it has nothing to say.
    # formality and name_policy are user-set, never extracted — carrying them is
    # the whole point of not making the user re-choose per volume, and a series
    # that switches naming policy between volumes is exactly the drift this
    # merge exists to stop.
    overrides: list[SeriesMergeOverride] = []
    for single in ("voice_profile", "formality", "name_policy"):
        if not merged.get(single) and fresh.get(single):
            merged[single] = fresh[single]
        elif (fresh.get(single) and merged.get(single)
                and merged[single] != fresh[single]):
            # The seed's value stands, and here that is a decision rather than a
            # tie-break: `formality` and `name_policy` are settings the user
            # chose for THIS run and is about to see ignored. Reported for the
            # same reason entry conflicts are — "the earlier book wins" is only
            # defensible as a visible rule. voice_profile is included for
            # completeness; it is a dict, so it is rendered as a bare mention
            # rather than two values.
            overrides.append(SeriesMergeOverride(
                field=single,
                kept=_override_text(merged[single]),
                found=_override_text(fresh[single]),
            ))

    if not (merged.get("style_notes") or []):
        merged["style_notes"] = list(fresh.get("style_notes") or [])

    merged["schema_version"] = "2.0"
    merged["extracted_by"] = {
        **(fresh.get("extracted_by") or {}),
        **(seed.get("extracted_by") or {}),
    }

    return merged, SeriesMergeReport(
        carried=report_carried, added=report_added, conflicts=conflicts,
        overrides=overrides,
    )
