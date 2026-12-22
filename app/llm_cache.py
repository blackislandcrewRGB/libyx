"""Anthropic prompt-cache helpers shared by the realtime and batch paths.

Anthropic refuses to ephemeral-cache system blocks below a per-model
minimum and silently returns `cache_creation_input_tokens=0` with no
error. To engage caching reliably across both realtime
(translator._post_blocks_to_llm) and batch (batch_providers._submit_anthropic),
both paths run the system prompt through `_pad_system_prompt_for_cache`
before applying `cache_control: {"type": "ephemeral", "ttl": "1h"}`.

This module deliberately holds only module-level helpers — no class,
no registry, no factory. It exists so the realtime and batch code can
share the padding logic without one importing from the other.
"""

from __future__ import annotations

import contextvars
import hashlib
import os
import re
from typing import Any

from app.env import read_env


# ── When a cache WRITE cannot pay for itself ─────────────────────────────────
#
# Anthropic bills a 1h cache write at 2.00x input and a read at 0.10x. For a
# prefix sent N times:
#
#     cached   = 2.00P + 0.10P(N-1)
#     uncached = 1.00P * N
#
# so caching wins iff 1.9 < 0.9N, i.e. from N >= 3. At N = 1 it is a flat 100%
# premium on the whole cached block for nothing; at N = 2 it is still a small
# loss whether or not the second call hits.
#
# Measured over this machine's library (U3): five Anthropic buckets wrote a
# cache and never read it — every one of them a preview, 1-2 calls, 6-17% of
# the job's cost thrown away, $0.20 in total. The one preview bucket that DID
# read back (`ec173340`, 2 calls) still came out negative, exactly as the
# arithmetic says it must.
#
# This is a ContextVar rather than a parameter for the same reason
# `usage_aggregator._aggregator` is: the decision belongs to the job, and
# threading it through every prompt-building signature between the job and
# `_build_system_message` would touch a dozen call sites in three modules. Each
# sidecar job runs in its own asyncio task, so the binding cannot leak between
# jobs.
#
# ANTHROPIC ONLY, and that is not an oversight: Gemini and Mistral do not charge
# for a cache write (`cache_write_1h_per_mtok` is 0 — their caches are implicit).
# A Gemini read is free upside even on a one-shot, and three preview jobs in the
# library collected exactly that. OpenAI's 5.6/6 families DO bill writes since
# D-728 (1.25x input, reported as cache_write_tokens), but their cache is also
# implicit — there is no cache_control to withhold, so this switch cannot reach
# them; only the 4 200-char padding could, and that was left as it is.
_cache_write_pays: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "libyx_cache_write_pays", default=True,
)


def set_cache_write_pays(value: bool) -> contextvars.Token:
    """Declare whether an Anthropic cache write can pay for itself in the work
    about to run. Pass False only where the code can show the same system
    prefix goes out fewer than three times. Returns the token for
    `_cache_write_pays.reset(...)`."""
    return _cache_write_pays.set(value)


def cache_write_pays() -> bool:
    """True unless the current job declared its prefixes too short-lived to
    cache. Read by `_pad_system_prompt_for_cache` here and by
    `translator._build_system_message`, the two halves of the same decision:
    the padding exists only to lift a prompt over the threshold that makes
    `cache_control` engage, so when the marker comes off, the padding goes with
    it."""
    return _cache_write_pays.get()


def _hash16(s: str | bytes) -> str:
    """SHA256 of `s`, truncated to 16 hex chars. Used by the cache-debug
    instrumentation to fingerprint system prompts and individual blocks
    so prompt-stability can be correlated with cache hit-rate across
    calls. 16 hex chars is collision-resistant enough for this use
    (a single book sees <100 prompt variants) and short enough to read
    in tail -f."""
    if isinstance(s, str):
        s = s.encode("utf-8")
    return hashlib.sha256(s).hexdigest()[:16]


def cache_debug_enabled() -> bool:
    """True when LIBYX_CACHE_DEBUG=1 is set in the worker environment.
    Gate per-call cache-observability prints behind this flag — the
    payload (block-hashes, usage breakdown) is verbose and only useful
    when investigating cache-effectiveness. Set in worker.sh or by
    exporting before `python -m arq`.
    Legacy name EPYX_CACHE_DEBUG accepted with a deprecation warning."""
    return read_env("LIBYX_CACHE_DEBUG", "EPYX_CACHE_DEBUG") == "1"


def log_cache_debug(
    *,
    source: str,
    system_blocks: list[dict] | None,
    usage: dict[str, Any],
    finish_reason: str | None = None,
    extra: str = "",
) -> None:
    """Emit one structured line per LLM call when LIBYX_CACHE_DEBUG=1.

    `system_blocks` is the list of {type, text, cache_control?} dicts as
    sent in the Anthropic /v1/messages payload (or a synthetic
    one-element list reconstructed from a string). For the batch-fetch
    path `system_blocks` is None — caller doesn't have per-result access
    to the system payload, only per-result usage.

    `usage` is normalised to keys: input_tokens, cache_creation_input_tokens,
    cache_read_input_tokens, output_tokens. Missing keys default to 0.

    `extra` is a free-form trailing string the caller can use for
    correlation (e.g. custom_id for batch results).

    Format: one line, key=value pairs, easy to grep/awk.
    """
    if not cache_debug_enabled():
        return
    parts = [f"[CACHE-DEBUG src={source}"]
    if system_blocks is not None:
        full_text = "".join(
            b.get("text", "") for b in system_blocks if isinstance(b, dict)
        )
        parts.append(f"sys_chars={len(full_text)}")
        parts.append(f"sys_hash={_hash16(full_text)}")
        cache_idx = None
        block_summary = []
        for i, blk in enumerate(system_blocks):
            if not isinstance(blk, dict):
                continue
            text = blk.get("text", "")
            block_summary.append(f"[{i}:{len(text)}c:{_hash16(text)}]")
            if blk.get("cache_control") is not None and cache_idx is None:
                cache_idx = i
        parts.append(f"cache_block_idx={cache_idx}")
        parts.append(f"blocks={','.join(block_summary)}")
    parts.append(f"input={usage.get('input_tokens', 0) or 0}")
    parts.append(f"cw={usage.get('cache_creation_input_tokens', 0) or 0}")
    parts.append(f"cr={usage.get('cache_read_input_tokens', 0) or 0}")
    parts.append(f"out={usage.get('output_tokens', 0) or 0}")
    if finish_reason is not None:
        parts.append(f"finish={finish_reason}")
    if extra:
        parts.append(extra)
    print(" ".join(parts), flush=True)


def _is_anthropic_model(model: str) -> bool:
    """True if `model` is an Anthropic Claude model.

    Used to gate prompt caching: only Anthropic exposes cache_control in the
    realtime API. Mistral/OpenAI/Gemini either lack the feature or use a
    different mechanism. Recognises both bare 'claude-...' ids and
    LiteLLM-prefixed 'anthropic/...' ids so adding new Claude variants in
    app/models.py works automatically.

    'openrouter/...' models are intentionally excluded even when they route to
    Claude. OpenRouter forwards cache_control headers but provider sticky
    routing is non-deterministic, making cache hit rates too unpredictable to
    justify the system-prompt padding overhead.
    """
    if not model:
        return False
    m = model.lower()
    return m.startswith("claude-") or m.startswith("anthropic/")


def _is_openai_model(model: str) -> bool:
    """True if `model` is an OpenAI model.

    OpenAI auto-caches prompts ≥1024 tokens in 128-token increments (no
    explicit cache_control needed). Recognises bare 'gpt-*' ids, o-series
    reasoning ids ('o1', 'o3', 'o4-mini', …), and 'openai/' prefixed forms.
    """
    if not model:
        return False
    m = model.lower()
    return (
        m.startswith("gpt-")
        or m.startswith("openai/")
        or (len(m) >= 2 and m[0] == "o" and m[1].isdigit())
    )


def _is_mistral_model(model: str) -> bool:
    """True if `model` is a Mistral model.

    Mistral supports prompt caching (cached tokens billed at 10% of input
    rate) — usage_aggregator normalizes Mistral responses the same way as
    OpenAI: cached_tokens from prompt_tokens_details promotes to
    cache_read_input_tokens and is subtracted from prompt_tokens so
    compute_cost_usd applies the discounted rate.

    Recognises both bare 'mistral-*' ids and LiteLLM-prefixed 'mistral/*'
    ids.
    """
    if not model:
        return False
    m = model.lower()
    return m.startswith("mistral-") or m.startswith("mistral/")


def _is_gemini_model(model: str) -> bool:
    """True if `model` is a Google Gemini model.

    Recognises both bare 'gemini-*' ids and LiteLLM-prefixed 'gemini/*' ids.
    """
    if not model:
        return False
    m = model.lower()
    return m.startswith("gemini/") or m.startswith("gemini-")


def _is_deepseek_model(model: str) -> bool:
    """True if `model` is a DeepSeek model.

    DeepSeek caches prompt prefixes on disk automatically — no cache_control, no
    opt-in — and reports the split as prompt_cache_hit_tokens /
    prompt_cache_miss_tokens. litellm normalizes the hit count into
    prompt_tokens_details.cached_tokens (types/utils.py), which puts DeepSeek in
    exactly the OpenAI/Mistral shape: prompt_tokens INCLUDES the cached portion
    and usage.cache_read_input_tokens is absent. usage_aggregator therefore has
    to promote and subtract it — measured 2026-08-11 on a real response, a
    97.8%-cached call was accounted 20.6x too expensive without this.

    Recognises the LiteLLM-prefixed 'deepseek/*' id AND the bare 'deepseek-v4-*'
    form, because that bare form is what DeepSeek echoes back on the response —
    and the response id is what this predicate is asked about.
    """
    if not model:
        return False
    m = model.lower()
    return m.startswith("deepseek/") or m.startswith("deepseek-")


# Anthropic's per-family minimum cacheable block size, as (family, first
# version at which the raised minimum applies, chars). A model at or above the
# floor gets the raised threshold; below it, _ANTHROPIC_MIN_LEGACY.
#
# WHY A TABLE AND NOT THREE IF-BRANCHES (U4). This used to be a version PARSE
# for Opus and a literal string match for the other two ("haiku" and "4-5" in
# the id; "sonnet-4-6" in the id). The parse exists because opus-4-8 shipped,
# fell through to the 4200-char default, Anthropic silently refused to cache
# (cache_creation=0 with no error), and every Opus batch paid full input price
# for the system block. Only Opus was hardened; the next Haiku or Sonnet
# generation reproduced the same silent failure.
_ANTHROPIC_CACHE_MINIMA: tuple[tuple[str, tuple[int, int], int], ...] = (
    ("haiku",  (4, 5), 16400),   # 4096 tokens
    ("opus",   (4, 5), 16400),   # 4096 tokens
    ("sonnet", (4, 6),  8200),   # 2048 tokens
)
# Documented older generations: Sonnet 4.5 / Sonnet 4 / Opus 4 / Opus 4.1 /
# Sonnet 3.7 all sit at Anthropic's original 1024-token minimum.
_ANTHROPIC_MIN_LEGACY = 4200
# An Anthropic id whose family or version cannot be read. Defaults UP, to the
# highest minimum any current generation uses, because the two failure
# directions are not symmetric: over-padding still caches (it costs a slightly
# larger cached block), under-padding disables caching with no error at all.
_ANTHROPIC_MIN_UNRECOGNISED = 16400


def _anthropic_cache_min_chars(m: str) -> int:
    """Threshold for a lower-cased Anthropic model id. See the table above."""
    for family, floor, chars in _ANTHROPIC_CACHE_MINIMA:
        if family not in m:
            continue
        mo = re.search(rf"{family}-(\d+)(?:-(\d+))?", m)
        if mo is None:
            # Family known, version unreadable (e.g. an alias with no digits).
            return _ANTHROPIC_MIN_UNRECOGNISED
        version = (int(mo.group(1)), int(mo.group(2) or 0))
        # A date-suffixed legacy id ("claude-3-opus-20240229") parses as a huge
        # major and lands on the raised threshold. That is the safe direction —
        # it over-pads a model whose real minimum is lower, and caching still
        # engages. None of those ids are in the registry.
        return chars if version >= floor else _ANTHROPIC_MIN_LEGACY
    return _ANTHROPIC_MIN_UNRECOGNISED


def _cache_min_chars(model: str) -> int | None:
    """Minimum system-prompt size (chars) for prompt caching to engage.

    Anthropic raised the minimum cacheable block size in newer model
    generations. Per their official docs (verified empirically: Sonnet 4.6
    refused to cache a 2021-token system prompt that *should* have hit the
    old 1024 minimum):

        Haiku 4.5+ / Opus 4.5+                      : 4096 tokens (~16400 chars)
        Sonnet 4.6+                                 : 2048 tokens (~ 8200 chars)
        Sonnet 4.5 / Sonnet 4 / Opus 4 / Opus 4.1
        Sonnet 3.7                                  : 1024 tokens (~ 4200 chars)
        an Anthropic id we cannot parse              : treated as newest-generation

    Resolved by `_anthropic_cache_min_chars` off the `_ANTHROPIC_CACHE_MINIMA`
    table — version-parsed for every family, defaulting UP when unsure (U4).
    `claude-sonnet-5` moved 4200 → 8200 with that change: the old value was
    never actually exercised, because every Sonnet-5 prompt this library has
    sent was 11k+ chars and cleared both thresholds without padding. What is
    measured is that Sonnet 5 caches a 2 814-token block, which is consistent
    with a 1024- OR a 2048-token minimum; 8200 is the reading that cannot
    silently fail.

    OpenAI auto-caches at ≥1024 prompt tokens (no explicit cache_control):
        All GPT-4.1 / GPT-4o / o-series models      : 1024 tokens (~ 4200 chars)

    Gemini uses LiteLLM's cache_control mechanism (triggers explicit context
    caching). Threshold matches Gemini 2.5 Pro minimum (2048 tokens), which
    covers 2.5 Flash (1028 tokens) with margin. Both models are in Epyx's
    registry; using the higher threshold ensures caching engages for both:
        Gemini 2.5 Flash / 2.5 Pro               : 2048 tokens (~ 8200 chars)

    Returns None for providers whose cache has no size threshold to clear —
    Mistral, and DeepSeek. DeepSeek is a None for a POSITIVE reason, not an
    unknown: its on-disk prefix cache is content-addressed with no documented
    minimum, and it was measured engaging at 97.8% on a ~1 700-token system
    prefix with no padding at all (docs/DEEPSEEK_PROVIDER_INVESTIGATION.md
    §9.6). Padding it would be tokens bought for nothing — and worse than
    nothing, since DeepSeek bills the write as ordinary input.

    The char→token approximation uses 4 chars/token, which is conservative
    for English/Swedish prose. _pad_system_prompt_for_cache adds the small
    buffer baked into these char-thresholds so we don't sit right on the edge.
    """
    if _is_anthropic_model(model):
        return _anthropic_cache_min_chars((model or "").lower())
    if _is_openai_model(model):
        return 4200
    if _is_gemini_model(model):
        return 8200
    return None


# Detailed translation guidance appended to the system prompt when the natural
# prompt is below Anthropic's cache-engagement threshold. ~6.5k chars is large
# enough that even an empty-glossary prompt (1813 chars) plus this padding
# clears Haiku's 8192-char threshold with a safety margin.
#
# This is genuine literary-translation guidance, not arbitrary filler — even
# though Anthropic will skip re-reading it on cache hits (the whole point of
# caching), the model still benefits from it on the cache-write call. Cost
# trade-off: the padding adds ~6500 chars (~1600 tokens) to the first call in
# every chapter, but turns 79 subsequent batch-calls' prompts into 10%-priced
# cache hits — a net win after ~3 batches per chapter, which we always have.
_CACHE_PADDING = """\

DETAILED LITERARY TRANSLATION PRINCIPLES (apply when relevant):

VOICE AND REGISTER:
Match the source author's voice precisely. Comic prose by Wodehouse, Pratchett,
or Adams uses an arch, self-aware narrator with vintage slang and sudden formal
flourishes — translations must keep the timing of jokes and the tonal whiplash
between high and low register. Hardboiled crime fiction (Chandler, Hammett)
demands clipped declarative sentences with terse metaphors; do not lengthen
them. Literary fiction with long subordinate clauses (James, Proust, Mann)
should keep period-style construction even where the target language tends
toward shorter sentences. Whatever the register of the source, the translation
should feel as if it were written by an author of equivalent stature and period
in the target language.

IDIOM HANDLING:
Literal calques of English idioms are the single most common translation error.
When the original uses a fixed phrase, identify the underlying intent and find
the target language's natural equivalent rather than translating word-for-word.
"A piece of cake" should become the language's standard phrase for "easy" — in
Swedish "en lätt match", in German "ein Kinderspiel". "Spill the beans"
becomes "avslöja hemligheten" — never "spilla bönorna". "Raining cats and dogs"
becomes "ösregn" or "spöregn", not a literal animal-rain. Apply this principle
to phrasal verbs, similes, stock comparisons, and proverbs. When in doubt,
prefer a slightly less colourful but accurate rendering over a vivid mistake.

NAMES, TITLES, AND HONORIFICS:
Keep first names exactly as in the original. Surnames stay too unless an
established target-language form exists. Honorifics ("Mr.", "Mrs.", "Sir",
"Lord", "the Hon.", "Aunt", "Uncle", "Cousin") follow the target language's
literary tradition for the source's period. In Swedish, "Mr." typically
becomes "herr" with lowercase, "aunt" is "tant", "uncle" is "morbror" or
"farbror" depending on the family branch (specify when known). German uses
"Herr", "Frau", "Tante", "Onkel" with capital letters per German rules. Do
not invent names or modify them for clarity — readers can handle "Bertie
Wooster", "Ronald Eustace Psmith", or "Aunt Dahlia" in any target language.

DIALOGUE FORMATTING:
Preserve the source's quotation style but adapt to target-language conventions.
English uses "double quotes" for speech with 'single quotes' nested inside.
Swedish uses "double quotes" or »angle quotes« depending on house style — pick
one and stay consistent throughout the book. German uses „low-9 + high-9"
quotes or »angle quotes«. French uses « angle quotes with non-breaking
spaces ». Within paragraphs that originally had multiple speakers, you may
adapt the speech-tag layout to the target language's preferred shape (an em-
dash dialogue style for Swedish or French if the publisher prefers), but do
not change paragraph breaks. Internal monologue rendered as direct quotation
in the source stays as quotation in the target.

PUNCTUATION FIDELITY:
Keep em-dashes (—) for parenthetical asides — do not silently replace with
parentheses or commas. Keep ellipses (…) for trailing-off speech and pauses;
do not normalise to three periods. Keep exclamation points where the source
has them and resist the urge to add more; British prose tends to be
conservative with !, American prose more liberal — match the source. Semicolons
in long sentences usually survive translation since they signal a particular
rhetorical rhythm; do not split them into two sentences. Hyphenation (e.g.,
"black-letter", "well-meaning") follows target-language convention.

CAPITALIZATION:
Capitalize proper nouns as in the source. Do NOT import German-style noun
capitalization into other languages. Do NOT capitalize ordinary nouns just
because they look "important". Titles of nobility ("Lord", "Sir") capitalise
in English but lowercase in Swedish (a "lord" becomes "lord", lowercase, when
not used as a name). Headings and chapter titles follow the target-language
convention: English title case versus Swedish/German sentence case.

VERSE, RHYME, AND DOGGEREL:
Short verse passages (limericks, two-line jokes, song fragments, advertising
jingles) should be rendered as verse in the target language, prioritizing
rhythm and approximate meaning over literal accuracy. Internal rhyme and
alliteration are preserved when possible but never at the cost of the prose
making sense. Long poems with rigid metre that cannot survive faithful
translation should be left in the original and tagged for human review.

COLLOQUIALISMS AND PERIOD SLANG:
Period slang ("ripping", "rummy", "old bean", "what-ho", "spiffing", "by
Jove", "I say") should map to the target language's nearest period-appropriate
equivalent rather than to modern slang. If a precise equivalent is unknown,
prefer slightly archaic standard language over anachronistic modern slang —
the reader should feel the prose is from the period, not from yesterday's
internet. Keep linguistic markers of social class (working-class versus
upper-class British speech, regional dialects) by reaching for analogous
markers in the target language; do not flatten everyone to neutral standard.

REFERENCES AND CULTURAL TERMS:
Keep proper-noun geography, brand names, historical figures, and book/play
titles untranslated unless an established target-language form exists. London
stays "London" in Swedish, becomes "Londres" in Spanish. Shakespeare is
"Shakespeare" in every language. Brand and place names ("Drones Club", "the
Savoy", "Ritz", "Berkeley") stay verbatim. Obscure cultural references — 1920s
London neighbourhoods, period-specific dishes, items of clothing — should
preserve the term and let context explain; adding an explanatory parenthesis
breaks the prose voice.

CLAUSE LENGTH AND SUBORDINATION:
Match the source's clause length and embedded subordination roughly. If the
original has a 50-word sentence with three subordinate clauses, the translation
should also have a long sentence — chopping it into three short sentences
ruins the prose rhythm and the joke timing. Conversely, do not stitch together
short staccato sentences into a single flowing one. The translation should
read at roughly the same pace as the original.

NUMBERS, DATES, AND UNITS:
Keep dates in the source format unless target-language convention strongly
prefers otherwise. "March 12, 1923" can become "12 mars 1923" in Swedish but
either form is acceptable. Numbers stay as digits or words matching the source.
Imperial measurements stay imperial; do not convert to metric in dialogue or
narration unless the source itself does so. Currency stays in the source's
denomination.

OUTPUT QUALITY CHECKS BEFORE FINALISING:
Before returning a block, ask: does the translation read as natural prose in
the target language to a literate native reader? Does the joke still land?
Does the dialogue have the same emotional temperature? Are all of the source
author's stylistic markers (sentence rhythm, register-switching, repeated
phrases) preserved? If any answer is no, revise.
"""


def _pad_system_prompt_for_cache(
    text: "str | tuple[str, str]", model: str,
) -> "str | tuple[str, str]":
    """Append _CACHE_PADDING (possibly multiple times) until the cached
    portion clears the per-model threshold.

    Anthropic refuses to ephemeral-cache blocks under their per-model minimum
    (4096 tokens for Haiku 4.5 and Opus 4.5/4.6/4.7, 2048 for Sonnet 4.6,
    1024 for older), silently returning cache_creation_input_tokens=0 with
    no error. Our natural system prompt is typically 450-720 tokens depending
    on glossary size, so without padding cache_control is a no-op. Padding
    the system block past the threshold makes caching engage and turns
    subsequent batch calls into 10%-priced cache hits.

    Loop instead of single-append: Haiku 4.5 / Opus 4.5+'s 16400-char
    threshold can need two or three copies of the ~7000-char _CACHE_PADDING
    block when the natural prompt is short. Repeating the same block is
    harmless — the content is constant, so the cache key still matches
    across calls within a chapter, and the model just reads identical
    guidance once during the cache-write call.

    When `text` is a `(stable, dynamic)` tuple (block-split form, used
    when the prompt has a per-call-varying tail like prev_summary or a
    chapter source-text), only the stable prefix is padded — the dynamic
    suffix never reaches the cache so its size doesn't matter for
    threshold purposes. Returning the same tuple shape lets callers
    chain padding then build the message without further branching.

    No-op on Anthropic when the current job declared its prefixes too
    short-lived to cache (see `cache_write_pays`): the padding exists ONLY to
    lift the prompt over the threshold that makes `cache_control` engage, so
    without the marker it would be tokens bought for nothing. Other providers
    keep their padding — their caches cost nothing to fill.
    """
    if _is_anthropic_model(model) and not cache_write_pays():
        return text
    threshold = _cache_min_chars(model)
    if threshold is None:
        return text
    if isinstance(text, tuple):
        stable, dynamic = text
        while len(stable) < threshold:
            stable = stable + _CACHE_PADDING
        return (stable, dynamic)
    if len(text) >= threshold:
        return text
    while len(text) < threshold:
        text = text + _CACHE_PADDING
    return text
