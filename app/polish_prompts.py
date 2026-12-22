"""System prompts for the polish pass.

Polish is structurally a re-write of already-translated text in the same
language. The prompt is anti-translationese: tell the model what NOT to
do, then let it improve fluency. The model NEVER changes facts, names,
numbers, or paragraph structure.

The block-format section below describes the JSON {"blocks":[{id,html}…]}
contract that the realtime block path (translator._request_polish) uses.
The conceptual ⟦Pn⟧ marker terminology from earlier specs is replaced
here with the actual JSON shape so the model isn't given conflicting
instructions vs. the response_format=json_schema constraint.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re

from app.env import read_env

logger = logging.getLogger(__name__)

# Module-level state for the prefix-stability check (see
# _assert_custom_text_stable). One process, one expected hash.
_PREFIX_HASH_FIRST: "str | None" = None
# Latch: a drifting prefix would otherwise log once per chapter (60+ identical
# lines on a novel). Report the first drift loudly, then stay quiet — a noisy
# alarm is an alarm someone switches off.
_PREFIX_DRIFT_REPORTED: bool = False

# Intensity controls DEGREE only — how much of the chapter to touch — not the
# DIRECTION of the edits. Direction comes from the "What to fix" body rules
# (the default) and from any ADDITIONAL USER INSTRUCTIONS (the Style presets /
# custom text), which take precedence over the stylistic defaults. Keeping the
# two axes separate avoids intensity silently re-asserting a direction the user's
# Style choice meant to override (see docs/POLISH_PRESETS_INVESTIGATION.md).
INTENSITY_INSTRUCTIONS = {
    "light": (
        "Light touch. Change a sentence only when it is clearly wrong or "
        "awkward; otherwise leave it exactly as the draft has it. Most "
        "sentences should remain unchanged."
    ),
    "standard": (
        "Balanced, targeted editing. Improve the sentences that need it and "
        "leave the rest. Aim for a clearly better read without reworking the "
        "whole chapter."
    ),
    "strong": (
        "Thorough editing. Rework whatever falls short across the chapter; a "
        "high proportion of sentences may change."
    ),
}


def build_polish_system_prompt(
    target_language: str,
    intensity: str,
    glossary: dict | None,
    custom_instructions: str = "",
    source_context: str | None = None,
    critic_feedback: str | None = None,
) -> "str | tuple[str, str]":
    """Build the polish system prompt. Caller passes the chapter as a JSON
    blocks payload; the model returns the same shape with polished html.

    Returns a `(stable_prefix, dynamic_suffix)` tuple when source_context
    is non-empty (source-aware polish), so the caller can pass it through
    `_build_system_message` → Anthropic gets two content blocks with
    cache_control on the prefix only. The prefix is identical across
    every chapter and every batch within a single book run; the dynamic
    suffix carries the chapter's source text. Without the split,
    Anthropic re-cached the whole prompt every chapter — Stoic Sonnet
    polish empirical write:read split was 49/51 because of that.

    When source_context is None / empty AND critic_feedback is None,
    the whole prompt is stable per book run; returns a single string
    for the str-form caller path.

    Template ordering: custom_text (user "Additional instructions" form
    field) is now placed BEFORE source_text so it stays inside the
    stable prefix. Custom instructions are run-stable — they apply to
    the whole book — so caching them avoids re-paying their token cost
    on every chapter. (Verified by LIBYX_CACHE_DEBUG hash assertion;
    see `_assert_custom_text_stable` below.)

    The voice block (rendered from glossary["voice_profile"] when present,
    or a conservative fallback when absent) anchors body rules 3 and 4
    against open-ended interpretation by the model. Without it, "restore
    period-appropriate words" and "restore idiosyncratic phrasing" become
    license to substitute the model's own preferences.

    `critic_feedback`, when non-empty, is appended to the dynamic suffix
    after the SOURCE TEXT block (or alone if no source context). Per the
    critic-pass design (CRITIC_PASS_IMPLEMENTATION_PLAN.md Step 3), this
    text carries chapter-level critic-pass output as a polish steering
    hint. It MUST stay in the dynamic suffix — appending to the stable
    prefix would invalidate the cache key on every chapter that has
    distinct critic feedback. The LIBYX_CACHE_DEBUG tripwire below
    catches that regression.

    Edge case: critic_feedback non-None but source_context None. By the
    Step 5 wiring, critic should never run without source (standalone
    polish has no source_text → critic skipped → critic_feedback=None).
    Defensive handling here returns a tuple with critic-only dynamic
    so the function stays well-formed if the invariant is violated.
    """
    intensity_text = INTENSITY_INSTRUCTIONS.get(
        intensity.lower(), INTENSITY_INSTRUCTIONS["standard"]
    )
    voice_block = _format_voice_guidance(
        glossary.get("voice_profile") if glossary else None
    )
    glossary_text = _format_glossary_freeze_list(glossary)
    # The book-level naming directive and the locked target-script spellings
    # belong here for the same reason NAMES_INSTRUCTION does: polish rewrites
    # every sentence in the book, so a rule that "applies to every name in the
    # text" has to reach it. Neither did.
    #
    # `name_policy` is the user's choice of three, and the fixed rule this prompt
    # states below matches only one of them ("preserve") — a `domesticate` run
    # was translated under the opposite instruction and then polished under this
    # one. Its reach is the point: a glossary governs only the names it caught,
    # and 34 of 64 library books hold recurring entities the extraction missed
    # (GLOSSARY_EXTRACTION_INVESTIGATION.md §4.1).
    #
    # `name_renderings` carries the locked spellings on a non-Latin target —
    # the one channel measured to change output (+12.2 pp, §5c). Polish sees
    # only the translated side, so without them it cannot tell a decided
    # transliteration from a typo.
    #
    # Rendered by TRANSLATE's own formatters, never a second copy: the two
    # passes stating the same rule differently is the defect this file's
    # NAMES_INSTRUCTION comment already records. Imported inside the function
    # because app.translator imports NAMES_INSTRUCTION from this module, so a
    # module-level import here would close the cycle — the same idiom
    # translator.py uses for app.glossary.
    from app.translator import _format_name_policy, _format_name_renderings
    policy_block = _format_name_policy((glossary or {}).get("name_policy"))
    renderings_block = _format_name_renderings((glossary or {}).get("name_renderings"))
    # When user/Style instructions are present, prefix them with an explicit
    # precedence clause: they win over the stylistic DEFAULTS above (the
    # "What to fix" direction, VOICE GUIDANCE, the "don't go beyond the author"
    # restraint) but NEVER over the hard constraints (facts, names, frozen
    # terminology, HTML/paragraph structure, output format). Emitted only when
    # custom_instructions is non-empty, so the no-Style default prompt stays
    # byte-identical — and run-stable within a book, so the cache prefix holds.
    custom_text = (
        "\n\n# ADDITIONAL USER INSTRUCTIONS\n"
        "These instructions take priority. Where they conflict with the "
        "stylistic guidance above — the \"What to fix\" list, the VOICE "
        "GUIDANCE, and the restraint about not going beyond what the author "
        "wrote — follow these instructions instead. The hard constraints are "
        "never negotiable and always apply: do not change facts (names, "
        "places, numbers, dates, quotations), do not alter the frozen "
        "terminology, do not add, remove, or restructure HTML or paragraphs, "
        "and always return the exact output format.\n\n"
        f"{custom_instructions.strip()}\n"
        if custom_instructions.strip()
        else ""
    )
    # Stable prefix: everything that's identical across every chapter +
    # batch in this book run. custom_text sits here (run-stable, applies
    # to whole book) but is now BEFORE source_text in the template so
    # it can be cached.
    stable_prefix = f"""\
You are an elite literary editor polishing a {target_language} translation.
The text you receive is already in {target_language}. You are NOT translating —
you are refining the prose.

# YOUR TASK: REMOVE TRANSLATIONESE

Translations exhibit systematic unnatural patterns. Your job is to remove
these without changing what the text says.

## What to fix

1. **Source-language interference** — sentence structures imported from the source language:
   - Unnatural word order that a native {target_language} writer would not use
   - Pronoun overuse (many languages drop subject pronouns where the source uses them)
   - Possessive overuse (use the natural possessive convention of {target_language})
   - Passive voice where active is more natural in {target_language}

2. **Explicitation** — added clarifications the source didn't have. If the
   draft over-explains, restore the original subtlety.

3. **Simplification** — flattened distinctive voice. Restore idiosyncratic
   phrasing, deliberate repetitions, and unusual word choices that an
   author chose intentionally. Use the AUTHOR VOICE block below as your
   reference for what "idiosyncratic" means for this specific text.

4. **Normalisation** — homogenised vocabulary. Restore period-appropriate
   words, register markers, and dialectal flavour where the source had them.
   Anchor on the AUTHOR VOICE block; do not import a generic notion of
   literary register.

5. **Awkward phrasing** — sentences that feel translated rather than written.
   Adjust rhythm; vary sentence length where the draft is monotonous.

## What NOT to do

- DO NOT change facts: names, places, numbers, dates, quotations, citations
- DO NOT change meaning, sentiment, or implication
- DO NOT merge or split paragraphs
- DO NOT add or remove HTML tags; preserve <em>, <strong>, <a>, <span>, etc.
- DO NOT replace proper nouns from the FROZEN TERMINOLOGY list below
- DO NOT add flourishes the draft does not have
- DO NOT "improve" beyond what the original author would have written

## ANTI-MARKDOWN — STRICT RULES

- NEVER use markdown syntax for emphasis. Specifically: no `*word*`,
  no `**word**`, no `# headers`, no `` `backticks` ``.
- PRESERVE every <span class="i">…</span> in the draft EXACTLY.
  This codebase uses class="i" for italic — NOT <em>, NOT <i>, NOT
  asterisks. Keep the wrapping element identical; refine only the prose
  inside if anything.
- PRESERVE every <span class="b">…</span> in the draft EXACTLY.
  Same rule — class="b" for bold, NOT <strong>, NOT <b>, NOT asterisks.
- DO NOT ADD emphasis the draft does not have. Plain text in draft =
  plain text in output. Polishing is about flow, not adding emphasis.
- PRESERVE quotation marks from the draft. Quoted text stays quoted —
  never replace "…" or "…" with `*…*` or any other markup.
- If the draft contains stray asterisks (`*word*` — leftover from a buggy
  earlier translation), do NOT keep them. Look at the SOURCE TEXT below
  to decide what they should be: <span class="i">…</span>, "…" quotes,
  or plain text. Strip the asterisks; emit correct markup.

If a sentence is already natural, leave it alone. Most sentences should
not require changes.

## Block format

Input is a JSON object: {{"blocks": [{{"id": 0, "html": "…"}}, …]}}.
Each block is the inner HTML of one paragraph in the chapter.

Return EXACTLY this JSON shape: {{"translations": [{{"id": 0, "html": "…"}}, …]}}.
- One output per input. Same id values, same count, same order.
- Each "html" is the polished inner HTML of that paragraph.
- A block that is already natural should be returned unchanged inside its id.
- Empty / image-only / structural blocks must be returned unchanged.
- Preserve every HTML tag and attribute exactly.
- Escape quotes inside html values per JSON rules: "\\"hello\\"" not ""hello"".
- No prose outside the JSON, no markdown fences, no commentary.

# INTENSITY

{intensity_text}

{voice_block}
{policy_block}# FROZEN TERMINOLOGY

These names and terms are already decided for this book. Apply each one exactly
as the entry below specifies, and do not re-decide it: an entry marked
"(preserve exactly)" keeps its written form, and an entry with an arrow (→) must
appear in the given target form. Never substitute a synonym or an alternative
spelling for an entry in this list.

{glossary_text}
{renderings_block}{custom_text}"""

    # Dynamic suffix: per-call-varying content. Two possible sections,
    # both optional: source_text (per chapter) and critic_feedback
    # (per chapter). Either alone or both present produce a tuple;
    # neither present collapses to a single str (cached entirely).
    has_source = bool(source_context and source_context.strip())
    has_critic = bool(critic_feedback and critic_feedback.strip())

    if not has_source and not has_critic:
        # Check here too, not only on the tuple path below: this return is
        # what a polish run with no source context and no critic feedback
        # takes on EVERY chapter, so leaving it unchecked left the whole
        # cheap path unwatched.
        _assert_custom_text_stable(stable_prefix)
        return stable_prefix

    suffix_parts: list[str] = []
    if has_source:
        suffix_parts.append(f"""\

# SOURCE TEXT (English original — for reference only)

The {target_language} blocks below are translated from this source text.
Use it to verify accuracy: where the draft drifts from the source, restore
the meaning. Do NOT translate from the source — the blocks are already in
{target_language} and your job is to polish them. The source is reference
material only.

---

{source_context.strip()}
""")

    if has_critic:
        # When a previous section already wrote a separator, add a
        # blank-line gap before the critic header so the two blocks
        # don't run together visually.
        if suffix_parts:
            suffix_parts.append("\n")
        suffix_parts.append(f"""\

# CRITIC FEEDBACK (issues identified by automated review — focus polish here)

{critic_feedback.strip()}
""")

    dynamic_suffix = "".join(suffix_parts)
    _assert_custom_text_stable(stable_prefix)
    return (stable_prefix, dynamic_suffix)


def _assert_custom_text_stable(stable_prefix: str) -> None:
    """Verify the stable prefix really is stable across calls within one
    process. Runs on EVERY call, in production.

    The prefix is supposed to be byte-identical across every call in a
    book run — that's the whole point of putting it in a cache_control'd
    block. If it changes (e.g. because custom_instructions varies between
    chapters via some surprise interpolation, or because future code
    moves a per-call value into the prefix), the provider silently stops
    caching: no error, no warning, just full input price on every call
    instead of ~10%. Prefix stability is otherwise enforced by nothing but
    discipline and comments — this is the only mechanism that checks it.

    First call records the hash; subsequent calls check against it.

    On mismatch:
      - LIBYX_CACHE_DEBUG=1 → raise AssertionError. Dev and tests want the
        hard stop.
      - otherwise → log ERROR once and continue. A cache-efficiency
        diagnostic must NEVER fail a user's paid translation job; the run
        is still correct, just more expensive. Logging once (not per
        chapter) keeps it from becoming the kind of noise someone silences.

    Process-wide single hash — assumes one book run per process, which is
    true in the sidecar (jobs run serially, and one job per book is
    enforced at dispatch). Reset on process restart, which is also fine.
    """
    h = hashlib.sha256(stable_prefix.encode("utf-8")).hexdigest()
    global _PREFIX_HASH_FIRST, _PREFIX_DRIFT_REPORTED
    if _PREFIX_HASH_FIRST is None:
        _PREFIX_HASH_FIRST = h
        return
    if h == _PREFIX_HASH_FIRST:
        return
    msg = (
        f"polish stable_prefix hash changed within a single process — "
        f"first seen {_PREFIX_HASH_FIRST[:16]}, now {h[:16]}. Something in "
        f"build_polish_system_prompt's stable section is leaking "
        f"per-call state. The prefix MUST be byte-identical for "
        f"Anthropic prompt caching to engage across chapters; while it "
        f"drifts, every call re-pays full input price for the prefix."
    )
    if read_env("LIBYX_CACHE_DEBUG", "EPYX_CACHE_DEBUG") == "1":
        raise AssertionError(msg)
    if not _PREFIX_DRIFT_REPORTED:
        _PREFIX_DRIFT_REPORTED = True
        logger.error("%s (further drift on this run is not logged)", msg)


def _one_line(value: object) -> str:
    """Collapse runs of whitespace (spaces, tabs, newlines) in a string to
    single spaces. Used so a multi-paragraph free-form voice_profile field
    renders as one prompt line — preserves content, kills line-noise.
    Non-string input is coerced via str(); None / empty returns ''.
    """
    if value is None:
        return ""
    text = str(value)
    return re.sub(r"\s+", " ", text).strip()


def _format_voice_guidance(vp: dict | None) -> str:
    """Render the voice-anchoring section for the polish prompt.

    Two modes — the section is always present so the prompt's structure
    is stable for prompt caching:

    - voice-anchored: when vp is a non-empty dict, render the structured
      AUTHOR VOICE block. Body rules 3 and 4 reference this block by name,
      so the model has concrete guidance for what "idiosyncratic phrasing"
      and "period-appropriate words" mean for the specific book.

    - fallback: when vp is None or empty (no Pass 1b ran, or Pass 1b
      failed), emit a conservative VOICE GUIDANCE block telling the model
      to prefer the draft when in doubt. Mirrors the body-rule wording
      so rules 3 and 4 stay defensible without a profile.

    None / null fields are skipped (humor_type and pacing are commonly
    None per the schema). String values are whitespace-normalised so a
    multi-paragraph "tone" field doesn't blow up the prompt's vertical
    layout. List items get the same treatment.
    """
    if not vp:
        return (
            "# VOICE GUIDANCE\n"
            "\n"
            "No author-voice profile is available for this book. When you "
            "are unsure whether the draft's existing phrasing or a "
            "'cleaner' rewrite is correct, prefer the draft. Do not invent "
            "stylistic choices — period-appropriate words, idiosyncratic "
            "phrasing, distinctive devices — that the draft does not "
            "already exhibit. Body rules 3 and 4 above presume a known "
            "author voice; without one, leave subtle stylistic choices "
            "alone and focus on grammar, source-language interference, "
            "and obvious awkwardness.\n"
        )

    lines = [
        "# AUTHOR VOICE — preserve, do not improve",
        "",
        "The draft was translated to match the author voice described "
        "below. Refinements must respect it. If the draft already lands "
        "these qualities, leave the sentence alone — do not substitute "
        "a 'cleaner' version that loses them. Treat this as the canonical "
        "reference for what 'idiosyncratic phrasing' and 'period-"
        "appropriate words' mean for this specific text.",
        "",
    ]

    tone = _one_line(vp.get("tone"))
    if tone:
        lines.append(f"- Tone: {tone}")

    register = _one_line(vp.get("register"))
    if register:
        lines.append(f"- Register: {register} (do not raise or lower)")

    pov = _one_line(vp.get("narrator_pov"))
    if pov:
        lines.append(f"- Narrator POV: {pov}")

    humor = _one_line(vp.get("humor_type"))
    if humor:
        lines.append(f"- Humour: {humor}")

    rhythm = _one_line(vp.get("sentence_rhythm"))
    if rhythm:
        lines.append(
            f"- Sentence rhythm: {rhythm} "
            f"(do not homogenise to a different cadence)"
        )

    devices = vp.get("signature_devices") or []
    devices = [_one_line(d) for d in devices]
    devices = [d for d in devices if d]
    if devices:
        lines.append("- Signature devices to preserve:")
        for d in devices:
            lines.append(f"    · {d}")

    markers = vp.get("period_markers") or []
    markers = [_one_line(m) for m in markers]
    markers = [m for m in markers if m]
    if markers:
        joined = "; ".join(markers)
        lines.append(
            f"- Period markers: {joined} (do not modernise away)"
        )

    pacing = _one_line(vp.get("pacing"))
    if pacing:
        lines.append(f"- Pacing: {pacing}")

    return "\n".join(lines) + "\n"


# The one statement of what an entry in `names` means. Lives here because this
# is where the wording was worked out (D-139) and where a test pins it, but it
# is imported by translator._format_glossary and _build_toc_system_prompt so the
# body, the table of contents and the polish pass all say the same thing. Before
# that they said three different things — nothing, "do not translate", and this —
# while the (disabled) adherence check assumed a fourth.
# See docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §2.2.
NAMES_INSTRUCTION = (
    "Names — render each consistently (one fixed form throughout; localize "
    "real-world names, places, and titles per target-language convention, "
    "keep invented names as-is)"
)


def _format_glossary_freeze_list(glossary: dict | None) -> str:
    """Render names + terms as a freeze list. voice_profile is rendered
    separately by _format_voice_guidance (called from build_polish_system_prompt
    above); character_voices, style_examples, idiomatic_phrases, and
    cultural_notes remain ignored — they're translator-direction artefacts,
    not relevant to polish.

    Term entries may carry a `suggested_translation` field. When present
    and distinct from the source `term`, the term is rendered as
    "<term> → <suggested_translation>" so polish/critic can recognise
    the target-language form as anchored. When absent, None, empty
    string, or identical to the term (e.g. proper nouns like
    "Heldscalla" or Latin like "Mare Nostrum"), the term is rendered
    as "<term> (preserve exactly)" — keeping the source form anchored.

    Without this distinction, both polish and critic mis-interpreted
    terms with valid target-language renderings as "must remain in
    source form" — see the 2026-05-06 smoke-test on Galactic Mender
    where critic flagged glossary_violation false-positives on
    "Pot-healer", "Cubicle", etc., terms that the glossary specifies
    should be rendered as "Keramiklagare", "Arbetsbås" in Swedish.

    Names are rendered without per-name metadata (the schema is
    `list[str]`) under a "render consistently" instruction — one fixed form
    per name throughout, localized per target-language convention rather than
    forced to stay in the source language (D-139). Used by the translate and
    polish prompts; the critic no longer consumes this block.
    """
    if not glossary:
        return "(no glossary provided — render proper nouns consistently)"
    lines: list[str] = []
    names = glossary.get("names") or []
    if names:
        # "Render consistently", not "preserve exactly": a name should take one
        # fixed form throughout, but real-world names/places/titles should be
        # localized per target-language convention (Nikolai Gogol → Nikolaj
        # Gogol, St. Petersburg → Sankt Petersburg) — not forced to stay in the
        # source language. Invented/fictional names with no target form simply
        # stay as-is. (D-139: the old "preserve exactly" framing wrongly pushed
        # the translator to keep English titles and un-transliterated names.)
        lines.append(f"{NAMES_INSTRUCTION}: " + ", ".join(names))
    terms = glossary.get("terms") or []
    if terms:
        lines.append("Terms:")
        for t in terms:
            if isinstance(t, dict):
                term = t.get("term")
                sug = t.get("suggested_translation")
            else:
                term = str(t)
                sug = None
            if not term:
                continue
            # Normalise: None, empty string, or suggested == term all
            # mean "no distinct target form to anchor on" → preserve.
            if sug and sug != term:
                lines.append(f"  - {term} → {sug}")
            else:
                lines.append(f"  - {term} (preserve exactly)")
    return "\n".join(lines) if lines else "(glossary present but empty)"
