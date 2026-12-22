"""Tests for the critic system prompt's structure (no LLM calls).

Five regression tripwires per CRITIC_PASS_IMPLEMENTATION_PLAN.md Steg 2:

1. Well-formed glossary → all expected sections + types + severities present
2. voice_profile=None, character_voices populated → voice_drift inhibited,
   dialogue_flat NOT inhibited
3. character_voices=None, voice_profile populated → dialogue_flat inhibited,
   voice_drift NOT inhibited
4. Both None → both inhibitions render in parallel
5. The critic prompt carries NO FROZEN TERMINOLOGY block / glossary_violation
   type (removed in D-139 — terminology is enforced in translate/polish, not
   flagged by the critic)
"""

from __future__ import annotations

import pytest

from app.translator import _build_critic_system
from app.polish_prompts import _format_glossary_freeze_list


# ── Fixtures ─────────────────────────────────────────────────────────


def _full_voice_profile() -> dict:
    return {
        "tone": "arch comic",
        "register": "early-20th-century educated British",
        "narrator_pov": "first-person retrospective",
        "humor_type": "high/low whiplash",
        "sentence_rhythm": "long subordinate clauses with short comic punches",
        "signature_devices": ["malapropism", "literary allusion"],
        "period_markers": ["spiffing", "ripping", "by Jove"],
        "pacing": "scene-driven",
    }


def _full_character_voices() -> list[dict]:
    return [
        {
            "name": "Bertie",
            "speech_traits": "breezy slang, unfinished sentences",
            "register": "upper-class colloquial",
            "signature_phrases": ["what-ho", "I say"],
            "notes": "Often baffled, never angry",
        },
        {
            "name": "Jeeves",
            "speech_traits": "multisyllabic, deferential, periphrastic",
            "register": "formal",
            "signature_phrases": ["Indeed, sir", "Most disturbing"],
            "notes": "Always one step ahead",
        },
    ]


def _glossary_full() -> dict:
    return {
        "voice_profile": _full_voice_profile(),
        "character_voices": _full_character_voices(),
        "names": ["Bertie", "Jeeves", "Dahlia"],
        "terms": [
            {"term": "the Drones Club", "description": "Bertie's gentlemen's club"},
            {"term": "Sporting Times", "description": "Newspaper"},
        ],
    }


def _glossary_no_voice() -> dict:
    g = _glossary_full()
    g["voice_profile"] = None
    return g


def _glossary_no_characters() -> dict:
    g = _glossary_full()
    g["character_voices"] = None
    return g


def _glossary_neither() -> dict:
    g = _glossary_full()
    g["voice_profile"] = None
    g["character_voices"] = None
    return g


# ── Test 1: Well-formed prompt structure ─────────────────────────────


def test_well_formed_prompt_contains_all_expected_sections():
    """Sections, all 8 issue-types, all 3 severities, OUTPUT FORMAT block."""
    prompt = _build_critic_system("Swedish", _glossary_full())

    # Top-level structural sections
    assert "# YOUR ROLE" in prompt
    assert "# WHAT TO FLAG (issue types)" in prompt
    assert "# SEVERITY" in prompt
    assert "# WHAT NOT TO DO" in prompt
    assert "# AUTHOR VOICE" in prompt
    assert "# CHARACTER VOICES" in prompt
    assert "# OUTPUT FORMAT" in prompt
    # FROZEN TERMINOLOGY + glossary_violation removed from the critic (D-139) —
    # terminology is enforced proactively in translate/polish, not flagged here.
    assert "# FROZEN TERMINOLOGY" not in prompt
    assert "## glossary_violation" not in prompt

    # Issue-type subheadings (glossary_violation intentionally absent)
    for issue_type in (
        "literalism",
        "voice_drift",
        "awkward_prose",
        "lost_subtext",
        "cultural_miss",
        "register_mismatch",
        "dialogue_flat",
    ):
        assert f"## {issue_type}" in prompt, f"missing issue-type heading: {issue_type}"

    # All 3 severity subheadings
    for sev in ("critical", "moderate", "minor"):
        assert f"## {sev}" in prompt, f"missing severity heading: {sev}"

    # JSON output schema markers
    assert '"issues":' in prompt
    assert '"severity_summary":' in prompt
    assert '"span":' in prompt
    assert '"issue_type":' in prompt

    # target_language interpolation
    assert "Swedish" in prompt
    assert "$target_language" not in prompt  # placeholder leaked through


# ── Test 2: voice_profile=None, character_voices populated ───────────


def test_voice_profile_none_inhibits_only_voice_drift():
    """voice_drift fallback rendered; dialogue_flat fallback NOT rendered.
    Original definitions of both types are still in the prompt body.
    """
    prompt = _build_critic_system("Swedish", _glossary_no_voice())

    # voice_drift inhibition present
    assert "DO NOT emit voice_drift issues" in prompt
    assert "No author voice profile is available" in prompt

    # dialogue_flat inhibition NOT present
    assert "DO NOT emit dialogue_flat issues" not in prompt
    assert "No per-character voice data available" not in prompt

    # Original issue-type definitions kept (they live in the prompt body
    # regardless of fallback state — the inhibition is a separate
    # sidecar).
    assert "## voice_drift" in prompt
    assert "## dialogue_flat" in prompt

    # Character voices block still rendered (populated path)
    assert "Bertie:" in prompt or "Bertie" in prompt  # name appears somewhere
    assert "Jeeves" in prompt


# ── Test 3: character_voices=None, voice_profile populated ───────────


def test_character_voices_none_inhibits_only_dialogue_flat():
    """dialogue_flat fallback rendered; voice_drift fallback NOT rendered."""
    prompt = _build_critic_system("Swedish", _glossary_no_characters())

    # dialogue_flat inhibition present
    assert "DO NOT emit dialogue_flat issues" in prompt
    assert "No per-character voice data available" in prompt

    # voice_drift inhibition NOT present
    assert "DO NOT emit voice_drift issues" not in prompt
    assert "No author voice profile is available" not in prompt

    # Original definitions kept
    assert "## voice_drift" in prompt
    assert "## dialogue_flat" in prompt

    # Voice profile block still rendered (populated path)
    assert "arch comic" in prompt  # tone substring
    assert "Tone:" in prompt


# ── Test 4: Both None — parallel inhibition ──────────────────────────


def test_both_none_renders_parallel_inhibitions():
    """Q1 fix from revisionsrundan: when both voice_profile and
    character_voices are missing, BOTH inhibition messages render.
    """
    prompt = _build_critic_system("Swedish", _glossary_neither())

    # Both inhibitions present
    assert "DO NOT emit voice_drift issues" in prompt
    assert "DO NOT emit dialogue_flat issues" in prompt
    assert "No author voice profile is available" in prompt
    assert "No per-character voice data available" in prompt

    # Original definitions kept
    assert "## voice_drift" in prompt
    assert "## dialogue_flat" in prompt


def test_glossary_none_renders_parallel_inhibitions():
    """Same as test 4 but glossary itself is None (Pass 1a/1b both failed)
    — the most degraded case. Both inhibitions still render correctly.
    """
    prompt = _build_critic_system("Swedish", None)
    assert "DO NOT emit voice_drift issues" in prompt
    assert "DO NOT emit dialogue_flat issues" in prompt


# ── Test 5: the critic prompt no longer carries the freeze list (D-139) ──


def test_critic_prompt_has_no_frozen_terminology_block():
    """glossary_violation was removed from the critic, so the freeze list is
    no longer injected into the critic prompt — even with a full glossary.
    (It remains in the translate/polish prompts, which enforce terminology
    proactively.) Guards against the false-positive class returning."""
    prompt = _build_critic_system("Swedish", _glossary_full())
    assert "# FROZEN TERMINOLOGY" not in prompt
    assert "glossary_violation" not in prompt
    # A frozen name that would have anchored the (removed) check must not leak in.
    freeze = _format_glossary_freeze_list(_glossary_full())
    assert freeze not in prompt


# ── CJK source language block ────────────────────────────────────────────────


@pytest.mark.parametrize("source_lang,lang_name", [
    ("ja", "Japanese"),
    ("ja-JP", "Japanese"),
    ("zh", "Mandarin Chinese"),
    ("zh-Hans", "Mandarin Chinese"),
    ("ko", "Korean"),
])
def test_cjk_source_block_present_for_cjk_languages(source_lang: str, lang_name: str):
    prompt = _build_critic_system("Swedish", None, source_language=source_lang)
    assert "# SOURCE LANGUAGE NOTES" in prompt, (
        f"Expected CJK block for source_language={source_lang!r}"
    )
    assert lang_name in prompt


@pytest.mark.parametrize("source_lang", ["en", "en-US", "de", "fr", "sv", "", "unknown"])
def test_cjk_source_block_absent_for_non_cjk(source_lang: str):
    prompt = _build_critic_system("Swedish", None, source_language=source_lang)
    assert "# SOURCE LANGUAGE NOTES" not in prompt, (
        f"Unexpected CJK block for source_language={source_lang!r}"
    )


def test_cjk_block_japanese_includes_keigo_note():
    prompt = _build_critic_system("Swedish", None, source_language="ja")
    assert "keigo" in prompt


def test_cjk_block_korean_includes_honorific_note():
    prompt = _build_critic_system("Swedish", None, source_language="ko")
    assert "jondaemal" in prompt or "banmal" in prompt


def test_cjk_block_mandarin_includes_measure_word_note():
    prompt = _build_critic_system("Swedish", None, source_language="zh")
    assert "measure word" in prompt.lower()


def test_non_cjk_source_prompt_unchanged():
    """Default (no source_language) must produce identical output to old call."""
    prompt_default = _build_critic_system("Swedish", None)
    prompt_empty = _build_critic_system("Swedish", None, source_language="")
    assert prompt_default == prompt_empty
