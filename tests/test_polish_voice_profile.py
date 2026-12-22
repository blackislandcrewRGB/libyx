"""Unit tests for voice_profile injection into the polish system prompt.

These verify the prompt-build path renders the AUTHOR VOICE block when a
voice_profile is present in the glossary, and renders the conservative
VOICE GUIDANCE fallback when it isn't. They do NOT call any LLM —
empirical "does the model behave differently?" verification is in the
commit message and tools/measure_compression.py output.

Sample voice_profile dicts here mirror real shapes drawn from
work/*/glossary.json (Pass 1b output): long free-form fields, optional
None for humor_type / pacing, lists of full-sentence signature devices.
"""

from __future__ import annotations

from app.polish_prompts import (
    _format_voice_guidance,
    _one_line,
    build_polish_system_prompt,
)


# ── Sample fixtures (shape mirrors real Pass 1b output) ─────────────────────


def _full_voice_profile() -> dict:
    """Realistic voice_profile shape — every field populated, mirrors
    work/b43d618cf6fe/glossary.json (Living Unbound Sv)."""
    return {
        "tone": (
            "Warm, conversational, gently authoritative, and reassuring; "
            "the voice of a patient teacher walking the reader by the "
            "hand through ideas that could otherwise feel abstract."
        ),
        "register": (
            "Accessible spiritual non-fiction; mid-register American "
            "English that blends everyday speech with carefully placed "
            "technical or Sanskrit terminology."
        ),
        "narrator_pov": (
            "Second-person didactic ('you'), with frequent inclusive "
            "first-person plural ('we', 'let's') that frames the book "
            "as a shared journey between author and reader."
        ),
        "humor_type": "Light, self-aware whimsy used sparingly to disarm.",
        "sentence_rhythm": (
            "Mostly short to medium declarative sentences, often "
            "arranged in builds: a simple statement, a clarifying "
            "follow-up, then a rhetorical question."
        ),
        "signature_devices": [
            "Direct second-person address and rhetorical questions",
            "Thought experiments and guided imagining",
            "Cosmic-scale framing zooms",
        ],
        "period_markers": [
            "Contemporary 21st-century American idiom",
            "Pop-culture references (Star Wars characters)",
        ],
        "pacing": (
            "Deliberately slow and recursive: ideas are introduced, "
            "illustrated with a homely example, then deepened."
        ),
    }


def _voice_profile_with_nones() -> dict:
    """Realistic shape with humor_type and pacing as None — matches
    work/095d5dc8734e and work/da38bca52ac5."""
    return {
        "tone": "wry, comedic, affectionate, practical",
        "register": "accessible, conversational, academic but not overly technical",
        "narrator_pov": "first-person perspective with practical advice",
        "humor_type": None,
        "sentence_rhythm": "varied sentence length",
        "signature_devices": ["metaphors and analogies", "personal anecdotes"],
        "period_markers": ["contemporary references"],
        "pacing": None,
    }


# ── _one_line — whitespace normalisation ────────────────────────────────────


def test_one_line_collapses_newlines() -> None:
    assert _one_line("foo\nbar\n\nbaz") == "foo bar baz"


def test_one_line_collapses_runs_of_whitespace() -> None:
    assert _one_line("foo    bar\t\tbaz") == "foo bar baz"


def test_one_line_strips_edges() -> None:
    assert _one_line("  foo bar  ") == "foo bar"


def test_one_line_handles_none() -> None:
    assert _one_line(None) == ""


def test_one_line_handles_empty_string() -> None:
    assert _one_line("") == ""


# ── _format_voice_guidance — voice-anchored mode ────────────────────────────


def test_voice_guidance_header_when_profile_present() -> None:
    """When vp is supplied, the section header signals 'preserve, do not
    improve' — body rules 3 and 4 reference it by this name."""
    out = _format_voice_guidance(_full_voice_profile())
    assert "# AUTHOR VOICE — preserve, do not improve" in out


def test_voice_guidance_renders_all_populated_fields() -> None:
    out = _format_voice_guidance(_full_voice_profile())
    assert "Tone:" in out
    assert "Register:" in out
    assert "Narrator POV:" in out
    assert "Humour:" in out
    assert "Sentence rhythm:" in out
    assert "Signature devices to preserve:" in out
    assert "Period markers:" in out
    assert "Pacing:" in out


def test_voice_guidance_register_carries_lock_clause() -> None:
    """Register must be flagged with a lock clause — Mistral has a
    documented tendency to flatten register toward neutral."""
    out = _format_voice_guidance(_full_voice_profile())
    assert "(do not raise or lower)" in out


def test_voice_guidance_sentence_rhythm_carries_lock_clause() -> None:
    out = _format_voice_guidance(_full_voice_profile())
    assert "(do not homogenise to a different cadence)" in out


def test_voice_guidance_period_markers_carry_lock_clause() -> None:
    out = _format_voice_guidance(_full_voice_profile())
    assert "(do not modernise away)" in out


def test_voice_guidance_signature_devices_listed_as_bullets() -> None:
    out = _format_voice_guidance(_full_voice_profile())
    assert "    · Direct second-person address and rhetorical questions" in out
    assert "    · Thought experiments and guided imagining" in out


# ── _format_voice_guidance — None / null robustness ─────────────────────────


def test_voice_guidance_skips_none_fields() -> None:
    """humor_type and pacing arrive as None for many real profiles. They
    must not surface as 'Humour: None' or 'Pacing: None' in the prompt."""
    out = _format_voice_guidance(_voice_profile_with_nones())
    assert "Humour:" not in out, (
        "humor_type=None must not produce a 'Humour:' line — leaks 'None' "
        "into the prompt and tells the model to imitate non-existent humor"
    )
    assert "Pacing:" not in out
    # And no literal "None" anywhere in the output.
    assert "None" not in out


def test_voice_guidance_handles_empty_lists() -> None:
    """signature_devices / period_markers may be []. No section headers
    should orphan."""
    vp = {"tone": "neutral", "signature_devices": [], "period_markers": []}
    out = _format_voice_guidance(vp)
    assert "Signature devices to preserve:" not in out
    assert "Period markers:" not in out


def test_voice_guidance_handles_missing_keys() -> None:
    """Pass 1b can return partial profiles. Missing keys must not raise."""
    vp = {"tone": "neutral"}  # only one field set
    out = _format_voice_guidance(vp)
    assert "Tone: neutral" in out
    assert "None" not in out


def test_voice_guidance_strips_none_entries_from_lists() -> None:
    """A list with None mixed in (defensive — Pydantic strips, but raw
    JSON edits could re-introduce) must not produce '· None' lines."""
    vp = {
        "tone": "x",
        "signature_devices": ["real device", None, "", "another device"],
    }
    out = _format_voice_guidance(vp)
    assert "    · real device" in out
    assert "    · another device" in out
    assert "    · None" not in out
    assert "    · " not in out.replace("    · real device", "").replace(
        "    · another device", ""
    )  # no orphan empty bullets


# ── _format_voice_guidance — multi-line value normalisation ─────────────────


def test_voice_guidance_normalises_multiline_tone() -> None:
    """A tone field that arrives with embedded newlines (rare but
    possible if Pass 1b emits a multi-paragraph value) must collapse to
    one line — otherwise the bullet structure of the block breaks."""
    vp = {"tone": "warm,\nconversational,\n\ngently authoritative"}
    out = _format_voice_guidance(vp)
    assert "Tone: warm, conversational, gently authoritative" in out
    # Specifically: no embedded newline mid-value.
    tone_line = [ln for ln in out.splitlines() if ln.startswith("- Tone:")][0]
    assert "\n" not in tone_line


def test_voice_guidance_normalises_signature_device_with_internal_newlines() -> None:
    vp = {
        "tone": "x",
        "signature_devices": ["device\nwith\nnewlines"],
    }
    out = _format_voice_guidance(vp)
    assert "    · device with newlines" in out


# ── _format_voice_guidance — fallback mode ──────────────────────────────────


def test_voice_guidance_fallback_when_profile_none() -> None:
    out = _format_voice_guidance(None)
    assert "# VOICE GUIDANCE" in out
    assert "No author-voice profile is available" in out


def test_voice_guidance_fallback_when_profile_empty_dict() -> None:
    out = _format_voice_guidance({})
    assert "# VOICE GUIDANCE" in out
    assert "No author-voice profile is available" in out


def test_voice_guidance_fallback_anchors_body_rules() -> None:
    """Fallback must explicitly disarm body rules 3 and 4 — without it,
    the model still gets 'restore idiosyncratic phrasing' with no anchor."""
    out = _format_voice_guidance(None)
    assert "rules 3 and 4" in out, (
        "fallback must reference body rules by number so the model knows "
        "to disregard them rather than improvise"
    )


def test_voice_guidance_fallback_prefers_draft_on_uncertainty() -> None:
    out = _format_voice_guidance(None)
    assert "prefer the draft" in out


# ── Integration: build_polish_system_prompt wiring ──────────────────────────


def test_polish_prompt_includes_voice_block_when_profile_present() -> None:
    """End-to-end: the AUTHOR VOICE section appears in the assembled
    polish prompt, between INTENSITY and FROZEN TERMINOLOGY."""
    glossary = {
        "names": ["Foo", "Bar"],
        "terms": [{"term": "baz"}],
        "voice_profile": _full_voice_profile(),
    }
    prompt = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=glossary,
    )
    assert "# AUTHOR VOICE — preserve, do not improve" in prompt
    # Order: # INTENSITY → # AUTHOR VOICE → # FROZEN TERMINOLOGY
    intensity_pos = prompt.index("# INTENSITY")
    voice_pos = prompt.index("# AUTHOR VOICE")
    frozen_pos = prompt.index("# FROZEN TERMINOLOGY")
    assert intensity_pos < voice_pos < frozen_pos


def test_polish_prompt_uses_fallback_when_no_voice_profile() -> None:
    glossary = {"names": ["Foo"], "terms": []}  # no voice_profile key
    prompt = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=glossary,
    )
    assert "# VOICE GUIDANCE" in prompt
    assert "# AUTHOR VOICE" not in prompt


def test_polish_prompt_uses_fallback_when_glossary_none() -> None:
    """No glossary at all — still must emit the fallback voice block so
    body rules 3 and 4 don't run unanchored."""
    prompt = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
    )
    assert "# VOICE GUIDANCE" in prompt
    assert "No author-voice profile is available" in prompt


def test_polish_prompt_body_rules_reference_voice_block() -> None:
    """Body rules 3 and 4 must reference the AUTHOR VOICE block by name
    so a model reading top-to-bottom knows where to anchor."""
    prompt = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary={"voice_profile": _full_voice_profile()},
    )
    # Rule 3 (Simplification) must point at the voice block.
    assert "AUTHOR VOICE block below" in prompt or "AUTHOR VOICE block" in prompt


def test_polish_prompt_voice_block_present_with_or_without_source_context() -> None:
    """The voice block lives in the always-present prompt body, not in
    the source-aware extension. So it must appear regardless of whether
    source_context is provided."""
    glossary = {"voice_profile": _full_voice_profile()}
    without = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=glossary,
        source_context=None,
    )
    with_src = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=glossary,
        source_context="Original English chapter content here.",
    )
    # build_polish_system_prompt returns str when source_context is None,
    # tuple (stable, dynamic) when source_context is set. The voice block
    # lives in the body so it's in the str variant and in the tuple's
    # stable prefix.
    def _flatten(prompt) -> str:
        return prompt if isinstance(prompt, str) else prompt[0] + prompt[1]
    for prompt, label in ((without, "without source"), (with_src, "with source")):
        assert "# AUTHOR VOICE" in _flatten(prompt), (
            f"{label}: AUTHOR VOICE block missing — voice anchoring must "
            f"apply on both polish paths"
        )
