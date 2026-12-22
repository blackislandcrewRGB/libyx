"""The user's custom translation instructions RANK above the glossary's style
guidance; they do not replace part of it.

The earlier behaviour deleted `glossary["voice_profile"]` whenever the user wrote
instructions. Measured against a real book's glossary, that removed one of the
style pass's four outputs and left CHARACTER VOICES (with a per-character
register), IDIOMATIC PHRASES and STYLE EXAMPLES — five source→target few-shot
anchors — standing, with nothing in the prompt saying which side won. These tests
pin the replacement: everything stays, and an explicit precedence clause orders
it. See docs/CUSTOM_INSTRUCTIONS_INVESTIGATION.md.

Realtime and batch are asserted together throughout: they build the block from
one shared helper precisely so they cannot drift apart again.
"""

from __future__ import annotations

from app.batch_providers import _build_system_prompt
from app.translator import _build_system

CUSTOM = "Translate literally, preserving idioms. Use an informal register."


def _styled_glossary() -> dict:
    return {
        "names": ["Ana", "Bo"],
        "terms": [{"term": "Muggle", "description": "non-magical person"}],
        "voice_profile": {"tone": "wry", "register": "formal", "sentence_rhythm": "long"},
        "character_voices": [{"name": "Ana", "register": "formal", "speech_traits": "clipped"}],
        "style_examples": [
            {"category": "Dialogue", "source_passage": "Get out.",
             "target_rendering": "Ut med dig.", "why_this_works": "keeps the bark"},
        ],
        "idiomatic_phrases": [{"phrase": "spill the beans", "suggested_translation": "skvallra"}],
    }


def _terms_only_glossary() -> dict:
    return {"names": ["Ana"], "terms": [{"term": "Muggle", "description": "non-magical"}]}


def _realtime(glossary: dict | None, custom: str) -> str:
    out = _build_system("Swedish", glossary, "", False, custom)
    return out if isinstance(out, str) else out[0]


def _both(glossary: dict | None, custom: str) -> list[str]:
    """The realtime and batch system prompts for the same inputs."""
    return [_realtime(glossary, custom), _build_system_prompt("Swedish", glossary, custom)]


# ── The voice survives ──────────────────────────────────────────────────────


def test_voice_profile_survives_custom_instructions():
    """The book's own voice is analysis the user PAID for. Custom instructions
    rank above it; they do not delete it."""
    for prompt in _both(_styled_glossary(), CUSTOM):
        assert "AUTHOR VOICE" in prompt
        assert "wry" in prompt


def test_every_style_pass_output_survives():
    """All four style-pass outputs, not three of four. The old strip removed
    voice_profile only, which is why the remaining sections could contradict the
    user's instruction unopposed."""
    for prompt in _both(_styled_glossary(), CUSTOM):
        assert "AUTHOR VOICE" in prompt
        assert "CHARACTER VOICES" in prompt
        assert "STYLE EXAMPLES" in prompt
        assert "IDIOMATIC PHRASES" in prompt


# ── The precedence is stated ────────────────────────────────────────────────


def test_precedence_clause_present_with_style_guidance():
    for prompt in _both(_styled_glossary(), CUSTOM):
        assert "# TRANSLATION INSTRUCTIONS" in prompt
        assert "take priority" in prompt
        # The hard constraints stay non-negotiable — a style instruction must
        # never be read as licence to drop blocks or rewrite markup.
        assert "never negotiable" in prompt
        assert CUSTOM in prompt


def test_instructions_come_after_the_guidance_they_outrank():
    """Both the wording ("the guidance above") and the recency effect depend on
    the instructions being last."""
    for prompt in _both(_styled_glossary(), CUSTOM):
        assert prompt.index("# TRANSLATION INSTRUCTIONS") > prompt.index("STYLE EXAMPLES")


def test_no_precedence_clause_without_style_guidance():
    """A names-and-terms glossary steers terminology, not style — there is
    nothing for the clause to rank against, and a paragraph about guidance that
    is not there is noise."""
    for prompt in _both(_terms_only_glossary(), CUSTOM):
        assert "# TRANSLATION INSTRUCTIONS" in prompt
        assert CUSTOM in prompt
        assert "take priority" not in prompt


def test_no_glossary_at_all_still_carries_the_instructions():
    for prompt in _both(None, CUSTOM):
        assert "# TRANSLATION INSTRUCTIONS" in prompt
        assert CUSTOM in prompt
        assert "take priority" not in prompt


# ── The cache prefix is untouched for everyone else ─────────────────────────


def test_empty_custom_instructions_change_nothing():
    """A run without custom instructions must produce a byte-identical prompt to
    before this feature existed — the whole book's cache prefix depends on it."""
    g = _styled_glossary()
    for prompt in _both(g, ""):
        assert "# TRANSLATION INSTRUCTIONS" not in prompt
        assert "take priority" not in prompt
    assert _realtime(g, "") == _realtime(g, "   ")   # whitespace is not an instruction


def test_custom_instructions_are_run_stable_across_chapters():
    """custom_instructions applies to the whole book, so it belongs in the stable
    prefix; chapter 12 must hash the same as chapter 1."""
    g = _styled_glossary()
    ch1 = _build_system("Swedish", g, "", False, CUSTOM)
    ch12 = _build_system("Swedish", g, "…the previous chapter ended here.", False, CUSTOM)
    assert isinstance(ch1, str)          # no prev_summary → single string
    assert isinstance(ch12, tuple)       # prev_summary → (stable, dynamic)
    assert ch12[0] == ch1                # the cached prefix is identical
    assert CUSTOM in ch12[0]             # …and carries the instructions
