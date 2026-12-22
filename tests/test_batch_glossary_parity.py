"""Regression test: batch system prompt includes all 2-pass glossary fields.

Previously _build_system_prompt only emitted names/terms/style_notes, silently
discarding voice_profile, character_voices, and style_examples produced by
style-analysis. This suite asserts that those fields are now present and that
the batch prompt embeds the same glossary section as _format_glossary returns.
"""

import pytest
from app.batch_providers import _build_system_prompt, _build_user_prompt
from app.translator import _format_glossary


def _full_glossary() -> dict:
    return {
        "names": ["Harry", "Hermione", "Voldemort"],
        "terms": [
            {
                "term": "Muggle",
                "description": "non-magical person",
                "suggested_translation": "Mugglare",
            }
        ],
        "voice_profile": {
            "tone": "wry",
            "register": "literary",
            "narrator_pov": "third-person limited",
        },
        "character_voices": [
            {
                "name": "Harry",
                "speech_traits": "plain and direct",
                "register": "casual",
                "signature_phrases": ["Brilliant!", "Right then."],
            }
        ],
        "style_examples": [
            {
                "category": "dialogue",
                "source_passage": "He smiled thinly.",
                "exemplary_translation": "Han log tunt.",
                "why_this_works": "preserves laconic register",
            }
        ],
        "style_notes": ["keep dry wit", "avoid over-explanation"],
        "idiomatic_phrases": [
            {
                "phrase": "piece of cake",
                "suggested_translation": "en lätt sak",
                "frequency": "occasional",
            }
        ],
    }


def _single_pass_glossary() -> dict:
    return {
        "names": ["Alice", "Bob"],
        "terms": [{"term": "Wonderland", "description": "a dream world"}],
        "style_notes": ["whimsical tone", "short punchy sentences"],
    }


class TestBatchPromptIncludes2PassFields:
    def test_voice_profile_in_prompt(self):
        prompt = _build_system_prompt("Swedish", _full_glossary())
        assert "AUTHOR VOICE" in prompt
        assert "wry" in prompt

    def test_character_voices_in_prompt(self):
        prompt = _build_system_prompt("Swedish", _full_glossary())
        assert "CHARACTER VOICES" in prompt
        assert "Harry" in prompt
        assert "plain and direct" in prompt

    def test_style_examples_in_prompt(self):
        prompt = _build_system_prompt("Swedish", _full_glossary())
        assert "STYLE EXAMPLES" in prompt
        assert "He smiled thinly." in prompt

    def test_names_and_terms_in_prompt(self):
        prompt = _build_system_prompt("Swedish", _full_glossary())
        assert "Hermione" in prompt
        assert "Muggle" in prompt
        assert "Mugglare" in prompt

    def test_legacy_style_notes_suppressed_when_voice_profile_present(self):
        # style_notes are legacy; _format_glossary omits them when voice_profile exists
        prompt = _build_system_prompt("Swedish", _full_glossary())
        assert "keep dry wit" not in prompt

    def test_idiomatic_phrases_in_prompt(self):
        prompt = _build_system_prompt("Swedish", _full_glossary())
        assert "IDIOMATIC PHRASES" in prompt
        assert "piece of cake" in prompt


class TestBatchPromptSinglePassGlossary:
    def test_legacy_style_notes_present_without_voice_profile(self):
        prompt = _build_system_prompt("Swedish", _single_pass_glossary())
        assert "whimsical tone" in prompt
        assert "short punchy sentences" in prompt

    def test_names_and_terms_present(self):
        prompt = _build_system_prompt("Swedish", _single_pass_glossary())
        assert "Alice" in prompt
        assert "Wonderland" in prompt


class TestBatchPromptGlossaryParity:
    """The glossary block in the batch prompt must equal _format_glossary output."""

    def test_glossary_section_matches_format_glossary(self):
        glossary = _full_glossary()
        expected_section = _format_glossary(glossary)
        prompt = _build_system_prompt("Swedish", glossary)
        assert expected_section in prompt, (
            "Batch system prompt does not embed the full _format_glossary output. "
            "This means batch is missing glossary fields that realtime uses."
        )

    def test_no_glossary_yields_no_glossary_block(self):
        prompt = _build_system_prompt("Swedish", None)
        assert "Glossary" not in prompt
        assert "AUTHOR VOICE" not in prompt

    def test_empty_glossary_dict_yields_no_glossary_block(self):
        prompt = _build_system_prompt("Swedish", {})
        assert "AUTHOR VOICE" not in prompt


class TestBatchUserPromptRecencyEcho:
    """The per-chapter user message is the last text the model reads before
    generating, so it must echo the most critical structural rules (recency).
    These must stay a strict subset of the system prompt's ABSOLUTE OUTPUT
    RULES — never a conflicting paraphrase."""

    def test_marked_text_passed_through(self):
        msg = _build_user_prompt("⟦P1⟧<p>Hello</p>⟦/P1⟧", "Swedish")
        assert "⟦P1⟧<p>Hello</p>⟦/P1⟧" in msg

    def test_target_language_present(self):
        assert "Swedish" in _build_user_prompt("x", "Swedish")

    def test_echoes_marker_integrity(self):
        msg = _build_user_prompt("x", "Swedish")
        # marker identity + count/order + no structural edits
        assert "⟦Pn⟧" in msg and "⟦/Pn⟧" in msg
        for word in ("merge", "split", "drop", "reorder", "invent"):
            assert word in msg, f"recency echo missing marker rule: {word}"

    def test_echoes_tag_and_output_rules(self):
        msg = _build_user_prompt("x", "Swedish")
        assert "attribute" in msg            # preserve tags + attributes
        assert "Output only" in msg          # output-only constraint

    def test_subset_not_a_conflicting_paraphrase(self):
        # Every structural claim the echo makes must also appear in the system
        # rules (strict-subset guard against drift between the two).
        sys = _build_system_prompt("Swedish", None)
        for word in ("merge", "split", "drop", "reorder", "invent"):
            assert word in sys, f"system rules no longer state: {word}"
