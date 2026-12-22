"""Tests for N3 — per-character gender (N3a) + book-level formality (N3b).

Covers three layers:
  1. Schema  — new fields are optional; old glossaries still validate; the
     save-path round-trip preserves them.
  2. Gender injection — `_format_character_voices` tags each character with its
     gender and emits the agreement note; "unknown"/absent adds nothing.
  3. Formality injection — `_format_formality` renders formal/informal/neutral
     directives and is empty for auto/unset; `_format_glossary` places it.

See docs/N3_N2_INVESTIGATION.md.
"""

from __future__ import annotations

from app.glossary import CharacterVoice, Glossary
from app.translator import (
    _format_character_voices,
    _format_formality,
    _format_glossary,
)


# ── 1. Schema — new fields optional, backwards compatible ────────────────────


def test_character_voice_gender_optional_defaults_none():
    cv = CharacterVoice(name="Anna", speech_traits="wry", register="informal")
    assert cv.gender is None


def test_character_voice_accepts_gender():
    cv = CharacterVoice(
        name="Anna", speech_traits="wry", register="informal", gender="feminine",
    )
    assert cv.gender == "feminine"


def test_glossary_formality_optional_defaults_none():
    g = Glossary(names=[], terms=[])
    assert g.formality is None


def test_legacy_glossary_without_new_fields_still_validates():
    """A 1.x/2.0 glossary dict with no gender/formality keys must validate —
    the whole point of making the fields optional."""
    raw = {
        "names": ["Anna"],
        "terms": [],
        "character_voices": [
            {"name": "Anna", "speech_traits": "wry", "register": "informal"},
        ],
    }
    g = Glossary.model_validate(raw)
    assert g.formality is None
    assert g.character_voices[0].gender is None


def test_save_roundtrip_preserves_gender_and_formality():
    """model_validate → model_dump(by_alias=True) is exactly the save path
    (_save_glossary_impl). New fields must survive it."""
    raw = {
        "names": [],
        "terms": [],
        "formality": "informal",
        "character_voices": [
            {"name": "Anna", "speech_traits": "wry",
             "register": "informal", "gender": "feminine"},
        ],
    }
    dumped = Glossary.model_validate(raw).model_dump(by_alias=True)
    assert dumped["formality"] == "informal"
    assert dumped["character_voices"][0]["gender"] == "feminine"
    # The register alias is still honoured alongside the new field.
    assert dumped["character_voices"][0]["register"] == "informal"


# ── 2. Gender injection — _format_character_voices ───────────────────────────


def test_character_voices_renders_gender_tag_and_agreement_note():
    out = _format_character_voices([
        {"name": "Anna", "speech_traits": "wry", "register": "informal",
         "gender": "feminine"},
    ])
    assert "[gender: feminine]" in out
    assert "grammatical agreement" in out  # the once-per-block note


def test_character_voices_omits_unknown_gender():
    out = _format_character_voices([
        {"name": "Q", "speech_traits": "cryptic", "register": "neutral",
         "gender": "unknown"},
    ])
    assert "[gender:" not in out
    # No agreement note when nothing meaningful to apply.
    assert "grammatical agreement" not in out


def test_character_voices_omits_absent_gender():
    out = _format_character_voices([
        {"name": "Q", "speech_traits": "cryptic", "register": "neutral"},
    ])
    assert "[gender:" not in out
    assert "grammatical agreement" not in out


def test_character_voices_mixed_gender_note_shown_once():
    out = _format_character_voices([
        {"name": "Anna", "speech_traits": "wry", "register": "informal",
         "gender": "feminine"},
        {"name": "Bo", "speech_traits": "gruff", "register": "formal",
         "gender": "masculine"},
        {"name": "Q", "speech_traits": "cryptic", "register": "neutral",
         "gender": "unknown"},
    ])
    assert out.count("grammatical agreement") == 1
    assert "[gender: feminine]" in out
    assert "[gender: masculine]" in out
    # unknown character still renders, just without a gender tag
    assert "Q:" in out
    assert out.count("[gender:") == 2


# ── 3. Formality injection — _format_formality + placement ───────────────────


def test_formality_formal_directive():
    out = _format_formality("formal")
    assert "# FORMALITY" in out
    assert "FORMAL register" in out
    assert "Sie" in out  # a T–V 'V' exemplar


def test_formality_informal_directive():
    out = _format_formality("informal")
    assert "INFORMAL register" in out
    assert "du" in out


def test_formality_neutral_directive():
    out = _format_formality("neutral")
    assert "NEUTRAL register" in out


def test_formality_auto_and_unset_are_empty():
    assert _format_formality(None) == ""
    assert _format_formality("") == ""
    assert _format_formality("auto") == ""


def test_formality_case_insensitive():
    assert "FORMAL register" in _format_formality("Formal")
    assert "INFORMAL register" in _format_formality("  INFORMAL  ")


def test_format_glossary_includes_formality_when_set():
    g = {"names": [], "terms": [], "formality": "formal"}
    out = _format_glossary(g)
    assert "# FORMALITY" in out
    assert "FORMAL register" in out


def test_format_glossary_omits_formality_when_auto():
    g = {"names": ["Anna"], "terms": [], "formality": None}
    out = _format_glossary(g)
    assert "# FORMALITY" not in out
