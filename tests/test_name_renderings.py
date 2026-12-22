"""Tests for N2 — proper-name transliteration into non-Latin scripts.

Covers:
  1. Schema — NameRendering round-trips; name_renderings optional on Glossary +
     FastGlossary; save-path + merge preserve it.
  2. Non-Latin gate — target_uses_non_latin_script truth table + the extraction
     instruction is appended only for non-Latin targets.
  3. Injection — _format_name_renderings renders arrow / keep_latin /
     translate_meaning forms and is empty for Latin (unpopulated) glossaries;
     _format_glossary places the block.

See docs/N3_N2_INVESTIGATION.md.
"""

from __future__ import annotations

from app.glossary import (
    FastGlossary,
    Glossary,
    NameRendering,
    _name_rendering_extraction_instruction,
    merge_glossaries,
    target_uses_non_latin_script,
)
from app.translator import _format_glossary, _format_name_renderings


# ── 1. Schema — optional, additive, survives the save + merge paths ──────────


def test_name_rendering_defaults():
    nr = NameRendering(source="Sherlock", target_rendering="Шерлок")
    assert nr.keep_latin is False
    assert nr.translate_meaning is False
    assert nr.notes is None


def test_glossary_name_renderings_optional_defaults_empty():
    g = Glossary(names=[], terms=[])
    assert g.name_renderings == []


def test_legacy_glossary_without_name_renderings_validates():
    g = Glossary.model_validate({"names": ["Anna"], "terms": []})
    assert g.name_renderings == []


def test_names_list_not_migrated_coexists_with_renderings():
    """`names` (legacy list[str]) is left untouched; name_renderings is additive."""
    g = Glossary.model_validate({
        "names": ["Sara Holm", "London"],
        "terms": [],
        "name_renderings": [
            {"source": "Sara Holm", "target_rendering": "Сара Хольм"},
        ],
    })
    assert g.names == ["Sara Holm", "London"]
    assert g.name_renderings[0].target_rendering == "Сара Хольм"


def test_save_roundtrip_preserves_name_renderings():
    raw = {
        "names": [],
        "terms": [],
        "name_renderings": [
            {"source": "London", "target_rendering": "Лондон", "notes": "exonym"},
            {"source": "IBM", "target_rendering": "", "keep_latin": True},
        ],
    }
    dumped = Glossary.model_validate(raw).model_dump(by_alias=True)
    assert dumped["name_renderings"][0]["target_rendering"] == "Лондон"
    assert dumped["name_renderings"][1]["keep_latin"] is True


def test_merge_carries_name_renderings_from_fast_pass():
    fast = FastGlossary(
        names=["Anna"],
        terms=[],
        name_renderings=[{"source": "Anna", "target_rendering": "アンナ"}],
    )

    class _Style:
        voice_profile = None
        character_voices: list = []
        style_examples: list = []
        cultural_notes: list = []

    merged = merge_glossaries(fast, _Style(), "haiku", "opus")
    assert merged.name_renderings[0].target_rendering == "アンナ"
    assert merged.extracted_by["name_renderings"] == "haiku"


# ── 2. Non-Latin gate ────────────────────────────────────────────────────────


def test_non_latin_truth_table():
    for latin in ("Swedish", "German", "French", "Spanish", "Italian", "english"):
        assert target_uses_non_latin_script(latin) is False, latin
    for non_latin in ("Russian", "Japanese", "Korean", "Hindi", "Arabic",
                      "Greek", "Thai", "Hebrew", "Bengali"):
        assert target_uses_non_latin_script(non_latin) is True, non_latin


def test_non_latin_case_and_whitespace_insensitive():
    assert target_uses_non_latin_script("  russian  ") is True
    assert target_uses_non_latin_script("JAPANESE") is True


def test_non_latin_none_and_unknown_are_false():
    assert target_uses_non_latin_script(None) is False
    assert target_uses_non_latin_script("") is False
    assert target_uses_non_latin_script("Klingon") is False  # conservative default


def test_extraction_instruction_gated_on_target():
    """The script gate now chooses WHICH question to ask, not WHETHER to ask.

    Until session 197 a Latin-script target got "" here, on the reasoning that
    such targets keep names as written. Measured, that reasoning failed twice:
    the finished Swedish translation of one library book renders *Amazon* as
    *Amazon* 85 times and *Amazonas* 170 times in the same volume, and stating
    the form removes 65 % of those disagreements
    (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §5c). The gate survives because
    the two targets need different questions — transliteration vs. does-it-change.
    """
    russian = _name_rendering_extraction_instruction("Russian")
    assert "NAME RENDERINGS" in russian
    assert "Russian" in russian
    assert "non-Latin script" in russian

    swedish = _name_rendering_extraction_instruction("Swedish")
    assert "NAME FORMS" in swedish
    assert "Swedish" in swedish
    assert "non-Latin script" not in swedish
    # The two must not collapse into each other.
    assert "NAME RENDERINGS" not in swedish
    assert "NAME FORMS" not in russian

    # No target language means no question either way.
    assert _name_rendering_extraction_instruction(None) == ""
    assert _name_rendering_extraction_instruction("") == ""


# ── 3. Injection — _format_name_renderings + placement ───────────────────────


def test_format_name_renderings_arrow_form():
    out = _format_name_renderings([
        {"source": "Sherlock", "target_rendering": "Шерлок"},
    ])
    assert "# NAME RENDERINGS" in out
    assert "Sherlock → Шерлок" in out


def test_format_name_renderings_keep_latin():
    out = _format_name_renderings([
        {"source": "IBM", "target_rendering": "", "keep_latin": True},
    ])
    assert "IBM — keep the Latin form" in out


def test_format_name_renderings_translate_meaning():
    out = _format_name_renderings([
        {"source": "Mr Fox", "target_rendering": "Herr Räv", "translate_meaning": True},
    ])
    assert "Mr Fox → Herr Räv (translate the meaning)" in out


def test_format_name_renderings_empty_and_header_only_suppressed():
    assert _format_name_renderings([]) == ""
    assert _format_name_renderings(None) == ""
    # entries with no source and no usable target → no orphan header
    assert _format_name_renderings([{"source": "", "target_rendering": ""}]) == ""


def test_format_glossary_includes_name_renderings():
    g = {
        "names": ["Sherlock"],
        "terms": [],
        "name_renderings": [{"source": "Sherlock", "target_rendering": "Шерлок"}],
    }
    out = _format_glossary(g)
    assert "# NAME RENDERINGS" in out
    assert "Шерлок" in out


def test_format_glossary_omits_name_renderings_when_empty():
    g = {"names": ["Sherlock"], "terms": [], "name_renderings": []}
    out = _format_glossary(g)
    assert "# NAME RENDERINGS" not in out
