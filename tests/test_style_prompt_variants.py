"""Pass 1b's prompt must be true of the run it is sent on.

With Auto-glossary off and Voice & style on, `_upgrade_glossary_voice_style`
hands this pass an empty FastGlossary. The prompt nevertheless opened with "You
have already received a glossary of names, terms, and idiomatic phrases
(provided below)", pointed the character-voice instruction at that glossary, and
forbade duplicating entries that did not exist.

The model copes — it finds its characters in the sample text, 3/3 books, first
attempt (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md §4). That is not why this
is fixed. D-255 is: an instruction obeyed only partly measured WORSE than no
instruction, and an instruction referring to something absent is that class.

Two things pinned:

1. The voice-only variant makes no claim about a glossary, in any wording.
2. The with-glossary variant is BYTE-IDENTICAL to what shipped before the split.
   It is the prompt behind every glossary in the reference library and behind
   every measurement quoted in the docs; a whitespace drift here would silently
   re-base all of them (and move the cached prefix).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.glossary import (
    FastGlossary,
    _build_style_system_prompt,
)

REPO = Path(__file__).resolve().parent.parent


def _empty() -> FastGlossary:
    return FastGlossary(names=[], terms=[], idiomatic_phrases=[])


def _populated() -> FastGlossary:
    return FastGlossary(
        names=["Corvian"],
        terms=[{"term": "atramen", "description": "a colour"}],
        idiomatic_phrases=[],
    )


# ── 1. The voice-only variant claims nothing that is not there ──────────────

def test_the_voice_only_prompt_never_mentions_a_glossary():
    p = _build_style_system_prompt(_empty(), "Swedish")
    assert "glossary" not in p.lower(), \
        "the voice-only prompt still refers to a glossary that is not sent"


def test_the_voice_only_prompt_does_not_forbid_duplicating_nothing():
    p = _build_style_system_prompt(_empty(), "Swedish")
    assert "Do NOT duplicate" not in p
    assert "handled\nseparately" not in p


def test_the_voice_only_prompt_points_the_character_ask_at_the_text():
    p = _build_style_system_prompt(_empty(), "Swedish")
    assert "sample text" in p, \
        "nothing tells the model where to find the character names"


def test_the_voice_only_prompt_still_asks_for_all_four_fields():
    """The empty-glossary branch must not quietly become a smaller ask — the
    four sections ARE the pass, and every downstream consumer expects them."""
    p = _build_style_system_prompt(_empty(), "Swedish")
    for section in ("VOICE PROFILE", "CHARACTER VOICES", "STYLE EXAMPLES",
                    "CULTURAL NOTES"):
        assert section in p, f"{section} dropped from the voice-only prompt"
    assert "Target language: Swedish" in p


# ── 2. The shipped variant did not move ─────────────────────────────────────

# A golden copy, rendered from `_SYSTEM_STYLE` as it stood before the split and
# checked in rather than read out of git — a hash-pinned baseline rots on the
# first rebase, and a shallow clone would skip the one assertion here that
# protects a shipping prompt.
_GOLDEN_WITH_GLOSSARY = '''\
You are a master literary translator. You have already received a glossary
of names, terms, and idiomatic phrases (provided below). Your task is to
characterise the author's voice and style for the translator's brief.

Focus on:
- VOICE PROFILE: tone, register, narrator_pov, humor_type (only if humor is
  central), sentence_rhythm, signature_devices (3-6), period_markers,
  pacing.
- CHARACTER VOICES: 3-8 most prominent speaking characters. Use names from
  the existing glossary. speech_traits (2-4 adjectives), register,
  signature_phrases, and gender ("masculine" / "feminine" / "nonbinary" /
  "unknown") for target-language grammatical agreement — infer from the text,
  use "unknown" only when genuinely ambiguous.
- STYLE EXAMPLES: 3-5 source passages with exemplary Swedish
  translations. Cover dialogue, description, humor/distinctive passages.
  Each entry: source_passage, exemplary_translation, why_this_works (1-2
  sentences), category ("dialogue" | "narration" | "humor" | "description").
- CULTURAL NOTES: period or culturally specific references the translator
  must handle consciously. Each: reference, category, handling_advice.

Do NOT duplicate names, terms, or idiomatic phrases — those are handled
separately. Return ONLY valid JSON.

Existing glossary (names + terms + idioms from Pass 1a):
{glossary_json}

Target language: Swedish
'''


def test_the_with_glossary_prompt_is_byte_identical_to_what_shipped():
    g = _populated()
    existing = json.dumps(g.model_dump(by_alias=True), ensure_ascii=False, indent=2)
    expected = _GOLDEN_WITH_GLOSSARY.replace("{glossary_json}", existing)
    assert _build_style_system_prompt(g, "Swedish") == expected, \
        ("the with-glossary prompt changed. Every glossary in the reference "
         "library and every measurement in docs/ was produced with the old one, "
         "and it sits inside the cached system prefix")


# ── 3. The branch reads content, not a flag ─────────────────────────────────

@pytest.mark.parametrize("kwargs", [
    {"names": ["Corvian"]},
    {"terms": [{"term": "atramen", "description": "a colour"}]},
    {"idiomatic_phrases": [{"phrase": "the Increate",
                            "suggested_translation": "Den Oskapade",
                            "frequency": "occasional",
                            "context": "the deity, throughout"}]},
])
def test_any_one_populated_list_selects_the_with_glossary_wording(kwargs):
    """`_upgrade_glossary_voice_style` also runs on the UPGRADE path, where a
    real glossary exists and only the voice is missing. Nothing passes a flag —
    the content has to answer, or that path silently gets the voice-only prompt
    and stops being told about names it was handed."""
    base = {"names": [], "terms": [], "idiomatic_phrases": []}
    g = FastGlossary(**{**base, **kwargs})
    p = _build_style_system_prompt(g, "Swedish")
    assert "You have already received a glossary" in p
    assert "Existing glossary (names + terms + idioms from Pass 1a):" in p


def test_the_prompt_body_exists_once():
    """One template with slots, not two prompts. Two copies of a prompt is how
    the TOC prompt ended up stating a third version of the names rule."""
    src = (REPO / "app/glossary.py").read_text(encoding="utf-8")
    assert src.count("- CHARACTER VOICES: 3-8 most prominent speaking") == 1, \
        "the style prompt body was duplicated instead of parameterised"
