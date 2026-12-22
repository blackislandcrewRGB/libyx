"""`speech_traits` accepts the list the prompt asks for.

WHY THIS FIELD AND NO OTHER

`_build_style_system_prompt` says "speech_traits in 2-4 adjectives". Every other
plural in the voice schema is already a `list[str]` — `signature_phrases`,
`signature_devices`, `period_markers` — so a model that answers with a JSON
array is following both the wording and the surrounding pattern. `speech_traits`
is the single leaf in `StyleAnalysis` where doing that used to be a validation
error.

WHAT IT COST BEFORE THE COERCION

Measured on a live chain (*Do Machines Dream of Electric Herds*, EN->SV,
`mistral-large-latest`, epub `aef60b84b7fd`, 2026-08-08). Pass 1b came back
COMPLETE — voice profile, eight character voices, style examples, cultural
notes — and all eight validation errors were this one field. Realtime survives
it by paying for a self-correction retry; a batch cannot retry, so the whole
voice pass was billed and thrown away. D-322 measured that pass at 62-85% of the
glossary bill on the default chain, so this is the most expensive single answer
in the run.

The permissive fallback would NOT have saved it either: `StyleAnalysisPermissive`
reuses `CharacterVoice` unchanged, so it fails on exactly the same field.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from app.glossary import CharacterVoice, StyleAnalysis, StyleAnalysisPermissive


def _voice(traits):
    return {"name": "Rick Deckard", "speech_traits": traits,
            "register": "neutral"}


def test_the_measured_payload_now_validates():
    """The exact shape the live run produced."""
    v = CharacterVoice.model_validate(
        _voice(["cynical", "weary", "introspective", "morally conflicted"]))
    assert v.speech_traits == \
        "cynical, weary, introspective, morally conflicted"


def test_a_plain_string_is_untouched():
    """Every glossary on disk carries a string here; the coercion must be a
    no-op for them, or 71 books would start re-normalising on read."""
    v = CharacterVoice.model_validate(_voice("clipped, formal"))
    assert v.speech_traits == "clipped, formal"


def test_blanks_and_nones_are_dropped_not_stringified():
    """`str(None)` is the truthy word "None", which would land in a
    user-visible voice description as if the model had written it."""
    v = CharacterVoice.model_validate(_voice(["warm", "", None, "  ", "dry"]))
    assert v.speech_traits == "warm, dry"


def test_a_non_string_element_does_not_fail_the_whole_voice():
    """One odd element is not worth losing a character for."""
    v = CharacterVoice.model_validate(_voice(["warm", 3]))
    assert v.speech_traits == "warm, 3"


def test_an_empty_list_is_an_empty_string_not_an_error():
    assert CharacterVoice.model_validate(_voice([])).speech_traits == ""


def test_a_tuple_works_too():
    assert CharacterVoice.model_validate(
        _voice(("a", "b"))).speech_traits == "a, b"


def test_a_dict_still_fails():
    """The coercion is for the shape the prompt invites, not a general
    "make anything fit". A mapping here means the model answered a different
    question, and that should surface rather than be flattened."""
    with pytest.raises(ValidationError):
        CharacterVoice.model_validate(_voice({"a": 1}))


def test_the_wire_schema_is_unchanged():
    """`mode="before"` must not alter `model_json_schema()`.

    The schema goes to every provider on every Pass 1b request, and this repo
    pins prompts by hash precisely because a silent change to what the model
    reads invalidates every measurement taken against it. A declared type that
    moved from `string` to `anyOf` would be exactly that.
    """
    prop = (StyleAnalysis.model_json_schema()["$defs"]["CharacterVoice"]
            ["properties"]["speech_traits"])
    assert prop == {"title": "Speech Traits", "type": "string"}
    assert "anyOf" not in json.dumps(prop)


def test_the_whole_style_analysis_survives_a_list_valued_voice():
    """End to end through the type the collector actually validates against."""
    payload = {
        "voice_profile": {
            "tone": "noir", "register": "neutral", "narrator_pov": "third",
            "sentence_rhythm": "clipped",
        },
        "character_voices": [
            _voice(["cynical", "weary"]),
            _voice("already a string"),
        ],
    }
    style = StyleAnalysis.model_validate(payload)
    assert [c.speech_traits for c in style.character_voices] == \
        ["cynical, weary", "already a string"]


def test_the_permissive_fallback_gets_it_too():
    """It reuses `CharacterVoice`, so before this coercion it failed on the
    same field — which is why the batch path had no local recovery at all."""
    style = StyleAnalysisPermissive.model_validate(
        {"character_voices": [_voice(["a", "b"])]})
    assert style.character_voices[0].speech_traits == "a, b"


def test_the_coercion_is_logged(caplog):
    """`_log_answer_normalisation` exists because pydantic silently repairing a
    shape hides answer drift. A repair that left no trace would be the same
    problem in a new place."""
    import logging

    with caplog.at_level(logging.INFO, logger="app.glossary"):
        CharacterVoice.model_validate(_voice(["cynical", "weary"]))
    assert any("speech_traits arrived as a 2-item list" in r.getMessage()
               for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.glossary"):
        CharacterVoice.model_validate(_voice("already a string"))
    assert not any("speech_traits" in r.getMessage() for r in caplog.records), \
        "the no-op path must stay silent, or every book read logs 8 lines"


def test_the_schema_hash_is_stable():
    """A tripwire rather than a value assertion: if this changes, every
    measurement taken against the Pass 1b prompt+schema pair needs re-reading,
    and the change should be deliberate."""
    digest = hashlib.sha256(
        json.dumps(StyleAnalysis.model_json_schema(), sort_keys=True)
        .encode("utf-8")).hexdigest()[:16]
    assert digest == "002b07730fdc49e1", (
        "StyleAnalysis's wire schema moved — see the docstring on "
        "CharacterVoice._join_trait_list")
