"""Tests for app.prompt_record — the "Show the prompt" transparency artifact.

Guards that the recorded batch translate prompt is byte-faithful to what the
submit path builds, that the voice/custom flags mirror _build_system_prompt's
override rule, and that the writer is genuinely best-effort (never raises).
"""

from __future__ import annotations

import json
from pathlib import Path

from app.storage import BookPaths
from app.prompt_record import (
    clear_polish_prompt_record,
    clear_translate_prompt_record,
    write_batch_translate_prompt_record,
    write_polish_prompt_record,
    write_realtime_translate_prompt_record,
)


_GLOSSARY = {
    "names": ["Aelith", "Vorn", "the Hollow King"],
    "terms": [
        {
            "term": "skybind",
            "description": "a coined magic verb",
            "suggested_translation": "himmelsbinda",
        }
    ],
    "voice_profile": {"tone": "lyrical, archaic", "register": "formal"},
}


def _record(tmp_path: Path, glossary, custom: str = "") -> dict:
    paths = BookPaths(epub_id="t", root=tmp_path)
    write_batch_translate_prompt_record(
        paths,
        job_id="job-1",
        provider="anthropic",
        model="claude-x",
        target_language="Swedish",
        glossary=glossary,
        custom_instructions=custom,
    )
    return json.loads(paths.translate_prompt.read_text(encoding="utf-8"))


def test_glossary_and_voice_no_custom(tmp_path: Path):
    rec = _record(tmp_path, _GLOSSARY, custom="")
    assert rec["mode"] == "batch"
    assert rec["job_id"] == "job-1"          # stamped for staleness guard
    assert rec["provider"] == "anthropic"
    assert rec["model"] == "claude-x"
    assert rec["target_language"] == "Swedish"
    # Voice profile reaches the model; custom does not override it.
    assert rec["voice_profile_included"] is True
    assert rec["custom_instructions_included"] is False
    assert rec["voice_overridden_by_custom"] is False
    sp = rec["system_prompt"]
    assert "professional literary translator" in sp
    assert "Aelith" in sp            # names rendered
    assert "skybind" in sp           # terms rendered
    assert "Swedish" in rec["user_prompt_template"]


def test_custom_instructions_override_voice(tmp_path: Path):
    rec = _record(tmp_path, _GLOSSARY, custom="Keep all dialogue in present tense.")
    # Custom instructions strip the AI voice profile (mirrors _build_system_prompt).
    assert rec["voice_profile_included"] is False
    assert rec["custom_instructions_included"] is True
    assert rec["voice_overridden_by_custom"] is True
    assert "present tense" in rec["system_prompt"]


def test_no_glossary_no_custom_still_valid(tmp_path: Path):
    rec = _record(tmp_path, None, custom="")
    assert rec["voice_profile_included"] is False
    assert rec["custom_instructions_included"] is False
    assert rec["voice_overridden_by_custom"] is False
    # Base rules are always present even with nothing to inject.
    assert "ABSOLUTE OUTPUT RULES" in rec["system_prompt"]


def test_glossary_without_voice_profile(tmp_path: Path):
    g = {"names": ["Vorn"], "terms": []}
    rec = _record(tmp_path, g, custom="")
    assert rec["voice_profile_included"] is False
    assert rec["voice_overridden_by_custom"] is False
    assert "Vorn" in rec["system_prompt"]


def test_realtime_record_uses_realtime_builder(tmp_path: Path):
    paths = BookPaths(epub_id="t", root=tmp_path)
    write_realtime_translate_prompt_record(
        paths, job_id="job-rt", model="claude-x",
        target_language="Swedish", glossary=_GLOSSARY, custom_instructions="",
    )
    rec = json.loads(paths.translate_prompt.read_text(encoding="utf-8"))
    assert rec["mode"] == "realtime"
    assert rec["job_id"] == "job-rt"
    assert rec["provider"] is None
    # Same honest flags as batch (both builders strip voice on custom).
    assert rec["voice_profile_included"] is True
    sp = rec["system_prompt"]
    assert "Aelith" in sp                 # glossary still rendered
    assert "blocks" in rec["user_prompt_template"]   # realtime JSON-blocks shape
    # No per-chapter continuity in the recorded steering prompt.
    assert "Previous chapter" not in sp


def test_realtime_custom_overrides_voice(tmp_path: Path):
    paths = BookPaths(epub_id="t", root=tmp_path)
    write_realtime_translate_prompt_record(
        paths, job_id="job-rt", model="claude-x", target_language="Swedish",
        glossary=_GLOSSARY, custom_instructions="Use formal address throughout.",
    )
    rec = json.loads(paths.translate_prompt.read_text(encoding="utf-8"))
    assert rec["voice_profile_included"] is False
    assert rec["voice_overridden_by_custom"] is True
    assert "formal address" in rec["system_prompt"]


def test_clear_removes_stale_record(tmp_path: Path):
    # A new run must not surface the previous run's prompt during prep.
    paths = BookPaths(epub_id="t", root=tmp_path)
    write_batch_translate_prompt_record(
        paths, job_id="job-1", provider="anthropic", model="m",
        target_language="Swedish", glossary=_GLOSSARY, custom_instructions="",
    )
    assert paths.translate_prompt.exists()
    clear_translate_prompt_record(paths)
    assert not paths.translate_prompt.exists()


def test_clear_is_noop_when_absent(tmp_path: Path):
    paths = BookPaths(epub_id="t", root=tmp_path)
    clear_translate_prompt_record(paths)  # must not raise when nothing to clear
    assert not paths.translate_prompt.exists()


def test_writer_is_best_effort_on_unwritable_root(tmp_path: Path):
    # Root is an existing *file*, so the artifact dir can't be created and the
    # write fails — the helper must swallow it, never raising into submit.
    root_file = tmp_path / "root_is_a_file"
    root_file.write_text("x")
    bad = BookPaths(epub_id="t", root=root_file)
    write_batch_translate_prompt_record(
        bad,
        job_id="job-1",
        provider="anthropic",
        model="claude-x",
        target_language="Swedish",
        glossary=_GLOSSARY,
        custom_instructions="",
    )  # no exception == best-effort guarantee holds


# ── Polish prompt record ────────────────────────────────────────────────────


def _polish_record(
    tmp_path: Path,
    glossary,
    *,
    mode: str = "batch",
    provider: str | None = "anthropic",
    intensity: str = "standard",
    custom: str = "",
) -> dict:
    paths = BookPaths(epub_id="t", root=tmp_path)
    write_polish_prompt_record(
        paths,
        job_id="job-p",
        mode=mode,
        provider=provider,
        model="claude-x",
        target_language="Swedish",
        intensity=intensity,
        glossary=glossary,
        custom_instructions=custom,
    )
    return json.loads(paths.polish_prompt.read_text(encoding="utf-8"))


def test_polish_batch_record_shape(tmp_path: Path):
    rec = _polish_record(tmp_path, _GLOSSARY, mode="batch", provider="anthropic")
    assert rec["mode"] == "batch"
    assert rec["job_id"] == "job-p"
    assert rec["provider"] == "anthropic"
    assert rec["model"] == "claude-x"
    assert rec["target_language"] == "Swedish"
    assert rec["intensity"] == "standard"          # polish-only field
    assert rec["voice_profile_included"] is True
    assert rec["custom_instructions_included"] is False
    sp = rec["system_prompt"]
    assert "elite literary editor" in sp           # polish builder, not translate
    assert "REMOVE TRANSLATIONESE" in sp
    assert "blocks" in rec["user_prompt_template"]  # JSON-blocks user message


def test_polish_realtime_record_shape(tmp_path: Path):
    rec = _polish_record(tmp_path, _GLOSSARY, mode="realtime", provider=None)
    assert rec["mode"] == "realtime"
    assert rec["provider"] is None
    assert "elite literary editor" in rec["system_prompt"]


def test_polish_custom_does_not_strip_voice(tmp_path: Path):
    # KEY difference from translate: polish LAYERS custom instructions on top of
    # the voice profile (custom takes priority but the voice block stays), so
    # voice_profile_included must remain True and nothing is "overridden".
    rec = _polish_record(
        tmp_path, _GLOSSARY, custom="Prefer short sentences throughout.",
    )
    assert rec["voice_profile_included"] is True
    assert rec["custom_instructions_included"] is True
    assert rec["voice_overridden_by_custom"] is False
    assert "short sentences" in rec["system_prompt"]
    assert "ADDITIONAL USER INSTRUCTIONS" in rec["system_prompt"]


def test_polish_intensity_reflected_in_prompt(tmp_path: Path):
    rec = _polish_record(tmp_path, _GLOSSARY, intensity="strong")
    assert rec["intensity"] == "strong"
    assert "Thorough editing" in rec["system_prompt"]   # strong-intensity text


def test_polish_no_glossary_still_valid(tmp_path: Path):
    rec = _polish_record(tmp_path, None)
    assert rec["voice_profile_included"] is False
    assert rec["voice_overridden_by_custom"] is False
    assert "REMOVE TRANSLATIONESE" in rec["system_prompt"]


def test_polish_clear_removes_stale_record(tmp_path: Path):
    paths = BookPaths(epub_id="t", root=tmp_path)
    write_polish_prompt_record(
        paths, job_id="job-p", mode="batch", provider="anthropic", model="m",
        target_language="Swedish", intensity="standard", glossary=_GLOSSARY,
    )
    assert paths.polish_prompt.exists()
    clear_polish_prompt_record(paths)
    assert not paths.polish_prompt.exists()


def test_polish_clear_is_noop_when_absent(tmp_path: Path):
    paths = BookPaths(epub_id="t", root=tmp_path)
    clear_polish_prompt_record(paths)  # must not raise when nothing to clear
    assert not paths.polish_prompt.exists()


def test_polish_writer_is_best_effort_on_unwritable_root(tmp_path: Path):
    root_file = tmp_path / "root_is_a_file"
    root_file.write_text("x")
    bad = BookPaths(epub_id="t", root=root_file)
    write_polish_prompt_record(
        bad, job_id="job-p", mode="batch", provider="anthropic", model="claude-x",
        target_language="Swedish", intensity="standard", glossary=_GLOSSARY,
    )  # no exception == best-effort guarantee holds
