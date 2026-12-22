"""Tests for _run_glossary_as_phase in cli/sidecar.py.

This helper must:
  - Skip LLM work if a valid glossary already exists on disk (idempotency).
  - Run Pass 1a and persist a fast-only glossary on Pass 1a success.
  - Run Pass 1b and overwrite with the merged glossary on Pass 1b success.
  - Abort the translate (raise GlossaryPhaseError) on Pass 1a failure — the
    user asked for a glossary, so no silent no-glossary translate (D-209).
  - Degrade gracefully on Pass 1b failure (fast-only stays on disk).
  - NEVER write status="complete" to the job state — the only terminal
    write belongs to translate_book_job.

Run with: python3 -m pytest tests/test_sidecar_glossary_phase.py -v
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


_FAST_DATA = {
    "names": ["Anna", "Bertil"],
    "terms": [{"term": "samskara", "description": "imprint"}],
}

_MERGED_DATA = {
    "names": ["Anna", "Bertil"],
    "terms": [{"term": "samskara", "description": "imprint"}],
    "schema_version": "2.0",
    "extracted_by": {
        "names": "claude-haiku-4-5-20251001",
        "terms": "claude-haiku-4-5-20251001",
    },
}

_VOICE_PROFILE = {
    "tone": "formal",
    "register": "literary",
    "narrator_pov": "third-person omniscient",
    "sentence_rhythm": "measured",
}

# A COMPLETE glossary (voice_profile present) — idempotency skips everything.
_DISK_GLOSSARY = {
    "names": ["Anna", "Bertil"],
    "terms": [{"term": "samskara", "description": "imprint"}],
    "style_notes": ["formal"],
    "voice_profile": _VOICE_PROFILE,
    "schema_version": "2.0",
    "extracted_by": {"names": "fast", "terms": "fast"},
}

# A fast-only glossary (no voice_profile) — e.g. an earlier Pass 1b failed and
# degraded, or deep analysis was off. Eligible for the Pass 1b-only upgrade.
_DISK_GLOSSARY_VOICELESS = {
    "names": ["Anna", "Bertil"],
    "terms": [{"term": "samskara", "description": "imprint"}],
    "formality": "informal",
    "schema_version": "2.0",
    "extracted_by": {"names": "fast", "terms": "fast"},
}


def _setup_book(work_root: Path, epub_id: str, *, glossary_content: str | None) -> Path:
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Kapitel 1")])
    )
    if glossary_content is not None:
        (book_root / "glossary.json").write_text(glossary_content, encoding="utf-8")
    return book_root


# ── tests ─────────────────────────────────────────────────────────────────────


def test_happy_path_writes_merged_glossary(tmp_path, make_runner):
    """Pass 1a + Pass 1b both succeed — merged glossary.json written to disk."""
    from app.glossary import FastGlossary, Glossary, StyleAnalysis
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = "happy"
    book_root = _setup_book(tmp_path / "work", epub_id, glossary_content=None)
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    fast = FastGlossary.model_validate(_FAST_DATA)
    style = StyleAnalysis.model_validate({"voice_profile": _VOICE_PROFILE})
    merged = Glossary.model_validate(_MERGED_DATA)

    async def _run():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="hp-job", epub_id=epub_id,
            target_language="svenska",
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast", new_callable=AsyncMock, return_value=fast),
        patch("app.glossary.build_style_analysis_realtime", new_callable=AsyncMock, return_value=(style, 1)),
        patch("app.glossary.merge_glossaries", return_value=merged),
    ):
        asyncio.run(_run())

    assert (book_root / "glossary.json").exists()
    saved = json.loads((book_root / "glossary.json").read_text(encoding="utf-8"))
    assert saved["names"] == ["Anna", "Bertil"]


def test_cached_glossary_skips_llm(tmp_path, make_runner):
    """If a valid glossary is already on disk, no LLM calls are made."""
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = "cached"
    book_root = _setup_book(
        tmp_path / "work", epub_id,
        glossary_content=json.dumps(_DISK_GLOSSARY),
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    fast_calls: list = []
    style_calls: list = []

    async def fake_fast(*a, **kw):
        fast_calls.append((a, kw))
        raise AssertionError("Pass 1a should be skipped")

    async def fake_style(*a, **kw):
        style_calls.append((a, kw))
        raise AssertionError("Pass 1b should be skipped")

    async def _run():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="cached-job", epub_id=epub_id,
            target_language="svenska",
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast", side_effect=fake_fast),
        patch("app.glossary.build_style_analysis_realtime", side_effect=fake_style),
    ):
        asyncio.run(_run())

    assert fast_calls == [], "Pass 1a must be skipped when valid glossary exists"
    assert style_calls == [], "Pass 1b must be skipped when valid glossary exists"


# ── Pass 1b-only voice upgrade (voiceless glossary + deep analysis on) ────────
#
# Regression for the frozen-degradation gap (2026-07-02, The Academy of Life):
# a Pass 1b failure wrote a fast-only glossary, and the idempotency guard then
# skipped ALL glossary work on every later run of the same book — voice & style
# could never be retried without re-uploading the EPUB as a new book.


def test_voiceless_glossary_triggers_pass1b_upgrade(tmp_path, make_runner):
    """Existing glossary without voice_profile + deep analysis on → Pass 1b
    runs (Pass 1a does NOT) and the style fields merge into the existing
    glossary, preserving names/terms/formality edits."""
    from app.glossary import StyleAnalysis
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = "upgrade"
    book_root = _setup_book(
        tmp_path / "work", epub_id,
        glossary_content=json.dumps(_DISK_GLOSSARY_VOICELESS),
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    style = StyleAnalysis.model_validate({
        "voice_profile": _VOICE_PROFILE,
        "character_voices": [{
            "name": "Anna", "speech_traits": "clipped",
            "register": "informal", "gender": "feminine",
        }],
    })
    style_calls: list = []

    async def fake_style(samples_text, fast, model, target, **kw):
        style_calls.append((fast, model, target))
        return style, 1

    async def _run():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="up-job", epub_id=epub_id,
            target_language="svenska", style_model="claude-opus-4-8",
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast",
              side_effect=AssertionError("Pass 1a must be skipped on upgrade")),
        patch("app.glossary.build_style_analysis_realtime", side_effect=fake_style),
    ):
        asyncio.run(_run())

    assert len(style_calls) == 1, "Pass 1b upgrade must run exactly once"
    # Existing names/terms are reused as Pass 1b context, not re-extracted.
    assert style_calls[0][0].names == ["Anna", "Bertil"]

    saved = json.loads((book_root / "glossary.json").read_text(encoding="utf-8"))
    assert saved["voice_profile"]["tone"] == "formal"
    assert saved["character_voices"][0]["gender"] == "feminine"
    # User-set / Pass 1a fields survive untouched.
    assert saved["names"] == ["Anna", "Bertil"]
    assert saved["formality"] == "informal"
    assert saved["terms"] == [{"term": "samskara", "description": "imprint"}]
    # Provenance: style fields stamped with the style model, others kept.
    assert saved["extracted_by"]["voice_profile"] == "claude-opus-4-8"
    assert saved["extracted_by"]["names"] == "fast"


def test_voiceless_glossary_skipped_when_style_pass_off(tmp_path, make_runner):
    """Existing voiceless glossary + run_style_pass=False → everything skipped
    (the pre-upgrade idempotency behaviour)."""
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = "novoice-off"
    book_root = _setup_book(
        tmp_path / "work", epub_id,
        glossary_content=json.dumps(_DISK_GLOSSARY_VOICELESS),
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="off-job", epub_id=epub_id,
            target_language="svenska", run_style_pass=False,
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast",
              side_effect=AssertionError("Pass 1a must be skipped")),
        patch("app.glossary.build_style_analysis_realtime",
              side_effect=AssertionError("Pass 1b must be skipped")),
    ):
        asyncio.run(_run())

    saved = json.loads((book_root / "glossary.json").read_text(encoding="utf-8"))
    assert "voice_profile" not in saved or not saved["voice_profile"]


def test_upgrade_pass1b_failure_keeps_existing_glossary(tmp_path, make_runner):
    """A failed upgrade attempt leaves the existing glossary byte-identical."""
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = "upgrade-fail"
    original_content = json.dumps(_DISK_GLOSSARY_VOICELESS)
    book_root = _setup_book(
        tmp_path / "work", epub_id, glossary_content=original_content,
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="upfail-job", epub_id=epub_id,
            target_language="svenska",
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast",
              side_effect=AssertionError("Pass 1a must be skipped on upgrade")),
        patch("app.glossary.build_style_analysis_realtime",
              side_effect=RuntimeError("style API error")),
    ):
        asyncio.run(_run())  # must not raise

    assert (book_root / "glossary.json").read_text(encoding="utf-8") == original_content


def test_pass1a_failure_aborts_translate(tmp_path, make_runner):
    """D-209: Pass 1a failure → raise GlossaryPhaseError (aborting the whole
    translate), no glossary.json on disk. The user asked for a glossary; we
    don't silently translate the entire book without one."""
    from app.jobs import GlossaryPhaseError
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = "fail1a"
    book_root = _setup_book(tmp_path / "work", epub_id, glossary_content=None)
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="fail1a-job", epub_id=epub_id,
            target_language="svenska",
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast", side_effect=RuntimeError("LLM timeout")),
        pytest.raises(GlossaryPhaseError),
    ):
        asyncio.run(_run())

    assert not (book_root / "glossary.json").exists(), (
        "No glossary.json should be written when Pass 1a fails"
    )


def test_pass1b_failure_fast_only_stays(tmp_path, make_runner):
    """Pass 1b failure → fast-only glossary stays on disk, function returns without raising."""
    from app.glossary import FastGlossary
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = "fail1b"
    book_root = _setup_book(tmp_path / "work", epub_id, glossary_content=None)
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    fast = FastGlossary.model_validate(_FAST_DATA)

    async def _run():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="fail1b-job", epub_id=epub_id,
            target_language="svenska",
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast", new_callable=AsyncMock, return_value=fast),
        patch("app.glossary.build_style_analysis_realtime", side_effect=RuntimeError("style API error")),
    ):
        asyncio.run(_run())  # must not raise

    assert (book_root / "glossary.json").exists(), (
        "Fast-only glossary must survive a Pass 1b failure"
    )
    saved = json.loads((book_root / "glossary.json").read_text(encoding="utf-8"))
    assert saved["names"] == ["Anna", "Bertil"]


def test_pass1b_failure_preserves_name_renderings(tmp_path, make_runner):
    """N2 — a Pass 1b failure must not drop the name_renderings extracted in
    Pass 1a. Regression for the fast-only fallback that originally omitted the
    field (it copied names/terms/idioms but not name_renderings)."""
    from app.glossary import FastGlossary
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = "nr1b"
    book_root = _setup_book(tmp_path / "work", epub_id, glossary_content=None)
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    fast = FastGlossary.model_validate({
        **_FAST_DATA,
        "name_renderings": [{"source": "Anna", "target_rendering": "Анна"}],
    })

    async def _run():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="nr1b-job", epub_id=epub_id,
            target_language="Russian",
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast", new_callable=AsyncMock, return_value=fast),
        patch("app.glossary.build_style_analysis_realtime",
              side_effect=RuntimeError("style API error")),
    ):
        asyncio.run(_run())

    saved = json.loads((book_root / "glossary.json").read_text(encoding="utf-8"))
    assert saved["name_renderings"][0]["target_rendering"] == "Анна", (
        "name_renderings extracted in Pass 1a must survive a Pass 1b failure"
    )


def test_no_complete_status_written(tmp_path, make_runner):
    """_run_glossary_as_phase must never write status='complete' to the runner.

    The Rust subscribe_progress channel closes on terminal status — writing
    complete here would cut the channel before translate_book_job even starts.
    """
    from app.glossary import FastGlossary, Glossary, StyleAnalysis
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = "invariant"
    book_root = _setup_book(tmp_path / "work", epub_id, glossary_content=None)
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    fast = FastGlossary.model_validate(_FAST_DATA)
    style = StyleAnalysis.model_validate({"voice_profile": _VOICE_PROFILE})
    merged = Glossary.model_validate(_MERGED_DATA)

    complete_writes: list[dict] = []

    async def _run():
        await runner.start()
        original_set_state = runner.set_state

        async def spy(job_id_, **kwargs):
            if kwargs.get("status") == "complete":
                complete_writes.append({"job_id": job_id_, **kwargs})
            return await original_set_state(job_id_, **kwargs)

        runner.set_state = spy
        await _run_glossary_as_phase(
            runner, job_id="inv-job", epub_id=epub_id,
            target_language="svenska",
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast", new_callable=AsyncMock, return_value=fast),
        patch("app.glossary.build_style_analysis_realtime", new_callable=AsyncMock, return_value=(style, 1)),
        patch("app.glossary.merge_glossaries", return_value=merged),
    ):
        asyncio.run(_run())

    assert complete_writes == [], (
        "_run_glossary_as_phase must never write status='complete'; "
        "the only terminal write belongs to translate_book_job"
    )


@pytest.mark.parametrize("asked,expected", [(True, True), (False, False), (None, False)])
def test_deep_terms_reaches_pass1a(tmp_path, make_runner, asked, expected):
    """The user's Deep terms choice has to survive the phase helper.

    Asserted on the REAL helper rather than by reading the source: this is the
    hop where a forwarded option is easiest to drop, and dropping it costs
    nothing visible — the run succeeds and the glossary is quietly smaller.

    `None` is the third row on purpose. It is what every caller sent before this
    option existed, and the term pass is the one step billed per chapter, so the
    default has to be off rather than merely unspecified.
    """
    from app.glossary import FastGlossary, Glossary, StyleAnalysis
    from app.storage import BookPaths
    from cli.sidecar import _run_glossary_as_phase

    epub_id = f"deepterms-{asked}"
    book_root = _setup_book(tmp_path / "work", epub_id, glossary_content=None)
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    fast = FastGlossary.model_validate(_FAST_DATA)
    style = StyleAnalysis.model_validate({"voice_profile": _VOICE_PROFILE})
    merged = Glossary.model_validate(_MERGED_DATA)
    pass1a = AsyncMock(return_value=fast)

    kwargs = {} if asked is None else {"deep_terms": asked}

    async def _run():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="dt-job", epub_id=epub_id,
            target_language="svenska", **kwargs,
        )

    with (
        patch("app.storage.book_paths", return_value=fake_paths),
        patch("app.glossary.build_glossary_fast", pass1a),
        patch("app.glossary.build_style_analysis_realtime", new_callable=AsyncMock, return_value=(style, 1)),
        patch("app.glossary.merge_glossaries", return_value=merged),
    ):
        asyncio.run(_run())

    pass1a.assert_awaited_once()
    assert pass1a.await_args.kwargs["deep_terms"] is expected
