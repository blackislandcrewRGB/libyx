"""E2E wiring test: glossary_mode="auto" in _handle_start.

Verifies that the Rust→Python wiring is complete end-to-end:
  - glossary_mode="auto" triggers _run_glossary_as_phase before translate
  - glossary_mode="off" skips the phase (translate called directly)
  - unknown values are ignored with a warning (fall back to off)
  - no status="complete" is written between the glossary phase and
    the terminal write at the end of translate_book_job

These tests mock the LLM-facing functions and focus on call order and
state correctness — not on LLM output quality.

Run with: python3 -m pytest tests/test_e2e_glossary_mode.py -v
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


_VALID_GLOSSARY = {
    "names": ["Anna", "Bertil"],
    "terms": [{"term": "samskara", "description": "imprint"}],
    "schema_version": "2.0",
    "extracted_by": {"names": "fast", "terms": "fast"},
}


def _setup_epub(tmp_path: Path, name: str = "test.epub") -> Path:
    p = tmp_path / name
    p.write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Kapitel 1")])
    )
    return p


def test_auto_mode_calls_glossary_phase_before_translate(tmp_path, make_runner):
    """glossary_mode='auto' must invoke _run_glossary_as_phase then translate_book_job."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_path = _setup_epub(tmp_path)
    book_root = tmp_path / "books" / "test-book"
    book_root.mkdir(parents=True)
    fake_paths = BookPaths(epub_id="test-book", root=book_root)

    call_order: list[str] = []

    async def fake_glossary_phase(runner, *, job_id, epub_id, target_language, **kw):
        call_order.append("glossary")

    async def fake_translate(runner, *, job_id, epub_id, target_language, **kw):
        call_order.append("translate")
        await runner.set_state(job_id, status="complete", phase="done")
        return {"status": "complete"}

    async def _run():
        runner = make_runner()
        await runner.start()
        jobs: dict = {}
        payload = {
            "cmd": "start",
            "job_id": "auto-job",
            "epub_path": str(epub_path),
            "target": "svenska",
            "model": "claude-haiku-4-5-20251001",
            "glossary_mode": "auto",
        }
        with (
            patch("app.storage.new_book", return_value=fake_paths),
            patch("cli.sidecar._run_glossary_as_phase", side_effect=fake_glossary_phase),
            patch("app.jobs.translate_book_job", side_effect=fake_translate),
        ):
            await sidecar_mod._handle_start(runner, jobs, payload)
            await jobs["auto-job"]

    asyncio.run(_run())

    assert call_order == ["glossary", "translate"], (
        "glossary phase must run before translate when glossary_mode='auto'"
    )


def test_off_mode_skips_glossary_phase(tmp_path, make_runner):
    """glossary_mode='off' must skip _run_glossary_as_phase entirely."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_path = _setup_epub(tmp_path)
    book_root = tmp_path / "books" / "off-book"
    book_root.mkdir(parents=True)
    fake_paths = BookPaths(epub_id="off-book", root=book_root)

    glossary_calls: list = []

    async def fake_glossary_phase(*a, **kw):
        glossary_calls.append((a, kw))
        raise AssertionError("Glossary phase must not run when mode='off'")

    async def fake_translate(runner, *, job_id, **kw):
        await runner.set_state(job_id, status="complete", phase="done")
        return {"status": "complete"}

    async def _run():
        runner = make_runner()
        await runner.start()
        jobs: dict = {}
        payload = {
            "cmd": "start",
            "job_id": "off-job",
            "epub_path": str(epub_path),
            "target": "svenska",
            "model": "claude-haiku-4-5-20251001",
            "glossary_mode": "off",
        }
        with (
            patch("app.storage.new_book", return_value=fake_paths),
            patch("cli.sidecar._run_glossary_as_phase", side_effect=fake_glossary_phase),
            patch("app.jobs.translate_book_job", side_effect=fake_translate),
        ):
            await sidecar_mod._handle_start(runner, jobs, payload)
            await jobs["off-job"]

    asyncio.run(_run())
    assert glossary_calls == []


def test_unknown_mode_falls_back_to_off(tmp_path, make_runner):
    """An unrecognised glossary_mode must not trigger the glossary phase."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_path = _setup_epub(tmp_path)
    book_root = tmp_path / "books" / "unk-book"
    book_root.mkdir(parents=True)
    fake_paths = BookPaths(epub_id="unk-book", root=book_root)

    glossary_calls: list = []

    async def fake_glossary_phase(*a, **kw):
        glossary_calls.append((a, kw))

    async def fake_translate(runner, *, job_id, **kw):
        await runner.set_state(job_id, status="complete", phase="done")
        return {"status": "complete"}

    async def _run():
        runner = make_runner()
        await runner.start()
        jobs: dict = {}
        payload = {
            "cmd": "start",
            "job_id": "unk-job",
            "epub_path": str(epub_path),
            "target": "svenska",
            "model": "claude-haiku-4-5-20251001",
            "glossary_mode": "turbo-ultra",  # unknown
        }
        with (
            patch("app.storage.new_book", return_value=fake_paths),
            patch("cli.sidecar._run_glossary_as_phase", side_effect=fake_glossary_phase),
            patch("app.jobs.translate_book_job", side_effect=fake_translate),
        ):
            await sidecar_mod._handle_start(runner, jobs, payload)
            await jobs["unk-job"]

    asyncio.run(_run())
    assert glossary_calls == [], "Unknown glossary_mode must fall back to off"


def test_auto_mode_no_complete_written_during_glossary(tmp_path, make_runner):
    """With glossary_mode='auto', status='complete' must not appear until
    translate_book_job writes it — the channel stays open across both phases."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_path = _setup_epub(tmp_path)
    book_root = tmp_path / "books" / "nc-book"
    book_root.mkdir(parents=True)
    fake_paths = BookPaths(epub_id="nc-book", root=book_root)

    complete_writes: list[dict] = []

    async def fake_glossary_phase(runner, *, job_id, **kw):
        # Simulate some state writes that the real glossary phase makes
        await runner.set_state(job_id, phase="glossary_fast",
                               phase_label="Extracting names and terms…")
        await runner.set_state(job_id, phase="glossary_style",
                               phase_label="Analyzing voice and style…")

    async def fake_translate(runner, *, job_id, **kw):
        await runner.set_state(job_id, status="complete", phase="done")
        return {"status": "complete"}

    async def _run():
        runner = make_runner()
        await runner.start()
        original = runner.set_state

        async def spy(job_id_, **kwargs):
            if kwargs.get("status") == "complete":
                complete_writes.append({"job_id": job_id_, **kwargs})
            return await original(job_id_, **kwargs)

        runner.set_state = spy
        jobs: dict = {}
        payload = {
            "cmd": "start",
            "job_id": "nc-job",
            "epub_path": str(epub_path),
            "target": "svenska",
            "model": "claude-haiku-4-5-20251001",
            "glossary_mode": "auto",
        }
        with (
            patch("app.storage.new_book", return_value=fake_paths),
            patch("cli.sidecar._run_glossary_as_phase", side_effect=fake_glossary_phase),
            patch("app.jobs.translate_book_job", side_effect=fake_translate),
        ):
            await sidecar_mod._handle_start(runner, jobs, payload)
            await jobs["nc-job"]

    asyncio.run(_run())

    # The only complete write must come from translate_book_job (our fake_translate).
    assert len(complete_writes) == 1, (
        f"Expected exactly one status='complete' write, got {len(complete_writes)}"
    )
    # And it must not come from the glossary phase.
    assert complete_writes[0]["phase"] == "done"
