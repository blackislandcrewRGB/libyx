"""E2E wiring test: polish_mode in _handle_start.

Verifies:
  - polish_mode="auto": translate runs with final=False, then polish runs,
    then exactly one status=complete from polish.
  - polish_mode="off": translate runs with final=True (default), polish never
    called, status=complete comes from translate.
  - Unknown polish_mode falls back to "off" (no polish).
  - With polish_mode="auto", translate never writes status=complete (channel
    stays open until polish finishes).

Run with: python3 -m pytest tests/test_e2e_polish_mode.py -v
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


def _setup_epub(tmp_path: Path, name: str = "test.epub") -> Path:
    p = tmp_path / name
    p.write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    )
    return p


def test_auto_mode_translate_then_polish(tmp_path, make_runner):
    """polish_mode='auto': translate(final=False) then polish, single complete."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_path = _setup_epub(tmp_path)
    book_root = tmp_path / "books" / "auto-pol"
    book_root.mkdir(parents=True)
    fake_paths = BookPaths(epub_id="auto-pol", root=book_root)

    call_order: list[str] = []
    translate_final_values: list[bool] = []

    async def fake_translate(runner, *, job_id, final=True, **kw):
        translate_final_values.append(final)
        call_order.append("translate")
        if final:
            await runner.set_state(job_id, status="complete", phase="done")
        else:
            await runner.set_state(
                job_id, status="running", phase="translate_done",
                phase_label="Translation complete — polishing…",
                output_path="/tmp/out.epub",
            )
        return {"status": "running", "output_path": "/tmp/out.epub"}

    async def fake_polish(runner, *, job_id, **kw):
        call_order.append("polish")
        await runner.set_state(
            job_id, status="complete", phase="done",
            phase_label="Polish ready",
            output_path="/tmp/out (Polished).epub",
        )

    async def _run():
        runner = make_runner()
        await runner.start()
        jobs: dict = {}
        payload = {
            "cmd": "start",
            "job_id": "auto-pol-job",
            "epub_path": str(epub_path),
            "target": "svenska",
            "model": "claude-haiku-4-5-20251001",
            "glossary_mode": "off",
            "polish_mode": "auto",
            "polish_intensity": "standard",
            "polish_custom_instructions": "",
        }
        with (
            patch("app.storage.new_book", return_value=fake_paths),
            patch("cli.sidecar._run_glossary_as_phase", new=AsyncMock()),
            patch("app.jobs.translate_book_job", side_effect=fake_translate),
            patch("cli.sidecar._run_polish_as_phase", side_effect=fake_polish),
        ):
            await sidecar_mod._handle_start(runner, jobs, payload)
            await jobs["auto-pol-job"]

    asyncio.run(_run())

    assert call_order == ["translate", "polish"], (
        "translate must run before polish when polish_mode='auto'"
    )
    assert translate_final_values == [False], (
        "translate must be called with final=False when polish follows"
    )


def test_off_mode_no_polish(tmp_path, make_runner):
    """polish_mode='off': translate runs with final=True, polish not called."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_path = _setup_epub(tmp_path)
    book_root = tmp_path / "books" / "off-pol"
    book_root.mkdir(parents=True)
    fake_paths = BookPaths(epub_id="off-pol", root=book_root)

    translate_final_values: list[bool] = []
    polish_calls: list = []

    async def fake_translate(runner, *, job_id, final=True, **kw):
        translate_final_values.append(final)
        await runner.set_state(job_id, status="complete", phase="done")
        return {"status": "complete", "output_path": "/tmp/out.epub"}

    async def fake_polish(*a, **kw):
        polish_calls.append((a, kw))

    async def _run():
        runner = make_runner()
        await runner.start()
        jobs: dict = {}
        payload = {
            "cmd": "start",
            "job_id": "off-pol-job",
            "epub_path": str(epub_path),
            "target": "svenska",
            "model": "claude-haiku-4-5-20251001",
            "glossary_mode": "off",
            "polish_mode": "off",
            "polish_intensity": "standard",
            "polish_custom_instructions": "",
        }
        with (
            patch("app.storage.new_book", return_value=fake_paths),
            patch("app.jobs.translate_book_job", side_effect=fake_translate),
            patch("cli.sidecar._run_polish_as_phase", side_effect=fake_polish),
        ):
            await sidecar_mod._handle_start(runner, jobs, payload)
            await jobs["off-pol-job"]

    asyncio.run(_run())

    assert polish_calls == [], "polish must not run when polish_mode='off'"
    assert translate_final_values == [True], (
        "translate must be called with final=True when no polish"
    )


def test_unknown_polish_mode_falls_back_to_off(tmp_path, make_runner):
    """Unknown polish_mode must not trigger polish."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_path = _setup_epub(tmp_path)
    book_root = tmp_path / "books" / "unk-pol"
    book_root.mkdir(parents=True)
    fake_paths = BookPaths(epub_id="unk-pol", root=book_root)

    polish_calls: list = []
    translate_final_values: list[bool] = []

    async def fake_translate(runner, *, job_id, final=True, **kw):
        translate_final_values.append(final)
        await runner.set_state(job_id, status="complete", phase="done")
        return {"status": "complete", "output_path": "/tmp/out.epub"}

    async def fake_polish(*a, **kw):
        polish_calls.append((a, kw))

    async def _run():
        runner = make_runner()
        await runner.start()
        jobs: dict = {}
        payload = {
            "cmd": "start",
            "job_id": "unk-pol-job",
            "epub_path": str(epub_path),
            "target": "svenska",
            "model": "claude-haiku-4-5-20251001",
            "glossary_mode": "off",
            "polish_mode": "turbo-ultra",  # unknown
            "polish_intensity": "standard",
            "polish_custom_instructions": "",
        }
        with (
            patch("app.storage.new_book", return_value=fake_paths),
            patch("app.jobs.translate_book_job", side_effect=fake_translate),
            patch("cli.sidecar._run_polish_as_phase", side_effect=fake_polish),
        ):
            await sidecar_mod._handle_start(runner, jobs, payload)
            await jobs["unk-pol-job"]

    asyncio.run(_run())

    assert polish_calls == [], "Unknown polish_mode must fall back to off"
    assert translate_final_values == [True], (
        "translate must be called with final=True when polish falls back to off"
    )


def test_auto_mode_translate_no_complete_until_polish(tmp_path, make_runner):
    """With polish_mode='auto', translate must not write status=complete."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_path = _setup_epub(tmp_path)
    book_root = tmp_path / "books" / "nc-pol"
    book_root.mkdir(parents=True)
    fake_paths = BookPaths(epub_id="nc-pol", root=book_root)

    complete_writes: list[dict] = []

    async def fake_translate(runner, *, job_id, final=True, **kw):
        if final:
            await runner.set_state(job_id, status="complete", phase="done")
        else:
            await runner.set_state(
                job_id, status="running", phase="translate_done",
                phase_label="Translation complete — polishing…",
                output_path="/tmp/out.epub",
            )
        return {"status": "running", "output_path": "/tmp/out.epub"}

    async def fake_polish(runner, *, job_id, **kw):
        await runner.set_state(
            job_id, status="complete", phase="done",
            phase_label="Polish ready",
            output_path="/tmp/out (Polished).epub",
        )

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
            "job_id": "nc-pol-job",
            "epub_path": str(epub_path),
            "target": "svenska",
            "model": "claude-haiku-4-5-20251001",
            "glossary_mode": "off",
            "polish_mode": "auto",
            "polish_intensity": "standard",
            "polish_custom_instructions": "",
        }
        with (
            patch("app.storage.new_book", return_value=fake_paths),
            patch("app.jobs.translate_book_job", side_effect=fake_translate),
            patch("cli.sidecar._run_polish_as_phase", side_effect=fake_polish),
        ):
            await sidecar_mod._handle_start(runner, jobs, payload)
            await jobs["nc-pol-job"]

    asyncio.run(_run())

    assert len(complete_writes) == 1, (
        f"Expected exactly one status=complete write, got {len(complete_writes)}"
    )
    assert complete_writes[0].get("phase_label") == "Polish ready", (
        "The sole complete write must come from polish, not translate"
    )
