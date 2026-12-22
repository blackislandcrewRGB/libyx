"""Tests for _run_polish_as_phase in cli/sidecar.py.

This helper must:
  - Call polish_book_job_source_aware when glossary exists.
  - Write exactly one status="complete" at the end.
  - Gracefully skip polish (write status="complete") when glossary is missing.
  - NOT write status="complete" from within the phase setup code —
    the complete event comes from polish_book_job_source_aware or the
    no-glossary guard, never both.

Run with: python3 -m pytest tests/test_sidecar_polish_phase.py -v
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


def _setup_epub(tmp_path: Path, epub_id: str = "polish-test") -> tuple[Path, Path]:
    from app.storage import WORK_DIR
    book_root = WORK_DIR / epub_id
    book_root.mkdir(parents=True, exist_ok=True)
    source = book_root / "source.epub"
    source.write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    )
    return book_root, source


def _write_dummy_glossary(book_root: Path) -> None:
    glossary = book_root / "glossary.json"
    glossary.write_text(
        json.dumps({
            "names": ["Anna"],
            "terms": [],
            "schema_version": "2.0",
            "extracted_by": {"names": "claude-haiku-4-5-20251001"},
        }),
        encoding="utf-8",
    )


def test_happy_path_polish_runs_and_writes_complete(tmp_path, make_runner):
    """glossary exists → polish runs, exactly one status=complete at end."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths, WORK_DIR

    epub_id = "ph-happy"
    book_root, source = _setup_epub(tmp_path, epub_id)
    _write_dummy_glossary(book_root)
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    translate_output = str(tmp_path / "out.epub")

    complete_writes: list[dict] = []

    async def fake_polish(runner, *, job_id, **kw):
        await runner.set_state(
            job_id, status="complete", phase="done",
            phase_label="Polish ready",
            output_path=str(tmp_path / "out (Polished).epub"),
        )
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

        with (
            patch("app.storage.book_paths", return_value=fake_paths),
            patch(
                "app.jobs.polish_book_job_source_aware",
                side_effect=fake_polish,
            ),
        ):
            await sidecar_mod._run_polish_as_phase(
                runner,
                job_id="ph-happy-job",
                epub_id=epub_id,
                target_language="svenska",
                model="claude-haiku-4-5-20251001",
                translate_output_path=translate_output,
            )

    asyncio.run(_run())

    assert len(complete_writes) == 1, (
        f"Expected exactly one status=complete write, got: {complete_writes}"
    )
    assert complete_writes[0]["phase_label"] == "Polish ready"


def test_no_glossary_still_polishes(tmp_path, make_runner):
    """glossary missing → polish RUNS; it is not a reason to skip.

    This test asserted the opposite until session 358, pinning the bug the
    user hit: a book translated with Auto-glossary off — a configuration the
    glossary help recommends for a memoir — came back marked complete with the
    UNPOLISHED file as its output. `_polish_prompt_glossary` returns None and
    the freeze list takes its no-glossary branch; nothing downstream needs the
    file."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_id = "ph-nogloss"
    book_root, _ = _setup_epub(tmp_path, epub_id)
    # deliberately do NOT write glossary
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    translate_output = str(tmp_path / "out.epub")

    polish_calls: list = []
    complete_writes: list[dict] = []

    async def fake_polish(*a, **kw):
        polish_calls.append((a, kw))

    async def _run():
        runner = make_runner()
        await runner.start()
        original = runner.set_state

        async def spy(job_id_, **kwargs):
            if kwargs.get("status") == "complete":
                complete_writes.append({"job_id": job_id_, **kwargs})
            return await original(job_id_, **kwargs)

        runner.set_state = spy

        with (
            patch("app.storage.book_paths", return_value=fake_paths),
            patch(
                "app.jobs.polish_book_job_source_aware",
                side_effect=fake_polish,
            ),
        ):
            await sidecar_mod._run_polish_as_phase(
                runner,
                job_id="ph-nogloss-job",
                epub_id=epub_id,
                target_language="svenska",
                model="claude-haiku-4-5-20251001",
                translate_output_path=translate_output,
            )

    asyncio.run(_run())

    assert len(polish_calls) == 1, (
        f"polish must run without a glossary, got calls: {polish_calls}"
    )
    # `fake_polish` writes no terminal state, so the phase itself must not
    # invent one — the real `polish_book_job_source_aware` owns that write
    # (the INVARIANT in `_run_polish_as_phase`'s docstring).
    assert complete_writes == [], (
        f"the phase must not short-circuit to complete, got: {complete_writes}"
    )


def test_complete_written_exactly_once(tmp_path, make_runner):
    """With glossary present, status=complete appears exactly once."""
    import cli.sidecar as sidecar_mod
    from app.storage import BookPaths

    epub_id = "ph-once"
    book_root, _ = _setup_epub(tmp_path, epub_id)
    _write_dummy_glossary(book_root)
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    translate_output = str(tmp_path / "out.epub")

    complete_writes: list[dict] = []

    async def fake_polish(runner, *, job_id, **kw):
        await runner.set_state(
            job_id, status="complete", phase="done",
            phase_label="Polish ready",
            output_path=str(tmp_path / "out (Polished).epub"),
        )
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

        with (
            patch("app.storage.book_paths", return_value=fake_paths),
            patch(
                "app.jobs.polish_book_job_source_aware",
                side_effect=fake_polish,
            ),
        ):
            await sidecar_mod._run_polish_as_phase(
                runner,
                job_id="ph-once-job",
                epub_id=epub_id,
                target_language="svenska",
                model="claude-haiku-4-5-20251001",
                translate_output_path=translate_output,
            )

    asyncio.run(_run())

    assert len(complete_writes) == 1, (
        f"status=complete must appear exactly once, got {len(complete_writes)}"
    )
