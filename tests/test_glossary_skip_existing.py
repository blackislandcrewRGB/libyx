"""Tests for Fix C step 3 — the glossary jobs must skip the LLM call
when a valid glossary already exists on disk.

Origin: Fix C investigation §3.1. Without this skip, every arq retry
of generate_glossary_job pays the full glossary-pass cost again
(€0.5–€2 with Opus on Pass 1b). The skip activates iff the on-disk
file parses as JSON AND validates against the canonical Glossary
schema; otherwise the LLM call runs and the corrupt file is overwritten.

Run with: python3 -m pytest tests/test_glossary_skip_existing.py -v
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


_VALID_GLOSSARY = {
    "names": ["Anna", "Bertil"],
    "terms": [
        {"term": "samskara", "description": "imprint"},
    ],
    "style_notes": ["formal third person"],
    "schema_version": "2.0",
    "extracted_by": {"names": "fast", "terms": "fast"},
}



def _setup_book(work_root: Path, epub_id: str, *, glossary_content: str | None) -> Path:
    """Build a minimal book directory; optionally pre-populate glossary.json
    with arbitrary content (caller controls validity)."""
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([
            ("bodymatter", "html/ch1.xhtml", "Kapitel 1"),
        ]),
    )
    if glossary_content is not None:
        (book_root / "glossary.json").write_text(
            glossary_content, encoding="utf-8",
        )
    return book_root


# ── _existing_valid_glossary unit tests ─────────────────────────────────


def test_existing_valid_glossary_returns_dict_for_valid_file(
    tmp_path: Path,
) -> None:
    from app.storage import existing_valid_glossary
    from app.storage import BookPaths

    book_root = _setup_book(
        tmp_path, "valid",
        glossary_content=json.dumps(_VALID_GLOSSARY),
    )
    paths = BookPaths(epub_id="valid", root=book_root)
    result = existing_valid_glossary(paths)
    assert result is not None
    assert result["names"] == ["Anna", "Bertil"]


def test_existing_valid_glossary_returns_none_when_missing(
    tmp_path: Path,
) -> None:
    from app.storage import existing_valid_glossary
    from app.storage import BookPaths

    book_root = _setup_book(tmp_path, "missing", glossary_content=None)
    paths = BookPaths(epub_id="missing", root=book_root)
    assert existing_valid_glossary(paths) is None


def test_existing_valid_glossary_returns_none_for_malformed_json(
    tmp_path: Path,
) -> None:
    from app.storage import existing_valid_glossary
    from app.storage import BookPaths

    book_root = _setup_book(
        tmp_path, "malformed",
        glossary_content='{"names": ["A", "B"',  # truncated JSON
    )
    paths = BookPaths(epub_id="malformed", root=book_root)
    assert existing_valid_glossary(paths) is None


def test_existing_valid_glossary_returns_none_for_schema_mismatch(
    tmp_path: Path,
) -> None:
    """A file that parses as JSON but lacks required Glossary fields
    must trigger a re-run, not silently pass through."""
    from app.storage import existing_valid_glossary
    from app.storage import BookPaths

    book_root = _setup_book(
        tmp_path, "wrongschema",
        glossary_content=json.dumps({"some_other_field": []}),
    )
    paths = BookPaths(epub_id="wrongschema", root=book_root)
    assert existing_valid_glossary(paths) is None


# ── generate_glossary_job integration ───────────────────────────────────


def test_generate_glossary_job_skips_when_valid_glossary_exists(
    tmp_path: Path,
    make_runner,
) -> None:
    """If the on-disk glossary validates, generate_glossary_job must
    return early without calling build_glossary_with_model."""
    from app import jobs
    from app.storage import BookPaths

    epub_id = "skip-existing"
    work_root = tmp_path / "work"
    book_root = _setup_book(
        work_root, epub_id,
        glossary_content=json.dumps(_VALID_GLOSSARY),
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    build_calls: list = []

    async def fake_build(*args, **kwargs):
        build_calls.append((args, kwargs))
        raise AssertionError("LLM call should be skipped")

    async def _run():
        await runner.start()
        return await jobs.generate_glossary_job(
            runner, job_id="test-job", epub_id=epub_id,
            target_language="Swedish",
                model="claude-haiku-4-5-20251001",
        )

    with patch("app.jobs.book_paths", return_value=fake_paths), \
         patch("app.jobs.build_glossary_with_model", side_effect=fake_build):
        result = asyncio.run(_run())

    assert build_calls == [], "LLM call must not run when glossary exists"
    assert result["names"] == ["Anna", "Bertil"]


def test_generate_glossary_job_runs_when_glossary_corrupt(
    tmp_path: Path,
    make_runner,
) -> None:
    """A glossary file that doesn't validate triggers the full LLM path
    and the corrupt file is overwritten."""
    from app import jobs
    from app.glossary import Glossary
    from app.storage import BookPaths

    epub_id = "corrupt-glossary"
    work_root = tmp_path / "work"
    book_root = _setup_book(
        work_root, epub_id,
        glossary_content='{"some_other_field": "not a glossary"}',
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    build_calls: list = []

    async def fake_build(*args, **kwargs):
        build_calls.append((args, kwargs))
        return Glossary.model_validate(_VALID_GLOSSARY)

    async def _run():
        await runner.start()
        return await jobs.generate_glossary_job(
            runner, job_id="test-job", epub_id=epub_id,
            target_language="Swedish",
                model="claude-haiku-4-5-20251001",
        )

    with patch("app.jobs.book_paths", return_value=fake_paths), \
         patch("app.jobs.build_glossary_with_model", side_effect=fake_build), \
         patch("app.jobs._emit_single_pass_calibration"):
        result = asyncio.run(_run())

    assert len(build_calls) == 1, (
        "LLM call must run when on-disk glossary is corrupt"
    )
    assert result["names"] == ["Anna", "Bertil"]
    # The corrupt file was overwritten with the new valid glossary.
    saved = json.loads(
        (book_root / "glossary.json").read_text(encoding="utf-8"),
    )
    assert saved["names"] == ["Anna", "Bertil"]


# ── generate_glossary_job state-roundtrip ───────────────────────────────


def test_generate_glossary_job_final_state_lands_in_runner(
    tmp_path: Path,
    make_runner,
) -> None:
    """After a successful run, get_state must reflect status=complete,
    phase=done, and the glossary dict must be readable from extra."""
    from app import jobs
    from app.glossary import Glossary
    from app.storage import BookPaths

    epub_id = "roundtrip"
    work_root = tmp_path / "work"
    book_root = _setup_book(work_root, epub_id, glossary_content=None)
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def fake_build(*args, **kwargs):
        return Glossary.model_validate(_VALID_GLOSSARY)

    async def _run():
        await runner.start()
        await jobs.generate_glossary_job(
            runner, job_id="roundtrip-job", epub_id=epub_id,
            target_language="Swedish",
                model="claude-haiku-4-5-20251001",
        )
        return await runner.get_state("roundtrip-job")

    with patch("app.jobs.book_paths", return_value=fake_paths), \
         patch("app.jobs.build_glossary_with_model", side_effect=fake_build), \
         patch("app.jobs._emit_single_pass_calibration"):
        state = asyncio.run(_run())

    assert state["status"] == "complete"
    assert state["phase"] == "done"
    assert state["phase_label"] == "Glossary ready"
    assert isinstance(state.get("glossary"), dict), "glossary must round-trip via extra"
    assert state["glossary"]["names"] == ["Anna", "Bertil"]


# ── generate_glossary_two_pass_job integration ──────────────────────────


def test_two_pass_job_skips_when_valid_glossary_exists(
    tmp_path: Path,
    make_runner,
) -> None:
    """Same skip-on-cache behavior for the two-pass flow. Both Pass 1a
    and Pass 1b must be skipped — they cost €0.5–€2 with Opus."""
    from app import jobs
    from app.storage import BookPaths

    epub_id = "skip-two-pass"
    work_root = tmp_path / "work"
    book_root = _setup_book(
        work_root, epub_id,
        glossary_content=json.dumps(_VALID_GLOSSARY),
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    fast_calls: list = []
    style_calls: list = []

    async def fake_fast(*args, **kwargs):
        fast_calls.append((args, kwargs))
        raise AssertionError("Pass 1a should be skipped")

    async def fake_style(*args, **kwargs):
        style_calls.append((args, kwargs))
        raise AssertionError("Pass 1b should be skipped")

    async def _run():
        await runner.start()
        return await jobs.generate_glossary_two_pass_job(
            runner, job_id="test-job", epub_id=epub_id,
            target_language="Swedish",
        )

    with patch("app.jobs.book_paths", return_value=fake_paths), \
         patch("app.jobs.build_glossary_fast", side_effect=fake_fast), \
         patch("app.jobs.build_style_analysis_realtime", side_effect=fake_style):
        result = asyncio.run(_run())

    assert fast_calls == []
    assert style_calls == []
    assert result["names"] == ["Anna", "Bertil"]


def test_two_pass_job_final_state_lands_in_runner(
    tmp_path: Path,
    make_runner,
) -> None:
    """Cache-hit path: get_state must reflect status=complete, phase=done,
    and the glossary dict must be readable from extra."""
    from app import jobs
    from app.storage import BookPaths

    epub_id = "two-pass-roundtrip"
    work_root = tmp_path / "work"
    book_root = _setup_book(
        work_root, epub_id,
        glossary_content=json.dumps(_VALID_GLOSSARY),
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        await jobs.generate_glossary_two_pass_job(
            runner, job_id="two-pass-job", epub_id=epub_id,
            target_language="Swedish",
        )
        return await runner.get_state("two-pass-job")

    with patch("app.jobs.book_paths", return_value=fake_paths):
        state = asyncio.run(_run())

    assert state["status"] == "complete"
    assert state["phase"] == "done"
    assert state["phase_label"] == "Glossary ready (cached)"
    assert isinstance(state.get("glossary"), dict), "glossary must round-trip via extra"
    assert state["glossary"]["names"] == ["Anna", "Bertil"]
