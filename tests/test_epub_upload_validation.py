"""Tests for the EPUB upload preflight in cli/sidecar.py
(`_validate_and_read_epub_upload`).

Covers Tier-2 robustness findings:
  #5 — reject corrupt / non-EPUB / 0-byte input *before* it is registered as a
       book (previously such files registered fine and only failed deep inside
       the job with a raw parse error).
  #6 — size + zip-bomb guard before the file is read whole into RAM.

Style mirrors tests/test_cli_sidecar.py: a real :memory: JobRunner driven via
asyncio.run(_inner()).
"""

from __future__ import annotations

import asyncio
import zipfile

from app.job_runner import JobRunner
from cli import sidecar
from tests.fixtures.build_epub import build_epub_with_landmarks


def run(coro):
    return asyncio.run(coro)


def _valid_epub_bytes() -> bytes:
    return build_epub_with_landmarks([("bodymatter", "ch1.xhtml", "Chapter 1")])


async def _validate(runner, epub_path):
    return await sidecar._validate_and_read_epub_upload(
        runner, "job1", epub_path, cmd="start",
    )


# ── rejection paths (#5 / #6) ───────────────────────────────────────────────

def test_rejects_missing_file(tmp_path):
    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            data = await _validate(runner, tmp_path / "nope.epub")
            assert data is None
            row = await runner.get_state("job1")
            assert row["status"] == "failed"
            assert "not found" in (row.get("error") or "").lower()
        finally:
            await runner.stop()

    run(_inner())


def test_rejects_empty_file(tmp_path):
    p = tmp_path / "empty.epub"
    p.write_bytes(b"")

    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            assert await _validate(runner, p) is None
            row = await runner.get_state("job1")
            assert row["status"] == "failed"
            assert "empty" in (row.get("error") or "").lower()
        finally:
            await runner.stop()

    run(_inner())


def test_rejects_non_zip_junk(tmp_path):
    p = tmp_path / "junk.epub"
    p.write_bytes(b"this is definitely not a zip archive" * 4)

    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            assert await _validate(runner, p) is None
            row = await runner.get_state("job1")
            assert row["status"] == "failed"
            assert "not a zip" in (row.get("error") or "").lower()
        finally:
            await runner.stop()

    run(_inner())


def test_rejects_oversized_file(tmp_path, monkeypatch):
    # Patch the compressed cap tiny so a normal small EPUB trips it.
    monkeypatch.setattr(sidecar, "_MAX_EPUB_BYTES", 10)
    p = tmp_path / "big.epub"
    p.write_bytes(_valid_epub_bytes())

    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            assert await _validate(runner, p) is None
            row = await runner.get_state("job1")
            assert row["status"] == "failed"
            err = (row.get("error") or "").lower()
            assert "libyx opens files up to" in err
            # The refusal must say what to do about it. The old message
            # ("this doesn't look like a normal EPUB") asserted something false
            # about a large-but-valid illustrated book — D-273.
            assert "downsampling" in err
        finally:
            await runner.stop()

    run(_inner())


def test_rejects_zip_bomb(tmp_path, monkeypatch):
    # Patch the decompressed cap below the EPUB's real uncompressed total so the
    # zip-bomb guard fires (a real bomb is a small file with a huge file_size).
    monkeypatch.setattr(sidecar, "_MAX_EPUB_UNCOMPRESSED_BYTES", 10)
    p = tmp_path / "bomb.epub"
    p.write_bytes(_valid_epub_bytes())

    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            assert await _validate(runner, p) is None
            row = await runner.get_state("job1")
            assert row["status"] == "failed"
            assert "expands" in (row.get("error") or "").lower()
        finally:
            await runner.stop()

    run(_inner())


def test_rejects_zip_that_is_not_an_epub(tmp_path):
    # A valid zip with no EPUB structure (renamed archive / corrupt EPUB):
    # passes the zip-bomb guard but safe_read_epub rejects it.
    p = tmp_path / "notepub.epub"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("hello.txt", b"not an epub")

    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            assert await _validate(runner, p) is None
            row = await runner.get_state("job1")
            assert row["status"] == "failed"
            assert "readable epub" in (row.get("error") or "").lower()
        finally:
            await runner.stop()

    run(_inner())


# ── happy path ──────────────────────────────────────────────────────────────

def test_accepts_valid_epub(tmp_path):
    body = _valid_epub_bytes()
    p = tmp_path / "ok.epub"
    p.write_bytes(body)

    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            data = await _validate(runner, p)
            assert data == body, "validator must return the file bytes verbatim"
            # No failure stamped on the job.
            assert await runner.get_state("job1") == {}
        finally:
            await runner.stop()

    run(_inner())
