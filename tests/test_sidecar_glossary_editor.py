"""Tests for the glossary-editor backend (session 114).

Covers the three backend pieces that enable a pre-translation glossary
editor:
  1. `_save_glossary_impl` — validate + persist a user-edited glossary.
  2. `start_glossary` command — generate a glossary ONLY, end status=complete,
     surface epub_id for the editor to act on.
  3. `start` / `start_batch` epub_id reuse — start translation against an
     already-registered book (so an edited glossary.json is picked up) instead
     of always minting a fresh book via new_book.

Style mirrors tests/test_cli_sidecar.py: sync wrappers around asyncio.run,
real :memory: JobRunner, handler dict entries patched where needed. WORK_DIR
is redirected to a temp dir by the autouse _isolated_work_dir conftest fixture.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from app.job_runner import JobRunner
from app.storage import book_paths, existing_valid_glossary, load_glossary, new_book
from cli import sidecar

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def _why(state: dict) -> str:
    """Diagnostic for a job that didn't reach the expected terminal state.

    The start_glossary/start handlers catch every task exception and stash it in
    job_state (status=failed, error, error_traceback) rather than re-raising, so
    asyncio.gather(return_exceptions=True) sees nothing. Surface the stashed
    error here so a flake reports the real cause, not a bare status mismatch.
    """
    return (
        f"job state: status={state.get('status')!r} phase={state.get('phase')!r} "
        f"glossary_generated={state.get('glossary_generated')!r}\n"
        f"error={state.get('error')!r}\n"
        f"traceback:\n{state.get('error_traceback') or '(none)'}"
    )


def _make_runner() -> JobRunner:
    return JobRunner(":memory:")


def _register_book() -> str:
    """Register a minimal book via new_book; return its epub_id."""
    epub_bytes = build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    )
    paths = new_book("book.epub", epub_bytes)
    return paths.epub_id


_VALID_GLOSSARY = {
    "names": ["Wei Wuxian", "Lan Wangji"],
    "terms": [
        {"term": "qi", "description": "life energy", "suggested_translation": "qi"},
    ],
    "style_notes": [],
    "schema_version": "2.0",
    "extracted_by": {"names": "fast", "terms": "fast"},
}


# ── 1. _save_glossary_impl ──────────────────────────────────────────────────


def test_save_glossary_valid_roundtrip_persists_edits():
    """A valid edited glossary is validated and written to glossary.json;
    reading it back reflects the edits."""
    epub_id = _register_book()
    edited = {
        **_VALID_GLOSSARY,
        "names": ["Wei Wuxian", "Lan Wangji", "Jiang Cheng"],  # user added a name
    }
    result = sidecar._save_glossary_impl(epub_id, edited)
    assert result["ok"] is True
    assert result["epub_id"] == epub_id

    on_disk = load_glossary(book_paths(epub_id))
    assert on_disk is not None
    assert "Jiang Cheng" in on_disk["names"]
    # And it validates against the canonical schema the translate path reads.
    assert existing_valid_glossary(book_paths(epub_id)) is not None


def test_save_glossary_unknown_epub_id_returns_error():
    result = sidecar._save_glossary_impl("does-not-exist", _VALID_GLOSSARY)
    assert result["ok"] is False
    assert "Unknown book" in result["error"]


def test_save_glossary_malformed_rejected_not_written():
    """A malformed glossary (names is not a list of strings) is rejected with a
    clear error and must NOT overwrite glossary.json."""
    epub_id = _register_book()
    # Seed a valid glossary first so we can prove it isn't clobbered.
    sidecar._save_glossary_impl(epub_id, _VALID_GLOSSARY)

    bad = {"names": "not-a-list", "terms": []}
    result = sidecar._save_glossary_impl(epub_id, bad)
    assert result["ok"] is False
    assert "Invalid glossary" in result["error"]

    # The previously-valid glossary survived.
    on_disk = load_glossary(book_paths(epub_id))
    assert on_disk["names"] == _VALID_GLOSSARY["names"]


def test_save_glossary_empty_lists_are_valid():
    """A glossary with empty names/terms is structurally valid (user cleared
    everything) — must persist, not error."""
    epub_id = _register_book()
    result = sidecar._save_glossary_impl(
        epub_id, {"names": [], "terms": [], "schema_version": "2.0"}
    )
    assert result["ok"] is True


def test_save_glossary_oneshot_cli_contract(tmp_path):
    """End-to-end of the `save-glossary` one-shot the way Rust invokes it:
    `python -m cli.sidecar save-glossary <epub_id> <json_path>` prints ONLY a
    {"ok": true, ...} JSON object and persists the edited glossary. The
    subprocess inherits LIBYX_WORK_DIR (set by the autouse conftest fixture),
    so it resolves the same isolated work dir."""
    epub_id = _register_book()
    edited = {**_VALID_GLOSSARY, "names": ["Wei Wuxian", "A-Yuan"]}
    json_path = tmp_path / "edited.json"
    json_path.write_text(json.dumps(edited), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "cli.sidecar", "save-glossary", epub_id, str(json_path)],
        capture_output=True, text=True, encoding="utf-8",
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert payload == {"ok": True, "epub_id": epub_id}

    on_disk = load_glossary(book_paths(epub_id))
    assert "A-Yuan" in on_disk["names"]


# ── 2. start_glossary command ───────────────────────────────────────────────


def test_start_glossary_generates_and_completes(monkeypatch, tmp_path):
    """start_glossary registers the book, runs the glossary phase (stubbed to
    write a glossary), and ends status=complete with epub_id + glossary_generated."""
    epub_file = tmp_path / "book.epub"
    epub_file.write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    )

    async def _fake_glossary_phase(runner, *, job_id, epub_id, **kwargs):
        # Simulate a successful extraction by writing a valid glossary.
        sidecar._save_glossary_impl(epub_id, _VALID_GLOSSARY)

    monkeypatch.setattr(sidecar, "_run_glossary_as_phase", _fake_glossary_phase)

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            cmd = json.dumps({
                "cmd": "start_glossary",
                "job_id": "gloss-1",
                "epub_path": str(epub_file),
                "target": "Swedish",
                "deep_analysis": True,
            })
            await sidecar._dispatch(runner, jobs, cmd)
            assert "gloss-1" in jobs
            await asyncio.gather(*jobs.values(), return_exceptions=True)

            state = await runner.get_state("gloss-1")
            assert state.get("status") == "complete", _why(state)
            assert state.get("phase") == "done", _why(state)
            assert state.get("job_kind") == "glossary", _why(state)
            assert state.get("glossary_generated") is True, _why(state)
            epub_id = state.get("epub_id")
            assert epub_id, _why(state)
            # Glossary really is on disk for the editor to read.
            assert existing_valid_glossary(book_paths(epub_id)) is not None
        finally:
            await runner.stop()

    run(_inner())


def test_start_glossary_missing_epub_stamps_failed(tmp_path):
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            cmd = json.dumps({
                "cmd": "start_glossary",
                "job_id": "gloss-missing",
                "epub_path": str(tmp_path / "nope.epub"),
            })
            await sidecar._dispatch(runner, jobs, cmd)
            assert "gloss-missing" not in jobs
            state = await runner.get_state("gloss-missing")
            assert state.get("status") == "failed"
            assert state.get("error")
        finally:
            await runner.stop()

    run(_inner())


def test_start_glossary_completes_even_when_extraction_yields_nothing(
    monkeypatch, tmp_path
):
    """If extraction produces no glossary (Pass 1a failed / empty book), the
    job still completes — with glossary_generated=False — so the UI can show an
    empty editable table rather than hanging."""
    epub_file = tmp_path / "book.epub"
    epub_file.write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    )

    async def _noop_phase(runner, *, job_id, epub_id, **kwargs):
        return  # writes nothing — mirrors graceful-degradation return

    monkeypatch.setattr(sidecar, "_run_glossary_as_phase", _noop_phase)

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            await sidecar._dispatch(runner, jobs, json.dumps({
                "cmd": "start_glossary", "job_id": "g0", "epub_path": str(epub_file),
                "target": "Swedish",
            }))
            await asyncio.gather(*jobs.values(), return_exceptions=True)
            state = await runner.get_state("g0")
            assert state.get("status") == "complete"
            assert state.get("glossary_generated") is False
        finally:
            await runner.stop()

    run(_inner())


# ── 3. start / start_batch epub_id reuse ────────────────────────────────────


def test_start_reuses_existing_epub_id(monkeypatch):
    """start with an epub_id reuses the registered book (no new_book) and
    threads that exact epub_id into translate_book_job."""
    epub_id = _register_book()
    captured: dict = {}

    async def _fake_translate(r, **kwargs):
        captured.update(kwargs)
        await r.set_state(kwargs["job_id"], status="running", phase="stub")
        return {"status": "completed"}

    monkeypatch.setattr("app.jobs.translate_book_job", _fake_translate)

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            cmd = json.dumps({
                "cmd": "start",
                "job_id": "reuse-1",
                "epub_id": epub_id,            # no epub_path
                "target": "Swedish",
                "model": "mistral/mistral-small-latest",
                "glossary_mode": "off",
            })
            await sidecar._dispatch(runner, jobs, cmd)
            assert "reuse-1" in jobs
            await asyncio.gather(*jobs.values(), return_exceptions=True)
            assert captured["epub_id"] == epub_id
        finally:
            await runner.stop()

    run(_inner())


def test_start_unknown_epub_id_stamps_failed():
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            cmd = json.dumps({
                "cmd": "start",
                "job_id": "reuse-bad",
                "epub_id": "no-such-book",
                "target": "Swedish",
                "model": "mistral/mistral-small-latest",
            })
            await sidecar._dispatch(runner, jobs, cmd)
            assert "reuse-bad" not in jobs
            state = await runner.get_state("reuse-bad")
            assert state.get("status") == "failed"
            assert "Unknown book" in (state.get("error") or "")
        finally:
            await runner.stop()

    run(_inner())


def test_start_batch_reuses_existing_epub_id(monkeypatch, tmp_path):
    """start_batch with an epub_id reuses the registered book and threads it
    into translate_book_batch_job."""
    epub_id = _register_book()
    captured: dict = {}

    async def _fake_batch(r, **kwargs):
        captured.update(kwargs)
        await r.set_state(kwargs["job_id"], status="running", phase="stub")
        return {"status": "submitted"}

    monkeypatch.setattr("app.jobs.translate_book_batch_job", _fake_batch)

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            cmd = json.dumps({
                "cmd": "start_batch",
                "job_id": "batch-reuse",
                "epub_id": epub_id,
                "target": "Swedish",
                "model": "mistral/mistral-small-latest",
                "glossary_mode": "off",
                "output_path": str(tmp_path / "out.epub"),
            })
            await sidecar._dispatch(runner, jobs, cmd)
            assert "batch-reuse" in jobs
            await asyncio.gather(*jobs.values(), return_exceptions=True)
            assert captured["epub_id"] == epub_id
        finally:
            await runner.stop()

    run(_inner())
