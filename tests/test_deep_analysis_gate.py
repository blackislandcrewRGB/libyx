"""Voice & style (deep_analysis / glossary Pass 1b) gating contract.

Regression guard for the batch bug found in session 118: the frontend batch
invoke sent `deepAnalysis || null`, which collapses an explicitly-disabled
toggle (false) to null. serde drops the None field, and Python's batch handler
defaults `deep_analysis` to True — so voice & style ran anyway despite the user
turning it off. Realtime was correct (it forwarded the raw boolean).

The frontend fix sends the raw boolean in both paths. These tests pin the
*sidecar boundary* contract the frontend now drives:

  - An explicit deep_analysis=False threads run_style_pass=False into the
    glossary phase (realtime AND batch).
  - deep_analysis=True threads run_style_pass=True.
  - An OMITTED deep_analysis defaults to True — this is the backward-compat
    default that made the frontend's false→null collapse dangerous, so it is
    asserted here to document why the UI must always send an explicit boolean.

Style mirrors tests/test_sidecar_glossary_editor.py: sync wrappers around
asyncio.run, real :memory: JobRunner, _run_glossary_as_phase monkeypatched to
capture run_style_pass, downstream job stubbed. WORK_DIR is redirected by the
autouse _isolated_work_dir conftest fixture.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from app.job_runner import JobRunner
from app.storage import new_book
from cli import sidecar

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def _register_book() -> str:
    epub_bytes = build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    )
    return new_book("book.epub", epub_bytes).epub_id


def _dispatch_and_capture(monkeypatch, tmp_path, *, cmd: str, extra: dict) -> dict:
    """Dispatch a start/start_batch command with glossary_mode=auto, capture the
    kwargs passed to the (stubbed) glossary phase, and return them."""
    epub_id = _register_book()
    captured: dict = {}

    async def _capture_phase(runner, *, job_id, epub_id, **kwargs):
        captured.update(kwargs)  # includes run_style_pass

    async def _stub_job(r, **kwargs):
        await r.set_state(kwargs["job_id"], status="running", phase="stub")
        return {"status": "stub"}

    monkeypatch.setattr(sidecar, "_run_glossary_as_phase", _capture_phase)
    monkeypatch.setattr("app.jobs.translate_book_job", _stub_job)
    monkeypatch.setattr("app.jobs.translate_book_batch_job", _stub_job)

    base = {
        "cmd": cmd,
        "job_id": f"{cmd}-deep",
        "epub_id": epub_id,
        "target": "Swedish",
        "model": "mistral/mistral-small-latest",
        "glossary_mode": "auto",
        "output_path": str(tmp_path / "out.epub"),
        **extra,
    }

    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            jobs: dict = {}
            await sidecar._dispatch(runner, jobs, json.dumps(base))
            await asyncio.gather(*jobs.values(), return_exceptions=True)
        finally:
            await runner.stop()

    run(_inner())
    return captured


# ── batch ───────────────────────────────────────────────────────────────────


def test_batch_deep_analysis_false_skips_style_pass(monkeypatch, tmp_path):
    captured = _dispatch_and_capture(
        monkeypatch, tmp_path, cmd="start_batch", extra={"deep_analysis": False}
    )
    assert captured.get("run_style_pass") is False


def test_batch_deep_analysis_true_runs_style_pass(monkeypatch, tmp_path):
    captured = _dispatch_and_capture(
        monkeypatch, tmp_path, cmd="start_batch", extra={"deep_analysis": True}
    )
    assert captured.get("run_style_pass") is True


def test_batch_deep_analysis_omitted_defaults_true(monkeypatch, tmp_path):
    """Backward-compat default: a missing field runs voice & style. This is the
    default the frontend's false→null collapse silently triggered — the UI must
    send an explicit boolean, never omit it to mean 'off'."""
    captured = _dispatch_and_capture(
        monkeypatch, tmp_path, cmd="start_batch", extra={}
    )
    assert captured.get("run_style_pass") is True


# ── realtime ──────────────────────────────────────────────────────────────────


def test_realtime_deep_analysis_false_skips_style_pass(monkeypatch, tmp_path):
    captured = _dispatch_and_capture(
        monkeypatch, tmp_path, cmd="start", extra={"deep_analysis": False}
    )
    assert captured.get("run_style_pass") is False


def test_realtime_deep_analysis_true_runs_style_pass(monkeypatch, tmp_path):
    captured = _dispatch_and_capture(
        monkeypatch, tmp_path, cmd="start", extra={"deep_analysis": True}
    )
    assert captured.get("run_style_pass") is True
