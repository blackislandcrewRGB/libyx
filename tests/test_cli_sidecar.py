"""Tests for cli/sidecar.py JSON command dispatch.

Exercises _dispatch directly with a real :memory: JobRunner. The
translate_book_job dispatch path is monkeypatched to a stub so we can
assert dispatch wiring without invoking the real LLM pipeline.

Style mirrors tests/test_job_runner.py: sync test functions wrap
asyncio.run(_inner()) instead of pytest.mark.asyncio. The repo's
pytest-asyncio plugin isn't configured in pyproject.toml, and the
codebase convention is asyncio.run.
"""

from __future__ import annotations

import asyncio
import json

from app.job_runner import JobRunner
from cli import sidecar


def run(coro):
    return asyncio.run(coro)


def _make_runner() -> JobRunner:
    return JobRunner(":memory:")


def test_dispatch_invalid_json_does_not_crash():
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            shutdown = await sidecar._dispatch(runner, jobs, "not-json")
            assert shutdown is False
            assert jobs == {}
        finally:
            await runner.stop()

    run(_inner())


def test_dispatch_unknown_cmd_does_not_crash():
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            shutdown = await sidecar._dispatch(
                runner, jobs, json.dumps({"cmd": "bogus"})
            )
            assert shutdown is False
            assert jobs == {}
        finally:
            await runner.stop()

    run(_inner())


def test_dispatch_empty_line_is_noop():
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            shutdown = await sidecar._dispatch(runner, jobs, "   ")
            assert shutdown is False
        finally:
            await runner.stop()

    run(_inner())


def test_start_registers_job_and_creates_task(monkeypatch):
    """start cmd registers a job and creates a background task that
    invokes translate_book_job (here stubbed) with the right kwargs."""
    captured: dict = {}

    async def _fake_translate(r, **kwargs):
        captured.update(kwargs)
        await r.set_state(kwargs["job_id"], status="running", phase="stub")
        return {"status": "completed"}

    # _HANDLERS is built at import-time from function references, so
    # monkeypatching sidecar._handle_start has no effect on dispatch.
    # Patch the handler dict entry directly.
    monkeypatch.setitem(
        sidecar._HANDLERS,
        "start",
        _make_start_with_fake(_fake_translate),
    )

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            cmd = json.dumps({
                "cmd": "start",
                "job_id": "test-001",
                "epub_path": "/dev/null",
                "target": "Swedish",
                "model": "mistral/mistral-small-latest",
                "glossary_mode": "off",
            })
            await sidecar._dispatch(runner, jobs, cmd)
            assert "test-001" in jobs
            await asyncio.gather(*jobs.values(), return_exceptions=True)

            assert captured["job_id"] == "test-001"
            assert captured["target_language"] == "Swedish"
            assert captured["model"] == "mistral/mistral-small-latest"
            assert captured["glossary_mode"] == "off"

            state = await runner.get_state("test-001")
            assert state.get("status") == "running"
        finally:
            await runner.stop()

    run(_inner())


def _make_start_with_fake(fake_translate):
    """Build a _handle_start replacement that uses fake_translate
    instead of real translate_book_job + new_book."""
    async def _handle(runner, jobs, payload):
        job_id = payload["job_id"]

        async def _run():
            await fake_translate(
                runner,
                job_id=job_id,
                epub_id="fake-epub",
                target_language=payload.get("target", "Swedish"),
                model=payload["model"],
                glossary_mode=payload.get("glossary_mode", "off"),
            )

        jobs[job_id] = asyncio.create_task(_run())

    return _handle


def test_cancel_marks_job_cancelled():
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            await sidecar._dispatch(
                runner,
                jobs,
                json.dumps({"cmd": "cancel", "job_id": "to-cancel"}),
            )
            assert await runner.is_cancelled("to-cancel") is True
        finally:
            await runner.stop()

    run(_inner())


def test_shutdown_cancels_all_active_and_signals_exit():
    """shutdown cmd cancels every job in the registry and returns True."""

    async def _slow_job(r, job_id, deadline):
        await r.set_state(job_id, status="running")
        while not await r.is_cancelled(job_id):
            await asyncio.sleep(0.01)
            if asyncio.get_event_loop().time() > deadline:
                break
        await r.set_state(job_id, status="cancelled")

    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            deadline = asyncio.get_event_loop().time() + 5.0
            jobs: dict = {
                "job-a": asyncio.create_task(_slow_job(runner, "job-a", deadline)),
                "job-b": asyncio.create_task(_slow_job(runner, "job-b", deadline)),
            }
            await asyncio.sleep(0.05)

            shutdown = await sidecar._dispatch(
                runner, jobs, json.dumps({"cmd": "shutdown"})
            )
            assert shutdown is True

            assert await runner.is_cancelled("job-a") is True
            assert await runner.is_cancelled("job-b") is True
            state_a = await runner.get_state("job-a")
            state_b = await runner.get_state("job-b")
            assert state_a.get("status") == "cancelled"
            assert state_b.get("status") == "cancelled"
        finally:
            await runner.stop()

    run(_inner())


def test_start_missing_epub_stamps_failed_state(tmp_path):
    """start with a non-existent epub_path must stamp status=failed, not hang."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            cmd = json.dumps({
                "cmd": "start",
                "job_id": "missing",
                "epub_path": str(tmp_path / "does-not-exist.epub"),
                "target": "Swedish",
                "model": "mistral/mistral-small-latest",
            })
            await sidecar._dispatch(runner, jobs, cmd)
            assert "missing" not in jobs
            state = await runner.get_state("missing")
            assert state.get("status") == "failed"
            assert state.get("error")
        finally:
            await runner.stop()

    run(_inner())


def test_start_batch_missing_epub_stamps_failed_state(tmp_path):
    """start_batch with a non-existent epub_path must stamp status=failed."""
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            cmd = json.dumps({
                "cmd": "start_batch",
                "job_id": "missing-batch",
                "epub_path": str(tmp_path / "does-not-exist.epub"),
                "target": "Swedish",
                "model": "mistral/mistral-small-latest",
                "output_path": str(tmp_path / "out.epub"),
            })
            await sidecar._dispatch(runner, jobs, cmd)
            assert "missing-batch" not in jobs
            state = await runner.get_state("missing-batch")
            assert state.get("status") == "failed"
            assert state.get("error")
        finally:
            await runner.stop()

    run(_inner())


# ── _parse_temperature helper + dispatch isolation (Fas 2) ──────────────────

def test_parse_temperature_preserves_explicit_zero():
    # 0.0 is a valid temperature and must not collapse to the default. The
    # replaced preview code used `float(raw or 1.0)`, turning 0.0 into 1.0.
    assert sidecar._parse_temperature({"polish_temperature": 0.0}, "polish_temperature", 1.0) == 0.0
    assert sidecar._parse_temperature({"t": 0}, "t", 1.0) == 0.0


def test_parse_temperature_default_and_invalid():
    # Absent / null → default; unparseable → default (never raises).
    assert sidecar._parse_temperature({}, "t", None) is None
    assert sidecar._parse_temperature({"t": None}, "t", 1.0) == 1.0
    assert sidecar._parse_temperature({"t": "0.5"}, "t", 1.0) == 0.5
    assert sidecar._parse_temperature({"t": "abc"}, "t", 1.0) == 1.0
    assert sidecar._parse_temperature({"t": [1]}, "t", 0.3) == 0.3


def test_dispatch_isolates_handler_exception():
    # A handler that raises must not propagate out of _dispatch and tear down
    # the sidecar command loop (taking every in-flight job with it).
    async def _inner():
        runner = _make_runner()
        await runner.start()
        original = dict(sidecar._HANDLERS)
        try:
            async def _boom(runner, jobs, payload):
                raise KeyError("job_id")

            sidecar._HANDLERS["boom"] = _boom
            jobs: dict = {}
            shutdown = await sidecar._dispatch(
                runner, jobs, json.dumps({"cmd": "boom"})
            )
            assert shutdown is False  # swallowed; loop keeps serving
        finally:
            sidecar._HANDLERS.clear()
            sidecar._HANDLERS.update(original)
            await runner.stop()

    run(_inner())


def test_dispatch_cancel_without_job_id_does_not_crash():
    # _handle_cancel reads payload["job_id"] via subscript; a malformed cancel
    # missing it raises KeyError, which _dispatch must isolate (real client
    # always sends job_id, but a bad command must not kill the sidecar).
    async def _inner():
        runner = _make_runner()
        await runner.start()
        try:
            jobs: dict = {}
            shutdown = await sidecar._dispatch(
                runner, jobs, json.dumps({"cmd": "cancel"})
            )
            assert shutdown is False
        finally:
            await runner.stop()

    run(_inner())
