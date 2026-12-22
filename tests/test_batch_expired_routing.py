"""H13 — expired/timed-out batches route to finalize, not the fail path.

Expired batches used to map to STATUS_FAILED and the poll loop failed the
job without ever calling fetch_batch_results — discarding already
completed, already billed results. Verified provider behavior:

- OpenAI "expired": completed requests are in output_file_id (billed);
  expired requests in error_file_id with custom_id preserved. Code-
  confirmed + docs-confirmed — no runtime gate needed.
- Mistral TIMEOUT_EXCEEDED: terminal; completed results downloadable for
  ~24h. RELEASE GATE: what `outputs`/`results`/output-file actually
  contain at TIMEOUT_EXCEEDED is runtime-unverified — requires a real
  short-timeout batch run before the Mistral path is considered
  release-verified (see docs/state/current.md backlog).
- Anthropic: expiry is PER-REQUEST inside an `ended` batch and already
  flows through the normal finalize — checker intentionally untouched.
- Gemini: mapping coded but DISABLED (_GEMINI_EXPIRED_ROUTING_ENABLED)
  pending runtime verification of partial inlined_responses exposure.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import sys
sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

import app.batch_providers as _bp
from app.batch_providers import (
    STATUS_COMPLETED,
    STATUS_EXPIRED,
    STATUS_FAILED,
    _check_anthropic,
    _check_gemini,
    _check_mistral,
    _check_openai,
)


def run(coro):
    return asyncio.run(coro)


# ── 1. Checker mappings ──────────────────────────────────────────────────────


def _openai_status(status: str) -> str:
    client = MagicMock()
    client.batches.retrieve.return_value = SimpleNamespace(status=status)
    with patch("app.batch_providers._openai_client", return_value=client):
        return _check_openai("batch-x", "key")


def test_openai_expired_maps_to_expired_not_failed():
    assert _openai_status("expired") == STATUS_EXPIRED


def test_openai_genuine_failure_still_fails():
    assert _openai_status("failed") == STATUS_FAILED
    assert _openai_status("cancelled") == STATUS_FAILED
    assert _openai_status("completed") == STATUS_COMPLETED


def _mistral_status(status: str) -> str:
    client = MagicMock()
    client.batch.jobs.get.return_value = SimpleNamespace(status=status)
    with patch("app.batch_providers._mistral_client", return_value=client):
        return _check_mistral("batch-x", "key")


def test_mistral_expired_routing_is_disabled():
    """The Mistral branch is coded but must stay FAILED until partial result
    exposure at TIMEOUT_EXCEEDED is runtime-verified (scripts/verify_mistral_timeout.py)."""
    assert _mistral_status("TIMEOUT_EXCEEDED") == STATUS_FAILED


def test_mistral_expired_routing_when_flag_on(monkeypatch):
    """Verify the routing fires correctly when the flag is eventually enabled."""
    monkeypatch.setattr(_bp, "_MISTRAL_EXPIRED_ROUTING_ENABLED", True)
    assert _mistral_status("TIMEOUT_EXCEEDED") == STATUS_EXPIRED


def test_mistral_genuine_failure_still_fails():
    assert _mistral_status("FAILED") == STATUS_FAILED
    assert _mistral_status("CANCELLED") == STATUS_FAILED
    assert _mistral_status("SUCCESS") == STATUS_COMPLETED


def test_gemini_expired_routing_is_disabled():
    """The Gemini branch is coded but must stay FAILED until partial
    inlined_responses exposure at expiry is runtime-verified."""
    client = MagicMock()
    client.batches.get.return_value = SimpleNamespace(
        state=SimpleNamespace(name="JOB_STATE_EXPIRED"))
    with patch("app.batch_providers._gemini_client", return_value=client):
        assert _check_gemini("batch-x", "key") == STATUS_FAILED


def test_anthropic_checker_untouched():
    """Anthropic handles per-request expiry inside an `ended` batch via
    the normal fetch path — `ended` must keep mapping to COMPLETED."""
    client = MagicMock()
    batch = SimpleNamespace(processing_status="ended")
    with patch("app.batch_providers._anthropic_client", return_value=client), \
         patch("app.batch_providers._anthropic_batches_api") as api:
        api.return_value.retrieve.return_value = batch
        assert _check_anthropic("batch-x", "key") == STATUS_COMPLETED


# ── 2. Poll-loop routing ─────────────────────────────────────────────────────


async def _make_runner_with_batch(make_runner, status="polling"):
    from app.job_runner import JobRunner
    runner = make_runner()
    await runner.start()
    await runner.set_batch_state(
        "book1",
        job_id="job1",
        kind="translate",
        provider="mistral",
        provider_batch_id="batch_abc",
        model="mistral/mistral-large-latest",
        submitted_at=time.time() - 3600,
        next_check_at=0,
        poll_step=1,
        total_chapters=5,
        status=status,
    )
    await runner.set_state("job1", epub_id="book1", status="running")
    return runner


def test_poll_routes_expired_to_finalize(make_runner):
    async def _run():
        runner = await _make_runner_with_batch(make_runner)
        finalize_fn = AsyncMock(return_value={})
        with (
            patch("app.jobs.check_batch_status", return_value=STATUS_EXPIRED),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs._finalize_batch_job_safe", finalize_fn),
        ):
            await runner.poll_batch_jobs()
            await asyncio.sleep(0)
        finalize_fn.assert_awaited_once()
        batch = await runner.get_batch_state("book1")
        assert batch.get("status") == "ready_to_finalize"
        assert batch.get("last_provider_status") == STATUS_EXPIRED
        state = await runner.get_state("job1")
        assert state.get("status") != "failed"

    run(_run())


def test_poll_still_fails_genuine_failure(make_runner):
    async def _run():
        runner = await _make_runner_with_batch(make_runner)
        finalize_fn = AsyncMock(return_value={})
        with (
            patch("app.jobs.check_batch_status", return_value=STATUS_FAILED),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs._finalize_batch_job_safe", finalize_fn),
        ):
            await runner.poll_batch_jobs()
            await asyncio.sleep(0)
        finalize_fn.assert_not_awaited()
        batch = await runner.get_batch_state("book1")
        assert batch.get("status") == "failed"
        state = await runner.get_state("job1")
        assert state.get("status") == "failed"
        assert "reported failure" in (state.get("error") or "")

    run(_run())


# ── 3. Partial-expiry warning surfaces on the completed job ─────────────────


def test_expired_finalize_surfaces_partial_expiry_warning(
        tmp_path, make_runner):
    """End-to-end through the real finalizer: a batch whose metadata says
    last_provider_status=expired and that is missing one chapter must
    complete with an explicit partial-expiry warning, not silently."""
    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths, safe_id

    epub_id = "expired-warn"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()
    landmarks = [
        ("bodymatter", "html/ch1.xhtml", "Chapter 1"),
        ("bodymatter", "html/ch2.xhtml", "Chapter 2"),
        ("bodymatter", "html/ch3.xhtml", "Chapter 3"),
    ]
    (book_root / "source.epub").write_bytes(build_epub_with_landmarks(landmarks))
    meta = {
        "epub_id": epub_id,
        "job_id": "job-ew",
        "provider": "openai",
        "provider_batch_id": "batch-ew",
        "model": "gpt-4.1",
        "target_language": "svenska",
        "kind": "translate",
        "last_provider_status": STATUS_EXPIRED,
        "submitted_at": 0.0,
        "next_check_at": 0.0,
        "poll_step": 0,
        "total_chapters": 3,
        "custom_id_map": {"c1": "chap1", "c2": "chap2", "c3": "chap3"},
        "status": "ready_to_finalize",
    }
    (book_root / "batch_metadata.json").write_text(
        json.dumps(meta), encoding="utf-8")

    # chap3 expired before completion → absent from results (1/3 < D-084).
    fetch = BatchFetchResult(text_by_custom_id={
        "c1": "⟦P0⟧Detta är den översatta texten för ett⟦/P0⟧",
        "c2": "⟦P0⟧Detta är den översatta texten för två⟦/P0⟧",
    }, usage_records=[])
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    rescue = AsyncMock(return_value="Räddad översättning för kapitel tre")

    # Phase C: the fully-missing chapter goes through the chapter-level redo
    # (translate_chapter), not per-block — stub it with a translated chapter.
    async def _chapter_redo(*, xhtml_bytes, **_kw):
        from app.translator import ChapterOmissionReport
        return (
            '<?xml version="1.0"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            "<p>Räddad översättning för kapitel tre</p></body></html>",
            "", ChapterOmissionReport(),
        )

    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch), \
             patch("app.jobs._translate_single_block", new=rescue), \
             patch("app.jobs.translate_chapter", new=_chapter_redo), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write"):
            result = await jobs.finalize_batch_job(
                runner, job_id="job-ew", epub_id=epub_id)
            state = await runner.get_state("job-ew")
            return result, state

    result, state = asyncio.run(_run())
    assert "error" not in result, result
    assert state.get("status") == "complete"
    warning = state.get("error") or ""
    assert "partially expired" in warning, warning
    assert "openai" in warning

    # The rescued chapter actually got translated content.
    ch3 = (book_root / "chapters" / f"{safe_id('chap3')}.xhtml").read_text(
        encoding="utf-8")
    assert "Räddad översättning" in ch3
