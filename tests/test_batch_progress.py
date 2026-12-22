"""Batch progress counts — per-provider normalization + poll-loop persistence.

`batch_progress()` keeps the per-request counts that 3 of 4 batch providers
expose (Anthropic, OpenAI, Mistral) so the in-app progress box can show a
percentage. Google Gemini exposes no counts → None. The poll loop stashes the
result into `batch_state.extra.batch_progress` on each pending check.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import patch

from app.batch_providers import STATUS_PENDING, batch_progress


def run(coro):
    return asyncio.run(coro)


# ── 1. Per-provider normalization ────────────────────────────────────────────


def _mistral(total, completed, succeeded, failed):
    client = SimpleNamespace()
    client.batch = SimpleNamespace(jobs=SimpleNamespace(
        get=lambda job_id: SimpleNamespace(
            total_requests=total, completed_requests=completed,
            succeeded_requests=succeeded, failed_requests=failed)))
    with patch("app.batch_providers._mistral_client", return_value=client):
        return batch_progress("mistral", "b", "k")


def test_mistral_counts_normalized():
    assert _mistral(130, 120, 118, 2) == {
        "total": 130, "completed": 120, "succeeded": 118, "failed": 2}


def test_mistral_zero_completed_is_queued_signal():
    # 0 completed is exactly the "accepted but not started" case the box flags.
    assert _mistral(130, 0, 0, 0) == {
        "total": 130, "completed": 0, "succeeded": 0, "failed": 0}


def test_openai_completed_means_succeeded():
    client = SimpleNamespace(batches=SimpleNamespace(
        retrieve=lambda _id: SimpleNamespace(
            request_counts=SimpleNamespace(total=130, completed=120, failed=3))))
    with patch("app.batch_providers._openai_client", return_value=client):
        # OpenAI "completed" == succeeded; our `completed` = succeeded + failed.
        assert batch_progress("openai", "b", "k") == {
            "total": 130, "completed": 123, "succeeded": 120, "failed": 3}


def test_anthropic_counts_summed():
    batch = SimpleNamespace(request_counts=SimpleNamespace(
        processing=10, succeeded=100, errored=2, canceled=0, expired=0))
    with patch("app.batch_providers._anthropic_client", return_value=SimpleNamespace()), \
         patch("app.batch_providers._anthropic_batches_api") as api:
        api.return_value.retrieve.return_value = batch
        # total = 10+100+2 = 112; completed = succeeded+failed = 102; failed = 2.
        assert batch_progress("anthropic", "b", "k") == {
            "total": 112, "completed": 102, "succeeded": 100, "failed": 2}


def test_gemini_has_no_counts():
    # Gemini's inline batch API exposes no per-request counts → None.
    assert batch_progress("google", "b", "k") is None


def test_unknown_provider_returns_none():
    assert batch_progress("openrouter", "b", "k") is None


def test_provider_error_is_swallowed_to_none():
    # A progress probe must never raise — a provider blow-up degrades to None.
    def _boom(_key):
        raise RuntimeError("network down")
    with patch("app.batch_providers._mistral_client", side_effect=_boom):
        assert batch_progress("mistral", "b", "k") is None


# ── 2. Poll-loop persistence ─────────────────────────────────────────────────


async def _make_runner_with_batch(make_runner):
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
        status="polling",
    )
    await runner.set_state("job1", epub_id="book1", status="running")
    return runner


def test_poll_persists_progress_counts(make_runner):
    async def _run():
        runner = await _make_runner_with_batch(make_runner)
        counts = {"total": 5, "completed": 3, "succeeded": 3, "failed": 0}
        with (
            patch("app.jobs.check_batch_status", return_value=STATUS_PENDING),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.batch_progress", return_value=counts),
        ):
            await runner.poll_batch_jobs()
        batch = await runner.get_batch_state("book1")
        bp = batch.get("batch_progress")
        assert bp is not None
        assert bp["total"] == 5 and bp["completed"] == 3
        assert "checked_at" in bp  # stamped by the poll loop

    run(_run())


def test_poll_with_no_counts_leaves_field_unset(make_runner):
    # Gemini (batch_progress → None) must not write a null/garbage field —
    # the box then falls back to its state-only copy.
    async def _run():
        runner = await _make_runner_with_batch(make_runner)
        with (
            patch("app.jobs.check_batch_status", return_value=STATUS_PENDING),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.batch_progress", return_value=None),
        ):
            await runner.poll_batch_jobs()
        batch = await runner.get_batch_state("book1")
        assert batch.get("batch_progress") is None
        # Polling itself still advanced normally.
        assert batch.get("status") == "polling"
        assert batch.get("last_provider_status") == STATUS_PENDING

    run(_run())
