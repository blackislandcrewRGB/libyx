"""F5 (bug-hunt part 2): a Cancel landing while the (uncancellable) provider
batch submit is in flight must NOT orphan a fully-billed batch.

asyncio.to_thread's worker thread can't be cancelled, so the provider creates
and bills the batch regardless of task.cancel(). Before the fix, CancelledError
propagated out of the bare `await`, discarding the provider_batch_id before it
was persisted — the batch billed silently with no row to poll/finalize/cancel,
and a retry paid for a second batch. The fix (_submit_batch_no_orphan +
_honor_cancel_after_submit) captures the id, persists it, cancels the batch at
the provider, and ends the job cancelled.

Run with: python3 -m pytest tests/test_cancel_during_batch_submit.py -v
"""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


# ── _submit_batch_no_orphan unit tests (the core guarantee) ────────────────


def test_submit_batch_no_orphan_normal_path():
    """No cancellation → returns (result, was_cancelled=False)."""
    from app import jobs

    async def _go():
        async def _fake_submit():
            return ("batch-abc", {"cid_0": "chap1"})
        return await jobs._submit_batch_no_orphan(_fake_submit())

    result, was_cancelled = asyncio.run(_go())
    assert was_cancelled is False
    assert result == ("batch-abc", {"cid_0": "chap1"})


def test_submit_batch_no_orphan_captures_result_on_cancel():
    """A cancel landing while the submit is in flight must NOT discard the
    result — the helper waits the (uncancellable) submit out and returns
    (result, was_cancelled=True) instead of losing the batch id."""
    from app import jobs

    async def _go():
        started = asyncio.Event()
        release = asyncio.Event()

        async def _fake_submit():
            started.set()
            await release.wait()          # stand in for the in-flight HTTP submit
            return ("batch-xyz", {"cid_0": "chap1"})

        captured: dict = {}

        async def _wrapped():
            captured["ret"] = await jobs._submit_batch_no_orphan(_fake_submit())

        task = asyncio.ensure_future(_wrapped())
        await started.wait()               # submit is now "in flight"
        task.cancel()                      # user hits Cancel mid-submit
        await asyncio.sleep(0.02)          # let the cancel reach the shielded await
        release.set()                      # the uncancellable submit completes
        await task                         # _wrapped finishes (helper returned)
        return captured["ret"]

    result, was_cancelled = asyncio.run(_go())
    assert was_cancelled is True
    assert result == ("batch-xyz", {"cid_0": "chap1"})


def test_honor_cancel_after_submit_cancels_provider_and_raises():
    """After a cancel-during-submit the just-billed batch is cancelled at the
    provider, the job + batch are marked cancelled, and CancelledError is
    re-raised so the cancellation propagates through the normal path."""
    from app import jobs

    cancel_calls: list = []

    class _Runner:
        def __init__(self):
            self.batch: list = []
            self.state: list = []

        async def set_batch_state(self, epub_id, **kw):
            self.batch.append((epub_id, kw))

        async def set_state(self, job_id, **kw):
            self.state.append((job_id, kw))

    runner = _Runner()

    def _fake_cancel(provider, pbid, key):
        cancel_calls.append((provider, pbid, key))

    async def _go():
        with patch.object(jobs, "cancel_batch_provider", _fake_cancel):
            await jobs._honor_cancel_after_submit(
                runner, "job-1", "epub-1", "anthropic", "batch-xyz", "key-1")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_go())

    assert cancel_calls == [("anthropic", "batch-xyz", "key-1")]
    assert any(kw.get("status") == "cancelled" for _, kw in runner.batch)
    assert any(kw.get("status") == "cancelled" for _, kw in runner.state)


# ── End-to-end: cancel mid-submit through translate_book_batch_job ─────────


def test_cancel_during_submit_persists_and_cancels_batch(tmp_path, make_runner):
    """The billed batch id is persisted (not orphaned), the batch is cancelled
    at the provider, and the job ends cancelled instead of polling to a
    completion the user paid for but cancelled."""
    from app import jobs
    from app.storage import BookPaths

    epub_id = "cancel-mid-submit"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Kapitel 1")]))

    fake_paths = BookPaths(epub_id=epub_id, root=book_root)

    submit_entered = threading.Event()
    release_submit = threading.Event()
    saved_meta: list = []
    provider_cancels: list = []

    def fake_submit(*a, **k):
        # Runs in the to_thread worker: signal "in flight", then block until the
        # test has issued the cancel — mimicking an HTTP submit that completes
        # AFTER task.cancel() (the worker itself is uncancellable).
        submit_entered.set()
        release_submit.wait(timeout=5)
        return ("billed-batch-id", {"chapter_0000": "chap1"})

    def fake_save(paths, meta):
        saved_meta.append(dict(meta))

    def fake_cancel(provider, pbid, key):
        provider_cancels.append((provider, pbid, key))

    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.submit_batch_job", side_effect=fake_submit), \
             patch("app.jobs.save_batch_metadata", side_effect=fake_save), \
             patch("app.jobs.cancel_batch_provider", side_effect=fake_cancel), \
             patch("app.prompt_record.write_batch_translate_prompt_record"):
            task = asyncio.ensure_future(jobs.translate_book_batch_job(
                runner, job_id="test-job-id", epub_id=epub_id,
                target_language="svenska",
                model="mistral/mistral-large-latest",
                glossary_mode="single"))
            # Wait until the submit worker is genuinely in flight, then cancel.
            await asyncio.to_thread(submit_entered.wait, 5)
            task.cancel()
            await asyncio.sleep(0.05)       # let the cancel reach the shielded await
            release_submit.set()            # the uncancellable submit now completes
            with pytest.raises(asyncio.CancelledError):
                await task
        return await runner.get_batch_state(epub_id)

    batch_state = asyncio.run(_run())

    # The billed batch id was persisted (not orphaned)...
    assert any(m.get("provider_batch_id") == "billed-batch-id" for m in saved_meta), \
        "provider_batch_id must be persisted even when cancel lands mid-submit"
    # ...the just-billed batch was cancelled at the provider...
    assert provider_cancels == [("mistral", "billed-batch-id", "fake-key")]
    # ...and the job/batch ended cancelled, not polling.
    assert batch_state.get("status") == "cancelled"
