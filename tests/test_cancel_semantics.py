"""Cancel-semantics fixes from the 2026-06-10 audit (H2 + H3).

H2 — _handle_cancel cancelled the epub's batch row with no ownership or
status check: batch_state is keyed by epub_id and rows persist after
terminal states, so cancelling a later job on the same book could kill an
in-flight paid batch owned by a different job, or overwrite a terminal
'finalized' row (erasing the unseen completion banner).

H3 — finalize_polish_batch_job checked is_cancelled only at entry; a
cancel during the chapter loop kept spending on realtime rescue and the
completion write later overwrote the user's 'cancelled' with 'complete'.
The loop now has the same per-chapter check as the translate finalizer.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


# ── H2: _handle_cancel ownership + status guard ──────────────────────────────


async def _seed_job_and_batch(
    runner, *,
    epub_id: str = "ep1",
    batch_owner_job: str = "job-owner",
    batch_status: str = "polling",
    cancelling_job: str | None = None,
) -> None:
    await runner.start()
    await runner.set_batch_state(
        epub_id,
        job_id=batch_owner_job,
        status=batch_status,
        kind="translate",
        provider="mistral",
        provider_batch_id="batch-x",
        model="mistral/mistral-large-latest",
        target_language="Swedish",
        submitted_at=time.time(),
    )
    for jid in {batch_owner_job, cancelling_job or batch_owner_job}:
        await runner.set_state(jid, epub_id=epub_id, status="running")


def test_cancel_of_other_job_leaves_foreign_batch_untouched(make_runner):
    """Cancelling a different job on the same book must not cancel the
    batch at the provider nor flip the batch row."""
    async def _run():
        runner = make_runner()
        await _seed_job_and_batch(
            runner, batch_owner_job="job-owner", cancelling_job="job-other")

        from cli.sidecar import _handle_cancel
        provider_cancel = MagicMock()
        with (
            patch("app.batch_providers.cancel_batch_provider", provider_cancel),
            patch("app.batch_providers.get_api_key", return_value="k"),
        ):
            await _handle_cancel(runner, {}, {"job_id": "job-other"})

        provider_cancel.assert_not_called()
        batch = await runner.get_batch_state("ep1")
        assert batch.get("status") == "polling"
        # The cancelled job itself still gets its terminal status.
        state = await runner.get_state("job-other")
        assert state.get("status") == "cancelled"

    asyncio.run(_run())


def test_cancel_leaves_terminal_batch_untouched(make_runner):
    """A finalized batch row must not be overwritten with 'cancelled' —
    that erased the unseen completion banner."""
    async def _run():
        runner = make_runner()
        await _seed_job_and_batch(
            runner, batch_owner_job="job-1", batch_status="finalized")

        from cli.sidecar import _handle_cancel
        provider_cancel = MagicMock()
        with (
            patch("app.batch_providers.cancel_batch_provider", provider_cancel),
            patch("app.batch_providers.get_api_key", return_value="k"),
        ):
            await _handle_cancel(runner, {}, {"job_id": "job-1"})

        provider_cancel.assert_not_called()
        batch = await runner.get_batch_state("ep1")
        assert batch.get("status") == "finalized"

    asyncio.run(_run())


def test_cancel_of_owning_job_cancels_active_batch(make_runner):
    """Happy path unchanged: the owning job's cancel reaches the provider
    and flips the batch row."""
    async def _run():
        runner = make_runner()
        await _seed_job_and_batch(
            runner, batch_owner_job="job-1", batch_status="polling")

        from cli.sidecar import _handle_cancel
        provider_cancel = MagicMock()
        with (
            patch("app.batch_providers.cancel_batch_provider", provider_cancel),
            patch("app.batch_providers.get_api_key", return_value="k"),
        ):
            await _handle_cancel(runner, {}, {"job_id": "job-1"})

        provider_cancel.assert_called_once_with("mistral", "batch-x", "k")
        batch = await runner.get_batch_state("ep1")
        assert batch.get("status") == "cancelled"

    asyncio.run(_run())


# ── H3: per-chapter cancel check in finalize_polish_batch_job ───────────────


def test_polish_finalize_cancel_mid_loop_stops_and_stays_cancelled(
        tmp_path, make_runner):
    """Cancel arriving after the entry check must stop the chapter loop
    before any polish is applied, and the job must END as 'cancelled' —
    not be overwritten by the completion write."""
    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths, safe_id

    epub_id = "polish-cancel-test"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()

    landmarks = [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    (book_root / "source.epub").write_bytes(build_epub_with_landmarks(landmarks))
    # Translated chapter on disk → chapter_iter has one entry.
    (book_root / "chapters" / f"{safe_id('chap1')}.xhtml").write_text(
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<p>Översatt utkast.</p></body></html>",
        encoding="utf-8",
    )

    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    # Batch result present (unparseable → would normally go to rescue):
    # keeps the chapter "received" so the D-084 miss-ratio guard passes.
    fetch = BatchFetchResult(
        text_by_custom_id={"c1": "not json"}, usage_records=[])

    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            epub_id,
            kind="polish",
            status="ready_to_finalize",
            provider="anthropic",
            provider_batch_id="batch-pc",
            model="claude-sonnet-4-6",
            target_language="Swedish",
            job_id="job-pc",
            custom_id_map={"c1": "chap1"},
        )
        # Entry check sees not-cancelled; every later check sees cancelled —
        # simulates the user pressing Cancel during fetch/parse.
        runner.is_cancelled = AsyncMock(
            side_effect=itertools.chain([False], itertools.repeat(True)))

        with (
            patch("app.jobs.book_paths", return_value=fake_paths),
            patch("app.jobs.get_api_key", return_value="fake-key"),
            patch("app.jobs.fetch_batch_results", return_value=fetch),
            patch("app.jobs._polish_single_block",
                  new=AsyncMock(side_effect=AssertionError(
                      "rescue must not run after cancel"))),
        ):
            return await jobs.finalize_polish_batch_job(
                runner, job_id="job-pc", epub_id=epub_id)

    result = asyncio.run(_run())

    assert result.get("status") == "cancelled", result
    assert result.get("chapters_completed") == 0

    async def _check():
        state = await runner.get_state("job-pc")
        batch = await runner.get_batch_state(epub_id)
        return state, batch

    state, batch = asyncio.run(_check())
    assert state.get("status") == "cancelled"
    assert batch.get("status") == "cancelled"
    # No polish output written.
    polish_dir = book_root / "polish_chapters"
    assert not polish_dir.exists() or not list(polish_dir.iterdir())
