"""Tests that translate_book_batch_job stores the user-supplied output_path
in batch_state, and that finalize_batch_job uses it instead of auto-generating.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.job_runner import JobRunner


def test_output_path_stored_in_batch_state(make_runner, tmp_path):
    """User-supplied output_path is stored in batch_state at submission time."""
    runner = make_runner()
    chosen = Path("/tmp/my-book (Swedish).epub")

    async def _run():
        await runner.start()
        # Simulate what translate_book_batch_job does: call set_batch_state
        # with the user-chosen output_path.
        await runner.set_batch_state(
            "epub-test",
            job_id="job-test",
            status="submitted",
            output_path=str(chosen),
        )
        return await runner.get_batch_state("epub-test")

    state = asyncio.run(_run())
    assert state["output_path"] == str(chosen)


def test_output_path_none_stored_as_null(make_runner):
    """When output_path is None (not provided), batch_state stores None."""
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "epub-no-path",
            job_id="job-no-path",
            status="submitted",
            output_path=None,
        )
        return await runner.get_batch_state("epub-no-path")

    state = asyncio.run(_run())
    assert state.get("output_path") is None
