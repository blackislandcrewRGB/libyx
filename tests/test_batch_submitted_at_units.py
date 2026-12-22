"""Assert that batch_state.submitted_at is stored in Unix seconds (not ms).

The frontend restoreActiveBatchUI() multiplies submitted_at by 1000 to get
milliseconds for Date.now() comparison.  This test verifies the unit so an
off-by-1000 regression in job_runner.py would be caught before it reaches the UI.
"""
from __future__ import annotations

import asyncio
import time

from app.job_runner import JobRunner


def test_submitted_at_stored_in_seconds(make_runner):
    """batch_state.submitted_at is a Unix timestamp in seconds, not milliseconds."""
    runner = make_runner()
    before = time.time()

    async def _run():
        await runner.start()
        await runner.set_batch_state(
            "epub-ts-test",
            job_id="job-ts-test",
            status="submitted",
            submitted_at=time.time(),
        )
        return await runner.get_batch_state("epub-ts-test")

    state = asyncio.run(_run())
    after = time.time()

    val = state["submitted_at"]
    assert val is not None, "submitted_at must be set"
    # A Unix timestamp in seconds is ~1.7e9.  In milliseconds it would be ~1.7e12.
    # Assert we're in the seconds range (within a 5-second window of now).
    assert before <= val <= after + 1.0, (
        f"submitted_at={val} is not in seconds range [{before}, {after}]. "
        "If it's ~1000x larger, it was stored in milliseconds."
    )
    # Cross-check: the JS multiplier (val * 1000) produces a reasonable ms timestamp.
    js_ms = val * 1000
    assert js_ms > 1_700_000_000_000, f"val*1000={js_ms} doesn't look like a valid JS timestamp"
