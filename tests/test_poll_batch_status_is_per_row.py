"""`poll_batch_jobs` must read each row's OWN status in its second loop.

WHAT THIS PROTECTS. The function has three phases. Phase 1 walks every active
batch and binds `status = meta.get("status")` per row. Phase 3 walks the
*surviving candidates* and rebinds `epub_id` and `job_id` per row — but not
`status`. So the `if status == "cancelling"` decision at the heart of Phase 3
was reading whatever Phase 1 happened to leave behind: the status of the LAST
row in `metas`, which on a multi-batch install is a different book.

Every existing test that calls `poll_batch_jobs` seeds exactly one
`batch_state` row, where the leaked value and the correct value are the same
number. That is why nothing caught it. Two rows is the whole reproduction.

Today's blast radius is bounded by an accident of the query plan: `start()`
creates `idx_batch_state_status`, SQLite answers `WHERE status IN (?,?,?,?)`
through it in ascending status order, and `cancelling` sorts first of the four
active statuses — so the leaked value can only ever be *not* `cancelling` when
the row being decided *is*. That direction is the one tested below: a settled
cancelling batch takes the failure branch instead of becoming the recoverable
`cancelled` the Library offers Recover on.

The inverse — a non-cancelling batch wrongly read as cancelling, which would
mark a finished book cancelled and never assemble it — is unreachable only for
as long as that ordering holds. An `ORDER BY`, a compound index or an `ANALYZE`
would flip it to insertion order and make the bad direction live, with nothing
in the suite to notice. Hence a test that pins the binding itself, not the
ordering that currently protects it.
"""
from __future__ import annotations

import asyncio

from app import batch_providers as bp


def _drive_two_batches(tmp_path, monkeypatch, *, answers: dict[str, str]) -> dict:
    """Seed one `cancelling` and one `submitted` batch; poll once.

    Returns both `batch_state` rows keyed by epub_id. `answers` maps the
    provider batch id to the status the provider reports for it, so each row
    gets its own answer regardless of the order the poll visits them in.
    """
    from app import jobs
    from app.job_runner import JobRunner

    monkeypatch.setattr(jobs, "get_api_key", lambda p: "k")
    monkeypatch.setattr(jobs, "check_batch_status",
                        lambda p, b, k: answers[b])
    monkeypatch.setattr(jobs, "batch_progress", lambda p, b, k: None)
    monkeypatch.setattr(jobs, "batch_failure_reason", lambda p, b, k: None)

    async def _run():
        runner = JobRunner(str(tmp_path / "state.db"))
        await runner.start()

        # e1: the user pressed Cancel; the provider has not settled yet.
        await runner.set_state("j1", status="cancelled", epub_id="e1")
        await runner.set_batch_state(
            "e1", job_id="j1", status="cancelling", kind="translate",
            provider="openai", provider_batch_id="batch_x",
            next_check_at=0, poll_step=0, total_chapters=30,
        )
        await runner.cancel("j1")

        # e2: an untouched second book, still running. Its only job here is to
        # be the LAST row `metas` yields, so Phase 1 leaves ITS status behind.
        await runner.set_state("j2", status="running", epub_id="e2")
        await runner.set_batch_state(
            "e2", job_id="j2", status="submitted", kind="translate",
            provider="openai", provider_batch_id="batch_y",
            next_check_at=0, poll_step=0, total_chapters=10,
        )

        await jobs.poll_batch_jobs(runner)
        rows = {
            "e1": dict(await runner.get_batch_state("e1") or {}),
            "e2": dict(await runner.get_batch_state("e2") or {}),
        }
        await runner.stop()
        return rows

    return asyncio.run(_run())


def test_the_second_book_in_the_scan_does_not_decide_the_first_ones_cancel(
        tmp_path, monkeypatch):
    """A settled `cancelling` batch stays recoverable even with company.

    Before the fix this row took the STATUS_FAILED branch — because the leaked
    `status` said "submitted", the second book's — and landed on `failed`,
    which is terminal, out of the poll scan, and renders in the Library as a
    provider failure instead of a cancel the user can recover.
    """
    rows = _drive_two_batches(
        tmp_path, monkeypatch,
        answers={"batch_x": bp.STATUS_FAILED, "batch_y": bp.STATUS_PENDING},
    )
    assert rows["e1"]["status"] == "cancelled", (
        "the settled cancelling batch must reach `cancelled` — the state the "
        "Library offers Recover on — no matter what the other rows are doing"
    )
    assert rows["e2"]["status"] == "polling", (
        "the unrelated second book must be untouched by the first one's cancel"
    )


def test_ascending_status_order_is_what_currently_hides_the_leak():
    """Documents WHY one-row tests were enough to hide this for so long.

    `cancelling` sorting first among the active statuses is the only reason
    the dangerous direction is unreachable today. If this assertion ever
    fails, the leak's critical reading is live — check the Phase 3 binding.
    """
    from app.job_runner import _ACTIVE_BATCH_STATUSES
    assert min(_ACTIVE_BATCH_STATUSES) == "cancelling", (
        "the accident that bounds R18's blast radius has changed"
    )
