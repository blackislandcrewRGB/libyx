"""T6 — quit mid-batch, reopen, and the run picks itself back up.

The batch screen tells the user their paid work is safe at the provider and
that they may quit. That promise had never been rehearsed end to end, which is
why the UI copy carried a hedge ("quit-and-reopen pickup isn't fully verified
yet"). These tests rehearse the part a test can reach: the state handover
across a shutdown, which is the whole of the mechanism on Libyx's side.

The chain being verified, in order:

  1. graceful quit  → `JobRunner.stop()` flips running → interrupted
                      (covered by test_job_runner.py; the starting point here)
  2. reopen         → `JobRunner.start()` re-promotes the interrupted job whose
                      batch is still live at the provider, back to
                      running/batch_polling — D-110, app/job_runner.py:400
  3. the poller     → `scan_active_batches()` still returns that batch, so
                      `_poll_loop` resumes checking it
  4. the finalize   → the destination the user picked survives in batch_state,
                      so the rebuilt EPUB lands where they asked

What is deliberately NOT claimed here: no provider is contacted, and no real
process is killed. A live rehearsal against a real batch remains the only proof
of the whole loop. These tests prove that nothing on Libyx's side forgets.
"""

from __future__ import annotations

import asyncio

import aiosqlite
import pytest


def run(coro):
    return asyncio.run(coro)


async def _status_on_disk(db_path: str, job_id: str) -> str:
    """Read a job's status without a JobRunner — i.e. as the shut-down app left
    it, before start() gets its chance to repair anything."""
    async with aiosqlite.connect(db_path) as conn:
        cur = await conn.execute(
            "SELECT status FROM job_state WHERE job_id = ?", (job_id,))
        row = await cur.fetchone()
        return row[0] if row else ""


async def _seed_live_batch(runner, *, job_id: str, epub_id: str,
                           batch_status: str = "polling",
                           output_path: str = "/tmp/Book (Swedish).epub") -> None:
    """A translate batch mid-flight: job running, work sitting at the provider."""
    await runner.set_state(
        job_id, status="running", phase="batch_polling",
        epub_id=epub_id, provider_batch_id="batch_abc123",
        model="mistral/mistral-large-latest", target_language="Swedish",
    )
    await runner.set_batch_state(
        epub_id, job_id=job_id, status=batch_status, kind="translate",
        provider="mistral", provider_batch_id="batch_abc123",
        submitted_at=1000.0, total_chapters=42, output_path=output_path,
    )


@pytest.mark.parametrize("batch_status", ["submitted", "polling", "ready_to_finalize"])
def test_quit_then_reopen_repromotes_live_batch(make_runner, tmp_path, batch_status):
    """Quit while the provider holds the book; reopening resumes the job.

    Parametrized over every batch status that means "the provider still owes us
    something". `ready_to_finalize` is in the list on purpose: that is the state
    a batch reaches when it completed while the app was closed, and it is the
    one where forgetting would cost the user the entire bill.
    """
    db_path = str(tmp_path / "runner.db")

    async def _first_session():
        runner = make_runner(db_path)
        await runner.start()
        await _seed_live_batch(runner, job_id="job-1", epub_id="book-1",
                               batch_status=batch_status)
        # The user quits Libyx.
        await runner.stop()

    async def _reopen():
        # Before start(): the shutdown left the job interrupted. This is the
        # state the frontend would read if start() did nothing — and reading it
        # is what would tell the user their run had died.
        assert await _status_on_disk(db_path, "job-1") == "interrupted"

        runner = make_runner(db_path)
        await runner.start()

        state = await runner.get_state("job-1")
        assert state["status"] == "running", (
            f"a batch still live at the provider ({batch_status}) came back as "
            f"{state['status']!r} — the run would look abandoned"
        )
        assert state["phase"] == "batch_polling"
        # And the poller must still see the batch, or the resumed job would sit
        # at 'running' for ever without anyone asking the provider anything.
        active = await runner.scan_active_batches()
        assert {b["epub_id"] for b in active} == {"book-1"}
        await runner.stop()

    run(_first_session())
    run(_reopen())


def test_reopen_leaves_a_finished_batch_interrupted(make_runner, tmp_path):
    """The mirror: a job whose batch is NOT live must stay interrupted.

    Re-promotion keyed on `provider_batch_id` alone would resurrect every batch
    job that ever ran, putting finished and failed runs back on the progress
    screen for ever. The guard is the batch_state status, and this is the test
    that would notice it being dropped.
    """
    db_path = str(tmp_path / "runner.db")

    async def _first_session():
        runner = make_runner(db_path)
        await runner.start()
        await _seed_live_batch(runner, job_id="job-done", epub_id="book-done",
                               batch_status="finalized")
        await runner.stop()

    async def _reopen():
        runner = make_runner(db_path)
        await runner.start()
        state = await runner.get_state("job-done")
        assert state["status"] == "interrupted", (
            "a finalized batch was resurrected as running"
        )
        await runner.stop()

    run(_first_session())
    run(_reopen())


def test_reopen_needs_a_provider_batch_id_to_repromote(make_runner, tmp_path):
    """A job with no recorded provider batch id is not resumed on a batch row alone.

    `submit_batch_job` writes the id onto the job row and the batch row in the
    same breath, so a job holding a live batch row but no id of its own is a
    torn write, not a resumable run — there is nothing to ask the provider
    about. The re-promotion requires both (app/job_runner.py:410), and this pins
    that: without it, a crash inside submit would come back as a running job
    that could never collect anything.
    """
    db_path = str(tmp_path / "runner.db")

    async def _first_session():
        runner = make_runner(db_path)
        await runner.start()
        await runner.set_state("job-torn", status="running", phase="submitting_batch",
                               epub_id="book-torn")   # no provider_batch_id
        await runner.set_batch_state(
            "book-torn", job_id="job-torn", status="polling", kind="translate",
            provider="mistral", provider_batch_id="batch_xyz",
        )
        await runner.stop()

    async def _reopen():
        runner = make_runner(db_path)
        await runner.start()
        state = await runner.get_state("job-torn")
        assert state["status"] == "interrupted", (
            "a job that never recorded a batch id was resumed anyway"
        )
        await runner.stop()

    run(_first_session())
    run(_reopen())


def test_output_destination_survives_the_quit(make_runner, tmp_path):
    """The file the user asked for is still where finalize will look for it.

    `finalize_batch_job` reads `output_path` off the batch metadata
    (app/jobs.py:9649) because the save dialog is shown at submit time and the
    user may well be absent when the results land. A quit between those two
    moments must not lose it — that is the difference between the EPUB
    appearing where they chose and appearing in the work folder.
    """
    db_path = str(tmp_path / "runner.db")
    chosen = "/Users/somebody/Books/The Night Caller (Swedish).epub"

    async def _first_session():
        runner = make_runner(db_path)
        await runner.start()
        await _seed_live_batch(runner, job_id="job-2", epub_id="book-2",
                               output_path=chosen)
        await runner.stop()

    async def _reopen():
        runner = make_runner(db_path)
        await runner.start()
        meta = await runner.get_batch_state("book-2")
        assert meta["output_path"] == chosen
        assert meta["provider_batch_id"] == "batch_abc123", (
            "without the provider's batch id there is nothing to collect"
        )
        assert meta["total_chapters"] == 42
        await runner.stop()

    run(_first_session())
    run(_reopen())


def test_finalize_writes_to_the_stored_destination():
    """The other half of the previous test: finalize must READ it back.

    Storing the path faithfully and then not consulting it is the same outcome
    for the user — the EPUB appears in the work folder instead of the place they
    chose in the save dialog, and after a reopen there is nobody watching to
    notice. `resolve_output_path` is the fallback for a batch that never
    recorded one, not the normal path.
    """
    import pathlib
    jobs = (pathlib.Path(__file__).resolve().parents[1] / "app" / "jobs.py"
            ).read_text(encoding="utf-8")
    finalize = jobs.split("async def finalize_batch_job(", 1)[1].split(
        "\nasync def ", 1)[0]
    assert '_stored_output_path = meta.get("output_path")' in finalize, (
        "finalize no longer reads the destination the user picked at submit"
    )
    assert "Path(_stored_output_path) if _stored_output_path" in finalize, (
        "the stored destination is read but not used"
    )
