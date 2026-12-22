"""A cancel is not instant AT THE PROVIDER, and Libyx used to stop watching.

WHAT THIS PROTECTS. Pressing Cancel wrote the terminal `cancelled` into
`batch_state` at once. `cancelled` is not in `_ACTIVE_BATCH_STATUSES`, so the
poll loop dropped the row on its next tick and never asked the provider
anything again — while the provider was still holding every request that had
finished before the cancel, and publishes them only when the batch reaches a
terminal state of its own.

Reported from the app: a 30-request OpenAI batch at **29 completed, 0 failed**
when the user pressed Cancel to finish the last chapter in realtime instead. It
then sat at `cancelling` for over half an hour — against a documented "up to ten
minutes" — with `output_file_id` still null. Twenty-nine paid chapters, and
nobody watching for them.

The shape of the fix, and what each piece is for:

  1. `STATUS_CANCELLING` — every provider has this in-between state and every
     one of them was folded into `STATUS_FAILED`. That was harmless while
     nothing waited for the answer and wrong the moment something did.
  2. The local row goes to `cancelling`, not `cancelled`, when the provider is
     holding finished work — so the poll loop keeps it.
  3. The poll loop asks until the provider settles, then writes `cancelled`,
     which is the state the Library offers Recover on. It does NOT finalize:
     the user pressed Cancel to stop, and the money is safe either way.
"""
from __future__ import annotations

import asyncio
import types

from app import batch_providers as bp


# ── 1. The in-between state has its own name, for every provider ────────────
#
# Anthropic and OpenAI split the mapping out of the retrieve for the reason
# `_anthropic_status_of`'s docstring gives — "the provider's vocabulary is the
# thing that must not exist in two copies". Gemini and Mistral keep theirs
# inline, so those two are driven through `_check_*` with a fake client, which
# tests the same code either way.


def test_openai_still_cancelling_is_not_reported_as_failed():
    assert bp._openai_status_of(
        types.SimpleNamespace(status="cancelling")) == bp.STATUS_CANCELLING
    assert bp._openai_status_of(
        types.SimpleNamespace(status="cancelled")) == bp.STATUS_FAILED


def test_anthropic_still_cancelling_is_not_reported_as_failed():
    assert bp._anthropic_status_of(
        types.SimpleNamespace(processing_status="canceling")) == bp.STATUS_CANCELLING
    assert bp._anthropic_status_of(
        types.SimpleNamespace(processing_status="canceled")) == bp.STATUS_FAILED


def test_mistral_still_cancelling_is_not_reported_as_failed(monkeypatch):
    def _client(_key, status):
        jobs_api = types.SimpleNamespace(
            get=lambda job_id: types.SimpleNamespace(status=status))
        return types.SimpleNamespace(batch=types.SimpleNamespace(jobs=jobs_api))

    monkeypatch.setattr(bp, "_mistral_client",
                        lambda k: _client(k, "CANCELLATION_REQUESTED"))
    assert bp._check_mistral("b", "k") == bp.STATUS_CANCELLING
    monkeypatch.setattr(bp, "_mistral_client", lambda k: _client(k, "CANCELLED"))
    assert bp._check_mistral("b", "k") == bp.STATUS_FAILED


def test_gemini_still_cancelling_is_not_reported_as_failed(monkeypatch):
    def _client(_key, state):
        batches = types.SimpleNamespace(
            get=lambda name: types.SimpleNamespace(
                state=types.SimpleNamespace(name=state)))
        return types.SimpleNamespace(batches=batches)

    monkeypatch.setattr(bp, "_gemini_client",
                        lambda k: _client(k, "JOB_STATE_CANCELLING"))
    assert bp._check_gemini("b", "k") == bp.STATUS_CANCELLING
    monkeypatch.setattr(bp, "_gemini_client",
                        lambda k: _client(k, "JOB_STATE_CANCELLED"))
    assert bp._check_gemini("b", "k") == bp.STATUS_FAILED


# ── 2. The row stays in the poll scan ───────────────────────────────────────

def test_cancelling_is_a_polled_status():
    from app.job_runner import _ACTIVE_BATCH_STATUSES
    assert "cancelling" in _ACTIVE_BATCH_STATUSES, (
        "the poll loop reads this tuple; without `cancelling` in it the row is "
        "dropped the moment the user presses Cancel"
    )


# ── 3. The poll loop asks until it settles, then stops ──────────────────────

def _runner(tmp_path):
    from app.job_runner import JobRunner
    return JobRunner(str(tmp_path / "state.db"))


def _drive_poll(tmp_path, monkeypatch, *, provider_answers: list[str]) -> list[dict]:
    """Run poll_batch_jobs once per answer; return the batch rows after each."""
    from app import jobs

    seen: list[dict] = []
    answers = iter(provider_answers)

    monkeypatch.setattr(jobs, "get_api_key", lambda p: "k")
    monkeypatch.setattr(jobs, "check_batch_status",
                        lambda p, b, k: next(answers))
    monkeypatch.setattr(jobs, "batch_progress", lambda p, b, k: None)

    async def _run():
        runner = _runner(tmp_path)
        await runner.start()
        await runner.set_state("j1", status="cancelled", epub_id="e1")
        await runner.set_batch_state(
            "e1", job_id="j1", status="cancelling", kind="translate",
            provider="openai", provider_batch_id="batch_x",
            next_check_at=0, poll_step=0, total_chapters=30,
        )
        await runner.cancel("j1")
        for _ in provider_answers:
            await jobs.poll_batch_jobs(runner)
            row = await runner.get_batch_state("e1")
            seen.append(dict(row or {}))
            # Make the next tick due immediately.
            await runner.set_batch_state("e1", next_check_at=0)
        await runner.stop()

    asyncio.run(_run())
    return seen


def test_the_poll_keeps_asking_while_the_provider_is_still_cancelling(
        tmp_path, monkeypatch):
    rows = _drive_poll(tmp_path, monkeypatch,
                       provider_answers=[bp.STATUS_CANCELLING] * 3)
    assert [r["status"] for r in rows] == ["cancelling"] * 3, (
        "the row must stay in the poll scan until the provider settles"
    )


def test_a_cancelled_job_does_not_short_circuit_its_own_cancelling_batch(
        tmp_path, monkeypatch):
    """The poll loop skips batches whose job the user cancelled — which is every
    batch in this state. Without the exception the first tick would write the
    terminal `cancelled` and stop the watch, which is the bug."""
    rows = _drive_poll(tmp_path, monkeypatch,
                       provider_answers=[bp.STATUS_CANCELLING])
    assert rows[0]["status"] == "cancelling"
    assert rows[0].get("last_provider_status") == bp.STATUS_CANCELLING, (
        "the provider was never actually asked"
    )


def test_once_the_provider_settles_the_row_becomes_recoverable_cancelled(
        tmp_path, monkeypatch):
    rows = _drive_poll(tmp_path, monkeypatch,
                       provider_answers=[bp.STATUS_CANCELLING, bp.STATUS_FAILED])
    assert [r["status"] for r in rows] == ["cancelling", "cancelled"]


def test_settling_does_not_finalize_the_book_behind_the_users_back(
        tmp_path, monkeypatch):
    """The user pressed Cancel to STOP. Assembling the book anyway would
    override that — and the money is safe either way, because a provider keeps a
    finished batch's output for weeks. What was missing was the watching, not
    the assembly."""
    rows = _drive_poll(tmp_path, monkeypatch,
                       provider_answers=[bp.STATUS_COMPLETED])
    assert rows[0]["status"] == "cancelled", (
        "a settled cancel must not become ready_to_finalize"
    )
    assert not rows[0].get("finalized_at")


# ── 4. Which terminal state Cancel writes ───────────────────────────────────
#
# `cancelling` is only worth entering when there is something to come back for.
# A batch cancelled while it was still queued has nothing finished at the
# provider, and keeping it in the poll scan would spend requests on a row whose
# answer cannot change anything.

def _cancel_source() -> str:
    from pathlib import Path
    return (Path(__file__).resolve().parents[1] / "cli/sidecar.py").read_text(
        encoding="utf-8")


def test_cancel_waits_only_when_the_provider_may_be_holding_something():
    src = _cancel_source()
    fn = src[src.index("async def _handle_cancel("):]
    fn = fn[: fn.index("\nasync def ", 1)]
    assert '"cancelling" if (provider_batch_id and _may_hold_work)' in fn, (
        "Cancel must choose between waiting for the provider and stopping dead"
    )
    assert '(batch.get("batch_progress") or {}).get("completed")' in fn, (
        "the choice must read the provider's own count, not merely the batch id"
    )
    assert "reports_live_progress(provider)" in fn, (
        "…and must know whether that count is capable of being non-zero yet — "
        "see test_a_frozen_zero_is_not_read_as_an_empty_batch"
    )


def test_a_frozen_zero_is_not_read_as_an_empty_batch():
    """The original fix read `completed == 0` as "nothing to come back for".

    That is true on OpenAI and Mistral, whose counts move during the run. On
    Anthropic every count but `processing` is zero until the batch has ENDED,
    and Google reports no counts at all — so on those two the zero was silence
    being read as an answer, and every Anthropic cancel took the terminal path
    the `cancelling` state exists to prevent. The provider that can never escape
    the bug is the one the default sends most books to.
    """
    from app.batch_providers import reports_live_progress

    def decides_to_wait(provider: str, completed: int) -> bool:
        """The expression in `_handle_cancel`, with a batch id present."""
        return bool(completed) or not reports_live_progress(provider)

    # The two the fix is for: a zero means "not readable", so keep watching.
    assert decides_to_wait("anthropic", 0)
    assert decides_to_wait("google", 0)
    # …and the two it must not change: a zero there is a real, empty batch.
    assert not decides_to_wait("openai", 0)
    assert not decides_to_wait("mistral", 0)
    # A non-zero count still waits everywhere — the original 29-of-30 incident.
    for provider in ("anthropic", "google", "openai", "mistral"):
        assert decides_to_wait(provider, 29), provider


def _drive_user_cancelled_batch(tmp_path, monkeypatch, *, provider: str,
                                batch_progress: dict | None) -> str | None:
    """A row still `polling` whose job the user cancelled — the poll loop's own
    cancel door, which is reached when the cancel did not come through the
    sidecar handler. Returns the status it wrote."""
    from app import jobs

    monkeypatch.setattr(jobs, "get_api_key", lambda p: "k")
    monkeypatch.setattr(jobs, "cancel_batch_provider", lambda p, b, k: None)

    async def _run():
        runner = _runner(tmp_path)
        await runner.start()
        await runner.set_state("j1", status="running", epub_id="e1")
        fields = {"batch_progress": batch_progress} if batch_progress else {}
        await runner.set_batch_state(
            "e1", job_id="j1", status="polling", kind="translate",
            provider=provider, provider_batch_id="batch_x",
            next_check_at=0, poll_step=0, total_chapters=30, **fields,
        )
        await runner.cancel("j1")
        await jobs.poll_batch_jobs(runner)
        row = await runner.get_batch_state("e1")
        await runner.stop()
        return (row or {}).get("status")

    return asyncio.run(_run())


def test_the_poll_loop_keeps_watching_an_anthropic_batch_it_cancels(
        tmp_path, monkeypatch):
    """Anthropic's snapshot says `completed: 0` for the whole run, so this door
    wrote the terminal `cancelled` on every Anthropic cancel and stopped the
    watch — forfeiting results that were already paid for."""
    status = _drive_user_cancelled_batch(
        tmp_path, monkeypatch, provider="anthropic",
        batch_progress={"total": 30, "completed": 0, "succeeded": 0, "failed": 0})
    assert status == "cancelling"


def test_the_poll_loop_still_stops_dead_on_an_empty_openai_batch(
        tmp_path, monkeypatch):
    """OpenAI's zero is a real zero. Keeping that row in the scan would spend
    polls on an answer that cannot change anything."""
    status = _drive_user_cancelled_batch(
        tmp_path, monkeypatch, provider="openai",
        batch_progress={"total": 30, "completed": 0, "succeeded": 0, "failed": 0})
    assert status == "cancelled"


def test_the_poll_loop_waits_for_a_partly_finished_openai_batch(
        tmp_path, monkeypatch):
    status = _drive_user_cancelled_batch(
        tmp_path, monkeypatch, provider="openai",
        batch_progress={"total": 30, "completed": 29, "succeeded": 29, "failed": 0})
    assert status == "cancelling"


def test_a_google_batch_that_has_never_reported_counts_is_still_watched(
        tmp_path, monkeypatch):
    """Google reports no counts at all, so there is no snapshot to read — the
    absent dict used to reach the same `or 0` and the same forfeit."""
    status = _drive_user_cancelled_batch(
        tmp_path, monkeypatch, provider="google", batch_progress=None)
    assert status == "cancelling"


def test_the_poll_loops_own_cancel_path_makes_the_same_choice():
    """`poll_batch_jobs` has its own cancelled-by-user branch that also writes a
    terminal state. Fixing only the sidecar handler would leave the forfeit
    reachable by the other door."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "app/jobs.py").read_text(
        encoding="utf-8")
    fn = src[src.index("async def poll_batch_jobs("):]
    fn = fn[: fn.index("\nasync def ", 1)]
    assert "reports_live_progress(provider)" in fn
    assert '"cancelling" if (provider_batch_id and may_hold_work)' in fn


def test_a_second_cancel_does_not_stop_the_watch():
    """`cancelling` joined the active set, so the ownership guard would let a
    second Cancel press through — and it would write the terminal `cancelled`,
    undoing the whole point."""
    src = _cancel_source()
    fn = src[src.index("async def _handle_cancel("):]
    fn = fn[: fn.index("\nasync def ", 1)]
    assert 'batch.get("status") != "cancelling"' in fn


# ── 5. What the dialog says before you press it ─────────────────────────────

def test_the_cancel_dialog_names_what_the_provider_has_already_done():
    from pathlib import Path
    import json
    root = Path(__file__).resolve().parents[1]
    main = (root / "src/main.ts").read_text(encoding="utf-8")
    en = json.loads((root / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert "cancelBatch.providerDone" in en, "the string is missing"
    for token in ("{{done}}", "{{total}}"):
        assert token in en["cancelBatch.providerDone"], token
    fn = main[main.index("async function cancelJob("):]
    fn = fn[: fn.index("\n}\n")]
    assert 't("cancelBatch.providerDone", { done, total })' in fn, (
        "the dialog still says only that billing continues, without saying how "
        "much has already been billed"
    )
    assert "lastBatchProgress?.counts?.completed" in fn, (
        "the count must come from the provider's own reading"
    )
