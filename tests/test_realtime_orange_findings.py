"""Bug-hunt findings F7, F10 and F11 — the remaining 🟠 in part 1.

**F7** — the critic phase had zero cancellation checks. `asyncio.gather`
launches every chapter at once and the semaphore only queues them, so a
cancel during "Reviewing translation…" still paid for all N critic calls.

**F10** — polish's terminal `cost_usd`. The per-chapter milestone merges
`_running_cost_kwargs()` into the job row's `cost_usd` column, and the polish
completion then read that same column back as `prior_cost_usd`, documented as
"the translate phase's spend". Standalone polish therefore reported ≈2× its
real cost; the inline translate→polish flow lost the translate total to the
first polish milestone and reported ≈2× the polish cost instead.

**F11** — the one-job-per-book guard is a read. Three handlers ran it and then
scheduled the task without claiming the slot, so a double-click produced two
handler invocations that both saw a free book. `_handle_start_polish_batch`
had since grown the claim on its own; `start_polish`, `start_polish_preview`
and `start_preview` had not.
"""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest


# ── F7: the critic phase stops spending when the job is cancelled ───────


def _critic_work(n: int = 6):
    return [(f"ch{i}", f"html/ch{i}.xhtml", b"<html><body><p>draft</p></body></html>")
            for i in range(n)]


def test_critic_phase_stops_calling_after_a_cancel(
    tmp_path: Path, make_runner,
) -> None:
    """Cancel lands while the phase is running: the chapters that have not
    yet acquired a semaphore slot must not reach the model."""
    from app import jobs
    from app.storage import BookPaths

    root = tmp_path / "book"
    (root / "polish_chapters").mkdir(parents=True)
    paths = BookPaths(epub_id="critic-cancel", root=root)
    doc_items = _critic_work()
    source_by_id = {cid: b"<html><body><p>source</p></body></html>"
                    for cid, _n, _c in doc_items}

    runner = make_runner()
    called: list[str] = []

    async def _critic(*_a, **_kw):
        called.append("x")
        if len(called) == 2:
            # Second chapter through: the user hits cancel.
            await runner.cancel("critic-job")
        return _FakeCritic()

    async def _go():
        await runner.start()
        return await jobs._run_critic_for_all_chapters(
            runner=runner, job_id="critic-job", paths=paths,
            doc_items=doc_items, source_by_chapter_id=source_by_id,
            landmarks_map={}, glossary_dict=None, target_language="svenska",
            max_concurrency=1,
        )

    with (
        patch("app.jobs.critic_chapter", side_effect=_critic),
        patch("app.jobs.load_persisted_critic", return_value=None),
        patch("app.jobs.persist_critic"),
        patch("app.jobs.record_critic_result"),
        patch("app.jobs.critic_config", return_value=_cfg()),
    ):
        results = asyncio.run(_go())

    assert len(called) == 2, (
        f"critic ran {len(called)}× for {len(doc_items)} chapters — the cancel "
        "check did not stop the phase"
    )
    # The phase still returns a verdict per chapter; the skipped ones are None,
    # which downstream routing already treats as "no critic decision".
    assert len(results) == len(doc_items)


def test_critic_phase_runs_everything_when_not_cancelled(
    tmp_path: Path, make_runner,
) -> None:
    """The cancel check must not cost a chapter on the normal path."""
    from app import jobs
    from app.storage import BookPaths

    root = tmp_path / "book"
    (root / "polish_chapters").mkdir(parents=True)
    paths = BookPaths(epub_id="critic-ok", root=root)
    doc_items = _critic_work(4)
    source_by_id = {cid: b"<html><body><p>source</p></body></html>"
                    for cid, _n, _c in doc_items}
    runner = make_runner()
    called: list[str] = []

    async def _critic(*_a, **_kw):
        called.append("x")
        return _FakeCritic()

    async def _go():
        await runner.start()
        return await jobs._run_critic_for_all_chapters(
            runner=runner, job_id="ok-job", paths=paths,
            doc_items=doc_items, source_by_chapter_id=source_by_id,
            landmarks_map={}, glossary_dict=None, target_language="svenska",
        )

    with (
        patch("app.jobs.critic_chapter", side_effect=_critic),
        patch("app.jobs.load_persisted_critic", return_value=None),
        patch("app.jobs.persist_critic"),
        patch("app.jobs.record_critic_result"),
        patch("app.jobs.critic_config", return_value=_cfg()),
    ):
        asyncio.run(_go())

    assert len(called) == len(doc_items)


class _FakeCritic:
    decision = "skip"
    decision_reason = "clean"
    issues: list = []


def _cfg():
    from app.critic import critic_config

    cfg = critic_config()
    from dataclasses import replace

    return replace(cfg, disabled=False)


# ── F10: the polish completion adds the translate phase, not itself ─────


def test_polish_completion_reads_translate_cost_not_the_live_column() -> None:
    """`cost_usd` is a hot column the per-chapter milestone overwrites with
    the POLISH run's running total. Reading it back as `prior_cost_usd`
    double-counted standalone polish and lost the translate spend inline.
    The prior now travels in its own `translate_cost_usd` extra key."""
    from app import jobs

    src = inspect.getsource(jobs._run_polish_chapter_loop_and_build)
    assert 'prior_cost_usd=_job_state.get("translate_cost_usd")' in src
    assert 'prior_cost_usd=_job_state.get("cost_usd")' not in src, (
        "the polish completion is reading the live running-cost column again"
    )


def test_translate_done_writes_both_keys() -> None:
    """The live cost line still needs `cost_usd`; the completion needs a copy
    the polish milestones cannot overwrite. Both are written at the handoff."""
    from app import jobs

    src = inspect.getsource(jobs._run_translate_chapter_loop_and_build)
    assert '"cost_usd": _cost_usd, "translate_cost_usd": _cost_usd' in src


def test_translate_cost_usd_survives_a_polish_milestone_write(
    tmp_path: Path, make_runner,
) -> None:
    """The behavioural half: `translate_cost_usd` is a long-tail `extra` key,
    so the hot-column writes the polish loop makes cannot touch it."""
    async def _go():
        runner = make_runner()
        await runner.start()
        await runner.set_state("j1", cost_usd=1.25, translate_cost_usd=1.25)
        # …polish milestones overwrite the hot column, repeatedly.
        for running in (0.10, 0.40, 0.90):
            await runner.set_state("j1", cost_usd=running)
        return await runner.get_state("j1")

    state = asyncio.run(_go())
    assert state["cost_usd"] == 0.90
    assert state["translate_cost_usd"] == 1.25


# ── F11: the book slot is claimed before the task is scheduled ──────────


@pytest.mark.parametrize("handler", [
    "_handle_start_polish",
    "_handle_start_polish_batch",
    "_handle_start_polish_preview",
    "_handle_start_preview",
])
def test_start_handlers_claim_the_book_slot(handler: str) -> None:
    """`_refuse_if_book_busy` only READS. Without a synchronous write, two
    handler invocations from one double-click both see a free book and two
    paid jobs run against the same directory."""
    from cli import sidecar

    fn = getattr(sidecar, handler, None)
    assert fn is not None, f"{handler} not found — has it been renamed?"
    src = inspect.getsource(fn)
    assert 'status="running"' in src, (
        f"{handler} schedules its task without claiming the book slot (F11)"
    )


def test_preview_jobs_do_not_refuse_their_own_claim() -> None:
    """The claim is only safe because the in-task concurrency block now
    compares the blocking job_id against its own. Drop that and every preview
    refuses itself — a much louder bug than the race it fixes."""
    from app import jobs

    for fn in (jobs.preview_chapter_job, jobs.polish_preview_job):
        src = inspect.getsource(fn)
        assert "if blocking_job and blocking_job != job_id:" in src, (
            f"{fn.__name__} would refuse the slot its own handler claimed"
        )
