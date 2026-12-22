"""F1 — a rescue abort must take its siblings with it.

Field report 2026-08-11 (Libyx 0.3.3, OpenRouter shared pool): two recoverable
aborts in one user's log kept firing ~253 and ~145 requests for ~30 minutes
each AFTER the job row said the job had finished. `asyncio.gather` propagates
the first exception immediately but leaves the other tasks running, and nothing
holds a reference to them afterwards — they simply keep working through their
own 10/30/60 s retry ladders against a provider the caller already gave up on.

The second-order cost is the one that trapped that user: the orphans keep the
provider's rate limit saturated, so the Resume they press next is 429ed by
their own previous run.

See docs/OPENROUTER_PRESET_FIELD_REPORT_INVESTIGATION.md F1.
"""

import asyncio
import inspect

import pytest

from app.translator import RescueProviderOutage, _gather_rescue


@pytest.mark.asyncio
async def test_all_succeeding_tasks_run_to_completion():
    """The happy path must be unchanged: no abort, nothing cancelled."""
    done = []

    async def _work(i: int) -> None:
        await asyncio.sleep(0)
        done.append(i)

    await _gather_rescue((_work(i) for i in range(8)), what="test")
    assert sorted(done) == list(range(8))


@pytest.mark.asyncio
async def test_an_abort_cancels_the_siblings_still_in_flight():
    """THE regression.

    Asserting `finished == []` is NOT enough and the first draft of this test
    made exactly that mistake: siblings that sleep 30 s have not finished
    either way, so the assertion passed against the unfixed code. What proves
    the fix is that each sibling actually RECEIVED a CancelledError — i.e. it
    was stopped, not merely still busy when the test looked.
    """
    started: list[int] = []
    cancelled: list[int] = []
    finished: list[int] = []

    async def _slow(i: int) -> None:
        started.append(i)
        try:
            # Stands in for a provider call plus its retry ladder.
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(i)
            raise
        finished.append(i)

    async def _aborts() -> None:
        await asyncio.sleep(0.01)
        raise RescueProviderOutage("provider is rate-limiting")

    with pytest.raises(RescueProviderOutage):
        await _gather_rescue(
            [_slow(0), _slow(1), _aborts(), _slow(2), _slow(3)], what="test")

    assert sorted(started) == [0, 1, 2, 3], "siblings never started — weak test"
    assert sorted(cancelled) == [0, 1, 2, 3], (
        f"siblings were left running after the abort (cancelled={cancelled}) — "
        "this is the ~400-call field bug")
    assert finished == []


@pytest.mark.asyncio
async def test_the_original_exception_is_what_the_caller_sees():
    """Both abort paths key off the exception TYPE (translate catches
    RescueProviderOutage, batch catches RescueRateLimitedError/RateLimitError),
    so swallowing it into something generic would silently turn a recoverable
    pause into a hard failure — and a hard failure writes no Resume banner."""
    sentinel = RescueProviderOutage("the exact instance")

    async def _raises() -> None:
        raise sentinel

    async def _slow() -> None:
        await asyncio.sleep(30)

    with pytest.raises(RescueProviderOutage) as caught:
        await _gather_rescue([_slow(), _raises()], what="test")
    assert caught.value is sentinel


@pytest.mark.asyncio
async def test_work_a_sibling_already_finished_is_kept():
    """Cancelling must not undo paid work that already landed. Rescue results
    live on the element tree, not in the task — this pins that the fast sibling
    is allowed to finish first and is never rolled back."""
    landed: list[str] = []

    async def _fast() -> None:
        landed.append("fast")

    async def _aborts() -> None:
        await asyncio.sleep(0.01)
        raise RescueProviderOutage("boom")

    async def _slow() -> None:
        await asyncio.sleep(30)
        landed.append("slow")

    with pytest.raises(RescueProviderOutage):
        await _gather_rescue([_fast(), _aborts(), _slow()], what="test")
    assert landed == ["fast"]


@pytest.mark.asyncio
async def test_outer_cancellation_also_takes_the_children_down():
    """The user pressing Cancel goes through task.cancel(), which raises
    CancelledError *inside* the await — a path that would otherwise leak the
    children just as thoroughly as an abort does. Same guarantee.
    """
    cancelled: list[int] = []
    finished: list[int] = []

    async def _slow(i: int) -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(i)
            raise
        finished.append(i)

    async def _outer() -> None:
        await _gather_rescue([_slow(0), _slow(1)], what="test")

    task = asyncio.create_task(_outer())
    await asyncio.sleep(0.01)          # let the children start
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Same trap as the abort test: "hasn't finished" is not "was stopped".
    await asyncio.sleep(0.02)
    assert sorted(cancelled) == [0, 1], (
        f"children outlived a cancelled parent (cancelled={cancelled})")
    assert finished == []


@pytest.mark.asyncio
async def test_an_empty_candidate_list_is_a_no_op():
    await _gather_rescue([], what="test")


# The three rescue loops, by their REAL names. Written out rather than
# discovered, and asserted to resolve below: the first draft of this test
# guessed two of the three wrong and skipped them silently via `if fn is None:
# continue`, which is a test that passes while verifying nothing.
_RESCUE_CALL_SITES = (
    ("app.translator", "translate_chapter"),        # realtime per-block rescue
    ("app.translator", "polish_chapter_blocks"),    # polish per-block rescue
    ("app.jobs",       "finalize_batch_job"),       # batch per-block rescue
)


@pytest.mark.parametrize("module_name,fn_name", _RESCUE_CALL_SITES)
def test_no_rescue_loop_reaches_for_bare_asyncio_gather(module_name, fn_name):
    """The fix is only as good as its call sites. A future one that reaches for
    `asyncio.gather` reintroduces the bug silently — nothing fails, the app just
    starts billing after aborts again."""
    import importlib

    module = importlib.import_module(module_name)
    fn = getattr(module, fn_name, None)
    assert fn is not None, (
        f"{module_name}.{fn_name} does not exist — this test was pointed at a "
        "function that has been renamed, and is checking nothing")
    src = inspect.getsource(fn)
    assert "_bounded_rescue" in src or "_bounded_polish_rescue" in src, (
        f"{module_name}.{fn_name} no longer contains a rescue loop — re-point "
        "this test rather than deleting it")
    assert "asyncio.gather(*(_bounded" not in src, (
        f"{module_name}.{fn_name} rescues via bare asyncio.gather — siblings "
        "will keep billing after an abort (F1)")
    assert "_gather_rescue(" in src, (
        f"{module_name}.{fn_name} no longer routes rescue through _gather_rescue")
