"""The `extra` blob survives concurrent writers (D-385 groundwork).

`set_state` / `set_batch_state` / `set_glossary_batch_state` store everything
outside the hot columns in one JSON blob, updated read-modify-write: SELECT the
blob, merge the new keys, UPDATE it back — with an `await` between the read and
the write. Two coroutines can therefore both read the pre-state and the second
UPDATE drops the first's keys.

This is not a hypothetical. The critic phase already writes from inside its own
`asyncio.gather` (`_report_one` in jobs.py sends `critic_done` plus six
counters, none of them hot columns), and chapter-level parallelism would put the
six per-chapter index lists — `failed_indices` first among them — on the same
path, where a dropped write is a missing red grid tile and a missing
end-of-run warning rather than a stuttering progress number.

Each test below fails if `_extra_lock` is removed from the relevant method.
"""

from __future__ import annotations

import asyncio
import inspect

from app import job_runner


def run(coro):
    return asyncio.run(coro)


async def _closed(runner) -> None:
    """Close the connection INSIDE the test's own loop.

    `make_runner`'s teardown calls `asyncio.run(r.stop())`, i.e. a fresh loop —
    fine for a test that issues a handful of statements, but these tests queue
    40 operations onto aiosqlite's worker thread, and anything the thread is
    still finalizing when `asyncio.run` closes this loop raises "Event loop is
    closed" from inside the thread (surfaced as
    PytestUnhandledThreadExceptionWarning, and only when the whole suite runs).
    Closing here drains the queue while the loop that owns those futures is
    still alive. `_conn = None` afterwards so the fixture's own stop() is a
    no-op rather than a second close.
    """
    await runner.stop()
    runner._conn = None


# Enough writers that the interleave is reliable rather than lucky. With the
# lock removed this loses keys every run; the count is not a tuning knob, it is
# "comfortably past the point where the race is certain".
_WRITERS = 40


def test_concurrent_job_state_writers_keep_every_key(make_runner):
    """40 coroutines, one distinct non-hot key each, all must survive."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await asyncio.gather(*[
            runner.set_state("job1", **{f"key_{i}": i}) for i in range(_WRITERS)
        ])
        state = await runner.get_state("job1")
        await _closed(runner)
        missing = [f"key_{i}" for i in range(_WRITERS) if f"key_{i}" not in state]
        assert not missing, (
            f"{len(missing)} of {_WRITERS} keys were dropped by concurrent "
            f"read-modify-write on job_state.extra: {missing[:8]}"
        )

    run(_run())


def test_concurrent_writers_keep_the_per_chapter_index_lists(make_runner):
    """The shape chapter parallelism actually produces.

    Each chapter writes ONE of the six index lists, carrying its own full list
    value — exactly what the translate loop does today when it appends and then
    hands the whole list to `set_state`. A lost update here is a chapter whose
    red tile and warning silently never appear.
    """
    async def _run():
        runner = make_runner()
        await runner.start()
        lists = (
            "failed_indices", "omission_indices", "drift_indices",
            "wrong_language_indices", "glossary_flag_indices",
            "skipped_chapter_names",
        )
        # Two rounds so a writer also has to survive a later writer's merge.
        seen: list[tuple[int, dict]] = []
        for round_no in (1, 2):
            await asyncio.gather(*[
                runner.set_state("job1", **{name: [round_no, idx]})
                for idx, name in enumerate(lists)
            ])
            seen.append((round_no, await runner.get_state("job1")))
        await _closed(runner)
        for round_no, state in seen:
            for idx, name in enumerate(lists):
                assert state.get(name) == [round_no, idx], (
                    f"round {round_no}: {name} is {state.get(name)!r}, not "
                    f"{[round_no, idx]!r} — a concurrent writer clobbered it"
                )

    run(_run())


def test_concurrent_batch_state_writers_keep_every_key(make_runner):
    """batch_state has the same read-modify-write and the same exposure."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await asyncio.gather(*[
            runner.set_batch_state("epub1", **{f"key_{i}": i}) for i in range(_WRITERS)
        ])
        state = await runner.get_batch_state("epub1")
        await _closed(runner)
        missing = [f"key_{i}" for i in range(_WRITERS) if f"key_{i}" not in state]
        assert not missing, (
            f"{len(missing)} of {_WRITERS} keys dropped on batch_state.extra"
        )

    run(_run())


def test_concurrent_glossary_batch_state_writers_keep_every_key(make_runner):
    """glossary_batch_state — the third copy of the same pattern."""
    async def _run():
        runner = make_runner()
        await runner.start()
        await asyncio.gather(*[
            runner.set_glossary_batch_state("epub1", **{f"key_{i}": i})
            for i in range(_WRITERS)
        ])
        state = await runner.get_glossary_batch_state("epub1")
        await _closed(runner)
        missing = [f"key_{i}" for i in range(_WRITERS) if f"key_{i}" not in state]
        assert not missing, (
            f"{len(missing)} of {_WRITERS} keys dropped on "
            f"glossary_batch_state.extra"
        )

    run(_run())


def test_every_extra_read_modify_write_is_inside_the_lock():
    """A structural guard, for the reason D-374 gives: a rule every caller has
    to remember is the one the next caller forgets. A fourth `extra` blob added
    later without the lock reintroduces the bug silently, and the concurrency
    tests above would not cover it because they name their methods explicitly.
    """
    src = inspect.getsource(job_runner)
    # Every SELECT of an `extra` column must be preceded by the lock inside the
    # same method. Checking the window between the two is enough: the lock is
    # entered immediately before the SELECT at all three sites.
    selects = [
        i for i, line in enumerate(src.splitlines())
        if "SELECT extra FROM" in line
    ]
    assert len(selects) == 3, (
        f"expected 3 `extra` read-modify-write sites, found {len(selects)} — a "
        "new one needs `async with self._extra_lock` and a concurrency test"
    )
    lines = src.splitlines()
    for i in selects:
        window = "\n".join(lines[max(0, i - 4):i])
        assert "async with self._extra_lock" in window, (
            f"the `extra` SELECT on line {i + 1} is not guarded by "
            "_extra_lock:\n" + window
        )
