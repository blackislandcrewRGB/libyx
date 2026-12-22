"""The critic phase reports itself, and its spend reaches the screen.

docs/POLISH_BATCH_PROGRESS_UX_INVESTIGATION.md P1 + P2.

`_run_critic_for_all_chapters` is the only per-item work in the app outside a
chapter loop: one LLM call per chapter, dispatched in a single `asyncio.gather`.
It reported nothing — not a count, not a cost — so an 84-chapter polish spent
84 calls behind one unchanging sentence, and the two lines that exist to say
"this is what you have spent" and "this is what the reviewer decided" were both
blank, because the helpers that feed them are called from chapter loops only.

A new progress field is easy to add and easy to get wrong in a way nothing
notices: it can be written to SQLite on every completion and still never reach
the frontend, because `progress_changed` (src-tauri/src/lib.rs) is a fixed list
and a field missing from it is simply never delivered. That is why the first
test below walks all four layers rather than checking the writer alone.
"""

from __future__ import annotations

import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
JOBS = (REPO / "app" / "jobs.py").read_text(encoding="utf-8")
LIB_RS = (REPO / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
MAIN_TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")


def _py_fn(name: str) -> str:
    body = JOBS.split(f"async def {name}(", 1)[1]
    return body.split("\nasync def ", 1)[0]


# ── The four-layer join ──────────────────────────────────────────────────────

def test_new_progress_fields_survive_every_layer():
    """Written, selected, WATCHED, and typed.

    The third one is the trap: `progress_changed` decides whether an event is
    pushed at all, so a field absent from it makes a perfectly good writer look
    broken — the row updates, the channel stays silent, and the screen sits
    still. Nothing else in the codebase would fail.
    """
    critic = _py_fn("_run_critic_for_all_chapters")
    polish_batch = _py_fn("polish_book_batch_job")

    for field, writer, where in [
        ("critic_done", critic, "_run_critic_for_all_chapters"),
        ("critic_total", critic, "_run_critic_for_all_chapters"),
        ("skipped_chapter_names", polish_batch, "polish_book_batch_job"),
    ]:
        assert f"{field}=" in writer, f"{where} no longer writes {field}"
        assert f'v.get("{field}")' in LIB_RS, (
            f"db read for {field} is gone — the field reaches SQLite and stops there"
        )
        assert f"p.{field} != curr.{field}" in LIB_RS, (
            f"{field} is not in progress_changed, so an event carrying only a "
            f"change to it is never delivered"
        )
        assert f"{field}:" in MAIN_TS, f"the frontend no longer types {field}"


def test_the_review_counter_is_a_count_not_a_chapter_position():
    """`current_chapter` would have been free and would have been wrong.

    The reviews run under a semaphore and complete out of order, so the number
    is how many are done — not where the run is. `current_chapter` is rendered
    as "Chapter N of M" on the realtime polish screen, which runs this same
    helper, so borrowing it would have put a jumping position in front of the
    user and then reset it for the polish loop.
    """
    critic = _py_fn("_run_critic_for_all_chapters")
    assert "critic_done=_done" in critic
    assert "current_chapter=" not in critic, (
        "the critic phase is writing a chapter position; it does not have one"
    )


def test_the_counter_is_reported_from_every_completion_path():
    """Resume-skips and source-less chapters count too.

    A chapter whose critic result is already on disk (a resumed run) and one
    with no source to compare against both return early. If those paths don't
    report, the counter stops short of the total and the bar never fills — on a
    resumed run, possibly at zero.
    """
    critic = _py_fn("_run_critic_for_all_chapters")
    run_one = critic.split("async def _run_one(", 1)[1].split("\n    results =", 1)[0]
    assert run_one.count("await _report_one()") == 3, (
        "expected a report on all three exits: no-source, loaded-from-disk, and "
        f"fresh-from-LLM (found {run_one.count('await _report_one()')})"
    )


# ── P2: the spend and the tally reach the screen — from the right callers ────

def test_the_polish_paths_opt_into_reporting_spend():
    """Both of them: the batch submit, where the critic is the ONLY spend before
    the upload, and the realtime job, where it runs before the loop that would
    otherwise be the first thing to price the run."""
    for name in ("polish_book_batch_job", "_run_polish_chapter_loop_and_build"):
        fn = _py_fn(name)
        assert "report_spend=True" in fn, (
            f"{name} no longer asks the critic phase to report spend — the "
            f'"Spent so far" and "Reviewer so far" lines go blank for it'
        )


def test_finalize_does_not_report_spend_from_its_own_aggregator():
    """The default is off, and this is why.

    `finalize_batch_job` runs as its own task with a fresh aggregator and folds
    the submit-side usage in only at the end. A running total from there would
    be SMALLER than the figure already on screen — "Spent so far" would count
    down, which is worse than not moving at all.
    """
    fn = _py_fn("finalize_batch_job")
    assert "report_spend=True" not in fn, (
        "finalize opted into a running total it cannot compute honestly"
    )
    # And the default must stay off, or every future caller inherits the bug.
    critic_sig = JOBS.split("async def _run_critic_for_all_chapters(", 1)[1].split(")", 1)[0]
    assert "report_spend: bool = False" in critic_sig


def test_the_progress_write_cannot_fail_the_phase():
    """A progress row is never worth losing a paid pass over — the same rule the
    rescue-progress writes follow."""
    critic = _py_fn("_run_critic_for_all_chapters")
    report = critic.split("async def _report_one(", 1)[1].split("async def _run_one(", 1)[0]
    assert "except Exception:" in report, (
        "the critic progress write can now raise out of the phase"
    )


# ── The rendering end ────────────────────────────────────────────────────────

def test_the_count_clears_when_the_review_ends():
    """Otherwise "84 of 84 chapters reviewed" sits under the next station.

    The counter is latched (null on an event means "no news" — the watchdog's
    slim snapshot sends null for everything), so something has to decide when it
    stops being true. That is the phase leaving the review.
    """
    assert 'evt.phase === "reviewing_translation" || evt.phase === "critic_phase"' in MAIN_TS
    assert "prepCriticDone = null;" in MAIN_TS


def test_the_skip_list_is_reported_where_the_decision_was_made():
    """On the Reviewing station, which is the station that decided it — and only
    when there is something to report."""
    assert 'if (id !== "reviewing" || !criticSkippedNames.length) return {};' in MAIN_TS
    assert "grid.note.criticSkipped" in MAIN_TS
