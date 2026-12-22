"""A fatally-failed run has to leave a record of what it did and what it burned.

docs/RUN_DEBRIEF_INVESTIGATION.md §4b, stage E. Closes the standing blocker
("Fatalt fel bokför inte vad det brände"): a job that died reported an error
string and nothing else — not how many chapters were finished and paid for, not
what the tokens had cost, not what the user had been quoted. `_build_run_stats`
is never reached on that path, so no summary was written at all.

Two properties carry this and both are easy to undo:

1. **The receipt is NOT production_summary.json.** The Rust side treats that
   file's existence as proof a translate pass COMPLETED (db.rs: "production_
   summary.json present ⇔ a translate pass completed"), and Stats counts
   `books_translated` and the cost totals from it. A failed run writing one
   would book itself as a success. It gets its own file.
2. **The hook fires once, from one place.** 74 sites write `status="failed"`;
   several write it twice for one job. A per-site call would be forgotten at
   the 75th, and a hook without a guard would write the receipt twice.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from app.jobs import build_failure_receipt, save_failure_receipt
from app.storage import BookPaths


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def paths(tmp_path) -> BookPaths:
    p = BookPaths(epub_id="b", root=tmp_path / "book")
    p.chapters.mkdir(parents=True)
    return p


# ── The file it must not be ─────────────────────────────────────────────────

def test_the_receipt_is_not_the_completed_marker(paths: BookPaths) -> None:
    """production_summary.json's EXISTENCE means "a translate pass completed".
    A failure writing one enters Stats as a translated book."""
    save_failure_receipt(paths, build_failure_receipt({"epub_id": "b"}, paths))
    assert paths.run_failure.exists(), "no failure receipt was written"
    assert not paths.production_summary.exists(), (
        "a failed run wrote production_summary.json — Rust reads that file's "
        "presence as proof the translate completed, so this book would be "
        "counted in books_translated and its cost folded into the totals"
    )
    assert paths.run_failure != paths.production_summary


# ── What it has to carry ────────────────────────────────────────────────────

def test_it_records_how_far_the_run_got(paths: BookPaths) -> None:
    """The load-bearing number: chapters on disk are chapters already paid for,
    and they are what Recover/Resume will reuse."""
    for i in range(3):
        (paths.chapters / f"ch{i}.xhtml").write_text("<p>x</p>", encoding="utf-8")
    r = build_failure_receipt({"epub_id": "b", "total_chapters": 24}, paths)
    assert r["chapters_written"] == 3
    assert r["total_chapters"] == 24


def test_chapters_written_is_counted_not_read_from_the_pointer(paths: BookPaths) -> None:
    """`current_chapter` names the last chapter STARTED — since D-385 a realtime
    run has N in flight at once, and D-388 is the bug where that pointer was
    read as a count. The receipt counts files instead."""
    (paths.chapters / "ch0.xhtml").write_text("<p>x</p>", encoding="utf-8")
    r = build_failure_receipt(
        {"epub_id": "b", "current_chapter": 9, "total_chapters": 24}, paths)
    assert r["chapters_written"] == 1, "the pointer was used as a count"
    assert r["current_chapter"] == 9, "the pointer itself is still reported"


def test_it_records_what_the_run_burned(paths: BookPaths) -> None:
    """The blocker this closes: a fatal error used to say nothing about money."""
    usage = {"claude-sonnet-4-6": {
        "calls": 4, "prompt_tokens": 50_000, "completion_tokens": 20_000,
    }}
    r = build_failure_receipt(
        {"epub_id": "b", "usage_by_model": usage, "mode": "realtime"}, paths)
    assert r["usage_by_model"] == usage
    assert r["cost_usd"] is not None and r["cost_usd"] > 0, (
        "priced usage produced no cost figure"
    )


def test_unpriced_usage_gives_no_cost_rather_than_zero(paths: BookPaths) -> None:
    """D-230: a fabricated zero on a screen about money is worse than a blank."""
    r = build_failure_receipt({
        "epub_id": "b", "mode": "realtime",
        "usage_by_model": {"openrouter/some/unknown-model": {
            "calls": 2, "prompt_tokens": 1000, "completion_tokens": 500}},
    }, paths)
    assert r["cost_usd"] is None, (
        "an unpriceable run reported a cost of 0 — the user would read that as "
        "'this failure was free'"
    )


def test_the_quote_is_carried_through_not_recomputed(paths: BookPaths) -> None:
    """So the screen can say 'quoted $2.10, stopped after $0.60'. Read through
    from state — the estimator lives in the frontend and a second
    implementation here is the D-331 trap."""
    r = build_failure_receipt(
        {"epub_id": "b", "cost_estimate_usd": 2.10}, paths)
    assert r["cost_estimate_usd"] == 2.10


def test_it_carries_the_error_and_its_i18n_key(paths: BookPaths) -> None:
    """The key is what lets the failure screen speak the user's language rather
    than echoing a provider's English."""
    r = build_failure_receipt({
        "epub_id": "b", "error": "RateLimitError: 429",
        "error_key": "error.rateLimit",
    }, paths)
    assert r["error"] == "RateLimitError: 429"
    assert r["error_key"] == "error.rateLimit"


def test_absent_anomaly_counters_stay_absent(paths: BookPaths) -> None:
    """A reader must be able to tell "nothing was flagged" from "run predates
    the counter" — so a clean receipt carries no key, not a zero."""
    r = build_failure_receipt({"epub_id": "b"}, paths)
    for k in ("critic_failed", "wrong_language_chapters", "critic_calls"):
        assert k not in r, f"{k} was written as an empty value"
    r2 = build_failure_receipt(
        {"epub_id": "b", "critic_failed": 2,
         "wrong_language_indices": [1, 4],
         "wrong_language_detail": {"detected": "English", "expected": "Swedish"}},
        paths)
    assert r2["critic_failed"] == 2
    assert r2["wrong_language_chapters"] == 2
    assert r2["wrong_language_detected"] == "English"


def test_the_receipt_is_json_serialisable(paths: BookPaths) -> None:
    save_failure_receipt(paths, build_failure_receipt(
        {"epub_id": "b", "usage_by_model": {"m": {"calls": 1}}}, paths))
    loaded = json.loads(paths.run_failure.read_text(encoding="utf-8"))
    assert loaded["status"] == "failed"


# ── Never make things worse ─────────────────────────────────────────────────

def test_saving_never_raises(tmp_path) -> None:
    """It runs while a job is already dying. An exception here would replace a
    real provider error with a traceback from the bookkeeping."""
    missing = BookPaths(epub_id="b", root=tmp_path / "does" / "not" / "exist")
    save_failure_receipt(missing, {"status": "failed"})   # must not raise


def test_building_survives_a_junk_state(paths: BookPaths) -> None:
    r = build_failure_receipt({"epub_id": "b", "usage_by_model": "not-a-dict"}, paths)
    assert r["cost_usd"] is None


# ── The hook ────────────────────────────────────────────────────────────────

def test_hook_fires_on_the_transition_to_failed(make_runner) -> None:
    async def _run():
        runner = make_runner()
        seen: list[str] = []

        async def hook(jid: str) -> None:
            seen.append(jid)

        runner.on_job_failed = hook
        await runner.start()
        await runner.set_state("j1", status="running")
        assert seen == [], "the hook fired for a job that had not failed"
        await runner.set_state("j1", status="failed", error="boom")
        assert seen == ["j1"]

    run(_run())


def test_hook_fires_once_per_job(make_runner) -> None:
    """Several paths write status="failed" twice for one job — an inner handler
    and the outer except, or a state write followed by a batch-state write."""
    async def _run():
        runner = make_runner()
        seen: list[str] = []

        async def hook(jid: str) -> None:
            seen.append(jid)

        runner.on_job_failed = hook
        await runner.start()
        await runner.set_state("j1", status="failed", error="boom")
        await runner.set_state("j1", status="failed", error="boom again")
        assert seen == ["j1"], f"the hook fired {len(seen)} times for one job"

    run(_run())


def test_hook_sees_the_error_it_is_describing(make_runner) -> None:
    """It must run AFTER the commit — before it, the receipt would carry the
    previous status and no error at all."""
    async def _run():
        runner = make_runner()
        captured: dict = {}

        async def hook(jid: str) -> None:
            captured.update(await runner.get_state(jid))

        runner.on_job_failed = hook
        await runner.start()
        await runner.set_state("j1", status="failed", error="RateLimitError: 429")
        assert captured.get("status") == "failed"
        assert captured.get("error") == "RateLimitError: 429"

    run(_run())


def test_a_raising_hook_does_not_break_the_state_write(make_runner) -> None:
    """The job is already failing. Bookkeeping must not become the error."""
    async def _run():
        runner = make_runner()

        async def hook(jid: str) -> None:
            raise RuntimeError("bookkeeping exploded")

        runner.on_job_failed = hook
        await runner.start()
        await runner.set_state("j1", status="failed", error="the real error")
        state = await runner.get_state("j1")
        assert state["status"] == "failed"
        assert state["error"] == "the real error", (
            "the hook's own failure displaced the job's real error"
        )

    run(_run())


def test_no_hook_configured_is_fine(make_runner) -> None:
    async def _run():
        runner = make_runner()
        await runner.start()
        await runner.set_state("j1", status="failed", error="boom")
        assert (await runner.get_state("j1"))["status"] == "failed"

    run(_run())


# ── End to end, through the real wiring ─────────────────────────────────────

def test_a_failing_job_leaves_a_receipt_on_disk(make_runner) -> None:
    """The whole chain: the production hook, a real state write, a real book
    directory. Every unit above can pass while the app writes nothing, because
    the one thing that makes this run in production is the assignment in
    cli/sidecar.py — which is tested separately below."""
    from app.jobs import write_failure_receipt
    from app.storage import book_paths

    async def _run():
        runner = make_runner()
        runner.on_job_failed = lambda jid: write_failure_receipt(runner, jid)
        await runner.start()

        paths = book_paths("bookX")
        paths.chapters.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            (paths.chapters / f"ch{i}.xhtml").write_text("<p>x</p>", encoding="utf-8")

        await runner.set_state(
            "j1", epub_id="bookX", job_kind="translate", model="claude-sonnet-4-6",
            mode="realtime", total_chapters=24, cost_estimate_usd=2.10,
            usage_by_model={"claude-sonnet-4-6": {
                "calls": 3, "prompt_tokens": 40_000, "completion_tokens": 15_000}},
        )
        await runner.set_state("j1", status="failed", error="RateLimitError: 429")

        assert paths.run_failure.exists(), (
            "a job failed and left no receipt — the hook did not reach disk"
        )
        r = json.loads(paths.run_failure.read_text(encoding="utf-8"))
        assert r["status"] == "failed"
        assert r["error"] == "RateLimitError: 429"
        assert r["chapters_written"] == 2
        assert r["total_chapters"] == 24
        assert r["cost_estimate_usd"] == 2.10
        assert r["cost_usd"] > 0
        assert not paths.production_summary.exists()

    run(_run())


def test_a_job_that_died_before_registering_a_book_is_survivable(make_runner) -> None:
    """No epub_id means no directory to key on. It must be a quiet no-op, not
    an exception on top of the failure that is already happening."""
    from app.jobs import write_failure_receipt

    async def _run():
        runner = make_runner()
        runner.on_job_failed = lambda jid: write_failure_receipt(runner, jid)
        await runner.start()
        await runner.set_state("j1", status="failed", error="died at startup")
        assert (await runner.get_state("j1"))["error"] == "died at startup"

    run(_run())


def test_the_sidecar_actually_wires_the_hook() -> None:
    """The single line that makes any of this happen in the shipped app. Every
    other test here would still pass with it deleted."""
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "cli" / "sidecar.py").read_text(encoding="utf-8")
    assert "runner.on_job_failed" in src, (
        "cli/sidecar.py no longer assigns runner.on_job_failed — no failure "
        "receipt is written in the real app, and every unit test above still "
        "passes"
    )
    assert "write_failure_receipt" in src
