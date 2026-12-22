"""The glossary chain's own batch table, and the poller that walks it.

Nothing writes the FIRST row yet — the piece that submits a chain's opening
request is still to come — so these drive the poller and the collector directly
rather than through a job. That is stated here because a suite that looked like
it exercised a live path when it did not would be worse than no suite at all.

WHAT IS ACTUALLY AT STAKE

Not "does an upsert round-trip". The reason this table exists at all is that
four shipped readers treat any `batch_state` row as a translate-or-polish batch,
and the most damaging of them is `db.rs::is_glossary_only`, which decides "this
book only ever built a glossary" on the book having NO batch row. Filing a
glossary batch there would delete `status="glossary"` from the Library and with
it the "Continue translation →" button — the one thing the whole build-ahead
feature exists to reach. So the load-bearing assertions are about SEPARATION:
the glossary poller must not touch batch_state, and a glossary row must not be
visible to anything scanning batch_state.

The second group is about not losing money. A batch that has finished at the
provider has been paid for. Every path that could make such a row unfindable —
a missing key read as fatal, a restart, a poll that drops it out of the active
set — is a path that throws away results someone was billed for.
"""

from __future__ import annotations

import asyncio
import re

import pytest

from app.batch_providers import (
    STATUS_COMPLETED,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PENDING,
)


def _run(coro_fn):
    return asyncio.run(coro_fn())


# ── 1. Separation from batch_state ──────────────────────────────────────────

def test_a_glossary_row_is_invisible_to_the_translate_scan(make_runner):
    """The whole reason for a second table. `scan_active_batches` feeds the
    translate poller AND is the shape db.rs reads for the Library card; a
    glossary chain showing up there is what would erase status="glossary"."""
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state(
            "book-1", status="submitted", stage="pass1a",
            provider="anthropic", provider_batch_id="msgbatch_1",
        )
        return (await runner.scan_active_batches(),
                await runner.scan_active_glossary_batches())

    translate_rows, glossary_rows = _run(go)
    assert translate_rows == [], \
        "a glossary chain appeared in the translate batch scan — this is the " \
        "defect the separate table exists to prevent"
    assert [r["epub_id"] for r in glossary_rows] == ["book-1"]


def test_a_translate_row_is_invisible_to_the_glossary_scan(make_runner):
    """The mirror. A glossary poller that picked up translate batches would
    poll them with the wrong statuses and flip them to the wrong states."""
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_batch_state(
            "book-2", status="submitted", kind="translate",
            provider="mistral", provider_batch_id="mb_1",
        )
        return await runner.scan_active_glossary_batches()

    assert _run(go) == []


def test_the_two_tables_do_not_share_a_row_for_the_same_book(make_runner):
    """A book can have a translate batch and a glossary chain at different
    times; `batch_state`'s PRIMARY KEY is epub_id, so sharing the table would
    also have meant sharing the row."""
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_batch_state("same-book", status="submitted",
                                     kind="translate", provider="openai")
        await runner.set_glossary_batch_state("same-book", status="polling",
                                              stage="terms", provider="anthropic")
        return (await runner.get_batch_state("same-book"),
                await runner.get_glossary_batch_state("same-book"))

    translate, glossary = _run(go)
    assert translate["kind"] == "translate" and translate["provider"] == "openai"
    assert glossary["stage"] == "terms" and glossary["provider"] == "anthropic"
    assert "stage" not in translate
    assert "kind" not in glossary


# ── 2. The row survives what it has to survive ──────────────────────────────

def test_the_stage_columns_round_trip(make_runner):
    """One row serves a chain, so the stage is state, not decoration."""
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state(
            "b", job_id="j1", status="submitted", stage="terms",
            stage_index=3, stage_total=5, provider="anthropic",
            model="claude-haiku-4-5-20251001", provider_batch_id="mb_9",
            request_count=11, submitted_at=1_700_000_000.0, poll_step=2,
        )
        return await runner.get_glossary_batch_state("b")

    s = _run(go)
    assert (s["stage"], s["stage_index"], s["stage_total"]) == ("terms", 3, 5)
    assert s["model"] == "claude-haiku-4-5-20251001"
    assert s["request_count"] == 11
    assert s["submitted_at"] == pytest.approx(1_700_000_000.0)


def test_a_row_waiting_to_be_collected_stays_findable(make_runner):
    """`ready_to_collect` means requests that have been PAID FOR are sitting at
    the provider. It stays in the active scan although the poller skips it —
    that is how a restart finds it. Dropping it from the scan would abandon
    results someone was billed for."""
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state("paid", status="ready_to_collect",
                                              stage="pass1b")
        return [r["epub_id"] for r in await runner.scan_active_glossary_batches()]

    assert _run(go) == ["paid"]


def test_terminal_rows_leave_the_active_scan(make_runner):
    runner = make_runner()

    async def go():
        await runner.start()
        for i, st in enumerate(("failed", "cancelled", "done")):
            await runner.set_glossary_batch_state(f"t{i}", status=st)
        await runner.set_glossary_batch_state("live", status="polling")
        return [r["epub_id"] for r in await runner.scan_active_glossary_batches()]

    assert _run(go) == ["live"]


def test_clearing_a_row_lets_the_book_build_another_glossary(make_runner):
    """Deleted rather than parked in a terminal status: a re-run, or a second
    target language, must not inherit a stale provider_batch_id and stage."""
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state("b", status="done",
                                              provider_batch_id="old")
        await runner.clear_glossary_batch_state("b")
        return await runner.get_glossary_batch_state("b")

    assert _run(go) == {}


def test_a_restart_does_not_mark_a_live_glossary_chain_interrupted(make_runner,
                                                                   tmp_path):
    """D-110, one table over. start() flips every running job to 'interrupted'
    without consulting either batch table, so a job whose work is sitting at the
    provider reads as abandoned. Translate got a repair; without the glossary
    arm every chain would look dead after a restart — the exact state the
    feature exists to survive."""
    db = str(tmp_path / "state.db")

    async def go():
        r1 = make_runner(db)
        await r1.start()
        await r1.set_state("job-g", status="running", epub_id="b",
                           job_kind="glossary")
        await r1.set_glossary_batch_state("b", job_id="job-g",
                                          status="polling", stage="terms")
        await r1.stop()                      # marks running → interrupted

        r2 = make_runner(db)
        # start()'s reconciliation only touches rows older than the grace
        # window; stop() already wrote 'interrupted', so the re-promotion is
        # what has to bring it back.
        await r2.start()
        state = await r2.get_state("job-g")
        await r2.stop()
        return state

    state = _run(go)
    assert state["status"] == "running", \
        "a glossary chain with work at the provider was left 'interrupted' " \
        "after a restart"
    assert state["phase"] == "glossary_batch_polling", \
        "the chain was re-promoted into the TRANSLATE progress phase"


def test_the_wake_up_query_sees_both_tables(make_runner):
    """Reading only batch_state would leave a glossary chain waking on the 30 s
    idle tick, silently ignoring the backoff the glossary poller just wrote."""
    runner = make_runner()

    async def go():
        await runner.start()
        idle = await runner._next_wake_delay()
        await runner.set_glossary_batch_state(
            "b", status="submitted",
            next_check_at=__import__("time").time() + 12.0)
        return idle, await runner._next_wake_delay()

    idle, with_row = _run(go)
    assert idle == 30.0
    assert 5.0 <= with_row <= 13.0, \
        f"the wake-up delay ignored the glossary row ({with_row})"


# ── 3. The poller ───────────────────────────────────────────────────────────

class _Stub:
    """Records provider calls; answers with a scripted status.

    `check` returns (status, progress) because the poller now reads both from
    ONE provider call — status and per-request counts live on the same batch
    object, and asking twice was two round trips for one read.
    """

    def __init__(self, status=None, raises=None, progress=None):
        self.status = status
        self.raises = raises
        self.progress = progress
        self.checked: list[tuple] = []
        self.cancelled: list[tuple] = []

    def check(self, provider, batch_id, api_key):
        self.checked.append((provider, batch_id, api_key))
        if self.raises is not None:
            raise self.raises
        return self.status, self.progress

    def cancel(self, provider, batch_id, api_key):
        self.cancelled.append((provider, batch_id, api_key))


def _patch(monkeypatch, stub, *, api_key="k"):
    import app.glossary_batch as gb
    monkeypatch.setattr(gb, "check_batch_status_with_progress", stub.check)
    monkeypatch.setattr(gb, "cancel_batch_provider", stub.cancel)
    monkeypatch.setattr(gb, "get_api_key", lambda p: api_key)


def _poll(runner, seed=None):
    from app.glossary_batch import poll_glossary_batches

    async def go():
        await runner.start()
        if seed:
            await seed(runner)
        result = await poll_glossary_batches(runner)
        return result, await runner.get_glossary_batch_state("b")

    return asyncio.run(go())


def test_a_finished_batch_becomes_ready_to_collect(make_runner, monkeypatch):
    stub = _Stub(status=STATUS_COMPLETED)
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def seed(r):
        await r.set_glossary_batch_state(
            "b", job_id="j", status="submitted", stage="pass1a",
            provider="anthropic", provider_batch_id="mb_1", next_check_at=0)

    result, row = _poll(runner, seed)
    assert result["completed"] == 1
    assert row["status"] == "ready_to_collect"
    assert row["completed_at"] is not None


def test_an_expired_batch_is_collected_rather_than_discarded(make_runner,
                                                             monkeypatch):
    """The provider timed out, but whatever finished is retrievable AND already
    billed. Treating expiry as failure throws away paid results."""
    stub = _Stub(status=STATUS_EXPIRED)
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def seed(r):
        await r.set_glossary_batch_state(
            "b", job_id="j", status="polling", stage="terms",
            provider="openai", provider_batch_id="ob_1", next_check_at=0)

    result, row = _poll(runner, seed)
    assert row["status"] == "ready_to_collect", \
        "an expired glossary batch was treated as a failure — its finished " \
        "requests are paid for and retrievable"
    assert result["failed"] == 0


def test_a_pending_batch_backs_off_and_stays_active(make_runner, monkeypatch):
    stub = _Stub(status=STATUS_PENDING)
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def seed(r):
        await r.set_glossary_batch_state(
            "b", job_id="j", status="submitted", stage="pass1a",
            provider="anthropic", provider_batch_id="mb_1",
            next_check_at=0, poll_step=0)

    result, row = _poll(runner, seed)
    assert row["status"] == "polling"
    assert row["poll_step"] == 1
    assert row["next_check_at"] > 0
    assert result["completed"] == 0


def test_a_failed_batch_fails_the_job(make_runner, monkeypatch):
    stub = _Stub(status=STATUS_FAILED)
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            "b", job_id="j", status="polling", stage="pass1b",
            provider="google", provider_batch_id="gb_1", next_check_at=0)
        from app.glossary_batch import poll_glossary_batches
        result = await poll_glossary_batches(runner)
        return (result, await runner.get_glossary_batch_state("b"),
                await runner.get_state("j"))

    result, row, job = asyncio.run(go())
    assert result["failed"] == 1
    assert row["status"] == "failed"
    assert job["status"] == "failed"


def test_a_missing_api_key_defers_rather_than_fails(make_runner, monkeypatch):
    """The batch is still running and billing at the provider. 'failed' is
    outside the active scan, so nothing would ever look at the row again and
    the paid results would be abandoned — for a key that may be back in a
    second (FileVault, a rotation, a brief unreadable file)."""
    stub = _Stub(status=STATUS_COMPLETED)
    _patch(monkeypatch, stub, api_key=None)
    runner = make_runner()

    async def seed(r):
        await r.set_glossary_batch_state(
            "b", job_id="j", status="polling", stage="terms",
            provider="anthropic", provider_batch_id="mb_1", next_check_at=0)

    result, row = _poll(runner, seed)
    assert row["status"] == "polling", \
        "a missing key killed a batch that is still running at the provider"
    assert row["last_check_error"] == "no_api_key"
    assert row["next_check_at"] > 0
    assert stub.checked == []


def test_a_ready_to_collect_row_is_not_polled_again(make_runner, monkeypatch):
    """Nothing left to ask the provider; the row belongs to the collector."""
    stub = _Stub(status=STATUS_COMPLETED)
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def seed(r):
        await r.set_glossary_batch_state(
            "b", job_id="j", status="ready_to_collect", stage="pass1a",
            provider="anthropic", provider_batch_id="mb_1", next_check_at=0)

    result, row = _poll(runner, seed)
    assert stub.checked == []
    assert result["checked"] == 0
    assert row["status"] == "ready_to_collect"


def test_a_cancelled_job_cancels_at_the_provider(make_runner, monkeypatch):
    stub = _Stub(status=STATUS_PENDING)
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.cancel("j")
        await runner.set_glossary_batch_state(
            "b", job_id="j", status="polling", stage="terms",
            provider="mistral", provider_batch_id="mb_x", next_check_at=0)
        from app.glossary_batch import poll_glossary_batches
        await poll_glossary_batches(runner)
        return await runner.get_glossary_batch_state("b")

    row = asyncio.run(go())
    assert row["status"] == "cancelled"
    assert stub.cancelled == [("mistral", "mb_x", "k")]


def test_a_row_that_is_not_due_is_left_alone(make_runner, monkeypatch):
    import time as _t
    stub = _Stub(status=STATUS_COMPLETED)
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def seed(r):
        await r.set_glossary_batch_state(
            "b", job_id="j", status="polling", stage="pass1a",
            provider="anthropic", provider_batch_id="mb_1",
            next_check_at=_t.time() + 600)

    result, row = _poll(runner, seed)
    assert stub.checked == []
    assert row["status"] == "polling"


def test_a_half_written_row_is_skipped_not_failed(make_runner, monkeypatch):
    """A row written before its submit returned. Failing it would shoot down a
    submission that is still in flight."""
    stub = _Stub(status=STATUS_COMPLETED)
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def seed(r):
        await r.set_glossary_batch_state("b", job_id="j", status="submitted",
                                         stage="pass1a", next_check_at=0)

    result, row = _poll(runner, seed)
    assert stub.checked == []
    assert row["status"] == "submitted"


def test_a_transient_provider_error_backs_off_and_keeps_the_row(make_runner,
                                                                monkeypatch):
    stub = _Stub(raises=TimeoutError("connection reset"))
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def seed(r):
        await r.set_glossary_batch_state(
            "b", job_id="j", status="polling", stage="terms",
            provider="anthropic", provider_batch_id="mb_1",
            next_check_at=0, poll_step=1)

    result, row = _poll(runner, seed)
    assert row["status"] == "polling"
    assert row["poll_step"] == 2
    assert result["failed"] == 0


def test_the_poller_never_writes_to_the_translate_table(make_runner, monkeypatch):
    """The separation has to hold at runtime, not only in the schema."""
    stub = _Stub(status=STATUS_COMPLETED)
    _patch(monkeypatch, stub)
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state(
            "b", job_id="j", status="submitted", stage="pass1a",
            provider="anthropic", provider_batch_id="mb_1", next_check_at=0)
        from app.glossary_batch import poll_glossary_batches
        await poll_glossary_batches(runner)
        return await runner.scan_active_batches(), await runner.get_batch_state("b")

    active, row = asyncio.run(go())
    assert active == [] and row == {}, \
        "the glossary poller wrote into batch_state"


# ── 4. The startup report ───────────────────────────────────────────────────

def test_startup_collects_chains_the_provider_finished_while_closed(
        make_runner, monkeypatch, caplog):
    """The reason `ready_to_collect` is in the active scan at all. Those rows
    point at requests that have been PAID FOR and are sitting at the provider;
    a restart that could not find them again would throw the money away.

    Only the finished rows are dispatched — a chain still in flight belongs to
    the poll loop, and collecting it would fetch a batch that has no results."""
    from app.glossary_batch import resume_glossary_batches
    runner = make_runner()
    collected: list[str] = []

    async def fake_collect(_runner, epub_id):
        collected.append(epub_id)

    import app.glossary_batch as gb
    monkeypatch.setattr(gb, "_collect_glossary_batch_safe", fake_collect)

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state(
            "waiting", job_id="j", status="ready_to_collect", stage="pass1b",
            stage_index=1, stage_total=1, provider="anthropic",
            provider_batch_id="mb_7")
        await runner.set_glossary_batch_state("inflight", status="polling")
        with caplog.at_level("INFO"):
            n = await resume_glossary_batches(runner)
        await asyncio.sleep(0)          # let the spawned task run
        return n

    assert asyncio.run(go()) == 1
    assert collected == ["waiting"], \
        f"startup dispatched the wrong set of chains: {collected}"
    assert "mb_7" in caplog.text, \
        "the collected batch's provider id is not in the log"


def test_startup_does_nothing_when_there_is_nothing(make_runner):
    from app.glossary_batch import resume_glossary_batches
    runner = make_runner()

    async def go():
        await runner.start()
        return await resume_glossary_batches(runner)

    assert asyncio.run(go()) == 0


# ── 5. The collector ────────────────────────────────────────────────────────

def _pass1b_payload():
    return {
        "voice_profile": {
            "tone": "austere", "register": "literary",
            "narrator_pov": "third limited", "sentence_rhythm": "measured",
        },
        "character_voices": [
            {"name": "Winston", "speech_traits": "clipped", "register": "formal"},
        ],
    }


class _Fetched:
    def __init__(self, payloads=None, failed=(), truncated=(), refused=()):
        from app.glossary import PASS1B_CUSTOM_ID
        self.payload_by_custom_id = payloads if payloads is not None else {}
        self.failed_custom_ids = list(failed)
        self.truncated_custom_ids = list(truncated)
        self.refused_custom_ids = list(refused)
        self.usage_records = [{"custom_id": PASS1B_CUSTOM_ID,
                               "model": "claude-opus-4-8",
                               "usage": {"input_tokens": 2139,
                                         "output_tokens": 1549}}]

    @property
    def ok_count(self):
        return len(self.payload_by_custom_id)


def _collect(make_runner, monkeypatch, tmp_path, fetched, *, existing=None,
             stage="pass1b"):
    """Drive collect_glossary_batch against a real book dir in tmp_path."""
    import json as _json

    from app.glossary import PASS1B_CUSTOM_ID  # noqa: F401
    import app.glossary_batch as gb

    book = tmp_path / "bookdir"
    book.mkdir()
    if existing is not None:
        (book / "glossary.json").write_text(_json.dumps(existing),
                                            encoding="utf-8")

    class _Paths:
        root = book
        glossary = book / "glossary.json"
        source = book / "source.epub"

    monkeypatch.setattr("app.storage.book_paths", lambda _eid: _Paths())
    monkeypatch.setattr("app.storage.existing_valid_glossary",
                        lambda _p: existing)  # None on a voice-only run
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                        lambda *a, **k: fetched)

    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            "b", job_id="j", status="ready_to_collect", stage=stage,
            provider="anthropic", model="claude-opus-4-8",
            provider_batch_id="mb_1")
        result = await gb.collect_glossary_batch(runner, "b")
        return (result, await runner.get_glossary_batch_state("b"),
                await runner.get_state("j"),
                _json.loads((book / "glossary.json").read_text(encoding="utf-8"))
                if (book / "glossary.json").exists() else None)

    return asyncio.run(go())


def test_a_collected_pass1b_writes_the_glossary_and_ends_the_job(
        make_runner, monkeypatch, tmp_path):
    result, row, job, glossary = _collect(
        make_runner, monkeypatch, tmp_path, _Fetched({"pass1b_style": _pass1b_payload()}))
    assert result["collected"] and result["applied"]
    assert row == {}, "the chain row was not cleared after the last stage"
    assert job["status"] == "complete"
    assert glossary["voice_profile"]["tone"] == "austere"
    assert [c["name"] for c in glossary["character_voices"]] == ["Winston"]
    assert glossary["extracted_by"]["voice_profile"] == "claude-opus-4-8", \
        "provenance was not stamped, so no later run can tell the pass ran"


def test_collecting_onto_an_existing_glossary_keeps_names_and_terms(
        make_runner, monkeypatch, tmp_path):
    """The upgrade shape: a book that has names and terms and is now getting a
    voice. Everything outside Pass 1b's four fields has to survive, including
    hand edits and a formality the user set in the editor."""
    existing = {
        "names": ["Ulver"], "terms": [{"term": "warren", "description": "d"}],
        "formality": "formal",
        "extracted_by": {"names": "claude-haiku-4-5-20251001"},
    }
    _r, _row, _job, glossary = _collect(
        make_runner, monkeypatch, tmp_path,
        _Fetched({"pass1b_style": _pass1b_payload()}), existing=existing)
    assert glossary["names"] == ["Ulver"]
    assert glossary["terms"][0]["term"] == "warren"
    assert glossary["formality"] == "formal"
    assert glossary["extracted_by"]["names"] == "claude-haiku-4-5-20251001", \
        "the Pass 1a provenance was overwritten by the voice stamp"
    assert glossary["extracted_by"]["voice_profile"] == "claude-opus-4-8"


def test_nothing_usable_degrades_instead_of_failing(make_runner, monkeypatch,
                                                    tmp_path):
    """The realtime path returns False and leaves the existing glossary alone;
    a batch that failed the job would be harsher for the same provider trouble,
    and on the upgrade path it would report a book as broken while it still has
    the perfectly good glossary it started with."""
    existing = {"names": ["Ulver"], "extracted_by": {"names": "haiku"}}
    result, row, job, glossary = _collect(
        make_runner, monkeypatch, tmp_path,
        _Fetched(refused=["pass1b_style"]), existing=existing)
    assert result["collected"] and not result["applied"]
    assert job["status"] == "complete", \
        "a degraded voice pass failed the job instead of finishing it"
    assert job["phase_label"] == "No voice profile extracted"
    assert glossary is None or glossary["names"] == ["Ulver"]


def test_a_payload_that_fails_the_schema_degrades(make_runner, monkeypatch,
                                                  tmp_path):
    """Realtime answers this with a self-correction retry and then a permissive
    schema; neither exists inside a batch, so the collector degrades and leaves
    the decision to the driver."""
    result, _row, job, _g = _collect(
        make_runner, monkeypatch, tmp_path,
        _Fetched({"pass1b_style": {"voice_profile": {"tone": "only"}}}))
    assert result["collected"] and not result["applied"]
    assert job["status"] == "complete"


def test_an_unknown_stage_is_left_alone(make_runner, monkeypatch, tmp_path):
    """Guessing a handler would write the wrong fields into a real glossary.
    Same treatment the translate poller gives an unknown `kind`.

    Every named stage now has an applier, so the example has to be a genuinely
    invented name. That is the honest form anyway: the property is "a stage this
    collector does not recognise", which is what a row written by a NEWER build
    looks like to an older one after a downgrade — not "a stage we have not got
    round to". It was `candidates`, then `topups`, and chasing the unbuilt stage
    was what made it need updating twice."""
    result, row, _job, _g = _collect(
        make_runner, monkeypatch, tmp_path,
        _Fetched({"x": {}}), stage="rerank")
    assert result == {"collected": False, "reason": "unknown_stage"}
    assert row["status"] == "ready_to_collect", \
        "an unrecognised stage was cleared, losing a paid batch"


def test_collecting_a_row_that_is_not_ready_is_a_no_op(make_runner):
    """The poller spawns a collect AND the startup sweep dispatches one, so the
    same row can legitimately be offered twice."""
    import app.glossary_batch as gb
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state("b", status="polling",
                                              stage="pass1b")
        return await gb.collect_glossary_batch(runner, "b")

    assert asyncio.run(go())["reason"] == "not_ready"


def test_a_missing_key_leaves_the_row_collectable(make_runner, monkeypatch):
    """Paid results at the provider, and a key that may come back. Failing the
    row would take it out of the active scan for good."""
    import app.glossary_batch as gb
    monkeypatch.setattr(gb, "get_api_key", lambda _p: None)
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state(
            "b", status="ready_to_collect", stage="pass1b",
            provider="anthropic", provider_batch_id="mb_1")
        r = await gb.collect_glossary_batch(runner, "b")
        return r, await runner.get_glossary_batch_state("b")

    result, row = asyncio.run(go())
    assert result["reason"] == "no_api_key"
    assert row["status"] == "ready_to_collect", \
        "a missing key made a paid batch unreachable"


def test_a_raising_collector_records_the_failure(make_runner, monkeypatch):
    """Spawned as a bare task, so an escaping exception would be swallowed by
    asyncio and leave the row at ready_to_collect forever with nothing in the
    log to say why."""
    import app.glossary_batch as gb

    async def boom(_runner, _epub_id):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(gb, "collect_glossary_batch", boom)
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state("b", status="ready_to_collect")
        await gb._collect_glossary_batch_safe(runner, "b")
        return await runner.get_glossary_batch_state("b")

    row = asyncio.run(go())
    assert row["status"] == "failed"
    assert "kaboom" in (row["last_check_error"] or "")


# ── 6. The submitter ────────────────────────────────────────────────────────

def _submit(make_runner, monkeypatch, tmp_path, *, style_model="claude-opus-4-8",
            samples="Once upon a time.", existing=None, api_key="k",
            submit=None, cancel_during_submit=False):
    """Drive submit_pass1b_batch with the book and the provider faked out."""
    import app.glossary_batch as gb

    book = tmp_path / "bookdir"
    book.mkdir(exist_ok=True)

    class _Paths:
        root = book
        glossary = book / "glossary.json"
        source = book / "source.epub"

    sent: dict = {}

    def fake_submit(provider, requests, key):
        sent["provider"] = provider
        sent["requests"] = requests
        sent["api_key"] = key
        if submit is not None:
            return submit(provider, requests, key)
        return "msgbatch_live"

    monkeypatch.setattr("app.storage.book_paths", lambda _e: _Paths())
    monkeypatch.setattr("app.storage.existing_valid_glossary", lambda _p: existing)
    monkeypatch.setattr("app.epub.extract_book_chapters", lambda _s: [samples])
    monkeypatch.setattr("app.glossary.select_representative_samples",
                        lambda ch, max_chars=0: "\n".join(ch))
    # The chain builds its stage request from the ROW, so the model has to be
    # readable there — the builder cannot see this function's arguments.
    monkeypatch.setattr("app.batch_schema.submit_schema_batch", fake_submit)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: api_key)
    monkeypatch.setattr(gb, "cancel_batch_provider", lambda *a: sent.setdefault(
        "cancelled", a))
    if cancel_during_submit:
        async def fake_no_orphan(coro):
            return await coro, True
        monkeypatch.setattr("app.jobs._submit_batch_no_orphan", fake_no_orphan)

    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        try:
            batch_id = await gb.submit_glossary_chain(
                runner, job_id="j", epub_id="b", target_language="Swedish",
                style_model=style_model, name_policy="domesticate",
                run_fast_pass=False, run_style_pass=True)
            err = None
        except asyncio.CancelledError:
            batch_id, err = None, "cancelled"
        except Exception as exc:
            batch_id, err = None, exc
        return (batch_id, err, await runner.get_glossary_batch_state("b"),
                await runner.get_state("j"), sent)

    return asyncio.run(go())


def test_a_submitted_pass1b_leaves_a_row_the_poller_can_find(
        make_runner, monkeypatch, tmp_path):
    batch_id, err, row, job, sent = _submit(make_runner, monkeypatch, tmp_path)
    assert err is None and batch_id == "msgbatch_live"
    assert row["status"] == "submitted"
    assert row["stage"] == "pass1b"
    assert row["provider"] == "anthropic"
    assert row["provider_batch_id"] == "msgbatch_live"
    assert row["request_count"] == 1
    assert row["next_check_at"] > 0, \
        "the row has no next_check_at, so the poller will never look at it"
    assert job["phase"] == "glossary_batch_polling"


def test_the_name_policy_survives_the_round_trip(make_runner, monkeypatch,
                                                 tmp_path):
    """The collector needs it to build the empty base for a voice-only run, and
    it is user-set and reaches every name in the book (D-249). Dropping it here
    would silently downgrade the policy to auto on exactly the runs that have
    no glossary to carry it."""
    _b, _e, row, _j, _s = _submit(make_runner, monkeypatch, tmp_path)
    assert row["name_policy"] == "domesticate"
    assert row["target_language"] == "Swedish"


def test_the_request_carries_the_existing_glossary_as_context(
        make_runner, monkeypatch, tmp_path):
    """`_build_style_system_prompt` picks its variant from what the object
    CONTAINS, so the submitter has to hand over real contents rather than a
    flag — otherwise a book with names would be asked the no-glossary
    question."""
    _b, _e, _row, _j, sent = _submit(
        make_runner, monkeypatch, tmp_path,
        existing={"names": ["Ulver"], "terms": []})
    prompt = sent["requests"][0].system_prompt
    assert "Ulver" in prompt


def test_a_book_with_no_glossary_asks_the_other_question(
        make_runner, monkeypatch, tmp_path):
    _b, _e, _row, _j, with_names = _submit(
        make_runner, monkeypatch, tmp_path,
        existing={"names": ["Ulver"], "terms": []})
    _b2, _e2, _row2, _j2, without = _submit(
        make_runner, monkeypatch, tmp_path, existing=None)
    assert (with_names["requests"][0].system_prompt
            != without["requests"][0].system_prompt)


def test_a_custom_endpoint_is_told_to_run_in_real_time(make_runner, monkeypatch,
                                                       tmp_path):
    from app.glossary_batch import GlossaryBatchUnavailable
    _b, err, _row, _j, sent = _submit(make_runner, monkeypatch, tmp_path,
                                      style_model="custom/qwen3:8b")
    assert isinstance(err, GlossaryBatchUnavailable)
    assert "real time" in str(err)
    assert "requests" not in sent, "a custom endpoint reached the submit call"


def test_an_unintegrated_provider_names_itself(make_runner, monkeypatch,
                                               tmp_path):
    """OpenRouter, since Mistral gained an arm and every built-in provider is
    now in the queue. The subject has moved three times (Google, then Mistral,
    now this) and this is the last move it can make: OpenRouter exposes no batch
    API at all, so it is not a "not yet" a later session graduates.

    The check is that the refusal happens BEFORE anything is sent — a refusal is
    free, a half-run chain is not — and that it names the providers that would
    have worked."""
    from app.glossary_batch import GlossaryBatchUnavailable
    _b, err, _row, _j, sent = _submit(
        make_runner, monkeypatch, tmp_path,
        style_model="openrouter/meta-llama/llama-4-maverick")
    assert isinstance(err, GlossaryBatchUnavailable)
    assert "openrouter" in str(err).lower()
    assert "Anthropic" in str(err)
    assert "Mistral" in str(err)
    assert "requests" not in sent


def test_a_missing_key_does_not_reach_the_provider(make_runner, monkeypatch,
                                                   tmp_path):
    from app.glossary_batch import GlossaryBatchUnavailable
    _b, err, _row, _j, sent = _submit(make_runner, monkeypatch, tmp_path,
                                      api_key=None)
    assert isinstance(err, GlossaryBatchUnavailable)
    assert "requests" not in sent


def test_a_book_with_no_text_is_refused_before_it_is_billed(
        make_runner, monkeypatch, tmp_path):
    from app.glossary_batch import GlossaryBatchUnavailable
    _b, err, _row, _j, sent = _submit(make_runner, monkeypatch, tmp_path,
                                      samples="   ")
    assert isinstance(err, GlossaryBatchUnavailable)
    assert "requests" not in sent, "an empty book was submitted anyway"


def test_a_failed_submit_leaves_a_failed_row_not_a_phantom(
        make_runner, monkeypatch, tmp_path):
    """The row is written before the submit so a crash between the two names
    the book. If the submit then fails, the row must say so rather than sit in
    `submitted` forever with no batch id."""
    def boom(*_a):
        raise RuntimeError("provider said no")

    _b, err, row, _j, _s = _submit(make_runner, monkeypatch, tmp_path,
                                   submit=boom)
    assert isinstance(err, RuntimeError)
    assert row["status"] == "failed"
    assert "provider said no" in (row["last_check_error"] or "")


def test_a_cancel_during_submit_still_persists_the_billed_batch_id(
        make_runner, monkeypatch, tmp_path):
    """F5, one table over. The provider creates and bills the batch inside an
    uncancellable worker thread, so losing the id to a cancel would leave a
    fully-paid batch with nothing to poll, finalize or cancel — and a retry
    pays for a second one. The id is persisted FIRST, then the cancel is
    honoured and the batch cancelled at the provider."""
    _b, err, row, job, sent = _submit(make_runner, monkeypatch, tmp_path,
                                      cancel_during_submit=True)
    assert err == "cancelled", "the cancellation was swallowed"
    assert row["provider_batch_id"] == "msgbatch_live", \
        "a billed batch id was discarded by a cancel — nothing can reach it now"
    assert row["status"] == "cancelled"
    assert job["status"] == "cancelled"
    assert sent.get("cancelled"), "the billed batch was not cancelled at the provider"


# ── 7. The sidecar's gate ───────────────────────────────────────────────────

def test_every_shape_with_a_stage_is_batched_and_the_seed_is_not():
    """The gate opened when the chain got all five stages and a live run proved
    them. What stays out is the series carry-over, which has no stage — the
    backend would refuse it and fall back to realtime, which works but is the
    wrong price to have quoted.

    Read off the source because the gate is one expression and its whole job is
    to be the ONLY place that answers "can this run be batched"."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent
           / "cli/sidecar.py").read_text(encoding="utf-8")
    gate = [ln for ln in src.splitlines() if "_batchable = batch_mode" in ln]
    assert gate, "the batchable gate is gone"
    body = src.split("_batchable = batch_mode", 1)[1].split("\n\n", 1)[0]
    assert "auto_glossary or deep_analysis" in body, \
        "the gate no longer batches a run that has a glossary pass to run"
    assert "not series_seed_epub_id" in body, \
        "the gate no longer excludes the series carry-over, which has no stage"
    assert "not auto_glossary" not in body, \
        "the gate still refuses extraction runs, which now have stages"


def test_the_inline_glossary_phase_never_batches():
    """The glossary phase INSIDE a translation must never take the queue: it
    would swap a ~1.6-minute wait the user is watching for a 24-hour SLA in the
    middle of a run. `_handle_start` (translate) and `_handle_start_batch` both
    call `_run_glossary_as_phase` directly and must not learn about `batch`."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent
           / "cli/sidecar.py").read_text(encoding="utf-8")
    for handler in ("_handle_start", "_handle_start_batch"):
        body = src.split(f"async def {handler}(", 1)[1].split("\nasync def ", 1)[0]
        assert "submit_pass1b_batch" not in body, \
            f"{handler} can send the inline glossary phase to the batch queue"


def test_a_batch_that_cannot_be_had_falls_back_to_realtime():
    """The user asked for a cheaper glossary, not a different outcome. Realtime
    produces the same artifact at full price, so an unavailable batch must fall
    through rather than fail the job."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent
           / "cli/sidecar.py").read_text(encoding="utf-8")
    body = src.split("if _batchable:", 1)[1].split("await _run_glossary_as_phase(", 1)[0]
    assert "except GlossaryBatchUnavailable" in body
    assert "return" in body, \
        "a successful submit does not return — the pass would then also run " \
        "in realtime and be billed twice"


# ── 8. The frontend gate mirrors the backend one ────────────────────────────

def _ts() -> str:
    from pathlib import Path
    return (Path(__file__).resolve().parent.parent
            / "src/main.ts").read_text(encoding="utf-8")


def test_the_frontend_gate_mirrors_the_backend():
    """The price has to be known BEFORE the run, so the frontend cannot ask the
    backend what it will do — it has to predict it. That makes the two gates a
    hand-mirrored pair, which is the defect class D-240 and D-315 already cost
    this repo, so they are pinned against each other here.

    Quoting the discount on a run the backend falls back to realtime for would
    under-state the price by half — the D-251 shape, which this file has been
    wrong in twice."""
    from pathlib import Path
    py = (Path(__file__).resolve().parent.parent
          / "cli/sidecar.py").read_text(encoding="utf-8")
    backend = py.split("_batchable = batch_mode", 1)[1].split("\n\n", 1)[0]
    frontend = _ts().split("function glossaryBatchWillApply(", 1)[1] \
                    .split("\n}", 1)[0]

    pairs = [
        ("auto_glossary or deep_analysis",
         "!glossaryToggle.checked && !deepAnalysisToggle.checked"),
        ("not series_seed_epub_id", "selectedSeriesSeed() != null"),
        # D-717: the queued chain reads the whole book, so a glossary scoped
        # to the chosen chapters is not batchable.
        ("not glossary_scope", "glossaryScopeWire()"),
    ]
    for py_term, ts_term in pairs:
        assert py_term in backend, f"the backend gate lost {py_term!r}"
        assert ts_term in frontend, \
            f"the frontend gate lost {ts_term!r}, so it will quote a batch " \
            f"price for a run the backend refuses to batch"


def test_the_frontend_gate_checks_BOTH_models_providers():
    """One term the backend does NOT have in that expression, and must not:
    the backend discovers an unintegrated provider inside the submitter and
    falls back to realtime, which is right. But the price is quoted before that
    happens, so the frontend has to know in advance which providers have a
    schema-batch integration.

    BOTH models, because a chain runs its extraction stages on the fast model
    and voice on the style model. Checking only the voice model would promise
    the discount on a run whose Pass 1a the backend sends to realtime — and
    that is now the common shape rather than an unreachable one."""
    frontend = _ts().split("function glossaryBatchWillApply(", 1)[1] \
                    .split("\n}", 1)[0]
    for accessor, why in (
        ("effectiveGlossaryFastModel", "extraction"),
        ("effectiveGlossaryStyleModel", "voice"),
    ):
        assert accessor in frontend, \
            f"the frontend quotes a batch price without consulting the {why} " \
            f"model — a Mistral one would be quoted at half what it costs"
    # Two provider lookups and two set checks: one per model. Asserted as
    # counts rather than as the literal `modelToProvider(accessor())` because
    # each model is now read into a local and passed through two gates (the
    # provider set AND the free-tier check), so the two calls are no longer
    # inlined into one expression.
    assert frontend.count("modelToProvider(") == 2
    assert frontend.count("SCHEMA_BATCH_PROVIDERS.has(") == 2
    assert 'mode !== "batch"' in frontend


def test_a_free_google_key_is_not_quoted_a_batch_price():
    """The second gate, and it is a property of the KEY rather than of the
    provider — which is why it cannot live in SCHEMA_BATCH_PROVIDERS.

    Google's Batch API is Tier 1+; a free key is refused at create with a bare
    "400 FAILED_PRECONDITION". The backend classifies that and falls back to
    realtime, so the run works — but the price was quoted before any of that,
    and the shipped gate for it (`batchBlockReasonFor`) reads the TRANSLATE
    model's family, so an Anthropic translation with a Gemini glossary model
    slips past it entirely."""
    frontend = _ts().split("function glossaryBatchWillApply(", 1)[1] \
                    .split("\n}", 1)[0]
    assert frontend.count("glossaryModelBlockedByFreeTier(") == 2, \
        "a free Gemini key would be quoted half price on a glossary it " \
        "cannot queue"

    helper = _ts().split("function glossaryModelBlockedByFreeTier(", 1)[1] \
                  .split("\n}", 1)[0]
    assert 'geminiTier === "free"' in helper, \
        'the free-tier check must be `=== "free"`, never `!== "paid"`: an ' \
        'unprobed key reads as null and must not be treated as free'


def _schema_batch_providers() -> set:
    import re

    ts = _ts().split("const SCHEMA_BATCH_PROVIDERS", 1)[1].split("]", 1)[0]
    return set(re.findall(r'"([a-z]+)"', ts))


def _model_to_provider_returns() -> set:
    """Every provider id `modelToProvider` can produce, minus the sentinel."""
    import re

    body = _ts().split("function modelToProvider(", 1)[1].split("\n}", 1)[0]
    return set(re.findall(r'return "([a-z]+)"', body)) - {"unknown"}


# The one place the two provider vocabularies are allowed to differ, mirrored
# from `_normProvider` in main.ts — which exists for exactly this reason and
# whose comment names the split.
_FRONTEND_TO_BACKEND = {"gemini": "google"}


def test_the_frontend_provider_set_matches_the_backend_s():
    """The list itself, not just the shape of the check.

    This is the half-change that would otherwise ship silently: adding a
    provider to `_SUPPORTED` without widening the frontend set leaves users
    quoted full price for a run that gets the discount (harmless), and REMOVING
    one without narrowing the set quotes half for a run that pays full — the
    D-251 shape the gate exists to prevent.

    Compared THROUGH the vocabulary bridge, because the two sides genuinely
    speak different languages: the frontend's key store and
    `providerDisplayName` say "gemini", Python's `provider_of` says "google".
    Comparing the raw literals is what let the D-329 bug ship — see the test
    below."""
    from app.batch_schema import _SUPPORTED

    translated = {_FRONTEND_TO_BACKEND.get(p, p)
                  for p in _schema_batch_providers()}
    assert translated == set(_SUPPORTED), (
        f"the frontend quotes batch for {translated} while the backend batches "
        f"{set(_SUPPORTED)}"
    )


def test_the_set_speaks_the_language_of_its_own_lookups():
    """THE TEST THAT WAS MISSING, AND THE BUG IT WOULD HAVE CAUGHT.

    Every `SCHEMA_BATCH_PROVIDERS.has(...)` call passes `modelToProvider`'s
    output. D-329 wrote the set in the BACKEND's vocabulary, so it contained
    "google" while every lookup handed it "gemini" — `.has()` was always false,
    and from the moment the Gemini arm shipped every Gemini glossary model was
    quoted at FULL price and told "Google can't queue glossary passes" while the
    backend queued it happily. Reported from a real build (session 235).

    The pinning test above could not catch it: both literals said "google" and
    agreed with each other. What nobody checked was whether the KEYS could ever
    match the set — which is a question about the set and its callers, not about
    the set and the backend.

    A set entry no lookup can produce is dead; a lookup value absent from the
    set is a silent "cannot queue". Both are asserted, and the second is
    narrowed by the providers that genuinely have no batch API."""
    sett = _schema_batch_providers()
    produced = _model_to_provider_returns()

    dead = sett - produced
    assert not dead, (
        f"{dead} sits in SCHEMA_BATCH_PROVIDERS but modelToProvider can never "
        f"return it, so those entries are unreachable and the providers they "
        f"were meant to name are silently treated as unable to queue"
    )

    # OpenRouter, a custom endpoint and DeepSeek expose no batch API at all
    # (D-322; DeepSeek verified 2026-08-11 — its first-party API has no batch
    # endpoint, and batch_providers.supports_batch excludes it), so their
    # absence is the correct answer rather than an oversight. This list is the
    # place that decides "not in the set" means "cannot", not "forgotten" —
    # adding a provider here without checking is how a real batch arm would get
    # silently quoted at full price.
    NO_BATCH_API = {"openrouter", "custom", "deepseek"}
    unqueueable = produced - sett - NO_BATCH_API
    assert not unqueueable, (
        f"modelToProvider can return {unqueueable}, which the set does not "
        f"contain — those models will be quoted full price and told they "
        f"cannot be queued"
    )


def test_the_free_tier_gate_speaks_the_same_language():
    """The second half of the same bug, and the reason both had to be fixed at
    once. `glossaryModelBlockedByFreeTier` compared `modelToProvider(model)` to
    "google", so it never fired — invisibly, because the set mismatch was
    already forcing every Gemini run to quote full price. Fixing only the set
    would have un-masked this and started quoting a FREE Gemini key half price
    for a run it cannot queue."""
    helper = _ts().split("function glossaryModelBlockedByFreeTier(", 1)[1] \
                  .split("\n}", 1)[0]
    compared = set(re.findall(r'modelToProvider\(model\) === "([a-z]+)"',
                              helper))
    assert compared, "the gate no longer compares modelToProvider's output"
    assert compared <= _model_to_provider_returns(), (
        f"the gate compares against {compared}, which modelToProvider can "
        f"never return — it can never fire"
    )


def test_each_model_is_only_checked_when_its_passes_run():
    """A voice-only run must not be gated on an extraction model it never calls.

    The two checks are each guarded by their own toggle for that reason; a
    single unconditional check of both would refuse the shape that has been
    shipping since D-322 whenever the user's fast model happened to be Gemini.
    """
    frontend = _ts().split("function glossaryBatchWillApply(", 1)[1] \
                    .split("\n}", 1)[0]
    fast_at = frontend.index("effectiveGlossaryFastModel")
    style_at = frontend.index("effectiveGlossaryStyleModel")
    assert "glossaryToggle.checked" in frontend[:fast_at].rsplit("if (", 1)[-1]
    assert "deepAnalysisToggle.checked" in frontend[:style_at].rsplit("if (", 1)[-1]


def test_the_price_is_halved_only_by_the_gate():
    """Not "whenever Batch is selected". estimateJobCostUsd prices the glossary
    and voice passes at the realtime rate unconditionally, and correctly so —
    they run in realtime inside a translation whatever the Speed card says.
    This button is the one surface where that can be false."""
    body = _ts().split("function renderOptionCostBadges(", 1)[1] \
                .split("\n}", 1)[0]
    # The ASSIGNMENT, not a mention. `glossaryBatchWillApply()` also appears in
    # the comment above it, so the loose substring passed a mutation that
    # replaced the call with `mode === "batch"` — the exact defect this test
    # exists to catch, surviving the test written to catch it.
    assert "const batched = glossaryBatchWillApply();" in body, \
        "the badge no longer halves on the narrow gate; if it halves on " \
        "`mode === \"batch\"` it under-states the price by half on every run " \
        "the backend falls back to realtime for"
    assert "batched ? BATCH_DISCOUNT : 1" in body


def test_the_button_title_has_one_writer():
    """updateTimeEstimate calls renderOptionCostBadges and THEN
    updateStartBtnState, so a second writer would simply be overwritten — and a
    control whose tooltip depends on which of two functions ran last is the
    drift this file has paid for before."""
    src = _ts()
    assert src.count("buildGlossaryBtn.title") == 1, \
        "buildGlossaryBtn.title has more than one writer"
    owner = src.split("function updateStartBtnState(", 1)[1].split("\n}", 1)[0]
    assert "buildGlossaryBtn.title" in owner, \
        "the title writer moved out of updateStartBtnState"
    assert "actions.buildGlossary.title.queued" in owner


def test_the_payload_carries_the_flag_from_the_same_predicate():
    """What the user was quoted and what the run does cannot disagree."""
    body = _ts().split("async function runGlossaryForReview(", 1)[1] \
                .split("\n}", 1)[0]
    assert "batch: glossaryBatchWillApply()" in body


def test_the_batch_tooltip_carries_the_wait_and_what_closing_the_app_does():
    """The wait goes from about a minute to anywhere up to a day. That is a
    bigger surprise than the saving is a gift, so the tooltip has to carry it —
    and what closing Libyx actually does to it.

    THE SECOND HALF OF THE CORRECTION BELOW. When Pass 1b was the only stage,
    "you can close Libyx while it runs" was true: one batch sat at the provider
    and a restart collected it. A five-stage chain advances only while the app is
    open, because the poll loop lives in the sidecar and each stage is submitted
    by the collect of the one before — `resume_glossary_batches` exists precisely
    to pick up stages that finished while the app was gone. So the promise
    survived the same change that made the "voice & style" wording false, and was
    caught one session later (session 231).

    Both halves are asserted, because they are separately temptingly wrong:
    dropping the reassurance would make the queue look risky (closing loses
    nothing), and dropping the condition makes it look unattended."""
    import json
    from pathlib import Path
    cat = json.loads((Path(__file__).resolve().parent.parent
                      / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    tip = cat["actions.buildGlossary.title.queued"]
    assert "queue" in tip.lower()
    assert "loses nothing" in tip.lower(), \
        "the tooltip no longer reassures that closing Libyx costs the user " \
        "nothing already paid for"
    assert "while libyx is open" in tip.lower(), \
        "the tooltip no longer states the condition on the chain finishing; " \
        "it reads as an unattended run again"
    assert "voice & style" not in tip.lower(), \
        "the tooltip still names the voice pass as what gets queued — true " \
        "when Pass 1b was the only stage, false since the whole extraction " \
        "chain can go to the queue"


# ── 9. The chain plan ───────────────────────────────────────────────────────

def test_the_plan_is_the_order_build_glossary_fast_runs_in():
    """`plan_for` is the one place that answers "can this run be queued", and
    the ORDER it answers with is the contract. Each stage reads what the
    previous ones wrote — the candidate pass subtracts what Pass 1a returned,
    the term pass is handed both lists as an exclusion set, the top-up can only
    fill a form on an entry that exists — so a swap is not a reordering but a
    different glossary.

    An empty plan means realtime, which is a working answer, not a failure."""
    from app.glossary_batch import plan_for

    assert plan_for(run_fast_pass=False, run_style_pass=True) == ["pass1b"]
    assert plan_for(run_fast_pass=False, run_style_pass=False) == []
    assert plan_for(run_fast_pass=True, run_style_pass=True) == [
        "pass1a", "candidates", "topups", "pass1b"]
    assert plan_for(run_fast_pass=True, run_style_pass=False) == [
        "pass1a", "candidates", "topups"]
    assert plan_for(run_fast_pass=True, run_style_pass=True,
                    deep_terms=True) == [
        "pass1a", "candidates", "terms", "topups", "pass1b"]


def test_the_term_stage_sits_between_the_candidate_pass_and_the_top_up():
    """Both halves of that placement are measurements, not taste.

    AFTER the candidates, because that pass adds to the names and terms this one
    is handed as an exclusion list. BEFORE the top-up, because the term pass
    contributed 67 of 288 terms with no rendering on the measured book, and with
    the top-up ahead of it those blanks were unreachable — the one glossary
    channel measured to change translation output left empty on precisely the
    entries the pass was built to contribute.
    """
    from app.glossary_batch import plan_for

    plan = plan_for(run_fast_pass=True, run_style_pass=True, deep_terms=True)
    assert plan.index("candidates") < plan.index("terms") < plan.index("topups")


def test_the_plan_is_stored_on_the_row(make_runner, monkeypatch, tmp_path):
    """The chain outlives the process, so a plan that lived only in the
    starting function's frame is a plan a resumed chain cannot see."""
    _b, _e, row, _j, _s = _submit(make_runner, monkeypatch, tmp_path)
    assert row["stage_plan"] == ["pass1b"]
    assert row["stage_index"] == 1 and row["stage_total"] == 1


def test_the_next_stage_comes_from_the_plan_not_from_the_glossary():
    """Each stage writes into the glossary, so a driver that asked "what should
    run next?" by reading the glossary's current contents would get a different
    answer every time it asked — which is how a chain skips a stage or repeats
    one forever. The plan is decided once and read back."""
    from app.glossary_batch import _next_stage
    plan = ["pass1a", "terms", "pass1b"]
    assert _next_stage({"stage_plan": plan, "stage": "pass1a"}) == "terms"
    assert _next_stage({"stage_plan": plan, "stage": "terms"}) == "pass1b"
    assert _next_stage({"stage_plan": plan, "stage": "pass1b"}) is None


def test_a_row_with_no_plan_owes_nothing():
    """A row written before plans existed, or a stage that is not in its own
    plan. Both mean "nothing more is owed" rather than "guess" — guessing here
    submits a paid request."""
    from app.glossary_batch import _KNOWN_STAGES, _next_stage
    # A stage that is NOT last in _KNOWN_STAGES, deliberately. The first version
    # of this test used `pass1b`, which is last — so a mutation that fell back
    # to guessing the full chain returned None anyway and the test passed. The
    # defect it has to catch is a planless row submitting a PAID request for a
    # stage nobody asked for, and only a non-final stage can show that.
    assert _KNOWN_STAGES[0] == "pass1a" and _KNOWN_STAGES[-1] != "pass1a"
    assert _next_stage({"stage": "pass1a"}) is None, \
        "a row with no plan guessed the next stage and would submit a paid " \
        "batch for it"
    assert _next_stage({"stage": "pass1b"}) is None
    assert _next_stage({"stage_plan": ["pass1a"], "stage": "terms"}) is None


def test_collecting_a_middle_stage_submits_the_next_one(make_runner,
                                                        monkeypatch, tmp_path):
    """The chain step. Applying a stage is not the end of the job unless the
    plan says so."""
    import app.glossary_batch as gb
    submitted: list[str] = []

    async def fake_submit_stage(_runner, *, epub_id, meta, stage):
        submitted.append(stage)
        return "mb_next"

    monkeypatch.setattr(gb, "_submit_stage", fake_submit_stage)

    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            "b", job_id="j", status="ready_to_collect", stage="pass1b",
            provider="anthropic", model="m", provider_batch_id="mb_1",
            stage_plan=["pass1b", "terms"])
        monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
        monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                            lambda *a, **k: _Fetched({"pass1b_style":
                                                      _pass1b_payload()}))
        monkeypatch.setattr(gb, "_apply_pass1b",
                            lambda *a, **k: _true_coro())
        result = await gb.collect_glossary_batch(runner, "b")
        return result, await runner.get_glossary_batch_state("b"), \
            await runner.get_state("j")

    result, row, job = asyncio.run(go())
    assert result["next_stage"] == "terms"
    assert submitted == ["terms"]
    assert row != {}, "the row was cleared while the chain still had a stage"
    assert job["status"] == "running", \
        "the job was completed with a stage still owed"


async def _true_coro():
    return True


def test_a_cancelled_chain_collects_its_stage_but_submits_nothing_further(
        make_runner, monkeypatch, tmp_path):
    """Cancel must mean "no more of my money", and only the collector can make
    that true.

    The poller has a cancel check, and it is not enough on its own: it fires on
    a tick up to five minutes away, while a collect is spawned the instant a
    batch completes and the startup sweep dispatches one with no tick at all.
    Without a check here, a user who cancelled during the term pass would be
    billed for Pass 1b afterwards — the one thing the confirmation dialog
    promises cancelling prevents.

    Collecting still happens. Those results are paid for and are what the
    earlier stages bought; discarding them is the outcome `ready_to_collect`
    exists to prevent."""
    import app.glossary_batch as gb
    submitted: list[str] = []

    async def fake_submit_stage(_runner, *, epub_id, meta, stage):
        submitted.append(stage)
        return "mb_next"

    monkeypatch.setattr(gb, "_submit_stage", fake_submit_stage)
    applied: list[bool] = []

    async def fake_apply(*_a, **_k):
        applied.append(True)
        return True

    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            "b", job_id="j", status="ready_to_collect", stage="pass1b",
            provider="anthropic", model="m", provider_batch_id="mb_1",
            stage_plan=["pass1b", "terms"])
        await runner.cancel("j")
        monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
        monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                            lambda *a, **k: _Fetched({"pass1b_style":
                                                      _pass1b_payload()}))
        monkeypatch.setattr(gb, "_apply_pass1b", fake_apply)
        result = await gb.collect_glossary_batch(runner, "b")
        return result, await runner.get_glossary_batch_state("b")

    result, row = asyncio.run(go())
    assert submitted == [], \
        "a cancelled chain submitted — and paid for — its next stage"
    assert applied == [True], \
        "the collected stage was discarded; it was already paid for"
    assert result["cancelled_before"] == "terms"
    assert row["status"] == "cancelled"


def test_a_chain_that_cannot_continue_keeps_what_was_already_written(
        make_runner, monkeypatch, tmp_path):
    """Earlier stages' output is on disk and paid for. Clearing the row would
    read as "finished" for a glossary missing half its passes, so the row fails
    instead — which is also what leaves the provider_batch_id reachable."""
    import app.glossary_batch as gb

    async def boom(_runner, *, epub_id, meta, stage):
        raise gb.GlossaryBatchUnavailable("no key")

    monkeypatch.setattr(gb, "_submit_stage", boom)
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            "b", job_id="j", status="ready_to_collect", stage="pass1b",
            provider="anthropic", model="m", provider_batch_id="mb_1",
            stage_plan=["pass1b", "terms"])
        monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
        monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                            lambda *a, **k: _Fetched({"pass1b_style":
                                                      _pass1b_payload()}))
        monkeypatch.setattr(gb, "_apply_pass1b", lambda *a, **k: _true_coro())
        result = await gb.collect_glossary_batch(runner, "b")
        return result, await runner.get_glossary_batch_state("b")

    result, row = asyncio.run(go())
    assert result["chain_stopped"] == "terms"
    assert row["status"] == "failed"
    assert row["provider_batch_id"] == "mb_1", \
        "the failed row lost its batch id, so nothing can re-collect it"


def test_every_planned_stage_has_a_builder_and_a_label():
    """A stage in a plan with no builder is a chain that stops halfway with a
    paid batch behind it. A stage with no label is D-306 again — a progress
    screen naming the wrong pass for the whole visible wait."""
    from app.glossary_batch import _STAGE_BUILDERS, _STAGE_LABELS, plan_for
    for shape in ((False, True), (True, True), (True, False), (False, False)):
        for stage in plan_for(run_fast_pass=shape[0], run_style_pass=shape[1]):
            assert stage in _STAGE_BUILDERS, \
                f"{stage} is planned but has no request builder"
            assert stage in _STAGE_LABELS, \
                f"{stage} is planned but the progress screen has no label"


def test_the_named_stages_are_in_the_order_the_chain_needs():
    """Not the order the UI lists them in. Each stage's prompt is built from the
    previous one's answer, so the sequence is a data dependency rather than a
    presentation choice."""
    from app.glossary_batch import _KNOWN_STAGES
    assert _KNOWN_STAGES == ("pass1a", "candidates", "terms", "topups",
                             "pass1b")


# ── 10. The term pass as a stage ────────────────────────────────────────────

def _terms_book(tmp_path, monkeypatch, glossary, chapters):
    """A registered book with a glossary, for the term-pass stage."""
    import json as _json
    import app.glossary_batch as gb

    book = tmp_path / "termsbook"
    book.mkdir(exist_ok=True)
    (book / "glossary.json").write_text(_json.dumps(glossary), encoding="utf-8")

    class _Paths:
        root = book
        glossary = book / "glossary.json"
        source = book / "source.epub"

    monkeypatch.setattr("app.storage.book_paths", lambda _e: _Paths())
    monkeypatch.setattr("app.storage.existing_valid_glossary",
                        lambda _p: _json.loads((book / "glossary.json").read_text(encoding="utf-8")))
    monkeypatch.setattr("app.epub.extract_book_chapters", lambda _s: chapters)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    return book


_PROSE = ["The quick brown fox jumps over the lazy dog. " * 60]


def _base_glossary():
    return {
        "names": ["Whiskeyjack", "The Black Swan"],
        "terms": [{"term": "warren", "description": "a path of magic"}],
        "schema_version": "2.0",
        "extracted_by": {"names": "claude-haiku-4-5-20251001"},
    }


def test_the_term_stage_makes_one_request_per_slice(tmp_path, monkeypatch):
    """THE fan-out — the only stage where batching buys parallelism rather than
    just a discount."""
    from app.glossary_batch import _build_terms_requests
    from app.term_pass import _CHUNK_CHARS

    _terms_book(tmp_path, monkeypatch, _base_glossary(), _PROSE)
    para = ("Words that make a paragraph of prose. " * 40) + "\n\n"
    per_chapter = 20
    chapters = [para * per_chapter] * ((_CHUNK_CHARS * 3)
                                       // (len(para) * per_chapter) + 1)
    monkeypatch.setattr("app.epub.extract_book_chapters", lambda _s: chapters)

    reqs = _build_terms_requests("b", {"model": "claude-haiku-4-5-20251001",
                                       "target_language": "Swedish"})
    assert len(reqs) > 1, "the book did not slice — the fan-out is not exercised"
    assert [r.custom_id for r in reqs] == [
        f"terms_{i:04d}" for i in range(1, len(reqs) + 1)]


def test_every_slice_shares_one_system_prompt(tmp_path, monkeypatch):
    """Which is what makes cache_control engage here and nowhere else — and it
    is not a coincidence but D-300's measurement: the ALREADY COVERED list is
    built once and never learns what this pass itself finds."""
    from app.batch_schema import _shared_system_prompts
    from app.glossary_batch import _build_terms_requests
    from app.term_pass import _CHUNK_CHARS

    _terms_book(tmp_path, monkeypatch, _base_glossary(), _PROSE)
    para = ("Words that make a paragraph of prose. " * 40) + "\n\n"
    chapters = [para * 20] * ((_CHUNK_CHARS * 3) // (len(para) * 20) + 1)
    monkeypatch.setattr("app.epub.extract_book_chapters", lambda _s: chapters)

    reqs = _build_terms_requests("b", {"model": "m", "target_language": "Swedish"})
    assert len({r.system_prompt for r in reqs}) == 1
    assert _shared_system_prompts(reqs), \
        "the slices no longer share a prompt, so the batch will pay full input " \
        "price on every one of them"


def test_the_slices_carry_the_glossary_as_an_exclusion_list(tmp_path,
                                                            monkeypatch):
    from app.glossary_batch import _build_terms_requests
    _terms_book(tmp_path, monkeypatch, _base_glossary(), _PROSE)
    reqs = _build_terms_requests("b", {"model": "m", "target_language": "Swedish"})
    assert "Whiskeyjack" in reqs[0].system_prompt
    assert "warren" in reqs[0].system_prompt


def test_applying_the_slices_writes_the_terms_it_found(tmp_path, monkeypatch):
    import json as _json
    import app.glossary_batch as gb

    book = _terms_book(tmp_path, monkeypatch, _base_glossary(), _PROSE)

    async def go():
        fetched = _Fetched({"terms_0001": {"terms": [
            {"term": "otataral", "description": "an ore",
             "suggested_translation": "otataral-malm"},
        ]}})
        return await gb._apply_terms(None, "b",
                                     {"model": "claude-haiku-4-5-20251001",
                                      "target_language": "Swedish"}, fetched)

    assert asyncio.run(go()) is True
    g = _json.loads((book / "glossary.json").read_text(encoding="utf-8"))
    assert [t["term"] for t in g["terms"]] == ["warren", "otataral"]
    assert g["extracted_by"]["terms"] == "claude-haiku-4-5-20251001", \
        "no provenance for the terms, so a later run cannot tell the pass ran"
    assert g["extracted_by"]["names"] == "claude-haiku-4-5-20251001", \
        "the term stage overwrote Pass 1a's own provenance"


def test_a_promoted_name_leaves_names_and_its_rendering_behind(tmp_path,
                                                              monkeypatch):
    """`_apply_promotions` moves a name OUT of `names` and drops its
    name_renderings entry with it (D-280: one entity carrying two instructions
    that can disagree). Writing back only `terms` would leave it in all three."""
    import json as _json
    import app.glossary_batch as gb

    base = _base_glossary()
    base["names"] = ["The Black Swan", "A", "B", "C", "D", "E"]
    base["name_renderings"] = [{"source": "The Black Swan",
                                "target_rendering": "Svanen"}]
    book = _terms_book(tmp_path, monkeypatch, base, _PROSE)

    async def go():
        fetched = _Fetched({"terms_0001": {"terms": [
            {"term": "The Black Swan", "description": "an inn",
             "suggested_translation": "Svarta Svanen"},
        ]}})
        return await gb._apply_terms(None, "b", {"model": "m",
                                                 "target_language": "Swedish"},
                                     fetched)

    assert asyncio.run(go()) is True
    g = _json.loads((book / "glossary.json").read_text(encoding="utf-8"))
    assert "The Black Swan" not in g["names"], "the promoted name stayed in names"
    assert any(t["term"] == "The Black Swan" for t in g["terms"])
    assert g["name_renderings"] == [], \
        "the promoted name kept its rendering — two instructions for one entity"


def test_a_missing_slice_does_not_lose_the_others(tmp_path, monkeypatch):
    """The realtime loop already treats a failed slice as nothing ("a book whose
    extraction succeeded must never fail because this did"), and eleven slices'
    worth of terms is worth more than none."""
    import json as _json
    import app.glossary_batch as gb

    # A book that actually slices in two — the first version of this test asked
    # for slice 2 of a one-slice book, which is not a missing slice but a slice
    # that was never planned.
    from app.term_pass import _CHUNK_CHARS
    para = ("Words that make a paragraph of prose. " * 40) + "\n\n"
    chapters = [para * 20] * ((_CHUNK_CHARS * 2) // (len(para) * 20) + 1)
    book = _terms_book(tmp_path, monkeypatch, _base_glossary(), chapters)

    async def go():
        from app.glossary_batch import _build_terms_requests
        assert len(_build_terms_requests(
            "b", {"model": "m", "target_language": "Swedish"})) >= 2
        fetched = _Fetched({"terms_0002": {"terms": [
            {"term": "otataral", "description": "an ore"},
        ]}})
        return await gb._apply_terms(None, "b", {"model": "m",
                                                 "target_language": "Swedish"},
                                     fetched)

    assert asyncio.run(go()) is True
    g = _json.loads((book / "glossary.json").read_text(encoding="utf-8"))
    assert any(t["term"] == "otataral" for t in g["terms"])


def test_a_glossary_edited_mid_flight_is_applied_and_reported(tmp_path,
                                                              monkeypatch,
                                                              caplog):
    """The editor can write glossary.json while a batch is in the queue. The
    answers are still applied — the rebuilt `blocked` comes from the CURRENT
    file, which is what stops a slice re-adding what the user just wrote — but
    the drift has to be visible, because the dupes_* attribution below it is
    then against a list the model never saw."""
    import app.glossary_batch as gb

    _terms_book(tmp_path, monkeypatch, _base_glossary(), _PROSE)

    async def go():
        fetched = _Fetched({"terms_0001": {"terms": [
            {"term": "otataral", "description": "an ore"},
        ]}})
        with caplog.at_level("WARNING"):
            return await gb._apply_terms(
                None, "b",
                {"model": "m", "target_language": "Swedish",
                 "stage_prompt_hash": "0000000000000000"}, fetched)

    assert asyncio.run(go()) is True, \
        "a changed exclusion list threw the paid answers away"
    assert "changed while the batch was running" in caplog.text


def test_the_submitted_prompt_is_fingerprinted_on_the_row(make_runner,
                                                          monkeypatch,
                                                          tmp_path):
    """What makes the drift above detectable rather than silent."""
    _b, _e, row, _j, _s = _submit(make_runner, monkeypatch, tmp_path)
    assert row["stage_prompt_hash"], "no fingerprint of what was sent"
    assert len(row["stage_prompt_hash"]) == 16


def test_terms_has_both_a_builder_and_an_applier():
    """A stage with only half the pair lands in a plan and stops the chain
    halfway with a paid batch behind it."""
    from app.glossary_batch import (_STAGE_APPLIERS, _STAGE_BUILDERS,
                                    _STAGE_LABELS)
    for stage in ("pass1b", "terms"):
        assert stage in _STAGE_BUILDERS
        assert stage in _STAGE_APPLIERS
        assert stage in _STAGE_LABELS


def test_the_slices_are_absorbed_in_slice_order(tmp_path, monkeypatch):
    """The correctness argument for batching the term pass, and nothing else
    tested it: `blocked` grows as answers are absorbed, so a term found in
    slice 1 blocks a repeat in slice 5. Sorting the batch's answers back into
    the order the realtime loop would have seen them is what makes the two
    paths produce the same glossary.

    Made observable by having two slices propose the SAME term with different
    renderings. In order, slice 1's rendering is the one stored. Absorbed in
    any other order, slice 2's is — same twelve answers, different glossary."""
    import json as _json
    import app.glossary_batch as gb
    from app.term_pass import _CHUNK_CHARS

    para = ("Words that make a paragraph of prose. " * 40) + "\n\n"
    chapters = [para * 20] * ((_CHUNK_CHARS * 2) // (len(para) * 20) + 1)
    book = _terms_book(tmp_path, monkeypatch, _base_glossary(), chapters)

    async def go():
        fetched = _Fetched({
            "terms_0001": {"terms": [{"term": "otataral",
                                      "description": "from slice one",
                                      "suggested_translation": "FIRST"}]},
            "terms_0002": {"terms": [{"term": "otataral",
                                      "description": "from slice two",
                                      "suggested_translation": "SECOND"}]},
        })
        return await gb._apply_terms(None, "b", {"model": "m",
                                                 "target_language": "Swedish"},
                                     fetched)

    assert asyncio.run(go()) is True
    g = _json.loads((book / "glossary.json").read_text(encoding="utf-8"))
    stored = [t for t in g["terms"] if t["term"] == "otataral"]
    assert len(stored) == 1, "the same term was stored twice"
    assert stored[0]["suggested_translation"] == "FIRST", \
        "the slices were absorbed out of order — the same answers now produce " \
        "a different glossary than the realtime loop would have"


# ── 6. The book must stay busy while its chain is alive at the provider ──────
#
# Same family as the separation group above, from the other side: not "does a
# glossary row leak into a translate reader", but "does a translate-only reader
# fail to see a glossary row that is there". `get_running_job_for_epub` is the
# guard `_refuse_if_busy` (cli/sidecar.py) uses to stop a second job on one
# book. It asked `batch_state` and nothing else, so a live chain read as no
# backing at all.
#
# The scenario is not exotic: `start()`'s sweep only interrupts rows older than
# the 120 s grace, so a kill + relaunch INSIDE that window leaves a `running`
# row with a pre-boot `updated_at` — which is exactly the input this lazy
# reconcile exists for. The user in the 0.3.3 field report restarted the app
# twice while a chain was in flight.
#
# The cost is money, not tidiness: `glossary_batch_state` is keyed by epub_id,
# one row per book, so the second chain overwrites the first's
# `provider_batch_id` and the paid batch at the provider becomes unreachable.


async def _kill_and_relaunch(db_path: str, epub_id: str, backing: str):
    """Session 1 leaves a live job; session 2 asks whether the book is busy.

    `backing` is 'glossary', 'translate' or 'none'. No `stop()` on session 1 —
    that is the graceful path, and it flips running→interrupted. A hard kill is
    the whole point.
    """
    from app.job_runner import JobRunner

    first = JobRunner(db_path)
    await first.start()
    await first.set_state("job-1", status="running", epub_id=epub_id,
                          phase="glossary_batch_polling",
                          provider_batch_id="batch_first")
    if backing == "glossary":
        await first.set_glossary_batch_state(
            epub_id, status="polling", job_id="job-1", stage="terms",
            provider_batch_id="batch_first")
    elif backing == "translate":
        await first.set_batch_state(
            epub_id, status="polling", job_id="job-1", kind="translate",
            provider_batch_id="batch_first")
    await first._conn.close()
    first._conn = None

    second = JobRunner(db_path)
    await second.start()
    try:
        return await second.get_running_job_for_epub(epub_id)
    finally:
        await second.stop()


def test_a_live_glossary_chain_keeps_the_book_busy(tmp_path):
    """The bug: this returned None and freed the book under a running chain."""
    db = str(tmp_path / "state.db")
    got = asyncio.run(_kill_and_relaunch(db, "12e187813e1d", "glossary"))
    assert got == "job-1", (
        "the book was freed while its glossary chain is still at the provider "
        "— a second chain will overwrite the row and orphan the paid batch")


def test_a_live_translate_batch_still_keeps_the_book_busy(tmp_path):
    """The arm that already worked. Here so a future edit cannot trade one for
    the other."""
    db = str(tmp_path / "state.db")
    assert asyncio.run(_kill_and_relaunch(db, "12e187813e1d", "translate")) == "job-1"


def test_a_phantom_job_with_no_batch_behind_it_is_still_freed(tmp_path):
    """F9's actual purpose, which the fix must not cost: a `running` row with
    nothing at any provider behind it is a crash artifact, and refusing every
    future job for that book is how the whole book gets wedged for a session."""
    db = str(tmp_path / "state.db")
    assert asyncio.run(_kill_and_relaunch(db, "12e187813e1d", "none")) is None
