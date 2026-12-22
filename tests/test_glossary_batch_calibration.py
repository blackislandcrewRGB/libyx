"""What a batched glossary costs, and whether the app can say so.

A glossary pass reaches the book's visible cost through ONE channel: a
calibration record with a glossary `job_kind`, summed by
`_glossary_calibration_totals` and folded into the translate's total by
`_attach_glossary_stats` (D-288, D-310). The realtime path writes one. The batch
path wrote none — so a glossary the user paid for read as free in every surface
that shows money, which is the one direction a cost display must never be wrong
in.

These tests are about the receipt, not about the glossary: several of them let
the pass produce nothing at all, because the tokens were spent either way.
"""

import asyncio
import json

import pytest

from app.calibration import calibration_dir
from app.storage import BookPaths

# The live numbers from the first sharp Pass 1b batch (D-322,
# msgbatch_01ExampleHaikuPass1b): the input side is byte-identical to
# realtime, which is what makes "same request, other queue" checkable at all.
_INPUT_TOKENS = 2139
_OUTPUT_TOKENS = 1549
_MODEL = "claude-opus-4-8"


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
    """A finished batch, with its usage bill attached.

    `usage_records` is populated independently of the payloads on purpose —
    a refused or truncated request was still billed, and half these tests turn
    exactly on that.
    """

    def __init__(self, payloads=None, *, refused=(), usage=True,
                 model=_MODEL, custom_id=None):
        from app.glossary import PASS1B_CUSTOM_ID

        self.payload_by_custom_id = payloads if payloads is not None else {}
        self.failed_custom_ids = []
        self.truncated_custom_ids = []
        self.refused_custom_ids = list(refused)
        self.usage_records = [{
            "custom_id": custom_id or PASS1B_CUSTOM_ID,
            "model": model,
            "usage": {"input_tokens": _INPUT_TOKENS,
                      "output_tokens": _OUTPUT_TOKENS},
        }] if usage else []

    @property
    def ok_count(self):
        return len(self.payload_by_custom_id)


@pytest.fixture
def book(tmp_path, monkeypatch):
    """A registered book on disk, with `book_paths` pointing at it."""
    root = tmp_path / "bookdir"
    root.mkdir()
    paths = BookPaths(epub_id="abc123def456", root=root)
    monkeypatch.setattr("app.storage.book_paths", lambda _eid: paths)
    return paths


def _records(paths):
    """Every calibration record on disk for this book, by file stem."""
    corpus = calibration_dir(paths.epub_id)
    if not corpus.exists():
        return {}
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in corpus.glob("*.json")}


def _drive(make_runner, monkeypatch, paths, stages, *, existing=None):
    """Collect each (stage, fetched) pair in turn against one chain row.

    One runner and one job_id across the whole list, which is what a real chain
    looks like — and what makes the per-stage filing question answerable.

    `_submit_stage` is stubbed out, so the chain advances without sending
    anything: these tests are about what a COLLECTED stage records, and a real
    submit would need a provider. The plan is set to exactly the stages being
    driven so the row survives until the last one, which is where the chain's
    total lands.
    """
    import app.glossary_batch as gb

    monkeypatch.setattr("app.storage.existing_valid_glossary",
                        lambda _p: existing)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")

    async def _no_submit(*_a, **_k):
        return "mb_next"

    monkeypatch.setattr(gb, "_submit_stage", _no_submit)

    runner = make_runner()
    plan = [stage for stage, _ in stages]
    out = []

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        for stage, fetched in stages:
            monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                                lambda *a, **k: fetched)
            await runner.set_glossary_batch_state(
                paths.epub_id, job_id="j", status="ready_to_collect",
                stage=stage, stage_plan=plan, provider="anthropic",
                model=_MODEL, style_model=_MODEL, fast_model=_MODEL,
                provider_batch_id="mb_1", target_language="Swedish",
                submitted_at=1000.0)
            out.append(await gb.collect_glossary_batch(runner, paths.epub_id))
        return await runner.get_state("j")

    job = asyncio.run(go())
    return out, job


def _realtime_cost(model=_MODEL):
    """What these exact tokens would have cost at full rate."""
    from app.pricing import compute_cost_usd
    return compute_cost_usd({model: {"calls": 1,
                                     "prompt_tokens": _INPUT_TOKENS,
                                     "completion_tokens": _OUTPUT_TOKENS}})


# ── The record exists at all ─────────────────────────────────────────────────

def test_a_collected_stage_leaves_a_calibration_record(make_runner, monkeypatch,
                                                       book):
    _drive(make_runner, monkeypatch, book,
           [("pass1b", _Fetched({"pass1b_style": _pass1b_payload()}))])

    records = _records(book)
    assert records, \
        "a batched glossary pass was paid for and left no receipt anywhere"
    (rec,) = records.values()
    assert rec["job_kind"] == "glossary", \
        "the record's job_kind is what _glossary_calibration_records filters on"
    assert rec["mode"] == "batch"
    assert rec["models"]["pass1b"] == _MODEL
    assert rec["total_cost_usd"] > 0
    assert rec["per_pass_usage"]["pass1b"] is not None, \
        "the stage was filed under no pass, so nothing can attribute its spend"
    assert rec["per_pass_usage"]["pass1b"]["calls"] == 1

    # The corpus-wide convention for a BATCH record, pinned here so it reads as
    # a convention rather than a defect: `PassUsage.from_snapshot_diff` builds
    # its delta from eight keys, none of them `*_batch`, so a batch pass's token
    # cells are 0 and the tokens live in `usage_by_model_full`. Every
    # batch-translate record in the corpus has the same shape, and
    # `scripts/diag/calibration_fit.totals_from_ubm` exists to read around it.
    # Changing it would make old and new records mean different things under
    # unchanged field names — see that function's docstring before touching it.
    assert rec["per_pass_usage"]["pass1b"]["input_tokens"] == 0
    assert rec["usage_by_model_full"][_MODEL]["prompt_tokens_batch"] == \
        _INPUT_TOKENS


def test_the_record_is_what_the_book_total_reads(make_runner, monkeypatch, book):
    """The whole point: the number has to arrive where the app shows money.

    `_attach_glossary_stats` is the function the colophon, Book details and a
    later translate all go through, and it reads calibration records — nothing
    else. A record the totals reader does not pick up is the same as no record.
    """
    from app.jobs import _attach_glossary_stats

    _drive(make_runner, monkeypatch, book,
           [("pass1b", _Fetched({"pass1b_style": _pass1b_payload()}))])

    stats = _attach_glossary_stats({"cost_usd": 1.0}, book)
    assert stats["glossary_cost_usd"] > 0, \
        "the batched glossary reads as free to every surface that shows cost"
    assert stats["glossary_usage_by_model"][_MODEL]["prompt_tokens_batch"] == \
        _INPUT_TOKENS


# ── The filing decision: one record per stage ────────────────────────────────

def test_each_stage_files_its_own_receipt(make_runner, monkeypatch, book):
    """A chain's stages must not overwrite each other's records.

    `emit_calibration_record` names the file after the job_id it is given, and a
    chain shares one job_id across every stage — so filing under the bare job_id
    would leave the LAST stage's cost as the whole chain's cost. That is D-310's
    defect moved to the writing side, where summing on the read cannot repair it.
    """
    from app.jobs import _glossary_calibration_totals

    _drive(make_runner, monkeypatch, book, [
        # Two stages, two models' worth of spend, one job_id.
        ("pass1a", _Fetched(usage=True, custom_id="pass1a_extract")),
        ("pass1b", _Fetched({"pass1b_style": _pass1b_payload()})),
    ])

    records = _records(book)
    assert len(records) == 2, \
        f"one stage overwrote the other's receipt: {sorted(records)}"
    assert sorted(records) == ["j-pass1a", "j-pass1b"]
    assert records["j-pass1a"]["per_pass_usage"]["pass1a"] is not None, \
        "a term/candidate/top-up stage belongs in the pass1a cell, as it does " \
        "in realtime — it runs inside build_glossary_fast there"
    assert records["j-pass1a"]["per_pass_usage"]["pass1b"] is None
    assert records["j-pass1b"]["per_pass_usage"]["pass1b"] is not None

    totals = _glossary_calibration_totals(book)
    assert totals["record_count"] == 2
    assert totals["total_cost_usd"] == pytest.approx(
        records["j-pass1a"]["total_cost_usd"]
        + records["j-pass1b"]["total_cost_usd"])


def test_collecting_the_same_stage_twice_does_not_double_bill(
        make_runner, monkeypatch, book):
    """The poller spawns a collect AND the startup sweep dispatches one.

    Keying the record by stage makes the second one rewrite the first rather
    than add to it — which is why the key is the stage and not a counter.
    """
    from app.jobs import _glossary_calibration_totals

    _drive(make_runner, monkeypatch, book, [
        ("pass1a", _Fetched(usage=True, custom_id="pass1a_extract")),
        ("pass1a", _Fetched(usage=True, custom_id="pass1a_extract")),
    ])

    assert len(_records(book)) == 1
    totals = _glossary_calibration_totals(book)
    assert totals["total_cost_usd"] == pytest.approx(_realtime_cost() * 0.5)


# ── The discount the user chose the queue for ────────────────────────────────

def test_the_queue_discount_reaches_the_number(make_runner, monkeypatch, book):
    """Batch tokens must land in the `*_batch` bucket fields.

    That routing is the only thing that applies BATCH_DISCOUNT_MULTIPLIER in
    `compute_cost_usd`. Recorded as ordinary usage the tokens would be priced at
    full rate — the receipt would exist and still be wrong, by exactly the
    saving the feature exists to deliver.
    """
    _drive(make_runner, monkeypatch, book,
           [("pass1b", _Fetched({"pass1b_style": _pass1b_payload()}))])

    (rec,) = _records(book).values()
    bucket = rec["usage_by_model_full"][_MODEL]
    assert bucket["prompt_tokens_batch"] == _INPUT_TOKENS
    assert bucket["completion_tokens_batch"] == _OUTPUT_TOKENS
    assert bucket["prompt_tokens"] == 0 and bucket["completion_tokens"] == 0, \
        "batch tokens leaked into the full-rate fields"
    assert rec["total_cost_usd"] == pytest.approx(_realtime_cost() * 0.5)


# ── What must NOT be written ─────────────────────────────────────────────────

def test_a_stage_that_reported_no_usage_writes_no_record(make_runner,
                                                         monkeypatch, book):
    """No fabricated $0.00.

    An all-zero record naming a model reads as "it ran and cost nothing" — the
    falsehood D-230 took out of the cost columns — on precisely the stage whose
    requests all failed and which the user is most likely to run again.
    """
    _drive(make_runner, monkeypatch, book,
           [("pass1b", _Fetched(refused=["pass1b_style"], usage=False))])

    assert _records(book) == {}


def test_the_emit_leaves_no_aggregator_bound(make_runner, monkeypatch, book):
    """D-309's lesson, applied before it can be repeated.

    `set_current_aggregator` binds a ContextVar and a coroutine shares its
    caller's context, so an unreset binding would follow the collector into the
    next stage's submit — and every later snapshot diff would start from a
    before-snapshot that already held this stage's tokens.
    """
    from app.usage_aggregator import current_aggregator

    import app.glossary_batch as gb

    monkeypatch.setattr("app.storage.existing_valid_glossary", lambda _p: None)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                        lambda *a, **k: _Fetched({"pass1b_style":
                                                  _pass1b_payload()}))
    runner = make_runner()
    seen = {}

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            book.epub_id, job_id="j", status="ready_to_collect", stage="pass1b",
            provider="anthropic", model=_MODEL, provider_batch_id="mb_1",
            target_language="Swedish", submitted_at=1000.0)
        await gb.collect_glossary_batch(runner, book.epub_id)
        seen["after"] = current_aggregator()

    asyncio.run(go())
    assert seen["after"] is None, \
        "the collector left an aggregator bound in its caller's context"


# ── The receipt survives what the pass does ──────────────────────────────────

def test_a_degraded_stage_still_leaves_its_receipt(make_runner, monkeypatch,
                                                   book):
    """A refusal is a paid request whose answer we cannot use.

    The pass produces nothing and the book keeps the glossary it had — and the
    bill is identical to a successful run's.
    """
    results, _job = _drive(
        make_runner, monkeypatch, book,
        [("pass1b", _Fetched(refused=["pass1b_style"]))],
        existing={"names": ["Ulver"], "extracted_by": {"names": "haiku"}})

    assert results[0]["applied"] is False, "the pass was expected to degrade"
    (rec,) = _records(book).values()
    assert rec["total_cost_usd"] == pytest.approx(_realtime_cost() * 0.5)


def test_an_applier_that_raises_still_leaves_the_receipt(make_runner,
                                                         monkeypatch, book):
    """The ordering test: the receipt is written before the answers are applied.

    `_collect_glossary_batch_safe` catches an applier's exception and fails the
    row, unwinding everything after it. Recording the spend on the far side of
    the applier would therefore lose it on every crash — a job that failed
    AFTER the provider billed it, which is the case a user is most likely to
    query.
    """
    import app.glossary_batch as gb

    monkeypatch.setattr("app.storage.existing_valid_glossary", lambda _p: None)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                        lambda *a, **k: _Fetched({"pass1b_style":
                                                  _pass1b_payload()}))

    async def _boom(*_a, **_k):
        raise RuntimeError("disk full while writing the glossary")

    monkeypatch.setitem(gb._STAGE_APPLIERS, "pass1b", _boom)
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            book.epub_id, job_id="j", status="ready_to_collect", stage="pass1b",
            provider="anthropic", model=_MODEL, provider_batch_id="mb_1",
            target_language="Swedish", submitted_at=1000.0)
        await gb._collect_glossary_batch_safe(runner, book.epub_id)
        return await runner.get_glossary_batch_state(book.epub_id)

    row = asyncio.run(go())
    assert row["status"] == "failed", "the crash was expected to fail the row"
    (rec,) = _records(book).values()
    assert rec["total_cost_usd"] == pytest.approx(_realtime_cost() * 0.5), \
        "a stage the provider billed for left no receipt when it crashed"


# ── The job row's own column ─────────────────────────────────────────────────

def test_the_job_row_carries_what_the_chain_cost(make_runner, monkeypatch,
                                                 book):
    """`job_state.cost_usd` is the completed screen's "Cost:" line.

    The realtime glossary job writes it from its own aggregator (D-288). A
    batched one has no such aggregator — each stage is collected in a different
    task — so the running total rides on the chain row instead, and must cover
    every stage rather than the last one.
    """
    _results, job = _drive(make_runner, monkeypatch, book, [
        ("pass1a", _Fetched(usage=True, custom_id="pass1a_extract")),
        ("pass1b", _Fetched({"pass1b_style": _pass1b_payload()})),
    ])

    assert job["status"] == "complete"
    assert job["cost_usd"] == pytest.approx(_realtime_cost()), \
        "two batched stages at half price each should total one full-rate pass"


def test_a_chain_row_accumulates_across_stages(make_runner, monkeypatch, book):
    """The running total lives on the row because nothing else outlives a stage.

    Each collect runs in its own task, minutes or hours apart and possibly in a
    different process, so an in-memory accumulator cannot reach the end of the
    chain.
    """
    import app.glossary_batch as gb

    monkeypatch.setattr("app.storage.existing_valid_glossary", lambda _p: None)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                        lambda *a, **k: _Fetched(usage=True,
                                                 custom_id="pass1a_extract"))

    async def _no_submit(*_a, **_k):
        return "mb_next"

    monkeypatch.setattr(gb, "_submit_stage", _no_submit)
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        rows = []
        for _ in range(2):
            await runner.set_glossary_batch_state(
                book.epub_id, job_id="j", status="ready_to_collect",
                stage="pass1a", stage_plan=["pass1a", "pass1b"],
                provider="anthropic", model=_MODEL, fast_model=_MODEL,
                provider_batch_id="mb_1", target_language="Swedish",
                submitted_at=1000.0)
            await gb.collect_glossary_batch(runner, book.epub_id)
            rows.append(await runner.get_glossary_batch_state(book.epub_id))
        return rows

    first, second = asyncio.run(go())
    assert first["chain_usage"][_MODEL]["prompt_tokens_batch"] == _INPUT_TOKENS
    assert second["chain_usage"][_MODEL]["prompt_tokens_batch"] == \
        2 * _INPUT_TOKENS, "the second stage replaced the first instead of adding"


def test_a_chain_that_stops_halfway_still_reports_what_it_spent(
        make_runner, monkeypatch, book):
    """A stage that cannot be submitted ends the chain — but not the bill.

    Everything already collected was paid for, and a failed job is exactly when
    a user goes looking for where the money went.
    """
    import app.glossary_batch as gb

    monkeypatch.setattr("app.storage.existing_valid_glossary", lambda _p: None)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                        lambda *a, **k: _Fetched({"pass1b_style":
                                                  _pass1b_payload()}))

    async def _boom(*_a, **_k):
        raise gb.GlossaryBatchUnavailable("no builder for the next stage")

    monkeypatch.setattr(gb, "_submit_stage", _boom)
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            book.epub_id, job_id="j", status="ready_to_collect", stage="pass1b",
            provider="anthropic", model=_MODEL, provider_batch_id="mb_1",
            target_language="Swedish", submitted_at=1000.0,
            stage_plan=["pass1b", "topups"])
        await gb.collect_glossary_batch(runner, book.epub_id)
        return await runner.get_state("j")

    job = asyncio.run(go())
    assert job["status"] == "failed"
    assert job["cost_usd"] == pytest.approx(_realtime_cost() * 0.5), \
        "the stages that landed before the chain stopped were billed and " \
        "reported nowhere"
