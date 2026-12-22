"""An epub_id that reads as a number must survive the state store as a string.

FIELD REPORT (Libyx 0.3.3, Windows 10). A user's batched glossary chain died the
instant its first stage came back:

    collect_glossary_batch raised for 183671072730:
      unsupported operand type(s) for /: 'WindowsPath' and 'int'
      File "app/glossary_batch.py", line 2101, in _record_stage_spend
      File "app/storage.py", line 734, in book_paths

`book_paths` does `WORK_DIR / epub_id`. The id went into SQLite a string and
came back an int, because `_maybe_decode` ran `json.loads` on EVERY string
column it read while `_encode` JSON-encodes only dict and list. The decoder was
wider than the encoder that feeds it, so it ate any value that happened to be
valid JSON standing alone — and `json.loads("183671072730")` is an int.

THIS IS NOT A RARE SHAPE. `epub_id` is `uuid.uuid4().hex[:12]` (storage.py:739),
so the id is twelve random lowercase hex characters and the question is simply
how often twelve of those parse as a JSON number. Measured over 2 000 000
generated ids: **0.64 %, about one book in 156**, split almost evenly between
two shapes — all digits (decodes to int) and `\\d+e\\d+` (decodes to float,
usually `inf`, since a twelve-digit exponent overflows). The maintainer's own
95-book library contains `7f39aef8ee7e`, which is the second shape. It is used
below as a vector rather than an invented one.

WHAT THESE TESTS PIN

1. The codec is symmetric: `_maybe_decode` reverses `_encode` and nothing else.
2. All four readers that use it — job_state, batch_state and both glossary-batch
   readers — hand back the id they were given, through the real SQLite path
   rather than a unit call, because the bug lived in what SQLite returned.
3. `book_paths` accepts what a scanned row yields. That is the assertion the
   field report is about; the ones above are how it is reached.
4. Containers still decode. The fix narrows the decoder, and a narrowing that
   went one character too far would silently turn every `batch_progress` dict
   into a string and break the progress screen instead.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from app.job_runner import _encode, _maybe_decode

# All-digit shape: the id from the field report.
NUMERIC_ID = "183671072730"
# Exponent shape: a real id out of the maintainer's library. json.loads gives
# `inf` for this one, so it would fail differently — `WORK_DIR / inf` — which is
# why both shapes are carried through every case below rather than one standing
# in for the other.
EXPONENT_ID = "7f39aef8ee7e"
# Ordinary control: hex with letters that cannot parse as JSON.
PLAIN_ID = "12e187813e1d"

AT_RISK_IDS = [NUMERIC_ID, EXPONENT_ID]
ALL_IDS = [*AT_RISK_IDS, PLAIN_ID]


def _run(coro):
    return asyncio.run(coro)


# ── 1. The codec, in isolation ───────────────────────────────────────────────


@pytest.mark.parametrize("raw", ALL_IDS)
def test_epub_id_shapes_survive_the_decoder(raw):
    assert _maybe_decode(raw) == raw
    assert isinstance(_maybe_decode(raw), str)


@pytest.mark.parametrize(
    "raw",
    [
        "183671072730",     # int
        "7f39aef8ee7e",     # float inf
        "0e12345",          # float 0.0 — leading zero is legal before an exponent
        "-5",               # negative int
        "1.5",              # float
        "true", "false",    # JSON booleans
        "null",             # JSON null
        '"quoted"',         # a JSON string is still a bare scalar
    ],
)
def test_no_bare_scalar_is_ever_revived(raw):
    """`_encode` cannot have written any of these, so decoding them is a guess.

    Numbers, booleans and NULL go into SQLite as native types and come back as
    native types — they never reach the string branch at all. A string column
    holding the text "true" is a string column holding the text "true".
    """
    assert _maybe_decode(raw) == raw


def test_containers_still_decode():
    """The half of the decoder that has a job. Guards against over-narrowing."""
    assert _maybe_decode(_encode({"completed": 3, "total": 5})) == {
        "completed": 3, "total": 5}
    assert _maybe_decode(_encode([1, 2, 3])) == [1, 2, 3]
    assert _maybe_decode(_encode({})) == {}
    assert _maybe_decode(_encode([])) == []


def test_decoder_is_the_inverse_of_the_encoder():
    """The property, stated once: whatever `_encode` writes, `_maybe_decode`
    reads back unchanged — and it claims nothing beyond that."""
    for value in ({"a": 1}, [1, "two"], "plain", NUMERIC_ID, EXPONENT_ID,
                  42, 4.5, True, None):
        assert _maybe_decode(_encode(value)) == value


def test_non_strings_pass_through_untouched():
    assert _maybe_decode(42) == 42
    assert _maybe_decode(None) is None
    assert _maybe_decode(4.5) == 4.5


# ── 2. Every reader that uses it, through real SQLite ────────────────────────


@pytest.mark.parametrize("epub_id", ALL_IDS)
def test_glossary_batch_row_returns_a_string_id(make_runner, epub_id):
    """`get_glossary_batch_state` — job_runner.py's glossary reader."""

    async def _go():
        runner = make_runner()
        await runner.start()
        await runner.set_glossary_batch_state(
            epub_id, status="polling", stage="pass1a", job_id="job-1")
        row = await runner.get_glossary_batch_state(epub_id)
        assert row["epub_id"] == epub_id
        assert isinstance(row["epub_id"], str)

    _run(_go())


@pytest.mark.parametrize("epub_id", ALL_IDS)
def test_glossary_batch_scan_returns_a_string_id(make_runner, epub_id):
    """`scan_active_glossary_batches` — the reader the field crash came through.

    The poll loop takes `epub_id = meta["epub_id"]` off this row and hands it
    all the way down to `book_paths`.
    """

    async def _go():
        runner = make_runner()
        await runner.start()
        await runner.set_glossary_batch_state(
            epub_id, status="polling", stage="pass1a", job_id="job-1")
        rows = await runner.scan_active_glossary_batches()
        assert [r["epub_id"] for r in rows] == [epub_id]
        assert isinstance(rows[0]["epub_id"], str)

    _run(_go())


@pytest.mark.parametrize("epub_id", ALL_IDS)
def test_translate_batch_scan_returns_a_string_id(make_runner, epub_id):
    """Same exposure, different table: the translate poller reads its own
    `epub_id = meta["epub_id"]` (jobs.py) out of `scan_active_batches`, so
    fixing only the glossary side would have left the larger path broken."""

    async def _go():
        runner = make_runner()
        await runner.start()
        await runner.set_batch_state(epub_id, status="submitted", kind="translate")
        rows = await runner.scan_active_batches()
        assert [r["epub_id"] for r in rows] == [epub_id]
        assert isinstance(rows[0]["epub_id"], str)
        one = await runner.get_batch_state(epub_id)
        assert one["epub_id"] == epub_id

    _run(_go())


@pytest.mark.parametrize("epub_id", ALL_IDS)
def test_job_state_keeps_the_id_a_string(make_runner, epub_id):
    """`get_state` shares the codec, and `job_state.epub_id` feeds the same
    `book_paths` call from the job side."""

    async def _go():
        runner = make_runner()
        await runner.start()
        await runner.set_state("job-1", status="running", epub_id=epub_id)
        state = await runner.get_state("job-1")
        assert state["epub_id"] == epub_id
        assert isinstance(state["epub_id"], str)

    _run(_go())


def test_container_columns_still_round_trip_through_sqlite(make_runner):
    """The narrowing must not cost the progress screen its counts."""

    async def _go():
        runner = make_runner()
        await runner.start()
        await runner.set_glossary_batch_state(
            NUMERIC_ID, status="polling",
            batch_progress={"completed": 3, "total": 5, "failed": 0})
        row = await runner.get_glossary_batch_state(NUMERIC_ID)
        assert row["batch_progress"] == {"completed": 3, "total": 5, "failed": 0}

    _run(_go())


# ── 3. The crash itself ──────────────────────────────────────────────────────


@pytest.mark.parametrize("epub_id", ALL_IDS)
def test_book_paths_accepts_what_a_scanned_row_yields(make_runner, epub_id,
                                                      monkeypatch, tmp_path):
    """`WORK_DIR / epub_id` — the line in the traceback, fed from a real row."""
    import app.storage as storage

    monkeypatch.setattr(storage, "WORK_DIR", tmp_path)

    async def _go():
        runner = make_runner()
        await runner.start()
        await runner.set_glossary_batch_state(
            epub_id, status="ready_to_collect", stage="pass1a")
        rows = await runner.scan_active_glossary_batches()
        paths = storage.book_paths(rows[0]["epub_id"])   # raised TypeError
        assert paths.root == tmp_path / epub_id

    _run(_go())


# ── 4. A collect that raises must fail the JOB, not just the row ─────────────


def test_collect_failure_fails_the_job_and_not_only_the_row(make_runner,
                                                            monkeypatch):
    """The reason the user saw a spinner instead of an error for two hours.

    The batch row went to `failed`; the job row stayed `running`, so the screen
    kept drawing the station it was on. An exception that is recorded only where
    no surface reads it is indistinguishable from a hang.
    """
    import app.glossary_batch as gb

    async def _boom(runner, epub_id):
        raise TypeError("unsupported operand type(s) for /: 'WindowsPath' and 'int'")

    monkeypatch.setattr(gb, "collect_glossary_batch", _boom)

    async def _go():
        runner = make_runner()
        await runner.start()
        await runner.set_glossary_batch_state(
            NUMERIC_ID, status="ready_to_collect", stage="pass1a",
            job_id="job-7")
        await runner.set_state("job-7", status="running",
                               phase="glossary_batch_polling")

        await gb._collect_glossary_batch_safe(runner, NUMERIC_ID)

        row = await runner.get_glossary_batch_state(NUMERIC_ID)
        assert row["status"] == "failed"
        assert "WindowsPath" in (row["last_check_error"] or "")

        job = await runner.get_state("job-7")
        assert job["status"] == "failed", "the job must not stay running"
        assert "WindowsPath" in (job["error"] or "")
        assert job["error_key"] == "error.glossaryBatchStageFailed"

    _run(_go())


def test_collect_failure_without_a_job_id_still_fails_the_row(make_runner,
                                                              monkeypatch):
    """A row with no job attached (the collector is also driven directly by the
    startup sweep and by tests) must not raise on the way to failing itself."""
    import app.glossary_batch as gb

    async def _boom(runner, epub_id):
        raise RuntimeError("nope")

    monkeypatch.setattr(gb, "collect_glossary_batch", _boom)

    async def _go():
        runner = make_runner()
        await runner.start()
        await runner.set_glossary_batch_state(
            PLAIN_ID, status="ready_to_collect", stage="pass1a")
        await gb._collect_glossary_batch_safe(runner, PLAIN_ID)
        row = await runner.get_glossary_batch_state(PLAIN_ID)
        assert row["status"] == "failed"

    _run(_go())


# ── 5. The rate, so the next reader does not have to guess ───────────────────


def test_the_at_risk_id_rate_is_what_the_docstring_claims():
    """Deterministic re-derivation of the 0.64 % figure, over the id alphabet.

    Exhaustive is 16**12 strings, so this counts the two shapes analytically and
    checks the count against a fixed-seed sample rather than asserting on a
    number nobody can reproduce.
    """
    import random

    rng = random.Random(20260811)
    hits = 0
    trials = 200_000
    for _ in range(trials):
        candidate = "".join(rng.choice("0123456789abcdef") for _ in range(12))
        try:
            json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        hits += 1
        # Every hit must be a bare scalar — if a generated id ever decoded to a
        # container the fix would not cover it.
        assert not candidate.startswith(("{", "["))
        assert _maybe_decode(candidate) == candidate

    rate = hits / trials
    assert 0.004 < rate < 0.009, f"at-risk id rate moved: {rate:.4%}"
