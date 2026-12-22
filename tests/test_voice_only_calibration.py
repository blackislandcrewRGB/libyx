"""A voice-only run's spend has to reach the book's displayed cost.

P9 in docs/POST_0_3_0_BUGHUNT_INVESTIGATION.md. The calibration record is the
ONLY channel by which glossary spend reaches a book's total —
`_attach_glossary_stats` returns its input unchanged when
`_load_glossary_calibration` finds nothing. The Auto-glossary-off branch of
`_run_glossary_as_phase` returned without emitting one, and on the realtime
translate path those tokens are billed to an aggregator the phase installs for
itself and which dies with it (translate_book_job installs a fresh one
afterwards). So Pass 1b was paid for and appeared nowhere.

Under-reporting rather than over-charging — the D-288 family, where the money
is real and the receipt is missing.

The half that needed a decision is `pass1a`. The obvious emit passes the two
snapshots it has, which are equal, and writes an all-zero PassUsage naming the
extraction model: a pass that "ran and cost nothing". That is D-230's falsehood
in a different column, and it also loses the record entirely for anyone whose
extraction model is a custom endpoint — `_emit_calibration` drops any record
naming one, and it reads `models`, not what actually ran.
"""

from __future__ import annotations

import json

import pytest

from app.calibration import calibration_dir
from app.jobs import _attach_glossary_stats
from app.storage import book_paths, save_meta
from app.usage_aggregator import current_aggregator

_STYLE_MODEL = "claude-opus-4-8"
_FAST_MODEL = "claude-haiku-4-5-20251001"

_TERMS_ONLY = {
    "names": ["Corvian"],
    "terms": [{"term": "atramen", "description": "a colour"}],
    "schema_version": "2.0",
}


class _Runner:
    def __init__(self):
        self.state: dict = {}

    async def set_state(self, _job_id, **kw):
        self.state.update(kw)


@pytest.fixture
def stub_pass_1b(monkeypatch):
    """Pass 1b, spending real (fake) tokens into whatever aggregator is bound."""
    import app.epub
    import app.glossary
    from app.glossary import StyleAnalysis

    async def _fake_style(_samples, _fast, model, _target, failure_log_path=None,
                          should_stop=None):
        agg = current_aggregator()
        if agg is not None:
            agg.by_model[_STYLE_MODEL] = {
                "calls": 1, "prompt_tokens": 60_000, "completion_tokens": 4_000,
                "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            }
        return StyleAnalysis.model_validate({
            "voice_profile": {"tone": "elegiac", "register": "high",
                              "narrator_pov": "first", "sentence_rhythm": "long"},
            "character_voices": [], "style_examples": [], "cultural_notes": [],
        }), 1

    monkeypatch.setattr(app.glossary, "build_style_analysis_realtime", _fake_style)
    monkeypatch.setattr(app.epub, "extract_book_chapters",
                        lambda *_a, **_k: ["Corvian walked the atramen halls."])


def _book(epub_id: str, glossary: dict | None = None):
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    save_meta(paths, {"epub_id": epub_id, "filename": f"{epub_id}.epub"})
    if glossary is not None:
        paths.glossary.write_text(json.dumps(glossary), encoding="utf-8")
    return paths


async def _run_voice_only(epub_id="bookone", *, emit=True, seed=None,
                          fast_model=_FAST_MODEL):
    import cli.sidecar as S
    paths = _book(epub_id)
    runner = _Runner()
    await S._run_glossary_as_phase(
        runner, job_id="j", epub_id=epub_id, target_language="Swedish",
        run_fast_pass=False, run_style_pass=True,
        fast_model=fast_model, style_model=_STYLE_MODEL,
        series_seed_epub_id=seed, emit_calibration=emit,
    )
    return paths


def _glossary_records(epub_id: str) -> list[dict]:
    d = calibration_dir(epub_id)
    out = []
    for f in (sorted(d.glob("*.json")) if d.exists() else []):
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("job_kind") in ("glossary", "glossary_two_pass"):
            out.append(data)
    return out


# ── the record exists at all ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_voice_only_run_records_what_it_spent(stub_pass_1b):
    await _run_voice_only()
    recs = _glossary_records("bookone")
    assert len(recs) == 1, \
        "the voice pass was paid for and left no calibration record"
    assert (recs[0].get("total_cost_usd") or 0) > 0, \
        "the record carries no cost — nothing will fold into the book total"


@pytest.mark.asyncio
async def test_the_record_is_what_the_book_total_reads(stub_pass_1b):
    """The assertion that makes this a user-visible fix rather than a file on
    disk: `_attach_glossary_stats` is the function the translate summary and the
    completed screen go through."""
    paths = await _run_voice_only()
    stats = _attach_glossary_stats({"cost_usd": 1.0}, paths)
    assert stats.get("glossary_cost_usd", 0) > 0, \
        "the book's displayed cost still omits the voice pass"


@pytest.mark.asyncio
async def test_the_carry_over_plus_voice_run_records_it_too(stub_pass_1b):
    """The configuration P8 made reachable — it pays for Pass 1b, so it owes a
    receipt for exactly the same reason."""
    _book("vol1", _TERMS_ONLY)
    await _run_voice_only("vol2", seed="vol1")
    assert len(_glossary_records("vol2")) == 1


# ── what the record must NOT claim ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_pass_1a_is_null_rather_than_a_zeroed_pass(stub_pass_1b):
    """Two equal snapshots would produce a PassUsage of all zeros naming the
    extraction model. A reader cannot tell that from a pass that ran and was
    free, which is the distinction D-230 exists to keep."""
    await _run_voice_only()
    rec = _glossary_records("bookone")[0]
    assert rec["per_pass_usage"]["pass1a"] is None, \
        "the record claims a Pass 1a that never ran"
    assert rec["models"]["pass1a"] is None, \
        "the record names an extraction model for a pass that never ran"


@pytest.mark.asyncio
async def test_the_voice_pass_carries_the_tokens(stub_pass_1b):
    await _run_voice_only()
    pass1b = _glossary_records("bookone")[0]["per_pass_usage"]["pass1b"]
    assert pass1b is not None, "Pass 1b's usage is missing from the record"
    assert pass1b["input_tokens"] == 60_000
    assert pass1b["output_tokens"] == 4_000
    assert pass1b["model"] == _STYLE_MODEL


@pytest.mark.asyncio
async def test_a_custom_extraction_model_no_longer_suppresses_the_record(
        stub_pass_1b):
    """`_emit_calibration` drops any record naming a custom endpoint, and it
    reads `models` — not what ran. While `pass1a` was filled in from the run's
    fast_model, a user whose extraction model is their own server lost the
    receipt for a voice pass that never touched it."""
    await _run_voice_only("bookcust", fast_model="custom/local-llama")
    assert len(_glossary_records("bookcust")) == 1, \
        "the record was dropped over a model this run never called"


# ── and where it must stay silent ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_batch_still_emits_nothing(stub_pass_1b):
    """Batch hands the glossary spend over via submit_usage.json (D-171) and
    still runs `_attach_glossary_stats` at finalize, so a record here would
    count the voice pass twice. `emit_calibration=False` is that contract."""
    await _run_voice_only("bookbatch", emit=False)
    assert _glossary_records("bookbatch") == []


@pytest.mark.asyncio
async def test_a_run_that_spent_nothing_writes_no_record(monkeypatch):
    """The EPUB cannot be read, so Pass 1b never reaches a provider. An empty
    aggregator must leave no receipt rather than a $0.00 one."""
    import app.epub

    def _boom(*_a, **_k):
        raise RuntimeError("not an epub")

    monkeypatch.setattr(app.epub, "extract_book_chapters", _boom)
    await _run_voice_only("bookempty")
    assert _glossary_records("bookempty") == []


# ── P10: the upgrade paths, and why the sum had to land first ───────────────
#
# A glossary already on disk can still owe a pass: names for a hand-written
# list (D-298), voice for a voice-only one (D-281). Those upgrades are real
# money — `_upgrade_glossary_names` is a full Pass 1a INCLUDING the term pass,
# $1.56 on the book D-288 measured — and the idempotency block returned without
# a receipt for either.
#
# The emit could not be pasted in on its own. `_glossary_calibration_totals`
# had to start summing first: under the old newest-wins read, a $0.08 voice
# upgrade would have SHADOWED a $1.56 extraction as the book's whole glossary
# cost. Missing money is bad; replacing it with a smaller figure is worse.


@pytest.mark.asyncio
async def test_a_voice_upgrade_on_an_existing_glossary_leaves_a_receipt(
        stub_pass_1b):
    """The idempotency carve-out: a glossary with names but no voice, on a run
    that asked for voice."""
    import cli.sidecar as S
    _book("upg", _TERMS_ONLY | {"extracted_by": {"names": "m", "terms": "m"}})
    await S._run_glossary_as_phase(
        _Runner(), job_id="j", epub_id="upg", target_language="Swedish",
        run_fast_pass=False, run_style_pass=True,
        fast_model=_FAST_MODEL, style_model=_STYLE_MODEL, emit_calibration=True,
    )
    recs = _glossary_records("upg")
    assert len(recs) == 1, "the voice upgrade was paid for and left no record"
    assert recs[0]["per_pass_usage"]["pass1a"] is None
    assert recs[0]["per_pass_usage"]["pass1b"] is not None


@pytest.mark.asyncio
async def test_the_upgrade_adds_to_the_book_rather_than_replacing_it(
        stub_pass_1b):
    """The load-bearing one. Two records, and the book's glossary cost is their
    SUM — the whole reason the read side moved in the same change."""
    import cli.sidecar as S
    from app.calibration import calibration_dir

    paths = _book("addup", _TERMS_ONLY | {"extracted_by": {"names": "m"}})
    # Stand in for the extraction this book already paid for.
    d = calibration_dir("addup")
    d.mkdir(parents=True, exist_ok=True)
    (d / "earlier.json").write_text(json.dumps({
        "job_kind": "glossary_two_pass", "job_id": "earlier",
        "total_cost_usd": 1.56, "cache_savings_usd": 0.0,
        "usage_by_model_full": {},
    }), encoding="utf-8")

    before = _attach_glossary_stats({}, paths)["glossary_cost_usd"]
    await S._run_glossary_as_phase(
        _Runner(), job_id="j", epub_id="addup", target_language="Swedish",
        run_fast_pass=False, run_style_pass=True,
        fast_model=_FAST_MODEL, style_model=_STYLE_MODEL, emit_calibration=True,
    )
    after = _attach_glossary_stats({}, paths)["glossary_cost_usd"]
    assert before == pytest.approx(1.56)
    assert after > before, (
        "the upgrade's spend vanished, or worse — under newest-wins this "
        "number DROPS to the upgrade alone"
    )


@pytest.mark.asyncio
async def test_a_run_that_owes_nothing_still_writes_nothing(stub_pass_1b):
    """The skip path is the common one — every re-translate of a finished book
    goes through it. A record there would add a pass that never ran to the sum,
    which is exactly the double-count summing has to avoid."""
    import cli.sidecar as S
    _book("skip", _TERMS_ONLY | {
        "extracted_by": {"names": "m"},
        "voice_profile": {"tone": "elegiac", "register": "high",
                          "narrator_pov": "first", "sentence_rhythm": "long"},
    })
    await S._run_glossary_as_phase(
        _Runner(), job_id="j", epub_id="skip", target_language="Swedish",
        run_fast_pass=True, run_style_pass=True,
        fast_model=_FAST_MODEL, style_model=_STYLE_MODEL, emit_calibration=True,
    )
    assert _glossary_records("skip") == []
