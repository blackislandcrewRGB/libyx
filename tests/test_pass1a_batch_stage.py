"""Pass 1a as a stage of the batched glossary chain.

The stage is a builder, an applier and a line in the plan. Two of those exist
now; the third deliberately does not, and the last test in this file is what
says so — realtime's Pass 1a is `build_glossary_fast`, which is this one call
PLUS the candidate pass, the term pass and both top-ups, and only the term pass
has a stage. A plan containing `pass1a` today would hand back a thinner glossary
than the same run in realtime, which is the one thing batching must not do.

WHAT IS ACTUALLY AT RISK

The prompt. Every glossary measurement in this repo — D-249's name forms, D-290's
control arm, D-316's field selection — was taken against the exact string
`build_glossary_fast` sends, and that string was assembled inline at the call
site from four parts. Moving the assembly into `build_fast_prompt` so a batch
can send the identical one is a pure move, and "pure move" is a claim about
bytes, so it is pinned by hash against the pre-move tree.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from app.glossary import (
    PASS1A_CUSTOM_ID,
    PASS1A_MAX_TOKENS,
    PASS1A_SAMPLE_CHARS,
    FastGlossary,
    build_fast_batch_request,
    build_fast_prompt,
)
from app.storage import BookPaths

# Captured from the inline expression in `build_glossary_fast` at commit 81bbe46,
# BEFORE it moved into `build_fast_prompt`. Keys are the argument tuple
# (include_terms, include_names, include_idioms, target_language, name_policy).
# A change to any of these is a change to what the model is asked — which may be
# right, but is never incidental, and invalidates the measurements above.
_GOLDEN_PROMPTS = {
    (True, True, True, "Swedish", None):
        "da97bc941dd2920fdb22c8a6bb43ad81dbdd1f8295c4fe6857af080a80c4ce4d",
    (False, True, True, "Swedish", None):
        "4d93279fc419085020fd8e1862589b26234b510cda39a1943e3737ab5c9511a4",
    (True, True, True, "Swedish", "domesticate"):
        "d8d44f83f56be7781cf30c2982838a7b8d29eee0e540ffd14af379dae7d7c444",
    (True, True, True, "Swedish", "preserve"):
        "bc8526567ab3dc417fd245a951cf48e36ab7c8a0bf18f8e01f3a681e818b7e5a",
    (False, True, False, "Russian", None):
        "8f55c57cdbf35a4936d0077acdaeaf3f2f26e83c51342f1e2f20631054f5f864",
    (True, False, False, "Swedish", None):
        "b36b0cadd644cb85789e90f097b484afe10bc5da4f2935baf41ef152f512e6b3",
}

_FAST = "claude-haiku-4-5-20251001"
_STYLE = "claude-opus-4-8"


# ── The prompt did not move an inch ──────────────────────────────────────────

@pytest.mark.parametrize("args,digest", list(_GOLDEN_PROMPTS.items()))
def test_the_pass1a_prompt_is_byte_identical_to_before_the_move(args, digest):
    include_terms, include_names, include_idioms, target, policy = args
    built = build_fast_prompt(
        include_terms=include_terms, include_names=include_names,
        include_idioms=include_idioms, target_language=target,
        name_policy=policy)
    assert hashlib.sha256(built.encode("utf-8")).hexdigest() == digest


def test_the_batch_request_sends_the_same_prompt_schema_and_ceiling():
    """"The same request in another queue" has to be checkable, not intended."""
    req = build_fast_batch_request(
        "Once upon a time.", _FAST, target_language="Swedish",
        include_terms=True, include_names=True, include_idioms=True)

    assert req.custom_id == PASS1A_CUSTOM_ID
    assert req.model == _FAST
    assert req.max_tokens == PASS1A_MAX_TOKENS
    assert req.schema == FastGlossary.model_json_schema()
    assert req.schema_name == "FastGlossary"
    assert req.user_content == "Once upon a time."
    assert hashlib.sha256(req.system_prompt.encode("utf-8")).hexdigest() == \
        _GOLDEN_PROMPTS[(True, True, True, "Swedish", None)]


def test_the_sample_size_is_bound_to_the_truncation_net():
    """A sample above `build_glossary_fast`'s net is head-truncated in silence.

    The batch would then read the book's first 150 k characters where realtime
    read an even spread across every chapter — a different question, and the
    difference would show up only as a worse glossary.
    """
    from app.glossary import _PASS1A_MAX_INPUT_CHARS
    assert PASS1A_SAMPLE_CHARS == _PASS1A_MAX_INPUT_CHARS


# ── What the stage asks for ──────────────────────────────────────────────────

def _epub(tmp_path, monkeypatch, text="Winston walked to the Ministry.\n"):
    """A book on disk whose chapters are readable."""
    root = tmp_path / "bookdir"
    root.mkdir(exist_ok=True)
    paths = BookPaths(epub_id="abc123def456", root=root)
    monkeypatch.setattr("app.storage.book_paths", lambda _eid: paths)
    monkeypatch.setattr("app.epub.extract_book_chapters",
                        lambda _src: [text, text + "Again."])
    return paths


def _build(meta, tmp_path, monkeypatch):
    import app.glossary_batch as gb
    _epub(tmp_path, monkeypatch)
    return gb._build_pass1a_requests("abc123def456", meta)


def test_a_planned_term_stage_takes_terms_out_of_pass_1a(tmp_path, monkeypatch):
    """The same rule `build_glossary_fast` applies, read off the plan.

    A run whose terms come from the whole-book pass must not also pay Pass 1a to
    guess at them from a sample — and inside a chain, whether that pass runs is
    a property of the PLAN. Asking the glossary on disk instead would answer
    differently before and after any stage wrote into it, which is the
    re-derivation the stored plan exists to prevent.
    """
    with_terms = _build({"stage_plan": ["pass1a"], "fast_model": _FAST,
                         "target_language": "Swedish"}, tmp_path, monkeypatch)
    without = _build({"stage_plan": ["pass1a", "terms"], "fast_model": _FAST,
                      "target_language": "Swedish"}, tmp_path, monkeypatch)

    assert hashlib.sha256(with_terms[0].system_prompt.encode()).hexdigest() == \
        _GOLDEN_PROMPTS[(True, True, True, "Swedish", None)]
    assert hashlib.sha256(without[0].system_prompt.encode()).hexdigest() == \
        _GOLDEN_PROMPTS[(False, True, True, "Swedish", None)]


def test_the_users_field_selection_reaches_the_prompt(tmp_path, monkeypatch):
    """D-316's saving, in the batch: a terms-only run asks for terms only.

    No term stage in this plan, so Pass 1a is where the terms have to come
    from — the two halves of the shape interlocking exactly as they do in
    `build_glossary_fast`.
    """
    reqs = _build({"stage_plan": ["pass1a"], "fast_model": _FAST,
                   "target_language": "Swedish",
                   "collect_fields": ["terms"]}, tmp_path, monkeypatch)
    assert hashlib.sha256(reqs[0].system_prompt.encode()).hexdigest() == \
        _GOLDEN_PROMPTS[(True, False, False, "Swedish", None)]


def test_a_stage_with_nothing_to_ask_refuses_instead_of_sending(tmp_path,
                                                                monkeypatch):
    """Realtime skips the call entirely here — that IS the saving (D-316).

    A planned stage with nothing to ask is a planning bug, and sending an empty
    question would bill for one.
    """
    import app.glossary_batch as gb

    with pytest.raises(gb.GlossaryBatchUnavailable):
        _build({"stage_plan": ["pass1a", "terms"], "fast_model": _FAST,
                "target_language": "Swedish",
                "collect_fields": ["terms"]}, tmp_path, monkeypatch)


def test_an_unreadable_book_is_refused_before_it_is_billed(tmp_path,
                                                           monkeypatch):
    import app.glossary_batch as gb

    _epub(tmp_path, monkeypatch)

    def _boom(_src):
        raise RuntimeError("not an epub")

    monkeypatch.setattr("app.epub.extract_book_chapters", _boom)
    with pytest.raises(gb.GlossaryBatchUnavailable):
        gb._build_pass1a_requests("abc123def456", {"fast_model": _FAST})


# ── Which model each stage runs on ───────────────────────────────────────────

def test_each_stage_runs_on_its_own_model():
    """The extraction stages are cheap and voice is not.

    Out of the box that is Haiku 4.5 against Opus 4.8, and the term pass is the
    chain's widest fan-out — up to twelve requests. One model per chain would
    have put all of them on the voice model, silently and at roughly twenty
    times the price.
    """
    import app.glossary_batch as gb

    row = {"fast_model": _FAST, "style_model": _STYLE, "model": _STYLE}
    assert gb._stage_model(row, "pass1a") == _FAST
    assert gb._stage_model(row, "terms") == _FAST
    assert gb._stage_model(row, "candidates") == _FAST
    assert gb._stage_model(row, "topups") == _FAST
    assert gb._stage_model(row, "pass1b") == _STYLE


def test_a_row_without_the_two_models_still_submits():
    """A chain that started before the row carried two models must not die."""
    import app.glossary_batch as gb

    assert gb._stage_model({"model": _STYLE}, "pass1a") == _STYLE
    assert gb._stage_model({"model": _STYLE}, "pass1b") == _STYLE


def test_the_submitted_stage_stamps_its_own_provider_and_model(
        make_runner, monkeypatch, tmp_path):
    """The key follows the provider, and the receipt names what was billed.

    Both are rewritten per stage rather than once per chain, because both are
    what the poller and the collector will use to reach THIS batch.
    """
    import app.glossary_batch as gb

    _epub(tmp_path, monkeypatch)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    monkeypatch.setattr("app.batch_schema.submit_schema_batch",
                        lambda *a, **k: "mb_pass1a")
    runner = make_runner()

    async def go():
        await runner.start()
        await runner.set_glossary_batch_state(
            "abc123def456", job_id="j", status="submitted", stage="pass1b",
            provider="anthropic", model=_STYLE, style_model=_STYLE,
            fast_model=_FAST, target_language="Swedish",
            stage_plan=["pass1a", "pass1b"])
        meta = await runner.get_glossary_batch_state("abc123def456")
        await gb._submit_stage(runner, epub_id="abc123def456", meta=meta,
                               stage="pass1a")
        return await runner.get_glossary_batch_state("abc123def456")

    row = asyncio.run(go())
    assert row["model"] == _FAST, \
        "the stage was submitted under the chain's other model"
    assert row["provider"] == "anthropic"
    assert row["provider_batch_id"] == "mb_pass1a"


# ── The applier ──────────────────────────────────────────────────────────────

def _payload():
    return {
        "names": ["Winston", "O'Brien"],
        "terms": [{"term": "Ministry of Truth", "description": "the bureau"}],
        "idiomatic_phrases": [],
        "name_renderings": [{"source": "Winston", "target_rendering": "Winston",
                             "keep_latin": True}],
    }


class _Fetched:
    def __init__(self, payloads=None, refused=()):
        self.payload_by_custom_id = payloads if payloads is not None else {}
        self.failed_custom_ids = []
        self.truncated_custom_ids = []
        self.refused_custom_ids = list(refused)
        self.usage_records = []

    @property
    def ok_count(self):
        return len(self.payload_by_custom_id)


def _apply(tmp_path, monkeypatch, fetched, *, existing=None, meta=None):
    import app.glossary_batch as gb

    paths = _epub(tmp_path, monkeypatch)
    monkeypatch.setattr("app.storage.existing_valid_glossary",
                        lambda _p: existing)
    row = {"fast_model": _FAST, "model": _FAST, "target_language": "Swedish",
           "stage_plan": ["pass1a"]}
    row.update(meta or {})

    async def go():
        return await gb._apply_pass1a(None, "abc123def456", row, fetched)

    wrote = asyncio.run(go())
    on_disk = (json.loads(paths.glossary.read_text(encoding="utf-8"))
               if paths.glossary.exists() else None)
    return wrote, on_disk


def test_a_collected_pass1a_writes_the_names_and_terms(tmp_path, monkeypatch):
    wrote, glossary = _apply(tmp_path, monkeypatch,
                             _Fetched({PASS1A_CUSTOM_ID: _payload()}))
    assert wrote
    assert glossary["names"] == ["Winston", "O'Brien"]
    assert glossary["terms"][0]["term"] == "Ministry of Truth"
    assert glossary["name_renderings"][0]["source"] == "Winston"
    assert glossary["extracted_by"]["names"] == _FAST, \
        "without provenance no later run can tell the pass already ran"
    assert glossary["extracted_by"]["terms"] == _FAST


def test_the_stamp_covers_only_what_was_asked_for(tmp_path, monkeypatch):
    """D-318: a stamp for a field the request never made freezes the book.

    `glossary_work_owed` reads this to decide whether a pass is still owed, so a
    stamp on a field Pass 1a was told not to collect means that field can never
    be extracted — the freeze the provenance module exists to prevent.
    """
    _wrote, glossary = _apply(
        tmp_path, monkeypatch, _Fetched({PASS1A_CUSTOM_ID: _payload()}),
        meta={"collect_fields": ["names"]})

    assert glossary["extracted_by"]["names"] == _FAST
    assert "terms" not in glossary["extracted_by"]
    assert "idiomatic_phrases" not in glossary["extracted_by"]


def test_a_hand_written_entry_survives_the_extraction(tmp_path, monkeypatch):
    """D-298 built the marks; the path that ignored them deleted the list.

    Ticking Auto-glossary on a glossary somebody typed means "extract as well",
    not "replace, and bill me".
    """
    existing = {
        "names": ["Ulver"], "terms": [],
        "user_authored": {"names": ["Ulver"]},
        "extracted_by": {},
    }
    _wrote, glossary = _apply(tmp_path, monkeypatch,
                              _Fetched({PASS1A_CUSTOM_ID: _payload()}),
                              existing=existing)
    assert "Ulver" in glossary["names"], "a hand-written name was overwritten"
    assert "Winston" in glossary["names"], "the extraction was not merged in"
    assert glossary["user_authored"]["names"] == ["Ulver"]


def test_a_field_the_run_skipped_keeps_what_the_book_already_paid_for(
        tmp_path, monkeypatch):
    """D-318's data loss, in the batch.

    `merge_pass1a_preserving_authored` returns all four fields whatever was
    asked, so assigning them wholesale writes an empty list over terms an
    earlier run extracted — measured 3 terms in, 0 out.
    """
    existing = {
        "names": [], "terms": [{"term": "warren", "description": "a path"}],
        "extracted_by": {"terms": _FAST},
    }
    thin = dict(_payload())
    thin["terms"] = []
    _wrote, glossary = _apply(
        tmp_path, monkeypatch, _Fetched({PASS1A_CUSTOM_ID: thin}),
        existing=existing, meta={"collect_fields": ["names"]})

    assert [t["term"] for t in glossary["terms"]] == ["warren"], \
        "a names-only run wiped the terms the book had already paid for"
    assert glossary["names"] == ["Winston", "O'Brien"]


def test_nothing_usable_degrades_instead_of_failing(tmp_path, monkeypatch):
    existing = {"names": ["Ulver"], "terms": [],
                "extracted_by": {"names": "haiku"}}
    wrote, glossary = _apply(tmp_path, monkeypatch,
                             _Fetched(refused=[PASS1A_CUSTOM_ID]),
                             existing=existing)
    assert wrote is False
    assert glossary is None, "a refused answer must not rewrite the glossary"


def test_a_payload_that_fails_the_schema_degrades(tmp_path, monkeypatch):
    wrote, glossary = _apply(
        tmp_path, monkeypatch,
        _Fetched({PASS1A_CUSTOM_ID: {"names": "not a list"}}))
    assert wrote is False
    assert glossary is None


# ── The gate that has not moved ──────────────────────────────────────────────

def test_pass1a_has_both_a_builder_and_an_applier():
    import app.glossary_batch as gb

    assert "pass1a" in gb._STAGE_BUILDERS
    assert "pass1a" in gb._STAGE_APPLIERS
    assert "pass1a" in gb._STAGE_LABELS


def test_a_book_that_already_has_a_glossary_is_sent_to_realtime(
        make_runner, monkeypatch, tmp_path):
    """A money guard, not a capability one.

    `_run_glossary_as_phase` does two things a chain cannot: it skips every pass
    when nothing is owed, and when something IS owed it narrows the run to the
    fields lacking provenance — so a book that has terms and needs names does
    not buy the whole-book term pass a second time ($1.56 on the 11-slice book
    D-288 measured). A chain decides its plan once, from the toggles, and would
    re-run and re-bill the lot.

    Voice-only is unaffected: its plan has no extraction stage to duplicate, and
    it is the shape the shipped gate actually offers.
    """
    import app.glossary_batch as gb

    _epub(tmp_path, monkeypatch)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    monkeypatch.setattr("app.storage.existing_valid_glossary",
                        lambda _p: {"names": ["Ulver"], "terms": []})
    runner = make_runner()

    async def go(fast):
        await runner.start()
        return await gb.submit_glossary_chain(
            runner, job_id="j", epub_id="abc123def456",
            target_language="Swedish", style_model=_STYLE, fast_model=_FAST,
            run_fast_pass=fast, run_style_pass=True)

    with pytest.raises(gb.GlossaryBatchUnavailable, match="already has"):
        asyncio.run(go(True))


def test_a_planned_extraction_covers_everything_realtime_does():
    """The gate this file used to pin has moved, and this is what replaced it.

    Realtime's Pass 1a is `build_glossary_fast`: this call plus the candidate
    pass, the term pass, both top-ups and `drop_inert_name_renderings` over the
    result. A plan that omitted any of them would hand the user a thinner
    glossary because they chose the cheaper queue — and the top-ups are the one
    glossary channel measured to change translation output (+12.2 pp). Every
    paid step now has a stage, so the plan may contain them; the test is that it
    contains ALL of them, not that it exists.

    The two realtime switches with no stage — `route_names` and
    `audit_exclusions` — are off by default and unmeasured (§16.2, §14), and a
    run that turns them on has no path here at all: `plan_for` never sees them,
    and the only caller cannot set them.
    """
    from app.glossary_batch import _STAGE_APPLIERS, _STAGE_BUILDERS, plan_for

    plan = plan_for(run_fast_pass=True, run_style_pass=True, deep_terms=True)
    assert plan == ["pass1a", "candidates", "terms", "topups", "pass1b"]
    for stage in plan:
        assert stage in _STAGE_BUILDERS, f"{stage} is planned with no builder"
        assert stage in _STAGE_APPLIERS, f"{stage} is planned with no applier"
