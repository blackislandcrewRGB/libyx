"""A wrapped batch answer must be peeled, and a lost one must stay re-runnable.

THE RUN THIS COMES FROM

*Bone Music* (G. Barlow, EN→SV), batched glossary, 2026-08-07. Pass 1a answered
with 42 names, 40 name forms, 12 terms and 12 idiomatic phrases — 3 627 output
tokens, billed $0.0823 — and the collector wrote **nothing**. The answer had
arrived inside a single key called `parameter`, which is litellm's own argument
name for the `json_tool_call` tool this module deliberately mirrors.

Three shipped facts had to line up, and each is individually right:

  * `_tool_input` merges tool_use inputs at the top level and does not care what
    the keys are called — it exists to fix the opposite problem, an answer split
    across several blocks.
  * litellm's json-mode reader unwraps a key named `values` and nothing else.
  * every `FastGlossary` field carries a default (D-316), on purpose, so
    validating the *wrapper* does not raise. It returns four empty lists and
    PASSES.

So the answer was not rejected. It was silently replaced by an empty one, and
the empty one was then stamped with provenance — which told every later run the
book's extraction was already done.

WHAT IS PINNED HERE

F1: every stage's payload goes through `validate_batch_payload`, which peels the
envelope realtime has peeled since `_unwrap_envelope` shipped. The four other
stages' REAL answer shapes are pinned alongside the wrapped one, because three
of them are themselves single-key payloads — peeling too eagerly would break the
stages that work.

F2: an answer that came back empty in every field it was asked for is stamped
for nothing, so the book stays owed an extraction instead of frozen. Deliberately
NOT per-field: that is D-283's empty-list probe, measured and rejected twice.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from app.glossary import (
    FastGlossary,
    StyleAnalysis,
    glossary_work_owed,
    parse_fast_batch_payload,
    validate_batch_payload,
)

# ── The real payloads, from the run above ───────────────────────────────────
# Trimmed to two entries per field; the SHAPE is what matters, and the shape is
# what the batch returned; the names and phrases are invented.

_PASS1A_INNER = {
    "names": ["Halotron", "Viktor I. Brandt"],
    "name_renderings": [
        {"source": "Halotron", "target_rendering": "Halotron", "keep_latin": True},
        {"source": "Viktor I. Brandt", "target_rendering": "Viktor I. Brandt",
         "keep_latin": True},
    ],
    "terms": [
        {"term": "Kettle Valley",
         "description": "Informal nickname for the foundry district.",
         "suggested_translation": "Kitteldalen"},
    ],
    "idiomatic_phrases": [
        {"phrase": "Nothing is broken. Nothing is mended.",
         "suggested_translation": "Inget är trasigt. Inget är lagat.",
         "frequency": "rare", "context": "Closing lines."},
    ],
}
_PASS1A_WRAPPED = {"parameter": _PASS1A_INNER}

# The other four stages, exactly as they came back on the same run. Three are
# single-key — which is the reason the unwrap must look at the VALUE's type and
# at the schema's own property names, not merely at the key count.
_CANDIDATES_REAL = {"entries": [{"source": "Viktor", "kind": "NAME"},
                                {"source": "Bernard", "kind": "NAME"}]}
_TERMS_REAL = {"terms": [{"term": "lumocyte", "description": "Coined.",
                          "suggested_translation": "lumocyt"}]}
_NAME_TOPUP_REAL = {"name_renderings": [
    {"source": "Viktor", "target_rendering": "Viktor", "keep_latin": True}]}
_PASS1B_REAL = {
    "voice_profile": {
        "tone": "clinical", "register": "literary",
        "narrator_pov": "third limited", "sentence_rhythm": "varied",
        "signature_devices": ["free indirect speech"],
        "humor_type": "dry", "period_markers": ["1980s US"],
        "pacing": "accelerating",
    },
    "character_voices": [
        {"name": "Viktor", "speech_traits": "clipped, boastful",
         "register": "informal-colloquial", "signature_phrases": ["I built one"]},
    ],
    "style_examples": [
        {"source_passage": "He drank a kettle of B&Bs.",
         "exemplary_translation": "Han drack en kittel B&Bs.",
         "why_this_works": "The short clause keeps the source's snap.",
         "category": "narrative voice"},
    ],
    "cultural_notes": [
        {"reference": "Harbour Home Weekly", "category": "local newspapers",
         "handling_advice": "Keep the paper's own name."},
    ],
}


# ── F1 ──────────────────────────────────────────────────────────────────────

def test_the_wrapped_pass1a_answer_is_recovered_whole():
    """The regression itself. Before the fix this returned four empty lists and
    validated, which is why a good answer was thrown away without an error."""
    g = parse_fast_batch_payload(_PASS1A_WRAPPED)
    assert len(g.names) == 2
    assert len(g.name_renderings) == 2
    assert len(g.terms) == 1
    assert len(g.idiomatic_phrases) == 1


def test_the_unwrapped_answer_is_unaffected():
    """The same payload without the envelope must come out identical — the fix
    must not depend on the wrapper being there."""
    a = parse_fast_batch_payload(_PASS1A_WRAPPED)
    b = parse_fast_batch_payload(_PASS1A_INNER)
    assert a.model_dump() == b.model_dump()


def test_an_empty_wrapper_still_validates_to_nothing_rather_than_raising():
    """`{"parameter": {}}` peels to `{}`, which every-field-defaulted
    FastGlossary accepts. Pinned so the peel is never mistaken for a guarantee
    that something came back — F2 is what handles that case."""
    g = parse_fast_batch_payload({"parameter": {}})
    assert not (g.names or g.terms or g.idiomatic_phrases)


@pytest.mark.parametrize("payload,model_name,expect", [
    (_TERMS_REAL, "terms", 1),
    (_NAME_TOPUP_REAL, "name_renderings", 1),
])
def test_a_single_key_payload_whose_key_is_a_real_field_is_not_peeled(
        payload, model_name, expect):
    """Three of the five stages answer with ONE key, and it is a real field.

    `{"terms": [...]}` is the term slice's whole answer. Peeling it would hand
    the validator a list, and the stages that work today would stop working —
    a fix for one stage that breaks three is worse than the bug."""
    g = validate_batch_payload(payload, FastGlossary, caller="test")
    assert len(getattr(g, model_name)) == expect


def test_the_style_answer_is_unaffected():
    """Pass 1b answered with four real top-level keys and always worked. It goes
    through the same door now, so it is pinned here too."""
    s = validate_batch_payload(_PASS1B_REAL, StyleAnalysis, caller="test")
    assert s.voice_profile is not None


def test_candidates_shape_survives_the_shared_door():
    from app.glossary_candidates import CandidateClassification
    r = validate_batch_payload(_CANDIDATES_REAL, CandidateClassification,
                               caller="test")
    assert len(r.entries) == 2


def test_no_stage_validates_a_raw_payload_any_more():
    """The gap was never in one applier — it was that each stage had its own
    `model_validate(payload)` and none of them peeled. A new stage that copies
    its neighbour must copy the fixed neighbour."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent
           / "app" / "glossary_batch.py").read_text(encoding="utf-8")
    assert "model_validate(payload)" not in src, (
        "a stage validates a batch payload without peeling its envelope — "
        "route it through validate_batch_payload"
    )


# ── F2 ──────────────────────────────────────────────────────────────────────

def _fetched(payload):
    from app.glossary import PASS1A_CUSTOM_ID

    class _F:
        payload_by_custom_id = {PASS1A_CUSTOM_ID: payload}
        failed_custom_ids: list = []
        truncated_custom_ids: list = []
        refused_custom_ids: list = []
        usage_records: list = []
        ok_count = 1
    return _F()


def _apply(make_runner, tmp_path, monkeypatch, payload, collect_fields=None):
    """Run `_apply_pass1a` against a real book dir and return the glossary.

    Same book-dir stub the sibling collector tests use — a fresh book, so
    `existing_valid_glossary` is None and the stage writes onto an empty base."""
    import app.glossary_batch as gb

    book = tmp_path / "bookdir"
    book.mkdir()

    class _Paths:
        root = book
        glossary = book / "glossary.json"
        source = book / "source.epub"

    monkeypatch.setattr("app.storage.book_paths", lambda _eid: _Paths())
    monkeypatch.setattr("app.storage.existing_valid_glossary", lambda _p: None)
    runner = make_runner()

    async def go():
        await runner.start()
        meta = {"job_id": "j", "epub_id": "b", "fast_model": "claude-haiku-4-5",
                "stage_plan": ["pass1a"], "collect_fields": collect_fields,
                "name_policy": "domesticate", "target_language": "Swedish"}
        return await gb._apply_pass1a(runner, "b", meta, _fetched(payload))

    applied = asyncio.run(go())
    return applied, json.loads(
        (book / "glossary.json").read_text(encoding="utf-8"))


def test_a_collapsed_answer_leaves_the_book_owed_an_extraction(
        make_runner, tmp_path, monkeypatch):
    """The permanent half of the bug.

    Provenance is what `glossary_work_owed` reads, and only provenance. A stamp
    over four empty lists tells every later run the extraction is done — the
    book keeps an empty glossary for ever, and a Continue declines to fix it.
    Measured on the real run: `(False, False)` minutes after the answer was
    thrown away."""
    applied, g = _apply(make_runner, tmp_path, monkeypatch, {"parameter": {}})
    assert applied is True, "the stage still writes a base for later stages"
    assert not (g.get("extracted_by") or {}), \
        "a collapsed Pass 1a stamped provenance and froze the book"
    assert glossary_work_owed(g, run_fast_pass=True, run_style_pass=False) \
        == (True, False), "the book must still be owed an extraction"


def test_a_healthy_answer_is_stamped_exactly_as_before(
        make_runner, tmp_path, monkeypatch):
    applied, g = _apply(make_runner, tmp_path, monkeypatch, _PASS1A_WRAPPED)
    eb = g.get("extracted_by") or {}
    assert set(eb) >= {"names", "terms", "idiomatic_phrases"}
    assert glossary_work_owed(g, run_fast_pass=True, run_style_pass=False) \
        == (False, False), "a good extraction must not be re-billed"
    assert len(g["names"]) == 2 and len(g["idiomatic_phrases"]) == 1


def test_a_partly_empty_answer_is_still_stamped_in_full(
        make_runner, tmp_path, monkeypatch):
    """D-283, untouched, and this is the test that keeps F2 from becoming it.

    A book that legitimately yields no idioms must NOT be re-extracted on every
    later job. Only an answer empty in EVERY requested field is treated as lost;
    one empty field among several is an ordinary result."""
    partial = {"parameter": {"names": ["Viktor"], "terms": [],
                             "idiomatic_phrases": []}}
    _applied, g = _apply(make_runner, tmp_path, monkeypatch, partial)
    eb = g.get("extracted_by") or {}
    assert "names" in eb and "idiomatic_phrases" in eb, \
        "a per-field probe would withhold this stamp and re-bill the book"
    assert glossary_work_owed(g, run_fast_pass=True, run_style_pass=False) \
        == (False, False)
