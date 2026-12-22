"""The Gemini arm of the schema batch.

Its central decision was made by a live run rather than confirmed by one, and
that is why this file exists separately from `test_batch_schema.py`: the thing
most likely to be undone here is not a bug but a TIDY-UP. google-genai's
`response_json_schema` is documented as the modern field, litellm picks it for
every gemini-2.0+ model, and it is the right field in realtime — so a future
reader has every reason to "upgrade" the one line that must not be upgraded.

Measured 2026-08-08, three requests in one batch job
(docs/GEMINI_GLOSSARY_BATCH_INVESTIGATION.md §6):

    response_json_schema  ->  {"NAMES": …, "TERMS": …}    the prompt's headings
    response_schema       ->  {"names": …, "terms": …}    the schema's fields
    no schema at all      ->  {"NAMES": …, "TERMS": …}    indistinguishable

And the wrong one does not raise. Every `FastGlossary` field carries a default
(D-316), so an answer whose keys are all wrong-cased validates into four empty
lists — a paid pass that produces nothing, which is D-325 F1's silent collapse
reached from a new direction.
"""

from __future__ import annotations

import json

import pytest

from app.batch_schema import (
    SchemaBatchUnsupported,
    SchemaRequest,
    _fetch_gemini_schema,
    _gemini_config,
    _gemini_thinking_config,
    _is_free_tier_refusal,
    _submit_gemini_schema,
    fetch_schema_batch,
    submit_schema_batch,
    supports_schema_batch,
)

genai_types = pytest.importorskip("google.genai.types")


def _req(cid="r1", model="gemini/gemini-3.1-flash-lite", system="SYS",
         user="USER", schema=None, name="FastGlossary", max_tokens=32000,
         cap_thinking=True) -> SchemaRequest:
    return SchemaRequest(
        custom_id=cid, model=model, system_prompt=system, user_content=user,
        schema=schema if schema is not None
        else {"type": "object", "properties": {"names": {"type": "array"}}},
        schema_name=name, max_tokens=max_tokens, cap_thinking=cap_thinking,
    )


# ── 1. The field, which is the whole point ──────────────────────────────────

def test_gemini_sends_response_schema_not_response_json_schema():
    """THE regression guard for this arm.

    Swapping these two fields raises nothing, changes no test that looks at
    shapes, and silently turns a paid glossary pass into four empty lists on
    every book. It has to be asserted on the object that goes on the wire.
    """
    cfg = _gemini_config(_req())
    assert cfg.response_schema is not None, (
        "the Gemini batch arm sent no response_schema — the queue ignores "
        "response_json_schema, so this request would come back with the "
        "prompt's section headings as keys and validate into an empty glossary"
    )
    assert cfg.response_json_schema is None, (
        "response_json_schema is set on a BATCH request. It is the right field "
        "in realtime and the wrong one here: Gemini's batch queue ignores it, "
        "measured against the live API 2026-08-08. See "
        "docs/GEMINI_GLOSSARY_BATCH_INVESTIGATION.md §6."
    )


def test_the_schema_reaches_gemini_unmodified():
    """The same dict realtime passes, not a rebuild of it. Verified live on
    both FastGlossary and StyleAnalysis, so `$defs`/`$ref` need no unpacking."""
    from app.glossary import FastGlossary

    schema = FastGlossary.model_json_schema()
    cfg = _gemini_config(_req(schema=schema))
    assert cfg.response_schema == schema


def test_a_schema_without_a_mime_type_would_be_ignored():
    """`response_mime_type` is required alongside any schema; without it the
    model answers in prose and the schema does nothing."""
    assert _gemini_config(_req()).response_mime_type == "application/json"


def test_the_prompt_and_ceiling_come_from_the_request():
    cfg = _gemini_config(_req(system="THE SYSTEM", max_tokens=1234))
    assert cfg.system_instruction == "THE SYSTEM"
    assert cfg.max_output_tokens == 1234


# ── 2. Thinking ─────────────────────────────────────────────────────────────

def test_the_gemini_thinking_config_matches_what_litellm_sends():
    """The mapping is a hand-written mirror of litellm's, so it is pinned
    against litellm's own mapper — the same pattern
    `test_the_tool_name_matches_what_litellm_sends` uses for the tool name.

    A litellm bump that changes the mapping breaks this test rather than
    quietly changing how much every Gemini extraction request thinks.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )
    from app.translator import _extraction_thinking_kwargs

    for model in ("gemini/gemini-3.1-flash-lite", "gemini/gemini-3.5-flash-lite",
                  "gemini/gemini-3.6-flash", "gemini/gemini-3.1-pro-preview"):
        effort = _extraction_thinking_kwargs(model)["reasoning_effort"]
        theirs = VertexGeminiConfig._map_reasoning_effort_to_thinking_level(
            effort, model.split("/", 1)[1])
        ours = _gemini_thinking_config(_req(model=model))
        assert ours is not None, model
        assert ours.thinking_level.value.lower() == \
            str(theirs["thinkingLevel"]).lower(), (
                f"{model}: we send {ours.thinking_level!r}, litellm sends "
                f"{theirs['thinkingLevel']!r} for the same reasoning_effort")
        assert bool(ours.include_thoughts) == bool(theirs["includeThoughts"])


def test_a_flash_model_gets_minimal_and_pro_gets_low():
    """The distinction D-278 measured. `low` is not a smaller `none` on
    gemini-3 — it is 3-6x MORE output on the two flash models that matter."""
    flash = _gemini_thinking_config(_req(model="gemini/gemini-3.6-flash"))
    pro = _gemini_thinking_config(_req(model="gemini/gemini-3.1-pro-preview"))
    assert flash.thinking_level.value.lower() == "minimal"
    assert pro.thinking_level.value.lower() == "low"


def test_no_thinking_budget_is_ever_sent_to_a_gemini_3_model():
    """D-241: `thinking_budget` is rejected outright by gemini-3.5-flash-lite
    and gemini-3.6-flash — 400 INVALID_ARGUMENT on every request in the batch,
    surfacing only at finalize. gemini-3 takes a LEVEL."""
    for model in ("gemini/gemini-3.1-flash-lite", "gemini/gemini-3.5-flash-lite",
                  "gemini/gemini-3.6-flash", "gemini/gemini-3.1-pro-preview"):
        cfg = _gemini_thinking_config(_req(model=model))
        assert cfg.thinking_budget is None, model


def test_pass1b_leaves_the_provider_default_alone():
    """Realtime passes `cap_thinking=False` for voice and style — a judgement
    task, deliberately uncapped. The queue must not cap what realtime does not.
    """
    assert _gemini_thinking_config(_req(cap_thinking=False)) is None
    assert _gemini_config(_req(cap_thinking=False)).thinking_config is None


def test_the_real_pass1b_builder_opts_out():
    """Not the flag in isolation — the builder the chain actually calls."""
    from app.glossary import FastGlossary, build_style_batch_request

    empty = FastGlossary.model_validate(
        {"names": [], "terms": [], "idiomatic_phrases": [],
         "name_renderings": []})
    req = build_style_batch_request(
        "text", empty, "gemini/gemini-3.1-pro-preview", "Swedish")
    assert req.cap_thinking is False


def test_the_extraction_builder_does_not_opt_out():
    from app.glossary import build_fast_batch_request

    req = build_fast_batch_request(
        "text", "gemini/gemini-3.1-flash-lite", target_language="Swedish",
        include_terms=True, include_names=True, include_idioms=True)
    assert req.cap_thinking is True


# ── 3. One model per job ────────────────────────────────────────────────────

class _FakeBatches:
    def __init__(self, exc=None):
        self.exc = exc
        self.last = None

    def create(self, *, model, src, config):
        if self.exc is not None:
            raise self.exc
        self.last = {"model": model, "src": src, "config": config}
        return type("J", (), {"name": "batches/fake123"})()


def _fake_gemini(monkeypatch, batches):
    # Patched on batch_providers rather than batch_schema: the arm imports
    # `_gemini_client` inside the function (to keep google-genai off the import
    # path of every caller), so the name it resolves is the module attribute.
    import app.batch_providers as bp
    monkeypatch.setattr(
        bp, "_gemini_client",
        lambda k: type("C", (), {"batches": batches})())
    return batches


def test_a_single_model_batch_submits(monkeypatch):
    b = _fake_gemini(monkeypatch, _FakeBatches())
    assert _submit_gemini_schema([_req(), _req(cid="r2")], "k") == "batches/fake123"
    assert b.last["model"] == "gemini-3.1-flash-lite", \
        "the litellm prefix must be stripped before the SDK sees it"
    assert [r.metadata["chapter_key"] for r in b.last["src"]] == ["r1", "r2"]


def test_a_mixed_model_batch_is_refused_by_name(monkeypatch):
    """Gemini runs one model per job. The chain never sends two — every request
    in a stage carries that stage's model — so this is a caller error, and the
    message says so rather than implying Gemini is at fault.

    Reading requests[0].model instead would bill the whole batch against
    whichever model happened to be first. The translate path paid for that
    distinction once already (D-323: the term pass on the voice model, ~20x).
    """
    _fake_gemini(monkeypatch, _FakeBatches())
    reqs = [_req(model="gemini/gemini-3.1-flash-lite"),
            _req(cid="r2", model="gemini/gemini-3.1-pro-preview")]
    with pytest.raises(SchemaBatchUnsupported) as exc:
        _submit_gemini_schema(reqs, "k")
    assert "gemini-3.1-flash-lite" in str(exc.value)
    assert "gemini-3.1-pro-preview" in str(exc.value)


# ── 4. The free tier ────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "400 FAILED_PRECONDITION. {'error': {'code': 400, "
    "'message': 'Precondition check failed.', 'status': 'FAILED_PRECONDITION'}}",
    "Precondition check failed.",
])
def test_the_free_tier_refusal_is_recognised(text):
    assert _is_free_tier_refusal(RuntimeError(text))


def test_an_ordinary_error_is_not_read_as_a_free_tier_refusal():
    assert not _is_free_tier_refusal(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert not _is_free_tier_refusal(RuntimeError("500 internal"))


def test_a_free_key_gets_a_sentence_about_tiers_not_a_precondition_string(
        monkeypatch):
    """Left unclassified this reaches the user as "Precondition check failed."
    on the default path — Batch is preselected — with no mention of tiers,
    quotas or batching. As SchemaBatchUnsupported, `_submit_stage` turns it
    into a GlossaryBatchUnavailable and the chain falls back to realtime."""
    _fake_gemini(monkeypatch, _FakeBatches(
        exc=RuntimeError("400 FAILED_PRECONDITION. Precondition check failed.")))
    with pytest.raises(SchemaBatchUnsupported) as exc:
        _submit_gemini_schema([_req()], "k")
    assert "paid" in str(exc.value).lower()
    assert "real time" in str(exc.value).lower()


def test_any_other_submit_error_still_propagates(monkeypatch):
    """A transient failure must not be mislabelled as "your key is free" —
    that would send the user to add billing they already have."""
    _fake_gemini(monkeypatch, _FakeBatches(exc=RuntimeError("503 unavailable")))
    with pytest.raises(RuntimeError) as exc:
        _submit_gemini_schema([_req()], "k")
    assert "503" in str(exc.value)


# ── 5. Fetching, and the four buckets ───────────────────────────────────────

class _Part:
    def __init__(self, text, thought=None):
        self.text = text
        self.thought = thought


class _Um:
    def __init__(self, prompt=100, out=50, thoughts=0, cached=0):
        self.prompt_token_count = prompt
        self.candidates_token_count = out
        self.thoughts_token_count = thoughts
        self.cached_content_token_count = cached


class _Cand:
    def __init__(self, parts, finish="STOP"):
        self.content = type("C", (), {"parts": parts})()
        self.finish_reason = type("F", (), {"name": finish})()


class _Resp:
    def __init__(self, candidates, um=None, model="gemini-3.1-flash-lite"):
        self.candidates = candidates
        self.usage_metadata = um if um is not None else _Um()
        self.model_version = model


class _Inlined:
    def __init__(self, cid, response=None, error=None):
        self.metadata = {"chapter_key": cid}
        self.response = response
        self.error = error


def _fake_fetch(monkeypatch, inlined):
    import app.batch_providers as bp
    job = type("J", (), {
        "dest": type("D", (), {"inlined_responses": inlined})(),
    })()
    monkeypatch.setattr(
        bp, "_gemini_client",
        lambda k: type("C", (), {
            "batches": type("B", (), {"get": staticmethod(lambda name: job)})(),
        })())


def test_a_good_answer_is_parsed(monkeypatch):
    _fake_fetch(monkeypatch, [
        _Inlined("r1", _Resp([_Cand([_Part('{"names": ["A"]}')])]))])
    out = _fetch_gemini_schema("batches/x", "k")
    assert out.payload_by_custom_id == {"r1": {"names": ["A"]}}
    assert out.problem_count == 0


def test_parts_join_in_order(monkeypatch):
    _fake_fetch(monkeypatch, [
        _Inlined("r1", _Resp([_Cand([_Part('{"a":'), _Part(' 1}')])]))])
    assert _fetch_gemini_schema("batches/x", "k").payload_by_custom_id == {
        "r1": {"a": 1}}


def test_a_thought_part_is_dropped_but_only_when_thought_is_true(monkeypatch):
    """`thought is True`, not truthiness: google-genai defaults Part.thought to
    None on an ordinary text part, so `is False` would filter nothing and
    truthiness on `thought_signature` would discard the real answer."""
    cand = _Cand([_Part("REASONING", thought=True),
                  _Part('{"a": 1}', thought=None)])
    _fake_fetch(monkeypatch, [_Inlined("r1", _Resp([cand]))])
    assert _fetch_gemini_schema("batches/x", "k").payload_by_custom_id == {
        "r1": {"a": 1}}


def test_a_truncated_answer_is_flagged_before_it_is_parsed(monkeypatch):
    """A cap hit leaves the JSON unclosed; json.loads would call it a syntax
    error and hide the true cause from the collector."""
    cand = _Cand([_Part('{"names": [')], finish="MAX_TOKENS")
    _fake_fetch(monkeypatch, [_Inlined("r1", _Resp([cand]))])
    out = _fetch_gemini_schema("batches/x", "k")
    assert out.truncated_custom_ids == ["r1"]
    assert not out.payload_by_custom_id


def test_a_provider_side_error_is_failed_not_refused(monkeypatch):
    """Failed means re-sendable. A transport error is."""
    _fake_fetch(monkeypatch, [_Inlined("r1", error="boom")])
    out = _fetch_gemini_schema("batches/x", "k")
    assert out.failed_custom_ids == ["r1"]


def test_a_safety_block_is_refused_not_failed(monkeypatch):
    """Refused means re-sending reproduces it. A block does."""
    _fake_fetch(monkeypatch, [_Inlined("r1", _Resp([], um=_Um()))])
    out = _fetch_gemini_schema("batches/x", "k")
    assert out.refused_custom_ids == ["r1"]
    assert not out.failed_custom_ids


def test_non_json_content_is_refused(monkeypatch):
    _fake_fetch(monkeypatch, [
        _Inlined("r1", _Resp([_Cand([_Part("I cannot help with that.")])]))])
    assert _fetch_gemini_schema("batches/x", "k").refused_custom_ids == ["r1"]


def test_usage_is_recorded_even_when_the_content_is_unusable(monkeypatch):
    """The tokens were spent whatever came back, and a refused answer that
    reported no cost would under-state the bill on exactly the request the user
    is most likely to re-run."""
    _fake_fetch(monkeypatch, [
        _Inlined("r1", _Resp([_Cand([_Part("nope")])], um=_Um(prompt=9, out=3)))])
    out = _fetch_gemini_schema("batches/x", "k")
    assert out.refused_custom_ids == ["r1"]
    assert out.usage_records[0]["usage"]["prompt_tokens"] == 9


def test_thinking_tokens_bill_as_output(monkeypatch):
    """Gemini charges thoughts at the output rate, so they join completion
    rather than disappearing — same split `_fetch_gemini` uses on translate."""
    _fake_fetch(monkeypatch, [
        _Inlined("r1", _Resp([_Cand([_Part('{"a": 1}')])],
                             um=_Um(prompt=100, out=20, thoughts=30)))])
    usage = _fetch_gemini_schema("batches/x", "k").usage_records[0]["usage"]
    assert usage["completion_tokens"] == 50


def test_the_cached_prefix_is_split_out_of_prompt_tokens(monkeypatch):
    """compute_cost_usd expects the two to be disjoint; folding the cached
    portion into prompt_tokens bills it at the full input rate."""
    _fake_fetch(monkeypatch, [
        _Inlined("r1", _Resp([_Cand([_Part('{"a": 1}')])],
                             um=_Um(prompt=100, cached=40)))])
    usage = _fetch_gemini_schema("batches/x", "k").usage_records[0]["usage"]
    assert usage["prompt_tokens"] == 60
    assert usage["cache_read_input_tokens"] == 40


# ── 6. Dispatch ─────────────────────────────────────────────────────────────

def test_google_is_supported_and_routes_both_ways(monkeypatch):
    assert supports_schema_batch("google")
    b = _fake_gemini(monkeypatch, _FakeBatches())
    assert submit_schema_batch("google", [_req()], "k") == "batches/fake123"
    _fake_fetch(monkeypatch, [
        _Inlined("r1", _Resp([_Cand([_Part('{"a": 1}')])]))])
    assert fetch_schema_batch("google", "batches/x", "k").ok_count == 1
    assert b is not None


def test_the_dispatch_message_lists_the_providers_that_do_work():
    # OpenRouter rather than Mistral, for the reason
    # `test_an_unintegrated_provider_says_so_by_name` spells out: Mistral was
    # a moving target and OpenRouter cannot move — it has no batch API.
    with pytest.raises(SchemaBatchUnsupported) as exc:
        submit_schema_batch("openrouter", [_req()], "k")
    text = str(exc.value)
    for name in ("Anthropic", "OpenAI", "Google", "Mistral"):
        assert name in text


def test_continuation_is_flagged_like_max_tokens(monkeypatch):
    """D-727: Argon's ceiling word."""
    cand = _Cand([_Part('{"names": [')], finish="CONTINUATION")
    _fake_fetch(monkeypatch, [_Inlined("r1", _Resp([cand]))])
    assert _fetch_gemini_schema("batches/x", "k").truncated_custom_ids == ["r1"]
