"""Schema-constrained batch requests, and Pass 1b as the first one.

The premise of batching a glossary pass is that it is THE SAME REQUEST in a
different queue. Everything that decides the answer — the prompt, the schema,
the model, the token ceiling, the sampling parameters — has to match what the
realtime path sends, or a difference in output would be caused by batching and
nobody would be able to see why.

That premise is not free, and writing this module found two places where it had
already been broken:

  1. litellm names the forced tool `json_tool_call` and sends NO description.
     A hand-built request naming the tool after the schema and adding a
     "return the object" line is a PROMPT difference — the model reads both.
  2. The realtime path wraps every system prompt in a cache_control block. Here
     it is set per batch instead, on prompts more than one request shares. That
     one is a deliberate divergence rather than a fix: cache_control is billing,
     not sampling, and a lone write at 2x input with no read to amortise it
     would make a single-request batch cost more for no possible gain.

The rest is about not silently losing a paid answer: four outcome buckets rather
than "worked / did not", because a truncated request needs a bigger cap, a
refused one needs a different prompt, and a failed one can simply be re-sent.
"""

from __future__ import annotations

import pytest

from app.batch_schema import (
    SchemaBatchUnsupported,
    SchemaRequest,
    _anthropic_params,
    _shared_system_prompts,
    _tool_input,
    fetch_schema_batch,
    submit_schema_batch,
    supports_schema_batch,
)


def _req(cid="r1", model="claude-opus-4-8", system="SYS", user="USER",
         schema=None, name="StyleAnalysis", max_tokens=24000,
         cap_thinking=True) -> SchemaRequest:
    return SchemaRequest(
        custom_id=cid, model=model, system_prompt=system, user_content=user,
        schema=schema if schema is not None else {"type": "object",
                                                  "properties": {}},
        schema_name=name, max_tokens=max_tokens, cap_thinking=cap_thinking,
    )


# ── 1. The request matches what realtime sends ──────────────────────────────

def test_the_tool_name_matches_what_litellm_sends():
    """The tool name is part of the prompt. litellm's translation of
    `response_format=json_schema` for Anthropic names it `json_tool_call`; a
    batch naming it after the schema would be asking a differently-worded
    question and calling the answers comparable."""
    from litellm.constants import RESPONSE_FORMAT_TOOL_NAME

    from app.batch_schema import _RESPONSE_FORMAT_TOOL_NAME
    assert _RESPONSE_FORMAT_TOOL_NAME == RESPONSE_FORMAT_TOOL_NAME, \
        "litellm renamed the response-format tool; the batch request now asks " \
        "a different question than the realtime call"

    params = _anthropic_params(_req(), cache_system=False)
    assert params["tools"][0]["name"] == RESPONSE_FORMAT_TOOL_NAME
    assert params["tool_choice"] == {"type": "tool",
                                     "name": RESPONSE_FORMAT_TOOL_NAME}


def test_the_tool_carries_no_description():
    """litellm sends none. A description is instruction text, and instruction
    text the realtime call does not carry is a prompt difference."""
    tool = _anthropic_params(_req(), cache_system=False)["tools"][0]
    assert set(tool) == {"name", "input_schema"}, \
        f"the batch tool grew a field litellm does not send: {sorted(tool)}"


def test_no_temperature_and_no_thinking_are_sent():
    """No glossary call sets a temperature, and Opus 4.8 needs no thinking
    parameter — realtime sends neither, so neither may appear here. Adding
    either would sample differently from realtime, the one divergence this
    feature must not have.

    It is also not hypothetical: the translate batch DOES set both, and this
    module sits next to it."""
    params = _anthropic_params(_req(), cache_system=False)
    assert "temperature" not in params
    assert "thinking" not in params
    assert set(params) == {"model", "max_tokens", "system", "messages",
                           "tools", "tool_choice"}, \
        f"the batch request grew a parameter: {sorted(params)}"


def test_sonnet_5_gets_its_thinking_disabled_like_realtime_does():
    """The exception the header used to deny, and a live divergence until the
    Gemini arm turned it up.

    Sonnet 5 defaults adaptive thinking ON. `_extraction_thinking_kwargs` — the
    realtime owner — returns `thinking={"type": "disabled"}` for it, so a user
    whose extraction model is Sonnet 5 has been getting thinking-on answers in
    the queue and thinking-off answers in realtime, at ~12x the output tokens
    (the blowup `_ANTHROPIC_DISABLE_THINKING` exists to prevent).

    The batch arm does not decide WHICH models need this: it renders whatever
    realtime's owner reports, so the two cannot drift apart again."""
    params = _anthropic_params(_req(model="claude-sonnet-5"), cache_system=False)
    assert params["thinking"] == {"type": "disabled"}


def test_a_model_that_needs_no_thinking_parameter_is_sent_none():
    """The other half: the spread must be empty for every other model, or this
    "fix" would grow a parameter on requests that were already correct."""
    for model in ("claude-opus-4-8", "claude-haiku-4-5-20251001",
                  "claude-sonnet-4-6"):
        params = _anthropic_params(_req(model=model), cache_system=False)
        assert "thinking" not in params, model


def test_pass1b_is_never_capped_even_on_a_model_that_would_be():
    """`cap_thinking=False` outranks the model. Voice and style is a judgement
    task that realtime deliberately leaves at the provider's default, and a
    queue that capped it would be answering a different question."""
    params = _anthropic_params(
        _req(model="claude-sonnet-5", cap_thinking=False), cache_system=False)
    assert "thinking" not in params


def test_a_schema_without_a_type_still_reaches_anthropic_as_an_object():
    """litellm starts from {"type": "object"} and updates with the caller's
    schema. Anthropic rejects a tool whose input_schema has no type."""
    params = _anthropic_params(_req(schema={"properties": {"a": {}}}), cache_system=False)
    assert params["tools"][0]["input_schema"]["type"] == "object"
    assert params["tools"][0]["input_schema"]["properties"] == {"a": {}}


def test_the_litellm_prefix_is_stripped_from_the_model():
    params = _anthropic_params(_req(model="anthropic/claude-opus-4-8"), cache_system=False)
    assert params["model"] == "claude-opus-4-8"


# Fakes for the Anthropic SDK surface, defined here because the cache tests
# below drive the real submit path rather than poking at _anthropic_params.
class _Block:
    def __init__(self, type_, **kw):
        self.type = type_
        for k, v in kw.items():
            setattr(self, k, v)


class _Msg:
    def __init__(self, content, stop_reason="end_turn", usage=None,
                 model="claude-opus-4-8"):
        self.content = content
        self.stop_reason = stop_reason
        self.usage = usage
        self.model = model


class _Usage:
    def __init__(self, i=100, o=50):
        self.input_tokens = i
        self.output_tokens = o


class _Result:
    def __init__(self, custom_id, type_="succeeded", message=None):
        self.custom_id = custom_id
        self.result = type("R", (), {"type": type_, "message": message})()


def _fake_anthropic(monkeypatch, results):
    class _Batches:
        def results(self, _id):
            return iter(results)

        def create(self, requests):
            _Batches.last = requests
            return type("B", (), {"id": "msgbatch_fake"})()

    import app.batch_schema as bs
    monkeypatch.setattr(bs, "_anthropic_client", lambda k: object())
    monkeypatch.setattr(bs, "_anthropic_batches_api", lambda c: _Batches())
    return _Batches


# ── 2. The cache decision ───────────────────────────────────────────────────

def test_a_lone_request_is_not_cached(monkeypatch):
    """A cache write costs 2x input and there is no second request to read it
    back. Copying realtime's unconditional block would make a one-request batch
    strictly more expensive for a field that cannot change the answer.

    Driven through SUBMIT, not through `_anthropic_params(cache_system=False)`.
    Passing the flag in would test the parameter; the decision lives one level
    up, in what the submitter passes — and a mutation that flipped the default
    to True sailed through the version of this test that took the shortcut."""
    batches = _fake_anthropic(monkeypatch, [])
    submit_schema_batch("anthropic", [_req()], "k")
    system = batches.last[0]["params"]["system"]
    assert system == "SYS", \
        f"a single-request batch paid for a cache write with nothing to read " \
        f"it back: {system!r}"


def test_requests_sharing_a_prompt_are_cached(monkeypatch):
    """The term pass's shape: twelve requests, one system prompt. Also through
    submit, for the same reason as above."""
    reqs = [_req(cid=f"s{i}", system="SHARED") for i in range(3)]
    assert _shared_system_prompts(reqs) == {"SHARED"}

    batches = _fake_anthropic(monkeypatch, [])
    submit_schema_batch("anthropic", reqs, "k")
    for entry in batches.last:
        block = entry["params"]["system"][0]
        assert block["text"] == "SHARED"
        assert block["cache_control"] == {"type": "ephemeral", "ttl": "1h"}, \
            "the shared prompt is not cached, or not at the 1h TTL the batch " \
            "window needs"


def test_a_mixed_batch_caches_the_repeated_prompt_only(monkeypatch):
    """One-off and repeated prompts in the same submission get different
    treatment, decided per prompt rather than per batch."""
    batches = _fake_anthropic(monkeypatch, [])
    submit_schema_batch("anthropic", [_req(cid="a", system="ONCE"),
                                      _req(cid="b", system="TWICE"),
                                      _req(cid="c", system="TWICE")], "k")
    by_id = {e["custom_id"]: e["params"]["system"] for e in batches.last}
    assert by_id["a"] == "ONCE"
    assert isinstance(by_id["b"], list) and "cache_control" in by_id["b"][0]
    assert isinstance(by_id["c"], list) and "cache_control" in by_id["c"][0]


def test_a_mixed_batch_caches_only_the_shared_prompt():
    """Extraction and voice in one batch: different prompts, one of them
    repeated across term-pass slices."""
    reqs = [_req(cid="a", system="ONCE"),
            _req(cid="b", system="TWICE"),
            _req(cid="c", system="TWICE")]
    assert _shared_system_prompts(reqs) == {"TWICE"}


# ── 3. Pass 1b builds its request from the realtime pieces ──────────────────

def test_pass1b_uses_the_realtime_prompt_and_schema():
    from app.glossary import (
        FastGlossary,
        PASS1B_MAX_TOKENS,
        StyleAnalysis,
        _build_style_system_prompt,
        build_style_batch_request,
    )

    fg = FastGlossary()
    req = build_style_batch_request("SAMPLES", fg, "claude-opus-4-8", "Swedish")
    assert req.system_prompt == _build_style_system_prompt(fg, "Swedish"), \
        "Pass 1b's batch request builds its own prompt instead of using the " \
        "one the realtime call uses"
    assert req.schema == StyleAnalysis.model_json_schema()
    assert req.user_content == "SAMPLES"
    assert req.max_tokens == PASS1B_MAX_TOKENS


def test_the_token_ceiling_is_one_constant_for_both_paths():
    """A batch that truncated where realtime did not would look like batching
    had changed the answer."""
    import re
    from pathlib import Path

    from app.glossary import PASS1B_MAX_TOKENS
    src = (Path(__file__).resolve().parent.parent / "app/glossary.py").read_text(
        encoding="utf-8")
    assert PASS1B_MAX_TOKENS == 24000
    assert not re.search(r"max_tokens=24000", src), \
        "a Pass 1b call still hard-codes its ceiling instead of reading " \
        "PASS1B_MAX_TOKENS"


def test_pass1b_follows_the_prompt_variant_the_glossary_earns():
    """`_build_style_system_prompt` keys on what the glossary CONTAINS, not on
    a flag. The batch request inherits that by calling it rather than choosing
    a variant of its own."""
    from app.glossary import FastGlossary, build_style_batch_request

    empty = build_style_batch_request("S", FastGlossary(), "claude-opus-4-8", "Swedish")
    filled = build_style_batch_request(
        "S", FastGlossary(names=["Ulver"]), "claude-opus-4-8", "Swedish")
    assert empty.system_prompt != filled.system_prompt
    assert "Ulver" in filled.system_prompt


def test_a_pass1b_payload_validates_into_the_realtime_type():
    from app.glossary import StyleAnalysis, parse_style_batch_payload

    payload = {
        "voice_profile": {
            "tone": "wry", "register": "literary",
            "narrator_pov": "third limited", "sentence_rhythm": "long",
        },
    }
    out = parse_style_batch_payload(payload)
    assert isinstance(out, StyleAnalysis)
    assert out.voice_profile.tone == "wry"


def test_a_bad_pass1b_payload_raises_the_same_error_realtime_raises():
    """So the collector's fallback can be written against one failure mode."""
    from pydantic import ValidationError

    from app.glossary import parse_style_batch_payload
    with pytest.raises(ValidationError):
        parse_style_batch_payload({"voice_profile": {"tone": "wry"}})


# ── 4. Fetching, and the four ways a request can disappoint ─────────────────

def test_a_good_answer_comes_back_as_a_parsed_object(monkeypatch):
    _fake_anthropic(monkeypatch, [
        _Result("r1", message=_Msg(
            [_Block("tool_use", input={"voice_profile": {"tone": "wry"}})],
            usage=_Usage())),
    ])
    out = fetch_schema_batch("anthropic", "msgbatch_1", "k")
    assert out.payload_by_custom_id == {"r1": {"voice_profile": {"tone": "wry"}}}
    assert out.problem_count == 0
    assert out.usage_records[0]["usage"]["input_tokens"] == 100


def test_a_text_block_before_the_tool_call_does_not_read_as_a_refusal():
    """Anthropic promises nothing about block order. Indexing content[0] would
    turn an ordinary answer into a refusal and throw away a paid result."""
    msg = _Msg([_Block("text", text="Here you go:"),
                _Block("tool_use", input={"ok": True})])
    assert _tool_input(msg) == {"ok": True}


def test_an_answer_split_across_tool_calls_is_merged():
    """MEASURED on the first live run, and it was a real loss.

    Pass 1b came back as four tool_use blocks — one per top-level field — and
    taking the first returned a voice profile with no character voices, no style
    examples and no cultural notes. That is most of what the pass produces,
    billed (1 549 output tokens) and then discarded. Splitting a large schema
    across several tool calls is ordinary Claude behaviour, and the term pass,
    whose answer is a long list, is the stage most likely to do it."""
    msg = _Msg([
        _Block("tool_use", input={"voice_profile": {"tone": "austere"}}),
        _Block("tool_use", input={"character_voices": [{"name": "Winston"}]}),
        _Block("tool_use", input={"style_examples": [1, 2]}),
        _Block("tool_use", input={"cultural_notes": [{"reference": "Victory"}]}),
    ])
    merged = _tool_input(msg)
    assert sorted(merged) == ["character_voices", "cultural_notes",
                              "style_examples", "voice_profile"], \
        "a multi-block answer was truncated to its first block"
    assert merged["voice_profile"] == {"tone": "austere"}
    assert merged["style_examples"] == [1, 2]


def test_a_repeated_list_key_joins_rather_than_replaces():
    """Two blocks carrying the same list are two halves of one answer."""
    msg = _Msg([
        _Block("tool_use", input={"terms": [{"term": "a"}]}),
        _Block("tool_use", input={"terms": [{"term": "b"}]}),
    ])
    assert _tool_input(msg) == {"terms": [{"term": "a"}, {"term": "b"}]}


def test_a_repeated_scalar_key_keeps_the_first_and_says_so(caplog):
    """Not a merge anyone can justify — the model contradicted itself. The
    first block is its primary answer, and a silent resolution here would be a
    quiet content decision made by a parser."""
    msg = _Msg([
        _Block("tool_use", input={"voice_profile": {"tone": "austere"}}),
        _Block("tool_use", input={"voice_profile": {"tone": "warm"}}),
    ])
    with caplog.at_level("WARNING"):
        merged = _tool_input(msg)
    assert merged == {"voice_profile": {"tone": "austere"}}
    assert "disagree" in caplog.text


def test_an_answer_without_a_tool_call_is_refused_not_failed(monkeypatch):
    """Its own bucket: re-sending the identical request would reproduce it, so
    the collector must not treat it as a transient failure."""
    _fake_anthropic(monkeypatch, [
        _Result("r1", message=_Msg([_Block("text", text="I cannot.")])),
    ])
    out = fetch_schema_batch("anthropic", "b", "k")
    assert out.refused_custom_ids == ["r1"]
    assert out.failed_custom_ids == []
    assert out.payload_by_custom_id == {}


def test_a_truncated_answer_is_flagged_before_it_is_parsed(monkeypatch):
    """A cap hit mid-object leaves the tool input incomplete, and pydantic would
    report 'field required' — the wrong cause, chased in the wrong place."""
    _fake_anthropic(monkeypatch, [
        _Result("r1", message=_Msg([_Block("tool_use", input={"partial": 1})],
                                   stop_reason="max_tokens", usage=_Usage())),
    ])
    out = fetch_schema_batch("anthropic", "b", "k")
    assert out.truncated_custom_ids == ["r1"]
    assert out.payload_by_custom_id == {}
    assert out.usage_records, \
        "a truncated request reported no spend — the tokens were still billed"


def test_a_provider_side_error_is_its_own_bucket(monkeypatch):
    _fake_anthropic(monkeypatch, [_Result("r1", type_="errored")])
    out = fetch_schema_batch("anthropic", "b", "k")
    assert out.failed_custom_ids == ["r1"]


def test_usage_is_recorded_even_when_the_content_is_unusable(monkeypatch):
    """The tokens were spent whatever came back. A refused answer that reported
    no cost would under-state the bill on exactly the requests most likely to
    be re-run."""
    _fake_anthropic(monkeypatch, [
        _Result("r1", message=_Msg([_Block("text", text="no")], usage=_Usage(7, 3))),
    ])
    out = fetch_schema_batch("anthropic", "b", "k")
    assert out.usage_records[0]["usage"] == {"input_tokens": 7,
                                             "output_tokens": 3}


# ── 5. Dispatch ─────────────────────────────────────────────────────────────

def test_submit_round_trips_through_the_fake_client(monkeypatch):
    batches = _fake_anthropic(monkeypatch, [])
    batch_id = submit_schema_batch("anthropic", [_req(), _req(cid="r2")], "k")
    assert batch_id == "msgbatch_fake"
    assert [r["custom_id"] for r in batches.last] == ["r1", "r2"]


def test_an_unintegrated_provider_says_so_by_name():
    """Its own exception type so a caller can offer the thing that always works
    — running the pass in realtime — instead of surfacing what reads as a bug.

    OPENROUTER, not Mistral, and that swap is the point of this docstring.

    This test used to point at Mistral, which made it a timed bomb: every arm
    built moved it to the next provider, and the reason it gave for Mistral
    being out was itself wrong twice over. First it said Mistral and Gemini both
    take one model per JOB so extraction and voice "could never share a batch" —
    true about the providers, wrong about the chain, which never puts two models
    in one batch. Then it said no schema field had been verified against a
    Mistral batch, which was true until it was measured
    (docs/MISTRAL_GLOSSARY_BATCH_INVESTIGATION.md).

    OpenRouter is the right subject because it can never move: it exposes no
    batch API at all, so it is not a "not yet" that some later session
    graduates. Same for a custom endpoint (D-322).
    """
    assert not supports_schema_batch("openrouter")
    with pytest.raises(SchemaBatchUnsupported) as exc:
        submit_schema_batch("openrouter", [_req()], "k")
    assert "openrouter" in str(exc.value)
    assert "realtime" in str(exc.value).lower()
    # A refusal that names no alternative is a complaint; the caller shows this
    # string to a user who has to pick a different model.
    for name in ("Anthropic", "OpenAI", "Google", "Mistral"):
        assert name in str(exc.value)


def test_an_empty_batch_is_a_caller_bug():
    with pytest.raises(ValueError):
        submit_schema_batch("anthropic", [], "k")
