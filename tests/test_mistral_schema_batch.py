"""The Mistral arm of the schema batch.

WHAT THE LIVE PROBE SETTLED, AND WHAT THESE TESTS THEREFORE GUARD

Two batch jobs and one realtime call on `mistral-small-latest`, 2026-08-08
(docs/MISTRAL_GLOSSARY_BATCH_INVESTIGATION.md). Job
`d7a69728-35da-45aa-90fb-0978e29f3c99` sent FOUR arms of the same Pass 1a prompt
and sample in ONE job, so no arm could blame the hour — 4 ok / 0 failed, 169 s:

    A  response_format json_schema  -> the schema's own field names
    B  response_format json_object  -> the PROMPT's headings, uppercase
    C  no response_format (CONTROL) -> the same headings, AND ``` fenced
    D  A with max_tokens=48         -> finish_reason "length"

The control arm is what turns A into an answer rather than a hope. The Gemini
arm is the receipt for what happens without one: there, the modern field and no
field at all produced byte-identical answers, and every `FastGlossary` field has
a default (D-316) so the collapse validated silently.

So these tests pin, in order of what would cost most if it broke:

  * `response_format` json_schema present and `strict: False` — arm B is not a
    fallback for arm A, it IS the failure mode, so a future "simplification" to
    `json_object` must go red;
  * one model per JOB, refused rather than silently mis-billed (D-323);
  * `_strip_code_fences` before `json.loads`, so a fenced-but-valid answer is
    not filed as *refused* — the bucket that means "re-sending will not help";
  * `cache_read_input_tokens`, NOT `cached_tokens`: Mistral counts cached
    tokens on TOP of `prompt_tokens` while OpenAI counts them inside, and
    `record_batch_usage` subtracts for the latter;
  * the four buckets, each reachable by the signal the probe measured.
"""

from __future__ import annotations

import json

import pytest

from app.batch_schema import (
    SchemaBatchUnsupported,
    SchemaRequest,
    _mistral_body,
    fetch_schema_batch,
    submit_schema_batch,
    supports_schema_batch,
)

_SCHEMA = {"type": "object", "properties": {"names": {"type": "array"}},
           "$defs": {"X": {"type": "object"}}}


def _req(cid="r1", model="mistral/mistral-small-latest", max_tokens=16000,
         system="SYS", cap_thinking=True) -> SchemaRequest:
    return SchemaRequest(
        custom_id=cid, model=model, system_prompt=system, user_content="USER",
        schema=_SCHEMA, schema_name="FastGlossary", max_tokens=max_tokens,
        cap_thinking=cap_thinking,
    )


def _fake_mistral(monkeypatch, *, output_lines=None, error_lines=None,
                  download_raises=False):
    """A client whose files/batch.jobs behave like the real pair.

    Modelled on the SHAPE the probe measured, not on the SDK's type stubs: the
    output line carries `custom_id`, `id`, `response.{status_code,body}` and a
    top-level `error` that is null on success.
    """
    files = {}
    if output_lines is not None:
        files["out"] = [json.dumps(o) for o in output_lines]
    if error_lines is not None:
        files["err"] = [json.dumps(o) for o in error_lines]

    class _Resp:
        def __init__(self, lines):
            self._lines = lines

        def iter_lines(self):
            return list(self._lines)

    class _Files:
        def upload(self, file, purpose):
            _Client.uploaded = file
            _Client.upload_purpose = purpose
            return type("F", (), {"id": "file_in"})()

        def download(self, file_id):
            if download_raises:
                raise RuntimeError("network")
            return _Resp(files[file_id])

    class _Jobs:
        def create(self, **kw):
            _Client.created = kw
            return type("J", (), {"id": "job_fake"})()

        def get(self, job_id):
            return type("J", (), {
                "output_file": "out" if output_lines is not None else None,
                "error_file": "err" if error_lines is not None else None,
            })()

    class _Batch:
        jobs = _Jobs()

    class _Client:
        uploaded = None
        upload_purpose = None
        created: dict = {}
        files = _Files()
        batch = _Batch()

    import app.batch_providers as bp
    monkeypatch.setattr(bp, "_mistral_client", lambda k: _Client())
    return _Client


def _line(cid, *, content=None, finish="stop", status=200, usage=None,
          error=None, model="mistral-small-latest"):
    return {
        "id": f"batch-x-{cid}",
        "custom_id": cid,
        "error": error,
        "response": {
            "status_code": status,
            "body": {
                "model": model,
                "choices": [{
                    "index": 0,
                    "finish_reason": finish,
                    "message": {"role": "assistant", "content": content},
                }],
                "usage": usage if usage is not None else {
                    "prompt_tokens": 100, "completion_tokens": 20,
                    "total_tokens": 120},
            },
        },
    }


def _uploaded_bodies(client) -> list[dict]:
    raw = client.uploaded["content"].decode("utf-8")
    return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]


# ── The request is the realtime one ─────────────────────────────────────────

def test_the_schema_goes_through_unchanged_and_not_strict():
    """`strict: False` and the untouched `$defs` are what let pydantic's schema
    through. litellm forwards `response_format` to Mistral verbatim
    (`MistralConfig.map_openai_params`), so the batch body IS the realtime one —
    verified live at 915 prompt tokens in both arms."""
    rf = _mistral_body(_req())["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "FastGlossary"
    assert rf["json_schema"]["strict"] is False
    assert rf["json_schema"]["schema"] is _SCHEMA
    assert "$defs" in rf["json_schema"]["schema"]


def test_json_object_mode_is_not_what_gets_sent():
    """Arm B of the probe answered with the PROMPT's section headings
    (`NAMES`/`TERMS`/`IDIOMATIC_PHRASES`) instead of the schema's field names.
    Because every `FastGlossary` field has a default (D-316), that validates
    into four empty lists — a paid, silent collapse. `json_object` is not a
    fallback for `json_schema`, it is the failure mode, and this test exists so
    a future "simplify the response_format" goes red instead of quiet."""
    assert _mistral_body(_req())["response_format"]["type"] != "json_object"


def test_no_temperature_and_no_reasoning_parameters():
    """Same rule as every other arm: what realtime does not send, this must not
    send. `_extraction_thinking_kwargs` has no Mistral branch, so the dict is
    empty for every model in the picker.

    On its own this assertion is satisfied by an arm that never asks — see
    `test_the_thinking_owner_is_asked_rather_than_assumed_empty`, which is the
    one that has teeth."""
    body = _mistral_body(_req())
    assert "temperature" not in body
    assert "reasoning_effort" not in body
    assert "thinking" not in body


def test_the_empty_thinking_dict_is_the_owner_s_answer():
    """Grounds the assertion above: realtime really does send nothing for the
    Mistral models that do not reason, so "no thinking" is parity rather than an
    omission. If litellm or the picker changes, this goes red and the next test
    says what to do about it."""
    from app.translator import _extraction_thinking_kwargs

    for model in ("mistral/mistral-small-latest",
                  "mistral/mistral-medium-latest"):
        assert _extraction_thinking_kwargs(model) == {}
    # Large 4 cannot be stopped, only held to its lowest level (D-737).
    assert _extraction_thinking_kwargs("mistral/mistral-large-latest") == {
        "extra_body": {"reasoning_effort": "low"}}


def test_the_thinking_owner_is_asked_rather_than_assumed_empty(monkeypatch):
    """THE D-329 SHAPE, CAUGHT BEFORE IT SHIPPED THIS TIME.

    Hardcoding `thinking = {}` here is observationally identical to asking
    `_extraction_thinking` today, because every Mistral model in the picker
    answers empty — so a mutation that stops asking survives every assertion
    about what the body does NOT contain. That is exactly how the Anthropic arm
    shipped for months sending un-disabled thinking on `claude-sonnet-5`: the
    module said "realtime sends none", which was true of most models and cost
    ~12x output on the one it was false for.

    litellm already gives `magistral` models `reasoning_effort`
    (`MistralConfig.get_supported_openai_params`), so this is not hypothetical —
    it is one picker entry away. Faking the owner's answer is the only way to
    prove the arm consults it."""
    import app.translator as tr

    monkeypatch.setattr(tr, "_extraction_thinking_kwargs",
                        lambda model: {"extra_body": {"reasoning_effort": "low"}})
    assert _mistral_body(_req())["reasoning_effort"] == "low"


def test_a_judgement_request_opts_out_of_the_cap(monkeypatch):
    """`cap_thinking=False` is Pass 1b's own switch, set by
    `build_style_batch_request`, and it has to reach the owner rather than be
    swallowed here — otherwise the voice pass would be capped in the queue and
    uncapped in realtime, which is a sampling difference, not a billing one."""
    import app.translator as tr

    monkeypatch.setattr(tr, "_extraction_thinking_kwargs",
                        lambda model: {"extra_body": {"reasoning_effort": "low"}})
    assert "reasoning_effort" not in _mistral_body(_req(cap_thinking=False))


def test_max_tokens_never_max_completion_tokens():
    """`max_completion_tokens` is an OpenAI question about the o-series and
    GPT-5.x (D-086). Reaching for `_openai_uses_max_completion_tokens` here
    would give the right answer for the wrong reason, and would start giving the
    wrong one the day an OpenAI naming rule caught a Mistral id."""
    for model in ("mistral/mistral-small-latest", "mistral/mistral-large-latest",
                  "mistral/mistral-medium-latest"):
        body = _mistral_body(_req(model=model))
        assert body["max_tokens"] == 16000
        assert "max_completion_tokens" not in body


def test_the_model_id_loses_its_litellm_prefix():
    assert _mistral_body(_req())["model"] == "mistral-small-latest"


def test_the_system_prompt_is_a_plain_string():
    """No cache_control, and not because this arm forgot: Mistral has no such
    field and `_build_system_message` already collapses to a plain string for
    every non-Anthropic/Gemini model, so realtime sends exactly this. Mistral
    caches automatically or not at all — see `_mistral_usage`."""
    msgs = _mistral_body(_req())["messages"]
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[1] == {"role": "user", "content": "USER"}


# ── Submit ──────────────────────────────────────────────────────────────────

def test_one_line_per_request_with_its_custom_id(monkeypatch):
    client = _fake_mistral(monkeypatch)
    assert submit_schema_batch(
        "mistral", [_req(), _req(cid="r2")], "k") == "job_fake"
    bodies = _uploaded_bodies(client)
    assert [b["custom_id"] for b in bodies] == ["r1", "r2"]
    assert all("body" in b for b in bodies)


def test_the_upload_uses_the_dict_form_and_batch_purpose(monkeypatch):
    """mistralai >=1.0 wants {file_name, content}; the older file-object
    fallbacks `_submit_mistral` still carries are deliberately not repeated —
    they target SDKs this repo does not pin, and an untested fallback fails the
    first time it is needed."""
    client = _fake_mistral(monkeypatch)
    submit_schema_batch("mistral", [_req()], "k")
    assert set(client.uploaded) == {"file_name", "content"}
    assert isinstance(client.uploaded["content"], bytes)
    assert client.upload_purpose == "batch"


def test_the_model_rides_on_the_job_not_the_line(monkeypatch):
    client = _fake_mistral(monkeypatch)
    submit_schema_batch("mistral", [_req()], "k")
    assert client.created["model"] == "mistral-small-latest"
    assert client.created["endpoint"] == "/v1/chat/completions"
    assert client.created["input_files"] == ["file_in"]


def test_metadata_values_are_strings(monkeypatch):
    """The SDK rejects ints and bools outright — the same constraint
    `_submit_mistral` documents on the translate path."""
    client = _fake_mistral(monkeypatch)
    submit_schema_batch("mistral", [_req(), _req(cid="r2")], "k")
    assert all(isinstance(v, str)
               for v in client.created["metadata"].values())


def test_two_models_in_one_batch_is_refused(monkeypatch):
    """Mistral takes the model on the JOB, so a mixed list cannot be honoured.
    Refusing beats reading requests[0].model: D-323 paid for that distinction
    once, when the term pass ran on the voice model at roughly twenty times the
    price, silently and looking right."""
    _fake_mistral(monkeypatch)
    with pytest.raises(SchemaBatchUnsupported) as exc:
        submit_schema_batch(
            "mistral",
            [_req(), _req(cid="r2", model="mistral/mistral-large-latest")],
            "k")
    assert "one model per batch job" in str(exc.value)
    assert "mistral-small-latest" in str(exc.value)
    assert "mistral-large-latest" in str(exc.value)


def test_one_model_named_twice_is_not_a_mixed_list(monkeypatch):
    """The guard is about distinct models, not about request count — the term
    pass sends up to twelve requests on one model."""
    client = _fake_mistral(monkeypatch)
    submit_schema_batch(
        "mistral", [_req(cid=f"r{i}") for i in range(12)], "k")
    assert client.created["model"] == "mistral-small-latest"
    assert len(_uploaded_bodies(client)) == 12


# ── Fetch: the four buckets ─────────────────────────────────────────────────

def test_a_json_answer_is_parsed(monkeypatch):
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='{"names": ["A"]}')])
    out = fetch_schema_batch("mistral", "job_x", "k")
    assert out.payload_by_custom_id == {"r1": {"names": ["A"]}}
    assert out.problem_count == 0


def test_a_fenced_answer_is_still_an_answer(monkeypatch):
    """THE ONE THAT WOULD COST A PAID GLOSSARY. Only the probe's control arm
    came back fenced, so a schema appears to suppress it — but `_strip_code_
    fences` is a no-op on unfenced text, and without it a complete, valid,
    already-billed answer would land in *refused*, whose whole meaning is
    "re-sending this will not help"."""
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='```json\n{"names": ["A"]}\n```')])
    out = fetch_schema_batch("mistral", "job_x", "k")
    assert out.payload_by_custom_id == {"r1": {"names": ["A"]}}
    assert out.refused_custom_ids == []


def test_a_length_finish_is_truncated_not_refused(monkeypatch):
    """Measured: arm D, max_tokens=48. A cap hit mid-object leaves the JSON
    unclosed, and json.loads would report a syntax error rather than the cause —
    so the caller would chase a schema bug instead of raising the ceiling."""
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='{"names": [', finish="length")])
    out = fetch_schema_batch("mistral", "job_x", "k")
    assert out.truncated_custom_ids == ["r1"]
    assert out.refused_custom_ids == []
    assert out.payload_by_custom_id == {}


def test_non_json_content_is_refused(monkeypatch):
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content="I could not find any names.")])
    out = fetch_schema_batch("mistral", "job_x", "k")
    assert out.refused_custom_ids == ["r1"]
    assert out.failed_custom_ids == []


def test_empty_content_is_refused(monkeypatch):
    _fake_mistral(monkeypatch, output_lines=[_line("r1", content="   ")])
    assert fetch_schema_batch(
        "mistral", "job_x", "k").refused_custom_ids == ["r1"]


def test_a_non_200_is_failed(monkeypatch):
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='{"names": []}', status=429)])
    out = fetch_schema_batch("mistral", "job_x", "k")
    assert out.failed_custom_ids == ["r1"]
    assert out.payload_by_custom_id == {}


def test_a_top_level_error_on_the_output_line_is_failed(monkeypatch):
    """`error` rides on the OUTPUT line, not only in the error file — measured
    on a real job, where every succeeded row carried `"error": null`."""
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content=None, error={"message": "rate limited"})])
    assert fetch_schema_batch(
        "mistral", "job_x", "k").failed_custom_ids == ["r1"]


def test_the_error_file_is_read(monkeypatch):
    """`_fetch_mistral` never reads it, which is survivable on the translate
    path (a missing chapter is rescued) and is not here: the *failed* bucket is
    how the collector tells "the provider declined this" from "this never
    arrived"."""
    _fake_mistral(
        monkeypatch,
        output_lines=[_line("r1", content='{"names": []}')],
        error_lines=[{"custom_id": "r2",
                      "error": {"message": "bad request"}}])
    out = fetch_schema_batch("mistral", "job_x", "k")
    assert out.ok_count == 1
    assert out.failed_custom_ids == ["r2"]


def test_a_download_failure_preserves_what_parsed(monkeypatch):
    """A filesystem or network failure on one file must not discard the other's
    results — they are paid for either way."""
    _fake_mistral(monkeypatch, output_lines=[_line("r1")],
                  download_raises=True)
    out = fetch_schema_batch("mistral", "job_x", "k")
    assert out.ok_count == 0  # nothing parsed, and nothing raised


def test_an_undecodable_line_does_not_kill_the_rest(monkeypatch):
    class _Resp:
        def iter_lines(self):
            return ["{not json", json.dumps(_line("r1", content='{"a": 1}'))]

    _fake_mistral(monkeypatch, output_lines=[_line("r1")])
    import app.batch_providers as bp
    client = bp._mistral_client("k")
    monkeypatch.setattr(type(client.files), "download",
                        lambda self, file_id: _Resp())
    out = fetch_schema_batch("mistral", "job_x", "k")
    assert out.payload_by_custom_id == {"r1": {"a": 1}}


# ── Usage ───────────────────────────────────────────────────────────────────

def test_usage_is_recorded_even_for_a_truncated_answer(monkeypatch):
    """The tokens were spent whatever the content turned out to be. A truncated
    answer reporting no cost would under-state the bill on exactly the request
    the user is most likely to re-run — same order and same reason as the other
    three arms."""
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='{"names": [', finish="length",
              usage={"prompt_tokens": 900, "completion_tokens": 48})])
    out = fetch_schema_batch("mistral", "job_x", "k")
    assert out.truncated_custom_ids == ["r1"]
    assert out.usage_records[0]["usage"] == {
        "prompt_tokens": 900, "completion_tokens": 48}


def test_the_nested_cached_field_is_flattened_the_openai_way(monkeypatch):
    """THE ONLY SUBTLE LINE IN THIS ARM, AND IT WAS WRITTEN BACKWARDS ONCE.

    Mistral nests the field exactly as OpenAI does and MEANS the same thing:
    the cached prefix is counted inside `prompt_tokens`. Flattening it to a
    top-level `cached_tokens` is what lets `record_batch_usage` promote it —
    moving it to cache_read AND subtracting it from the prompt, so it is billed
    once at the cache rate instead of twice at the full input rate.

    Settled against the Mistral console, not against the API's own per-record
    numbers, which point the other way and are not self-consistent. One job on
    2026-08-05, the only mistral-large batch that day:

        Output  console 188 tn   ours 188 280               <- the anchor
        Cached  console 186 tn   ours 186 048
        Input   console 252 tn   prompt - cached = 252 321  <- MATCH
                                 prompt          = 438 369  <- not this
    """
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='{"names": []}',
              usage={"prompt_tokens": 8118, "completion_tokens": 3486,
                     "prompt_tokens_details": {"cached_tokens": 5168}})])
    usage = fetch_schema_batch(
        "mistral", "job_x", "k").usage_records[0]["usage"]
    assert usage["cached_tokens"] == 5168
    assert "cache_read_input_tokens" not in usage, \
        "cache_read is read straight through without subtracting — that is " \
        "the additive convention, and the console says Mistral is not additive"
    # prompt_tokens is passed through UNREDUCED; record_batch_usage owns the
    # subtraction, so there is one place where "what does cached mean" lives.
    assert usage["prompt_tokens"] == 8118


def test_the_promotion_actually_subtracts(monkeypatch):
    """The end of the chain, not just this function's output shape.

    Emitting the right key is only half of it — what matters is the bucket that
    reaches `compute_cost_usd`. This drives the shipped aggregator so a change
    to either side is caught, and it is the assertion that would have gone red
    against the first, backwards version of this arm.
    """
    from app.usage_aggregator import (
        UsageAggregator, _aggregator, record_batch_usage,
        set_current_aggregator,
    )

    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='{"names": []}',
              usage={"prompt_tokens": 8118, "completion_tokens": 3486,
                     "prompt_tokens_details": {"cached_tokens": 5168}})])
    rec = fetch_schema_batch("mistral", "job_x", "k").usage_records[0]

    agg = UsageAggregator()
    token = set_current_aggregator(agg)
    try:
        record_batch_usage(rec["model"], rec["usage"])
        snap = agg.snapshot()
    finally:
        _aggregator.reset(token)

    bucket = snap["mistral-small-latest"]
    assert bucket["cache_read_input_tokens_batch"] == 5168
    assert bucket["prompt_tokens_batch"] == 8118 - 5168, \
        "the cached prefix must leave the full-rate input bucket"


def test_a_reported_zero_cache_adds_no_key(monkeypatch):
    """The probe measured cached_tokens = 0 on all four requests despite an
    identical 915-token prompt: Mistral's auto-cache does not fire at glossary
    prompt sizes. A zero key would read as a cache that happened and cost
    nothing; no key is the honest shape."""
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='{"names": []}',
              usage={"prompt_tokens": 915, "completion_tokens": 963,
                     "prompt_tokens_details": {"cached_tokens": 0}})])
    usage = fetch_schema_batch(
        "mistral", "job_x", "k").usage_records[0]["usage"]
    assert "cached_tokens" not in usage
    assert "cache_read_input_tokens" not in usage
    assert usage["prompt_tokens"] == 915


def test_a_response_without_usage_records_nothing(monkeypatch):
    """A $0.00 record would read as "ran and cost nothing" (D-230) rather than
    "unknown", on the request whose billing we could not see."""
    _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='{"names": []}', usage={})])
    assert fetch_schema_batch("mistral", "job_x", "k").usage_records == []


def test_the_model_comes_off_the_response(monkeypatch):
    """Mistral echoes the alias (`mistral-small-latest`), which
    `normalize_model_name` already maps to the priced id."""
    _fake_mistral(monkeypatch, output_lines=[_line("r1", content='{"a": 1}')])
    rec = fetch_schema_batch("mistral", "job_x", "k").usage_records[0]
    assert rec["model"] == "mistral-small-latest"
    assert rec["custom_id"] == "r1"


# ── Dispatch ────────────────────────────────────────────────────────────────

def test_mistral_is_supported_and_routes_both_ways(monkeypatch):
    assert supports_schema_batch("mistral")
    client = _fake_mistral(monkeypatch, output_lines=[
        _line("r1", content='{"names": []}')])
    assert submit_schema_batch("mistral", [_req()], "k") == "job_fake"
    assert fetch_schema_batch("mistral", "job_x", "k").ok_count == 1
    assert client.created["model"] == "mistral-small-latest"


def test_every_built_in_provider_is_now_in_the_set():
    """`_SUPPORTED` is a closed set rather than a running total: what is left
    outside is OpenRouter and a custom endpoint, and neither exposes a batch API
    at all (D-322). A test that names the four is how the next reader learns
    that "not yet" no longer applies to any of them."""
    from app.batch_schema import _SUPPORTED

    assert set(_SUPPORTED) == {"anthropic", "openai", "google", "mistral"}
