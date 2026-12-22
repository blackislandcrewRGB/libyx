"""The OpenAI arm of the schema batch.

WHY IT LOOKS NOTHING LIKE THE ANTHROPIC ONE

Anthropic has no schema field, so that arm translates the schema into a forced
tool call by hand and reads the answer out of `tool_use` blocks. Both of its real
defects came from that indirection — an answer split across four blocks, and an
answer wrapped in a key called `parameter`, each of which silently discarded a
paid result.

OpenAI takes the schema directly, in the same `response_format` dict the realtime
path already sends. So there is no translation to get wrong, and these tests are
about the things that ARE easy to get wrong here instead:

  * copying `reasoning_effort` from the translate submitter, which would make
    the batch and realtime answers come from different sampling;
  * sending `max_tokens` to a model that demands `max_completion_tokens`, which
    is an HTTP 400 (D-086);
  * dropping `strict: False`, under which OpenAI rejects pydantic's schema
    outright for lacking `additionalProperties: false`;
  * losing a paid answer to the wrong bucket — a refusal is not a parse failure,
    and a truncation is not a refusal.
"""

from __future__ import annotations

import json

import pytest

from app.batch_schema import (
    SchemaRequest,
    _openai_body,
    fetch_schema_batch,
    submit_schema_batch,
    supports_schema_batch,
)

_SCHEMA = {"type": "object", "properties": {"names": {"type": "array"}},
           "$defs": {"X": {"type": "object"}}}


def _req(cid="r1", model="gpt-4.1-mini", max_tokens=16000) -> SchemaRequest:
    return SchemaRequest(
        custom_id=cid, model=model, system_prompt="SYS", user_content="USER",
        schema=_SCHEMA, schema_name="FastGlossary", max_tokens=max_tokens,
    )


def _fake_openai(monkeypatch, *, output_lines=None, error_lines=None):
    """A client whose files/batches behave like the real pair."""
    files = {}
    if output_lines is not None:
        files["out"] = "\n".join(json.dumps(o) for o in output_lines).encode()
    if error_lines is not None:
        files["err"] = "\n".join(json.dumps(o) for o in error_lines).encode()

    class _Files:
        def create(self, file, purpose):
            _Client.uploaded = file.read()
            return type("F", (), {"id": "file_in"})()

        def content(self, fid):
            return type("C", (), {"content": files[fid]})()

    class _Batches:
        def create(self, **kw):
            _Client.created = kw
            return type("B", (), {"id": "batch_fake"})()

        def retrieve(self, _id):
            return type("B", (), {
                "output_file_id": "out" if output_lines is not None else None,
                "error_file_id": "err" if error_lines is not None else None,
            })()

    class _Client:
        uploaded = b""
        created: dict = {}
        files = _Files()
        batches = _Batches()

    import app.batch_providers as bp
    monkeypatch.setattr(bp, "_openai_client", lambda k: _Client())
    return _Client


def _line(cid, *, content=None, finish="stop", status=200, refusal=None,
          usage=None):
    return {
        "custom_id": cid,
        "response": {
            "status_code": status,
            "body": {
                "model": "gpt-4.1-mini",
                "choices": [{
                    "finish_reason": finish,
                    "message": {"content": content, "refusal": refusal},
                }],
                "usage": usage or {"prompt_tokens": 100,
                                   "completion_tokens": 20},
            },
        },
    }


# ── The request is the realtime one ─────────────────────────────────────────

def test_the_schema_goes_through_unchanged_and_not_strict():
    """`strict: False` is what lets pydantic's `$defs`/`$ref` schema through.
    Under strict, OpenAI demands `additionalProperties: false` on every object
    and every property in `required` — which `model_json_schema()` does not
    produce, so the identical schema would be rejected outright."""
    rf = _openai_body(_req())["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is False
    assert rf["json_schema"]["name"] == "FastGlossary"
    assert rf["json_schema"]["schema"] is _SCHEMA, \
        "the schema must go on the wire unmodified — realtime sends this object"


def test_no_sampling_parameters_are_added():
    """The trap this arm was written around. `_submit_openai` (translate) sets
    `reasoning_effort`, but `_extraction_thinking_kwargs` returns {} for every
    OpenAI model — so the realtime extraction call sends none. Adding one here
    would make the two arms answer from different sampling, which is the single
    difference this whole feature must not have."""
    body = _openai_body(_req(model="gpt-5.2"))
    for forbidden in ("reasoning_effort", "temperature", "thinking",
                      "top_p", "seed"):
        assert forbidden not in body, \
            f"{forbidden} is sent in batch but not in realtime"


@pytest.mark.parametrize("model,key", [
    ("gpt-4.1-mini", "max_tokens"),
    ("gpt-4.1", "max_tokens"),
    ("gpt-5.2", "max_completion_tokens"),
    ("o3", "max_completion_tokens"),
])
def test_the_token_cap_uses_the_field_the_model_accepts(model, key):
    """Sending `max_tokens` to GPT-5.x is an HTTP 400 (D-086), and the whole
    batch is rejected — not one request. One owner for the question, already
    shared with the translate submitter."""
    body = _openai_body(_req(model=model))
    assert key in body
    assert body[key] == 16000
    other = ("max_completion_tokens" if key == "max_tokens" else "max_tokens")
    assert other not in body


def test_the_prompt_is_split_into_system_and_user_exactly_as_realtime_does():
    body = _openai_body(_req())
    assert body["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER"},
    ]


def test_submit_uploads_jsonl_and_creates_a_batch(monkeypatch):
    client = _fake_openai(monkeypatch, output_lines=[])
    assert submit_schema_batch("openai", [_req(), _req(cid="r2")], "k") \
        == "batch_fake"
    lines = [json.loads(x) for x in client.uploaded.decode().splitlines()]
    assert [l["custom_id"] for l in lines] == ["r1", "r2"]
    assert all(l["url"] == "/v1/chat/completions" for l in lines)
    assert all(l["method"] == "POST" for l in lines)
    assert client.created["endpoint"] == "/v1/chat/completions"
    assert client.created["completion_window"] == "24h"


def test_openai_is_integrated():
    assert supports_schema_batch("openai")


# ── The answer lands in the right bucket ────────────────────────────────────

def test_a_good_answer_is_parsed_from_the_content_string(monkeypatch):
    """OpenAI returns the object as a JSON STRING in `message.content` — the one
    shape difference from Anthropic, whose tool input is already a dict."""
    _fake_openai(monkeypatch, output_lines=[
        _line("r1", content='{"names": ["Vergil"], "terms": []}'),
    ])
    out = fetch_schema_batch("openai", "batch_fake", "k")
    assert out.payload_by_custom_id["r1"] == {"names": ["Vergil"], "terms": []}
    assert not out.problem_count


def test_usage_is_recorded_even_for_an_answer_that_is_thrown_away(monkeypatch):
    """The tokens were spent whatever the content turned out to be. An answer
    that quietly reported no cost would under-state the bill on exactly the
    requests the user is most likely to re-run."""
    _fake_openai(monkeypatch, output_lines=[
        _line("r1", content="not json at all"),
        _line("r2", content=None, finish="length"),
    ])
    out = fetch_schema_batch("openai", "batch_fake", "k")
    assert {r["custom_id"] for r in out.usage_records} == {"r1", "r2"}
    assert out.usage_records[0]["usage"]["prompt_tokens"] == 100


def test_truncation_is_its_own_bucket(monkeypatch):
    """A cap hit mid-object leaves invalid JSON, and pydantic would report it as
    a confusing "field required" rather than the true cause. The collector needs
    to know to re-send with more room."""
    _fake_openai(monkeypatch, output_lines=[
        _line("r1", content='{"names": [', finish="length"),
    ])
    out = fetch_schema_batch("openai", "batch_fake", "k")
    assert out.truncated_custom_ids == ["r1"]
    assert "r1" not in out.payload_by_custom_id


def test_an_explicit_refusal_wins_over_any_content_beside_it(monkeypatch):
    """`refusal` has no Anthropic counterpart — structured outputs let the model
    decline in a dedicated field rather than by answering in prose.

    The content is deliberately VALID JSON here, and that is the whole test. A
    refusal with an empty content lands in the refused bucket whether or not the
    field is read — the first version of this test proved nothing, and a
    mutation that ignored `refusal` sailed through it. What the field actually
    buys is this case: an empty-but-well-formed object filed as a real glossary,
    silently, because every `FastGlossary` field has a default (D-316) and the
    wrapper would validate."""
    _fake_openai(monkeypatch, output_lines=[
        _line("r1", content='{"names": [], "terms": []}',
              refusal="I can't help with that."),
    ])
    out = fetch_schema_batch("openai", "batch_fake", "k")
    assert out.refused_custom_ids == ["r1"]
    assert "r1" not in out.payload_by_custom_id, \
        "a refusal was filed as a glossary because its content parsed"
    assert not out.failed_custom_ids


def test_non_json_content_is_refused_not_failed(monkeypatch):
    """It answered — in prose. A prompt or schema problem, not a transport one."""
    _fake_openai(monkeypatch, output_lines=[
        _line("r1", content="Here is the glossary you asked for:"),
    ])
    out = fetch_schema_batch("openai", "batch_fake", "k")
    assert out.refused_custom_ids == ["r1"]


def test_a_non_200_line_is_failed(monkeypatch):
    _fake_openai(monkeypatch, output_lines=[
        _line("r1", content="{}", status=500),
    ])
    out = fetch_schema_batch("openai", "batch_fake", "k")
    assert out.failed_custom_ids == ["r1"]


def test_the_error_file_is_read_too(monkeypatch):
    """Per-request validation errors land in a SEPARATE file, not in the output
    one. Reading only the output file would report those requests as missing
    rather than failed — and missing is the one bucket that carries no reason."""
    _fake_openai(
        monkeypatch,
        output_lines=[_line("r1", content='{"names": []}')],
        error_lines=[{"custom_id": "r2",
                      "error": {"code": "invalid_request",
                                "message": "unsupported parameter"}}],
    )
    out = fetch_schema_batch("openai", "batch_fake", "k")
    assert out.ok_count == 1
    assert out.failed_custom_ids == ["r2"]


def test_a_download_failure_preserves_what_already_parsed(monkeypatch):
    """The Anthropic arm wraps its result stream in `_iter_preserving_partial`
    for this. Here the equivalent is per-file: a transient failure on the error
    file must not discard the output file's results, which are paid for."""
    client = _fake_openai(monkeypatch,
                          output_lines=[_line("r1", content='{"names": []}')],
                          error_lines=[])

    real_content = client.files.content

    def _boom(fid):
        if fid == "err":
            raise RuntimeError("connection reset")
        return real_content(fid)

    client.files.content = _boom
    out = fetch_schema_batch("openai", "batch_fake", "k")
    assert out.ok_count == 1, "a failed error-file download discarded paid results"
