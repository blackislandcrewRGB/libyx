"""D-732: Claude models that refuse a forced tool get the schema natively.

Sonnet 5.5, Opus 5.6 and Sonnet 5.6 answer a forced `tool_choice` with a 400,
so every glossary call on them died. Measured live 2026-12-22.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import app.glossary as g
from app import translator as T
from app.anthropic_schema import output_format, refuses_forced_tool
from app.batch_schema import SchemaRequest, _anthropic_params, _json_text

NATIVE = ("claude-sonnet-5-5", "claude-opus-5-6", "claude-sonnet-5-6")
FORCED = ("claude-haiku-5-5", "claude-opus-5", "claude-sonnet-4-6")


def _wire(monkeypatch, model: str, **extra) -> dict:
    sent: list[dict] = []

    async def fake(_litellm, kwargs, _model, *, expects_json):
        sent.append(kwargs)
        assert expects_json
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop",
                                     message=SimpleNamespace(content="{}"))],
            usage=None, model=model)

    monkeypatch.setattr(T, "_complete_maybe_streamed", fake)
    asyncio.run(T._acompletion_with_backoff(
        _caller="t", model=model, max_tokens=100,
        messages=[{"role": "user", "content": "x"}],
        response_format={"type": "json_schema", "json_schema": {
            "name": "S", "schema": g.FastGlossary.model_json_schema(), "strict": False}},
        **extra))
    return sent[0]


@pytest.mark.parametrize("model", NATIVE)
def test_realtime_sends_the_native_format(monkeypatch, model: str) -> None:
    kw = _wire(monkeypatch, model, **T._extraction_thinking_kwargs(model))
    assert "response_format" not in kw
    assert kw["output_config"]["format"]["type"] == "json_schema"
    # The effort level shares the field and must survive the merge.
    assert kw["output_config"].get("effort") == (None if model.endswith("5-5") else "low")


@pytest.mark.parametrize("model", FORCED + ("custom/claude-sonnet-5-5",))
def test_every_other_model_is_left_alone(monkeypatch, model: str) -> None:
    assert not refuses_forced_tool(model)
    if model.startswith("custom/"):
        return
    kw = _wire(monkeypatch, model)
    assert "response_format" in kw and "output_config" not in kw


@pytest.mark.parametrize("model", NATIVE)
def test_the_pinned_litellm_forwards_it(model: str) -> None:
    """The real mapper: no tool is invented, and the field reaches the body."""
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from litellm.utils import get_optional_params

    T.ensure_model_costs_registered()
    cfg = {**T._extraction_thinking_kwargs(model).get("output_config", {}),
           "format": output_format(g.FastGlossary.model_json_schema())}
    opt = get_optional_params(model=model, custom_llm_provider="anthropic",
                              max_tokens=100, output_config=cfg)
    body = AnthropicConfig().transform_request(
        model=model, messages=[{"role": "user", "content": "x"}],
        optional_params=opt, litellm_params={}, headers={})
    assert body["output_config"] == cfg
    assert "tool_choice" not in body and "tools" not in body


def _req(model: str, cap: bool = True) -> SchemaRequest:
    return SchemaRequest(custom_id="a", model=model, system_prompt="s", user_content="u",
                         schema=g.FastGlossary.model_json_schema(), schema_name="S",
                         max_tokens=100, cap_thinking=cap)


@pytest.mark.parametrize("model", NATIVE)
@pytest.mark.parametrize("cap", [True, False])
def test_batch_sends_the_same_thing(model: str, cap: bool) -> None:
    p = _anthropic_params(_req(model, cap), cache_system=False)
    assert "tools" not in p and "tool_choice" not in p
    assert p["output_config"]["format"] == output_format(g.FastGlossary.model_json_schema())
    assert ("effort" in p["output_config"]) == (cap and not model.endswith("5-5"))


def test_batch_reads_the_answer_from_the_text_block() -> None:
    def msg(t):
        return SimpleNamespace(content=[SimpleNamespace(type="thinking", text=None),
                                        SimpleNamespace(type="text", text=t)])
    assert _json_text(msg(json.dumps({"names": ["A"]}))) == {"names": ["A"]}
    assert _json_text(msg("I cannot")) is None
    assert _json_text(msg("[1]")) is None


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


@pytest.mark.parametrize("cls", [g.FastGlossary, g.StyleAnalysis, g.StyleAnalysisPermissive, g.Glossary])
def test_every_glossary_schema_is_closed_and_keeps_its_fields(cls) -> None:
    out = output_format(cls.model_json_schema())["schema"]
    objects = [n for n in _walk(out) if n.get("type") == "object"]
    assert objects and all(n["additionalProperties"] is False for n in objects)
    missing = set(cls.model_fields) - set(out["properties"])
    # Bookkeeping Libyx stamps itself; no model is asked for it.
    assert missing == ({"extracted_by", "user_authored"} if cls is g.Glossary else set())


def test_a_required_free_form_map_is_refused_loudly() -> None:
    with pytest.raises(ValueError, match="free-form map"):
        output_format({"type": "object", "required": ["m"], "properties": {
            "m": {"type": "object", "additionalProperties": {"type": "string"}}}})


# ── Claude 5.6: Off is an effort level ────────────────────────────────────
@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_56_off_is_effort_low_in_every_pass(monkeypatch, model: str) -> None:
    from app import paragraph_actions as pa
    low = {"output_config": {"effort": "low"}}
    assert T._translate_thinking_kwargs(model) == low
    assert T._extraction_thinking_kwargs(model) == low
    assert T._anthropic_rejects_temperature(model)
    seen: dict = {}

    async def fake(**kw):
        seen.update(kw)

    monkeypatch.setattr(T, "_acompletion_with_backoff", fake)
    fn = next(f for n, f in vars(pa).items() if asyncio.iscoroutinefunction(f)
              and "thinking" in f.__code__.co_varnames[:f.__code__.co_argcount + f.__code__.co_kwonlyargcount])
    asyncio.run(fn(model=model, messages=[], max_tokens=10, caller="t", thinking="none"))
    assert seen["output_config"] == {"effort": "low"}
    assert "thinking" not in seen and "extra_body" not in seen
