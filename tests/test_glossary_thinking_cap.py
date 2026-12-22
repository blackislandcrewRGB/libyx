"""The thinking cap on the glossary path.

D-166 capped Gemini's thinking on translate and polish because thinking bills as
OUTPUT and buys nothing on a transform task. The glossary was left out — not by
decision, but because `_translate_thinking_kwargs`'s own docstring asserted
"glossary doesn't route through `_acompletion_with_backoff`". That was false the
whole time: `glossary._call_json_schema` calls it directly.

MEASURED, `gemini-3.6-flash`, a 199-token prompt asking for five proper names,
three repeats: **851/917/816 completion tokens uncapped against 51/51/50
capped**. That model's output bills at five times flash-lite's rate, two of the
four Gemini entries in the extraction picker are affected, and the term pass
multiplies the call count by up to twelve.

The lever matters as much as the cap. Reusing translate's `reasoning_effort=
"low"` was tried first and measured WRONG — on Gemini 3 it is a floor, not a
ceiling, and it took the DEFAULT extraction model from 27/51/27 output tokens to
166/172. `"none"` is 16-18x down where thinking is on and exactly neutral where
it is not. Hence `_extraction_thinking_kwargs` rather than the translate one.

The carve-out matters as much as the cap. Pass 1b (voice & style) is a judgement
task, the same shape as the critic D-166 deliberately left uncapped, and nothing
has measured which way thinking moves it. It opts out rather than being capped on
the assumption that what is true for extraction is true for analysis.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

import app.glossary as G
from app.glossary import FastGlossary


def _response(payload: str):
    """Minimal litellm-shaped response carrying `payload` as the message."""
    class _Msg:
        content = payload
        tool_calls = None
    class _Choice:
        message = _Msg()
        finish_reason = "stop"
    class _Usage:
        prompt_tokens = 10
        completion_tokens = 10
        total_tokens = 20
    class _Resp:
        choices = [_Choice()]
        usage = _Usage()
    return _Resp()


async def _call(model: str, **kw):
    """Run one `_call_json_schema` and hand back the kwargs it sent the wire."""
    sent: dict = {}

    async def fake(**kwargs):
        sent.update(kwargs)
        return _response('{"names": [], "terms": []}')

    with patch("app.glossary._acompletion_with_backoff", new=AsyncMock(side_effect=fake)):
        await G._call_json_schema(
            model=model, system_prompt="s", user_content="u",
            schema=FastGlossary.model_json_schema(), schema_name="FastGlossary",
            max_tokens=100, caller="test", **kw,
        )
    return sent


@pytest.mark.asyncio
@pytest.mark.parametrize("model,expected", [
    ("gemini/gemini-3.6-flash", "none"),
    ("gemini/gemini-3.1-flash-lite", "none"),
    ("gemini/gemini-3.5-flash-lite", "none"),
    ("gemini/gemini-3.1-pro-preview", "none"),
    ("gemini/gemini-2.5-flash", "none"),
])
async def test_gemini_extraction_calls_are_capped(model, expected):
    sent = await _call(model)
    assert sent.get("reasoning_effort") == expected


@pytest.mark.asyncio
async def test_sonnet_5_gets_thinking_disabled():
    """Sonnet 5 defaults adaptive thinking ON — ~12× output on a transform task
    (D-179). The raw `thinking` field is the only working off-lever on the
    pinned litellm; `reasoning_effort` crashes there."""
    sent = await _call("claude-sonnet-5")
    assert sent.get("thinking") == {"type": "disabled"}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["claude-haiku-4-5-20251001", "gpt-5.4-mini",
                                   "mistral/mistral-small-latest",
                                   "custom/my-endpoint"])
async def test_models_with_no_cap_send_no_extra_parameter(model):
    """A cap is a parameter on the wire, and an unexpected parameter is how a
    custom endpoint 400s (D-257). Models with no cap must send nothing."""
    sent = await _call(model)
    assert "reasoning_effort" not in sent
    assert "thinking" not in sent


@pytest.mark.asyncio
async def test_pass_1b_opts_out():
    """The carve-out, asserted at the parameter rather than through the whole
    style pass: capping a judgement task is the blind change this repo has
    measured itself wrong on before."""
    sent = await _call("gemini/gemini-3.6-flash", cap_thinking=False)
    assert "reasoning_effort" not in sent


@pytest.mark.asyncio
async def test_pass_1b_on_deepseek_sends_no_level():
    """On direct DeepSeek the opt-out means NO level on the wire, so the call
    runs at DeepSeek's own default — thinking on, at High — whatever the job's
    reasoning setting says. The UI states exactly that under the voice model
    picker (`glossary.styleDeepseekThinking`, D-681). If this ever starts
    sending a level, that note is false and has to change with it."""
    from app.translator import set_deepseek_effort
    from app.translator import _deepseek_effort
    # `off` is the level that would be MOST wrong to see ignored silently — the
    # user asked for no thinking and still gets it on this pass.
    token = set_deepseek_effort("off")
    try:
        sent = await _call("deepseek/deepseek-v4-pro", cap_thinking=False)
    finally:
        _deepseek_effort.reset(token)
    assert "thinking" not in sent
    assert "thinking" not in (sent.get("extra_body") or {})
    assert "reasoning_effort" not in (sent.get("extra_body") or {})


def test_the_style_pass_actually_passes_the_opt_out():
    """And the carve-out has to be WIRED, not just available. Read from source
    because both style calls sit behind a retry ladder that a unit test would
    have to reproduce to reach the second one."""
    import inspect
    src = inspect.getsource(G.build_style_analysis_realtime)
    assert src.count("cap_thinking=False") == 2, (
        "both Pass 1b attempts (strict + permissive) must opt out"
    )


@pytest.mark.asyncio
async def test_the_extraction_cap_is_not_translate_s_cap():
    """The two helpers must stay separate. Merging them back would silently
    restore `low` on the glossary path — the setting measured to make the
    default Google extraction model 6x worse."""
    from app.translator import _extraction_thinking_kwargs, _translate_thinking_kwargs

    m = "gemini/gemini-3.1-flash-lite"
    assert _translate_thinking_kwargs(m) == {"reasoning_effort": "low"}
    assert _extraction_thinking_kwargs(m) == {"reasoning_effort": "none"}
