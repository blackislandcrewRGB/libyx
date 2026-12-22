"""DeepSeek reasoning reaches the GLOSSARY path, and brings a ceiling with it.

Extraction used to disable DeepSeek's thinking outright, ignoring the user's
Off/Low/High/Max choice. That was the response to a production failure on
2026-08-11 in which two stages of the chain returned no JSON at all — but every
one of those stages died at exactly its `max_tokens` cap (8 000 and 16 000),
and the one stage with room (26 400) survived. The failure was a ceiling
failure; removing the thinking treated the symptom.

Two things therefore ship together and must never be separated:
  * extraction honours the job's DeepSeek level (`off` still means off), and
  * direct DeepSeek gets a 64 000-token extraction ceiling.

Honouring the level against the old 16 000 cap IS the 2026-08-11 configuration,
so `test_raise_and_reasoning_ship_together` fails loudly if a later change puts
the level back without the room.

The ceiling is raised regardless of the level, unlike the translate side: the
truncation that prompted it was measured with thinking OFF — `run_term_pass`
produced 16 001 tokens against a 16 000 cap on 2026-08-13 and lost slice 3 of 4,
and `classify_candidates` hit its 8 000 twice the same day. Those answers were
pure JSON with no reasoning competing for the budget.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

import app.glossary as G
from app.glossary import FastGlossary
from app.translator import (
    _DEEPSEEK_EXTRACTION_OUTPUT_TOKENS,
    _deepseek_effort,
    _extraction_max_tokens,
    _extraction_thinking_kwargs,
)

DIRECT = "deepseek/deepseek-v4-pro"
BARE = "deepseek-v4-pro"          # DeepSeek echoes the bare id on responses
ROUTED = "openrouter/deepseek/deepseek-v4-pro"


def _response(payload: str):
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


async def _call(model: str, max_tokens: int = 16000, **kw) -> dict:
    """Run one `_call_json_schema` and hand back the kwargs it put on the wire."""
    sent: dict = {}

    async def fake(**kwargs):
        sent.update(kwargs)
        return _response('{"names": [], "terms": []}')

    with patch("app.glossary._acompletion_with_backoff", new=AsyncMock(side_effect=fake)):
        await G._call_json_schema(
            model=model, system_prompt="s", user_content="u",
            schema=FastGlossary.model_json_schema(), schema_name="FastGlossary",
            max_tokens=max_tokens, caller="test", **kw,
        )
    return sent


# ── the ceiling ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("model", [DIRECT, BARE])
@pytest.mark.parametrize("default", [8000, 16000, 24000, 32000])
def test_direct_deepseek_is_raised_from_every_pass_constant(model, default):
    assert _extraction_max_tokens(model, default) == _DEEPSEEK_EXTRACTION_OUTPUT_TOKENS


@pytest.mark.parametrize("model", [
    ROUTED,                       # someone else's ceiling; a reject is a dead job
    "claude-haiku-4-5-20251001",
    "gemini/gemini-2.5-flash",
    "gpt-5.4-mini",
    "mistral/mistral-large-latest",
    "custom/local-thing",
])
def test_every_other_model_keeps_its_pass_constant(model):
    for default in (8000, 16000, 24000, 32000):
        assert _extraction_max_tokens(model, default) == default


def test_a_larger_default_is_never_lowered():
    """The helper is a floor for DeepSeek, not an assignment — a pass that
    already asks for more must keep it."""
    assert _extraction_max_tokens(DIRECT, 128000) == 128000


@pytest.mark.asyncio
async def test_realtime_extraction_call_sends_the_raised_ceiling():
    sent = await _call(DIRECT, max_tokens=16000)
    assert sent["max_tokens"] == _DEEPSEEK_EXTRACTION_OUTPUT_TOKENS


@pytest.mark.asyncio
async def test_a_custom_endpoint_clamp_still_has_the_last_word():
    """An unknown local server is the one case that cannot absorb a 64 000-token
    request, so its tuning must win over the raise."""
    class _Tuning:
        max_output_tokens = 8000

    with patch("app.glossary.tuning_for", return_value=_Tuning()):
        sent = await _call(DIRECT, max_tokens=16000)
    assert sent["max_tokens"] == 8000


# ── the reasoning level ───────────────────────────────────────────────────

@pytest.mark.parametrize("level,expected", [
    ("off", {"thinking": {"type": "disabled"}}),
    ("low", {"thinking": {"type": "enabled"}, "reasoning_effort": "low"}),
    ("high", {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}),
    ("max", {"thinking": {"type": "enabled"}, "reasoning_effort": "max"}),
])
def test_extraction_honours_the_jobs_level(level, expected):
    token = _deepseek_effort.set(level)
    try:
        assert _extraction_thinking_kwargs(DIRECT) == {"extra_body": expected}
    finally:
        _deepseek_effort.reset(token)


def test_off_still_means_off():
    """The measured-safe configuration stays one click away."""
    token = _deepseek_effort.set("off")
    try:
        body = _extraction_thinking_kwargs(DIRECT)["extra_body"]
        assert body == {"thinking": {"type": "disabled"}}
        assert "reasoning_effort" not in body
    finally:
        _deepseek_effort.reset(token)


@pytest.mark.asyncio
async def test_the_level_reaches_the_wire():
    token = _deepseek_effort.set("high")
    try:
        sent = await _call(DIRECT)
    finally:
        _deepseek_effort.reset(token)
    assert sent["extra_body"]["thinking"] == {"type": "enabled"}
    assert sent["extra_body"]["reasoning_effort"] == "high"


def test_a_routed_deepseek_is_left_alone_entirely():
    """OpenRouter's DeepSeek gets neither the level nor the ceiling — its limits
    are the host's, and both halves are scoped to the direct provider."""
    token = _deepseek_effort.set("max")
    try:
        assert _extraction_thinking_kwargs(ROUTED) == {}
    finally:
        _deepseek_effort.reset(token)
    assert _extraction_max_tokens(ROUTED, 16000) == 16000


# ── batch/realtime parity ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_batch_term_pass_quotes_the_same_room_as_realtime():
    """The pass constants are shared between the two paths on purpose: a batch
    that truncated where realtime did not would read as batching having changed
    the answer. The raise has to reach both or it breaks that."""
    import app.glossary_batch as GB
    from app.term_pass import TERM_PASS_MAX_TOKENS

    class _Plan:
        chunks = [object(), object()]
        system_prompt = "s"

        def user_content(self, index):
            return f"u{index}"

    with patch.object(GB, "_terms_plan", return_value=(_Plan(), {})), \
         patch.object(GB, "_stage_model", return_value=DIRECT):
        requests = GB._build_terms_requests("epub", {})

    realtime = await _call(DIRECT, max_tokens=TERM_PASS_MAX_TOKENS)

    assert requests, "expected one request per slice"
    for req in requests:
        assert req.max_tokens == realtime["max_tokens"]
        assert req.max_tokens == _DEEPSEEK_EXTRACTION_OUTPUT_TOKENS


@pytest.mark.asyncio
async def test_batch_parity_holds_for_models_that_are_not_raised():
    """Parity is the invariant, not the raise — a model with no raise must also
    match, or the test above would pass on a builder that always sends 64 000."""
    import app.glossary_batch as GB
    from app.term_pass import TERM_PASS_MAX_TOKENS

    class _Plan:
        chunks = [object()]
        system_prompt = "s"

        def user_content(self, index):
            return f"u{index}"

    other = "claude-haiku-4-5-20251001"
    with patch.object(GB, "_terms_plan", return_value=(_Plan(), {})), \
         patch.object(GB, "_stage_model", return_value=other):
        requests = GB._build_terms_requests("epub", {})

    realtime = await _call(other, max_tokens=TERM_PASS_MAX_TOKENS)
    assert requests[0].max_tokens == realtime["max_tokens"] == TERM_PASS_MAX_TOKENS


# ── the pair invariant ────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["low", "high", "max"])
async def test_raise_and_reasoning_ship_together(level):
    """The 2026-08-11 regression guard.

    Thinking on + a pass-sized ceiling is exactly the configuration in which two
    stages produced no JSON. If a later change re-enables the level without the
    room, this fails.
    """
    token = _deepseek_effort.set(level)
    try:
        sent = await _call(DIRECT, max_tokens=8000)
    finally:
        _deepseek_effort.reset(token)

    thinking_on = sent["extra_body"].get("thinking") == {"type": "enabled"}
    assert thinking_on, "level should reach extraction"
    assert sent["max_tokens"] >= _DEEPSEEK_EXTRACTION_OUTPUT_TOKENS, (
        "reasoning reached extraction without the ceiling that makes it safe — "
        "this is the 2026-08-11 configuration"
    )
