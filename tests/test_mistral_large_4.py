"""Mistral Large 4 and the end of GPT-4.1 (D-737).

`mistral-large-latest` moved from Large 3 to Large 4, which reasons on every
call, refuses `none` and 422s on a field it does not know. Its reasoning shares
the output budget, and in a batch file the reply content is a LIST. Every shape
below was read off a live call on 2026-12-29.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

import app.batch_providers as B
import app.batch_schema as S
import app.translator as T
from app.models import MODELS
from app.pricing import PRICING, normalize_model_name

ROOT = Path(__file__).resolve().parents[1]
LARGE = "mistral/mistral-large-latest"
LOW = {"extra_body": {"reasoning_effort": "low"}}
REPLY = [{"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]},
         {"type": "text", "text": "⟦0⟧<p>Hej.</p>"}]
MAIN_TS = (ROOT / "src/main.ts").read_text(encoding="utf-8")


@pytest.mark.parametrize("model,reasons", [
    (LARGE, True), ("mistral-large-latest", True), ("mistral/mistral-large-4-0", True),
    ("mistral/mistral-large-2512", False), ("mistral/mistral-medium-latest", False),
    ("mistral/mistral-small-latest", False), ("custom/mistral-large-latest", False),
    ("openrouter/mistralai/mistral-large-latest", False),
])
def test_only_native_large_4_is_held_to_low(model: str, reasons: bool) -> None:
    assert T.mistral_always_reasons(model) is reasons
    want = LOW if reasons else {}
    assert T._mistral_low_thinking(model) == want
    if model.startswith("mistral/"):
        assert T._translate_thinking_kwargs(model) == want
        assert T._extraction_thinking_kwargs(model) == want
        assert T.critic_thinking_kwargs(model) == want


def test_the_ceiling_has_room_for_the_thinking_and_the_clock_survives_it() -> None:
    """32 blocks spent 13 203 output tokens in 187 s, so 64 need more than the
    old 16 000 tokens and 300 s."""
    assert T._max_output_tokens_for(LARGE) >= 2 * 13_203 * 1.5
    assert T._max_output_tokens_for(LARGE) / 70 < T._timeout_for(LARGE)
    assert T._extraction_max_tokens(LARGE, 8000) == T._max_output_tokens_for(LARGE)
    assert T._single_block_max_tokens(LARGE) > 4096
    assert T._single_block_max_tokens("mistral/mistral-small-latest") == 4096


@pytest.mark.parametrize("content,want", [
    (REPLY, "⟦0⟧<p>Hej.</p>"), ("plain", "plain"), (None, None), ([REPLY[0]], ""),
])
def test_a_reasoning_reply_is_read_without_its_thinking(content, want) -> None:
    assert B.mistral_answer_text(content) == want


def test_a_batch_line_with_thinking_parses() -> None:
    line = {"custom_id": "chapter_0000", "error": None, "response": {
        "status_code": 200,
        "body": {"choices": [{"message": {"role": "assistant", "content": REPLY}}]}}}
    assert "Hej." in B._extract_mistral_message(line)


def test_batches_carry_the_level_as_a_raw_field() -> None:
    assert B._mistral_batch_thinking("mistral-large-latest") == {"reasoning_effort": "low"}
    assert B._mistral_batch_thinking("mistral-small-latest") == {}
    body = S._mistral_body(S.SchemaRequest(
        custom_id="g", model=LARGE, system_prompt="s", user_content="u",
        schema={"type": "object"}, schema_name="n", max_tokens=8000))
    assert body["reasoning_effort"] == "low"
    assert "extra_body" not in body


@pytest.mark.asyncio
@pytest.mark.parametrize("model,deepseek_field", [
    ("deepseek/deepseek-v4-flash", True), ("gpt-5.4", False), (LARGE, False),
    ("mistral/mistral-small-latest", False), ("claude-sonnet-5-6", False),
    ("gemini/gemini-3.6-flash", False),
])
async def test_deepseeks_off_switch_goes_to_deepseek_only(model, deepseek_field) -> None:
    """The word-forms helper sent it to every provider, and all but DeepSeek
    answer 400 or 422, so "change this term everywhere" failed on them."""
    import app.paragraph_actions as PA
    sent: dict = {}

    async def fake(**kwargs):
        sent.update(kwargs)
        raise RuntimeError("recorded")

    with patch("app.translator._acompletion_with_backoff", new=AsyncMock(side_effect=fake)):
        try:
            await PA.term_form_map(
                source_term="old", target_term="new",
                samples=[{"source": "An old one.", "translation": "En gammal."}],
                target_language="Swedish", source_language="English",
                model=model, glossary=None)
        except Exception:  # noqa: BLE001 — only the request matters here
            pass
    assert sent, "the call never went out"
    assert ("thinking" in (sent.get("extra_body") or {})) is deepseek_field


def test_large_3_keeps_its_own_price() -> None:
    assert normalize_model_name("mistral-large-2512") == "mistral/mistral-large-2512"
    assert PRICING["mistral/mistral-large-2512"].input_per_mtok == 0.50
    assert PRICING[LARGE].input_per_mtok == 0.70


@pytest.mark.parametrize("model", ["gpt-4.1", "gpt-4.1-mini"])
def test_gpt_41_is_off_the_menu_and_a_saved_choice_moves(model: str) -> None:
    """OpenAI shuts both down on 2027-01-14. Old books still need the price and
    the name."""
    assert model not in {m.id for m in MODELS}
    assert model in PRICING
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert f'value="{model}"' not in html
    table = re.search(r"RETIRED_MODEL_SUCCESSORS[^{]*\{(.*?)\n\s*\};", MAIN_TS, re.S).group(1)
    assert re.search(rf'"{re.escape(model)}":\s*"gpt-6-luna"', table)
    assert "gpt-6-luna" in {m.id for m in MODELS}
    assert json.dumps(model) in MAIN_TS.split("MODEL_DISPLAY_NAMES", 1)[1]
