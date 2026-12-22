"""Gemini thinking is capped low on the translate + polish paths (batch +
realtime main pass + per-block rescue), but NOT on critic.

Translation is a transform task: extended thinking gives no reliable quality gain
and a measured small loss (ICML 2026 "Unlocking Reasoning … for MT"), while
inflating cost (thinking bills as output) and latency. The lever differs by
family, so the cap does too:
  - Gemini-3 → reasoning_effort="low" → HARD thinkingLevel:low (it ignores the
    numeric budget — D-163: 12-19k thinking tokens/chapter otherwise).
  - Gemini 2.5 Pro → low fixed thinkingBudget=1024 (can't disable; floor 128).
  - Gemini 2.5 Flash/Flash-Lite → thinkingBudget=0 (off; the speed tier).
litellm 1.83.14 maps reasoning_effort → thinkingLevel for gemini-3 and
→ thinkingBudget for 2.5; the google-SDK batch path sets ThinkingConfig directly.
See docs/RECOVER_GEMINI_ROBUSTNESS_INVESTIGATION.md and D-165/D-166.

Run with: pytest tests/test_gemini3_thinking_cap.py -v
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.translator import (
    _ensure_litellm,
    _gemini_low_thinking,
    _polish_single_block,
    _post_blocks_to_llm,
    _translate_single_block,
    _translate_single_block_plaintext,
)

_ensure_litellm()

PRO = "gemini/gemini-3.1-pro-preview"
G25_PRO = "gemini/gemini-2.5-pro"
G25_FLASH = "gemini/gemini-2.5-flash"


def _resp(content: str = "<p>prevod besedila tukaj</p>"):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(content=content),
        )],
        usage=None,
    )


# ── The helper ──────────────────────────────────────────────────────────────

def test_helper_caps_gemini_thinking():
    # Gemini-3 (any tier) → low → hard thinkingLevel:low.
    assert _gemini_low_thinking(PRO) == {"reasoning_effort": "low"}
    assert _gemini_low_thinking("gemini/gemini-3.1-flash-lite") == {
        "reasoning_effort": "low"
    }
    # Gemini 2.5 Pro → low (=numeric budget 1024); can't be fully disabled.
    assert _gemini_low_thinking(G25_PRO) == {"reasoning_effort": "low"}
    # Gemini 2.5 Flash → none (=budget 0, off): the speed tier.
    assert _gemini_low_thinking(G25_FLASH) == {"reasoning_effort": "none"}
    # Non-Gemini models: untouched.
    assert _gemini_low_thinking("claude-opus-4-8") == {}
    assert _gemini_low_thinking("mistral/mistral-large-latest") == {}
    assert _gemini_low_thinking("gpt-5.4") == {}


def _capture(coro_factory):
    """Run a coroutine that calls _acompletion_with_backoff (mocked) and return
    the kwargs of that call — even if the caller raises while parsing the
    (minimal) mocked response afterwards."""
    mock = AsyncMock(return_value=_resp())
    with patch("app.translator._acompletion_with_backoff", new=mock):
        try:
            asyncio.run(coro_factory())
        except Exception:
            pass
    assert mock.call_args is not None, "the LLM call never happened"
    return mock.call_args.kwargs


# ── Realtime: every translate + polish path is capped ────────────────────────

def test_translate_rescue_sends_low_effort():
    kw = _capture(lambda: _translate_single_block("<p>hi</p>", "Slovenian", PRO, None))
    assert kw.get("reasoning_effort") == "low"


def test_translate_plaintext_rescue_sends_low_effort():
    kw = _capture(lambda: _translate_single_block_plaintext("<p>hi</p>", "Slovenian", PRO, None))
    assert kw.get("reasoning_effort") == "low"


def test_main_pass_sends_low_effort():
    """_post_blocks_to_llm is the shared translate + polish MAIN pass."""
    kw = _capture(lambda: _post_blocks_to_llm(
        [{"id": 0, "html": "<p>x</p>"}], "system prompt", PRO, "translate",
    ))
    assert kw.get("reasoning_effort") == "low"


def test_polish_rescue_sends_low_effort():
    kw = _capture(lambda: _polish_single_block("<p>x</p>", "Slovenian", "light", PRO, None))
    assert kw.get("reasoning_effort") == "low"


# ── Realtime: Gemini 2.5 joins the cap (Pro=low, Flash=off) ──────────────────

def test_gemini25_pro_sends_low_effort():
    """2.5 Pro → low (litellm → thinkingBudget=1024); can't be disabled."""
    kw = _capture(lambda: _post_blocks_to_llm(
        [{"id": 0, "html": "<p>x</p>"}], "system prompt", G25_PRO, "translate",
    ))
    assert kw.get("reasoning_effort") == "low"


def test_gemini25_flash_sends_none_effort():
    """2.5 Flash → none (litellm → thinkingBudget=0, off)."""
    kw = _capture(lambda: _translate_single_block("<p>hi</p>", "Slovenian", G25_FLASH, None))
    assert kw.get("reasoning_effort") == "none"


def test_non_gemini_models_send_no_effort():
    for model in ("claude-haiku-4-5-20251001", "mistral/mistral-small-latest"):
        kw = _capture(lambda m=model: _translate_single_block("<p>hi</p>", "Slovenian", m, None))
        assert "reasoning_effort" not in kw, model


# ── Batch (google-SDK ThinkingConfig) is capped identically ──────────────────

def test_batch_thinking_config_caps_whole_gemini_fleet():
    from app.batch_providers import _gemini_thinking_config

    # Gemini-3 — EVERY tier, Pro and Flash alike → hard level, never a budget.
    # This assertion used to read "3.x Flash-Lite → budget 0", which is what
    # gemini-3.5-flash-lite and gemini-3.6-flash reject with 400 on every
    # request in a batch (D-241). Generation decides, not tier.
    for model in (PRO, "gemini/gemini-3.1-flash-lite",
                  "gemini/gemini-3.5-flash-lite", "gemini/gemini-3.6-flash"):
        cfg = _gemini_thinking_config(model)
        assert str(getattr(cfg, "thinking_level", "")).lower().endswith("low"), (model, cfg)
        assert getattr(cfg, "thinking_budget", None) is None, (model, cfg)

    # 2.5 Flash → budget 0 (off): the numeric lever is still 2.5's.
    assert getattr(_gemini_thinking_config(G25_FLASH), "thinking_budget", None) == 0

    # 2.5 Pro → low fixed budget 1024 (can't be 0).
    assert getattr(_gemini_thinking_config(G25_PRO), "thinking_budget", None) == 1024


def test_batch_and_realtime_agree_for_every_gemini_in_the_picker():
    """Batch and realtime must send the same lever, model for model.

    This is the gate that was missing. `_gemini_low_thinking`'s docstring has
    always asserted "the batch path enforces the same caps via
    `_gemini_thinking_config`" — nothing checked it, and for gemini-3 Flash the
    claim was simply false (D-241).

    The loop is driven off MODELS, not a hardcoded list, on purpose: a Gemini
    model added to the picker is covered the day it lands. That is exactly how
    gemini-3.5-flash-lite shipped broken — it was added to the picker and to the
    max-tokens table, and no test had any opinion about it.
    """
    from app.batch_providers import _gemini_thinking_config
    from app.models import MODELS

    gemini = [m.id for m in MODELS if m.id.startswith("gemini/")]
    assert gemini, "no Gemini models in the picker — has the registry moved?"

    for model in gemini:
        m = model.lower()
        effort = _gemini_low_thinking(model).get("reasoning_effort")
        cfg = _gemini_thinking_config(model)
        budget = getattr(cfg, "thinking_budget", None)
        level = str(getattr(cfg, "thinking_level", "") or "").lower()

        from app.translator import gemini_caps
        if gemini_caps(model) is not None:
            # D-727: a caps model is asked by level through the raw
            # thinkingConfig kwarg (litellm refuses reasoning_effort for it), and
            # batch sends the same level. Never a budget.
            assert _gemini_low_thinking(model) == {"thinkingConfig": {"thinkingLevel": "low"}}, model
            assert level.endswith("low"), (model, cfg)
            assert budget is None, (model, cfg)
        elif "gemini-3" in m:
            # realtime "low" → litellm emits a hard thinkingLevel (pinned by the
            # test below); batch must set the same lever and NOT a budget.
            assert effort == "low", (model, effort)
            assert level.endswith("low"), (model, cfg)
            assert budget is None, (model, cfg)
        elif "gemini-2.5" in m and "pro" in m:
            assert effort == "low" and budget == 1024, (model, effort, cfg)
        elif "gemini-2.5" in m:
            assert effort == "none" and budget == 0, (model, effort, cfg)
        else:
            pytest.fail(
                f"{model}: a Gemini generation this test has never seen is in the "
                f"picker. Decide its thinking lever in BOTH "
                f"batch_providers._gemini_thinking_config and "
                f"translator._gemini_low_thinking, then extend this test. Do not "
                f"assume the previous generation's lever still works — that "
                f"assumption cost a user a 40-chapter batch (D-241)."
            )


# ── The empirical dependency this fix rests on (pins litellm behavior) ───────

def test_litellm_maps_low_effort_to_hard_thinking_level():
    """Gemini-3: reasoning_effort='low' → hard thinkingLevel:low."""
    import litellm

    op = litellm.utils.get_optional_params(
        model="gemini-3.1-pro-preview", custom_llm_provider="gemini",
        reasoning_effort="low", max_tokens=4096,
    )
    tc = op.get("thinkingConfig") or {}
    assert tc.get("thinkingLevel") == "low", op


def test_litellm_maps_gemini25_effort_to_thinking_budget():
    """Gemini 2.5: low → numeric budget 1024; none → budget 0 (off)."""
    import litellm

    op = litellm.utils.get_optional_params(
        model="gemini-2.5-pro", custom_llm_provider="gemini",
        reasoning_effort="low", max_tokens=4096,
    )
    assert (op.get("thinkingConfig") or {}).get("thinkingBudget") == 1024, op

    op = litellm.utils.get_optional_params(
        model="gemini-2.5-flash", custom_llm_provider="gemini",
        reasoning_effort="none", max_tokens=4096,
    )
    assert (op.get("thinkingConfig") or {}).get("thinkingBudget") == 0, op
