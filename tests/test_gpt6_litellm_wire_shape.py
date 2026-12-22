"""GPT-6 reaches OpenAI in the shape it accepts, past the pinned litellm (D-725).

litellm 1.91.3 picks its GPT-5 handling by the substring "gpt-5", so `gpt-6-*`
falls through to the generic GPT-4.1-style config. Measured on real calls
(scripts/diag/gpt6_effort_probe.py, docs/GPT6_MODELS_INVESTIGATION.md §7):

  - `reasoning_effort` → UnsupportedParamsError client-side (and the D-689
    fallback would then drop the lever, so the run silently goes out at `medium`)
  - `max_tokens` → OpenAI 400 "Use 'max_completion_tokens'"
  - temperature with any level but `none` → OpenAI 400

The litellm tests run the REAL pinned mapper, so a future bump that changes
the routing shows up here rather than in a user's job.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from app import translator as T

REPO = Path(__file__).resolve().parents[1]
GPT6 = ("gpt-6-sol", "gpt-6-luna")


@pytest.fixture(autouse=True)
def _reset_level():
    token = T.set_openai_effort(None)
    yield
    T._openai_effort.reset(token)


def _normalized(model: str, **extra) -> dict:
    kwargs = {"model": model, "max_tokens": 16_000, "temperature": 0.3,
              "top_p": 0.9, **extra}
    T._normalize_openai_reasoning_kwargs(model, kwargs)
    return kwargs


# ── the kwargs the choke point hands litellm ────────────────────────────────

@pytest.mark.parametrize("model", GPT6 + tuple("openai/" + m for m in GPT6))
def test_gpt6_is_classified_as_a_reasoning_model(model: str) -> None:
    assert T._openai_uses_max_completion_tokens(model)
    assert T._litellm_misroutes_openai_reasoning(model)


@pytest.mark.parametrize("model", GPT6)
def test_gpt6_kwargs_carry_the_wire_shape(model: str) -> None:
    kw = _normalized(model)
    assert "temperature" not in kw and "top_p" not in kw
    assert "max_tokens" not in kw
    assert kw["max_completion_tokens"] == 16_000
    assert kw["reasoning_effort"] == "low"
    assert kw["allowed_openai_params"] == ["reasoning_effort"]


def test_the_translate_level_survives_the_adaptation() -> None:
    kw = _normalized("gpt-6-sol", reasoning_effort="high",
                     allowed_openai_params=["something_else"])
    assert kw["reasoning_effort"] == "high"
    assert kw["allowed_openai_params"] == ["something_else", "reasoning_effort"]


@pytest.mark.parametrize("model", ["gpt-5.6-sol", "gpt-5.4", "o3", "gpt-4.1"])
def test_models_litellm_already_knows_are_left_alone(model: str) -> None:
    """litellm renames max_tokens itself for 5.x/o-series; adding our own
    shape there would change bytes on the wire for no reason."""
    kw = _normalized(model)
    assert "allowed_openai_params" not in kw
    assert "max_completion_tokens" not in kw
    assert kw["max_tokens"] == 16_000


def test_a_custom_endpoint_named_after_gpt6_is_not_adapted() -> None:
    """`custom/` is someone's own server (see _bare_openai_model) — it keeps
    plain max_tokens."""
    kw = {"model": "custom/gpt-6-sol", "max_tokens": 100, "reasoning_effort": "low"}
    T._adapt_openai_kwargs_for_litellm("custom/gpt-6-sol", kw)
    assert kw == {"model": "custom/gpt-6-sol", "max_tokens": 100, "reasoning_effort": "low"}


# ── through the real pinned litellm mapper ──────────────────────────────────

def _optional_params(kwargs: dict) -> dict:
    litellm = T._ensure_litellm()
    T.ensure_model_costs_registered()
    from litellm.utils import get_optional_params
    model = kwargs.pop("model")
    kwargs.pop("messages", None)
    out = get_optional_params(model=model, custom_llm_provider="openai", **kwargs)
    return {k: v for k, v in out.items() if v is not None}


@pytest.mark.parametrize("model", GPT6)
def test_litellm_forwards_the_adapted_kwargs(model: str) -> None:
    T.set_openai_effort("high")
    kw = _normalized(model, reasoning_effort=T._openai_reasoning_effort(
        model, pass_kind="translate"))
    out = _optional_params(kw)
    assert out.get("reasoning_effort") == "high"
    assert out.get("max_completion_tokens") == 16_000
    assert "max_tokens" not in out and "temperature" not in out


@pytest.mark.parametrize("model", GPT6)
def test_the_unadapted_call_is_what_fails(model: str) -> None:
    """The control: without the adaptation the pinned litellm refuses the
    lever. If this ever passes, litellm has learned GPT-6 and the adapter can
    go — the forwarding test above would still hold without it."""
    from litellm.exceptions import UnsupportedParamsError
    with pytest.raises(UnsupportedParamsError):
        _optional_params({"model": model, "max_tokens": 100, "reasoning_effort": "low"})


@pytest.mark.parametrize("model", GPT6)
def test_gpt6_is_registered_with_litellm(model: str) -> None:
    """A bare id not in the bundled map only routes once
    register_missing_model_costs has run — which needs a PRICING row."""
    litellm = T._ensure_litellm()
    T.ensure_model_costs_registered()
    assert litellm.get_llm_provider(model)[1] == "openai"


# ── the preflight probe, which bypasses the choke point ─────────────────────

def test_preflight_probe_sends_max_completion_tokens(monkeypatch) -> None:
    import litellm

    from app import model_preflight
    seen: dict = {}

    async def fake(**kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(litellm, "acompletion", fake)
    asyncio.run(model_preflight.probe_model("gpt-6-luna", "openai"))
    assert seen.get("max_completion_tokens") == 1
    assert "max_tokens" not in seen


# ── the frontend mirrors ────────────────────────────────────────────────────

def _main_ts() -> str:
    return (REPO / "src" / "main.ts").read_text(encoding="utf-8")


@pytest.mark.parametrize("model", [
    "gpt-5.6-sol", "gpt-5.6-luna", "gpt-6-sol", "gpt-6-luna",
    "gpt-6-astra", "gpt-5.5", "gpt-5.4", "gpt-4.1",
])
def test_the_high_gate_agrees_across_python_and_ts(model: str) -> None:
    src = _main_ts()
    i = src.index("function openaiReasoningHighFitsModel(")
    body = src[i:src.index("\n}", i)]
    js = re.search(r"return /(.+?)/\.test\(bare\)", body).group(1)
    assert bool(re.match(js, model)) == T._openai_high_allowed(model), model


def test_the_temperature_mirror_knows_gpt6() -> None:
    src = _main_ts()
    i = src.index("function isReasoningModel(")
    assert 'startsWith("gpt-6")' in src[i:src.index("\n}", i)]


# ── GPT-6.1 Sol (D-728) and GPT-6.2 Sol (D-731) ──────────────────────────
# 6.2 was probed 2026-11-24 (scripts/diag/gpt62_sol_probe.py) and answers
# every question 6.1 did the same way: no none/minimal/max, temperature and
# top_p refused, max_tokens refused, 128 000 ceiling, high runs.
_NO_NONE_SOLS = pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.2-sol"])


@_NO_NONE_SOLS
def test_gpt61_sol_rides_the_gpt6_adapter(model: str) -> None:
    from app.translator import _adapt_openai_kwargs_for_litellm

    kw = {"model": model, "max_tokens": 16000, "reasoning_effort": "low"}
    _adapt_openai_kwargs_for_litellm(model, kw)
    assert kw["max_completion_tokens"] == 16000 and "max_tokens" not in kw
    assert "reasoning_effort" in kw["allowed_openai_params"]


@_NO_NONE_SOLS
def test_gpt61_sol_off_runs_at_low_and_high_reaches_it(model: str) -> None:
    """6.1 has no `none` (400, measured 2026-10-26): a saved Off must not kill
    the job. High was measured 3/3 and is offered."""
    import contextvars

    from app.translator import _openai_reasoning_effort, set_openai_effort

    def at(level):
        def f():
            set_openai_effort(level)
            return _openai_reasoning_effort(model, pass_kind="translate")
        return contextvars.copy_context().run(f)

    assert at("off") == "low"
    assert at("low") == "low"
    assert at("high") == "high"
    # 6-Sol keeps its Off.
    def six():
        set_openai_effort("off")
        return _openai_reasoning_effort("gpt-6-sol", pass_kind="translate")
    assert contextvars.copy_context().run(six) == "none"


def test_no_none_set_is_mirrored_in_main_ts() -> None:
    import re
    from pathlib import Path

    from app.translator import _OPENAI_NO_NONE

    ts = (Path(__file__).resolve().parents[1] / "src/main.ts").read_text("utf-8")
    block = re.search(r"const OPENAI_NO_NONE: readonly string\[\] = \[(.*?)\];", ts, re.S)
    assert block and set(re.findall(r'"([^"]+)"', block.group(1))) == set(_OPENAI_NO_NONE)


def test_terra_can_switch_reasoning_off_and_is_not_offered_high() -> None:
    """gpt-6.1-terra accepts `none`, unlike 6.1 Sol (probed 2026-12-22, D-732)."""
    assert T._openai_off_allowed("gpt-6.1-terra")
    assert not T._openai_high_allowed("gpt-6.1-terra")
    kw = _normalized("gpt-6.1-terra")
    assert kw["reasoning_effort"] == "low" and "temperature" not in kw
    assert kw["max_completion_tokens"] == 16_000
