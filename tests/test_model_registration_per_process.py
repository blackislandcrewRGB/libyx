"""Every process that calls a model must register the shipped model costs.

FIELD REPORT (2026-07-31): "Refine with AI" on the chapter-detect screen died
with `LLM Provider NOT provided ... You passed model=gpt-5.6-luna`, while
translating with the SAME model worked. The difference was the process, not the
model: `detect-chapters` is a one-shot subcommand that runs in its own
interpreter and never called `warm_litellm_providers()`, so litellm was left
with its bundled cost map — which `_ensure_litellm()` pins and which predates
the models we ship.

Reproduced from the command line both ways before the fix, and the repaired
path then detected 22 chapters on a real monolith book.

The registration now hangs off `_acompletion_with_backoff`, so it covers "any
process that calls a model" rather than the one runner that reported it. There
are five subcommands today; patching the call site is the shape that produced
D-240 and would leave the next one free to reintroduce this.
"""
from __future__ import annotations

import asyncio

import pytest

from app import translator as tr


@pytest.fixture(autouse=True)
def _fresh_process_state(monkeypatch):
    """Each test starts as a newly-spawned interpreter would."""
    monkeypatch.setattr(tr, "_MODEL_COSTS_REGISTERED", False)


def _kwargs():
    return {"model": "gpt-5.6-luna", "messages": [{"role": "user", "content": "x"}]}


class _FakeLitellm:
    RateLimitError = type("RateLimitError", (Exception,), {})
    Timeout = type("Timeout", (Exception,), {})

    @staticmethod
    async def acompletion(**kw):
        return "ok"


def _wire(monkeypatch, calls: list):
    monkeypatch.setattr(tr, "_ensure_litellm", lambda: _FakeLitellm)
    monkeypatch.setattr(tr, "_log_response_diagnostics", lambda *a, **k: None)
    monkeypatch.setattr(tr, "_compute_adaptive_delay", lambda *a, **k: 0)
    monkeypatch.setattr(tr, "_PROVIDER_ERRORS", (_FakeLitellm.RateLimitError,))
    # Record rather than raise: the surrounding code swallows exceptions by
    # design, so a raising mock would pass whatever the code did.
    monkeypatch.setattr(tr, "register_missing_model_costs",
                        lambda: calls.append("registered"))


def test_the_wire_helper_registers_before_it_routes(monkeypatch):
    """THE test. Without this the fix is defined but never reached from a
    one-shot process — exactly the bug that was reported."""
    calls: list[str] = []
    _wire(monkeypatch, calls)
    assert asyncio.run(tr._acompletion_with_backoff(_caller="t", **_kwargs())) == "ok"
    assert calls == ["registered"]


def test_it_runs_once_per_process_not_once_per_call(monkeypatch):
    calls: list[str] = []
    _wire(monkeypatch, calls)
    for _ in range(3):
        asyncio.run(tr._acompletion_with_backoff(_caller="t", **_kwargs()))
    assert calls == ["registered"]


def test_a_failing_registration_is_neither_fatal_nor_retried(monkeypatch):
    """The call may still route — litellm knows most ids on its own. And a
    registration that throws every time must not throw on every LLM call."""
    attempts: list[int] = []

    def _boom():
        attempts.append(1)
        raise RuntimeError("bundled map unavailable")

    monkeypatch.setattr(tr, "register_missing_model_costs", _boom)
    tr.ensure_model_costs_registered()
    tr.ensure_model_costs_registered()
    assert len(attempts) == 1


def test_the_server_startup_path_still_registers():
    """`warm_litellm_providers` called `register_missing_model_costs` directly
    and must keep doing so — the fix adds a second door, it does not move the
    first one."""
    import inspect
    assert "register_missing_model_costs()" in inspect.getsource(
        tr.warm_litellm_providers)


def test_registration_actually_makes_the_newest_model_routable():
    """The mechanism, unmocked: the id the field report named is rejected by a
    litellm that has not been topped up, and accepted after."""
    tr.register_missing_model_costs()
    litellm = tr._ensure_litellm()
    litellm.get_llm_provider("gpt-5.6-luna")      # raises if the top-up is inert


def test_every_model_can_actually_be_registered():
    """Registration needs BOTH a PRICING row and a litellm provider mapping, and
    silently skips (with a warning) when either is missing.

    The pricing half is already guarded by test_model_registry_completeness; the
    provider half was not. It matters more than it looks: measured under the
    shipped condition (`LITELLM_LOCAL_MODEL_COST_MAP=True`, which pins litellm to
    its bundled map), **4 of 21 shipped models are unroutable until this
    registration runs** — claude-sonnet-5 and all three of GPT-5.6. A new family
    added without a mapping would join them, and the only signal would be a log
    line nobody reads until a user reports "Refine with AI is broken".
    """
    from app.models import MODELS, _provider_of_model
    from app.pricing import PRICING, normalize_model_name

    missing = [
        m.id for m in MODELS
        if tr._LITELLM_PROVIDER_BY_FAMILY.get(_provider_of_model(m.id)) is None
        or PRICING.get(normalize_model_name(m.id)) is None
    ]
    assert not missing, (
        "these models cannot be registered with litellm, so they will fail to "
        f"route in any process that has not warmed: {missing}"
    )
