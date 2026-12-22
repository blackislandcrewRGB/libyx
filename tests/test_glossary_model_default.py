"""Tests for ``default_glossary_model_for`` — the glossary Pass 1a model chosen
when the user leaves the Extraction model at "(same as translation model)".

The empty default must resolve to a cheap model on the SAME provider as the
primary translate model, so a user who only has that provider's key can run the
glossary phase. It previously hardcoded an Anthropic model, which aborted the
whole run for an OpenAI/Google/Mistral-only user (the Start gate reads an empty
value as "inherits the primary provider", so nothing warned them up front).
Anthropic must still resolve to Haiku so existing Anthropic runs keep their cost.
"""
from __future__ import annotations

from app.models import (
    _GLOSSARY_DEFAULT_BY_PROVIDER,
    default_glossary_model_for,
    find_model,
)


def test_anthropic_resolves_to_haiku_unchanged() -> None:
    assert default_glossary_model_for("claude-sonnet-5") == "claude-haiku-4-5-20251001"
    assert default_glossary_model_for("claude-opus-4-8") == "claude-haiku-4-5-20251001"


def test_each_provider_resolves_to_same_provider() -> None:
    cases = {
        "gpt-5.4": "openai",
        "o3": "openai",
        "gemini/gemini-2.5-pro": "google",
        "mistral/mistral-large-latest": "mistral",
    }
    for primary, provider in cases.items():
        resolved = default_glossary_model_for(primary)
        m = find_model(resolved)
        assert m is not None, f"{resolved} not a known model"
        assert m.provider == provider, f"{primary} → {resolved} ({m.provider} != {provider})"


def test_mapped_defaults_are_real_glossary_suitable_models() -> None:
    """Every provider default must be a real, Pass 1a-recommended model on that
    provider — guards against a typo'd id silently breaking the glossary phase."""
    for provider, model_id in _GLOSSARY_DEFAULT_BY_PROVIDER.items():
        m = find_model(model_id)
        assert m is not None, f"{model_id} missing from MODELS"
        assert m.provider == provider
        assert "pass1" in m.recommended_for


def test_openrouter_falls_back_to_primary() -> None:
    # OpenRouter has no dedicated cheap model → same-provider fallback is the
    # primary model itself (still covered by the openrouter key).
    assert (
        default_glossary_model_for("openrouter/deepseek/deepseek-v3.2")
        == "openrouter/deepseek/deepseek-v3.2"
    )


def test_unknown_or_empty_model_falls_back_to_itself() -> None:
    assert default_glossary_model_for("some-weird-model") == "some-weird-model"
    assert default_glossary_model_for("") == ""
