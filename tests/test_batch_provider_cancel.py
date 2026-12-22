"""Tests for `cancel_batch_provider` and its per-provider helpers.

All API clients are monkeypatched — no live HTTP, zero cost.
"""

from __future__ import annotations

from unittest.mock import MagicMock, call

import pytest

from app import batch_providers


# ── Anthropic ─────────────────────────────────────────────────────────────────


def test_cancel_anthropic_calls_batches_cancel(monkeypatch):
    fake_batches = MagicMock()
    monkeypatch.setattr(batch_providers, "_anthropic_client", lambda key: MagicMock())
    monkeypatch.setattr(batch_providers, "_anthropic_batches_api", lambda client: fake_batches)

    batch_providers._cancel_anthropic("batch-abc", "key-123")

    fake_batches.cancel.assert_called_once_with("batch-abc")


def test_cancel_anthropic_swallows_exception(monkeypatch):
    fake_batches = MagicMock()
    fake_batches.cancel.side_effect = RuntimeError("network error")
    monkeypatch.setattr(batch_providers, "_anthropic_client", lambda key: MagicMock())
    monkeypatch.setattr(batch_providers, "_anthropic_batches_api", lambda client: fake_batches)

    # Must not raise
    batch_providers._cancel_anthropic("batch-abc", "key-123")


# ── OpenAI ────────────────────────────────────────────────────────────────────


def test_cancel_openai_calls_batches_cancel(monkeypatch):
    fake_client = MagicMock()
    monkeypatch.setattr(batch_providers, "_openai_client", lambda key: fake_client)

    batch_providers._cancel_openai("batch-openai-001", "sk-test")

    fake_client.batches.cancel.assert_called_once_with("batch-openai-001")


def test_cancel_openai_swallows_exception(monkeypatch):
    fake_client = MagicMock()
    fake_client.batches.cancel.side_effect = ValueError("bad request")
    monkeypatch.setattr(batch_providers, "_openai_client", lambda key: fake_client)

    batch_providers._cancel_openai("batch-openai-001", "sk-test")


# ── Mistral ───────────────────────────────────────────────────────────────────


def test_cancel_mistral_calls_jobs_cancel_with_job_id(monkeypatch):
    fake_client = MagicMock()
    monkeypatch.setattr(batch_providers, "_mistral_client", lambda key: fake_client)

    batch_providers._cancel_mistral("mistral-job-999", "mistral-key")

    fake_client.batch.jobs.cancel.assert_called_once_with(job_id="mistral-job-999")


def test_cancel_mistral_swallows_exception(monkeypatch):
    fake_client = MagicMock()
    fake_client.batch.jobs.cancel.side_effect = Exception("timeout")
    monkeypatch.setattr(batch_providers, "_mistral_client", lambda key: fake_client)

    batch_providers._cancel_mistral("mistral-job-999", "mistral-key")


# ── Gemini ────────────────────────────────────────────────────────────────────


def test_cancel_gemini_calls_batches_cancel_with_name(monkeypatch):
    fake_client = MagicMock()
    monkeypatch.setattr(batch_providers, "_gemini_client", lambda key: fake_client)

    batch_providers._cancel_gemini("projects/x/batches/y", "gemini-key")

    fake_client.batches.cancel.assert_called_once_with(name="projects/x/batches/y")


def test_cancel_gemini_swallows_exception(monkeypatch):
    fake_client = MagicMock()
    fake_client.batches.cancel.side_effect = ConnectionError("unreachable")
    monkeypatch.setattr(batch_providers, "_gemini_client", lambda key: fake_client)

    batch_providers._cancel_gemini("projects/x/batches/y", "gemini-key")


# ── Dispatcher: cancel_batch_provider ────────────────────────────────────────


@pytest.mark.parametrize("provider,helper", [
    ("anthropic", "_cancel_anthropic"),
    ("openai",    "_cancel_openai"),
    ("mistral",   "_cancel_mistral"),
    ("google",    "_cancel_gemini"),
])
def test_cancel_batch_provider_routes_to_correct_helper(monkeypatch, provider, helper):
    called_with: list = []

    def _fake(provider_batch_id: str, api_key: str) -> None:
        called_with.append((provider_batch_id, api_key))

    monkeypatch.setattr(batch_providers, helper, _fake)

    batch_providers.cancel_batch_provider(provider, "batch-id-x", "api-key-y")

    assert called_with == [("batch-id-x", "api-key-y")]


def test_cancel_batch_provider_unknown_provider_does_not_raise(monkeypatch):
    # No helpers patched — unknown provider must just log a warning and return.
    batch_providers.cancel_batch_provider("unknown-llm", "batch-id", "key")


def test_cancel_batch_provider_unknown_provider_skips_all_helpers(monkeypatch):
    for name in ("_cancel_anthropic", "_cancel_openai", "_cancel_mistral", "_cancel_gemini"):
        def _should_not_be_called(*_):
            raise AssertionError(f"{name} must not be called for unknown provider")
        monkeypatch.setattr(batch_providers, name, _should_not_be_called)

    batch_providers.cancel_batch_provider("cohere", "batch-id", "key")
