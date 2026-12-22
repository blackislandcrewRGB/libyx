"""D-085 (2026-05-19) regression tests: OpenAI o3 + GPT-5.x reasoning hardening.

Follow-up to D-084 (Gemini 3 Pro truncation). Same failure mode applies to
OpenAI reasoning-capable models — default reasoning_effort='medium' burns
most of max_completion_tokens on chain-of-thought tokens, leaving visible
output truncated. Plus the 16k default cap was wholly inadequate for o3
(100k supported) and GPT-5.x (128k supported).

Tests cover:
1. Token-cap entries for o3, gpt-5.4, gpt-5.4-mini/nano, gpt-5.5 (64k each).
2. _openai_reasoning_effort returns "low" for o-series + GPT-5.x, None
   otherwise.
3. _submit_openai writes reasoning_effort into the JSONL body for reasoning
   models and omits it for non-reasoning models (gpt-4.1).
4. _fetch_openai detects finish_reason="length" → truncated_custom_ids.
5. _fetch_anthropic detects stop_reason="max_tokens" → truncated_custom_ids.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.batch_providers import (
    BatchFetchResult,
    _BATCH_MAX_TOKENS_BY_MODEL,
    _batch_max_tokens,
    _fetch_anthropic,
    _fetch_openai,
    _is_openai_reasoning_model,
    _openai_reasoning_effort,
    _openai_uses_max_completion_tokens,
    _submit_openai,
)


# ── 1. Token-cap entries ─────────────────────────────────────────────────────

@pytest.mark.parametrize("model_id", ["o3", "gpt-5.4", "gpt-5.4-mini",
                                      "gpt-5.4-nano", "gpt-5.5"])
def test_openai_reasoning_models_have_explicit_64k_cap(model_id):
    """o3 supports 100k output, GPT-5.x supports 128k — all need >16k.
    64k is the conservative headroom shared with Anthropic/Gemini."""
    assert _batch_max_tokens(model_id) == 64000, (
        f"{model_id} falls back to default 16k cap — reasoning tokens "
        f"will eat the budget and produce truncated translations. "
        f"Add to _BATCH_MAX_TOKENS_BY_MODEL in app/batch_providers.py."
    )


def test_gpt_41_explicit_cap_at_model_max():
    """GPT-4.1 family has an explicit entry at its hard model cap (32 768).
    It used to ride the 16 384 fallback — the D-117 gap pattern. A higher
    value would be rejected with a 400 on every request in the batch."""
    assert _batch_max_tokens("gpt-4.1") == 32768
    assert _batch_max_tokens("gpt-4.1-mini") == 32768


# ── 2. _openai_reasoning_effort + _openai_uses_max_completion_tokens helpers ──

@pytest.mark.parametrize("model_id", ["o3", "o1", "o4-mini"])
def test_reasoning_effort_low_for_o_series(model_id):
    """o-series models accept reasoning_effort; pin to 'low' for translation."""
    assert _is_openai_reasoning_model(model_id) is True
    assert _openai_reasoning_effort(model_id) == "low"


@pytest.mark.parametrize("model_id", ["gpt-5.4", "gpt-5.4-mini",
                                      "gpt-5.4-nano", "gpt-5.5"])
def test_reasoning_effort_low_for_gpt5_family(model_id):
    """GPT-5.x has built-in reasoning. Default is 'medium' per OpenAI docs;
    we pin to 'low' to preserve output budget for visible translation."""
    assert _openai_reasoning_effort(model_id) == "low"


@pytest.mark.parametrize("model_id", ["o3", "o1", "o4-mini",
                                      "gpt-5.4", "gpt-5.4-mini", "gpt-5.5"])
def test_uses_max_completion_tokens_for_o_and_gpt5(model_id):
    """Both o-series and GPT-5.x require max_completion_tokens (not max_tokens).
    Sending max_tokens to GPT-5.x returns HTTP 400 unsupported_parameter
    (observed 2026-05-19, D-086)."""
    assert _openai_uses_max_completion_tokens(model_id) is True


@pytest.mark.parametrize("model_id", ["gpt-4.1", "gpt-4.1-mini"])
def test_uses_max_tokens_for_gpt41(model_id):
    """GPT-4.1 family uses the legacy max_tokens parameter."""
    assert _openai_uses_max_completion_tokens(model_id) is False


@pytest.mark.parametrize("model_id", ["gpt-4.1", "gpt-4.1-mini",
                                      "claude-sonnet-4-6", "gemini-2.5-flash"])
def test_reasoning_effort_none_for_non_reasoning_models(model_id):
    """Non-reasoning OpenAI models (gpt-4.1) reject reasoning_effort. Other
    providers' parameter spaces are handled by their own submitters — the
    helper returns None so the OpenAI submitter omits the key entirely."""
    assert _openai_reasoning_effort(model_id) is None


# ── 3. _submit_openai writes reasoning_effort into body ──────────────────────

def _capture_uploaded_jsonl(client_mock):
    """Pull the bytes the test's submit call passed to client.files.create."""
    upload_call = client_mock.files.create.call_args
    file_arg = upload_call.kwargs.get("file") or upload_call.args[0]
    raw = file_arg.getvalue() if hasattr(file_arg, "getvalue") else file_arg
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def test_submit_openai_gpt5_uses_max_completion_tokens_and_reasoning_effort():
    """GPT-5.4 must use max_completion_tokens (not max_tokens) and include
    reasoning_effort='low'. Sending max_tokens returns HTTP 400 (D-086)."""
    client_mock = MagicMock()
    client_mock.files.create.return_value = SimpleNamespace(id="file_x")
    client_mock.batches.create.return_value = SimpleNamespace(id="batch_x")

    chapters = [{"chapter_id": "c1", "marked_text": "hello"}]
    with patch("app.batch_providers._openai_client", return_value=client_mock):
        _submit_openai(
            model="gpt-5.4",
            chapters=chapters,
            target_language="Swedish",
            glossary=None,
            api_key="sk-fake",
        )

    bodies = _capture_uploaded_jsonl(client_mock)
    assert bodies, "no JSONL written"
    for entry in bodies:
        body = entry["body"]
        assert body.get("reasoning_effort") == "low", (
            f"GPT-5.4 body missing reasoning_effort=low: {body!r}"
        )
        assert body.get("max_completion_tokens") == 64000, (
            f"GPT-5.4 must use max_completion_tokens=64000, got: {body!r}"
        )
        assert "max_tokens" not in body, (
            f"GPT-5.4 must NOT send max_tokens (API rejects it): {body!r}"
        )
        assert "temperature" not in body, (
            f"GPT-5.4 rejects temperature != 1 — must be omitted: {body!r}"
        )


def test_submit_openai_o3_includes_reasoning_effort_low():
    """o3 batch must include reasoning_effort='low' AND use
    max_completion_tokens (not max_tokens)."""
    client_mock = MagicMock()
    client_mock.files.create.return_value = SimpleNamespace(id="file_x")
    client_mock.batches.create.return_value = SimpleNamespace(id="batch_x")

    chapters = [{"chapter_id": "c1", "marked_text": "hello"}]
    with patch("app.batch_providers._openai_client", return_value=client_mock):
        _submit_openai(
            model="o3",
            chapters=chapters,
            target_language="Swedish",
            glossary=None,
            api_key="sk-fake",
        )

    bodies = _capture_uploaded_jsonl(client_mock)
    body = bodies[0]["body"]
    assert body.get("reasoning_effort") == "low"
    assert body.get("max_completion_tokens") == 64000
    assert "max_tokens" not in body
    assert "temperature" not in body  # reasoning models don't accept it


def test_submit_openai_gpt41_omits_reasoning_effort():
    """gpt-4.1 doesn't support reasoning_effort — sending it would 400."""
    client_mock = MagicMock()
    client_mock.files.create.return_value = SimpleNamespace(id="file_x")
    client_mock.batches.create.return_value = SimpleNamespace(id="batch_x")

    chapters = [{"chapter_id": "c1", "marked_text": "hello"}]
    with patch("app.batch_providers._openai_client", return_value=client_mock):
        _submit_openai(
            model="gpt-4.1",
            chapters=chapters,
            target_language="Swedish",
            glossary=None,
            api_key="sk-fake",
        )

    bodies = _capture_uploaded_jsonl(client_mock)
    body = bodies[0]["body"]
    assert "reasoning_effort" not in body, (
        "gpt-4.1 must NOT receive reasoning_effort (API rejects it)"
    )
    assert body.get("max_tokens") == 32768
    assert "temperature" in body


# ── 4. _fetch_openai truncation detection ────────────────────────────────────

def _make_openai_batch_response_file(entries: list[dict]) -> bytes:
    """Build NDJSON bytes mimicking OpenAI's batch output file format."""
    lines = []
    for e in entries:
        lines.append(json.dumps(e))
    return "\n".join(lines).encode("utf-8")


def _stub_openai_client_with_entries(entries: list[dict]):
    file_id = "file_out"
    output_bytes = _make_openai_batch_response_file(entries)
    client = MagicMock()
    client.batches.retrieve.return_value = SimpleNamespace(
        output_file_id=file_id, error_file_id=None,
    )
    client.files.content.return_value = SimpleNamespace(content=output_bytes)
    return client


def test_fetch_openai_length_finish_reason_is_truncated():
    """finish_reason='length' must not land in text_by_custom_id."""
    entries = [
        {
            "custom_id": "ch_001",
            "response": {
                "status_code": 200,
                "body": {
                    "choices": [{
                        "message": {"content": "partial output"},
                        "finish_reason": "length",
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 64000},
                },
            },
            "error": None,
        },
        {
            "custom_id": "ch_002",
            "response": {
                "status_code": 200,
                "body": {
                    "choices": [{
                        "message": {"content": "full translation"},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 200},
                },
            },
            "error": None,
        },
    ]
    client = _stub_openai_client_with_entries(entries)
    with patch("app.batch_providers._openai_client", return_value=client):
        result = _fetch_openai("batch_x", "sk-fake")

    assert "ch_001" in result.truncated_custom_ids
    assert result.truncated_count == 1
    assert "ch_001" not in result.text_by_custom_id
    assert result.text_by_custom_id.get("ch_002") == "full translation"


def test_fetch_openai_stop_finish_reason_is_success():
    """Sanity: regular stop must keep working as before."""
    entries = [{
        "custom_id": "ch_001",
        "response": {
            "status_code": 200,
            "body": {
                "choices": [{
                    "message": {"content": "done"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        },
        "error": None,
    }]
    client = _stub_openai_client_with_entries(entries)
    with patch("app.batch_providers._openai_client", return_value=client):
        result = _fetch_openai("batch_x", "sk-fake")

    assert result.truncated_count == 0
    assert result.text_by_custom_id["ch_001"] == "done"


# ── 5. _fetch_anthropic truncation detection ─────────────────────────────────

def _make_anthropic_result(cid: str, *, text: str, stop_reason: str = "end_turn"):
    """Minimal mock of an Anthropic batch result entry."""
    usage = SimpleNamespace(input_tokens=10, output_tokens=5)
    msg = SimpleNamespace(
        content=[SimpleNamespace(text=text)],
        usage=usage,
        model="claude-sonnet-4-6",
        stop_reason=stop_reason,
    )
    inner = SimpleNamespace(type="succeeded", message=msg)
    return SimpleNamespace(custom_id=cid, result=inner)


def test_fetch_anthropic_max_tokens_stop_reason_is_truncated():
    """Anthropic's stop_reason='max_tokens' signals truncation. Must be
    flagged so finalize's fail-policy guard catches it."""
    client = MagicMock()
    batches_api = MagicMock()
    batches_api.results.return_value = iter([
        _make_anthropic_result("ch_001", text="partial", stop_reason="max_tokens"),
        _make_anthropic_result("ch_002", text="complete", stop_reason="end_turn"),
    ])
    client.beta.messages.batches = batches_api
    client.messages.batches = batches_api  # cover both SDK shapes

    with patch("app.batch_providers._anthropic_client", return_value=client), \
         patch("app.batch_providers._anthropic_batches_api", return_value=batches_api):
        result = _fetch_anthropic("batch_x", "fake-key")

    assert "ch_001" in result.truncated_custom_ids
    assert "ch_001" not in result.text_by_custom_id
    assert result.text_by_custom_id.get("ch_002") == "complete"


def test_fetch_anthropic_end_turn_is_not_truncated():
    """Sanity: normal end_turn must NOT trip the truncated flag."""
    client = MagicMock()
    batches_api = MagicMock()
    batches_api.results.return_value = iter([
        _make_anthropic_result("ch_001", text="ok", stop_reason="end_turn"),
    ])
    client.messages.batches = batches_api

    with patch("app.batch_providers._anthropic_client", return_value=client), \
         patch("app.batch_providers._anthropic_batches_api", return_value=batches_api):
        result = _fetch_anthropic("batch_x", "fake-key")

    assert result.truncated_count == 0
    assert result.text_by_custom_id["ch_001"] == "ok"


def test_fetch_anthropic_reads_past_thinking_blocks_in_either_sdk_shape():
    """Field report 2026-10-28: an Opus 5 batch with thinking ON came back with
    `thinking` blocks. The SDK a local build bundles (0.40) parses them as text
    blocks whose `.text` is None, and the join raised TypeError — the whole
    74-chapter batch unreadable. A current SDK gives them no `.text` at all.
    Both shapes must yield just the visible text."""
    usage = SimpleNamespace(input_tokens=10, output_tokens=5)
    content = [
        SimpleNamespace(type="thinking", text=None, thinking="hmm"),   # SDK 0.40
        SimpleNamespace(type="thinking", thinking="more"),             # current SDK
        SimpleNamespace(type="text", text="the translation"),
    ]
    msg = SimpleNamespace(content=content, usage=usage, model="claude-opus-5",
                          stop_reason="end_turn")
    batches_api = MagicMock()
    batches_api.results.return_value = iter([SimpleNamespace(
        custom_id="ch_001", result=SimpleNamespace(type="succeeded", message=msg))])
    with patch("app.batch_providers._anthropic_client", return_value=MagicMock()), \
         patch("app.batch_providers._anthropic_batches_api", return_value=batches_api):
        result = _fetch_anthropic("batch_x", "fake-key")
    assert result.text_by_custom_id["ch_001"] == "the translation"


# ── 6. Realtime normalizer (translator._acompletion_with_backoff) ────────────
#
# D-085 follow-up (2026-06-18): the batch submitters strip temperature for
# reasoning models, but the realtime path (translate, polish, critic, rescue)
# went through translator._acompletion_with_backoff with no such guard.
# litellm RAISES for o-series temp!=1 but silently forwards temperature for
# GPT-5.x → OpenAI 400. _normalize_openai_reasoning_kwargs closes that gap.

from app.translator import _normalize_openai_reasoning_kwargs


@pytest.mark.parametrize("model_id", ["o3", "o1", "o4-mini", "gpt-5.4",
                                      "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.5"])
def test_realtime_normalizer_strips_temperature_for_reasoning_models(model_id):
    """Reasoning models reject a non-default temperature when reasoning is on.
    The normalizer drops temperature/top_p and pins reasoning_effort='low'."""
    kwargs = {"model": model_id, "temperature": 0.3, "max_tokens": 16000}
    _normalize_openai_reasoning_kwargs(model_id, kwargs)
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs
    assert kwargs["reasoning_effort"] == "low"


def test_realtime_normalizer_strips_critic_zero_temperature():
    """The critic hardcodes temperature=0; on a reasoning model that is also
    rejected (0 != 1). The normalizer must strip it there too."""
    kwargs = {"model": "gpt-5.5", "temperature": 0}
    _normalize_openai_reasoning_kwargs("gpt-5.5", kwargs)
    assert "temperature" not in kwargs
    assert kwargs["reasoning_effort"] == "low"


@pytest.mark.parametrize("model_id", ["gpt-4.1", "gpt-4.1-mini",
                                      "claude-opus-4-8",
                                      "gemini/gemini-3.1-pro-preview",
                                      "mistral/mistral-large-latest"])
def test_realtime_normalizer_keeps_temperature_for_non_reasoning_models(model_id):
    """Non-reasoning models accept temperature — the normalizer is a no-op
    and never injects reasoning_effort (which they'd reject)."""
    kwargs = {"model": model_id, "temperature": 0.3}
    _normalize_openai_reasoning_kwargs(model_id, kwargs)
    assert kwargs["temperature"] == 0.3
    assert "reasoning_effort" not in kwargs


def test_realtime_normalizer_preserves_explicit_reasoning_effort():
    """If a caller already set reasoning_effort, don't clobber it."""
    kwargs = {"model": "o3", "temperature": 0.3, "reasoning_effort": "high"}
    _normalize_openai_reasoning_kwargs("o3", kwargs)
    assert kwargs["reasoning_effort"] == "high"
    assert "temperature" not in kwargs


# ── Provider-prefixed id classification (Fas 3 / finding D) ──────────────────

@pytest.mark.parametrize("model_id", ["openai/o3", "openai/gpt-5.4",
                                      "OpenAI/GPT-5.5", "openai/o4-mini"])
def test_reasoning_classification_is_prefix_agnostic(model_id):
    """A leading 'openai/' provider prefix (or odd casing) must classify the
    same as the bare id — otherwise the normalizer no-ops and temperature
    reaches a reasoning model that 400s."""
    assert _openai_uses_max_completion_tokens(model_id) is True
    kwargs = {"model": model_id, "temperature": 0.3, "max_tokens": 16000}
    _normalize_openai_reasoning_kwargs(model_id, kwargs)
    assert "temperature" not in kwargs
    assert kwargs["reasoning_effort"] == "low"


def test_prefixed_non_reasoning_model_still_keeps_temperature():
    """'openai/gpt-4.1' is non-reasoning even with the prefix — no-op."""
    kwargs = {"model": "openai/gpt-4.1", "temperature": 0.3}
    _normalize_openai_reasoning_kwargs("openai/gpt-4.1", kwargs)
    assert kwargs["temperature"] == 0.3
    assert "reasoning_effort" not in kwargs
