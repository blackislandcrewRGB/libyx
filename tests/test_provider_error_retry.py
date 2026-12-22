"""Regression tests: retry loops only catch provider errors, not code bugs.

Before this fix, _translate_batch and _polish_batch used a broad
`except Exception` that swallowed TypeError/AttributeError from code bugs.
Now only _PROVIDER_ERRORS are caught; everything else propagates.

Each test:
  - Patches _request_translations / _request_polish to raise a specific exception.
  - Asserts that provider errors are retried (exhausted → return None).
  - Asserts that code bugs propagate immediately out of the retry loop.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import litellm
import pytest

from app.translator import (
    _polish_batch,
    _polish_single_block,
    _translate_batch,
    _translate_single_block,
    _translate_single_block_plaintext,
    _translate_single_block_self_correct,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _batch(n: int = 2) -> list[dict]:
    """Minimal batch payload — just enough structure for the retry loop."""
    return [{"id": i, "html": f"<p>Block {i}</p>"} for i in range(n)]


def _run(coro):
    return asyncio.run(coro)


# ── _translate_batch: provider errors ────────────────────────────────────────

class TestTranslateBatchProviderErrors:
    """Provider errors should be caught, logged as WARNING, and retried.

    Uses a 1-block batch to avoid the split-fallback path — with a single
    block, _translate_batch returns None immediately after exhausting retries
    without recursing into sub-batches.
    """

    def _call(self, exc_instance):
        mock = AsyncMock(side_effect=exc_instance)
        with patch("app.translator._request_translations", mock):
            result = _run(
                _translate_batch(_batch(1), "Swedish", "claude-sonnet-4-6", None, "")
            )
        return result, mock.call_count

    def test_rate_limit_error_retried_and_returns_none(self):
        exc = litellm.RateLimitError(
            message="rate limit", llm_provider="anthropic", model="claude-3"
        )
        result, calls = self._call(exc)
        assert result is None
        assert calls == 3  # initial + _MAX_RETRIES=2

    def test_service_unavailable_retried(self):
        exc = litellm.ServiceUnavailableError(
            message="503", llm_provider="anthropic", model="claude-3"
        )
        result, calls = self._call(exc)
        assert result is None
        assert calls == 3

    def test_timeout_retried(self):
        exc = litellm.Timeout(
            message="timeout", llm_provider="anthropic", model="claude-3"
        )
        result, calls = self._call(exc)
        assert result is None
        assert calls == 3

    def test_httpx_error_retried(self):
        exc = httpx.ConnectError("connection refused")
        result, calls = self._call(exc)
        assert result is None
        assert calls == 3

    def test_api_connection_error_retried(self):
        exc = litellm.APIConnectionError(
            message="conn error", llm_provider="anthropic", model="claude-3"
        )
        result, calls = self._call(exc)
        assert result is None
        assert calls == 3


# ── _translate_batch: code bugs propagate ────────────────────────────────────

class TestTranslateBatchCodeBugsPropagate:
    """Non-provider exceptions must propagate immediately, not be swallowed."""

    def _call_raises(self, exc_instance):
        mock = AsyncMock(side_effect=exc_instance)
        with patch("app.translator._request_translations", mock):
            with pytest.raises(type(exc_instance)):
                _run(
                    _translate_batch(_batch(1), "Swedish", "claude-sonnet-4-6", None, "")
                )
        return mock.call_count

    def test_type_error_propagates(self):
        calls = self._call_raises(TypeError("unexpected type in retry path"))
        assert calls == 1  # no retry

    def test_attribute_error_propagates(self):
        calls = self._call_raises(AttributeError("'NoneType' object has no attribute 'x'"))
        assert calls == 1

    def test_key_error_propagates(self):
        calls = self._call_raises(KeyError("missing key"))
        assert calls == 1

    def test_value_error_propagates(self):
        calls = self._call_raises(ValueError("unexpected value"))
        assert calls == 1


# ── _polish_batch: provider errors ───────────────────────────────────────────

class TestPolishBatchProviderErrors:
    """Same guarantees as translate, on the polish retry loop.
    Uses a 1-block batch to avoid the split-fallback path."""

    def _call(self, exc_instance):
        mock = AsyncMock(side_effect=exc_instance)
        with patch("app.translator._request_polish", mock):
            result = _run(
                _polish_batch(
                    _batch(1), "Swedish", "standard", "claude-sonnet-4-6",
                    None, "",
                )
            )
        return result, mock.call_count

    def test_rate_limit_error_retried(self):
        exc = litellm.RateLimitError(
            message="rate limit", llm_provider="anthropic", model="claude-3"
        )
        result, calls = self._call(exc)
        assert result is None
        assert calls == 3

    def test_internal_server_error_retried(self):
        exc = litellm.InternalServerError(
            message="500", llm_provider="anthropic", model="claude-3"
        )
        result, calls = self._call(exc)
        assert result is None
        assert calls == 3

    def test_httpx_read_timeout_retried(self):
        exc = httpx.ReadTimeout("timed out")
        result, calls = self._call(exc)
        assert result is None
        assert calls == 3


# ── _polish_batch: code bugs propagate ───────────────────────────────────────

class TestPolishBatchCodeBugsPropagate:
    def _call_raises(self, exc_instance):
        mock = AsyncMock(side_effect=exc_instance)
        with patch("app.translator._request_polish", mock):
            with pytest.raises(type(exc_instance)):
                _run(
                    _polish_batch(
                        _batch(1), "Swedish", "standard", "claude-sonnet-4-6",
                        None, "",
                    )
                )
        return mock.call_count

    def test_type_error_propagates(self):
        calls = self._call_raises(TypeError("tuple + str bug"))
        assert calls == 1

    def test_attribute_error_propagates(self):
        calls = self._call_raises(AttributeError("NoneType"))
        assert calls == 1


# ── leaf functions: provider errors → None, code bugs propagate ──────────────
#
# These single-call leaf functions don't retry; they return None on provider
# errors and let code bugs propagate (same guarantee as the batch retry loops
# established in 86f0fef, applied here at leaf level).

_PATCH = "app.translator._acompletion_with_backoff"
_RATE_LIMIT = litellm.RateLimitError(
    message="rate limit", llm_provider="anthropic", model="claude-3"
)


class TestTranslateSingleBlockLeaf:
    """_translate_single_block: provider error → None, code bug → propagates."""

    def _call(self, exc):
        mock = AsyncMock(side_effect=exc)
        with patch(_PATCH, mock):
            result = _run(
                _translate_single_block("<em>test</em>", "Swedish", "claude-sonnet-4-6", None)
            )
        return result, mock.call_count

    def _call_raises(self, exc):
        mock = AsyncMock(side_effect=exc)
        with patch(_PATCH, mock):
            with pytest.raises(type(exc)):
                _run(
                    _translate_single_block("<em>test</em>", "Swedish", "claude-sonnet-4-6", None)
                )
        return mock.call_count

    def test_rate_limit_returns_none(self):
        result, calls = self._call(_RATE_LIMIT)
        assert result is None
        assert calls == 1

    def test_type_error_propagates(self):
        calls = self._call_raises(TypeError("unexpected type in leaf"))
        assert calls == 1

    def test_attribute_error_propagates(self):
        calls = self._call_raises(AttributeError("NoneType.x"))
        assert calls == 1


class TestTranslateSingleBlockSelfCorrectLeaf:
    """_translate_single_block_self_correct: provider error → None, code bug → propagates."""

    def _call(self, exc):
        mock = AsyncMock(side_effect=exc)
        with patch(_PATCH, mock):
            result = _run(
                _translate_single_block_self_correct(
                    "<em>orig</em>", "<em>bad</em>", "XMLSyntaxError",
                    "Swedish", "claude-sonnet-4-6", None,
                )
            )
        return result, mock.call_count

    def _call_raises(self, exc):
        mock = AsyncMock(side_effect=exc)
        with patch(_PATCH, mock):
            with pytest.raises(type(exc)):
                _run(
                    _translate_single_block_self_correct(
                        "<em>orig</em>", "<em>bad</em>", "XMLSyntaxError",
                        "Swedish", "claude-sonnet-4-6", None,
                    )
                )
        return mock.call_count

    def test_rate_limit_returns_none(self):
        result, calls = self._call(_RATE_LIMIT)
        assert result is None
        assert calls == 1

    def test_type_error_propagates(self):
        calls = self._call_raises(TypeError("unexpected type in self-correct"))
        assert calls == 1


class TestTranslateSingleBlockPlaintextLeaf:
    """_translate_single_block_plaintext: provider error → None, code bug → propagates."""

    def _call(self, exc):
        mock = AsyncMock(side_effect=exc)
        with patch(_PATCH, mock):
            result = _run(
                _translate_single_block_plaintext(
                    "<em>original</em>", "Swedish", "claude-sonnet-4-6", None,
                )
            )
        return result, mock.call_count

    def _call_raises(self, exc):
        mock = AsyncMock(side_effect=exc)
        with patch(_PATCH, mock):
            with pytest.raises(type(exc)):
                _run(
                    _translate_single_block_plaintext(
                        "<em>original</em>", "Swedish", "claude-sonnet-4-6", None,
                    )
                )
        return mock.call_count

    def test_rate_limit_returns_none(self):
        result, calls = self._call(_RATE_LIMIT)
        assert result is None
        assert calls == 1

    def test_type_error_propagates(self):
        calls = self._call_raises(TypeError("unexpected type in plaintext"))
        assert calls == 1


class TestPolishSingleBlockLeaf:
    """_polish_single_block: provider error → None, code bug → propagates."""

    def _call(self, exc):
        mock = AsyncMock(side_effect=exc)
        with patch(_PATCH, mock):
            result = _run(
                _polish_single_block(
                    "<em>test</em>", "Swedish", "standard", "claude-sonnet-4-6", None,
                )
            )
        return result, mock.call_count

    def _call_raises(self, exc):
        mock = AsyncMock(side_effect=exc)
        with patch(_PATCH, mock):
            with pytest.raises(type(exc)):
                _run(
                    _polish_single_block(
                        "<em>test</em>", "Swedish", "standard", "claude-sonnet-4-6", None,
                    )
                )
        return mock.call_count

    def test_rate_limit_returns_none(self):
        result, calls = self._call(_RATE_LIMIT)
        assert result is None
        assert calls == 1

    def test_type_error_propagates(self):
        calls = self._call_raises(TypeError("unexpected type in polish leaf"))
        assert calls == 1

    def test_attribute_error_propagates(self):
        calls = self._call_raises(AttributeError("NoneType.choices"))
        assert calls == 1
