"""_translate_single_block retries transient content-filter empties + bloat.

Gemini's content filter blocks a block probabilistically (empty candidate,
finish_reason=content_filter); a plain retry clears it. Output bloat (>2x) is
likewise a one-off. These must be retried before the caller stamps the block
EPYX-UNTRANSLATED — otherwise a single blocked call leaves source language in
the finished book. Rate-limits and truncation must NOT be retried here.

See docs/GEMINI_CONTENT_FILTER_INVESTIGATION.md (session 139).
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import litellm

from app.translator import (
    _translate_single_block, _RESCUE_CONTENT_FILTER_RETRIES, _ensure_litellm,
)

# Real operation populates _PROVIDER_ERRORS (incl. RateLimitError) inside
# _acompletion_with_backoff; these tests mock that out, so prime it directly.
_ensure_litellm()


def _resp(content, finish="stop"):
    """Minimal stand-in for a LiteLLM ModelResponse."""
    return SimpleNamespace(
        choices=[SimpleNamespace(
            finish_reason=finish,
            message=SimpleNamespace(content=content),
        )],
    )


def _run(side_effect):
    mock = AsyncMock(side_effect=side_effect)
    with patch("app.translator._acompletion_with_backoff", new=mock):
        out = asyncio.run(_translate_single_block(
            "<p>The cat sat on the mat in the warm afternoon sun.</p>",
            "Slovenian", "gemini/gemini-2.5-flash", None,
        ))
    return out, mock.call_count


SLOVENE = "<p>Mačka je sedela na preprogi v toplem popoldanskem soncu.</p>"


def test_empty_then_valid_is_retried():
    # content-filter empty on the first call, success on the second.
    out, calls = _run([_resp(""), _resp(SLOVENE)])
    assert out is not None and "Mačka" in out
    assert calls == 2


def test_all_empty_gives_up_after_bounded_retries():
    # Persistent block: every attempt empty -> None after the retry budget.
    out, calls = _run([_resp("")] * (_RESCUE_CONTENT_FILTER_RETRIES + 2))
    assert out is None
    assert calls == _RESCUE_CONTENT_FILTER_RETRIES + 1  # initial + retries


def test_bloated_then_valid_is_retried():
    # >2x output (hallucination) on the first call, normal on the second.
    bloat = "<p>" + ("zelo dolg ponavljajoč se nesmisel " * 12) + "</p>"
    out, calls = _run([_resp(bloat), _resp(SLOVENE)])
    assert out is not None and "Mačka" in out
    assert calls == 2


def test_rate_limit_is_not_retried():
    # A rate-limit must abort the single-block path immediately (D-163 owns the
    # abort), never spin the content-filter retry loop.
    err = litellm.RateLimitError(
        message="429", llm_provider="gemini", model="gemini-2.5-flash")
    out, calls = _run(err)
    assert out is None
    assert calls == 1


def test_valid_first_call_no_extra_calls():
    out, calls = _run([_resp(SLOVENE)])
    assert out is not None and "Mačka" in out
    assert calls == 1
