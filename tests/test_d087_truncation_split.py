"""D-087 (2026-05-19) regression test: immediate split on realtime truncation.

Before this fix, _translate_batch retried the same block-batch up to
_MAX_RETRIES times before splitting. When the model hits max_tokens
(finish_reason=length) the output is deterministic — same input gives the
same truncated output — so retries are wasted, costing 5-6 min per chapter.

Fix: _post_blocks_to_llm raises _TruncatedBatch on finish_reason=length.
_translate_batch catches it and breaks immediately to the split path,
skipping all remaining retries.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.translator import _TruncatedBatch, _translate_batch


def _make_response(*, finish_reason: str, content: str = "", tokens: int = 16000):
    usage = MagicMock()
    usage.completion_tokens = tokens
    usage.prompt_tokens = 100
    choice = MagicMock()
    choice.message.content = content
    choice.finish_reason = finish_reason
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = usage
    return resp


def _make_batch(n: int) -> list[dict]:
    return [{"id": i, "html": f"<p>block {i}</p>"} for i in range(n)]


def _good_response(blocks: list[dict]) -> MagicMock:
    """Return a well-formed translations response for the given blocks."""
    import json
    translations = [{"id": b["id"], "html": f"<p>translated {b['id']}</p>"}
                    for b in blocks]
    content = json.dumps({"translations": translations})
    return _make_response(finish_reason="stop", content=content)


# ── 1. _TruncatedBatch is raised on finish_reason=length ─────────────────────

def test_truncated_batch_exception_raised_on_length():
    """_post_blocks_to_llm must raise _TruncatedBatch when finish_reason=length,
    not return None. This is what lets _translate_batch skip retries."""
    from app.translator import _post_blocks_to_llm

    truncated_resp = _make_response(finish_reason="length", content="")

    async def _run():
        with patch("app.translator._acompletion_with_backoff",
                   new_callable=AsyncMock, return_value=truncated_resp), \
             patch("app.translator._usage_log_ctx") as ctx_mock:
            ctx_mock.get.return_value = None
            with pytest.raises(_TruncatedBatch):
                await _post_blocks_to_llm(
                    [{"id": 0, "html": "<p>hi</p>"}],
                    system_text="translate",
                    model="deepseek/deepseek-v4-flash",
                    caller="_test",
                )

    asyncio.run(_run())


# ── 2. _translate_batch splits immediately on truncation, no retries ──────────

def test_translate_batch_splits_immediately_on_truncation():
    """When the LLM truncates, _translate_batch must split at once — it must
    NOT retry with the same blocks first (D-087 regression guard)."""
    batch = _make_batch(4)  # 4 blocks → split into 2+2
    call_count = 0

    async def fake_request(blocks, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        if len(blocks) == 4:
            # Simulate truncation on the full batch
            raise _TruncatedBatch("finish_reason=length completion_tokens=16000")
        # Each half succeeds
        return [{"id": b["id"], "html": f"<p>ok {b['id']}</p>"} for b in blocks]

    async def _run():
        with patch("app.translator._request_translations",
                   side_effect=fake_request):
            result = await _translate_batch(
                batch, "Swedish", "deepseek/deepseek-v4-flash", None, "",
            )
        return result

    result = asyncio.run(_run())

    # Full batch called once (truncated), then two halves = 3 total
    assert call_count == 3, (
        f"Expected 1 truncated attempt + 2 half-batch calls = 3, got {call_count}. "
        "If >3, retries happened before split — D-087 regression."
    )
    assert result is not None
    assert len(result) == 4


def test_translate_batch_retries_on_non_truncation_failure():
    """Sanity: provider errors (HTTPError, bad JSON) must still retry normally —
    only _TruncatedBatch triggers the early split."""
    batch = _make_batch(2)
    call_count = 0

    async def fake_request(blocks, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            return None  # simulates bad JSON / validation failure, not truncation
        return [{"id": b["id"], "html": f"<p>ok {b['id']}</p>"} for b in blocks]

    async def _run():
        with patch("app.translator._request_translations",
                   side_effect=fake_request):
            return await _translate_batch(
                batch, "Swedish", "some-model", None, "",
            )

    result = asyncio.run(_run())
    assert result is not None
    assert call_count == 3  # retried normally before succeeding
