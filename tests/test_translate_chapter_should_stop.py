"""Tests for batch-level cancellation in translate_chapter (D-012).

should_stop fires after each _translate_batch call. When it returns True
the batch loop breaks early — partial translations still apply to the
blocks that completed, and the function returns without raising.

Both _translate_batch (main loop) and _translate_single_block (phase-2
rescue fallback) are mocked so no real LLM calls are made.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from unittest.mock import patch

from app.translator import _MAX_BLOCKS_PER_BATCH, translate_chapter


# ── helpers ───────────────────────────────────────────────────────────────────

def _xhtml_with_paragraphs(n: int) -> bytes:
    """Minimal XHTML with n <p> elements, all with translatable text."""
    paras = "\n".join(f"    <p>Paragraph {i}.</p>" for i in range(n))
    return (
        "<?xml version='1.0' encoding='utf-8'?>\n"
        "<!DOCTYPE html>\n"
        "<html xmlns='http://www.w3.org/1999/xhtml'><body>\n"
        f"{paras}\n"
        "</body></html>"
    ).encode()


def _fake_batch_result(batch: list[dict], *_args, **_kwargs) -> list[dict]:
    return [{"id": b["id"], "html": f"<em>{b['html']}</em>"} for b in batch]


@contextmanager
def _patch_llm():
    """Patch both LLM-touching functions in translate_chapter."""
    with patch("app.translator._translate_batch", side_effect=_fake_batch_result) as mb, \
         patch("app.translator._translate_single_block", return_value=None) as ms:
        yield mb, ms


_KWARGS = dict(
    target_language="Swedish",
    model="mistral/mistral-small-latest",
    glossary=None,
    prev_summary="",
)


# ── tests ─────────────────────────────────────────────────────────────────────

class TestShouldStop:
    """Batch loop stops early when should_stop returns True."""

    def test_no_should_stop_runs_all_batches(self):
        """Baseline: without should_stop, all batches run."""
        n_blocks = _MAX_BLOCKS_PER_BATCH * 3  # 3 full batches
        xhtml = _xhtml_with_paragraphs(n_blocks)
        call_count = 0

        async def counting_batch(batch, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return _fake_batch_result(batch)

        async def run():
            with patch("app.translator._translate_batch", side_effect=counting_batch), \
                 patch("app.translator._translate_single_block", return_value=None):
                await translate_chapter(xhtml_bytes=xhtml, **_KWARGS)

        asyncio.run(run())
        assert call_count == 3

    def test_should_stop_after_first_batch_halts_loop(self):
        """should_stop returning True after batch 1 prevents batches 2 and 3."""
        n_blocks = _MAX_BLOCKS_PER_BATCH * 3
        xhtml = _xhtml_with_paragraphs(n_blocks)

        batch_calls = 0
        stop_calls = 0

        async def counting_batch(batch, *args, **kwargs):
            nonlocal batch_calls
            batch_calls += 1
            return _fake_batch_result(batch)

        async def stop_after_first() -> bool:
            nonlocal stop_calls
            stop_calls += 1
            return stop_calls >= 1

        async def run():
            with patch("app.translator._translate_batch", side_effect=counting_batch), \
                 patch("app.translator._translate_single_block", return_value=None):
                await translate_chapter(
                    xhtml_bytes=xhtml, **_KWARGS, should_stop=stop_after_first
                )

        asyncio.run(run())
        assert batch_calls == 1
        assert stop_calls == 1

    def test_should_stop_after_second_batch(self):
        """should_stop returning True after batch 2 prevents only batch 3."""
        n_blocks = _MAX_BLOCKS_PER_BATCH * 3
        xhtml = _xhtml_with_paragraphs(n_blocks)

        batch_calls = 0
        stop_calls = 0

        async def counting_batch(batch, *args, **kwargs):
            nonlocal batch_calls
            batch_calls += 1
            return _fake_batch_result(batch)

        async def stop_after_second() -> bool:
            nonlocal stop_calls
            stop_calls += 1
            return stop_calls >= 2

        async def run():
            with patch("app.translator._translate_batch", side_effect=counting_batch), \
                 patch("app.translator._translate_single_block", return_value=None):
                await translate_chapter(
                    xhtml_bytes=xhtml, **_KWARGS, should_stop=stop_after_second
                )

        asyncio.run(run())
        assert batch_calls == 2
        assert stop_calls == 2

    def test_should_stop_never_true_runs_all(self):
        """should_stop always returning False behaves identically to no should_stop."""
        n_blocks = _MAX_BLOCKS_PER_BATCH * 2
        xhtml = _xhtml_with_paragraphs(n_blocks)
        call_count = 0

        async def counting_batch(batch, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return _fake_batch_result(batch)

        async def never_stop() -> bool:
            return False

        async def run():
            with patch("app.translator._translate_batch", side_effect=counting_batch), \
                 patch("app.translator._translate_single_block", return_value=None):
                await translate_chapter(
                    xhtml_bytes=xhtml, **_KWARGS, should_stop=never_stop
                )

        asyncio.run(run())
        assert call_count == 2

    def test_early_stop_returns_valid_xhtml(self):
        """Even when should_stop fires, the return value is valid (not None/exception)."""
        n_blocks = _MAX_BLOCKS_PER_BATCH * 3
        xhtml = _xhtml_with_paragraphs(n_blocks)

        async def stop_immediately() -> bool:
            return True

        async def run():
            with patch("app.translator._translate_batch", side_effect=_fake_batch_result), \
                 patch("app.translator._translate_single_block", return_value=None):
                return await translate_chapter(
                    xhtml_bytes=xhtml, **_KWARGS, should_stop=stop_immediately
                )

        xhtml_out, summary_out, _report = asyncio.run(run())
        assert isinstance(xhtml_out, str)
        assert isinstance(summary_out, str)

    def test_cancel_does_not_fire_perblock_rescue_flood(self):
        """Regression (HIGH #1, session 137): cancelling mid-chapter must NOT
        trigger the phase-2 per-block rescue. Each abandoned block would
        otherwise cost one realtime LLM call — turning a Cancel into a flood of
        paid calls (the exact bug: 'cancel' converted the cheap batched
        remainder into hundreds of per-block rescue calls). Abandoned blocks are
        marked EPYX-UNTRANSLATED instead (no LLM) so resume/recover can finish
        them later.
        """
        n_blocks = _MAX_BLOCKS_PER_BATCH * 3  # 3 batches; cancel after batch 1
        xhtml = _xhtml_with_paragraphs(n_blocks)

        async def stop_after_first() -> bool:
            return True  # cancel as soon as the first batch completes

        async def run():
            with patch("app.translator._translate_batch", side_effect=_fake_batch_result), \
                 patch("app.translator._translate_single_block", return_value=None) as rescue, \
                 patch("app.translator._translate_single_block_self_correct", return_value=None) as sc, \
                 patch("app.translator._translate_single_block_plaintext", return_value=None) as pt:
                out, _summary, _report = await translate_chapter(
                    xhtml_bytes=xhtml, **_KWARGS, should_stop=stop_after_first
                )
                return out, rescue, sc, pt

        out, rescue, sc, pt = asyncio.run(run())
        # The whole point: zero paid per-block rescue calls of any flavour.
        rescue.assert_not_called()
        sc.assert_not_called()
        pt.assert_not_called()
        # Abandoned blocks are flagged (not silently left as untranslated source).
        assert "EPYX-UNTRANSLATED" in out and "data-epyx-untranslated" in out

    def test_single_batch_chapter_stop_fires_once(self):
        """For a chapter fitting in one batch, should_stop is called once."""
        n_blocks = _MAX_BLOCKS_PER_BATCH - 1
        xhtml = _xhtml_with_paragraphs(n_blocks)

        batch_calls = 0
        stop_calls = 0

        async def counting_batch(batch, *args, **kwargs):
            nonlocal batch_calls
            batch_calls += 1
            return _fake_batch_result(batch)

        async def counting_stop() -> bool:
            nonlocal stop_calls
            stop_calls += 1
            return False

        async def run():
            with patch("app.translator._translate_batch", side_effect=counting_batch), \
                 patch("app.translator._translate_single_block", return_value=None):
                await translate_chapter(
                    xhtml_bytes=xhtml, **_KWARGS, should_stop=counting_stop
                )

        asyncio.run(run())
        assert batch_calls == 1
        assert stop_calls == 1
