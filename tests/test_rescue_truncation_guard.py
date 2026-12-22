"""Single-block rescue/polish calls must discard truncated responses.

Audit K3: all four realtime single-block paths (translate rescue,
self-correct, plaintext fallback, polish rescue) sent max_tokens=4096 and
never read finish_reason. A response cut at the output cap passes the
emptiness checks and lands in the final EPUB as silent content loss —
worst for polish, which replaces an already-good draft. The batch paths
have had this guard since D-084/D-117; this closes the realtime gap.

Truncated → the function returns None, so the caller's cascade
(self-correct → plaintext → EPYX-UNTRANSLATED) or the keep-the-draft
polish path engages.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app import translator


def _resp(content: str, finish: str = "stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content),
        finish_reason=finish,
    )])


def _patched(response):
    return patch.object(
        translator, "_acompletion_with_backoff",
        AsyncMock(return_value=response),
    )


# ── truncated responses are discarded ────────────────────────────────────────


def test_translate_single_block_discards_truncated():
    async def _run():
        with _patched(_resp("Halv översättning som klipptes mitt i en", "length")):
            return await translator._translate_single_block(
                "<em>some text</em>", "svenska", "claude-sonnet-4-6", None)
    assert asyncio.run(_run()) is None


def test_self_correct_discards_truncated():
    async def _run():
        with _patched(_resp("<em>halvt försök", "length")):
            return await translator._translate_single_block_self_correct(
                "<em>some text</em>", "<em>bad", "mismatched tag",
                "svenska", "claude-sonnet-4-6", None)
    assert asyncio.run(_run()) is None


def test_plaintext_fallback_discards_truncated():
    async def _run():
        with _patched(_resp("Halv text som klipptes", "length")):
            return await translator._translate_single_block_plaintext(
                "<em>some text</em>", "svenska", "claude-sonnet-4-6", None)
    assert asyncio.run(_run()) is None


def test_polish_single_block_discards_truncated():
    """The worst case: polish output replaces an already-good draft and has
    no omission guard downstream — a truncated response must never be
    returned to the caller."""
    async def _run():
        with _patched(_resp("Polerad text som klipptes mitt", "length")):
            return await translator._polish_single_block(
                "Översatt utkast.", "svenska", "standard",
                "claude-sonnet-4-6", None)
    assert asyncio.run(_run()) is None


def test_polish_single_block_discards_anthropic_max_tokens_spelling():
    """Some LiteLLM paths surface Anthropic's stop_reason spelling."""
    async def _run():
        with _patched(_resp("Polerad text", "max_tokens")):
            return await translator._polish_single_block(
                "Översatt utkast.", "svenska", "standard",
                "claude-sonnet-4-6", None)
    assert asyncio.run(_run()) is None


# ── control: clean responses still pass through ──────────────────────────────


@pytest.mark.parametrize("func,args", [
    (translator._translate_single_block,
     ("<em>x</em>", "svenska", "claude-sonnet-4-6", None)),
    (translator._translate_single_block_self_correct,
     ("<em>x</em>", "<em>bad", "err", "svenska", "claude-sonnet-4-6", None)),
    (translator._translate_single_block_plaintext,
     ("<em>x</em>", "svenska", "claude-sonnet-4-6", None)),
])
def test_clean_response_passes_through(func, args):
    async def _run():
        with _patched(_resp("<em>Ren översättning</em>", "stop")):
            return await func(*args)
    assert asyncio.run(_run()) == "<em>Ren översättning</em>"


def test_polish_clean_response_passes_through():
    async def _run():
        with _patched(_resp("Polerad mening.", "stop")):
            return await translator._polish_single_block(
                "Översatt utkast.", "svenska", "standard",
                "claude-sonnet-4-6", None)
    assert asyncio.run(_run()) == "Polerad mening."


def test_missing_finish_reason_is_not_treated_as_truncated():
    """Defensive: providers that omit finish_reason ('?' from the helper)
    must not have their responses discarded."""
    resp = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="<em>Text</em>"),
        finish_reason=None,
    )])
    async def _run():
        with _patched(resp):
            return await translator._translate_single_block(
                "<em>x</em>", "svenska", "claude-sonnet-4-6", None)
    assert asyncio.run(_run()) == "<em>Text</em>"
