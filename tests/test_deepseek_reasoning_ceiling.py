"""The output ceiling DeepSeek's thinking mode needs, and the clock that pairs
with it (D-387).

The measurement this file protects, from two runs of the SAME book on
consecutive days, same model, same `high`, same request body byte for byte:

    12 Aug   median 6 777 reasoning tokens/call, max 9 983   27/27 calls landed
    13 Aug   16 000 / 16 000 on every call                   job dead

and, on a small probe prompt run through this same code path on both dates:

    reasoning tokens on v4-pro     11 Aug      13 Aug
      low                             372       1 032
      high                            780       2 350

Roughly 3x more thinking for the same request, decided by the provider. The
share did NOT move (68% of the budget on 12 Aug, 68% in the rescued run), so
the model is doing the same thing at twice the volume — which is why the fix is
the ceiling and not the reasoning level. Measured remedy on the chapter that
died: it translated using 27 793 output tokens, 18 977 of them reasoning, i.e.
the thinking alone was larger than the whole 16000 ceiling.

Two things are deliberately NOT asserted here, because both are the provider's
to change: how much a given level reasons, and that 64000 is enough forever.
What is pinned is that the headroom exists only where it was measured, that
reasoning OFF keeps the old ceiling, and that the timeout can survive a call
that actually fills the ceiling.
"""
from __future__ import annotations

import pathlib
import re

import pytest

from app.translator import (
    _DEEPSEEK_REASONING_OUTPUT_TOKENS,
    _LITELLM_TIMEOUT_OVERRIDES,
    _MAX_OUTPUT_TOKENS,
    _max_output_tokens_for,
    _timeout_for,
    set_deepseek_effort,
)

REPO = pathlib.Path(__file__).resolve().parents[1]

PRO = "deepseek/deepseek-v4-pro"
FLASH = "deepseek/deepseek-v4-flash"
# DeepSeek echoes the bare id back (D4 in the provider investigation), and a
# resumed job can carry it, so the raise must not depend on the prefix.
BARE = "deepseek-v4-pro"

# Measured 2026-08-13 on v4-pro with thinking on: 27 793 output tokens in ~409s.
MEASURED_TOKENS_PER_SECOND = 68


@pytest.fixture(autouse=True)
def _reset_effort():
    """Every test declares its own level; none may leak into the next."""
    token = set_deepseek_effort("off")
    yield
    try:
        set_deepseek_effort("off")
    finally:
        pass
    token  # noqa: B018 - the fixture's own reset above is what matters


@pytest.mark.parametrize("level", ["low", "high", "max"])
@pytest.mark.parametrize("model", [PRO, FLASH, BARE])
def test_reasoning_on_gets_the_headroom(model: str, level: str) -> None:
    token = set_deepseek_effort(level)
    try:
        assert _max_output_tokens_for(model) == _DEEPSEEK_REASONING_OUTPUT_TOKENS
    finally:
        set_deepseek_effort("off")
        del token


@pytest.mark.parametrize("model", [PRO, FLASH, BARE])
def test_reasoning_off_keeps_the_old_ceiling(model: str) -> None:
    """The case that never needed the headroom keeps today's behaviour. With
    thinking disabled nothing competes with the answer for the budget, and a
    64000-token allowance would only widen the blast radius of a runaway."""
    set_deepseek_effort("off")
    assert _max_output_tokens_for(model) == _MAX_OUTPUT_TOKENS


@pytest.mark.parametrize(
    "model",
    ["gpt-5.6-terra", "claude-opus-4-8", "gemini/gemini-3.1-pro",
     "mistral/mistral-large-latest", "openrouter/deepseek/deepseek-v4-pro"],
)
def test_no_other_provider_is_widened(model: str) -> None:
    """Including an OpenRouter-hosted DeepSeek: that is someone else's ceiling,
    unmeasured, and a rejected max_tokens is a dead job rather than a slow one.
    The level is set to `high` so a leak would show up as a failure here."""
    token = set_deepseek_effort("high")
    try:
        assert _max_output_tokens_for(model) == _MAX_OUTPUT_TOKENS
    finally:
        set_deepseek_effort("off")
        del token


def test_a_custom_endpoint_keeps_its_own_tuning(monkeypatch) -> None:
    """An unknown local server is exactly the machine that cannot absorb a
    64000-token request — its tuning wins over the DeepSeek branch even if its
    id looks like a DeepSeek model, which a self-hosted copy's would."""
    import app.translator as tr

    class _Tuning:
        max_output_tokens = 2048
        max_blocks_per_batch = 8
        timeout_s = 600.0

    monkeypatch.setattr(tr, "tuning_for", lambda model_id: _Tuning())
    token = set_deepseek_effort("high")
    try:
        assert tr._max_output_tokens_for("custom/deepseek-v4-pro") == 2048
    finally:
        set_deepseek_effort("off")
        del token


def test_the_clock_can_outlast_a_full_ceiling() -> None:
    """The ceiling and the timeout are a pair. At the measured generation rate a
    call that fills the ceiling runs ~940s; a timeout below that turns the new
    headroom into a new failure mode — same shape as the blocks/output pairing
    _max_blocks_for documents."""
    needed = _DEEPSEEK_REASONING_OUTPUT_TOKENS / MEASURED_TOKENS_PER_SECOND
    assert _timeout_for(PRO) >= needed, (
        f"a full {_DEEPSEEK_REASONING_OUTPUT_TOKENS}-token reply needs ~{needed:.0f}s "
        f"at {MEASURED_TOKENS_PER_SECOND} tok/s, timeout is {_timeout_for(PRO)}s"
    )
    assert _LITELLM_TIMEOUT_OVERRIDES["deepseek"] == _timeout_for(PRO)


def test_the_ceiling_is_within_what_the_provider_accepts() -> None:
    """Probed 2026-08-13: max_tokens 16000 / 32000 / 64000 / 65536 all accepted
    by deepseek-v4-pro. Raising past the documented maximum would trade a
    truncated reply for a rejected request, which is strictly worse — a
    rejection is not retryable and kills the job."""
    assert _DEEPSEEK_REASONING_OUTPUT_TOKENS <= 65536


def test_the_error_message_quotes_the_ceiling_that_was_actually_used() -> None:
    """The fatal message names the number so a user can act on it. It is built
    from _max_output_tokens_for, not from the constant, or a job that died at
    64000 would tell the user it died at 16000."""
    source = (REPO / "app" / "translator.py").read_text(encoding="utf-8")
    raise_site = source[source.index("raise ReasoningFilledOutputCap"):][:400]
    assert "_max_output_tokens_for(model)" in raise_site
    assert "16000" not in raise_site


def test_the_headroom_is_not_silently_also_a_bigger_batch() -> None:
    """_max_blocks_for stays at 64. The ceiling moved because the provider's
    thinking grew, not because a batch should carry more work — and raising
    both at once would make the next measurement unreadable."""
    from app.translator import _MAX_BLOCKS_PER_BATCH, _max_blocks_for

    token = set_deepseek_effort("high")
    try:
        assert _max_blocks_for(PRO) == _MAX_BLOCKS_PER_BATCH == 64
    finally:
        set_deepseek_effort("off")
        del token
