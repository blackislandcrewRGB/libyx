"""An OpenAI call must outlive the reply Libyx asks GPT-5.6 to write.

FIELD MEASUREMENT 2026-09-02 (gpt-5.6-luna, reasoning High, realtime translate,
8 chapters at once, Swedish). The run did ONE chapter in 26 minutes: 21 of ~37
attempts hit `TIMEOUT ... (per-call timeout=120.0s)` and retried. It was not a
rate limit — the provider reported 1 987 645 of 2 000 000 tokens still
available — and it was not a hung connection: the three replies that did land
carried 11 334, 13 429 and 13 269 output tokens, so the model was generating
the whole time and the client hung up just before it finished. The single call
that beat the clock came back at ~117s, 3.2s inside the limit.

WHY IT SURFACED NOW: `High` reaches only GPT-5.6 (D-538), and no OpenAI model
before it spent minutes thinking. Mistral, Anthropic and DeepSeek all had their
timeouts raised for exactly this reason as they grew reasoning levels; OpenAI
kept the 120s default from a time when nothing here needed longer.

WHAT IS PINNED, and what deliberately is not. Not pinned: how long a level
thinks, or that 300s is enough forever — both are the provider's to change.
Pinned: that the clock can outlast a reply that fills the output ceiling, since
a ceiling the model is allowed to fill is a ceiling the clock has to survive
(the pairing argument test_deepseek_reasoning_ceiling.py makes for DeepSeek);
that the raise reaches the ids GPT-5.6 actually arrives under; and that a
custom endpoint hosting an OpenAI-shaped model keeps its own tuning.
"""
from __future__ import annotations

import pytest

from app.translator import (
    _LITELLM_TIMEOUT_OVERRIDES,
    _MAX_OUTPUT_TOKENS,
    _OPENAI_REASONING_OUTPUT_TOKENS,
    _max_output_tokens_for,
    _timeout_for,
    set_openai_effort,
)

# The slowest sustained generation rate observed in the field run above. The
# fastest was ~97 tok/s; the slow end is the one a timeout has to survive.
MEASURED_TOKENS_PER_SECOND = 57

LUNA = "gpt-5.6-luna"
TERRA = "gpt-5.6-terra"
PREFIXED = "openai/gpt-5.6-luna"


def test_the_clock_outlasts_a_reply_that_fills_the_ceiling() -> None:
    """THE PAIRING, and it moved twice in one day. The timeout first went to
    300s against the 16000 ceiling (~281s at the measured rate). Then the
    ceiling went to 64000 for reasoning High, and 300s would have reinstated
    the very bug it was raised for. This derives the requirement from whichever
    ceiling is in force, so the two cannot drift apart again."""
    for ceiling in (_MAX_OUTPUT_TOKENS, _OPENAI_REASONING_OUTPUT_TOKENS):
        needed = ceiling / MEASURED_TOKENS_PER_SECOND
        assert _timeout_for(LUNA) >= needed, (
            f"a full {ceiling}-token reply needs ~{needed:.0f}s at "
            f"{MEASURED_TOKENS_PER_SECOND} tok/s, timeout is {_timeout_for(LUNA)}s"
        )


def test_the_measured_failure_would_no_longer_time_out() -> None:
    """The three replies the field run did receive, at the rate it received the
    slowest of them. All three sat above 120s and under the new value — which
    is the whole defect: they were not slow, they were normal."""
    for tokens in (11_334, 13_429, 13_269):
        seconds = tokens / MEASURED_TOKENS_PER_SECOND
        assert seconds > 120, "if this reply fits in 120s the premise is gone"
        assert _timeout_for(LUNA) > seconds


@pytest.mark.parametrize("model", [LUNA, TERRA, PREFIXED, "gpt-5.6-sol", "o3"])
def test_the_raise_reaches_every_form_of_an_openai_id(model: str) -> None:
    """`_provider_from_model` accepts `gpt-`, `openai/` and the bare o-series
    names, and a resumed job can carry any of them. A raise that only covered
    the prefixed form would leave the common case on 120s."""
    assert _timeout_for(model) == _LITELLM_TIMEOUT_OVERRIDES["openai"]


def test_other_providers_keep_their_own_clocks() -> None:
    """The three that were raised for their own measured reasons keep those
    values, and a provider that was never measured keeps the default — this
    change is one entry, not a floor under everything."""
    assert _timeout_for("deepseek/deepseek-v4-pro") == 1200.0
    assert _timeout_for("claude-haiku-4-5-20251001") == 300.0
    assert _timeout_for("mistral/mistral-large-latest") == 300.0
    assert _timeout_for("gemini/gemini-3.1-pro-preview") == 120.0


def test_a_custom_endpoint_hosting_an_openai_shaped_model_keeps_its_tuning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`custom/gpt-oss-120b` is not OpenAI. Its tuning already wins in
    `_timeout_for`; this pins that the new entry did not become a way in."""
    import app.translator as tr

    class _Tuning:
        max_output_tokens = 2048
        max_blocks_per_batch = 8
        timeout_s = 600.0
        parallel = 1

    monkeypatch.setattr(tr, "tuning_for", lambda model_id: _Tuning())
    assert tr._timeout_for("custom/gpt-oss-120b") == 600.0


# ── The output ceiling reasoning shares with the answer ────────────────────

@pytest.fixture
def _reset_effort():
    """Every test here declares its own level; none may leak into the next."""
    set_openai_effort("low")
    yield
    set_openai_effort("low")


def test_high_gets_the_headroom_its_thinking_needs(_reset_effort) -> None:
    """MEASURED 2026-09-02: four calls on one book, reasoning shares of 76%,
    7%, 10% — and then 16000 of 16000, no translation at all, on the same
    chapter as the 10% call. `high` shares one budget between thinking and
    answer, so a 16000 ceiling is one the thinking alone can fill."""
    set_openai_effort("high")
    assert _max_output_tokens_for(LUNA) == _OPENAI_REASONING_OUTPUT_TOKENS


def test_the_raised_ceiling_clears_what_was_actually_measured() -> None:
    """The number, not just the branch. Asserting `_max_output_tokens_for(LUNA)
    == _OPENAI_REASONING_OUTPUT_TOKENS` is a tautology the moment the constant
    is set back to 16000 — a mutation that survived until this test existed.

    The floor comes from the failure: the thinking alone used 16 000 and was
    still cut off, and the largest translation measured on the same book was
    13 429 tokens. A ceiling that cannot hold BOTH is a ceiling the same run
    dies against again, so the two measured numbers are the bound."""
    REASONING_THAT_FILLED_THE_OLD_CAP = 16_000
    LARGEST_TRANSLATION_MEASURED = 13_429
    assert _OPENAI_REASONING_OUTPUT_TOKENS >= (
        REASONING_THAT_FILLED_THE_OLD_CAP + LARGEST_TRANSLATION_MEASURED
    ), "the ceiling cannot hold the thinking that filled the old one plus an answer"
    assert _OPENAI_REASONING_OUTPUT_TOKENS > _MAX_OUTPUT_TOKENS


def test_off_and_low_keep_the_ordinary_ceiling(_reset_effort) -> None:
    """The largest reasoning share measured outside `high` is a few hundred
    tokens. Headroom there would only raise what a runaway costs, for a case
    that has never run away."""
    for level in ("off", "low"):
        set_openai_effort(level)
        assert _max_output_tokens_for(LUNA) == _MAX_OUTPUT_TOKENS, level


def test_a_model_that_is_never_sent_high_never_gets_the_headroom(_reset_effort) -> None:
    """The level travels with the JOB, not with the model (see
    `_openai_high_allowed`), so a run switched from GPT-5.6 to an older model
    still carries `high` — while `_normalize_openai_reasoning_kwargs` will not
    send it. Raising the ceiling there would buy a 64000-token budget for a
    model doing no reasoning at all."""
    set_openai_effort("high")
    assert _max_output_tokens_for("gpt-5.4") == _MAX_OUTPUT_TOKENS
    assert _max_output_tokens_for("gpt-4.1") == _MAX_OUTPUT_TOKENS


def test_the_ceiling_is_within_what_the_provider_accepts(_reset_effort) -> None:
    """PROBED 2026-09-02 against gpt-5.6-luna: 16000, 64000 and 128000 accepted;
    131072 rejected with "This model supports at most 128000 completion
    tokens". Asking past the maximum trades a truncated reply for a rejected
    request, which is strictly worse — a rejection is not retryable."""
    assert _OPENAI_REASONING_OUTPUT_TOKENS <= 128_000


def test_other_providers_keep_their_own_ceilings(_reset_effort) -> None:
    """The OpenAI branch must not become a floor under everything: DeepSeek has
    its own number for its own measured reason, and everyone else has 16000."""
    set_openai_effort("high")
    assert _max_output_tokens_for("claude-haiku-4-5-20251001") == _MAX_OUTPUT_TOKENS
    assert _max_output_tokens_for("gemini/gemini-3.1-pro-preview") == _MAX_OUTPUT_TOKENS


def test_a_custom_endpoint_keeps_its_tuning(_reset_effort, monkeypatch) -> None:
    """An unknown local server is exactly the machine that cannot absorb a
    64000-token request, and `custom/gpt-oss-120b` is not OpenAI."""
    import app.translator as tr

    class _Tuning:
        max_output_tokens = 2048
        max_blocks_per_batch = 8
        timeout_s = 600.0
        parallel = 1

    monkeypatch.setattr(tr, "tuning_for", lambda model_id: _Tuning())
    set_openai_effort("high")
    assert tr._max_output_tokens_for("custom/gpt-oss-120b") == 2048


def test_the_batch_size_did_not_move_with_the_ceiling() -> None:
    """`_max_blocks_for` stays 64. The ceiling moved because the thinking grew,
    not because a batch should carry more work — and raising both at once would
    make the next measurement unreadable. Same guard DeepSeek's ceiling has."""
    from app.translator import _MAX_BLOCKS_PER_BATCH, _max_blocks_for
    assert _max_blocks_for(LUNA) == _MAX_BLOCKS_PER_BATCH == 64
