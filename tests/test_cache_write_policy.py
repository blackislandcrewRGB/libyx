"""U3 + U4: when an Anthropic prompt-cache write is worth buying, and how big
the block has to be before Anthropic will take it.

Both findings are in docs/COST_USAGE_REVIEW_INVESTIGATION.md. They share a
module because they are two halves of one decision — U4 sets the size the
cached block must reach, U3 decides whether to ask for a cached block at all —
and the padding that exists to satisfy U4 is pure waste when U3 says no.
"""

from __future__ import annotations

import pytest

from app.llm_cache import (
    _CACHE_PADDING,
    _cache_min_chars,
    _cache_write_pays,
    cache_write_pays,
    set_cache_write_pays,
    _pad_system_prompt_for_cache,
)
from app.pricing import PRICING
from app.translator import _build_system_message


@pytest.fixture(autouse=True)
def _restore_marker():
    """The ContextVar is process-wide within a task; never leak it to the next
    test."""
    token = _cache_write_pays.set(True)
    yield
    _cache_write_pays.reset(token)


# ── U4. The per-family minimum, version-parsed for every family ──────────────


@pytest.mark.parametrize("model,expected", [
    # Registry models. Only claude-sonnet-5 moves (4200 → 8200): the old value
    # was never exercised, since every Sonnet-5 prompt in the library cleared
    # both thresholds without padding.
    ("claude-haiku-4-5-20251001", 16400),
    ("claude-sonnet-4-6", 8200),
    ("claude-sonnet-5", 8200),
    ("claude-opus-4-8", 16400),
    ("claude-opus-4-7", 16400),
    # Documented older generations keep the 1024-token minimum.
    ("claude-sonnet-4-5", 4200),
    ("claude-sonnet-3-7", 4200),
    ("claude-opus-4-1", 4200),
    # Provider-prefixed ids resolve the same way.
    ("anthropic/claude-sonnet-5", 8200),
    ("anthropic/claude-haiku-4-5", 16400),
])
def test_anthropic_thresholds(model: str, expected: int) -> None:
    assert _cache_min_chars(model) == expected


@pytest.mark.parametrize("model", [
    "claude-haiku-5",        # the exact shape that bit opus-4-8
    "claude-haiku-5-1",
    "claude-haiku-6",
    "claude-sonnet-6",
    "claude-sonnet-5-1",
    "claude-opus-5",
    "claude-opus-4-9",
])
def test_a_future_generation_never_falls_to_the_legacy_default(model: str) -> None:
    """THE U4 REGRESSION TEST. When opus-4-8 shipped it fell through to the
    4200-char default, Anthropic silently refused to cache (cache_creation=0,
    no error), and every Opus batch paid full input price for the system block.
    The version parse that fixed it was added for Opus ONLY — Haiku and Sonnet
    stayed literal string matches (`"haiku" in m and "4-5" in m`,
    `"sonnet-4-6" in m`), so the next generation of either reproduced it.

    Fails against pre-fix code for every Haiku and Sonnet case here.
    """
    assert _cache_min_chars(model) > 4200


@pytest.mark.parametrize("model", [
    "claude-something-new",       # family we do not know
    "claude-haiku",               # family known, no version to read
    "anthropic/claude-next",
])
def test_an_unparseable_anthropic_id_defaults_up(model: str) -> None:
    """The two failure directions are not symmetric: over-padding still caches,
    under-padding disables caching with no error. An id we cannot read must
    land on the highest minimum any current generation uses, never the lowest.
    """
    assert _cache_min_chars(model) == 16400


@pytest.mark.parametrize("model,expected", [
    ("gpt-5.6-sol", 4200),
    ("gemini/gemini-3.6-flash", 8200),
    ("mistral/mistral-large-latest", None),
])
def test_other_providers_unchanged(model: str, expected: int | None) -> None:
    assert _cache_min_chars(model) == expected


# ── U3. A write that cannot be read back is not worth buying ─────────────────


def test_the_break_even_is_three_sends() -> None:
    """The arithmetic the policy rests on, stated as an assertion rather than a
    comment. Anthropic bills a 1h write at 2.00x input and a read at 0.10x, so
    for a prefix sent N times caching wins only from N = 3.
    """
    p = PRICING["claude-sonnet-5"]
    assert p.cache_write_1h_per_mtok == 2 * p.input_per_mtok
    assert p.cache_read_per_mtok == pytest.approx(0.1 * p.input_per_mtok)

    def cached(n: int) -> float:
        return p.cache_write_1h_per_mtok + (n - 1) * p.cache_read_per_mtok

    def uncached(n: int) -> float:
        return n * p.input_per_mtok

    assert cached(1) > uncached(1)   # 2.00 vs 1.00 — a flat 100% premium
    assert cached(2) > uncached(2)   # 2.10 vs 2.00 — still a loss
    assert cached(3) < uncached(3)   # 2.20 vs 3.00 — pays from here


def test_marker_defaults_to_caching() -> None:
    assert cache_write_pays() is True
    msg = _build_system_message("x" * 20000, "claude-sonnet-5")
    assert msg["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


@pytest.mark.parametrize("prompt", [
    "x" * 20000,                       # str form
    ("x" * 20000, "dynamic tail"),     # tuple form
])
def test_cleared_marker_drops_cache_control_on_anthropic(prompt) -> None:
    """Fails against pre-fix code: cache_control was unconditional."""
    set_cache_write_pays(False)
    msg = _build_system_message(prompt, "claude-sonnet-5")
    assert isinstance(msg["content"], str)   # plain block, no cache_control
    assert "cache_control" not in str(msg)


def test_cleared_marker_leaves_gemini_alone() -> None:
    """Gemini and Mistral do not charge for a cache write (cache_write_1h_per_mtok
    is 0), so a Gemini read is free upside even on a one-shot — three preview
    jobs in the library collected exactly that. Suppressing it there would throw
    money away, not save it. (OpenAI's 5.6/6 families DO bill writes since D-728,
    at 1.25x — the suppression stays Anthropic-only, see llm_cache.py.)
    """
    for m in ("gemini/gemini-3.6-flash", "mistral/mistral-large-latest"):
        assert PRICING[m].cache_write_1h_per_mtok == 0.0
    set_cache_write_pays(False)
    msg = _build_system_message("x" * 20000, "gemini/gemini-3.6-flash")
    assert msg["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_cleared_marker_drops_the_padding_too_on_anthropic() -> None:
    """The padding exists ONLY to lift a prompt over the threshold that makes
    cache_control engage. With no cache_control it is tokens bought for
    nothing — and on a one-shot they would be bought at the 2x write rate.
    """
    short = "natural prompt, well under any threshold"
    set_cache_write_pays(False)
    assert _pad_system_prompt_for_cache(short, "claude-sonnet-5") == short
    # Other providers keep theirs — their caches cost nothing to fill.
    padded = _pad_system_prompt_for_cache(short, "gemini/gemini-3.6-flash")
    assert len(padded) >= 8200
    assert _CACHE_PADDING in padded


def test_marker_restored_means_padding_and_caching_return() -> None:
    short = "natural prompt, well under any threshold"
    token = set_cache_write_pays(False)
    _cache_write_pays.reset(token)
    padded = _pad_system_prompt_for_cache(short, "claude-sonnet-5")
    assert len(padded) >= 8200
    assert "cache_control" in str(_build_system_message(padded, "claude-sonnet-5"))
