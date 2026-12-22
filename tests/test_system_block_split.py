"""Tests for the block-split form of _build_system_message and the
prompt-builder functions that produce the tuple shape.

Background: Anthropic prompt caching is block-based. Putting per-call-
varying content (prev_summary, source_text) in the same content block as
the stable prompt prefix breaks the cache hash on every chapter, forcing
a re-cache. The fix is to split into `(stable, dynamic)` tuples where
only the stable prefix carries cache_control. These tests verify:

1. _build_system_message accepts both str and tuple forms.
2. The tuple form produces two content blocks for Anthropic, one for
   non-Anthropic (collapsed).
3. cache_control sits ONLY on the stable block.
4. Empty-dynamic raises (caller should pass str instead).
5. _build_system returns tuple iff prev_summary or is_retry is set.
6. build_polish_system_prompt returns tuple iff source_context is set.
7. _pad_system_prompt_for_cache pads only the stable half of a tuple.
"""

from __future__ import annotations

import pytest

from app.llm_cache import _cache_min_chars, _pad_system_prompt_for_cache
from app.polish_prompts import build_polish_system_prompt
from app.translator import _build_system, _build_system_message


# ── _cache_min_chars: per-model cache-engagement thresholds ─────────────
#
# Anthropic silently refuses to cache a system block below a per-model
# minimum (cache_creation_input_tokens=0, no error). The threshold (in chars,
# ~4 chars/token) must match the model's real minimum or caching never engages.
# Confirmed minimums (Anthropic prompt-caching docs): Opus 4.5–4.8 + Haiku 4.5
# = 4096 tokens (~16400 chars); Sonnet 4.6 = 2048 tokens (~8200 chars); older
# = 1024 tokens (~4200 chars).


def test_cache_min_opus_4_8_uses_high_threshold() -> None:
    # Regression: claude-opus-4-8 had no branch and fell through to 4200,
    # below its real 4096-token minimum → caching silently disabled on the
    # most expensive translation model.
    assert _cache_min_chars("claude-opus-4-8") == 16400


def test_cache_min_all_current_opus_high_threshold() -> None:
    for mid in ("claude-opus-4-5", "claude-opus-4-6",
                "claude-opus-4-7", "claude-opus-4-8"):
        assert _cache_min_chars(mid) == 16400, mid


def test_cache_min_future_opus_is_failsafe() -> None:
    # Not-yet-released current-gen Opus must default to the high threshold, not
    # fall through to 4200 (the bug opus-4-8 hit). Fail-safe: over-pad.
    assert _cache_min_chars("claude-opus-4-9") == 16400
    assert _cache_min_chars("claude-opus-5") == 16400


def test_cache_min_older_opus_keeps_default() -> None:
    # Opus 4.0/4.1 used the old 1024-token minimum (~4200 chars); the ">= 4.5"
    # version gate must not bump them to 16400.
    assert _cache_min_chars("claude-opus-4") == 4200
    assert _cache_min_chars("claude-opus-4-1") == 4200


def test_cache_min_haiku_45_and_sonnet_46() -> None:
    assert _cache_min_chars("claude-haiku-4-5-20251001") == 16400
    assert _cache_min_chars("claude-sonnet-4-6") == 8200


def test_cache_min_non_anthropic_unaffected() -> None:
    # Mistral has no cacheable system prompt; OpenAI/Gemini keep their tiers.
    assert _cache_min_chars("mistral/mistral-large-latest") is None
    assert _cache_min_chars("gpt-4.1") == 4200


# ── _build_system_message: str form ────────────────────────────────────


def test_str_form_anthropic_returns_one_block_with_cache_control() -> None:
    msg = _build_system_message("hello world", "claude-sonnet-4-6")
    assert msg["role"] == "system"
    assert isinstance(msg["content"], list)
    assert len(msg["content"]) == 1
    assert msg["content"][0]["text"] == "hello world"
    assert msg["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_str_form_non_anthropic_returns_plain_string() -> None:
    msg = _build_system_message("hello world", "mistral/mistral-large-latest")
    assert msg == {"role": "system", "content": "hello world"}


# ── _build_system_message: tuple form ──────────────────────────────────


def test_tuple_form_anthropic_returns_two_blocks() -> None:
    msg = _build_system_message(("STABLE", "DYNAMIC"), "claude-sonnet-4-6")
    assert msg["role"] == "system"
    assert len(msg["content"]) == 2
    assert msg["content"][0]["text"] == "STABLE"
    assert msg["content"][1]["text"] == "DYNAMIC"


def test_tuple_form_cache_control_on_stable_only() -> None:
    msg = _build_system_message(("STABLE", "DYNAMIC"), "claude-sonnet-4-6")
    assert "cache_control" in msg["content"][0]
    assert msg["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    # Dynamic block must NOT have cache_control — that's the whole point
    # of the split.
    assert "cache_control" not in msg["content"][1]


def test_tuple_form_cache_dynamic_caches_both_blocks_anthropic() -> None:
    """Polish sets cache_dynamic=True: the dynamic suffix (chapter source
    text, identical across the chapter's batches) must ALSO carry
    cache_control so it isn't re-billed per batch. Both blocks ttl=1h."""
    msg = _build_system_message(
        ("STABLE", "DYNAMIC"), "claude-opus-4-8", cache_dynamic=True
    )
    assert msg["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert msg["content"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_tuple_form_cache_dynamic_gemini_caches_dynamic() -> None:
    msg = _build_system_message(
        ("STABLE", "DYNAMIC"), "gemini/gemini-2.5-pro", cache_dynamic=True
    )
    assert "cache_control" in msg["content"][0]
    assert "cache_control" in msg["content"][1]


def test_tuple_form_cache_dynamic_default_off_leaves_dynamic_uncached() -> None:
    """Translate must NOT cache the dynamic suffix (it varies per batch).
    The default (cache_dynamic=False) preserves the original behaviour."""
    msg = _build_system_message(("STABLE", "DYNAMIC"), "claude-opus-4-8")
    assert "cache_control" not in msg["content"][1]


def test_tuple_form_non_anthropic_collapses_to_string() -> None:
    """Non-Anthropic providers don't support cache_control. The tuple
    collapses back to a single string so they see the same content the
    str form would produce."""
    msg = _build_system_message(
        ("STABLE", "DYNAMIC"), "mistral/mistral-large-latest"
    )
    assert msg == {"role": "system", "content": "STABLEDYNAMIC"}


def test_tuple_form_empty_dynamic_raises() -> None:
    """An empty dynamic suffix is a caller error — should pass str
    instead so we don't ship a redundant empty block."""
    with pytest.raises(ValueError, match="non-empty dynamic"):
        _build_system_message(("STABLE", ""), "claude-sonnet-4-6")


# ── _pad_system_prompt_for_cache: tuple form ───────────────────────────


def test_pad_tuple_pads_only_stable() -> None:
    """Padding is for clearing the per-model cache threshold. Only the
    stable (cached) prefix needs to clear it; the dynamic suffix never
    reaches the cache."""
    short_stable = "tiny"
    short_dynamic = "also tiny"
    out = _pad_system_prompt_for_cache(
        (short_stable, short_dynamic), "claude-sonnet-4-6"
    )
    assert isinstance(out, tuple)
    padded_stable, kept_dynamic = out
    # Stable was padded to clear Sonnet 4.6's 8200-char threshold
    assert len(padded_stable) >= 8200
    # Dynamic is byte-identical — never touched
    assert kept_dynamic == short_dynamic


def test_pad_tuple_with_already_large_stable_unchanged() -> None:
    big_stable = "x" * 20000
    out = _pad_system_prompt_for_cache(
        (big_stable, "y"), "claude-sonnet-4-6"
    )
    padded_stable, kept_dynamic = out
    # No padding added since already over threshold
    assert padded_stable == big_stable
    assert kept_dynamic == "y"


def test_pad_str_path_unchanged() -> None:
    """Existing str-form behaviour preserved."""
    out = _pad_system_prompt_for_cache("x" * 20000, "claude-sonnet-4-6")
    assert isinstance(out, str)
    assert len(out) == 20000


def test_pad_non_anthropic_no_op() -> None:
    """Padding only applies to Anthropic models (they have the cache
    threshold). Other providers get the input back unchanged regardless
    of form."""
    out = _pad_system_prompt_for_cache(
        ("short", "also-short"), "mistral/mistral-large-latest"
    )
    assert out == ("short", "also-short")


# ── _build_system: tuple iff varying components present ────────────────


def test_build_system_no_summary_no_retry_returns_str() -> None:
    out = _build_system(
        target_language="svenska",
        glossary=None,
        prev_summary="",
        is_retry=False,
    )
    assert isinstance(out, str)
    # Sanity: prompt mentions target language
    assert "svenska" in out


def test_build_system_with_summary_returns_tuple() -> None:
    out = _build_system(
        target_language="svenska",
        glossary=None,
        prev_summary="Bertie returned to London.",
        is_retry=False,
    )
    assert isinstance(out, tuple)
    stable, dynamic = out
    # prev_summary is in the dynamic suffix
    assert "Bertie returned to London" in dynamic
    # Stable does NOT contain prev_summary (that's the whole point)
    assert "Bertie returned" not in stable


def test_build_system_with_retry_returns_tuple() -> None:
    out = _build_system(
        target_language="svenska",
        glossary=None,
        prev_summary="",
        is_retry=True,
    )
    assert isinstance(out, tuple)
    stable, dynamic = out
    # Retry suffix is in dynamic, not stable, so retry-vs-non-retry
    # share the same prefix hash and can hit the same cache.
    from app.translator import _RETRY_SUFFIX
    assert _RETRY_SUFFIX in dynamic
    assert _RETRY_SUFFIX not in stable


def test_build_system_summary_and_retry_combined() -> None:
    out = _build_system(
        target_language="svenska",
        glossary=None,
        prev_summary="A summary.",
        is_retry=True,
    )
    assert isinstance(out, tuple)
    _, dynamic = out
    # Both pieces present in the dynamic suffix
    assert "A summary" in dynamic
    from app.translator import _RETRY_SUFFIX
    assert _RETRY_SUFFIX in dynamic


def test_build_system_stable_prefix_is_constant_across_chapters() -> None:
    """The whole point of the split: prev_summary differs between
    chapter 1 and chapter 2, but the stable prefix should be byte-
    identical so Anthropic caches it once."""
    out_ch1 = _build_system(
        target_language="svenska",
        glossary=None,
        prev_summary="Chapter 1 summary text.",
        is_retry=False,
    )
    out_ch2 = _build_system(
        target_language="svenska",
        glossary=None,
        prev_summary="Chapter 2 summary text — different.",
        is_retry=False,
    )
    assert isinstance(out_ch1, tuple) and isinstance(out_ch2, tuple)
    assert out_ch1[0] == out_ch2[0], (
        "Stable prefix must be identical across chapters for cache to engage"
    )
    assert out_ch1[1] != out_ch2[1], (
        "Dynamic suffix should differ since prev_summary differs"
    )


# ── build_polish_system_prompt: tuple iff source_context present ──────


def test_polish_no_source_returns_str() -> None:
    out = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        source_context=None,
    )
    assert isinstance(out, str)


def test_polish_with_source_returns_tuple() -> None:
    out = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        source_context="Sample chapter source text.",
    )
    assert isinstance(out, tuple)
    stable, dynamic = out
    assert "Sample chapter source text" in dynamic
    assert "Sample chapter source text" not in stable


def test_polish_custom_text_in_stable_prefix() -> None:
    """custom_instructions is run-stable (applies to whole book), so it
    sits in the stable prefix — not in the dynamic suffix. Verifies the
    template reorder we did to put custom_text before source_text."""
    out = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        custom_instructions="Prefer formal register",
        source_context="A chapter.",
    )
    assert isinstance(out, tuple)
    stable, dynamic = out
    assert "Prefer formal register" in stable
    assert "Prefer formal register" not in dynamic


# ─── Retry-path: tuple-form must survive _POLISH_RETRY_SUFFIX append ──
#
# Regression for the latent bug discovered while threading critic_feedback
# in commit b1fe34f: _request_polish did `system_text + _POLISH_RETRY_SUFFIX`
# on retry, which raises TypeError when system_text is a tuple. The fix
# splits the tuple, appends to the dynamic side, and reassembles —
# preserving the cache-stable prefix. These tests gate that fix.

from app.translator import _POLISH_RETRY_SUFFIX


def _apply_retry_suffix(system_text):
    """Mimic _request_polish's retry-path append. The same logic lives
    inline at the call site in app.translator; this helper exists only
    to test it without an LLM call."""
    if isinstance(system_text, tuple):
        stable, dynamic = system_text
        return (stable, dynamic + _POLISH_RETRY_SUFFIX)
    return system_text + _POLISH_RETRY_SUFFIX


def test_retry_suffix_appended_to_tuple_dynamic_preserves_stable() -> None:
    """Retry-suffix on a tuple-form prompt must:
    - keep the tuple shape
    - leave stable_prefix byte-identical (cache stays warm)
    - end the dynamic side with _POLISH_RETRY_SUFFIX
    """
    original = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        source_context="Sample source text.",
    )
    assert isinstance(original, tuple)
    stable_before, dynamic_before = original

    after = _apply_retry_suffix(original)
    assert isinstance(after, tuple), "tuple form must survive retry-append"
    stable_after, dynamic_after = after
    assert stable_after == stable_before, (
        "stable prefix must be byte-identical after retry-append "
        "(otherwise cache invalidates on every retry)"
    )
    assert dynamic_after.endswith(_POLISH_RETRY_SUFFIX), (
        "retry suffix should be appended to the dynamic side"
    )
    assert dynamic_after.startswith(dynamic_before), (
        "original dynamic content must be preserved before the suffix"
    )


def test_retry_suffix_appended_to_str_unchanged_behaviour() -> None:
    """Str-form is the legacy path (no source, no critic) — plain
    concatenation still works."""
    original = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        # No source_context, no critic_feedback → str
    )
    assert isinstance(original, str)
    after = _apply_retry_suffix(original)
    assert isinstance(after, str)
    assert after.endswith(_POLISH_RETRY_SUFFIX)
    assert after.startswith(original)


def test_retry_suffix_handles_critic_feedback_tuple_form() -> None:
    """critic_feedback also produces tuple form; retry-append must
    handle it identically to the source_context-only tuple."""
    original = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        source_context="Some source.",
        critic_feedback="Some critic feedback content.",
    )
    assert isinstance(original, tuple)
    stable_before, dynamic_before = original
    assert "Some critic feedback content." in dynamic_before

    after = _apply_retry_suffix(original)
    assert isinstance(after, tuple)
    stable_after, dynamic_after = after
    assert stable_after == stable_before, (
        "critic-mode prefix must stay stable on retry"
    )
    assert "Some critic feedback content." in dynamic_after
    assert dynamic_after.endswith(_POLISH_RETRY_SUFFIX)


def test_tuple_plus_str_raises_typeerror_baseline() -> None:
    """Documents the bug shape we're guarding against. If Python ever
    starts allowing tuple + str (it won't), the fix could be reverted
    — but until then this baseline makes the bug visible."""
    sample = ("stable", "dynamic")
    with pytest.raises(TypeError, match="can only concatenate tuple"):
        _ = sample + _POLISH_RETRY_SUFFIX


def test_polish_stable_prefix_constant_across_source_changes() -> None:
    """Different chapters → different source_context → same stable prefix."""
    out_a = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        source_context="Source for chapter A.",
    )
    out_b = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        source_context="Completely different chapter B source.",
    )
    assert isinstance(out_a, tuple) and isinstance(out_b, tuple)
    assert out_a[0] == out_b[0]
    assert out_a[1] != out_b[1]
