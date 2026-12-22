"""Unit tests for the anti-asterisk prompt rules added to translate +
polish system prompts (DEL B).

These verify the prompt-build path includes the defensive rules. They
do NOT call any LLM — empirical "does Mistral actually obey this?"
verification is documented in the commit message and run as a one-off,
not as a CI test.
"""

from __future__ import annotations

from app.polish_prompts import build_polish_system_prompt
from app.translator import _SYSTEM_TEMPLATE


# ── Translate prompt — anti-markdown block + corrected example ──────────────


def test_translate_prompt_includes_anti_markdown_rules() -> None:
    """The translate system prompt must contain the explicit anti-asterisk
    rule. Without this, future Mistral runs slip back into emitting *word*
    instead of <span class="i">word</span>.
    """
    assert "ANTI-MARKDOWN" in _SYSTEM_TEMPLATE
    assert "no `*word*`" in _SYSTEM_TEMPLATE, (
        "expected explicit *word* prohibition in the anti-markdown block"
    )
    assert "class=\"i\"" in _SYSTEM_TEMPLATE, (
        "expected class=\"i\" guidance — generic <span> mention isn't enough"
    )
    assert "class=\"b\"" in _SYSTEM_TEMPLATE, (
        "expected class=\"b\" guidance — bold preservation must be specified"
    )


def test_translate_prompt_example_uses_span_class_i_not_em() -> None:
    """The original one-shot example used <em>hello</em>, which trained
    Mistral to expect <em> while the codebase actually uses <span class="i">.
    The fixed example anchors on <span class="i"> — the format the model
    will actually receive in real input.
    """
    # The docs example uses Be Here Now / Var Här Nu — verify it's wired in.
    assert "Be Here Now" in _SYSTEM_TEMPLATE
    assert "Var Här Nu" in _SYSTEM_TEMPLATE
    assert "samskaras" in _SYSTEM_TEMPLATE, (
        "expected 'no emphasis added' example showing a foreign term "
        "stays plain — direct demonstration of the hallucinated-emphasis "
        "anti-pattern"
    )


def test_translate_prompt_does_not_resurrect_em_example() -> None:
    """Defensive — make sure the old <em>hello</em> example didn't sneak
    back in via a bad merge. The example is the most-imitated part of
    the prompt; getting it wrong undoes the rest of the fix.
    """
    assert "<em>hello</em>" not in _SYSTEM_TEMPLATE
    assert "<em>hej</em>" not in _SYSTEM_TEMPLATE


# ── Polish prompt — anti-markdown block + asterisk-recovery rule (rule 5) ──


def test_polish_prompt_includes_anti_markdown_section() -> None:
    """build_polish_system_prompt must emit the ANTI-MARKDOWN section.
    Polish gets the same defensive rules as translate plus rule 5
    (recovery from buggy translate-pass asterisks).
    """
    prompt = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
    )
    assert "ANTI-MARKDOWN" in prompt
    assert "no `*word*`" in prompt
    assert "class=\"i\"" in prompt
    assert "class=\"b\"" in prompt


def test_polish_prompt_includes_asterisk_recovery_rule() -> None:
    """Polish-only rule: if the input draft contains stray asterisks
    (from a buggy earlier translation), strip them and emit correct
    markup. This is what makes polish a self-healing pass — re-running
    polish on a buggy translate-output should fix the markup, not
    propagate the asterisks.
    """
    prompt = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
    )
    assert "stray asterisks" in prompt, (
        "polish prompt is missing the recovery rule — "
        "without it, polish propagates buggy translate-output asterisks "
        "instead of healing them"
    )
    assert "Strip the asterisks" in prompt


def test_polish_prompt_recovery_rule_present_with_or_without_source_context() -> None:
    """The recovery rule lives in the always-present anti-markdown block,
    not in the source-aware extension. So it must appear regardless of
    whether source_context is provided.
    """
    without = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        source_context=None,
    )
    with_src = build_polish_system_prompt(
        target_language="svenska",
        intensity="standard",
        glossary=None,
        source_context="Original English chapter content here.",
    )
    # build_polish_system_prompt returns str when source_context is None,
    # tuple (stable, dynamic) when source_context is set. The recovery
    # rule lives in the body (anti-markdown block), so it must be in
    # the str variant and in the tuple's stable prefix.
    def _flatten(prompt) -> str:
        return prompt if isinstance(prompt, str) else prompt[0] + prompt[1]
    for prompt, label in ((without, "without source"), (with_src, "with source")):
        assert "stray asterisks" in _flatten(prompt), (
            f"{label}: recovery rule missing — defensive normalization "
            f"of buggy input asterisks must apply on both polish paths"
        )
