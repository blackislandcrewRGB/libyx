"""Regression tests: fallback and self-correct prompt strings must be in English.

T-C01 fix: translator._FALLBACK_SYSTEM_TEMPLATE, _SELF_CORRECT_SUFFIX, and
_PLAINTEXT_FALLBACK_TEMPLATE were previously in Swedish; this file guards
against future regressions.
"""

from app.translator import (
    _FALLBACK_SYSTEM_TEMPLATE,
    _PLAINTEXT_FALLBACK_TEMPLATE,
    _SELF_CORRECT_SUFFIX,
)

_SWEDISH_MARKERS = [
    "Du är",
    "DITT",
    "översättare",
    "Översätt",
    "REGLER",
    "Bevara",
    "Returnera",
    "Escape:a",
    "Försök",
    "Säkerställ",
    "nestade",
    "Tidigare",
]


def _assert_english(text: str, name: str) -> None:
    for marker in _SWEDISH_MARKERS:
        assert marker not in text, (
            f"{name} contains Swedish text '{marker}' — must be in English"
        )
    assert "professional translator" in text.lower() or "YOUR PREVIOUS" in text, (
        f"{name} does not look like English (missing expected English phrase)"
    )


def test_fallback_system_template_is_english() -> None:
    _assert_english(_FALLBACK_SYSTEM_TEMPLATE, "_FALLBACK_SYSTEM_TEMPLATE")


def test_self_correct_suffix_is_english() -> None:
    assert "YOUR PREVIOUS RESPONSE" in _SELF_CORRECT_SUFFIX, (
        "_SELF_CORRECT_SUFFIX must contain 'YOUR PREVIOUS RESPONSE'"
    )
    for marker in _SWEDISH_MARKERS:
        assert marker not in _SELF_CORRECT_SUFFIX, (
            f"_SELF_CORRECT_SUFFIX contains Swedish '{marker}'"
        )


def test_plaintext_fallback_template_is_english() -> None:
    _assert_english(_PLAINTEXT_FALLBACK_TEMPLATE, "_PLAINTEXT_FALLBACK_TEMPLATE")


def test_placeholders_preserved() -> None:
    """All three templates must keep their {placeholder} variables intact."""
    assert "{target_language}" in _FALLBACK_SYSTEM_TEMPLATE
    assert "{glossary_section}" in _FALLBACK_SYSTEM_TEMPLATE
    assert "{xml_error}" in _SELF_CORRECT_SUFFIX
    assert "{prior_attempt}" in _SELF_CORRECT_SUFFIX
    assert "{target_language}" in _PLAINTEXT_FALLBACK_TEMPLATE
    assert "{glossary_section}" in _PLAINTEXT_FALLBACK_TEMPLATE
