"""Tests for glossary-rendering helpers used by the translate + polish prompts.

Specifically targets `_format_glossary_freeze_list` — the helper the translate
and polish prompts route through for FROZEN TERMINOLOGY (proactive terminology
preservation). The critic no longer uses it (glossary_violation removed, D-139).

Discovered bug (2026-05-06): the helper rendered only the source-
language term, hiding `suggested_translation` from the prompt and
producing false-positives on terms that had valid target-language forms
in the glossary. Fix renders "<term> → <suggested>" for distinct-suggested
terms.
"""

from __future__ import annotations

from app.polish_prompts import _format_glossary_freeze_list


# ── 1. term without suggested_translation field ──────────────────────


def test_term_without_suggested_translation_field_uses_preserve_exactly():
    glossary = {
        "names": [],
        "terms": [{"term": "Heldscalla", "description": "an ancient cathedral"}],
    }
    out = _format_glossary_freeze_list(glossary)
    assert "- Heldscalla (preserve exactly)" in out
    assert "→" not in out


# ── 2. suggested_translation = None ──────────────────────────────────


def test_term_with_suggested_translation_none_uses_preserve_exactly():
    glossary = {
        "names": [],
        "terms": [{"term": "Glimmung", "suggested_translation": None}],
    }
    out = _format_glossary_freeze_list(glossary)
    assert "- Glimmung (preserve exactly)" in out
    assert "→" not in out


# ── 3. suggested_translation = "" ────────────────────────────────────


def test_term_with_suggested_translation_empty_string_uses_preserve_exactly():
    """Defensive — LLMs occasionally emit "" where None is expected."""
    glossary = {
        "names": [],
        "terms": [{"term": "Glimmung", "suggested_translation": ""}],
    }
    out = _format_glossary_freeze_list(glossary)
    assert "- Glimmung (preserve exactly)" in out
    assert "→" not in out


# ── 4. suggested_translation == term ─────────────────────────────────


def test_term_with_suggested_translation_identical_to_term_uses_preserve_exactly():
    """E.g. Latin or proper nouns where the source form is also the
    target form (Mare Nostrum, Heldscalla) — no distinct anchor."""
    glossary = {
        "names": [],
        "terms": [{"term": "Mare Nostrum", "suggested_translation": "Mare Nostrum"}],
    }
    out = _format_glossary_freeze_list(glossary)
    assert "- Mare Nostrum (preserve exactly)" in out
    assert "→" not in out


# ── 5. suggested_translation differs → arrow ─────────────────────────


def test_term_with_distinct_suggested_translation_uses_arrow():
    glossary = {
        "names": [],
        "terms": [{"term": "Pot-healer", "suggested_translation": "Keramiklagare"}],
    }
    out = _format_glossary_freeze_list(glossary)
    assert "- Pot-healer → Keramiklagare" in out
    # The term itself shouldn't also appear in "preserve exactly" form
    # — that would be a double-render.
    assert "Pot-healer (preserve exactly)" not in out


# ── 6. mixed entries — both forms render side-by-side ────────────────


def test_mixed_terms_render_correct_form_each():
    """Real-world glossary mixes: most terms have distinct target
    forms; a handful (proper nouns, Latin) share source and target.
    """
    glossary = {
        "names": ["Joe Fernwright", "Mali Yojez"],
        "terms": [
            {"term": "Pot-healer", "suggested_translation": "Keramiklagare"},
            {"term": "Heldscalla", "suggested_translation": "Heldscalla"},
            {"term": "Cubicle", "suggested_translation": "Arbetsbås"},
            {"term": "Glimmung"},  # no suggested_translation key at all
            {"term": "Mare Nostrum", "suggested_translation": ""},
            {"term": "Crumbles", "suggested_translation": "Krumelur"},
        ],
    }
    out = _format_glossary_freeze_list(glossary)

    # Distinct-suggested terms use arrow form
    assert "- Pot-healer → Keramiklagare" in out
    assert "- Cubicle → Arbetsbås" in out
    assert "- Crumbles → Krumelur" in out

    # Same-or-missing-suggested terms use preserve-exactly form
    assert "- Heldscalla (preserve exactly)" in out
    assert "- Glimmung (preserve exactly)" in out
    assert "- Mare Nostrum (preserve exactly)" in out

    # Names render under a "render consistently" instruction (D-139), not
    # "preserve exactly" — the comma list of names is still present verbatim.
    assert "Names — render each consistently" in out
    assert "Joe Fernwright, Mali Yojez" in out
    assert "Names (preserve exactly)" not in out


# ── Regression: legacy 1.x glossary with terms as plain strings ──────


def test_legacy_string_terms_use_preserve_exactly():
    """Defensive — older glossary files may have terms as plain strings
    rather than dicts. The helper falls through to (preserve exactly)."""
    glossary = {"names": [], "terms": ["Pot-healer", "Heldscalla"]}
    out = _format_glossary_freeze_list(glossary)
    assert "- Pot-healer (preserve exactly)" in out
    assert "- Heldscalla (preserve exactly)" in out
    assert "→" not in out
