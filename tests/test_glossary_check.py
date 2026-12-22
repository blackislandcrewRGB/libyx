"""Tests for the deterministic glossary-adherence post-check
(app/glossary_check.py).

The check is flag-only and advisory. Coverage focuses on the matching
contract that makes it usable on inflecting target languages (Swedish):

  • left-word-boundary + open-right edge so suffix inflection
    (Keramiklagare → Keramiklagaren) does NOT false-positive, while
    mid-word collisions (Ash vs crash) still count as absent;
  • the source-side gate (only enforce terms that actually occur in the
    source chapter);
  • the three anchor classes — names (preserve-exactly), terms (target or
    preserve-exactly), idioms (phrase → suggested);
  • normalisation (case, curly quotes, non-breaking space);
  • defensive handling of malformed glossary entries.
"""

from __future__ import annotations

import pytest

from app.glossary_check import (
    GlossaryViolation,
    check_chapter_glossary,
    summarize,
)


# ─── empty / degenerate inputs ───────────────────────────────────────────────

@pytest.mark.parametrize("glossary", [None, {}, {"names": [], "terms": []}])
def test_no_glossary_or_empty_returns_empty(glossary):
    assert check_chapter_glossary("Alice walked.", "Alice gick.", glossary) == []


def test_empty_source_text_yields_no_flags():
    # No source to gate on → nothing is provably missing.
    g = {"names": ["Alice"]}
    assert check_chapter_glossary("", "anything", g) == []


# ─── names: preserve-exactly (target form == source form) ───────────────────

def test_name_present_in_both_no_flag():
    g = {"names": ["Heldscalla"]}
    assert check_chapter_glossary(
        "They reached Heldscalla at dawn.",
        "De nådde Heldscalla i gryningen.",
        g,
    ) == []


def test_name_present_in_source_missing_in_target_flags():
    g = {"names": ["Heldscalla"]}
    out = check_chapter_glossary(
        "They reached Heldscalla.",
        "De nådde borgen.",  # name dropped / replaced
        g,
    )
    assert len(out) == 1
    v = out[0]
    assert v.kind == "name"
    assert v.source_form == "Heldscalla"
    assert v.expected_target == "Heldscalla"
    assert v.preserve_exactly is True


def test_name_not_in_source_is_not_enforced():
    g = {"names": ["Heldscalla"]}
    # Name never appears in this chapter's source → no obligation on target.
    assert check_chapter_glossary(
        "An ordinary morning.",
        "En vanlig morgon.",
        g,
    ) == []


def test_name_inflected_suffix_in_target_no_flag():
    # Swedish genitive 'Heldscallas' must still count as present.
    g = {"names": ["Heldscalla"]}
    assert check_chapter_glossary(
        "Heldscalla's gate.",
        "Heldscallas port.",
        g,
    ) == []


def test_name_drift_across_chapters_is_caught():
    # The motivating case: same name rendered consistently in ch3, drifts in ch27.
    g = {"names": ["Joe Fernwright"]}
    ch3 = check_chapter_glossary(
        "Joe Fernwright opened the kiln.",
        "Joe Fernwright öppnade ugnen.",
        g,
    )
    ch27 = check_chapter_glossary(
        "Joe Fernwright spoke last.",
        "Joe Fernright talade sist.",  # misspelled in the translation
        g,
    )
    assert ch3 == []
    assert len(ch27) == 1 and ch27[0].source_form == "Joe Fernwright"


# ─── word-boundary semantics ────────────────────────────────────────────────

def test_left_boundary_prevents_midword_false_adherence():
    # Name 'Ash' appears in source; target only has 'crash' — 'ash' is mid-word
    # there and must NOT count as the name being present.
    g = {"names": ["Ash"]}
    out = check_chapter_glossary(
        "Ash nodded.",
        "Det blev en crash.",
        g,
    )
    assert len(out) == 1 and out[0].source_form == "Ash"


def test_left_boundary_real_presence_no_flag():
    g = {"names": ["Ash"]}
    assert check_chapter_glossary("Ash nodded.", "Ash nickade.", g) == []


# ─── terms: suggested target vs preserve-exactly ────────────────────────────

def test_term_with_target_present_no_flag():
    g = {"terms": [{"term": "Pot-healer", "description": "x",
                    "suggested_translation": "Keramiklagare"}]}
    assert check_chapter_glossary(
        "The Pot-healer arrived.",
        "Keramiklagaren anlände.",  # definite-form inflection
        g,
    ) == []


def test_term_with_target_missing_flags_with_expected_target():
    g = {"terms": [{"term": "Pot-healer", "description": "x",
                    "suggested_translation": "Keramiklagare"}]}
    out = check_chapter_glossary(
        "The Pot-healer arrived.",
        "Krukmakaren anlände.",  # wrong target word
        g,
    )
    assert len(out) == 1
    v = out[0]
    assert v.kind == "term"
    assert v.source_form == "Pot-healer"
    assert v.expected_target == "Keramiklagare"
    assert v.preserve_exactly is False


def test_term_without_suggestion_is_preserve_exactly():
    g = {"terms": [{"term": "Mare Nostrum", "description": "x",
                    "suggested_translation": None}]}
    out = check_chapter_glossary(
        "He crossed the Mare Nostrum.",
        "Han korsade havet.",  # term dropped
        g,
    )
    assert len(out) == 1
    assert out[0].preserve_exactly is True
    assert out[0].expected_target == "Mare Nostrum"


def test_term_suggestion_equal_to_term_treated_as_preserve_exactly():
    g = {"terms": [{"term": "Cubicle", "description": "x",
                    "suggested_translation": "Cubicle"}]}
    out = check_chapter_glossary("A Cubicle.", "En box.", g)
    assert len(out) == 1 and out[0].preserve_exactly is True


def test_term_not_in_source_not_enforced():
    g = {"terms": [{"term": "Pot-healer", "description": "x",
                    "suggested_translation": "Keramiklagare"}]}
    # Source chapter never mentions the term → no flag despite target absence.
    assert check_chapter_glossary("A quiet day.", "En stilla dag.", g) == []


def test_bare_string_term_entry_is_tolerated():
    # Defensive: a term entry that's a plain string, not a dict.
    g = {"terms": ["Heldscalla"]}
    out = check_chapter_glossary("Visit Heldscalla.", "Besök borgen.", g)
    assert len(out) == 1 and out[0].kind == "term"


# ─── idioms ─────────────────────────────────────────────────────────────────

def test_idiom_present_no_flag():
    g = {"idiomatic_phrases": [{"phrase": "what ho",
                                "suggested_translation": "vad sägs",
                                "frequency": "frequent", "context": "greeting"}]}
    assert check_chapter_glossary(
        "What ho, Jeeves!",
        "Vad sägs, Jeeves!",
        g,
    ) == []


def test_idiom_missing_flags():
    g = {"idiomatic_phrases": [{"phrase": "what ho",
                                "suggested_translation": "vad sägs",
                                "frequency": "frequent", "context": "greeting"}]}
    out = check_chapter_glossary("What ho, Jeeves!", "Hej, Jeeves!", g)
    assert len(out) == 1 and out[0].kind == "idiom"


def test_include_idioms_false_suppresses_idiom_checks():
    g = {"idiomatic_phrases": [{"phrase": "what ho",
                                "suggested_translation": "vad sägs",
                                "frequency": "frequent", "context": "greeting"}]}
    assert check_chapter_glossary(
        "What ho!", "Hej!", g, include_idioms=False,
    ) == []


# ─── normalisation ──────────────────────────────────────────────────────────

def test_case_insensitive_matching():
    g = {"names": ["HELDSCALLA"]}
    assert check_chapter_glossary("at heldscalla", "vid heldscalla", g) == []


def test_curly_quotes_and_apostrophes_normalised():
    # Source uses a curly apostrophe, target a straight one (or vice versa).
    g = {"terms": [{"term": "O’Brien", "description": "x",
                    "suggested_translation": "O'Brien"}]}
    assert check_chapter_glossary(
        "Mr O’Brien left.",   # curly ’
        "Herr O'Brien gick.",       # straight '
        g,
    ) == []


def test_non_breaking_space_normalised():
    g = {"names": ["Dr. Smith"]}
    assert check_chapter_glossary(
        "Dr. Smith arrived.",   # NBSP between Dr. and Smith
        "Dr. Smith anlände.",
        g,
    ) == []


# ─── min-length guard, dedup, multi-word ────────────────────────────────────

def test_single_char_form_skipped():
    g = {"names": ["A"]}
    # Would otherwise match almost anything; must be skipped, not flagged.
    assert check_chapter_glossary("A thing happened.", "Något hände.", g) == []


def test_duplicate_name_flagged_once():
    g = {"names": ["Alice", "Alice"]}
    out = check_chapter_glossary("Alice spoke.", "Någon talade.", g)
    assert len(out) == 1


def test_multiword_term_matching():
    g = {"terms": [{"term": "memory world", "description": "x",
                    "suggested_translation": "minnesvärld"}]}
    present = check_chapter_glossary(
        "Into the memory world.", "In i minnesvärlden.", g,
    )
    missing = check_chapter_glossary(
        "Into the memory world.", "In i drömmen.", g,
    )
    assert present == []
    assert len(missing) == 1 and missing[0].source_form == "memory world"


# ─── summarize ──────────────────────────────────────────────────────────────

def test_summarize_counts_by_kind():
    vs = [
        GlossaryViolation("name", "A", "A", True, ""),
        GlossaryViolation("name", "B", "B", True, ""),
        GlossaryViolation("term", "C", "c", False, ""),
        GlossaryViolation("idiom", "d e", "x", False, ""),
    ]
    assert summarize(vs) == {"name": 2, "term": 1, "idiom": 1, "total": 4}


def test_summarize_empty():
    assert summarize([]) == {"name": 0, "term": 0, "idiom": 0, "total": 0}


# ─── ordering ───────────────────────────────────────────────────────────────

def test_ordering_names_then_terms_then_idioms():
    g = {
        "names": ["Heldscalla"],
        "terms": [{"term": "Pot-healer", "description": "x",
                   "suggested_translation": "Keramiklagare"}],
        "idiomatic_phrases": [{"phrase": "what ho",
                               "suggested_translation": "vad sägs",
                               "frequency": "rare", "context": "x"}],
    }
    src = "Heldscalla. The Pot-healer. What ho!"
    tgt = "Borgen. Krukmakaren. Hej!"   # all three dropped
    out = check_chapter_glossary(src, tgt, g)
    assert [v.kind for v in out] == ["name", "term", "idiom"]
