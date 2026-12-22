"""Occurrence ranking of glossary sections (docs/SERIES_GLOSSARY_INVESTIGATION.md §5.1).

`_format_glossary` caps every section with a positional slice, so the entries the
model sees are whichever the extractor emitted first. These tests pin the ranking
that makes the cap keep the entries that carry the book instead.
"""

import re

import pytest

from app.translator import (
    _format_glossary,
    _occurrences,
    rank_glossary_by_occurrence,
)


# ── _occurrences ────────────────────────────────────────────────────────────

def test_counts_word_boundary_hits_not_substrings():
    # The whole point of the boundary: "Ann" must not be ranked by "Anna".
    text = "Ann waved. Anna announced that Ann had left."
    assert _occurrences("Ann", text) == 2
    assert _occurrences("Anna", text) == 1


def test_counts_case_insensitively():
    # Glossaries store "Exultants"; the prose says "exultants".
    assert _occurrences("Exultants", "the exultants and the Exultants") == 2


def test_counts_multi_word_probes():
    assert _occurrences("House Absolute", "toward the House Absolute at dawn") == 1


def test_probe_that_does_not_end_in_a_word_char_still_matches():
    # A trailing \b after "!" could never match, so it must not be attached.
    assert _occurrences("Hark!", "He said Hark! and stopped.") == 1


def test_empty_or_missing_probe_scores_zero():
    assert _occurrences("", "anything") == 0
    assert _occurrences("   ", "anything") == 0


def test_regex_metacharacters_in_a_name_are_literal():
    # A name like "C++" or "Mr. Polly" must not be compiled as a pattern.
    assert _occurrences("Mr. Polly", "Mr. Polly went out. Mr! Polly did not.") == 1


# ── inflection tolerance ────────────────────────────────────────────────────
#
# The extraction returns the singular, the prose uses the plural, and the floor
# below reads this count to decide what reaches the translate prompt. See the
# comment block above `_plural_forms` for the measurement that forced this.

def test_the_measured_regression_a_singular_probe_finds_the_plural_prose():
    """*Martian Time-Lapse*, session 231: `anomalous child` occurs ten times as
    "anomalous children" and counted ZERO, so the floor dropped a term the book
    leans on. This is that case, reduced."""
    text = ("No other school for anomalous children was open that year. "
            "The anomalous child was sent to Camp Halden.")
    assert _occurrences("anomalous child", text) == 2


@pytest.mark.parametrize("probe, text, expected", [
    # Regular -s.
    ("paka egg", "a paka egg and two paka eggs", 2),
    ("boxer", "the boxer met other boxers", 2),
    # -es after a sibilant.
    ("box", "a box and two boxes", 2),
    ("dish", "one dish, many dishes", 2),
    ("church", "the church and the churches", 2),
    # Consonant + y → -ies …
    ("city", "the city and the cities", 2),
    # … but vowel + y takes the regular -s, and "jitnies" is not a word.
    ("tractor-jitney", "a tractor-jitney and two tractor-jitneys", 2),
    # -f / -fe → -ves.
    ("long-knife", "his long-knife and their long-knives", 2),
    ("wolf", "a wolf among wolves", 2),
    # -man → -men, including the compounds no whole-word table could list, and
    # the bare word — the commonest irregular in English, which belongs to this
    # rule rather than the table and is off by one length check if it is not.
    ("policeman", "a policeman and two policemen", 2),
    ("woman", "a woman and two women", 2),
    ("man", "one man, two men", 2),
    # Irregular, by table.
    ("child", "one child, several children", 2),
    ("person", "a person among the people", 2),
    ("mouse", "a mouse and the mice", 2),
    ("foot", "one foot, two feet", 2),
])
def test_plurals_are_counted_as_the_same_entry(probe, text, expected):
    assert _occurrences(probe, text) == expected


def test_the_closing_boundary_still_excludes_longer_words():
    """The guarantee that makes widening safe. "Home" gains "Homes" and must
    still refuse "Homestead" — no offered form is followed by a boundary there.
    Without this the fix would trade a false negative for a false positive."""
    assert _occurrences("Home", "Homestead homesteading Homeric") == 0
    assert _occurrences("Home", "Home, Homes, and Homestead") == 2


def test_a_compound_ending_in_man_is_not_read_as_the_word_man():
    """`_IRREGULAR_PLURALS` is keyed on the WHOLE final word, so "human" must not
    inherit man → men. The -man → -men rule may still offer the dead form
    "humen"; a form that matches nothing is the cheap side of the trade."""
    assert _occurrences("human", "one human and two humans walked") == 2
    assert _occurrences("human", "the men arrived") == 0


def test_only_the_final_word_is_inflected():
    """English pluralises the head of a noun phrase. Widening every word would
    buy nothing — "anomalouses child" is not a string any book contains — and
    each extra alternative is another chance at a false positive."""
    assert _occurrences("anomalous child", "anomalouses child") == 0
    assert _occurrences("water witch", "the water witches came") == 1


def test_a_probe_not_ending_in_a_word_char_is_not_inflected():
    """Same condition that governs the closing \\b: "Hark!" has no word at the
    end to pluralise, and appending to the "!" could only produce nonsense."""
    assert _occurrences("Hark!", "He said Hark! and stopped.") == 1
    # No "s" is offered anywhere in the probe, so the pluralised spelling is not
    # a hit. ("Hark!s" WOULD hit, and always has: with no closing \b the probe
    # is a plain substring — untouched by this change, and the reason the
    # boundary is attached per-side in the first place.)
    assert _occurrences("Hark!", "Harks! only") == 0


def test_case_insensitive_across_the_inflected_forms():
    assert _occurrences("Greyface", "the GREYFACES and a greyface") == 2


def test_plural_forms_always_offers_the_probe_itself():
    """The floor under the whole widening: a word every rule below misses still
    counts exactly as it did before inflection tolerance existed."""
    from app.translator import _plural_forms

    for word in ["child", "box", "city", "wolf", "policeman", "xyzzy", "MAB", "II"]:
        assert word in _plural_forms(word), word


def test_plural_forms_come_out_longest_first():
    """So the alternation offers the fuller spelling first and a compiled pattern
    reads in the order a human would check it. Not a correctness property — the
    closing \\b backtracks to whichever form fits — which is why this asserts the
    order and not the matching."""
    from app.translator import _plural_forms

    for word in ["child", "box", "city", "wolf", "policeman", "egg"]:
        lengths = [len(f) for f in _plural_forms(word)]
        assert lengths == sorted(lengths, reverse=True), (word, _plural_forms(word))


# ── typographic tolerance ───────────────────────────────────────────────────
#
# The model writes ASCII punctuation into JSON; the typesetter does not. See the
# comment block above `_EQUIVALENT_CHARS` for the measurement.

def test_the_measured_regression_an_ascii_apostrophe_finds_the_typographic_one():
    """*Orchards of the Moon*, session 231: the prose holds 12 719 typographic
    apostrophes and 1 straight one, and the glossary spells every entry the
    other way — so `Moon's Spawn` counted ZERO against a book that says it 75
    times. Unlike the plural miss this one is TOTAL: the probe matches nowhere,
    so the entry is invisible to the floor and to the editor alike."""
    text = "Moon’s Spawn hung above the city. Below Moon’s Spawn, rain."
    assert _occurrences("Moon's Spawn", text) == 2


@pytest.mark.parametrize("probe, text", [
    # Either spelling in the probe finds either spelling in the prose — the
    # tolerance is symmetric, because which side is "wrong" is not knowable.
    ("K'rul", "the barrow of K’rul"),
    ("K’rul", "the barrow of K'rul"),
    ("K‘rul", "the barrow of K'rul"),
    ("Hoodʼs Breath", "he swore Hood's Breath"),
    # Double quotes are the identical mechanism at nil risk.
    ('the "Angry Janitor"', 'the “Angry Janitor” again'),
])
def test_punctuation_spelled_either_way_is_the_same_entry(probe, text):
    assert _occurrences(probe, text) == 1


def test_dashes_are_deliberately_not_folded():
    """MEASURED at 0 probes across the library, and refused on top of that: a
    hyphen joins a word where an em dash separates a clause, so folding them
    conflates two marks that are not doing the same job."""
    assert _occurrences("time-rate", "the time—rate of decay") == 0
    assert _occurrences("long-knife", "his long–knife") == 0


def test_a_probe_space_does_not_cross_a_paragraph_break():
    """The other refused widening: `\\s+` for a space gains 3 probes and would
    let a phrase match across a paragraph boundary, which is not that phrase."""
    assert _occurrences("House Absolute", "the House\n\nAbsolute was far") == 0


def test_tolerance_widens_punctuation_without_widening_letters():
    """The class must replace exactly one character with its twins and nothing
    else — a probe cannot start matching words that merely look similar."""
    assert _occurrences("don't", "dont know") == 0
    assert _occurrences("Moon's Spawn", "Moons Spawn") == 0
    assert _occurrences("Moon's Spawn", "Moon's Spawnling") == 0


def test_tolerance_survives_regex_metacharacters():
    """`_tolerant` replaces `re.escape`, so everything it does NOT widen must
    still come out literal — the guarantee `test_regex_metacharacters` pins for
    the plain path."""
    from app.translator import _tolerant

    assert _occurrences("C++", "C++ and C") == 1
    assert _occurrences("Mr. Polly", "Mr. Polly went out. Mr! Polly did not.") == 1
    assert _tolerant("a.b") == re.escape("a.b")


def test_folding_reaches_the_final_word_and_not_only_the_head():
    """U+02BC MODIFIER LETTER APOSTROPHE is a `\\w` character — the only foldable
    one that is — so `_FINAL_WORD_RE` swallows it and a probe spelled `Kʼrul` has
    its apostrophe in the FINAL WORD where the other spellings put it in the
    head. Fold only the head and this probe silently stops matching."""
    assert _occurrences("Kʼrul", "the barrow of K'rul") == 1
    assert _occurrences("Kʼrul", "the barrow of K’rul") == 1
    # The other spellings take the head path, which is the same assertion from
    # the other side — both routes have to fold or the tolerance is a coin flip.
    assert _occurrences("K'rul", "the barrow of Kʼrul") == 1


def test_the_plural_and_the_apostrophe_compose():
    """Both widenings run on the same probe: the head is folded, the final word
    is pluralised. A probe carrying an apostrophe AND appearing in the plural has
    to survive both at once."""
    assert _occurrences("Hood's hound", "two Hood’s hounds ran") == 1


# ── the floor, which is what the count is FOR ───────────────────────────────

def test_a_plural_only_term_now_survives_the_render_floor():
    """The end the fix exists for. A term the book uses five times, always in the
    plural, was counted 0 and dropped from the prompt as an entry that "cannot be
    rendered inconsistently" — while being exactly the kind that can."""
    from app.translator import prune_and_rank_glossary

    glossary = {"terms": [
        {"term": "necronaut", "description": "d"},
        {"term": "ghostwright", "description": "d"},
    ]}
    text = ("The necronauts went down. Necronauts again, and necronauts, "
            "and more necronauts, and still more necronauts. "
            "One ghostwright stood by.")
    kept = [t["term"] for t in prune_and_rank_glossary(glossary, text, "Swedish")["terms"]]
    assert kept == ["necronaut"], "the plural-only term must reach the prompt"


# ── rank_glossary_by_occurrence ─────────────────────────────────────────────

def test_names_are_ordered_by_frequency():
    glossary = {"names": ["Rare", "Common", "Middling"], "terms": []}
    text = "Common " * 10 + "Middling " * 3 + "Rare"
    assert rank_glossary_by_occurrence(glossary, text)["names"] == [
        "Common", "Middling", "Rare",
    ]


def test_absent_entries_sink_below_present_ones():
    # The series case: an earlier volume's names that never appear in this book
    # must fall below this book's own names rather than hold the cap's slots.
    glossary = {"names": ["Carried", "Local"], "terms": []}
    ranked = rank_glossary_by_occurrence(glossary, "Local appears here.")
    assert ranked["names"] == ["Local", "Carried"]


def test_ties_keep_extraction_order():
    glossary = {"names": ["First", "Second", "Third"], "terms": []}
    ranked = rank_glossary_by_occurrence(glossary, "First Second Third")
    assert ranked["names"] == ["First", "Second", "Third"]


def test_every_rankable_section_is_ordered():
    glossary = {
        "names": [], "terms": [
            {"term": "rare", "description": "d"},
            {"term": "common", "description": "d"},
        ],
        "character_voices": [
            {"name": "Minor", "speech_traits": "t", "register": "r"},
            {"name": "Major", "speech_traits": "t", "register": "r"},
        ],
        "idiomatic_phrases": [
            {"phrase": "seldom said", "suggested_translation": "x",
             "frequency": "rare", "context": "c"},
            {"phrase": "often said", "suggested_translation": "x",
             "frequency": "frequent", "context": "c"},
        ],
        "cultural_notes": [
            {"reference": "obscure", "category": "c", "handling_advice": "a"},
            {"reference": "familiar", "category": "c", "handling_advice": "a"},
        ],
        "name_renderings": [
            {"source": "Unseen", "target_rendering": "x"},
            {"source": "Seen", "target_rendering": "y"},
        ],
    }
    text = (
        "common common common rare "
        "Major Major Major Minor "
        "often said often said seldom said "
        "familiar familiar obscure "
        "Seen Seen"
    )
    ranked = rank_glossary_by_occurrence(glossary, text)
    assert [t["term"] for t in ranked["terms"]] == ["common", "rare"]
    assert [c["name"] for c in ranked["character_voices"]] == ["Major", "Minor"]
    assert [p["phrase"] for p in ranked["idiomatic_phrases"]] == [
        "often said", "seldom said",
    ]
    assert [n["reference"] for n in ranked["cultural_notes"]] == [
        "familiar", "obscure",
    ]
    assert [n["source"] for n in ranked["name_renderings"]] == ["Seen", "Unseen"]


def test_style_examples_are_left_alone():
    # Passages, not lookup keys — occurrence counting says nothing about them.
    examples = [
        {"source_passage": "b", "exemplary_translation": "x",
         "why_this_works": "w", "category": "narration"},
        {"source_passage": "a", "exemplary_translation": "y",
         "why_this_works": "w", "category": "dialogue"},
    ]
    ranked = rank_glossary_by_occurrence(
        {"names": [], "terms": [], "style_examples": examples}, "a a a b",
    )
    assert ranked["style_examples"] == examples


def test_empty_source_text_returns_the_glossary_untouched():
    glossary = {"names": ["B", "A"], "terms": []}
    assert rank_glossary_by_occurrence(glossary, "")["names"] == ["B", "A"]
    assert rank_glossary_by_occurrence(glossary, "") is glossary


def test_none_glossary_is_passed_through():
    assert rank_glossary_by_occurrence(None, "text") is None


def test_ranking_does_not_mutate_the_input():
    glossary = {"names": ["Rare", "Common"], "terms": []}
    rank_glossary_by_occurrence(glossary, "Common Common Rare")
    assert glossary["names"] == ["Rare", "Common"]


def test_unexpected_entry_shapes_do_not_raise():
    # A hand-edited glossary.json can hold a string where a dict belongs.
    glossary = {"names": ["A", 7, None], "terms": ["not-a-dict", {"term": "A"}]}
    ranked = rank_glossary_by_occurrence(glossary, "A A A")
    assert len(ranked["names"]) == 3
    assert len(ranked["terms"]) == 2


# ── The reason any of this exists: the cap ──────────────────────────────────

def test_ranking_changes_which_names_survive_the_60_cap():
    # 60 entries that never appear, then one that carries the book. Unranked,
    # the load-bearing name is the one the prompt drops.
    glossary = {"names": [f"Absent{i}" for i in range(60)] + ["Corvian"],
                "terms": []}
    text = "Corvian " * 200

    assert "Corvian" not in _format_glossary(glossary)
    assert "Corvian" in _format_glossary(rank_glossary_by_occurrence(glossary, text))
