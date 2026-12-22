"""The apostrophe is canonicalised to U+2019, not flattened to ASCII.

`_normalize_quotes` used to map `’` -> `'` alongside the double-quote family.
That was symmetric-looking and wrong: something downstream puts the DOUBLES back
(`app.typography` re-emits them per target language, treating every member of the
family as a delimiter), and nothing at all puts the apostrophe back — typography
states outright that single quotes are left alone, which D-188 recorded as a v1
boundary. So the mapping was a deletion, and the reader got `l'homme` where the
typesetter writes `l’homme`.

Measured over the 97 raw batch responses in the real library, counting only marks
between two letters: 1 668 of 2 211 (75.4 %) were ALREADY U+2019 and all of them
were flattened; 10 of the 12 books mixed the two spellings, which is why the fix
canonicalises rather than simply stopping.

See docs/I18N_INVESTIGATION.md F1.4.
"""

from __future__ import annotations

import pytest

from app.translator import _normalize_quotes


# ── what it converts ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("l'homme", "l’homme"),                    # French elision
        ("Don't stop", "Don’t stop"),              # English contraction
        ("O'Brien's hat", "O’Brien’s hat"),        # name + genitive
        ("dell'arte", "dell’arte"),                # Italian
        ("l'aigua", "l’aigua"),                    # Catalan
        ("l'homme et l’enfant", "l’homme et l’enfant"),   # the mixing case
    ],
)
def test_an_apostrophe_between_letters_becomes_u2019(raw, expected):
    assert _normalize_quotes(raw) == expected


def test_a_typographic_apostrophe_is_never_flattened():
    """The regression this file exists for."""
    assert _normalize_quotes("she’s here") == "she’s here"


# ── what it deliberately leaves alone ────────────────────────────────────────


@pytest.mark.parametrize(
    "raw",
    [
        "'Botten', sa han",     # a leading `'` is a quotation mark, not an elision
        "rock 'n' roll",        # both sides are word boundaries
        "5'11\"",               # prime after a digit
        "'99 was a good year",  # elided year
        "s'",                   # trailing, nothing after it
    ],
)
def test_word_boundaries_and_digits_are_not_guessed_at(raw):
    """`'` at a boundary may be a single quotation mark — the same ambiguity
    `app.typography` refuses to resolve, and this does not resolve it either."""
    assert _normalize_quotes(raw) == raw


def test_hebrew_keeps_the_model_s_own_mark():
    """Hebrew writes this position with a geresh (U+05F3). Which mark belongs
    there is not something this repo has measured, so the model's own choice
    stands rather than being moved to a third spelling that is also not right."""
    assert _normalize_quotes("צ'ק ו'ה") == "צ'ק ו'ה"


def test_u02bc_is_left_alone():
    """U+02BC is a modifier LETTER — `Kʼrul` is spelled, not punctuated."""
    assert _normalize_quotes("Kʼrul") == "Kʼrul"


# ── markup safety ────────────────────────────────────────────────────────────


def test_single_quoted_attributes_survive():
    """A model that writes `class='x'` would otherwise have its attribute quotes
    rewritten into ones no XML parser accepts."""
    html = "<a href='x.html' class='c' title='l\\'ami'>text</a>"
    assert _normalize_quotes(html) == html


def test_tags_are_transparent_to_the_adjacency_rule():
    """`d'<em>or</em>` is an elision that happens to have markup after it."""
    assert _normalize_quotes("l'<em>homme</em> d'or") == "l’<em>homme</em> d’or"
    assert _normalize_quotes("<em>l</em>'homme") == "<em>l</em>’homme"


def test_prose_converts_while_attributes_do_not():
    assert (_normalize_quotes("<a href='x' class='c'>l'ami</a> d'<b>or</b>")
            == "<a href='x' class='c'>l’ami</a> d’<b>or</b>")


# ── the double-quote family is unchanged ─────────────────────────────────────


def test_doubles_still_collapse_to_ascii():
    """`app.typography` re-emits these per target language and treats every
    member as a delimiter, so flattening them loses nothing."""
    assert _normalize_quotes('„G“ ”h” «B» “c”') == '"G" "h" "B" "c"'


def test_a_block_with_no_apostrophe_is_returned_unchanged():
    for raw in ("", "plain text", "<p>ingen apostrof här</p>", "“x”"):
        out = _normalize_quotes(raw)
        assert "'" not in out


def test_length_is_preserved_so_the_guards_still_agree():
    """The rewrite is one character for one — the omission/hallucination ratios
    compare this output against the source and must not shift under it."""
    for raw in ("l'homme d'or", "<a href='x'>l'ami</a>", "„G“ l'a"):
        assert len(_normalize_quotes(raw)) == len(raw)
