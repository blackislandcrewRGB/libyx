"""A body heading is used only when it plausibly names a chapter (D-635).

`_toc_entry_title` preferred any heading it could extract over the localised
generic string. Measured over the 36 books whose synthesised entry takes that
branch: 21 are real chapter or section titles, 9 are bare numerals, 3 are
structural labels, 2 are short words, and one is a scene-break asterism which is
today that book's entire preview table of contents. So roughly a quarter of the
"good" branch shipped something worse than the string it was preferred over.

The rule is one clause — a heading with no letter in any script is not a chapter
name — and it was derived from those 36 rather than invented: 10 rejected, 0
false positives, 0 false negatives against a hand classification.
"""
from __future__ import annotations

import pytest

from app.epub import names_a_chapter

# Verbatim from the corpus, restricted to the strings that carry no book's own
# text (D-610). This is the whole of that subset, not a sample.
REAL_REJECTS = ["1", "2", "263", "*\xa0\xa0\xa0*\xa0\xa0\xa0*"]
REAL_KEEPS = ["Part 1", "Chapter 1", "ACT I", "ONE"]


@pytest.mark.parametrize("heading", REAL_REJECTS)
def test_the_measured_rejects_are_rejected(heading: str) -> None:
    assert not names_a_chapter(heading)


@pytest.mark.parametrize("heading", REAL_KEEPS)
def test_a_structural_label_is_kept(heading: str) -> None:
    """Conservative at the boundary on purpose: the fallback names nothing, so
    `Part 1` is worth more than `Start of book`."""
    assert names_a_chapter(heading)


@pytest.mark.parametrize("heading,script", [
    ("序", "Chinese, one ideograph"),
    ("第三章", "Chinese, chapter three"),
    ("はじめに", "Japanese"),
    ("서문", "Korean"),
    ("مقدمة", "Arabic"),
    ("פרק א", "Hebrew"),
    ("Глава", "Cyrillic"),
    ("Κεφάλαιο", "Greek"),
    ("प्रस्तावना", "Devanagari"),
    ("บทนำ", "Thai"),
])
def test_every_script_passes(heading: str, script: str) -> None:
    """The corpus is English-heavy and the app has 57 targets. Unicode category
    L is true of CJK ideographs, Arabic and Hebrew letters, Cyrillic, Greek,
    Devanagari and Thai alike, so the rule cannot be Latin-shaped — including
    for a title that is a SINGLE character, which a length threshold would have
    thrown away."""
    assert names_a_chapter(heading), script


@pytest.mark.parametrize("heading", [
    "١٢٣",          # Arabic-Indic digits
    "一",            # NOTE: this is a CJK ideograph, not a digit — see below
])
def test_digits_in_other_scripts(heading: str) -> None:
    """Arabic-Indic digits carry no letter and are rejected like ASCII ones.

    `一` is the Chinese numeral one and is NOT rejected, because Unicode
    classifies it as a letter (`Lo`) rather than a digit — and because it is
    also a perfectly good one-character heading. The rule cannot tell those
    apart and does not try; erring towards keeping is the stated bias.
    """
    import unicodedata
    expected = any(unicodedata.category(c).startswith("L") for c in heading)
    assert names_a_chapter(heading) is expected


@pytest.mark.parametrize("heading", [
    "", "   ", "…", "***", "— — —", "(1)", "[42]", "§", "· · ·", "IV.".replace("IV", "7"),
])
def test_ornament_and_numbering_is_rejected(heading: str) -> None:
    assert not names_a_chapter(heading)


def test_a_bare_roman_numeral_is_deliberately_kept(heading: str = "IV") -> None:
    """Not a bug. The clause that would reject it fires on 0 of the 36 measured
    headings, and the letters it is built from spell ordinary words — CIVIL,
    MIX, MILD, DIM and LID are all made only of I V X L C D M. A rule with a
    measurable false-positive rate and a measured true-positive rate of zero is
    not worth having, so it was not written."""
    assert names_a_chapter(heading)
    for word in ("CIVIL", "MIX", "MILD", "DIM", "LID"):
        assert names_a_chapter(word)


def test_the_chain_falls_through_to_the_generic(monkeypatch) -> None:
    """The point of the rule: a rejected heading must reach `toc_start` in the
    target language, not an empty string and not the file name."""
    from app.colophon import _L10N
    from app.epub import _toc_entry_title

    item = type("I", (), {"title": "", "content": b"<html><body><h1>263</h1></body></html>",
                          "get_content": lambda self: self.content})()
    assert _toc_entry_title(item, "Swedish") == _L10N["Swedish"]["toc_start"]
