"""The synthesised table-of-contents entry is not in English on 58 targets.

`_synthesise_minimal_toc` (D-619) mints one entry for a book that reaches the
writer with no navigation, and labels it `toc_start` when the document offers
neither a `<title>` nor a heading. That label existed in the `English` block
only, so `_label`'s English fallback shipped "Start of book" as the single
line of the table of contents in every other target language — 156 of the 192
books that still reach the guard after D-628.

The corpus fingerprint cannot cover this: it runs one target language
(Swedish), so 57 of the 58 blocks are unreachable from it. This is the proof
for the rest.
"""
from __future__ import annotations

from app.colophon import _L10N, _get_l10n, _label
from app.models import TARGET_LANGUAGES


def test_every_selectable_target_has_its_own_toc_start() -> None:
    missing = [name for name, _code in TARGET_LANGUAGES
               if not _L10N.get(name, {}).get("toc_start")]
    assert missing == [], (
        "these targets fall back to the English 'Start of book' in the one "
        f"line of their table of contents: {missing}")


def test_the_two_legacy_macrolanguage_blocks_have_one_too() -> None:
    """`_L10N` carries 59 blocks for 57 selectable targets: 'Norwegian' and
    'Portuguese' are the macrolanguage keys kept for books translated before
    each split, and a book translated then can still be rebuilt."""
    extra = set(_L10N) - {n for n, _c in TARGET_LANGUAGES}
    assert extra == {"Norwegian", "Portuguese"}
    for name in extra:
        assert _L10N[name].get("toc_start")


def test_no_target_silently_keeps_the_english_string() -> None:
    """A missing translation degrades to English by design (`_label`), which is
    exactly what made this invisible. Anything that still reads 'Start of book'
    is either English or an untranslated block."""
    english = _L10N["English"]["toc_start"]
    same = [name for name in _L10N
            if name != "English" and _label(_get_l10n(name), "toc_start") == english]
    assert same == [], f"still shipping the English label: {same}"
