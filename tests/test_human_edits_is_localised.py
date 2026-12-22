"""The hand-editing credit is not in English on 58 targets (D-633).

`build_colophon` adds one row when a book carries hand edits — the person who
rewrote paragraphs is a contributor the colophon otherwise credits nobody for.
The three keys behind that row existed in the `English` block alone, and
`_label` falls back to English by design, so the credit read "Edited by hand:
7 paragraphs across 3 chapters" whatever the target language was.

**The corpus fingerprint cannot cover this at all**, for two independent
reasons, which is why the prediction for it was 0 of 1 003 rather than a named
set even though the harness language (Swedish) is one of the blocks filled:

  * the harness injects a FIXED colophon body (`COLOPHON_XHTML`) into
    `inject_colophon`, so `build_colophon` — and therefore every one of these
    keys — is never reached; and
  * the row only exists when `human_edits` is non-zero, which is a property of
    a job someone edited, not of a book on a shelf.

This is the whole proof. It is deliberately shaped like
`test_toc_start_is_localised.py`, because it is the same defect one row down.
"""
from __future__ import annotations

import pytest

from app.colophon import _L10N, _get_l10n, _label
from app.models import TARGET_LANGUAGES

KEYS = ("human_edits", "human_edits_value", "human_edits_value_one")


@pytest.mark.parametrize("key", KEYS)
def test_every_selectable_target_has_its_own(key: str) -> None:
    missing = [name for name, _code in TARGET_LANGUAGES
               if not _L10N.get(name, {}).get(key)]
    assert missing == [], f"{key} falls back to English for: {missing}"


@pytest.mark.parametrize("key", KEYS)
def test_the_two_legacy_macrolanguage_blocks_have_one_too(key: str) -> None:
    """59 blocks for 57 selectable targets: `Norwegian` and `Portuguese` are
    the macrolanguage keys kept from before each split, so a book translated
    then can still be rebuilt — and a rebuild renders the colophon again."""
    extra = set(_L10N) - {n for n, _c in TARGET_LANGUAGES}
    assert extra == {"Norwegian", "Portuguese"}
    for name in extra:
        assert _L10N[name].get(key)


@pytest.mark.parametrize("key", KEYS)
def test_no_target_silently_keeps_the_english_string(key: str) -> None:
    english = _L10N["English"][key]
    same = [name for name in _L10N
            if name != "English" and _label(_get_l10n(name), key) == english]
    assert same == [], f"still shipping the English {key}: {same}"


def test_both_placeholders_survive_every_translation() -> None:
    """A translated template that dropped `{chapters}` would render a number
    short, and one that renamed a placeholder would raise `KeyError` into the
    call site's fallback — which silently reverts that book to English."""
    for name, block in _L10N.items():
        template = block["human_edits_value"]
        assert "{paragraphs}" in template, name
        assert "{chapters}" in template, name
        assert template.format(paragraphs=7, chapters=3), name
        one = block["human_edits_value_one"]
        assert "{" not in one, f"{name}: the singular takes no placeholder"


def test_the_singular_and_plural_are_different_strings() -> None:
    """The call site picks between them on `edited == 1`. A block where they
    are equal has had one of the two pasted over the other."""
    same = [n for n, b in _L10N.items()
            if b["human_edits_value"] == b["human_edits_value_one"]]
    assert same == [], same
