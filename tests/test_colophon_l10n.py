"""Colophon _L10N coverage — verifies that all language entries exist and
contain the expected keys. Specifically exercises the CJK languages added
in the Tier 1 + CJK expansion (commit 2 of feat(i18n) series)."""

import pytest
from app.colophon import _L10N, _get_l10n

_REQUIRED_KEYS = {
    "page_title", "lang", "book_fallback", "author_fallback", "intro",
    "production_details", "source_language", "target_language",
    "created", "translation", "polish", "model", "mode", "glossary",
    "intensity", "temperature", "runtime", "summary", "total_runtime",
    "chapters_translated", "chapters_of", "sections_preserved",
    "in_source_language", "cost", "tokens", "tokens_in", "tokens_out",
    "cache", "cache_read", "cache_written", "cache_saved", "auto_norm",
    "auto_norm_failed", "auto_norm_no_source", "auto_norm_count",
    "seconds", "second", "minutes", "minute", "hours", "hour",
}


@pytest.mark.parametrize("lang", list(_L10N.keys()))
def test_l10n_entry_has_all_required_keys(lang: str) -> None:
    entry = _L10N[lang]
    missing = _REQUIRED_KEYS - entry.keys()
    assert not missing, f"_L10N[{lang!r}] missing keys: {missing}"


@pytest.mark.parametrize("lang", list(_L10N.keys()))
def test_l10n_entry_has_no_empty_values(lang: str) -> None:
    entry = _L10N[lang]
    empty = [k for k, v in entry.items() if not v]
    assert not empty, f"_L10N[{lang!r}] has empty values for: {empty}"


# ── CJK-specific checks ───────────────────────────────────────────────────────

def test_japanese_colophon_key_values() -> None:
    d = _get_l10n("Japanese")
    assert d["lang"] == "ja"
    assert d["page_title"] == "この翻訳について"
    assert d["translation"] == "翻訳"
    assert d["hour"] == "時間"


def test_mandarin_simplified_colophon_key_values() -> None:
    d = _get_l10n("Mandarin (Simplified)")
    # Moved from bare "zh" when Traditional was added: with both Han scripts
    # selectable, an unqualified code leaves one of the pair for the reading
    # system to guess, and the two scripts render shared codepoints differently.
    assert d["lang"] == "zh-Hans"
    assert d["page_title"] == "关于本译文"
    assert d["translation"] == "翻译"
    assert d["hour"] == "小时"


def test_korean_colophon_key_values() -> None:
    d = _get_l10n("Korean")
    assert d["lang"] == "ko"
    assert d["page_title"] == "이 번역에 대하여"
    assert d["translation"] == "번역"
    assert d["hour"] == "시간"


def test_get_l10n_falls_back_to_english_for_unknown_language() -> None:
    d = _get_l10n("Klingon")
    assert d["lang"] == "en"


# ── human editing (D-40x): the person who rewrote paragraphs gets credited ────

def _summary_stats(**extra):
    base = {
        "kind": "translate", "model": "m", "model_label": "M",
        "mode": "standard", "mode_label": "Realtime",
        "started_at": 1000.0, "finished_at": 2000.0,
        "total_chapters": 10, "translatable_chapters": 8,
    }
    base.update(extra)
    return base


def test_colophon_prints_the_target_language_as_named():
    # `.capitalize()` lower-cased everything after the first letter and the
    # page said "Mandarin (simplified)" (docs/I18N_INVESTIGATION.md F7.2).
    from app.colophon import build_colophon_xhtml

    for name in ("Mandarin (Simplified)", "Serbian (Cyrillic)", "Norwegian (Bokmål)"):
        doc = build_colophon_xhtml(
            meta={"title": "T", "author": "A"}, epub_id="abc123",
            target_language=name, translate_stats=None, polish_stats=None,
        )
        assert f"<dd>{name}</dd>" in doc, name


def test_colophon_reports_hand_edited_paragraphs():
    from app.colophon import build_colophon_xhtml

    doc = build_colophon_xhtml(
        meta={"title": "T", "author": "A"}, epub_id="abc123",
        target_language="Swedish",
        translate_stats=_summary_stats(human_edits=12, human_edit_chapters=3),
        polish_stats=None,
    )
    assert "Handredigerat:" in doc                # D-633: no longer English
    assert "12" in doc
    assert "3" in doc


def test_colophon_says_nothing_when_no_one_edited():
    """An unedited book must read exactly as it did before the row existed."""
    from app.colophon import build_colophon_xhtml

    doc = build_colophon_xhtml(
        meta={"title": "T", "author": "A"}, epub_id="abc123",
        target_language="Swedish",
        translate_stats=_summary_stats(), polish_stats=None,
    )
    assert "Edited by hand" not in doc


def test_colophon_label_falls_back_to_english_for_an_unfilled_language():
    """The 59 language blocks are hand-maintained; a row added to English first
    must degrade to an English caption, never fail the whole EPUB build.

    Asserted against a block that is MISSING the key rather than against a
    named language: every block is complete today (D-630, D-633), and a test
    that needs one to be unfilled stops testing the fallback the moment the
    gap it happened to point at is closed. It pinned `human_edits` and went
    red when that gap was filled — which is the right defect to have found and
    the wrong way to have found it."""
    from app.colophon import _L10N, _label

    swedish = _L10N["Swedish"]
    assert _label({}, "human_edits") == "Edited by hand:"
    assert _label({"created": "x"}, "human_edits") == "Edited by hand:"
    # and a key that exists in the language wins over the fallback
    assert _label(swedish, "created") == swedish["created"]
    assert _label(swedish, "human_edits") == swedish["human_edits"] != "Edited by hand:"


def test_colophon_edit_value_is_never_half_translated():
    """One template for the whole value, not a sentence assembled from separate
    words. Assembling it borrowed the target language's connector while the
    nouns fell back to English — "1 paragraphs av 1 chapters"."""
    from app.colophon import _L10N, build_colophon_xhtml

    doc = build_colophon_xhtml(
        meta={"title": "T", "author": "A"}, epub_id="abc123",
        target_language="Swedish",
        translate_stats=_summary_stats(human_edits=12, human_edit_chapters=3),
        polish_stats=None)
    value = _L10N["Swedish"]["human_edits_value"].format(paragraphs=12, chapters=3)
    assert value in doc
    # The whole value comes from ONE key. If it were assembled, the English
    # nouns would still be in there next to the Swedish connector.
    assert "paragraphs" not in doc and "chapters" not in doc


def test_colophon_edit_value_is_singular_for_one_paragraph():
    from app.colophon import build_colophon_xhtml

    doc = build_colophon_xhtml(
        meta={"title": "T", "author": "A"}, epub_id="abc123",
        target_language="Swedish",
        translate_stats=_summary_stats(human_edits=1, human_edit_chapters=1),
        polish_stats=None)
    from app.colophon import _L10N

    assert f">{_L10N['Swedish']['human_edits_value_one']}<" in doc
    assert "paragraph" not in doc
    assert _L10N["Swedish"]["human_edits_value"].split("{paragraphs}")[1][:8] not in doc
