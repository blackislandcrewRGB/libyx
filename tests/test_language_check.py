"""The wrong-language guard.

Cases are drawn from what the measurement on 705 paragraphs of Libyx's own real
translated output actually showed (see app/language_check.py), not from
invented edge cases: the guard must catch a source-language chapter, must not
fire on short text, and must fail open on anything it cannot judge.
"""

from __future__ import annotations

import pytest

from app.language_check import (
    MIN_CHARS,
    chapter_plain_text,
    check_text,
    detector_available,
    language_code,
    reset_cache,
)

# Long enough to clear MIN_CHARS — which is the point: the guard is specified to
# run on an aggregated chapter, never on a paragraph.
SV = (
    "Han steg upp i gryningen och gick ner till stranden där båtarna låg förtöjda. "
    "Vinden hade mojnat under natten och havet låg blankt som en spegel. Det var "
    "första gången på flera veckor som han kände sig riktigt lugn i kroppen. "
    "Hon väntade redan vid bryggan med kaffet i en termos och sade ingenting."
)
EN = (
    "He rose at dawn and walked down to the shore where the boats lay moored. "
    "The wind had died during the night and the sea lay flat as a mirror. It was "
    "the first time in weeks that he had felt truly calm. She was already waiting "
    "at the jetty with coffee in a thermos and said nothing at all."
)
DE = (
    "Er stand im Morgengrauen auf und ging hinunter zum Ufer, wo die Boote vertäut "
    "lagen. Der Wind hatte sich in der Nacht gelegt und das Meer lag glatt wie ein "
    "Spiegel. Es war das erste Mal seit Wochen, dass er sich wirklich ruhig fühlte. "
    "Sie wartete bereits am Steg mit Kaffee in einer Thermoskanne und sagte nichts."
)


@pytest.fixture(autouse=True)
def _fresh():
    reset_cache()
    yield
    reset_cache()


def test_translated_output_passes():
    v = check_text(SV, target_language="Swedish", source_language="en")
    assert v.state == "ok"
    assert v.is_wrong_language is False


def test_source_language_output_is_caught():
    """The failure the guard exists for: a well-formed chapter that was never
    translated, or was answered in the wrong language. Structurally perfect, so
    nothing else in the pipeline would notice."""
    v = check_text(EN, target_language="Swedish", source_language="en")
    assert v.state == "source"
    assert v.is_wrong_language is True
    assert "English" not in v.reason or "Swedish" in v.reason


def test_works_for_a_non_english_source():
    """Source is not always English — 'fell back to English' is only one of the
    two failure shapes, and the other is 'never translated at all'."""
    v = check_text(DE, target_language="Swedish", source_language="German")
    assert v.is_wrong_language is True
    v = check_text(SV, target_language="Swedish", source_language="German")
    assert v.state == "ok"


def test_short_text_is_never_judged():
    """Measured: accuracy is 78% below 100 chars against 94% above 300. A guard
    that fires on short text produces false alarms, which is how a real signal
    gets switched off and stays off."""
    v = check_text("Hej.", target_language="Swedish", source_language="en")
    assert v.state == "unknown"
    assert "too short" in v.reason
    assert len("Hej.") < MIN_CHARS


def test_unknown_language_fails_open():
    v = check_text(SV, target_language="Klingon", source_language="en")
    assert v.state == "unknown"
    v = check_text(SV, target_language="Swedish", source_language="")
    assert v.state == "unknown"


def test_same_source_and_target_is_not_judged():
    v = check_text(EN, target_language="English", source_language="en")
    assert v.state == "unknown"


def test_missing_detector_fails_open(monkeypatch):
    """The dependency must never be able to fail a translation job."""
    import builtins
    real_import = builtins.__import__

    def boom(name, *a, **kw):
        if name.startswith("py3langid"):
            raise ModuleNotFoundError("py3langid")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", boom)
    v = check_text(SV, target_language="Swedish", source_language="en")
    assert v.state == "unknown"
    assert v.is_wrong_language is False


@pytest.mark.parametrize("value,expected", [
    ("Swedish", "sv"), ("Czech", "cs"), ("Finnish", "fi"),
    ("en", "en"), ("en-US", "en"), ("pt-BR", "pt"), ("EN", "en"),
    ("", None), (None, None), ("Not A Language", None),
])
def test_language_code_accepts_names_and_codes(value, expected):
    """Both forms are real: the target arrives as an English name from the UI,
    the source as a BCP-47 code from the EPUB's metadata."""
    assert language_code(value) == expected


def test_every_target_language_the_app_offers_resolves():
    """A target the picker offers but the guard cannot code would silently
    disable the check for that language."""
    from app.epub import _ENGLISH_TO_BCP47

    unresolved = [name for name in _ENGLISH_TO_BCP47 if language_code(name) is None]
    assert unresolved == []


def test_chapter_text_takes_prose_and_ignores_markup():
    xhtml = """<?xml version="1.0" encoding="utf-8"?>
    <html xmlns="http://www.w3.org/1999/xhtml" lang="sv">
      <head><title>chapter title in head</title></head>
      <body>
        <div class="chapter" id="ch01">
          <h1>Första kapitlet</h1>
          <p>Han steg upp i gryningen.</p>
          <p>Hon väntade vid bryggan.</p>
        </div>
      </body>
    </html>"""
    text = chapter_plain_text(xhtml)
    assert "Första kapitlet" in text
    assert "Han steg upp i gryningen." in text
    assert "Hon väntade vid bryggan." in text
    # Attribute values and <head> are Latin-alphabet noise that drags a short
    # chapter toward English.
    assert "chapter" not in text
    assert "in head" not in text


def test_chapter_text_survives_malformed_markup():
    assert chapter_plain_text("<p>unclosed") is not None
    assert chapter_plain_text("") == ""
    assert chapter_plain_text("not xml at all") == ""


def test_end_to_end_on_a_chapter_shaped_document():
    """The realistic call: aggregate a chapter, then judge it once."""
    body = "".join(f"<p>{s.strip()}.</p>" for s in EN.split(".") if s.strip())
    xhtml = f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{body}</body></html>'
    v = check_text(chapter_plain_text(xhtml),
                   target_language="Swedish", source_language="en")
    assert v.is_wrong_language is True


def test_detector_reports_itself_armed():
    """Guards the one thing this module cannot detect about itself.

    Every failure path here returns "unknown", so a missing dependency or a
    model file the PyInstaller spec forgot to collect would disable the check
    permanently and silently. The sidecar logs this at startup for exactly that
    reason; this asserts the signal is truthful in a working environment.
    """
    assert detector_available() is True
