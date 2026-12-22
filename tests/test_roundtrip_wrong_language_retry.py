"""The round-trip test's wrong-language retry, exercised without an API call.

`test_quality_roundtrip.py` is gated behind LIBYX_ROUNDTRIP=1 and costs real
money, so the logic that decides whether to retry has no coverage there. It is
load-bearing: it is what stops a model answering in the wrong language from
reading as a broken target language, which is exactly how D-525 lost an hour.

The helpers are pure functions over an EPUB on disk, so they can be driven with
fixtures instead of a provider. Nothing here calls a model.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from tests.test_quality_roundtrip import (
    _DETECTOR_CONFIDENCE,
    _detected_language,
    _run_with_retry,
    _wrong_language,
)

# The two texts the failure was actually made of: the English fixture, and the
# Swedish the back pass came home with instead.
_ENGLISH = (
    "The Garden at the End of the Lane. A Quiet Morning in Early Spring. "
    "The old iron gate opened slowly, creaking against the damp morning air. "
    "Birds sang in the tall green trees, and the light fell softly on the grass. "
    "First, she watered the roses growing along the eastern wall. "
    "Then she swept the narrow stone path leading down to the pond."
)
_SWEDISH = (
    "Trädgården vid vägens slut. En stilla morgon i tidig vår. "
    "Den gamla järngrinden öppnades långsamt, med ett knarrande ljud mot den "
    "fuktiga morgonluften. Fåglar sjöng i de höga gröna träden, och ljuset föll "
    "mjukt på gräset. Först vattnade hon rosorna som växte längs den östra muren. "
    "Sedan sopade hon den smala stengången ner till dammen."
)

_CONTAINER = (
    '<?xml version="1.0"?><container version="1.0" '
    'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
    '<rootfile full-path="c.opf" media-type="application/oebps-package+xml"/>'
    "</rootfiles></container>"
)
_OPF = (
    '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" '
    'version="3.0" unique-identifier="i"><metadata '
    'xmlns:dc="http://purl.org/dc/elements/1.1/">'
    '<dc:identifier id="i">x</dc:identifier><dc:title>t</dc:title>'
    "<dc:language>en</dc:language></metadata><manifest>"
    '<item id="c" href="c.xhtml" media-type="application/xhtml+xml"/>'
    "</manifest><spine><itemref idref=\"c\"/></spine></package>"
)


def _epub(text: str, path: Path) -> Path:
    doc = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
        + text + "</p></body></html>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", _CONTAINER)
        z.writestr("c.opf", _OPF)
        z.writestr("c.xhtml", doc)
    return path


@pytest.fixture
def english_epub(tmp_path: Path) -> Path:
    return _epub(_ENGLISH, tmp_path / "en.epub")


@pytest.fixture
def swedish_epub(tmp_path: Path) -> Path:
    return _epub(_SWEDISH, tmp_path / "sv.epub")


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    """The retry sleeps between attempts; nothing here needs to wait for it."""
    import tests.test_quality_roundtrip as roundtrip

    monkeypatch.setattr(roundtrip.time, "sleep", lambda *_: None)


# ── The detector ─────────────────────────────────────────────────────────────


def test_the_detector_names_the_third_language():
    """The binary guard cannot do this, which is why the test does not use it.

    On an en/ml pair `language_check.check_text` can only answer "English" or
    "Malayalam" (D-237). The failure was Swedish — neither — so the open set is
    the only thing that can name it.
    """
    assert _detected_language(_SWEDISH)[0] == "sv"
    assert _detected_language(_ENGLISH)[0] == "en"


def test_english_against_swedish_is_the_easy_end_of_the_detector():
    """The gate's premise. The open set is 88.4% overall and blurs no/nb/da —
    but not this pair, and not at chapter length."""
    for text in (_ENGLISH, _SWEDISH):
        assert _detected_language(text)[1] >= _DETECTOR_CONFIDENCE


def test_text_below_the_minimum_gives_no_verdict():
    """Fail-open: too little to judge must read as no signal, never as wrong."""
    assert _detected_language("Hej.") is None
    assert _detected_language("") is None


# ── The gate ─────────────────────────────────────────────────────────────────


def test_wrong_language_fires_on_the_observed_failure(swedish_epub: Path):
    reason = _wrong_language({"output_path": str(swedish_epub)}, "en")
    assert reason and "'sv'" in reason and "expected 'en'" in reason


def test_wrong_language_is_silent_on_a_correct_answer(english_epub: Path):
    assert _wrong_language({"output_path": str(english_epub)}, "en") is None


def test_a_missing_output_is_not_a_wrong_language(tmp_path: Path):
    """The caller's own assertions own that failure; this must not steal it."""
    assert _wrong_language({"output_path": str(tmp_path / "gone.epub")}, "en") is None
    assert _wrong_language({}, "en") is None


# ── The retry ────────────────────────────────────────────────────────────────


def test_a_slip_is_absorbed(english_epub: Path, swedish_epub: Path):
    """Two wrong answers then a right one returns, rather than failing.

    This is the whole point: the observed failure passed cleanly on re-run, so
    one extra call is the difference between a red suite and a true result.
    """
    attempts = {"n": 0}

    async def flaky():
        attempts["n"] += 1
        path = swedish_epub if attempts["n"] < 3 else english_epub
        return {"output_path": str(path)}

    result = _run_with_retry(
        lambda: flaky(), "Probe", expect_code="en", pass_name="back",
    )
    assert attempts["n"] == 3
    assert result["output_path"] == str(english_epub)


def test_a_persistent_wrong_language_still_fails(swedish_epub: Path):
    """Retrying must not become masking — and the message must say the language
    is not what is being judged, or the next reader draws the wrong conclusion."""
    attempts = {"n": 0}

    async def always_wrong():
        attempts["n"] += 1
        return {"output_path": str(swedish_epub)}

    with pytest.raises(BaseException) as caught:
        _run_with_retry(
            lambda: always_wrong(), "Malayalam", expect_code="en", pass_name="back",
        )
    message = str(caught.value)
    assert attempts["n"] == 3
    assert "'sv'" in message
    assert "not a verdict on Malayalam" in message


def test_without_an_expected_code_the_result_is_returned_unchecked(swedish_epub: Path):
    """The forward pass runs this way on purpose — the detector reads Bokmål as
    "no", so gating there would add flake instead of removing it."""
    async def once():
        return {"output_path": str(swedish_epub)}

    assert _run_with_retry(lambda: once(), "Probe")["output_path"] == str(swedish_epub)
