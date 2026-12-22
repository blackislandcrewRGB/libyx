"""One book's metadata must not disarm the wrong-language guard for the process.

`_identifier` caches a per-pair detector, and every failure to build one set the
module-global `_unavailable = True`. Only one of the two failures that reach
that line is global: py3langid or its model file missing, which is a property of
the build and stays true forever. The other is per-pair — `set_languages`
raises `ValueError: Unknown language code eng` for any code outside the model's
vocabulary, and `language_code` accepts any 2-3 letter primary subtag, so a book
whose `dc:language` reads `eng` or `swe` (an ISO 639-2 code, which real EPUBs
carry) lands there.

The consequence is silent by construction: the guard fails open, so from the
next book onward every `check_text` returns `unknown` with "detector
unavailable" and nothing anywhere looks wrong. The startup log line that says
whether the guard is armed was written at startup and is now a lie.
"""

from __future__ import annotations

import pytest

from app import language_check


@pytest.fixture(autouse=True)
def _clean_module_state():
    language_check.reset_cache()
    yield
    language_check.reset_cache()


# Long enough to clear MIN_CHARS, and unambiguously English.
_ENGLISH = (
    "The morning light came slowly through the tall windows of the library, "
    "and the old man sat reading the same page he had been reading for an hour, "
    "turning the paper over between his fingers without seeing any of the words "
    "that were printed there in the quiet of that long and ordinary afternoon."
)


def test_a_three_letter_dc_language_does_not_disarm_the_next_book():
    """The reported trigger, and the damage is to the book after it.

    The blast radius is every pair not ALREADY cached, which the report stated
    as "the whole process". `_identifier` returns a cached identifier before it
    consults `_unavailable`, so a pair built before the poisoning keeps working
    — and `en`/`sv` is always one of those, because the sidecar calls
    `detector_available()` at startup to log whether the guard is armed. That
    detail is why this has to be measured with a *different* pair than the one
    startup warms, and it makes the bug quieter, not smaller: the guard goes on
    working for the language the developer tests with.
    """
    assert language_check.detector_available(), "guard must start armed"

    # Book 1: dc:language="eng" — a valid ISO 639-2 code the model cannot use.
    poisoned = language_check.check_text(
        _ENGLISH, target_language="Swedish", source_language="eng"
    )
    assert poisoned.state == "unknown", "this pair genuinely cannot be judged"

    # Book 2: an ordinary pair, never seen before in this process.
    verdict = language_check.check_text(
        _ENGLISH, target_language="German", source_language="en"
    )
    assert verdict.state == "source", (
        "the guard was disarmed by the previous book's metadata; untranslated "
        f"English shipped as German unnoticed (got {verdict.state!r}: "
        f"{verdict.reason})"
    )
    assert language_check._identifier("de", "fr") is not None, (
        "one book's dc:language left the guard refusing to build any further "
        "pair for the rest of the process"
    )


def test_an_unusable_pair_is_not_retried_into_a_stall():
    """Refusing the pair must still be cheap on repeat.

    Every chapter of the poisoned book asks again; rebuilding the model each
    time would trade a silent guard for a slow one.
    """
    calls = []
    real = language_check.LanguageIdentifier_from_pickled_model_probe = None  # noqa: F841

    import py3langid.langid as langid

    original = langid.LanguageIdentifier.from_pickled_model

    def counting(*a, **kw):
        calls.append(1)
        return original(*a, **kw)

    langid.LanguageIdentifier.from_pickled_model = staticmethod(counting)
    try:
        for _ in range(5):
            language_check.check_text(
                _ENGLISH, target_language="Swedish", source_language="eng"
            )
    finally:
        langid.LanguageIdentifier.from_pickled_model = original

    assert len(calls) <= 1, (
        f"the unusable pair rebuilt the model {len(calls)} times — once per "
        "chapter of the book"
    )


def test_a_genuinely_missing_detector_still_disables_the_guard():
    """The global latch must survive for the failure that really is global.

    A frozen build that lost the model file has nothing to retry, and retrying
    per pair would pay the import cost on every chapter of every book.
    """
    import py3langid.langid as langid

    original = langid.LanguageIdentifier.from_pickled_model

    def boom(*_a, **_kw):
        raise ImportError("model file missing from the bundle")

    langid.LanguageIdentifier.from_pickled_model = staticmethod(boom)
    try:
        assert language_check._identifier("en", "sv") is None
        assert not language_check.detector_available()
        # Latched: a second, different pair must not try to load it again.
        calls_before = language_check._unavailable
        assert calls_before is True
        assert language_check._identifier("de", "fr") is None
    finally:
        langid.LanguageIdentifier.from_pickled_model = original
