"""The first-run guide has to learn about a provider when the app does.

Two providers (Mistral, DeepSeek) shipped as first-class key rows in Settings
while the guide a new user reads on launch still named four. Nothing failed:
the guide is prose, and prose has no referent to check itself against. The
guide even carried the OPPOSITE of the truth — it sent users to DeepSeek "via
OpenRouter", months after DeepSeek got its own key row, and called it the
cheapest option after a repricing that made it not (D-422 fixed the same claim
on the website).

The gates here are structural, never editorial: they ask whether every provider
the app takes a key for is NAMED where the guide introduces providers, and
whether the batch claim names the providers that cannot batch. What the prose
says about a provider is a writing decision; that it says anything at all is
not.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")
_EN = json.loads(
    (_ROOT / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))

# Display names as the guide writes them, keyed by the `data-provider` value on
# the Settings row. "gemini" is the storage name; the app has always shown the
# provider as Google (D-011 keeps the two apart deliberately).
_DISPLAY_NAME = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "mistral": "Mistral",
    "deepseek": "DeepSeek",
    "gemini": "Google",
    "openrouter": "OpenRouter",
}


def _settings_providers() -> list[str]:
    """Every provider Libyx takes an API key for, read off the Settings rows."""
    return re.findall(r'<section class="provider-row" data-provider="(\w+)"', _HTML)


def _fragment(start: str, end: str) -> str:
    """The slice of index.html between two anchors, both of which must exist."""
    assert start in _HTML, f"anchor gone from index.html: {start}"
    body = _HTML.split(start, 1)[1]
    assert end in body, f"anchor gone from index.html: {end}"
    return body.split(end, 1)[0]


def test_the_settings_rows_are_the_six_we_think_they_are() -> None:
    """The other tests are only as good as this list. If a provider is added,
    this fails first and says so, rather than the coverage tests failing with a
    KeyError on a name nobody has written down yet."""
    assert _settings_providers() == list(_DISPLAY_NAME), (
        "the Settings key rows changed; update _DISPLAY_NAME (and the guide)"
    )


@pytest.mark.parametrize("provider", list(_DISPLAY_NAME))
def test_the_onboarding_key_screen_offers_every_provider(provider: str) -> None:
    """Screen 2 is where a first-run user goes to get a key. A provider missing
    from it is invisible to exactly the user who has no other way to learn it
    exists."""
    screen2 = _fragment('<section data-screen-id="2">', "</section>")
    names = re.findall(
        r'<span class="onboarding-provider-name">([^<]+)</span>', screen2)
    assert _DISPLAY_NAME[provider] in names, (
        f"{_DISPLAY_NAME[provider]} takes an API key but the first-run guide's "
        f"key screen does not offer one; it lists {names}"
    )


@pytest.mark.parametrize("provider", list(_DISPLAY_NAME))
def test_the_api_help_modal_explains_every_provider(provider: str) -> None:
    """The modal the guide links to ("What's an API key, and is it safe?") is
    the long form of the same list — one accordion item per provider."""
    accordion = _fragment('<div class="api-help-accordion">', "</div><!-- .api-help-accordion -->")
    names = re.findall(r'<span class="api-help-name">([^<]+)</span>', accordion)
    assert _DISPLAY_NAME[provider] in names, (
        f"{_DISPLAY_NAME[provider]} has no section in the API-key help modal; "
        f"it explains {names}"
    )


def test_the_guides_batch_claim_names_the_providers_that_cannot_batch() -> None:
    """Screen 2 promises a half-price Batch option "on most models". Two
    providers run no batch queue, and the frontend greys the option out for
    them — the sentence has to name them, or the promise reads as universal.

    Read against the frontend's own set rather than a literal list: that set is
    itself pinned to the backend by test_gemini_free_tier_gating, so this is one
    link in a chain, not a fourth copy of the same fact.
    """
    ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    block = ts.split("const SCHEMA_BATCH_PROVIDERS", 1)[1].split(";", 1)[0]
    can_batch = set(re.findall(r'"(\w+)"', block))
    assert can_batch, "SCHEMA_BATCH_PROVIDERS no longer parses as a literal set"

    note = _EN["prose.onboarding.screen2.costNote"]
    for provider in _DISPLAY_NAME:
        if provider in can_batch:
            continue
        assert _DISPLAY_NAME[provider] in note, (
            f"{_DISPLAY_NAME[provider]} cannot batch, and the first-run guide's "
            f"cost note does not say so: {note!r}"
        )


def test_every_string_the_guide_shows_has_an_english_entry() -> None:
    """A data-i18n key with no en.json entry renders the HTML fallback forever
    and is invisible to the 42-language sweep — the fallback and the catalogue
    drift apart with nothing reporting it (D-422)."""
    guide = _fragment('<dialog id="onboarding-dialog"', "</dialog>")
    keys = set()
    for attr in re.findall(r'data-i18n(?:-html)?="([^"]+)"', guide):
        for part in attr.split(";"):
            keys.add(re.sub(r"^\[[^\]]+\]", "", part))
    missing = sorted(k for k in keys if k not in _EN)
    assert not missing, f"first-run guide keys absent from en.json: {missing}"
