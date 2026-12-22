"""The Balance button exists on exactly the providers that can answer one.

Two of the six will tell a plain inference key what is left on the account.
The other four were MEASURED refusing that key — OpenAI's legacy endpoint wants
a browser session, its costs API wants a scope, Anthropic rejects the
credential outright, Mistral has no such route
(docs/ACCOUNT_STATUS_INVESTIGATION.md §3.1).

So the button's presence is a factual claim about a provider, not a styling
choice, and it is wrong in both directions: on a provider that cannot answer it
is a button that always fails, and missing from one that can it is a feature
nobody finds. This ties the markup to the Rust implementation that does the
work, so the two cannot drift apart silently.
"""

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")
_KEYCHAIN = (_ROOT / "src-tauri" / "src" / "keychain.rs").read_text(encoding="utf-8")


def _settings_providers() -> list[str]:
    return re.findall(r'<section class="provider-row" data-provider="(\w+)"', _HTML)


def _rows_with_balance_button() -> set[str]:
    """Providers whose Settings row carries a `data-action="balance"` button."""
    out = set()
    for provider in _settings_providers():
        anchor = f'<section class="provider-row" data-provider="{provider}"'
        body = _HTML.split(anchor, 1)[1].split("</section>", 1)[0]
        if 'data-action="balance"' in body:
            out.add(provider)
    return out


def _providers_rust_can_answer() -> set[str]:
    """Providers `fetch_balance` has a URL for — the actual implementation."""
    block = _KEYCHAIN.split("pub async fn fetch_balance", 1)[1].split("\n}", 1)[0]
    return set(re.findall(r'"(\w+)" => "https://', block))


def test_rust_answers_for_exactly_deepseek_and_openrouter() -> None:
    """Pins the measured finding itself. If a provider ever gains a balance
    endpoint this fails first and says where to look — rather than the UI test
    below failing with no explanation of which side changed."""
    assert _providers_rust_can_answer() == {"deepseek", "openrouter"}


def test_the_button_is_on_exactly_the_rows_that_can_answer() -> None:
    assert _rows_with_balance_button() == _providers_rust_can_answer(), (
        "the Balance button and fetch_balance disagree about which providers "
        "report a balance — one of them is lying to the user"
    )


def test_the_four_that_cannot_answer_have_no_button() -> None:
    """Stated separately from the equality above so the failure message names
    the provider that would ship a permanently-failing button."""
    cannot = set(_settings_providers()) - _providers_rust_can_answer()
    assert cannot == {"anthropic", "openai", "mistral", "gemini"}
    for provider in sorted(cannot):
        assert provider not in _rows_with_balance_button(), (
            f"{provider} has a Balance button but was measured refusing a "
            "plain inference key — the button can only ever fail"
        )


def test_the_balance_call_is_never_described_as_billed() -> None:
    """Neither endpoint is an inference call, and the button sits next to
    "Test", which explicitly warns that it costs a fraction of a cent. Saying
    so is the difference between a button people press and one they avoid."""
    for provider in sorted(_rows_with_balance_button()):
        anchor = f'<section class="provider-row" data-provider="{provider}"'
        body = _HTML.split(anchor, 1)[1].split("</section>", 1)[0]
        btn = [ln for ln in body.splitlines() if 'data-action="balance"' in ln]
        assert btn, provider
        assert "Free" in btn[0], (
            f"{provider}'s Balance button does not say the call is free")
