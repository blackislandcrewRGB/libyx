"""Every provider has exactly one source of truth for its balance.

Two report one to a plain inference key (DeepSeek, OpenRouter). The other four
were measured refusing it, so the user types theirs in. A provider that ended
up in BOTH sets would show two different numbers for the same question; one in
NEITHER would silently have no balance at all, which looks like a missing
feature rather than a bug.

Three lists have to agree and none of them can see the others:
  * `keychain::fetch_balance`   — the automatic endpoints (Rust)
  * `MANUAL_BALANCE_PROVIDERS`  — the manual-entry accounts (Rust)
  * the Settings rows           — which affordance each row actually shows
"""

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")
_KEYCHAIN = (_ROOT / "src-tauri" / "src" / "keychain.rs").read_text(encoding="utf-8")
_LIB = (_ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")


def _settings_providers() -> list[str]:
    return re.findall(r'<section class="provider-row" data-provider="(\w+)"', _HTML)


def _automatic() -> set[str]:
    block = _KEYCHAIN.split("pub async fn fetch_balance", 1)[1].split("\n}", 1)[0]
    return set(re.findall(r'"(\w+)" => "https://', block))


def _manual() -> set[str]:
    line = re.search(
        r"const MANUAL_BALANCE_PROVIDERS: &\[&str\] = &\[([^\]]*)\]", _LIB)
    assert line, "MANUAL_BALANCE_PROVIDERS is gone from lib.rs"
    return set(re.findall(r'"(\w+)"', line.group(1)))


def _rows_with(marker: str) -> set[str]:
    out = set()
    for provider in _settings_providers():
        anchor = f'<section class="provider-row" data-provider="{provider}"'
        body = _HTML.split(anchor, 1)[1].split("</section>", 1)[0]
        if marker in body:
            out.add(provider)
    return out


def test_the_two_sets_are_disjoint() -> None:
    overlap = _automatic() & _manual()
    assert not overlap, (
        f"{sorted(overlap)} would have both an automatic and a manual balance — "
        "two answers to one question"
    )


def test_every_provider_has_exactly_one_source() -> None:
    covered = _automatic() | _manual()
    missing = set(_settings_providers()) - covered
    assert not missing, (
        f"{sorted(missing)} can show no balance at all — if that is deliberate, "
        "say so here rather than leaving it to look like an oversight"
    )


def test_the_markup_matches_the_manual_list() -> None:
    assert _rows_with("save-balance") == _manual(), (
        "the manual-balance field and MANUAL_BALANCE_PROVIDERS disagree; the "
        "Save button would call a command that refuses the provider"
    )


def test_the_markup_matches_the_automatic_list() -> None:
    assert _rows_with('data-action="balance"') == _automatic()


def test_no_row_offers_both_affordances() -> None:
    both = _rows_with("save-balance") & _rows_with('data-action="balance"')
    assert not both, f"{sorted(both)} shows both a Balance button and a manual field"


def _strip_list(name: str) -> set[str]:
    main_ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    m = re.search(rf"const {name} = \[([^\]]*)\] as const", main_ts)
    assert m, f"{name} is gone from main.ts"
    return set(re.findall(r'"(\w+)"', m.group(1)))


def test_the_always_on_strip_lists_the_same_accounts_as_rust() -> None:
    """The strip under the tabs iterates its own lists of accounts. If either
    drifts from the Rust side, a balance simply never appears there — silently,
    because a missing entry looks exactly like an account with nothing in it.
    (That is not hypothetical: the strip shipped without the two self-reporting
    providers, and the gap was invisible until someone looked for DeepSeek.)"""
    assert _strip_list("MANUAL_BALANCE_ACCOUNTS") == _manual()
    assert _strip_list("AUTO_BALANCE_ACCOUNTS") == _automatic()


def test_the_strip_covers_every_provider_that_can_have_a_balance() -> None:
    covered = _strip_list("MANUAL_BALANCE_ACCOUNTS") | _strip_list("AUTO_BALANCE_ACCOUNTS")
    assert covered == (_manual() | _automatic()), (
        "the strip omits a provider that can report a balance — it would show "
        "an incomplete picture of the user's money"
    )


def test_the_strip_is_off_by_default() -> None:
    """It sits on every screen. Shipping it on by default would put a money
    figure in front of users who never asked for one."""
    assert '<p id="balance-strip" class="balance-strip" hidden>' in _HTML, (
        "the balance strip must start hidden"
    )
    main_ts = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    assert "let balanceStripOn = false;" in main_ts


def test_googles_account_name_is_the_stored_one_not_the_model_one() -> None:
    """D-011: the key is stored under "gemini" while model ids resolve to
    "google". The manual list is keyed by ACCOUNT, because that is what the
    Settings row and ui_prefs use — and lib.rs bridges to the model-side name
    for the spend query. Getting this backwards matches zero spend, so the
    balance never moves and the feature looks inert rather than broken."""
    assert "gemini" in _manual()
    assert "google" not in _manual()
    assert 'account_to_model_provider' in _LIB, (
        "the account->model-provider bridge is gone; a Google balance would "
        "silently match no spend"
    )
