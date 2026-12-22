"""The balance endpoints exist twice, on purpose. They must not drift.

Rust (`keychain::fetch_balance`) serves the Settings button, which has to work
with no sidecar running. Python (`app.account_balance`) serves the run-time
cost reconciliation, which lives inside the job lifecycle. Routing Settings
through the sidecar just to read a balance would mean spawning it for a button
press, so the duplication is the lesser evil — but a URL that changes on one
side and not the other is exactly the failure this repo has been bitten by
before (D-240: five hand-mirrored places, three of them failing silently).

Compares the two literals, the same shape as D-331's provider-set test.
"""

import re
from pathlib import Path

from app.account_balance import BALANCE_ENDPOINTS

_ROOT = Path(__file__).resolve().parents[1]
_KEYCHAIN = (_ROOT / "src-tauri" / "src" / "keychain.rs").read_text(encoding="utf-8")


def _rust_endpoints() -> dict[str, str]:
    """`provider => "https://…"` arms inside Rust's fetch_balance."""
    body = _KEYCHAIN.split("pub async fn fetch_balance", 1)[1].split("\n}", 1)[0]
    return dict(re.findall(r'"(\w+)" => "(https://[^"]+)"', body))


def test_both_sides_know_the_same_providers() -> None:
    assert set(_rust_endpoints()) == set(BALANCE_ENDPOINTS)


def test_both_sides_call_the_same_urls() -> None:
    assert _rust_endpoints() == BALANCE_ENDPOINTS, (
        "the Settings button and the run-time reconciliation would query "
        "different endpoints — one of them is about to start failing silently"
    )


def test_the_rust_side_was_actually_found() -> None:
    """Guards the guard: if fetch_balance is renamed or restructured, the
    regex above quietly returns {} and the two tests pass by matching nothing
    against nothing. The count is the tripwire."""
    assert len(_rust_endpoints()) == 2, (
        f"expected 2 endpoints parsed from keychain.rs, got "
        f"{_rust_endpoints()!r} — the parser has lost its target"
    )
