"""Read what a provider says is left on the user's account, and reconcile a
run's cost against the provider's own books.

Two of six providers answer a plain inference key: DeepSeek and OpenRouter. The
other four were measured refusing this key (docs/ACCOUNT_STATUS_INVESTIGATION.md
§3.1) and are not attempted.

WHY THIS EXISTS AT ALL. Libyx prices every run from a hand-maintained table
(`app/pricing.py`). That table has been wrong twice in two sessions (D-422,
D-423), and the failure is silent: the computed number is compared against
nothing. Reading the balance before and after a run gives a second, independent
figure from the only party that actually knows — and turns price-table rot into
something that shows up on real traffic instead of on a checklist.

NOT A BILL. A balance delta captures everything spent on that key during the
window, including work the user did elsewhere. It is a cross-check, and every
surface that shows it has to say so.

Mirrors `keychain::fetch_balance` in Rust, which serves the Settings button
without a running sidecar. `tests/test_balance_endpoints_mirror.py` pins the two
against each other — the duplication is deliberate (spawning the sidecar to read
a balance would be worse), the drift is not.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# provider -> endpoint. The single source of truth on the Python side; the
# mirror test reads this dict and the Rust match arm and compares them.
BALANCE_ENDPOINTS: dict[str, str] = {
    "deepseek": "https://api.deepseek.com/user/balance",
    # NOT /api/v1/key. That endpoint reports the KEY's spending cap, which is a
    # different number from the ACCOUNT's money — see parse_openrouter.
    "openrouter": "https://openrouter.ai/api/v1/credits",
}

# Smallest amount a provider's balance can express. DeepSeek reports two
# decimals, so a run cheaper than this is INVISIBLE to a before/after delta —
# the reconciliation must say "too small to check" rather than report a
# mismatch it cannot see. Set to 2 cents, not 1: the delta is a difference of
# two rounded readings, so its error is up to twice the resolution.
BALANCE_RESOLUTION_USD = 0.02


@dataclass(frozen=True)
class Balance:
    provider: str
    currency: str
    remaining: float | None
    used: float | None = None
    is_available: bool | None = None


def _loose_float(value: Any) -> float | None:
    """Read a number that may arrive quoted — DeepSeek quotes its amounts."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def parse_deepseek(payload: dict) -> Balance | None:
    """Shape DeepSeek's `/user/balance` body. See the Rust twin for the same
    rules: first currency only, amounts arrive as strings."""
    infos = payload.get("balance_infos")
    if not isinstance(infos, list) or not infos:
        return None
    info = infos[0]
    if not isinstance(info, dict):
        return None
    return Balance(
        provider="deepseek",
        currency=str(info.get("currency") or "USD"),
        remaining=_loose_float(info.get("total_balance")),
        is_available=payload.get("is_available")
        if isinstance(payload.get("is_available"), bool) else None,
    )


def parse_openrouter(payload: dict) -> Balance | None:
    """Shape OpenRouter's `/api/v1/credits` body — `total_credits` minus
    `total_usage`.

    The first version read `/api/v1/key`, which reports the KEY's spending cap
    rather than the ACCOUNT's money. On a key with no cap (the default) that
    endpoint answers `limit_remaining: null, usage: 0`, and the UI faithfully
    showed "no spending cap · $0.00 used" against a dashboard reading $3.94.
    Measured on a real key: `{total_credits: 5, total_usage: 1.065}` → 3.935,
    matching the dashboard to the cent.
    """
    data = payload.get("data")
    d = data if isinstance(data, dict) else payload
    if not isinstance(d, dict):
        return None
    credits = _loose_float(d.get("total_credits"))
    used = _loose_float(d.get("total_usage"))
    # A subtraction, deliberately: `total_credits` alone is the money ever
    # added, not the money left, and would err in the flattering direction.
    remaining = (credits - used) if (credits is not None and used is not None) else None
    return Balance(
        provider="openrouter",
        currency="USD",
        remaining=remaining,
        used=used,
    )


_PARSERS = {"deepseek": parse_deepseek, "openrouter": parse_openrouter}


def api_key_for(provider: str) -> str | None:
    """The env var holding `provider`'s key, read off the canonical spec.

    Deliberately not `f"{provider.upper()}_API_KEY"`: that happens to be right
    for both balance providers today, and would go silently wrong the moment a
    provider's storage name and env var stop matching — which is exactly the
    case for Google, stored as "gemini" against GEMINI_API_KEY, and the shape
    of bug D-011 exists to keep straight.
    """
    import os
    from app.api_key_storage import PROVIDERS
    for spec in PROVIDERS:
        if spec.provider == provider:
            return os.environ.get(spec.env_var)
    return None


def fetch_balance(provider: str, api_key: str | None) -> Balance | None:
    """Current balance, or None on any failure.

    Fail-open, the same contract as `model_preflight.fetch_catalog`: an
    unreachable endpoint or a rejected key is "no information", never an error
    that could interrupt a run. Neither endpoint is a billed call.
    """
    url = BALANCE_ENDPOINTS.get(provider)
    if not url or not api_key:
        return None
    try:
        # Reuses the preflight HTTP helper for its CA context — a plain urlopen
        # to api.deepseek.com fails CERTIFICATE_VERIFY_FAILED on macOS, and in
        # the packaged .app it fails for every host (model_preflight.py:141).
        from app.model_preflight import _http_json
        payload = _http_json(url, {"Authorization": f"Bearer {api_key}"})
    except Exception as exc:
        logger.debug("balance lookup failed for %s: %s", provider, exc)
        return None
    parser = _PARSERS.get(provider)
    if parser is None:
        return None
    try:
        return parser(payload)
    except Exception:
        logger.debug("balance parse failed for %s", provider, exc_info=True)
        return None


def reconcile(before: Balance | None, after: Balance | None,
              computed_usd: float | None) -> dict[str, Any] | None:
    """Compare what the provider charged against what Libyx computed.

    Returns None when the comparison cannot be made honestly — a missing
    reading, a currency Libyx does not price in, or a run too cheap for the
    provider's own precision to resolve. Returning a verdict in those cases
    would be inventing agreement or disagreement out of rounding.

    `status` is one of:
      "match"      — within the resolution of the provider's own figure
      "mismatch"   — outside it, and worth a human looking at the price table
      "too_small"  — the run cost less than the balance can express
    """
    if before is None or after is None or computed_usd is None:
        return None
    if before.remaining is None or after.remaining is None:
        return None
    # Libyx prices in USD. A CNY-settled DeepSeek account would need an FX rate
    # to compare, and inventing one would make the check lie.
    if before.currency != after.currency or before.currency.upper() != "USD":
        return None

    charged = before.remaining - after.remaining
    # A balance that went UP means the user topped up mid-run; the delta says
    # nothing about this run's cost and must not be reported as a refund.
    if charged < 0:
        return None

    if computed_usd < BALANCE_RESOLUTION_USD and charged < BALANCE_RESOLUTION_USD:
        return {"status": "too_small", "charged_usd": round(charged, 4),
                "computed_usd": round(computed_usd, 4),
                "currency": before.currency}

    # Rounded before comparing: both sides are money to the cent, and at the
    # exact boundary binary float error (0.52 - 0.5 = 0.020000000000000018)
    # decides the verdict otherwise — a run would read "match" or "mismatch"
    # depending on representation rather than on its cost.
    delta = round(abs(charged - computed_usd), 4)
    status = "match" if delta <= BALANCE_RESOLUTION_USD else "mismatch"
    return {
        "status": status,
        "charged_usd": round(charged, 4),
        "computed_usd": round(computed_usd, 4),
        "difference_usd": round(charged - computed_usd, 4),
        "currency": before.currency,
    }
