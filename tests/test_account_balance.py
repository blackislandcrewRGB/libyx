"""Balance reading and cost reconciliation — app/account_balance.py.

The reconciliation is the point: Libyx prices every run from a hand-maintained
table that has been wrong twice in two sessions, and until now the computed
number was compared against nothing. The risk in a check like this is not that
it fails to spot a real error — it is that it CLAIMS one where there is none,
because the two figures are not comparable (different currency, a top-up
mid-run, or a run cheaper than the balance's own precision). Most of this file
is about refusing to answer.
"""

import pytest

from app.account_balance import (
    BALANCE_RESOLUTION_USD, Balance, fetch_balance, parse_deepseek,
    parse_openrouter, reconcile,
)


def usd(remaining: float, currency: str = "USD") -> Balance:
    return Balance(provider="deepseek", currency=currency, remaining=remaining)


# ── Parsing ─────────────────────────────────────────────────────────────────

class TestDeepSeek:
    """Body shape verbatim from a real call (session 285); amounts changed."""

    BODY = {
        "is_available": True,
        "balance_infos": [{
            "currency": "USD", "total_balance": "3.09",
            "granted_balance": "0.00", "topped_up_balance": "3.09",
        }],
    }

    def test_amounts_arrive_as_strings(self):
        # The trap: every DeepSeek amount is a JSON string. Anything expecting
        # a number reads None and the balance silently disappears.
        b = parse_deepseek(self.BODY)
        assert b.remaining == pytest.approx(3.09)
        assert b.currency == "USD"
        assert b.is_available is True

    def test_currency_is_read_not_assumed(self):
        body = {**self.BODY, "balance_infos": [
            {**self.BODY["balance_infos"][0], "currency": "CNY"}]}
        assert parse_deepseek(body).currency == "CNY"

    @pytest.mark.parametrize("body", [
        {}, {"balance_infos": []}, {"balance_infos": "nope"},
        {"balance_infos": [None]},
    ])
    def test_unreadable_shapes_are_none_not_zero(self, body):
        # "Could not read" must never become "$0.00", which reads as spent out.
        assert parse_deepseek(body) is None


class TestOpenRouter:
    """Body shape verbatim from a real call to /api/v1/credits (session 285),
    taken while the dashboard read $3.94."""

    REAL = {"data": {"total_credits": 5, "total_usage": 1.065084638}}

    def test_balance_is_credits_minus_usage(self):
        b = parse_openrouter(self.REAL)
        assert b.remaining == pytest.approx(3.934915362)
        assert b.used == pytest.approx(1.065084638)
        assert b.currency == "USD"

    def test_credits_added_is_not_reported_as_money_left(self):
        # The flattering failure: total_credits alone says $5.00 on an account
        # holding $3.93.
        assert parse_openrouter(self.REAL).remaining < 5.0

    def test_the_key_cap_body_does_not_yield_a_balance(self):
        """This is the bug that shipped. /api/v1/key answers a different
        question, and on a key with no cap it answers with nulls and a zero —
        which rendered as "No spending cap set · $0.00 used all time" while the
        account held $3.94."""
        b = parse_openrouter({"data": {"limit": None, "limit_remaining": None,
                                       "usage": 0, "is_free_tier": False}})
        assert b.remaining is None, "key-cap fields must not become a balance"
        assert b.used is None

    def test_either_envelope(self):
        inner = {"total_credits": 10.0, "total_usage": 2.5}
        for body in (inner, {"data": inner}):
            b = parse_openrouter(body)
            assert b.remaining == pytest.approx(7.5)
            assert b.used == pytest.approx(2.5)


def test_unknown_provider_is_never_called(monkeypatch):
    """The four measured refusing a plain key must not even be attempted."""
    called = []
    import app.model_preflight as mp
    monkeypatch.setattr(mp, "_http_json", lambda *a, **k: called.append(a))
    for provider in ("anthropic", "openai", "mistral", "google"):
        assert fetch_balance(provider, "sk-whatever") is None
    assert called == [], "a provider with no balance endpoint was contacted"


def test_a_failing_endpoint_is_none_not_an_exception(monkeypatch):
    import app.model_preflight as mp

    def boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(mp, "_http_json", boom)
    assert fetch_balance("deepseek", "sk-x") is None


# ── Reconciliation ──────────────────────────────────────────────────────────

class TestReconcileAnswers:

    def test_agreement_within_the_providers_own_precision(self):
        r = reconcile(usd(10.00), usd(9.50), 0.50)
        assert r["status"] == "match"
        assert r["charged_usd"] == pytest.approx(0.50)

    def test_a_real_disagreement_is_reported(self):
        # The case this exists for: the table says one thing, the provider
        # charged another. 3x off is what a stale price row looks like.
        r = reconcile(usd(10.00), usd(8.50), 0.50)
        assert r["status"] == "mismatch"
        assert r["difference_usd"] == pytest.approx(1.00)

    def test_the_boundary_is_the_resolution_not_zero(self):
        # Two rounded readings differ by up to twice the resolution on their
        # own, so equality would flag every run as a mismatch.
        assert reconcile(usd(10.0), usd(9.5), 0.5 + BALANCE_RESOLUTION_USD
                         )["status"] == "match"
        assert reconcile(usd(10.0), usd(9.5), 0.5 + BALANCE_RESOLUTION_USD * 2
                         )["status"] == "mismatch"


class TestReconcileRefusesToAnswer:
    """Every one of these would otherwise produce a confident wrong verdict."""

    def test_a_run_too_cheap_for_the_balance_to_express(self):
        # DeepSeek reports 2 decimals. A $0.004 run moves the balance by
        # nothing, which is not evidence that it was free.
        r = reconcile(usd(3.09), usd(3.09), 0.004)
        assert r["status"] == "too_small"
        assert "difference_usd" not in r

    def test_a_top_up_mid_run_is_not_a_refund(self):
        # Balance went UP. Reporting a negative charge would be nonsense.
        assert reconcile(usd(3.00), usd(20.00), 0.50) is None

    def test_a_non_usd_account_is_not_compared(self):
        # Libyx prices in USD; comparing to CNY needs an FX rate, and inventing
        # one would make the check lie by roughly a factor of seven.
        assert reconcile(usd(100.0, "CNY"), usd(96.0, "CNY"), 0.55) is None

    def test_a_currency_change_between_readings(self):
        assert reconcile(usd(10.0, "USD"), usd(9.0, "CNY"), 0.5) is None

    @pytest.mark.parametrize("before,after,cost", [
        (None, usd(9.5), 0.5),
        (usd(10.0), None, 0.5),
        (usd(10.0), usd(9.5), None),
    ])
    def test_a_missing_reading_answers_nothing(self, before, after, cost):
        assert reconcile(before, after, cost) is None

    def test_a_balance_without_a_number_answers_nothing(self):
        blank = Balance(provider="openrouter", currency="USD", remaining=None)
        assert reconcile(blank, usd(9.5), 0.5) is None
