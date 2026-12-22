"""The cost cross-check is wired into the job lifecycle without being able to
break it.

The check itself is tested in test_account_balance.py. This file is about the
seams: it must not fire on the four providers that cannot answer, must not
delay or fail a run when the network is down, and must not write a verdict it
does not have.
"""
from __future__ import annotations

import asyncio

import pytest

from app import jobs


class _Runner:
    def __init__(self, state: dict | None = None) -> None:
        self.writes: list[dict] = []
        self._state = state or {}

    async def set_state(self, job_id: str, **kwargs):
        self.writes.append(kwargs)

    async def get_state(self, job_id: str) -> dict:
        return self._state


def _run(coro):
    return asyncio.run(coro)


# ── capture (before the run) ────────────────────────────────────────────────

@pytest.mark.parametrize("model", [
    "claude-sonnet-5", "gpt-5.4", "mistral-small-latest",
    "gemini/gemini-3.6-flash",
])
def test_no_capture_on_providers_that_cannot_answer(monkeypatch, model) -> None:
    """All four were measured refusing a plain inference key. Calling them
    would be a guaranteed-failing network round trip on every run start."""
    called = []
    import app.account_balance as ab
    monkeypatch.setattr(ab, "fetch_balance",
                        lambda *a, **k: called.append(a) or None)
    runner = _Runner()
    _run(jobs._capture_balance_before(runner, "job-1", model))
    assert called == []
    assert runner.writes == []


def test_capture_writes_the_reading_for_deepseek(monkeypatch) -> None:
    import app.account_balance as ab
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(ab, "fetch_balance", lambda p, k: ab.Balance(
        provider="deepseek", currency="USD", remaining=3.09))
    runner = _Runner()
    _run(jobs._capture_balance_before(runner, "job-1", "deepseek/deepseek-chat"))
    assert runner.writes == [{"balance_before": {
        "provider": "deepseek", "currency": "USD", "remaining": 3.09}}]


def test_capture_never_raises_into_the_run(monkeypatch) -> None:
    """A run must not die because a bookkeeping probe had a bad day."""
    import app.account_balance as ab

    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(ab, "fetch_balance", boom)
    runner = _Runner()
    _run(jobs._capture_balance_before(runner, "job-1", "deepseek/deepseek-chat"))
    assert runner.writes == []


def test_capture_writes_nothing_without_a_number(monkeypatch) -> None:
    import app.account_balance as ab
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(ab, "fetch_balance", lambda p, k: ab.Balance(
        provider="deepseek", currency="USD", remaining=None))
    runner = _Runner()
    _run(jobs._capture_balance_before(runner, "job-1", "deepseek/deepseek-chat"))
    assert runner.writes == []


# ── reconcile (at completion) ───────────────────────────────────────────────

BEFORE = {"balance_before": {
    "provider": "deepseek", "currency": "USD", "remaining": 10.00}}


def test_agreement_reaches_the_terminal_write(monkeypatch) -> None:
    import app.account_balance as ab
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(ab, "fetch_balance", lambda p, k: ab.Balance(
        provider="deepseek", currency="USD", remaining=9.50))
    out = _run(jobs._reconcile_balance_kwargs(
        _Runner(BEFORE), "job-1", "deepseek/deepseek-chat", 0.50))
    assert out["cost_reconciliation"]["status"] == "match"
    assert out["cost_reconciliation"]["charged_usd"] == pytest.approx(0.50)


def test_a_disagreement_reaches_the_terminal_write(monkeypatch) -> None:
    """The case the whole feature exists for: a stale price row."""
    import app.account_balance as ab
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(ab, "fetch_balance", lambda p, k: ab.Balance(
        provider="deepseek", currency="USD", remaining=8.50))
    out = _run(jobs._reconcile_balance_kwargs(
        _Runner(BEFORE), "job-1", "deepseek/deepseek-chat", 0.50))
    assert out["cost_reconciliation"]["status"] == "mismatch"


def test_no_before_reading_means_no_verdict(monkeypatch) -> None:
    import app.account_balance as ab
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(ab, "fetch_balance", lambda p, k: ab.Balance(
        provider="deepseek", currency="USD", remaining=9.50))
    assert _run(jobs._reconcile_balance_kwargs(
        _Runner({}), "job-1", "deepseek/deepseek-chat", 0.50)) == {}


def test_unpriceable_run_means_no_verdict(monkeypatch) -> None:
    """`computed_usd` is None on a custom endpoint — there is nothing to check
    the provider's figure against."""
    import app.account_balance as ab
    monkeypatch.setattr(ab, "fetch_balance", lambda p, k: pytest.fail(
        "should not probe when there is no computed cost"))
    assert _run(jobs._reconcile_balance_kwargs(
        _Runner(BEFORE), "job-1", "deepseek/deepseek-chat", None)) == {}


def test_other_providers_are_never_probed_at_completion(monkeypatch) -> None:
    import app.account_balance as ab
    monkeypatch.setattr(ab, "fetch_balance", lambda p, k: pytest.fail(
        "probed a provider that cannot report a balance"))
    assert _run(jobs._reconcile_balance_kwargs(
        _Runner(BEFORE), "job-1", "claude-sonnet-5", 0.50)) == {}


def test_the_before_reading_is_taken_ahead_of_the_glossary_pass() -> None:
    """The two windows must cover the same calls.

    The completion compares the balance drop against
    `_job_completion_cost_usd(..., include_glossary=True)`. The glossary pass
    is billed, so a reading taken AFTER it would leave that spend out of the
    charged side while the computed side counts it — and every run with a
    glossary would report a mismatch that is purely an artefact of where the
    probe sits. (This is not hypothetical: it is where the call was first
    written, and the false mismatch would have looked exactly like the stale
    price row the feature is meant to detect.)
    """
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "app" / "jobs.py").read_text(encoding="utf-8")
    body = src.split("async def translate_book_job(", 1)[1]
    capture = body.find("_capture_balance_before(")
    glossary = body.find("_ranked_glossary_async(")
    assert capture != -1, "the balance capture is gone from translate_book_job"
    assert glossary != -1, "the glossary pass moved; re-check this invariant"
    assert capture < glossary, (
        "the balance is read after the glossary pass — the charged side would "
        "exclude glossary spend that the computed side includes"
    )


def test_a_failure_at_completion_is_silent(monkeypatch) -> None:
    """A job that finished successfully must still report as finished."""
    import app.account_balance as ab

    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(ab, "fetch_balance", boom)
    assert _run(jobs._reconcile_balance_kwargs(
        _Runner(BEFORE), "job-1", "deepseek/deepseek-chat", 0.50)) == {}
