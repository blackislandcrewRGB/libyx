"""The pre-run quote, from the wire to the durable summary.

The estimator itself lives in the frontend and is not tested here — it owns the
rate table and the per-pass token model, and duplicating any of it on this side
is the thing the design avoids (the D-331 trap). What IS this side's job is that
a number handed over at Start survives to `production_summary.json` /
`polish_summary.json` unchanged, and that nothing else gets in there pretending
to be one.

No LLM calls.
"""

import pytest

from app.jobs import _build_run_stats
from cli.sidecar import _parse_cost_estimate


# ── the wire ────────────────────────────────────────────────────────────

def test_a_real_quote_comes_through_unchanged():
    assert _parse_cost_estimate({"cost_estimate_usd": 2.5}) == 2.5
    # A string is what a JSON payload built by hand tends to carry.
    assert _parse_cost_estimate({"cost_estimate_usd": "2.5"}) == 2.5
    assert _parse_cost_estimate({"cost_estimate_usd": 3}) == 3.0


def test_no_quote_is_the_normal_case_and_stays_absent():
    """The frontend sends null for every run where a receipt would lie — a
    resume, a preview, a glossary-only run, a configuration with an unpriced
    pass, and a free-tier key. None must NOT become 0.0: a receipt claiming a
    $0.00 quote against a real bill is a fabricated overrun, which is worse than
    the silence it replaced."""
    assert _parse_cost_estimate({}) is None
    assert _parse_cost_estimate({"cost_estimate_usd": None}) is None


@pytest.mark.parametrize("raw", [
    "not a number", [], {}, float("nan"), float("inf"), float("-inf"),
    # A quote cannot be below nothing, so a negative is corruption rather than a
    # discount — and it would render as an overrun of more than everything.
    -1.0,
    # bool is an int subclass; True must not read as a $1.00 quote.
    True, False,
])
def test_junk_is_read_as_absent_never_as_a_figure(raw):
    assert _parse_cost_estimate({"cost_estimate_usd": raw}) is None


def test_an_honest_zero_survives():
    """Distinct from the junk above: 0.0 is what a genuinely free configuration
    would quote. The receipt renderer omits the percentage for it (there is no
    percentage of nothing) but still shows both figures, so it must reach the
    summary rather than being filtered out here."""
    assert _parse_cost_estimate({"cost_estimate_usd": 0.0}) == 0.0


# ── the durable summary ─────────────────────────────────────────────────

def _stats(state, kind="translate"):
    return _build_run_stats(state, kind, usage_by_model={})


def test_the_quote_reaches_the_summary_beside_the_bill():
    """Both halves in one file is the whole point — the estimate used to live in
    a frontend variable that `initJobProgress` cleared, so it never met the
    figure it was a prediction of."""
    stats = _stats({"model": "claude-sonnet-4-6", "cost_estimate_usd": 2.10})
    assert stats["cost_estimate_usd"] == 2.10
    assert stats["cost_usd"] == 0.0


def test_a_run_without_a_quote_writes_an_explicit_null():
    """Not omitted: every reader (the Details row, db.rs's per-model median)
    already treats a missing key and a null the same, and writing the key keeps
    a run that HAD no estimate distinguishable from a summary written before the
    field existed only by the file's age — which is what we want, since neither
    gets a receipt."""
    stats = _stats({"model": "claude-sonnet-4-6"})
    assert stats["cost_estimate_usd"] is None


def test_the_polish_pass_carries_its_own_quote():
    """A polish is a separate purchase, usually on a different model, and its
    summary is a different file. The two must never share a figure."""
    stats = _stats(
        {"model": "claude-opus-4-8", "cost_estimate_usd": 0.75}, kind="polish",
    )
    assert stats["kind"] == "polish"
    assert stats["cost_estimate_usd"] == 0.75
