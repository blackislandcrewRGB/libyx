"""Retry and rescue spend, which no finished run has ever recorded.

`UsageAggregator.by_model` keys on the model and nothing else, so a rescue call
and a clean-pass call on the same model land in the same bucket. `friction_
snapshot` counts the EVENTS — waits, rescued blocks, splits — and nothing
anywhere counted their TOKENS. The session-353 token sweep could only reach the
cost of re-sending by proxy (prefix billed beyond one call per chapter, 2.7% of
run cost over 33 real runs) because the real number was not recorded by
anything.

`by_pass_kind` records it. Three failure modes are pinned hard, because each
one produces a green suite that verifies nothing:

* the pass split silently collapsing — every call landing in one bucket is
  indistinguishable from a run that genuinely made one kind of call;
* a retry recorded as a first attempt, which is the whole question;
* the new bucket leaking into `by_model`, which is priced. Nothing here may
  move a cent of any cost the app reports, and the only way to know that is to
  assert the priced dict is byte-identical with the feature on.
"""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.usage_aggregator import (
    UsageAggregator,
    UsageRecord,
    pass_kind_for_caller,
    record_usage,
    set_current_aggregator,
)


@dataclass
class _MockUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


@dataclass
class _MockResponse:
    model: str
    usage: _MockUsage


@pytest.fixture()
def agg() -> UsageAggregator:
    a = UsageAggregator()
    set_current_aggregator(a)
    return a


# ── The caller → pass mapping ───────────────────────────────────────────────


def test_the_three_rescue_rungs_share_one_bucket() -> None:
    """They are three rungs of one cascade over a single failed block. Split
    across three buckets, the cost of rescuing that block is three numbers
    nobody adds up."""
    assert pass_kind_for_caller("_translate_single_block") == "rescue"
    assert pass_kind_for_caller("_translate_single_block_self_correct") == "rescue"
    assert pass_kind_for_caller("_translate_single_block_plaintext") == "rescue"


def test_polish_rescue_does_not_fall_into_the_translate_rescue_bucket() -> None:
    """Same shape as the three above and a different pass. A prefix rule over
    `_..._single_block` would have folded them together."""
    assert pass_kind_for_caller("_polish_single_block") == "polish_rescue"
    assert pass_kind_for_caller("critic_chapter") == "critic"


def test_an_unmapped_caller_keeps_its_own_name() -> None:
    """The translate and polish passes reach the LLM through
    `_post_blocks_to_llm`, which forwards its caller verbatim; a bucket named
    after it beats a catch-all, and an unclassified new pass shows up under its
    real name rather than hiding in "other"."""
    assert pass_kind_for_caller("translate_chapter") == "translate_chapter"
    assert pass_kind_for_caller(None) == "unknown"
    assert pass_kind_for_caller("") == "unknown"


# ── The split that is the point ─────────────────────────────────────────────


def test_a_rescue_call_lands_in_a_different_bucket_than_a_clean_pass(
    agg: UsageAggregator,
) -> None:
    record_usage(
        _MockResponse("m", _MockUsage(prompt_tokens=5000, completion_tokens=1000)),
        caller="translate_chapter",
    )
    record_usage(
        _MockResponse("m", _MockUsage(prompt_tokens=3500, completion_tokens=200)),
        caller="_translate_single_block",
    )
    snap = agg.pass_kind_snapshot()
    assert set(snap) == {"translate_chapter", "rescue"}
    assert snap["translate_chapter"]["prompt_tokens"] == 5000
    assert snap["rescue"]["prompt_tokens"] == 3500
    assert snap["rescue"]["calls"] == 1


def test_a_retry_is_never_recorded_as_a_first_attempt(agg: UsageAggregator) -> None:
    """The ladder re-sends the whole prompt, so rung 2 costs what rung 1 did.
    Folded into one bucket that is invisible, which is the bug this fixes."""
    resp = _MockResponse("m", _MockUsage(prompt_tokens=4000, completion_tokens=100))
    record_usage(resp, caller="translate_chapter", attempt=1)
    record_usage(resp, caller="translate_chapter", attempt=2)
    record_usage(resp, caller="translate_chapter", attempt=4)
    snap = agg.pass_kind_snapshot()
    assert snap["translate_chapter"]["calls"] == 1
    assert snap["translate_chapter_retry"]["calls"] == 2
    assert snap["translate_chapter_retry"]["prompt_tokens"] == 8000, (
        "two re-sends of a 4000-token prompt cost 8000 tokens and the record "
        "must say so"
    )


def test_long_context_tokens_are_not_dropped_from_the_pass_bucket() -> None:
    """`_route_long_context` moves tokens into the *_long fields. A pass bucket
    that reads only the base fields would report a long-context call as free."""
    a = UsageAggregator()
    a.record(UsageRecord(
        model="m", pass_kind="translate", attempt=1,
        prompt_tokens=0, completion_tokens=0,
        prompt_tokens_long=300_000, completion_tokens_long=9_000,
    ))
    assert a.pass_kind_snapshot()["translate"]["prompt_tokens"] == 300_000
    assert a.pass_kind_snapshot()["translate"]["completion_tokens"] == 9_000


# ── The priced dict must not move ───────────────────────────────────────────


def test_by_model_is_byte_identical_with_and_without_a_pass_kind() -> None:
    """`by_model` is what compute_cost_usd prices and what every persisted
    summary carries. A diagnostic view may not change one key of it."""
    classified = UsageAggregator()
    unclassified = UsageAggregator()
    for a, kind in ((classified, "rescue"), (unclassified, "unknown")):
        a.record(UsageRecord(
            model="claude-sonnet-4-6", pass_kind=kind, attempt=3,
            prompt_tokens=1000, completion_tokens=500,
            cache_creation_input_tokens=200, cache_read_input_tokens=950,
        ))
    assert classified.snapshot() == unclassified.snapshot()
    assert "pass_kind" not in classified.snapshot()["claude-sonnet-4-6"]
    assert "attempt" not in classified.snapshot()["claude-sonnet-4-6"]


def test_snapshot_still_returns_only_by_model(agg: UsageAggregator) -> None:
    """`snapshot()` is serialised into job_state and read by the cost display.
    The pass buckets travel in their own accessor or they change that payload."""
    record_usage(
        _MockResponse("m", _MockUsage(prompt_tokens=10, completion_tokens=5)),
        caller="critic_chapter",
    )
    assert set(agg.snapshot()) == {"m"}
    assert agg.pass_kind_snapshot()


# ── Empty means empty ───────────────────────────────────────────────────────


def test_a_run_that_recorded_nothing_snapshots_empty() -> None:
    """Same rule as `friction_snapshot`: a record written before this existed
    and a run that spent nothing must read back identically, so no consumer has
    to tell "no retries" from "older book"."""
    assert UsageAggregator().pass_kind_snapshot() == {}


def test_a_tally_failure_never_breaks_the_priced_record() -> None:
    """A usage-recording bug must never break the pipeline — and a diagnostic
    one must not cost the run its cost figure either."""
    a = UsageAggregator()
    rec = UsageRecord(model="m", prompt_tokens=100, completion_tokens=50)
    object.__setattr__(rec, "pass_kind", object())  # unhashable-ish junk key
    a.record(rec)
    assert a.by_model["m"]["prompt_tokens"] == 100, (
        "the priced bucket must survive whatever the pass tally does"
    )
