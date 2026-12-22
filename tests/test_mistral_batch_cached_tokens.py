"""The Mistral batch fetch reads the cached-token report.

WHAT WAS MISSING, AND FOR HOW LONG

Mistral began reporting `prompt_tokens_details.cached_tokens` on 2026-07-08 — a
sharp line in this machine's own batch dumps: 0 of 1 561 records before that
date carry it, 100% of every job after it does. `_extract_mistral_usage` passed
the usage block through with `dict(usage)`, so the nested field arrived intact
and unread: `record_batch_usage` looks for `cached_tokens` at the TOP level. The
cached prefix therefore stayed inside `prompt_tokens` and was billed at the full
input rate.

`_fetch_openai` has flattened it since it shipped, and `UsageRecord.
from_response` — the REALTIME path — already names Mistral in its promotion
guard and already documents that both providers report prompt_tokens inclusive
of the cached portion. So the convention was settled in this repo before the
batch path existed; one line was missing, and that is why realtime and batch
priced the same tokens differently.

THE FIXTURE IS THE CONSOLE

Every number below comes from one real batch job (2026-08-05, the only
mistral-large batch that day) checked against the Mistral console's own usage
view:

    Output  console 188 tn   ours 188 280                <- the anchor
    Cached  console 186 tn   ours 186 048
    Input   console 252 tn   prompt - cached = 252 321   <- MATCH
                             prompt          = 438 369   <- what we billed

Three lines, three matches, one job. Using those numbers as the fixture is what
makes this file a regression test rather than a restatement of the code.
"""

from __future__ import annotations

from app.batch_providers import _extract_mistral_usage

# The 2026-08-05 job, in whole-job totals. Individual records carry the same
# shape; the sums are what the console can be compared against.
CONSOLE_INPUT = 252_321      # console: 252 tn
CONSOLE_CACHED = 186_048     # console: 186 tn
CONSOLE_OUTPUT = 188_280     # console: 188 tn
API_PROMPT = CONSOLE_INPUT + CONSOLE_CACHED   # 438 369 — what the API reports


def _result(usage: dict, model: str = "mistral-large-latest") -> dict:
    """One Mistral batch output line, in the shape the probe measured."""
    return {
        "custom_id": "chapter_0000",
        "error": None,
        "response": {"status_code": 200,
                     "body": {"model": model, "usage": usage}},
    }


# ── The flatten ─────────────────────────────────────────────────────────────

def test_the_nested_cached_field_is_flattened():
    _model, usage = _extract_mistral_usage(_result({
        "prompt_tokens": API_PROMPT,
        "completion_tokens": CONSOLE_OUTPUT,
        "total_tokens": API_PROMPT + CONSOLE_OUTPUT,
        "prompt_tokens_details": {"cached_tokens": CONSOLE_CACHED,
                                  "audio_tokens": 0, "messages": []},
    }))
    assert usage["cached_tokens"] == CONSOLE_CACHED


def test_prompt_tokens_is_left_alone_here():
    """The flatten is NOT a promotion. `record_batch_usage` owns "cached is
    inside prompt, so subtract" for every provider; subtracting here too would
    do it twice, and duplicating the rule is how the two would drift."""
    _model, usage = _extract_mistral_usage(_result({
        "prompt_tokens": API_PROMPT, "completion_tokens": CONSOLE_OUTPUT,
        "prompt_tokens_details": {"cached_tokens": CONSOLE_CACHED},
    }))
    assert usage["prompt_tokens"] == API_PROMPT


def test_a_pre_july_record_is_unchanged():
    """Every record before 2026-07-08 lacks the field entirely. Those still go
    to the estimator in `pricing`, so they must not acquire a phantom zero that
    would read as "the provider said there was no cache"."""
    _model, usage = _extract_mistral_usage(_result({
        "prompt_tokens": 6_649, "completion_tokens": 2_318,
        "total_tokens": 8_967, "prompt_tokens_details": None,
    }))
    assert "cached_tokens" not in usage


def test_a_reported_zero_adds_no_key():
    """A genuine miss. Same reasoning: a zero must not look different from
    absence to anything downstream that has no better information."""
    _model, usage = _extract_mistral_usage(_result({
        "prompt_tokens": 4_207, "completion_tokens": 419,
        "prompt_tokens_details": {"cached_tokens": 0},
    }))
    assert "cached_tokens" not in usage


def test_an_existing_top_level_value_is_not_overwritten():
    _model, usage = _extract_mistral_usage(_result({
        "prompt_tokens": 100, "completion_tokens": 10,
        "cached_tokens": 42,
        "prompt_tokens_details": {"cached_tokens": 999},
    }))
    assert usage["cached_tokens"] == 42


def test_a_missing_usage_block_still_returns_none():
    assert _extract_mistral_usage(_result({})) is None


def test_the_model_still_comes_back():
    model, _usage = _extract_mistral_usage(_result(
        {"prompt_tokens": 1, "completion_tokens": 1}))
    assert model == "mistral-large-latest"


# ── End to end: the bucket must match the console's three lines ─────────────

def test_the_bucket_splits_the_way_the_console_bills(monkeypatch):
    """The assertion that would have caught this a month ago.

    Not "does the key exist" but "does the money land where Mistral put it".
    Drives the shipped aggregator, so a change on either side of the promotion
    breaks this rather than drifting.
    """
    from app.usage_aggregator import (
        UsageAggregator, _aggregator, record_batch_usage,
        set_current_aggregator,
    )

    model, usage = _extract_mistral_usage(_result({
        "prompt_tokens": API_PROMPT, "completion_tokens": CONSOLE_OUTPUT,
        "prompt_tokens_details": {"cached_tokens": CONSOLE_CACHED},
    }))
    agg = UsageAggregator()
    token = set_current_aggregator(agg)
    try:
        record_batch_usage(model, usage)
        snap = agg.snapshot()
    finally:
        _aggregator.reset(token)

    bucket = snap["mistral-large-latest"]
    assert bucket["prompt_tokens_batch"] == CONSOLE_INPUT
    assert bucket["cache_read_input_tokens_batch"] == CONSOLE_CACHED
    assert bucket["completion_tokens_batch"] == CONSOLE_OUTPUT


def test_the_price_moves_to_what_the_console_charged():
    """The price, not just the split — and the three numbers in the right order.

    The old behaviour is the interesting one: with the report unread, the whole
    438 369-token prompt sat in the input bucket, and the 2 400/call estimate
    then credited 129 600 of it back. So the estimator was doing its job,
    directionally — it was simply guessing at something the provider had been
    telling us since 2026-07-08, and guessing 56 448 tokens short of the truth.
    """
    from app.pricing import compute_cost_usd

    def priced(prompt, cache, mode):
        return compute_cost_usd({"mistral-large-latest": {
            "calls": 54,
            "prompt_tokens_batch": prompt,
            "cache_read_input_tokens_batch": cache,
            "completion_tokens_batch": CONSOLE_OUTPUT,
        }}, mode=mode)

    fixed = priced(CONSOLE_INPUT, CONSOLE_CACHED, "batch")
    old = priced(API_PROMPT, 0, "batch")           # unread, estimator fires
    no_correction_at_all = priced(API_PROMPT, 0, None)

    # The estimate helped, and was not enough.
    assert fixed < old < no_correction_at_all
    # 6.1% over-stated on this job, which is what the whole fix is worth here.
    assert 0.05 < (old - fixed) / fixed < 0.07
    # And the estimate's shortfall is exactly the tokens it failed to credit:
    # 186 048 reported minus min(prompt, 2400 x 54) = 129 600 guessed.
    assert round(old - fixed, 9) == round(
        (CONSOLE_CACHED - 2_400 * 54) * (0.50 - 0.05) * 0.5 / 1e6, 9)
