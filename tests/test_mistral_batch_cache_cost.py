"""Mistral batch cache-aware cost (Follow-up B / D-174, session 145).

Mistral's batch API used to return only {prompt_tokens, completion_tokens} per
request — no cached-token split (only the dashboard exposed caching). So a
Mistral batch bucket reached compute_cost_usd with cache_read=0 and the full
run-stable prefix billed as fresh, over-stating cost ~2.6x. Mistral DOES
auto-cache the prefix; the cached amount is structural — the prefix re-sent once
per call — so we credit `min(prompt_tokens_batch, CACHED_PER_CALL × calls)` as
cache-read. This scales with book structure (many small chapters → many calls →
more cache; few big chapters → few calls → little cache), unlike a flat fraction
which would under-state big-chapter books. Per-call constants sit below observed
cache so cost errs high.

SINCE 2026-08-08 THIS IS A FALLBACK FOR OLD DATA, NOT THE LIVE PATH. Mistral
began reporting `prompt_tokens_details.cached_tokens` on 2026-07-08 and
`_extract_mistral_usage` now flattens it, so a live batch arrives with a real
cache_read and the estimate is skipped. What remains is a snapshot recorded
before that date and re-priced later. The mode gate below is what keeps the
estimate inside the two prompts its constants were fitted against.
"""

from __future__ import annotations

from app.pricing import (
    _MISTRAL_BATCH_CACHED_PER_CALL_POLISH,
    _MISTRAL_BATCH_CACHED_PER_CALL_TRANSLATE,
    compute_cost_usd,
)

# mistral-large-latest: input $0.50, output $1.50, cache_read $0.05/Mtok; batch ×0.5
IN, OUT, CR, BATCH = 0.50, 1.50, 0.05, 0.5


def _mistral_bucket(prompt_b, completion_b, calls, cache_b=0):
    return {"mistral-large-latest": {
        "calls": calls,
        "prompt_tokens_batch": prompt_b,
        "completion_tokens_batch": completion_b,
        "cache_read_input_tokens_batch": cache_b,
    }}


def _expected(prompt_b, completion_b, calls, per_call):
    cached = min(prompt_b, per_call * calls)
    fresh = prompt_b - cached
    return (fresh * IN + cached * CR + completion_b * OUT) * BATCH / 1e6


class TestMistralBatchCacheCredit:
    def test_polish_caps_at_per_call_prefix(self):
        # Guide: 414 calls, 1.28M prompt → cap 1800*414=745,200 binds.
        usage = _mistral_bucket(1_283_121, 236_751, calls=414)
        got = compute_cost_usd(usage, mode="polish-batch")
        assert got == _expected(1_283_121, 236_751, 414,
                                _MISTRAL_BATCH_CACHED_PER_CALL_POLISH)

    def test_translate_uses_translate_per_call(self):
        usage = _mistral_bucket(1_000_000, 200_000, calls=51)
        got = compute_cost_usd(usage, mode="batch")
        assert got == _expected(1_000_000, 200_000, 51,
                                _MISTRAL_BATCH_CACHED_PER_CALL_TRANSLATE)

    def test_big_chapter_book_not_over_credited(self):
        # Few calls + lots of content (big chapters): the cap keeps the credit
        # small (1800*51=91,800), so cost is NOT under-stated — the failure mode
        # a flat fraction would hit (crediting ~65% when reality is ~26%).
        usage = _mistral_bucket(469_000, 180_000, calls=51)
        got = compute_cost_usd(usage, mode="polish-batch")
        cached = 1_800 * 51
        assert cached < 469_000 * 0.30  # genuinely small fraction, not 65%
        assert got == _expected(469_000, 180_000, 51,
                                _MISTRAL_BATCH_CACHED_PER_CALL_POLISH)

    def test_cap_at_prompt_when_prefix_exceeds_total(self):
        # Tiny job: prefix*calls would exceed the prompt → credit caps at prompt.
        usage = _mistral_bucket(50_000, 10_000, calls=100)  # 1800*100=180k > 50k
        got = compute_cost_usd(usage, mode="polish-batch")
        # all prompt treated as cached
        expected = (0 * IN + 50_000 * CR + 10_000 * OUT) * BATCH / 1e6
        assert got == expected

    def test_cache_aware_is_cheaper_than_all_fresh(self):
        usage = _mistral_bucket(1_283_121, 236_751, calls=414)
        all_fresh = (1_283_121 * IN + 236_751 * OUT) * BATCH / 1e6
        assert compute_cost_usd(usage, mode="polish-batch") < all_fresh

    def test_zero_calls_no_credit(self):
        usage = _mistral_bucket(500_000, 100_000, calls=0)
        all_fresh = (500_000 * IN + 100_000 * OUT) * BATCH / 1e6
        assert compute_cost_usd(usage, mode="polish-batch") == all_fresh

    def test_existing_cache_read_not_overridden(self):
        usage = _mistral_bucket(1_000_000, 100_000, calls=400, cache_b=600_000)
        expected = (1_000_000 * IN + 600_000 * CR + 100_000 * OUT) * BATCH / 1e6
        assert compute_cost_usd(usage, mode="polish-batch") == expected

    def test_realtime_mistral_untouched(self):
        usage = {"mistral-large-latest": {
            "calls": 5, "prompt_tokens": 100_000, "completion_tokens": 20_000,
            "cache_read_input_tokens": 0,
        }}
        expected = (100_000 * IN + 20_000 * OUT) / 1e6  # full rate, no batch discount
        assert compute_cost_usd(usage, mode="realtime") == expected

    def test_non_mistral_unaffected(self):
        usage = {"gpt-5.4": {
            "calls": 51, "prompt_tokens_batch": 1_000_000,
            "completion_tokens_batch": 100_000, "cache_read_input_tokens_batch": 0,
        }}
        expected = (1_000_000 * 2.50 + 100_000 * 15.00) * BATCH / 1e6
        assert compute_cost_usd(usage, mode="polish-batch") == expected

    def test_input_snapshot_not_mutated(self):
        import copy
        usage = _mistral_bucket(1_000_000, 200_000, calls=400)
        before = copy.deepcopy(usage)
        compute_cost_usd(usage, mode="polish-batch")
        assert usage == before


class TestTheEstimateStaysWhereItWasCalibrated:
    """The mode gate, added 2026-08-08.

    Both constants are named after a prompt — `..._TRANSLATE` and `..._POLISH` —
    and were fitted against those prompts' run-stable prefix. A caller they were
    never measured for does not get an estimate, it gets a number.
    """

    def test_a_caller_with_no_mode_gets_no_estimate(self):
        """The glossary chain prices with no mode at all
        (`glossary_batch._chain_cost_usd`), and correctly so: its tokens are all
        batch-routed, so it needs none of the legacy-snapshot hint `mode` exists
        to give. It is also exactly the caller the constants are wrong for — its
        shared system prompt is 423 tokens on Pass 1a, 249 on the candidate pass
        and 680 on the term pass (median over 71 books), against a constant of
        2 400 per call."""
        usage = _mistral_bucket(35_632, 6_591, calls=1)
        all_fresh = (35_632 * IN + 6_591 * OUT) * BATCH / 1e6
        assert compute_cost_usd(usage) == all_fresh

    def test_the_top_up_stage_is_the_sharp_case(self):
        """A stage whose whole input is smaller than one estimated prefix would
        have had EVERY token credited as cached — a 90% discount on a pass that
        was billed in full."""
        usage = _mistral_bucket(2_636, 1_637, calls=2)
        all_fresh = (2_636 * IN + 1_637 * OUT) * BATCH / 1e6
        assert compute_cost_usd(usage) == all_fresh
        # …and under a mode it WAS calibrated for, the credit still applies.
        assert compute_cost_usd(usage, mode="batch") < all_fresh

    def test_translate_and_polish_still_get_it(self):
        """The gate must not quietly disable the correction for the two paths it
        was built for — those are the ones with a 2.6x over-statement on record."""
        usage = _mistral_bucket(1_000_000, 200_000, calls=51)
        all_fresh = (1_000_000 * IN + 200_000 * OUT) * BATCH / 1e6
        for mode in ("batch", "polish-batch"):
            assert compute_cost_usd(usage, mode=mode) < all_fresh

    def test_a_reported_cache_wins_over_the_estimate(self):
        """Since 2026-07-08 the provider reports, and `_extract_mistral_usage`
        flattens it — so a live bucket carries a real cache_read and must be
        priced from it, not from the guess, whatever the mode says."""
        usage = _mistral_bucket(252_321, 188_280, calls=54, cache_b=186_048)
        expected = (252_321 * IN + 186_048 * CR + 188_280 * OUT) * BATCH / 1e6
        assert compute_cost_usd(usage, mode="batch") == expected
        assert compute_cost_usd(usage) == expected
