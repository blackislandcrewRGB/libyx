"""Translate-batch's per-request block cap, per provider (D-350 retires D-342).

D-313 raised the cap from 64 to 256 for every provider that does not cache the
batch prefix, to stop re-billing a ~19 700-char system prefix once per
sub-batch. Its evidence was `scripts/measure_sub_batch_split.py`: an offline
replay of 90 books that counts sub-batches and checks none exceeds the char
budget. It never sent an enlarged request to a provider.

Mistral did not complete them. Measured 2026-08-09 on a real submission: 20
requests of up to 79 927 chars (against 37 of at most 38 704 under the old cap),
174 minutes, 0 of 18 finished, no output file, no error — after consuming a full
pass of the book in tokens. D-342 pinned Mistral back to 64 that afternoon.

D-346 then bounded the quantity that actually failed — request SIZE — and the
pin became redundant, so D-350 removed it. The tests below therefore no longer
assert a per-provider block cap. They assert the thing the pin was standing in
for: that no provider can send a request the size of the one that hung, and
that the block cap is not what stops it.
"""

from __future__ import annotations

import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model", [
    "mistral/mistral-large-latest",
    "mistral/mistral-small-latest",
    "mistral/open-mistral-nemo",
])
def test_mistral_translate_is_back_on_the_raised_cap(model):
    """D-350. What made this safe is NOT this line — see the next test."""
    from app.jobs import _translate_sub_batch_max_blocks, _UNCACHED_MAX_BLOCKS

    assert _translate_sub_batch_max_blocks(model) == _UNCACHED_MAX_BLOCKS


@pytest.mark.parametrize("model", [
    "mistral/mistral-large-latest",
    "gemini/gemini-3.1-pro-preview",
])
def test_the_raised_cap_cannot_reach_the_size_that_hung_mistral(model):
    """The invariant the 64-block pin was a stand-in for.

    D-342's pin bounded request size by bounding block count, which only works
    if you know how big a block is — 64 blocks of dialogue is ~5 000 chars, 64
    of dense literary prose is 79 817. This asserts the bound directly: whatever
    the cap is, one request cannot carry the 79 927 chars Mistral spent 174
    minutes not finishing.

    If `_MAX_REQUEST_CHARS` is ever raised back toward the 80 000 budget, this
    fails and D-342 is reachable again on a cap that no longer guards it.
    """
    from app.batch_marker import _split_marked_text
    from app.batch_providers import _sub_batch_char_budget
    from app.jobs import _translate_sub_batch_max_blocks

    THE_SIZE_THAT_HUNG = 79_927
    budget = _sub_batch_char_budget(model, "Swedish")
    assert budget < THE_SIZE_THAT_HUNG

    # 400 blocks of 400 chars: enough to exceed the cap on COUNT and the budget
    # on SIZE, so whichever binds first is the one this measures.
    marked = "\n".join(f"⟦P{i}⟧{'x' * 400}⟦/P{i}⟧" for i in range(400))
    subs = _split_marked_text(
        marked, _translate_sub_batch_max_blocks(model), max_chars_per_sub=budget)
    for s in subs:
        assert len(s) <= budget < THE_SIZE_THAT_HUNG


def test_the_block_cap_is_no_longer_what_binds():
    """Measured on `1c92bb9b8a8b`, the book that hung: under the ceiling the
    largest translate request carries 118 blocks — less than half the 256 cap.

    This is why the pin could go without anything replacing it: at 256 the cap
    is not choosing a request size any more, it is only declining to chop a
    size-bound request a second time. At 64 it chopped, which is where the 35
    requests (median 25 029 chars against a 40 000 ceiling) came from.

    Kept as a synthetic stand-in for the real book so the suite stays offline;
    the book measurement is in D-350 and BATCH_REQUEST_SIZE_INVESTIGATION.md.

    The 250-char block is chosen so the two budgets give different answers: at
    the shipped 40 000 the char bound hits first (~153 blocks), at the 80 000
    Mistral hung on the COUNT bound hits first (256). A block big enough to be
    char-bound under both would pass this test no matter what the ceiling is.
    """
    from app.batch_marker import _split_marked_text
    from app.batch_providers import _sub_batch_char_budget
    from app.jobs import _translate_sub_batch_max_blocks, _UNCACHED_MAX_BLOCKS

    model = "mistral/mistral-large-latest"
    budget = _sub_batch_char_budget(model, "Swedish")
    cap = _translate_sub_batch_max_blocks(model)
    marked = "\n".join(f"⟦P{i}⟧{'x' * 250}⟦/P{i}⟧" for i in range(600))
    subs = _split_marked_text(marked, cap, max_chars_per_sub=budget)
    blocks_per_sub = [s.count("⟦P") for s in subs]
    assert max(blocks_per_sub) < _UNCACHED_MAX_BLOCKS, (
        "the char ceiling stopped binding first — the block cap is load-bearing "
        "again, and D-350's reasoning for removing the Mistral pin no longer holds"
    )


def test_anthropic_was_never_affected():
    """It caches the prefix, so D-313 never raised it and neither D-342 nor
    D-350 moved it."""
    from app.jobs import _translate_sub_batch_max_blocks
    from app.translator import _MAX_BLOCKS_PER_BATCH

    assert _translate_sub_batch_max_blocks("claude-sonnet-5") == _MAX_BLOCKS_PER_BATCH


@pytest.mark.parametrize("model", [
    "gpt-4.1",
    "gemini/gemini-3.1-pro-preview",
])
def test_the_other_uncached_providers_keep_the_raise(model):
    """D-313's saving stands, and now stands everywhere it applies.

    gpt-4.1 is the one uncached provider with a real bound of its own (40 960),
    which is why it was never at risk and why D-346 took its number for the
    ceiling.
    """
    from app.jobs import _translate_sub_batch_max_blocks, _UNCACHED_MAX_BLOCKS

    assert _translate_sub_batch_max_blocks(model) == _UNCACHED_MAX_BLOCKS


def test_translate_and_polish_read_one_predicate_again():
    """D-350 restored the single owner D-342 had to split.

    While the pin existed, the two paths answered different questions and the
    Mistral gate deliberately lived OUTSIDE `_provider_caches_batch_prefix` —
    putting it inside would have been one line shorter and would have silently
    reverted polish too. With the pin gone the split has no reason to exist, and
    two copies of a provider list is the shape D-240 found drifting in five
    places.

    D-361 gave polish a lower cap of its own (renumbered responses cluster at
    100+ blocks; translate is unmeasured there and its real requests reach 118).
    That is a difference in the VALUE, not a second provider list — so what this
    pins is the branch: one predicate decides both, and the two only ever differ
    on the uncached side.
    """
    from app.jobs import (
        _MAX_BLOCKS_PER_BATCH,
        _POLISH_UNCACHED_MAX_BLOCKS,
        _UNCACHED_MAX_BLOCKS,
        _polish_sub_batch_max_blocks,
        _provider_caches_batch_prefix,
        _translate_sub_batch_max_blocks,
    )

    for model in ("mistral/mistral-large-latest", "claude-sonnet-5", "gpt-4.1",
                  "gemini/gemini-3.1-pro-preview"):
        cached = _provider_caches_batch_prefix(model)
        assert _translate_sub_batch_max_blocks(model) == (
            _MAX_BLOCKS_PER_BATCH if cached else _UNCACHED_MAX_BLOCKS
        ), model
        assert _polish_sub_batch_max_blocks(model) == (
            _MAX_BLOCKS_PER_BATCH if cached else _POLISH_UNCACHED_MAX_BLOCKS
        ), model
        if cached:
            assert (_translate_sub_batch_max_blocks(model)
                    == _polish_sub_batch_max_blocks(model)), model


def test_gemini_sits_at_the_same_size_mistral_choked_on():
    """The correction to D-313's record, pinned so it cannot be un-learned.

    D-313 left Gemini on the raised cap because its char budget was measured at
    20 480 — but that figure came from `gemini/gemini-3-pro-preview`, retired in
    D-119 and absent from `_BATCH_MAX_TOKENS_BY_MODEL`, so the replay was reading
    the 16 384 fallback. Every selectable Gemini model is 64 000, i.e. an 80 000
    budget: identical to Mistral's, on the same 256-block cap.

    This test does not assert that Gemini fails — nothing has been observed. It
    asserts that the two are the same size, so nobody re-derives "Gemini is fine
    because its budget binds" from a number that was never true of a live model.
    """
    from app.batch_providers import _sub_batch_char_budget

    mistral = _sub_batch_char_budget("mistral/mistral-large-latest", "Swedish")
    for gem in ("gemini/gemini-3.1-pro-preview", "gemini/gemini-3.6-flash",
                "gemini/gemini-3.1-flash-lite"):
        assert _sub_batch_char_budget(gem, "Swedish") == mistral, (
            f"{gem}'s budget diverged from Mistral's — if it SHRANK the risk is "
            f"gone and this test should go with it; if it grew, read D-342 first"
        )
    # And the retired id is still the trap it was: absent → conservative fallback.
    assert _sub_batch_char_budget("gemini/gemini-3-pro-preview", "Swedish") < mistral


def test_openai_budget_binds_well_below_the_failing_size():
    """gpt-4.1's own budget (32 768 x 1.25 = 40 960) is the reason it is the one
    uncached provider with a real bound of its own, rather than one we are merely
    hoping about — and it is the anchor D-346's ceiling was set from. It now
    lands ON the ceiling (40 000), 960 chars below its own derivation."""
    from app.batch_providers import _MAX_REQUEST_CHARS, _sub_batch_char_budget

    assert 40_960 - _MAX_REQUEST_CHARS < 1_000, (
        "the ceiling drifted away from the gpt-4.1 anchor it was derived from"
    )
    assert _sub_batch_char_budget("gpt-4.1", "Swedish") == _MAX_REQUEST_CHARS
    assert _sub_batch_char_budget("gpt-4.1-mini", "Swedish") == _MAX_REQUEST_CHARS


def test_the_char_budget_is_no_longer_only_the_truncation_bound():
    """D-342 moved the BLOCK cap only, deliberately: the char budget was the
    output-truncation bound (D-146) and changing it would have been changing a
    different safety property to fix a throughput problem.

    D-346 changed it anyway — on purpose, and for the right reason. The budget
    now carries TWO bounds: the truncation one it was derived from, and a flat
    completion ceiling that is not derived from the output cap at all. Mistral's
    80 000 is the number that failed, so it must no longer be reachable.
    """
    from app.batch_providers import _MAX_REQUEST_CHARS, _sub_batch_char_budget

    assert _sub_batch_char_budget("mistral/mistral-large-latest", "Swedish") == \
        _MAX_REQUEST_CHARS
    assert _MAX_REQUEST_CHARS < 80_000
