"""D-173 (2026-06-30): polish-batch sub-batch block-count cap, raised for
providers that don't cache the per-call system prefix in batch.

The run-stable ~12.6k-token polish system prefix (task + voice + glossary) is
re-billed near-full price on every sub-batch call for every provider EXCEPT
Anthropic — measured cache-hit rates: Anthropic ~90% (explicit cache_control +
1h TTL), OpenAI ~35%, Gemini 0%, Mistral 0-30%. Block-dense books hit the
default 64-block cap far below the output-safe char budget, exploding the call
count (Casework/Mistral: 17 chapters → 254 calls, prefix ≈ 68% of input tokens).
Fix: raise the block-count cap for non-Anthropic providers so the char budget
binds instead, letting far more blocks share one prefix. Output stays safe — the
char budget is ~2x conservative for polish (output≈input, no translate
expansion). Anthropic keeps the conservative 64 (prefix already cheap there).

The split stays correctness-neutral (D-146): block IDs are chapter-global, so
where we cut never changes reinsertion. Verified below.
"""

from __future__ import annotations

from app.batch_marker import _chunk_by_count_and_size
from app.batch_providers import _sub_batch_char_budget
from app.jobs import (
    _MAX_BLOCKS_PER_BATCH,
    _POLISH_UNCACHED_MAX_BLOCKS,
    _UNCACHED_MAX_BLOCKS,
    _polish_sub_batch_max_blocks,
)


class TestPolishSubBatchMaxBlocks:
    def test_non_anthropic_providers_get_raised_cap(self):
        # Mistral (0-30% cache), Gemini (0%), OpenAI (~35%) all re-bill the
        # prefix per call → raised cap. Bare + litellm-prefixed ids resolve same.
        for model in (
            "mistral/mistral-large-latest",
            "mistral-large-latest",
            "gemini/gemini-3.1-pro-preview",
            "gpt-5.4",
            "gpt-4.1",
        ):
            assert _polish_sub_batch_max_blocks(model) == \
                _POLISH_UNCACHED_MAX_BLOCKS, model

    def test_anthropic_keeps_default(self):
        # Anthropic caches the prefix reliably (~90%) → no need to enlarge.
        for model in (
            "claude-sonnet-4-6",
            "claude-opus-4-8",
            "claude-haiku-4-5-20251001",
            "anthropic/claude-sonnet-4-6",
        ):
            assert _polish_sub_batch_max_blocks(model) == _MAX_BLOCKS_PER_BATCH, model

    def test_raised_cap_is_larger(self):
        assert _POLISH_UNCACHED_MAX_BLOCKS > _MAX_BLOCKS_PER_BATCH


class TestBlockDenseChapterSplitsLess:
    """A block-dense chapter (many short paragraphs, as in true-crime /
    dialogue-heavy prose) is what triggered the cost blow-up. Confirm Mistral
    now splits it into materially fewer sub-batches while staying output-safe
    and losing no blocks."""

    # 300 short blocks (~105 chars each) — well under the char budget, so the
    # block-COUNT cap is the binding constraint (the Casework profile).
    N_BLOCKS = 300
    BLOCK_CHARS = 105

    def _blocks(self):
        return [{"id": i, "html": "x" * self.BLOCK_CHARS} for i in range(self.N_BLOCKS)]

    def _chunk(self, model):
        blocks = self._blocks()
        return _chunk_by_count_and_size(
            blocks,
            [len(b["html"]) for b in blocks],
            _polish_sub_batch_max_blocks(model),
            _sub_batch_char_budget(model),
        )

    def test_mistral_produces_fewer_sub_batches(self):
        mistral = self._chunk("mistral/mistral-large-latest")
        anthropic = self._chunk("claude-sonnet-4-6")
        # 300 blocks: default-64 → 5 sub-batches; mistral-96 → 4.
        #
        # This asserted 2 while the cap was 256. D-361 brought it to 96 because
        # the cap turned out to bound more than cost: every polish request the
        # library has seen drift was 100 blocks or larger (2 of 10), and none
        # of the 613 below 100 drifted. The saving is smaller here than the
        # number suggests — this fixture is built so the block cap binds, and
        # over the real library the char budget usually binds first, so 256→96
        # moves 1 861 requests to 2 012 (+8.1 %).
        assert len(anthropic) == 5
        assert len(mistral) == 4
        assert len(mistral) < len(anthropic)

    def test_the_cap_stays_inside_the_measured_drift_free_band(self):
        """The cap is now a drift bound as well as a cost lever, and only the
        cost half has a test that would notice it moving. Raising it back over
        100 re-enters the band where the library's only two renumbered polish
        requests live (114 and 154 blocks) — one of which shipped 8 lost and 4
        duplicated paragraphs to the user. See D-361.
        """
        assert _POLISH_UNCACHED_MAX_BLOCKS <= 99, (
            "a polish request of 100+ blocks is where every observed "
            "renumbering happened"
        )
        # And it must stay its own number. Folding it back into the constant
        # translate shares would re-raise polish to 256 the next time someone
        # tunes translate — the split is the point, not an accident.
        assert _POLISH_UNCACHED_MAX_BLOCKS < _UNCACHED_MAX_BLOCKS

    def test_block_count_cap_binds_not_char_budget(self):
        # Each Mistral sub-batch is capped by block count, and its total
        # char size stays comfortably under the char budget → output-safe, no
        # truncation risk (the D-084 guard never fires on this).
        budget = _sub_batch_char_budget("mistral/mistral-large-latest")
        for chunk in self._chunk("mistral/mistral-large-latest"):
            assert len(chunk) <= _POLISH_UNCACHED_MAX_BLOCKS
            assert sum(len(b["html"]) for b in chunk) <= budget

    def test_no_block_dropped_or_reordered(self):
        # Correctness-neutral split: every block survives, in order.
        chunk = self._chunk("mistral/mistral-large-latest")
        ids = [b["id"] for c in chunk for b in c]
        assert ids == list(range(self.N_BLOCKS))
