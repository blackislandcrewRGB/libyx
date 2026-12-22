"""D-313: the translate-batch block cap, provider-gated like polish's.

The batch loop splits every chapter on TWO bounds — a block count and a char
budget — and only the second one is doing safety work. The char budget replaced
the count as the output bound in D-146, after a dense Slovenian/Haiku sub-batch
blew the 64000-token cap at 159451 output chars and aborted a paid batch. The
count cap stayed behind as a legacy limit that fires far earlier, and every extra
sub-batch it creates re-sends the whole system prefix (task + voice + glossary,
~19700 chars / ~5k tokens on a glossary run, D-290) at full price on any provider
that does not cache it.

D-173 fixed exactly this for polish and deferred translate on two grounds. One
expired: "its smaller ~2.9k prefix" predates the unconditional term pass (D-285)
and the 40 -> 120 -> 400 render cap. The other was answered by measurement rather
than argument: raising the BLOCK cap cannot reach the truncation edge, because
`_split_marked_text` applies both bounds and the char budget is untouched.
Replayed over all 90 library books (scripts/measure_sub_batch_split.py): 4204
sub-batches -> 3045, none above the char budget, largest anywhere 79986 chars
against an 80000 budget.

docs/PREFIX_REBILLING_INVESTIGATION.md.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.batch_marker import _split_marked_text
from app.batch_providers import _sub_batch_char_budget
from app.jobs import (
    _MAX_BLOCKS_PER_BATCH,
    _POLISH_UNCACHED_MAX_BLOCKS,
    _UNCACHED_MAX_BLOCKS,
    _provider_caches_batch_prefix,
    _polish_sub_batch_max_blocks,
    _translate_sub_batch_max_blocks,
)

REPO = Path(__file__).resolve().parent.parent


class TestTheGate:
    def test_non_caching_providers_get_the_raised_cap(self):
        """All of them again since D-350 — D-342's Mistral pin was replaced by
        `_MAX_REQUEST_CHARS`, which bounds request size directly rather than
        through block count (see tests/test_translate_block_cap_per_provider.py)."""
        for model in (
            "gemini/gemini-3.1-pro-preview",
            "gpt-5.4",
            "gpt-4.1",
            "mistral/mistral-large-latest",
        ):
            assert _translate_sub_batch_max_blocks(model) == _UNCACHED_MAX_BLOCKS, model

    def test_anthropic_keeps_the_conservative_default(self):
        """Its prefix is already cached ~90%, so there is no cost upside to pay
        for with a larger block-drop blast radius."""
        for model in (
            "claude-sonnet-4-6",
            "claude-opus-4-8",
            "claude-haiku-4-5-20251001",
            "anthropic/claude-sonnet-4-6",
        ):
            assert _translate_sub_batch_max_blocks(model) == _MAX_BLOCKS_PER_BATCH, model

    def test_three_of_the_four_batch_providers_get_the_raised_cap(self):
        """"Why not raise it for everyone?" — because the trade is risk for
        money, and on one provider there is no money.

        `submit_batch_job` accepts exactly four providers (mistral, anthropic,
        openai, google — `batch_providers.py`, everything else raises), so this
        list IS the population. Three of them re-bill the prefix every call and
        buy a real saving with a bigger rescue tail. Anthropic caches it (~90 %),
        so raising its cap would pay the same tail for nothing: a sub-batch whose
        reply fails to parse goes to PER-BLOCK rescue, one call per block, so a
        bad 256-block sub-batch costs 256 calls where a 64-block one costs 64.

        Pinned as a population rather than as one example, because "many users
        are on different providers" is exactly the case a substring gate gets
        wrong quietly. Within batch it cannot: OpenRouter and custom endpoints
        never reach this code path at all.

        **Two of the four, then three again (D-342 → D-350).** The population
        argument was about who has money to save; it never established who can
        COMPLETE a 256-block request. Mistral could not — a live batch ran 174
        minutes and finished 0 of 18 — so D-342 moved it to the conservative cap
        for a different reason. D-346 then bounded request size directly and
        D-350 gave the cap back: what the pin was preventing is now prevented by
        `_MAX_REQUEST_CHARS`, and at that ceiling 256 blocks are never reached.
        """
        raised = ("gpt-5.4", "gemini/gemini-3.1-pro-preview",
                  "mistral/mistral-large-latest")
        for model in raised:
            assert _translate_sub_batch_max_blocks(model) == _UNCACHED_MAX_BLOCKS, model
        assert _translate_sub_batch_max_blocks("claude-sonnet-4-6") == _MAX_BLOCKS_PER_BATCH

    def test_both_batch_paths_read_one_predicate(self):
        """Polish and translate ask the same question about CACHING, and two
        copies of a provider list is the shape D-240 found drifting in five
        places. The list is already known to be going stale (CC-3: the corpus
        shows Gemini batch caching where D-173 measured 0%), so it has to be one
        edit, not two.

        Mistral was excluded for as long as D-342's pin existed, because that
        was a different question — one provider's observed failure, not anyone's
        cache rate — and keeping it out of the shared predicate is what let the
        two facts stay independent while both were live. D-350 removed the pin
        (the ceiling covers it), so Mistral is back in this list and the
        predicate has one owner again.

        D-361 — this used to assert the two paths return the same NUMBER, which
        was a proxy for the property, and the proxy expired: polish now caps
        lower because renumbered responses cluster at 100+ blocks, a failure
        mode nobody has measured on translate (and cannot measure the same way —
        the polish check compares before against after in ONE language, which a
        translate pass does not give you). The property itself is unchanged and
        is what this asserts now: one predicate decides the branch for both, so
        a provider whose cache rate is re-measured still moves in one edit.
        """
        for model in ("claude-sonnet-4-6", "gpt-4.1",
                      "gemini/gemini-3.1-pro-preview",
                      "mistral/mistral-large-latest"):
            cached = _provider_caches_batch_prefix(model)
            assert _translate_sub_batch_max_blocks(model) == (
                _MAX_BLOCKS_PER_BATCH if cached else _UNCACHED_MAX_BLOCKS
            ), model
            assert _polish_sub_batch_max_blocks(model) == (
                _MAX_BLOCKS_PER_BATCH if cached
                else _POLISH_UNCACHED_MAX_BLOCKS
            ), model
        # The split is one-directional and only on the uncached branch.
        assert _polish_sub_batch_max_blocks("claude-sonnet-4-6") == \
            _translate_sub_batch_max_blocks("claude-sonnet-4-6")
        assert _polish_sub_batch_max_blocks("mistral/mistral-large-latest") \
            < _translate_sub_batch_max_blocks("mistral/mistral-large-latest")


class TestTheCharBudgetStillBinds:
    """The bound that actually prevents truncation is untouched. These assert
    that, rather than asserting the cap number — a cap that quietly stopped
    being paired with the budget is the D-146 failure returning."""

    def _marked(self, n_blocks: int, block_chars: int) -> str:
        """The real ⟦Pn⟧…⟦/Pn⟧ shape — `_split_marked_text` splits on that
        boundary regex, so a made-up marker format yields one unsplittable part
        and the test passes for no reason."""
        return "\n".join(f"⟦P{i}⟧{'x' * block_chars}⟦/P{i}⟧"
                         for i in range(n_blocks))

    def test_a_block_dense_chapter_splits_less_on_a_raised_provider(self):
        """The profile that triggered D-313: many short paragraphs, total size
        far below the char budget, so the COUNT cap is what splits.

        Measured on Gemini — Mistral was the original example, spent D-342 on
        the conservative cap and is back on this one since D-350, but Gemini
        keeps the assertion independent of that round trip.
        """
        marked = self._marked(300, 105)
        budget = _sub_batch_char_budget("gemini/gemini-3.1-pro-preview", "Swedish")
        raised = _split_marked_text(
            marked, _translate_sub_batch_max_blocks("gemini/gemini-3.1-pro-preview"),
            max_chars_per_sub=budget)
        anthropic = _split_marked_text(
            marked, _translate_sub_batch_max_blocks("claude-sonnet-4-6"),
            max_chars_per_sub=budget)
        assert len(raised) < len(anthropic)
        assert len(anthropic) == 5      # 300 blocks / 64
        assert len(raised) == 2         # 300 blocks / 256

    def test_the_char_budget_overrides_the_raised_cap(self):
        """Few blocks, each enormous: the count cap allows one sub-batch and the
        char budget must still split. If this ever passes with one sub-batch the
        raised cap has escaped its pairing and D-146 is reachable again."""
        budget = _sub_batch_char_budget("mistral/mistral-large-latest", "Swedish")
        marked = self._marked(20, budget // 4)
        subs = _split_marked_text(
            marked, _translate_sub_batch_max_blocks("mistral/mistral-large-latest"),
            max_chars_per_sub=budget)
        assert len(subs) > 1
        for s in subs:
            assert len(s) <= budget

    def test_no_block_is_dropped_or_reordered(self):
        """Correctness-neutral split (D-146): block ids are chapter-global, so
        where the cut falls never changes reinsertion."""
        marked = self._marked(300, 105)
        subs = _split_marked_text(
            marked, _translate_sub_batch_max_blocks("mistral/mistral-large-latest"),
            max_chars_per_sub=_sub_batch_char_budget(
                "mistral/mistral-large-latest", "Swedish"))
        ids = [int(m) for s in subs for m in re.findall(r"⟦P(\d+)⟧", s)]
        assert ids == list(range(300))


class TestRealtimeIsDeliberatelyExcluded:
    def test_the_realtime_pair_is_untouched(self):
        """Realtime has no char budget: `_MAX_OUTPUT_TOKENS = 16000` is sized for
        exactly `_MAX_BLOCKS_PER_BATCH` blocks and translator.py says the two
        "must always move together". Raising the count there without the ceiling
        truncates the reply mid-JSON and sends the batch to per-block rescue — so
        this change is batch-only, and that boundary is load-bearing rather than
        cautious."""
        src = (REPO / "app/translator.py").read_text(encoding="utf-8")
        assert "_MAX_BLOCKS_PER_BATCH = 64" in src
        assert "_MAX_OUTPUT_TOKENS = 16000" in src
        assert "must always move together" in src


class TestTheWiring:
    def test_the_batch_split_uses_the_gate_not_the_constant(self):
        """A provider-gated cap that the split site does not call is a dead
        control — the shape D-297/D-304 found three times."""
        src = (REPO / "app/jobs.py").read_text(encoding="utf-8")
        call = re.search(r"sub_texts = _split_marked_text\((.*?)\n\s*\)", src, re.S)
        assert call, "translate-batch split site not found"
        assert "_translate_sub_batch_max_blocks(model)" in call.group(1)

    def test_the_large_chapter_warning_uses_the_same_cap(self):
        """The batch preflight reports `estimated_batches` to the user. Left at
        64 it would promise 5 batches where the run makes 2, and a warning that
        over-reports is how a real one stops being read."""
        src = (REPO / "app/jobs.py").read_text(encoding="utf-8")
        batch_call = src.split("large-chapter preflight (batch)")[0]
        last = batch_call.rfind("find_large_chapters(")
        assert last != -1
        assert "max_blocks=_translate_sub_batch_max_blocks(model)" in src[last:last + 400]
