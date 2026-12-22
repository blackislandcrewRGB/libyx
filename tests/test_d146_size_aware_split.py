"""D-146 (2026-06-26) regression tests: size-aware sub-batch splitting.

Incident: a Valérie Perrin → Slovenian Haiku batch aborted because one
sub-batch (chapter_0053_01) hit the 64000-token output cap mid-stream
(text_chars=159451). Root cause: sub-batches were split by marker COUNT only
(≤ _MAX_BLOCKS_PER_BATCH), assuming ~200 tokens/block. Dense literary prose
ran ~5× higher, so 64 blocks blew the cap and the D-084 guard aborted the
whole (paid) batch.

Fix: split by BOTH marker count and a char budget derived from the model's
output-token cap (_sub_batch_char_budget). The split is correctness-neutral —
marker IDs are chapter-global, so where we cut never changes reinsertion.

Covered here:
  1. _chunk_by_count_and_size — the generic greedy chunker (count, size,
     combined, oversized item, empty, fast path).
  2. _split_marked_text — char budget splits dense chapters; backward compat
     with the count-only signature; IDs + order preserved; the chapter-53
     scenario splits where count-only did not.
  3. _sub_batch_char_budget — derived from _batch_max_tokens, scales per model,
     and (post-D-186) shrinks for denser-tokenizing target scripts.
"""

from __future__ import annotations

import re

from app.batch_marker import _chunk_by_count_and_size, _split_marked_text
from app.batch_providers import (
    _SUB_BATCH_CHARS_PER_CAP_TOKEN,
    _batch_max_tokens,
    _sub_batch_char_budget,
)


# ── helpers ──────────────────────────────────────────────────────────────────


def _make_marked_text(n_markers: int, body_chars: int = 12) -> str:
    """n_markers ⟦Pn⟧…⟦/Pn⟧ blocks, each with ~body_chars of inner content."""
    body = "x" * body_chars
    return "".join(f"⟦P{i}⟧{body}⟦/P{i}⟧\n" for i in range(n_markers))


def _ids(text: str) -> list[str]:
    return re.findall(r"⟦P(\d+)⟧", text)


# ── _chunk_by_count_and_size ─────────────────────────────────────────────────


class TestChunkByCountAndSize:
    def test_fits_both_returns_single_chunk(self):
        items = [1, 2, 3]
        assert _chunk_by_count_and_size(items, [1, 1, 1], 64, 100) == [items]

    def test_count_only_matches_slicing(self):
        items = list(range(90))
        sizes = [1] * 90
        chunks = _chunk_by_count_and_size(items, sizes, 64, None)
        assert [len(c) for c in chunks] == [64, 26]
        assert chunks[0] == list(range(64))
        assert chunks[1] == list(range(64, 90))

    def test_size_budget_splits_under_count(self):
        # 10 items, count budget 64 (never hit), char budget 25 → groups of ~2.
        items = list(range(10))
        sizes = [10] * 10
        chunks = _chunk_by_count_and_size(items, sizes, 64, 25)
        # Each chunk's total size (10 chars/item) stays within the 25 budget.
        assert all(len(c) * 10 <= 25 for c in chunks)
        assert [len(c) for c in chunks] == [2, 2, 2, 2, 2]
        # No item dropped.
        assert [x for c in chunks for x in c] == items

    def test_oversized_single_item_becomes_own_chunk(self):
        items = ["a", "BIG", "b"]
        sizes = [5, 999, 5]
        chunks = _chunk_by_count_and_size(items, sizes, 64, 100)
        assert chunks == [["a"], ["BIG"], ["b"]]

    def test_whichever_budget_hits_first(self):
        # count budget 3 hits before the generous char budget.
        items = list(range(7))
        chunks = _chunk_by_count_and_size(items, [1] * 7, 3, 10_000)
        assert [len(c) for c in chunks] == [3, 3, 1]

    def test_empty(self):
        assert _chunk_by_count_and_size([], [], 64, 100) == [[]]


# ── _split_marked_text: backward compatibility (count-only) ──────────────────


class TestSplitBackwardCompat:
    def test_no_budget_small_returns_verbatim(self):
        marked = _make_marked_text(10)
        assert _split_marked_text(marked, 64) == [marked]

    def test_no_budget_90_markers_splits_64_26(self):
        marked = _make_marked_text(90)
        subs = _split_marked_text(marked, 64)
        assert len(subs) == 2
        assert len(_ids(subs[0])) == 64
        assert len(_ids(subs[1])) == 26

    def test_none_budget_identical_to_count_only(self):
        marked = _make_marked_text(200)
        assert _split_marked_text(marked, 64, max_chars_per_sub=None) == \
            _split_marked_text(marked, 64)


# ── _split_marked_text: char-budget behaviour ────────────────────────────────


class TestSplitCharBudget:
    def test_dense_few_markers_split_by_chars(self):
        # 10 markers, well under the 64 count cap, but each ~2000 chars.
        marked = _make_marked_text(10, body_chars=2000)
        # char budget ~5000 → ≤2 markers per sub-batch.
        subs = _split_marked_text(marked, 64, max_chars_per_sub=5000)
        assert len(subs) > 1, "dense chapter must split despite low marker count"
        assert all(len(s) <= 5000 or len(_ids(s)) == 1 for s in subs)

    def test_split_preserves_all_ids_and_order(self):
        marked = _make_marked_text(50, body_chars=2000)
        subs = _split_marked_text(marked, 64, max_chars_per_sub=8000)
        recombined = _ids("".join(subs))
        assert recombined == [str(i) for i in range(50)], (
            "every marker ID must survive the size-split, in order"
        )

    def test_single_oversized_marker_kept_alone(self):
        marked = _make_marked_text(3, body_chars=50)
        # One marker far exceeds the budget; it must still be emitted, alone.
        big = "⟦P99⟧" + ("y" * 5000) + "⟦/P99⟧\n"
        marked = marked + big
        subs = _split_marked_text(marked, 64, max_chars_per_sub=500)
        assert "99" in _ids("".join(subs))
        # The oversized marker is isolated in its own sub-batch.
        big_subs = [s for s in subs if "99" in _ids(s)]
        assert len(big_subs) == 1 and _ids(big_subs[0]) == ["99"]

    def test_chapter_53_scenario_count_only_would_not_split(self):
        """The actual incident: 64 dense markers. Count-only keeps them in one
        sub-batch (→ truncation); the char budget splits them."""
        marked = _make_marked_text(64, body_chars=2500)  # ~160k chars total
        # Count-only: single sub-batch (the bug).
        assert len(_split_marked_text(marked, 64)) == 1
        # With Haiku's char budget: multiple sub-batches, each within budget.
        budget = _sub_batch_char_budget("claude-haiku-4-5-20251001")
        subs = _split_marked_text(marked, 64, max_chars_per_sub=budget)
        assert len(subs) >= 2
        assert all(len(s) <= budget for s in subs)


# ── _sub_batch_char_budget ───────────────────────────────────────────────────


class TestSubBatchCharBudget:
    def test_haiku_budget_from_cap(self):
        # D-346: a 64000-token cap wants 80 000 chars, but the completion
        # ceiling binds first. The derivation is still the cap's — it is just no
        # longer the only bound.
        from app.batch_providers import _MAX_REQUEST_CHARS
        cap = _batch_max_tokens("claude-haiku-4-5-20251001")  # 64000
        assert int(cap * _SUB_BATCH_CHARS_PER_CAP_TOKEN) > _MAX_REQUEST_CHARS
        assert _sub_batch_char_budget("claude-haiku-4-5-20251001") == \
            _MAX_REQUEST_CHARS

    def test_scales_with_model_cap(self):
        # Below the D-346 ceiling the budget still tracks the model's cap: an
        # unmapped model falls back to 16384 → 20 480 chars, well under a
        # 64000-cap model's ceiling-bound budget. (gpt-4.1 used to be this
        # test's small case; its 40 960 now lands on the ceiling too.)
        small = _sub_batch_char_budget("nonexistent-model-xyz")
        big = _sub_batch_char_budget("claude-sonnet-4-6")
        assert small < big

    def test_unknown_model_uses_default_cap(self):
        from app.batch_providers import _BATCH_MAX_TOKENS_DEFAULT
        assert _sub_batch_char_budget("nonexistent-model-xyz") == \
            int(_BATCH_MAX_TOKENS_DEFAULT * _SUB_BATCH_CHARS_PER_CAP_TOKEN)


# ── per-(family x language) budget correction (D-186) ────────────────────────


class TestPerFamilyBudgetFactor:
    HAIKU = "claude-haiku-4-5-20251001"   # anthropic tokenizer family
    GPT = "gpt-4.1"                        # openai tokenizer family

    def test_no_language_is_baseline(self):
        # Omitting target_language reproduces the pre-correction budget exactly.
        assert _sub_batch_char_budget(self.HAIKU) == \
            _sub_batch_char_budget(self.HAIKU, None)

    def test_latin_target_unchanged(self):
        # Latin-script targets below the deviation threshold keep the baseline.
        baseline = _sub_batch_char_budget(self.HAIKU)
        for lang in ("Swedish", "Danish", "Norwegian", "Portuguese"):
            assert _sub_batch_char_budget(self.HAIKU, lang) == baseline, lang

    def test_dense_targets_shrink_budget(self):
        baseline = _sub_batch_char_budget(self.HAIKU)
        for lang in ("Russian", "Arabic", "Japanese", "Thai", "Bengali", "Hindi"):
            assert _sub_batch_char_budget(self.HAIKU, lang) < baseline, lang

    def test_denser_target_smaller_budget(self):
        # Anthropic family densities: Swedish 1.0 < Russian 1.63 < Bengali 4.94,
        # so the budgets must strictly decrease.
        swe = _sub_batch_char_budget(self.HAIKU, "Swedish")
        rus = _sub_batch_char_budget(self.HAIKU, "Russian")
        ben = _sub_batch_char_budget(self.HAIKU, "Bengali")
        assert swe > rus > ben

    def test_family_divergence(self):
        # The same script tokenizes very differently per family: Bengali is far
        # denser on Anthropic (~4.94x) than OpenAI (~1.26x), so its budget factor
        # must be smaller on Anthropic. A single per-language factor can't model
        # this — the reason the correction is family-aware.
        from app.language_density import sub_batch_budget_factor
        assert sub_batch_budget_factor(self.HAIKU, "Bengali") < \
            sub_batch_budget_factor(self.GPT, "Bengali")

    def test_unknown_language_is_safe_default(self):
        assert _sub_batch_char_budget(self.HAIKU, "Klingon") == \
            _sub_batch_char_budget(self.HAIKU)
