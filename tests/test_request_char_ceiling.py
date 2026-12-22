"""The completion bound on one batch request (D-346).

D-342 pinned Mistral translate back to 64 blocks after a 256-block submission
ran 174 minutes and returned 0 of 18 requests. That fixed the symptom on one
provider through a proxy: block COUNT. The proxy is poor — 64 blocks of dialogue
is ~5 000 chars, 64 blocks of dense literary prose is 79 817 — and three library
books still produced oversized Mistral requests after the revert, because the
char budget bound first.

`_MAX_REQUEST_CHARS` bounds the quantity that actually failed. It is deliberately
NOT derived from the model's output-token cap: that derivation
(`_SUB_BATCH_CHARS_PER_CAP_TOKEN * _batch_max_tokens`) answers "how large before
the reply truncates" (D-146), and sizing a request to nearly fill a 64 000-token
generation is exactly what produced 79 927-char requests.

These tests pin the ceiling, the two anchors it was set from, and the properties
it must not break: the truncation bound still applies, the language-density
correction still shrinks strictly below it, and both job types are covered.

See docs/BATCH_REQUEST_SIZE_INVESTIGATION.md.
"""

from __future__ import annotations

import re

import pytest

from app.batch_marker import _chunk_by_count_and_size, _split_marked_text
from app.batch_providers import (
    _BATCH_MAX_TOKENS_DEFAULT,
    _MAX_REQUEST_CHARS,
    _SUB_BATCH_CHARS_PER_CAP_TOKEN,
    _batch_max_tokens,
    _sub_batch_char_budget,
)

# Every model whose own output cap would otherwise put it at 80 000 chars —
# i.e. everything in the failing size class.
BIG_CAP_MODELS = [
    "mistral/mistral-large-latest",
    "mistral/mistral-small-latest",
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.6-flash",
    "gemini/gemini-3.1-pro-preview",
    "claude-sonnet-4-6",
    "claude-sonnet-5",
    "claude-opus-4-8",
    "claude-haiku-4-5-20251001",
    "gpt-5.5",
    "gpt-5.6-sol",
    "o3",
]

FAILING_SIZE = 79_927        # largest request in the run that never returned
DEMONSTRATED_SAFE = 38_704   # largest request in Mistral's successful runs


def test_the_ceiling_sits_between_what_worked_and_what_did_not():
    """The whole justification, in one assertion.

    <=38 704 is demonstrated to complete on Mistral; ~79 927 is demonstrated not
    to. Where in between the boundary lies is unknown — each probe is a paid
    batch and hours of wall clock — so the ceiling sits at the top of the
    demonstrated-safe range, not in the middle of the unknown one.
    """
    assert DEMONSTRATED_SAFE < _MAX_REQUEST_CHARS < FAILING_SIZE
    assert _MAX_REQUEST_CHARS < FAILING_SIZE / 2 + 1_000, (
        "the ceiling drifted up toward the size that hung"
    )


def test_the_ceiling_matches_the_gpt41_anchor():
    """The second anchor: gpt-4.1 is the one uncached provider with a real bound
    of its own (32 768 x 1.25 = 40 960) and has never been observed to stall."""
    gpt41_own_budget = int(_batch_max_tokens("gpt-4.1") * _SUB_BATCH_CHARS_PER_CAP_TOKEN)
    assert gpt41_own_budget == 40_960
    assert abs(gpt41_own_budget - _MAX_REQUEST_CHARS) < 1_000


@pytest.mark.parametrize("model", BIG_CAP_MODELS)
def test_no_model_can_ask_for_more_than_the_ceiling(model):
    assert _sub_batch_char_budget(model, "Swedish") == _MAX_REQUEST_CHARS
    # …and its own derivation really would have wanted more, or this model is
    # not evidence of anything.
    assert int(_batch_max_tokens(model) * _SUB_BATCH_CHARS_PER_CAP_TOKEN) > \
        _MAX_REQUEST_CHARS


def test_a_model_below_the_ceiling_is_untouched():
    """The ceiling is a max(), not a set(). A model whose output cap already
    demands a smaller budget keeps the smaller one — D-146's truncation bound
    must still be able to bind."""
    unmapped = _sub_batch_char_budget("nonexistent-model-xyz")
    assert unmapped == int(_BATCH_MAX_TOKENS_DEFAULT * _SUB_BATCH_CHARS_PER_CAP_TOKEN)
    assert unmapped < _MAX_REQUEST_CHARS


class TestDensityStillBinds:
    """The ceiling is applied to the BASE, before the per-language factor.

    Applied after, a dense target's corrected budget would flatten against the
    ceiling and lose the D-146 correction — Russian and Swedish would get the
    same 40 000 despite Russian generating ~1.63x the output tokens per char.
    The completion bound is about how much output one request must generate, so
    it scales with density like the truncation bound does.
    """

    HAIKU = "claude-haiku-4-5-20251001"

    def test_dense_targets_are_below_the_ceiling(self):
        for lang in ("Russian", "Arabic", "Japanese", "Bengali"):
            assert _sub_batch_char_budget(self.HAIKU, lang) < _MAX_REQUEST_CHARS, lang

    def test_the_ordering_survives_the_ceiling(self):
        swe = _sub_batch_char_budget(self.HAIKU, "Swedish")
        rus = _sub_batch_char_budget(self.HAIKU, "Russian")
        ben = _sub_batch_char_budget(self.HAIKU, "Bengali")
        assert swe > rus > ben
        assert swe == _MAX_REQUEST_CHARS


class TestBothJobTypesAreCovered:
    """The ceiling lives in the shared `_sub_batch_char_budget`, not in either
    block-cap gate, because polish reaches the same request sizes translate does
    — largest 79 973 over 94 library books, 38 of them affected, including the
    book that hung Mistral at 79 898. `_polish_sub_batch_max_blocks` used to say
    polish "never approach[es] this size"; it was measured and it does.
    """

    N_BLOCKS = 60
    BLOCK_CHARS = 2_000          # 120 000 chars: over the old budget, dense

    def _marked(self):
        return "\n".join(f"⟦P{i}⟧{'x' * self.BLOCK_CHARS}⟦/P{i}⟧"
                         for i in range(self.N_BLOCKS))

    def test_translate_split_respects_the_ceiling(self):
        from app.jobs import _translate_sub_batch_max_blocks

        model = "gemini/gemini-3.1-flash-lite"     # 256 blocks, 64k output cap
        budget = _sub_batch_char_budget(model, "Swedish")
        subs = _split_marked_text(
            self._marked(), _translate_sub_batch_max_blocks(model),
            max_chars_per_sub=budget)
        assert len(subs) > 1
        assert max(len(s) for s in subs) <= _MAX_REQUEST_CHARS
        # and nothing is lost on the way
        ids = [int(m) for s in subs for m in re.findall(r"⟦P(\d+)⟧", s)]
        assert ids == list(range(self.N_BLOCKS))

    def test_polish_chunking_respects_the_ceiling(self):
        from app.jobs import _polish_sub_batch_max_blocks

        model = "mistral/mistral-large-latest"
        blocks = [{"id": i, "html": "x" * self.BLOCK_CHARS}
                  for i in range(self.N_BLOCKS)]
        chunks = _chunk_by_count_and_size(
            blocks, [len(b["html"]) for b in blocks],
            _polish_sub_batch_max_blocks(model),
            _sub_batch_char_budget(model, "Swedish"))
        assert len(chunks) > 1
        assert max(sum(len(b["html"]) for b in c) for c in chunks) <= _MAX_REQUEST_CHARS
        assert [b["id"] for c in chunks for b in c] == list(range(self.N_BLOCKS))


def test_realtime_is_not_reached_by_this():
    """Realtime has no char budget at all: `_MAX_OUTPUT_TOKENS = 16000` is sized
    for exactly `_MAX_BLOCKS_PER_BATCH` blocks and the two "must always move
    together". The ceiling is a batch-only bound and must not leak there."""
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[1] / "app/translator.py").read_text(
        encoding="utf-8")
    assert "_MAX_BLOCKS_PER_BATCH = 64" in src
    assert "_MAX_OUTPUT_TOKENS = 16000" in src
    assert "_MAX_REQUEST_CHARS" not in src
