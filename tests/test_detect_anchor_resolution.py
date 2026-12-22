"""Turning the model's anchors back into positions, and giving it room to answer.

Two faults reported together on the same book, both of which made Detect
chapters produce a book with no readable text in it:

1. `resolve_boundaries` re-derived each anchor's position by scanning raw
   blocks from the last boundary forward, throwing away the decision
   `extract_candidates` had already made about which copy of a repeated heading
   is the real one. Fixing the candidate list alone changed NOTHING on the
   reported book — all 41 chapters still resolved into blocks 26-40, its
   printed contents page.

2. The call sent a flat 4 000-token ceiling and no reasoning lever, which on a
   reasoning model is the configuration that returns nothing at all: measured,
   DeepSeek spent 4 000 of 4 000 output tokens on hidden reasoning and was cut
   off before writing a character, so the dialog reported "no chapters found"
   for a book with 35 of them.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import app.translator as translator
from app.chapter_detect import (Block, Candidate, classify_boundaries_llm,
                                resolve_boundaries)

PROSE = ("Anyone who has listened so carefully that a small bell or a "
         "distant oar suddenly reached them knows the stillness this chapter "
         "is about, and that is where the argument begins in earnest.")


def _b(index: int, text: str, *, tag: str = "p") -> Block:
    return Block(index=index, doc_id="book", text=text, bold=False, tag=tag)


def _shadowed_book() -> tuple[list[Block], list[Candidate]]:
    """A printed contents list at 1-2, the same titles again at 4 and 7."""
    blocks = [
        _b(0, "CONTENTS", tag="h2"),
        _b(1, "BECOME PRESENT"),
        _b(2, "EMPTY THE MIND"),
        _b(3, PROSE),
        _b(4, "BECOME PRESENT", tag="h2"),
        _b(5, PROSE),
        _b(6, PROSE),
        _b(7, "EMPTY THE MIND", tag="h2"),
        _b(8, PROSE),
    ]
    # What `extract_candidates` decides for this book — the body copies.
    cands = [
        Candidate(block_index=4, text="BECOME PRESENT", count=2, bold=False, next=PROSE[:60]),
        Candidate(block_index=7, text="EMPTY THE MIND", count=2, bold=False, next=PROSE[:60]),
    ]
    return blocks, cands


# ── 1. One decision about which copy is real ────────────────────────────────

def test_an_anchor_resolves_where_the_candidate_list_put_it():
    blocks, cands = _shadowed_book()
    got = resolve_boundaries(
        [{"anchor": "BECOME PRESENT", "title": "Become Present"},
         {"anchor": "EMPTY THE MIND", "title": "Empty the Mind"}],
        blocks, cands)
    assert [b.block_index for b in got] == [4, 7]


def test_without_the_candidates_it_still_lands_in_the_contents_list():
    """The bug, pinned. This is what the caller got before it passed them, and
    it is why fixing `extract_candidates` alone fixed nothing."""
    blocks, _ = _shadowed_book()
    got = resolve_boundaries(
        [{"anchor": "BECOME PRESENT"}, {"anchor": "EMPTY THE MIND"}], blocks)
    assert [b.block_index for b in got] == [1, 2]


def test_the_forward_scan_survives_for_an_anchor_no_candidate_carries():
    """The model is asked to merge a chapter's number and title into one line,
    and a model that paraphrases instead of quoting lands here too."""
    blocks, cands = _shadowed_book()
    got = resolve_boundaries([{"anchor": "CONTENTS"}], blocks, cands)
    assert [b.block_index for b in got] == [0]


def test_an_anchor_matching_nothing_is_dropped_not_guessed():
    blocks, cands = _shadowed_book()
    got = resolve_boundaries([{"anchor": "A CHAPTER THAT IS NOT THERE"}],
                             blocks, cands)
    assert got == []


# ── 2. Strictly increasing, in both paths ───────────────────────────────────

def test_a_candidate_behind_the_cursor_is_refused_and_re_sought_forward():
    """A chapter that opens before the one above it is not a chapter —
    `segment_word_counts` measures boundary to boundary and would report it as
    negative."""
    blocks, cands = _shadowed_book()
    got = resolve_boundaries(
        [{"anchor": "EMPTY THE MIND"}, {"anchor": "BECOME PRESENT"}],
        blocks, cands)
    indexes = [b.block_index for b in got]
    assert indexes == sorted(indexes), f"went backwards: {indexes}"


def test_the_answer_is_always_ascending():
    blocks, cands = _shadowed_book()
    got = resolve_boundaries(
        [{"anchor": "CONTENTS"}, {"anchor": "BECOME PRESENT"},
         {"anchor": "EMPTY THE MIND"}], blocks, cands)
    indexes = [b.block_index for b in got]
    assert indexes == sorted(indexes) == [0, 4, 7]


# ── 3. The call carries the candidates and the room to answer ───────────────

class _Recorder:
    """Records the kwargs and answers. NOT a raising mock: a mock that raises
    proves the call happened and nothing about what was in it."""

    def __init__(self, content: str):
        self.content = content
        self.kwargs: dict = {}

    async def __call__(self, _caller: str, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=self.content))])


def _run(model: str, monkeypatch) -> _Recorder:
    blocks, cands = _shadowed_book()
    rec = _Recorder(json.dumps({"chapters": [{"anchor": "BECOME PRESENT"}]}))
    monkeypatch.setattr(translator, "_acompletion_with_backoff", rec)
    found = asyncio.run(classify_boundaries_llm(cands, blocks, model=model))
    # …and the answer still resolves through the candidates.
    assert [b.block_index for b in found] == [4]
    return rec


def test_deepseek_is_given_room_for_its_reasoning(monkeypatch):
    """4 000 is lower than either ceiling that had already failed this way in
    production (8 000 and 16 000)."""
    rec = _run("deepseek/deepseek-v4-flash", monkeypatch)
    assert rec.kwargs["max_tokens"] > 4000, (
        "a model that reasons inside the answer's budget was given none")
    assert rec.kwargs["max_tokens"] == translator._DEEPSEEK_EXTRACTION_OUTPUT_TOKENS


def test_every_other_model_keeps_the_callers_ceiling(monkeypatch):
    rec = _run("claude-sonnet-5", monkeypatch)
    assert rec.kwargs["max_tokens"] == 4000


def test_the_ceiling_and_the_reasoning_lever_ship_together(monkeypatch):
    """`_extraction_thinking_kwargs` states this rule in its own docstring:
    honouring a reasoning level against a ceiling sized for the answer alone is
    precisely the configuration that produced no JSON at all."""
    for model in ("deepseek/deepseek-v4-flash", "claude-sonnet-5",
                  "gemini/gemini-3.6-flash"):
        rec = _run(model, monkeypatch)
        expected = translator._extraction_thinking_kwargs(model)
        for key, value in expected.items():
            assert rec.kwargs.get(key) == value, f"{model} lost {key}"
        assert rec.kwargs["max_tokens"] == translator._extraction_max_tokens(model, 4000)


def test_a_model_that_answers_nothing_yields_no_boundaries_not_a_crash(monkeypatch):
    """What truncation looks like from here — the content is empty and the
    dialog says "no chapters found". Kept as a behaviour, because the fix is to
    stop it happening, not to make an empty answer into an exception."""
    blocks, cands = _shadowed_book()
    rec = _Recorder("")
    monkeypatch.setattr(translator, "_acompletion_with_backoff", rec)
    assert asyncio.run(classify_boundaries_llm(cands, blocks, model="x")) == []


# ── 4. The way back into Proof & Fix ────────────────────────────────────────

def test_the_scorecard_offers_a_second_visit_to_proof_and_fix():
    """A conversion has no epub_id, so it is not in the Library and the Library
    route is the only other door. Closing the view was one-way."""
    from pathlib import Path
    main = (Path(__file__).resolve().parents[1] / "src" / "main.ts").read_text(
        encoding="utf-8")
    assert 'btn.textContent = t("assess.openProof");' in main
    assert "void openProofFromConversion(root, title, {})" in main


def test_that_button_is_not_gated_on_the_book_being_a_monolith():
    """The shape question is only asked of a book that came out as one document.
    The text is worth re-reading for every conversion."""
    from pathlib import Path
    main = (Path(__file__).resolve().parents[1] / "src" / "main.ts").read_text(
        encoding="utf-8")
    block = main[main.find("  // The way BACK into Proof & Fix."):]
    block = block[:block.find("\n}")]
    # Comment lines stripped — the surrounding prose EXPLAINS the gate it is not,
    # and reading that as the gate would pass this test for the opposite code.
    code = "\n".join(line for line in block.splitlines()
                     if not line.strip().startswith("//"))
    assert "if (stagedConversionRoot) {" in code
    assert "is_monolith" not in code


def test_a_book_with_no_signals_still_gets_the_button():
    """Reported from the app: import, cut into chapters, and the way back was
    gone. The cut clears the scorecard's signals, and the panel returned early
    on an empty signal list — before it ever reached the door."""
    from pathlib import Path
    main = (Path(__file__).resolve().parents[1] / "src" / "main.ts").read_text(
        encoding="utf-8")
    fn = main[main.find("function renderTranslatabilityPanel("):]
    fn = fn[:fn.find("\n}\n")]
    before = fn[:fn.find("  // The way BACK into Proof & Fix.")]
    code = "\n".join(line for line in before.splitlines()
                     if not line.strip().startswith("//"))
    assert "return;" not in code


def test_the_staged_title_is_set_and_cleared_with_the_root():
    """A root without a title would open the view on a nameless book."""
    from pathlib import Path
    main = (Path(__file__).resolve().parents[1] / "src" / "main.ts").read_text(
        encoding="utf-8")
    assert main.count("stagedConversionTitle =") == 4, (
        "one declaration, two doors that set it, one clear")


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_the_two_buttons_are_not_both_the_accent(scheme):
    """D-486's lesson: `--action` is the app's PRIMARY colour. Two accent
    buttons stacked put the same choice to the reader twice at one volume."""
    from pathlib import Path
    css = (Path(__file__).resolve().parents[1] / "src" / "styles.css").read_text(
        encoding="utf-8")
    assert ".tp-proof-btn {" in css
    assert "background: var(--surface-2);" in css[css.find(".tp-proof-btn {"):][:400]
    # …and the accent button's own dark-mode pair must come AFTER the base rule
    # or source order hands it back white-on-gold (measured 2.34:1).
    base = css.find(".tp-detect-btn {\n  font: inherit;")
    dark = css.find(".tp-detect-btn { color: #1B1810; }", base)
    assert dark > base > 0, "the dark override is back above the rule it corrects"
