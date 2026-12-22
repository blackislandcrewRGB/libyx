"""The three reasoning controls warn about cost in one voice, on the card.

Provider options can show a DeepSeek, an OpenAI and an Anthropic reasoning
control in the same box, and each of the three used to carry its own paragraph
of prose underneath saying the same thing in its own words: thinking is billed
as output you never see, so it costs more, and how much is the model's decision
rather than a figure we can quote. Three framings of one fact, none of them next
to the price badge the reader is actually weighing.

The fact now sits on the expensive card itself, opening with a clause that is
identical across all three. These tests pin that shape: the clause is on the
cards, and it is not also in a paragraph beneath them.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_EN = json.loads((_ROOT / "src/i18n/locales/en.json").read_text("utf-8"))
_HTML = (_ROOT / "index.html").read_text("utf-8")

# The shared opening clause. Deliberately a fragment rather than a whole
# sentence: each card ends it with its own evidence (a measured share for
# DeepSeek and OpenAI, "not a ceiling" for Anthropic).
CLAUSE = "cannot say how much before the run"

DEAR_CARDS = (
    "adv.deepseekThinking.card.high.meta",
    "adv.openaiReasoning.card.high.meta",
    "adv.anthropicThinking.card.on.meta",
)


def _inline_section(section_id: str) -> str:
    i = _HTML.index(f'id="{section_id}"')
    return _HTML[i:_HTML.index("</section>", i)]


def test_every_dear_card_opens_with_the_same_clause() -> None:
    for key in DEAR_CARDS:
        assert CLAUSE in _EN[key], (
            f"{key} no longer carries the shared cost warning — a user who "
            f"switches provider then reads a different promise about the same "
            f"mechanism."
        )


def test_the_dear_cards_still_end_with_their_own_evidence() -> None:
    """Uniform wording is not uniform content: what each provider can actually
    show differs, and flattening that would be a lie about what we measured."""
    assert "76%" in _EN["adv.deepseekThinking.card.high.meta"]
    assert "42%" in _EN["adv.openaiReasoning.card.high.meta"]
    # Anthropic has no share to quote — the model may decline to think at all
    # (Sonnet 5 did, on the measured paragraph), so the honest tail is that the
    # badge is a suggestion.
    assert "not a ceiling" in _EN["adv.anthropicThinking.card.on.meta"]


def test_deepseek_max_says_it_costs_more_than_high() -> None:
    """Max is the one card whose warning cannot be measured: no whole-book run
    exists for it, and the estimate quotes it at High's rate. Say that."""
    meta = _EN["adv.deepseekThinking.card.max.meta"]
    assert "than High" in meta
    assert "not measured" in meta
    assert "prices it as High" in meta


def test_no_inline_section_repeats_the_warning_underneath() -> None:
    """A hint paragraph under a control that already says it is the duplication
    this replaced. The one surviving `sub-hint` inline is DeepSeek's temperature
    note, which explains why a DIFFERENT control vanished (D-687)."""
    for section_id in ("deepseek-thinking-inline-section",
                       "anthropic-thinking-inline-section",
                       "openai-reasoning-inline-section"):
        section = _inline_section(section_id)
        hints = re.findall(r'<p class="sub-hint[^"]*"[^>]*data-i18n="([^"]+)"', section)
        assert hints in ([], ["adv.deepseekThinking.tempHiddenNote"]), (
            f"{section_id} grew a hint paragraph again: {hints}"
        )


def test_the_modal_twins_keep_a_hint_because_a_select_has_no_card() -> None:
    """Advanced options still renders DeepSeek and OpenAI as a <select>, which
    has nowhere to write the warning — so those two keys survive, in the same
    wording as the cards."""
    for key in ("adv.deepseekThinking.risk", "adv.openaiReasoning.note"):
        assert CLAUSE in _EN[key], key
    for el in ("deepseek-thinking-risk", "openai-reasoning-note"):
        assert f'id="{el}"' in _HTML, el
    # Anthropic never had a modal twin, so its paragraph had no second home and
    # is gone entirely rather than shortened.
    assert "adv.anthropicThinking.risk" not in _EN
    assert "adv.anthropicThinking.risk" not in _HTML
