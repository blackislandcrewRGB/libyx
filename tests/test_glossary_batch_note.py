"""Saying so, before the click, when Batch will not reach the glossary.

THE SHAPE OF THE PROBLEM

With Mistral or Gemini on either glossary model, the backend falls back to
realtime — and the price badge was already honest about it, because it simply
does not halve. But a number the user has nothing to compare against is not much
of a warning: $0.55 looks like the price whether or not it is the discounted
one. The only other signal was a hover title.

WHY NOT GREY THE BUTTON OUT

Because the run WORKS, and produces the same glossary at the same price it would
in Realtime. Disabling it would demand a trip through the Speed control to
change nothing — and Speed is not a glossary control: `applyMode` also hides the
whole Polish section and switches the translation's own mode and price. A user
who flips it to unlock this button and forgets to flip back pays full price for
the translation, which on a real book is several times what the whole glossary
costs. That trades a free surprise for an expensive one.

So: a suffix on the price, and a visible line. Unmissable without the detour.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN_TS = REPO / "src" / "main.ts"
INDEX = REPO / "index.html"
EN_JSON = REPO / "src" / "i18n" / "locales" / "en.json"


def _note_fn() -> str:
    return MAIN_TS.read_text(encoding="utf-8") \
        .split("function glossaryBatchFallbackNote(", 1)[1].split("\n}", 1)[0]


def test_the_button_is_not_disabled_by_this():
    """The one thing that must NOT happen. `buildGlossaryBtn.disabled` has two
    owners already (the row's blockers and "nothing to build"); this must not
    become a third."""
    src = MAIN_TS.read_text(encoding="utf-8")
    assert "buildGlossaryBtn.disabled = startBtn.disabled || nothingToBuild;" in src
    assert not re.search(r"buildGlossaryBtn\.disabled\s*=.*[Ff]allback", src), \
        "the fallback note must not gate the button — the run works either way"


def test_it_says_nothing_when_batch_was_never_asked_for():
    body = _note_fn()
    assert 'mode !== "batch"' in body


def test_it_says_nothing_when_there_is_no_pass_to_run():
    """The button is disabled then, and `start.blocker.nothingToBuild` owns the
    explanation. Two sentences for one state is how a screen starts nagging."""
    assert "!willBuildGlossary()" in _note_fn()


def test_it_says_nothing_when_the_queue_actually_applies():
    assert "glossaryBatchWillApply()" in _note_fn()


def test_both_glossary_models_are_checked_and_named():
    """Either model can be the offender, and the user fixes it in a different
    picker depending on which — so "your model" would leave them guessing."""
    body = _note_fn()
    assert "effectiveGlossaryFastModel()" in body
    assert "effectiveGlossaryStyleModel()" in body
    assert "providerDisplayName(" in body, "the note must name the provider"
    assert body.count("SCHEMA_BATCH_PROVIDERS.has(") == 2


def test_each_model_is_only_blamed_when_its_passes_run():
    """A voice-only run must not be blamed on an extraction model it never
    calls — the same guard `glossaryBatchWillApply` carries."""
    body = _note_fn()
    fast_at = body.index("effectiveGlossaryFastModel")
    style_at = body.index("effectiveGlossaryStyleModel")
    assert "glossaryToggle.checked" in body[:fast_at]
    assert "deepAnalysisToggle.checked" in body[:style_at]


def test_the_carry_over_gets_its_own_sentence():
    """A series seed also forces realtime, and the user fixes it by clearing the
    seed rather than by changing a model. Same trap, different control."""
    body = _note_fn()
    assert "selectedSeriesSeed() != null" in body
    assert "glossary.batchNote.seed" in body


def test_the_copy_says_the_WHOLE_chain_falls_back():
    """ONE unsupported model sends every stage to realtime — `submit_glossary_
    chain` checks all of them before the first submission and refuses if any is
    unintegrated. A user reading "Mistral can't be queued" would otherwise
    reasonably assume only the voice pass pays full price."""
    strings = json.loads(EN_JSON.read_text(encoding="utf-8"))
    note = strings["glossary.batchNote.provider"]
    assert "whole glossary" in note
    assert "full price" in note
    assert "{{providers}}" in note
    # And it must name the way out, or it is a complaint rather than a hint.
    # The list has to track `_SUPPORTED`, or it sends the user to a model that
    # is no better — or away from one that now works.
    for name in ("Claude", "OpenAI", "Gemini"):
        assert name in note

    seed = strings["glossary.batchNote.seed"]
    assert "whole glossary" in seed and "full price" in seed


def test_the_free_tier_note_is_its_own_sentence():
    """The fix is different from the provider one: not "pick another model" but
    "this key cannot queue at all". Naming a provider here would send the user
    to change a model that is perfectly capable on a paid key."""
    strings = json.loads(EN_JSON.read_text(encoding="utf-8"))
    note = strings["glossary.batchNote.googleFreeTier"]
    assert "whole glossary" in note
    assert "full price" in note
    assert "paid" in note.lower()
    # It must not carry the provider placeholder — that is the other sentence.
    assert "{{providers}}" not in note


def test_the_price_on_the_button_carries_the_same_answer():
    """A line under the row can be skimmed past; a suffix on the price cannot,
    and it is the price that is at stake. Both are written by ONE function, so
    they cannot disagree — a half-price figure beside a "runs in real time"
    line is exactly the drift this file has paid for before."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("function renderOptionCostBadges(", 1)[1].split("\n}\n", 1)[0]
    assert "const fallbackNote = glossaryBatchFallbackNote();" in body
    assert "actions.buildGlossary.cost.realtimeSuffix" in body
    assert 'getElementById("glossary-batch-note")' in body
    strings = json.loads(EN_JSON.read_text(encoding="utf-8"))
    assert strings["actions.buildGlossary.cost.realtimeSuffix"].strip()


def test_the_note_is_hidden_wherever_the_button_is():
    """Found by driving the real page rather than by reading it. The note is a
    SIBLING of the button, both in `.start-row` — which lives in
    translate-layout and is therefore shared with the idle screen. Its only
    writer is reached through `updateTimeEstimate`, which returns early unless a
    file is picked. So a note painted for one book survived the file being
    cleared, sitting beside a button that had gone."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("function applyReviewBeforeState(", 1)[1].split("\n}\n", 1)[0]
    assert "buildGlossaryBtn.hidden = !fresh;" in body
    assert 'getElementById("glossary-batch-note")' in body, \
        "the note outlives the button it belongs to"
    assert "!fresh" in body.split('getElementById("glossary-batch-note")', 1)[1]


def test_the_note_lives_in_the_row_it_talks_about():
    html = INDEX.read_text(encoding="utf-8")
    row = html.split('<div class="start-row">', 1)[1].split("</div>", 1)[0]
    assert 'id="glossary-batch-note"' in row
    assert 'id="glossary-batch-note" class="glossary-batch-note" hidden' in html, \
        "it must start hidden — an empty warning line on first paint is noise"
