"""The estimate's calibration constants must carry their own measurement.

E3 and E4 from bug-hunt part 9 (`docs/FRONTEND_ESTIMATES_REVIEW_INVESTIGATION.md`).

Both findings ended the same way: the constant is measurably wrong, and changing
it measurably makes the number the user reads worse, because a second error in
the other direction is currently cancelling it. That is an unstable state to
leave in a file — the next reader sees a constant the corpus refutes and fixes
it, which is the one thing the corpus says not to do.

So the measurement and the reason are pinned here together. This file asserts
nothing about whether a number is *right*; it asserts that the evidence for
leaving it alone has not quietly been deleted, and that the constants have not
been changed without that evidence being revisited.

If you are here because a test failed after you edited a constant: the failure
is the point. Re-run `scratchpad` measurements m10/m11 (translate) or m8/m9
(polish) from the report's §4 and update the note with what they say now.
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")


def _const(name: str) -> str:
    m = re.search(rf"^const {re.escape(name)}\s*=\s*([0-9_.]+);", MAIN_TS, re.M)
    assert m, f"{name} is no longer a top-level numeric constant"
    return m.group(1).replace("_", "")


def _note_above(name: str, chars: int = 4200) -> str:
    i = MAIN_TS.index(f"const {name}")
    return MAIN_TS[max(0, i - chars):i].lower()


# ── translate (E3) ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,value", [
    ("TOKENS_PER_CHAR", "0.33"),
    ("OUTPUT_EXPANSION", "1.284"),
    ("SYSTEM_PROMPT_TOKS", "2740"),
])
def test_translate_constants_are_unchanged(name: str, value: str) -> None:
    """Not because they are right — the corpus says two of the three are not —
    but because every alternative was measured against 42 real runs and none
    improved the quote. Changing one is a decision that needs its own
    measurement, and this test is where that decision surfaces."""
    assert _const(name) == value, (
        f"{name} changed. The note above it records a sweep over exactly this "
        f"constant; if the sweep's answer has changed, update the note in the "
        f"same commit."
    )


def test_the_translate_measurement_is_recorded() -> None:
    note = _note_above("TOKENS_PER_CHAR")
    assert "median 0.574" in note, "the measured input density is gone"
    assert "median 0.339" in note, "the measured output density is gone"
    assert "60 translate runs" in note, "the corpus size is gone"


def test_the_reason_not_to_recalibrate_is_recorded() -> None:
    """The measurement without the reason is an invitation to make exactly the
    change the reason forbids — which is how this file got its cancelling
    errors in the first place."""
    note = _note_above("TOKENS_PER_CHAR")
    assert "cancel" in note
    assert "per request" in note, (
        "the missing per-request term is the actual repair; without it named, "
        "the note reads as 'the constants are wrong' and nothing more"
    )
    assert "mederr" in note, "the sweep results are gone"


def test_the_system_prompt_size_measurement_is_recorded() -> None:
    """The one constant measured DIRECTLY rather than inferred — 33 recorded
    `translate_prompt.json` files — and therefore the one most likely to be
    'corrected' by someone who has read only half the note."""
    note = _note_above("TOKENS_PER_CHAR")
    assert "15 744" in note or "15744" in note
    assert "worse" in note


def test_gpt5_thinking_multiplier_question_stays_answered() -> None:
    """The map's comment carried "OpenAI o3/GPT-5.x stay unmeasured" for two
    months. Four runs now answer it — no entry warranted — and an answered
    question must not silently revert to an open one."""
    i = MAIN_TS.index("const THINKING_OUTPUT_MULT")
    note = MAIN_TS[max(0, i - 3000):i]
    assert "is now answered" in note, (
        "the note has reverted to leaving GPT-5.x open; it is measured (n=4)"
    )
    assert "gpt-5.6-terra" in note and "0.289" in note
    block = MAIN_TS[i:MAIN_TS.index("};", i)]
    ids = set(re.findall(r'"([^"]+)":', block))
    # Sonnet 5.6 and Helium (D-732) and Mistral Large 4 (D-737) joined on their
    # own measurements: none can stop thinking at its lowest level.
    assert ids == {"gemini/gemini-3.1-pro-preview", "claude-sonnet-5-6",
                   "gemini/gemini-helium", "mistral/mistral-large-latest"}, (
        f"thinking multipliers changed to {sorted(ids)} — the measurement says "
        f"no GPT-5.x or Gemini 2.5 entry is warranted"
    )


# ── polish (E4) ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,value", [
    ("POLISH_INPUT_TPC", "0.81"),
    ("POLISH_OUTPUT_TPC", "0.46"),
])
def test_polish_densities_are_unchanged(name: str, value: str) -> None:
    assert _const(name) == value, (
        f"{name} changed. 19 base-consistent polish runs put the real output "
        f"density at 0.303 and show that lowering it alone makes the totals "
        f"worse; if that has changed, update the note in the same commit."
    )


def test_the_polish_measurement_and_its_caveats_are_recorded() -> None:
    note = _note_above("POLISH_INPUT_TPC")
    assert "0 of 19 reach 0.46" in note
    assert "cancel" in note
    assert "estimate-vs-estimate" in note, (
        "the caveat that 8 of 9 Mistral polish costs contain a modelled cache "
        "is what stops the est/billed table being read as ground truth"
    )
