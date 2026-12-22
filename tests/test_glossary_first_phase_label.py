"""The first thing a glossary job says it is doing must be the pass it starts.

Between pressing Start and the sidecar's first event there is a gap — the EPUB
is copied, parsed and sampled — and on a long book that gap is most of the
visible wait. Both ends filled it with "Extracting names and terms…" for any run
that was not a bare registration, so a voice-only run announced a pass it was
never going to make, and a carry-over-only run did the same.

D-303 is why this stopped being a corner case: with Auto-glossary off by
default, "voice only" is an ordinary configuration rather than an unusual one.

The order is NOT the order the passes appear in the UI, and that is the part
worth pinning. With Auto-glossary off, `_run_glossary_as_phase` does the
carry-over first, so a seed outranks voice: announcing Pass 1b there would be a
second wrong label rather than a fix.

It outranks it for a different reason than it used to. The seed branch once
*returned* before the voice branch was reached, whatever the voice toggle said —
which was P8 in docs/POST_0_3_0_BUGHUNT_INVESTIGATION.md, a terminology-only
seed silently cancelling the pass the UI promised. Now it falls through and Pass
1b runs after the carry-over, reporting its own label when it gets there. Same
first label, live reason instead of a defect — and if the carry-over ever stops
going first, both copies of this order move with it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SIDECAR_PY = REPO / "cli" / "sidecar.py"
MAIN_TS = REPO / "src" / "main.ts"


def _handler_source() -> str:
    src = SIDECAR_PY.read_text(encoding="utf-8")
    return src.split("async def _handle_start_glossary", 1)[1] \
              .split("\nasync def ", 1)[0]


def test_the_sidecar_picks_the_first_phase_from_four_answers():
    body = _handler_source()
    assert "first_phase, first_label" in body, \
        "the first label is no longer chosen — it was a two-way guess before"
    for phase in ("glossary_fast", "glossary_series", "glossary_style",
                  "glossary_register"):
        assert f'"{phase}"' in body, f"{phase} is not among the first-label answers"
    assert 'phase=first_phase' in body and 'phase_label=first_label' in body, \
        "the chosen phase is not what gets reported"


def test_the_seed_outranks_voice_because_the_carry_over_runs_first():
    """`_run_glossary_as_phase` with `run_fast_pass=False` carries the seed over
    before it runs anything else, so that is the pass the label must name. A
    label announcing Pass 1b there would be wrong in a new way — and it would
    stand for the whole carry-over."""
    body = _handler_source()
    seed_at = body.index('"glossary_series"')
    voice_at = body.index('"glossary_style"')
    assert seed_at < voice_at, \
        "voice is announced ahead of the carry-over the phase actually runs"

    # And the claim that makes the order correct, asserted at its source: the
    # carry-over's own phase report comes before the voice pass is started.
    # NOT that the branch returns first — it no longer does (P8), and pinning
    # the return would have pinned the bug.
    phase = SIDECAR_PY.read_text(encoding="utf-8") \
        .split("async def _run_glossary_as_phase", 1)[1].split("\nasync def ", 1)[0]
    tail = phase.split("if not run_fast_pass:", 1)[1].split("\n    # ── Pass 1a", 1)[0]
    carry_over_at = tail.index('phase="glossary_series"')
    voice_call_at = tail.index("_upgrade_glossary_voice_style(")
    assert carry_over_at < voice_call_at, (
        "the voice pass now runs before the carry-over — the label order above "
        "is derived from the opposite and must be revisited"
    )


def test_the_frontend_mirrors_the_same_order():
    ts = MAIN_TS.read_text(encoding="utf-8")
    fn = re.search(r"function firstGlossaryPhaseLabel\(.*?\n}\n", ts, re.S)
    assert fn, "firstGlossaryPhaseLabel not found"
    body = fn.group(0)
    order = [m.group(1) for m in re.finditer(r't\("([^"]+)"\)', body)]
    assert order == [
        "glossary.extractingPhase",
        "phase.carryingOverGlossary",
        "phase.analyzingVoiceStyle",
        "phase.registeringBook",
    ], f"the frontend order drifted from the sidecar's: {order}"


def test_both_entry_points_use_it_rather_than_a_literal():
    """Two ways into a glossary pause — the full-translation review and the
    review-before-preview — and the second used a hardcoded extraction label in
    two separate render() calls."""
    ts = MAIN_TS.read_text(encoding="utf-8")
    for fn_name in ("async function runGlossaryForReview(",
                    "async function startPreviewGlossaryReview("):
        body = ts.split(fn_name, 1)[1].split("\n}\n", 1)[0]
        assert "firstGlossaryPhaseLabel(" in body, \
            f"{fn_name} no longer asks for the right first label"
        assert 't("glossary.extractingPhase")' not in body, \
            f"{fn_name} still hardcodes the extraction label somewhere"


def test_the_carry_over_phase_has_a_localized_label():
    """`glossary_series` had no PHASE_LABELS entry, so `resolvePhaseLabel` fell
    through to the sidecar's English `phase_label` — the one glossary phase that
    stayed English on all 42 interface languages."""
    ts = MAIN_TS.read_text(encoding="utf-8")
    table = ts.split("const PHASE_LABELS", 1)[1].split("\n};", 1)[0]
    assert "glossary_series:" in table, \
        "the carry-over phase is unlocalized again"
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert "phase.carryingOverGlossary" in en
