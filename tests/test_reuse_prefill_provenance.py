"""Continue must not tick Auto-glossary for a glossary that has no Pass 1a.

Reported from a real book (*We Can Make You*, session 216). The user ran the
review pause with Auto-glossary OFF and Voice & style ON, saw an empty names and
terms list in the editor — correctly, the voice pass cannot produce them — then
went to the Library and pressed **Continue**.

`applyGlossaryReusePrefill` ticked Auto-glossary because `glossary.json` existed.
The translate job therefore went out with `glossary_mode="auto"` (the job row
still says so), the idempotency rule saw a glossary with no `extracted_by["names"]`
and did what a ticked box means — a names & terms extraction, 91 names and 92
terms, billed. On the remembered extraction model, which was `claude-sonnet-4-6`
while the translation itself ran on `mistral/mistral-large-latest`: an unrequested
pass, on an unrequested provider, inside a job the user had configured to do
neither.

The engine was not at fault. `_upgrade_glossary_names` is gated on provenance
exactly as D-283 requires, and the voice-only pass had correctly refused to stamp
`extracted_by["names"]` — which is the only reason the missing pass was visible at
all. The caller lied to it.

The information needed was already in the same payload and already used one line
below for the voice half (`voice_style` → deepAnalysisToggle). Only the names half
tested file existence.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN_TS = REPO / "src" / "main.ts"
LIB_RS = REPO / "src-tauri" / "src" / "lib.rs"
SIDECAR_PY = REPO / "cli" / "sidecar.py"


def _prefill() -> str:
    src = MAIN_TS.read_text(encoding="utf-8")
    return src.split("async function applyGlossaryReusePrefill(", 1)[1] \
              .split("\n}", 1)[0]


# ── the tick ────────────────────────────────────────────────────────────────

def test_auto_glossary_is_ticked_from_provenance_not_file_existence():
    body = _prefill()
    assert "glossaryToggle.checked = d.glossary.extract_model != null" in body, \
        "the reuse prefill no longer ticks Auto-glossary from provenance"
    assert "glossaryToggle.checked = true" not in body, \
        "an unconditional tick is back — a voice-only glossary would bill a Pass 1a"


def test_both_halves_use_their_own_marker():
    """The voice half was always right; the names half is now its mirror. Pinned
    together so a future edit cannot quietly re-couple them."""
    body = _prefill()
    assert "d.glossary.extract_model" in body
    assert "d.glossary.voice_style" in body


def test_the_marker_the_frontend_reads_is_the_one_the_engine_reads():
    """`extract_model` and `needs_names` must key off the same field, or the UI
    can promise a state the engine disagrees with."""
    rust = LIB_RS.read_text(encoding="utf-8")
    assert re.search(
        r'extract_model:\s*eb_str\("names"\)\.or_else\(\|\|\s*eb_str\("terms"\)\)', rust), \
        "GlossaryInfo.extract_model no longer derives from extracted_by names/terms"
    # The engine half, asserted behaviourally against the rule's owner. Both
    # sides must key off `extracted_by["names"]`: the Rust reader falls back to
    # "terms", so a glossary carrying only terms makes the UI tick Auto-glossary
    # while the engine still considers the names extraction outstanding — which
    # is the exact pair that would bill a user for a pass they declined.
    from app.glossary import glossary_work_owed

    names_done = {"extracted_by": {"names": "fast", "terms": "fast"}}
    terms_only = {"extracted_by": {"terms": "fast"}}
    assert glossary_work_owed(
        names_done, run_fast_pass=True, run_style_pass=False)[0] is False, \
        "the engine stopped keying on extracted_by['names'] — re-check what " \
        "the reuse prefill promises"
    assert glossary_work_owed(
        terms_only, run_fast_pass=True, run_style_pass=False)[0] is True, \
        "a terms-only glossary no longer reads as owing Pass 1a — the reuse " \
        "prefill ticks Auto-glossary from `terms`, so these two must disagree " \
        "here or the user is billed for a pass they did not ask for"


def test_setting_glossary_off_no_longer_clears_the_voice_toggle():
    """The premise the fix depends on: with Auto-glossary unticked for a
    voice-only glossary, the voice toggle must survive."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("function setPolishControlsEnabled(", 1)[1].split("\n}\n", 1)[0]
    assert "deepAnalysisToggle.disabled = false;" in body
    assert "deepAnalysisToggle.checked = false" not in body, \
        "the glossary cascade clears the voice toggle again — D-281 undone"


# ── the lock the fix would otherwise have turned into a dead control ────────

def test_the_reuse_lock_locks_only_what_is_settled():
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("function applyReuseGlossaryLock(", 1)[1].split("\n}", 1)[0]
    assert "const settled = glossaryToggle.checked" in body, \
        "the lock no longer keys off what the stored glossary actually has"
    assert "glossaryToggle.disabled          = settled" in body or \
           re.search(r"glossaryToggle\.disabled\s*=\s*settled", body), body
    assert re.search(r"glossaryFastModelSelect\.disabled\s*=\s*settled", body), \
        "the extraction model stays locked while the toggle opens — the model " \
        "would then be chosen invisibly (D-284)"


def test_neither_lock_site_hand_rolls_it():
    """Two sites lock these controls; a third copy is the next one to drift.
    This codebase has shipped that bug four times (D-272)."""
    src = MAIN_TS.read_text(encoding="utf-8")
    # ASSIGNMENTS, not mentions. The bare-name count also matched a READ —
    # `refreshCollectFields` asks whether the toggle is settable before enabling
    # the extraction-field picker — and a read cannot drift the lock. Counting
    # the thing the docstring actually describes keeps the guard and drops the
    # false positive.
    assert len(re.findall(r"glossaryToggle\.disabled\s*=", src)) == 2, \
        "an extra glossaryToggle.disabled assignment appeared outside the helper"
    # One declaration + two call sites. `count` on the bare name would also
    # match `function applyReuseGlossaryLock(): void`, so anchor the calls.
    assert len(re.findall(r"^\s+applyReuseGlossaryLock\(\);", src, re.M)) == 2, \
        "expected exactly the two lock sites to call the shared helper"
