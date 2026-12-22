"""Step 6: the picker, the estimate and the two places the UI could lie.

`docs/EXTRACTION_FIELD_SELECTION_INVESTIGATION.md` §6 step 6. Steps 1–5 built an
engine nothing could reach; this is the surface, and a surface is where this
repo's defects live — D-294, D-304 and D-305 are all one control displaying a
rule the code does not run.

Three things are asserted here that a screenshot cannot show:

1. **The default writes no selection at all.** All three boxes ticked sends
   null, so an ordinary run leaves `collect_fields` absent on the glossary and
   every existing book keeps behaving exactly as it did. A picker that always
   sent its state would stamp a selection onto every book in the library.
2. **The estimate stops quoting a call that will not happen.** D-251 under-quoted
   the option priced per chapter by 2.6×; over-quoting a skipped call is the
   same defect facing the other way.
3. **The non-Latin language list is a sixth hand mirror**, which this repo has
   shipped as a silent defect three times. It is gated against Python here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TS = _ROOT / "src" / "main.ts"
_HTML = _ROOT / "index.html"
_EN = _ROOT / "src" / "i18n" / "locales" / "en.json"


def _ts() -> str:
    return _TS.read_text(encoding="utf-8")


# ── The mirror ───────────────────────────────────────────────────────────────

def test_the_non_latin_language_list_matches_the_pipeline():
    """A hand-mirrored language list is a defect this repo has shipped three
    times (`test_target_language_registry.py` exists because of it). The UI
    needs this set to know that the Names box means two different things —
    stored-but-never-sent on a Latin target, the transliteration channel
    otherwise — so the mirror is justified, and therefore has to be gated.
    """
    from app.glossary import _NON_LATIN_SCRIPT_LANGUAGES

    block = _ts().split("const NON_LATIN_TARGETS = new Set<string>([", 1)[1]
    block = block.split("]);", 1)[0]
    ts_set = set(re.findall(r'"([^"]+)"', block))
    assert ts_set == set(_NON_LATIN_SCRIPT_LANGUAGES), (
        "the UI's non-Latin list drifted from app.glossary's — "
        f"only in TS: {sorted(ts_set - set(_NON_LATIN_SCRIPT_LANGUAGES))}, "
        f"only in Python: {sorted(set(_NON_LATIN_SCRIPT_LANGUAGES) - ts_set)}"
    )


# ── The default ──────────────────────────────────────────────────────────────

def test_all_three_ticked_sends_null():
    """The whole no-migration property. Anything else stamps a selection onto
    every book that is translated from now on."""
    src = _ts()
    fn = src[src.index("function collectFieldsFromForm("):]
    fn = fn[:fn.index("\n}")]
    assert "if (names && terms && idioms) return null;" in fn, (
        "the default no longer sends null — every ordinary run would now write "
        "a collect_fields selection onto its glossary"
    )


def test_the_three_boxes_ship_ticked():
    """The markup default has to match the code default, or the first render
    disagrees with the first payload."""
    html = _HTML.read_text(encoding="utf-8")
    for box in ("collect-names", "collect-terms", "collect-idioms"):
        m = re.search(rf'<input type="checkbox" id="{box}"([^>]*)>', html)
        assert m, box
        assert "checked" in m.group(1), f"{box} does not ship ticked"


def test_name_renderings_rides_with_names():
    """Three boxes, four fields. `name_renderings` is derived from the name list
    and is the one field measured to change the translation (+12.2 pp), so a
    switch whose only use is turning it off alone can only do harm."""
    src = _ts()
    fn = src[src.index("function collectFieldsFromForm("):]
    fn = fn[:fn.index("\n}")]
    assert 'out.push("names", "name_renderings")' in fn
    assert 'id="collect-name-renderings"' not in _HTML.read_text(encoding="utf-8"), \
        "name_renderings got its own box — it cannot be honoured without names"


def test_the_picker_cannot_reach_collect_nothing():
    """Unticking everything is what the Auto-glossary toggle already does, and
    it would register a book whose glossary says it collects nothing — a state
    no later run can tell apart from a fresh one."""
    src = _ts()
    assert re.search(
        r"if \(!collectNamesBox\.checked && !collectTermsBox\.checked\s*\n"
        r"\s*&& !collectIdiomsBox\.checked\) \{\s*\n\s*box\.checked = true;", src), \
        "the last box can now be unticked"


# ── The estimate ─────────────────────────────────────────────────────────────

def test_the_estimate_is_told_whether_pass_1a_will_run():
    """Both call sites, not one. A price shown on the model cards and a price
    shown on the Start button that disagree is worse than either being wrong.

    Counted over the sites that CAN quote Pass 1a — the ones that hand the
    estimator a glossary model. The Collect view's book panel is a third caller
    and passes `null` there, so the pass is not in its quote at all and there is
    nothing for the gate to gate; asserting on the raw call count would have
    made this test a tripwire for any new surface that prices a translation.

    A site is an ARGUMENT ASSEMBLY, not necessarily a call: D-534 hoisted one
    site's arguments into a `const args = [...]` so the same list could be
    priced at both ends of the reasoning range without being written three
    times. Matching only on `estimateJobCostUsd(...)` text stopped seeing that
    site — and would have reported the surviving one as "correct", which is the
    failure mode this test is here to prevent.
    """
    src = _ts()
    # The definition matches the same pattern as a call, and filtering on the
    # word "function" does not exclude it — that keyword sits on the line
    # before. Anchor on the parameter list instead.
    calls = re.findall(r"estimateJobCostUsd\((?:[^()]|\([^()]*\))*\)", src)
    calls = [c for c in calls if "translateModel: string" not in c]
    # Hoisted argument lists count as sites, but only when they actually feed
    # the estimator — a bare array named `args` proves nothing on its own.
    hoisted = [
        m.group(0) for m in
        re.finditer(r"const (\w*[Aa]rgs) = \[(?:[^\[\]]|\[[^\]]*\])*\][^;]*;", src)
        if f"estimateJobCostUsd(...{m.group(1)}" in src[m.end():m.end() + 400]
    ]
    quoting = [c for c in calls + hoisted if "gFastModel" in c]
    assert len(quoting) == 2, \
        f"expected two glossary-quoting estimate sites, found {len(quoting)}"
    for c in quoting:
        assert "pass1aWillRun()" in c, (
            "an estimate call site still quotes Pass 1a unconditionally — it "
            "would offer a price for a call the run does not make"
        )


def test_pass1a_is_still_quoted_when_it_runs():
    """The guard must be a gate, not a deletion: the ordinary run still pays for
    Pass 1a and the estimate still has to say so."""
    src = _ts()
    fn = src[src.index("function pass1aWillRun("):]
    fn = fn[:fn.index("\n}")]
    assert "if (!sel) return true;" in fn, \
        "the default selection no longer reports Pass 1a as running"


def test_the_term_pass_price_survives_the_gate():
    """A terms-only run is paying for the term pass — that line must sit outside
    the Pass 1a branch, or the saving is reported as free."""
    src = _ts()
    body = src[src.index("const glossary = glossaryFastModel"):]
    body = body[:body.index("// Pass 1b (deep voice analysis)")]
    gate = body.index("pass1aWillRun")
    term = body.index("deepTermsEnabled")
    assert term > gate, "the term pass moved inside the Pass 1a gate"
    # The inner ternary must close before the term-pass line, and the term pass
    # must be ADDED to that result rather than being its else-branch —
    # otherwise a terms-only run is quoted as free.
    assert ": 0)" in body[gate:term], \
        "the Pass 1a branch does not close before the term pass line"
    assert "+ (deepTermsEnabled" in body, \
        "the term pass is no longer added alongside Pass 1a"


# ── The copy ─────────────────────────────────────────────────────────────────

def test_the_notes_exist_and_say_different_things_per_script():
    """The same box, two consequences. One note for both would be the shape
    D-305 fixed: a surface answering a question it did not ask."""
    en = json.loads(_EN.read_text(encoding="utf-8"))
    latin = en["glossary.collect.note.namesOffLatin"]
    non_latin = en["glossary.collect.note.namesOffNonLatin"]
    assert latin != non_latin
    assert "costs you nothing" in latin
    assert "real loss" in non_latin
    # The Latin note must not be reassuring about the wrong thing: it has to say
    # that sense-bearing proper nouns survive, or a user reads "names skipped"
    # as "The Black Swan is gone".
    assert "Black Swan" in latin


def test_the_editor_distinguishes_off_from_empty():
    """An empty Names tab has two causes and they are not the same fact. Without
    this the likely reading is that the extraction failed, and the user pays for
    a re-run to fix a setting they chose."""
    src = _ts()
    assert 'g["collect_fields"]' in src and "glossaryEdit.names.notCollected" in src
    en = json.loads(_EN.read_text(encoding="utf-8"))
    note = en["glossaryEdit.names.notCollected"]
    assert "did not fail" in note
    assert "by hand" in note, \
        "the note should say the user can still type entries — they are sent"
