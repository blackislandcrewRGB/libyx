"""The two fields the editor never showed, and the tabs that now hold them.

**E2.** `idiomatic_phrases` and `cultural_notes` are rendered into the translate
prompt (`translator._format_glossary`) and were editable nowhere. Measured over
one real 67-book library: idioms in 67/67 books (median 15), cultural notes in
62/67 (median 7) — 1 412 entries, 17 % of all glossary content. They are also
the ONLY two fields exempt from the occurrence render-filter
(`translator._FILTERABLE_FIELDS`), because their probe is not a verbatim string,
so what nobody could review was what most certainly reached the model.

**The tabs.** The load-bearing test here is
`test_tab_panels_are_hidden_not_detached`. `collectEditedGlossary` reads EVERY
matching input under `#glossary-edit-body`; a tab implemented by removing the
inactive panel would silently delete three quarters of the glossary on save.
D-279 hit this exact trap one size smaller — its rare-tail had to be a
`<details>` rather than a filter for the same reason.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    """The body of a top-level function in main.ts."""
    head = f"function {name}("
    assert head in MAIN, f"{name} not found"
    return MAIN.split(head, 1)[1].split("\n}\n", 1)[0]


# ─── the tab mechanism ──────────────────────────────────────────────────────

def test_tab_panels_are_hidden_not_detached():
    """The trap. Panels must be toggled with `hidden`; nothing in the tab
    switcher may remove or replace them."""
    body = _fn("selectGlossaryTab")
    assert ".hidden =" in body, "the tab switcher does not toggle `hidden`"
    for banned in (".remove()", "removeChild", "innerHTML", "replaceChildren"):
        assert banned not in body, \
            f"selectGlossaryTab uses {banned} — inactive entries would be " \
            f"dropped on save, because collectEditedGlossary reads the whole body"


def test_the_save_path_still_reads_the_whole_body():
    """The other half of the same invariant, asserted from the save side: the
    collectors must query `glossaryEditBody`, not the visible panel. A future
    'only collect what's on screen' optimisation is the same bug."""
    body = _fn("collectEditedGlossary")
    for sel in ("input[data-ge-name]", "tr[data-ge-term-row]",
                "[data-ge-idiom-section]", "[data-ge-cultural-section]"):
        assert f'glossaryEditBody.querySelector' in body and sel in body, \
            f"collector for {sel} does not read from glossaryEditBody"


def test_the_book_level_settings_are_not_inside_a_tab():
    """Formality and the naming policy govern the whole book — the policy
    reaches every name the lists never captured (D-249). Filed under one tab
    they would read as applying only there."""
    body = _fn("renderGlossaryEditor")
    assert "settingsRow.appendChild(formSec)" in body
    assert "settingsRow.appendChild(npSec)" in body
    # and they are collected by id, so a hidden tab could never strand them
    coll = _fn("collectEditedGlossary")
    assert 'getElementById("ge-formality")' in coll
    assert 'getElementById("ge-name-policy")' in coll


def test_the_two_name_headings_no_longer_collide():
    """E5: the policy select and the names list were both headed 'Names',
    rendered back to back."""
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert en["glossaryEdit.namePolicy.title"] != en["glossaryEdit.names.title"]


# ─── E2: the two fields ─────────────────────────────────────────────────────

def test_both_hidden_fields_are_now_rendered():
    body = _fn("renderGlossaryEditor")
    assert "renderIdiomSection(" in body
    assert "renderCulturalNotesSection(" in body


def test_both_are_collected_back():
    body = _fn("collectEditedGlossary")
    assert 'out["idiomatic_phrases"]' in body
    assert 'out["cultural_notes"]' in body


def test_every_required_model_field_is_written():
    """`IdiomaticPhrase.frequency`/`.context` and all three CulturalNote fields
    are REQUIRED strings. An omitted key fails Pydantic validation and the
    sidecar rejects the entire save — so a half-filled row has to send "",
    which is a valid str, rather than be left out."""
    from app.glossary import CulturalNote, IdiomaticPhrase

    body = _fn("collectEditedGlossary")
    required = {n for n, f in IdiomaticPhrase.model_fields.items() if f.is_required()}
    idiom_block = body.split("[data-ge-idiom-section]", 1)[1].split("out[", 1)[0]
    for f in required:
        assert f"{f}:" in idiom_block or f"{f}," in idiom_block, \
            f"the idiom collector omits required field {f!r}"

    required_cn = {n for n, f in CulturalNote.model_fields.items() if f.is_required()}
    cn_block = body.split("[data-ge-cultural-section]", 1)[1].split("out[", 1)[0]
    for f in required_cn:
        assert f"{f}:" in cn_block or f"{f}," in cn_block, \
            f"the cultural-note collector omits required field {f!r}"


def test_a_round_trip_through_the_real_schema_validates():
    """What the editor emits for a half-filled row must survive the same
    `Glossary.model_validate` the sidecar runs on save."""
    from app.glossary import Glossary

    Glossary.model_validate({
        "names": [], "terms": [],
        # a row where the user typed only the phrase
        "idiomatic_phrases": [{"phrase": "Green Hell",
                               "suggested_translation": "",
                               "frequency": "", "context": ""}],
        # a card where the user typed only the reference
        "cultural_notes": [{"reference": "Waldorf-Astoria 1924",
                            "category": "", "handling_advice": ""}],
    })


def test_the_frequency_control_offers_only_the_measured_values():
    """The extraction writes one of three words; a free-text field here would
    let a typo through as a value nothing downstream recognises."""
    body = _fn("renderIdiomSection")
    assert 'freqSel.setAttribute("data-ge-idiom", "frequency")' in body
    for v in ("frequent", "occasional", "rare"):
        assert f'["{v}"' in body, f"frequency option {v!r} missing"


def test_the_hidden_field_strings_exist():
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    used = set(re.findall(r't\("(glossaryEdit\.(?:idioms|cultural|tab)\.[a-zA-Z]+)"',
                          MAIN))
    assert len(used) >= 15, f"only {len(used)} new strings referenced"
    for k in sorted(used):
        assert k in en or f"{k}_other" in en, f"missing en.json key: {k}"


def test_the_prompt_really_does_carry_both_fields():
    """The premise of E2, asserted rather than assumed: if these did not reach
    the translation there would be nothing to fix."""
    from app.translator import _format_glossary

    out = _format_glossary({
        "names": [], "terms": [],
        "idiomatic_phrases": [{"phrase": "Green Hell",
                               "suggested_translation": "gröna helvetet",
                               "frequency": "rare", "context": "the jungle"}],
        "cultural_notes": [{"reference": "Waldorf-Astoria 1924",
                            "category": "historical",
                            "handling_advice": "keep the clinical tone"}],
    })
    assert "Green Hell" in out and "gröna helvetet" in out
    assert "Waldorf-Astoria 1924" in out and "keep the clinical tone" in out


def test_neither_field_is_filtered_by_occurrence():
    """Why they matter more than their count suggests: they are the only two
    fields exempt from the render-side floor, so whatever is listed reaches the
    prompt whether or not a verbatim probe can find it in the book."""
    from app.translator import _FILTERABLE_FIELDS

    assert "idiomatic_phrases" not in _FILTERABLE_FIELDS
    assert "cultural_notes" not in _FILTERABLE_FIELDS
