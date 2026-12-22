"""The custom endpoint's model picker (D-694).

Seen in a real build with an aggregator configured as the endpoint:

  1. Hundreds of models in a native select, with no way to search.
  2. Picking a model in that select refreshed only the glossary label and the
     Start button — the header chip kept the previous built-in model's NAME and
     PRICE ("~$2.97" for an endpoint Libyx cannot price), "Your selection" kept
     the old model, and the temperature slider kept the old model's value.
  3. A custom id named like Gemini 3 took Gemini's own temperature bucket (1.0),
     the same name-based guess D-689 removed for thinking levers.

Parsed from source like the other frontend pins: the repo has no JS runner.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TS = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")
HTML = (ROOT / "index.html").read_text(encoding="utf-8")
EN = json.loads((ROOT / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _fn(name: str) -> str:
    start = TS.index(f"function {name}(")
    return TS[start:TS.index("\n}\n", start)]


# ── 1. search ───────────────────────────────────────────────────────────────

def test_both_pickers_have_a_search_field_before_their_list():
    for prefix in ("", "polish-"):
        field = HTML.index(f'id="{prefix}custom-model-filter"')
        select = HTML.index(f'id="{prefix}custom-model-select"')
        assert field < select, prefix
        tag = HTML[HTML.rindex("<input", 0, field):HTML.index("/>", field)]
        assert 'type="search"' in tag and " hidden" in tag, prefix


def test_the_list_is_rebuilt_from_the_matches_not_hidden():
    body = _fn("renderCustomPickerPanel")
    assert "custom-model-filter" in body
    assert "replaceChildren()" in body
    assert ".hidden = true" not in body.split("replaceChildren()")[1], \
        "options hidden instead of rebuilt — the macOS popup ignores hidden options"


def test_searching_never_drops_the_current_choice():
    body = _fn("renderCustomPickerPanel")
    assert "prevId" in body and "[prevId, ...shown]" in body


def test_typing_a_search_repaints_the_picker():
    wiring = TS[TS.index("const wirePicker ="):]
    wiring = wiring[:wiring.index("};")]
    assert "custom-model-filter" in wiring and "renderCustomPickerPanel(prefix)" in wiring


def test_the_search_strings_exist():
    for key in ("translate.model.customFilter", "translate.model.customFilterAria",
                "translate.model.customFilterNone"):
        assert EN[key], key


# ── 2. the whole screen follows the choice ──────────────────────────────────

def test_picking_a_custom_model_runs_the_full_model_change():
    call = re.search(r'wirePicker\("", \(\) => \{(.*?)\}\);', TS, re.S).group(1)
    assert "handleModelChange()" in call


def test_switching_to_custom_or_openrouter_runs_the_full_model_change():
    body = _fn("switchFamily")
    custom = body[body.index('if (family === "custom")'):]
    assert "handleModelChange();" in custom[:custom.index("}")]
    openrouter = body[body.index('family === "openrouter"'):]
    assert "handleModelChange();" in openrouter[:openrouter.index("}")]


def test_the_chip_prices_only_the_model_it_names():
    body = _fn("renderModelChoiceChip")
    assert "checked?.value === model" in body, \
        "the chip quotes whichever built-in card is checked, even for another model"


# ── 3. temperature on a custom endpoint ─────────────────────────────────────

def test_a_custom_id_never_takes_geminis_temperature_bucket():
    body = _fn("usesGeminiTemperature")
    assert body.index('startsWith("custom/")') < body.index("gemini-3")


def test_the_custom_temperature_note_is_shown_for_custom_models():
    assert 'id="translate-temperature-custom-note"' in HTML
    assert 'data-i18n="temperature.customNote"' in HTML
    assert "translate-temperature-custom-note" in _fn("syncTranslateTemperatureControl")
    assert EN["temperature.customNote"]
