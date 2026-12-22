"""The temperature controls exist only where they act (D-687).

Until D-687 the Translate temperature slider sat inside the Advanced modal and,
on a model that ignores temperature, stayed on screen greyed out with a sentence
under it. The rule now: a model that ignores the value gets no temperature
section at all, and the Translate one lives on the page itself, after the
glossary section, where people meet it.

`temperatureInert`'s branching is executed in test_deepseek_temperature_coupling;
this file pins the wiring around it — which is DOM-bound and too entangled to
execute, so it is asserted on source.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HTML = (REPO / "index.html").read_text("utf-8")
MAIN_TS = (REPO / "src/main.ts").read_text("utf-8")


def _function(name: str, indent: str = "") -> str:
    """A function's source, up to its closing brace at `indent` (nested
    functions inside the init block close at two spaces)."""
    body = MAIN_TS[MAIN_TS.index(f"function {name}("):]
    return body[: body.index(f"\n{indent}}}\n")]


def test_the_translate_section_lives_on_the_page_after_the_glossary():
    glossary_end = HTML.index("<!-- /form-section: Glossary, names & style -->")
    section = HTML.index('id="translate-temperature-section"')
    modal = HTML.index('<dialog id="advanced-translate-modal"')
    assert glossary_end < section < modal
    # Starts hidden: boot decides, so a reasoning model never flashes a slider.
    tag = HTML[HTML.rindex("<div", 0, section): HTML.index(">", section)]
    assert "hidden" in tag


def test_the_advanced_modal_no_longer_carries_a_temperature_slider():
    modal = HTML[HTML.index('<dialog id="advanced-translate-modal"'):]
    modal = modal[: modal.index("</dialog>")]
    assert "temperature-slider" not in modal
    opener = _function("openAdvancedModal", indent="  ")
    assert "temperatureSlider" not in opener
    save = MAIN_TS[MAIN_TS.index("advancedSaveBtn.addEventListener"):]
    assert "temperatureSlider" not in save[: save.index("});")]


def test_both_sections_are_hidden_not_greyed_while_inert():
    tsync = _function("syncTranslateTemperatureControl")
    assert "temperatureInert(model)" in tsync
    assert "translateTemperatureSection.hidden = hide" in tsync
    psync = _function("syncPolishTemperatureAvailability")
    assert "polishTemperatureSection.hidden = inert" in psync
    # The greyed state is gone everywhere it used to live.
    for leftover in ("temp-inert", "na-note", "slider.disabled"):
        assert leftover not in MAIN_TS, leftover
        assert leftover not in HTML, leftover


def test_every_event_that_flips_inertness_resyncs_the_section():
    """The model, DeepSeek's reasoning level (inline and in the modal), a
    preset, Simple mode's pins and boot can each change whether temperature
    acts. Missing one leaves a slider that does nothing, or no slider where one
    would act — and neither raises an error."""
    assert "syncTranslateTemperatureControl();" in _function("handleModelChange")
    inline = MAIN_TS[MAIN_TS.index('deepseekThinkingInlineSelect.addEventListener("change"'):]
    inline = inline[: inline.index("\n});\n")]
    assert "syncTranslateTemperatureControl();" in inline
    assert "syncPolishTemperatureAvailability();" in inline
    refresh = _function("refreshTemperatureForDeepseek", indent="  ")
    assert "syncTranslateTemperatureControl();" in refresh
    assert "syncPolishTemperatureAvailability();" in refresh
    close = _function("closeAdvancedModal", indent="  ")
    assert "refreshTemperatureForDeepseek();" in close, "Cancel must undo a pending level's effect"
    assert "syncTranslateTemperatureControl();" in _function("pinSimpleRunDefaultsImpl")
    assert MAIN_TS.count("syncTranslateTemperatureControl();") >= 6


def test_the_translate_slider_commits_on_input_into_the_models_bucket():
    handler = MAIN_TS[MAIN_TS.index('temperatureSlider.addEventListener("input"'):]
    handler = handler[: handler.index("\n  });\n")]
    assert "commitTranslateTemperature(saveModel, effectiveTemperature(v, saveModel))" in handler
    # The sync must not write the browser-clamped value back: the shared bucket
    # would be pulled down for every other provider by merely viewing it on Claude.
    assert "commitTranslateTemperature" not in _function("syncTranslateTemperatureControl")
