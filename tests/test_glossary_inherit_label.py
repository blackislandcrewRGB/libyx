"""The extraction select's inherit row names the model it resolves to.

The row used to read "(automatic — a fast model from your provider)", which
named nothing. Which model actually reads the user's book depends on the
translate model, so the one fact the row existed to carry was the one fact it
withheld. It now renders the resolved model's name, recomputed on every path
that can move the translate model.

Three failures are pinned here. **None of them raises**, which is why they are
tests and not types:

1. **translateDOM() clobbers it.** `data-i18n` writes `textContent`. Leave the
   attribute on the option and the boot-time pass overwrites the computed label
   with a static string — in English, on every language, forever.

2. **A path that moves the model without refreshing.** The label goes stale and
   confidently names the wrong model. Switching to a custom endpoint is the
   sharp one: the label would keep naming a cloud model the user may have no key
   for, on the one family whose glossary runs on their own server.

3. **Label and resolution drift.** The row must name what
   `effectiveGlossaryFastModel()` returns, not a second copy of the same rule —
   that is the shape `test_glossary_default_parity.py` already guards between
   the estimate and the run.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX_HTML = (REPO / "index.html").read_text(encoding="utf-8")

# Every select whose empty option is owned by refreshGlossaryInheritLabel.
INHERIT_SELECTS = ["glossary-fast-model-select", "preview-glossary-model"]


def _empty_option_of(select_id: str) -> str:
    """The `<option value="">` markup inside the named select."""
    block = re.search(
        rf'<select id="{select_id}".*?</select>', INDEX_HTML, re.S)
    assert block, f"select #{select_id} not found in index.html"
    opt = re.search(r'<option value=""[^>]*>', block.group(0))
    assert opt, f"#{select_id} has no empty (inherit) option"
    return opt.group(0)


# ─── 1. the attribute that would overwrite the computed text ────────────────

@pytest.mark.parametrize("select_id", INHERIT_SELECTS)
def test_the_inherit_option_carries_no_data_i18n(select_id):
    """`translateDOM()` writes textContent for every `[data-i18n]` under the
    root, at boot and on a language switch. An inherit option that kept the
    attribute would have its computed label replaced by a static string — and
    the failure is invisible, because the static string is plausible."""
    opt = _empty_option_of(select_id)
    assert "data-i18n" not in opt, (
        f"#{select_id}'s inherit option carries data-i18n — translateDOM() will "
        f"overwrite refreshGlossaryInheritLabel()'s text: {opt}")


def test_the_dead_key_is_gone_from_en_json():
    """The old static label. Left in the catalog it reads as the live string and
    the next person edits it expecting the UI to change."""
    en = (REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8")
    assert "glossary.autoFastModel" not in en, \
        "glossary.autoFastModel is no longer rendered anywhere — remove it"


def test_both_inherit_selects_are_refreshed_together():
    """Two surfaces, one function. The preview resolves from its OWN translate
    select, so a refresh that covered only the main one would leave the preview
    naming the main model — and the preview is the flow that PROMOTES its
    glossary to the book's permanent one (H12)."""
    fn = re.search(r"function refreshGlossaryInheritLabel\(\).*?\n}\n",
                   MAIN_TS, re.S)
    assert fn, "refreshGlossaryInheritLabel not found"
    body = fn.group(0)
    assert "glossaryFastModelSelect" in body
    assert "previewGlossaryModelEl" in body
    assert "previewTranslateModelEl" in body, \
        "the preview row must resolve from the preview's own translate select"


# ─── 2. every path that can move the effective translate model ──────────────

@pytest.mark.parametrize("fn_name, why", [
    ("handleModelChange",
     "the model select, the radio cards and the OpenRouter select all land here"),
    ("switchFamily",
     "a provider tab switch changes the effective model — custom most of all"),
])
def test_the_model_change_paths_refresh_the_label(fn_name, why):
    fn = re.search(rf"function {fn_name}\(.*?\n}}\n", MAIN_TS, re.S)
    assert fn, f"{fn_name} not found"
    assert "refreshGlossaryInheritLabel()" in fn.group(0), \
        f"{fn_name} does not refresh the inherit label — {why}"


def test_switch_family_has_no_early_return_that_skips_the_tail():
    """switchFamily used to return early for custom and for OpenRouter, before
    the shared tail. Both branches change the effective translate model, and
    custom is the branch whose inherit label differs from every other."""
    fn = re.search(r"function switchFamily\(.*?\n}\n", MAIN_TS, re.S)
    assert fn, "switchFamily not found"
    assert "return;" not in fn.group(0), (
        "switchFamily has an early return again — the refresh in its tail is "
        "skipped on that path")


def test_the_custom_model_picker_refreshes_the_label():
    """Typing a model name into the custom-endpoint field is the only path that
    moves the effective model without passing handleModelChange or
    switchFamily — and it is the path whose label says 'your endpoint'."""
    call = re.search(r'wirePicker\("",(.*?)\);', MAIN_TS, re.S)
    assert call, 'wirePicker("", ...) not found'
    assert "refreshGlossaryInheritLabel" in call.group(1), \
        "the translate custom picker does not refresh the inherit label"


def test_the_preview_translate_select_refreshes_the_label():
    """Matched on the listener's BODY rather than on a one-line handler.

    It was pinned as the exact string
    `addEventListener("change", refreshGlossaryInheritLabel)`, which fell the
    moment the select grew a second thing to do on change (it now also rewrites
    the preview screen's commit line, whose blocker depends on this very
    model). The invariant is that the refresh happens, not that it is the only
    statement in the handler.
    """
    m = re.search(
        r'previewTranslateModelEl\.addEventListener\("change",(.*?)\);\n',
        MAIN_TS, re.S)
    assert m, "the preview's translate select has no change listener"
    assert "refreshGlossaryInheritLabel" in m.group(1), \
        "the preview's translate select does not refresh the inherit label"


def test_boot_refreshes_after_the_saved_settings_are_restored():
    """Order matters: run before restoreLastRunSettings and a returning user
    reads a label for the HTML default rather than for their own model."""
    restore = MAIN_TS.index("restoreLastRunSettings();")
    refresh = MAIN_TS.index("refreshGlossaryInheritLabel();", restore)
    assert refresh > restore, \
        "boot refreshes the inherit label before the saved model is restored"


# ─── 3. the label must name what the resolution returns ─────────────────────

def test_the_label_reuses_the_resolution_rather_than_restating_it():
    """A second copy of the provider→model rule would drift from
    GLOSSARY_FALLBACK_MODEL silently, and the symptom is a row naming one model
    while the run bills another."""
    fn = re.search(r"function refreshGlossaryInheritLabel\(\).*?\n}\n",
                   MAIN_TS, re.S)
    assert fn, "refreshGlossaryInheritLabel not found"
    body = fn.group(0)
    assert "effectiveGlossaryFastModel(" in body, \
        "the label does not go through effectiveGlossaryFastModel()"
    assert "GLOSSARY_FALLBACK_MODEL" not in body, \
        "the label restates the provider→model map instead of resolving through it"


def test_a_custom_endpoint_gets_its_own_label():
    """The select has no Custom optgroup, by design: a glossary pass silently
    routed to a cloud provider is the D-246 hole. The inherit row is therefore
    the ONLY value a custom-endpoint user can pick, and it must say so rather
    than naming a cloud model they may have no key for."""
    fn = re.search(r"function refreshGlossaryInheritLabel\(\).*?\n}\n",
                   MAIN_TS, re.S)
    assert fn, "refreshGlossaryInheritLabel not found"
    body = fn.group(0)
    assert 'modelToProvider(primaryModel) === "custom"' in body, \
        "the label does not branch on a custom endpoint"
    assert "glossary.inheritCustom" in body


@pytest.mark.parametrize("key", ["glossary.inheritNamed",
                                 "glossary.inheritCustom",
                                 "glossary.inheritPending"])
def test_every_label_key_exists_in_en_json(key):
    """i18next falls back to English for a missing key, so a typo here renders
    the raw key id in the UI rather than raising."""
    import json
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert key in en, f"{key} is used in main.ts but missing from en.json"


def test_the_named_label_interpolates_the_model():
    """Without the placeholder the row is a constant again — the exact defect
    this replaced."""
    import json
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert "{{model}}" in en["glossary.inheritNamed"], \
        "glossary.inheritNamed does not interpolate the model name"
