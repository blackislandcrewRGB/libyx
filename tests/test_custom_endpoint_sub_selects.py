"""The user's own endpoint in the glossary + voice/style selects — the couplings.

A user reported (2026-07-30) that their custom endpoint was offered for
translation only, so the Voice & style pass forced them to add an official API
key they otherwise had no use for. The models are now listed in the secondary
selects too, which creates three couplings that nothing else would catch:

1. `renderCustomSubSelectOptions` falls back to `sel.value = ""` when a model
   disappears from the endpoint. A select in `CUSTOM_SUB_SELECT_IDS` without an
   `<option value="">` would silently keep a dead id selected instead.
2. Every send site must resolve that empty value, because the sidecar reads a
   missing `glossary_style_model` as `claude-opus-4-8` — the exact model a
   custom-endpoint user has no key for.
3. The Start gate must not demand an API key for `custom`, which is configured
   by address, not by key.

Parsed from source rather than asserted in a browser: these are cross-file
invariants, and the repo has no JS test runner (see test_glossary_default_parity).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MAIN_TS = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")
INDEX_HTML = (ROOT / "index.html").read_text(encoding="utf-8")
SIDECAR_PY = (ROOT / "cli" / "sidecar.py").read_text(encoding="utf-8")


def _custom_sub_select_ids() -> list[str]:
    m = re.search(r"const CUSTOM_SUB_SELECT_IDS = \[(.*?)\]", MAIN_TS, re.S)
    assert m, "CUSTOM_SUB_SELECT_IDS not found in src/main.ts"
    return re.findall(r'"([^"]+)"', m.group(1))


def _select_body(select_id: str) -> str:
    m = re.search(
        rf'<select id="{re.escape(select_id)}"[^>]*>(.*?)</select>',
        INDEX_HTML, re.S,
    )
    assert m, f"<select id={select_id}> not found in index.html"
    return m.group(1)


def test_the_id_list_parses() -> None:
    """Guards the regex: a rename must fail loudly here, not make every
    assertion below vacuous."""
    ids = _custom_sub_select_ids()
    assert len(ids) >= 4
    assert "glossary-style-model-select" in ids


@pytest.mark.parametrize("select_id", _custom_sub_select_ids())
def test_every_custom_capable_select_can_fall_back_to_inheriting(select_id) -> None:
    body = _select_body(select_id)
    assert re.search(r'<option value=""', body), (
        f"{select_id} is in CUSTOM_SUB_SELECT_IDS but has no <option value=\"\">. "
        "renderCustomSubSelectOptions assigns sel.value = \"\" when the selected "
        "custom model is no longer served; with no such option the browser keeps "
        "the dead id and the run fails at the first call."
    )


def test_the_style_select_still_defaults_to_a_strong_model() -> None:
    """The inherit option must not become the default. Pass 1b reads for
    stylistic nuance, and silently demoting everyone's voice analysis to
    whatever they translate with would be a quality regression nobody asked
    for — the option exists for the users who have no key for the group below."""
    body = _select_body("glossary-style-model-select")
    selected = re.findall(r'<option value="([^"]*)"[^>]*\bselected\b', body)
    assert selected == ["claude-opus-4-8"], (
        f"expected Opus 4.8 to stay the pre-selected default, got {selected}"
    )


def test_the_sidecar_fallback_this_guards_against_is_still_there() -> None:
    """The reason the frontend must resolve "" itself. If this fallback ever
    becomes 'inherit the translate model', the resolution below is free to go —
    but until then, sending nothing means Opus."""
    assert 'payload.get("glossary_style_model") or "claude-opus-4-8"' in SIDECAR_PY


def test_no_send_site_passes_a_raw_empty_style_model() -> None:
    """Each of the five start payloads must go through
    effectiveGlossaryStyleModel. `|| null` was the bug: it reached the sidecar
    as absent and became Opus 4.8.

    `collectAppState` is deliberately outside this rule and outside the regex
    (it reads `?.value`): a bug-report snapshot should show what the user
    selected, not what the app resolved it to.
    """
    offenders = re.findall(
        r"^.*(?:glossaryStyleModel|glossary_style_model)\s*[:=]\s*"
        r"(?:glossaryStyleModelSelect|previewVoiceModelEl)\.value\s*\|\|\s*null.*$",
        MAIN_TS, re.M,
    )
    assert offenders == [], (
        "these send an unresolved style model:\n  " + "\n  ".join(offenders)
    )
    assert MAIN_TS.count("effectiveGlossaryStyleModel(") >= 6, (
        "expected the helper's definition plus one call per start payload"
    )


def test_the_polish_picker_mirrors_the_translate_one() -> None:
    """D-258 clones the translate custom panel into the polish picker. The two
    are hand-mirrored: every id in the translate panel must have a `polish-`
    twin, or renderCustomPickerPanel's element lookup silently returns early and
    the panel stays blank with no error anywhere."""
    assert re.search(r'data-polish-family="custom"', INDEX_HTML), (
        "the polish picker has no custom panel"
    )
    assert re.search(
        r'<button class="family-tab"\s+data-polish-family="custom"', INDEX_HTML), (
        "the polish picker has no custom tab — the panel would be unreachable"
    )
    for element_id in ("ce-not-configured", "ce-configured", "ce-active-url",
                       "custom-model-select", "custom-model-input",
                       "ce-ack", "ce-ack-check"):
        assert f'id="polish-{element_id}"' in INDEX_HTML, (
            f'polish-{element_id} is missing. renderCustomPickerPanel("polish-") '
            f"returns early when any one of these is absent, so the panel would "
            f"render empty rather than fail."
        )


def test_polish_batch_stays_blocked_on_a_custom_endpoint() -> None:
    """Opening realtime polish must not open the batch door with it. Frontend
    is cosmetic here — jobs.py holds the gate — but a batch card the user can
    click leads to a job that fails after they commit."""
    m = re.search(r"function switchPolishFamily\(.*?\n\}", MAIN_TS, re.S)
    assert m, "switchPolishFamily not found"
    assert "applyPolishBatchAvailability(fam)" in m.group(0), (
        "switchPolishFamily no longer decides the polish batch card"
    )
    # The decision moved into one shared reason function (session 204) because a
    # third view — the quality-tier picker — had drifted and re-enabled batch
    # unconditionally. Assert the invariant where it now lives, rather than
    # pinning the old inline expression.
    reason = re.search(r"function batchBlockReasonFor\(.*?\n\}", MAIN_TS, re.S)
    assert reason, "batchBlockReasonFor not found"
    assert 'family === "custom"' in reason.group(0), (
        "a custom endpoint must still block batch"
    )


def test_the_polish_preview_button_is_not_gated_on_the_acknowledgement() -> None:
    """The warning says "polish one chapter first and compare it". Gating that
    button behind the warning would block the cheap way to answer the warning's
    own question — so the ack gates Start only."""
    m = re.search(r"function updatePolishStartBtnState\(.*?\n\}", MAIN_TS, re.S)
    assert m, "updatePolishStartBtnState not found"
    body = m.group(0)
    start = re.search(r"polishStartBtn\.disabled = ([^;]+);", body, re.S)
    preview = re.search(r"polishPreviewBtn\.disabled = ([^;]+);", body, re.S)
    assert start and preview, "could not read the two disabled expressions"
    assert "customNeedsAck" in start.group(1), "Start must require the acknowledgement"
    assert "customNeedsAck" not in preview.group(1), (
        "the one-chapter preview must NOT require it"
    )
    assert "customIsConfigured()" in body, (
        "polish Start still demands an API key for a custom endpoint"
    )


def test_start_is_not_gated_on_an_api_key_for_a_custom_endpoint() -> None:
    """A local server usually has no key at all; the ordinary key gate would
    disable Start forever. Mirrors what updateStartBtnState does for the
    primary model."""
    m = re.search(
        r"function missingSecondaryKeyProvider\(.*?\n\}", MAIN_TS, re.S)
    assert m, "missingSecondaryKeyProvider not found"
    body = m.group(0)
    assert 'p === "custom"' in body and "customIsConfigured()" in body, (
        "missingSecondaryKeyProvider still treats 'custom' as a keyed provider — "
        "picking your own endpoint for the glossary would disable Start."
    )


def test_the_empty_model_check_belongs_to_openrouter_only() -> None:
    """`polishModelSelectEl` holds the `__or_custom__` sentinel for the WHOLE
    OpenRouter family (switchPolishFamily), and switching families never clears
    it. So a gate that tests the sentinel alone fired in two wrong places: on a
    listed OpenRouter model, and — after visiting that tab — on the "Your own"
    tab, where it greyed out both Start and the one-chapter preview and told a
    custom-endpoint user to enter an OpenRouter model name.

    The condition must therefore name the family and require the dropdown to
    actually be on Custom…. `custom` has its own emptiness term, customNeedsModel.
    """
    m = re.search(r"function updatePolishStartBtnState\(.*?\n\}", MAIN_TS, re.S)
    assert m, "updatePolishStartBtnState not found"
    body = m.group(0)
    expr = re.search(r"const customEmpty = ([^;]+);", body, re.S)
    assert expr, "customEmpty not found"
    condition = expr.group(1)
    assert 'selectedPolishFamily === "openrouter"' in condition, (
        "customEmpty is not gated on the OpenRouter family — it will fire on the "
        "custom-endpoint tab, whose model lives in a different select"
    )
    assert 'orModelSelect?.value === "custom"' in condition, (
        "customEmpty does not require the OpenRouter dropdown to be on Custom…, "
        "so a listed OpenRouter model still reads as 'no model name'"
    )
    # And the term that legitimately covers an empty custom endpoint is still
    # the one gating both buttons.
    assert "customNeedsModel" in body


def test_switching_the_openrouter_dropdown_refreshes_the_start_gate() -> None:
    """The gate now reads #polish-or-model-select, so the select's own change
    handler has to recompute it — otherwise choosing Custom… leaves Start
    enabled until some unrelated event fires, and choosing a listed model leaves
    it disabled."""
    m = re.search(
        r"polishOrModelSelect\.addEventListener\(\"change\", \(\) => \{(.*?)\n  \}\)",
        MAIN_TS, re.S)
    assert m, "the polish OpenRouter select's change handler was not found"
    assert "updatePolishStartBtnState()" in m.group(1), (
        "the handler updates the estimate but not the Start gate"
    )
