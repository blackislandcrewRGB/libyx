"""Named run presets (docs/UX_REPORT_TRIAGE_INVESTIGATION.md, Ö4).

The report asked for presets AND a "last used" marker. Half of that was already
built and had been for a long time: every setting a preset holds already
persists to its own localStorage key, and the boot sequence plays them back, so
a returning user lands on their previous setup. The app had exactly one
remembered configuration. This feature adds named ones.

Two properties carry the whole design and neither is visible in a screenshot:

1. A preset describes HOW you translate, never WHICH BOOK. Source language is
   detected from the file, the chapter selection is that book's, and a series
   carry-over names another book — restoring any of them onto the next EPUB
   would be wrong in a way the user could not see. This file fails if one of
   them is ever added to the snapshot.
2. A preset is applied by replaying the boot restore path, not by a second
   assignment path. Each setting's restore function knows its own quirks ("" is
   a real name policy but null is not; an all-three collect selection is stored
   as absent; a model id that no longer ships must leave the default standing).
   A hand-rolled apply would be a copy of all that, and copies drift.
"""
from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _fn_body(sig: str) -> str:
    i = TS.index(sig)
    depth = 0
    started = False
    for k in range(i, len(TS)):
        if TS[k] == "{":
            depth += 1
            started = True
        elif TS[k] == "}":
            depth -= 1
            if started and depth == 0:
                return TS[i:k + 1]
    raise AssertionError(f"unterminated function: {sig}")


def _interface_body(name: str) -> str:
    i = TS.index(f"interface {name} {{")
    return TS[i:TS.index("}", i)]


# ── The line that must not move: how, not which book ────────────────────────

# Every one of these is a fact about ONE EPUB. A preset outlives the book it was
# saved from, so carrying any of them forward silently mis-configures the next
# run — and the user has no way to see that it happened.
_BOOK_SPECIFIC = [
    "sourceLang",          # detected from the file, never a preference
    "selectedSeriesSeed",  # names another book's glossary
    "epub_id",
    "epubId",
    "lastAssessReport",    # the chapter selection lives here
    "pendingReuseEpubId",
    "chapterSelection",
]


def test_a_preset_holds_nothing_book_specific() -> None:
    body = _fn_body("function capturePreset(")
    for token in _BOOK_SPECIFIC:
        assert token not in body, (
            f"capturePreset() reads {token!r}, which describes one book rather "
            "than how the user translates. A preset outlives its book, so this "
            "would silently mis-configure the next run."
        )
    fields = _interface_body("PresetSettings")
    for token in _BOOK_SPECIFIC:
        assert token not in fields, f"PresetSettings declares {token!r}"


def test_a_preset_holds_no_credentials() -> None:
    """Keys live in api_keys.json behind the Rust keychain module and must never
    reach localStorage, which is what a preset is stored in."""
    body = _fn_body("function capturePreset(")
    for token in ("apiKey", "api_key", "keyStatuses", "customApiKey"):
        assert token not in body, f"capturePreset() reads {token!r}"


def test_target_language_is_in_but_source_is_not() -> None:
    """The pair that makes the rule concrete: the target is a preference, the
    source is a property of the file on the desk."""
    fields = _interface_body("PresetSettings")
    assert "targetLanguage" in fields
    assert "sourceLanguage" not in fields and "sourceLang" not in fields


# ── Applied through the boot path, not a second one ─────────────────────────

def test_apply_replays_the_boot_restore_sequence() -> None:
    body = _fn_body("function applyPreset(")
    for fn in ("restoreTargetLanguage()", "restoreLastRunSettings()",
               "updateLangSummary()", "renderGlossarySummary()"):
        assert fn in body, (
            f"applyPreset() no longer calls {fn} — it is assigning settings by "
            "its own path, which duplicates the quirks each restore function "
            "owns and will drift from them"
        )


def test_apply_writes_the_keys_the_app_already_reads() -> None:
    """Writing storage then restoring is what makes the replay possible; setting
    the DOM directly would leave storage disagreeing with the screen."""
    body = _fn_body("function applyPreset(")
    for key in ("LS_KEY_TARGET_LANGUAGE", "LS_KEY_TRANSLATE_MODEL",
                "LS_KEY_GLOSSARY_ON", "LS_KEY_DEEP_ANALYSIS",
                "LS_KEY_GLOSSARY_FAST_MODEL", "LS_KEY_GLOSSARY_STYLE_MODEL",
                "LS_KEY_NAME_POLICY", "LS_KEY_COLLECT_FIELDS"):
        assert key in body, f"applyPreset() does not write {key}"


def test_apply_narrows_values_through_the_real_validators() -> None:
    """Presets are user-editable storage. An unrecognised reasoning level must
    resolve to the default, never be handed to the backend as-is."""
    body = _fn_body("function applyPreset(")
    assert "loadDeepseekThinkingFrom(" in body, (
        "the DeepSeek level from a preset is not narrowed — a hand-edited value "
        "would reach a paid call"
    )
    assert "loadOpenaiReasoningFrom(" in body
    assert "chapterConcurrencyFrom(" in body


def test_speed_is_applied_last_and_can_downgrade_itself() -> None:
    """applyMode refuses batch when the restored model cannot batch, so a preset
    saved on Claude and applied on DeepSeek lands on something runnable rather
    than on a dead radio. That only works if the model is restored first."""
    body = _fn_body("function applyPreset(")
    assert body.index("restoreLastRunSettings()") < body.index("applyMode("), (
        "speed is applied before the model, so applyMode cannot see whether the "
        "preset's provider supports batch"
    )


def test_apply_refreshes_the_money_surfaces() -> None:
    """A preset can change the model, the passes and the speed — every input to
    the estimate. Leaving the old figure on screen would quote the wrong run."""
    body = _fn_body("function applyPreset(")
    assert "updateTimeEstimate()" in body and "updateStartBtnState()" in body


# ── The row itself ──────────────────────────────────────────────────────────

def test_the_save_button_is_reachable_with_no_presets_yet() -> None:
    """The bootstrap: hiding the whole row until a preset exists would leave no
    way to make the first one. Only the DROPDOWN hides."""
    body = _fn_body("function renderPresetControls(")
    assert "sel.hidden = presets.length === 0" in body
    assert not re.search(r"row\.hidden\s*=\s*presets\.length === 0", body), (
        "the preset row hides itself when empty, so the Save button — the only "
        "way to create the first preset — is unreachable"
    )
    assert 'id="preset-save-btn"' in HTML
    assert 'id="preset-save-btn" class="btn-link" type="button"' in HTML or \
        "preset-save-btn" in HTML


def test_saving_over_a_name_overwrites_in_place() -> None:
    """Re-saving a setup must keep its position, not add a near-duplicate."""
    body = _fn_body("function wirePresetControls(")
    assert "findIndex(p => p.name === name)" in body
    assert "presets[at] = entry" in body


def test_presets_are_capped_and_shape_checked() -> None:
    save = _fn_body("function savePresets(")
    assert "MAX_PRESETS" in save, "a stuck save loop could grow the entry forever"
    load = _fn_body("function loadPresets(")
    assert 'typeof p.name === "string"' in load, (
        "presets are read back without a shape check — this is user-editable "
        "storage and a half-valid entry becomes a paid run"
    )


def test_delete_confirms_and_says_what_survives() -> None:
    body = _fn_body("function wirePresetControls(")
    assert "tauriConfirm(" in body, "a saved setup is deleted without confirmation"
    msg = EN["preset.delete.message"]
    assert "not affected" in msg, (
        "the delete prompt does not say that books and translations survive — "
        "the one thing a user would fear when deleting something named"
    )


def test_every_preset_string_exists() -> None:
    for key in ("preset.select.aria", "preset.placeholder", "preset.save",
                "preset.delete", "preset.name.placeholder", "preset.name.aria",
                "preset.delete.title", "preset.delete.message"):
        assert key in EN, f"{key} is missing from en.json"
    # Reused rather than re-coined — the naming row's two buttons are ordinary
    # Save/Cancel and already exist in 42 languages.
    assert 'data-i18n="common.save"' in HTML and 'data-i18n="common.cancel"' in HTML
