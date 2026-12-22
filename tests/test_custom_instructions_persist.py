"""Custom instructions survive a relaunch, and can be saved under names.

docs/CUSTOM_INSTRUCTIONS_PERSIST_INVESTIGATION.md. A user reported having to
paste a long personal translation prompt back in after every launch: the two
instruction boxes were the only Advanced settings held in the DOM alone.

What this file pins, none of which a screenshot shows:

1. Both boxes are written to storage on every keystroke and restored at boot.
2. Restoring the polish box re-derives the style preset, or an unedited preset
   would reach the model in the UI language instead of its tuned English.
3. Loading a saved set over text that exists nowhere else asks first.
4. A non-empty box shows in the pre-run recap, so a remembered prompt cannot
   ride along onto the next book unseen.
"""
from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))

KINDS = ("translate", "polish")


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


def test_both_boxes_have_their_own_storage_keys():
    for kind in KINDS:
        assert re.search(rf'{kind}:\s+"libyx\.customInstructions\.{kind}"', TS)
        assert re.search(rf'{kind}:\s+"libyx\.savedInstructions\.{kind}"', TS)


def test_the_box_is_saved_on_input_not_on_the_modal_save():
    wire = _fn_body("function wireSavedInstructions(")
    assert 'box.addEventListener("input", afterBoxChange)' in wire
    after = wire[wire.index("const afterBoxChange"):]
    assert "saveCustomInstructions(kind)" in after[:after.index("};")]
    # The modal's Save handler is not where persistence lives — a long prompt
    # lost to a closed window is the failure this feature removes.
    save = TS[TS.index('advancedSaveBtn.addEventListener("click"'):]
    save = save[:save.index("});")]
    assert "CustomInstructions" not in save


def test_restore_runs_at_boot_before_the_rows_are_wired():
    i_restore = TS.index("  restoreCustomInstructions();\n")
    i_presets = TS.index("  wirePresetControls();\n")
    assert i_presets < i_restore
    for kind in KINDS:
        assert i_restore < TS.index(f'  wireSavedInstructions("{kind}");\n')


def test_restored_text_is_clipped_to_the_textarea_limit():
    body = _fn_body("function restoreCustomInstructions(")
    assert "slice(0, CUSTOM_INSTRUCTIONS_MAX)" in body
    for kind in KINDS:
        tag = re.search(rf'<textarea id="{kind}-custom-instructions"[^>]*>', HTML, re.S).group(0)
        assert 'maxlength="2000"' in tag
    assert "const CUSTOM_INSTRUCTIONS_MAX = 2000;" in TS


def test_restoring_polish_rederives_the_style_preset():
    assert "syncPolishStyleFromBox();" in _fn_body("function restoreCustomInstructions(")
    sync = _fn_body("function syncPolishStyleFromBox(")
    assert "POLISH_STYLE_PRESETS" in sync and "setActivePolishStyle(" in sync
    # …and the same when a saved set is loaded into the polish box.
    wire = _fn_body("function wireSavedInstructions(")
    assert 'if (kind === "polish") syncPolishStyleFromBox();' in wire


def test_loading_over_unsaved_text_asks_first():
    wire = _fn_body("function wireSavedInstructions(")
    change = wire[wire.index('sel.addEventListener("change"'):]
    change = change[:change.index("afterBoxChange();")]
    assert "instructionsRecoverable(kind)" in change
    assert "tauriConfirm(" in change
    assert change.index("tauriConfirm(") < change.index("box.value = entry.text")


def test_saved_sets_are_shape_checked_and_capped():
    load = _fn_body("function loadSavedInstructions(")
    assert "Array.isArray" in load and 'typeof s.text === "string"' in load
    store = _fn_body("function storeSavedInstructions(")
    assert "MAX_SAVED_INSTRUCTIONS" in store


def test_recap_rows_show_a_non_empty_box():
    tr = _fn_body("function renderTranslateSummary(")
    assert "translateCustomInstructions.value.trim()" in tr
    assert 'customInstructionsSummaryValue("translate")' in tr
    po = _fn_body("function renderPolishSummary(")
    assert 'customInstructionsSummaryValue("polish")' in po
    # A box holding a style preset already has its Style row — not both.
    assert po.index('t("summary.style")') < po.index('customInstructionsSummaryValue("polish")')


def test_every_control_exists_for_both_boxes():
    for kind in KINDS:
        for part in ("select", "save-btn", "delete-btn", "name-row",
                     "name-input", "name-confirm", "name-cancel"):
            assert f'id="{kind}-instr-{part}"' in HTML, (kind, part)


def test_every_new_key_is_in_the_catalog():
    keys = set(re.findall(r't\("((?:adv\.instrSaved|summary\.customInstructions)[^"]*)"', TS))
    keys |= set(re.findall(r'data-i18n="(?:\[[a-z-]+\])?(adv\.instrSaved[^";]*)', HTML))
    assert keys, "no keys found — the pattern is stale"
    missing = sorted(k for k in keys if k not in EN)
    assert not missing, missing


# ── Carry-over notice (D-721) ───────────────────────────────────────────────
#
# A remembered prompt meets the next book. The recap row says so quietly; the
# notice says it at the Start button until the text is confirmed for the book
# now chosen.

def test_notice_sits_inside_the_sticky_start_row():
    # Above the row in page flow it is off screen whenever the reader is looking
    # at the (sticky) button it is about.
    for kind in KINDS:
        i = HTML.index(f'id="{kind}-instr-carryover"')
        row = HTML.rfind('<div class="start-row">', 0, i)
        assert row != -1
        assert "</div>" not in HTML[row:i], kind
        # No <div> inside it either: three older tests read the row up to its
        # first "</div>" (test_translate_commit_bar and two siblings).
        end = HTML.index("</aside>", i)
        assert "<div" not in HTML[i:end], kind


def test_notice_is_rendered_from_both_recaps():
    assert 'renderInstructionsCarryover("translate");' in _fn_body("function renderTranslateSummary(")
    assert 'renderInstructionsCarryover("polish");' in _fn_body("function renderPolishSummary(")
    # Before the early return: the notice must hide when the book goes away.
    tr = _fn_body("function renderTranslateSummary(")
    assert tr.index("renderInstructionsCarryover") < tr.index('state.kind !== "file-picked"')


def test_confirmation_is_per_book_and_survives_a_relaunch():
    need = _fn_body("function instructionsNeedConfirming(")
    assert "currentInstructionsBook(kind)" in need
    assert "LS_KEY_INSTRUCTIONS_CONFIRMED_FOR" in need
    conf = _fn_body("function confirmInstructionsForCurrentBook(")
    assert "localStorage.setItem(LS_KEY_INSTRUCTIONS_CONFIRMED_FOR[kind], book)" in conf
    # Typed with no book chosen: meant for the next one, in memory only.
    assert "INSTRUCTIONS_FOR_NEXT_BOOK" in conf
    assert "INSTRUCTIONS_FOR_NEXT_BOOK" not in conf[conf.index("if (!book) return;"):]


def test_acting_on_the_box_confirms_it():
    wire = _fn_body("function wireSavedInstructions(")
    after = wire[wire.index("const afterBoxChange"):]
    assert after.index("confirmInstructionsForCurrentBook(kind)") < after.index("};")


def test_turning_off_unsaved_text_asks_first():
    wire = _fn_body("function wireInstructionsCarryover(")
    off = wire[wire.index("off?.addEventListener"):]
    assert "instructionsRecoverable(kind)" in off
    assert off.index("tauriConfirm(") < off.index('box.value = ""')


def test_carryover_wiring_at_boot():
    for kind in KINDS:
        assert f'  wireInstructionsCarryover("{kind}");\n' in TS
    keys = set(re.findall(r't\("(adv\.instrCarry[^"]*)"', TS))
    keys |= set(re.findall(r'data-i18n="(adv\.instrCarry[^"]*)"', HTML))
    assert len(keys) >= 6
    assert not sorted(k for k in keys if k not in EN)
