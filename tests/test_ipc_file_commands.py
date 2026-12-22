"""What the 96 Tauri commands will do for a script that is already in.

F1 was the way in; these were what it turned into. Each test below pins the
shape of one fix from docs/PUBLIC_REPO_PHASE1_INVESTIGATION.md §10 — read from
the source, because the behaviour itself needs a running app and a webview, and
a test that needs those is a test that does not run.

Source-shape tests earn their place only when the shape IS the property. Here it
is: "this command does not take a path from the caller" is a fact about the
signature, and the day someone adds the parameter back for convenience is the
day the hole reopens.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIB_RS = (REPO / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
MAIN_TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")


def _code(text: str) -> str:
    """The same text with whole-line comments dropped.

    Every one of these tests asks whether the code still does something. A
    fix's own comment naming the thing it removed would otherwise answer yes.
    """
    return "\n".join(
        line for line in text.splitlines()
        if not line.lstrip().startswith(("//", "#", "*", "/*")))


LIB_CODE = _code(LIB_RS)
MAIN_CODE = _code(MAIN_TS)


def _command(name: str) -> str:
    """The signature of one `#[tauri::command]`, up to its opening brace."""
    hit = re.search(rf"#\[tauri::command\][^\n]*\n(?:[^\n]*\n)?"
                    rf"(?:pub\s+)?(?:async\s+)?fn\s+{name}\s*\((.*?)\)\s*->",
                    LIB_RS, re.S)
    assert hit, f"no #[tauri::command] named {name}"
    return hit.group(1)


def _body(name: str) -> str:
    """A command's body: from its signature to the next top-level `}`."""
    start = LIB_RS.index(f"fn {name}(")
    end = LIB_RS.index("\n}\n", start)
    return LIB_RS[start:end]


# ── F2 / F4: the destination is not the caller's to choose ──────────────────

def test_the_arbitrary_copy_command_is_gone():
    """`copy_file_to(src, dst)` was a bare `std::fs::copy` with both ends
    supplied by the webview. Chained behind `read_picture_data_url` it read any
    file on disk, `api_keys.json` included."""
    assert "copy_file_to" not in LIB_CODE
    assert "copy_file_to" not in MAIN_CODE


@pytest.mark.parametrize("command", ["save_preview_copy", "save_bug_report"])
def test_the_save_commands_take_no_path(command):
    """They open the picker themselves. A path that never crosses the IPC
    boundary cannot be aimed."""
    signature = _command(command)
    for parameter in ("dst", "path", "dest", "out_path", "output_path", "target"):
        assert not re.search(rf"\b{parameter}\s*:", signature), (
            f"{command} takes a caller-supplied {parameter} again:\n{signature}")
    assert "blocking_save_file" in _body(command), (
        f"{command} no longer opens its own picker")


def test_save_preview_copy_will_only_copy_libyxs_own_output():
    """The source is still an argument — it has to be, the caller knows which
    preview it is offering — so it is confined instead."""
    assert "is_own_output(&source)" in _body("save_preview_copy")


@pytest.mark.parametrize("command", ["rebuild_epub", "export_bilingual"])
def test_the_other_write_commands_still_validate_their_destination(command):
    """These take a path and always did; `validate_output_path` is what makes
    that safe, with its deny-list for the app data dir. If the F2/F4 fix ever
    tempts someone to 'simplify' by dropping this, the write primitive is back
    — with an EPUB as its payload rather than arbitrary bytes, but back."""
    assert "validate_output_path" in _body(command)


# ── F2: a name is not evidence ─────────────────────────────────────────────

def test_a_picture_is_read_only_when_its_bytes_are_a_picture():
    body = _body("read_picture_data_url")
    assert "is_picture_name" in body, "the name check was the original guard"
    assert "looks_like_a_picture" in body, (
        "the content check is gone — rename a key file to .png and it reads again")


# ── F3: the saved key goes to the saved address ────────────────────────────

def test_the_stored_custom_key_is_gated_on_the_address():
    body = _body("test_custom_endpoint")
    assert "same_endpoint" in body, (
        "an empty api_key falls back to the stored one for ANY base_url again")
    assert "get_custom_endpoint" in body


# ── F5: the model's answer is untrusted going in, not just coming out ──────

def test_an_accepted_suggestion_is_sanitised():
    """The preview of the same string is `textContent` with tags stripped, and
    says in its own comment that the model's answer is untrusted. The Use
    button assigned it raw."""
    hit = re.search(r"row\.innerHTML\s*=\s*([A-Za-z0-9_(]+)", MAIN_TS)
    assert hit, "the Use button's assignment could not be found"
    assignments = re.findall(r"row\.innerHTML\s*=\s*suggestion\b", MAIN_TS)
    assert not assignments, "a raw model suggestion goes into the DOM again"
    assert "row.innerHTML = sanitizeHtmlFragment(suggestion)" in MAIN_TS


# ── F6: the bug report keeps the promise the UI makes ──────────────────────

def test_every_field_of_the_report_goes_through_the_key_redactor():
    """`redact_report` is paths + keys. The report used to call `redact_paths`
    directly, which is the half the Settings copy does NOT promise."""
    report = LIB_RS[LIB_RS.index("fn build_base_report("):]
    report = report[:report.index("\n}\n")]
    assert "redact_paths(" not in report, (
        "a report field is path-redacted but not key-redacted")
    assert report.count("redact_report(") >= 3


def test_the_redactor_searches_for_the_real_keys_not_only_for_key_shapes():
    """A custom endpoint's key can be any string its server accepts, so no
    pattern covers the set. The exact values are the only complete answer."""
    body = LIB_RS[LIB_RS.index("fn redact_secrets("):]
    body = body[:body.index("\n}\n")]
    assert "stored_secret_values()" in body
    assert 'replace(&key, "<API-KEY>")' in body


def test_the_key_values_never_leave_the_redactor():
    """`stored_secret_values` exists for one caller. Anything else that reaches
    for it is either a leak or needs its own argument."""
    users = [line for line in LIB_CODE.splitlines() if "stored_secret_values" in line]
    assert len(users) == 1, f"more than one caller now: {users}"
    keychain = (REPO / "src-tauri" / "src" / "keychain.rs").read_text(encoding="utf-8")
    assert "pub fn stored_secret_values" in keychain
