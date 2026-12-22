"""The bug report's key-status field must come from the key store.

Reported by accident, from a real 0.3.7 report: every provider read `false`
while the same report's log tail showed OpenAI authenticating and submitting
batches under that very key. The field was reading the Settings modal's own DOM,
which only exists once the modal has been painted — so any report from someone
who had not opened Settings claimed they had no keys at all.

Confidently false, about the first thing anyone checks when triaging. These pin
the source, and pin that "could not ask" stays distinguishable from "none set".
"""
from __future__ import annotations

import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
KEYCHAIN_RS = (REPO / "src-tauri/src/keychain.rs").read_text(encoding="utf-8")


def _fn_body(sig: str) -> str:
    i = MAIN_TS.index(sig)
    depth = 0
    started = False
    for k in range(i, len(MAIN_TS)):
        if MAIN_TS[k] == "{":
            depth += 1
            started = True
        elif MAIN_TS[k] == "}":
            depth -= 1
            if started and depth == 0:
                return MAIN_TS[i:k + 1]
    raise AssertionError(f"unterminated function: {sig}")


def _code_only(body: str) -> str:
    """Comments are prose and may quote the very selector being forbidden."""
    return "\n".join(l for l in body.splitlines()
                     if not l.lstrip().startswith("//"))


def test_the_report_asks_the_key_store_not_the_settings_modal():
    body = _fn_body("async function collectAppState(")
    assert 'invoke<KeyStatusesResult>("get_key_statuses")' in body, (
        "the bug report no longer asks the key store which providers are set"
    )
    assert ".provider-status" not in _code_only(body), (
        "the report is reading the Settings modal's DOM again — that element is "
        "painted only once the user opens Settings, so a report from anyone who "
        "did not says every provider is keyless"
    )


def test_could_not_ask_is_not_the_same_answer_as_none_set():
    """A `{}` here reads as 'this user has no keys'. It has to read as
    'Libyx could not find out', which is a different thing to act on."""
    body = _fn_body("async function collectAppState(")
    assert "providersWithKeys = null;" in body
    assert "Record<string, boolean> | null" in body


def test_an_unreadable_key_store_reports_could_not_ask_not_six_falses():
    """D-586. The Rust side answers "I could not read the file" as its own
    field; before that existed it answered with an empty map, and this function
    would have spread six confident `false`s into the report — the exact defect
    the file's docstring describes, arriving by a second route."""
    body = _code_only(_fn_body("async function collectAppState("))
    assert "res.unreadable !== null ? null :" in body, (
        "an unreadable key store is being flattened into per-provider booleans "
        "again; it has to take the same 'could not ask' path as a thrown error"
    )


def test_the_provider_list_is_not_maintained_in_two_places():
    """The five hand-listed providers had already drifted: DeepSeek and the
    custom endpoint exist in the store and were absent from every report."""
    body = _fn_body("async function collectAppState(")
    for hand_listed in ('anthropic:', 'openai:', 'mistral:', 'openrouter:'):
        assert hand_listed not in body, (
            "providers are hand-listed in the report again; the store's own map "
            "is the list"
        )
    # And the store really does answer with more than those five.
    providers = re.search(r"PROVIDERS[^=]*=\s*&?\[(.*?)\];", KEYCHAIN_RS, re.S)
    assert providers, "PROVIDERS moved — this test can no longer check the drift"
    assert "deepseek" in providers.group(1), (
        "deepseek left the store; if it is gone the drift argument is stale"
    )


def test_every_caller_awaits_the_snapshot():
    """It became async to be able to ask. A caller that forgot would put a
    Promise in the report and every field would read as empty."""
    assert "collectAppState()," not in MAIN_TS.replace(
        "await collectAppState(),", ""), (
        "a bug-report call site passes the un-awaited snapshot"
    )
    assert MAIN_TS.count("await collectAppState(),") == 3


def test_the_status_map_carries_no_secret():
    """The report is pasted into issues by hand. Spreading a backend map into it
    is only safe because that map is booleans by construction.

    The map now travels inside `KeyStatuses` (D-586), so the boolean guarantee
    is pinned on the struct field the report actually spreads — not on the
    function's return type, which also carries a human-readable failure reason
    the report does not include.
    """
    fn = KEYCHAIN_RS.split("pub fn get_key_statuses", 1)[1].split("\npub fn ", 1)[0]
    # "\n}" and not "}": the doc comment above the field contains braces.
    decl = KEYCHAIN_RS.split("pub struct KeyStatuses {", 1)[1].split("\n}", 1)[0]
    assert "pub statuses: HashMap<String, bool>," in decl, (
        "the statuses map is no longer booleans by construction"
    )
    assert "!v.is_empty()" in fn, (
        "get_key_statuses no longer maps to a boolean — the bug report spreads "
        "this map wholesale and must never carry a key value"
    )
