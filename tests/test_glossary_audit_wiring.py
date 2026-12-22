"""The exclusion audit as a user-facing button: the verdict split, the
rendering that has to go with the name, and the four surfaces in between.

`test_glossary_audit.py` pins the RULE (unanimity, offered-entries-only, abandon
on failure, runaway backstop). This file pins everything the button added.

The load-bearing test is `test_a_dropped_name_takes_its_rendering_with_it`.
`_format_name_renderings` reads `name_renderings` straight
(`translator.py:2510`) — there is no membership check against `names` anywhere
on that path. So an audit that drops `Anne Frank` from the list and leaves her
rendering entry has not removed her from the translation prompt at all; it has
moved her into the ONE glossary channel measured to change output (§5c, +12.2
pp). On a Latin target `drop_inert_name_renderings` hides this by emptying the
list anyway. On a non-Latin target — the case renderings exist for — nothing
does, and the failure is silent in both directions.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import app.glossary_audit as A
from app.glossary import FastGlossary, NameRendering
from app.glossary_audit import audit_names, find_excluded_names

REPO = Path(__file__).resolve().parent.parent

NAMES = [f"Name{i}" for i in range(20)]


def _verdicts(*per_call):
    """Patch the LLM call so each audit returns its own drop list."""
    state = {"n": 0}

    async def fake(**kwargs):
        i = state["n"]
        state["n"] += 1
        return A._Verdict(drop=list(per_call[i] if i < len(per_call) else []))

    return fake, state


# ─── the rendering goes with the name ───────────────────────────────────────

@pytest.mark.asyncio
async def test_a_dropped_name_takes_its_rendering_with_it(monkeypatch):
    """Dropping the name alone leaves the entity in the prompt through the
    strongest channel there is."""
    fake, _ = _verdicts(["Anne Frank"], ["Anne Frank"], ["Anne Frank"])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = FastGlossary(
        names=["Anne Frank"] + NAMES,
        terms=[],
        name_renderings=[
            NameRendering(source="Anne Frank", target_rendering="Анна Франк"),
            NameRendering(source="Name0", target_rendering="Нейм0"),
        ],
    )

    assert await audit_names(g, "m") == 1
    assert "Anne Frank" not in g.names
    assert [r.source for r in g.name_renderings] == ["Name0"], \
        "the audited-out name kept its rendering — still in the translate prompt"


@pytest.mark.asyncio
async def test_a_glossary_with_no_renderings_is_untouched(monkeypatch):
    """The Latin-target case: the list is empty and must stay a list, not None."""
    fake, _ = _verdicts(["Name0"], ["Name0"], ["Name0"])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = FastGlossary(names=NAMES, terms=[])

    assert await audit_names(g, "m") == 1
    assert g.name_renderings == []


# ─── the verdict split ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_finding_reports_without_removing(monkeypatch):
    """The whole point of the split: the editor has to show the list BEFORE
    anything goes, so the decision function must not mutate."""
    fake, _ = _verdicts(["Name0"], ["Name0"], ["Name0"])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    names = list(NAMES)

    v = await find_excluded_names(names, "m")

    assert v.drop == ["Name0"]
    assert v.checked == len(NAMES)
    assert names == NAMES, "find_excluded_names mutated its input"


@pytest.mark.asyncio
@pytest.mark.parametrize("calls,reason", [
    ((["Name0"], ["Name1"], ["Name2"]), "no_agreement"),
    ((NAMES[:18], NAMES[:18], NAMES[:18]), "runaway"),
])
async def test_each_guard_names_itself(monkeypatch, calls, reason):
    """An empty answer is not one thing. A failed pass is not a clean bill, and
    the editor says something different for each — which it cannot do if the
    verdict is just a count."""
    fake, _ = _verdicts(*calls)
    monkeypatch.setattr("app.glossary._call_json_schema", fake)

    v = await find_excluded_names(NAMES, "m")

    assert v.drop == []
    assert v.reason == reason


@pytest.mark.asyncio
async def test_a_failed_pass_is_distinguishable_from_a_clean_list(monkeypatch):
    async def boom(**kwargs):
        raise RuntimeError("provider hiccup")

    monkeypatch.setattr("app.glossary._call_json_schema", boom)
    assert (await find_excluded_names(NAMES, "m")).reason == "failed"


@pytest.mark.asyncio
async def test_a_short_list_says_so(monkeypatch):
    async def boom(**kwargs):
        raise AssertionError("should not be called")

    monkeypatch.setattr("app.glossary._call_json_schema", boom)
    v = await find_excluded_names(["A", "B"], "m")
    assert v.reason == "too_few" and v.checked == 2


@pytest.mark.asyncio
async def test_the_near_miss_count_survives_to_the_caller(monkeypatch):
    """`flagged` minus `drop` is what unanimity bought. The editor reports it,
    because "3 entries were flagged by one check but not all three" is the
    sentence that explains why `Finis Est` is still there."""
    fake, _ = _verdicts(["Name0", "Name1"], ["Name1"], ["Name2"])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)

    v = await find_excluded_names(NAMES, "m")

    assert v.drop == [] and v.flagged == 3


# ─── the surfaces ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_sidecar_command_removes_nothing(monkeypatch):
    """The one-shot reports; deletion happens in the editor DOM and reaches disk
    through `save-glossary`. A version of this that wrote glossary.json would
    delete on click, with no way back."""
    import cli.sidecar as S

    fake, _ = _verdicts(["Name0"], ["Name0"], ["Name0"])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)

    out = await S._audit_glossary_names_impl(list(NAMES), "m", "A Book")

    assert out["ok"] is True
    assert out["drop"] == ["Name0"]
    assert out["checked"] == len(NAMES)


@pytest.mark.asyncio
async def test_an_empty_list_short_circuits_before_the_model(monkeypatch):
    async def boom(**kwargs):
        raise AssertionError("should not be called")

    import cli.sidecar as S
    monkeypatch.setattr("app.glossary._call_json_schema", boom)

    out = await S._audit_glossary_names_impl([], "m", "")
    assert out == {"ok": True, "drop": [], "checked": 0, "flagged": 0,
                   "reason": "too_few"}


def test_the_subcommand_is_registered():
    """A one-shot the Rust side spawns but argparse does not know about exits
    non-zero with usage text on stderr — and the command reads that as invalid
    JSON, which says nothing about the cause."""
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    assert 'sub.add_parser(\n        "audit-glossary-names"' in src
    assert 'if args.command == "audit-glossary-names":' in src


def test_the_rust_command_is_registered():
    """`invoke_handler` is the list Tauri actually exposes. A #[tauri::command]
    missing from it compiles fine and fails at runtime with "command not
    found" — the shape that hid two dead controls in this repo."""
    src = (REPO / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
    assert "async fn audit_glossary_names(" in src
    handler = src.split("invoke_handler", 1)[1]
    assert "audit_glossary_names," in handler


def test_the_rust_command_injects_the_api_keys():
    """Three real LLM calls. Without the injection the sidecar spawns with no
    key and the audit fails — which the abandon-on-failure rule then correctly
    reports as "nothing removed", so the button would look like it worked."""
    src = (REPO / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
    body = src.split("async fn audit_glossary_names(", 1)[1].split("\n}\n", 1)[0]
    assert "inject_keychain_keys" in body


def test_the_button_sends_what_the_command_expects():
    """serde renames camelCase → snake_case, so an argument named wrong here is
    a runtime error and nothing else."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    call = re.search(r'invoke<[^>]*>\(\s*"audit_glossary_names",\s*\{(.*?)\}\)',
                     src, re.S)
    assert call, "no audit_glossary_names invoke found in main.ts"
    for arg in ("namesJson", "model", "bookTitle"):
        assert arg in call.group(1), f"the invoke drops {arg}"


def test_the_editor_removal_drops_renderings_too():
    """The rule now lives in two languages — `audit_names` in Python and
    `removeNamesFromEditor` in TypeScript — because the editor deletes from the
    DOM, not through the Python path. A rule mirrored by hand into two places is
    the shape that produced D-240, so the TS half is pinned here rather than
    trusted.

    Only structural: it asserts the removal reaches the rendering cards at all.
    What it cannot check is that the selector is right — that is what building
    the app and clicking the button is for.
    """
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    body = src.split("function removeNamesFromEditor(", 1)
    assert len(body) == 2, "removeNamesFromEditor not found in main.ts"
    body = body[1].split("\n}\n", 1)[0]
    assert "data-ge-nr-card" in body, \
        "the editor drops names without their renderings — the entity stays " \
        "in the translate prompt through the strongest channel there is"
    assert "data-ge-nr='source'" in body, \
        "renderings are matched on some field other than `source`"


def test_the_editor_min_names_mirrors_python():
    """Mirrored constants that nothing compares are how the target-language list
    ended up wrong in three places (D-240). The editor uses this to say WHY a
    short list produced no answer."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    m = re.search(r"const AUDIT_MIN_NAMES = (\d+);", src)
    assert m, "AUDIT_MIN_NAMES not found in main.ts"
    assert int(m.group(1)) == A._MIN_NAMES


def test_every_audit_string_exists():
    """The button is built in TypeScript, so a missing key renders as the key
    itself — visible only by opening the editor."""
    en = json.loads(
        (REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    used = set(re.findall(r't\("(glossaryEdit\.audit\.[a-zA-Z]+)"', src))
    assert used, "no audit strings used in main.ts"
    for key in sorted(used):
        # i18next resolves plurals through _one/_other, so either shape counts.
        assert key in en or f"{key}_other" in en, f"missing en.json key: {key}"
