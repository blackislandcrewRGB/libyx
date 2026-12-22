"""Enforcing the exclusion rule by asking about it separately.

MEASURED (LONG_SERIES_SCALE_INVESTIGATION.md §14): the prompt clause is inert —
13/13 forbidden entries returned in six archived runs of *Lying*, three fresh
control runs, and three runs with the clause rewritten. Asked ALONE, the same
model catches 13/13 every time.

The load-bearing test is `test_only_unanimous_verdicts_remove_anything`. A single
audit dropped `Finis Est` and `Talon of the Peacemaker` from Mourn — the
catastrophic direction — and those leaks are unstable while the true positives
are not. Across five works of fiction and 667 names, unanimity lost nothing.
"""
from __future__ import annotations

import pytest

import app.glossary_audit as A
from app.glossary import FastGlossary
from app.glossary_audit import audit_names


def _glossary(names):
    return FastGlossary(names=list(names), terms=[])


def _verdicts(*per_call):
    """Patch the LLM call so each audit returns its own drop list."""
    state = {"n": 0, "content": []}

    async def fake(**kwargs):
        i = state["n"]
        state["n"] += 1
        state["content"].append(kwargs["user_content"])
        return A._Verdict(drop=list(per_call[i] if i < len(per_call) else []))

    return fake, state


NAMES = [f"Name{i}" for i in range(20)]


# ─── the unanimity rule ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_only_unanimous_verdicts_remove_anything(monkeypatch):
    """An entry two audits flag and the third does not must survive.

    This is the rule that separates `Anne Frank` (flagged every time) from
    `Finis Est` (flagged once, and Mourn's sword).
    """
    fake, _ = _verdicts(["Name0", "Name1"], ["Name0", "Name2"], ["Name0"])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(NAMES)
    assert await audit_names(g, "m") == 1
    assert "Name0" not in g.names
    assert "Name1" in g.names and "Name2" in g.names


@pytest.mark.asyncio
async def test_all_three_audits_are_run(monkeypatch):
    fake, state = _verdicts([], [], [])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    await audit_names(_glossary(NAMES), "m")
    assert state["n"] == A._AUDITS


@pytest.mark.asyncio
async def test_no_agreement_removes_nothing(monkeypatch):
    """The Mourn case: every audit flags something, no two agree."""
    fake, _ = _verdicts(["Name0"], ["Name1"], ["Name2"])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(NAMES)
    assert await audit_names(g, "m") == 0
    assert len(g.names) == len(NAMES)


# ─── what it will not do ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_an_entry_never_offered_is_refused(monkeypatch):
    """The model invents entities elsewhere in this pipeline. An invented drop
    that happened to match a real entry would delete it."""
    fake, _ = _verdicts(["Nonexistent"], ["Nonexistent"], ["Nonexistent"])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(NAMES)
    assert await audit_names(g, "m") == 0
    assert len(g.names) == len(NAMES)


@pytest.mark.asyncio
async def test_a_runaway_removal_is_refused(monkeypatch):
    """A backstop, not a tuned threshold: the largest measured real removal is
    50 % (*Lying*, a book that really is half citation)."""
    doomed = NAMES[:18]                                   # 90 % of the list
    fake, _ = _verdicts(doomed, doomed, doomed)
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(NAMES)
    assert await audit_names(g, "m") == 0
    assert len(g.names) == len(NAMES)


@pytest.mark.asyncio
async def test_a_short_list_is_not_worth_three_calls(monkeypatch):
    async def boom(**kwargs):
        raise AssertionError("should not be called")

    monkeypatch.setattr("app.glossary._call_json_schema", boom)
    assert await audit_names(_glossary(["A", "B", "C"]), "m") == 0


@pytest.mark.asyncio
async def test_a_failed_audit_abandons_the_whole_thing(monkeypatch):
    """Unanimity cannot be established from two verdicts, and guessing with a
    missing vote is exactly how a real entry gets deleted."""
    calls = {"n": 0}

    async def flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("provider hiccup")
        return A._Verdict(drop=["Name0"])

    monkeypatch.setattr("app.glossary._call_json_schema", flaky)
    g = _glossary(NAMES)
    assert await audit_names(g, "m") == 0
    assert "Name0" in g.names


@pytest.mark.asyncio
async def test_matching_is_case_insensitive_but_keeps_the_stored_spelling(monkeypatch):
    fake, _ = _verdicts(["anne frank"], ["ANNE FRANK"], ["Anne Frank"])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(["Anne Frank"] + NAMES)
    assert await audit_names(g, "m") == 1
    assert "Anne Frank" not in g.names


# ─── the gate ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_build_glossary_fast_leaves_it_off_by_default(monkeypatch):
    """Three extra calls, and it is the one step in this chain that DELETES."""
    import app.glossary as G

    ran = False

    async def spy(*a, **k):
        nonlocal ran
        ran = True
        return 0

    async def fake_pass1a(**kwargs):
        return FastGlossary(names=[], terms=[])

    async def _zero(*a, **k):
        return 0

    monkeypatch.setattr(G, "_call_json_schema", fake_pass1a)
    monkeypatch.setattr(G, "classify_candidates", _zero)
    monkeypatch.setattr(G, "top_up_name_renderings", _zero)
    monkeypatch.setattr(G, "top_up_term_forms", _zero)
    monkeypatch.setattr("app.glossary_audit.audit_names", spy)

    await G.build_glossary_fast("t", "m", "Swedish", chapters=["c"])
    assert ran is False

    await G.build_glossary_fast("t", "m", "Swedish", chapters=["c"],
                                audit_exclusions=True)
    assert ran is True
