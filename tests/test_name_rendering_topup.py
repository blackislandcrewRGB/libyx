"""The name-form instruction is not reliably obeyed, so Pass 1a checks its work.

Measured over 12 production calls on 2 books (D-251,
docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §9.9): `name_renderings` coverage
swings 15-97 percentage points between books on five of six extraction models.
`claude-haiku-4-5` produced 97.2 % on one book and 0.0 % on the next. These tests
pin the top-up that closes the gap, and — just as importantly — pin that it can
never turn a successful extraction into a failed one.
"""
from __future__ import annotations

import pytest

import app.glossary as G


def _fast(names, renderings=()):
    return G.FastGlossary(
        names=list(names),
        terms=[],
        name_renderings=[G.NameRendering(source=s, target_rendering=t)
                         for s, t in renderings],
    )


# ─── which names count as missing ───────────────────────────────────────────

def test_missing_is_case_insensitive_and_order_preserving():
    fast = _fast(["Bear Tower", "Agia", "Dorcas"],
                 [("bear tower", "Björntornet")])
    assert G.missing_name_renderings(fast) == ["Agia", "Dorcas"]


def test_missing_dedupes_and_ignores_blanks():
    fast = _fast(["Agia", "agia", "  ", "Dorcas"])
    assert G.missing_name_renderings(fast) == ["Agia", "Dorcas"]


def test_nothing_missing_when_every_name_has_a_form():
    fast = _fast(["Agia"], [("Agia", "Agia")])
    assert G.missing_name_renderings(fast) == []


# ─── when the top-up fires ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_tops_up_the_missing_forms(monkeypatch):
    calls: list[dict] = []

    async def fake_call(**kwargs):
        calls.append(kwargs)
        return G._NameRenderingTopUp(name_renderings=[
            G.NameRendering(source="Bear Tower", target_rendering="Björntornet"),
            G.NameRendering(source="witches' keep", target_rendering="Häxfästet"),
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    fast = _fast(["Agia", "Bear Tower", "Witches' Keep", "Red Tower"],
                 [("Agia", "Agia")])

    added = await G.top_up_name_renderings(fast, "m", "Swedish")

    # Three were asked for; the model answered two. A partial answer is still
    # progress and must not be discarded.
    assert added == 2
    assert len(fast.name_renderings) == 3
    got = {r.source: r.target_rendering for r in fast.name_renderings}
    assert got["Bear Tower"] == "Björntornet"
    # The extraction's own spelling wins over the model's echo of it.
    assert got["Witches' Keep"] == "Häxfästet"
    assert "Names still needing a form" in calls[0]["user_content"]
    assert "Agia" not in calls[0]["user_content"]      # already answered


# A "must not call" mock CANNOT raise: top_up_name_renderings catches every
# exception by design, so a raising mock's AssertionError is swallowed and the
# test passes whatever the code does. Record instead, and assert on the record.
def _recorder(monkeypatch):
    seen: list[dict] = []

    async def fake_call(**kwargs):
        seen.append(kwargs)
        return G._NameRenderingTopUp(name_renderings=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    return seen


@pytest.mark.asyncio
async def test_no_call_when_the_gap_is_trivial(monkeypatch):
    seen = _recorder(monkeypatch)
    fast = _fast(["A", "B", "C"], [("A", "A")])    # 2 missing, below the floor
    assert await G.top_up_name_renderings(fast, "m", "Swedish") == 0
    assert seen == []


@pytest.mark.asyncio
async def test_no_call_without_a_target_language(monkeypatch):
    """No target language → the instruction was never sent, so there is no
    promise to keep."""
    seen = _recorder(monkeypatch)
    fast = _fast(["A", "B", "C", "D"])
    assert await G.top_up_name_renderings(fast, "m", "") == 0
    assert seen == []


@pytest.mark.asyncio
async def test_non_latin_target_asks_the_transliteration_question(monkeypatch):
    seen: dict = {}

    async def fake_call(**kwargs):
        seen.update(kwargs)
        return G._NameRenderingTopUp(name_renderings=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    await G.top_up_name_renderings(_fast(["A", "B", "C", "D"]), "m", "Russian")
    assert "non-Latin script" in seen["system_prompt"]
    assert "NAME FORMS" not in seen["system_prompt"]


@pytest.mark.asyncio
async def test_name_policy_rides_along(monkeypatch):
    """The top-up must ask the same question the extraction asked, or it will
    hand back keep-as-is forms to a user who chose 'translate the meaning'."""
    seen: dict = {}

    async def fake_call(**kwargs):
        seen.update(kwargs)
        return G._NameRenderingTopUp(name_renderings=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    await G.top_up_name_renderings(_fast(["A", "B", "C", "D"]), "m", "Swedish",
                                   name_policy="domesticate")
    assert "NAMING POLICY FOR THIS BOOK" in seen["system_prompt"]


# ─── it must never make things worse ────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_failed_top_up_leaves_the_glossary_intact(monkeypatch):
    async def boom(**kwargs):
        raise RuntimeError("provider 503")

    monkeypatch.setattr(G, "_call_json_schema", boom)
    fast = _fast(["A", "B", "C", "D"], [("A", "Ah")])

    added = await G.top_up_name_renderings(fast, "m", "Swedish")   # must not raise

    assert added == 0
    assert [(r.source, r.target_rendering) for r in fast.name_renderings] == [("A", "Ah")]


@pytest.mark.asyncio
async def test_invented_names_are_refused(monkeypatch):
    """The extractor has been caught inventing entities (a 0-occurrence author
    name in a book that never mentions him). A top-up is not a place to widen
    the glossary."""
    async def fake_call(**kwargs):
        return G._NameRenderingTopUp(name_renderings=[
            G.NameRendering(source="B", target_rendering="Bee"),
            G.NameRendering(source="Nassim Tabet", target_rendering="Nassim Tabet"),
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    fast = _fast(["A", "B", "C", "D"])

    assert await G.top_up_name_renderings(fast, "m", "Swedish") == 1
    assert [r.source for r in fast.name_renderings] == ["B"]


@pytest.mark.asyncio
async def test_duplicate_answers_are_collapsed(monkeypatch):
    async def fake_call(**kwargs):
        return G._NameRenderingTopUp(name_renderings=[
            G.NameRendering(source="B", target_rendering="Bee"),
            G.NameRendering(source="b", target_rendering="Bea"),
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    fast = _fast(["A", "B", "C", "D"])

    assert await G.top_up_name_renderings(fast, "m", "Swedish") == 1
    assert fast.name_renderings[0].target_rendering == "Bee"   # first answer wins


@pytest.mark.asyncio
async def test_topped_up_forms_get_the_one_answer_rule(monkeypatch):
    """D-249's rule applies to forms that arrive late too — a form offering a
    choice cannot keep the book consistent.

    The blank answer is declined rather than backfilled with the source: on a
    Latin target "no form" IS the keep-as-is answer, and that judgement belongs
    to name_policy (§9.14).
    """
    async def fake_call(**kwargs):
        return G._NameRenderingTopUp(name_renderings=[
            G.NameRendering(source="B", target_rendering="Björntornet (eller: Bear Tower)"),
            G.NameRendering(source="C", target_rendering=""),
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    fast = _fast(["A", "B", "C", "D"])

    await G.top_up_name_renderings(fast, "m", "Swedish")
    got = {r.source: r.target_rendering for r in fast.name_renderings}
    assert got["B"] == "Björntornet"
    assert "C" not in got


@pytest.mark.asyncio
async def test_non_latin_target_still_backfills_a_blank_form(monkeypatch):
    """Where "keep the Latin form" is a real instruction, a blank answer still
    means it and is still recorded."""
    async def fake_call(**kwargs):
        return G._NameRenderingTopUp(name_renderings=[
            G.NameRendering(source="C", target_rendering=""),
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    fast = _fast(["A", "B", "C", "D"])

    assert await G.top_up_name_renderings(fast, "m", "Russian") == 1
    assert fast.name_renderings[0].target_rendering == "C"


@pytest.mark.asyncio
async def test_the_ask_is_bounded_and_the_overflow_is_logged(monkeypatch, caplog):
    seen: dict = {}

    async def fake_call(**kwargs):
        seen.update(kwargs)
        return G._NameRenderingTopUp(name_renderings=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    names = [f"N{i}" for i in range(G._RENDERING_TOPUP_MAX_NAMES + 40)]

    with caplog.at_level("INFO"):
        await G.top_up_name_renderings(_fast(names), "m", "Swedish")

    asked = seen["user_content"].splitlines()[1:]
    assert len(asked) == G._RENDERING_TOPUP_MAX_NAMES
    assert "asking for the first" in caplog.text     # never a silent truncation


# ─── wiring ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_build_glossary_fast_runs_the_top_up(monkeypatch):
    """Wired inside build_glossary_fast so all three Pass-1a call sites — the
    sidecar translate phase, the standalone job and preview — inherit it."""
    calls: list[str] = []

    async def fake_call(**kwargs):
        calls.append(kwargs["caller"])
        if kwargs["caller"] == "build_glossary_fast":
            return G.FastGlossary(names=["A", "B", "C", "D"], terms=[])
        return G._NameRenderingTopUp(name_renderings=[
            G.NameRendering(source="A", target_rendering="Ah"),
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    out = await G.build_glossary_fast("text", "m", "Swedish")

    assert calls == ["build_glossary_fast", "top_up_name_renderings"]
    assert [r.source for r in out.name_renderings] == ["A"]


@pytest.mark.asyncio
async def test_build_glossary_fast_is_unchanged_when_nothing_is_missing(monkeypatch):
    """A model that already obeys the instruction must not pay for a second
    call — gpt-5.4-mini returned 100 %/96 % coverage across the two books."""
    calls: list[str] = []

    async def fake_call(**kwargs):
        calls.append(kwargs["caller"])
        return G.FastGlossary(
            names=["A"], terms=[],
            name_renderings=[G.NameRendering(source="A", target_rendering="Ah")],
        )

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    await G.build_glossary_fast("text", "m", "Swedish")
    assert calls == ["build_glossary_fast"]


# ─── the top-up fills in forms; it does not decide keep-vs-translate ────────
#
# MEASURED end to end (§9.14): without this narrowing the step made the default
# configuration WORSE on a real book — 9 entities went from consistently
# translated to half-kept, 7 of them carrying a keep_latin=true it had
# manufactured. A partially-obeyed instruction is worse than no instruction, and
# the keep-or-translate question is name_policy's (D-249), i.e. the user's.

def _topup(entries):
    return G._NameRenderingTopUp(name_renderings=[
        G.NameRendering(source=s, target_rendering=t, keep_latin=k)
        for s, t, k in entries])


@pytest.mark.asyncio
async def test_latin_target_declines_keep_latin_answers(monkeypatch):
    async def fake_call(**kwargs):
        return _topup([
            ("House Absolute", "House Absolute", True),   # the measured harm
            ("Bear Tower", "Björntornet", False),         # a real form
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    fast = _fast(["House Absolute", "Bear Tower", "Great Keep", "Garden of Vines"])

    added = await G.top_up_name_renderings(fast, "m", "Swedish")

    assert added == 1
    assert [r.source for r in fast.name_renderings] == ["Bear Tower"]


@pytest.mark.asyncio
async def test_latin_target_declines_an_echo_of_the_source(monkeypatch):
    """Same decision said without the flag: rendering == source is 'keep it'."""
    async def fake_call(**kwargs):
        return _topup([("Great Keep", "great keep", False),
                       ("Garden of Vines", "", False)])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    fast = _fast(["Great Keep", "Garden of Vines", "Atrium", "Botanic Gardens"])

    assert await G.top_up_name_renderings(fast, "m", "Swedish") == 0
    assert fast.name_renderings == []


@pytest.mark.asyncio
async def test_non_latin_target_still_takes_keep_latin(monkeypatch):
    """Untouched for non-Latin targets: 'keep the Latin form' inside Cyrillic is
    a real instruction with real content — the case N2 was built for."""
    async def fake_call(**kwargs):
        return _topup([("Burger King", "Burger King", True),
                       ("Corvian", "Севериан", False)])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    fast = _fast(["Burger King", "Corvian", "Thecla", "Dorcas"])

    assert await G.top_up_name_renderings(fast, "m", "Russian") == 2
    assert {r.source for r in fast.name_renderings} == {"Burger King", "Corvian"}


@pytest.mark.asyncio
async def test_declining_everything_is_not_an_error(monkeypatch):
    """A book where every answer is 'keep it' must end with the glossary
    untouched and the job carrying on — not a warning-shaped failure."""
    async def fake_call(**kwargs):
        return _topup([("A", "A", True), ("B", "B", True), ("C", "C", True)])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    fast = _fast(["A", "B", "C", "D"], [("Z", "Zed")])

    assert await G.top_up_name_renderings(fast, "m", "Swedish") == 0
    assert [r.source for r in fast.name_renderings] == ["Z"]
