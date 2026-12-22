"""The term-form top-up — the sibling of the name top-up, on the field that
actually carries the instruction.

A target form is the only glossary channel measured to change translation output
(93.5 % vs 81.4 %, 65 % of errors removed, GLOSSARY_EXTRACTION_INVESTIGATION.md
§5c). It was going unfilled at scale: 681 of 1 778 library terms carry no form,
six books have one on zero of their terms, and `claude-haiku-4-5` returned 110
terms and 0 forms on *Orchards of the Moon* at every input size tried
(LONG_SERIES_SCALE_INVESTIGATION.md §8).

The load-bearing test in this file is
`test_a_keep_as_written_answer_is_declined`: a blank is read downstream as
"preserve exactly", so filling one with the source string flips the instruction —
and that is precisely the defect §9.14 measured on the name top-up (0.080 →
0.153) before D-256 narrowed it.
"""
from __future__ import annotations

import pytest

import app.glossary as G
from app.glossary import (
    FastGlossary,
    TermEntry,
    missing_term_forms,
    top_up_term_forms,
)


def _glossary(terms):
    return FastGlossary(names=[], terms=terms)


def _term(name, form=None, description="a thing"):
    return TermEntry(term=name, description=description, suggested_translation=form)


def _answers(pairs):
    """Patch the LLM call to return these (term, rendering) answers."""
    async def fake(**kwargs):
        return G._TermFormTopUp(
            terms=[_term(t, f) for t, f in pairs])
    return fake


# ─── what it asks for ───────────────────────────────────────────────────────

def test_missing_term_forms_lists_only_the_blanks():
    g = _glossary([_term("Warren", "Trilha"), _term("Ascendant"),
                   _term("Hold", "  "), _term("", "x")])
    assert [t.term for t in missing_term_forms(g)] == ["Ascendant", "Hold"]


@pytest.mark.asyncio
async def test_a_small_gap_is_not_worth_a_second_call(monkeypatch):
    called = False

    async def boom(**kwargs):
        nonlocal called
        called = True
        raise AssertionError("should not be called")

    monkeypatch.setattr(G, "_call_json_schema", boom)
    g = _glossary([_term("A"), _term("B", "b")])
    assert await top_up_term_forms(g, "m", "Swedish") == 0
    assert called is False


@pytest.mark.asyncio
async def test_the_description_travels_with_the_term(monkeypatch):
    """`finish` in a woodworking book and `finish` in a novel are different
    questions, and the extraction already wrote down which one this is."""
    seen = {}

    async def capture(**kwargs):
        seen.update(kwargs)
        return G._TermFormTopUp(terms=[])

    monkeypatch.setattr(G, "_call_json_schema", capture)
    await top_up_term_forms(
        _glossary([_term("finish", description="the surface coating on wood"),
                   _term("bench"), _term("snipe")]),
        "m", "Swedish")
    assert "the surface coating on wood" in seen["user_content"]
    assert "Swedish" in seen["system_prompt"]


# ─── what it stores ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_rendering_is_filled_in(monkeypatch):
    monkeypatch.setattr(G, "_call_json_schema",
                        _answers([("Ascendant", "Ascendente"),
                                  ("Warren", "Trilha"),
                                  ("Hold", "Domínio")]))
    g = _glossary([_term("Ascendant"), _term("Warren"), _term("Hold")])
    assert await top_up_term_forms(g, "m", "Portuguese (Brazil)") == 3
    assert [t.suggested_translation for t in g.terms] == [
        "Ascendente", "Trilha", "Domínio"]


@pytest.mark.asyncio
async def test_a_keep_as_written_answer_is_declined(monkeypatch):
    """The rule that keeps this from repeating D-255.

    "leave it as written" is a keep-vs-translate decision, and D-249 put that
    with name_policy and the user. Stored, it would flip polish's
    "(preserve exactly)" into an instruction to render the term as itself —
    a partially-obeyed instruction, which §9.14 measured as worse than none.
    """
    monkeypatch.setattr(G, "_call_json_schema",
                        _answers([("Ascendant", "Ascendant"),   # identical
                                  ("Warren", "warren"),          # case-only
                                  ("Hold", "Domínio")]))
    g = _glossary([_term("Ascendant"), _term("Warren"), _term("Hold")])
    assert await top_up_term_forms(g, "m", "Portuguese (Brazil)") == 1
    assert g.terms[0].suggested_translation is None
    assert g.terms[1].suggested_translation is None
    assert g.terms[2].suggested_translation == "Domínio"


@pytest.mark.asyncio
async def test_an_empty_answer_leaves_the_blank_alone(monkeypatch):
    monkeypatch.setattr(G, "_call_json_schema",
                        _answers([("A", ""), ("B", "   "), ("C", "Cê")]))
    g = _glossary([_term("A"), _term("B"), _term("C")])
    assert await top_up_term_forms(g, "m", "Swedish") == 1
    assert (g.terms[0].suggested_translation, g.terms[1].suggested_translation) == (None, None)


@pytest.mark.asyncio
async def test_terms_we_did_not_ask_about_are_refused(monkeypatch):
    """The extractor invents entities elsewhere in this pipeline (a 0-occurrence
    `Nassim Tabet` in a book that never names him). A top-up is not a place to
    widen the glossary."""
    monkeypatch.setattr(G, "_call_json_schema",
                        _answers([("A", "Aa"), ("Invented", "Xx"), ("B", "Bb"),
                                  ("C", "Cc")]))
    g = _glossary([_term("A"), _term("B"), _term("C")])
    assert await top_up_term_forms(g, "m", "Swedish") == 3
    assert [t.term for t in g.terms] == ["A", "B", "C"]


@pytest.mark.asyncio
async def test_an_already_answered_term_is_never_overwritten(monkeypatch):
    monkeypatch.setattr(G, "_call_json_schema",
                        _answers([("A", "Aa"), ("B", "Bb"), ("C", "Cc"),
                                  ("Kept", "OVERWRITTEN")]))
    g = _glossary([_term("Kept", "original"), _term("A"), _term("B"), _term("C")])
    await top_up_term_forms(g, "m", "Swedish")
    assert g.terms[0].suggested_translation == "original"


@pytest.mark.asyncio
async def test_a_multi_answer_is_reduced_to_one_form(monkeypatch):
    """One answer per entry (D-249). The alternative is kept as a note rather
    than thrown away."""
    monkeypatch.setattr(G, "_call_json_schema",
                        _answers([("A", "Alfa (or Alpha)"), ("B", "Bb"), ("C", "Cc")]))
    g = _glossary([_term("A"), _term("B"), _term("C")])
    await top_up_term_forms(g, "m", "Swedish")
    assert g.terms[0].suggested_translation == "Alfa"


# ─── it must never break a run ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_failed_call_leaves_the_glossary_intact(monkeypatch):
    async def boom(**kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(G, "_call_json_schema", boom)
    g = _glossary([_term("A"), _term("B"), _term("C", "Cc")])
    assert await top_up_term_forms(g, "m", "Swedish") == 0
    assert [t.suggested_translation for t in g.terms] == [None, None, "Cc"]


@pytest.mark.asyncio
async def test_the_ask_is_bounded(monkeypatch):
    seen = {}

    async def capture(**kwargs):
        seen.update(kwargs)
        return G._TermFormTopUp(terms=[])

    monkeypatch.setattr(G, "_call_json_schema", capture)
    g = _glossary([_term(f"T{i}") for i in range(G._TERM_TOPUP_MAX_TERMS + 40)])
    await top_up_term_forms(g, "m", "Swedish")
    listed = [ln for ln in seen["user_content"].splitlines() if " — " in ln]
    assert len(listed) == G._TERM_TOPUP_MAX_TERMS


# ─── it is wired in ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_build_glossary_fast_runs_it_after_the_candidate_pass(monkeypatch):
    """Order matters: the candidate pass adds terms of its own, and those carry
    a rendering only "when confident" — so it can widen the gap this closes."""
    order: list[str] = []

    async def fake_pass1a(**kwargs):
        return FastGlossary(names=[], terms=[_term("A"), _term("B"), _term("C")])

    async def fake_candidates(*a, **k):
        order.append("candidates")
        return 0

    async def fake_name_topup(*a, **k):
        order.append("names")
        return 0

    async def fake_term_topup(*a, **k):
        order.append("terms")
        return 0

    monkeypatch.setattr(G, "_call_json_schema", fake_pass1a)
    monkeypatch.setattr(G, "classify_candidates", fake_candidates)
    monkeypatch.setattr(G, "top_up_name_renderings", fake_name_topup)
    monkeypatch.setattr(G, "top_up_term_forms", fake_term_topup)

    await G.build_glossary_fast("text", "m", "Swedish", chapters=["a chapter"])

    assert order == ["candidates", "names", "terms"]
