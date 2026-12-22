"""The narrow NAMES/TERMS routing pass — built, measured, and default off.

MEASURED (LONG_SERIES_SCALE_INVESTIGATION §16.2), two authors, three books,
`gemini-3.1-flash-lite`, anchor entities that should carry their meaning across:

| arm | moved | **usable** | cost/book |
|---|---|---|---|
| as it ships | 7/20 = 35 % | **35 %** | $0.016 |
| + this pass | 10/20 = 50 % | **30 %** | $0.020 |
| `gemini-3.6-flash` | 19/20 = 95 % | **95 %** | $0.125 |

It moves more and delivers fewer. The gap is entirely renderings that are
paragraphs rather than forms — 190 characters of justification for `Matachin
Tower` — which cannot freeze a spelling and displace the name from NAMES while
failing to replace it. `_MAX_RENDERING_CHARS` is the guard that came out of that,
and these tests pin it along with the four that were there by design.

The generalisation is worth more than the module: **the narrow-question shape
rescues recall, not discrimination.** It worked for the term pass and the
exclusion audit because both ask "what did you miss"; this one asks "which of
these is which", and that is the judgement the model tier actually buys.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

import app.name_routing as NR
from app.glossary import FastGlossary, TermEntry


def _glossary(names, terms=()):
    return FastGlossary(
        names=list(names),
        terms=[TermEntry(term=t, description="d") for t in terms],
    )


def _verdict(rows):
    return NR._RoutingVerdict(entries=[
        NR._Routed(source=s, target_rendering=r, description="d") for s, r in rows
    ])


def _patched(verdict):
    return patch("app.glossary._call_json_schema",
                 new=AsyncMock(return_value=verdict))


_NAMES = ["Bear Tower", "Red Tower", "Old Yard", "Grand Court",
          "Corvian", "Master Gurloes", "Thecla", "Dorcas", "Jonas"]


@pytest.mark.asyncio
async def test_a_sense_bearing_name_moves_with_its_form():
    g = _glossary(_NAMES)
    with _patched(_verdict([("Bear Tower", "Medvedji stolp")])):
        moved = await NR.route_sense_bearing_names(
            g, "m", "Slovenian", name_policy="domesticate")
    assert moved == 1
    assert "Bear Tower" not in g.names
    assert [(t.term, t.suggested_translation) for t in g.terms] == \
        [("Bear Tower", "Medvedji stolp")]


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, "", "auto", "preserve"])
async def test_it_only_runs_under_the_policy_that_asked_for_it(policy):
    """D-249: keep-vs-translate is the user's decision. A step that answers it
    for them is what made the default configuration measurably worse (D-255)."""
    g = _glossary(_NAMES)
    called = AsyncMock(return_value=_verdict([("Bear Tower", "Medvedji stolp")]))
    with patch("app.glossary._call_json_schema", new=called):
        moved = await NR.route_sense_bearing_names(
            g, "m", "Slovenian", name_policy=policy)
    assert moved == 0
    assert called.await_count == 0
    assert "Bear Tower" in g.names


@pytest.mark.asyncio
async def test_a_paragraph_is_not_a_rendering():
    """The defect the measurement found. An essay cannot freeze a spelling, and
    accepting it costs the entry its place in NAMES without replacing it."""
    essay = ("Stolp rabljev je najboljši slovenski prevod, ki zajema funkcijo "
             "zgradbe v Citadeli")
    g = _glossary(_NAMES)
    with _patched(_verdict([("Bear Tower", essay)])):
        moved = await NR.route_sense_bearing_names(
            g, "m", "Slovenian", name_policy="domesticate")
    assert moved == 0
    assert "Bear Tower" in g.names          # left exactly where it was


@pytest.mark.asyncio
async def test_a_name_we_never_offered_is_refused():
    """The extractor invents entities elsewhere in this pipeline, and an invented
    'move' that happened to match a real name would translate it."""
    g = _glossary(_NAMES)
    with _patched(_verdict([("Citadel of the Sovereign", "Citadela")])):
        moved = await NR.route_sense_bearing_names(
            g, "m", "Slovenian", name_policy="domesticate")
    assert moved == 0
    assert g.terms == []


@pytest.mark.asyncio
async def test_an_answer_identical_to_the_source_is_declined():
    """D-256: a keep-as-is answer is a policy answer, not a form — and
    manufacturing one made the output worse, not neutral."""
    g = _glossary(_NAMES)
    with _patched(_verdict([("Bear Tower", "bear tower")])):
        moved = await NR.route_sense_bearing_names(
            g, "m", "Slovenian", name_policy="domesticate")
    assert moved == 0
    assert "Bear Tower" in g.names


@pytest.mark.asyncio
async def test_moving_most_of_the_list_moves_none_of_it():
    g = _glossary(_NAMES)
    with _patched(_verdict([(n, f"{n}-sl") for n in _NAMES])):
        moved = await NR.route_sense_bearing_names(
            g, "m", "Slovenian", name_policy="domesticate")
    assert moved == 0
    assert len(g.names) == len(_NAMES)


@pytest.mark.asyncio
async def test_a_failed_call_leaves_the_glossary_untouched():
    g = _glossary(_NAMES)
    with patch("app.glossary._call_json_schema",
               new=AsyncMock(side_effect=RuntimeError("503"))):
        moved = await NR.route_sense_bearing_names(
            g, "m", "Slovenian", name_policy="domesticate")
    assert moved == 0
    assert g.names == _NAMES and g.terms == []


@pytest.mark.asyncio
async def test_a_short_list_is_not_worth_a_call():
    g = _glossary(["Bear Tower", "Corvian"])
    called = AsyncMock(return_value=_verdict([]))
    with patch("app.glossary._call_json_schema", new=called):
        assert await NR.route_sense_bearing_names(
            g, "m", "Slovenian", name_policy="domesticate") == 0
    assert called.await_count == 0


@pytest.mark.asyncio
async def test_build_glossary_fast_leaves_it_off_by_default(monkeypatch):
    """Default OFF, and it stays off: measured net-negative on the tier it was
    built for, and unnecessary on the tier where routing already works."""
    import app.glossary as G

    ran = False

    async def spy(*a, **k):
        nonlocal ran
        ran = True
        return 0

    async def zero():
        return 0

    monkeypatch.setattr(G, "_call_json_schema",
                        AsyncMock(return_value=FastGlossary(names=[], terms=[])))
    monkeypatch.setattr(G, "classify_candidates", lambda *a, **k: zero())
    monkeypatch.setattr(G, "top_up_name_renderings", lambda *a, **k: zero())
    monkeypatch.setattr(G, "top_up_term_forms", lambda *a, **k: zero())
    monkeypatch.setattr("app.name_routing.route_sense_bearing_names", spy)

    await G.build_glossary_fast("t", "m", "Slovenian", chapters=["c"],
                                name_policy="domesticate")
    assert ran is False

    await G.build_glossary_fast("t", "m", "Slovenian", chapters=["c"],
                                name_policy="domesticate", route_names=True)
    assert ran is True
