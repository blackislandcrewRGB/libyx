"""The extraction returns the same entity twice — nothing removed it.

MEASURED across the 65 glossaries in a real library: 72 duplicate names and 23
duplicate terms over 19 books, one carrying 16. Visible to the user as the same
chip twice in the review editor (`Tomas Bergen` at index 0 and 41, `Marnock` at
75 and 77 in one book), and paid for twice in every chapter's prompt.
"""
from __future__ import annotations

import pytest

from app import glossary as G
from app.glossary import NameRendering, TermEntry, dedupe_glossary_entries


class _Result:
    def __init__(self, names=None, terms=None, renderings=None):
        self.names = list(names or [])
        self.terms = list(terms or [])
        self.name_renderings = list(renderings or [])


def _term(term, suggestion=None, description=""):
    return TermEntry(term=term, suggested_translation=suggestion,
                     description=description)


def test_exact_duplicate_names_collapse_keeping_order():
    r = _Result(names=["Tomas Bergen", "Marnock", "Tomas Bergen", "Wallace"])
    assert dedupe_glossary_entries(r) == {"names": 1}
    assert r.names == ["Tomas Bergen", "Marnock", "Wallace"]


def test_case_and_whitespace_are_the_same_entry():
    """D-235 needed this for the series merge — the conflicts were mostly a
    capital letter apart."""
    r = _Result(names=["Marnock", "  marnock ", "MARNOCK"])
    assert dedupe_glossary_entries(r) == {"names": 2}
    assert r.names == ["Marnock"]           # the first spelling survives


def test_first_entry_wins_whole_never_field_wise():
    """D-235's rule, and it is load-bearing: filling the first entry's empty
    suggested_translation from a later copy looks free and silently turns the
    polish pass's "(preserve exactly)" into "translate as X"."""
    r = _Result(terms=[_term("conapt", None, "a compact flat"),
                       _term("conapt", "kompaktlägenhet", "later copy")])
    assert dedupe_glossary_entries(r) == {"terms": 1}
    assert len(r.terms) == 1
    assert r.terms[0].suggested_translation is None
    assert r.terms[0].description == "a compact flat"


def test_name_renderings_dedupe_on_source():
    r = _Result(renderings=[
        NameRendering(source="Ireland", target_rendering="Irland"),
        NameRendering(source="ireland", target_rendering="Irlanti"),
    ])
    assert dedupe_glossary_entries(r) == {"name_renderings": 1}
    assert [e.target_rendering for e in r.name_renderings] == ["Irland"]


def test_blank_entries_are_dropped_not_merged():
    r = _Result(names=["Wallace", "", "   ", "Wallace"])
    dedupe_glossary_entries(r)
    assert r.names == ["Wallace"]


def test_clean_glossary_is_untouched_and_reports_nothing():
    names = ["Wallace", "Marnock"]
    r = _Result(names=names, terms=[_term("conapt")])
    assert dedupe_glossary_entries(r) == {}
    assert r.names == names


def test_missing_fields_are_survivable():
    class _Bare:
        pass
    assert dedupe_glossary_entries(_Bare()) == {}


# ── the wiring ──────────────────────────────────────────────────────────────
#
# Every test above passes with the call removed from _log_answer_normalisation.
# That gap is how this repo shipped two dead controls (D-235, D-249).

@pytest.mark.asyncio
async def test_build_glossary_fast_actually_dedupes(monkeypatch):
    async def fake_call(**kwargs):
        if kwargs["caller"] == "build_glossary_fast":
            return G.FastGlossary(names=["Tomas Bergen", "Marnock", "Tomas Bergen"],
                                  terms=[])
        return G._NameRenderingTopUp(name_renderings=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    out = await G.build_glossary_fast("sample", "m", "Swedish")
    assert out.names == ["Tomas Bergen", "Marnock"], (
        "build_glossary_fast returned the duplicate — dedupe is defined but not wired in"
    )


# ── the steps that run AFTER the dedupe ─────────────────────────────────────
#
# `dedupe_glossary_entries` hangs off `_log_answer_normalisation`, which runs
# right after Pass 1a's own call — BEFORE the candidate pass, the routing pass
# and the term pass, each of which can add names or terms. There is NO final
# dedupe at the end of the chain: the invariant rests on three separately
# written per-step guards, using three different key normalisations
# (`known_entries` lowercases; `term_pass._dedupe_keys` also folds articles and
# plurals; `name_routing` checks `known_terms`).
#
# MEASURED across the 67-book library (session 210): 69 duplicate names and 23
# duplicate terms over 17 books — **every one of them in a glossary built before
# the fix shipped**, and 0 in the 3 built after. That reproduces D-266's 72/23
# over 19 books, so the fix works on the evidence available.
#
# Each guard is covered where it lives (`test_term_pass.py::
# test_an_entry_already_in_the_glossary_is_dropped`, `::test_a_plural_of_a_known
# _term_is_dropped`, `::test_an_article_variant_of_a_known_term_is_dropped`;
# `test_glossary_candidate_pass.py::test_known_entries_covers_all_three_fields`).
# What is asserted here is the thing no single guard owns: that the chain as a
# whole still returns a deduped glossary once the later steps have run.

@pytest.mark.asyncio
async def test_the_chain_is_still_deduped_after_the_later_steps_run(monkeypatch):
    """The real guards, not mocks that bypass them: each supplement is offered
    an entity Pass 1a already returned, and must decline it itself."""
    from app.glossary import TermEntry
    from app.glossary_candidates import CandidateClassification, CandidateEntry

    async def fake_call(**kwargs):
        caller = kwargs["caller"]
        if caller == "build_glossary_fast":
            return G.FastGlossary(
                names=["Whiskeyjack"],
                terms=[TermEntry(term="Warren", description="d",
                                 suggested_translation="Gångrum")],
            )
        if caller == "classify_candidates":
            # Offer back the name Pass 1a already has, differing only in case.
            return CandidateClassification(entries=[
                CandidateEntry(source="whiskeyjack", kind="name")])
        return G._NameRenderingTopUp(name_renderings=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    out = await G.build_glossary_fast(
        "sample", "m", "Swedish",
        chapters=["Whiskeyjack walked the Warren. " * 40],
    )

    lower = [n.lower() for n in (out.names or [])]
    assert lower.count("whiskeyjack") == 1, f"duplicate survived: {out.names}"
    keys = [t.term.lower() for t in (out.terms or [])]
    assert len(keys) == len(set(keys)), f"duplicate terms: {keys}"
