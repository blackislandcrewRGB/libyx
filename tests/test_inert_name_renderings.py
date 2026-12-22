"""A name form equal to its source instructs nothing — drop it on Latin targets.

Measured on a real run (*Crows Discover Fire*, EN→SV, gpt-5.4-mini): 117 of 118
name forms said "keep as written". That is the class D-255 measured as actively
harmful — told to leave a name in English the translator obeys about two times
in three, and a partly-obeyed instruction is worse than none.

D-255 fixed the top-up half and left the extraction's own entries, because its
cell showed 6 of 61. These tests pin the other half, and in particular pin the
asymmetry that makes it safe: on a NON-Latin target the very same entry is a
real instruction ("keep this brand in Latin script inside Cyrillic") and must
survive untouched.
"""
from __future__ import annotations

import pytest

from app import glossary as G
from app.glossary import (NameRendering, drop_inert_name_renderings,
                          rendering_is_keep_as_is)


class _Result:
    """Stand-in for the FastGlossary the filter mutates in place."""

    def __init__(self, renderings):
        self.name_renderings = list(renderings)


def _nr(source, target, *, keep_latin=False):
    return NameRendering(source=source, target_rendering=target,
                         keep_latin=keep_latin)


# ── the predicate ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("entry, inert", [
    (_nr("Indianapolis", "Indianapolis", keep_latin=True), True),   # both signals
    (_nr("Wallace", "Wallace"), True),                              # form == source
    (_nr("Owensboro", ""), True),                                   # no form at all
    (_nr("Brighton", "  Brighton  "), True),                        # whitespace only
    (_nr("IRELAND", "ireland"), True),                              # case only
    (_nr("Ireland", "Irland"), False),                              # a real change
    (_nr("France", "Frankrike"), False),
    (_nr("Amazon", "Amazonas", keep_latin=True), True),             # flag wins
])
def test_keep_as_is_predicate(entry, inert):
    assert rendering_is_keep_as_is(entry) is inert


# ── the filter ──────────────────────────────────────────────────────────────

def test_latin_target_drops_inert_and_keeps_real_changes():
    r = _Result([
        _nr("Wallace", "Wallace"),
        _nr("Indianapolis", "Indianapolis", keep_latin=True),
        _nr("Ireland", "Irland"),
        _nr("Owensboro", ""),
    ])
    assert drop_inert_name_renderings(r, "Swedish") == 3
    assert [e.source for e in r.name_renderings] == ["Ireland"]


def test_non_latin_target_is_untouched():
    """The case N2 exists for: keep_latin inside Cyrillic is a real instruction."""
    r = _Result([
        _nr("Coca-Cola", "Coca-Cola", keep_latin=True),
        _nr("Mr. Summers", "мистер Саммерс"),
    ])
    assert drop_inert_name_renderings(r, "Russian") == 0
    assert len(r.name_renderings) == 2


def test_nothing_to_drop_leaves_the_list_identical():
    entries = [_nr("Ireland", "Irland"), _nr("France", "Frankrike")]
    r = _Result(entries)
    assert drop_inert_name_renderings(r, "Swedish") == 0
    assert r.name_renderings == entries


def test_every_entry_inert_empties_the_list():
    """No floor here, unlike the occurrence filter (D-253), which never empties a
    section. There the entries still describe the book; here an all-inert list
    carries nothing at all, so keeping one arbitrary member would reinstate one
    arbitrary keep-as-is instruction."""
    r = _Result([_nr("Wallace", "Wallace"), _nr("George", "George")])
    assert drop_inert_name_renderings(r, "Swedish") == 2
    assert r.name_renderings == []


def test_missing_field_is_survivable():
    class _Bare:
        pass
    assert drop_inert_name_renderings(_Bare(), "Swedish") == 0


def test_unknown_target_language_is_treated_as_latin():
    """`target_uses_non_latin_script` answers False for anything it does not
    recognise, so an unknown language filters. That is the safe direction: the
    harm measured in D-255 came from keeping these, not from dropping them."""
    r = _Result([_nr("Wallace", "Wallace")])
    assert drop_inert_name_renderings(r, None) == 1


# ── the wiring ──────────────────────────────────────────────────────────────
#
# The tests above all passed with the call commented out of build_glossary_fast
# — they prove the filter works, not that it runs. That gap is how this repo
# shipped two dead controls (D-235, D-249), so it gets its own test.

@pytest.mark.asyncio
async def test_build_glossary_fast_actually_applies_the_filter(monkeypatch):
    async def fake_call(**kwargs):
        if kwargs["caller"] == "build_glossary_fast":
            return G.FastGlossary(
                names=["Wallace", "Ireland"],
                terms=[],
                name_renderings=[
                    G.NameRendering(source="Wallace", target_rendering="Wallace",
                                    keep_latin=True),
                    G.NameRendering(source="Ireland", target_rendering="Irland"),
                ],
            )
        # The top-up asks about nothing here; return an empty supplement.
        return G._NameRenderingTopUp(name_renderings=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    out = await G.build_glossary_fast("sample", "m", "Swedish")

    assert [e.source for e in out.name_renderings] == ["Ireland"], (
        "build_glossary_fast returned the keep-as-is form — the filter is not "
        "wired in, only defined"
    )


@pytest.mark.asyncio
async def test_build_glossary_fast_keeps_them_for_a_non_latin_target(monkeypatch):
    async def fake_call(**kwargs):
        if kwargs["caller"] == "build_glossary_fast":
            return G.FastGlossary(
                names=["Coca-Cola"], terms=[],
                name_renderings=[
                    G.NameRendering(source="Coca-Cola", target_rendering="Coca-Cola",
                                    keep_latin=True),
                ],
            )
        return G._NameRenderingTopUp(name_renderings=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    out = await G.build_glossary_fast("sample", "m", "Russian")

    assert [e.source for e in out.name_renderings] == ["Coca-Cola"]
