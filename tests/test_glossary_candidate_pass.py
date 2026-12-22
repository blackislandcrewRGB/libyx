"""Option I — the deterministic candidate pass (D-250 §9.7).

Pass 1a reads ~30 % of the book and skips recurring entities even inside what it
reads: 76 % of the misses were present in the text the extractor saw. A pure-code
generator over 100 % of the prose closes the rest, and the model only classifies.

The generator's two subtle guards each have a book behind them: without the
abbreviation guard, `Mr. Polly` makes `Polly` look sentence-initial and *The
History of Mr Pardle* loses its title character; without sentence-initial
discarding, every ordinary word that starts a sentence becomes a candidate.
"""
from __future__ import annotations

import pytest

import app.glossary as G
from app.glossary_candidates import (
    _MIN_CANDIDATES,
    candidate_entities,
    classify_candidates,
    known_entries,
    survivors,
)


# Letter-only: the generator excludes digits on purpose, so "Ent0" would
# tokenise as a bare "Ent" and twelve distinct names would collapse to one.
_ENTS = ["Alfa", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf",
         "Hotel", "India", "Juliett", "Kilo", "Lima", "Mike", "November"]


def _counts(text):
    return dict(candidate_entities(text))


# ─── the generator ──────────────────────────────────────────────────────────

def test_finds_a_recurring_capitalised_entity():
    text = "The road to Bear Tower was long. They reached Bear Tower at dusk. " \
           "Beyond Bear Tower lay the marsh."
    got = _counts(text)
    assert got["Bear Tower"] == 3
    assert got["Bear"] == 3


def test_sentence_initial_occurrences_are_discarded():
    """Every ordinary word is capitalised at a sentence start, so counting them
    would bury the real entities under `The`, `He` and `Suddenly`."""
    text = "Suddenly it rained. Suddenly it stopped. Suddenly it rained again."
    assert "Suddenly" not in _counts(text)


def test_a_name_that_mostly_opens_sentences_is_rescued():
    """Discarding sentence starts is right for `Suddenly` and wrong for `Bobby`.

    MEASURED over the 67 library books: 45 % of the recurring entities this
    function missed were real names lost exactly here, and rescuing them on
    mid-sentence evidence took name recall 88.5 % → 93.5 %
    (docs/LONG_SERIES_SCALE_INVESTIGATION.md §9).

    `Bobby` appears mid-sentence ONCE — below the recurrence floor — and opens
    three more sentences. Before the rescue it was absent from the candidate list
    entirely; the one unambiguous occurrence is what proves it is a name.
    """
    text = "They saw Bobby there. Bobby walked in. Bobby left. Bobby returned."
    assert _counts(text).get("Bobby", 0) == 4


def test_the_rescue_needs_positive_evidence_not_just_missing_counter_evidence():
    """`Perhaps` opens three sentences and never occurs mid-sentence at all, so
    there is nothing to prove it is anything. Pins the `cap > 0` guard — a ratio
    test alone divides 0 by 0 and would let every sentence-opener back in, which
    is the failure the sentence-initial rule exists to prevent."""
    text = "Perhaps it rained. Perhaps it stopped. Perhaps it rained again."
    assert "Perhaps" not in _counts(text)


def test_the_abbreviation_guard_saves_mr_polly():
    """Without this the period in `Mr.` makes `Polly` sentence-initial and the
    book's title character vanishes from its own candidate list."""
    text = ("Mr. Polly went out. Mr. Polly came back. "
            "Then Mr. Polly went out once more.")
    assert _counts(text).get("Polly", 0) >= 3


def test_initials_do_not_end_a_sentence():
    text = ("a book by J. R. R. Tolkien, and another by J. R. R. Tolkien, "
            "and a third by J. R. R. Tolkien")
    assert _counts(text).get("Tolkien", 0) == 3


def test_possessives_fold_onto_the_base_form():
    text = "of Colette and Colette and Colette's hat and Colette's coat"
    got = _counts(text)
    assert got.get("Colette", 0) == 4
    assert "Colette's" not in got


def test_contractions_are_rejected():
    text = "well I'm here and I'm there and I'm everywhere and I'll stay"
    got = _counts(text)
    assert not [k for k in got if "'" in k and k.lower().startswith("i")]


def test_a_word_that_is_usually_lowercase_is_not_an_entity():
    """`march` the verb must not become a candidate just because `March` the
    month also occurs. Capitalised twice so it clears the recurrence floor — the
    capitalisation ratio has to be what rejects it, not the count."""
    text = ("they march and march and march and march and march away, "
            "in March and in March")
    assert "March" not in _counts(text)


def test_pronouns_and_interjections_are_never_entities():
    """`Well` rather than `I`: a one-letter token is rejected for its length, so
    testing with `I` would pass even with the stoplist gone."""
    text = "and Well he said and Well she said and Well they said and Well"
    got = _counts(text)
    assert "Well" not in got
    assert len("Well") > 1        # the length guard is not what rejected it


def test_a_single_occurrence_is_not_a_candidate():
    text = "of Aldebaran once, and nothing else of note happened at all here"
    assert "Aldebaran" not in _counts(text)


def test_digits_never_become_candidates():
    text = "in Chapter 12 and Chapter 12 and Chapter 12 of the book"
    assert not [k for k in _counts(text) if any(ch.isdigit() for ch in k)]


def test_results_are_ranked_most_frequent_first():
    text = ("of Alpha and Alpha and Alpha and Alpha, "
            "of Beta and Beta, of Alpha and Beta")
    ranked = candidate_entities(text)
    assert ranked[0][0] == "Alpha"
    assert [c for _, c in ranked] == sorted((c for _, c in ranked), reverse=True)


# ─── subtraction ────────────────────────────────────────────────────────────

def test_known_entries_covers_all_three_fields():
    g = G.FastGlossary(
        names=["Agia"],
        terms=[G.TermEntry(term="conapt", description="d")],
        name_renderings=[G.NameRendering(source="Thecla", target_rendering="x")],
    )
    assert known_entries(g) == {"agia", "conapt", "thecla"}


def test_survivors_subtract_what_pass_1a_already_found():
    chapters = ["of Agia and Agia and Agia, of Dorcas and Dorcas and Dorcas. " * 30]
    g = G.FastGlossary(names=["agia"], terms=[])       # case-insensitive
    got = dict(survivors(chapters, g, limit=50))
    assert "Agia" not in got
    assert "Dorcas" in got


def test_survivors_respect_the_limit():
    names = [f"Nom{chr(97+i//26)}{chr(97+i%26)}".title() for i in range(200)]
    chapters = [" ".join(f"of {n} and {n}" for n in names)]
    assert len(survivors(chapters, G.FastGlossary(names=[], terms=[]), limit=25)) == 25


# ─── the classification call ────────────────────────────────────────────────

def _chapters(*names, repeat=30):
    body = " ".join(f"of {n} and {n} and {n}." for n in names)
    return [(body + " Some ordinary prose to make this look like a chapter. ") * repeat]


@pytest.mark.asyncio
async def test_adds_names_and_terms(monkeypatch):
    async def fake_call(**kwargs):
        assert "Candidates:" in kwargs["user_content"]
        return G.FastGlossary and _classification([
            ("Dorcas", "name", None),
            ("Bear Tower", "term", "Björntornet"),
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    g = G.FastGlossary(names=[], terms=[])
    added = await classify_candidates(
        _chapters(*(_ENTS[i] for i in range(12)), "Dorcas", "Bear Tower"),
        g, "m", "Swedish")

    assert added == 2
    assert g.names == ["Dorcas"]
    assert [(t.term, t.suggested_translation) for t in g.terms] == [
        ("Bear Tower", "Björntornet")]


@pytest.mark.asyncio
async def test_invented_candidates_are_refused(monkeypatch):
    async def fake_call(**kwargs):
        return _classification([("Nassim Tabet", "name", None)])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    g = G.FastGlossary(names=[], terms=[])
    assert await classify_candidates(
        _chapters(*(_ENTS[i] for i in range(12))), g, "m", "Swedish") == 0
    assert g.names == []


@pytest.mark.asyncio
async def test_a_failed_classification_leaves_the_glossary_intact(monkeypatch):
    async def boom(**kwargs):
        raise RuntimeError("provider 503")

    monkeypatch.setattr(G, "_call_json_schema", boom)
    g = G.FastGlossary(names=["Kept"], terms=[])
    assert await classify_candidates(
        _chapters(*(_ENTS[i] for i in range(12))), g, "m", "Swedish") == 0
    assert g.names == ["Kept"]


@pytest.mark.asyncio
async def test_no_call_for_a_short_candidate_list(monkeypatch):
    """A recorder, never a raising mock: classify_candidates catches everything
    by design, so a raised AssertionError would be swallowed and the test would
    pass whatever the code did."""
    seen = []

    async def fake_call(**kwargs):
        seen.append(kwargs)
        return _classification([])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    assert await classify_candidates(
        _chapters("Only", "Two"), G.FastGlossary(names=[], terms=[]), "m", "Swedish") == 0
    assert seen == []
    assert _MIN_CANDIDATES > 2


@pytest.mark.asyncio
async def test_no_chapters_is_a_no_op(monkeypatch):
    seen = []

    async def fake_call(**kwargs):
        seen.append(kwargs)
        return _classification([])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    assert await classify_candidates([], G.FastGlossary(names=[], terms=[]),
                                     "m", "Swedish") == 0
    assert seen == []


@pytest.mark.asyncio
async def test_a_term_answer_gets_the_one_answer_rule(monkeypatch):
    """D-249's rule applies to entries arriving this way too."""
    async def fake_call(**kwargs):
        return _classification([
            ("Dorcas", "term", "Dorkas (eller: Dorcas)"),
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    g = G.FastGlossary(names=[], terms=[])
    await classify_candidates(
        _chapters(*(_ENTS[i] for i in range(12)), "Dorcas"), g, "m", "Swedish")
    assert g.terms[0].suggested_translation == "Dorkas"
    assert "Dorcas" in g.terms[0].description        # the gloss is kept, not lost


def _classification(rows):
    from app.glossary_candidates import CandidateClassification, CandidateEntry
    return CandidateClassification(entries=[
        CandidateEntry(source=s, kind=k, target_rendering=t) for s, k, t in rows
    ])


# ─── wiring ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_build_glossary_fast_runs_the_candidate_pass_before_the_top_up(
    monkeypatch,
):
    """Order matters: names the candidate pass adds must still be able to get a
    name form from the top-up that follows."""
    callers: list[str] = []

    async def fake_call(**kwargs):
        callers.append(kwargs["caller"])
        if kwargs["caller"] == "build_glossary_fast":
            return G.FastGlossary(names=[], terms=[])
        if kwargs["caller"] == "classify_candidates":
            return _classification([(_ENTS[i], "name", None) for i in range(4)])
        return G._NameRenderingTopUp(name_renderings=[
            G.NameRendering(source=_ENTS[i], target_rendering=_ENTS[i] + "x")
            for i in range(4)
        ])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    out = await G.build_glossary_fast(
        "sample", "m", "Swedish",
        chapters=_chapters(*(_ENTS[i] for i in range(12))),
    )

    assert callers == ["build_glossary_fast", "classify_candidates",
                       "top_up_name_renderings"]
    assert len(out.names) == 4
    assert len(out.name_renderings) == 4      # the added names got forms


@pytest.mark.asyncio
async def test_without_chapters_the_candidate_pass_is_skipped(monkeypatch):
    callers: list[str] = []

    async def fake_call(**kwargs):
        callers.append(kwargs["caller"])
        return G.FastGlossary(names=[], terms=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    await G.build_glossary_fast("sample", "m", "Swedish")
    assert "classify_candidates" not in callers


@pytest.mark.parametrize("path", ["cli/sidecar.py", "app/jobs.py"])
def test_every_pass1a_call_site_passes_chapters(path):
    """Pass 1a runs from three places and the candidate pass is silent without
    `chapters=`. Nothing else fails if a call site forgets it — the book simply
    gets a worse glossary — so it is asserted here rather than left to review."""
    import re
    from pathlib import Path as _P

    src = (_P(__file__).resolve().parent.parent / path).read_text(encoding="utf-8")
    calls = re.findall(r"await build_glossary_fast\((.*?)\n\s*\)", src, re.S)
    assert calls, f"no build_glossary_fast call found in {path}"
    for call in calls:
        assert "chapters=" in call, f"{path}: a Pass 1a call site omits chapters="


# ─── the merge is bounded ───────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_merge_is_bounded_against_the_extraction(monkeypatch):
    """Unbounded, the pass took 41 of the 60 rendered slots on *Casework* and
    displaced characters the extraction had found (§9.12). The bound keeps the
    change proportionate to what the extraction itself produced."""
    from app.glossary_candidates import _MAX_MERGED_RATIO

    many = [f"Cand{chr(97 + i // 26)}{chr(97 + i % 26)}".title() for i in range(60)]

    async def fake_call(**kwargs):
        return _classification([(n, "name", None) for n in many])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    g = G.FastGlossary(names=[f"Ext{chr(97 + i)}x" for i in range(26)]
                             + [f"Ex{chr(97 + i)}y" for i in range(14)], terms=[])
    added = await classify_candidates(
        [" ".join(f"of {n} and {n}" for n in many)], g, "m", "Swedish")

    assert added == int(40 * _MAX_MERGED_RATIO) == 20


@pytest.mark.asyncio
async def test_terms_survive_the_bound_before_bare_names(monkeypatch):
    """An entry carrying a target rendering does more for consistency than a
    bare name (D-248/D-249), so it is not the one truncated away. The offered
    set must exceed the budget or the bound never engages and this passes for
    no reason."""
    from app.glossary_candidates import _MIN_MERGE_BUDGET

    many = [f"Cand{chr(97 + i // 26)}{chr(97 + i % 26)}".title() for i in range(40)]

    async def fake_call(**kwargs):
        return _classification([(n, "name", None) for n in many]
                               + [("Zulu", "term", "Zuluform")])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    g = G.FastGlossary(names=[], terms=[])          # budget = the floor
    added = await classify_candidates(
        [" ".join(f"of {n} and {n}" for n in many + ["Zulu"])],
        g, "m", "Swedish")

    assert added == _MIN_MERGE_BUDGET               # the bound engaged
    assert [t.term for t in g.terms] == ["Zulu"]    # the term survived it
    assert len(g.names) == _MIN_MERGE_BUDGET - 1


@pytest.mark.asyncio
async def test_the_absolute_cap_applies_to_a_large_extraction(monkeypatch):
    from app.glossary_candidates import _MAX_MERGED

    many = [f"Cand{chr(97 + i // 26)}{chr(97 + i % 26)}".title() for i in range(120)]

    async def fake_call(**kwargs):
        return _classification([(n, "name", None) for n in many])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    g = G.FastGlossary(names=[f"Ext{i:03d}x" for i in range(400)], terms=[])
    added = await classify_candidates(
        [" ".join(f"of {n} and {n}" for n in many)], g, "m", "Swedish")

    assert added == _MAX_MERGED


@pytest.mark.asyncio
async def test_a_thin_extraction_still_gets_a_useful_number(monkeypatch):
    """The first version of the bound had no floor, and this is what it cost: a
    book whose extraction came back nearly empty — precisely where coverage
    matters most — was throttled to a single added entry."""
    from app.glossary_candidates import _MIN_MERGE_BUDGET

    async def fake_call(**kwargs):
        return _classification([(n, "name", None) for n in _ENTS])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    g = G.FastGlossary(names=["A", "B"], terms=[])          # a failed extraction
    added = await classify_candidates(_chapters(*_ENTS), g, "m", "Swedish")

    assert added == len(_ENTS)              # all of them: well under the floor
    assert _MIN_MERGE_BUDGET > 2


# ─── the naming policy reaches the classifier (session 201) ─────────────────
#
# The NAME/TERM split IS the keep-vs-translate decision: a TERM carries a target
# rendering, and _format_name_policy says an explicit glossary form outranks the
# policy. A classifier that has not been told the policy therefore answers, for
# up to _MAX_MERGED names per book, the question D-249 built name_policy to hand
# to the user — the same defect D-255/D-256 measured on the name-form top-up.

@pytest.mark.asyncio
@pytest.mark.parametrize("policy,marker", [
    ("preserve", "invented names keep their source form"),
    ("domesticate", "should receive the meaning of invented names"),
])
async def test_the_policy_reaches_the_classifier_prompt(monkeypatch, policy, marker):
    """A recorder, never a raising mock: classify_candidates catches every
    exception by design, so an assert inside the fake would be swallowed and the
    test would pass whatever the code did."""
    seen: list[str] = []

    async def fake_call(**kwargs):
        seen.append(kwargs["system_prompt"])
        return _classification([])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    await classify_candidates(
        _chapters(*(_ENTS[i] for i in range(12))),
        G.FastGlossary(names=[], terms=[]), "m", "Swedish",
        name_policy=policy)

    assert len(seen) == 1
    assert marker in seen[0], (
        f"the {policy} policy never reached the candidate classifier; it sorts "
        "names into NAMES vs TERMS and a TERM's rendering overrules the policy"
    )
    # The base instruction must survive alongside it, not be replaced by it.
    assert "DISCARD" in seen[0]


@pytest.mark.asyncio
async def test_auto_leaves_the_classifier_prompt_byte_identical(monkeypatch):
    """"Auto" must reproduce the pre-policy prompt exactly — a prefix-stable
    system prompt is also what keeps the provider cache warm across books."""
    seen: list[str] = []

    async def fake_call(**kwargs):
        seen.append(kwargs["system_prompt"])
        return _classification([])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    chapters = _chapters(*(_ENTS[i] for i in range(12)))
    for policy in (None, "", "auto"):
        await classify_candidates(chapters, G.FastGlossary(names=[], terms=[]),
                                  "m", "Swedish", name_policy=policy)

    assert len(set(seen)) == 1, "auto/None/'' must produce one prompt"
    assert "NAMING POLICY FOR THIS BOOK" not in seen[0]


@pytest.mark.asyncio
async def test_build_glossary_fast_forwards_the_policy_to_both_supplements(
    monkeypatch,
):
    """The plumbing this depends on: Pass 1a, the candidate pass and the
    name-form top-up must all be given the same policy. Two of the three had it;
    the classifier was the gap."""
    prompts: dict[str, str] = {}

    async def fake_call(**kwargs):
        prompts[kwargs["caller"]] = kwargs["system_prompt"]
        if kwargs["caller"] == "build_glossary_fast":
            # Three names with no forms: _RENDERING_TOPUP_MIN_MISSING is the
            # floor below which the top-up does not bother running at all.
            return G.FastGlossary(names=["Dorcas", "Corvian", "Thecla"], terms=[])
        if kwargs["caller"] == "classify_candidates":
            return _classification([])
        return G._NameRenderingTopUp(name_renderings=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    await G.build_glossary_fast(
        "book text", "m", "Swedish",
        name_policy="preserve",
        chapters=_chapters(*(_ENTS[i] for i in range(12))),
    )

    assert set(prompts) == {"build_glossary_fast", "classify_candidates",
                            "top_up_name_renderings"}
    for caller, prompt in prompts.items():
        assert "NAMING POLICY FOR THIS BOOK" in prompt, (
            f"{caller} was not told the book's naming policy"
        )
