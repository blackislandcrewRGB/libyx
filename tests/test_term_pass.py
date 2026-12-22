"""The chunked term pass.

MEASURED (LONG_SERIES_SCALE_INVESTIGATION.md §11, *Orchards of the Moon*,
claude-haiku-4-5, EN→PT-BR): the broad Pass 1a ask returned 38 terms with 21
renderings; a terms-only ask over the same 128 722 characters returned **73 with
71 renderings**. The same narrow ask over 3.4× the text collapsed to 21 — so the
degradation is a property of how much text is in one prompt, not of how broad the
question is, and the answer is slices rather than a bigger slice.

Two guards carry the design and each has a measurement behind it:
`test_the_exclusion_is_strings_not_a_category` (a category exclusion would lose
`Moon's Spawn`, the best thing Pass 1a produces) and
`test_a_keep_as_written_answer_is_stored_as_a_blank` (D-256).
"""
from __future__ import annotations

import pytest

import app.term_pass as TP
from app.glossary import FastGlossary, TermEntry
from app.term_pass import _plural_twins, chunk_prose, run_term_pass


def _glossary(names=(), terms=()):
    return FastGlossary(
        names=list(names),
        terms=[TermEntry(term=t, description="d") for t in terms],
    )


def _returns(*per_chunk):
    """Patch the LLM call to return these entries, one list per slice."""
    calls = {"n": 0, "prompts": [], "content": []}

    async def fake(**kwargs):
        i = calls["n"]
        calls["n"] += 1
        calls["prompts"].append(kwargs["system_prompt"])
        calls["content"].append(kwargs["user_content"])
        rows = per_chunk[i] if i < len(per_chunk) else []
        return TP._TermPassResult(terms=[
            TP._TermPassEntry(term=t, description="d", suggested_translation=f)
            for t, f in rows
        ])

    return fake, calls


# ─── slicing ────────────────────────────────────────────────────────────────

def test_chapters_are_grouped_not_split():
    """Chapter boundaries, not character offsets: a slice starting mid-sentence
    asks the model to judge terminology it has no context for."""
    chapters = ["a" * 40_000, "b" * 40_000, "c" * 40_000, "d" * 40_000]
    chunks = chunk_prose(chapters, chunk_chars=100_000)
    assert len(chunks) == 2
    assert chunks[0].count("a") == 40_000 and chunks[0].count("b") == 40_000
    assert "".join(chunks).count("c") == 40_000


def test_a_chapter_larger_than_the_budget_becomes_its_own_slice():
    chunks = chunk_prose(["x" * 300_000, "y" * 1_000], chunk_chars=130_000)
    assert len(chunks) == 2
    assert len(chunks[0]) == 300_000


def test_blank_chapters_are_skipped():
    assert chunk_prose(["", "   ", "real text"], chunk_chars=100) == ["real text"]


def test_no_chapters_is_no_slices():
    assert chunk_prose([]) == []


# ─── the plural fold ────────────────────────────────────────────────────────

def test_plural_twins_covers_the_measured_pairs():
    """The run that motivated this module returned `Warren`/`Warrens`,
    `Hound`/`Hounds` and `Ascendant`/`Ascendants` — three pairs in the visible
    sample, each spending two of the prompt's 40 term slots on one thing."""
    assert "warrens" in _plural_twins("warren")
    assert "warren" in _plural_twins("warrens")
    assert "hounds" in _plural_twins("hound")
    assert "ascendant" in _plural_twins("ascendants")
    assert "company" in _plural_twins("companies")


# ─── the ask ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_exclusion_is_strings_not_a_category(monkeypatch):
    """The load-bearing guard.

    "Ignore proper nouns" would lose exactly the class that belongs in TERMS —
    `Moon's Spawn`, `The Bridgeburners`, an inn called `The Black Swan` — which
    is D-248 Exp 3's routing behaviour and the most valuable thing Pass 1a
    produces. The prompt must list actual strings and say so.
    """
    fake, calls = _returns([])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    await run_term_pass(["chapter text"], _glossary(names=["Whiskeyjack"]),
                        "m", "Swedish")
    prompt = calls["prompts"][0]
    assert "Whiskeyjack" in prompt
    assert "list of strings, not a category" in prompt


@pytest.mark.asyncio
async def test_every_slice_is_sent(monkeypatch):
    fake, calls = _returns([("A", "Aa")], [("B", "Bb")], [("C", "Cc")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    chapters = ["x" * 120_000, "y" * 120_000, "z" * 120_000]
    added = await run_term_pass(chapters, _glossary(), "m", "Swedish")
    assert calls["n"] == 3
    assert added == 3


@pytest.mark.asyncio
async def test_the_slice_count_is_bounded(monkeypatch):
    fake, calls = _returns()
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    chapters = ["x" * 129_000 for _ in range(TP._MAX_CHUNKS + 5)]
    await run_term_pass(chapters, _glossary(), "m", "Swedish")
    assert calls["n"] == TP._MAX_CHUNKS


# ─── what it stores ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_new_terms_are_appended_with_their_renderings(monkeypatch):
    fake, _ = _returns([("Soletaken", "Transformista"), ("D'ivers", "Dispersor")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(terms=["Warren"])
    assert await run_term_pass(["text"], g, "m", "Portuguese (Brazil)") == 2
    assert [t.term for t in g.terms] == ["Warren", "Soletaken", "D'ivers"]
    assert g.terms[1].suggested_translation == "Transformista"


@pytest.mark.asyncio
async def test_an_entry_already_in_the_glossary_is_dropped(monkeypatch):
    """A held term and an un-promotable name both stay out of `added`.

    `Whiskeyjack` comes back with no target form ON PURPOSE. With one it is a
    promotion candidate (see the D section below), and this test then passes
    only because a single promotion out of a one-name list trips the share
    backstop — asserting a bound instead of the block set. Found by mutating
    that backstop off and watching this test go red for the wrong reason."""
    fake, _ = _returns([("Warren", "Refúgio"), ("Whiskeyjack", None), ("New", "Ny")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Whiskeyjack"], terms=["Warren"])
    assert await run_term_pass(["text"], g, "m", "Swedish") == 1
    assert [t.term for t in g.terms] == ["Warren", "New"]
    assert g.names == ["Whiskeyjack"]


@pytest.mark.asyncio
async def test_a_plural_of_a_known_term_is_dropped(monkeypatch):
    fake, _ = _returns([("Warrens", "Refúgios"), ("Hounds", "Cães")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(terms=["Warren"])
    assert await run_term_pass(["text"], g, "m", "Swedish") == 1
    assert [t.term for t in g.terms] == ["Warren", "Hounds"]


@pytest.mark.asyncio
async def test_a_plural_of_something_this_pass_just_added_is_dropped(monkeypatch):
    fake, _ = _returns([("Hound", "Cão"), ("Hounds", "Cães")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary()
    assert await run_term_pass(["text"], g, "m", "Swedish") == 1
    assert [t.term for t in g.terms] == ["Hound"]


@pytest.mark.asyncio
async def test_a_keep_as_written_answer_is_stored_as_a_blank(monkeypatch):
    """D-256, one module over. A rendering identical to the source is a
    keep-vs-translate decision, and that belongs to name_policy and the user.
    Stored as a blank it reads downstream as "(preserve exactly)", which is the
    behaviour §9.14 measured as staying consistent."""
    fake, _ = _returns([("Otataral", "Otataral"), ("Warren", "warren"),
                        ("Deck", "Baralho")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary()
    await run_term_pass(["text"], g, "m", "Portuguese (Brazil)")
    forms = {t.term: t.suggested_translation for t in g.terms}
    assert forms["Otataral"] is None
    assert forms["Warren"] is None
    assert forms["Deck"] == "Baralho"


@pytest.mark.asyncio
async def test_nothing_bounds_what_one_slice_may_contribute(monkeypatch):
    """The replacement for `test_the_total_added_is_bounded`, and the point of
    the change it pins: an entry ceiling used to cut the answer off at 400.

    It bounded READING, not keeping — a `break` out of the slice loop — and
    slices run front to back, so it always dropped the end of the book. What
    bounds this now is the slice cap, the model's own answer size, and the
    occurrence floor downstream, none of which throw away the last chapters."""
    fake, _ = _returns([(f"T{i}", f"F{i}") for i in range(450)])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary()
    assert await run_term_pass(["text"], g, "m", "Swedish") == 450


@pytest.mark.asyncio
async def test_a_full_early_slice_does_not_stop_the_later_ones(monkeypatch):
    """The defect itself, in miniature. The first slice alone returns more than
    the old ceiling; the last slice carries the entry only the end of the book
    could have — a late coinage, which is the class this pass exists for.

    MEASURED on a real run (docs/TERM_PASS_BOUNDS_INVESTIGATION.md §2): *Orchards
    of the Moon* logged "stopping at slice 10 of 11 — 400 entries added"."""
    fake, calls = _returns(
        [(f"T{i}", f"F{i}") for i in range(420)],
        [("Soletaken", "Transformista")],
        [("Otataral", "")],
    )
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    chapters = ["x" * 120_000, "y" * 120_000, "z" * 120_000]
    g = _glossary()
    added = await run_term_pass(chapters, g, "m", "Swedish")
    assert calls["n"] == 3, "a full early slice stopped the pass reading the book"
    assert added == 422
    assert g.terms[-1].term == "Otataral", \
        "the last slice's entry is missing — the end of the book was dropped"


@pytest.mark.asyncio
async def test_the_run_reports_the_two_causes_of_a_dropped_proposal(
    monkeypatch, caplog,
):
    """The instrument for the open question this module cannot otherwise answer:
    the ALREADY COVERED listing is built once and never learns what the pass
    itself finds, so a late slice may spend its answer restating earlier ones.
    `blocked` drops those silently — correct, and it left the waste invisible.

    Split by CAUSE, because only one of the three is that question. `Warren` was
    on the list the model was handed and came back anyway: prompt adherence, and
    D-276 says to expect some. `Hounds` is a plural of what slice 1 produced —
    the model could not have known, because the list never learns. Only the last
    number decides whether rebuilding the list per slice (and losing the prompt
    cache with it) buys anything.

    Pinned because a counter nobody asserts is a counter that quietly stops
    counting — and this one exists to be read once, on a real book, months from
    now."""
    fake, _ = _returns(
        [("Hound", "Cão"), ("Warren", "x")],        # Warren: on the list we sent
        [("Hounds", "Cães"), ("Deck", "Baralho")],  # Hounds: slice 1 found it
    )
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(terms=["Warren"])
    with caplog.at_level("INFO", logger="app.term_pass"):
        added = await run_term_pass(
            ["x" * 120_000, "y" * 120_000], g, "m", "Swedish")
    assert added == 2
    line = [r.getMessage() for r in caplog.records if "→ +" in r.getMessage()]
    assert line, caplog.text
    assert ("4 proposed → 2 new, 0 routed from names, "
            "1 already on the list we sent, "
            "0 already held but not sent, "
            "1 already found by an earlier slice") in line[0], line[0]


@pytest.mark.asyncio
async def test_the_counts_add_up(monkeypatch, caplog):
    """An unexplained remainder is how a counter starts lying without anyone
    noticing, so a malformed proposal gets its own bucket rather than being
    filed under one of the three that carry a meaning."""
    fake, _ = _returns([("Hound", "Cão"), ("", "x"), ("Hound", "y"), ("Deck", "B")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    with caplog.at_level("INFO", logger="app.term_pass"):
        await run_term_pass(["text"], _glossary(), "m", "Swedish")
    line = [r.getMessage() for r in caplog.records if "→ +" in r.getMessage()][0]
    assert ("4 proposed → 2 new, 0 routed from names, "
            "0 already on the list we sent, "
            "0 already held but not sent, "
            "1 already found by an earlier slice, 1 blank") in line, line


# ─── P4: the counter must not credit the model with a list it never saw ─────


@pytest.mark.asyncio
async def test_an_entry_past_the_cap_is_not_counted_as_prompt_disregard(
        monkeypatch, caplog):
    """`listed` used to be built from every known entry, while the prompt is
    capped at `_MAX_EXCLUSIONS`. An entry past the cut-off that came back was
    filed as "the model ignored our list" — the number this instrument exists to
    weigh against the stale-list waste, inflated by entries the model never saw.

    Uses names, because `_display_exclusions` puts names first: term #1 here is
    the one pushed past the cut."""
    monkeypatch.setattr(TP, "_MAX_EXCLUSIONS", 3)
    fake, calls = _returns([("Deck", "Baralho")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "Whiskeyjack"], terms=["Deck"])
    with caplog.at_level("INFO", logger="app.term_pass"):
        added = await run_term_pass(["text"], g, "m", "Swedish")

    assert "Deck" not in calls["prompts"][0], \
        "the test does not exercise the cap — Deck reached the prompt"
    assert added == 0, "a held entry must still not be added twice"
    line = [r.getMessage() for r in caplog.records if "nothing new" in r.getMessage()][0]
    assert "0 already on the list we sent" in line, line
    assert "1 already held but not sent" in line, line


@pytest.mark.asyncio
async def test_a_rendering_only_source_is_not_counted_as_prompt_disregard(
        monkeypatch, caplog):
    """The second half of the same skew, and it needs no cap to fire:
    `known_entries` holds `name_renderings` sources, `_display_exclusions` never
    sends them. Every book with renderings had this one."""
    from app.glossary import NameRendering

    fake, calls = _returns([("Moon's Spawn", "Månens yngel")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary()
    g.name_renderings = [NameRendering(source="Moon's Spawn",
                                       target_rendering="Månens yngel")]
    with caplog.at_level("INFO", logger="app.term_pass"):
        await run_term_pass(["text"], g, "m", "Swedish")

    assert "Moon's Spawn" not in calls["prompts"][0], \
        "the rendering source reached the prompt — re-check this test"
    line = [r.getMessage() for r in caplog.records if "nothing new" in r.getMessage()][0]
    assert "0 already on the list we sent" in line, line
    assert "1 already held but not sent" in line, line


@pytest.mark.asyncio
async def test_the_cap_says_so_when_it_bites(monkeypatch, caplog):
    """The chunk cap above logs when it trims; this one did not. A cap that
    trims in silence reads downstream as "everything was covered" — the repo's
    own no-silent-caps rule, and the reason D-300's two dead caps went years
    without anyone knowing which was load-bearing."""
    monkeypatch.setattr(TP, "_MAX_EXCLUSIONS", 2)
    fake, _ = _returns([])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "Whiskeyjack"])
    with caplog.at_level("INFO", logger="app.term_pass"):
        await run_term_pass(["text"], g, "m", "Swedish")
    assert any("exclusion list capped at 2 of 3" in r.getMessage()
               for r in caplog.records), caplog.text


@pytest.mark.asyncio
async def test_a_list_that_fits_logs_no_cap(monkeypatch, caplog):
    """The mirror. A cap notice on every ordinary run is noise, and noise is
    what makes the real one unreadable."""
    fake, _ = _returns([])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    with caplog.at_level("INFO", logger="app.term_pass"):
        await run_term_pass(["text"], _glossary(names=["Rake"]), "m", "Swedish")
    assert not any("exclusion list capped" in r.getMessage()
                   for r in caplog.records), caplog.text


@pytest.mark.asyncio
async def test_the_block_set_still_covers_everything_held(monkeypatch):
    """The half that must NOT narrow. `listed` is what we told the model;
    `blocked` is what we hold, and it is what keeps a duplicate out of the
    glossary. Narrowing `blocked` to the sent list would have turned a
    bookkeeping fix into a data bug — the same entry twice in the file.

    Both re-proposals here are TERMS, deliberately. This used to use a name for
    the held-but-not-sent case, which stopped testing `blocked` the moment
    variant D gave a returned name a second possible outcome: promotion. A test
    whose subject can leave by a door it was not written for is a test that
    passes for the wrong reason."""
    monkeypatch.setattr(TP, "_MAX_EXCLUSIONS", 1)
    fake, calls = _returns([("Warren", "x"), ("Deck", "y")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake"], terms=["Deck", "Warren"])
    added = await run_term_pass(["text"], g, "m", "Swedish")
    assert "Warren" not in calls["prompts"][0], \
        "the test does not exercise the cap — Warren reached the prompt"
    assert added == 0, "an entry the glossary already holds was added again"
    assert [t.term for t in g.terms] == ["Deck", "Warren"]


# ─── D: the pass sorts, not just finds ──────────────────────────────────────
#
# Pass 1a no longer decides NAME vs TERM, so a proper noun whose sense the reader
# must receive arrives here filed as a name. A name handed back WITH a usable
# target form is the sorting verdict — before variant D it was counted as a
# duplicate and dropped, rendering and all (D-302: 305 of 545 proposals).
#
# Three names in every fixture below, and that is not padding: `_apply_promotions`
# refuses to move more than half the list, so a single promotion out of one or
# two names is legitimately blocked by the backstop and would make these tests
# pass for the wrong reason.

@pytest.mark.asyncio
async def test_a_name_returned_with_a_form_is_routed_into_terms(monkeypatch):
    """The mechanism. `The Black Swan` reaches this pass as a name because Pass
    1a no longer sorts; only a TERM can carry the rendering that keeps it
    consistent, and on a Latin-script target the bare NAMES list does not even
    reach the translation prompt (D-244/D-267)."""
    fake, _ = _returns([("The Black Swan", "Svarta Svanen")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "The Black Swan"])
    added = await run_term_pass(["text"], g, "m", "Swedish")

    assert added == 0, "a routed name is not a new term — it is a re-sort"
    assert [t.term for t in g.terms] == ["The Black Swan"]
    assert g.terms[0].suggested_translation == "Svarta Svanen"
    assert g.names == ["Rake", "Tattersail"], \
        "the name stayed in NAMES too — the same entity in two fields"


@pytest.mark.asyncio
async def test_a_name_offered_without_a_form_stays_a_name(monkeypatch):
    """Promotion buys exactly one thing: the rendering channel. An entry with
    nothing in it buys nothing, and moving it would only cost the NAMES list an
    entry."""
    fake, _ = _returns([("The Black Swan", None)])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "The Black Swan"])
    await run_term_pass(["text"], g, "m", "Swedish")

    assert g.terms == []
    assert "The Black Swan" in g.names


@pytest.mark.asyncio
async def test_a_keep_as_is_answer_on_a_name_does_not_move_it(monkeypatch):
    """D-256, third time in this module. A rendering identical to the source is
    a keep-vs-translate decision, and manufacturing those measured WORSE than
    saying nothing (0.153 vs 0.068 mixed renderings)."""
    fake, _ = _returns([("Bear Tower", "bear tower")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "Bear Tower"])
    await run_term_pass(["text"], g, "m", "Swedish")

    assert g.terms == []
    assert "Bear Tower" in g.names


@pytest.mark.asyncio
async def test_a_name_answered_with_commentary_stays_a_name(monkeypatch):
    """MEASURED on the cheap tier: `Matachin Tower` came back as 190 characters
    of justification. Unusable as a frozen form — and unusable is worse than
    absent, because it displaces the name from NAMES."""
    fake, _ = _returns([("Matachin Tower", "T" + "h" * 60)])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "Matachin Tower"])
    await run_term_pass(["text"], g, "m", "Swedish")

    assert g.terms == []
    assert "Matachin Tower" in g.names


@pytest.mark.asyncio
async def test_the_share_backstop_refuses_a_wholesale_re_sort(monkeypatch):
    """`name_routing`'s rule, verbatim: a run that wants to re-sort most of a
    book's names has misunderstood the book. All or nothing — a partial apply
    would keep whichever half the loop reached first, which is position, not
    merit."""
    fake, _ = _returns([("A House", "Ett hus"), ("B House", "Ett hus till"),
                        ("C House", "Ett tredje hus")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["A House", "B House", "C House", "Rake"])
    await run_term_pass(["text"], g, "m", "Swedish")

    assert g.terms == []
    assert len(g.names) == 4


@pytest.mark.asyncio
async def test_a_promoted_name_takes_its_rendering_entry_with_it(monkeypatch):
    """This pass runs BEFORE `top_up_name_renderings`, so nothing downstream
    will create a rendering for a promoted entry — but Pass 1a may already have,
    and on a non-Latin target that leaves one entity carrying two instructions
    that can disagree. D-280 is the same lesson from the other direction."""
    from app.glossary import NameRendering

    fake, _ = _returns([("The Black Swan", "Чёрный лебедь")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "The Black Swan"])
    g.name_renderings = [
        NameRendering(source="The Black Swan", target_rendering="Блэк Свон"),
        NameRendering(source="Rake", target_rendering="Рейк"),
    ]
    await run_term_pass(["text"], g, "m", "Russian")

    assert [r.source for r in g.name_renderings] == ["Rake"]
    assert g.terms[0].suggested_translation == "Чёрный лебедь"


@pytest.mark.asyncio
async def test_a_promoted_name_is_not_promoted_twice(monkeypatch):
    """The name stays in `blocked` for the rest of the run — it has to, or the
    later slices stop recognising it — so the second slice must be turned away
    by `promoted_keys` rather than by `blocked`."""
    fake, _ = _returns([("The Black Swan", "Svarta Svanen")],
                       [("The Black Swan", "Svarta Svanen")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "The Black Swan"])
    await run_term_pass(["x" * 120_000, "y" * 120_000], g, "m", "Swedish")

    assert [t.term for t in g.terms] == ["The Black Swan"]


@pytest.mark.asyncio
async def test_the_names_list_is_offered_as_a_door_not_a_wall(monkeypatch):
    """The prompt half. D-276 measured an exclusion clause inert 13/13, so this
    is a bonus and the code is the mechanism — but a header that still told the
    model to suppress these would be actively working against the pass."""
    fake, calls = _returns([])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake"], terms=["Deck"])
    await run_term_pass(["text"], g, "m", "Swedish")
    prompt = calls["prompts"][0]

    assert "Rake" in prompt and "Deck" in prompt
    # The terms half keeps the wall…
    assert "do not return these" in prompt.lower()
    # …the names half is a door, with the person-name carve-out stated.
    assert "ONLY if it is built from ordinary words" in prompt
    assert "A person's name is a label" in prompt


@pytest.mark.asyncio
async def test_the_log_line_reports_the_routing_channel(monkeypatch, caplog):
    """A counter nobody asserts is a counter that quietly stops counting. The
    declines are the reading that separates "the model has nothing to route"
    from "the model is answering in a shape the guards reject" — and only one of
    those two is a reason to revisit the prompt."""
    fake, _ = _returns([("The Black Swan", "Svarta Svanen"),
                        ("Bear Tower", None),
                        ("Matachin Tower", "T" + "h" * 60)])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "The Black Swan",
                         "Bear Tower", "Matachin Tower"])
    with caplog.at_level("INFO", logger="app.term_pass"):
        await run_term_pass(["text"], g, "m", "Swedish")

    line = [r.getMessage() for r in caplog.records if "routed from names" in r.getMessage()]
    assert line, caplog.text
    assert "3 proposed → 0 new, 1 routed from names" in line[0], line[0]
    assert "1 name(s) offered no form, 1 answered with commentary" in line[0], line[0]


@pytest.mark.asyncio
async def test_a_term_the_glossary_already_holds_is_not_promotable(monkeypatch):
    """Promotion matches `names` only. A held TERM coming back is what it always
    was — a duplicate — and routing it anywhere would write the same entry into
    the file twice."""
    fake, _ = _returns([("Warren", "Refúgio")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "Whiskeyjack"], terms=["Warren"])
    added = await run_term_pass(["text"], g, "m", "Swedish")

    assert added == 0
    assert [t.term for t in g.terms] == ["Warren"]
    assert len(g.names) == 3


@pytest.mark.asyncio
async def test_promotion_matches_the_exact_spelling_only(monkeypatch):
    """`_dedupe_keys` folds articles and plurals because a wrong guess there
    costs one repeated entry. This is a MOVE — a wrong guess gets a character's
    name translated in every chapter — so it matches exactly and nothing else."""
    fake, _ = _returns([("Bear Towers", "Björntornen")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(names=["Rake", "Tattersail", "Bear Tower"])
    await run_term_pass(["text"], g, "m", "Swedish")

    assert "Bear Tower" in g.names, "a plural match moved the singular"
    assert g.terms == [], "the plural was blocked as a duplicate, as it should be"


# ─── it must never break a run ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_one_failed_slice_does_not_stop_the_rest(monkeypatch):
    calls = {"n": 0}

    async def flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("provider hiccup")
        return TP._TermPassResult(terms=[
            TP._TermPassEntry(term="Later", description="d",
                              suggested_translation="Senare")])

    monkeypatch.setattr("app.glossary._call_json_schema", flaky)
    g = _glossary()
    added = await run_term_pass(["x" * 120_000, "y" * 120_000], g, "m", "Swedish")
    assert calls["n"] == 2
    assert added == 1


@pytest.mark.asyncio
async def test_no_prose_is_a_no_op(monkeypatch):
    async def boom(**kwargs):
        raise AssertionError("should not be called")

    monkeypatch.setattr("app.glossary._call_json_schema", boom)
    assert await run_term_pass([], _glossary(), "m", "Swedish") == 0


# ─── the gate ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_build_glossary_fast_leaves_it_off_by_default(monkeypatch):
    """One call per ~130k characters means a doorstopper is ten. Spending that
    is the caller's decision."""
    import app.glossary as G

    ran = False

    async def spy(*a, **k):
        nonlocal ran
        ran = True
        return 0

    async def fake_pass1a(**kwargs):
        return FastGlossary(names=[], terms=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_pass1a)
    monkeypatch.setattr(G, "classify_candidates", lambda *a, **k: _zero())
    monkeypatch.setattr(G, "top_up_name_renderings", lambda *a, **k: _zero())
    monkeypatch.setattr(G, "top_up_term_forms", lambda *a, **k: _zero())
    monkeypatch.setattr("app.term_pass.run_term_pass", spy)

    await G.build_glossary_fast("t", "m", "Swedish", chapters=["c"])
    assert ran is False

    await G.build_glossary_fast("t", "m", "Swedish", chapters=["c"], deep_terms=True)
    assert ran is True


async def _zero():
    return 0


# ─── the article fold ───────────────────────────────────────────────────────
#
# MEASURED on the end-to-end run: 6 of 288 terms were one leading article apart
# from another entry — `the Rope` beside `Rope`, `the Imperial Warren` beside
# `Imperial Warren`. Same cost as the plural pairs: two of the prompt's 40 term
# slots spent saying one thing.

def test_dedupe_keys_folds_article_and_plural_together():
    keys = TP._dedupe_keys("the Rope")
    assert "rope" in keys and "the rope" in keys and "ropes" in keys
    assert "warren" in TP._dedupe_keys("the Warrens")


@pytest.mark.asyncio
async def test_an_article_variant_of_a_known_term_is_dropped(monkeypatch):
    fake, _ = _returns([("the Rope", "a Corda"), ("Genuinely New", "Novo")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary(terms=["Rope"])
    assert await run_term_pass(["text"], g, "m", "Portuguese (Brazil)") == 1
    assert [t.term for t in g.terms] == ["Rope", "Genuinely New"]


@pytest.mark.asyncio
async def test_an_article_variant_of_something_just_added_is_dropped(monkeypatch):
    fake, _ = _returns([("the Imperial Warren", "o Warren Imperial"),
                        ("Imperial Warren", "Warren Imperial")])
    monkeypatch.setattr("app.glossary._call_json_schema", fake)
    g = _glossary()
    assert await run_term_pass(["text"], g, "m", "Portuguese (Brazil)") == 1
