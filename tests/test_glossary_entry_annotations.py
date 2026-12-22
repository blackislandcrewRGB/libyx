"""`strip_entry_annotations` — the source side of "one quotable string per entry".

An entry's `term`, and each string in `names`, is matched against the book
verbatim: by the render floor (`translator._RENDER_OCCURRENCE_FLOOR`), by the
review editor's ranking, by every occurrence count. So a value carrying an
editorial note matches nothing at all, and the entry is dropped from the prompt
it was paid for.

MEASURED over a 72-book library (docs/GLOSSARY_ZERO_COUNTS_INVESTIGATION.md §5):
203 of 8 097 entries carry a note and 48 of them count zero, against 4.1 % for
the library as a whole.

The refusals are tested as hard as the rules. Each of them was measured, and
each looks obviously right until it is counted — see the block comment above
`_TRAILING_NOTE`.
"""
from __future__ import annotations

import pytest

from app.glossary import (
    FastGlossary,
    TermEntry,
    _split_source_note,
    strip_entry_annotations,
)


def _glossary(*, names=None, terms=None) -> FastGlossary:
    return FastGlossary.model_validate({
        "names": list(names or []),
        "terms": [t if isinstance(t, dict) else t for t in (terms or [])],
        "idiomatic_phrases": [],
        "name_renderings": [],
    })


def _term(term: str, description: str = "", form: str | None = None) -> dict:
    return {"term": term, "description": description,
            "suggested_translation": form}


# ─── the split itself ────────────────────────────────────────────────────────

@pytest.mark.parametrize("value,head,notes", [
    # the two rules that ship
    ("station wagon (creature)", "station wagon", ["creature"]),
    ("Vincula (“house of chains”)", "Vincula", ["house of chains"]),
    ("Artificial Intelligence (AI)", "Artificial Intelligence", ["AI"]),
    ("Asleep / Sleepwalking", "Asleep", ["Sleepwalking"]),
    ("Waking up / Awareness / Presence", "Waking up",
     ["Awareness", "Presence"]),
    # both at once, and the trailing note is stripped before the slash split so
    # it cannot be mistaken for one of the alternatives
    ("Watcher / Witness (the observer)", "Watcher",
     ["Witness", "the observer"]),
    # MEASURED AND REFUSED — each of these must come back untouched
    ("bull/bulls", "bull/bulls", []),                    # unspaced slash
    ("07/14/89", "07/14/89", []),                        # ...and why
    ("social media/Instagram", "social media/Instagram", []),
    ("the Consumer", "the Consumer", []),                # leading article
    ("The Black Swan", "The Black Swan", []),            # ...and why
    ("Three Northern Poets: Translations", "Three Northern Poets: Translations",
     []),                                                # colon tail
    # a value that is ONLY a note keeps itself: there is no head to promote
    ("(a torturer)", "(a torturer)", []),
    # a parenthetical that is not trailing is part of the string
    ("Ménage (Blue) of the Dimarchi", "Ménage (Blue) of the Dimarchi", []),
    ("", "", []),
])
def test_split_source_note(value, head, notes):
    assert _split_source_note(value) == (head, notes)


# ─── terms: the note joins the description ───────────────────────────────────

def test_a_term_keeps_its_head_and_files_the_note():
    g = _glossary(terms=[_term("station wagon (creature)", "The car.", "herrgårdsvagn")])
    assert strip_entry_annotations(g) == {"terms": 1}
    assert g.terms[0].term == "station wagon"
    assert g.terms[0].description == "The car. creature"
    # the answer side is untouched — that is normalize_term_answers' field
    assert g.terms[0].suggested_translation == "herrgårdsvagn"


def test_a_term_with_no_description_gets_one_from_its_note():
    g = _glossary(terms=[_term("Vincula (house of chains)", "")])
    strip_entry_annotations(g)
    assert g.terms[0].description == "house of chains"


def test_a_clean_term_is_left_byte_identical():
    g = _glossary(terms=[_term("Fragilista", "One who denies fragility.")])
    assert strip_entry_annotations(g) == {}
    assert g.terms[0].term == "Fragilista"
    assert g.terms[0].description == "One who denies fragility."


# ─── names: the note is promoted or discarded, never filed ───────────────────

def test_a_name_shaped_note_becomes_a_second_name():
    g = _glossary(names=["Zip (Charlie)"])
    assert strip_entry_annotations(g) == {"names": 1}
    assert g.names == ["Zip", "Charlie"]


def test_an_acronym_is_name_shaped():
    g = _glossary(names=["Artificial Intelligence (AI)"])
    strip_entry_annotations(g)
    assert g.names == ["Artificial Intelligence", "AI"]


@pytest.mark.parametrize("value,expected", [
    # lowercase opener — a gloss, not a name
    ("Odo (a torturer)", ["Odo"]),
    ("station wagon (creature)", ["station wagon"]),
    # too long to be a name: four words
    ("Classical (as opposed to Romantic)", ["Classical"]),
])
def test_a_note_that_is_not_name_shaped_is_discarded(value, expected):
    g = _glossary(names=[value])
    strip_entry_annotations(g)
    assert g.names == expected


def test_a_promoted_name_is_deduped_against_the_names_already_there():
    g = _glossary(names=["Artificial Intelligence (AI)", "AI"])
    strip_entry_annotations(g)
    assert g.names == ["Artificial Intelligence", "AI"]


def test_every_alternative_of_a_slashed_name_is_kept():
    # No name-shape test on this rule: the parts came out of `names`, so they
    # are all claimed to be names, and a lowercase one is not evidence of a gloss.
    g = _glossary(names=["Watcher / Witness"])
    strip_entry_annotations(g)
    assert g.names == ["Watcher", "Witness"]


def test_names_are_left_alone_when_nothing_fires():
    g = _glossary(names=["Bandeirante", "El Dorado"])
    assert strip_entry_annotations(g) == {}
    assert g.names == ["Bandeirante", "El Dorado"]


# ─── the invariants ──────────────────────────────────────────────────────────

def test_name_renderings_are_never_touched():
    """D-256: a manufactured instruction on this field measured WORSE than none
    (0.068 -> 0.153). A rule unmeasured on `name_renderings` does not get to run
    there because the shape looks similar."""
    g = FastGlossary.model_validate({
        "names": [], "terms": [], "idiomatic_phrases": [],
        "name_renderings": [{"source": "Zip (Charlie)",
                             "target_rendering": "Зип"}],
    })
    assert strip_entry_annotations(g) == {}
    assert g.name_renderings[0].source == "Zip (Charlie)"


def test_running_twice_changes_nothing_the_second_time():
    g = _glossary(names=["Zip (Charlie)"],
                  terms=[_term("station wagon (creature)", "The car.")])
    first = strip_entry_annotations(g)
    before = (list(g.names), g.terms[0].term, g.terms[0].description)
    assert strip_entry_annotations(g) == {}
    assert first
    assert (list(g.names), g.terms[0].term, g.terms[0].description) == before


def test_an_entry_that_is_only_a_note_is_not_emptied():
    """Reducing an entry to "" would delete it from the prompt AND from the
    editor, which is strictly worse than an entry that matches nothing."""
    g = _glossary(names=["(unnamed)"], terms=[_term("(see above)", "x")])
    strip_entry_annotations(g)
    assert g.names == ["(unnamed)"]
    assert g.terms[0].term == "(see above)"


def test_the_count_reports_entries_changed_not_notes_removed():
    g = _glossary(names=["A (B)", "C (D)", "Plain"],
                  terms=[_term("E (F)", "")])
    assert strip_entry_annotations(g) == {"names": 2, "terms": 1}


# ─── it runs where the extraction ends, on both paths ────────────────────────

def test_realtime_runs_it_at_the_end_of_the_extraction():
    """`build_glossary_fast` must call it AFTER the candidate pass and the term
    pass, or the entries those add keep their notes. Anchored on the source so a
    future reorder that moves it above them fails here."""
    import inspect

    from app import glossary as mod

    src = inspect.getsource(mod.build_glossary_fast)
    strip_at = src.index("strip_entry_annotations")
    # Every pass that can ADD a term or a name. Asserted present rather than
    # skipped-if-absent: a renamed pass must fail this test loudly, because a
    # silently-empty sweep is how the ordering it protects would drift.
    for later_writer in ("classify_candidates", "term_pass",
                         "top_up_name_renderings", "top_up_term_forms"):
        assert later_writer in src, f"{later_writer} is no longer called here"
        assert src.index(later_writer) < strip_at, (
            f"{later_writer} adds entries after the annotation strip")


def test_the_batch_chain_persists_names_from_its_last_stage():
    """The closing stage rewrote `terms` and `name_renderings` only. That could
    not matter while it did nothing but `drop_inert_name_renderings`; it is the
    extraction's last stage, so a change it makes to `names` has nowhere else to
    go."""
    import inspect

    from app import glossary_batch as mod

    src = inspect.getsource(mod._apply_topups)
    assert 'upgraded["names"]' in src
    assert src.index("strip_entry_annotations") < src.index('upgraded["names"]')
