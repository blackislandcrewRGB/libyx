"""A glossary a person wrote, and why the occurrence filter must not touch it.

Two changes, one idea. Libyx already had every part of "bring your own glossary"
except a door: `_save_glossary_impl` accepts a schema-valid glossary for a book
that has none, and `translate_book_job` reads the on-disk glossary through a bare
`existing_valid_glossary()` — `glossary_mode="off"` has never meant "use no
glossary", only "run no extraction". So Auto-glossary off plus a hand-written
list already sends the list and charges nothing to build it.

The filter is what would have made that quietly not work. D-253 drops entries
occurring 0–1 times in the book, because a term used once cannot be rendered
*inconsistently*. Sound for a list a model produced by guessing at what mattered;
wrong for a list a person typed. D-290 measured what actually happens without an
entry: the model does not leave the term in English, it picks a *different* target
word — so a once-occurring term comes out wrong, merely consistently wrong. And
the floor is clamped so it can never go below 1 (`_term_floor`), meaning there was
no setting that said "send everything I typed".

Acute on short texts, which is where the request came from: a 2 000-word article's
house terminology sits at 1–2 occurrences almost entirely.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.glossary import Glossary
from app.translator import _rank_glossary, _user_authored_keys

REPO = Path(__file__).resolve().parent.parent

# One occurrence each — every one of these is on the wrong side of the floor.
ARTICLE = (
    "The new spectrometer uses a chirped pulse to excite the sample. "
    "Calibration relies on a reference etalon. "
    "The etalon is temperature-stabilised."
)


def _glossary(**over):
    g = {
        "names": [],
        "terms": [
            {"term": "chirped pulse", "description": "swept-frequency pulse",
             "suggested_translation": "啁啾脉冲"},
            {"term": "etalon", "description": "optical cavity",
             "suggested_translation": "标准具"},
        ],
        "schema_version": "2.0",
    }
    g.update(over)
    return g


# ── the filter, with and without the mark ───────────────────────────────────

def test_without_the_mark_a_once_used_term_is_dropped():
    """Today's behaviour, pinned so the change below is visible as a change and
    so the extracted-glossary case cannot regress."""
    ranked = _rank_glossary(_glossary(), ARTICLE, prune=True)
    kept = [t["term"] for t in ranked["terms"]]
    # "etalon" occurs twice and survives; "chirped pulse" occurs once and does not.
    assert kept == ["etalon"], kept


def test_a_user_authored_term_survives_the_floor():
    ranked = _rank_glossary(
        _glossary(user_authored={"terms": ["chirped pulse"]}), ARTICLE, prune=True)
    kept = [t["term"] for t in ranked["terms"]]
    assert "chirped pulse" in kept, kept
    assert "etalon" in kept, "exempting one entry must not drop the others"


def test_a_user_authored_term_sorts_ahead_of_counted_ones():
    """Exempting it from the floor is only half the job — the render cap keeps
    the head of the list, so an entry occurring zero times would be exempted and
    then capped away."""
    g = _glossary(user_authored={"terms": ["chirped pulse"]})
    ranked = _rank_glossary(g, ARTICLE, prune=True)
    assert ranked["terms"][0]["term"] == "chirped pulse", \
        [t["term"] for t in ranked["terms"]]


def test_a_term_that_appears_nowhere_at_all_still_survives_when_authored():
    """The case the floor exists to remove, and the case a magazine most needs:
    the house term for something this particular article only alludes to."""
    g = _glossary()
    g["terms"].append({"term": "heterodyne", "description": "mixing technique",
                       "suggested_translation": "外差"})
    g["user_authored"] = {"terms": ["heterodyne"]}
    ranked = _rank_glossary(g, ARTICLE, prune=True)
    assert "heterodyne" in [t["term"] for t in ranked["terms"]]


def test_names_and_renderings_honour_the_mark_too():
    g = {
        "names": ["Kepler", "Brahe"],
        "terms": [],
        "name_renderings": [
            {"source": "Kepler", "target_rendering": "开普勒"},
            {"source": "Brahe", "target_rendering": "布拉赫"},
        ],
        "user_authored": {"names": ["Brahe"], "name_renderings": ["Brahe"]},
        "schema_version": "2.0",
    }
    text = "Kepler wrote to Kepler's patron about Kepler's tables."
    ranked = _rank_glossary(g, text, prune=True)
    assert "Brahe" in ranked["names"], ranked["names"]
    assert "Brahe" in [r["source"] for r in ranked["name_renderings"]]


# ── it must never be able to break a paid run ───────────────────────────────

@pytest.mark.parametrize("bad", [
    {"user_authored": "terms"},
    {"user_authored": {"terms": "chirped pulse"}},
    {"user_authored": {"terms": [None, 3, ""]}},
    {"user_authored": None},
])
def test_a_malformed_block_degrades_to_the_old_behaviour(bad):
    """Same rule `_term_floor` already states for this file: a hand-edited
    glossary.json must not be able to break a paid run."""
    g = _glossary(**bad)
    ranked = _rank_glossary(g, ARTICLE, prune=True)
    assert [t["term"] for t in ranked["terms"]] == ["etalon"]


def test_the_reader_tolerates_anything():
    for bad in ({}, {"user_authored": []}, {"user_authored": {"terms": {}}}):
        assert _user_authored_keys(bad, "terms") == set()


def test_the_field_is_optional_and_old_glossaries_still_validate():
    Glossary.model_validate(_glossary())
    g = Glossary.model_validate(_glossary(user_authored={"terms": ["etalon"]}))
    assert g.user_authored == {"terms": ["etalon"]}


def test_ranking_without_pruning_is_untouched():
    """Preview and polish rank without pruning; the exemption must not smuggle a
    reordering into a path that asked for none of this."""
    g = _glossary(user_authored={"terms": ["chirped pulse"]})
    ranked = _rank_glossary(g, ARTICLE, prune=False)
    assert len(ranked["terms"]) == 2


def test_it_survives_the_real_save_path(tmp_path, monkeypatch):
    """Through `_save_glossary_impl`, which is what the editor's Save calls —
    the field is worthless if the schema round-trip drops it on the way to disk.
    Also the O1 claim end to end: this book has no prior glossary."""
    monkeypatch.setattr("app.storage.WORK_DIR", tmp_path)
    from app.storage import book_paths, save_meta
    from cli.sidecar import _save_glossary_impl

    paths = book_paths("handmade")
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.source.write_bytes(b"not really an epub, only its existence is checked")
    save_meta(paths, {"epub_id": "handmade", "filename": "handmade.epub"})
    assert not paths.glossary.exists(), "precondition: no glossary yet"

    res = _save_glossary_impl(
        "handmade", _glossary(user_authored={"terms": ["chirped pulse"]}))
    assert res["ok"], res

    on_disk = json.loads(paths.glossary.read_text(encoding="utf-8"))
    assert on_disk["user_authored"] == {"terms": ["chirped pulse"]}
    # …and the filter honours what came back off disk, not just what went in.
    ranked = _rank_glossary(on_disk, ARTICLE, prune=True)
    assert "chirped pulse" in [t["term"] for t in ranked["terms"]]


# ── the editor writes it, and the door exists ───────────────────────────────

def _ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def test_the_editor_records_what_the_user_wrote():
    src = _ts()
    body = src.split("function collectEditedGlossary(", 1)[1].split("\n}", 1)[0]
    assert 'out["user_authored"] = collectUserAuthored(base, out)' in body, \
        "the editor no longer records which entries the user authored"


def test_marks_are_carried_forward_not_recomputed_from_scratch():
    """Opening the editor and saving without touching anything must not
    un-author last session's work."""
    body = _ts().split("function collectUserAuthored(", 1)[1].split("\n}\n", 1)[0]
    assert 'base["user_authored"]' in body, \
        "prior marks are not read, so a no-op save would discard them"
    assert "carried.has(k)" in body and "priorNames.has(n)" in body, \
        "prior marks are read but not carried forward"


def test_the_library_opens_the_editor_for_a_book_with_no_glossary():
    """O1: the only piece that was missing. Everything downstream already
    accepted a hand-written glossary."""
    src = _ts()
    assert 'b.has_glossary || b.status !== "in_progress"' in src, \
        "the Library still gates the glossary editor on having a glossary"
    assert "library.action.write_glossary" in src, \
        "the no-glossary case has no label of its own"


def test_the_write_glossary_copy_says_how_to_avoid_paying():
    """The button is pointless if the user then runs with Auto-glossary on: the
    idempotency rule sees no extracted_by['names'] and runs a paid names upgrade
    (cli/sidecar.py). The title text is the only place that can say so."""
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    title = en["library.action.write_glossary.title"].lower()
    assert "auto-glossary off" in title, title
    assert "costs nothing" in title or "no ai" in title, title


def test_the_idempotency_marker_is_still_what_decides_a_paid_upgrade():
    """Pinned because it is the trap behind this feature: a hand-written glossary
    has no `extracted_by`, so a run with Auto-glossary ON still pays for Pass 1a.
    If this line ever changes, the button's copy above has to change with it."""
    # Behavioural, against the rule's owner. The copy above promises that a
    # hand-written list is sent and costs nothing *with Auto-glossary off*; it
    # stays true only while a glossary with no `extracted_by` still owes Pass 1a
    # when the box is ticked.
    from app.glossary import glossary_work_owed

    handwritten = {"names": ["Anna"], "terms": [], "extracted_by": {}}
    assert glossary_work_owed(
        handwritten, run_fast_pass=True, run_style_pass=False)[0] is True, \
        "the names-upgrade condition changed — re-check " \
        "library.action.write_glossary.title"
    assert glossary_work_owed(
        handwritten, run_fast_pass=False, run_style_pass=False)[0] is False


# ── O8: and when that paid upgrade does run, it must not delete the list ─────
#
# The trap above is reachable in two clicks from the shipped Library button:
# Write glossary → save → Continue (Auto-glossary correctly off, D-299) → the
# user ticks it themselves, meaning "extract as well" → `_upgrade_glossary_names`
# assigned `upgraded[field] = fresh[field]` and their list was gone. Its own
# docstring said hand edits survive; that was true of voice and formality and
# false of the four fields a hand-written glossary consists of.

from app.glossary import (  # noqa: E402
    merge_pass1a_preserving_authored,
    surviving_authored_marks,
)

# What Pass 1a came back with: one term the user already had (spelled
# differently, rendered differently) and one they did not.
_FRESH = {
    "names": ["Mirek"],
    "terms": [
        {"term": "Etalon", "description": "a plate", "suggested_translation": "板"},
        {"term": "spectrometer", "description": "an instrument",
         "suggested_translation": "光谱仪"},
    ],
    "idiomatic_phrases": [],
    "name_renderings": [],
}


def test_an_extraction_no_longer_deletes_the_list_a_person_wrote():
    existing = _glossary(user_authored={"terms": ["chirped pulse", "etalon"]})
    merged = merge_pass1a_preserving_authored(existing, _FRESH)
    terms = [t["term"] for t in merged["terms"]]
    assert "chirped pulse" in terms, "the authored term the extraction never saw is gone"
    assert "spectrometer" in terms, "the extraction's own find was dropped"


def test_the_authored_rendering_wins_a_collision_and_does_not_double_the_entry():
    """`Etalon` vs `etalon` is the case the render filter cannot save us from:
    two spellings in the prompt is the inconsistency the glossary exists to
    prevent, and the human's is the one that was chosen rather than guessed."""
    existing = _glossary(user_authored={"terms": ["etalon"]})
    merged = merge_pass1a_preserving_authored(existing, _FRESH)
    etalons = [t for t in merged["terms"] if t["term"].lower() == "etalon"]
    assert len(etalons) == 1, [t["term"] for t in merged["terms"]]
    assert etalons[0]["term"] == "etalon"
    assert etalons[0]["suggested_translation"] == "标准具", \
        "the model's rendering overwrote the one the user chose"


def test_an_unmarked_entry_is_still_replaced():
    """The exemption is per entry, not per glossary. An extracted term the user
    never touched has no claim on survival — that is what keeps this from
    re-admitting the noise D-253 removed."""
    existing = _glossary(user_authored={"terms": ["chirped pulse"]})
    merged = merge_pass1a_preserving_authored(existing, _FRESH)
    assert "标准具" not in [t.get("suggested_translation") for t in merged["terms"]], \
        "an unmarked entry survived, so the merge is not selective"


def test_names_are_bare_strings_and_survive_the_same_way():
    existing = {"names": ["Wojtek", "Mirek"], "terms": [],
                "user_authored": {"names": ["Wojtek"]}}
    merged = merge_pass1a_preserving_authored(existing, _FRESH)
    assert merged["names"] == ["Wojtek", "Mirek"], merged["names"]


@pytest.mark.parametrize("marks", [
    {},                              # an extraction's own glossary
    {"user_authored": {}},           # …saved through the editor untouched
    {"user_authored": "nonsense"},   # …hand-edited into something invalid
])
def test_a_glossary_with_no_marks_is_replaced_exactly_as_before(marks):
    """The voice-only upgrade path this shares. Nothing about it may change."""
    existing = _glossary(**marks)
    merged = merge_pass1a_preserving_authored(existing, _FRESH)
    for field in ("names", "terms", "idiomatic_phrases", "name_renderings"):
        assert merged[field] == _FRESH[field], field


def test_stale_marks_are_pruned_to_what_survived():
    """A mark naming an entry that is gone is an exemption with nothing behind
    it, and the editor would carry it forward into every future save."""
    existing = _glossary(user_authored={"terms": ["etalon", "a term nobody kept"]})
    merged = dict(existing)
    merged.update(merge_pass1a_preserving_authored(existing, _FRESH))
    assert surviving_authored_marks(existing, merged) == {"terms": ["etalon"]}


def test_marks_outside_pass_1a_are_left_alone():
    """Pass 1a owns four fields. It has no opinion about the rest, and dropping
    a mark it never looked at would be a silent un-authoring."""
    existing = _glossary(user_authored={"cultural_notes": ["the Pale"]})
    merged = dict(existing)
    merged.update(merge_pass1a_preserving_authored(existing, _FRESH))
    assert surviving_authored_marks(existing, merged)["cultural_notes"] == ["the Pale"]


def test_the_merge_is_wired_into_the_paid_path(tmp_path, monkeypatch):
    """The one that matters: a pure function nobody calls fixes nothing. Drives
    the real `_upgrade_glossary_names` with a stubbed Pass 1a and reads the
    glossary it wrote to disk."""
    import asyncio
    import sys
    from unittest.mock import AsyncMock, patch

    sys.path.insert(0, str(REPO / "tests" / "fixtures"))
    from build_epub import build_epub_with_landmarks

    from app.glossary import FastGlossary
    from app.job_runner import JobRunner
    from app.storage import BookPaths
    from cli.sidecar import _upgrade_glossary_names

    root = tmp_path / "book"
    root.mkdir()
    (root / "source.epub").write_bytes(build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter 1")]))
    paths = BookPaths(epub_id="handwritten", root=root)
    existing = _glossary(user_authored={"terms": ["chirped pulse", "etalon"]})

    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            await runner.set_state("up", status="running")
            return await _upgrade_glossary_names(
                runner, job_id="up", paths=paths, existing=existing,
                target_language="Chinese", fast_model="claude-haiku-4-5-20251001",
            )
        finally:
            await runner.stop()

    with (
        patch("app.glossary.build_glossary_fast", new_callable=AsyncMock,
              return_value=FastGlossary.model_validate(_FRESH)),
        patch("app.glossary_occurrences.write_occurrences"),
    ):
        assert asyncio.run(_run()) is True

    saved = json.loads(paths.glossary.read_text(encoding="utf-8"))
    terms = {t["term"]: t.get("suggested_translation") for t in saved["terms"]}
    assert terms.get("chirped pulse") == "啁啾脉冲", terms
    assert terms.get("etalon") == "标准具", terms
    assert "spectrometer" in terms, terms
    assert saved["user_authored"] == {"terms": ["chirped pulse", "etalon"]}
    # Field-level provenance still records that Pass 1a ran — it is what the
    # idempotency rule reads, and leaving it unset would re-run this every job.
    assert saved["extracted_by"]["names"] == "claude-haiku-4-5-20251001"
