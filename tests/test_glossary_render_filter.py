"""The render-side occurrence floor (option D, D-250 §9.2).

24.9 % of everything reaching the translate prompt occurs 0-1 times in the book
it describes. An entry appearing once cannot be rendered *inconsistently* across
chapters, which is the only thing the list exists to prevent.

The load-bearing test in this file is `test_series_carryover_survives_on_disk`:
the filter must reach the prompt and never the stored glossary, or carrying a
series glossary forward (D-235) breaks at volume two.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.translator import (
    _RENDER_OCCURRENCE_FLOOR,
    _format_glossary,
    prune_and_rank_glossary,
    rank_glossary_by_occurrence,
)

REPO = Path(__file__).resolve().parent.parent


def _names(g, text):
    return prune_and_rank_glossary(g, text)["names"]


# ─── what it drops ──────────────────────────────────────────────────────────

def test_drops_absent_and_once_only_names():
    glossary = {"names": ["Common", "Once", "Absent"], "terms": []}
    text = "Common Common Common. Once."
    assert _names(glossary, text) == ["Common"]


def test_keeps_twice():
    """The floor is 1, not 2 — at 2 it would take 38.5 % rather than 24.9 % and
    start removing entries a chapter can legitimately re-use."""
    glossary = {"names": ["Twice", "Once"], "terms": []}
    assert _names(glossary, "Twice Twice Once") == ["Twice"]
    assert _RENDER_OCCURRENCE_FLOOR == 1


def test_filters_terms_and_name_renderings_too():
    glossary = {
        "names": [],
        "terms": [{"term": "conapt", "description": "d"},
                  {"term": "ghost", "description": "d"}],
        "name_renderings": [{"source": "Seen", "target_rendering": "x"},
                            {"source": "Unseen", "target_rendering": "y"}],
    }
    text = "conapt conapt conapt ghost Seen Seen Seen"
    out = prune_and_rank_glossary(glossary, text)
    assert [t["term"] for t in out["terms"]] == ["conapt"]
    assert [n["source"] for n in out["name_renderings"]] == ["Seen"]


# ─── what it must not touch ─────────────────────────────────────────────────

@pytest.mark.parametrize("field,key,extra", [
    ("character_voices", "name", {"speech_traits": "t", "register": "r"}),
    ("idiomatic_phrases", "phrase",
     {"suggested_translation": "x", "frequency": "rare", "context": "c"}),
    ("cultural_notes", "reference", {"category": "c", "handling_advice": "a"}),
])
def test_exempt_fields_keep_absent_entries(field, key, extra):
    """Measured over 25 books, the occurrence count is not a relevance signal
    for these: `cultural_notes` references are descriptions rather than
    quotations (90.8 % occur zero times), idiomatic phrases vary in surface form
    (71.6 % at <=1), and a speaker can carry a book while narration rarely names
    them. Filtering them would delete almost all of them for a reason that is an
    artefact of the probe."""
    glossary = {"names": [], "terms": [],
                field: [{key: "never in the text", **extra},
                        {key: "present", **extra}]}
    out = prune_and_rank_glossary(glossary, "present present present")
    assert len(out[field]) == 2


def test_a_section_is_never_emptied():
    """Insurance against a counting bug deleting a whole glossary — worth more
    than the handful of tokens it costs."""
    glossary = {"names": ["Absent", "AlsoAbsent"], "terms": []}
    assert _names(glossary, "unrelated text") == ["Absent"]


def test_no_source_text_drops_nothing():
    """An unreadable EPUB must render exactly as it always did. This is the path
    that would otherwise silently empty every glossary."""
    glossary = {"names": ["A", "B"], "terms": []}
    assert prune_and_rank_glossary(glossary, "") is glossary
    assert prune_and_rank_glossary(None, "text") is None


def test_single_entry_sections_are_left_alone():
    """Ranking already skips lists shorter than 2; the filter must not sneak in
    behind it and drop the only entry."""
    glossary = {"names": ["Absent"], "terms": []}
    assert _names(glossary, "unrelated") == ["Absent"]


# ─── ranking is unchanged ───────────────────────────────────────────────────

def test_ranking_alone_still_keeps_everything():
    """rank_glossary_by_occurrence is still pure ranking — the series feature's
    'absent entries sink but survive' contract depends on it."""
    glossary = {"names": ["Carried", "Local"], "terms": []}
    assert rank_glossary_by_occurrence(glossary, "Local.")["names"] == [
        "Local", "Carried",
    ]


def test_pruned_output_is_still_ranked():
    glossary = {"names": ["Few", "Many", "Once"], "terms": []}
    text = "Many " * 5 + "Few Few Few Once"
    assert _names(glossary, text) == ["Many", "Few"]


# ─── the storage boundary ───────────────────────────────────────────────────

def test_does_not_mutate_the_input():
    glossary = {"names": ["Absent", "Present", "Present2"], "terms": []}
    before = json.dumps(glossary, sort_keys=True)
    prune_and_rank_glossary(glossary, "Present Present Present2 Present2")
    assert json.dumps(glossary, sort_keys=True) == before


def test_series_carryover_survives_on_disk(tmp_path):
    """D-235's carry-over must vanish from THIS volume's prompt and stay in the
    stored glossary. Measured on the corpus's one series book: 30 of *Citadel of
    the Sovereign*'s 160 entries occur zero times in its own text — `Witches'
    Keep`, `Corpse Door`, `Red Tower` — all volume-one names doing exactly what
    the feature intends."""
    stored = {
        "names": ["Corvian", "Witches' Keep", "Corpse Door"],
        "terms": [],
    }
    path = tmp_path / "glossary.json"
    path.write_text(json.dumps(stored), encoding="utf-8")

    volume_two_text = "Corvian walked. Corvian slept. Corvian woke."
    prompt_copy = prune_and_rank_glossary(stored, volume_two_text)

    # Gone from the prompt…
    assert prompt_copy["names"] == ["Corvian"]
    assert "Witches' Keep" not in _format_glossary(prompt_copy)
    # …and still on disk for volume three.
    assert json.loads(path.read_text(encoding="utf-8"))["names"] == [
        "Corvian", "Witches' Keep", "Corpse Door",
    ]


def test_the_paratext_class_is_what_gets_removed():
    """The user-reported shape: a ship from a *different* book, an imprint and a
    typeface, all lifted from a copyright page and none of them in the prose."""
    glossary = {
        "names": ["Fawcett", "HMS Wager", "Four Elephants Press", "Minion"],
        "terms": [],
    }
    text = "Fawcett went upriver. Fawcett vanished. Fawcett was never found."
    assert _names(glossary, text) == ["Fawcett"]


# ─── the prompt path actually uses it ───────────────────────────────────────

def test_ranked_glossary_prunes_and_never_writes_back(tmp_path, monkeypatch):
    """`_ranked_glossary` is the only production caller. It must reach for the
    pruning variant — and leave glossary.json alone, which is what keeps a
    series seed alive for the next volume."""
    from app.jobs import _ranked_glossary
    from app.storage import BookPaths

    root = tmp_path / "book"
    root.mkdir()
    stored = {"names": ["Corvian", "Witches' Keep", "Corpse Door"], "terms": []}
    (root / "glossary.json").write_text(json.dumps(stored), encoding="utf-8")
    (root / "source.epub").write_bytes(b"not really an epub")

    monkeypatch.setattr(
        "app.jobs.extract_book_chapters",
        lambda _b: ["Corvian walked. Corvian slept. Corvian woke."],
    )

    out = _ranked_glossary(BookPaths(epub_id="b", root=root), stored, "Russian")

    assert out["names"] == ["Corvian"]
    assert json.loads((root / "glossary.json").read_text(encoding="utf-8")) == stored


def test_ranked_glossary_drops_nothing_when_the_epub_is_unreadable(tmp_path, monkeypatch):
    """The best-effort path. A book we cannot read must render its glossary
    whole, not empty it."""
    from app.jobs import _ranked_glossary
    from app.storage import BookPaths

    root = tmp_path / "book"
    root.mkdir()
    (root / "source.epub").write_bytes(b"corrupt")
    glossary = {"names": ["A", "B", "C"], "terms": []}

    def boom(_b):
        raise ValueError("bad zip")

    monkeypatch.setattr("app.jobs.extract_book_chapters", boom)

    assert _ranked_glossary(
        BookPaths(epub_id="b", root=root), glossary, "Russian") is glossary


# ── the render caps ─────────────────────────────────────────────────────────
#
# The terms cap was 40 and was believed inert. MEASURED (§17 + correction): it
# drops 43 recurring terms on *Casework* and 252 on *Antibrittle* — entries the
# occurrence floor deliberately kept. Raised to 120; bounded rather than removed
# because the glossary sits in the cached prefix and is paid per chapter.

def test_the_term_cap_is_a_safety_net_and_the_name_cap_is_60():
    """400, not 120. At 120 the cap was the OPERATIVE limit, and that made the
    user's occurrence threshold inert: on a real 534-term glossary, "at least
    2/3/4 occurrences" sent 120 terms every time because the cap bound before
    the floor did. The floor now decides what is worth sending; this only stops
    a pathological glossary."""
    from app.translator import _RENDER_MAX_NAMES, _RENDER_MAX_TERMS
    assert _RENDER_MAX_TERMS == 400
    assert _RENDER_MAX_NAMES == 60


def test_terms_beyond_the_cap_are_dropped_and_the_head_survives():
    from app.translator import _RENDER_MAX_TERMS, _format_glossary

    terms = [{"term": f"Term{i:03d}", "description": "d",
              "suggested_translation": f"Form{i:03d}"}
             for i in range(_RENDER_MAX_TERMS + 80)]
    out = _format_glossary({"terms": terms})
    assert "Term000" in out and "Form000" in out
    assert f"Term{_RENDER_MAX_TERMS - 1:03d}" in out
    assert f"Term{_RENDER_MAX_TERMS:03d}" not in out


# ─── the user-set occurrence threshold ──────────────────────────────────────

def _book(term_counts: dict[str, int]) -> str:
    """Source text containing each term exactly `n` times."""
    return " ".join(f"{term} filler." * n for term, n in term_counts.items())


@pytest.mark.parametrize("stored, expect_kept", [
    (None, ["twice", "thrice", "five"]),   # default = at least 2
    (2,    ["twice", "thrice", "five"]),
    (3,    ["thrice", "five"]),
    (5,    ["five"]),
])
def test_the_threshold_decides_which_terms_reach_the_prompt(stored, expect_kept):
    from app.translator import prune_and_rank_glossary

    counts = {"once": 1, "twice": 2, "thrice": 3, "five": 5}
    g = {"terms": [{"term": k, "description": "d"} for k in counts]}
    if stored is not None:
        g["min_term_occurrences"] = stored
    out = prune_and_rank_glossary(g, _book(counts), "Swedish")
    assert [t["term"] for t in out["terms"]] == sorted(
        expect_kept, key=lambda k: -counts[k])


@pytest.mark.parametrize("bad", [0, 1, -3, "", "three", None, 2.9])
def test_a_threshold_below_the_floor_falls_back_to_the_default(bad):
    """A stored 0 or 1 would send entries occurring once or never — the one class
    the list provably cannot help with, because a single occurrence cannot be
    inconsistent. Also covers a hand-edited glossary.json: unparseable must not
    raise inside a paid run."""
    from app.translator import _RENDER_OCCURRENCE_FLOOR, _term_floor
    assert _term_floor({"min_term_occurrences": bad}) == _RENDER_OCCURRENCE_FLOOR


def test_the_threshold_does_not_narrow_names_or_renderings():
    """Names are dropped wholesale on a Latin target anyway, and name_renderings
    is the one channel MEASURED to change output (+12.2 pp). Narrowing either on
    an unmeasured threshold trades a known gain for a guess."""
    from app.translator import prune_and_rank_glossary

    counts = {"Twice": 2, "Thrice": 3}
    g = {
        "min_term_occurrences": 9,          # far above both
        "names": list(counts),
        "name_renderings": [{"source": k, "target_rendering": f"{k}sk"} for k in counts],
        "terms": [{"term": k, "description": "d"} for k in counts],
    }
    # Non-Latin target so `names` survives to be inspected at all.
    out = prune_and_rank_glossary(g, _book(counts), "Russian")
    assert len(out["names"]) == 2, "the term threshold narrowed the names list"
    assert len(out["name_renderings"]) == 2, "the term threshold narrowed the name forms"
    assert len(out["terms"]) == 1, "a section is never emptied — the top entry stays"


def test_the_editor_mirrors_the_threshold_floor():
    """`MIN_TERM_OCCURRENCES_FLOOR` is `_RENDER_OCCURRENCE_FLOOR + 1` — the
    editor states what the user means ("at least N times"), the renderer stores
    drop-at-or-below. An editor offering 1 would show a count it cannot deliver."""
    from app.translator import _RENDER_OCCURRENCE_FLOOR

    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    m = re.search(r"const MIN_TERM_OCCURRENCES_FLOOR = (\d+);", ts)
    assert m, "MIN_TERM_OCCURRENCES_FLOOR not found in main.ts"
    assert int(m.group(1)) == _RENDER_OCCURRENCE_FLOOR + 1


def test_the_editor_persists_the_default_as_null():
    """Same shape as formality and name_policy: the default must round-trip to
    absent, so an untouched glossary is byte-identical after a save."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert 'out["min_term_occurrences"] =' in ts
    assert "n > MIN_TERM_OCCURRENCES_FLOOR ? Math.trunc(n) : null" in ts


def test_the_editor_says_the_threshold_is_untested():
    """The render cap was the operative limit until now, so no A/B on list length
    has ever been possible and none has been run. This UI claims measurements
    everywhere else; here it must claim the opposite."""
    import json as _json
    en = _json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    warn = en.get("glossaryEdit.threshold.untested", "")
    assert warn, "the untested caveat is missing"
    assert "not" in warn.lower() and "measure" in warn.lower()
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert "glossaryEdit.threshold.untested" in ts, "the caveat is never rendered"


def test_a_book_under_the_cap_renders_every_term():
    """The median library book has 18 terms; the cap must not be the thing that
    shapes the normal case."""
    from app.translator import _format_glossary

    terms = [{"term": f"T{i}", "description": "d", "suggested_translation": f"F{i}"}
             for i in range(18)]
    out = _format_glossary({"terms": terms})
    for i in range(18):
        # Term AND its form, not the punctuation between them. This asserted
        # `f"T{i}:"` and broke on D-314, which changed the separator for an
        # answered entry and nothing about what this test is for — the cap must
        # not shape the median book.
        assert f"T{i}" in out
        assert f"F{i}" in out
