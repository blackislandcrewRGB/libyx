"""An entry a person wrote is sent — and the editor has to say so.

D-298 gave `Glossary.user_authored` two effects in `translator._rank_glossary`:
an authored entry survives the occurrence floor, and it sorts above every
counted entry so the render cap cannot take it either. The reasoning is that the
floor filters on how OFTEN a term appears while an entry a person typed is a
decision about which word is RIGHT — and D-290 measured that without the list
the model does not leave the term in the source language, it picks a different
target word. A once-occurring term still comes out wrong, just consistently so.

The editor never learned it. Six surfaces asked "is this sent?" from the counts
alone, so on the exact flow D-298 shipped the exemption for — a short text whose
house terminology sits at 1-2 occurrences almost entirely — the user's own
entries were folded away under "occurs at most once" and titled "not sent to
this translation", while `tests/test_user_authored_glossary.py` proves the
prompt contained all of them. The rational next move for that user is to fight
the threshold dial, which cannot reach these entries either.

Two halves pinned here:

1. The BACKEND claim the editor is mirroring, asserted directly rather than
   assumed — if the exemption ever narrows, the editor's new promise becomes the
   lie the old one was.
2. That every editor surface routes through the one predicate, so the next
   surface added cannot quietly ask the count on its own.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.translator import prune_and_rank_glossary

REPO = Path(__file__).resolve().parent.parent
MAIN_TS = REPO / "src" / "main.ts"


# One mention each: below the floor, and the whole reason a short text needs the
# exemption at all.
BOOK = "The flange sat on the workbench. Later, the jig was clamped to it."


def _glossary(**extra) -> dict:
    return {
        "names": ["Workbench"],
        "terms": [
            {"term": "flange", "description": "a house term",
             "suggested_translation": "fläns"},
            {"term": "jig", "description": "another",
             "suggested_translation": "jigg"},
        ],
        "schema_version": "2.0",
        **extra,
    }


# ── 1. What the prompt actually does ────────────────────────────────────────

def test_an_authored_term_occurring_once_still_reaches_the_prompt():
    """The claim the editor's new badge makes. Asserted against the real render
    filter, not against a mirrored constant."""
    ranked = prune_and_rank_glossary(
        _glossary(user_authored={"terms": ["flange", "jig"]}), BOOK, "Swedish")
    kept = {t["term"] for t in ranked["terms"]}
    assert kept == {"flange", "jig"}, \
        "the authored exemption narrowed — the editor now promises something false"


def test_the_same_terms_unauthored_are_dropped():
    """The control. Without the marks these are exactly the entries the floor
    exists to remove, which is why the editor was not simply wrong to fold them
    — it was wrong about WHICH ones it was folding.

    A section is never emptied (`prune_and_rank_glossary` keeps the top entry as
    insurance against a counting bug), so the assertion is that the list
    shrinks, not that it empties.
    """
    ranked = prune_and_rank_glossary(_glossary(), BOOK, "Swedish")
    assert len(ranked["terms"]) < 2, \
        "the floor no longer drops one-off terms — re-check the editor's fold"


def test_an_authored_entry_outranks_a_frequent_one():
    """The other half of the exemption, and the reason the editor sorts them
    first too: the cap keeps the head of the list, so an entry exempted from the
    floor and then capped away would be exempt in name only."""
    book = BOOK + " workbench " * 40
    ranked = prune_and_rank_glossary(
        {**_glossary(), "terms": [
            {"term": "workbench", "description": "frequent"},
            {"term": "flange", "description": "authored, rare"},
        ], "user_authored": {"terms": ["flange"]}},
        book, "Swedish")
    assert [t["term"] for t in ranked["terms"]][0] == "flange"


# ── 2. Every editor surface asks the one predicate ──────────────────────────

def _ts() -> str:
    return MAIN_TS.read_text(encoding="utf-8")


def test_the_editor_predicate_short_circuits_on_authorship():
    ts = _ts()
    fn = re.search(r"function editorEntryIsSent\(.*?\n}\n", ts, re.S)
    assert fn, "editorEntryIsSent not found"
    assert "if (isAuthored(kind, probe)) return true;" in fn.group(0), \
        "the editor's sent-test no longer exempts what a person wrote"


def test_the_authored_test_matches_the_python_one():
    """Exact match after trim, case-sensitive — `glossary.user_authored_keys`
    strips and compares exactly, and `_rank_glossary` tests `probe.strip() in
    authored`. A looser test in the editor would claim an exemption the prompt
    does not grant."""
    ts = _ts()
    fn = re.search(r"function isAuthored\(.*?\n}\n", ts, re.S)
    assert fn, "isAuthored not found"
    body = fn.group(0)
    assert ".has(probe.trim())" in body, "the authored test is no longer exact-after-trim"
    assert "toLowerCase" not in body, \
        "the editor matches case-insensitively while the prompt matches exactly"


def test_no_editor_surface_asks_the_count_on_its_own():
    """The six sites that used to. Each one was a place the user's own entry was
    reported as not sent; a seventh added later must not be able to repeat it
    without this failing.

    The allowed callers of the raw count are: the predicate itself, the badge
    (which shows the NUMBER, and asks authorship separately), the sort key, and
    the accessor's own definition.
    """
    ts = _ts()
    allowed = {
        "function editorEntryIsSent(",
        "function occurrenceBadge(",
        "function byOccurrence<T>(",
        "function occurrenceOf(",
    }
    # Every function that mentions occurrenceOf, by name.
    for m in re.finditer(r"occurrenceOf\(", ts):
        start = ts.rfind("function ", 0, m.start())
        # Nearest enclosing named function OR arrow assigned to a const inside one;
        # walking back to the last `function ` keyword is enough to name the site.
        header = ts[start:ts.index("\n", start) + 1]
        owner = next((a for a in allowed if header.startswith(a)), None)
        assert owner is not None, (
            f"a surface reads the occurrence count directly and so cannot see "
            f"the authored exemption: {header.strip()!r}"
        )


def test_the_tab_counts_and_the_threshold_echo_route_through_it():
    """The two live counters. `recurringCount` feeds the tab badges;
    `countAtLeast` feeds the line under the user's own threshold dial, which was
    the sharpest case — it reported how many terms the dial would send while
    excluding the ones the dial cannot reach."""
    ts = _ts()
    for fn_name in ("recurringCount<T>", "countAtLeast"):
        m = re.search(re.escape(fn_name) + r".*?\n\n", ts, re.S)
        assert m, f"{fn_name} not found"
        assert "editorEntryIsSent(" in m.group(0), \
            f"{fn_name} no longer asks the shared sent-test"

    blanks = re.search(r"const sentBlanks = \(\).*?\n    \};", ts, re.S)
    assert blanks, "sentBlanks not found"
    assert "editorEntryIsSent(" in blanks.group(0), \
        "the missing-form counter still hides blanks on authored terms"


def test_the_badge_has_a_third_state_with_its_own_string():
    """Not styling. The rare title says in so many words that the entry is not
    sent to this translation, which for an authored entry is false."""
    ts = _ts()
    fn = re.search(r"function occurrenceBadge\(.*?\n}\n", ts, re.S)
    assert fn, "occurrenceBadge not found"
    body = fn.group(0)
    assert "glossaryEdit.occ.authoredTitle" in body
    assert "const rare = !authored" in body, \
        "an authored entry can still be labelled rare"

    import json
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert "glossaryEdit.occ.authoredTitle" in en
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    assert ".ge-occ-authored" in css, "the third state has no styling to distinguish it"
