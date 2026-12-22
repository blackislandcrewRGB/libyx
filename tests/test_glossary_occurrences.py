"""Occurrence counts for the glossary review editor.

The editor showed every entry unsorted, in extraction order. MEASURED on the
67-book library: a median book has 18 terms and **64 names**, the worst 405
terms — and with the term pass on, 58 % of terms occur at most once (§17). Those
cannot affect this book's translation at all, because the render-side floor
(D-253) drops them from the prompt: an entry occurring once cannot be rendered
inconsistently, which is the only thing the list exists to prevent.

So the counts exist to let the editor put the load-bearing entries first and fold
the rest away. Three things this file pins:

1. The counts use the SAME probe as the render-side floor. If the editor called
   an entry rare that the prompt carried, or the reverse, the fold would be
   lying about what the run will do.
2. The sibling file, never `glossary.json`. That file's shape is load-bearing —
   the series merge, the dedupe and the editor's own save path all read it, and
   an occurrence count is a fact about ONE volume that would be wrong the moment
   the glossary carries into the next.
3. Failure is silent and total. This is a display aid on top of a glossary the
   user already paid for.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.glossary_occurrences import (
    OCCURRENCES_FILENAME,
    compute_occurrences,
    write_occurrences,
)

REPO = Path(__file__).resolve().parent.parent

_GLOSSARY = {
    "names": ["Corvian", "Thecla", "Never Mentioned"],
    "terms": [
        {"term": "atramen", "description": "the colour"},
        {"term": "Matachin Tower", "description": "the guild's tower"},
        {"term": "averil", "description": "the flower"},
    ],
}
_CHAPTERS = [
    "Corvian left the Matachin Tower wearing atramen, the colour darker than black.",
    "Thecla asked about the averil. Corvian said nothing of atramen that night.",
    "The Matachin Tower stood over the Old Yard; Corvian remembered it.",
]


def test_counts_are_word_boundary_and_case_insensitive():
    out = compute_occurrences(_GLOSSARY, _CHAPTERS)
    assert out["terms"]["atramen"] == 2
    assert out["terms"]["Matachin Tower"] == 2
    assert out["terms"]["averil"] == 1
    assert out["names"]["Corvian"] == 3
    assert out["names"]["Thecla"] == 1
    assert out["names"]["Never Mentioned"] == 0


def test_the_probe_is_the_one_the_render_floor_uses():
    """Not a lookalike. If the editor counted differently from
    `prune_and_rank_glossary`, the fold would mislabel entries the prompt does
    carry — and the whole point of the fold is that it matches the run."""
    from app.translator import _occurrences

    text = "\n\n".join(_CHAPTERS)
    out = compute_occurrences(_GLOSSARY, _CHAPTERS)
    for term, n in out["terms"].items():
        assert n == _occurrences(term, text)
    for name, n in out["names"].items():
        assert n == _occurrences(name, text)


def test_a_substring_does_not_count():
    """`Ann` must not be counted by every `Anna` — the reason `_occurrences`
    attaches word boundaries in the first place."""
    out = compute_occurrences({"names": ["Ann"], "terms": []},
                              ["Anna announced that Ann had left."])
    assert out["names"]["Ann"] == 1


def test_an_empty_book_counts_nothing_rather_than_crashing():
    out = compute_occurrences(_GLOSSARY, ["", "   "])
    assert out == {"terms": {}, "names": {}}


def test_written_beside_the_glossary_never_inside_it(tmp_path):
    (tmp_path / "glossary.json").write_text(json.dumps(_GLOSSARY), encoding="utf-8")
    write_occurrences(tmp_path, _GLOSSARY, _CHAPTERS)

    assert (tmp_path / OCCURRENCES_FILENAME).exists()
    stored = json.loads((tmp_path / "glossary.json").read_text(encoding="utf-8"))
    assert stored == _GLOSSARY, "glossary.json must be byte-identical"
    for entry in stored["terms"]:
        assert set(entry) <= {"term", "description", "suggested_translation"}


def test_a_failure_is_swallowed(tmp_path, monkeypatch):
    """A book whose glossary succeeded must not fail because a display aid did."""
    import app.glossary_occurrences as GO

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(GO, "compute_occurrences", boom)
    write_occurrences(tmp_path, _GLOSSARY, _CHAPTERS)      # must not raise
    assert not (tmp_path / OCCURRENCES_FILENAME).exists()


def _glossary_phase_source() -> str:
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    return src.split("async def _run_glossary_as_phase", 1)[1].split("\nasync def ", 1)[0]


def test_every_glossary_write_in_the_phase_is_followed_by_a_count():
    """Pass 1b can fail, and then the fast-only glossary is what the editor
    opens. A count written only after the merge would leave exactly the degraded
    run — the one with the worse glossary — without the ordering.

    Two writes leave this phase directly (fast-only, and Pass 1b's no-seed
    branch); the third and fourth go out through `jobs.apply_series_seed`, whose
    text lives in another module. Three counts cover all four, because the two
    series writes are each immediately followed by one. Indentation-agnostic:
    Pass 1b's write now sits inside an `else`."""
    phase = _glossary_phase_source()
    writes = re.findall(r"write_text_atomic\(\s*\n\s*paths\.glossary,", phase)
    assert len(writes) == 2
    assert phase.count("write_occurrences(paths.root,") == 3


def test_the_series_merge_is_followed_by_a_count():
    """A series run's counts must cover the CARRIED entries, not just the fresh ones.

    The merge runs after Pass 1a's count and, because a seed forces
    `run_style_pass = False`, the phase returns before Pass 1b's — so both of
    the counts above predate it. The file then holds the fresh pass only and
    every carried entry reaches the review editor uncounted: no ×N badge, sorted
    last, and displayed as *common* even when it occurs zero times in this
    volume (the editor reads a missing count as `?? Infinity` when folding and
    `?? 0` when sorting). Measured on the one real series run: 57 names and 15
    terms, eight of which do reach the prompt.

    Not left to the frontend on purpose: `loadOccurrences` backfills only when
    the file is ABSENT, so an incomplete one never repairs itself — and a series
    run force-enables the review screen to show exactly this.

    `rindex`: there are two `apply_series_seed(` call sites, and the earlier one
    (carry-over only, Auto-glossary off) deliberately writes no counts — it never
    reads the book, so the editor's backfill covers it correctly.
    """
    phase = _glossary_phase_source()
    merge_at = phase.rindex("apply_series_seed(")
    assert phase.find("write_occurrences(paths.root,", merge_at) != -1, \
        "the series merge is not followed by an occurrence count"


def test_the_editor_mirrors_the_render_floor():
    """`EDITOR_RARE_AT_OR_BELOW` in the frontend is `_RENDER_OCCURRENCE_FLOOR`
    in the backend. Hand-mirrored constants that nothing compares are how the
    target-language list ended up wrong in three places (D-240)."""
    from app.translator import _RENDER_OCCURRENCE_FLOOR

    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    m = re.search(r"const EDITOR_RARE_AT_OR_BELOW = (\d+);", ts)
    assert m, "EDITOR_RARE_AT_OR_BELOW not found in main.ts"
    assert int(m.group(1)) == _RENDER_OCCURRENCE_FLOOR


def test_the_editor_mirrors_the_term_render_cap():
    """Same reason as the floor above, one step further: the editor now STATES
    how many terms reach the prompt, so a cap change that missed this copy would
    put a confident wrong number in front of the user."""
    from app.translator import _RENDER_MAX_TERMS

    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    m = re.search(r"const RENDER_MAX_TERMS = (\d+);", ts)
    assert m, "RENDER_MAX_TERMS not found in main.ts"
    assert int(m.group(1)) == _RENDER_MAX_TERMS


def test_the_names_cap_is_deliberately_not_mirrored():
    """On a Latin-script target the whole bare NAMES list is dropped from the
    prompt (D-244/D-267), so a frontend `RENDER_MAX_NAMES` could only be right by
    also mirroring the non-Latin script list — a sixth hand-kept copy of the
    thing that was silently wrong in three places until D-240. The Names tab
    therefore reports what RECURS, and claims nothing about what is sent."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert "RENDER_MAX_NAMES" not in ts, \
        "the names cap got mirrored — it cannot be correct without the script list"


def test_the_tab_counts_report_recurring_entries():
    """The count was `terms.length`, which on the measured book said 534 while
    294 of those occur once or not at all — entries that cannot be rendered
    inconsistently, which is the only thing the list exists to prevent."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    tabs = re.search(r"const namesPanel = addTab\(.*?const phrasesPanel = addTab\([^\n]*\n",
                     ts, re.S)
    assert tabs, "the addTab block was not found"
    block = tabs.group(0)
    assert "recurringCount(names," in block and "recurringCount(terms," in block, \
        "a tab count still reports stored entries rather than recurring ones"
    # Phrases are exempt from the occurrence filter (D-253: their probe is not a
    # verbatim string), so that tab must keep reporting what it holds.
    assert "idioms.length" in block


def test_recurring_count_falls_back_to_the_stored_count():
    """A glossary built before the occurrence sidecar file existed has no counts.
    Reporting 0 there would read as an empty glossary."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    fn = re.search(r"function recurringCount<T>\(.*?\n}\n", ts, re.S)
    assert fn, "recurringCount not found"
    assert "if (!loadedOccurrences) return items.length;" in fn.group(0)


def test_the_folded_rows_stay_in_the_dom():
    """The save path reads rows by selector
    (`input[data-ge-name]`, `tr[data-ge-term-row]`). Folding is a <details>, not
    a filter — if the tail were built by omitting rows, saving a reviewed
    glossary would silently DELETE every rare entry, which is the series
    carry-over payload."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    tail = ts.split("function rareTail", 1)[1].split("\n}", 1)[0]
    assert "details" in tail
    # Both tails are populated with the same row builders as the main lists.
    assert "addNameChip(n, tailWrap)" in ts
    assert "addTermRow(term, rareBody)" in ts


# ─── the "no translation yet" filter ────────────────────────────────────────

def test_the_blanks_filter_hides_rather_than_moves():
    """A fourth tab holding COPIES of these rows would save each of them twice:
    `collectEditedGlossary` reads every `tr[data-ge-term-row]` under
    #glossary-edit-body, so a cloned row is a duplicated entry. Same invariant as
    D-282, failing the other way — a duplicate rather than a deletion."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    block = re.search(r"const blanksWrap = document\.createElement.*?\n  }\n",
                      ts, re.S)
    assert block, "the blanks-filter block was not found"
    body = block.group(0)
    assert "cloneNode" not in body, "the blanks filter clones rows — save would duplicate them"
    assert ".remove()" not in body, "the blanks filter detaches rows — save would delete them"
    assert 'classList.toggle("ge-blank-hidden"' in body


def test_the_blanks_filter_uses_its_own_class():
    """Sharing .ge-filtered-out with the search box would make whichever ran last
    clobber the other's decision."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    assert "ge-blank-hidden" in ts and ".ge-blank-hidden" in css
    block = re.search(r"const blanksWrap = document\.createElement.*?\n  }\n", ts, re.S)
    assert "ge-filtered-out" not in block.group(0)


def test_the_blanks_filter_opens_the_folded_tail():
    """Rare terms live in a collapsed <details>. A blank in there is invisible
    while the filter claims to be showing every blank — the same trap
    buildEditorFilter already handles for search."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    block = re.search(r"const blanksWrap = document\.createElement.*?\n  }\n", ts, re.S)
    assert "details.ge-rare-tail" in block.group(0)


def test_the_blanks_filter_does_not_rerun_while_typing():
    """Re-applying on input would make the row disappear under the cursor at the
    first character typed. Only the count updates live."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    block = re.search(r"const blanksWrap = document\.createElement.*?\n  }\n", ts, re.S)
    body = block.group(0)
    listener = re.search(r'termsPanel\.addEventListener\("input".*?\}\);', body, re.S)
    assert listener, "no live-count listener found"
    assert "apply()" not in listener.group(0), \
        "the input listener re-applies the filter — rows vanish while typing"
    assert "paintCount()" in listener.group(0)


def test_the_blanks_count_is_painted_after_the_rows_exist():
    """Shipped hidden once. The control is built above the table, so painting it
    where it is built counted zero `tr[data-ge-term-row]`, concluded there were
    no blanks, and set `lab.hidden = true` — on every book that had blanks to
    show. The first paint has to happen after the panel holds its rows, which
    includes the rare tail appended after the main table."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    build = ts.index("const blanksWrap = document.createElement")
    append = ts.index("termsPanel.appendChild(termsSec);")
    paint = ts.index("paintBlankCount?.();")
    assert build < append, "the blanks control moved below the panel assembly"
    assert paint > append, \
        "the blanks count is painted before the rows are in the DOM — it will hide itself"


def test_the_rare_tail_is_in_the_panel_before_that_paint():
    """The tail is appended after the main table. A count taken between the two
    would miss every blank that occurs once — which is 20 of the 42 on the
    measured book."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    rare = ts.index("const rareTerms = sortedTerms.filter")
    append = ts.index("termsPanel.appendChild(termsSec);")
    paint = ts.index("paintBlankCount?.();")
    assert rare < append < paint


# ─── the long-book coverage tip ─────────────────────────────────────────────

def _coverage_tip() -> str:
    import json as _json
    en = _json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    return en["glossaryCoverage.longBookCostTip"]


def test_the_coverage_tip_does_not_recommend_a_stronger_model():
    """It used to. That advice is measured FALSE — name-form coverage swings
    15-97 pp between two books on nearly every model, two runs of one model
    differ more than two models do (D-251), and GPT-5.4 scored below GPT-5.4 Mini
    at four times the cost (D-278). The app's own extraction hint says exactly
    that, so the old tip had the product contradicting itself on one screen.

    The tip no longer raises the idea at all, which is the strongest form of
    this rule — so the assertion is now the rule itself (never leave "pay for a
    stronger model" standing) rather than the presence of a rebuttal, which was
    only ever required because the tip brought it up first."""
    low = _coverage_tip().lower()
    assert "stronger" not in low or "will not fix it" in low, \
        "the tip suggests a stronger model without rebutting it"
    assert "extraction model" not in low or "will not fix it" in low, \
        "the tip points at the extraction model without rebutting it"


def test_the_coverage_tip_key_was_renamed_not_reused():
    """The 41 generated catalogues are regenerated only at a release sweep. Had
    the rewritten text kept the old key, every non-English UI would have gone on
    serving the RETIRED claim until then; a new key falls back to English
    instead. Untranslated beats wrong.

    `longBookTip` joins the dead list for the second rename: it explained Pass
    1a's sample fraction, which a terms-only run (D-316) does not even perform."""
    import json as _json
    en = _json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    for dead in ("glossaryCoverage.tip", "glossaryCoverage.recallTip",
                 "glossaryCoverage.longBookTip"):
        assert dead not in en, \
            f"{dead} is back in en.json — a stale translation would outrank the fix"
    assert "glossaryCoverage.longBookCostTip" in en
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert 't("glossaryCoverage.longBookCostTip"' in ts


def test_the_coverage_tip_does_not_quote_the_sample_fraction():
    """`glossary_coverage` is Pass 1a's sample fraction and nothing else
    (app/translatability.py). It still GATES the tip — it is the cheapest proxy
    for "this book is long" — but it may not be shown, for two reasons that
    arrived separately: the candidate pass reads 100 % of the prose and the term
    pass re-reads the book in slices, so one number described one of three
    reading steps as if it described all of them (D-286); and since D-316 a
    terms-only run skips Pass 1a altogether, so on that configuration the number
    describes a call that never happens."""
    tip = _coverage_tip()
    low = tip.lower()
    assert "{{pct}}" not in tip, \
        "the tip quotes the sample fraction again — it is Pass 1a's alone, and " \
        "a terms-only run has no Pass 1a"
    assert "the glossary samples only" not in low
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert "{ pct }" not in ts[ts.index("function appendGlossaryCoverage("):][:600], \
        "main.ts still interpolates pct into the tip"


def test_the_coverage_tip_says_what_it_is_now_for():
    """Its subject is COST. The glossary has been opt-in and not-recommended
    since D-303, so a user who switched it on has already read that it is
    usually not worth it; what a long book adds is that this is the shape where
    it costs most, because the term pass re-reads the text in slices and the
    slice count follows the length."""
    low = _coverage_tip().lower()
    assert "cost" in low or "expensive" in low, \
        "the long-book tip no longer mentions what the glossary costs"
    assert "slices" in low, \
        "the tip no longer says WHY length drives the price (the sliced term pass)"


# ─── review-before-translate is opt-out ─────────────────────────────────────

def test_review_before_translate_defaults_on():
    """Opt-out, not opt-in. Absent storage must read as ON — `!== "0"` rather
    than `=== "1"`, or every existing install silently keeps the old default."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    init = re.search(r"let reviewBeforePreference: boolean = \(\(\) => \{.*?\}\)\(\);",
                     ts, re.S)
    assert init, "reviewBeforePreference initialiser not found"
    body = init.group(0)
    assert 'localStorage.getItem(LS_KEY_REVIEW_BEFORE) !== "0"' in body, \
        "an absent key no longer reads as ON"
    assert "return true;" in body, "the private-mode fallback is not the default"


def test_one_owner_of_the_toggle_state():
    """Was four hand-mirrored copies of `disabled = !canReview; if (!canReview)
    checked = false`. Four copies of one rule is the shape D-272 was four bugs
    of, and this one now has to apply a remembered preference as well.

    This used to also require five call sites, which counted the copies rather
    than the rule — and counting them is exactly what missed the site that
    MATTERED: the pause in startTranslation never called the helper at all, it
    just re-derived a narrower predicate of its own. The three listeners now
    share `refreshReviewBeforeState`, so the call count legitimately dropped.
    What is pinned is the invariant the count was standing in for: nothing
    writes the toggle's state except the helper and the series override."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert ts.count("function applyReviewBeforeState(") == 1, \
        "more than one owner of the toggle's state"
    writes = re.findall(r"reviewBeforeTranslateToggle\.(checked|disabled) =", ts)
    # Two inside the helper, one in the deliberate series override. No more.
    assert len(writes) == 3, \
        f"a direct write to the toggle reappeared ({len(writes)} found, expected 3)"


def test_only_a_real_click_rewrites_the_preference():
    """The series override and the cascade both assign `.checked`
    programmatically, which fires no `change` event. If the preference were
    written from anywhere else, a forced tick would silently overwrite a
    deliberate opt-out."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    setters = re.findall(r"localStorage\.setItem\(LS_KEY_REVIEW_BEFORE", ts)
    assert len(setters) == 1, "the preference is persisted from more than one place"
    listener = re.search(
        r'reviewBeforeTranslateToggle\.addEventListener\("change".*?\}\);', ts, re.S)
    assert listener, "no change listener on the toggle"
    assert "localStorage.setItem(LS_KEY_REVIEW_BEFORE" in listener.group(0)


def test_the_series_override_still_wins():
    """A carry-over run force-ticks it so the user can see what came across from
    the earlier volume (`glossary.series.reviewOn`). That override predates the
    opt-out default and must survive it."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    body = ts.split("function setSeriesInheritanceUi(", 1)[1].split("\nfunction ", 1)[0]
    assert re.search(
        r"if \(active && !reviewBeforeTranslateToggle\.disabled\) \{\s*"
        r"reviewBeforeTranslateToggle\.checked = true;", body), \
        "the force-tick is gone, or no longer fires for every series run"
