"""Every phase has a name, and the name describes the phase it is on.

Bug-hunt part 10, R1 and R4 —
docs/FRONTEND_RENDERING_REVIEW_INVESTIGATION.md.

Three layers have to agree and none of them can see the other two:

  * `app/job_runner.py::_PHASE_LABEL_KEYS` turns the English label the engine
    writes into an i18n key.
  * `job_state.phase_label` (hot column) and `extra.phase_label_key` (a
    read-modify-WRITE blob) are both sticky — nothing clears them.
  * `main.ts::resolvePhaseLabel` prefers the KEY over the newer English label
    AND over its own `PHASE_LABELS` entry for the current phase.

Put together: a label with no key left the PREVIOUS phase's key in place and it
outranked everything fresher. Measured over the user's library at the time,
**14 of 187 stored job rows carried a stale key**, 11 of them finished batch
translations whose progress line, prep-box headline and every activity-log entry
still read "Reading book…". The English fallback was more correct than the
localized string — the localization layer is what made it wrong.

R4 is the same table read the other way: `labelForPhase`'s last resort is the
RAW PHASE ID, so a phase with neither a label nor a `PHASE_LABELS` entry shows
the user a string like `starting` or `finalizing`.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import re

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
RUNNER = (REPO / "app" / "job_runner.py").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))

PY_SOURCES = {
    "app/jobs.py": (REPO / "app" / "jobs.py").read_text(encoding="utf-8"),
    "cli/sidecar.py": (REPO / "cli" / "sidecar.py").read_text(encoding="utf-8"),
    "app/glossary_batch.py": (REPO / "app" / "glossary_batch.py").read_text(encoding="utf-8"),
    "app/job_runner.py": RUNNER,
}


def _phase_label_keys() -> dict[str, str]:
    body = re.search(
        r"_PHASE_LABEL_KEYS: dict\[str, str\] = \{(.*?)\n\}", RUNNER, re.S,
    ).group(1)
    return dict(re.findall(r'"([^"]+)":\s*"([^"]+)"', body))


def _phase_labels_ts() -> dict[str, str]:
    body = re.search(
        r"const PHASE_LABELS: Record<string, string> = \{(.*?)\n\};", TS, re.S,
    ).group(1)
    return dict(re.findall(r'^\s{2}(\w+):\s*t\("([^"]+)"\)', body, re.M))


def _emitted_phases() -> set[str]:
    """Every phase id the sidecar can write.

    BOTH forms, and the second one is the point: `glossary_register` is emitted
    through a variable (`cli/sidecar.py` `first_phase`), so a grep for
    `phase="..."` reports it as a dead `PHASE_LABELS` entry. A guard that only
    knows the literal form would have told us to delete a live phase's name.
    """
    out: set[str] = set()
    for src in PY_SOURCES.values():
        out |= set(re.findall(r'phase\s*=\s*"([a-z_]+)"', src))
        # `first_phase, first_label = "x", "…"` and friends
        out |= set(re.findall(r'first_phase,\s*first_label\s*=\s*\(?\s*"([a-z_]+)"', src))
    return out


def _emitted_labels() -> dict[str, str]:
    """Every literal `phase_label="…"` in the engine → the file it lives in."""
    out: dict[str, str] = {}
    for name, src in PY_SOURCES.items():
        if name == "app/job_runner.py":
            continue          # the map itself, not a call site
        for lbl in re.findall(r'phase_label\s*=\s*"([^"]*)"', src):
            out.setdefault(lbl, name)
    return out


# ── R1: every label carries its own key ──────────────────────────────────────

def test_every_phase_label_the_engine_writes_has_a_key():
    """The exact gap that produced the 14 stale rows.

    Eight of 25 distinct labels were missing, and four of those already had a
    `phase.*` string in en.json — the key existed and was simply never wired.
    """
    keys = _phase_label_keys()
    missing = {lbl: where for lbl, where in _emitted_labels().items() if lbl not in keys}
    assert not missing, (
        "labels with no i18n key — each one leaves the PREVIOUS phase's key in "
        f"`extra`, where it outranks everything fresher: {missing}"
    )


def test_every_key_in_the_map_exists_in_the_catalog():
    """A key that resolves to nothing renders the `defaultValue` — the English
    label — which looks like it works and silently defeats the whole layer."""
    missing = {lbl: key for lbl, key in _phase_label_keys().items() if key not in EN}
    assert not missing, f"_PHASE_LABEL_KEYS points at keys en.json does not have: {missing}"


# The catalog spells these the British way and the engine the American way.
# Deliberate and harmless — the key wins, so the catalog's spelling is what any
# user ever sees, and the engine's literal is only ever the map's lookup key.
# Listed rather than normalised away so a genuine REWORDING still fails below.
_SPELLING_VARIANTS = {
    "Analyzing book style…": "Analysing book style…",
    "Analyzing voice and style…": "Analysing voice and style…",
}


def test_english_in_the_map_matches_english_in_the_catalog():
    """The map is keyed by the literal the engine writes, so a reworded label
    silently stops matching. Comparing the two Englishes catches the rewording
    that a key-existence check cannot."""
    drift = {
        lbl: (key, EN[key])
        for lbl, key in _phase_label_keys().items()
        if key in EN and EN[key] != lbl and _SPELLING_VARIANTS.get(lbl) != EN[key]
    }
    assert not drift, (
        "the catalog's English has drifted from the label the engine writes; "
        f"the key is right but the two strings no longer say the same thing: {drift}"
    )


# ── R4: no phase renders as its own id ───────────────────────────────────────

def test_every_emitted_phase_has_a_frontend_label():
    """`labelForPhase`'s last resort is the raw phase string.

    `starting` is the first set_state of every job, on a row whose phase_label
    is still NULL — so it was the one phase with nothing at all to fall back on,
    and the screen literally read "starting".
    """
    labelled = set(_phase_labels_ts())
    missing = sorted(_emitted_phases() - labelled)
    assert not missing, (
        "phases with no PHASE_LABELS entry — the progress line shows the raw "
        f"phase id for these: {missing}"
    )


def test_phase_labels_has_no_entry_for_a_phase_nothing_emits():
    """The other direction: a dead entry is a rename nobody finished."""
    dead = sorted(set(_phase_labels_ts()) - _emitted_phases())
    assert not dead, f"PHASE_LABELS entries no emit site produces: {dead}"


def test_phase_labels_keys_all_exist_in_the_catalog():
    missing = {ph: key for ph, key in _phase_labels_ts().items() if key not in EN}
    assert not missing, f"PHASE_LABELS points at keys en.json does not have: {missing}"


# ── The structural half: a phase change drops the old label ──────────────────

@pytest.mark.asyncio
async def test_a_phase_change_without_a_label_clears_the_previous_one(tmp_path):
    """The mechanism, exercised against a real SQLite row.

    Both `phase_label` and `phase_label_key` survive a phase change unless
    something clears them, and the frontend prefers the key. This is the clear.
    """
    from app.job_runner import JobRunner

    runner = JobRunner(tmp_path / "state.db")
    await runner.start()
    try:
        await runner.set_state("j1", phase="reading_epub", phase_label="Reading book…")
        st = await runner.get_state("j1")
        assert st["phase_label"] == "Reading book…"
        assert st["phase_label_key"] == "phase.readingEpub"

        # A later phase that brings no label of its own must not inherit either.
        await runner.set_state("j1", phase="submitting_batch")
        st = await runner.get_state("j1")
        assert st["phase"] == "submitting_batch"
        assert st["phase_label"] is None, "the previous phase's label survived"
        assert st["phase_label_key"] is None, (
            "the previous phase's i18n KEY survived — this is the one that "
            "outranks everything and produced the 11 finished jobs still "
            "reading 'Reading book…'"
        )
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_same_phase_tick_keeps_the_label_it_was_given(tmp_path):
    """The reason the clear is gated on the phase CHANGING.

    The translate loop re-sets `phase="translating"` once per chapter with no
    label (app/jobs.py:2129), and the preview does the same with a per-chapter
    label (:5370). Clearing on every unlabelled write would blank the label on
    every chapter boundary — a progress line that flickers to "Translating
    chapters…" and back for the length of the book.
    """
    from app.job_runner import JobRunner

    runner = JobRunner(tmp_path / "state.db")
    await runner.start()
    try:
        await runner.set_state(
            "j2", phase="translating",
            phase_label="Translating Chapter 3…",
            phase_label_key="phase.translatingNamed",
            phase_label_params={"chapter": "Chapter 3"},
        )
        await runner.set_state("j2", phase="translating", current_chapter=4)
        st = await runner.get_state("j2")
        assert st["phase_label"] == "Translating Chapter 3…"
        assert st["phase_label_key"] == "phase.translatingNamed"
        assert st["phase_label_params"] == {"chapter": "Chapter 3"}
    finally:
        await runner.stop()


def test_the_resolver_still_prefers_a_key_over_the_english_fallback():
    """Ordering is unchanged on purpose.

    With the clear in place a key can only ever describe the CURRENT phase, and
    the key is what carries parametric labels (a chapter name). Reordering to
    put `PHASE_LABELS` first would throw away the chapter name on every tick.
    """
    fn = TS[TS.index("function resolvePhaseLabel("):]
    fn = fn[:fn.index("\n}")]
    assert fn.index("evt.phase_label_key") < fn.index("PHASE_LABELS[evt.phase]"), (
        "resolvePhaseLabel no longer prefers the key — parametric labels "
        "(a chapter name) would be replaced by the generic phase name"
    )


# ── R5: the rest of the progress line is translated too ──────────────────────

def test_the_progress_counter_is_not_hardcoded_english():
    """"Chapter 12 of 200", in English, on all 42 interface languages.

    `scripts/i18n-audit.mjs` reported the app two strings from done and could
    not see this one: it inspects literals AT the sink, and the only literal at
    the sink was " of " — two letters, under its three-letter word filter —
    while the noun sat in a variable. A guard that greps for the words is the
    cheap half of closing that blind spot.

    The counter used to pick between two keys — "sections" while batch was
    Applying, "chapters" otherwise. That branch is gone (D-377): `total` is
    `len(doc_items)` on every path, so the position was always a spine position
    and calling it a chapter number was the false half of the pair. What this
    test protects is unchanged and is NOT the branch count — it is that the
    counter is assembled by `t()` rather than by concatenating an English noun.
    """
    render = TS[TS.index('case "translating":'):]
    render = render[:render.index("case \"complete\"")] if "case \"complete\"" in render else render[:20000]
    assert 'const unit = applying ? "Section" : "Chapter"' not in render
    assert 't("progress.sectionOf"' in render, (
        "the progress counter is built from English literals again"
    )
    assert 't("progress.chapterOf"' not in render, (
        "the counter is back to calling a spine position a chapter number — "
        "the two-number clash D-377 removed (screen said 'Chapter 14 of 26' on "
        "a book whose chapter 14 is named '9', 5 of the 26 being apparatus)"
    )
    assert "progress.sectionOf" in EN, "progress.sectionOf missing from en.json"
    assert "{{current}}" in EN["progress.sectionOf"]
    assert "{{total}}" in EN["progress.sectionOf"]


def test_an_unnamed_chapter_tile_falls_through_to_the_translated_label():
    """The same shape, and here the English string was load-bearing.

    The grid used to name an unnamed chapter `Chapter ${i+1}` — which made
    `chapterBoxTitle`'s existing `t("grid.chapterLabel", { num })` unreachable,
    AND was compared against literally "Chapter 1" by the label backfill. An
    empty label is the honest sentinel and lets the translated fallback run.
    """
    grid = TS[TS.index("function updateChapterGrid("):]
    grid = grid[:grid.index("\nfunction ")]
    assert "`Chapter ${i + 1}`" not in grid, (
        "the grid labels unnamed chapters in English again")
    assert '=== "Chapter 1"' not in grid, (
        "the backfill sentinel is comparing against an English literal again")
    assert 'label: chapterLabelsCache?.[i] || ""' in grid
    assert 't("grid.chapterLabel"' in TS


def test_no_phase_label_is_passed_to_render_as_a_bare_english_literal():
    """Three call sites handed `render()` an English `phaseLabel` directly
    ("Recovering…", "Starting…", "Starting polish…") — invisible to the audit
    because an object property is not a DOM sink."""
    bare = re.findall(r'phaseLabel:\s*"([^"]+)"', TS)
    assert not bare, f"phaseLabel passed as a raw English string: {bare}"
