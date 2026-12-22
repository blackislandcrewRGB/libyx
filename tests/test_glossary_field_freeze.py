"""The freeze invariant: `extracted_by` must never claim a field the run did not produce.

STEP 1 of the extraction-side field-selection work
(`docs/EXTRACTION_FIELD_SELECTION_INVESTIGATION.md` §6). Written before any of
it, because the failure it guards against is silent and permanent.

The rule the whole thing hangs on
--------------------------------
`extracted_by` is provenance, and the idempotency check in
`_run_glossary_as_phase` reads it to decide whether a book still owes a pass
(D-283). A map that claims a field the run never produced therefore does not
merely misreport — it tells every future run that the work is done. The user
re-ticks the field, presses Start, and nothing happens, for ever, with no error
anywhere. D-283 spent a session closing exactly that hole at *pass*
granularity; the moment fields become individually selectable it reopens one
level down, at every site that stamps the map.

What makes this test able to fail
---------------------------------
Today every stamping site writes a hard-coded literal, and today that is
honest, because a pass that runs always produces all of its fields. So the
behaviour tests below pass now and are not decoration: they pin the two
properties a naive field-selection patch breaks first — a run that skipped Pass
1a must leave no Pass 1a provenance (`test_voice_only_run_*`), and a glossary
missing a requested field must NOT be skipped (`test_missing_provenance_*`).

The sweep at the bottom is the part with teeth. It enumerates every site that
writes `extracted_by` and fails when one is added, removed or renamed — so
field selection cannot be implemented without someone reading this file. The
enumeration is by enclosing function, not line number, so ordinary edits above
a site do not break it.

Run with: python3 -m pytest tests/test_glossary_field_freeze.py -v
"""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]

# The four fields Pass 1a owns. Mirrors `app.glossary._PASS1A_FIELDS`; asserted
# against it below rather than trusted, because a divergence here would make
# every assertion in this file quietly weaker.
_PASS1A = ("names", "terms", "idiomatic_phrases", "name_renderings")

_VOICE_PROFILE = {
    "tone": "formal",
    "register": "literary",
    "narrator_pov": "third-person omniscient",
    "sentence_rhythm": "measured",
}


def test_pass1a_field_tuple_matches_the_pipeline():
    """This file's idea of "the Pass 1a fields" is the pipeline's, or the rest
    of the module tests a set nothing else uses."""
    from app.glossary import _PASS1A_FIELDS

    assert tuple(f for f, _ in _PASS1A_FIELDS) == _PASS1A


def _setup_book(work_root: Path, epub_id: str, *, glossary: dict | None) -> Path:
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Kapitel 1")])
    )
    if glossary is not None:
        (book_root / "glossary.json").write_text(
            json.dumps(glossary), encoding="utf-8")
    return book_root


def _run_phase(runner, epub_id, paths, **kw):
    """Drive _run_glossary_as_phase, recording whether Pass 1a was reached."""
    from cli.sidecar import _run_glossary_as_phase
    from app.glossary import FastGlossary, Glossary, StyleAnalysis

    fast_calls: list = []
    style_calls: list = []

    fast = FastGlossary.model_validate(
        {"names": ["Anna"], "terms": [{"term": "samskara", "description": "i"}]})
    style = StyleAnalysis.model_validate({"voice_profile": _VOICE_PROFILE})

    async def fake_fast(*a, **k):
        fast_calls.append(k)
        return fast

    async def fake_style(*a, **k):
        style_calls.append(k)
        return style, 1

    async def _go():
        await runner.start()
        await _run_glossary_as_phase(
            runner, job_id="freeze-job", epub_id=epub_id,
            target_language="svenska", **kw)

    with (
        patch("app.storage.book_paths", return_value=paths),
        patch("app.glossary.build_glossary_fast", new=fake_fast),
        patch("app.glossary.build_style_analysis_realtime", new=fake_style),
        patch("app.glossary.merge_glossaries",
              return_value=Glossary.model_validate({
                  "names": ["Anna"],
                  "terms": [{"term": "samskara", "description": "i"}],
                  "voice_profile": _VOICE_PROFILE,
                  "schema_version": "2.0",
                  "extracted_by": {f: "fast" for f in _PASS1A},
              })),
    ):
        asyncio.run(_go())
    return fast_calls, style_calls


# ── The freeze itself ────────────────────────────────────────────────────────

def test_voice_only_run_leaves_no_pass1a_provenance(tmp_path, make_runner):
    """A run that skipped Pass 1a must not claim it.

    This is the property that makes recovery possible at all. If a run which
    produced no names still stamps `names`, the book is finished — nothing
    downstream can tell the difference between "extracted and found none" and
    "never extracted", which is the whole reason D-283 chose provenance over an
    empty-list probe.
    """
    from app.storage import BookPaths

    epub_id = "voiceonly"
    root = _setup_book(tmp_path / "w", epub_id, glossary=None)
    paths = BookPaths(epub_id=epub_id, root=root)

    _run_phase(make_runner(), epub_id, paths,
               run_fast_pass=False, run_style_pass=True)

    saved = json.loads((root / "glossary.json").read_text(encoding="utf-8"))
    eb = saved.get("extracted_by") or {}
    claimed = [f for f in _PASS1A if f in eb]
    assert not claimed, (
        f"a voice-only run stamped Pass 1a provenance for {claimed} — every "
        f"later run will now believe the extraction happened, and no flow "
        f"re-runs it on the same epub_id"
    )


def test_missing_provenance_makes_the_next_run_extract(tmp_path, make_runner):
    """The recovery half: a glossary with no `names` provenance still owes Pass 1a.

    This is the assertion a naive field-selection patch breaks. Turn a field
    off, let a stamping site write it anyway, and this test is the one that
    goes red — which is why it is parameterised on the field name rather than
    hard-coded to `names`.
    """
    from app.storage import BookPaths

    epub_id = "owed"
    root = _setup_book(tmp_path / "w", epub_id, glossary={
        "names": [], "terms": [],
        "voice_profile": _VOICE_PROFILE,
        "schema_version": "2.0",
        # A voice-only run's output: voice provenance only.
        "extracted_by": {"voice_profile": "style"},
    })
    paths = BookPaths(epub_id=epub_id, root=root)

    with patch("cli.sidecar._upgrade_glossary_names",
               new_callable=AsyncMock, return_value=True) as upg:
        _run_phase(make_runner(), epub_id, paths,
                   run_fast_pass=True, run_style_pass=False)

    assert upg.await_count == 1, (
        "a glossary carrying no `names` provenance was skipped — the book is "
        "frozen out of its name list with no error and no way back"
    )


def test_present_provenance_is_not_re_extracted(tmp_path, make_runner):
    """The mirror, and it is not symmetry for its own sake: a rule that never
    skips would re-bill Pass 1a on every resume of every book."""
    from app.storage import BookPaths

    epub_id = "settled"
    root = _setup_book(tmp_path / "w", epub_id, glossary={
        "names": ["Anna"], "terms": [],
        "voice_profile": _VOICE_PROFILE,
        "schema_version": "2.0",
        "extracted_by": {f: "fast" for f in _PASS1A} | {"voice_profile": "style"},
    })
    paths = BookPaths(epub_id=epub_id, root=root)

    with patch("cli.sidecar._upgrade_glossary_names",
               new_callable=AsyncMock, return_value=True) as upg:
        fast_calls, _ = _run_phase(make_runner(), epub_id, paths,
                                   run_fast_pass=True, run_style_pass=True)

    assert upg.await_count == 0
    assert fast_calls == []


def test_an_empty_names_list_is_not_the_marker(tmp_path, make_runner):
    """D-283's actual finding, pinned: the probe is provenance, never emptiness.

    A real extraction that legitimately found no names is indistinguishable
    from no extraction if the list is the probe — and every book in the
    reference library would then re-extract on every run.
    """
    from app.storage import BookPaths

    epub_id = "emptybutdone"
    root = _setup_book(tmp_path / "w", epub_id, glossary={
        "names": [],  # genuinely none found
        "terms": [{"term": "samskara", "description": "i"}],
        "voice_profile": _VOICE_PROFILE,
        "schema_version": "2.0",
        "extracted_by": {f: "fast" for f in _PASS1A} | {"voice_profile": "style"},
    })
    paths = BookPaths(epub_id=epub_id, root=root)

    with patch("cli.sidecar._upgrade_glossary_names",
               new_callable=AsyncMock, return_value=True) as upg:
        _run_phase(make_runner(), epub_id, paths,
                   run_fast_pass=True, run_style_pass=True)

    assert upg.await_count == 0, (
        "an empty names list was read as a missing extraction — that re-bills "
        "Pass 1a for every book whose text genuinely has no proper nouns"
    )


# ── The sweep: every site that stamps the map ────────────────────────────────
#
# Pinned by ENCLOSING FUNCTION rather than line number, so edits above a site
# do not break the test and a moved site is still recognised.

_SOURCES = ("app/jobs.py", "app/glossary.py", "cli/sidecar.py")

# function name -> why it stamps, for the failure message.
#
# Enumerated by the sweep rather than by hand, and that mattered: two of the
# names in the first draft of this table were wrong (the writes live in
# `generate_glossary_two_pass_job` and `_prepare_preview_glossary`, not in the
# job functions that call them), and the investigation that preceded this file
# counted seven sites where there are eight.
_KNOWN_WRITERS = {
    "generate_glossary_two_pass_job": "realtime/batch Pass 1a fast-only write",
    "_prepare_preview_glossary":      "preview Pass 1a write + the voice-only pop-back",
    "build_glossary_with_model":      "single-call backfill (stamps 9 fields)",
    "merge_glossaries":               "Pass 1a + Pass 1b merge (stamps 8 fields)",
    "merge_series_glossary":          "series carry-over: seed's map wins over fresh",
    "_upgrade_glossary_names":        "Pass 1a-only upgrade",
    "_run_glossary_as_phase":         "the phase's own fast-only write",
    "_top_up_glossary_scope":         "D-717 top-up: Pass 1a on the unread "
                                      "chapters, only the requested fields",
    # `_upgrade_glossary_voice_style` used to be here and no longer stamps: its
    # merge moved into the function below so the batch collector could share it
    # instead of writing a second one. That the upgrade still DELEGATES is
    # pinned by test_the_upgrade_paths_carry_the_selection_through — this
    # registry only tracks where the stamp is written.
    "merge_style_into_glossary":      "Pass 1b's four fields, shared by the "
                                      "upgrade path and the batch collector",
}


def _writer_functions() -> dict[str, set[str]]:
    """{file: {enclosing function name}} for every `extracted_by` assignment."""
    found: dict[str, set[str]] = {}
    for rel in _SOURCES:
        path = _ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()

        class V(ast.NodeVisitor):
            def __init__(self):
                self.stack: list[str] = []

            def _fn(self, node):
                self.stack.append(node.name)
                self.generic_visit(node)
                self.stack.pop()

            visit_FunctionDef = _fn
            visit_AsyncFunctionDef = _fn

            def _hit(self):
                if self.stack:
                    names.add(self.stack[-1])

            def visit_Assign(self, node):
                for t in node.targets:
                    if (isinstance(t, ast.Attribute) and t.attr == "extracted_by") or (
                        isinstance(t, ast.Subscript)
                        and isinstance(t.slice, ast.Constant)
                        and t.slice.value == "extracted_by"
                    ):
                        self._hit()
                self.generic_visit(node)

            def visit_keyword(self, node):
                if node.arg == "extracted_by":
                    self._hit()
                self.generic_visit(node)

        V().visit(tree)
        found[rel] = names
    return found


def test_every_site_that_stamps_provenance_is_accounted_for():
    """Field selection cannot be built without reading this file.

    Each of these writes the map the idempotency rule trusts. When fields
    become individually selectable, every one of them has to stamp *what was
    asked for* rather than a literal — and a site nobody remembered is how the
    freeze ships. Enumerated from source so a new one cannot hide.
    """
    found = _writer_functions()
    all_fns = {fn for fns in found.values() for fn in fns}
    unknown = all_fns - set(_KNOWN_WRITERS)
    missing = set(_KNOWN_WRITERS) - all_fns

    assert not unknown, (
        f"new site(s) stamping `extracted_by`: {sorted(unknown)}. Every one "
        f"must stamp only the fields the run produced — see the module "
        f"docstring — then add it to _KNOWN_WRITERS with a one-line reason."
    )
    assert not missing, (
        f"site(s) in _KNOWN_WRITERS no longer stamp `extracted_by`: "
        f"{sorted(missing)}. If one was removed on purpose, drop it here; if "
        f"it was renamed, the pin has to follow it."
    )


# ── The owner (step 2) ───────────────────────────────────────────────────────

def test_provenance_builders_reproduce_the_literals_they_replaced():
    """Byte-identical, key order included — this map is serialised to disk.

    Eight sites spelled these dicts out by hand; folding them into one owner
    must not rewrite every book's glossary.json for no reason, so the order is
    asserted as well as the content.
    """
    import json
    from app.glossary import (
        _SINGLE_CALL_FIELD_NAMES, pass1a_provenance, pass1b_provenance,
    )

    old_1a = {"names": "F", "terms": "F",
              "idiomatic_phrases": "F", "name_renderings": "F"}
    old_merged = old_1a | {"voice_profile": "S", "character_voices": "S",
                           "style_examples": "S", "cultural_notes": "S"}
    old_single = {f: "M" for f in (
        "names", "terms", "style_notes", "voice_profile", "idiomatic_phrases",
        "character_voices", "style_examples", "cultural_notes", "name_renderings")}

    assert json.dumps(pass1a_provenance("F")) == json.dumps(old_1a)
    assert json.dumps({**pass1a_provenance("F"), **pass1b_provenance("S")}) \
        == json.dumps(old_merged)
    assert json.dumps({f: "M" for f in _SINGLE_CALL_FIELD_NAMES}) \
        == json.dumps(old_single)


def test_provenance_builders_stamp_only_what_was_produced():
    """The hook per-field selection lands on, and the guard against a caller
    inventing a field — provenance for something no pass can satisfy is the
    freeze in its purest form."""
    from app.glossary import pass1a_provenance, pass1b_provenance

    assert pass1a_provenance("F", produced={"terms"}) == {"terms": "F"}
    assert pass1a_provenance("F", produced=[]) == {}
    assert pass1a_provenance("F", produced={"terms", "not_a_field"}) == {"terms": "F"}
    assert pass1b_provenance("S", produced={"voice_profile"}) == {"voice_profile": "S"}


def test_the_owed_decision_asks_two_different_questions_on_purpose():
    """Names is answered by provenance, voice by the artefact — and swapping
    either for the other is a defect with a measured history.

    Voice must NOT be provenance-driven: a Pass 1b that failed leaves a valid
    glossary with no voice in it, and that is the state the upgrade repairs.
    Names must NOT be artefact-driven: an extraction that legitimately found no
    proper nouns would then re-run on every job, for ever (D-283).
    """
    from app.glossary import glossary_work_owed

    # A failed Pass 1b: provenance present, artefact absent → still owed.
    degraded = {"names": ["A"], "extracted_by": {"names": "F", "voice_profile": "S"}}
    assert glossary_work_owed(
        degraded, run_fast_pass=False, run_style_pass=True) == (False, True)

    # A real extraction that found nothing: artefact empty, provenance present
    # → NOT owed.
    barren = {"names": [], "voice_profile": {"tone": "x"},
              "extracted_by": {"names": "F"}}
    assert glossary_work_owed(
        barren, run_fast_pass=True, run_style_pass=True) == (False, False)

    # Nothing requested is never owed, whatever the file says.
    assert glossary_work_owed(
        {}, run_fast_pass=False, run_style_pass=False) == (False, False)

    # A voice-only glossary owes its names half the moment one is requested.
    voice_only = {"voice_profile": {"tone": "x"}, "extracted_by": {"voice_profile": "S"}}
    assert glossary_work_owed(
        voice_only, run_fast_pass=True, run_style_pass=True) == (True, False)


# ── The stored selection (step 3) ────────────────────────────────────────────

def test_absent_or_malformed_selection_means_every_field():
    """Every glossary written before `collect_fields` existed, and every
    hand-edited one, must behave exactly as it did."""
    from app.glossary import PASS1A_FIELD_NAMES, collect_fields_of

    for value in (None, {}, {"collect_fields": None}, {"collect_fields": "terms"},
                  {"collect_fields": []}, {"collect_fields": ["not_a_field"]},
                  {"collect_fields": 7}):
        assert collect_fields_of(value) == PASS1A_FIELD_NAMES, value


def test_a_stored_selection_is_read_back_in_pipeline_order():
    from app.glossary import collect_fields_of

    assert collect_fields_of({"collect_fields": ["terms"]}) == ("terms",)
    # Order follows the pipeline's, not the caller's, so two glossaries listing
    # the same fields differently cannot disagree downstream.
    assert collect_fields_of({"collect_fields": ["terms", "names"]}) == ("names", "terms")


def test_a_terms_only_glossary_is_not_billed_for_names_on_continue():
    """Trap 4.2, the reason step 3 exists — and it is D-299 in a new field.

    `GlossaryInfo.extract_model` falls back from `names` to `terms`, so a
    terms-only glossary makes the Library's Continue tick Auto-glossary on. With
    the toggle as the only input, `names` reads as outstanding and the run bills
    a Pass 1a the user explicitly declined — on the remembered extraction model,
    which may be a different provider than the translation itself.

    The stored decision is the only thing that can tell that apart from a real
    request, which is the second assertion.
    """
    from app.glossary import glossary_work_owed

    terms_only = {
        "names": [], "terms": [{"term": "sarrow", "description": "d"}],
        "collect_fields": ["terms"],
        "extracted_by": {"terms": "fast"},
    }
    # Continue: the toggle is on, but this book was never built to collect names.
    assert glossary_work_owed(
        terms_only, run_fast_pass=True, run_style_pass=False)[0] is False, (
        "a terms-only book was billed for a names extraction it declined — "
        "D-299 in a new field"
    )
    # The user asks for names as well: now it IS owed, and charged, correctly.
    assert glossary_work_owed(
        terms_only, run_fast_pass=True, run_style_pass=False,
        requested_fields=("names", "terms"))[0] is True


def test_growing_the_selection_without_touching_names_is_still_owed():
    """The case the `names` clause does not cover, and it is the one the whole
    feature is for.

    A user who collected terms only and later wants idiomatic phrases as well
    has grown their request without mentioning names. `names_unproven` is false
    (names was never asked for), `nothing_recorded` is false (`terms` carries
    provenance) — only `request_grew` sees it. Without this test that clause is
    dead weight: dropping it kills nothing, which is how it was found.
    """
    from app.glossary import glossary_work_owed

    terms_only = {
        "terms": [{"term": "sarrow", "description": "d"}],
        "collect_fields": ["terms"],
        "extracted_by": {"terms": "fast"},
    }
    assert glossary_work_owed(
        terms_only, run_fast_pass=True, run_style_pass=False,
        requested_fields=("terms",))[0] is False
    assert glossary_work_owed(
        terms_only, run_fast_pass=True, run_style_pass=False,
        requested_fields=("terms", "idiomatic_phrases"))[0] is True, (
        "adding a field to an existing selection was silently refused — the "
        "user can never opt back into something they turned off"
    )


def test_the_partial_stamp_49_of_69_books_carry_is_not_read_as_owed():
    """Measured before it was generalised, and it changed the rule.

    49 of the 69 glossaries in the reference library carry `names`, `terms` and
    `idiomatic_phrases` but not `name_renderings` — a partial stamp from an
    older writer. Under an "any requested field missing" probe every one of
    them reports an outstanding Pass 1a and is re-extracted and re-billed on
    its next run. The shipped probe is "none of the requested fields carries
    provenance", which is identical to the old rule on all 69.
    """
    from app.glossary import glossary_work_owed

    library_shape = {
        "names": ["Anna"], "terms": [],
        "extracted_by": {"names": "f", "terms": "f", "idiomatic_phrases": "f"},
    }
    assert glossary_work_owed(
        library_shape, run_fast_pass=True, run_style_pass=False)[0] is False, (
        "the 49 library books with a partial Pass 1a stamp would each be "
        "re-extracted and re-billed"
    )


def test_merge_glossaries_does_not_reset_the_selection():
    """It builds a Glossary from scratch, so a user-set field it does not carry
    is silently reset the moment Pass 1b succeeds — which is why `name_policy`
    is threaded through it, and why this one has to be too."""
    from app.glossary import FastGlossary, StyleAnalysis, merge_glossaries

    fast = FastGlossary.model_validate({"names": [], "terms": []})
    style = StyleAnalysis.model_validate({"voice_profile": _VOICE_PROFILE})
    merged = merge_glossaries(fast, style, "F", "S", collect_fields=["terms"])
    assert merged.collect_fields == ["terms"]


def test_the_upgrade_paths_carry_the_selection_through():
    """Both upgrades copy the existing dict and overwrite their own fields, so
    the selection rides along. Pinned because switching either to a
    from-scratch build would drop it silently.

    The voice upgrade no longer holds the copy itself: the merge moved into
    `app.glossary.merge_style_into_glossary` so the batch collector could share
    it rather than hand-roll a second one. The invariant is unchanged, so this
    follows it across the move instead of dropping the check — it asserts the
    upgrade DELEGATES, and that what it delegates to is the thing that starts
    from the existing glossary. Checking only one half would let either end
    stop copying while the test stayed green.
    """
    import inspect

    import cli.sidecar as sc
    from app.glossary import merge_style_into_glossary

    assert "dict(existing)" in inspect.getsource(sc._upgrade_glossary_names), (
        "_upgrade_glossary_names no longer starts from the existing glossary — "
        "collect_fields (and name_policy, and formality) are dropped"
    )
    assert "merge_style_into_glossary" in inspect.getsource(
        sc._upgrade_glossary_voice_style), (
        "_upgrade_glossary_voice_style no longer delegates the merge — if it "
        "grew its own again, this test is checking the wrong function"
    )
    assert "dict(existing)" in inspect.getsource(merge_style_into_glossary), (
        "merge_style_into_glossary no longer starts from the existing glossary "
        "— every field outside Pass 1b's four is dropped, including user edits"
    )


def _function_node(rel: str, name: str) -> ast.AST:
    tree = ast.parse((_ROOT / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {rel}")


def test_the_upgrade_path_derives_its_field_list_instead_of_repeating_it():
    """`_upgrade_glossary_names` builds its provenance keys from `_PASS1A_FIELDS`.

    That is the shape all eight sites need, and this is the one worked example
    in the tree — a regression to a hard-coded literal here removes the pattern
    the rest are meant to copy, and with per-field selection a literal is
    precisely how a field the user turned off gets re-claimed.

    Checked on the syntax tree, not with a substring search. The first version
    of this test looked for `_PASS1A_FIELDS` anywhere in the function text and
    passed against a mutation that replaced the usage with a literal — because
    the name still appeared in the function's own import line. Green for the
    wrong reason is the failure mode this whole module exists to prevent, so it
    is worth one extra parse.
    """
    fn = _function_node("cli/sidecar.py", "_upgrade_glossary_names")
    literal_sets = []
    for node in ast.walk(fn):
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            vals = {e.value for e in node.elts
                    if isinstance(e, ast.Constant) and isinstance(e.value, str)}
            if vals:
                literal_sets.append(vals)
    repeated = [s for s in literal_sets if set(_PASS1A) <= s]
    assert not repeated, (
        f"_upgrade_glossary_names hard-codes the Pass 1a field list {repeated} "
        f"instead of deriving it from _PASS1A_FIELDS — the two will drift, and "
        f"the drift stamps provenance for a field that was never asked for"
    )

    derived = any(
        isinstance(n, ast.Name) and n.id == "_PASS1A_FIELDS"
        for stmt in ast.walk(fn)
        if isinstance(stmt, ast.Assign)
        for n in ast.walk(stmt.value)
    )
    assert derived, (
        "_upgrade_glossary_names no longer assigns anything derived from "
        "_PASS1A_FIELDS — the worked example is gone"
    )


# ── The stamp is honest, not merely neutralised (step 4) ─────────────────────
#
# Steps 1-3 shipped with every site still stamping all four Pass 1a fields and
# `collect_fields` doing the protecting through `request_grew`. Measured on a
# real terms-only run (Crows Discover Fire, session 224): the file came out
# claiming `names`, `idiomatic_phrases` and `name_renderings` provenance from a
# Pass 1a that logged "nothing requested — skipping the call".
#
# That is inert only while both fields survive together. The false claim lives
# in `extracted_by` and the thing that neutralises it lives in
# `collect_fields`, so any glossary that keeps the first and loses the second
# is frozen on names for ever — which is the exact failure this module exists
# to prevent, one indirection away from where it was being prevented.

def test_the_stamp_alone_protects_when_the_selection_is_lost():
    """The bearing test: honesty in `extracted_by` must not depend on
    `collect_fields` surviving alongside it.

    `collect_fields_of` falls back to *every field* when the selection is
    absent or malformed — deliberately, so an old book behaves as it always
    did. Combine that fallback with a stamp that claims all four fields and
    every clause of `glossary_work_owed` reads false: `names_unproven` because
    the map claims names, `nothing_recorded` because it claims everything,
    `request_grew` because the fallback says everything was already wanted.
    Owed comes out False and the book can never extract names again.

    Built through the real writer rather than by hand, so it fails if
    `merge_glossaries` regresses to an unconditional stamp.
    """
    from app.glossary import (
        FastGlossary, StyleAnalysis, glossary_work_owed, merge_glossaries,
    )

    fast = FastGlossary.model_validate(
        {"names": [], "terms": [{"term": "sarrow", "description": "d"}]})
    style = StyleAnalysis.model_validate({"voice_profile": _VOICE_PROFILE})
    on_disk = merge_glossaries(
        fast, style, "F", "S", collect_fields=["terms"]
    ).model_dump(by_alias=True)

    assert set(on_disk["extracted_by"]) & set(_PASS1A) == {"terms"}, (
        f"a terms-only run stamped {sorted(set(on_disk['extracted_by']) & set(_PASS1A))} "
        f"— it produced only terms"
    )

    # An older writer, a hand edit, a merge path that does not carry it: the
    # selection is gone and only the stamp is left to tell the truth.
    on_disk.pop("collect_fields", None)
    assert glossary_work_owed(
        on_disk, run_fast_pass=True, run_style_pass=False)[0] is True, (
        "a terms-only glossary that lost its selection can never extract "
        "names again — the stamp claimed a Pass 1a that never ran"
    )


def test_every_pass1a_stamp_says_what_it_produced():
    """No site may call `pass1a_provenance` without `produced=`.

    The bare call means "all four fields", which is the literal these builders
    replaced and is only honest when the run collected everything. A new site
    that omits it reintroduces the false claim silently — nothing fails, the
    glossary merely starts lying — so the omission is what this catches.

    Checked on the syntax tree for `test_the_upgrade_path_derives_...`'s
    reason: a substring search passes on the import line alone.
    """
    offenders: list[str] = []
    for rel in _SOURCES:
        tree = ast.parse((_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "pass1a_provenance"
                    and not any(k.arg == "produced" for k in node.keywords)):
                offenders.append(f"{rel}:{node.lineno}")

    assert not offenders, (
        f"pass1a_provenance called without `produced=` at {offenders}. A bare "
        f"call stamps all four fields, which claims an extraction the run may "
        f"not have made — pass pass1a_fields_requested(collect_fields)."
    )


def test_the_requested_fields_normaliser_has_one_owner():
    """`collect_fields_of` (stored side) and every stamp (live side) ask the
    same question of two shapes. Three inline copies of it existed; the third
    is what stamped names on a terms-only book.

    Malformed input falls back to every field on both sides — asserted
    together, because a fallback that differs between them is a book that
    extracts one set and records another.
    """
    from app.glossary import (
        PASS1A_FIELD_NAMES, collect_fields_of, pass1a_fields_requested,
    )

    assert pass1a_fields_requested(None) == PASS1A_FIELD_NAMES
    assert pass1a_fields_requested([]) == PASS1A_FIELD_NAMES
    assert pass1a_fields_requested(["nonsense"]) == PASS1A_FIELD_NAMES
    assert pass1a_fields_requested("terms") == PASS1A_FIELD_NAMES  # not a list
    assert pass1a_fields_requested(["terms"]) == ("terms",)
    # Pipeline order, not the caller's order — this tuple is serialised.
    assert pass1a_fields_requested(["name_renderings", "names"]) \
        == ("names", "name_renderings")

    for raw in (None, [], ["nonsense"], ["terms"], ["names", "terms"]):
        assert collect_fields_of({"collect_fields": raw}) \
            == pass1a_fields_requested(raw), (
            f"the stored and live readers disagree on {raw!r}"
        )
    assert collect_fields_of(None) == PASS1A_FIELD_NAMES


def test_the_upgrade_stamps_only_the_fields_it_was_asked_to_add(tmp_path):
    """Drives the real `_upgrade_glossary_names` and reads the file it wrote.

    The upgrade is the one path that stamps by loop rather than through
    `pass1a_provenance`, so the sweep above cannot see it. A user adding names
    to a terms-only book has said nothing about idioms; stamping them here
    means the idiom checkbox can never be honoured afterwards — the same freeze
    from the other direction.
    """
    from app.glossary import FastGlossary
    from app.job_runner import JobRunner
    from app.storage import BookPaths
    from cli.sidecar import _upgrade_glossary_names

    root = tmp_path / "book"
    root.mkdir()
    (root / "source.epub").write_bytes(build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter 1")]))
    paths = BookPaths(epub_id="termsonly", root=root)

    existing = {
        "names": [], "terms": [{"term": "sarrow", "description": "d"}],
        "idiomatic_phrases": [], "name_renderings": [],
        "collect_fields": ["terms"],
        "extracted_by": {"terms": "old-model"},
        "schema_version": "2.0",
    }
    fresh = {"names": ["Anna"], "terms": [{"term": "sarrow", "description": "d"}],
             "idiomatic_phrases": [], "name_renderings": []}

    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            await runner.set_state("up", status="running")
            return await _upgrade_glossary_names(
                runner, job_id="up", paths=paths, existing=existing,
                target_language="Swedish", fast_model="new-model",
                # What the picker sends when the user ticks Names on a book
                # that was already collecting terms: the whole selection, not
                # the delta.
                collect_fields=["names", "name_renderings", "terms"],
            )
        finally:
            await runner.stop()

    with (
        patch("app.glossary.build_glossary_fast", new_callable=AsyncMock,
              return_value=FastGlossary.model_validate(fresh)),
        patch("app.glossary_occurrences.write_occurrences"),
    ):
        assert asyncio.run(_run()) is True

    eb = json.loads(paths.glossary.read_text(encoding="utf-8"))["extracted_by"]
    assert eb["names"] == "new-model"
    assert eb["name_renderings"] == "new-model"
    assert eb["terms"] == "new-model"
    assert "idiomatic_phrases" not in eb, (
        "the upgrade claimed idiomatic_phrases, which the user never asked "
        "for — they can now never opt into it"
    )


def test_adding_names_does_not_erase_the_terms_already_paid_for(tmp_path):
    """The regression an honest stamp *creates*, caught by building it.

    The call site narrows the request to what has no provenance yet, so a book
    that already has terms is given a names-only Pass 1a — deliberately, to
    avoid paying for the whole-book term pass twice. The fresh result therefore
    carries an empty `terms`, and the merge returns all four fields, so a
    wholesale assignment writes that empty list over the stored terms.

    Unreachable while every stamp claimed all four fields: `_owed` fell back to
    the entire request, so `fast` always carried everything. Measured on the
    real shape: 3 stored terms in, 0 out.
    """
    from app.glossary import FastGlossary
    from app.job_runner import JobRunner
    from app.storage import BookPaths
    from cli.sidecar import _upgrade_glossary_names

    root = tmp_path / "book"
    root.mkdir()
    (root / "source.epub").write_bytes(build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter 1")]))
    paths = BookPaths(epub_id="termsonly", root=root)

    existing = {
        "names": [],
        "terms": [{"term": "sarrow", "description": "d"},
                  {"term": "eleint", "description": "d"}],
        "idiomatic_phrases": [], "name_renderings": [],
        "collect_fields": ["terms"],
        "extracted_by": {"terms": "old-model"},
        "schema_version": "2.0",
    }
    # A names-only Pass 1a: exactly what the call site asks for when terms
    # already carry provenance.
    fresh = {"names": ["Anna"], "terms": [],
             "idiomatic_phrases": [], "name_renderings": []}

    async def _run():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            await runner.set_state("up", status="running")
            return await _upgrade_glossary_names(
                runner, job_id="up", paths=paths, existing=existing,
                target_language="Swedish", fast_model="new-model",
                collect_fields=["names", "name_renderings"],
            )
        finally:
            await runner.stop()

    with (
        patch("app.glossary.build_glossary_fast", new_callable=AsyncMock,
              return_value=FastGlossary.model_validate(fresh)),
        patch("app.glossary_occurrences.write_occurrences"),
    ):
        assert asyncio.run(_run()) is True

    saved = json.loads(paths.glossary.read_text(encoding="utf-8"))
    assert [t["term"] for t in saved["terms"]] == ["sarrow", "eleint"], (
        f"a names upgrade erased terms the user already paid to extract: "
        f"{saved['terms']}"
    )
    assert saved["names"] == ["Anna"], "the names the upgrade ran for are missing"
    # And the stamp still tells the truth about which pass produced what.
    assert saved["extracted_by"]["terms"] == "old-model"
    assert saved["extracted_by"]["names"] == "new-model"


def test_an_unknown_selection_extracts_everything_rather_than_nothing():
    """`build_glossary_fast` used to reduce an all-unknown selection to the
    empty set and skip Pass 1a silently — the same malformed input that
    `collect_fields_of` had always resolved to *every* field.

    Sharing the normaliser closed that by construction; pinned because it is
    the one behaviour change in an otherwise mechanical refactor.
    """
    from app.glossary import pass1a_fields_requested

    wanted = set(pass1a_fields_requested(["not_a_field"]))
    assert {"names", "terms", "idiomatic_phrases"} <= wanted, (
        "a selection of unknown field names silently skipped Pass 1a instead "
        "of falling back to every field"
    )
