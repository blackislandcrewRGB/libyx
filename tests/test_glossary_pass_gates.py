"""One owner for "which passes does this configuration run".

`build_glossary_fast` derived these conditions inline and
`glossary_batch.plan_for` built its chain without them, so the two paths ran
DIFFERENT passes on every extraction-field selection except the default:

  * terms only — realtime skips the Pass 1a call entirely (D-316's saving). The
    batch plan still began with a `pass1a` stage, which refused for having
    nothing to ask, and the refusal fell the whole chain back to realtime. The
    shape with the most to gain from the queue could never reach it —
    deterministically — while the frontend quoted it at half price.
  * names only — realtime does not run the whole-book term pass. The batch plan
    did: up to twelve paid calls for a field the user deselected, writing terms
    into a glossary whose marker says names-only.

Both are fixed by both callers reading `glossary_passes_for`. Mirroring the
conditions into `plan_for` would have fixed the symptom and kept the shape that
caused it — the defect class D-240, D-274 and D-315 have each already cost this
repo, and this bug was itself a fresh instance of it.
"""

from __future__ import annotations

import inspect

import pytest

import app.glossary as G
from app.glossary import glossary_passes_for
from app.glossary_batch import plan_for


def _plan(collect_fields=None, *, deep_terms=True, voice=True):
    return plan_for(run_fast_pass=True, run_style_pass=voice,
                    deep_terms=deep_terms, collect_fields=collect_fields)


# ── The two bugs, by name ────────────────────────────────────────────────────

def test_a_terms_only_run_can_reach_the_queue():
    """It could not, ever, before this: the plan opened with a `pass1a` stage
    that had nothing to ask, refused, and dropped the whole chain to realtime —
    at full price, after the user was quoted half."""
    plan = _plan(["terms"])
    assert "pass1a" not in plan, \
        "a terms-only plan still opens with a stage that will refuse"
    assert plan == ["terms", "topups", "pass1b"]


def test_a_names_only_run_does_not_buy_the_term_pass():
    """Up to twelve paid calls for a field the user deselected — and terms
    written into a glossary whose marker says names-only, which is the
    marker-and-contents disagreement D-316 exists to prevent."""
    assert "terms" not in _plan(["names"])
    assert _plan(["names"]) == ["pass1a", "candidates", "pass1b"]


def test_the_default_plan_is_unchanged():
    """The shape that was already right, and the one the live five-stage run
    proved end to end. A fix for the others must not move it."""
    assert _plan() == ["pass1a", "candidates", "terms", "topups", "pass1b"]


# ── The plan is the pass set, for every selection ────────────────────────────

@pytest.mark.parametrize("collect_fields", [
    None,
    ["names"],
    ["terms"],
    ["idiomatic_phrases"],
    ["names", "terms"],
    ["names", "idiomatic_phrases"],
    ["terms", "idiomatic_phrases"],
    ["names", "terms", "idiomatic_phrases", "name_renderings"],
])
@pytest.mark.parametrize("deep_terms", [True, False])
def test_every_planned_stage_is_a_pass_that_would_run(collect_fields,
                                                      deep_terms):
    """A stage appears iff the corresponding realtime pass would run.

    Not a tautology despite both sides reading the owner: this pins the
    STAGE→PASS mapping, which is the translation `plan_for` performs and the
    place a future stage could be attached to the wrong condition.
    """
    passes = glossary_passes_for(collect_fields=collect_fields,
                                 deep_terms=deep_terms, has_chapters=True)
    plan = _plan(collect_fields, deep_terms=deep_terms)

    assert ("pass1a" in plan) is passes.run_pass1a
    assert ("candidates" in plan) is passes.run_candidates
    assert ("terms" in plan) is passes.run_term_pass
    assert ("topups" in plan) is bool(passes.run_name_topup
                                      or passes.run_term_topup)
    assert "pass1b" in plan


# ── The owner's own rules ────────────────────────────────────────────────────

def test_the_term_pass_takes_terms_out_of_pass_1a():
    """The interlock that makes the shipped app's Pass 1a a names-and-idioms
    call: a run reading every page for terminology must not also pay Pass 1a to
    guess at it from a 30 % sample."""
    with_pass = glossary_passes_for(collect_fields=None, deep_terms=True)
    without = glossary_passes_for(collect_fields=None, deep_terms=False)
    assert with_pass.asks_terms is False and with_pass.run_term_pass is True
    assert without.asks_terms is True and without.run_term_pass is False


def test_no_chapters_means_no_whole_book_passes():
    """`build_glossary_fast` is a library function and its caller may pass no
    chapters; both the candidate pass and the term pass need them."""
    p = glossary_passes_for(collect_fields=None, deep_terms=True,
                            has_chapters=False)
    assert p.run_candidates is False and p.run_term_pass is False
    assert p.asks_terms is True, \
        "with no term pass to supply them, Pass 1a has to ask for terms again"


def test_a_malformed_selection_means_every_field():
    """The tolerance `pass1a_fields_requested` already guarantees, carried
    through: a hand-edited glossary.json must not be able to stop extraction."""
    for junk in ("terms", [], ["nonsense"], None, 17):
        p = glossary_passes_for(collect_fields=junk, deep_terms=False)
        assert p.asks_names and p.asks_idioms, f"{junk!r} silenced Pass 1a"


# ── The gates cannot drift apart again ───────────────────────────────────────

def test_build_glossary_fast_reads_the_owner_for_every_gate():
    """The point of the refactor. Each of these was an inline expression that
    `plan_for` did not have, which is exactly how the two paths diverged."""
    src = inspect.getsource(G.build_glossary_fast)
    assert "glossary_passes_for(" in src
    for gate in ("_passes.run_pass1a", "_passes.run_candidates",
                 "_passes.run_term_pass", "_passes.run_name_topup",
                 "_passes.run_term_topup"):
        assert gate in src, f"{gate} went back to an inline condition"


def test_plan_for_reads_the_owner_too():
    src = inspect.getsource(plan_for)
    assert "glossary_passes_for(" in src, \
        "plan_for derives its own pass set again — the drift this fixes"
    assert "collect_fields=collect_fields" in src, \
        "plan_for stopped passing the user's selection to the owner"


def test_the_submitter_passes_the_selection_to_the_plan():
    """A plan built without the selection is the bug in its original form."""
    from app.glossary_batch import submit_glossary_chain
    src = inspect.getsource(submit_glossary_chain)
    assert "collect_fields=collect_fields" in src
