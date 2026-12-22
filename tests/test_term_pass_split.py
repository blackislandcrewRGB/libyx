"""The term pass split into prepare / absorb / finish, and what must not move.

`run_term_pass` used to be one function: slice the book, build the prompt, loop
the slices, accumulate, mutate. The batch path needs the first and third parts
without the middle one — it sends every slice at once and absorbs the answers
later, possibly in another process — so the three are now separate.

WHY THIS FILE EXISTS

`term_pass.py` is a prompt-bearing module. Four measurements live in the code
this refactor moved: the 12-slice cap and its log line (D-300), the exclusion
list and the `dupes_*` split that rejected P3 (D-302), the two skews D-311 fixed
in that split, and the promotion guards imported from `name_routing`. Moving
that code without changing it is the entire claim, so:

  * the system prompt is pinned by HASH against the six variants captured
    BEFORE the split, because "looks the same" is not a claim about a string
    that reaches a model;
  * the accounting is pinned by behaviour, because the counters are what two
    decisions were made on;
  * and the order-dependence is pinned explicitly, because it is the property
    that makes batching sound at all.
"""

from __future__ import annotations

import hashlib

import pytest

from app.glossary import FastGlossary, TermEntry
from app.term_pass import (
    TERM_PASS_MAX_TOKENS,
    TermPassResults,
    prepare_term_pass,
)


# Captured from the shipped `run_term_pass` BEFORE it was split, on the glossary
# built in `_glossary()` below. A change to any of these is a change to what the
# model is asked — which may be right, but is never incidental.
_GOLDEN_PROMPTS = {
    (True, None): "5850058db199192c68be7006fba11e4604e5bd852472e5761e194dc0736df504",
    (True, "domesticate"): "cc89d64aa76a4619e982b7ef755cab854fece8117ec769fe12a4bdf3f7d2c3bd",
    (True, "preserve"): "afe7263cbbb5639b3777a683a9e37657fcfbd656b64e6cfcdb47bad0a6e6e872",
    (False, None): "54db761d422f239cc4e685c83ce5e40cece870716c71a5ff34ff62f7d51ebdd4",
    (False, "domesticate"): "6b690160b53c88796e4acd438d1cc51aa44d9defbb62402998999b1bab6f8887",
    (False, "preserve"): "5b7c40d369f81aa27eb0b0d88efbd0398c0f521157ab72403c219d92902afbf8",
}


def _glossary():
    return FastGlossary(
        names=["Whiskeyjack", "Tattersail", "The Black Swan"],
        terms=[TermEntry(term="warren", description="a path of magic"),
               TermEntry(term="Malazan", description="the empire")],
    )


def _chapters(n=1):
    return ["The quick brown fox jumps over the lazy dog. " * 60] * n


class _Out:
    def __init__(self, terms):
        self.terms = terms


def _entry(term, translation=None, description=None):
    return TermEntry(term=term, description=description or "d",
                     suggested_translation=translation)


# ── 1. The prompt did not move ──────────────────────────────────────────────

@pytest.mark.parametrize("collects_names,policy", list(_GOLDEN_PROMPTS))
def test_the_system_prompt_is_byte_identical_to_before_the_split(
        collects_names, policy):
    plan = prepare_term_pass(_chapters(), _glossary(), "Swedish",
                             name_policy=policy,
                             collects_names=collects_names)
    got = hashlib.sha256(plan.system_prompt.encode()).hexdigest()
    assert got == _GOLDEN_PROMPTS[(collects_names, policy)], (
        f"the term-pass system prompt changed for collects_names="
        f"{collects_names} name_policy={policy!r}. Every measurement in this "
        f"module was taken against the old string; if the change is deliberate, "
        f"re-capture the hash AND say what it cost."
    )


def test_the_user_message_is_the_same_shape_both_paths_send():
    plan = prepare_term_pass(_chapters(3), _glossary(), "Swedish",
                             book_title="Orchards of the Moon")
    first = plan.user_content(1)
    assert first.startswith("Book: Orchards of the Moon\n\n")
    assert f"Part 1 of {len(plan.chunks)}:" in first
    untitled = prepare_term_pass(_chapters(), _glossary(), "Swedish")
    assert untitled.user_content(1).startswith("Part 1 of ")


def test_the_output_ceiling_is_a_named_constant():
    """Same reason as PASS1B_MAX_TOKENS: a batch that truncates where realtime
    did not reads as batching having changed the answer."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent
           / "app/term_pass.py").read_text(encoding="utf-8")
    assert TERM_PASS_MAX_TOKENS == 16000
    assert "max_tokens=16000" not in src, \
        "a term-pass call still hard-codes its ceiling"


# ── 2. The accounting did not move ──────────────────────────────────────────

def test_a_new_term_is_added_and_blocks_a_later_repeat():
    """`blocked` growing as slices are absorbed is what makes slice order
    matter — and therefore what makes absorbing a batch's answers IN SLICE
    ORDER produce the identical result to the realtime loop."""
    g = _glossary()
    plan = prepare_term_pass(_chapters(), g, "Swedish")
    r = TermPassResults(plan)
    r.absorb(_Out([_entry("otataral", "otataral")]))
    r.absorb(_Out([_entry("otataral", "otataral")]))
    assert len(r.added) == 1
    assert r.dupes_found == 1, \
        "the second slice's repeat was not attributed to an earlier slice's find"
    assert r.dupes_listed == 0


def test_an_entry_we_listed_counts_as_prompt_disregard():
    """D-302's number: entries the model was told about by name and returned
    anyway. It is what the exclusion list's value is judged on."""
    g = _glossary()
    plan = prepare_term_pass(_chapters(), g, "Swedish")
    r = TermPassResults(plan)
    r.absorb(_Out([_entry("warren", "warren")]))
    assert r.dupes_listed == 1
    assert r.dupes_found == 0 and r.dupes_unsent == 0


def test_a_name_with_a_usable_form_is_routed_not_counted_as_a_duplicate():
    """The fourth outcome. Before it existed, D-302 measured 305 of 545
    proposals landing in the duplicate bucket — output already paid for."""
    g = _glossary()
    plan = prepare_term_pass(_chapters(), g, "Swedish")
    r = TermPassResults(plan)
    r.absorb(_Out([_entry("The Black Swan", "Svarta Svanen")]))
    assert len(r.promotions) == 1
    assert r.promotions[0].term == "The Black Swan", \
        "the promotion lost the glossary's own spelling"
    assert r.dupes_listed == 0


def test_a_rendering_identical_to_the_source_is_stored_blank():
    """D-249/D-256: an answer identical to the source is a keep-vs-translate
    decision, and that belongs to name_policy and the user."""
    g = _glossary()
    plan = prepare_term_pass(_chapters(), g, "Swedish")
    r = TermPassResults(plan)
    r.absorb(_Out([_entry("Otataral", "otataral")]))
    assert r.added[0].suggested_translation is None


def test_blanks_are_counted_so_the_line_adds_up():
    """An unexplained remainder is how a counter starts lying."""
    g = _glossary()
    plan = prepare_term_pass(_chapters(), g, "Swedish")
    r = TermPassResults(plan)
    r.absorb(_Out([_entry("  ", None)]))
    assert r.blanks == 1 and not r.added


def test_finish_appends_found_terms_and_returns_only_the_additions():
    """Promotions are a re-sort of entries the glossary already had; folding
    them into the return value would report a glossary that grew when it did
    not."""
    g = _glossary()
    plan = prepare_term_pass(_chapters(), g, "Swedish")
    r = TermPassResults(plan)
    r.absorb(_Out([_entry("otataral", "otataral-sten"),
                   _entry("The Black Swan", "Svarta Svanen")]))
    before = len(g.terms)
    added = r.finish(g)
    assert added == 1, "promotions were counted as additions"
    assert len(g.terms) == before + 2, "the promotion did not reach the glossary"


def test_finish_on_an_empty_answer_changes_nothing():
    g = _glossary()
    before = list(g.terms)
    plan = prepare_term_pass(_chapters(), g, "Swedish")
    assert TermPassResults(plan).finish(g) == 0
    assert g.terms == before


# ── 3. The slicing did not move ─────────────────────────────────────────────

def test_a_book_with_no_prose_yields_no_plan():
    """Both callers read None as "this pass adds nothing" rather than as an
    error — a book whose extraction succeeded must never fail because this
    could not run."""
    assert prepare_term_pass([], _glossary(), "Swedish") is None


def test_the_slice_cap_still_bites_and_the_plan_reports_the_cut():
    from app.term_pass import _CHUNK_CHARS, _MAX_CHUNKS
    # Real paragraph boundaries: `chunk_prose` splits on them, so one unbroken
    # run of characters stays a single chunk however long it is — which is what
    # the first version of this test discovered about its own input rather than
    # about the cap.
    para = ("The quick brown fox jumps over the lazy dog. " * 40) + "\n\n"
    per_chapter = 20
    chapters_needed = (_CHUNK_CHARS * (_MAX_CHUNKS + 3)) // (len(para) * per_chapter) + 1
    huge = [para * per_chapter] * chapters_needed
    plan = prepare_term_pass(huge, _glossary(), "Swedish")
    assert len(plan.chunks) == _MAX_CHUNKS, \
        "the 12-slice cap stopped applying — a doorstopper would submit " \
        "unbounded requests"


def test_the_exclusion_cap_is_reflected_in_the_counters():
    """D-311: `listed` must be a copy of what was SENT, not of everything held.
    Counting entries past the cap as prompt-disregard inflates the number P3
    was rejected on."""
    from app.term_pass import _MAX_EXCLUSIONS
    g = FastGlossary(names=[f"Name{i}" for i in range(_MAX_EXCLUSIONS + 50)])
    plan = prepare_term_pass(_chapters(), g, "Swedish")
    assert plan.sent_count == _MAX_EXCLUSIONS
    assert plan.held_count > plan.sent_count
    assert plan.held_unsent, \
        "entries held but not sent are not tracked, so a re-proposal of one " \
        "would read as the model ignoring a list it never saw"


# ── 4. The realtime loop still uses both halves ─────────────────────────────

def test_run_term_pass_is_the_loop_between_the_two_halves():
    """If it grew its own preparation or accounting back, the batch path would
    be comparing itself against something else."""
    import inspect

    from app.term_pass import run_term_pass
    src = inspect.getsource(run_term_pass)
    assert "prepare_term_pass(" in src
    assert "TermPassResults(plan)" in src
    assert "results.absorb(out)" in src
    assert "results.finish(glossary)" in src
    assert "_display_exclusions" not in src, \
        "run_term_pass builds its own exclusion list again"
