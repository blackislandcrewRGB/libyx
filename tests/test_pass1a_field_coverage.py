"""P2: a Pass 1a that answers in fewer fields than it was asked for says so.

MEASURED over 15 calls on `claude-haiku-4-5` — 11 populated exactly one of the
three fields the prompt asked for. The failure produced no signal of any kind:
every `FastGlossary` field has a default so a one-field answer VALIDATES, the
self-correction retry fires only on `ValidationError` and so cannot reach it,
and `classify_candidates` writes into the same `names` list afterwards and hides
the result. See `docs/PASS1A_FIELD_COLLAPSE_INVESTIGATION.md`.

This is the cheap half of the fix — making it visible. The expensive half
(treating it as a validation failure so the shipped retry fires) is P1 and is
not built.
"""

from __future__ import annotations

import logging

import pytest

from app.glossary import (
    FastGlossary,
    IdiomaticPhrase,
    TermEntry,
    log_pass1a_field_coverage,
)


def _answer(names=(), terms=(), idioms=()):
    return FastGlossary(
        names=list(names),
        terms=[TermEntry(term=t, description="d") for t in terms],
        idiomatic_phrases=[
            IdiomaticPhrase(phrase=p, suggested_translation="x",
                            frequency="rare", context="c") for p in idioms],
    )


def test_the_measured_collapse_is_reported(caplog):
    """The exact shape the live run returned: 0 names, 0 terms, 15 idioms."""
    with caplog.at_level(logging.WARNING):
        empty = log_pass1a_field_coverage(
            "t", _answer(idioms=[f"i{n}" for n in range(15)]),
            asked_names=True, asked_terms=True, asked_idioms=True)

    assert empty == ["names", "terms"]
    assert caplog.records and caplog.records[0].levelno == logging.WARNING, \
        "a paid pass returned a third of what was bought, at INFO or below"
    msg = caplog.records[0].getMessage()
    # Asserting `"idiomatic_phrases" in msg` would pass on a message that never
    # names the answered field, because the same word appears in the asked-for
    # list. The phrase is what carries the information.
    assert "idiomatic_phrases only" in msg, \
        "the message does not say which field DID answer, so a reader cannot " \
        "tell a collapse from a book with nothing in it"
    assert "names, terms came back empty" in msg


def test_a_complete_answer_is_silent(caplog):
    with caplog.at_level(logging.WARNING):
        empty = log_pass1a_field_coverage(
            "t", _answer(names=["Mensah"], terms=["governor module"],
                         idioms=["in the feed"]),
            asked_names=True, asked_terms=True, asked_idioms=True)

    assert empty == []
    assert not caplog.records


def test_a_field_that_was_not_asked_for_is_not_missed(caplog):
    """The deselection cases (D-316) must stay quiet.

    A terms-only run legitimately returns no names, and warning about it would
    train the reader to ignore the warning that matters.
    """
    with caplog.at_level(logging.WARNING):
        empty = log_pass1a_field_coverage(
            "t", _answer(terms=["governor module"]),
            asked_names=False, asked_terms=True, asked_idioms=False)

    assert empty == []
    assert not caplog.records


def test_an_answer_with_nothing_at_all_reads_differently(caplog):
    """Every requested field empty is a different event from a collapse.

    A collapse means the model answered somewhere else; an empty answer means
    this book got no glossary from this pass. Same warning would blur the two.
    """
    with caplog.at_level(logging.WARNING):
        empty = log_pass1a_field_coverage(
            "t", _answer(), asked_names=True, asked_terms=True,
            asked_idioms=True)

    assert empty == ["names", "terms", "idiomatic_phrases"]
    assert "none of them" in caplog.records[0].getMessage()


def test_name_renderings_are_deliberately_not_checked(caplog):
    """Warning on them would fire on ordinary healthy runs.

    `name_renderings` is a prompt suffix rather than one of the three blocks,
    it is gated on the target language, and `drop_inert_name_renderings`
    empties it legitimately on a Latin target — 117 of 118 on the run that
    prompted D-256.
    """
    with caplog.at_level(logging.WARNING):
        empty = log_pass1a_field_coverage(
            "t", _answer(names=["Mensah"], terms=["t"], idioms=["i"]),
            asked_names=True, asked_terms=True, asked_idioms=True)

    assert empty == []
    assert not caplog.records


# ── Both paths, one owner ────────────────────────────────────────────────────

def test_both_pass1a_paths_report_coverage():
    """Realtime and batch must say the same thing about the same answer.

    This defect was found BY the batch path reproducing realtime exactly; two
    copies of "was this answer healthy" is how they would drift apart again.
    """
    import inspect

    import app.glossary as g
    import app.glossary_batch as gb

    realtime = inspect.getsource(g.build_glossary_fast)
    batch = inspect.getsource(gb._apply_pass1a)
    # The CALL, with its open paren — not the bare name. `_apply_pass1a`
    # imports this function inside its own body, so a bare-name search finds
    # the import and passes with the call deleted. Measured: that exact
    # mutation survived the first version of this test.
    assert "log_pass1a_field_coverage(" in realtime, \
        "the realtime Pass 1a stopped reporting field coverage"
    assert "log_pass1a_field_coverage(" in batch, \
        "the batched Pass 1a stopped reporting field coverage"


def test_the_check_runs_before_the_passes_that_mask_it():
    """Coverage measured after the candidate or term pass measures THEM.

    Both write into `names` and `terms`, so a check placed after them reports
    what the supplements achieved — which is exactly the masking that kept this
    invisible for a year.
    """
    import inspect

    src = inspect.getsource(
        __import__("app.glossary", fromlist=["x"]).build_glossary_fast)
    coverage = src.index("log_pass1a_field_coverage")
    candidates = src.index("classify_candidates(")
    terms = src.index("run_term_pass(")
    assert coverage < candidates, \
        "the coverage check runs after the candidate pass, so it measures the " \
        "supplement rather than Pass 1a"
    assert coverage < terms


@pytest.mark.parametrize("asked,got,warns", [
    ((True, True, True), ("names",), True),
    ((True, True, True), ("names", "terms"), True),
    ((True, True, True), ("names", "terms", "idiomatic_phrases"), False),
    ((True, False, False), ("names",), False),
    ((False, True, False), ("idiomatic_phrases",), True),
])
def test_the_sweep(asked, got, warns, caplog):
    """Every combination of asked-vs-answered, including the one that made the
    schema finding: a run that asked for names and got idioms."""
    kw = dict(
        names=["n"] if "names" in got else [],
        terms=["t"] if "terms" in got else [],
        idioms=["i"] if "idiomatic_phrases" in got else [],
    )
    with caplog.at_level(logging.WARNING):
        log_pass1a_field_coverage(
            "t", _answer(**kw),
            asked_names=asked[0], asked_terms=asked[1], asked_idioms=asked[2])
    assert bool(caplog.records) is warns
