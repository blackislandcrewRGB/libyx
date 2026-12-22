"""Anthropic's counts are frozen at zero, and the box read that as "not started".

WHAT THIS PROTECTS. `_anthropic_progress_of` returns a real `total` and
`completed: 0` for the whole run — Anthropic's own SDK documents that every
count but `processing` "is zero until processing of the entire Message Batch
has ended". The progress box keyed its copy on `completed === 0` and, finding
no `started` flag either, printed:

    Anthropic has accepted your book but hasn't started yet
    It's queued on Anthropic's side (0 of 29 sections). Large books can wait a
    while before processing begins…

That is not a first-minute message on Anthropic. It is the ENTIRE run, on the
provider most books go to, right up to the minute the batch finishes. Measured
in a real library: 6 of 6 `batch_state` rows carrying a snapshot read
`completed: 0` at the LAST poll before the batch completed, at totals of 5, 20,
29, 44 and 57 — and the longest Anthropic batch on that machine ran 105 minutes.

The second fact here is smaller and older: the bar's percentage counted FAILED
requests as progress, because `completed` is `succeeded + failed`. Three
rejected requests moved the bar for work that has to be done again.

Both are decided in `updateBatchProgressBox`, so both are asserted against the
source of that function. The Python premises are asserted too — if Anthropic
ever starts reporting mid-run counts, the branch stops being reachable and
these tests should be the thing that says so.
"""

from __future__ import annotations

import json
import pathlib
import types

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(
    encoding="utf-8"))


def _fn(src: str, header: str) -> str:
    start = src.index(header)
    return src[start: src.index("\n}\n", start)]


BOX = _fn(TS, "async function updateBatchProgressBox(")


# ── The premise: Anthropic really does report a frozen zero ─────────────────

def test_anthropic_reports_a_total_and_a_zero_and_no_started_flag():
    from app.batch_providers import _anthropic_progress_of

    counts = types.SimpleNamespace(
        processing=29, succeeded=0, errored=0, canceled=0, expired=0)
    got = _anthropic_progress_of(types.SimpleNamespace(request_counts=counts))

    assert got == {"total": 29, "completed": 0, "succeeded": 0, "failed": 0}
    assert "started" not in got, (
        "a `started` flag would send this run down the startedNoneDone branch "
        "instead, and the frozen-counts copy would stop being reachable"
    )


def test_a_provider_whose_counts_move_is_not_mistaken_for_a_frozen_one():
    """The same shape from OpenAI means something else entirely: there, a zero
    is a real zero, and the ordinary queued copy is correct."""
    from app.batch_providers import _openai_progress_of

    def progress(status: str) -> dict:
        return _openai_progress_of(types.SimpleNamespace(
            status=status,
            request_counts=types.SimpleNamespace(total=29, completed=0, failed=0)))

    # Same zero, two meanings — and OpenAI says which.
    assert progress("validating")["started"] is False
    assert progress("in_progress")["started"] is True
    assert progress("in_progress")["completed"] == 0


# ── The box: a frozen zero gets its own branch ──────────────────────────────

def test_the_frozen_branch_exists_and_is_tried_before_the_queued_one():
    frozen = BOX.index("FROZEN_COUNT_PROVIDERS.has")
    queued = BOX.index("batch.progress.queued")
    assert frozen < queued, (
        "the queued copy must be unreachable for a provider whose zero is "
        "silence rather than an answer"
    )


def test_the_frozen_branch_is_still_gated_on_the_count_being_zero():
    """If Anthropic ever does report progress mid-run, the ordinary working
    branch must take over by itself — the fix must not pin a provider to a
    no-percentage screen forever."""
    assert "completed === 0 && FROZEN_COUNT_PROVIDERS.has" in BOX


def test_the_frozen_branch_offers_the_users_own_wait_history():
    """The only honest thing to say without a percentage is how this wait
    compares to the user's others — and the figure is already in memory."""
    assert "typicalBatchWaitNote(p.kind)" in BOX
    note = _fn(TS, "function typicalBatchWaitNote(")
    assert 'kind === "polish" ? "polish-batch" : "batch"' in note, (
        "the two passes key on different mode strings; blending them answers a "
        "question nobody asked"
    )
    assert "MIN_TIMED_BOOKS" in note, (
        "a mean over two books reads as a measurement and is a coin toss"
    )


def test_the_box_asks_for_the_history_itself():
    """An app restarted mid-batch restores straight into this box and never
    passes the configure view, which is the only other caller."""
    assert "void refreshTranslateTimings();" in BOX


def test_the_new_strings_exist():
    for key in ("batch.progress.noMidRunCounts",
                "batch.progress.noMidRunCountsDetail",
                "batch.progress.typicalWait_one",
                "batch.progress.typicalWait_other",
                "cancelBatch.providerDoneUnknown"):
        assert key in EN, f"{key} is referenced by main.ts but absent from en.json"


def test_the_frozen_copy_does_not_claim_the_provider_has_not_started():
    """The whole defect was a claim about the provider that Libyx cannot see."""
    detail = EN["batch.progress.noMidRunCountsDetail"].lower()
    for phrase in ("hasn't started", "not started", "queued"):
        assert phrase not in detail, phrase


# ── The bar: failures are not progress ──────────────────────────────────────

def test_the_percentage_is_computed_from_succeeded():
    assert "Math.round((succeeded / total) * 100)" in BOX, (
        "`completed` is succeeded + failed, so the bar moved for requests that "
        "have to be redone"
    )
    assert "Math.round((completed / total) * 100)" not in BOX


def test_the_sections_complete_line_counts_succeeded_too():
    assert 't("batch.progress.sectionsComplete", { completed: succeeded, total })' in BOX


def test_failures_keep_their_own_clause():
    """Not counting them as progress is not the same as hiding them."""
    assert 'failed > 0 ? t("batch.progress.willBeRetried", { failed })' in BOX


def test_the_nothing_has_come_back_branch_still_keys_on_completed():
    """`completed === 0` means literally nothing returned, failures included —
    a batch with three failures and no successes has started, and must not fall
    back to the queued copy."""
    assert "} else if (completed === 0) {" in BOX
