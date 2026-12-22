"""A standalone glossary run reports what it cost.

It was the one PAID job whose spend reached nothing the user could see. The
calibration record carried the figure ($1.56 on an 11-slice term-pass run of
*Orchards of the Moon*), but `job_state.cost_usd` stayed NULL because
`start_glossary`'s terminal write never set it, and `get_stats` scans only
`production_summary.json` / `polish_summary.json`. Estimate before, silence
after.

Two things are pinned here, and the first is the load-bearing one:

1. **The aggregator is visible to the caller.** `_run_glossary_as_phase`
   installs it (`emit_calibration=True`), and `start_glossary._run()` prices it
   AFTER that coroutine returns. That works only because a `ContextVar.set()`
   inside an awaited coroutine is visible to its caller in the same asyncio
   Task. If that were false the cost would silently be None forever — no error,
   no wrong number, just a missing line.

2. **An unpriceable run writes no column, not a zero.** D-230: a fabricated
   $0.00 reads as "free" and is worse than no figure at all.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from app.jobs import _install_usage_aggregator, _running_cost_usd
from app.usage_aggregator import current_aggregator, set_current_aggregator

REPO = Path(__file__).resolve().parent.parent
SIDECAR = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")


# ─── 1. the contextvar assumption the fix rests on ──────────────────────────

def test_an_aggregator_installed_in_an_awaited_coroutine_is_visible_to_its_caller():
    """The whole fix depends on this. `_run_glossary_as_phase` self-installs the
    aggregator; `start_glossary._run()` reads it one frame up, after the await.
    asyncio copies the context at TASK creation, not at each await — so the set
    propagates outward. Pinned because the failure is silent: cost would simply
    be None, forever, with nothing logged."""
    async def inner():
        _install_usage_aggregator()          # what the glossary phase does
        agg = current_aggregator()
        agg.by_model["claude-sonnet-4-6"] = {
            "calls": 13, "prompt_tokens": 319_977, "completion_tokens": 38_993,
            "cache_creation_input_tokens": 4_389, "cache_read_input_tokens": 20_864,
        }

    async def outer():
        assert current_aggregator() is None, "test started with a bound aggregator"
        await inner()
        # The caller must see what the awaited coroutine bound.
        assert current_aggregator() is not None, \
            "the aggregator did not propagate to the caller — cost is silently None"
        return _running_cost_usd()

    cost = asyncio.run(outer())
    assert cost is not None and cost > 0, \
        f"a run with 320k input tokens priced to {cost!r}"


def test_an_empty_aggregator_prices_to_none_not_zero():
    """A reused glossary spends nothing and runs no calls. None leaves the column
    NULL ("no figure"); 0.0 would render as "This glossary cost $0.00"."""
    async def outer():
        _install_usage_aggregator()
        return _running_cost_usd()
    assert asyncio.run(outer()) is None


def test_an_unpriced_model_prices_to_none_not_zero():
    """D-230. PRICING["unknown"] is an all-zero row, so a custom endpoint or an
    unrecognised OpenRouter id would compute a real-looking $0.00 from genuine
    tokens."""
    async def outer():
        _install_usage_aggregator()
        current_aggregator().by_model["custom/some-local-model"] = {
            "calls": 11, "prompt_tokens": 300_000, "completion_tokens": 30_000,
        }
        return _running_cost_usd()
    assert asyncio.run(outer()) is None, \
        "an unpriced bucket produced a figure — that figure is fabricated"


# ─── 2. the write, and that it cannot become a false zero ───────────────────

def _start_glossary_terminal_write() -> str:
    """The `set_state(... status="complete" ...)` block in start_glossary."""
    m = re.search(
        r'await runner\.set_state\(\s*\n\s*job_id, status="complete", phase="done",.*?\n\s*\)',
        SIDECAR, re.S)
    assert m, "start_glossary's terminal set_state not found"
    return m.group(0)


def test_the_terminal_write_carries_the_cost():
    assert "cost_usd" in _start_glossary_terminal_write(), \
        "start_glossary completes without recording what the run cost"


def test_the_cost_key_is_omitted_rather_than_zeroed():
    """`**({...} if _cost is not None else {})` — the key must not be present at
    all when unpriceable. Writing `cost_usd=None` would be equivalent here, but
    writing `cost_usd=_cost or 0.0` would not, and that is the tempting form."""
    block = _start_glossary_terminal_write()
    assert "if _cost is not None else {}" in block, \
        "the cost key is not conditional — an unpriceable run may write a zero"
    assert "or 0" not in block, "a falsy-coalesce would turn None into $0.00"


def test_only_the_job_total_is_written_not_a_second_copy():
    """`glossary_cost_usd` is the same number for this job kind, nothing reads it
    off a job row (a later translate folds glossary spend from the CALIBRATION
    record, keyed by epub_id), and an unread duplicate is what drifts."""
    assert "glossary_cost_usd" not in _start_glossary_terminal_write()


# ─── 3. the surface ─────────────────────────────────────────────────────────

def test_the_completion_handler_passes_the_cost_to_the_editor():
    """The editor is the only screen that reports it: get_stats never sees a
    glossary job, and the progress screen's cost line is gated on !terminal."""
    m = re.search(r"void enterGlossaryReview\((.*?)\);", MAIN_TS)
    assert m, "the glossary-completion call to enterGlossaryReview not found"
    assert "evt.cost_usd" in m.group(1), \
        "the completed glossary job's cost is not handed to the editor"


def test_the_library_path_reports_no_cost():
    """Opening a glossary already on disk spends nothing. A figure there would
    read as a fresh charge for work that was paid for once, earlier."""
    m = re.search(r"await enterGlossaryReview\(b\.epub_id.*?\);", MAIN_TS)
    assert m, "the Library call to enterGlossaryReview not found"
    assert "cost" not in m.group(0), \
        "the Library path passes a cost — it paid nothing to open the file"


def test_the_editor_hides_the_line_for_a_zero_or_missing_cost():
    fn = re.search(r"async function enterGlossaryReview\(.*?\n}\n", MAIN_TS, re.S)
    assert fn, "enterGlossaryReview not found"
    assert "costUsd != null && costUsd > 0" in fn.group(0), \
        "the cost line is not gated on a real, positive figure"


def test_the_copy_key_exists_and_interpolates():
    import json
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert "glossaryEdit.cost" in en
    assert "{{cost}}" in en["glossaryEdit.cost"]


# ─── Book details showed one half of a two-part bill ────────────────────────

def test_book_details_sums_the_glossary_into_the_cost():
    """`cost_usd` in a production summary is the TRANSLATION alone; the glossary
    sits beside it as `glossary_cost_usd`, and _attach_glossary_stats' docstring
    says consumers sum the two. This panel read one field of the pair — on a real
    book it showed $0.63 for a run that billed $2.19, with the missing $1.56 two
    keys away in the file it had already loaded. The completed screen has always
    shown the total (job_state.cost_usd = 2.19036155 on that run), so the two
    surfaces disagreed by the entire glossary.

    The sum moved out of this panel and into `summaryTotalCost` when the Library
    card grew the same money line — one owner for two readers. So what is pinned
    here is that the panel still asks that owner, WITH the glossary term: passing
    only (usd, eur) would restore the original bug silently, since the helper
    treats a missing third argument as "no glossary".
    """
    assert re.search(
        r"summaryTotalCost\(\s*s\.cost_usd\s*,\s*s\.cost_eur\s*,\s*s\.glossary_cost_usd\s*\)",
        MAIN_TS,
    ), "Book details no longer sums the glossary into the book's cost"
    helper = re.search(
        r"function summaryTotalCost\(.*?\n\}", MAIN_TS, re.S
    ).group(0)
    assert "glossaryUsd" in helper and "amount: usd +" in helper, \
        "summaryTotalCost stopped adding the glossary term it is given"


def test_the_split_is_shown_rather_than_folded_away():
    """On the measured book the glossary was the LARGER half. A single total
    would hide which choice cost the money — which is the question a user opens
    this panel to answer."""
    section = re.search(
        r"function _renderSummarySection\(.*?\n\}", MAIN_TS, re.S
    ).group(0)
    # The exact call, not the bare key: `bookdetails.field.cost.splitValue` is a
    # substring match for `bookdetails.field.cost.split`, so a looser assertion
    # stays green with the row's label gone and only its value string left.
    assert 't("bookdetails.field.cost.split")' in section
    import json as _json
    en = _json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    val = en["bookdetails.field.cost.splitValue"]
    assert "{{translation}}" in val and "{{glossary}}" in val


def test_only_the_translate_summary_can_carry_the_glossary_cost():
    """Book details renders the translate and polish sections through the SAME
    function, so if a polish summary also carried `glossary_cost_usd` the book's
    glossary would be billed twice on screen. It cannot: _attach_glossary_stats
    is called from the translate summary and the job-completion cost, and from
    nowhere else."""
    jobs = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    calls = re.findall(r"^\s*(?:final_stats|stats) = _attach_glossary_stats\(", jobs, re.M)
    assert len(calls) == 2, f"call sites changed ({len(calls)}) — re-check for double-counting"
    polish = jobs.split("def _save_polish_summary", 1)
    assert len(polish) == 2, "_save_polish_summary not found"
    body = polish[1].split("\ndef ", 1)[0]
    assert "_attach_glossary_stats" not in body, \
        "the polish summary now carries the glossary cost — Book details will double it"
