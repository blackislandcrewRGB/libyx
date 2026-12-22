"""An empty API account is not a busy provider.

Session 216, from a user's job folder + sidecar.log. A Gemini batch of *Nightfall*
came back 164/165 — every one of the 95 chapters bought and sitting in the local
`batch_raw` snapshot. One block had been refused by the content filter, so
finalize went to repair it with live calls, and at chapter 4 of 98 the account
ran dry:

    429 RESOURCE_EXHAUSTED — "Your prepayment credits are depleted."

litellm maps that to the same `RateLimitError` as a per-minute spike, so the
abort fell into the transient bucket and told him:

    "the provider was busy or rate-limited (a transient error) … Wait a few
     minutes and run Recover again, or recover on a less-loaded model
     (e.g. Gemini Flash / Flash-Lite)."

Both halves are wrong. An empty balance does not refill by waiting, and Flash
bills the same empty project. Worse, the result screen offered no Recover route
at all — `isRecoverableBatchAbort` matched only the *other* abort family's
prefix — so the two buttons he was given, Try again and Start over, both lead to
paying for all 95 chapters a second time.

Pinned here:

1. A billing exhaustion is its own class, ahead of the daily quota and behind
   the zero limit, and its guidance never says "wait" and never names a model.
2. The job row carries a structural `recoverable` flag. The Recover button reads
   THAT, not the wording of the error.
3. The hint line agrees with the buttons under it: on a recoverable abort it
   says "use Recover", never the generic "try again" that means re-pay here.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

# Verbatim from the user's sidecar.log (2026-08-04 20:15:11), whitespace intact.
PREPAY_DEPLETED_429 = (
    'litellm.RateLimitError: litellm.RateLimitError: GeminiException - {\n'
    '  "error": {\n'
    '    "code": 429,\n'
    '    "message": "Your prepayment credits are depleted. Please go to AI '
    'Studio at https://ai.studio/projects to manage your project and billing. '
    'Learn more at https://ai.google.dev/gemini-api/docs/billing#prepay. ",\n'
    '    "status": "RESOURCE_EXHAUSTED"\n'
    '  }\n'
    '}'
)


def _ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def _make_prepay_depleted_error():
    import litellm

    try:
        return litellm.RateLimitError(
            message=PREPAY_DEPLETED_429, llm_provider="gemini",
            model="gemini-3.1-pro-preview",
        )
    except TypeError:
        return litellm.RateLimitError(PREPAY_DEPLETED_429)


# ── 1. The classifier ───────────────────────────────────────────────────────

def test_the_real_message_is_recognised_as_a_billing_failure():
    from app.jobs import _is_billing_exhausted_error

    assert _is_billing_exhausted_error(Exception(PREPAY_DEPLETED_429))


def test_it_is_not_mistaken_for_a_daily_quota_or_a_zero_limit():
    """The two classes that already existed. Neither fits: there is no
    `limit: 0` and no per-day metric — which is exactly why it fell through to
    the transient bucket before this class existed."""
    from app.jobs import _is_daily_quota_error, _is_unavailable_quota_error

    assert not _is_daily_quota_error(Exception(PREPAY_DEPLETED_429))
    assert not _is_unavailable_quota_error(Exception(PREPAY_DEPLETED_429))


@pytest.mark.parametrize("other", [
    # A real daily quota. It resets — "wait for the reset" is correct advice.
    "Quota exceeded for metric: generativelanguage.googleapis.com/"
    "generate_requests_per_model_per_day, limit: 250, model: gemini-3.1-pro. "
    "Please retry in 16h22m.",
    # A zero limit: the plan does not include the feature.
    "TotalCachedContentStorageTokensPerModelFreeTier limit exceeded for model "
    "gemini-3.5-flash-lite: limit=0, requested=2548",
    # A plain per-minute spike.
    "RateLimitError: 429 Resource has been exhausted (e.g. check quota).",
    # The trap the marker list is shaped around: a throttling error that merely
    # LINKS to billing documentation. Mentioning money is not running out of it.
    "Rate limit exceeded for gemini-3.1-pro. See "
    "https://ai.google.dev/gemini-api/docs/billing for details.",
])
def test_a_throttle_is_never_read_as_an_empty_account(other):
    from app.jobs import _is_billing_exhausted_error

    assert not _is_billing_exhausted_error(Exception(other))


# The body a real free-tier Gemini key gets once its daily quota runs out.
# Google's sentence is WORD FOR WORD OpenAI's insufficient_quota prose, which is
# why this used to read as an empty account.
_GEMINI_DAILY_QUOTA_BODY = json.dumps({
    "error": {
        "code": 429,
        "message": "You exceeded your current quota, please check your plan and "
                   "billing details.",
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{
                 "quotaMetric": "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_requests",
                 "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                 "quotaValue": "50"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo",
             "retryDelay": "34s"},
        ],
    }
})


def test_a_free_tier_daily_quota_is_not_an_empty_account():
    """Google reuses OpenAI's billing sentence for a quota that resets nightly.

    Left in the marker list it cost a free-tier user twice: the words told them
    to add credits to a key with nothing to pay, and — because a billing
    exhaustion is a PERMANENT account error — the ladder refused to retry, so
    the run stopped dead at the first 429 of the day instead of waiting.
    """
    from app.jobs import _is_billing_exhausted_error, _is_daily_quota_error
    from app.translator import _is_permanent_account_error

    exc = Exception(_GEMINI_DAILY_QUOTA_BODY)
    assert not _is_billing_exhausted_error(exc)
    assert _is_daily_quota_error(exc), "the right classifier must still fire"
    assert not _is_permanent_account_error(exc), "a daily quota clears on its own"


def test_the_same_sentence_without_a_named_quota_is_still_an_empty_account():
    """OpenAI's `insufficient_quota` really does mean no money, and it may
    arrive as the prose alone. Narrowing the marker must not lose that."""
    from app.jobs import _is_billing_exhausted_error

    for openai_shape in (
        "Error code: 429 - You exceeded your current quota, please check your "
        "plan and billing details.",
        "litellm.RateLimitError: Error code: 429 - {'error': {'message': 'You "
        "exceeded your current quota, please check your plan and billing "
        "details.', 'type': 'insufficient_quota'}}",
    ):
        assert _is_billing_exhausted_error(Exception(openai_shape)), openai_shape


def test_the_ambiguous_marker_is_split_out_on_both_sides():
    """The TS copy classifies raw provider errors Python never saw, so the
    exception has to exist there too — and `test_the_two_marker_lists_do_not_drift`
    cannot see it, because the phrase is no longer in the Python list it diffs."""
    from app import translator

    assert translator._AMBIGUOUS_BILLING_MARKER not in \
        translator._BILLING_EXHAUSTED_MARKERS, \
        "the ambiguous phrase must not be back in the unconditional list"

    ts_body = _ts().split("function looksLikeBillingExhaustion(", 1)[1] \
                   .split("\n}", 1)[0]
    assert "exceeded your current quota" in ts_body
    assert "GOOGLE_QUOTA_FAILURE_MARKERS" in ts_body, \
        "main.ts accepts the ambiguous phrase unconditionally again"
    ts_guard = _ts().split("const GOOGLE_QUOTA_FAILURE_MARKERS", 1)[1] \
                    .split("];", 1)[0]
    for marker in translator._GOOGLE_QUOTA_FAILURE_MARKERS:
        assert marker in ts_guard, f"main.ts is missing quota marker {marker}"


def test_the_guidance_never_says_wait_and_never_names_a_model():
    """Both were in the message the user actually got, and both are wrong here:
    an empty balance does not refill on its own, and every model on that key
    bills the same empty account. Same rule as _ZERO_LIMIT_GUIDANCE."""
    from app import jobs

    g = jobs._BILLING_EXHAUSTED_GUIDANCE.lower()
    # It may mention waiting only to rule it out (as _ZERO_LIMIT_GUIDANCE does).
    assert "waiting will not" in g, jobs._BILLING_EXHAUSTED_GUIDANCE
    for tell_them_to_wait in ("wait a few", "wait a minute", "try again later"):
        assert tell_them_to_wait not in g, jobs._BILLING_EXHAUSTED_GUIDANCE
    for model in ("flash", "flash-lite", "haiku", "mini"):
        assert model not in g, f"guidance names {model} — same account, same wall"
    assert "credits" in g and "recover" in g, jobs._BILLING_EXHAUSTED_GUIDANCE


def test_the_zero_limit_check_still_runs_before_the_billing_one():
    """Order is load-bearing: a zero-limit message may link to billing docs
    while meaning "your plan lacks this", not "you are out of money".

    Reads `_provider_outage_cause`, which the realtime abort now shares with
    the batch one (F2). Before that split these four branches lived inside
    `_abort_recoverable_rescue`; the ordering is the same property either way,
    and it is now asserted once for both callers instead of once for one.
    """
    src = inspect.getsource(
        __import__("app.jobs", fromlist=["_provider_outage_cause"])
        ._provider_outage_cause)
    zero = src.index("_is_unavailable_quota_error(exc)")
    billing = src.index("_is_billing_exhausted_error(exc)")
    daily = src.index("if daily:")
    assert zero < billing < daily, (
        "branch order changed — zero limit, then billing, then daily quota")


def test_both_abort_paths_share_one_classifier():
    """The realtime abort used to say nothing at all; when it learned to speak
    it could have grown a second copy of these four branches (D-359's defect
    family). Assert it calls the shared one instead."""
    from app import jobs
    for fn in (jobs._abort_recoverable_rescue,
               jobs._run_translate_chapter_loop_and_build):
        assert "_provider_outage_cause(" in inspect.getsource(fn), (
            f"{fn.__name__} no longer routes through the shared classifier")


# ── 2. End-to-end: the message and the flag ─────────────────────────────────

def _run_finalize_into_a_dry_account(tmp_path: Path, make_runner):
    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths

    epub_id = "billing-abort-test"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    (book_root / "chapters").mkdir()
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")]))

    (book_root / "batch_metadata.json").write_text(json.dumps({
        "epub_id": epub_id,
        "job_id": "test-job-billing",
        "provider": "google",
        "provider_batch_id": "fake-billing",
        "model": "gemini/gemini-3.1-pro-preview",
        "target_language": "Slovenian",
        "submitted_at": 0.0, "next_check_at": 0.0, "poll_step": 0,
        "total_chapters": 1,
        "custom_id_map": {"cust_0001": "chap1"},
        "status": "ready_to_finalize",
    }), encoding="utf-8")

    # Markerless text → every block "missing" → realtime rescue → dry account.
    fetch_result = BatchFetchResult(
        text_by_custom_id={"cust_0001": "Text without any markers"},
        usage_records=[],
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=fetch_result), \
             patch("app.jobs._translate_single_block",
                   new=AsyncMock(side_effect=_make_prepay_depleted_error())), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write", new=AsyncMock()):
            result = await jobs.finalize_batch_job(
                runner, job_id="test-job-billing", epub_id=epub_id,
            )
            return result, await runner.get_state("test-job-billing")

    return asyncio.run(_run())


def test_the_user_is_told_to_top_up_not_to_wait(tmp_path: Path, make_runner):
    result, _ = _run_finalize_into_a_dry_account(tmp_path, make_runner)

    assert result.get("status") == "failed", result
    err = result["error"]
    assert "out of credits" in err, err
    # The three sentences from the message he actually received.
    assert "Wait a few minutes" not in err, err
    assert "busy or rate-limited" not in err, err
    assert "Flash" not in err, err
    # …and the batch is still described as salvageable, which it is: on the real
    # book 95 of 95 chapters were reusable from the local snapshot.
    assert "reused for free" in err, err


def test_the_job_row_carries_a_structural_recoverable_flag(
    tmp_path: Path, make_runner,
):
    """The Recover button used to be inferred by sniffing this message for a
    substring belonging to a different abort family. The flag is the fix — a
    reworded message must never again cost the user the Recover route."""
    _, job_state = _run_finalize_into_a_dry_account(tmp_path, make_runner)

    assert job_state.get("status") == "failed", job_state
    assert job_state.get("recoverable") is True, job_state


def test_every_recoverable_abort_sets_the_flag():
    """Three sites end a job recoverable — the rescue abort and the two
    truncation/high-miss aborts (translate + polish). A site that forgets the
    flag reintroduces exactly this bug for its own family."""
    src = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    assert src.count("recoverable=True,") == 3, (
        "a recoverable abort gained or lost its flag — re-check all three "
        "set_state call sites in app/jobs.py")


# ── 3. The frontend routes off the flag, and its hint agrees ────────────────

def test_the_matcher_knows_both_abort_families():
    """It knew only "Batch finalize aborted". The commoner family says
    "Recovery paused at chapter N/M" — and that was the silent half."""
    body = _ts().split("function isRecoverableBatchAbort(", 1)[1] \
                .split("\nfunction ", 1)[0]
    assert "batch finalize aborted" in body
    assert "recovery paused at chapter" in body


def test_the_fallback_matcher_still_matches_what_python_writes():
    """Both prefixes are read out of app/jobs.py, so rewording either one
    breaks this test rather than the button."""
    py = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    assert 'f"Recovery paused at chapter {idx}/{total} — ' in py
    assert '"Batch finalize aborted — "' in py


def test_the_recover_button_reads_the_flag_first():
    src = _ts()
    assert "next.recoverable ?? isRecoverableBatchAbort(next.error)" in src, (
        "the Recover button no longer prefers the structural flag")


def test_the_watchdog_carries_the_flag_too():
    """Sibling-surface rule (D-272): if the progress channel dies as the batch
    aborts, the watchdog renders the failure screen — and without the flag it
    would render it with re-pay as the only offered action."""
    src = _ts()
    assert 'typeof parsed?.recoverable === "boolean"' in src, (
        "watchdog no longer parses `recoverable` out of job_state.extra")
    assert re.search(r"voice_degraded: null,\s*\n\s*recoverable,", src), (
        "watchdog builds its synthetic event without the flag")


def test_the_hint_for_a_recoverable_abort_is_decided_before_the_generic_ones():
    """The <details> panel renders collapsed, so this hint line is the only
    sentence most users read. It must say "use Recover", not the generic budget
    and rate-limit hints' "try again" — which on this screen is a button that
    re-pays for the whole book."""
    body = _ts().split("function categorizeError(", 1)[1].split("\nfunction ", 1)[0]
    recoverable = body.index("isRecoverableBatchAbort(error)")
    budget = body.index('t("error.budget.exceeded")')
    ratelimit = body.index('t("error.rateLimit")')
    assert recoverable < budget < ratelimit, (
        "the recoverable-abort branch must be checked first")


def test_the_credits_flavour_of_the_hint_exists_and_names_recover():
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    generic = en["error.batch.recoverable"]
    credits = en["error.batch.recoverable.credits"]
    assert "Recover" in generic and "Recover" in credits
    # The credits variant has to carry BOTH halves; either alone sends the user
    # down a dead end (top up but never finish / press Recover with no funds).
    assert "credits" in credits.lower() and "add funds" in credits.lower(), credits


def test_the_two_marker_lists_do_not_drift():
    """The TS copy exists because the frontend also classifies raw provider
    errors that never passed through Python. Every Python marker must be in it."""
    from app import jobs

    ts_body = _ts().split("function looksLikeBillingExhaustion(", 1)[1] \
                   .split("\n}", 1)[0]
    ts_markers = set(re.findall(r'"([^"]+)"', ts_body))
    missing = set(jobs._BILLING_EXHAUSTED_MARKERS) - ts_markers
    assert not missing, f"main.ts is missing billing markers: {sorted(missing)}"


def test_the_watchdog_carries_the_localized_failure_message_too():
    """Part 10 / R6 — the sibling-surface rule, one field further.

    The test above exists because the watchdog is what renders the failure
    screen when the channel dies. It rendered it with the Recover button and an
    ENGLISH error message on all 42 interface languages: `error_key` and
    `error_params` live in the same `extra` blob as `recoverable`, are written
    by every `_err(...)` call site in the engine, and were the one thing the
    synthetic event left behind.
    """
    src = _ts()
    assert 'typeof parsed?.error_key === "string"' in src, (
        "watchdog no longer parses `error_key` out of job_state.extra")
    assert re.search(r"error_key: errorKey,\s*\n\s*error_params: errorParams,", src), (
        "watchdog builds its synthetic event without the localization key, so "
        "resolveError falls back to the raw English")
    # The engine side of the join: the keys have to be written for this to matter.
    py = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    assert '"error_key": key' in py, "the _err() helper no longer emits a key"
    assert py.count("**_err(") >= 20, (
        "the localized-failure helper has lost most of its call sites")
