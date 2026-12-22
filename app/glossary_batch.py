"""The glossary chain's batch path: submit, poll, collect.

Three parts, and together they are the whole life of a batched glossary pass:
`submit_pass1b_batch` builds the request and sends it, `poll_glossary_batches`
watches the provider and moves the row through its statuses, and
`collect_glossary_batch` pulls the finished results and writes them into the
book's glossary. Only Pass 1b is wired; Pass 1a and the term pass become stages
2 and 3 of the same chain.

WHY THIS IS SEPARATE FROM `poll_batch_jobs`

Not to avoid touching that function. The row itself lives in its own table
(`glossary_batch_state`) because four shipped readers treat any `batch_state`
row as a translate-or-polish batch — see the long note at
`job_runner._GLOSSARY_BATCH_STATE_DDL` — and a poller reads the table it polls.

WHAT IT DELIBERATELY REUSES

`check_batch_status_with_progress` and `cancel_batch_provider` are the shipped,
provider-specific ones. The status vocabulary a provider speaks does not change
with what we asked it to do, and a second copy of "is this batch done?" would be
a second thing to keep correct when a provider changes its state names.

AND THE ONE THING IT DELIBERATELY DOES NOT

The poll SCHEDULE. `_next_poll_delay` backs off to five minutes, which is right
for a translate batch — one long wait — and wrong for a chain, which pays that
tail five times over. See `_GLOSSARY_POLL_SCHEDULE` for the measurement.

THE ONE STATUS THAT IS NOT LIKE TRANSLATE'S

`ready_to_collect`. Translate flips to `ready_to_finalize` and finalizes,
because a finished translate batch is a finished job. A finished glossary batch
is a finished *stage*: the collector decides whether another submission is owed
before anything is written. The status exists so that decision survives a
restart — results at the provider are paid for, and a row that cannot be found
again is money thrown away, which is why `ready_to_collect` stays in the active
scan although the poller has nothing left to ask about it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from typing import TYPE_CHECKING, Any

from app.batch_providers import (
    STATUS_CANCELLING,
    STATUS_COMPLETED,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PENDING,
    batch_failure_reason,
    cancel_batch_provider,
    check_batch_status_with_progress,
    get_api_key,
)
from app.jobs import (
    _classify_batch_poll_error,
    _emit_single_pass_calibration,
    _err,
    _spawn_finalize_task,
)
# Imported rather than repeated: "which rows do we ask the provider about" is
# the same question the wake-up query in job_runner answers, and two copies of
# it would drift into a poller that polls rows the scheduler never wakes for.
from app.job_runner import _POLLABLE_GLOSSARY_BATCH_STATUSES
# Same reason: the realtime path raises the extraction ceiling per model, and a
# batch that quoted the bare constant would truncate where realtime did not.
from app.translator import _extraction_max_tokens

if TYPE_CHECKING:  # pragma: no cover
    from app.job_runner import JobRunner

logger = logging.getLogger(__name__)


# The chain polls on its OWN schedule, and the reason is arithmetic rather than
# taste. `_POLL_SCHEDULE` in app/jobs.py backs off to 300 s, which is right for a
# translate batch: ONE wait, often hours long, where checking every minute means
# hundreds of pointless calls to save five minutes at the end.
#
# A chain is FIVE waits in a row, so the tail is paid five times over. MEASURED
# on the live *Bone Music* run — the gap between the last "not ready" poll and
# the poll that found each stage done:
#
#   pass1a 60 s · candidates 120 s · terms 180 s · topups 120 s · pass1b 305 s
#
# 785 s of worst-case latency, ~390 s expected, on a run whose total wall clock
# was 1 772 s. Between a fifth and nearly half the wait was not the provider —
# it was Libyx not having looked yet. The last stage is always hit hardest,
# because it has had the longest to back off.
#
# A 60 s ceiling caps that at 300 s worst case across all five. The cost is
# roughly double the status calls (about 13 rather than 6 on a 12-minute stage),
# and a status read is not billed — the poll is now one provider call rather
# than two (`check_batch_status_with_progress`), so the tighter schedule costs
# fewer round trips per minute than the old one did per five.
#
# It does NOT start tighter than 30 s: the fastest stage in that run took 125 s,
# so a check at 5 s can only ever find nothing.
_GLOSSARY_POLL_SCHEDULE: tuple[int, ...] = (30, 30, 45, 60)


def _next_glossary_poll_delay(step: int) -> int:
    """Seconds to the chain's next provider check. Clamps to 60 s, not 300 s."""
    if step < 0:
        step = 0
    if step >= len(_GLOSSARY_POLL_SCHEDULE):
        step = len(_GLOSSARY_POLL_SCHEDULE) - 1
    return _GLOSSARY_POLL_SCHEDULE[step]


def _poll_step(meta: dict) -> int:
    """The row's poll counter, treating an unset column as zero.

    `meta.get("poll_step", 0)` is NOT enough and the difference is a crash. The
    column exists on every row from the first upsert, so `get` finds the key and
    returns its value — which is None until something writes a number, and
    `int(None)` raises. The translate poller writes the same expression and gets
    away with it only because its rows are always created by a submit that sets
    `poll_step=0` in the same call; a chain whose row is written before its
    first submit has no such guarantee.
    """
    return int(meta.get("poll_step") or 0)


# ── The chain plan ───────────────────────────────────────────────────────────
#
# A glossary is not one call but a sequence, and in a batch each link is a
# separate submission: a stage's prompt is built from the previous stage's
# answer, so nothing can be sent until that answer is back.
#
# The plan is computed ONCE, at submit time, and stored on the row. It is not
# re-derived per stage, and that is the point rather than an optimisation: each
# stage writes into the glossary, so a driver that asked "what should run next?"
# by looking at the glossary's current contents would get a different answer
# every time it asked — which is how a chain skips a stage or repeats one
# forever. The row remembers where it is; the plan says where it is going.
#
# `pass1b` is the only stage built. The remaining four are named here because
# the ORDER is the thing worth writing down before the code exists, and it is
# not the order the UI lists them in:
#
#   pass1a      one request on a ~150k-char sample: names, terms, idioms
#   candidates  one request: capitalised n-grams the sample missed
#   terms       1–12 requests, the whole book in slices — the only fan-out,
#               and the only stage where a shared system prompt makes
#               cache_control pay (see `_shared_system_prompts`)
#   topups      two requests: the target forms the earlier stages left blank
#   pass1b      one request: voice & style
#
# Adding one is: a builder (request from state), an applier (state from answer),
# and a line in the plan. Nothing else changes.
_KNOWN_STAGES: tuple[str, ...] = ("pass1a", "candidates", "terms", "topups",
                                  "pass1b")


def plan_for(*, run_fast_pass: bool, run_style_pass: bool,
             deep_terms: bool = False,
             collect_fields: "list[str] | None" = None) -> list[str]:
    """The stages this run owes, in the order they must be submitted.

    THE ORDER IS THE CONTRACT, and it is `build_glossary_fast`'s own execution
    order rather than the one the UI lists the passes in. Each stage reads what
    the previous ones wrote, so a swap is not a reordering but a different
    glossary:

      * `candidates` after `pass1a`, because it subtracts what Pass 1a returned
        before asking about the rest;
      * `terms` after `candidates`, because the candidate pass adds to both the
        names and the terms the term pass is handed as an exclusion list;
      * `topups` after everything that ADDS, because a form can only be filled
        in for an entry that exists — and it carries
        `drop_inert_name_renderings`, which has to see the final list;
      * `pass1b` last, because voice is the one pass that reads the finished
        glossary as context.

    WHICH stages, as opposed to their order, is NOT decided here — it is
    `glossary.glossary_passes_for`, the same function `build_glossary_fast`
    asks. This used to build a fixed five-stage plan and ignore the user's
    field selection, and the two paths diverged on every selection but the
    default: a names-only run bought the whole-book term pass it had deselected,
    and a terms-only run planned a `pass1a` stage that then refused for having
    nothing to ask — falling the entire chain back to realtime, so the shape
    with the most to gain from the queue could never reach it while still being
    quoted for it. See `GlossaryPasses`.

    Realtime's other two switches, `route_names` and `audit_exclusions`, are off
    by default and unmeasured (§16.2, §14). They have no stage, and no caller
    can turn them on, so nothing here can silently omit them.

    Anything not fully buildable returns an empty list, and the caller's answer
    to that is realtime. Deliberately NOT "return the stages we can do and run
    the rest inline": a chain that alternates queue and realtime needs the app
    open again after each queue wait, which is worse than either whole approach.
    """
    from app.glossary import glossary_passes_for

    if not run_fast_pass:
        return ["pass1b"] if run_style_pass else []

    passes = glossary_passes_for(collect_fields=collect_fields,
                                 deep_terms=deep_terms, has_chapters=True)
    plan: list[str] = []
    if passes.run_pass1a:
        plan.append("pass1a")
    if passes.run_candidates:
        plan.append("candidates")
    if passes.run_term_pass:
        plan.append("terms")
    if passes.run_name_topup or passes.run_term_topup:
        plan.append("topups")
    if run_style_pass:
        plan.append("pass1b")
    # A plan of nothing but voice is the voice-only shape, which the branch
    # above already returns. Reaching it here means the extraction was asked
    # for and resolved to no passes at all — a selection no UI can produce, and
    # not something to submit a chain for.
    return plan if any(s != "pass1b" for s in plan) else (
        ["pass1b"] if run_style_pass else [])


# Which of the row's two models each stage runs on. A chain does NOT have one
# model: extraction defaults to a cheap fast model and voice to an expensive one
# (Haiku 4.5 and Opus 4.8 out of the box), the user can move either, and the two
# can sit on different providers — which matters because the API key follows the
# provider. Submitting every stage under one model would run the term pass, the
# widest fan-out in the chain, on the voice model at roughly twenty times the
# price, silently and correctly-looking.
_STAGE_MODEL_KEY: dict[str, str] = {
    "pass1a": "fast_model",
    "candidates": "fast_model",
    "terms": "fast_model",
    "topups": "fast_model",
    "pass1b": "style_model",
}


def _stage_model(meta: dict, stage: str) -> str:
    """The model this stage runs on, off the row.

    Falls back to the row's `model` column so a row written before the chain
    carried two models still submits — the same tolerance `_poll_step` extends
    to a missing counter, and for the same reason: a resumed chain must not die
    on a column that did not exist when it started.
    """
    key = _STAGE_MODEL_KEY.get(stage, "style_model")
    return meta.get(key) or meta.get("model") or ""


def _next_stage(meta: dict) -> "str | None":
    """The stage after the one on this row, or None when the chain is done."""
    plan = list(meta.get("stage_plan") or [])
    stage = meta.get("stage")
    if not plan or stage not in plan:
        # No plan means a row written before plans existed, or a stage that is
        # not in its own plan — both mean "nothing more is owed" rather than
        # "guess", because guessing here submits a paid request.
        return None
    index = plan.index(stage)
    return plan[index + 1] if index + 1 < len(plan) else None


class GlossaryBatchUnavailable(RuntimeError):
    """This run cannot be batched, and the message says what to do instead.

    Its own type because the answer is never "something broke" — it is always
    "run this pass in realtime", which is a working option the caller can offer.
    """


class GlossaryStageEmpty(GlossaryBatchUnavailable):
    """This ONE stage has nothing to send — the chain skips it and carries on.

    Not the same fact as "this run cannot be batched", and conflating the two
    failed whole jobs. Every one of these stages is a no-op in realtime: a book
    with fewer than ten candidate phrases, or a glossary where every entry
    already carries a target form, simply skips the pass and returns 0. In the
    chain the same book raised, the collector failed the row, and the user was
    told "Nothing for the candidate pass to classify in this book." on a short
    book that realtime would have translated without comment.

    A subclass, so the chain-start gate still reads it as "not batchable" and
    falls back to realtime — which is the right answer when the FIRST stage is
    the empty one.
    """


def provider_of(model: str) -> str:
    """The provider a model id belongs to.

    `find_model` first so a listed model answers from the registry, then the
    prefix rule for anything outside it (a custom endpoint, an OpenRouter id).
    Both are shipped functions; the point of asking in this order is that the
    registry is what the rest of the app trusts.
    """
    from app.models import _provider_of_model, find_model

    known = find_model(model)
    if known is not None:
        return known.provider
    return _provider_of_model(model)


async def submit_glossary_chain(
    runner: "JobRunner",
    *,
    job_id: str,
    epub_id: str,
    target_language: str,
    style_model: str,
    fast_model: "str | None" = None,
    name_policy: "str | None" = None,
    collect_fields: "list[str] | None" = None,
    run_fast_pass: bool = False,
    run_style_pass: bool = True,
    deep_terms: bool = False,
) -> str:
    """Start a batched glossary chain. Returns the first stage's batch id.

    Decides the plan (`plan_for`), writes the row that remembers it, and submits
    stage one. Every later stage is submitted by the collector when the previous
    one comes back, so this function runs exactly once per chain.

    Raises `GlossaryBatchUnavailable` when this run cannot be batched — a shape
    with no plan, an unintegrated provider, a custom endpoint, a missing key, an
    unreadable book. The caller's answer to all of them is the same and it is a
    good one: run the passes in realtime.
    """
    from app.custom_endpoint import is_custom_model
    from app.batch_schema import supports_schema_batch

    plan = plan_for(run_fast_pass=run_fast_pass, run_style_pass=run_style_pass,
                    deep_terms=deep_terms, collect_fields=collect_fields)
    if not plan:
        raise GlossaryBatchUnavailable(
            "This run has no glossary passes to queue. Run it in real time.")

    # A book that ALREADY has a glossary goes to realtime, and this is a money
    # guard rather than a capability one. `_run_glossary_as_phase` does two
    # things a chain cannot: it skips every pass when nothing is owed, and when
    # something is owed it narrows the run to the fields that LACK provenance —
    # so a book that has terms and needs names does not buy the whole-book term
    # pass a second time ($1.56 on the 11-slice book D-288 measured). The chain
    # decides its plan once, from the toggles, and would re-run and re-bill the
    # lot.
    #
    # It lives here rather than in the caller's gate for the same reason the
    # custom-endpoint check lives inside `_emit_calibration`: one choke point
    # every submitter passes through cannot be missed by the next one.
    if "pass1a" in plan:
        from app.storage import book_paths, existing_valid_glossary

        if existing_valid_glossary(book_paths(epub_id)) is not None:
            raise GlossaryBatchUnavailable(
                "This book already has a glossary, so the run only needs to "
                "fill in what is missing — that runs in real time and costs "
                "less than queueing the whole extraction again.")

    # EVERY model the plan will use, checked before the first one is sent. A
    # chain runs its extraction stages on the fast model and voice on the style
    # model — different models, on providers that can differ — so checking only
    # the one this function was named after would let a chain start, bill for its
    # first stage, and then stop at a stage whose provider was never integrated.
    # A refusal is free; a half-run chain is not.
    seed = {"fast_model": fast_model or style_model, "style_model": style_model}
    for stage in plan:
        model = _stage_model(seed, stage)
        if is_custom_model(model):
            raise GlossaryBatchUnavailable(
                "Batch discounts are only available on the built-in models. "
                "Your own endpoint runs in real time.")
        stage_provider = provider_of(model)
        if not supports_schema_batch(stage_provider):
            raise GlossaryBatchUnavailable(
                f"The glossary cannot be batched on {stage_provider} — only "
                f"Anthropic, OpenAI, Google and Mistral have a batch API. "
                f"Pick a model from one of those, or run it in real time.")
        if not get_api_key(stage_provider):
            raise GlossaryBatchUnavailable(
                f"No {stage_provider} API key — add one in Settings.")
    provider = provider_of(_stage_model(seed, plan[0]))

    # The row is written BEFORE anything is sent, so a crash between the two
    # leaves a row naming the book and the stage rather than nothing at all. It
    # carries no provider_batch_id yet, which the poller reads as "not
    # submitted" and skips rather than fails.
    #
    # Everything a later stage needs is on it: the chain outlives the process,
    # so a value that is only in this function's arguments is a value the
    # collector cannot get back. `name_policy` is the sharp case — user-set,
    # reaching every name in the book (D-249), and needed to build the empty
    # base for a voice-only run. `collect_fields` is the second: it decides both
    # what Pass 1a asks for and what its provenance may claim, and a stage that
    # guessed it from the glossary on disk would answer differently after any
    # earlier stage wrote into that file.
    #
    # `collects_names` is stored rather than recomputed per stage for the same
    # reason, and it is derived HERE from the same selection Pass 1a reads, so
    # the term pass and Pass 1a cannot disagree about whose job names are.
    from app.glossary import pass1a_fields_requested

    await runner.set_glossary_batch_state(
        epub_id, job_id=job_id, status="submitted", stage=plan[0],
        stage_index=1, stage_total=len(plan), provider=provider,
        model=style_model, poll_step=0, submitted_at=time.time(),
        stage_plan=plan,
        name_policy=name_policy,
        target_language=target_language,
        style_model=style_model,
        fast_model=fast_model or style_model,
        collect_fields=list(collect_fields) if collect_fields else None,
        collects_names="names" in set(pass1a_fields_requested(collect_fields)),
    )
    meta = await runner.get_glossary_batch_state(epub_id)
    return await _submit_stage(runner, epub_id=epub_id, meta=meta,
                               stage=plan[0])


async def _submit_stage(
    runner: "JobRunner", *, epub_id: str, meta: dict, stage: str,
) -> str:
    """Build and send ONE stage. Returns its provider batch id.

    Called twice over: once by `submit_glossary_chain` for the first stage, and
    once by the collector for each stage after. Sharing it is what keeps a
    resumed chain identical to a fresh one — the alternative is a first-stage
    path and a later-stage path that drift.

    THE ORPHAN WINDOW is why this is longer than "submit and write a row". The
    provider creates and bills a batch inside an uncancellable worker thread, so
    a cancel landing between the submit and the persist would leave a fully-paid
    batch with nothing to poll, finalize or cancel — and a retry pays for a
    second one. `_submit_batch_no_orphan` (F5, written for translate) is reused
    rather than re-derived: the id is captured even under cancellation,
    persisted first, and only then is the cancel honoured.
    """
    from app.batch_schema import SchemaBatchUnsupported, submit_schema_batch
    from app.jobs import _submit_batch_no_orphan

    # The model — and therefore the provider, and therefore the key — belongs to
    # the STAGE, not to the chain. See `_STAGE_MODEL_KEY`.
    model = _stage_model(meta, stage)
    provider = provider_of(model) if model else (meta.get("provider") or "")
    job_id = meta.get("job_id")
    api_key = get_api_key(provider)
    if not api_key:
        raise GlossaryBatchUnavailable(
            f"No {provider} API key — add one in Settings.")

    builder = _STAGE_BUILDERS.get(stage)
    if builder is None:
        raise GlossaryBatchUnavailable(
            f"No batch builder for glossary stage {stage!r}.")
    requests = builder(epub_id, meta)

    plan = list(meta.get("stage_plan") or [stage])
    # A fingerprint of what was actually sent. An applier that rebuilds its
    # inputs (the term pass does — see `_terms_plan`) can compare against this
    # and say so when the book's glossary changed under a batch in flight,
    # instead of quietly filing the answers against a different exclusion list
    # than the model was given.
    prompt_hash = hashlib.sha256(
        requests[0].system_prompt.encode("utf-8")).hexdigest()[:16]
    await runner.set_glossary_batch_state(
        epub_id, status="submitted", stage=stage,
        stage_index=(plan.index(stage) + 1 if stage in plan else 1),
        stage_total=len(plan),
        # Both rewritten per stage, because both are what the poller and the
        # collector will use to reach THIS batch: the key follows the provider,
        # and the receipt names the model that was billed.
        provider=provider, model=model or meta.get("model"),
        provider_batch_id=None, request_count=len(requests),
        poll_step=0, submitted_at=time.time(),
        next_check_at=time.time() + 30,
        stage_prompt_hash=prompt_hash,
    )

    try:
        batch_id, was_cancelled = await _submit_batch_no_orphan(
            asyncio.to_thread(submit_schema_batch, provider, requests, api_key))
    except SchemaBatchUnsupported as exc:
        await runner.set_glossary_batch_state(
            epub_id, status="failed", failed_at=time.time(),
            last_check_error=str(exc))
        raise GlossaryBatchUnavailable(str(exc)) from exc
    except Exception as exc:
        await runner.set_glossary_batch_state(
            epub_id, status="failed", failed_at=time.time(),
            last_check_error=str(exc))
        raise

    # Persist first — this is what closes the orphan window.
    await runner.set_glossary_batch_state(
        epub_id, provider_batch_id=batch_id)
    logger.info(
        "glossary batch submitted: epub_id=%s stage=%s (%s of %s) provider=%s "
        "requests=%d batch=%s", epub_id, stage,
        plan.index(stage) + 1 if stage in plan else 1, len(plan), provider,
        len(requests), batch_id,
    )
    if job_id:
        await runner.set_state(
            job_id, status="running", phase="glossary_batch_polling",
            phase_label=_STAGE_LABELS.get(stage, "Working on the glossary…"),
            epub_id=epub_id, provider=provider, provider_batch_id=batch_id,
        )

    if was_cancelled:
        await _honor_cancel_after_glossary_submit(
            runner, job_id, epub_id, provider, batch_id, api_key)
    return batch_id


# What the progress screen says while a stage is in the queue. Keyed by stage so
# a chain reports the pass it is actually waiting on — D-306 is the receipt for
# what one label covering several passes costs: a voice-only run spent its whole
# visible wait claiming to extract names.
_STAGE_LABELS: dict[str, str] = {
    "pass1a": "Extracting names and terms…",
    "candidates": "Looking for entries the sample missed…",
    "terms": "Reading the whole book for terminology…",
    "topups": "Filling in the target forms…",
    "pass1b": "Analyzing voice and style…",
}


def _meta_target_language(meta: dict, epub_id: str) -> str:
    """The book's target language from its meta, or a refusal — never a guess.

    Six call sites in this module used to read
    ``meta.get("target_language") or "Swedish"``. That default is worse here
    than at the front door: the glossary would be built for Swedish while the
    book is translated into something else, and neither half would fail — the
    two would simply disagree, chapter after chapter, in the finished book.

    Every book Libyx translates writes this key at translate time. A book
    without it is a state this module cannot act on, so it says so.
    """
    target = (meta.get("target_language") or "").strip()
    if not target:
        raise ValueError(
            f"{epub_id}: meta.json has no target_language — the glossary cannot "
            f"be built without knowing what language the book is going into"
        )
    return target


def _build_pass1b_requests(epub_id: str, meta: dict) -> list:
    """Pass 1b's single request, from the book and whatever glossary exists.

    A builder takes only (epub_id, row) because that is all a resumed chain has:
    the process that started it may be gone. Anything else it needs was put on
    the row at submit time.
    """
    from app.epub import extract_book_chapters
    from app.glossary import (
        PASS1B_SAMPLE_CHARS,
        FastGlossary,
        build_style_batch_request,
        select_representative_samples,
    )
    from app.storage import book_paths, existing_valid_glossary

    paths = book_paths(epub_id)
    try:
        chapters = extract_book_chapters(paths.source)
    except Exception as exc:
        raise GlossaryBatchUnavailable(
            f"Could not read the book to sample it: {exc}") from exc
    samples_text = select_representative_samples(
        chapters, max_chars=PASS1B_SAMPLE_CHARS)
    if not samples_text.strip():
        raise GlossaryStageEmpty("No readable text in this book.")

    # The prompt's glossary context, exactly as `_upgrade_glossary_voice_style`
    # builds it: whatever Pass 1a already produced, or nothing. Which of the two
    # prompt variants that earns is decided inside `_build_style_system_prompt`
    # by what the object CONTAINS — so this hands over the real contents and not
    # a flag, or the batch would ask a differently-worded question.
    #
    # Reading it from DISK rather than from the row is what makes this correct
    # as stage N of a chain: when Pass 1a lands ahead of it, its output is on
    # disk by the time this runs, and this picks it up with no extra plumbing.
    existing = existing_valid_glossary(paths) or {}
    fast = FastGlossary.model_validate({
        "names": existing.get("names") or [],
        "terms": existing.get("terms") or [],
        "idiomatic_phrases": existing.get("idiomatic_phrases") or [],
        "name_renderings": existing.get("name_renderings") or [],
    })
    return [build_style_batch_request(
        samples_text, fast,
        _stage_model(meta, "pass1b"),
        _meta_target_language(meta, epub_id))]


def _glossary_on_disk(epub_id: str):
    """(paths, stored dict, FastGlossary projection) for a stage that reads it.

    The four-field projection is what the extraction helpers operate on, and it
    is rebuilt from disk rather than carried on the row for the reason
    `_terms_plan` gives: a chain outlives the process, and thousands of entries
    do not belong in a state column. The stored dict comes back too, because a
    stage writes its result INTO that dict — the projection is not the glossary.
    """
    from app.glossary import FastGlossary
    from app.storage import book_paths, existing_valid_glossary

    paths = book_paths(epub_id)
    stored = existing_valid_glossary(paths) or {}
    projection = FastGlossary.model_validate({
        "names": stored.get("names") or [],
        "terms": stored.get("terms") or [],
        "idiomatic_phrases": stored.get("idiomatic_phrases") or [],
        "name_renderings": stored.get("name_renderings") or [],
    })
    return paths, stored, projection


def _topup_plans(epub_id: str, meta: dict):
    """(name-form plan, term-form plan) for this book, either possibly None.

    Both are rebuilt rather than carried, and both are gated on the user's
    selection exactly as `build_glossary_fast` gates them: the name half on
    `name_renderings` being wanted, the term half on `terms`. A top-up for a
    field the user deselected would fill in answers to a question they declined
    to pay for.
    """
    from app.glossary import prepare_name_form_topup, prepare_term_form_topup

    _paths, _stored, projection = _glossary_on_disk(epub_id)
    passes = _chain_passes(meta)
    target = _meta_target_language(meta, epub_id)
    policy = meta.get("name_policy")

    names_plan = (prepare_name_form_topup(projection, target,
                                          name_policy=policy)
                  if passes.run_name_topup else None)
    terms_plan = (prepare_term_form_topup(projection, target,
                                          name_policy=policy)
                  if passes.run_term_topup else None)
    return names_plan, terms_plan, projection


def _build_topups_requests(epub_id: str, meta: dict) -> list:
    """Up to TWO requests: the target forms the earlier stages left blank.

    The one glossary channel measured to change translation output (§5c: 93.5 %
    against 81.4 % for a bare list, 65 % of the errors removed), and it goes
    unfilled at scale — 681 of 1 778 library terms carry no form, and
    `claude-haiku-4-5` returned 110 terms and 0 forms on *Orchards of the Moon*
    at every input size tried.

    One request or two, depending on what is actually blank; never zero. Both
    halves quiet means the stage has nothing to do, and a stage with nothing to
    do must step aside rather than send an empty question.
    """
    from app.batch_schema import SchemaRequest
    from app.glossary import (
        NAME_TOPUP_CUSTOM_ID,
        TERM_TOPUP_CUSTOM_ID,
        TOPUP_MAX_TOKENS,
        _NameRenderingTopUp,
        _TermFormTopUp,
    )

    names_plan, terms_plan, _projection = _topup_plans(epub_id, meta)
    model = _stage_model(meta, "topups")
    # Same ceiling the realtime path asks for on this model — see
    # _extraction_max_tokens. Quoting the constant directly here would let a
    # batch truncate where realtime did not, which is the one difference
    # batching must never introduce.
    topup_max_tokens = _extraction_max_tokens(model, TOPUP_MAX_TOKENS)
    requests = []
    if names_plan is not None:
        requests.append(SchemaRequest(
            custom_id=NAME_TOPUP_CUSTOM_ID, model=model,
            system_prompt=names_plan.system_prompt,
            user_content=names_plan.user_content,
            schema=_NameRenderingTopUp.model_json_schema(),
            schema_name="NameRenderingTopUp", max_tokens=topup_max_tokens,
        ))
    if terms_plan is not None:
        requests.append(SchemaRequest(
            custom_id=TERM_TOPUP_CUSTOM_ID, model=model,
            system_prompt=terms_plan.system_prompt,
            user_content=terms_plan.user_content,
            schema=_TermFormTopUp.model_json_schema(),
            schema_name="TermFormTopUp", max_tokens=topup_max_tokens,
        ))
    if not requests:
        raise GlossaryStageEmpty(
            "Nothing left without a target form in this book's glossary.")
    return requests


def _chain_passes(meta: dict):
    """This chain's pass set, resolved by the same owner realtime uses.

    Two inputs answering different questions. `collect_fields` is the user's
    extraction selection. Whether the term pass runs is the SECOND half, and
    inside a chain that is read off the stored PLAN rather than off a flag — the
    plan is decided once at submit time and a resumed chain must not re-derive
    it, which is the whole reason it is stored. Feeding it in as `deep_terms`
    keeps the field logic in one place while leaving the plan authoritative.
    """
    from app.glossary import glossary_passes_for

    return glossary_passes_for(
        collect_fields=meta.get("collect_fields"),
        deep_terms="terms" in list(meta.get("stage_plan") or []),
        has_chapters=True,
    )


def _pass1a_shape(meta: dict) -> tuple[set, bool, bool, bool]:
    """(wanted, asks_names, asks_terms, asks_idioms) for this chain."""
    p = _chain_passes(meta)
    return set(p.wanted), p.asks_names, p.asks_terms, p.asks_idioms


def _build_pass1a_requests(epub_id: str, meta: dict) -> list:
    """Pass 1a's single request: names, terms and idioms off a ~150 k sample.

    Two things are shared with realtime rather than rebuilt, and both are the
    kind that would go wrong invisibly. `select_pass1a_samples` spreads the
    budget evenly across every chapter — a head truncation would miss everything
    after chapter four on a long book, and the resulting glossary would look
    merely worse rather than differently sampled. And `build_fast_batch_request`
    owns the prompt, the schema and the token ceiling, so the batch cannot drift
    from the string every glossary measurement in this repo was taken against.

    A selection that asks for nothing raises rather than sending an empty
    question. Realtime's answer to the same input is to skip the call — the
    saving D-316 measured at a median 26 % of extraction input — and a plan that
    contains a stage with nothing to ask is a planning bug, not a request.
    """
    from app.epub import extract_book_chapters
    from app.glossary import (
        PASS1A_SAMPLE_CHARS,
        build_fast_batch_request,
        select_pass1a_samples,
    )
    from app.storage import book_paths

    paths = book_paths(epub_id)
    try:
        chapters = extract_book_chapters(paths.source)
    except Exception as exc:
        raise GlossaryBatchUnavailable(
            f"Could not read the book to sample it: {exc}") from exc

    _wanted, asks_names, asks_terms, asks_idioms = _pass1a_shape(meta)
    if not (asks_names or asks_terms or asks_idioms):
        raise GlossaryBatchUnavailable(
            "This run asked Pass 1a for nothing — it should not have been "
            "planned. Run the glossary in real time.")

    sample = select_pass1a_samples(chapters, max_chars=PASS1A_SAMPLE_CHARS)
    if not sample.strip():
        raise GlossaryStageEmpty("No readable text in this book.")

    return [build_fast_batch_request(
        sample,
        _stage_model(meta, "pass1a"),
        target_language=_meta_target_language(meta, epub_id),
        include_terms=asks_terms, include_names=asks_names,
        include_idioms=asks_idioms,
        name_policy=meta.get("name_policy"),
    )]


def _candidates_plan(epub_id: str, meta: dict):
    """Rebuild the candidate pass's plan from the book and the glossary on disk.

    `prepare_candidate_pass` is pure, so the builder and the applier — different
    processes, hours apart — each derive the identical plan instead of one of
    them serialising a few hundred candidate phrases onto the row. Same
    arrangement as `_terms_plan`, and the same caveat applies: the glossary can
    change under a batch in flight (the editor is how), and rebuilding is still
    right because the plan's `asked` set is what the answer is filtered against
    and the CURRENT glossary is what a name should not be re-added to.

    Returns (plan, glossary) — the caller needs the FastGlossary object too,
    because absorbing mutates it in place.
    """
    from app.epub import extract_book_chapters
    from app.glossary import FastGlossary
    from app.glossary_candidates import prepare_candidate_pass
    from app.storage import book_paths, existing_valid_glossary

    paths = book_paths(epub_id)
    try:
        chapters = extract_book_chapters(paths.source)
    except Exception as exc:
        raise GlossaryBatchUnavailable(
            f"Could not read the book for the candidate pass: {exc}") from exc

    existing = existing_valid_glossary(paths) or {}
    glossary = FastGlossary.model_validate({
        "names": existing.get("names") or [],
        "terms": existing.get("terms") or [],
        "idiomatic_phrases": existing.get("idiomatic_phrases") or [],
        "name_renderings": existing.get("name_renderings") or [],
    })
    plan = prepare_candidate_pass(
        chapters, glossary,
        _meta_target_language(meta, epub_id),
        book_title=(existing.get("title") or ""),
        name_policy=meta.get("name_policy"),
    )
    return plan, glossary


def _build_candidates_requests(epub_id: str, meta: dict) -> list:
    """The candidate pass's single request: what a free generator found.

    ~870 input tokens against Pass 1a's ~30 000, which is why this pass is worth
    its own round trip even in a queue: the generator reads 100 % of the prose
    for nothing and the model only has to sort the survivors.
    """
    from app.batch_schema import SchemaRequest
    from app.glossary_candidates import (
        CANDIDATES_CUSTOM_ID,
        CANDIDATES_MAX_TOKENS,
        CandidateClassification,
    )

    plan, _glossary = _candidates_plan(epub_id, meta)
    if plan is None:
        # The shipped behaviour is to return 0 without a call — a book whose
        # generator found nothing must not pay to be told so. In a chain there
        # is no "return 0": the stage either sends or steps aside, and stepping
        # aside is what this raise becomes at the collector.
        # The shipped realtime behaviour is `return 0`. As a chain stage it
        # has to be sayable, and the collector skips on it.
        raise GlossaryStageEmpty(
            "Nothing for the candidate pass to classify in this book.")

    candidates_model = _stage_model(meta, "candidates")
    return [SchemaRequest(
        custom_id=CANDIDATES_CUSTOM_ID,
        model=candidates_model,
        system_prompt=plan.system_prompt,
        user_content=plan.user_content,
        schema=CandidateClassification.model_json_schema(),
        schema_name="CandidateClassification",
        max_tokens=_extraction_max_tokens(candidates_model, CANDIDATES_MAX_TOKENS),
    )]


TERMS_CUSTOM_ID = "terms_{:04d}"


def _terms_plan(epub_id: str, meta: dict):
    """Rebuild the term pass's plan from the book and the glossary on disk.

    `prepare_term_pass` is pure and deterministic, so the builder and the
    applier — which run in different processes, minutes or hours apart — can
    each derive the identical plan instead of one of them serialising thousands
    of dedupe keys onto the row.

    The one thing that can break that is the glossary changing between submit
    and collect: the editor writes glossary.json, and a user with a batch in
    flight can open it. Rebuilding then produces a DIFFERENT exclusion list from
    the one the model was actually sent.

    Rebuilding is still the right call, and deliberately: `blocked` decides what
    reaches the glossary, and computing it from the CURRENT file is what stops a
    slice re-adding something the user has just written by hand. Only the
    accounting drifts — a re-proposal would be filed under the wrong cause — and
    that is a log line, not data. The prompt hash on the row is what makes the
    situation visible rather than silent; see `_apply_terms`.
    """
    from app.epub import extract_book_chapters
    from app.glossary import FastGlossary
    from app.storage import book_paths, existing_valid_glossary
    from app.term_pass import prepare_term_pass

    paths = book_paths(epub_id)
    try:
        chapters = extract_book_chapters(paths.source)
    except Exception as exc:
        raise GlossaryBatchUnavailable(
            f"Could not read the book for the term pass: {exc}") from exc

    existing = existing_valid_glossary(paths) or {}
    glossary = FastGlossary.model_validate({
        "names": existing.get("names") or [],
        "terms": existing.get("terms") or [],
        "idiomatic_phrases": existing.get("idiomatic_phrases") or [],
        "name_renderings": existing.get("name_renderings") or [],
    })
    # `collects_names` changes ONE clause of the prompt (whether names are
    # handled elsewhere), and it is a property of the run rather than of the
    # book — so it rides on the row rather than being guessed from the glossary,
    # which would answer differently once Pass 1a has written into it.
    plan = prepare_term_pass(
        chapters, glossary,
        _meta_target_language(meta, epub_id),
        name_policy=meta.get("name_policy"),
        book_title=(existing.get("title") or ""),
        collects_names=bool(meta.get("collects_names", True)),
    )
    return plan, glossary


def _build_terms_requests(epub_id: str, meta: dict) -> list:
    """The term pass's 1–12 requests: the whole book in slices.

    THE fan-out. Every slice carries the identical system prompt, which is why
    `_shared_system_prompts` engages cache_control here and nowhere else — and
    that identity is not a coincidence but the property D-300 measured: the
    ALREADY COVERED list is built once and never learns what this pass itself
    finds.
    """
    from app.batch_schema import SchemaRequest
    from app.term_pass import TERM_PASS_MAX_TOKENS, _TermPassResult

    plan, _glossary = _terms_plan(epub_id, meta)
    if plan is None:
        raise GlossaryStageEmpty("No readable prose in this book.")

    # The EXTRACTION model, not the row's headline one. In realtime the term
    # pass runs on `build_glossary_fast`'s model; reading the row's `model`
    # column here would have put the chain's widest fan-out on the voice model.
    model = _stage_model(meta, "terms")
    schema = _TermPassResult.model_json_schema()
    return [
        SchemaRequest(
            custom_id=TERMS_CUSTOM_ID.format(index),
            model=model,
            system_prompt=plan.system_prompt,
            user_content=plan.user_content(index),
            schema=schema,
            schema_name="TermPassResult",
            max_tokens=_extraction_max_tokens(model, TERM_PASS_MAX_TOKENS),
        )
        for index in range(1, len(plan.chunks) + 1)
    ]


# stage name → the function that turns (book, row) into its requests. The other
# three stages join here; nothing else has to change to accept them.
_STAGE_BUILDERS = {
    "pass1a": _build_pass1a_requests,
    "candidates": _build_candidates_requests,
    "terms": _build_terms_requests,
    "topups": _build_topups_requests,
    "pass1b": _build_pass1b_requests,
}


async def _honor_cancel_after_glossary_submit(
    runner: "JobRunner", job_id: str, epub_id: str, provider: str,
    provider_batch_id: str, api_key: str,
) -> None:
    """A cancel landed during a submit that has now completed and been persisted.

    The translate analogue writes to `batch_state`, so this cannot simply call
    it — same shape, different table. Cancels the just-created (and billed)
    batch at the provider, marks both rows cancelled, and re-raises so the
    cancellation continues through the normal path.
    """
    logger.info(
        "glossary batch %s: cancel landed during submit — cancelling the "
        "just-created batch %s at %s", epub_id, provider_batch_id, provider)
    try:
        await asyncio.to_thread(
            cancel_batch_provider, provider, provider_batch_id, api_key)
    except Exception:
        # Best-effort: the poll loop's cancel path reads the now-persisted row
        # and retries the provider cancel on its next tick.
        logger.exception(
            "provider-cancel of just-submitted glossary batch %s failed; the "
            "poll loop will retry", epub_id)
    await runner.set_glossary_batch_state(epub_id, status="cancelled")
    await runner.set_state(job_id, status="cancelled", phase="cancelled")
    raise asyncio.CancelledError()


async def poll_glossary_batches(runner: "JobRunner") -> dict:
    """One tick: check every due glossary batch, advance its row.

    Returns a small summary for the caller's logs/tests:
    `{"checked": n, "completed": n, "failed": n}` where `completed` counts rows
    that reached `ready_to_collect` on this tick.

    Never raises on provider trouble. A transient error backs the row off and
    leaves it active; a permanent one (revoked key, deleted batch, malformed id)
    fails it loudly, because an indefinitely-polling job that will never finish
    is worse than a clear failure — the same call the translate poller makes.
    """
    now = time.time()
    rows = await runner.scan_active_glossary_batches()
    if not rows:
        return {"checked": 0, "completed": 0, "failed": 0}

    completed_count = 0
    failed_count = 0
    error_count = 0

    # ── Phase 1: serial filter (cancellation + skip conditions) ─────────────
    # Serial on purpose: is_cancelled is a local SQLite read, and its
    # provider-cancel side effect has to happen before any gather.
    candidates: list[tuple[dict, str, str, str]] = []
    for meta in rows:
        epub_id = meta["epub_id"]
        if meta.get("status") not in _POLLABLE_GLOSSARY_BATCH_STATUSES:
            # `ready_to_collect` lands here. Nothing left to ask the provider;
            # the chain driver owns it from now on.
            continue

        job_id = meta.get("job_id")
        provider = meta.get("provider")
        provider_batch_id = meta.get("provider_batch_id")

        if job_id and await runner.is_cancelled(job_id):
            logger.info(
                "poll_glossary_batches: %s cancelled by user — stopping polls",
                epub_id,
            )
            if provider and provider_batch_id:
                api_key = get_api_key(provider)
                if api_key:
                    await asyncio.to_thread(
                        cancel_batch_provider, provider, provider_batch_id,
                        api_key,
                    )
                else:
                    logger.warning(
                        "poll_glossary_batches: no API key for %s — cannot "
                        "cancel batch %s at the provider",
                        provider, provider_batch_id,
                    )
            await runner.set_glossary_batch_state(epub_id, status="cancelled")
            continue

        if now < float(meta.get("next_check_at") or 0):
            continue

        if not provider or not provider_batch_id:
            # A row that got as far as being written but not as far as being
            # submitted. Nothing to poll; the submitter will finish it or fail
            # it. Skipped rather than failed so a submit still in flight is not
            # shot down by a tick that happened to land mid-write.
            continue

        api_key = get_api_key(provider)
        if not api_key:
            # The key was deleted, rotated, or is briefly unreadable (FileVault
            # not yet unlocked). The batch is STILL running and billing at the
            # provider, so this is transient by definition: back off and keep
            # the row active so polling resumes the moment the key returns.
            # Failing here would be permanent — a failed row is outside the
            # active set, so nothing would ever look at it again, and the paid
            # results would be abandoned.
            step = _poll_step(meta) + 1
            logger.warning(
                "poll_glossary_batches: no API key for %s — deferring poll of "
                "%s (batch_id=%s); will retry once the key returns",
                provider, epub_id, provider_batch_id,
            )
            await runner.set_glossary_batch_state(
                epub_id,
                next_check_at=now + _next_glossary_poll_delay(step),
                poll_step=step,
                last_check_error="no_api_key",
            )
            continue

        candidates.append((meta, provider, provider_batch_id, api_key))

    checked_count = len(candidates)
    if not candidates:
        return {"checked": 0, "completed": 0, "failed": 0}

    # ── Phase 2: parallel provider status checks ────────────────────────────
    # Status and per-request counts come back from ONE call: both live on the
    # same batch object, and asking twice was two round trips for one read —
    # tolerable at a five-minute schedule, wrong at sixty seconds.
    results = await asyncio.gather(
        *[
            asyncio.to_thread(check_batch_status_with_progress,
                              provider, batch_id, api_key)
            for _, provider, batch_id, api_key in candidates
        ],
        return_exceptions=True,
    )

    # ── Phase 3: state updates, in the order the candidates were built ──────
    for (meta, provider, provider_batch_id, api_key), result in zip(
            candidates, results):
        epub_id = meta["epub_id"]
        job_id = meta.get("job_id")
        stage = meta.get("stage") or "?"

        if isinstance(result, Exception):
            error_count += 1
            kind, reason = _classify_batch_poll_error(result)
            logger.warning(
                "Glossary batch poll failed for %s (stage=%s provider=%s "
                "batch=%s) kind=%s reason=%s: %s",
                epub_id, stage, provider, provider_batch_id, kind, reason,
                result,
            )
            if kind == "permanent":
                await runner.set_glossary_batch_state(
                    epub_id, status="failed",
                    last_check_error=str(result), failed_at=now,
                )
                if job_id:
                    await runner.set_state(
                        job_id, status="failed",
                        **_err(
                            f"{provider} glossary batch check failed "
                            f"permanently ({reason}): {result}",
                            "error.glossaryBatchCheckFailed", provider=provider,
                        ),
                    )
                failed_count += 1
                continue
            step = _poll_step(meta) + 1
            await runner.set_glossary_batch_state(
                epub_id,
                next_check_at=now + _next_glossary_poll_delay(step),
                poll_step=step,
                last_check_error=str(result),
            )
            continue

        new_status, progress = result

        if new_status == STATUS_PENDING:
            step = _poll_step(meta) + 1
            next_at = now + _next_glossary_poll_delay(step)
            # Per-request counts, where the provider exposes them. Worth more
            # here than on a translate batch: the term-pass stage is up to
            # twelve requests, so "6 of 12 slices back" is the difference
            # between a progress bar and a spinner. Gemini returns None and
            # falls back to the coarse state, as it does for translate — and it
            # arrived with the status above rather than costing a second call.
            progress_fields: dict[str, Any] = {}
            if progress is not None:
                progress_fields["batch_progress"] = {**progress,
                                                     "checked_at": now}
                # Logged, not just stored, and only when it MOVED. The screen
                # now draws a percentage from these counts on the term pass —
                # the only stage that fans out — and whether that percentage is
                # a measurement or a 0-then-100 flicker is a property of the
                # provider nobody here has observed. Anthropic reports
                # `request_counts.processing/succeeded/errored`, and the
                # translate box has drawn the same field for long enough that
                # it is unlikely to be a flicker; unlikely is not measured.
                #
                # One line per CHANGE makes the next long run answer it for
                # free. A poll that finds nothing new stays silent, so a
                # 12-slice book costs a handful of lines rather than one per
                # five minutes.
                prev = (meta.get("batch_progress") or {})
                if (prev.get("completed"), prev.get("total")) != (
                        progress.get("completed"), progress.get("total")):
                    logger.info(
                        "glossary batch progress: epub_id=%s stage=%s "
                        "%s/%s request(s) back (%s failed) after %.0fs",
                        epub_id, stage, progress.get("completed"),
                        progress.get("total"), progress.get("failed"),
                        now - float(meta.get("submitted_at") or now),
                    )
            await runner.set_glossary_batch_state(
                epub_id,
                status="polling",
                next_check_at=next_at,
                poll_step=step,
                last_provider_status=new_status,
                # A reached provider clears the last failure. This box has
                # rendered `last_check_error` since it was built
                # (main.ts, glossaryChain.stalled) and nothing has ever cleared
                # the column — so a chain whose third poll failed and whose
                # fourth succeeded went on saying "stalled" for the rest of the
                # run. Short chains hid it; the translate box, which now renders
                # the same field over hours, would not have.
                last_check_error=None,
                **progress_fields,
            )
            if job_id:
                await runner.set_state(
                    job_id, status="running", phase="glossary_batch_polling",
                    poll_step=step, next_check_at=next_at,
                    last_provider_status=new_status,
                )
            continue

        if new_status == STATUS_CANCELLING:
            # The provider has accepted a cancel and is still acting on it.
            # `app/jobs.py` grew this branch when the state was introduced and
            # this loop did not, so a cancelling glossary batch fell past the
            # arms below into the completed/expired one and was marked
            # ready_to_collect — a fetch against a batch that has not reached a
            # terminal state, which comes back with nothing.
            #
            # The row stays `polling`, NOT `cancelling`. The translate side can
            # use its own status because `_ACTIVE_BATCH_STATUSES` lists it;
            # `_POLLABLE_GLOSSARY_BATCH_STATUSES` is ("submitted", "polling")
            # and a glossary row parked on any other value is one the scheduler
            # never wakes for again. The provider's word is kept where it
            # belongs — `last_provider_status` — so nothing is lost by it.
            step = _poll_step(meta) + 1
            next_at = now + _next_glossary_poll_delay(step)
            await runner.set_glossary_batch_state(
                epub_id, status="polling", next_check_at=next_at,
                poll_step=step, last_provider_status=new_status,
            )
            continue

        if new_status == STATUS_FAILED:
            # Ask WHY before writing the failure down. The provider's own words
            # are the whole difference between "the glossary job failed" and
            # "your account's batch queue is full" — and the second is a thing
            # the user can act on, in a place they would never think to look
            # (batch limits are separate from the realtime limits that make a
            # key look healthy everywhere else).
            why = None
            try:
                why = batch_failure_reason(provider, provider_batch_id, api_key)
            except Exception:  # noqa: BLE001 — never let this mask the failure
                logger.debug("failure-reason lookup raised", exc_info=True)
            logger.error(
                "glossary batch FAILED at provider: epub_id=%s stage=%s "
                "provider=%s batch=%s reason=%s",
                epub_id, stage, provider, provider_batch_id, why or "(none given)",
            )
            await runner.set_glossary_batch_state(
                epub_id, status="failed",
                last_provider_status=new_status, failed_at=now,
                last_check_error=why or "",
            )
            if job_id:
                text = f"{provider} glossary batch reported failure"
                if why:
                    text = f"{text}: {why}"
                # A different KEY when there is a reason, rather than one
                # string with an empty slot in it: `resolveError` renders the
                # key, and a sentence built around "{{reason}}" reads as a
                # stutter on every failure the provider declined to explain.
                await runner.set_state(
                    job_id, status="failed",
                    **_err(text,
                           "error.glossaryBatchReportedFailure.withReason" if why
                           else "error.glossaryBatchReportedFailure",
                           provider=provider, reason=why or ""),
                )
            failed_count += 1
            continue

        # Completed or expired. Expired is NOT a failure: the provider timed the
        # batch out but the requests that did finish are retrievable and already
        # billed, so it goes to the collector like any completion and the
        # collector decides whether what came back is enough. Discarding paid
        # results is the one outcome that is always wrong.
        if new_status == STATUS_EXPIRED:
            logger.warning(
                "poll_glossary_batches: %s batch %s expired at provider "
                "(stage=%s, epub_id=%s) — collecting partial results rather "
                "than discarding them",
                provider, provider_batch_id, stage, epub_id,
            )
        await runner.set_glossary_batch_state(
            epub_id, status="ready_to_collect",
            last_provider_status=new_status, completed_at=now,
        )
        submitted_at_ts = float(meta.get("submitted_at") or 0)
        if submitted_at_ts:
            logger.info(
                "glossary_batch_duration_seconds=%.1f provider=%s stage=%s "
                "requests=%s epub_id=%s provider_batch_id=%s",
                now - submitted_at_ts, provider, stage,
                meta.get("request_count", "?"), epub_id, provider_batch_id,
            )
        if job_id:
            await runner.set_state(job_id, phase="glossary_batch_completed",
                                   last_provider_status=new_status)
        completed_count += 1

        # Hand off to the collector, and DO NOT await it. Fetching results,
        # parsing them and writing a glossary can take seconds; the poll tick
        # serves every other book too, and blocking it behind one book's write
        # would delay every other chain's provider check. Same reason the
        # translate poller spawns its finalize rather than awaiting it.
        #
        # Losing the task to a sidecar shutdown is survivable by construction:
        # the row is still `ready_to_collect`, the results are still at the
        # provider, and the startup sweep dispatches it again.
        _spawn_finalize_task(
            _collect_glossary_batch_safe(runner, epub_id),
            name=f"collect_glossary_{epub_id}",
        )

    if checked_count:
        logger.info(
            "Glossary batch poll cycle: checked %d, %d ready, %d failed, "
            "%d errors",
            checked_count, completed_count, failed_count, error_count,
        )

    return {"checked": checked_count, "completed": completed_count,
            "failed": failed_count}


async def _collect_glossary_batch_safe(runner: "JobRunner", epub_id: str) -> None:
    """`collect_glossary_batch` with a net under it.

    Spawned as a bare task, so an escaping exception would be swallowed by
    asyncio and leave the row at `ready_to_collect` forever with nothing in the
    log to say why. Failing the row loudly is worse than nothing only if the
    results are recoverable — and they are: `failed` here still carries the
    provider_batch_id, so a re-collect is a fetch away.

    **The JOB is failed too, and that half was missing.** Failing only the batch
    row writes the truth where nobody is looking: the job row stays `running` /
    `glossary_batch_polling`, so the screen sits on the current station forever
    while the chain is already dead. A real user watched "Names & terms" spin
    for two hours on a `book_paths(int)` crash (see `_maybe_decode` in
    job_runner.py) and restarted the app twice, because the app never said the
    word "failed" anywhere they could see it. A net that catches an exception
    and then hides it is not a net.

    `error.glossaryBatchStageFailed` rather than a new string: its text already
    says the chain stopped at a step and that what earlier stages produced is
    saved, which is exactly true here — every collected stage wrote to disk
    before this one raised.
    """
    try:
        await collect_glossary_batch(runner, epub_id)
    except Exception as exc:
        logger.exception("collect_glossary_batch raised for %s: %s", epub_id, exc)
        # Read the row BEFORE failing it: the job_id lives there, and this is
        # the only handle from a task spawned with the epub_id alone.
        job_id = None
        try:
            job_id = (await runner.get_glossary_batch_state(epub_id) or {}).get(
                "job_id")
        except Exception:
            logger.exception("could not read the glossary row for %s while "
                             "handling a collect failure", epub_id)
        try:
            await runner.set_glossary_batch_state(
                epub_id, status="failed", last_check_error=str(exc),
                failed_at=time.time(),
            )
        except Exception:
            logger.exception("could not even record the collect failure for %s",
                             epub_id)
        if job_id:
            # Separate try: the row write failing must not cost the user the
            # only surface that tells them the run is over.
            try:
                await runner.set_state(
                    job_id, status="failed",
                    **_err(str(exc), "error.glossaryBatchStageFailed",
                           error=str(exc)),
                )
            except Exception:
                logger.exception("could not fail job %s after a collect "
                                 "failure for %s", job_id, epub_id)


async def collect_glossary_batch(runner: "JobRunner", epub_id: str) -> dict:
    """Pull a finished stage's results and apply them.

    The chain driver's single step. Reads the `ready_to_collect` row, fetches
    what the provider produced, hands it to the handler for that stage, and then
    either advances the chain or ends it.

    Only `pass1b` has a handler today; an unknown stage is left alone with a
    warning rather than guessed at, because the wrong handler would write the
    wrong fields into a real glossary. That mirrors the translate poller's
    treatment of an unknown `kind`, and for the same reason.

    Returns a small summary for the caller's log and for tests.
    """
    from app.batch_schema import fetch_schema_batch

    meta = await runner.get_glossary_batch_state(epub_id)
    if not meta:
        logger.warning("collect: no glossary batch row for %s", epub_id)
        return {"collected": False, "reason": "no_row"}
    if meta.get("status") != "ready_to_collect":
        # Not an error: the poller spawns a collect AND the startup sweep
        # dispatches one, so the same row can legitimately be offered twice.
        # Whichever gets there first moves the status; the loser returns here.
        logger.info("collect: %s is %r, not ready_to_collect — nothing to do",
                    epub_id, meta.get("status"))
        return {"collected": False, "reason": "not_ready"}

    stage = meta.get("stage")
    job_id = meta.get("job_id")
    provider = meta.get("provider")
    provider_batch_id = meta.get("provider_batch_id")
    if not provider or not provider_batch_id:
        await runner.set_glossary_batch_state(
            epub_id, status="failed", failed_at=time.time(),
            last_check_error="row reached ready_to_collect with no batch id")
        return {"collected": False, "reason": "no_batch_id"}

    api_key = get_api_key(provider)
    if not api_key:
        # Same reasoning as the poller's: the results are sitting at the
        # provider, paid for, and a key can come back. Leave the row collectable
        # rather than failing it — `ready_to_collect` is in the active scan, so
        # the next startup sweep picks it up.
        logger.warning(
            "collect: no API key for %s — leaving %s collectable", provider,
            epub_id)
        return {"collected": False, "reason": "no_api_key"}

    fetched = await asyncio.to_thread(
        fetch_schema_batch, provider, provider_batch_id, api_key)
    logger.info(
        "collect: %s stage=%s — %d ok, %d failed, %d truncated, %d refused",
        epub_id, stage, fetched.ok_count, len(fetched.failed_custom_ids),
        len(fetched.truncated_custom_ids), len(fetched.refused_custom_ids),
    )

    # The receipt, before anything is applied — see `_record_stage_spend`. It
    # runs even for a stage this collector will refuse to apply: an unknown
    # stage is one whose answers we will not write, not one the provider
    # declined to bill for.
    chain_usage = await _record_stage_spend(
        runner, epub_id=epub_id, meta=meta, stage=stage or "?", fetched=fetched)

    applier = _STAGE_APPLIERS.get(stage)
    if applier is None:
        logger.warning(
            "collect: unknown stage=%r for %s — leaving the row intact rather "
            "than guessing which fields it writes", stage, epub_id)
        return {"collected": False, "reason": "unknown_stage"}
    applied = await applier(runner, epub_id, meta, fetched)

    # Is another submission owed? The plan is decided once, at submit time, and
    # carried on the row — so this is a lookup rather than a re-derivation. A
    # chain that recomputed "what should run next" from the glossary's current
    # contents would answer differently after each stage wrote into it, which is
    # how a chain loops or skips.
    following = _next_stage(meta)
    if following is not None and job_id and await runner.is_cancelled(job_id):
        # The user cancelled while this stage was in flight. Collecting it was
        # right — those results are paid for and are now on disk — but SUBMITTING
        # the next one would bill them for work they just asked to stop, which is
        # the one thing a Cancel button must not do.
        #
        # The poller has its own cancel check, and it is not enough on its own:
        # it fires on a tick up to five minutes away, while a collect is spawned
        # the moment a batch completes and the startup sweep dispatches one with
        # no tick involved at all. The gap between "cancelled" and "the poller
        # noticed" is exactly where a paid submission fits.
        logger.info(
            "collect: %s stage=%s collected, but the job was cancelled — not "
            "submitting %s. What earlier stages wrote stays on disk.",
            epub_id, stage, following,
        )
        await runner.set_glossary_batch_state(epub_id, status="cancelled")
        return {"collected": True, "applied": applied, "stage": stage,
                "cancelled_before": following,
                "usage_records": fetched.usage_records}
    while following is not None:
        logger.info("collect: %s stage=%s done → submitting %s",
                    epub_id, stage, following)
        try:
            await _submit_stage(runner, epub_id=epub_id, meta=meta,
                                stage=following)
        except GlossaryStageEmpty as exc:
            # This stage has nothing to send, which is not a reason to fail a
            # paid chain: realtime skips exactly these and carries on. Step over
            # it and try the one after — and when every remaining stage is
            # empty, fall out of the loop into the chain's own completion below,
            # so the book ends with the glossary it actually earned.
            logger.info(
                "collect: %s has nothing to send for %s (%s) — skipping that "
                "stage", epub_id, following, exc)
            meta = {**meta, "stage": following}
            following = _next_stage(meta)
            continue
        except GlossaryBatchUnavailable as exc:
            # The chain cannot continue, but what earlier stages wrote is on
            # disk and paid for. Failing the row keeps that; clearing it would
            # read as "finished" for a glossary missing half its passes.
            logger.warning(
                "collect: %s could not submit %s (%s) — the chain stops here "
                "with what earlier stages already wrote", epub_id, following,
                exc)
            await runner.set_glossary_batch_state(
                epub_id, status="failed", failed_at=time.time(),
                last_check_error=str(exc))
            if job_id:
                # The cost goes on the FAILED row too. Every stage that landed
                # was billed, and a job that stops halfway is exactly when a
                # user goes looking for what it spent.
                stopped_cost = _chain_cost_usd(chain_usage)
                await runner.set_state(
                    job_id, status="failed",
                    **_err(str(exc), "error.glossaryBatchStageFailed",
                          error=str(exc)),
                    **({"cost_usd": stopped_cost}
                       if stopped_cost is not None else {}))
            return {"collected": True, "applied": applied, "stage": stage,
                    "chain_stopped": following,
                    "usage_records": fetched.usage_records}
        return {"collected": True, "applied": applied, "stage": stage,
                "next_stage": following,
                "usage_records": fetched.usage_records}

    # Nothing left. The row is cleared only now — while a chain has stages to
    # go, the row is what remembers where it is.
    await runner.clear_glossary_batch_state(epub_id)
    if job_id:
        # What the whole chain cost, summed across its stages. The realtime
        # glossary job writes this column from its own aggregator (D-288); a
        # batched one has no such aggregator to read — each stage was collected
        # in a different task — so the row carried the running total instead.
        # Omitted rather than zeroed when a bucket is unpriced: a NULL column
        # reads as "no figure", a 0.0 reads as "free".
        chain_cost = _chain_cost_usd(chain_usage)
        await runner.set_state(
            job_id, status="complete", phase="done",
            phase_label=("Glossary ready" if applied
                         else "No voice profile extracted"),
            epub_id=epub_id, glossary_generated=applied,
            finished_at=time.time(),
            **({"cost_usd": chain_cost} if chain_cost is not None else {}),
        )
    return {"collected": True, "applied": applied, "stage": stage,
            "usage_records": fetched.usage_records}


async def _apply_pass1b(runner: "JobRunner", epub_id: str, meta: dict,
                        fetched) -> bool:
    """Write Pass 1b's answer into the book's glossary. True iff one was written.

    DEGRADES rather than fails, which is the realtime path's own behaviour:
    `_upgrade_glossary_voice_style` returns False on any failure and leaves the
    existing glossary untouched, and the caller reports a voice-degraded run.
    A batch that instead failed the job would be harsher than realtime for the
    same provider trouble — and on the upgrade path it would report a book as
    broken when it still has the perfectly good glossary it started with.

    The merge is `merge_style_into_glossary`, the same function the realtime
    upgrade calls. Not a second implementation: two paths writing the same four
    fields by hand is how they start disagreeing.
    """
    from app.glossary import (
        PASS1B_CUSTOM_ID,
        Glossary,
        empty_glossary_base,
        merge_style_into_glossary,
        parse_style_batch_payload,
    )
    from app.storage import book_paths, existing_valid_glossary, write_text_atomic

    payload = fetched.payload_by_custom_id.get(PASS1B_CUSTOM_ID)
    if payload is None:
        logger.warning(
            "collect: Pass 1b for %s returned nothing usable "
            "(failed=%s truncated=%s refused=%s) — the book keeps whatever "
            "glossary it already had",
            epub_id, fetched.failed_custom_ids, fetched.truncated_custom_ids,
            fetched.refused_custom_ids,
        )
        return False

    try:
        style = parse_style_batch_payload(payload)
    except Exception as exc:
        # The realtime path answers this with a self-correction retry and then a
        # permissive schema — neither of which exists inside a batch, since each
        # is a new request built from the previous answer. Degrading here leaves
        # the decision (re-submit as a new stage, or fall back to realtime) to
        # the driver, which is where it can be made with the whole chain in view.
        logger.warning(
            "collect: Pass 1b payload for %s did not satisfy StyleAnalysis "
            "(%s) — no voice profile written", epub_id, exc)
        return False

    paths = book_paths(epub_id)
    # A voice-only run has no glossary on disk, and `Glossary` REQUIRES names
    # and terms — so `or {}` would merge into a dict that fails validation and
    # be thrown away as invalid, silently, on the configuration D-303 made the
    # common one. Same base the realtime voice-only path uses, from the same
    # function rather than a second literal.
    #
    # `name_policy` comes off the row because it is user-set and reaches every
    # name in the book (D-249). The submitter is what has to put it there; until
    # it does, this is None, which is the same as "auto" and is what the base
    # already defaulted to.
    existing = existing_valid_glossary(paths)
    if existing is None:
        existing = empty_glossary_base(meta.get("name_policy"))
    upgraded = merge_style_into_glossary(existing, style,
                                         _stage_model(meta, "pass1b"))
    try:
        Glossary.model_validate(upgraded)
    except Exception as exc:
        logger.warning(
            "collect: merging Pass 1b into %s produced an invalid glossary "
            "(%s) — keeping the existing one", epub_id, exc)
        return False

    write_text_atomic(
        paths.glossary,
        json.dumps(upgraded, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "collect: Pass 1b written for %s — %d character voice(s), %d style "
        "example(s), %d cultural note(s) (%s)",
        epub_id, len(upgraded.get("character_voices") or []),
        len(upgraded.get("style_examples") or []),
        len(upgraded.get("cultural_notes") or []),
        "merged into an existing glossary" if (existing.get("names")
                                               or existing.get("terms"))
        else "voice-only glossary, no names or terms",
    )
    return True


async def _apply_pass1a(runner: "JobRunner", epub_id: str, meta: dict,
                        fetched) -> bool:
    """Write Pass 1a's names, terms and idioms. True iff a glossary was written.

    ONE path for both shapes — a book with no glossary and a book that has one —
    because the difference is an empty base, not a different merge. Branching
    would have been a second implementation of "fold Pass 1a into a glossary",
    and the shipped one already carries two rules that are easy to lose:

      * `merge_pass1a_preserving_authored` lets an entry a PERSON typed win its
        key. D-298 built those marks; the path that ignored them deleted a
        hand-written list and billed for the deletion.
      * the merge is applied only to the fields that RAN. It returns all four
        regardless, so assigning them wholesale writes an empty list over
        extraction output the book already paid for — D-318 measured 3 terms in,
        0 out, on a run legitimately narrowed to names.

    DEGRADES rather than fails, like every other applier here: an unusable
    answer leaves the book with whatever glossary it already had. Realtime's
    equivalent is `build_glossary_fast` raising into a caller that continues with
    an empty FastGlossary so Pass 1b can still run.

    WHAT THIS STAGE IS NOT. Realtime's Pass 1a is `build_glossary_fast`, which is
    this call PLUS the candidate pass, the term pass and both top-ups, and then
    `drop_inert_name_renderings` over the finished result. Only the term pass
    exists as a stage. Until the other three do, a plan containing `pass1a` would
    produce a thinner glossary than the same run in realtime — which is why
    `plan_for` does not build one yet, and why that gate is the last thing to
    move rather than the first.
    """
    from app.glossary import (
        _PASS1A_FIELDS,
        Glossary,
        PASS1A_CUSTOM_ID,
        empty_glossary_base,
        log_pass1a_field_coverage,
        merge_pass1a_preserving_authored,
        parse_fast_batch_payload,
        pass1a_provenance,
        surviving_authored_marks,
    )
    from app.storage import book_paths, existing_valid_glossary, write_text_atomic

    payload = fetched.payload_by_custom_id.get(PASS1A_CUSTOM_ID)
    if payload is None:
        logger.warning(
            "collect: Pass 1a for %s returned nothing usable "
            "(failed=%s truncated=%s refused=%s) — the book keeps whatever "
            "glossary it already had",
            epub_id, fetched.failed_custom_ids, fetched.truncated_custom_ids,
            fetched.refused_custom_ids,
        )
        return False

    try:
        fast = parse_fast_batch_payload(payload)
    except Exception as exc:
        # Realtime answers this with a validation retry, which is a new request
        # built from the previous answer and therefore impossible inside a
        # batch. Degrading leaves the decision — re-submit as a stage, or fall
        # back to realtime — to the driver, which can see the whole chain.
        logger.warning(
            "collect: Pass 1a payload for %s did not satisfy FastGlossary (%s) "
            "— no names or terms written", epub_id, exc)
        return False

    paths = book_paths(epub_id)
    model = _stage_model(meta, "pass1a")
    wanted, asks_names, asks_terms, asks_idioms = _pass1a_shape(meta)
    # The same check the realtime path runs, from the same owner. Two copies of
    # "did this pass answer what it was asked" is how the two paths would start
    # disagreeing about whether a run was healthy — and this defect was found by
    # the batch path reproducing realtime exactly, so the two must keep saying
    # the same thing about the same answer.
    empty_fields = log_pass1a_field_coverage(
        f"batch:{epub_id}", fast,
        asked_names=asks_names, asked_terms=asks_terms,
        asked_idioms=asks_idioms,
    )
    # Did this pass return NOTHING it was asked for? Not "is some field empty" —
    # the whole answer, across every field the request named. The distinction is
    # the whole of F2 and it is not a nicety:
    #
    #   * Per-field is D-283's empty-list probe, measured and rejected twice
    #     (see `glossary_work_owed` and `build_glossary_with_model`): an
    #     extraction that legitimately finds no proper nouns is indistinguishable
    #     from one that never ran, so every such book would re-extract, and
    #     re-bill, on every job for ever.
    #   * All-of-them is the collapse signature. A real extraction that finds no
    #     names still comes back with terms or idioms. Four empty lists is not a
    #     book without names; it is an answer that did not arrive.
    #
    # `asked` inside the coverage check omits `name_renderings`, so this reads
    # only the three fields it speaks for — which is right: a Latin target
    # legitimately yields no name forms, and that must not look like a collapse.
    collapsed = bool(empty_fields) and len(empty_fields) == len(
        [f for f in ("names", "terms", "idiomatic_phrases") if f in wanted])

    # The base a first stage writes onto. `Glossary` REQUIRES names and terms, so
    # `or {}` would validate-fail and be discarded silently; the same function
    # the voice-only path uses, rather than a second literal of the same dict.
    existing = existing_valid_glossary(paths)
    if existing is None:
        existing = empty_glossary_base(meta.get("name_policy"))

    upgraded = dict(existing)
    merged = merge_pass1a_preserving_authored(existing, fast.model_dump(
        by_alias=True))
    upgraded.update({f: v for f, v in merged.items() if f in wanted})
    upgraded["user_authored"] = surviving_authored_marks(existing, upgraded)
    # `collect_fields` is read by a later Continue to decide what this book was
    # asked for, so it has to survive the stage that acted on it.
    if meta.get("collect_fields"):
        upgraded["collect_fields"] = list(meta["collect_fields"])
    extracted_by = dict(existing.get("extracted_by") or {})
    # Stamped for what this pass PRODUCED, not for what Pass 1a can produce in
    # general (D-318): a stamp claiming a field the request never asked for makes
    # the idempotency rule read "already done" and freezes the book out of ever
    # extracting it.
    #
    # A COLLAPSED answer is stamped for nothing at all, and that is what makes
    # the failure recoverable rather than permanent. `glossary_work_owed` reads
    # provenance and only provenance, so a stamp over four empty lists tells
    # every later run "Pass 1a is done here" — a Continue then declines to
    # re-extract and the book keeps its empty glossary for ever. Measured on the
    # run that found this: `glossary_work_owed(...) → (False, False)` on a book
    # whose extraction had been thrown away minutes earlier.
    #
    # Withholding the stamp puts the book back in `nothing_recorded`, which is
    # owed — the state a book that never ran Pass 1a is already in, and one the
    # chain and the realtime path both know how to serve.
    if collapsed:
        logger.warning(
            "collect: Pass 1a for %s returned nothing it was asked for — not "
            "stamping provenance, so a later run still owes this book an "
            "extraction rather than reading it as already done",
            epub_id,
        )
    else:
        extracted_by.update(pass1a_provenance(
            model, produced=[f for f, _ in _PASS1A_FIELDS if f in wanted]))
    upgraded["extracted_by"] = extracted_by

    try:
        Glossary.model_validate(upgraded)
    except Exception as exc:
        logger.warning(
            "collect: merging Pass 1a into %s produced an invalid glossary "
            "(%s) — keeping the existing one", epub_id, exc)
        return False

    write_text_atomic(
        paths.glossary,
        json.dumps(upgraded, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "collect: Pass 1a written for %s — %d name(s), %d term(s), %d idiom(s), "
        "%d name form(s), fields=%s",
        epub_id, len(upgraded.get("names") or []),
        len(upgraded.get("terms") or []),
        len(upgraded.get("idiomatic_phrases") or []),
        len(upgraded.get("name_renderings") or []), sorted(wanted),
    )
    return True


async def _apply_topups(runner: "JobRunner", epub_id: str, meta: dict,
                        fetched) -> bool:
    """Fill in the answered forms, then run the pass that ends the extraction.

    Two answers absorbed independently: one half can come back unusable without
    costing the other, which matters because they are separate requests inside
    one batch and the provider fails them individually.

    `drop_inert_name_renderings` runs HERE and nowhere else in the chain, and
    that placement is inherited rather than chosen. In realtime it is the last
    thing `build_glossary_fast` does, after the top-up, because the top-up can
    add entries of its own — and on a Latin target it removes nearly all of what
    Pass 1a and the candidate pass produced (117 of 118 on the run that prompted
    it). A chain that skipped it would ship a glossary full of instructions to
    render a name as itself, which is precisely the partially-obeyed instruction
    D-255 measured as WORSE than no instruction.

    Which makes this the extraction's last stage, and the reason it may not be
    reordered: anything after it would add renderings the drop never sees.
    """
    from app.glossary import (
        NAME_TOPUP_CUSTOM_ID,
        TERM_TOPUP_CUSTOM_ID,
        Glossary,
        _NameRenderingTopUp,
        _TermFormTopUp,
        absorb_name_form_topup,
        absorb_term_form_topup,
        drop_inert_name_renderings,
        strip_entry_annotations,
        validate_batch_payload,
    )
    from app.storage import write_text_atomic

    names_plan, terms_plan, projection = _topup_plans(epub_id, meta)
    paths, stored, _ = _glossary_on_disk(epub_id)
    if not stored:
        logger.warning(
            "collect: no glossary on disk to fill %s's forms into", epub_id)
        return False

    target = _meta_target_language(meta, epub_id)
    added = 0
    for plan, custom_id, model_cls, absorb in (
        (names_plan, NAME_TOPUP_CUSTOM_ID, _NameRenderingTopUp,
         lambda p, o: absorb_name_form_topup(p, o, projection, target)),
        (terms_plan, TERM_TOPUP_CUSTOM_ID, _TermFormTopUp,
         lambda p, o: absorb_term_form_topup(p, o, projection)),
    ):
        if plan is None:
            continue
        payload = fetched.payload_by_custom_id.get(custom_id)
        if payload is None:
            logger.warning(
                "collect: %s for %s returned nothing usable — the other half "
                "of the top-up is unaffected", custom_id, epub_id)
            continue
        try:
            added += absorb(plan, validate_batch_payload(
                payload, model_cls, caller=f"batch:{custom_id}"))
        except Exception as exc:
            logger.warning(
                "collect: %s for %s did not satisfy its schema (%s) — "
                "continuing", custom_id, epub_id, exc)

    # Unconditional, exactly as in realtime, and for the same two reasons: both
    # close the extraction rather than belonging to the top-up, and a stage whose
    # requests all failed still has the earlier stages' output to clean.
    #
    # `plan_for` omits this stage entirely when neither top-up runs, which looks
    # like a hole and is not: both top-ups are off only for an idioms-only
    # selection, and an idioms-only glossary has no `terms` and no `names` for
    # either of these two to act on. The Pass 1a stage's own call covers that
    # shape for the fields it does produce.
    stripped = strip_entry_annotations(projection)
    if stripped:
        logger.info(
            "collect: removed an editorial note from %s in %s's glossary",
            ", ".join(f"{k} ×{v}" for k, v in sorted(stripped.items())), epub_id)
    dropped = drop_inert_name_renderings(projection, target)
    if not added and not dropped and not stripped:
        logger.info("collect: top-up for %s changed nothing", epub_id)
        return False

    upgraded = dict(stored)
    # `names` too, which this stage did not write before. It could not matter
    # while the only thing happening here was `drop_inert_name_renderings`, which
    # touches `name_renderings` alone — but this stage is the extraction's last,
    # so a change it makes to `names` has nowhere else to be persisted.
    upgraded["names"] = list(projection.names or [])
    upgraded["terms"] = [t.model_dump(by_alias=True) for t in projection.terms]
    upgraded["name_renderings"] = [
        r.model_dump(by_alias=True) for r in (projection.name_renderings or [])]

    try:
        Glossary.model_validate(upgraded)
    except Exception as exc:
        logger.warning(
            "collect: merging the top-up into %s produced an invalid glossary "
            "(%s) — keeping the existing one", epub_id, exc)
        return False

    write_text_atomic(
        paths.glossary,
        json.dumps(upgraded, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "collect: top-up written for %s — +%d form(s), %d inert rendering(s) "
        "dropped", epub_id, added, dropped or 0)
    return True


async def _apply_candidates(runner: "JobRunner", epub_id: str, meta: dict,
                            fetched) -> bool:
    """Merge the classifier's answer into the glossary. True iff it wrote.

    Writes `names` and `terms` only — the two lists `absorb_candidate_pass`
    touches. Not the whole FastGlossary: the object this rebuilds from disk is a
    projection of four fields, so writing it back wholesale would drop everything
    outside them (voice, formality, the user's `name_policy`) on a glossary that
    already had them.

    The provenance stamp is `names` and `terms` — this pass genuinely produces
    both — but only for the fields the run asked for. A classifier that adds a
    name to a book whose selection says terms-only would leave the marker and the
    contents disagreeing, which is the shape D-316 built the selection to
    prevent; `build_glossary_fast` refuses the same case by gating this pass on
    `asks_names`.
    """
    from app.glossary import Glossary, pass1a_provenance, validate_batch_payload
    from app.glossary_candidates import (
        CANDIDATES_CUSTOM_ID,
        CandidateClassification,
    )
    from app.storage import book_paths, existing_valid_glossary, write_text_atomic

    plan, glossary = _candidates_plan(epub_id, meta)
    if plan is None:
        logger.info("collect: nothing left for %s's candidate pass to merge",
                    epub_id)
        return False

    payload = fetched.payload_by_custom_id.get(CANDIDATES_CUSTOM_ID)
    if payload is None:
        logger.warning(
            "collect: candidate pass for %s returned nothing usable "
            "(failed=%s truncated=%s refused=%s) — the book keeps the glossary "
            "it has", epub_id, fetched.failed_custom_ids,
            fetched.truncated_custom_ids, fetched.refused_custom_ids)
        return False

    try:
        result = validate_batch_payload(payload, CandidateClassification,
                                        caller=f"batch:{epub_id}:candidates")
    except Exception as exc:
        logger.warning(
            "collect: candidate payload for %s did not satisfy the schema (%s) "
            "— nothing merged", epub_id, exc)
        return False

    added = _absorb_candidates(plan, result, glossary)
    if not added:
        return False

    paths = book_paths(epub_id)
    existing = existing_valid_glossary(paths)
    if existing is None:
        logger.warning(
            "collect: no glossary on disk to merge %s's candidates into",
            epub_id)
        return False

    wanted, _n, _t, _i = _pass1a_shape(meta)
    upgraded = dict(existing)
    upgraded["names"] = list(glossary.names or [])
    upgraded["terms"] = [t.model_dump(by_alias=True) for t in glossary.terms]
    extracted_by = dict(existing.get("extracted_by") or {})
    extracted_by.update(pass1a_provenance(
        _stage_model(meta, "candidates"),
        produced=[f for f in ("names", "terms") if f in wanted]))
    upgraded["extracted_by"] = extracted_by

    try:
        Glossary.model_validate(upgraded)
    except Exception as exc:
        logger.warning(
            "collect: merging the candidate pass into %s produced an invalid "
            "glossary (%s) — keeping the existing one", epub_id, exc)
        return False

    write_text_atomic(
        paths.glossary,
        json.dumps(upgraded, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("collect: candidate pass written for %s — +%d entr(ies)",
                epub_id, added)
    return True


def _absorb_candidates(plan, result, glossary) -> int:
    """`absorb_candidate_pass`, imported late.

    `glossary_candidates` pulls the extraction stack in through its own late
    imports; keeping this out of module scope keeps `glossary_batch` importable
    from the job runner without dragging it along.
    """
    from app.glossary_candidates import absorb_candidate_pass
    return absorb_candidate_pass(plan, result, glossary)


async def _apply_terms(runner: "JobRunner", epub_id: str, meta: dict,
                       fetched) -> bool:
    """Absorb the term pass's slices and write what they found. True iff written.

    IN SLICE ORDER, and that is the whole correctness argument. `blocked` grows
    as answers are absorbed, so a term found in slice 1 blocks a repeat in slice
    5 — sorting the batch's answers back into the order the realtime loop would
    have seen them is what makes the two paths produce the same glossary. Out of
    order, the same twelve answers give a different result.

    A missing slice is absorbed as nothing rather than aborting: the realtime
    loop already treats a failed slice that way ("a book whose extraction
    succeeded must never fail because this did"), and eleven slices' worth of
    terms is worth more than none.
    """
    from app.glossary import Glossary, pass1a_provenance, validate_batch_payload
    from app.storage import book_paths, existing_valid_glossary, write_text_atomic
    from app.term_pass import TermPassResults

    plan, glossary = _terms_plan(epub_id, meta)
    if plan is None:
        logger.warning("collect: no prose to absorb term results into for %s",
                       epub_id)
        return False

    expected = meta.get("stage_prompt_hash")
    actual = hashlib.sha256(
        plan.system_prompt.encode("utf-8")).hexdigest()[:16]
    if expected and expected != actual:
        # The glossary on disk changed while the batch was in flight — the
        # editor is the way that happens. The answers are still applied: the
        # rebuilt `blocked` is computed from the CURRENT file, which is what
        # stops a slice re-adding something the user just wrote by hand. Only
        # the dupes_* attribution drifts, and that is a log line.
        logger.warning(
            "collect: %s term-pass exclusion list changed while the batch was "
            "running (%s → %s) — applying the answers against the current "
            "glossary; the dupes_* counts below are attributed against the new "
            "list, not the one the model was sent", epub_id, expected, actual)

    results = TermPassResults(plan)
    missing = 0
    for index in range(1, len(plan.chunks) + 1):
        payload = fetched.payload_by_custom_id.get(TERMS_CUSTOM_ID.format(index))
        if payload is None:
            missing += 1
            continue
        try:
            results.absorb(validate_batch_payload(
                payload, _TermPassResultModel(),
                caller=f"batch:{epub_id}:terms[{index}]"))
        except Exception as exc:
            logger.warning(
                "collect: term slice %d/%d for %s did not satisfy the schema "
                "(%s) — continuing with the rest",
                index, len(plan.chunks), epub_id, exc)
            missing += 1
    if missing:
        logger.info(
            "collect: %d of %d term slices for %s came back unusable — the "
            "rest are applied", missing, len(plan.chunks), epub_id)

    added = results.finish(glossary)
    if not added and not results.promotions:
        logger.info("collect: term pass for %s found nothing new", epub_id)
        return False

    paths = book_paths(epub_id)
    existing = existing_valid_glossary(paths)
    if existing is None:
        logger.warning(
            "collect: no glossary on disk to merge %s's terms into", epub_id)
        return False

    # Three fields, not one. `_apply_promotions` moves a name OUT of `names`
    # and drops its `name_renderings` entry along with it (D-280: an entity
    # carrying two instructions that can disagree), so writing back only
    # `terms` would leave the promoted name in both places.
    upgraded = dict(existing)
    upgraded["terms"] = [t.model_dump(by_alias=True) for t in glossary.terms]
    upgraded["names"] = list(glossary.names or [])
    upgraded["name_renderings"] = [
        r.model_dump(by_alias=True) for r in (glossary.name_renderings or [])]
    extracted_by = dict(existing.get("extracted_by") or {})
    extracted_by.update(pass1a_provenance(_stage_model(meta, "terms"),
                                          produced=["terms"]))
    upgraded["extracted_by"] = extracted_by

    try:
        Glossary.model_validate(upgraded)
    except Exception as exc:
        logger.warning(
            "collect: merging the term pass into %s produced an invalid "
            "glossary (%s) — keeping the existing one", epub_id, exc)
        return False

    write_text_atomic(
        paths.glossary,
        json.dumps(upgraded, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "collect: term pass written for %s — +%d term(s), %d name(s) routed",
        epub_id, added, len(results.promotions))
    return True


def _TermPassResultModel():
    """The term pass's response model, imported late.

    `term_pass` imports from `glossary`, which imports plenty; keeping this out
    of module scope keeps `glossary_batch` importable from the job runner
    without dragging the extraction stack in.
    """
    from app.term_pass import _TermPassResult
    return _TermPassResult


# stage name → the coroutine that turns its answers into a written glossary.
# The mirror of `_STAGE_BUILDERS`; a stage needs an entry in both, and
# `test_every_planned_stage_has_a_builder_and_a_label` is what stops one landing
# in a plan with only half of the pair.
_STAGE_APPLIERS = {
    "pass1a": lambda r, e, m, f: _apply_pass1a(r, e, m, f),
    "candidates": lambda r, e, m, f: _apply_candidates(r, e, m, f),
    "terms": lambda r, e, m, f: _apply_terms(r, e, m, f),
    "topups": lambda r, e, m, f: _apply_topups(r, e, m, f),
    "pass1b": lambda r, e, m, f: _apply_pass1b(r, e, m, f),
}


# ── What a stage cost, and where that number has to land ─────────────────────
#
# A glossary pass reaches the book's visible cost through exactly ONE channel: a
# calibration record with a glossary `job_kind`, which `_glossary_calibration_
# totals` sums and `_attach_glossary_stats` folds into the translate's total
# (D-288 for why the channel exists, D-310 for why it is a sum). The realtime
# path emits one; the batch path emitted none, so a batched glossary was paid for
# and read as FREE everywhere the app shows money. That is the one direction a
# cost display must never be wrong in.
#
# ONE RECORD PER STAGE, keyed by the stage, and the key is the whole filing
# decision. `emit_calibration_record` names the file after the job_id, so a chain
# emitting under the bare job_id would have each stage silently OVERWRITE the
# last — D-310's defect reintroduced on the writing side, where summing on the
# read cannot save it. Keying by stage also makes a re-collect idempotent (the
# same stage rewrites its own file rather than adding a second, which matters
# because the poller AND the startup sweep can both offer the same row), and it
# leaves the receipts for the stages that DID land when a chain stops halfway.
#
# The pass a stage is filed under is not one-to-one, and that is faithful rather
# than lossy: `per_pass_usage` has five fixed keys, and in realtime the candidate
# pass, the term pass and both top-ups all run INSIDE `build_glossary_fast`
# (app/glossary.py) — inside Pass 1a's phase boundary, against the same snapshot
# diff. Filing them anywhere else would make the batch corpus disagree with the
# realtime corpus about what a "pass1a" cell contains.
_STAGE_PASS_KEY: dict[str, str] = {
    "pass1a": "pass1a",
    "candidates": "pass1a",
    "terms": "pass1a",
    "topups": "pass1a",
    "pass1b": "pass1b",
}


def _chain_cost_usd(usage: dict) -> "float | None":
    """What this chain has spent so far, or None when it cannot be priced.

    None rather than 0.0, and the caller omits the column entirely rather than
    writing the zero: a NULL reads as "no figure", a 0.0 reads as "free" (D-230).
    Same policy as `_running_cost_usd`, which the realtime glossary job uses for
    the same column.
    """
    if not usage:
        return None
    from app.pricing import compute_cost_usd, has_unpriced_usage

    if has_unpriced_usage(usage):
        return None
    try:
        return compute_cost_usd(usage)
    except Exception:
        logger.exception("could not price a glossary chain's usage")
        return None


async def _record_stage_spend(
    runner: "JobRunner", *, epub_id: str, meta: dict, stage: str, fetched,
) -> dict:
    """Write one collected stage's receipt. Returns the chain's usage so far.

    Two writes, because two surfaces read two different things: the calibration
    record is what a later translate folds into the book's total, and the running
    `chain_usage` on the row is what gives the glossary JOB its own `cost_usd`
    when the chain ends. The row is the only place that total can live — each
    stage is collected in its own task, minutes or hours apart, so an in-process
    accumulator would not survive to the end of the chain, let alone a restart.

    Called BEFORE the applier, and that ordering is load-bearing in two ways
    that both end with a paid stage leaving no receipt. A stage with no applier
    returns early — the collector declines to WRITE its answers, which is not
    the provider declining to bill for them. And an applier that raises is
    caught by `_collect_glossary_batch_safe`, which fails the row and unwinds
    everything after it. Both are exactly when a user goes looking for where the
    money went.
    """
    from app.storage import book_paths
    from app.usage_aggregator import (
        UsageAggregator,
        _aggregator,
        merge_usage_snapshots,
        record_batch_usage,
        set_current_aggregator,
    )

    chain_usage = dict(meta.get("chain_usage") or {})
    records = list(getattr(fetched, "usage_records", None) or [])
    if not records:
        # Nothing came back to price, so there is no honest figure to write. A
        # record here would say "this pass ran and cost nothing" — the falsehood
        # D-230 took out of the cost columns — on precisely the stage whose
        # requests all failed and which the user is most likely to re-run.
        logger.info(
            "collect: %s stage=%s reported no usage — no calibration record "
            "written (a $0.00 one would read as free rather than unknown)",
            epub_id, stage,
        )
        return chain_usage

    agg = UsageAggregator()
    token = set_current_aggregator(agg)
    try:
        for rec in records:
            # The model off the RECORD, not off the row: the row carries one
            # model and a batch may not. `record_batch_usage` is what routes
            # these into the bucket's `*_batch` fields, which is what earns the
            # batch discount in `compute_cost_usd` — the whole reason the user
            # chose the queue.
            record_batch_usage(
                rec.get("model") or _stage_model(meta, stage) or "unknown",
                rec.get("usage") or {},
            )
        snapshot = agg.snapshot()
        await _emit_single_pass_calibration(
            paths=book_paths(epub_id),
            job_id=f"{meta.get('job_id') or 'glossary'}-{stage}",
            job_kind="glossary",
            pass_key=_STAGE_PASS_KEY.get(stage, "pass1a"),
            target_language=meta.get("target_language") or "",
            mode="batch",
            model=_stage_model(meta, stage),
            chapters_dir=None,
            run_stats=None,
            # The stage's own submit time, so `wall_clock_seconds` measures the
            # queue wait for THIS submission rather than the age of the chain.
            submitted_at=meta.get("submitted_at"),
        )
    finally:
        # The binding must not outlive this call. `set_current_aggregator` binds
        # a ContextVar and a coroutine shares its caller's context, so without
        # this reset the rest of the collect — including the next stage's submit
        # — would run under an aggregator holding this stage's tokens. D-309 is
        # the receipt for what a stray aggregator costs: a snapshot diff taken
        # around a paid pass came out as zero, because the tokens were already
        # in the before-snapshot.
        _aggregator.reset(token)

    merged = merge_usage_snapshots(chain_usage, snapshot)
    # The priced total rides along with the raw usage, because the surface that
    # wants it cannot compute it. `compute_cost_usd` needs the model registry and
    # the batch-discount rules, both of which live in Python; the progress screen
    # reads this row from Rust. Writing the number here is what lets the wait show
    # what it has cost so far instead of only what it cost at the end.
    #
    # Written on every stage INCLUDING when it is None, rather than omitted: a
    # stage whose usage cannot be priced makes the whole chain unpriced, and a
    # key left behind from the previous stage would keep showing a total that is
    # no longer the answer. None means "no figure" (D-230), and the reader shows
    # nothing rather than a zero.
    chain_total = _chain_cost_usd(merged)
    await runner.set_glossary_batch_state(
        epub_id, chain_usage=merged, chain_cost_usd=chain_total)
    stage_cost = _chain_cost_usd(snapshot)
    logger.info(
        "collect: %s stage=%s billed %d request(s) — %s this stage, %s for the "
        "chain so far", epub_id, stage, len(records),
        f"${stage_cost:.4f}" if stage_cost is not None else "unpriced",
        f"${chain_total:.4f}" if chain_total is not None else "unpriced",
    )
    return merged


async def resume_glossary_batches(runner: "JobRunner") -> int:
    """Dispatch a collect for every chain the last process left finished.

    The mirror of `_dispatch_startup_resume` on the translate side, and the
    reason `ready_to_collect` is in the active scan at all: those rows point at
    requests that have been PAID FOR and are sitting at the provider. A restart
    that could not find them again would be throwing that money away — which is
    the failure this whole table was shaped around.

    Returns how many collects were dispatched. Rows that are merely in flight
    are counted in the log but not dispatched; the poll loop owns those.
    """
    rows = await runner.scan_active_glossary_batches()
    if not rows:
        return 0
    waiting = [r for r in rows if r.get("status") == "ready_to_collect"]
    logger.info(
        "startup: %d glossary chain(s) still active, %d already finished at "
        "the provider and being collected now",
        len(rows), len(waiting),
    )
    for row in waiting:
        epub_id = row.get("epub_id")
        logger.info(
            "startup: collecting glossary chain epub_id=%s stage=%s (%s/%s) "
            "provider=%s batch=%s",
            epub_id, row.get("stage"), row.get("stage_index"),
            row.get("stage_total"), row.get("provider"),
            row.get("provider_batch_id"),
        )
        if epub_id:
            _spawn_finalize_task(
                _collect_glossary_batch_safe(runner, epub_id),
                name=f"collect_glossary_resume_{epub_id}",
            )
    return len(waiting)


__all__ = [
    "GlossaryBatchUnavailable",
    "GlossaryStageEmpty",
    "collect_glossary_batch",
    "plan_for",
    "poll_glossary_batches",
    "provider_of",
    "resume_glossary_batches",
    "submit_glossary_chain",
    "STATUS_COMPLETED",
]
