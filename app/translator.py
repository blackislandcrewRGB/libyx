import asyncio
import contextvars
import json
import logging
import os
import random
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from html import unescape as _html_unescape
from html.entities import html5 as _HTML5_ENTITIES
from pathlib import Path
from typing import Any

import httpx
from lxml import etree

from app.anthropic_schema import output_format, refuses_forced_tool
from app.llm_cache import (
    _is_anthropic_model,
    _is_gemini_model,
    _pad_system_prompt_for_cache,
    cache_write_pays,
)
from app.epub import _ENGLISH_TO_BCP47, _fix_toc_titles_from_nav
from app.epub_backend import TocHeading
from app.models import PROVIDER_PARALLEL_DEFAULTS, model_parallel_override
# Display side of the rate-limit headers this module already captures. Imports
# only stdlib, so it cannot cycle back here.
from app.rate_limit_status import snapshot as _rate_limit_snapshot
from app.stranded_runs import wrap_stranded_runs
from app.xml_names import local_name
# Shared with polish so the body, the TOC and the polish pass state one rule for
# names. polish_prompts imports only app.env, so this cannot cycle back here.
from app.polish_prompts import NAMES_INSTRUCTION as _NAMES_INSTRUCTION
from app.custom_endpoint import (
    CUSTOM_PROVIDER,
    is_custom_model,
    litellm_overrides,
    reasoning_body,
    tuning_for,
)

logger = logging.getLogger(__name__)

# Set by jobs.py before each chapter/glossary call; read by _persist_usage_log
# hooks inside _post_blocks_to_llm, critic_chapter, and _call_json_schema (glossary).
# Each asyncio Task inherits a copy, so concurrent critic tasks don't interfere.
_usage_log_ctx: contextvars.ContextVar[tuple[Path, str] | None] = contextvars.ContextVar(
    "_usage_log_ctx", default=None
)

_MAX_RETRIES = 2
_MAX_BLOCKS_PER_BATCH = 64
# Output-token ceiling for one realtime batch reply. Sized for the worst case of
# _MAX_BLOCKS_PER_BATCH full paragraphs in one JSON envelope; the two numbers
# must always move together (see _max_blocks_for).
_MAX_OUTPUT_TOKENS = 16000

# THE REASONING CEILING, and why it is not 16000 (D-387). A DeepSeek model with
# thinking on reasons INSIDE the same output budget as the answer, and how much
# it reasons is the provider's business, not ours. Measured with the same probe
# on two dates: median reasoning tokens for a small translate prompt on v4-pro
# went 780 (2026-08-11) -> 2350 (2026-08-13), and `low` 372 -> 1032. Roughly 3x,
# with nothing changed on this side — same request body byte for byte, no
# dependency bump. Real books followed it over: a run that finished on 12 Aug at
# a median 6777 reasoning tokens per call hit 16000/16000 on the SAME book the
# next morning and died, on every level including `low`.
#
# What did NOT change is the share: 68% of the budget went on reasoning in the
# run that succeeded and 68% in the run that had to be rescued, so the model is
# doing the same thing in the same proportion — just at twice the volume. A
# proportion that stable is not something a ceiling can argue with; the ceiling
# is what has to give.
#
# 64000 is DeepSeek's own maximum, probed rather than assumed (16000 / 32000 /
# 64000 / 65536 all accepted). It is a CEILING, not a target — an untouched
# token is not billed, so the only cost of the headroom is that a genuine
# runaway burns more before `_REASONING_BOUND_SHARE` catches it. That trade is
# worth it: the runaway kills the job either way, and without the headroom every
# ordinary chapter dies with it. Measured remedy on the chapter that died at
# 16000: it translated cleanly using 27793 output tokens, 18977 of them
# reasoning — i.e. the thinking ALONE was larger than the whole old ceiling.
#
# Direct DeepSeek only. An OpenRouter-hosted DeepSeek is someone else's ceiling
# (unmeasured, and a rejected max_tokens is a dead job), and a custom endpoint
# keeps its own tuning — an unknown local server is exactly the case that cannot
# absorb a 64000-token request.
_DEEPSEEK_REASONING_OUTPUT_TOKENS = 64000

# The same problem on OpenAI, found the same way and one layer further in.
#
# MEASURED 2026-09-02, gpt-5.6-luna with reasoning High on the real translate
# prompt at full batch size. Four calls in one book:
#
#     reasoning 8 700 of 11 334 output    (76%)  — translated
#     reasoning   946 of 13 429 output    ( 7%)  — translated
#     reasoning 1 354 of 13 269 output    (10%)  — translated
#     reasoning 16 000 of 16 000 output   (100%) — NOTHING, cut off at the cap
#
# The fourth is the same chapter as the third: the model does not spend a fixed
# amount, and once in a while it spends everything. `high` shares one budget
# between the thinking and the answer, so a 16 000 ceiling is a ceiling the
# reasoning alone can fill — and then `ReasoningFilledOutputCap` stops the job,
# correctly, because every chapter would do the same.
#
# 64 000 mirrors DeepSeek's number rather than inventing one, and the argument
# transfers exactly: a ceiling is not a target, and an untouched token is not
# billed, so the headroom costs nothing on the calls that never needed it. What
# it does cost is the worst case — a runaway now burns 64 000 tokens instead of
# 16 000 — and that trade is the same one D-387 already accepted: the runaway
# kills the job either way, and without the headroom every ordinary chapter
# dies with it.
#
# PROBED against the API the same day: max_completion_tokens of 16 000, 64 000
# and 128 000 are all accepted by gpt-5.6-luna; 131 072 is rejected with
# "This model supports at most 128000 completion tokens". So 64 000 is inside
# what the provider takes, with room left that we have no measurement to justify
# asking for.
#
# ONLY WITH REASONING ON, and only on the models `high` is offered on. Off/Low
# never came close: the largest reasoning share measured outside `high` is a few
# hundred tokens, and a bigger ceiling there would raise the runaway cost for a
# case that has never run away.
_OPENAI_REASONING_OUTPUT_TOKENS = 64000

# …and the Anthropic one, added with the user-facing thinking switch (D-580).
#
# NOT measured as a failure the way the two above were — it is the same
# mechanism, reached the same way, and the argument transfers without needing a
# ruined book to prove it. Anthropic counts thinking tokens INSIDE `max_tokens`,
# exactly as DeepSeek and OpenAI `high` do. So a translate batch built for a
# 16 000-token answer is a batch whose thinking and answer share one budget, and
# the OpenAI measurement above is what that looks like when it goes wrong: one
# call in four spent 16 000 of 16 000 on reasoning and returned no translation.
#
# Shipping the switch without this would have handed users the failure mode
# rather than the finding. The detection already existed and is provider-
# agnostic — `ReasoningFilledOutputCap` stops the run and names the setting —
# so the gap was never a silent truncation; it was a dead job with a good error
# message, which is not a reason to leave it.
#
# PROBED against the API 2026-09-05 (scripts/diag/anthropic_reasoning_ceiling.py):
# max_tokens of 16 000, 64 000 and 128 000 are all accepted by claude-sonnet-5
# and claude-opus-5. 64 000 mirrors the other two rather than inventing a third
# number, and leaves headroom we have no measurement to justify asking for.
#
# ONLY WITH THINKING ON, and only on the two models the switch reaches. With it
# off the ceiling is untouched: nothing competes with the answer there, and a
# bigger ceiling would only raise the cost of a runaway that cannot happen.
_ANTHROPIC_REASONING_OUTPUT_TOKENS = 64000

# …and the Gemini one, added with the Gemini 3.8 Flash thinking level (D-684).
# Gemini counts thinking inside `max_output_tokens` the same way the other three
# count it inside theirs, so a medium/high batch shares the 16 000 with its own
# thinking. 64 000 for the same reasons as its siblings, and inside the 65 536
# litellm's live map gives the model. Only when the level is raised AND reaches
# the model — `low` measured no thinking at all on a real 64-block batch.
_GEMINI_REASONING_OUTPUT_TOKENS = 64000

# …and Mistral Large 4, which cannot stop reasoning at all: `low` is its floor
# and `none` is a 400 (D-737). Always raised, because the thinking is always there.
_MISTRAL_REASONING_OUTPUT_TOKENS = 64000
# …and the clock that ceiling needs. Measured at ~70 output tokens/s: 32 blocks
# took 164 and 187 s, so a full 64-block batch would outlive the provider's 300 s.
_MISTRAL_REASONING_TIMEOUT_S = 1200.0


def _max_output_tokens_for(model_id: str) -> int:
    """Output-token ceiling for one batch reply.

    Two models differ from the 16000 default. A custom endpoint: an unknown
    server may cap output well below 16000 and reject the request outright, and
    on a local model every token is wall-clock time. Lowered in step with
    _max_blocks_for, never alone — a cap below what the batch needs truncates
    the reply mid-JSON, which fails the parse and sends the whole batch to
    per-block rescue.

    And a DeepSeek model with reasoning turned ON, which shares this budget
    between its thinking and its answer — see _DEEPSEEK_REASONING_OUTPUT_TOKENS.
    Reasoning OFF keeps the 16000 it has always had: nothing competes with the
    answer there, and the ceiling is only raised for the case that measured a
    need for it.
    """
    tuning = tuning_for(model_id)
    if tuning is not None:
        return tuning.max_output_tokens
    if _provider_from_model(model_id) == "deepseek" and deepseek_effort() != "off":
        return _DEEPSEEK_REASONING_OUTPUT_TOKENS
    # …and its OpenAI twin. Gated on `high` being both CHOSEN and ALLOWED here:
    # the level is offered only where measured (`_openai_high_allowed`), so a job
    # carrying `high` from a previous model must not raise the ceiling on a
    # model that will never be sent the level.
    if (_provider_from_model(model_id) == "openai"
            and openai_effort() == "high" and _openai_high_allowed(model_id)):
        return _OPENAI_REASONING_OUTPUT_TOKENS
    # …and the Anthropic one. Gated on the model as well as the switch for the
    # same reason as its OpenAI twin: a job carrying the setting from a previous
    # model must not raise the ceiling on one that will never be sent `thinking`.
    if _anthropic_thinks_by_default(model_id) and anthropic_thinking_on():
        return _ANTHROPIC_REASONING_OUTPUT_TOKENS
    # …and the Gemini one, gated the same way: on the level being raised and on
    # the model being the one the level reaches.
    if _gemini_reasoning_raised(model_id):
        return _GEMINI_REASONING_OUTPUT_TOKENS
    if mistral_always_reasons(model_id):
        return _MISTRAL_REASONING_OUTPUT_TOKENS
    return _MAX_OUTPUT_TOKENS


# Batch sizes a gateway timeout (524) proved too large, per model, for the life
# of the process. Only ever lowered: halved from the size that timed out, so a
# gateway that cannot answer 32 blocks inside its window gets 16 on the next
# batch instead of re-earning the 524 on every chapter. Process-wide like the
# `_LEARNED_*` sets below; saving an endpoint restarts an idle sidecar, which is
# what clears it after the user changes the setup.
_LEARNED_MAX_BLOCKS: dict[str, int] = {}


def _learned_ceiling(model_id: str) -> int | None:
    """The batch size a gateway timeout taught this run, or None.

    None as well when the user fixed the size in Settings (D-691): a number
    typed there is used as it is. A 524 still splits the batch that hit it —
    the work has to get through — but the next batch starts at the chosen size
    again, which is what someone testing a size wants to see.
    """
    tuning = tuning_for(model_id)
    if tuning is not None and not tuning.adaptive_batch:
        return None
    return _LEARNED_MAX_BLOCKS.get(model_id)


def _learn_gateway_batch_ceiling(model_id: str, timed_out_size: int) -> int:
    """Record that `timed_out_size` blocks was too many; return the size the
    next batch will use."""
    ceiling = max(1, timed_out_size // 2)
    current = _LEARNED_MAX_BLOCKS.get(model_id)
    if current is None or ceiling < current:
        _LEARNED_MAX_BLOCKS[model_id] = ceiling
    return _max_blocks_for(model_id)


def _max_blocks_for(model_id: str) -> int:
    """Blocks per realtime batch. See _max_output_tokens_for — same pair.

    Lowered, never raised, by a gateway timeout (`_learned_ceiling`) unless the
    user fixed the size. The output ceiling deliberately does not follow it
    down: the pairing rule is that the ceiling must cover the batch, and a
    smaller batch is covered by the same ceiling with room to spare.
    """
    tuning = tuning_for(model_id)
    base = tuning.max_blocks_per_batch if tuning is not None else _MAX_BLOCKS_PER_BATCH
    learned = _learned_ceiling(model_id)
    return base if learned is None else min(base, learned)


def _ladder_waits(model_id: str) -> tuple[int, ...]:
    """The waits the retry ladder may take for this model before its last try.

    All of `_RATE_LIMIT_WAITS` everywhere except a custom endpoint whose user
    chose fewer retries in Settings (D-691); 0 means one attempt and no wait.
    Read at call time, so a test that patches the module constant still works.
    """
    tuning = tuning_for(model_id)
    if tuning is None:
        return _RATE_LIMIT_WAITS
    return tuple(_RATE_LIMIT_WAITS[: tuning.retries])


def _min_retry_wait(model_id: str) -> float:
    """The least the ladder waits before a retry: the user's floor on a custom
    endpoint (D-691), else nothing."""
    tuning = tuning_for(model_id)
    return tuning.min_wait_s if tuning is not None else 0.0


# ── Streamed replies on a custom endpoint (D-693) ───────────────────────────
# Asked for only when the user turns it on (Settings → Advanced): it helps one
# case, a gateway with a time limit that passes bytes through as they arrive.
# Measured against litellm 1.91.3 with a mock, three shapes a proxy produces
# fail SILENTLY:
#   * a server that ignores `stream` and answers plain JSON → an empty reply
#     with finish_reason "stop", no exception;
#   * a stream cut off midway → the partial text with finish_reason "stop", no
#     exception — litellm synthesises the finish chunk itself;
#   * a server that trickles bytes → httpx's timeout is per read, so nothing
#     bounds the whole call.
# Each is caught below: the first turns streaming off for the model and asks
# again unstreamed; the second is a retryable fault on any call that expected
# JSON (a complete reply ends in `}` or `]`); the third gets a wall-clock cap
# equal to the per-call timeout. A real truncation still reads "length" and is
# left to the batch loop's split, exactly as unstreamed.
_LEARNED_NO_STREAM: set[str] = set()


def _wants_stream(model: str) -> bool:
    tuning = tuning_for(model)
    return bool(tuning is not None and tuning.stream and model not in _LEARNED_NO_STREAM)


def _stop_streaming(exc: BaseException, model: str) -> bool:
    """A 400 refusing streamed replies: stop asking for them on this model."""
    if not _wants_stream(model) or not _is_bad_request(exc) or "stream" not in str(exc).lower():
        return False
    _LEARNED_NO_STREAM.add(model)
    return True


def _chunk_text(chunk) -> str:
    choices = getattr(chunk, "choices", None) or []
    delta = getattr(choices[0], "delta", None) if choices else None
    text = getattr(delta, "content", None)
    return text if isinstance(text, str) else ""


async def _complete_maybe_streamed(litellm_module, wire: dict, model: str, *, expects_json: bool):
    """`litellm.acompletion`, streamed and reassembled when the user asked for it."""
    if not _wants_stream(model):
        return await litellm_module.acompletion(**wire)
    # include_usage, or litellm estimates the token counts (measured 8/13
    # against the server's 11/7) and the usage log would record the guess.
    streamed = dict(wire, stream=True, stream_options={"include_usage": True})
    total = float(wire.get("timeout") or _timeout_for(model))

    async def collect() -> list:
        return [chunk async for chunk in await litellm_module.acompletion(**streamed)]

    try:
        chunks = await asyncio.wait_for(collect(), timeout=total)
    except asyncio.TimeoutError:
        raise litellm_module.Timeout(
            message=f"the streamed answer did not finish within {total:.0f}s",
            model=model, llm_provider=CUSTOM_PROVIDER,
        ) from None

    if not any(_chunk_text(c) for c in chunks):
        logger.warning(
            "%s: the endpoint answered a streamed request with nothing streamed — "
            "asking without streaming from here on", model,
        )
        _LEARNED_NO_STREAM.add(model)
        return await litellm_module.acompletion(**wire)

    response = litellm_module.stream_chunk_builder(chunks, messages=wire.get("messages"))
    if expects_json:
        choice = response.choices[0]
        text = (getattr(choice.message, "content", None) or "").rstrip()
        cut_off = (
            text and not getattr(choice.message, "tool_calls", None)
            and choice.finish_reason != "length"
            and not text.endswith(("}", "]", "```"))
        )
        if cut_off:
            raise litellm_module.ServiceUnavailableError(
                message="the streamed answer ended before it was complete",
                llm_provider=CUSTOM_PROVIDER, model=model,
            )
    return response

# Per-block rescue calls run concurrently up to this bound (H9). Rescue
# blocks are independent; the per-provider semaphores in
# _acompletion_with_backoff still cap total in-flight calls per provider,
# so this mainly bounds task fan-out per chapter. Serial rescue produced
# documented 8-11h finalize stalls on parse-failed batches.
_RESCUE_CONCURRENCY = 4
# ── Permanent 429s ───────────────────────────────────────────────────────────
#
# A 429 usually means "slow down" and the ladder above is the right answer. Two
# kinds never are, and both were classified here only AFTER the retries gave up:
#
#   * an account with no money left, and
#   * a quota the plan does not include at all (limit: 0).
#
# Measured by driving `_acompletion_with_backoff` with each provider's real
# billing 429 and recording the sleeps (docs/BALANCE_EXHAUSTION_INVESTIGATION.md):
# 4 HTTP attempts and 110 s of waiting per call, and `_MAX_RETRIES` runs that
# ladder three times — 331 s and 12 refused calls for one batch of blocks — all
# of it re-asking a question with a fixed answer, while the screen says nothing
# is wrong.
#
# They live in this module rather than in jobs.py, where they were written,
# because jobs.py imports translator and not the other way round; the ladder is
# here and it is the thing that has to ask. jobs.py imports them back under
# their original names.

# A provider that has run out of MONEY also answers 429 / RESOURCE_EXHAUSTED,
# and litellm maps that to the same RateLimitError as a per-minute spike — so
# without this class a depleted account is reported as "the provider was busy,
# wait a few minutes and try a less-loaded model". Both halves of that advice
# are wrong: an empty balance never clears on its own, and a cheaper model bills
# the same empty account (session 216 — a user's Gemini prepay ran out mid-
# rescue and the app told him to wait and switch to Flash).
#
# Phrases only, deliberately no bare "billing": provider messages routinely link
# to billing docs from quota errors that are NOT billing failures — Google's own
# daily-quota text does. Each marker below has to mean "there is no money", not
# "money is mentioned".
_BILLING_EXHAUSTED_MARKERS = (
    "credits are depleted",        # Google: "Your prepayment credits are depleted."
    "prepayment credits",          # ditto, if the wording shifts around "depleted"
    "credit balance is too low",   # Anthropic
    "insufficient_quota",          # OpenAI (error code)
    "insufficient balance",
    "insufficient funds",
)

# The one phrase that is NOT unambiguous, and the reason it has its own branch.
# OpenAI sends it for `insufficient_quota` — an account with no money. GOOGLE
# SENDS THE SAME SENTENCE, WORD FOR WORD, for an ordinary free-tier daily quota
# that resets at midnight Pacific:
#
#   "You exceeded your current quota, please check your plan and billing details."
#
# So it sat in the list above and turned every free-tier Gemini user's daily
# quota into "your API account is out of credits — add credits with your
# provider", on a key with nothing to pay. Worse than the wrong words: billing
# exhaustion is a PERMANENT account error, so the ladder refused to retry and
# the run stopped at the first 429 of the day. `_is_daily_quota_error` had the
# right answer the whole time and never got asked, because this check runs
# first. Found while adding the RetryInfo parsing above — the real error body
# is what exposed it. See docs/GEMINI_FREE_TIER_INVESTIGATION.md §5.
_AMBIGUOUS_BILLING_MARKER = "exceeded your current quota"

# What tells the two apart: Google attaches a structured `QuotaFailure` detail
# naming the quota that was hit. An empty *account* has no quota to name — the
# prepay refusal carries the "credits are depleted" prose and no QuotaFailure —
# so the presence of one of these is positive evidence that a rate/usage quota
# was exceeded rather than a balance.
_GOOGLE_QUOTA_FAILURE_MARKERS = (
    "google.rpc.quotafailure",
    "quotametric",
    "quotaid",
)


def _is_billing_exhausted_error(exc: BaseException) -> bool:
    """True when a 429 means "this account has no money left" rather than
    "this account is going too fast".

    Fourth class alongside per-minute spikes (retry helps), daily quotas (reset
    at a known time) and zero limits (the plan lacks the feature). It is the one
    a *paying* user is likeliest to meet, and the only remedy is a top-up —
    telling them to wait, or to move to a cheaper model on the same account,
    burns another round of retries for nothing.

    The ambiguous marker is accepted only when nothing in the body says a named
    quota was exceeded; see the comment above it for what that costs when it is
    got wrong.
    """
    msg = str(exc).lower()
    if any(m in msg for m in _BILLING_EXHAUSTED_MARKERS):
        return True
    return (_AMBIGUOUS_BILLING_MARKER in msg
            and not any(m in msg for m in _GOOGLE_QUOTA_FAILURE_MARKERS))


# Google states an unavailable quota as a zero limit — the plan does not include
# the feature at all, as opposed to a quota that is merely used up. BOTH
# separators are real and were seen on the same free-tier key (session 204):
#   cachedContents refusal : "...flash-lite: limit=0, requested=2548"
#   Gemini 3.1 Pro refusal : "...free_tier_requests, limit: 0, model: gemini-3.1-pro"
# The first version of this regex only accepted `=` and silently missed the
# Pro case — which is the one a user is most likely to meet, since Pro is
# simply not on the free tier at all (0 RPM / 0 TPM / 0 RPD).
_ZERO_LIMIT_RE = re.compile(r"limit\s*[:=]\s*0(?![\d.])")


def _is_unavailable_quota_error(exc: BaseException) -> bool:
    """True when the provider says a quota is zero rather than exhausted.

    Third class alongside per-minute spikes (retry helps) and daily quotas
    (resets at a known time): this one never clears on its own, so telling the
    user to wait is actively wrong. Session 204 — a free-tier Google key has
    `TotalCachedContentStorageTokensPerModelFreeTier … limit=0`, and every one
    of its 429s was being reported as "a transient error, wait a few minutes".
    """
    return bool(_ZERO_LIMIT_RE.search(str(exc)))


def _is_permanent_account_error(exc: BaseException) -> bool:
    """True when retrying this 429 cannot possibly change the answer.

    The two above, together, because the ladder does not care which it is —
    only whether waiting is worth anything. The message the user eventually
    reads still distinguishes them (`_provider_outage_cause` in jobs.py), and
    it must: "add credits" and "upgrade the plan" are different instructions.

    Deliberately narrow. Every marker in `_BILLING_EXHAUSTED_MARKERS` has to
    mean *there is no money*, never *money is mentioned* — providers routinely
    link to billing docs from throttling errors that are not billing failures,
    and Google's own daily-quota text does. A phrase that leaked in here would
    turn a recoverable blip into an abort, which is the failure mode this
    function must never have.
    """
    return (_is_billing_exhausted_error(exc) or _is_unavailable_quota_error(exc)
            or _is_usage_limit_error(exc))


# A plan's usage limit, as a subscription proxy relays it — a user's log:
# "Codex upstream returned HTTP 429: The usage limit has been reached", which
# the ladder retried for ~2 minutes per batch, batch after batch, while the
# screen said "wait a minute". It resets on the provider's schedule, typically
# hours out, so no wait the ladder takes can clear it. Its own class rather than
# a billing marker because the advice differs: nothing to top up, just a reset
# to wait for. Phrases only, like the billing list, so "usage limits apply" in a
# linked doc cannot turn a throttle into a stop. Mirrored by
# `looksLikeUsageLimit` in src/main.ts (test-pinned).
_USAGE_LIMIT_MARKERS = (
    "usage limit has been reached",
    "usage limit reached",
    "reached your specified api usage limits",   # Anthropic's workspace limit
)


def _is_usage_limit_error(exc: BaseException) -> bool:
    """True when a refusal says the plan's usage limit is spent (D-692)."""
    msg = str(exc).lower()
    return any(m in msg for m in _USAGE_LIMIT_MARKERS)


_RATE_LIMIT_WAITS = (10, 30, 60)

# Upstream statuses that mean "ask again", used ONLY to rescue a fault litellm
# could not classify. Most 5xx arrive as a mapped class already in
# `_PROVIDER_ERRORS`; these are for the two holes measured in
# scripts/diag/probe_5xx_exception_mapping.py — OpenRouter's mapper has no 500
# or 502 branch, and 529 (Anthropic's "overloaded") has a branch only in
# Anthropic's own mapper. Both fall to a bare `APIError`, which is the ANCESTOR
# of every class in the tuple and therefore matched by none of them.
#
# 501 and 505 are deliberately out: "not implemented" and "version not
# supported" do not clear on their own. 403 is out for the same reason and it
# matters — OpenRouter's catch-all takes 403 too, so a rule keyed on the CLASS
# rather than the code would put the ladder in front of a permission refusal.
#
# 520-523 are Cloudflare's "the origin behind me did not answer properly"
# (unknown error / down / connection timed out / unreachable). A gateway in
# front of a custom endpoint returns them, litellm has no branch for any of
# them, and before this they failed the chapter on the first request — measured
# in scripts/diag/probe_custom_gateway_errors.py. Waiting can clear all four.
# 525/526 (TLS handshake / invalid certificate) cannot, and stay out.
#
# 524 is NOT here, and must never be: see _GATEWAY_TIMEOUT_STATUS.
_RETRYABLE_UPSTREAM_STATUS = frozenset({500, 502, 503, 504, 520, 521, 522, 523, 529})

# Cloudflare's 524: the gateway gave up waiting for the origin's reply (125 s by
# default, raisable only on Enterprise). It is the one 5xx the ladder must NOT
# resend unchanged — the same request takes as long the second time, so the
# ladder would buy twelve identical generations of ~125 s each, every one of
# them produced behind the gateway and thrown away. It is a SIZE problem, not an
# outage: `_translate_batch` splits on it the way it splits on truncation, and
# remembers the size that got through. docs/CUSTOM_ENDPOINT_TRANSPORT_INVESTIGATION.md F1.
_GATEWAY_TIMEOUT_STATUS = 524

# A Retry-After the ladder honours is capped here. The longest value measured or
# reported for a gateway is 120 s; a header asking for an hour (broken proxy,
# misread date) would otherwise stall a run for hours across the ladder's waits.
_RETRY_AFTER_CAP_S = 300.0


class GatewayTimeoutError(Exception):
    """A gateway in front of the provider gave up waiting for the reply (524).

    Ours rather than litellm's, because litellm has no class for it (it arrives
    as a bare `APIError`) and because it needs handling no litellm class gets:
    member of `_PROVIDER_ERRORS`, so every rescue site reads it as a provider
    fault and ends the job recoverable, but never waited for by the ladder and
    never resent unchanged by the batch loops — they split instead.
    """

    status_code = _GATEWAY_TIMEOUT_STATUS

    def __init__(self, message: str, *, litellm_response_headers=None) -> None:
        super().__init__(message)
        # Carried over so a Retry-After on the 524 stays readable, like the
        # headers on every exception litellm maps itself.
        self.litellm_response_headers = litellm_response_headers


def _status_code_of(exc: BaseException) -> int | None:
    try:
        return int(getattr(exc, "status_code", None))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _gateway_timeout(exc: BaseException) -> "GatewayTimeoutError | None":
    """A `GatewayTimeoutError` standing in for any litellm error carrying 524.

    Keyed on the status code rather than on bare `APIError`, unlike the 5xx
    normaliser below — and read through the exception's context, because that is
    where a REAL Cloudflare 524 keeps it. Cloudflare's body says "A timeout
    occurred", and litellm's OpenAI mapper turns any error carrying that phrase
    into `Timeout` with status_code 408: the 524 is gone from the object it
    raises, and `Timeout` sits in `_PROVIDER_ERRORS`, so the ladder resent it
    four times. The provider's own exception, which does carry 524, is what
    litellm was handling when it raised — `__context__`. Found in a user's log
    (four 524s ~2 min apart, then the glossary pass aborted) after a mock with a
    plain-text body had produced a bare `APIError` instead.
    """
    if isinstance(exc, GatewayTimeoutError):
        return None
    link: BaseException | None = exc
    for _ in range(4):
        if link is None:
            return None
        if _status_code_of(link) == _GATEWAY_TIMEOUT_STATUS:
            return GatewayTimeoutError(
                f"gateway timeout (HTTP 524) — {exc}",
                litellm_response_headers=getattr(exc, "litellm_response_headers", None),
            )
        link = link.__cause__ or link.__context__
    return None


def is_gateway_timeout(exc: BaseException | None) -> bool:
    """True for a 524 anywhere in `exc`'s cause chain.

    The chain matters: rescue re-raises it as `RescueProviderOutage(...) from
    exc`, and that wrapper is what reaches the message the user reads.
    """
    seen = 0
    while exc is not None and seen < 5:
        if isinstance(exc, GatewayTimeoutError):
            return True
        exc = exc.__cause__
        seen += 1
    return False


def _normalized_unclassified_5xx(exc: BaseException) -> "BaseException | None":
    """A retryable stand-in for a bare `APIError` carrying a 5xx status, else None.

    Returning a mapped class rather than widening `_PROVIDER_ERRORS` is what
    keeps this narrow: `except` matches on the exception's CLASS, so a
    predicate cannot be expressed in the ten `except _PROVIDER_ERRORS` sites,
    and the status code lives on the instance. Normalising once at the single
    choke point every translate / rescue call passes through leaves all of them
    — and the ladder, and `_is_transient_provider_error` — working unchanged.

    Only a bare `APIError` qualifies. Every subclass litellm chose deliberately
    (`BadRequestError`, `AuthenticationError`, …) is left exactly as mapped.
    """
    _litellm = _ensure_litellm()
    if type(exc) is not _litellm.APIError:
        return None
    status = _status_code_of(exc)
    if status not in _RETRYABLE_UPSTREAM_STATUS:
        return None
    replacement = _litellm.ServiceUnavailableError(
        message=str(exc), llm_provider=getattr(exc, "llm_provider", "") or "",
        model=getattr(exc, "model", "") or "",
    )
    # The code is what the log and any later classification read; litellm's
    # ServiceUnavailableError hardcodes 503, so restore the real one.
    replacement.status_code = status
    # And the provider's headers, which are where its Retry-After lives. A fresh
    # instance has none, so without this a 502 asking for 60 s would be read as
    # asking for nothing.
    replacement.litellm_response_headers = getattr(exc, "litellm_response_headers", None)
    return replacement


# An HTTP/2 stream reset relayed by a proxy in front of a custom endpoint, which
# litellm maps to a 400 — a user's log: "stream error: stream ID 9;
# INTERNAL_ERROR; received from peer". Nothing about the request was wrong: the
# connection behind the proxy dropped, and the next slice of the same pass went
# through. Custom endpoints only, and only on both phrases together: a 400 from a
# built-in provider is a real refusal (D-692).
_STREAM_RESET_MARKERS = ("stream error", "received from peer")


def _normalized_stream_reset(exc: BaseException, model: str) -> "BaseException | None":
    """A retryable stand-in for a proxy-relayed HTTP/2 stream reset, else None."""
    if not is_custom_model(model) or "BadRequest" not in type(exc).__name__:
        return None
    msg = str(exc).lower()
    if not all(marker in msg for marker in _STREAM_RESET_MARKERS):
        return None
    _litellm = _ensure_litellm()
    return _litellm.ServiceUnavailableError(
        message=f"the connection behind the endpoint was reset — {exc}",
        llm_provider=CUSTOM_PROVIDER, model=model,
    )


# Per-block retries for a transient empty/bloated single-block rescue response.
# Gemini's content filter (SAFETY / PROHIBITED_CONTENT) blocks the same block
# PROBABILISTICALLY — it usually translates, occasionally returns an empty
# candidate (finish_reason=content_filter). Output bloat (>2x) is likewise a
# one-off. A plain retry clears both in the vast majority of cases; without it
# a single blocked call leaves source language in the finished book. NOT used
# for rate-limits or truncation. See docs/GEMINI_CONTENT_FILTER_INVESTIGATION.md.
_RESCUE_CONTENT_FILTER_RETRIES = 2


async def _drain_cancelled(tasks: "list[asyncio.Task]", *, what: str) -> None:
    """Cancel every task in `tasks` that is still running and wait for it to die.

    Split out from _gather_rescue so both the abort path and the
    outer-cancellation path use one implementation.
    """
    pending = [t for t in tasks if not t.done()]
    if not pending:
        return
    logger.warning(
        "%s: cancelling %d in-flight sibling rescue call(s) after an abort — "
        "their results would be discarded anyway",
        what, len(pending),
    )
    for t in pending:
        t.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


async def _gather_rescue(coros, *, what: str) -> None:
    """Run per-block rescue coroutines concurrently, cancelling the siblings as
    soon as one of them raises.

    `asyncio.gather(...)` — what both rescue loops used before — propagates the
    first exception IMMEDIATELY but leaves the other tasks running. Nothing then
    holds a reference to them, so they finish their own 10/30/60 s retry ladders
    against a provider the caller has already given up on, long after the job
    row says the job ended.

    FIELD REPORT (2026-08-11, Libyx 0.3.3, OpenRouter shared pool): two
    recoverable aborts in one user's log kept firing **~253 and ~145 requests
    for roughly thirty minutes each** after `job … finished` was written. The
    counts match the surviving rescue tasks (67 and 48 blocks) times their
    per-block retry budget, and a `CRITICAL Block 21: final-fallback …` line is
    logged one second AFTER the job's own completion line — per-block rescue
    writing into a job that no longer exists.

    Two costs, and the second is the one that traps the user: the successful
    orphans are billed for work nobody reads, and *all* of them keep the
    provider's rate limit saturated — so the Resume the user presses next is
    429ed by their own previous run. That is why every restart in that report
    looked identical.

    Cancelling is safe precisely because the caller is aborting: both abort
    paths (translate's RescueProviderOutage → status='interrupted';
    batch's _abort_recoverable_rescue → recoverable=True) write NO chapter and
    NO output EPUB, so a sibling's half-finished paragraph was never going to
    be read. Blocks a sibling already finished are untouched — they live on the
    element tree, not in the task.

    See docs/OPENROUTER_PRESET_FIELD_REPORT_INVESTIGATION.md F1.
    """
    tasks = [asyncio.ensure_future(c) for c in coros]
    if not tasks:
        return
    try:
        done, _pending = await asyncio.wait(
            tasks, return_when=asyncio.FIRST_EXCEPTION
        )
    except BaseException:
        # The job itself was cancelled (task.cancel()) or the loop is tearing
        # down. These children are ours; they must not outlive us either.
        await _drain_cancelled(tasks, what=what)
        raise

    first_exc: BaseException | None = None
    for t in done:
        try:
            exc = t.exception()
        except asyncio.CancelledError:   # a task cancelled from elsewhere
            continue
        if exc is not None:
            first_exc = exc
            break
    if first_exc is None:
        return
    await _drain_cancelled(tasks, what=what)
    raise first_exc


class _TruncatedBatch(Exception):
    """Raised by _post_blocks_to_llm when the model hit max_tokens (finish_reason=length).

    Distinct from a generic failure so _translate_batch can skip remaining
    retries and go directly to the split path — retrying with the same input
    would hit the same limit again (D-087).

    `reasoning_bound` separates the two ways a reply can hit the ceiling, and
    they call for opposite responses:

      answer-bound     the translation itself was too long. Splitting the batch
                       halves the answer and is exactly right — D-087's case.

      reasoning-bound  the model's chain of thought filled the ceiling before it
                       wrote anything. Splitting cannot help, because reasoning
                       is billed per REQUEST, not per block: each half thinks
                       just as long and hits the same wall. The 64-block batch
                       becomes a binary tree of 127 doomed calls, every one of
                       them paying a full ceiling's worth of output tokens.

    Measured 2026-08-11 on a DeepSeek V4 Pro preview at reasoning level `max`:
    16 001 of 16 001 output tokens on reasoning, zero characters of translation,
    four minutes for the one call — and the cascade had already started
    (64 → 32+32) when the user cancelled it.
    """

    def __init__(self, message: str, *, reasoning_bound: bool = False) -> None:
        super().__init__(message)
        self.reasoning_bound = reasoning_bound


class ReasoningFilledOutputCap(Exception):
    """The model thought until it hit its output ceiling and never answered.

    A configuration fault, not a content or provider fault, which is why it
    stops the run instead of degrading: every following batch would do the same
    thing, so continuing buys a book with nothing in it at the highest price the
    model can charge. The message names the setting to change, because the user
    can fix this in ten seconds and no retry policy can.

    Deliberately NOT a subclass of the transient-provider errors: this must not
    be swallowed by a backoff, and it must not be counted as an outage.
    """


class CustomReasoningRefused(ReasoningFilledOutputCap):
    """The user's own endpoint refused the thinking level chosen for it (D-697).

    A subclass so it inherits the one handling that is right for it: the setting
    is the fault, the next request fails identically, and the run stops with a
    message naming what to change. Measured on qwen3.8-max via OpenRouter: Off is
    refused with "Reasoning is mandatory for this endpoint and cannot be
    disabled." The sidecar gives it its own message key.
    """


def _custom_reasoning_refused(exc: BaseException, model: str) -> "CustomReasoningRefused | None":
    """A 400 about reasoning, on an endpoint that was sent a thinking level."""
    if not is_custom_model(model) or not reasoning_body(model) or not _is_bad_request(exc):
        return None
    if "reason" not in str(exc).lower():
        return None
    return CustomReasoningRefused(
        f"{model} refused the thinking level set for your endpoint: {exc}")


class RescueProviderOutage(Exception):
    """Raised out of translate_chapter's per-block rescue when a sustained
    transient provider error (rate-limit / daily quota / 503 / timeout, after
    _acompletion_with_backoff exhausted its own retries) is hit.

    The realtime job loop catches it and ends the job RECOVERABLE
    (status='interrupted' → Resume re-runs this chapter and the rest once the
    provider settles) instead of stamping the block EPYX-UNTRANSLATED — a
    transient outage must never leave source-language text in a "complete" book.

    Realtime mirror of jobs.RescueRateLimitedError, which the batch/recover path
    raises (D-163/D-164). Defined here rather than reused from jobs to avoid a
    circular import (jobs imports translate_chapter from this module).
    """


# Provider-side transient failures worth retrying at the batch level.
# Listed explicitly so code bugs (TypeError, AttributeError, KeyError, …)
# propagate immediately instead of being silently swallowed by a broad
# except-Exception and miscounted as LLM failures.
#
# Starts with only httpx.HTTPError; litellm exception types are appended by
# _ensure_litellm() on the first real API call (lazy import — litellm creates
# two global ThreadPoolExecutors at module-import time that otherwise poison
# asyncio event-loop cleanup in tests that import translator for non-LLM
# helpers like _find_paragraphs / _parse_xhtml).
_PROVIDER_ERRORS: tuple = (httpx.HTTPError,)


def _ensure_litellm():
    """Import litellm and populate _PROVIDER_ERRORS on first call.

    Pins litellm to its BUNDLED model-cost map before the import. Left to itself,
    litellm fetches that map from BerriAI's live main branch on import
    (`litellm_core_utils/get_model_cost_map.py`: `httpx.get(url, timeout=5)`), so
    every shipped Libyx parses whatever is on that branch at the moment it starts.
    The fetch is wrapped, but the alias-expansion that follows it is NOT, and the
    integrity check only asserts dict-ness and entry count — not value types. One
    malformed value pushed upstream would therefore break every installed copy at
    once, with no signal to us and no way to roll back a shipped .app. That is the
    only path by which a frozen build can rot from the outside, and we take nothing
    from the remote map that we cannot supply ourselves: pricing.py owns cost
    accounting, and register_missing_model_costs() below fills the two things
    litellm does consult the map for (routing + the reasoning-lever gate).

    `setdefault` so a developer can still opt back into the live map with
    LITELLM_LOCAL_MODEL_COST_MAP=False when checking upstream drift. This is the
    single choke point for the app's litellm import — nothing else imports it at
    module level, so setting the variable here covers every path.
    """
    global _PROVIDER_ERRORS
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm as _litellm
    if len(_PROVIDER_ERRORS) == 1:
        _PROVIDER_ERRORS = (
            _litellm.APIConnectionError,
            _litellm.RateLimitError,
            _litellm.ServiceUnavailableError,
            _litellm.InternalServerError,
            # 502. A SIBLING of ServiceUnavailableError under APIStatusError,
            # not a subclass, so isinstance missed it entirely — and the tuple
            # is what `_acompletion_with_backoff` retries, so a 502 was not
            # retried even once. Measured across the shipped providers in
            # scripts/diag/probe_5xx_exception_mapping.py.
            _litellm.BadGatewayError,
            _litellm.Timeout,
            httpx.HTTPError,
            # 524. In the tuple so every rescue site reads it as a provider fault
            # and ends the job recoverable; the ladder and both batch loops pick
            # it out BEFORE their provider arms and never resend it unchanged.
            GatewayTimeoutError,
        )
    return _litellm


# One representative model per provider the app ships (app/models.py). Used only
# to warm each provider's lazily-imported config — the exact model doesn't matter.
_WARMUP_MODELS: tuple[str, ...] = (
    "claude-sonnet-5",
    "gpt-5.4",
    "gemini/gemini-3.1-pro-preview",
    "mistral/mistral-large-latest",
    "deepseek/deepseek-v4-flash",
)


# app/models.py provider key -> litellm's provider name. Only the two bare-id
# families need it; gemini/* and mistral/* ids name their provider in the id
# itself, so litellm resolves them from the prefix without consulting any map.
_LITELLM_PROVIDER_BY_FAMILY: dict[str, str] = {
    "anthropic": "anthropic",
    "openai":    "openai",
    "google":    "gemini",
    "mistral":   "mistral",
    "deepseek":  "deepseek",
}


def _sends_reasoning_lever(model_id: str) -> bool:
    """True when the realtime translate/polish path sends `thinking` or
    `reasoning_effort` for this model — i.e. when litellm's supports_reasoning()
    gate sits on our call path and must therefore be satisfied.

    Mirrors the two places the levers are actually applied: _translate_thinking_
    kwargs (Gemini reasoning_effort + Anthropic thinking) and _normalize_openai_
    reasoning_kwargs (OpenAI reasoning_effort, which _openai_reasoning_effort
    decides). Keep in sync with both.

    DEEPSEEK IS DELIBERATELY NOT COUNTED HERE, and that is the point of its
    design rather than an oversight. Its off-lever rides in `extra_body`, which
    litellm forwards verbatim without consulting supports_reasoning() at all —
    so there is no gate to satisfy and nothing to register. Answering True for
    it would make register_missing_model_costs write a supports_reasoning entry
    that nothing reads.
    """
    kw = _translate_thinking_kwargs(model_id)
    if "thinking" in kw or "reasoning_effort" in kw or "output_config" in kw:
        return True
    return _openai_reasoning_effort(model_id) is not None


_MODEL_COSTS_REGISTERED = False


def ensure_model_costs_registered() -> None:
    """Run `register_missing_model_costs()` once per process, idempotently.

    The registration used to hang off `warm_litellm_providers()`, which only the
    long-running sidecar server calls at startup. Any entry point that reaches
    litellm WITHOUT going through that startup therefore ran against the bundled
    map alone — and the bundled map, pinned by `_ensure_litellm()`, predates the
    models we ship.

    FIELD REPORT (2026-07-31): "Refine with AI" on the chapter-detect screen died
    with `LLM Provider NOT provided ... You passed model=gpt-5.6-luna`, while
    translating with that same model worked. The difference was not the model but
    the PROCESS: `detect-chapters` is a one-shot subcommand
    (`_run_detect_chapters` → `asyncio.run`), a second process that never warmed.
    Reproduced from the command line and confirmed both ways — `get_llm_provider`
    rejects the id in a clean interpreter and accepts it after this runs.

    Hooked into `_acompletion_with_backoff` rather than into the one runner that
    reported it, because the hole belongs to "any process that calls a model",
    not to chapter detection. Patching the call site is the shape that produced
    D-240; there are five subcommands today and the next one would be free to
    reintroduce this.

    Cheap: the flag makes every call after the first a boolean check, and in the
    server the startup warm-up has already set it.
    """
    global _MODEL_COSTS_REGISTERED
    if _MODEL_COSTS_REGISTERED:
        return
    _MODEL_COSTS_REGISTERED = True     # set FIRST — a failure must not re-run it
    try:
        register_missing_model_costs()
    except Exception as exc:           # never fatal; the call may still route
        logger.warning("Model-cost registration failed (%s) — continuing", exc)


def register_missing_model_costs() -> None:
    """Make litellm's BUNDLED model-cost map sufficient for every shipped model.

    litellm consults that map for exactly two things we depend on, and _ensure_
    litellm() pins us to the bundled copy (see there for why we refuse the live
    fetch). The bundled copy predates several models we ship, so both need
    topping up:

    1. ROUTING. A BARE model id (`claude-sonnet-5`, `gpt-5.6-terra`) resolves only
       via a map lookup; a PREFIXED id (`gemini/…`, `mistral/…`) resolves from the
       prefix alone. Unresolvable → `litellm.BadRequestError: LLM Provider NOT
       provided.`
    2. THE REASONING-LEVER GATE. litellm gates `thinking` / `reasoning_effort` on
       supports_reasoning(model), which reads the SAME map (see e.g. litellm/llms/
       anthropic/chat/transformation.py::get_supported_openai_params). Unknown
       model → gate says no → `litellm.UnsupportedParamsError`, which subclasses
       BadRequestError, is NOT in _PROVIDER_ERRORS, and so is never retried: the
       job dies.

    (2) is why routability alone is not enough to skip a model. Measured against
    the 1.83.14 bundled map on 2026-07-17, sending the exact kwargs the realtime
    path sends, 6 of 21 shipped models failed with no registration, and 2 still
    failed when registration only covered routing:

      - claude-sonnet-5 — routes once registered, but the entry conferred no
        reasoning support, so `thinking={"type":"disabled"}` (which _translate_
        thinking_kwargs sends on EVERY translate/polish call) was rejected.
      - gemini/gemini-3.1-flash-lite — routes fine from its `gemini/` prefix and
        was therefore skipped entirely, yet it is absent from the map, so its
        `reasoning_effort="low"` cap was rejected.

    Both now register with supports_reasoning, and all 21 pass. Note the levers
    are cost-control, not decoration: the Anthropic one is what keeps Sonnet 5's
    default-on thinking off (~12x output tokens, D-179), so a silently dropped
    lever would be worse than the crash.

    Self-healing by design: we ask litellm what it cannot resolve rather than
    hardcoding a list, so a model added to MODELS later is covered without
    touching this function. Rates come from app/pricing.py so there is one source
    of truth; litellm's own cost accounting is unused (pricing.py owns it), but a
    wrong number in its map would be a trap for the next reader. register_model
    MERGES into any existing entry rather than replacing it (verified), so
    topping up a model that is already present is safe.

    Best-effort: a model that cannot be registered is logged and skipped, never
    fatal.
    """
    litellm = _ensure_litellm()
    from litellm.utils import supports_reasoning

    from app.models import MODELS, _provider_of_model
    from app.pricing import PRICING, normalize_model_name

    registered: list[str] = []
    for m in MODELS:
        try:
            litellm.get_llm_provider(m.id)
            routable = True
        except Exception:
            routable = False

        needs_reasoning = False
        if _sends_reasoning_lever(m.id):
            try:
                needs_reasoning = not supports_reasoning(model=m.id)
            except Exception:
                needs_reasoning = True  # unknown to the map → gate would reject

        if routable and not needs_reasoning:
            continue  # litellm handles it — leave its entry alone

        provider = _LITELLM_PROVIDER_BY_FAMILY.get(_provider_of_model(m.id))
        pricing = PRICING.get(normalize_model_name(m.id))
        if provider is None or pricing is None:
            logger.warning(
                "Cannot register %r with litellm: no provider mapping or no "
                "PRICING entry. It will fail to route, or have its thinking cap "
                "rejected, on the bundled model-cost map.", m.id,
            )
            continue
        entry: dict = {
            "litellm_provider":       provider,
            "mode":                   "chat",
            "input_cost_per_token":   pricing.input_per_mtok / 1_000_000,
            "output_cost_per_token":  pricing.output_per_mtok / 1_000_000,
            "cache_read_input_token_cost": pricing.cache_read_per_mtok / 1_000_000,
        }
        if _sends_reasoning_lever(m.id):
            entry["supports_reasoning"] = True
        try:
            litellm.register_model({m.id: entry})
            registered.append(m.id)
        except Exception as exc:
            logger.warning("litellm.register_model failed for %r: %s", m.id, exc)

    if registered:
        logger.info(
            "Registered %d model(s) litellm's bundled map did not fully cover: %s",
            len(registered), ", ".join(registered),
        )


async def warm_litellm_providers() -> None:
    """Eagerly import every provider's config once, single-threaded, at startup.

    litellm defers its provider-config imports (litellm/_lazy_imports.py) to the
    first `get_llm_provider()` / `acompletion()` call — i.e. mid-job, once
    translation is already running. In the PyInstaller-frozen sidecar that first,
    job-time import was observed to fail while extracting the module's byte-code
    from the embedded PYZ archive:

        litellm.BadRequestError: GetLLMProvider Exception -
        Error -3 while decompressing data: unknown compression method

    The archive itself is intact (offline extraction, even under thread load,
    always succeeds) and it never reproduces in a normal `python` run, so the
    trigger is something about the deferred first-import happening under live-job
    conditions in the frozen interpreter — not a corrupt bundle.

    Rather than chase the exact trigger, we remove the window: forcing every
    provider through a `mock_response` round-trip here — at startup, before any
    job runs — populates sys.modules with all the provider configs, so no
    provider is ever imported for the first time mid-job again. `mock_response`
    exercises the whole pre-network import path (provider resolution + config +
    response transformation) without a key, network, or cost. Best-effort: any
    single provider failing to warm is logged and skipped, never fatal.

    Also registers any model litellm cannot resolve from its bundled cost map
    (see register_missing_model_costs) — same rationale, same startup window:
    do it once, before any job, so nothing depends on a network fetch mid-run.
    """
    litellm = _ensure_litellm()
    register_missing_model_costs()
    for model in _WARMUP_MODELS:
        try:
            await litellm.acompletion(
                model=model,
                messages=[{"role": "user", "content": "warm"}],
                mock_response="ok",
                api_key="warm",
            )
        except Exception as exc:  # noqa: BLE001 — warm-up must never block startup
            logger.warning("litellm warm-up for %s failed (non-fatal): %s", model, exc)


# Per-call timeout for litellm.acompletion (seconds).
#
# litellm's default is 600s (10 min). With no explicit timeout, a hung
# Mistral/Gemini/OpenAI call can block a worker indefinitely — observed
# in the 11h Peepshow finalize hang where the rescue loop was waiting
# on a stalled Mistral connection that never timed out at the network
# layer. 120s mirrors the Anthropic-direct path's existing
# _ANTHROPIC_HTTPX_TIMEOUT for cross-provider consistency.
#
# Note on per-phase timeouts: float-form (this module-level constant)
# applies the same value to all four httpx phases (connect, read, write,
# pool). litellm only supports per-phase httpx.Timeout for OpenAI / Azure
# / Bedrock — Mistral, Gemini, etc. collapse a per-phase Timeout to the
# read-value via supports_httpx_timeout() in litellm/utils.py. Using a
# scalar avoids that fallback ambiguity and works uniformly across
# providers.
_LITELLM_TIMEOUT_DEFAULT = 120.0

# Gemini 3.8 Flash at medium/high (D-684) — the pair of
# _GEMINI_REASONING_OUTPUT_TOKENS. Measured 2026-09-10 on a real 64-block batch
# at a raised level: 250-394 output tok/s, and the largest reply was 50 174
# tokens in 127s — past the 120s default with a quarter of the ceiling still
# unused. A full 64 000 at the slowest measured rate runs ~256s; 600s leaves
# room for a provider running at under half that speed, and
# tests/test_gemini_thinking_level.py derives the bound from the ceiling.
_GEMINI_REASONING_TIMEOUT_S = 600.0
# Mistral lacks prompt caching; pass-1a glossary on ~95K-token books legitimately
# runs 70-180s. See docs/MISTRAL_GLOSSARY_TIMEOUT_INVESTIGATION.md
# Opus generates ~30-50 tok/s; a 50-block polish response is 4-6k tokens → 120-180s.
_LITELLM_TIMEOUT_OVERRIDES: dict[str, float] = {
    "mistral": 300.0,
    "anthropic": 300.0,
    # OpenAI's reasoning models think for longer than the 120s default allows,
    # and until GPT-5.6 gained a `High` level nothing on this provider did.
    # FIELD MEASUREMENT 2026-09-02, gpt-5.6-luna + reasoning High, realtime
    # translate, 8 chapters at once: 21 of ~37 attempts timed out at exactly
    # 120s and the run finished ONE chapter in 26 minutes. The three replies
    # that did arrive carried 11 334 / 13 429 / 13 269 output tokens — i.e. the
    # model was working the whole time and the client hung up just before it
    # answered. The one call that beat the clock did so with 3.2s to spare.
    # Slowest observed sustained rate: ~57 output tok/s.
    #
    # 1200s is the DeepSeek pairing argument at OpenAI's numbers, and the pair
    # moved twice in one day. It was first raised to 300s against a 16 000-token
    # ceiling (~281s at the measured 57 output tok/s). Then the ceiling went to
    # 64 000 for reasoning High — see _OPENAI_REASONING_OUTPUT_TOKENS — and a
    # reply that fills THAT runs ~1 120s, so 300 would have reinstated the exact
    # bug the 300 was for: the model still generating when the client hangs up.
    #
    # A ceiling the model is allowed to fill is a ceiling the clock has to
    # survive. test_openai_reasoning_timeout.py derives this number from the
    # ceiling rather than trusting the comment, so the two cannot drift apart
    # again.
    #
    # Provider-wide rather than gated on the reasoning level, which is how
    # DeepSeek's is: what it costs is that a genuinely dead connection is held
    # 20 minutes instead of 5, and a request the model is still answering is not
    # a dead connection.
    "openai": 1200.0,
    # DeepSeek documents that a request may sit QUEUED for up to ten minutes
    # before inference starts ("If the request has not started inference after
    # 10 minutes, the server will close the connection" — Rate Limit page). At
    # the 120s default a busy period would time out every call before DeepSeek
    # had begun answering any of them.
    #
    # 1200s, not the 300s the other two use, because this is the PAIR of
    # _DEEPSEEK_REASONING_OUTPUT_TOKENS: a ceiling the model is allowed to fill
    # is a ceiling the clock has to survive. Measured 2026-08-13 on v4-pro,
    # thinking on: ~68 output tokens/s (27 793 tokens in ~409s, 45 457 in ~11
    # min), so a call that uses the full 64000 runs ~940s — a test derives that
    # number from the ceiling rather than trusting this comment, which is how
    # the first attempt at 900s was caught. The 409s call SUCCEEDED with this
    # value still at 300 — i.e. litellm's float timeout is not behaving as a
    # total-elapsed cap for this provider — so the raise cannot break anything
    # that works today; it covers the path where some layer does apply it end
    # to end. What it costs is that a genuinely dead connection is held 20 min
    # instead of 5, and DeepSeek closes an unstarted request at 10 min on its
    # own anyway.
    "deepseek": 1200.0,
}

# Adaptive pre-call delay tiers, chosen from the most recent
# x-ratelimit-remaining-req-minute header. Tier 1 (15 RPM, 400k TPM) hits the
# request limit easily; once we upgrade to a higher tier the headers report
# more headroom and the delay automatically drops back to fast mode without a
# code change.
_DELAY_FAST = 0.2       # >50% of req-minute quota remaining
_DELAY_MODERATE = 2.0   # 20-50% remaining
_DELAY_SLOW = 4.0       # <20% remaining
_DELAY_CRITICAL = 10.0  # <5 requests remaining
_PRE_CALL_DELAY = _DELAY_FAST  # baseline; used when no headers are known yet

# LiteLLM 1.83+ prefixes provider-returned headers with this string inside
# response._hidden_params.  Strip it so downstream lookups stay provider-agnostic.
_LLM_PROVIDER_HEADER_PREFIX = "llm_provider-"

# Per-provider concurrent in-flight LLM call limits. Caps come from
# PROVIDER_PARALLEL_DEFAULTS in app/models.py and can be overridden at runtime
# via env vars (e.g. PROVIDER_PARALLEL_OVERRIDE_OPENAI=12). The semaphore is
# acquired once per attempt and released before any backoff sleep, so long
# waits don't starve other coroutines.
def _semaphore_limit(provider: str, default: int) -> int:
    env_key = f"PROVIDER_PARALLEL_OVERRIDE_{provider.upper()}"
    return int(os.environ.get(env_key, default))


_PROVIDER_SEMAPHORES: dict[str, asyncio.Semaphore] = {
    provider: asyncio.Semaphore(_semaphore_limit(provider, limit))
    for provider, limit in PROVIDER_PARALLEL_DEFAULTS.items()
}
_LLM_SEMAPHORE_FALLBACK = asyncio.Semaphore(3)

# Per-model semaphores for models that override the provider default (low-RPM
# tiers, e.g. Gemini Pro). Created lazily on first use so a rarely-picked model
# doesn't cost a semaphore up front.
_MODEL_SEMAPHORES: dict[str, asyncio.Semaphore] = {}


def _provider_from_model(model_id: str) -> str:
    """Infer provider name from a LiteLLM model id."""
    if not model_id:
        return "anthropic"
    m = model_id.lower()
    # Checked first and explicitly: a user-supplied endpoint id must never be
    # mistaken for the provider it happens to be hosting (`custom/gpt-oss-120b`
    # is not OpenAI), because that would pick OpenAI's concurrency, timeout and
    # prompt-cache padding. See app/custom_endpoint.py §1.
    if is_custom_model(model_id):
        return CUSTOM_PROVIDER
    if m.startswith("claude-") or m.startswith("anthropic/"):
        return "anthropic"
    if m.startswith("mistral/") or m in ("mistral-small-latest", "mistral-large-latest"):
        return "mistral"
    # Bare form included because DeepSeek echoes it back on the response, and
    # usage/diagnostics paths re-derive the provider from response.model.
    if m.startswith("deepseek/") or m.startswith("deepseek-v4"):
        return "deepseek"
    if m.startswith("gemini/"):
        return "google"
    if m.startswith("openai/") or m.startswith("gpt-") or m in ("o1", "o3", "o4-mini"):
        return "openai"
    if m.startswith("openrouter/"):
        return "openrouter"
    # Fallback: prefix before "/" if present, else unknown → fallback semaphore
    if "/" in model_id:
        return model_id.split("/")[0]
    return "anthropic"


def _sem_for(model_id: str) -> asyncio.Semaphore:
    """Return the concurrency semaphore for a model: a tighter model-specific
    one for low-RPM tiers (Gemini Pro overshoots the google default of 6 and
    churns 429s during rescue), else the per-provider semaphore."""
    override = model_parallel_override(model_id)
    if override is None:
        # A custom endpoint's concurrency depends on what it is, not on which
        # model runs there: a local server has one GPU and serialises anyway
        # (parallel requests just make each one slower and more likely to hit
        # the timeout), while a cloud host wants several in flight. Resolved per
        # call because the mode is configuration, not a property of the id.
        tuning = tuning_for(model_id)
        if tuning is not None:
            override = _semaphore_limit(CUSTOM_PROVIDER, tuning.parallel)
    if override is not None:
        # One pool per ENDPOINT for a custom id. The limit protects a server,
        # and two models behind one address are one server: keyed per model id,
        # a glossary model and a translation model on the same gateway each got
        # a pool, and together put twice the limit in flight (D-690). Libyx has
        # one custom endpoint, so one key.
        key = (f"{CUSTOM_PROVIDER}-endpoint:{override}" if is_custom_model(model_id)
               else f"{model_id}:{override}")
        sem = _MODEL_SEMAPHORES.get(key)
        if sem is None:
            # No await between get and set — safe under the single event loop.
            sem = asyncio.Semaphore(override)
            _MODEL_SEMAPHORES[key] = sem
        return sem
    provider = _provider_from_model(model_id)
    return _PROVIDER_SEMAPHORES.get(provider, _LLM_SEMAPHORE_FALLBACK)


def _timeout_for(model_id: str) -> float:
    """Return the per-call timeout for the given model id.

    Reuses _provider_from_model so unprefixed strings like
    "claude-haiku-4-5-20251001" or "gpt-4.1" map to the right provider.

    A custom endpoint gets its own value because the default is derived from
    frontier-provider throughput. A local model generates 10-55 tok/s, so one
    full reply legitimately runs for several minutes — at the 120s default
    EVERY call on the local path would time out, four times, and the chapter
    would fail. See app/custom_endpoint.py (EndpointTuning).
    """
    tuning = tuning_for(model_id)
    if tuning is not None:
        return tuning.timeout_s
    # Gemini 3.8 Flash with its thinking level raised is the pair of
    # _GEMINI_REASONING_OUTPUT_TOKENS, for the reason spelled out on the OpenAI
    # entry below: a ceiling the model is allowed to fill is a ceiling the clock
    # has to survive. Gated on the level rather than provider-wide, because
    # every other Gemini call keeps the 16 000 ceiling the 120s default was
    # sized for. See _GEMINI_REASONING_TIMEOUT_S.
    if _gemini_reasoning_raised(model_id):
        return _GEMINI_REASONING_TIMEOUT_S
    if mistral_always_reasons(model_id):
        return _MISTRAL_REASONING_TIMEOUT_S
    provider = _provider_from_model(model_id)
    return _LITELLM_TIMEOUT_OVERRIDES.get(provider, _LITELLM_TIMEOUT_DEFAULT)


# Latest rate-limit headers seen, keyed by provider name (same strings that
# `_provider_from_model` returns: "anthropic", "openai", "mistral", "google",
# or whatever fallback prefix a future provider produces). Each provider has
# its own inner dict so a Mistral tier-1 throttle can't leak into the
# adaptive-delay decision for an Anthropic or OpenAI call. Mutated in place
# (per-provider clear()+update()) by `_log_response_diagnostics` after every
# successful LLM call, then read by `_compute_adaptive_delay(model)` before
# the next call. All access happens on the asyncio thread, so no lock needed.
_LAST_HEADERS_BY_PROVIDER: dict[str, dict[str, str]] = {}

# Backoff waits currently in flight, per provider: {"until": epoch,
# "rate_limited": bool}. Written by `_acompletion_with_backoff` immediately
# before it sleeps, read by `current_rate_limit_snapshot` for the live view.
#
# Why it exists: the backoff ladder sleeps 10/30/60 s and the adaptive brake
# holds up to 10 s per call, all of it correct — and all of it visually
# identical to a hung app. D-367's field report ("translation is taking a
# really long time") was exactly this. The headers alone cannot express it,
# and on DeepSeek and Gemini, which send no rate-limit headers at all, this is
# the ONLY signal there is.
#
# Same threading argument as `_LAST_HEADERS_BY_PROVIDER` above: all access is
# on the asyncio thread, so no lock. Concurrent coroutines waiting on the same
# provider keep the LATEST end-time — the run is not moving again until the
# longest wait clears, so that is the honest number to show.
_ACTIVE_WAITS: dict[str, dict[str, Any]] = {}

# Per-provider tally of what this process has SENT versus what came back, plus
# the failure streak and the name of the error ending it.
#
# Why it exists: `cost_usd` is priced from responses, so a call that never
# answers costs money and moves no number on screen. The ratio here is the one
# reading that shows it while it happens — 3 answered of 95 sent is legible in
# half a second, to someone who knows nothing about tokens.
#
# `unanswered` counts CALLS, not HTTP requests: with max_retries=0 (see
# _wire_kwargs) the two are the same again, which is half the point of that
# line. Same threading argument as _ACTIVE_WAITS — asyncio thread only, no lock.
_CALL_STATS: dict[str, dict[str, Any]] = {}


def _stats_for(provider: str) -> dict[str, Any]:
    st = _CALL_STATS.get(provider)
    if st is None:
        st = {"sent": 0, "answered": 0, "unanswered": 0,
              "consecutive_failures": 0, "last_error": None}
        _CALL_STATS[provider] = st
    return st


def note_call_sent(model: str) -> None:
    """One request is about to go on the wire."""
    provider = _provider_from_model(model) if model else None
    if provider:
        _stats_for(provider)["sent"] += 1


def note_call_answered(model: str) -> None:
    """A reply came back. Clears the streak — a run that is making progress
    must not keep showing the error that preceded it."""
    provider = _provider_from_model(model) if model else None
    if provider:
        st = _stats_for(provider)
        st["answered"] += 1
        st["consecutive_failures"] = 0
        st["last_error"] = None


def note_call_failed(model: str, error_name: str) -> None:
    """A request was paid for and produced nothing usable."""
    provider = _provider_from_model(model) if model else None
    if provider:
        st = _stats_for(provider)
        st["unanswered"] += 1
        st["consecutive_failures"] += 1
        st["last_error"] = error_name


def reset_call_stats() -> None:
    """Between jobs. The counters describe a run, not a process lifetime."""
    _CALL_STATS.clear()


def call_stats_snapshot() -> dict[str, dict[str, Any]]:
    """Read-only copy, for the run receipt."""
    return {k: dict(v) for k, v in _CALL_STATS.items()}


def _note_provider_wait(provider: str | None, seconds: float, *,
                        rate_limited: bool) -> None:
    """Record that `provider` is about to be slept on for `seconds`."""
    if not provider or seconds <= 0:
        return
    until = time.time() + seconds
    cur = _ACTIVE_WAITS.get(provider)
    if cur is None or until > cur.get("until", 0.0):
        _ACTIVE_WAITS[provider] = {"until": until, "rate_limited": rate_limited}


def current_rate_limit_snapshot(model: str,
                                *, now: float | None = None) -> dict[str, Any] | None:
    """Live rate-limit state for `model`'s provider, or None when unknowable.

    Combines two things the app already knew and never showed: the headroom
    headers captured on the last response, and whether we are currently sitting
    in a backoff sleep. Either alone is enough to render something useful —
    a provider that reports no headers can still be visibly waiting.

    Returns None when there is genuinely nothing to say, so the caller renders
    no widget rather than an empty meter (see rate_limit_status.snapshot).
    """
    provider = _provider_from_model(model) if model else None
    if not provider:
        return None
    at = time.time() if now is None else now

    snap = _rate_limit_snapshot(
        _LAST_HEADERS_BY_PROVIDER.get(provider, {}), provider=provider, now=at)

    stats = _CALL_STATS.get(provider)
    wait = _ACTIVE_WAITS.get(provider)
    waiting = max(0.0, wait["until"] - at) if wait else 0.0
    if waiting <= 0:
        # Expired: drop it so a stale entry can't hold a countdown at 0 forever.
        _ACTIVE_WAITS.pop(provider, None)
        wait = None

    if snap is None and (stats or wait):
        snap = {"provider": provider, "tightest": None}
    if snap is None:
        return None

    if wait is not None:
        snap["waiting_seconds"] = round(waiting, 1)
        snap["waiting_is_rate_limit"] = bool(wait.get("rate_limited"))
    # Carried even when everything is fine: the ratio is only readable as a
    # ratio, and a counter that appears the moment things break would arrive
    # with nothing to be compared against.
    if stats:
        snap["requests_sent"] = stats["sent"]
        snap["requests_answered"] = stats["answered"]
        snap["requests_unanswered"] = stats["unanswered"]
        snap["consecutive_failures"] = stats["consecutive_failures"]
        snap["last_error"] = stats["last_error"]
    return snap

# ── Chapter-level concurrency (D-385) ──────────────────────────────────────
# How many chapters the realtime translate loop may have in flight at once.
#
# DeepSeek was first, because its published limit is CONCURRENCY (500 on Pro,
# 2500 on Flash — see PROVIDER_PARALLEL_DEFAULTS) rather than requests or tokens
# per minute, so a burst cannot silently eat a per-minute budget the next chapter
# needs. It also sends no x-ratelimit-* headers, so `_compute_adaptive_delay` has
# nothing to read and stays at _DELAY_FAST — no throttle signal to overshoot.
#
# Mistral joined on measurement, not on that argument, because it inverts BOTH
# halves of it and the two inversions point opposite ways
# (docs/MISTRAL_CHAPTER_PARALLELISM_INVESTIGATION.md):
#
#   * WORSE: its limits are per-minute (100 req / 100 000 tokens observed), so a
#     burst genuinely can eat the next chapter's budget — and the token axis is
#     the tight one while `_RATE_REMAINING_HEADERS` reads only the REQUEST axis.
#     Worst observed burst is 4 × 23 040 = 92 160 tokens against that 100 000.
#   * BETTER: it does send the headers, so unlike DeepSeek the adaptive delay is
#     live and does back off as the request quota drains.
#
# What settles it is that the ceiling is not new. The semaphore is acquired per
# CALL and is per provider, so chapter concurrency can never put more Mistral
# calls in flight than `PROVIDER_PARALLEL_DEFAULTS["mistral"]` (4) — which
# `_RESCUE_CONCURRENCY` already spends in full on every rescue. Measured on three
# real runs from the library: 3.9x / 2.6x / 1.0x at concurrency 4, the 1.0x being
# a one-chapter book, where the floor is the single longest chapter.
#
# Adding a provider here is NOT sufficient on its own: `resolve_chapter_concurrency`
# caps at that provider's semaphore, so the UI must stop offering values above it
# (see `chapterConcurrencyCapFor` in src/main.ts) or it promises a number the
# backend will silently clamp.
# OpenAI joined once the ceiling mechanism above existed, and the ceiling is
# doing real work here rather than being a formality: on a Tier 1 key every
# GPT-5 model clears 8 (200 000-500 000 TPM), while gpt-4.1 sits at 30 000 and
# resolves to 1. That split is per MODEL and per USER, which is exactly why it
# could not be a constant in this file — see
# docs/OPENAI_CHAPTER_PARALLELISM_INVESTIGATION.md §5b for the correction that
# made the case, and RATE_LIMIT_CEILING_INVESTIGATION.md for the mechanism.
#
# The user's own endpoint joined on a different footing (D-699): not a burst
# measured against a published limit, but a limit the USER sets. Every chapter's
# requests draw from the endpoint's one pool (`_sem_for`, D-690), and the cap
# below is that pool's "Requests at once" — so N chapters can never put more
# requests in flight than the user allowed. Measured before it: a run on
# qwen3.8-max via OpenRouter sent strictly one request at a time (each started
# the second the previous finished) at ~47 tokens/s, whatever the setting said.
_CHAPTER_PARALLEL_PROVIDERS: frozenset[str] = frozenset(
    {"deepseek", "mistral", "openai", CUSTOM_PROVIDER})

# Named models kept out even though their provider is admitted, because their
# per-minute token ceiling on the LOWEST tier cannot carry a second chapter:
# both sit at 30 000 tokens/minute on Tier 1 against Libyx's own 16 000-token
# reply cap. `_ceiling_allows` already resolves them to 1 once a ceiling has
# been observed — this is the same answer given up front, so the picker can stop
# OFFERING a number it would then take back.
#
# The cost is real and accepted: on Tier 2 gpt-4.1 has 450 000 and could carry
# eight. Excluding it outright trades that away for a control that never lies,
# on a model that has since left the picker. Matched on the BARE id, exactly — 
# `gpt-4.1-mini` has 200 000 even on Tier 1 and is deliberately NOT here.
_NO_CHAPTER_PARALLEL_MODELS: frozenset[str] = frozenset({"gpt-4.1", "o3"})


def resolve_chapter_concurrency(model: str, requested: int | None) -> int:
    """Chapters to translate at once for `model`. Always ≥ 1.

    Degrades to 1 rather than raising, for the reason D-383's two gates give:
    the value is saved per user and travels with the JOB, so it will routinely
    meet a model it was not chosen for, and the run must survive that.

    Capped at the provider's own in-flight LIMIT. Above that cap the extra
    chapters just queue inside `_acompletion_with_backoff` — the wall-clock is
    unchanged while the peak memory (one parsed tree + one deepcopy per chapter
    in flight) keeps growing, so the cap is the honest ceiling to report rather
    than a number to let the user exceed.

    The limit is recomputed here rather than read off `_sem_for(model)`: a
    Semaphore's `_value` is the currently AVAILABLE permits, not the ceiling, so
    reading it mid-run would shrink the cap by however many calls happen to be
    in flight.
    """
    try:
        n = int(requested) if requested is not None else 1
    except (TypeError, ValueError):
        return 1
    if n <= 1:
        return 1
    provider = _provider_from_model(model)
    if provider not in _CHAPTER_PARALLEL_PROVIDERS:
        return 1
    if _bare_openai_model(model) in _NO_CHAPTER_PARALLEL_MODELS:
        return 1
    limit = model_parallel_override(model)
    if limit is None:
        tuning = tuning_for(model)
        if tuning is not None:
            limit = _semaphore_limit(CUSTOM_PROVIDER, tuning.parallel)
    if limit is None:
        limit = _semaphore_limit(
            provider, PROVIDER_PARALLEL_DEFAULTS.get(provider, 3),
        )
    return max(1, min(n, limit, _ceiling_allows(model)))


# What one realtime request may cost in OUTPUT is a number Libyx sets, not one
# it estimates: `_max_output_tokens_for`. That is what makes the cap below
# derivable rather than tuned — there is no invented constant in it, and no
# guess about how large a chapter happens to be.
#
# INPUT is deliberately left out of the arithmetic, and that is the one
# approximation here. It cuts both ways and the net is conservative enough:
# ignoring input makes the cap look roomier than the truth, but the result is
# then floored against the provider semaphore (4-8), which is far below what
# any healthy ceiling yields, so the ceiling only ever binds in the pathological
# case it exists for. Checked against the real per-tier numbers in
# test_ceiling_derived_concurrency_matches_the_published_tiers.
def _ceiling_allows(model: str) -> int:
    """How many chapters this model's remembered per-minute token ceiling can
    carry at once. A very large number when nothing is known, so an unseen model
    is decided by the semaphore exactly as before.

    The polarity is the same safety floor `_openai_reasoning_effort` uses: an
    unknown situation falls to today's behaviour, never to something faster.
    A model whose provider publishes no ceiling at all (DeepSeek, Google) is
    unaffected forever, which is correct — DeepSeek's published limit is
    concurrency, and it is orders of magnitude above anything Libyx does.
    """
    try:
        from app.rate_limit_ceilings import tokens_per_minute
        ceiling = tokens_per_minute(model)
    except Exception:  # noqa: BLE001 — a cache miss is not a run failure
        return 1_000_000
    if not ceiling:
        return 1_000_000
    per_request = _max_output_tokens_for(model)
    if per_request <= 0:
        return 1_000_000
    return max(1, ceiling // per_request)


_XHTML_NS = "http://www.w3.org/1999/xhtml"
_MATHML_NS = "http://www.w3.org/1998/Math/MathML"
_XMLNS_ATTR_RE = re.compile(r'\s+xmlns(?::[\w.-]+)?=(?:"[^"]*"|\'[^\']*\')')
_LOOSE_AMP_RE = re.compile(r'&(?![a-zA-Z]+;|#\d+;|#x[0-9a-fA-F]+;)')

# ── Named character references ───────────────────────────────────────────────
#
# HTML defines ~2 100 of them; XML defines five. Everything else — `&nbsp;`
# above all — is an UNDEFINED ENTITY in an XHTML document that has no DTD, and
# it arrives from both directions:
#
#   * the source. **2 657 documents across 65 of the 1 003 library books**
#     carry them [re-measured 2026-09-08; this line said 482 documents across
#     11 of 115, which was a library eight times smaller — the SHARE of books
#     went the other way, 9.6 % then and 6.5 % now]. They parse because those
#     books ship a DOCTYPE. lxml keeps each one as an
#     `_Entity` node, so the block payload reads `Il a dit&nbsp;: &laquo;…` —
#     six characters of tokens for one space, and the guards measure it as six
#     characters of prose. Worse, `etree.tostring` on an Element drops the
#     DOCTYPE that defined them, so an untranslated block ships the reference
#     with nothing left to define it.
#
#   * the model. `_fix_loose_ampersands` deliberately leaves `&name;` alone
#     (it looks like a valid entity), the strict parse fails on it, and
#     recover-mode keeps it as an `_Entity` whose tail satisfies the text-mass
#     guard — so it lands in the chapter file and that file no longer parses.
#     Measured in the real library: 11 chapter files, and in one book the
#     source has none, i.e. the model wrote `30&nbsp;000 dollar` itself. The
#     shipped EPUB is fine because ebooklib resolves it on write; what breaks
#     is every on-disk reader of that chapter — `count_untranslated_blocks`,
#     `resurrect`, Compare's XHTML parse — each of which skips it in silence.
#
# So they are resolved to the character they name, on the way in and on the way
# out. The five XML-defined names are excluded: `&amp;` is the escape for a
# literal ampersand and resolving it would break the document it appears in.
_XML_DEFINED_ENTITIES = frozenset({"amp", "lt", "gt", "quot", "apos"})
_NAMED_ENTITY_RE = re.compile(r"&([a-zA-Z][a-zA-Z0-9]{1,31});")


def _named_entity_char(name: str) -> str | None:
    """The character `&name;` stands for, or None to leave the reference alone."""
    if name in _XML_DEFINED_ENTITIES:
        return None
    return _HTML5_ENTITIES.get(name + ";")


def resolve_named_entities(text: str) -> str:
    """Replace every HTML named character reference with the character itself.

    The XML-defined five are left untouched, as are numeric references (already
    legal XML) and anything that is not a known name — a literal `&foo;` in the
    prose is the author's, and mangling it would be worse than passing it on.
    Cheap no-op when the text holds no `&` at all, which is nearly every block.
    """
    if not text or "&" not in text:
        return text
    return _NAMED_ENTITY_RE.sub(
        lambda m: _named_entity_char(m.group(1)) or m.group(0), text,
    )


def _resolve_named_entities_bytes(data: bytes) -> bytes:
    """`resolve_named_entities` for a document about to be parsed.

    UTF-8 only, and deliberately so: the substitution injects UTF-8 bytes, so a
    document declaring another encoding must be left alone rather than corrupted.
    Every one of the 4 307 content documents in the library declares utf-8 (1 537)
    or nothing at all (2 770), and XML's default is UTF-8 — so this covers all of
    them and refuses the case it cannot do safely.
    """
    if b"&" not in data:
        return data
    declared = re.search(rb'encoding=["\']([^"\']+)["\']', data[:200])
    if declared and declared.group(1).decode("ascii", "replace").lower() not in (
            "utf-8", "utf8"):
        return data
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    resolved = resolve_named_entities(text)
    return data if resolved == text else resolved.encode("utf-8")

# MathML pass-through (Step 2 of EPUB-library hardening, library-scan
# follow-up). MathML subtrees would otherwise be serialised inside block
# payloads and either silently dropped or mangled by the LLM. We replace
# each top-level <math> with an empty <span class="libyx-mathml-placeholder"
# data-libyx-math-id="…"/> token before serialisation, then restore the
# original math subtree from the stash dict after translations have been
# applied. The placeholder span is structurally XHTML so the existing
# system prompt's "preserve all inline tags exactly" rule covers it
# without prompt changes.
_MATH_PLACEHOLDER_CLASS = "libyx-mathml-placeholder"
_MATH_PLACEHOLDER_ATTR = "data-libyx-math-id"



def _extract_rate_limit_headers(response) -> dict[str, str]:
    """Pull rate-limit-related headers out of a LiteLLM response.

    LiteLLM stores the raw HTTP response under `response._hidden_params`,
    which on most providers is either a flat dict of headers or a dict that
    contains a nested `additional_headers` / `response_headers` / `headers`
    sub-dict. We scan all plausible locations and keep keys whose name
    contains the substring "ratelimit". Keys are lowercased for stable lookup.

    LiteLLM 1.83+ prefixes provider-returned header names with "llm_provider-"
    (e.g. "llm_provider-x-ratelimit-remaining-req-minute"). We strip that prefix
    so `_compute_adaptive_delay` can look up plain "x-ratelimit-*" names
    regardless of the LiteLLM version in use. The Anthropic httpx-bypass path
    sets unprefixed keys directly and is unaffected.
    """
    out: dict[str, str] = {}
    hp = getattr(response, "_hidden_params", None)
    if not isinstance(hp, dict):
        return out

    candidates: list[dict] = [hp]
    for key in ("additional_headers", "response_headers", "headers"):
        sub = hp.get(key)
        if isinstance(sub, dict):
            candidates.append(sub)

    for d in candidates:
        for k, v in d.items():
            if isinstance(k, str) and "ratelimit" in k.lower():
                normalized = k.lower()
                if normalized.startswith(_LLM_PROVIDER_HEADER_PREFIX):
                    normalized = normalized[len(_LLM_PROVIDER_HEADER_PREFIX):]
                out[normalized] = str(v)
    return out


# Header names carrying "requests left this window" / "the window's ceiling",
# in preference order. The `-req-minute` pair is Anthropic/OpenAI-shaped and was
# the only pair read until 2026-08-11; the bare pair is what OpenRouter sends.
#
# F5 (field report): with only the first pair, an OpenRouter response never
# matched, `_compute_adaptive_delay` fell to its no-headers default, and Libyx
# held a 0.2 s pre-call delay with 4 calls in flight into a provider that was
# refusing 71 % of them. The brake existed and simply never engaged.
#
# Honest scope: in THAT report the limit was OpenRouter's shared upstream pool
# (`limit_source: upstream_provider_shared_pool`), which no client-side pacing
# can move — the remedy there is the user's own provider key. This fixes the
# brake for the OpenRouter limits that ARE account-bound; it is not the fix for
# that user's problem, and should not be described as one.
# Each axis is a (remaining, limit) PAIR, and pairs rather than two parallel
# tuples on purpose: the parallel form is what let the Anthropic bug below
# happen unnoticed, because nothing structural said which "remaining" belonged
# to which "limit".
#
# THE STRICTEST AXIS WINS, not the first one listed. Order used to decide, and
# for Anthropic it decided wrong: litellm rewrites Anthropic's COMBINED ceiling
# into `x-ratelimit-limit-tokens`, which sat first, so the input axis below was
# never reached — while the comment here claimed it was preferred on purpose.
# Measured over 297 real observations: output never dropped below 97.8 %,
# the combined bottomed at 50.0 %, and INPUT bottomed at 40.2 %. Reading the
# combined therefore read FAST across a threshold the binding axis had already
# crossed. Taking the minimum makes the order irrelevant, which is the property
# actually wanted — see docs/ANTHROPIC_REASONING_AND_PARALLELISM_INVESTIGATION.md §4.
#
# NAMES ARE LITELLM'S POST-MAPPING ONES, NOT THE VENDORS'. That distinction is
# the transferable lesson of ACCOUNT_STATUS_INVESTIGATION.md §6, where a probe
# against Anthropic's documented wire names "proved" a bug that does not exist:
# litellm rewrites `anthropic-ratelimit-requests-remaining` into
# `x-ratelimit-remaining-requests` before Libyx ever sees it. The `anthropic-`
# spellings below are the httpx-bypass path, which sets them directly — which is
# why BOTH forms appear and why both have to be read.
#
# The token axes went unread entirely until 2026-09-01. For a book — few, very
# large requests — they are the ones that bind: on the one real OpenAI run in
# the library, chapter concurrency 4 projects 186 % of a Tier 1 full-size
# model's 30 000 TPM while sitting at ~1 % of its RPM
# (docs/OPENAI_CHAPTER_PARALLELISM_INVESTIGATION.md §3).
_REQUEST_AXIS_PAIRS: tuple[tuple[str, str], ...] = (
    ("x-ratelimit-remaining-req-minute", "x-ratelimit-limit-req-minute"),
    ("x-ratelimit-remaining-requests", "x-ratelimit-limit-requests"),
    ("x-ratelimit-remaining", "x-ratelimit-limit"),
)

# The token axes. Anthropic publishes THREE (input, output, combined) and the
# output one is here even though it measured slack (97.8 %): a per-model ceiling
# as low as 90 000 output tokens shows up in the same logs, so on some model or
# tier it can bind, and taking the minimum costs nothing when it does not.
_TOKEN_AXIS_PAIRS: tuple[tuple[str, str], ...] = (
    ("x-ratelimit-remaining-tokens", "x-ratelimit-limit-tokens"),
    ("anthropic-ratelimit-input-tokens-remaining", "anthropic-ratelimit-input-tokens-limit"),
    ("anthropic-ratelimit-output-tokens-remaining", "anthropic-ratelimit-output-tokens-limit"),
    ("anthropic-ratelimit-tokens-remaining", "anthropic-ratelimit-tokens-limit"),
    ("x-ratelimit-remaining-tokens-minute", "x-ratelimit-limit-tokens-minute"),
)

# Flat views, derived so they cannot drift from the pairs above. Read by
# app/rate_limit_ceilings.py (which mirrors them, gated by a test) and by any
# caller that wants "the names" rather than the axes.
_RATE_REMAINING_HEADERS = tuple(r for r, _ in _REQUEST_AXIS_PAIRS)
_RATE_LIMIT_HEADERS = tuple(l for _, l in _REQUEST_AXIS_PAIRS)
_RATE_REMAINING_TOKEN_HEADERS = tuple(r for r, _ in _TOKEN_AXIS_PAIRS)
_RATE_LIMIT_TOKEN_HEADERS = tuple(l for _, l in _TOKEN_AXIS_PAIRS)


def _int_header(headers: dict, name: str) -> int | None:
    """One header, parsed as a number. Deliberately takes ONE name rather than
    a list: pairing a remaining with its own limit is the whole point of the
    axis pairs, so the lookup must not fall through to a neighbouring axis's
    value."""
    if name not in headers:
        return None
    try:
        return int(float(headers[name]))
    except (TypeError, ValueError):
        return None


def _delay_for_headroom(pct: float) -> float:
    """The delay tier for a remaining/limit ratio. Shared by both axes so the
    token axis cannot drift its own thresholds away from the request axis."""
    if pct < 0.20:
        return _DELAY_SLOW
    if pct < 0.50:
        return _DELAY_MODERATE
    return _DELAY_FAST


def _compute_adaptive_delay(model: str) -> float:
    """Pick the next pre-call sleep based on the most recent rate-limit headers
    seen for `model`'s provider.

    Reads BOTH published axes out of `_LAST_HEADERS_BY_PROVIDER[provider]` — the
    requests pair (`_RATE_REMAINING_HEADERS`) and the tokens pair
    (`_RATE_REMAINING_TOKEN_HEADERS`) — and returns the STRICTER of the two.
    Tiers, applied to each axis alike:
        remaining > 50% of limit  -> _DELAY_FAST     (0.2s)
        20%-50% remaining         -> _DELAY_MODERATE (2s)
        <20% remaining            -> _DELAY_SLOW    (4s)
        <5 requests remaining     -> _DELAY_CRITICAL (10s)

    The <5 floor is REQUESTS ONLY and has no token twin on purpose: "fewer than
    five requests left" is one call from a 429, while "fewer than five tokens
    left" is a quantity no request was ever going to fit inside anyway, so the
    percentage tiers already cover it. Inventing a token constant here would be
    the blind parameter flip this file keeps getting tests written against.

    Until 2026-09-01 only the requests axis was read, which for a book — few,
    very large requests — is the axis least likely to bind. See
    `_RATE_REMAINING_TOKEN_HEADERS` for the measurement and the history.

    With no headers seen yet for this provider (very first call, or a provider
    like DeepSeek that exposes none), defaults to fast mode. A provider that
    publishes only one axis is paced by that one; taking the max over what was
    actually found means an absent axis can never make the brake *looser*.
    """
    provider = _provider_from_model(model) if model else None
    headers = _LAST_HEADERS_BY_PROVIDER.get(provider, {}) if provider else {}
    if not headers:
        return _DELAY_FAST

    delays: list[float] = []

    # REQUESTS: first match, not the strictest — and the asymmetry with tokens
    # below is measured, not stylistic. Across 4 665 real observations NO
    # provider ever sends more than ONE request axis: the three spellings are
    # alternative names for a single budget, so a disagreement between them
    # means one is stale rather than that two budgets are draining. F5's field
    # report chose the more specific name as authoritative on exactly that
    # reasoning, and it still holds.
    for remaining_name, limit_name in _REQUEST_AXIS_PAIRS:
        remaining = _int_header(headers, remaining_name)
        if remaining is None:
            continue
        # One call from a 429 outranks any ratio, on any axis.
        if remaining < 5:
            return _DELAY_CRITICAL
        limit = _int_header(headers, limit_name) or 0
        if limit > 0:
            delays.append(_delay_for_headroom(remaining / limit))
        break

    # TOKENS: every axis present, strictest wins. Here the axes really are
    # several budgets at once — Anthropic publishes four in every one of its 297
    # observations — and reading only the first let its combined ceiling
    # (50.0 % at its lowest) answer for its input ceiling (40.2 %), across the
    # threshold that separates full speed from backing off.
    for remaining_name, limit_name in _TOKEN_AXIS_PAIRS:
        remaining = _int_header(headers, remaining_name)
        if remaining is None:
            continue
        limit = _int_header(headers, limit_name) or 0
        if limit > 0:
            delays.append(_delay_for_headroom(remaining / limit))

    return max(delays) if delays else _DELAY_FAST


def _build_system_message(
    text: "str | tuple[str, str]", model: str,
    *, cache_dynamic: bool = False,
) -> dict:
    """Wrap a system prompt in the message shape appropriate for `model`.

    Two forms accepted:

    1. `text: str` — single content block with cache_control. Sent to
       Anthropic as one cached block; current behaviour for callers
       whose prompts are stable per call (rescue paths, batch translate).

    2. `text: tuple[str, str]` — `(stable_prefix, dynamic_suffix)`. The
       prefix is wrapped in a content block with cache_control on
       Anthropic; the suffix follows as a second uncached block. The
       caller pre-decides which shape to use based on whether the prompt
       has a per-call-varying tail.

    `cache_dynamic` (tuple form only): also put a cache_control breakpoint
    on the *dynamic* suffix. Set by the polish path, where the "dynamic"
    suffix is the chapter's source text + critic feedback — which is
    IDENTICAL across every batch of that chapter (a 16k-word chapter =
    ~19 batches all re-sending the same ~21k-token source). Without this,
    the source text was billed as fresh input on every batch (one chapter
    preview = ~400k input tokens, ~$5 on Opus). With it, batch 1 writes
    the source once and batches 2..N read it cheap. Uses ttl=1h to match
    the stable prefix and survive slow chapters (a 19-batch chapter can
    run >10 min — a 5-min TTL would expire mid-chapter). Must NOT be set
    for translate: its dynamic suffix (per-batch block text / prev_summary)
    genuinely varies per call, so caching it would only pay write cost for
    no reads. Anthropic breakpoint ordering (longer-or-equal TTL first) is
    satisfied: stable(1h) precedes dynamic(1h).

       Why the split: in polish source-aware (and realtime translate
       across chapters), the previous design wrapped the entire system
       prompt — including the dynamic part (source_text or prev_summary)
       — in a single cache_control'd block. The dynamic part changed
       every chapter, so the block-hash changed every chapter, and
       Anthropic re-cached the whole 14k-token prompt on every chapter
       boundary. Stoic Sonnet polish empirical write:read split was
       49/51 because of this. Block-split caches the stable prefix once
       per book run and pays the dynamic suffix as uncached input on
       every call (typically <10% of the prompt).

       Empty-dynamic tuples raise — caller should pass str instead so we
       don't ship a redundant empty block.

    For non-Anthropic/Gemini providers, both shapes collapse to plain string
    content (concatenation in the tuple case). Mistral / OpenAI don't support
    cache_control; the split would be ignored anyway.

    Gemini uses LiteLLM's context-caching mechanism: cache_control triggers
    LiteLLM's check_and_create_cache, which creates a cachedContent object on
    the first call and reuses it on subsequent calls within the same session.
    No TTL field is set — Google's default (60 min) applies. Tuple form caches
    only the stable prefix (same rationale as Anthropic: the dynamic suffix
    changes per call and must not break the cache key).
    """
    # A cache write only pays for itself from the third send of the same prefix
    # (Anthropic: 2.00x input to write, 0.10x to read — see `cache_write_pays`
    # in app/llm_cache.py for the arithmetic and the measurement). A job that
    # knows its prefixes go out fewer times than that clears the marker, and
    # then Anthropic gets the same plain blocks every other provider gets.
    # Anthropic only: nobody else charges for the write, so suppressing it
    # elsewhere would throw away free reads.
    anthropic_cached = _is_anthropic_model(model) and cache_write_pays()

    if isinstance(text, tuple):
        stable, dynamic = text
        if not dynamic:
            raise ValueError(
                "_build_system_message tuple form requires non-empty "
                "dynamic; pass str instead when the suffix is empty"
            )
        if _is_anthropic_model(model) and not anthropic_cached:
            return {"role": "system", "content": stable + dynamic}
        if _is_anthropic_model(model):
            dynamic_block: dict = {"type": "text", "text": dynamic}
            if cache_dynamic:
                # Polish: the suffix (chapter source text) is stable across
                # the chapter's batches — cache it too. ttl=1h matches the
                # stable prefix and survives slow (10+ min) chapters.
                dynamic_block["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
            return {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": stable,
                        # See _anthropic_messages_payload for the TTL=1h
                        # rationale — TL;DR: 5-min default expires
                        # mid-batch on Anthropic batch processing.
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    },
                    # No cache_control on the suffix by default — it changes
                    # per call (translate). Polish sets cache_dynamic (see above).
                    dynamic_block,
                ],
            }
        if _is_gemini_model(model):
            dynamic_block_g: dict = {"type": "text", "text": dynamic}
            if cache_dynamic:
                dynamic_block_g["cache_control"] = {"type": "ephemeral"}
            return {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": stable,
                        "cache_control": {"type": "ephemeral"},
                    },
                    dynamic_block_g,
                ],
            }
        # Non-Anthropic/Gemini: collapse to a single string.
        return {"role": "system", "content": stable + dynamic}

    # str form
    if _is_anthropic_model(model) and not anthropic_cached:
        return {"role": "system", "content": text}
    if _is_anthropic_model(model):
        return {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": text,
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        }
    if _is_gemini_model(model):
        return {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": text,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    return {"role": "system", "content": text}


def _log_request_kwargs(caller: str, kwargs: dict, delay: float, final: bool = False) -> None:
    """Log the actual kwargs being passed into litellm.acompletion.

    The whole point is to confirm — independently of any LiteLLM internals —
    that max_tokens, model, and the prompt size we *think* we're sending are
    what's actually flowing through to the provider. Particularly important
    for diagnosing "Could not extract JSON" caused by mid-stream truncation:
    if max_tokens is missing or low, the log makes it obvious before we even
    look at finish_reason.

    THE REASONING LEVEL IS PART OF THAT, and it was missing until a run needed
    it. When DeepSeek began spending its entire output cap on hidden thinking
    (2026-08-13), no line in the log said which level had been asked for: the
    OpenAI-shaped `reasoning_effort` kwarg and DeepSeek's `extra_body` twin were
    both invisible here, and litellm's own `[Headers]` dump — the only other
    place they appear — is printed per RESPONSE, so a call that failed early left
    no trace of what it requested. Three paid runs went into narrowing what this
    one field would have said outright.

    `extra_body` is printed whole rather than picked apart: it is the channel
    litellm does not validate, so anything a future provider needs will arrive
    through it, and a line that shows only the fields we thought of today is the
    same blind spot again. It carries no credentials — the api key travels as its
    own kwarg, never in here.
    """
    model = kwargs.get("model", "?")
    max_tokens = kwargs.get("max_tokens", "<not set>")
    messages = kwargs.get("messages", [])
    msg_count = len(messages) if isinstance(messages, list) else "?"
    prompt_chars = (
        sum(len(m.get("content", "")) for m in messages if isinstance(m, dict))
        if isinstance(messages, list) else 0
    )
    suffix = ", FINAL retry" if final else ""
    # Two channels, because the providers disagree about which one to use:
    # OpenAI/Gemini take `reasoning_effort` as a top-level kwarg, DeepSeek only
    # honours it inside `extra_body` (litellm drops it otherwise), and Anthropic
    # uses `thinking`. Print whichever are present and say nothing when none are.
    reasoning_bits = []
    for key in ("reasoning_effort", "thinking", "output_config", "extra_body"):
        if key in kwargs:
            reasoning_bits.append(f"{key}={kwargs[key]!r}")
    reasoning = f" {' '.join(reasoning_bits)}" if reasoning_bits else ""
    print(
        f'[{time.time():.3f}] LLM call from {caller} '
        f'(semaphore locked, adaptive delay={delay}s{suffix}) -> '
        f'model={model} max_tokens={max_tokens} '
        f'messages={msg_count} prompt_chars={prompt_chars}{reasoning}'
    )


def _get_finish_reason(response) -> str:
    """Best-effort extract of finish_reason from a LiteLLM response."""
    try:
        return response.choices[0].finish_reason or "?"
    except (AttributeError, IndexError, TypeError):
        return "?"


def _response_truncated(response, caller: str) -> bool:
    """True when the model hit the output-token cap (finish_reason=length;
    Anthropic surfaces stop_reason=max_tokens through some LiteLLM paths).

    Single-block rescue/polish calls must discard such responses: the text
    is cut mid-sentence, passes the emptiness/shape checks, and would be
    written into the final EPUB as silent content loss — worst for polish,
    which replaces an already-good draft. Callers return None so the rescue
    cascade (self-correct → plaintext → EPYX-UNTRANSLATED) or the
    keep-the-draft polish path engages instead.
    """
    finish = _get_finish_reason(response)
    if finish in ("length", "max_tokens"):
        logger.warning(
            "%s: response truncated at output cap (finish_reason=%s) — "
            "discarding partial text", caller, finish,
        )
        return True
    return False


# Reasoning share that earns a warning. The lower bar applies only when the
# reply was actually cut off — there, reasoning did not have to dominate to be
# part of why the answer did not fit. Neither number is tuned against a corpus;
# they bound "worth saying" and "noise", and the field case sat at 0.99.
_REASONING_BURN_SHARE = 0.5
_REASONING_BURN_SHARE_TRUNCATED = 0.15

# Reasoning share at which a TRUNCATED reply is treated as reasoning-bound, i.e.
# as something splitting the batch cannot fix (see _TruncatedBatch). Set high on
# purpose: the cost of a false positive is aborting a run that splitting would
# have rescued, and the case this exists for sat at 100.0% — the model wrote no
# translation whatsoever. Anything below this is treated as an over-long answer
# and still splits, which is the D-087 behaviour and is correct there.
_REASONING_BOUND_SHARE = 0.9


def _log_reasoning_burn(usage, completion_t, finish: str, model: str) -> None:
    """Warn when hidden reasoning tokens ate the output budget.

    FIELD REPORT (2026-08-11, OpenRouter preset → DeepSeek V4 Flash): three
    replies in one user's log came back at exactly completion_tokens=16000
    (`_MAX_OUTPUT_TOKENS`) while carrying 0, 3 333 and 11 014 characters of
    actual JSON. One of them produced NO content at all for a full output
    budget. The model was reasoning out loud, the reasoning counts against
    completion_tokens but never lands in `message.content`, so every batch
    truncated mid-JSON and fell into the split cascade (64 → 32+32 → 16+16),
    each split another full-latency request. Diagnosing it took character-per-
    token arithmetic across a 500 kB log, because this counter — which the
    provider was returning all along — was never read.

    Only Gemini and Anthropic have an off-lever here (`_translate_thinking_kwargs`);
    an OpenRouter id litellm doesn't recognise as reasoning-capable will drop
    `reasoning_effort` even if we sent it. So for those models this warning is
    the whole remedy: it names the cause and points at the lever the USER has.

    Deliberately a warning, not a cap change. Sizing the batch down from one
    book is exactly the reasoning D-361 rejected for the polish cap; the number
    to change, if any, has to come from measurement.
    """
    details = getattr(usage, "completion_tokens_details", None)
    reasoning_t = getattr(details, "reasoning_tokens", None) if details else None
    if not reasoning_t:
        return
    print(f"[Reasoning] reasoning_tokens={reasoning_t}")
    if not isinstance(completion_t, int) or completion_t <= 0:
        return
    share = reasoning_t / completion_t
    # Two thresholds, because "was it cut off" changes what counts as material.
    # A reply that fit is only worth flagging when reasoning DOMINATED the
    # budget; a reply that ran out of room is worth flagging as soon as
    # reasoning was a real part of why it ran out. A bare `finish == "length"`
    # would misattribute every oversized batch to reasoning, which is a
    # different problem with a different fix.
    threshold = (
        _REASONING_BURN_SHARE_TRUNCATED if finish == "length"
        else _REASONING_BURN_SHARE
    )
    if share >= threshold:
        logger.warning(
            "%s spent %d of %d output tokens (%.0f%%) on hidden reasoning%s. "
            "The translation itself has to fit in what's left — pick a model "
            "that doesn't reason before answering, or lower its reasoning "
            "setting, or expect batches to be cut off and re-done in smaller "
            "pieces (which is slower and costs more).",
            model, reasoning_t, completion_t, 100 * share,
            " and was then cut off at the output cap" if finish == "length" else "",
        )


def _log_response_diagnostics(
    response, caller: str, model: str, attempt: int = 1,
) -> None:
    """Print token usage, finish_reason and provider response headers.

    `attempt` is the rung of `_acompletion_with_backoff`'s ladder this response
    came back on — 1 for a first try, higher for a re-send. It is forwarded to
    `record_usage` and reaches nothing but `UsageAggregator.by_pass_kind`; it
    defaults so that the two ladder call sites are the only ones that must know
    about it.

    `finish_reason="length"` means the model hit the max_tokens ceiling and
    the output was cut off mid-stream — this is the smoking gun for
    "Could not extract JSON" on long batches. We flag it explicitly with
    "TRUNCATED" so it can't be missed when scanning the worker log.

    Side effect: updates `_LAST_HEADERS_BY_PROVIDER[provider]` for the
    model's provider so the next `_compute_adaptive_delay(model)` call sees
    the latest quota state for that provider only — without leaking it
    across to other providers' adaptive-delay decisions.
    """
    finish = _get_finish_reason(response)
    truncated_flag = " *** TRUNCATED (max_tokens hit) ***" if finish == "length" else ""
    try:
        usage = response.usage
        prompt_t = getattr(usage, "prompt_tokens", "?")
        completion_t = getattr(usage, "completion_tokens", "?")
        total_t = getattr(usage, "total_tokens", "?")
        print(
            f'[{time.time():.3f}] LLM response from {caller}: '
            f'finish_reason={finish} '
            f'prompt={prompt_t} completion={completion_t} total={total_t} tokens'
            f'{truncated_flag}'
        )
        _log_reasoning_burn(usage, completion_t, finish, model)
        # Anthropic prompt-caching counters. We need to distinguish three
        # cases — the previous version (which only printed on >0) made
        # "fields absent" indistinguishable from "fields present but zero",
        # which hid the real bug: Anthropic requires the system prompt to
        # exceed a per-model minimum (currently 2048 tokens on Haiku, 1024
        # on Sonnet/Opus) before it engages the ephemeral cache at all.
        has_creation = hasattr(usage, "cache_creation_input_tokens")
        has_read = hasattr(usage, "cache_read_input_tokens")
        if has_creation or has_read:
            cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0
            cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
            print(f"[Cache] creation={cache_creation} read={cache_read}")
            # Hint when caching plausibly should have engaged but didn't:
            # we sent cache_control, Anthropic acknowledged the fields, but
            # both counts are 0. Two possible causes:
            #   (a) Total prompt is small — whole prompt is below the minimum.
            #   (b) Total prompt is large — the cache_control'd portion (system
            #       prompt) is below the minimum even though the user message is
            #       large. Distinguish so the message isn't misleading.
            if cache_creation == 0 and cache_read == 0:
                prompt_t_int = prompt_t if isinstance(prompt_t, int) else 0
                # Conservative minimum across all models (Haiku 4.5 / Opus 4.5+).
                _CACHE_MIN = 4096
                if prompt_t_int > _CACHE_MIN:
                    logger.warning(
                        "Cache did not engage (creation=0 read=0) — the cache_control "
                        "prefix (system prompt) is likely below the per-model minimum "
                        "even though total prompt was %s tokens. "
                        "Anthropic thresholds: 4096 tokens (Haiku 4.5, Opus 4.5+), "
                        "2048 (Sonnet 4.6), 1024 (Sonnet 4.5/Opus 4/Sonnet 4).",
                        prompt_t_int,
                    )
                else:
                    logger.warning(
                        "Cache did not engage (creation=0 read=0) — prompt below "
                        "per-model minimum (%s tokens). "
                        "Anthropic thresholds: 4096 tokens (Haiku 4.5, Opus 4.5+), "
                        "2048 (Sonnet 4.6), 1024 (Sonnet 4.5/Opus 4/Sonnet 4).",
                        prompt_t_int,
                    )
        # OpenAI prompt-caching counter. Absent on non-OpenAI providers and
        # on OpenAI responses that predate the field; both cases default to 0.
        ptd = getattr(usage, "prompt_tokens_details", None)
        if ptd is not None:
            cached_t = int(getattr(ptd, "cached_tokens", 0) or 0)
            print(f"[Cache] cached_tokens={cached_t}")
    except Exception as exc:
        print(
            f'[{time.time():.3f}] Could not read usage from {caller} response '
            f'(finish_reason={finish}): {exc}{truncated_flag}'
        )

    # Aggregate the same usage block we just printed, into the per-job
    # ContextVar-bound aggregator. No-op when no aggregator is set
    # (legacy /api/test-llm route, ad-hoc scripts). Best-effort: a usage-
    # recording bug must never break the translation pipeline.
    from app.usage_aggregator import record_usage as _record_usage
    _record_usage(response, caller=caller, attempt=attempt)

    rate_headers = _extract_rate_limit_headers(response)
    if rate_headers:
        provider = _provider_from_model(model) if model else None
        if provider:
            bucket = _LAST_HEADERS_BY_PROVIDER.setdefault(provider, {})
            bucket.clear()
            bucket.update(rate_headers)
            compact = ", ".join(f"{k}={v}" for k, v in sorted(rate_headers.items()))
            # The MODEL is on the line because the ceiling belongs to it, not to
            # the account: one OpenAI key logged 30 000, 200 000, 500 000 and
            # 1 000 000 tokens/minute on the same day, a factor of 33 between
            # the smallest and largest. Without the model here those four
            # readings cannot be told apart afterwards, which is what made
            # RATE_LIMIT_CEILING_INVESTIGATION.md §3b measurable but §7
            # uncalibratable.
            print(f"[RateLimit provider={provider} model={model}] {compact}")
            # Persist the CEILING (never the remaining headroom) so the next
            # session starts knowing it. The probe in model_preflight seeds this
            # for a model never run before; this keeps it current afterwards,
            # including across a tier upgrade.
            try:
                from app.rate_limit_ceilings import remember as _remember_ceiling
                _remember_ceiling(model, rate_headers)
            except Exception:  # noqa: BLE001 — bookkeeping never breaks a run
                logger.debug("could not persist rate-limit ceiling for %s",
                             model, exc_info=True)
        else:
            logger.debug(
                "Skipping rate-limit-header storage: no model on call from %s",
                caller,
            )
    elif hasattr(response, "_hidden_params"):
        # Couldn't pick out any x-ratelimit-* headers — dump the raw container
        # so we can spot whatever Mistral is actually using and add it to the
        # matcher in _extract_rate_limit_headers.
        print(f"[Headers] {response._hidden_params}")


def _parse_retry_after_seconds(exc) -> float | None:
    """Read a Retry-After header off a provider exception.

    **Where the header lives.** litellm puts the provider's response headers on
    `exc.litellm_response_headers`; the `exc.response` it attaches is a
    placeholder whose headers are EMPTY. This function read only the second
    until 2026-09-11, so it returned None for every real error and the ladder
    never honoured a single Retry-After — measured on the wire, a 429 asking for
    90 s waited 11 s (scripts/diag/probe_custom_gateway_errors.py). `response`
    is still read second, for anything that did carry a real one.

    Accepts non-negative seconds, integer or decimal. HTTP-date form (RFC 7231)
    is intentionally rejected — providers vary in whether they use it at all,
    and the parsing complexity isn't worth it for a soft-hint header. Returns
    None when the header is missing or in any other shape.
    """
    for headers in (
        getattr(exc, "litellm_response_headers", None),
        getattr(getattr(exc, "response", None), "headers", None),
    ):
        try:
            raw = headers.get("retry-after") if headers is not None else None
            if raw is None and headers is not None:
                raw = headers.get("Retry-After")
            if raw is None:
                continue
            seconds = float(str(raw).strip())
        except (AttributeError, TypeError, ValueError):
            continue
        if seconds >= 0 and seconds == seconds:  # the second test drops NaN
            return seconds
    # No header: a structured error body carries the same hint, and a gateway
    # or a provider may send the body without the header. litellm keeps the
    # body only as message text, so it is read from there, last. Two spellings,
    # because two providers state it differently — see the patterns below.
    text = str(exc)
    for pattern in (_RETRY_AFTER_IN_BODY_RE, _RETRY_DELAY_IN_BODY_RE):
        match = pattern.search(text)
        if match:
            return float(match.group(1))
    return None


# Cloudflare's shape: `'retry_after': 120` on a 524, `60` on a 502 (a user's log).
_RETRY_AFTER_IN_BODY_RE = re.compile(r"""["']retry_after["']\s*:\s*([0-9]+(?:\.[0-9]+)?)""")

# GOOGLE's shape, and the reason this second pattern exists. A Gemini 429 carries
# its wait as a protobuf Duration inside `google.rpc.RetryInfo`:
#
#   {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "34s"}
#
# camelCase, quoted, and carrying its unit — so neither the header path above
# (Gemini sends no `Retry-After` at all) nor the snake_case bare-number pattern
# matches it. Until this was added, EVERY Gemini 429 fell through to the blind
# 10/30/60 s ladder, and that is the whole of Libyx's feedback from Google:
# Gemini sends no `x-ratelimit-*` headers either (`additional_headers: {}`,
# measured), so `_compute_adaptive_delay` has nothing to read and stays at
# `_DELAY_FAST`. Both channels were silent. See
# docs/GEMINI_FREE_TIER_INVESTIGATION.md §3.4.
#
# The unit is required, not optional: `retryDelay` is always a Duration, and
# demanding the `s` keeps a bare number under some other key from matching.
# Fractions are real (`"1.5s"`), and the value is capped by _RETRY_AFTER_CAP_S
# at the call site like every other hint.
_RETRY_DELAY_IN_BODY_RE = re.compile(
    r"""["']retryDelay["']\s*:\s*["']([0-9]+(?:\.[0-9]+)?)s["']""")


# ── OpenAI reasoning-model classification (single source of truth) ──────────
# Shared by the realtime path here and the batch submitters in
# batch_providers.py (which imports these). o-series (o3, o1, …) and the
# GPT-5.x family both use max_completion_tokens and reject a non-default
# temperature whenever reasoning is active. The batch submitters apply this
# classification when building JSONL; _acompletion_with_backoff applies it to
# every realtime call (translate, polish, critic, rescue) via
# _normalize_openai_reasoning_kwargs below.
_OPENAI_REASONING_RE = re.compile(r'^o\d')


_OPENAI_ROUTING_PREFIXES = ("openrouter/openai/", "openai/")


def _bare_openai_model(model: str) -> str:
    """Strip a leading OpenAI routing prefix and lowercase, so reasoning
    classification is prefix-agnostic. A prefixed id ('openai/gpt-5.4',
    'openai/o3') must classify identically to its bare form — otherwise the
    normalizer no-ops and temperature/max_tokens reach a reasoning model that
    rejects them (HTTP 400). Mirrors how _provider_from_model / pricing.py
    tolerate the prefix.

    'openrouter/openai/…' is stripped too: OpenRouter passes the request on to
    OpenAI, which rejects a non-default temperature exactly as it does on a
    direct call. Reported by a user who reached GPT-5.6 via the OpenRouter
    custom-id box and had to raise the slider to 1.0 to get the run to start.
    A `custom/` id is deliberately NOT stripped — a user's own server may host a
    model merely *named* after an OpenAI one, and that model may well accept
    temperature. The reactive fallback below covers it instead.
    """
    m = model.lower()
    for prefix in _OPENAI_ROUTING_PREFIXES:
        if m.startswith(prefix):
            return m[len(prefix):]
    return m


def _is_openai_reasoning_model(model: str) -> bool:
    """True for o-series models (o3, o1, o4-mini, ...) that use
    max_completion_tokens and do not accept a temperature parameter."""
    return bool(_OPENAI_REASONING_RE.match(_bare_openai_model(model)))


def _openai_uses_max_completion_tokens(model: str) -> bool:
    """True for OpenAI models that require max_completion_tokens (not max_tokens)
    AND reject a non-default temperature: o-series (o3, o1, …), GPT-5.x, GPT-6.

    GPT-4.1 and earlier use max_tokens and accept temperature. Sending
    max_tokens to GPT-5.x returns HTTP 400 unsupported_parameter (D-086), and
    GPT-6 answers the same 400 (measured, D-725).
    """
    bare = _bare_openai_model(model)
    return _is_openai_reasoning_model(bare) or bare.startswith(("gpt-5", "gpt-6"))


# ── GPT-6 past litellm's generic OpenAI config (D-725) ──────────────────────
# litellm 1.91.3 picks its GPT-5 handling by the SUBSTRING "gpt-5"
# (litellm/llms/openai/chat/gpt_5_transformation.py::is_model_gpt_5_model).
# GPT-5.6 got it for free; `gpt-6-*` falls through to the generic GPT-4.1-style
# config, which does two things to a reasoning model, both measured on real
# calls (scripts/diag/gpt6_effort_probe.py):
#
#   - raises UnsupportedParamsError on `reasoning_effort`, client-side — and
#     the D-689 fallback then DROPS the lever and retries, so the run would go
#     out at the API's default `medium`, never at the level the user chose;
#   - forwards `max_tokens` verbatim, which OpenAI rejects: "Unsupported
#     parameter: 'max_tokens' is not supported with this model. Use
#     'max_completion_tokens'".
#
# So for these ids we hand litellm the wire shape directly: the token cap
# already renamed, and `reasoning_effort` declared as allowed so it is
# forwarded untouched. Both are no-ops for a litellm that knows the model,
# which is what makes this safe to leave in place across a future bump.
_LITELLM_GENERIC_OPENAI_RE = re.compile(r"^gpt-6")


def _litellm_misroutes_openai_reasoning(model: str) -> bool:
    """True for OpenAI reasoning ids the pinned litellm treats as GPT-4.1."""
    return bool(_LITELLM_GENERIC_OPENAI_RE.match(_bare_openai_model(model)))


def _adapt_openai_kwargs_for_litellm(model: str, kwargs: dict) -> None:
    """In-place: the D-725 wire shape for a model litellm misroutes. No-op
    for every other model. Shared by the realtime choke point and the preflight
    probe, which bypasses it."""
    if not _litellm_misroutes_openai_reasoning(model):
        return
    if "max_tokens" in kwargs:
        kwargs.setdefault("max_completion_tokens", kwargs.pop("max_tokens"))
    if "reasoning_effort" in kwargs:
        allowed = list(kwargs.get("allowed_openai_params") or [])
        if "reasoning_effort" not in allowed:
            allowed.append("reasoning_effort")
        kwargs["allowed_openai_params"] = allowed


# ── The user-selectable reasoning level (OpenAI) ────────────────────────────
# Measured end to end in docs/OPENAI_REASONING_CHOICE_INVESTIGATION.md; every
# number below is from a real call, not from a table.
#
# THE UI VOCABULARY IS NARROWER THAN THE API'S, and each omission was measured:
#
#   `minimal`  does not exist on any model Libyx ships — rejected by OpenAI on
#              the 5.6 family and by litellm on the rest.
#   `medium`   is `low` wearing another name. Three runs each on gpt-5.6-sol:
#              low 46/83/97 reasoning tokens, medium 63/128/138. Full overlap,
#              no ordering. A control position that changes nothing is a control
#              that lies about what it does.
#   `xhigh`    fills the entire output cap with hidden reasoning and returns no
#              translation at all — 16 000 of 16 000 on both gpt-5.6-sol (via
#              extra_body, past litellm's gate) and gpt-5.4. litellm refuses it
#              on the 5.6 family; that refusal is protective and must not be
#              routed around.
_OPENAI_EFFORTS: tuple[str, ...] = ("off", "low", "high")
_OPENAI_DEFAULT_EFFORT = "low"

# UI level → the value OpenAI actually takes. `off` is `none`, which the whole
# GPT-5 family accepts and o3 does not — o3 cannot stop reasoning, but it is a
# 5.4-era model and so never reaches the high branch anyway.
_OPENAI_EFFORT_API = {"off": "none", "low": "low", "high": "high"}

# `high` MEANS SOMETHING DIFFERENT PER GENERATION, so it is gated per model
# rather than offered everywhere. Measured on the real translate prompt at full
# batch size (64 blocks of prose):
#
#   gpt-5.6 (sol/luna/terra)  12 successes in 12   ~350-2 100 reasoning tokens
#   gpt-6-sol                  3 successes in 3        93-177 reasoning tokens
#   gpt-6-luna                 3 successes in 3     1 194-3 289 reasoning tokens
#   gpt-5.5                    1 success  in 2     3 570 when it worked
#   gpt-5.4                    1 success  in 4     8 612 when it worked
#   gpt-5.4-mini               0 successes in 2
#
# Same word, four times the depth on the older generation. And the failures are
# not near-misses that more headroom would fix: gpt-5.5 burned the whole cap on
# a run whose successful twin used only 3 570 tokens, i.e. the model sometimes
# does not stop. Only 5.6 and the two GPT-6 models measured (D-725) are offered
# the level — named, not `gpt-6` wholesale, because a model nobody has measured
# is exactly what this gate exists to keep out.
_OPENAI_HIGH_RE = re.compile(r"^(gpt-5\.6|gpt-6-sol|gpt-6-luna|gpt-6\.1-sol|gpt-6\.2-sol)")

# OpenAI reasoning models with no `none` level (D-728). gpt-6.1-sol answers
# `reasoning_effort="none"` with 400 "Supported values are: 'low', 'medium',
# 'high', and 'xhigh'" — measured 2026-10-26 — and a saved "Off" would kill the
# job on its first call. Named, like the high set: the next model is probed.
# gpt-6.2-sol: the same 400, same four levels (probed 2026-11-24, D-731).
_OPENAI_NO_NONE: frozenset[str] = frozenset({"gpt-6.1-sol", "gpt-6.2-sol"})


def _openai_high_allowed(model: str) -> bool:
    """True for the models `high` was measured safe on — GPT-5.6, GPT-6 Sol/Luna."""
    return bool(_OPENAI_HIGH_RE.match(_bare_openai_model(model)))


def _openai_off_allowed(model: str) -> bool:
    """True for models that accept `reasoning_effort="none"`.

    The whole GPT-5 family does. **o-series does not** — o3 answers
    `Unsupported value: 'reasoning_effort' does not support 'none'`, measured, a
    real 400 that fails the job rather than degrading. o3 reasons or it does not
    run; its floor is `low`, which is also its default here.

    Without this an "Off" saved from a GPT-5 run would kill the next run the
    moment the user switched to o3 — the level travels with the job, not with
    the model.

    Nor does gpt-6.1-sol (D-728, `_OPENAI_NO_NONE`): low is its floor."""
    if _bare_openai_model(model) in _OPENAI_NO_NONE:
        return False
    return not _is_openai_reasoning_model(model)


# WHY A CONTEXTVAR — the same shape `_deepseek_effort` uses, and for the same
# reason: the choice belongs to the JOB but is read deep inside prompt building,
# and threading a parameter from the job to every call site would touch every
# signature in between. Each sidecar job runs in its own asyncio task, so the
# binding cannot leak between jobs (see `_bind_openai_effort` in cli/sidecar.py).
_openai_effort: contextvars.ContextVar[str] = contextvars.ContextVar(
    "libyx_openai_effort", default=_OPENAI_DEFAULT_EFFORT,
)


def set_openai_effort(value: str | None) -> contextvars.Token:
    """Declare the reasoning level OpenAI models translate at for the work about
    to run. `None`, "" and anything unrecognised mean the default (`low`) — a
    payload from an older frontend, or a typo, must never raise the level by
    accident. Returns the token for `_openai_effort.reset(...)`."""
    level = (value or "").strip().lower()
    if level not in _OPENAI_EFFORTS:
        if level:
            logger.warning(
                "Unknown OpenAI reasoning level %r — falling back to %r",
                value, _OPENAI_DEFAULT_EFFORT,
            )
        level = _OPENAI_DEFAULT_EFFORT
    return _openai_effort.set(level)


def openai_effort() -> str:
    """The level OpenAI translates at in the current job. `low` — today's pin —
    unless a job set otherwise."""
    return _openai_effort.get()


def _openai_reasoning_effort(model: str, *, pass_kind: str = "other") -> str | None:
    """The `reasoning_effort` to send for this model on this pass.

    Returns None for non-reasoning models (gpt-4.1, …) so the caller omits the
    parameter rather than sending a value they would reject.

    `pass_kind` DEFAULTS TO THE PINNED BEHAVIOUR, and the polarity is the whole
    safety argument. Only `pass_kind="translate"` reads the user's choice;
    everything else — glossary, polish, critic, rescue, and any future caller
    that does not know this parameter exists — keeps D-085's `low`. A caller who
    forgets gets today's behaviour, never a raised level.
    -
    Two passes are excluded on measurements, not on caution:
    -
    **Glossary.** The value is injected in `_acompletion_with_backoff`, the one
    choke point every realtime call passes, so a naive knob would reach the
    extraction chain. D-371 measured what that does on DeepSeek: two stages of
    the chain returned nothing at all, the retry could not have succeeded, and
    the job produced no glossary.
    -
    **Polish.** Same model, same chapter, same 64 blocks, only the system prompt
    differs (3 442 chars vs 4 922) — and gpt-5.6-sol goes from 12 successes in 12
    on translate to burning the whole cap on both polish calls. A measurement on
    one pass does not transfer to another; `_extraction_thinking_kwargs` says so
    for Gemini and this is the OpenAI instance of it.
    """
    if not _openai_uses_max_completion_tokens(model):
        return None
    if pass_kind != "translate":
        return _OPENAI_DEFAULT_EFFORT
    level = openai_effort()
    # Both gates degrade to the default rather than failing. They are safety
    # floors, not error paths: the level is saved per user and travels with the
    # JOB, so it will routinely meet a model it was not chosen for, and the run
    # must survive that. A level the model would reject is a dead job —
    # `UnsupportedParamsError` subclasses `BadRequestError`, is not in
    # `_PROVIDER_ERRORS`, and is never retried.
    if level == "high" and not _openai_high_allowed(model):
        level = _OPENAI_DEFAULT_EFFORT
    if level == "off" and not _openai_off_allowed(model):
        level = _OPENAI_DEFAULT_EFFORT
    return _OPENAI_EFFORT_API[level]


def _normalize_openai_reasoning_kwargs(model: str, kwargs: dict) -> None:
    """In-place: make `kwargs` safe for OpenAI reasoning models (o-series +
    GPT-5.x) on the realtime path. These reject a non-default temperature (and
    top_p) whenever reasoning is active — litellm raises for o-series but
    silently forwards temperature for GPT-5.x, so OpenAI 400s at runtime. Strip
    both sampling params and pin reasoning_effort='low', mirroring the batch
    submitters in batch_providers.py. No-op for every other provider/model.
    litellm already maps max_tokens→max_completion_tokens for these models, so
    the token cap is left untouched.
    """
    if not _openai_uses_max_completion_tokens(model):
        return
    kwargs.pop("temperature", None)
    kwargs.pop("top_p", None)
    eff = _openai_reasoning_effort(model)
    if eff is not None:
        kwargs.setdefault("reasoning_effort", eff)
    _adapt_openai_kwargs_for_litellm(model, kwargs)


# ── Provider-rejected sampling params (reactive, id-agnostic) ──────────────
# The predicates above classify by model id, which only reaches ids we can read.
# `gpt-5.6-sol` is recognised; `custom/gpt-5.6-sol` — the same model behind a
# user's own OpenAI-compatible proxy — is not, and deliberately cannot be (see
# _bare_openai_model). So the id-based strip keeps what it covers and this
# reactive fallback handles the rest: the provider names the offending parameter
# in its 400, we drop that parameter and retry the call once. Model-agnostic, so
# it also covers a model that starts refusing the field after this was written.
_SAMPLING_PARAMS = ("temperature", "top_p")

# Substrings that mark a 400 as "this parameter is refused" rather than "this
# value is out of range" or any other bad request. Matched case-insensitively
# against the whole message, and only ever acted on together with a parameter
# name from _SAMPLING_PARAMS — so the max_tokens/max_completion_tokens 400
# ("Unsupported parameter: 'max_tokens' is not supported with this model")
# matches a marker but names no sampling param, and is left to propagate.
_PARAM_REJECTION_MARKERS = (
    "unsupported",       # OpenAI: "Unsupported value: 'temperature' does not…"
    "does not support",
    "not supported",
    "only the default",  # "…Only the default (1) is supported."
    "deprecated",        # Anthropic's wording on its retired temperature field
)


def _rejected_sampling_params(message: str) -> tuple[str, ...]:
    """The sampling params a provider's error text says it refuses.

    Pure string work so it is testable without a provider: returns () unless the
    message both carries a rejection marker AND names a sampling parameter.
    """
    low = message.lower()
    if not any(marker in low for marker in _PARAM_REJECTION_MARKERS):
        return ()
    return tuple(p for p in _SAMPLING_PARAMS if p in low)


def _is_bad_request(exc: BaseException) -> bool:
    """True for a provider 400, without importing litellm's exception types.

    Matched on the HTTP status when the exception carries one, else on the class
    name — litellm raises BadRequestError and its UnsupportedParamsError
    subclass, and a raw openai.BadRequestError can surface through a custom
    endpoint. Name-matching keeps this unit-testable with a plain stub.
    """
    if getattr(exc, "status_code", None) == 400:
        return True
    name = type(exc).__name__
    return "BadRequest" in name or "UnsupportedParams" in name


# What a provider has already told us it refuses, keyed by model id, so the
# wasted round-trip happens once per model per process instead of once per
# chapter. Process-local by design: it is a cache of an observation, never a
# persisted claim about a model.
_LEARNED_UNSUPPORTED_PARAMS: dict[str, set[str]] = {}


# ── json_schema → json_object downgrade (custom endpoints only) ────────────
# Most models behind a user's own endpoint cannot do schema-constrained output.
# Groq answers 400 "This model does not support response format `json_schema`"
# for 6 of the 8 chat models it serves, which killed the glossary before any
# book text was translated. They do support `json_object`.
#
# The downgrade is NOT a straight parameter swap, and this is the whole reason
# it is written out here rather than folded into _drop_rejected_sampling_params.
# Measured on real Pass 1a (docs/JSON_OBJECT_FALLBACK_INVESTIGATION.md §4):
# swapping json_schema for json_object alone FAILED 2/2 — the model returns
# well-formed JSON in a shape it invents (`NAMES` holding objects where the
# schema says `names` holding strings), and the self-correction retry does not
# recover it. json_schema mode was carrying the schema implicitly; drop it and
# the schema has to be stated somewhere. Restated in the prompt, the same model
# validated 3/3, and Pass 1b's much larger voice schema validated first try.
#
# Gated to custom ids AND DeepSeek, and the second one was added only after the
# provider was measured refusing (docs/DEEPSEEK_PROVIDER_INVESTIGATION.md §9.2).
# Every OTHER built-in model in the picker supports json_schema — otherwise the
# glossary would never have worked — so a fully ungated version would be dormant,
# and the one way it could wake is an unexpected 400 from litellm's Anthropic
# adapter, which converts response_format into a tool call with two distinct
# output modes (see app/glossary.py _extract_json_payload). That is still not a
# path to widen on reflex; widen it per provider, with a measurement.
_JSON_SCHEMA_REFUSAL_MARKERS = (
    "does not support response format",
    "response_format of type 'json_schema'",
    "response_format` of type `json_schema",
    "json_schema is not supported",
    "unsupported response format",
    # DeepSeek, verbatim: {"error":{"message":"This response_format type is
    # unavailable now", ...}}. It says "unavailable", not "unsupported", so it
    # matched NONE of the five markers above — the refusal was real and the
    # recovery was unreachable. Both halves had to change: this marker and the
    # gate in _apply_json_object_downgrade. Fixing one alone still fails, and
    # goes green in any test that only covers that one.
    "response_format type is unavailable",
)

# The instruction that replaces what json_schema mode used to enforce. Appended
# to the LAST USER message, never to the system prompt: the system message is
# what carries cache_control (_build_system_message), so writing there would
# move a cached prefix. The gate HAS since widened (DeepSeek), and the rule is
# what made that safe: neither a custom id nor a DeepSeek id gets cache_control
# — _build_system_message falls through to a plain string for both — and
# DeepSeek's automatic prefix cache keys on the system prefix, which this never
# touches.
_SCHEMA_IN_PROMPT_INSTRUCTION = (
    "\n\nReturn a single JSON object that conforms EXACTLY to this JSON "
    "Schema. Use these exact top-level key names and value types; do not "
    "rename, uppercase, or restructure them.\n"
)

# Models observed to refuse json_schema, so the wasted 400 happens once per
# model per process. Same process-local contract as _LEARNED_UNSUPPORTED_PARAMS:
# an observation, never a persisted claim.
_LEARNED_NO_JSON_SCHEMA: set[str] = set()


def _refuses_json_schema(message: str) -> bool:
    """True when a provider's error text says it will not do json_schema.

    Pure string work, so it is testable without a provider. Deliberately
    narrower than _PARAM_REJECTION_MARKERS: that set matches any "unsupported"
    wording, and a 400 about max_tokens must not trigger a format downgrade.
    """
    low = message.lower()
    return any(marker.lower() in low for marker in _JSON_SCHEMA_REFUSAL_MARKERS)


def _schema_downgrade_eligible(model: str) -> bool:
    """True for models this downgrade is allowed to rewrite.

    Custom endpoints (most models behind a user's own server cannot do
    schema-constrained output) and DeepSeek, whose API answers 400 "This
    response_format type is unavailable now" for json_schema on both V4 models
    while accepting json_object.

    DeepSeek is named rather than covered by a broad "any 400" rule because the
    downgrade is not free: it moves the schema into the LAST USER message, and
    on a provider whose json_schema actually works that would be a silent
    prompt change. Measured on DeepSeek (§9.2): plain json_object without the
    schema in the prompt produced a model-invented shape 3/3 times; with the
    schema restated it conformed 3/3. So the rewrite is what makes DeepSeek
    usable for the glossary at all — and is also why it must not fire wider.
    """
    return is_custom_model(model) or _provider_from_model(model) == "deepseek"


def _apply_json_object_downgrade(kwargs: dict) -> bool:
    """In place: json_schema → json_object, with the schema moved into the prompt.

    Returns False (and changes nothing) unless this is an eligible model (see
    _schema_downgrade_eligible) whose call actually carries a json_schema
    response_format — so a repeat call, an unaffected built-in model, or a call
    with no structured output is a no-op.
    """
    if not _schema_downgrade_eligible(kwargs.get("model", "")):
        return False
    rf = kwargs.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") != "json_schema":
        return False
    schema = (rf.get("json_schema") or {}).get("schema")
    if not schema:
        return False
    messages = kwargs.get("messages")
    if not isinstance(messages, list):
        return False
    # Last user message, so a self-correction retry (which appends assistant +
    # user turns) still carries the schema on the turn the model answers.
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            messages[i] = dict(msg, content=(
                msg["content"] + _SCHEMA_IN_PROMPT_INSTRUCTION
                + json.dumps(schema, ensure_ascii=False)))
            kwargs["response_format"] = {"type": "json_object"}
            return True
    return False


def _downgrade_response_format(exc: BaseException, kwargs: dict) -> bool:
    """Handle a 400 that refuses json_schema. True when a retry is worth making."""
    if not _is_bad_request(exc) or not _refuses_json_schema(str(exc)):
        return False
    if not _apply_json_object_downgrade(kwargs):
        return False
    _LEARNED_NO_JSON_SCHEMA.add(kwargs.get("model", ""))
    return True


# Google's quota name for cachedContents *storage*. On a free-tier key it is a
# hard zero ("limit=0"), so explicit context caching does not exist there at all
# — the create call 429s before generateContent is ever reached, and the whole
# run dies without translating a line (session 204, user report).
#
# Deliberately narrow. A generic 429 marker here would strip cache_control on an
# ordinary per-minute rate limit, silently costing a PAID user their cache: on
# gemini-3.5-flash-lite the cached prefix bills at 3e-08 against 3e-07, and
# dropping it measured +82% on input / +7-21% on the call
# (docs/GEMINI_FREE_TIER_CACHE_INVESTIGATION.md §9). This string only appears on
# the cachedContents quota, so a paid key never reaches the downgrade.
_CONTEXT_CACHE_QUOTA_MARKERS = (
    "totalcachedcontentstoragetokens",
    "cachedcontentstoragetokens",
)

# Models whose key cannot store context caches, so the wasted 429 happens once
# per model per process. Same process-local contract as _LEARNED_NO_JSON_SCHEMA:
# an observation about this key, never a persisted claim about the model.
_LEARNED_NO_CONTEXT_CACHE: set[str] = set()


def _is_context_cache_quota_error(exc: BaseException) -> bool:
    """True when a provider refuses to *store* a context cache.

    Pure string work, so it is testable without a provider.
    """
    low = str(exc).lower()
    return any(marker in low for marker in _CONTEXT_CACHE_QUOTA_MARKERS)


def _strip_cache_control(kwargs: dict) -> bool:
    """Remove every cache_control marker from the request, in place.

    Returns True when something was actually removed — False means a retry
    would fail identically, so the caller must not make one.

    Removing the marker is enough to disable Gemini context caching entirely:
    litellm's separate_cached_messages then returns an empty cached list and
    async_check_and_create_cache early-returns without touching cachedContents.

    The *padding* is deliberately left in place. `_CACHE_PADDING` is not filler
    despite the name — it is literary-translation guidance (voice and register,
    clause length, numbers and dates), so dropping it would change the prompt
    semantically. Cutting it would save a free-tier key ~1637 tokens of quota
    per call, but that is an unmeasured quality change and belongs to its own
    experiment, not to a fix for a 429.
    """
    removed = False
    for msg in kwargs.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.pop("cache_control", None) is not None:
                removed = True
    return removed


def _disable_context_cache(exc: BaseException, kwargs: dict) -> bool:
    """Handle a 429 that refuses cache storage. True when a retry is worth making."""
    if not _is_context_cache_quota_error(exc):
        return False
    if not _strip_cache_control(kwargs):
        return False
    _LEARNED_NO_CONTEXT_CACHE.add(kwargs.get("model", ""))
    return True


def _drop_rejected_sampling_params(exc: BaseException, kwargs: dict) -> tuple[str, ...]:
    """Remove, in place, the sampling params `exc` says the provider refuses.

    Returns what was actually removed. Empty means "do not retry": either this
    is not a parameter rejection, or the params it names were not in the call,
    and a retry would fail identically.
    """
    if not _is_bad_request(exc):
        return ()
    dropped = tuple(p for p in _rejected_sampling_params(str(exc)) if p in kwargs)
    for param in dropped:
        kwargs.pop(param)
    if dropped:
        _LEARNED_UNSUPPORTED_PARAMS.setdefault(
            kwargs.get("model", ""), set()
        ).update(dropped)
    return dropped


# ── Client-side refusals (D-689) ────────────────────────────────────────────
# litellm checks a request's parameters against its own model map BEFORE
# sending, and on the openai route a custom endpoint uses, a model it does not
# know gets the plain OpenAI list — so it raises `UnsupportedParamsError` for a
# lever like `reasoning_effort` without a single byte reaching the server
# (measured: zero requests). Nothing was sent and nothing billed, which is what
# makes dropping the named parameter and asking again safe.
#
# An allowlist, not "whatever it names": these are levers whose absence changes
# how the model thinks or samples, never how large or how shaped the reply is.
# litellm naming `max_tokens` or `response_format` propagates untouched.
_CLIENT_DROPPABLE_PARAMS = ("reasoning_effort", "thinking", "temperature", "top_p")
_CLIENT_REFUSED_LIST_RE = re.compile(r"does not support parameters:\s*\[([^\]]*)\]")


def _client_refused_params(exc: BaseException) -> tuple[str, ...]:
    """The droppable params a client-side `UnsupportedParamsError` names."""
    if "UnsupportedParams" not in type(exc).__name__:
        return ()
    listed = _CLIENT_REFUSED_LIST_RE.search(str(exc))
    if listed is None:
        return ()
    names = re.findall(r"""['"]([A-Za-z_]+)['"]""", listed.group(1))
    return tuple(n for n in names if n in _CLIENT_DROPPABLE_PARAMS)


def _drop_client_refused_params(exc: BaseException, kwargs: dict) -> tuple[str, ...]:
    """Remove, in place, what litellm refused client-side; learn it per model.

    The twin of `_drop_rejected_sampling_params`, which reads a SERVER's 400 and
    only knows the two sampling params. Returns what was removed; empty means
    do not retry.
    """
    dropped = tuple(p for p in _client_refused_params(exc) if p in kwargs)
    for param in dropped:
        kwargs.pop(param)
    if dropped:
        _LEARNED_UNSUPPORTED_PARAMS.setdefault(
            kwargs.get("model", ""), set()
        ).update(dropped)
    return dropped


# ── An HTTP 200 that is an error (D-689) ────────────────────────────────────
# A proxy in front of a custom endpoint answered 200 with an OpenAI-shaped reply
# whose content was `Execution error` — a user's log. A plain-text 200 already
# fails inside litellm (measured: InternalServerError, retried); this shape does
# not, and was read as a malformed model answer.
#
# What tells it apart, measured: NOT the usage alone — a genuine reply from a
# server that omits usage also reads 0/0 after litellm. It is all of: the call
# expected JSON, the text is short, it has no `{` or `[` anywhere, and the
# server counted no tokens. A model asked for JSON that answers with one short
# bare line and no counted prompt is not answering.
_ERROR_REPLY_MAX_CHARS = 64


def _error_text_reply(response) -> str | None:
    """The reply's text when it looks like a proxy's error line, else None."""
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return None
    if not isinstance(content, str):
        return None
    text = content.strip()
    if not text or len(text) > _ERROR_REPLY_MAX_CHARS or "{" in text or "[" in text:
        return None
    usage = getattr(response, "usage", None)
    for field_name in ("prompt_tokens", "completion_tokens"):
        value = getattr(usage, field_name, None) if usage is not None else None
        if value not in (0, None):
            return None
    return text


def _raise_if_error_text_reply(response, model: str, expects_json: bool, litellm_module) -> None:
    """Turn a proxy's 200 error line into a provider fault the ladder retries.

    Custom endpoints only, and only on a call that expected JSON: a built-in
    provider does not do this, and a free-text call (a one-word paragraph
    action) can legitimately answer with a short bare line.
    """
    if not expects_json or not is_custom_model(model):
        return
    text = _error_text_reply(response)
    if text is None:
        return
    raise litellm_module.ServiceUnavailableError(
        message=f"the endpoint answered HTTP 200 with {text!r} instead of a reply",
        llm_provider=CUSTOM_PROVIDER, model=model,
    )


# ── Gemini 4+: per-model capabilities (D-727) ────────────────────────────
# Everything below this block decides Gemini behaviour by asking whether the id
# contains "gemini-3". Argon is the first Gemini that answers no — and every one
# of those branches then does the wrong thing for it (measured 2026-10-20,
# docs/GEMINI_4_ARGON_INVESTIGATION.md):
#
#   * litellm 1.91.3 refuses `reasoning_effort` / `thinking` for a non-gemini-3
#     id (UnsupportedParamsError), and if the id were registered as reasoning it
#     would map them to `thinkingBudget` — the field Google is deprecating. A raw
#     `thinkingConfig={"thinkingLevel": L}` kwarg passes straight through and is
#     honoured (2 489 thought tokens at `high` vs 0 plain). That is the lever.
#   * the output ceiling is 32 768. Above it realtime answers
#     finishReason=CONTINUATION, which litellm maps to "stop" — a cut-off chapter
#     reads as complete — and a batch holding one such request is refused whole.
#   * temperature / top_p are accepted and ignored (three calls at 0.0 gave
#     three different answers); Google says later models will 400 on them.
#
# A model listed here is answered from its row; every other id falls through to
# the existing gemini-3 / 2.5 logic untouched, so 3.x stays byte-identical.
# A model joins after a probe (scripts/diag/gemini4_argon_probe.py), not before.
@dataclass(frozen=True)
class GeminiCaps:
    output_ceiling: int            # the model's hard output cap, in tokens
    levels: tuple[str, ...]        # thinkingLevel values it accepts
    floor: str                     # the lowest level it accepts (never `minimal` here)
    sampling: bool                 # False = temperature/top_p/top_k ignored → strip
    critic_level: str | None = None  # None = the reviewer runs at the model's default


_GEMINI_CAPS: dict[str, GeminiCaps] = {
    # translate, 24 blocks: default/low/medium 0 thought tokens, high 1 623-2 137;
    # `minimal` 400 realtime and per-request error in batch.
    "gemini-4-argon": GeminiCaps(output_ceiling=32768,
                                 levels=("low", "medium", "high"),
                                 floor="low", sampling=False),
    # 2026-12-22, translate: 12 plain blocks cost 0 thought tokens at `low` on
    # both. Helium is not reliably quiet there, though: one short paragraph ran
    # 0-426 (plain) and 799-1 007 (literary), and `minimal` was hardly better
    # (0-336, 600-813), so it is asked by `low` like its siblings. Sampling is
    # stripped on Google's word for the generation, not on a measurement here.
    "gemini-4-carbon": GeminiCaps(output_ceiling=32768,
                                  levels=("low", "medium", "high"),
                                  floor="low", sampling=False),
    # Its default is `high`, and thinking shares the reviewer's 8 192-token cap,
    # so an uncapped review of a long chapter risks a cut-off, paid-for answer.
    "gemini-helium": GeminiCaps(output_ceiling=65536,
                                levels=("low", "medium", "high"),
                                floor="low", sampling=False, critic_level="low"),
}


def gemini_caps(model: str) -> GeminiCaps | None:
    """The capability row for a native Gemini id, or None (custom endpoints and
    OpenRouter never match — `_bare_gemini_model` keeps their prefix)."""
    if is_custom_model(model):
        return None
    return _GEMINI_CAPS.get(_bare_gemini_model(model))


def gemini_thinking_lever(model: str, level: str) -> dict:
    """The kwargs that ask `model` for thinking `level` through litellm.

    A caps model gets the raw `thinkingConfig` (see the block above); every
    other Gemini keeps `reasoning_effort`, which litellm maps for gemini-3."""
    caps = gemini_caps(model)
    if caps is not None:
        if level not in caps.levels:
            level = caps.floor
        return {"thinkingConfig": {"thinkingLevel": level}}
    return {"reasoning_effort": level}


def model_output_ceiling(model: str) -> int | None:
    """The model's own hard output cap when it is lower than what Libyx asks
    for anywhere, else None. Asking above it is not a soft overrun on every
    provider — on Argon it is a silent truncation or a refused batch."""
    caps = gemini_caps(model)
    return caps.output_ceiling if caps is not None else None


def critic_thinking_kwargs(model: str) -> dict:
    """The reviewer's thinking level. `{}` — the provider's default — for every
    model but those whose row names one (`GeminiCaps.critic_level`, D-733)."""
    if mistral_always_reasons(model):
        # Its thinking shares the reviewer's 8 192-token reply (D-737).
        return _mistral_low_thinking(model)
    caps = gemini_caps(model)
    if caps is None or caps.critic_level is None:
        return {}
    return gemini_thinking_lever(model, caps.critic_level)


def mistral_always_reasons(model: str) -> bool:
    """True for native Mistral Large, whose `-latest` alias is Large 4 (D-737).

    It reasons on every call and refuses `none`. Large 3 (`-2512`) does not
    reason and is not matched; nor is somebody else's server or gateway.
    """
    bare = (model or "").strip().lower().removeprefix("mistral/")
    return bare == "mistral-large-latest" or bare.startswith("mistral-large-4")


def _mistral_low_thinking(model: str) -> dict:
    """`low`, the floor. In `extra_body` because litellm 1.91.3 refuses the plain
    kwarg for every Mistral id but magistral (UnsupportedParamsError)."""
    if not mistral_always_reasons(model):
        return {}
    return {"extra_body": {"reasoning_effort": "low"}}


def gemini_ignores_sampling(model: str) -> bool:
    caps = gemini_caps(model)
    return caps is not None and not caps.sampling


def _gemini_low_thinking(model: str) -> dict:
    """`reasoning_effort` kwargs to cap Gemini thinking on translate/polish calls.

    Translation is a transform task; extended thinking gives no reliable quality
    gain and a *measured small loss* (ICML 2026 "Unlocking Reasoning … for MT":
    Gemini-2.5-Flash 79.9→78.6 XCOMET-XL with reasoning on; the traces are linear
    and non-revising, so the extra tokens add drift, not exploration), while
    inflating cost (thinking bills as output) and latency (~10–25× time-to-first-
    token). So we cap thinking low across the whole Gemini fleet on translate +
    polish. Critic is deliberately NOT capped (it benefits from thinking),
    except where `critic_thinking_kwargs` says so.

    The glossary path applies this too, since session 210 — `glossary.py`'s
    `_call_json_schema` passes it on every EXTRACTION call and Pass 1b opts out.
    This paragraph used to say "glossary doesn't route through
    `_acompletion_with_backoff`", which was false: it does, and has. The claim
    was load-bearing — it is why the cap was never wired there — and the cost of
    the omission was measured at 3.0× output tokens on `gemini-3.6-flash`.

    - Gemini-3 (Pro/Flash/Flash-Lite): `reasoning_effort="low"` → litellm 1.83.14
      maps it to a HARD `thinkingConfig{thinkingLevel:'low'}` (Gemini-3's lever;
      it treats `thinking_budget` as a soft allowance and ignores it — D-163).
    - Gemini 2.5 Pro: `"low"` → numeric `thinkingBudget=1024`. 2.5 Pro can't
      disable thinking (floor 128), so "low" not "none"; this trims the dynamic
      ~8192-token default to a low fixed budget.
    - Gemini 2.5 Flash/Flash-Lite: `"none"` → `thinkingBudget=0` (off). The speed
      tier gains nothing from thinking on translation; matches the batch path.

    The batch path enforces the same caps via `_gemini_thinking_config`
    (google-SDK `ThinkingConfig`) — this sentence was an unchecked claim until
    D-241, and false for gemini-3 Flash the whole time. It is now gated by
    `tests/test_gemini3_thinking_cap.py::
    test_batch_and_realtime_agree_for_every_gemini_in_the_picker`, which walks
    the live model registry rather than a hardcoded list. Empty dict for
    non-Gemini models (Anthropic / Mistral / OpenAI), a no-op there.
    See D-165/D-166.
    """
    # Never on the user's own endpoint. The match below is on the NAME, and a
    # custom id is not the provider its name suggests (custom_endpoint.py §1):
    # `custom/gemini-3.5-flash` behind a proxy got this lever, litellm refused it
    # client-side for an unknown openai-route model, and every call died — a
    # user's log, three glossary jobs in a row (D-689).
    if is_custom_model(model):
        return {}
    if gemini_caps(model) is not None:
        return gemini_thinking_lever(model, "low")
    m = model.lower()
    if "gemini-3" in m:
        return {"reasoning_effort": "low"}
    if "gemini-2.5" in m:
        return {"reasoning_effort": "low" if "pro" in m else "none"}
    return {}


# ── Gemini thinking level: the user's choice, on ONE model (D-684) ────────
# Gemini 3.8 Flash takes `thinking_level` low / medium / high and REJECTS
# minimal — 400 "Thinking level MINIMAL is not supported for this model",
# measured 2026-09-10. The level is offered to the user on the translate pass,
# the same shape as the OpenAI control: polish, rescue, the glossary and the
# critic keep their pins whatever this says.
#
# D-538 declined a Gemini control on the ICML measurement quoted in
# `_gemini_low_thinking` above. This one exists because the maintainer asked
# for it with that on the table; the default stays `low`, so nobody who never
# opens the control sees any change, and the copy states what raising it costs
# rather than what it does to quality — neither direction is measured on 3.8.
#
# ONE model, not the Gemini 3 fleet, and deliberately: each generation has
# disagreed with the last about which levers it accepts (D-241 was
# `thinking_budget=0`, this one is `minimal`), so a model joins the set after a
# probe says what it accepts, not before.
_GEMINI_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
_GEMINI_DEFAULT_EFFORT = "low"
# Argon left the picker for Carbon (D-732) but a job saved with it still runs.
_GEMINI_CHOICE_MODELS: frozenset[str] = frozenset({
    "gemini-3.8-flash", "gemini-4-argon", "gemini-4-carbon", "gemini-helium"})

# Models whose floor is `low` rather than `minimal`. litellm turns
# `reasoning_effort="none"` into MINIMAL for any id containing "flash" and
# "gemini-3" (`_map_reasoning_effort_to_thinking_level`), so without this set
# every extraction call on 3.8 Flash — glossary, chapter detection, paragraph
# actions — would 400. A superset of nothing yet but kept separate from the
# choice set: accepting a level and offering a level are different claims.
_GEMINI_REJECTS_MINIMAL: frozenset[str] = frozenset({
    "gemini-3.8-flash", "gemini-4-argon", "gemini-4-carbon"})


def _bare_gemini_model(model: str) -> str:
    """Lowercase and strip the native `gemini/` prefix. OpenRouter-hosted
    Gemini keeps its prefix and so matches nothing here: the level is sent
    through the native provider only."""
    m = (model or "").strip().lower()
    return m[len("gemini/"):] if m.startswith("gemini/") else m


def _gemini_choice_allowed(model: str) -> bool:
    """True for the model the user's Gemini thinking level reaches."""
    return _bare_gemini_model(model) in _GEMINI_CHOICE_MODELS


def _gemini_rejects_minimal(model: str) -> bool:
    """True for Gemini models that 400 on `thinking_level=minimal`."""
    return _bare_gemini_model(model) in _GEMINI_REJECTS_MINIMAL


# WHY A CONTEXTVAR — the same shape and reason as `_openai_effort` and
# `_anthropic_thinking`: the choice belongs to the JOB but is read deep inside
# request building. Bound once per job task in cli/sidecar.py.
_gemini_effort: contextvars.ContextVar[str] = contextvars.ContextVar(
    "libyx_gemini_effort", default=_GEMINI_DEFAULT_EFFORT,
)


def set_gemini_effort(value: object) -> contextvars.Token:
    """Declare the thinking level Gemini 3.8 Flash translates at for the work
    about to run. `None`, "" and anything unrecognised mean `low` — which is
    also what every Gemini 3 translate call sent before the setting existed, so
    an older frontend's payload changes nothing. Returns the reset token."""
    level = str(value or "").strip().lower()
    if level not in _GEMINI_EFFORTS:
        if level:
            logger.warning(
                "Unknown Gemini thinking level %r — falling back to %r",
                value, _GEMINI_DEFAULT_EFFORT,
            )
        level = _GEMINI_DEFAULT_EFFORT
    return _gemini_effort.set(level)


def gemini_effort() -> str:
    """The level Gemini 3.8 Flash translates at in the current job."""
    return _gemini_effort.get()


def _gemini_translate_effort(model: str) -> str | None:
    """The thinking level to send on the TRANSLATE pass, or None when the
    user's choice does not reach this model (every other model keeps
    `_gemini_low_thinking`'s pin). Asked by the realtime path and by the Gemini
    batch submitter, so a job's level cannot mean one thing in each."""
    if not _gemini_choice_allowed(model):
        return None
    return gemini_effort()


def _gemini_reasoning_raised(model: str) -> bool:
    """True when this model will be sent more thinking than the `low` pin."""
    level = _gemini_translate_effort(model)
    return level is not None and level != _GEMINI_DEFAULT_EFFORT


# ── Anthropic default-thinking (single source of truth) ────────────────────
# Some newer Anthropic models default adaptive thinking ON when the `thinking`
# param is omitted (unlike opus-4-7/4-8, which default it OFF). For a transform
# task like MT, thinking is neutral-to-harmful and inflates cost: the thinking
# tokens bill as OUTPUT. Confirmed empirically 2026-07-01 on litellm 1.83.14 —
# claude-sonnet-5, omitting `thinking` produced ~1100-1350 completion tokens on
# a literary paragraph vs ~90 with thinking disabled (~12× blowup, reproducible).
# The ONLY working off-lever on the pinned litellm is the RAW anthropic field
# `thinking={"type":"disabled"}` — `reasoning_effort="none"/"disable"` crash on
# 1.83.14. Applied ONLY on the translate/polish pass (via _translate_thinking_
# kwargs), never on critic (thinking helps the reviewer). Mirrors the Gemini cap.
#
# claude-opus-5 measured 2026-09-05, same probe shape, one literary paragraph
# through this module's own call path (scripts/diag/opus5_thinking_cost.py):
#
#   | arm                      | completion tokens   | mean |
#   |--------------------------|---------------------|------|
#   | opus-5,  thinking off    | 451, 467, 455       |  458 |
#   | opus-5,  thinking omitted| 770, 807, 910       |  829 |
#   | opus-4.8, thinking off   | 470                 |  470 |
#   | opus-4.8, omitted        | 470                 |  470 |
#
# 1.81x, NOT the ~12x Sonnet 5 showed — do not quote D-179's number for this
# model, in either direction. Still worth disabling: 1.81x on output is ~1.7x
# per call on the priciest model in the picker, and thinking buys nothing here
# (the translation came back the same length, 458 vs 4.8's 470). The opus-4.8
# rows are the control that finally MEASURES what this file has only asserted
# since D-179 — 4.8 does not think when the parameter is absent, to the token.
#
# THE MEMBERSHIP BELOW AND app/models.py MUST CHANGE IN THE SAME COMMIT. This
# set is what makes _sends_reasoning_lever() true, which is what makes
# register_missing_model_costs() confer supports_reasoning on a model litellm's
# BUNDLED map has never heard of (opus-5 is absent from it exactly as sonnet-5
# is). MODELS without this entry ships the model with thinking ON at full price,
# silently; this entry without MODELS is harmless. The reverse of the first —
# reaching litellm with `thinking` and no registration — raises
# UnsupportedParamsError, which subclasses BadRequestError, is not in
# _PROVIDER_ERRORS, and is therefore never retried: the job dies.
# See docs/OPUS_5_INVESTIGATION.md §3-4.
_ANTHROPIC_THINKS_BY_DEFAULT = frozenset({
    "claude-sonnet-5", "claude-opus-5", "claude-haiku-5-5", "claude-sonnet-5-5",
    "claude-opus-5-6", "claude-sonnet-5-6",
})

# Claude 5.6 has no off word at all: `disabled` and `between_tools` both 400
# (measured 2026-12-22). Effort is the only lever and `low` its floor, so "off"
# means low there — 0 thinking tokens on Opus 5.6, 36-223 on Sonnet 5.6 — while
# saying nothing would run at the provider's default, medium.
_ANTHROPIC_NO_OFF: frozenset[str] = frozenset({"claude-opus-5-6", "claude-sonnet-5-6"})

# The off-lever is not the same word on every model. Measured 2026-10-15 against
# the raw API: claude-sonnet-5-5 answers `{"type":"disabled"}` with 400 ("send
# between_tools instead") and claude-haiku-5-5 answers `between_tools` with 400
# ("not supported for this model"). Everything else takes `disabled`.
_ANTHROPIC_THINKING_OFF_TYPE: dict[str, str] = {"claude-sonnet-5-5": "between_tools"}


def _anthropic_thinks_by_default(model: str) -> bool:
    """True for Anthropic models that think unless told not to.

    Renamed from `_anthropic_disable_thinking` when the user got a say (§ the
    contextvar below): a predicate called "disable" that sometimes ENABLES is
    the kind of name this file writes comments about. Membership means "this
    model has a thinking default that is ON" — what we then do about it is
    `anthropic_thinking_kwargs`'s decision, not this function's.

    Prefix-agnostic."""
    bare = model.lower()
    if bare.startswith("anthropic/"):
        bare = bare[len("anthropic/"):]
    return bare in _ANTHROPIC_THINKS_BY_DEFAULT


# ── The user's Anthropic thinking switch ───────────────────────────────────
#
# Off by default, and that default is the measured one: on translation, thinking
# buys nothing and bills as output. Opus 5 returned a 458-token translation with
# it off and 829 tokens with it on, and the visible text was the same length
# (2026-09-05). So this is an escape hatch for a user who wants to try it on a
# hard book, not a knob the app expects anyone to move.
#
# IT ONLY REACHES THE TWO MODELS IN `_ANTHROPIC_THINKS_BY_DEFAULT`, and that is
# a measurement, not caution. Asked to think about one sentence, Sonnet 5
# answered in 28 tokens against 31 with thinking disabled, and Opus 4.8 in 33
# against 33 — i.e. "adaptive" means the MODEL decides per request, and on easy
# work it declines. Haiku 4.5 rejects the parameter outright ("thinking is not
# supported on this model"); it only understands the pre-4.6 `budget_tokens`
# form, which the three newest models in turn reject. Offering one switch across
# all five would therefore need two wire formats to express a setting that does
# nothing visible on three of them. See docs/OPUS_5_INVESTIGATION.md §9.
#
# WHY A CONTEXTVAR — the same shape and the same reason as `_deepseek_effort`
# and `_openai_effort` above: the choice belongs to the JOB, but it is read deep
# inside request building. Each sidecar job runs in its own asyncio task, so the
# binding cannot leak between jobs (`_bind_deepseek_effort`, cli/sidecar.py).
_anthropic_thinking: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "libyx_anthropic_thinking", default=False,
)


def set_anthropic_thinking(value: object) -> contextvars.Token:
    """Declare whether Anthropic models may think on the work about to run.

    Total by construction, and the polarity is the safety argument: only the
    explicit strings "on"/"true"/"1" (or a real `True`) switch it on. `None`, an
    absent field, an empty string and anything unrecognised all mean OFF — so a
    payload from an older frontend, or a typo, can never turn on a setting that
    costs money. Returns the token for `_anthropic_thinking.reset(...)`."""
    if isinstance(value, bool):
        on = value
    else:
        on = str(value or "").strip().lower() in {"on", "true", "1", "yes"}
    return _anthropic_thinking.set(on)


def anthropic_thinking_on() -> bool:
    """Whether the current job lets Anthropic models think. False unless a job
    said otherwise."""
    return _anthropic_thinking.get()


def anthropic_thinking_kwargs(model: str) -> dict:
    """THE one owner of the `thinking` field for an Anthropic translate/polish
    request. `{}` when the parameter must be omitted entirely.

    Asked by all three submitters — the realtime path via
    `_translate_thinking_kwargs`, and both Anthropic batch builders in
    batch_providers.py. They each used to carry their own copy of the rule
    (`if _anthropic_disable_thinking(model): params["thinking"] = …`), which was
    harmless while the answer was a constant and would not survive a setting:
    three copies, one of them updated, is how a batch silently diverges from the
    realtime run it is supposed to mirror.

    Silence is NOT neutral for the models this returns a value for — omitting the
    field is what turns their thinking on. So for them it always returns an
    explicit instruction, never `{}`.

    Critic deliberately never asks: thinking helps a reviewer, and that pass is
    not what the switch is about.
    """
    if not _anthropic_thinks_by_default(model):
        return {}
    if anthropic_thinking_on():
        return {"thinking": {"type": "adaptive"}}
    return anthropic_thinking_off(model)


def anthropic_thinking_off(model: str) -> dict:
    """The model's own word for "do not think" — the ONLY place it is spelled.

    Every call that must keep thinking off (prose default, extraction, paragraph
    actions) asks here, never writes `{"type": "disabled"}` itself: Sonnet 5.5
    400s on that word (D-726), and the extraction and paragraph-action paths
    each carried their own copy until the second review caught it.

    Merge the whole dict, never pick out `["thinking"]`: the 5.6 models answer
    with `output_config` instead (`_ANTHROPIC_NO_OFF`)."""
    bare = model.lower().removeprefix("anthropic/")
    if bare in _ANTHROPIC_NO_OFF:
        return {"output_config": {"effort": "low"}}
    return {"thinking": {"type": _ANTHROPIC_THINKING_OFF_TYPE.get(bare, "disabled")}}


# ── DeepSeek default-thinking (single source of truth) ──────────────────────
# DeepSeek V4 defaults thinking ON at effort "high" on BOTH models — the same
# shape as Sonnet 5 above, but with two extra traps, and both are measured
# (docs/DEEPSEEK_PROVIDER_INVESTIGATION.md §9.1, 2026-08-11):
#
#   1. `thinking={"type":"disabled"}` AS A KWARG IS SWALLOWED. litellm 1.91.3's
#      DeepSeekChatConfig.map_openai_params pops `thinking` and re-adds it only
#      when the value is {"type":"enabled"} — so the off-lever never reaches the
#      wire and DeepSeek applies its default. Measured: 668 reasoning tokens on
#      the kwarg arm, 0 via extra_body.
#   2. `reasoning_effort="low"` IS WORSE THAN SENDING NOTHING. The same mapper
#      turns it into thinking={"type":"enabled"} and DROPS the effort value, so
#      asking for low turns thinking ON at DeepSeek's default of high. Measured:
#      1 576 reasoning tokens vs 860 for sending nothing at all.
#
# `extra_body` is the one channel litellm forwards verbatim, and it is also what
# DeepSeek's own docs tell OpenAI-SDK users to do. Verified all the way to the
# request body, not just through the param mapper.
#
# Deliberately "disabled" rather than a low effort: v4-pro maps low → high
# (DeepSeek's own effort table), so there is no low tier to ask for there, and
# on Flash translation gains nothing measurable from a chain of thought.
#
# WHERE THIS PAYS: reasoning is a roughly CONSTANT cost per REQUEST (325-1 576
# tokens across seven measurements, uncorrelated with payload size), so on a
# 64-block sub-batch it is ~17% and on Libyx's many small calls — per-block
# rescue, glossary, critic, chapter detection — it is ~10x the output tokens
# and ~4x the latency. The rescue path is where the money is.
_DEEPSEEK_THINKING_OFF: dict = {"thinking": {"type": "disabled"}}

# The levels DeepSeek accepts, plus our own "off". MEASURED 2026-08-11, median
# reasoning_tokens on one translation prompt (docs/DEEPSEEK_PROVIDER_
# INVESTIGATION.md §12.11) — the levels are honoured through extra_body and are
# monotone on both models:
#
#            off   low   high   max
#   flash      0   223    535   932      (high/max at n=8; n=3 could not order them)
#   pro        0   372    780  1608
#
# Note pro's `low`: DeepSeek's published mapping table says low is remapped to
# high on Pro, but they also said that mapping would change "early August 2026".
# Measured on 08-11 it is a real low (372 vs 780), so the table is stale rather
# than wrong. Nothing here depends on which is true — we send what the user
# picked and DeepSeek decides.
#
# The spread is wide: a single `high` call on Flash landed anywhere from 337 to
# 2 236 reasoning tokens. These levels move the middle of the distribution, they
# do not bound an individual call. The UI help text says so.
_DEEPSEEK_EFFORTS: tuple[str, ...] = ("off", "low", "high", "max")
# CHANGED 2026-08-14 (session 267): off → high, on the maintainer's own reading
# of finished books rather than a benchmark. Stated plainly because the previous
# value was defended here as "not a preference — a finding": what had actually
# been measured was that thinking helps nothing on an EXTRACTION prompt (D-166 on
# Gemini, and the table in `_extraction_thinking_kwargs`), which was never
# evidence about translation prose. No A/B over full books exists in either
# direction; this is a judgement call, and the switch back is one click.
#
# Safe to make the default only because its two pairs already shipped: D-387 gave
# DeepSeek-with-reasoning a 64 000 ceiling and a 1 200 s timeout on the translate
# side, and D-392 did the same for extraction. Reasoning ON against the old
# 16 000 cap IS the 2026-08-11 configuration that returned no JSON at all — if
# either ceiling is ever lowered, this default has to move back with it.
_DEEPSEEK_DEFAULT_EFFORT = "high"

# WHY A CONTEXTVAR AND NOT A PARAMETER — the same reasoning llm_cache's
# `_cache_write_pays` sets out, and this is the second instance of that exact
# shape. The choice belongs to the JOB, but it is read in `_translate_thinking_
# kwargs`, which is called from five places in this module and (via
# `_extraction_thinking_kwargs`) from two more in glossary.py and
# batch_schema.py. Threading a parameter to all seven would touch every prompt-
# building signature between the job and the call.
#
# Each sidecar job runs in its own asyncio task, so the binding cannot leak
# between jobs. Set once at the top of a job (see jobs.py) and never mutated
# mid-run — a level that changed halfway through a book would also change the
# cached prompt prefix (thinking mode adds ~79 input tokens, measured twice).
_deepseek_effort: contextvars.ContextVar[str] = contextvars.ContextVar(
    "libyx_deepseek_effort", default=_DEEPSEEK_DEFAULT_EFFORT,
)


def set_deepseek_effort(value: str | None) -> contextvars.Token:
    """Declare the reasoning level DeepSeek models run at for the work about to
    run. `None`, "" and any unrecognised string mean the default (`high`).

    That fallback used to be `off`, justified as "a typo must never turn
    reasoning ON by accident". With `high` as the shipped default the safe
    direction inverted: a dropped field now has to mean what the user chose in
    the UI, not silently downgrade a run to a setting they did not pick. One
    constant, one meaning — the alternative is a default and a fallback that
    disagree, which is the split that drifts. The UI sends this field on every
    payload, so the fallback fires only on a hand-edited or malformed value.

    Returns the token for `_deepseek_effort.reset(...)`."""
    level = (value or "").strip().lower()
    if level not in _DEEPSEEK_EFFORTS:
        if level:
            logger.warning(
                "Unknown DeepSeek reasoning level %r — falling back to %r",
                value, _DEEPSEEK_DEFAULT_EFFORT,
            )
        level = _DEEPSEEK_DEFAULT_EFFORT
    return _deepseek_effort.set(level)


def deepseek_effort() -> str:
    """The reasoning level DeepSeek runs at in the current job. `high` unless a
    job set otherwise — see `_DEEPSEEK_DEFAULT_EFFORT` for why it moved off
    `off`, and for the two ceilings that have to stay raised to keep it there."""
    return _deepseek_effort.get()


def _deepseek_disable_thinking(model: str) -> bool:
    """True for DeepSeek models whose default-on thinking must be disabled on
    the translate/polish pass. Prefix-agnostic: DeepSeek echoes the bare id."""
    return _provider_from_model(model) == "deepseek"


def _deepseek_thinking_body() -> dict:
    """The `extra_body` payload for the current job's DeepSeek reasoning level.

    Always an explicit instruction, never silence: DeepSeek defaults thinking ON
    at effort "high", so omitting the field is not a neutral choice — it is the
    most expensive one.
    """
    level = deepseek_effort()
    if level == "off":
        return dict(_DEEPSEEK_THINKING_OFF)
    return {"thinking": {"type": "enabled"}, "reasoning_effort": level}


def _translate_thinking_kwargs(model: str) -> dict:
    """Reasoning/thinking caps for the translate + polish pass (NOT critic).

    Merges the per-provider off-levers: the Gemini reasoning_effort cap
    (_gemini_low_thinking), the Anthropic thinking-disable (Sonnet 5 defaults
    thinking ON — see _ANTHROPIC_THINKS_BY_DEFAULT) and the DeepSeek one, which
    has to travel in `extra_body` (see _DEEPSEEK_THINKING_OFF). Returns {} for
    models with no cap. Critic deliberately omits this and keeps full thinking.

    The three never collide on a single model (a model has one provider), but
    the DeepSeek arm still merges INTO any existing `extra_body` rather than
    assigning one: an assignment here would silently drop a future caller's
    extra_body, which is exactly the shape D-240 was about.
    """
    kw = dict(_gemini_low_thinking(model))
    kw.update(anthropic_thinking_kwargs(model))
    kw.update(_mistral_low_thinking(model))
    if _deepseek_disable_thinking(model):
        kw.setdefault("extra_body", {}).update(_deepseek_thinking_body())
    return kw


def _extraction_thinking_kwargs(model: str) -> dict:
    """The same idea for the GLOSSARY path — but measured per model, not
    inherited from the function above.

    Reusing `_translate_thinking_kwargs` here was tried first and measured
    WRONG. On Gemini 3, `reasoning_effort="low"` is a FLOOR, not a ceiling: it
    turns thinking on at a low level rather than trimming it down. Session 210,
    one prompt of 199 tokens asking for five proper names, completion tokens:

    | model | default | `low` | **`none`** |
    |---|---|---|---|
    | gemini-3.1-flash-lite | 51 | **166** | 27 |
    | gemini-3.5-flash-lite | 49 | 30 | 49 |
    | gemini-3.6-flash | 816 | 182 | **51** |
    | gemini-3.1-pro-preview | 997 | 413 | 425 |

    So `low` would have made the DEFAULT Google extraction model measurably
    worse — 6× the output on the model every Google user gets unless they change
    it — while fixing the two nobody had complained about. Confirmed at three
    repeats on the two decisive cells: gemini-3.6-flash 851/917/816 → 51/51/50,
    and gemini-3.1-flash-lite 27/51/27 → 27/51/27, i.e. **16–18× down where
    thinking is on and exactly neutral where it is not**.

    `none` is therefore right for the whole Gemini-3 fleet on extraction, and
    D-163's note that Gemini 3 ignores `thinking_budget` does not mean it ignores
    `reasoning_effort="none"` — that inference was never tested until now.

    **This deliberately does NOT change translate or polish.** D-166 chose `low`
    there and the measurement above is on an extraction-shaped prompt; whether
    `none` is also better on a translation is a separate question with a separate
    quality risk, and changing it here would be exactly the blind flip this
    docstring exists to record.

    DeepSeek is disabled OUTRIGHT here, and deliberately does not read the user's
    Off/Low/High/Max choice — that control steers the TRANSLATION, and routing it
    into extraction was measured catastrophic in production on 2026-08-11:

    | pass                | reasoning / cap    | outcome                     |
    |---------------------|--------------------|-----------------------------|
    | classify_candidates | 8 000 / 8 000      | cut off, no JSON at all     |
    | run_term_pass       | 15 688 / 16 000    | cut off, unterminated JSON  |
    | run_term_pass retry | 16 000 / 16 000    | cut off again               |
    | pass1a-ish          | 24 070 / 26 400    | 91% overhead, survived      |

    Two of the chain's stages returned NOTHING on a `high` run, and the retry
    could not have succeeded — it asks for the same JSON from a longer prompt
    against the same ceiling.

    That also falsifies the claim this docstring used to make. It said DeepSeek's
    reasoning is "constant-size per request (~325-1 576 tokens regardless of
    payload)", inferred from §12.11's probe measurements. The probes were SHORT;
    the numbers above are 10-15x the top of that range and clearly scale with the
    payload. The lesson generalises past DeepSeek: a probe can show that a
    reasoning control is honoured without showing what it costs on real work.

    The half that still holds is the direction — an extraction call's real answer
    is ~100 tokens, so thinking is nearly all overhead here whatever its size.
    Same channel as translate: `extra_body`, because the kwarg is swallowed by
    litellm.
    """
    # Not on the user's own endpoint — same reason as `_gemini_low_thinking`:
    # every branch below reads the model's NAME (D-689).
    if is_custom_model(model):
        return {}
    if gemini_caps(model) is not None:
        # The floor, never `minimal` — 400 on Argon (D-727).
        return gemini_thinking_lever(model, gemini_caps(model).floor)
    m = model.lower()
    if "gemini-3" in m:
        # …except where `none` cannot be said. litellm sends it as MINIMAL on a
        # flash id, and 3.8 Flash rejects MINIMAL with a 400 on every call
        # (D-684). Its floor is `low`, and on this prompt shape `low` measured
        # 37 output tokens three times out of three with no thinking at all,
        # against 555-889 at the provider default — the `none` row's result,
        # reached by the lever the model accepts.
        if _gemini_rejects_minimal(model):
            return {"reasoning_effort": "low"}
        return {"reasoning_effort": "none"}
    if "gemini-2.5" in m:
        # Unmeasured on extraction; 2.5 is retired from the picker (D-236) and
        # 2.5 Pro cannot disable thinking at all (floor 128). Left at D-166's.
        return {"reasoning_effort": "low" if "pro" in m else "none"}
    if _anthropic_thinks_by_default(model):
        # HARDCODED OFF — this is the one place that deliberately does NOT ask
        # `anthropic_thinking_kwargs`, and the polarity is the whole point. The
        # user's switch is about the prose pass; an extraction call's real answer
        # is ~100 tokens of JSON, so thinking here is nearly all overhead, and
        # D-371 measured what a user's reasoning level does when it reaches an
        # extraction chain on DeepSeek: two stages returned no JSON at all and
        # the job produced no glossary. Same lesson as `_openai_reasoning_effort`
        # 's pass_kind — a measurement on one pass does not transfer to another.
        return anthropic_thinking_off(model)
    if _deepseek_disable_thinking(model):
        # REVERSED 2026-08-13 (session 265), deliberately, and the table above
        # is kept because it is still the reason this needs a ceiling.
        #
        # The table records what happened when the user's level reached
        # extraction while the ceilings were 8000 and 16000: two stages produced
        # no JSON at all. Read again, every one of those rows is a CEILING
        # failure, not a verdict on thinking — each stage died at exactly its
        # cap, and the one stage with room (26 400) survived. The fix that was
        # applied then was to remove the thinking; the fix that matches the
        # evidence is to give the answer room, which is what D-387 concluded on
        # the translate side about the same model in the same week.
        #
        # So extraction now honours the job's level, and `_extraction_max_tokens`
        # raises the ceiling for direct DeepSeek in the same commit. The two must
        # ship together and must never be separated: honouring the level against
        # a 16000 cap is precisely the 2026-08-11 configuration.
        #
        # `off` still means off — the level is the user's switch, and the
        # measured-safe configuration is one click away if this proves worse.
        return {"extra_body": _deepseek_thinking_body()}
    return _mistral_low_thinking(model)


def _single_block_max_tokens(model: str) -> int:
    """The reply cap for a one-block rescue call: 4096, or room to think as well
    on the model that cannot stop thinking."""
    return _MISTRAL_REASONING_OUTPUT_TOKENS if mistral_always_reasons(model) else 4096


# The extraction ceiling for one structured-output call. Mirrors
# `_max_output_tokens_for` on the translate side, for the same reason and on the
# same model: a DeepSeek model reasons INSIDE the answer's output budget, so a
# ceiling sized for the answer alone truncates the moment thinking is on.
#
# Raised for direct DeepSeek REGARDLESS of the reasoning level, which is where
# this differs from the translate side. The truncation that prompted it was
# measured with thinking OFF: `run_term_pass` produced 16001 tokens against a
# 16000 cap on 2026-08-13 and lost slice 3 of 4 outright, and
# `classify_candidates` hit its 8000 twice the same day. Those answers were pure
# JSON — no reasoning competing for the budget — so the ceiling was simply too
# small for the payload, and gating the raise on the level would leave that
# unfixed for the users who keep thinking off.
#
# A ceiling is not a target: an untouched token is not billed, so the headroom
# costs nothing on the calls that never needed it.
#
# Direct DeepSeek only, matching `_max_output_tokens_for`'s scope. An
# OpenRouter-hosted DeepSeek is someone else's ceiling and a rejected max_tokens
# is a dead job; a custom endpoint keeps its own tuning, which `_call_json_schema`
# already clamps to via `tuning_for`.
_DEEPSEEK_EXTRACTION_OUTPUT_TOKENS = 64000


def _extraction_max_tokens(model: str, default: int) -> int:
    """The output ceiling an extraction call should ask for on `model`.

    `default` is the pass's own named constant (PASS1A_MAX_TOKENS and friends),
    which stays the value for every other model. Callers on BOTH the realtime and
    the batch path must route through this: the pass constants are deliberately
    shared between the two so a batch cannot truncate where realtime did not, and
    raising one side alone would reintroduce exactly that divergence.
    """
    if _provider_from_model(model) == "deepseek":
        return max(default, _DEEPSEEK_EXTRACTION_OUTPUT_TOKENS)
    if mistral_always_reasons(model):
        return max(default, _MISTRAL_REASONING_OUTPUT_TOKENS)
    return default


# ── Anthropic temperature deprecation (single source of truth) ─────────────
# Some newer Anthropic models reject the `temperature` parameter outright: the
# API returns 400 invalid_request_error "temperature is deprecated for this
# model" on ANY value — unlike OpenAI reasoning models, which reject only a
# *non-default* temperature. Confirmed empirically 2026-06-19: claude-opus-4-8
# rejects it; claude-sonnet-4-6 and claude-haiku-4-5 still accept it. Extend the
# set as Anthropic deprecates the field on newer models (D-134). Shared by the
# realtime path here and the batch submitters in batch_providers.py.
# claude-sonnet-5 confirmed empirically 2026-07-01: temperature=0.7 → 400
# "temperature is deprecated for this model" (same as opus-4-8).
#
# claude-opus-5 carries the deprecation too, and here this set is not merely a
# mirror of litellm — it is the ONLY thing standing in the way. litellm 1.91.3
# knows opus-4-8 rejects temperature and strips it before the wire; it does not
# recognise opus-5 in its bundled map at all, so it forwards the parameter and
# Anthropic answers 400. Measured 2026-09-05 via get_optional_params under
# LITELLM_LOCAL_MODEL_COST_MAP=True (the pin _ensure_litellm sets):
# temperature=0.3 passes straight through for opus-5 and is rejected for 4.8.
#
# Unlike the thinking set above, forgetting this one is loud-ish rather than
# fatal: _drop_rejected_sampling_params catches the 400 and retries without the
# parameter, so the cost is a wasted round-trip per call plus a UI slider that
# looks live. Keep src/main.ts::rejectsTemperature in step.
_ANTHROPIC_NO_TEMPERATURE = frozenset(
    {"claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
     "claude-haiku-5-5", "claude-sonnet-5-5",
     "claude-opus-5-6", "claude-sonnet-5-6"}
)


def _anthropic_rejects_temperature(model: str) -> bool:
    """True for Anthropic models that reject a temperature parameter entirely.

    Prefix-agnostic: an 'anthropic/'-prefixed id classifies identically to its
    bare form, mirroring _bare_openai_model.
    """
    bare = model.lower().removeprefix("openrouter/")
    if bare.startswith("anthropic/"):
        bare = bare[len("anthropic/"):]
    return bare in _ANTHROPIC_NO_TEMPERATURE


async def _acompletion_with_backoff(_caller: str, **kwargs):
    """Provider-agnostic LLM call with global concurrency limit, adaptive
    pacing, and exponential backoff.

    All providers go through litellm.acompletion. LiteLLM 1.83.14+ correctly
    passes cache_control directives in system content blocks through to
    Anthropic, so no provider-specific dispatch is needed here.

    Each individual attempt:
      1. acquires the per-provider semaphore,
      2. sleeps for an adaptive pre-call delay derived from the most recent
         provider rate-limit headers (_compute_adaptive_delay), and
      3. fires the actual network request.

    The semaphore is released as soon as the attempt completes or raises —
    crucially, BEFORE the exponential backoff sleep — so other coroutines can
    make progress during the 10/30/60s wait. Adaptive pacing means the code
    automatically speeds up when the Mistral tier is upgraded (more remaining
    requests in the per-minute window) without any code change.

    Retry coverage matches `_PROVIDER_ERRORS` (the same single-source-of-
    truth used by the batch-rescue wrapper in jobs.py): RateLimitError,
    Timeout, APIConnectionError, ServiceUnavailableError, InternalServerError,
    httpx.HTTPError. Code bugs (TypeError, KeyError, …) still propagate
    immediately because they're outside that tuple. After all retries are
    exhausted the final attempt is made without an except guard, so any
    exception propagates to the caller.

    Backoff schedule (10/30/60s) is jittered ±0-30% to break thundering-herd
    on parallel coroutines that hit the same 429. On RateLimitError we also
    read the provider's Retry-After header (if present) and take
    `max(jittered_scheduled, retry_after)` so we never under-wait when the
    provider has explicitly asked for longer.

    `_caller` is a free-form string (the calling function name) used only by
    the diagnostic print emitted inside the semaphore. It lets us trace each
    LLM call back to its origin in the worker log.
    """
    _litellm = _ensure_litellm()
    # Ours, never litellm's: popped before any kwargs copy can reach the wire.
    # A glossary call says the same thing by carrying `response_format`.
    expects_json = bool(kwargs.pop("_expects_json", False)) or "response_format" in kwargs
    # Right after the litellm handle and before any routing decision: a process
    # that reaches here without the server's startup warm-up would otherwise run
    # against the bundled cost map alone and fail to route the newest models.
    ensure_model_costs_registered()

    def _wire_kwargs() -> dict:
        litellm_kwargs = dict(kwargs)
        litellm_kwargs.setdefault("timeout", _timeout_for(kwargs.get("model", "")))
        # ONE retry ladder, and it is the one above. Under litellm sits the
        # provider SDK with its own default (2 extra requests per call), which
        # nobody chose and nothing here could see: a timing-out run measured
        # 2026-09-02 turned 37 Libyx attempts into 95 HTTP requests, each of
        # them generating — and billing — a full reply. That is where $1.34 of
        # a $1.39 charge went while the screen said $0.05, because only the
        # three that came back were ever booked.
        #
        # The cost of this line is that a transient socket error now waits for
        # the outer ladder (10s) instead of being retried inside the SDK. The
        # cost of not having it is a retry count that multiplies out and cannot
        # be counted. See docs/INVISIBLE_SPEND_INVESTIGATION.md F1.
        litellm_kwargs.setdefault("max_retries", 0)
        # The ONE place a custom id becomes an openai/ id. Applied to the copy
        # only, so `kwargs["model"]` stays "custom/…" for the semaphore, the
        # timeout, the reasoning normaliser and the diagnostics above — all of
        # which would take the wrong branch on an openai/ prefix. The overrides
        # always carry an explicit api_key: without one litellm falls back to
        # OPENAI_API_KEY from the environment, which the shell injects, and the
        # user's real OpenAI key would be posted to their endpoint. Measured
        # against litellm 1.91.3 — see app/custom_endpoint.py.
        litellm_kwargs.update(litellm_overrides(kwargs.get("model", "")))
        # The user's thinking level for their endpoint (D-697), merged INTO any
        # extra_body already here rather than replacing it, and into a copy so
        # the caller's dict is never changed under it.
        thinking = reasoning_body(kwargs.get("model", ""))
        if thinking:
            litellm_kwargs["extra_body"] = {**(litellm_kwargs.get("extra_body") or {}), **thinking}
        # litellm turns a schema into a forced tool, which the newest Claude
        # models refuse on every call. Merged, because on 5.6 the same field
        # already carries the effort level.
        rf = litellm_kwargs.get("response_format") or {}
        if (refuses_forced_tool(kwargs.get("model", ""))
                and rf.get("type") == "json_schema"):
            del litellm_kwargs["response_format"]
            litellm_kwargs["output_config"] = {
                **(litellm_kwargs.get("output_config") or {}),
                "format": output_format(rf["json_schema"]["schema"]),
            }
        return litellm_kwargs

    async def _send() -> object:
        # Streamed and reassembled when the user turned it on for their
        # endpoint (D-693); an ordinary call everywhere else.
        return await _complete_maybe_streamed(
            _litellm, _wire_kwargs(), kwargs.get("model", ""), expects_json=expects_json)

    async def _call() -> object:
        # Re-checked here, not only before the loop: the pre-check runs before
        # the semaphore, so in a concurrent burst every coroutine passes it
        # before any of them has failed. Measured on a real free-tier key —
        # 24 gathered calls produced 23 downgrades instead of 1, because all 24
        # cleared the pre-check at gather time. Checking again after the
        # semaphore lets a waiting call inherit what the first one learned.
        if kwargs.get("model", "") in _LEARNED_NO_CONTEXT_CACHE:
            _strip_cache_control(kwargs)
        try:
            return await _send()
        except Exception as exc:  # noqa: BLE001 — re-raised unless it is THE 400
            # A provider that refuses a sampling parameter says so in its 400.
            # Drop what it named and try once more, rather than failing a run
            # over a knob the model was never going to honour. `kwargs` is
            # mutated, so every later attempt (and every later call for this
            # model, via _LEARNED_UNSUPPORTED_PARAMS) omits it too.
            # First: a server that refuses streamed replies. Learned, then asked
            # again unstreamed — `_send()` reads the learned set (D-693).
            if _stop_streaming(exc, kwargs.get("model", "")):
                logger.warning(
                    "%s refuses streamed replies — asking without streaming from "
                    "here on: %s", kwargs.get("model", "?"), exc,
                )
                return await _send()
            # Same move for a refusal litellm made before sending anything
            # (D-689) — the one a custom id named like a known model meets.
            dropped = (_drop_rejected_sampling_params(exc, kwargs)
                       or _drop_client_refused_params(exc, kwargs))
            if dropped:
                logger.warning(
                    "%s rejected %s — retrying without it: %s",
                    kwargs.get("model", "?"), ", ".join(dropped), exc,
                )
                return await _send()
            # A custom endpoint that cannot do schema-constrained output says so
            # in its 400. Restate the schema in the prompt, ask for a plain JSON
            # object, and try once more — measured to carry both glossary passes
            # (docs/JSON_OBJECT_FALLBACK_INVESTIGATION.md). No-op elsewhere.
            if _downgrade_response_format(exc, kwargs):
                logger.warning(
                    "%s refuses json_schema — retrying as json_object with the "
                    "schema restated in the prompt: %s",
                    kwargs.get("model", "?"), exc,
                )
                return await _send()
            # A key with no context-cache storage (Google's free tier: limit=0)
            # 429s on the cachedContents create, before generateContent is ever
            # reached — so the run dies without translating a line. Retry once
            # uncached, immediately: the outer backoff loop would sleep
            # 10/30/60s for a limit that is structurally zero and can never
            # free up. No-op for a paid key, which never sees this error.
            if _disable_context_cache(exc, kwargs):
                logger.warning(
                    "%s cannot store a context cache (free tier) — retrying "
                    "without cache_control: %s",
                    kwargs.get("model", "?"), exc,
                )
                return await _send()
            # A gateway timeout, whatever class litellm gave it: our own class,
            # which the ladder raises at once and the batch loops split on. See
            # _GATEWAY_TIMEOUT_STATUS for why it must never be resent unchanged.
            gateway = _gateway_timeout(exc)
            if gateway is not None:
                raise gateway from exc
            # A proxy's relayed HTTP/2 reset, dressed as a 400 (D-692).
            reset = _normalized_stream_reset(exc, kwargs.get("model", ""))
            if reset is not None:
                raise reset from exc
            # The endpoint refused the thinking level the user chose (D-697).
            refused = _custom_reasoning_refused(exc, kwargs.get("model", ""))
            if refused is not None:
                raise refused from exc
            # Last: a 5xx litellm had no branch for arrives as a bare APIError,
            # which no `except _PROVIDER_ERRORS` can match. Hand the ladder a
            # class it recognises; anything else propagates untouched.
            normalized = _normalized_unclassified_5xx(exc)
            if normalized is not None:
                logger.warning(
                    "%s returned an unclassified %s — treating as transient: %s",
                    kwargs.get("model", "?"),
                    getattr(exc, "status_code", "?"), exc,
                )
                raise normalized from exc
            raise

    async def _call_recorded(attempt: int) -> object:
        """`_call`, leaving one row in the book's model log whichever way it ends.

        D-698. The proxy's-200-error check sits in here as well, so a reply that
        is really an error is logged as one and still takes the ladder (D-689).
        """
        started = time.monotonic()
        try:
            response = await _call()
            _raise_if_error_text_reply(response, model, expects_json, _litellm)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            _record_exchange(attempt, time.monotonic() - started, error=exc)
            raise
        _record_exchange(attempt, time.monotonic() - started, response=response)
        return response

    def _record_exchange(attempt: int, seconds: float, *, response=None, error=None) -> None:
        # Only a call made for a book has somewhere to write — the same binding
        # the usage log uses. The caller's `kwargs`, never `_wire_kwargs()`: the
        # wire copy is the one that carries the API key.
        bound = _usage_log_ctx.get()
        if bound is None:
            return
        from app import exchange_log
        exchange_log.append(bound[0], exchange_log.build_record(
            caller=_caller, model=model, kwargs=kwargs, attempt=attempt, seconds=seconds,
            thinking=reasoning_body(model).get("reasoning_effort") or kwargs.get("reasoning_effort"),
            response=response, error=error,
        ))

    model = kwargs.get("model", "")
    # Strip temperature/top_p + pin reasoning_effort for OpenAI reasoning
    # models so realtime/polish/critic/rescue calls don't 400 (the batch
    # submitters do this independently). No-op for all other models.
    _normalize_openai_reasoning_kwargs(model, kwargs)
    # Anthropic Opus 4.8+ rejects the temperature field entirely (D-134); strip
    # it on every realtime call (translate/polish/critic/rescue) so it never
    # 400s. The batch submitters do this independently. No-op for other models.
    if _anthropic_rejects_temperature(model):
        kwargs.pop("temperature", None)
    # Gemini 4+ ignores sampling today and is announced to reject it (D-727).
    if gemini_ignores_sampling(model):
        for _p in ("temperature", "top_p", "top_k"):
            kwargs.pop(_p, None)
    # Never ask above the model's own output ceiling: on Argon that is not a
    # soft overrun but finishReason=CONTINUATION, which litellm reads as "stop".
    _ceiling = model_output_ceiling(model)
    if _ceiling is not None and kwargs.get("max_tokens", 0) > _ceiling:
        kwargs["max_tokens"] = _ceiling
    # Anything this model has already refused once this process (learned from a
    # provider 400 in _call below). Pre-stripping turns one wasted round-trip
    # per chapter into one per model per run.
    for param in _LEARNED_UNSUPPORTED_PARAMS.get(model, ()):
        kwargs.pop(param, None)
    # Same idea for a model that has already refused json_schema once: go
    # straight to the downgraded form instead of re-earning the 400 on every
    # glossary pass of the run.
    if model in _LEARNED_NO_JSON_SCHEMA:
        _apply_json_object_downgrade(kwargs)
    # _LEARNED_NO_CONTEXT_CACHE is deliberately NOT applied here alongside its
    # siblings — it is checked inside _call(), after the semaphore. Everything
    # at this level runs before any coroutine has waited, so in a 6-wide burst
    # (what Libyx always does on Google) every call would clear the check at
    # gather time and earn its own 429. Measured: 23 of 24. See _call().
    sem = _sem_for(model)
    # The ladder's length can be the user's own on a custom endpoint (D-691).
    waits = _ladder_waits(model)
    for attempt, wait in enumerate(waits, start=1):
        try:
            async with sem:
                delay = _compute_adaptive_delay(model)
                await asyncio.sleep(delay)
                _log_request_kwargs(_caller, kwargs, delay)
                note_call_sent(model)
                # Inside the try, so a proxy's 200 error line takes the ladder
                # like the 503 it is (D-689) — `_call_recorded` raises it.
                response = await _call_recorded(attempt)
                _log_response_diagnostics(response, _caller, model, attempt=attempt)
                note_call_answered(model)
                return response
        except _PROVIDER_ERRORS as exc:
            # Semaphore already released (exited context above).
            #
            # Before anything else: is waiting capable of helping? An empty
            # account and a zero quota both answer 429, and both answer it again
            # in ten seconds, and in forty, and in a hundred. Measured cost of
            # finding that out the slow way: 110 s per call, 331 s per batch of
            # blocks, 12 refused round trips — and the classification that ends
            # the run already existed, three layers up, where it could not stop
            # any of it (docs/BALANCE_EXHAUSTION_INVESTIGATION.md F1).
            #
            # Raised, not returned: the caller's arms — the realtime outage arm
            # and `_abort_recoverable_rescue` — are what keep the finished
            # chapters and write the sentence about topping up. This only skips
            # the waiting.
            if _is_permanent_account_error(exc):
                logger.warning(
                    "Not retrying (attempt %d/%d): the provider's refusal "
                    "cannot clear on its own — %s",
                    attempt, len(waits), exc,
                )
                note_call_failed(model, type(exc).__name__)
                raise
            # A gateway timeout is not a wait-it-out fault either, for the
            # opposite reason: the answer can change, but not by resending the
            # same request, which takes as long the second time. The batch
            # loops split on it; this only declines to spend the ladder first.
            if isinstance(exc, GatewayTimeoutError):
                logger.warning(
                    "Not retrying (attempt %d/%d): a gateway gave up waiting for "
                    "the reply (524) and the same request would take as long "
                    "again — %s",
                    attempt, len(waits), exc,
                )
                note_call_failed(model, type(exc).__name__)
                raise
            jittered = wait + random.uniform(0, wait * 0.3)
            # Honoured on every retryable fault, not only a 429: a gateway's
            # 502/503 names its own wait just as a rate limiter does, and it is
            # the one that knows when its upstream recovers. Capped, so a broken
            # header cannot hold the run for hours.
            retry_after = _parse_retry_after_seconds(exc)
            if retry_after is not None:
                retry_after = min(retry_after, _RETRY_AFTER_CAP_S)
            if retry_after is not None and retry_after > jittered:
                effective_wait = retry_after
                logger.debug(
                    "Retry-After header (%.1fs) > jittered scheduled "
                    "(%.1fs); honoring header",
                    retry_after, jittered,
                )
            else:
                effective_wait = jittered
                if retry_after is not None:
                    logger.debug(
                        "Retry-After header (%.1fs) <= jittered scheduled "
                        "(%.1fs); using scheduled",
                        retry_after, jittered,
                    )

            # The user's floor on a custom endpoint (D-691). Applied after the
            # Retry-After choice, so a longer wait the service asks for still wins.
            effective_wait = max(effective_wait, _min_retry_wait(model))
            err_name = type(exc).__name__
            # Counted here rather than at the raise site so the streak grows
            # while the run is still retrying — which is exactly the window the
            # user is staring at a screen that says nothing is wrong.
            note_call_failed(model, err_name)
            if isinstance(exc, _litellm.Timeout):
                call_timeout = _timeout_for(kwargs.get("model", ""))
                # Which clock ran out (D-692). A gateway's 504 arrives as the
                # same class as our own read timeout — measured: status 504 on
                # the one, 408 on the other — and "after 1800s" about a reply a
                # gateway dropped at 120 s sent a user to the wrong setting.
                who = ("the gateway gave up (HTTP 504)" if _status_code_of(exc) == 504
                       else f"no answer within {call_timeout}s")
                print(f"TIMEOUT – {who} – väntar {effective_wait:.1f}s innan retry...")
                logger.warning(
                    "TIMEOUT: model=%s attempt=%d/%d, retry in %.1fs (%s)",
                    kwargs.get("model", "?"),
                    attempt, len(waits),
                    effective_wait, who,
                )
            elif isinstance(exc, _litellm.RateLimitError):
                print(
                    f"Rate limit hit – väntar {effective_wait:.1f}s "
                    f"innan retry..."
                )
                logger.warning(
                    "Rate limit hit (retry %d/%d after %.1fs): %s",
                    attempt, len(waits), effective_wait, exc,
                )
            else:
                print(
                    f"{err_name} – väntar {effective_wait:.1f}s innan retry..."
                )
                logger.warning(
                    "%s (retry %d/%d after %.1fs): %s",
                    err_name, attempt, len(waits),
                    effective_wait, exc,
                )
            # Count the wait, not the failed call: the final attempt after the
            # last wait raises rather than sleeping, and it is the sleeping the
            # user experienced as the run taking forever. Rate limits are kept
            # apart from the rest because the two ask the user for different
            # things — a quota to raise, versus a provider to wait out.
            from app.usage_aggregator import record_provider_wait
            _is_rate_limit = isinstance(exc, _litellm.RateLimitError)
            record_provider_wait(rate_limited=_is_rate_limit)
            # Publish the wait BEFORE sleeping — the live view polls every 5 s,
            # so a wait announced after the sleep would only ever be visible
            # for waits nobody was worried about.
            _note_provider_wait(
                _provider_from_model(model) if model else None,
                effective_wait, rate_limited=_is_rate_limit)
            await asyncio.sleep(effective_wait)
    # Final attempt after the longest wait. Any error here propagates —
    # including litellm.Timeout, which lets the caller (e.g. the rescue
    # loop in finalize_batch_job) flag the block as rescue_failed and
    # move on instead of hanging indefinitely.
    async with sem:
        delay = _compute_adaptive_delay(model)
        await asyncio.sleep(delay)
        _log_request_kwargs(_caller, kwargs, delay, final=True)
        note_call_sent(model)
        try:
            response = await _call_recorded(len(waits) + 1)
        except _PROVIDER_ERRORS as exc:
            # The last attempt raises rather than sleeping, so it never reaches
            # the counter above. Without this the most expensive call of the
            # ladder — the one that ends the chapter — was the one call that
            # went uncounted.
            note_call_failed(model, type(exc).__name__)
            raise
        # The final rung sits one past the last entry of _RATE_LIMIT_WAITS —
        # the loop above enumerates from 1, so this is always a retry and must
        # never be recorded as a first attempt.
        _log_response_diagnostics(
            response, _caller, model, attempt=len(waits) + 1,
        )
        note_call_answered(model)
        return response


def _fix_loose_ampersands(html: str) -> str:
    """Escape bare & characters that aren't part of a valid HTML/XML entity.

    Models routinely emit "Tom & Jerry" instead of "Tom &amp; Jerry", which
    breaks XML parsing in _set_inner_html. This rewrites only loose ampersands
    and leaves valid entities (&amp;, &#9;, &#x1F;) untouched.
    """
    return _LOOSE_AMP_RE.sub("&amp;", html)


_QUOTE_NORMALIZE = str.maketrans({
    "„": '"',   # „  double low-9 (German opening)
    "“": '"',   # "  left double curly
    "”": '"',   # "  right double curly
    "«": '"',   # «  left guillemet
    "»": '"',   # »  right guillemet
})

# ── Apostrophes ──────────────────────────────────────────────────────────────
#
# The DOUBLE quotes above are flattened because something downstream puts them
# back: `app.typography` re-emits them in the target language's own convention
# and treats every member of the family as a delimiter, so flattening gives that
# pass a canonical input and loses nothing.
#
# Nothing does that for the apostrophe. `typography` states outright that single
# quotes are left alone (`'` is ambiguous between apostrophe and quotation mark),
# which D-188 recorded as a v1 boundary — so `’` -> `'` here was not a
# normalisation, it was a deletion, and the reader got `l'homme` where the
# typesetter writes `l’homme`.
#
# MEASURED over the 97 raw batch responses in the real library — the model's own
# output, before this function touches it, counting only marks in the APOSTROPHE
# POSITION (between two letters; the whole population of `'` is the wrong
# denominator, since most of the rest are quotation marks and primes):
# **1 668 of 2 211 (75.4 %) are already the typographic U+2019**. Every one was
# being destroyed.
#
# But simply not touching them is NOT the fix, and the same measurement is why:
# **10 of the 12 books mix the two spellings in that position**, so leaving the
# model's choice alone trades a book that is uniformly wrong for one that is
# visibly inconsistent with itself. Canonicalising instead takes all 2 211 to
# U+2019 and leaves 0 books mixed.
#
# Deliberately narrow — only a `'` BETWEEN TWO LETTERS is rewritten:
#   * that is where an apostrophe lives in prose (contractions and elisions);
#   * at a word boundary a `'` may be a single quotation mark, which is exactly
#     the ambiguity `typography` refuses to guess at, and this does not guess
#     either;
#   * digits are excluded (`\d`), so `5'11"` and `'99` keep their prime.
# Tag internals are skipped, because a model that emits `class='x'` would
# otherwise have its attribute quotes rewritten into ones no parser accepts.
_APOSTROPHE_RE = re.compile(r"(?<=[^\W\d_])'(?=[^\W\d_])")

# Hebrew writes this position with a geresh (U+05F3), not U+2019. Which mark is
# correct there is not something this repo has measured or has a book to check
# against, so a `'` between two Hebrew letters is left exactly as the model wrote
# it rather than being moved to a third spelling that is also not the right one.
_HEBREW_BLOCK = (0x0590, 0x05FF)


def _canonical_apostrophes(text: str) -> str:
    """`'` -> `’` between two letters. See `_APOSTROPHE_RE` for what is excluded."""
    if "'" not in text:
        return text

    def _one(match: "re.Match[str]") -> str:
        i = match.start()
        for neighbour in (text[i - 1], text[i + 1]):
            if _HEBREW_BLOCK[0] <= ord(neighbour) <= _HEBREW_BLOCK[1]:
                return "'"
        return "’"

    return _APOSTROPHE_RE.sub(_one, text)


def _normalize_quotes(html: str) -> str:
    """Canonicalise the quotation marks in one block of model output.

    Double quotes collapse to ASCII `"` — `app.typography` re-emits them in the
    target language's convention. Apostrophes go the other way, to `’`; see
    `_APOSTROPHE_RE` above for the measurement and for why the rule is narrow.
    """
    html = html.translate(_QUOTE_NORMALIZE)
    if "'" not in html:
        return html
    # The tags are lifted out and the prose is judged as one run, so `d'<em>or`
    # reads as the elision it is — not as an apostrophe against a `<`. Splicing
    # back by length is exact because the rewrite is one character for one.
    segments: list[str] = []
    is_tag: list[bool] = []
    cursor = 0
    for tag in _RE_ANY_TAG.finditer(html):
        segments.append(html[cursor:tag.start()]); is_tag.append(False)
        segments.append(tag.group(0)); is_tag.append(True)
        cursor = tag.end()
    segments.append(html[cursor:]); is_tag.append(False)

    rewritten = _canonical_apostrophes(
        "".join(s for s, tag in zip(segments, is_tag) if not tag))
    out: list[str] = []
    at = 0
    for segment, tag in zip(segments, is_tag):
        if tag:
            out.append(segment)
        else:
            out.append(rewritten[at:at + len(segment)])
            at += len(segment)
    return "".join(out)


# ─── Mixed-script (homoglyph) repair ─────────────────────────────────────────
#
# When translating into a Latin-script language, LLMs occasionally "slip" into
# Cyrillic mid-word — almost always on an inflectional suffix — emitting
# visually/phonetically equivalent Cyrillic letters (а/е/о/с/р/л/н…) that spell
# the correct word but in the wrong script.  Real examples seen in Slovenian
# output: "Praskал" for "Praskal", "koboldом" for "koboldom", "izострiti" for
# "izostriti".  These are valid UTF-8 codepoints, not an encoding fault, so they
# survive untouched all the way to disk and render as stray letters at word ends.
#
# We repair them by transliterating the Cyrillic letters of a *mixed*
# Latin+Cyrillic token back to Latin.  Pure-Cyrillic tokens are left intact, and
# the whole pass is gated OFF for Cyrillic-script target languages (where
# Cyrillic output is correct and an embedded Latin brand must be left alone).

_CYRILLIC_SCRIPT_LANGUAGES: frozenset[str] = frozenset({
    "russian", "ukrainian", "belarusian", "bulgarian", "serbian",
    "macedonian", "kazakh", "kyrgyz", "tajik", "mongolian", "tatar",
    "bashkir", "rusyn", "abkhaz", "chuvash", "udmurt",
    # The picker's name for the Cyrillic edition. Bare "serbian" above is the
    # source-side value; without this entry the gate compared "serbian
    # (cyrillic)" against it, missed, and transliterated the Cyrillic suffix of
    # a mixed token ("Facebookом" -> "Facebookom") inside a Cyrillic book
    # (docs/I18N_INVESTIGATION.md F5.1). "Serbian (Latin)" stays out on purpose.
    "serbian (cyrillic)",
})

# Phonetic/visual Cyrillic→Latin map covering the Russian + Ukrainian
# alphabets.  Latin diacritics (č/š/ž) are used so the result matches the
# usual Slavic-Latin orthography of the target rather than bare ASCII.
_CYR_TO_LAT: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "ґ": "g", "д": "d", "е": "e",
    "ё": "e", "є": "je", "ж": "ž", "з": "z", "и": "i", "і": "i", "ї": "ji",
    "й": "j", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "c",
    "ч": "č", "ш": "š", "щ": "šč", "ъ": "", "ы": "y", "ь": "", "э": "e",
    "ю": "ju", "я": "ja",
}

_CYR_LETTER_RE = re.compile(r"[Ѐ-ӿԀ-ԯ]")
_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _is_latin_letter(ch: str) -> bool:
    o = ord(ch)
    return (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A) or (0x00C0 <= o <= 0x024F)


def repair_cyrillic_homoglyphs(text: str) -> str:
    """Transliterate stray Cyrillic letters inside Latin-majority words back to
    Latin.  Only *mixed* Latin+Cyrillic word tokens are touched; pure-Cyrillic
    tokens are left intact.  If a token holds a Cyrillic letter we cannot map,
    that whole token is left unchanged (bail-safe).  Cheap no-op when the text
    contains no Cyrillic at all."""
    if not text or not _CYR_LETTER_RE.search(text):
        return text

    def _fix(m: "re.Match[str]") -> str:
        tok = m.group(0)
        if not any(_CYR_LETTER_RE.match(c) for c in tok):
            return tok
        if not any(_is_latin_letter(c) for c in tok):
            return tok  # pure-Cyrillic token — leave it alone
        out: list[str] = []
        for c in tok:
            if _CYR_LETTER_RE.match(c):
                lo = c.lower()
                rep = _CYR_TO_LAT.get(lo)
                if rep is None:
                    return tok  # unmappable Cyrillic letter — bail on token
                out.append(rep.capitalize() if c != lo else rep)
            else:
                out.append(c)
        return "".join(out)

    return _WORD_TOKEN_RE.sub(_fix, text)


def repair_mixed_script_in_tree(root, target_language: str) -> int:
    """Repair Cyrillic homoglyphs in every text/tail node of an lxml tree.

    No-op for Cyrillic-script target languages.  Returns the number of nodes
    changed (for logging).  Operates only on text content, never on tags or
    attributes."""
    if (target_language or "").strip().lower() in _CYRILLIC_SCRIPT_LANGUAGES:
        return 0
    changed = 0
    for el in root.iter():
        if el.text:
            fixed = repair_cyrillic_homoglyphs(el.text)
            if fixed != el.text:
                el.text = fixed
                changed += 1
        if el.tail:
            fixed = repair_cyrillic_homoglyphs(el.tail)
            if fixed != el.tail:
                el.tail = fixed
                changed += 1
    return changed


# A tag-shaped run: `<` … `>` with no angle bracket inside. Deliberately naive —
# it is used only to bound where an attribute could live, never to parse.
_RE_TAGLIKE = re.compile(r"<[^<>]*>")
_RE_ESCAPED_QUOTE = re.compile(r'\\"')
_RE_ANY_TAG = re.compile(r"<[^>]*>")


def _unescape_attr_quotes(html: str) -> str:
    r"""Undo JSON-style escaping of attribute quotes *inside tags*.

    Models occasionally carry their JSON habits into a format that needs no
    escaping and emit `<span class=\"small\">`. lxml then reads the attribute
    as `class=\` , raises `AttValue: " or ' expected`, and the caller falls
    through to recover-mode — which truncates the block at the broken tag and
    silently drops everything after it. Three blocks in one real book lost a
    whole sentence each that way; the same strings apply cleanly at the strict
    level once the backslashes are gone (see
    docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md §3b).

    Deliberately narrow: only the two-character sequence backslash-quote, and
    only within a `<…>` run. A literal `\"` inside a quoted attribute value is
    never valid markup anyway (it would have to be `&quot;`), so there is
    nothing legitimate to destroy. Prose outside tags is untouched — a
    backslash before a quote in the text is the author's, not the model's.
    """
    if '\\"' not in html:
        return html
    return _RE_TAGLIKE.sub(
        lambda m: _RE_ESCAPED_QUOTE.sub('"', m.group(0)), html,
    )


def _strip_tags_regex(html: str) -> str:
    """Tag-strip with a regex, then decode entities — deliberately NOT lxml.

    Exists so `_set_inner_html_recover`'s text-mass guard has a reference that
    does not share a failure mode with the parser it is checking. The guard
    used to take its reference from `_strip_tags_safe`, which is itself an lxml
    recover-mode parse: on a malformed tag both sides truncated at the same
    point, so the measured loss was 0.0 % while 149 characters of prose were
    being discarded (docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md §3b).

    Entities are decoded because the tree side (`itertext()`) decodes them; a
    raw reference would count `&amp;` as five characters against the recovered
    one and read the difference as content loss.
    """
    if not html:
        return ""
    return _html_unescape(_RE_ANY_TAG.sub("", html))


def _parse_fragment_lenient(html: str) -> "etree._Element | None":
    """Parse an inline fragment inside a synthetic root, recover-mode.

    One owner for the wrap-and-recover shape the text/structure guards all
    need; never raises, returns None when even recover-mode gives nothing.
    """
    if not html:
        return None
    try:
        return etree.fromstring(
            f"<_w>{html}</_w>",
            parser=etree.XMLParser(
                recover=True, resolve_entities=False, no_network=True),
        )
    except Exception:
        return None


def _strip_tags_safe(html: str) -> str:
    """Extract plain text from an HTML/XHTML fragment using lxml's recover-mode parser.

    Wraps the fragment in a synthetic root element so multi-root fragments
    (e.g. `<p>one</p><p>two</p>`) parse without error. Uses `itertext()`
    which correctly:
      - Concatenates text across nested tags (`<p>Hello <b>world</b></p>` → "Hello world")
      - Decodes HTML entities (`&amp;` → `&`)
      - Excludes comment content (`<!-- a > b -->` is NOT returned as text)
      - Handles self-closing tags without extra whitespace

    Falls back to the regex approximation on parse failure as a defensive
    measure — in practice, `recover=True` in lxml handles even severely
    malformed input without raising.

    None and empty string → "".
    """
    if not html:
        return ""
    try:
        root = etree.fromstring(
            f"<_w>{html}</_w>",
            parser=etree.XMLParser(recover=True, resolve_entities=False, no_network=True),
        )
        return "".join(root.itertext())
    except Exception:
        logger.debug("_strip_tags_safe: lxml parser failed, falling back to regex")
        return _strip_tags_regex(html)


def _has_translatable_text(html: str) -> bool:
    """True iff html has any non-whitespace text outside of tags.

    Used to skip blocks that are pure structure — <img>-only, <br>-only,
    or empty — when checking whether a block needs the final fallback
    rescue. Without this guard, image-only paragraphs trigger spurious
    fallback calls and end up on the manual-review list.
    """
    text = _strip_tags_safe(html).strip()
    return bool(text)


# ── Expansion guard (hallucination) ──────────────────────────────────────────

# This is the mirror of the omission guard further down, and it had the mirror
# blind spot. `_is_cjk_target` exists because CJK compresses prose to ~25-40 %
# of the source character count; read the other way round, a CJK SOURCE expands
# to 2-4x when translated OUT of it — and a flat 2.0 ceiling called that
# fabrication. Measured on a real report (Japanese -> English, 3 071 blocks):
# 655 of the 668 blocks long enough for the guard to apply were rejected and
# reverted to Japanese, so a fully translated book shipped 21 % untranslated.
# See docs/CJK_SOURCE_LENGTH_GUARD_INVESTIGATION.md.
#
# Ceilings from FLORES-200 dev — 1 012 parallel sentences per language, source
# >= 50 chars, offline, no API calls (scripts/diag/measure_source_expansion.py):
#
#   source              p50   p99    max   rejected at 2.0x
#   Chinese (Trad.)    2.94  4.24   4.26           90.5 %
#   Chinese (Simpl.)   2.65  4.02   4.17           81.2 %
#   Japanese           2.18  3.24   3.69           73.5 %
#   Korean             1.96  2.79   2.98           43.0 %
#   Swedish, German, French, Spanish, Finnish, Russian,
#   Arabic, Hebrew, Hindi, Vietnamese, Thai   <= 2.25 max, <= 0.1 %
#
# Thai/Lao/Khmer/Burmese are deliberately NOT in the compact set: they write
# without spaces but not compactly, and every one of them measured under 1.9x.
# The default therefore stays exactly where it was calibrated, and only Han/kana
# and Hangul move. Each new ceiling keeps roughly the 2x headroom over its own
# script's typical expansion that 2.0 gave a Latin source.
_EXPANSION_CEILING_DEFAULT = 2.0
_EXPANSION_CEILING_HAN = 5.0      # 17 % above the highest ratio measured anywhere
_EXPANSION_CEILING_HANGUL = 4.0   # 34 % above Korean's own measured maximum

# Share of a block's LETTERS that must be in a compact script before its ceiling
# applies. A Japanese paragraph runs well above 0.9; an English paragraph
# quoting a Japanese title lands near 0.05, so the two never meet in the middle.
_COMPACT_SCRIPT_MIN_SHARE = 0.30

# Han (incl. the common extensions), Hiragana, Katakana.
_HAN_KANA_RANGES = (
    (0x3040, 0x30FF), (0x31F0, 0x31FF), (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2A6DF),
)
# Hangul jamo, compatibility jamo, and the precomposed syllables.
_HANGUL_RANGES = ((0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xAC00, 0xD7AF))


def _in_ranges(cp: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    return any(lo <= cp <= hi for lo, hi in ranges)


def _expansion_ceiling(original_text: str) -> float:
    """How many times longer than its source a legitimate translation may be.

    Derived from the SOURCE TEXT rather than from a declared language, because
    the declared one cannot be trusted: the book that produced this function
    carries `"language": "en"` in its OPF for a wholly Japanese novel. The
    script is on the page whatever the metadata claims.
    """
    letters = [c for c in original_text if c.isalpha()]
    if not letters:
        return _EXPANSION_CEILING_DEFAULT
    han = sum(1 for c in letters if _in_ranges(ord(c), _HAN_KANA_RANGES))
    if han / len(letters) >= _COMPACT_SCRIPT_MIN_SHARE:
        return _EXPANSION_CEILING_HAN
    hangul = sum(1 for c in letters if _in_ranges(ord(c), _HANGUL_RANGES))
    if hangul / len(letters) >= _COMPACT_SCRIPT_MIN_SHARE:
        return _EXPANSION_CEILING_HANGUL
    return _EXPANSION_CEILING_DEFAULT


def source_is_han_kana(text: str) -> bool:
    """True when this text is predominantly Han/kana — i.e. a Japanese or
    Chinese source, whatever the OPF claims.

    Shares `_HAN_KANA_RANGES` and `_COMPACT_SCRIPT_MIN_SHARE` with
    `_expansion_ceiling` above, and reads the script off the page for the same
    recorded reason: the book that produced both of them declares
    `"language": "en"` for a wholly Japanese novel.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    han = sum(1 for c in letters if _in_ranges(ord(c), _HAN_KANA_RANGES))
    return han / len(letters) >= _COMPACT_SCRIPT_MIN_SHARE


# Furigana is the one inline element the "preserve every inline tag" rule gets
# WRONG. An <rt> is a pronunciation aid for a reader of Japanese; once the text
# is English it is noise floating above a word, and the base is a word like any
# other. Measured on the one Japanese book that exists here (639 ruby elements,
# docs/RUBY_FURIGANA_INVESTIGATION.md): the model dissolves 76.7 % of them
# correctly on its own and mishandles 2.3 % of the ones it is sent — leaving
# either the kanji base untranslated or a kana reading over an English word.
# So this is a correction to an instruction that is actively wrong for this tag,
# not a new capability.
#
# The last clause is deliberate and is why this is not simply "delete all ruby":
# 73 of the 82 surviving elements in that book are the model using ruby AS a
# translator's gloss — <ruby>soy sauce<rt>shōyu</rt></ruby>, <ruby>Great Prison
# Palace<rt>Tairōkyū</rt></ruby> — which is good practice in the genre and must
# survive.
RUBY_GUIDANCE = (
    "This book's source uses <ruby> furigana. An <rt> is a pronunciation gloss "
    "for readers of the source language, not content: translate the ruby's base "
    "text like any other text and drop the <ruby>/<rt> wrapper. Keep a ruby only "
    "where the reading still tells the target reader something — a romanised "
    "name or term beside its translation."
)


def ruby_guidance_for(source_sample: str) -> str:
    """`RUBY_GUIDANCE` when the source is Han/kana, otherwise "".

    Gated on the SOURCE SCRIPT rather than added unconditionally because the
    system prompt is the cached prefix: a line appended for every book would
    invalidate every existing prefix once and spend prefix budget on a sentence
    that is irrelevant to a Latin-source book. Gated, a Latin-source prompt is
    byte-identical to the one before this existed.
    """
    return RUBY_GUIDANCE if source_is_han_kana(source_sample) else ""


def _looks_like_hallucination(original_html: str, translated_html: str) -> bool:
    """True if translated text is suspiciously longer than the original.

    Catches fabricated content — e.g., <img>-only paragraphs that come back
    as a paragraph-long narrative scene. Two regimes:
      - short input (<50 chars text): genuine translations can be several
        times longer (e.g., "OK" -> "Ja, det går bra"), so we only flag
        clear fabrications above 200 chars output.
      - longer input: growth past the source script's ceiling is suspicious.

    The ceiling is per-script (see `_expansion_ceiling`) and is 2.0 — the
    historical value — for every script it was calibrated on. The short-input
    branch takes whichever of its two bounds is looser, so a compact-script
    block just under 50 chars cannot be failed by the flat 200 either; for a
    Latin source that `max()` is always the 200 and the branch is unchanged.
    """
    original_text = _strip_tags_safe(original_html).strip()
    translated_text = _strip_tags_safe(translated_html).strip()
    o_len, t_len = len(original_text), len(translated_text)
    ceiling = _expansion_ceiling(original_text)
    if o_len < 50:
        return t_len > max(200.0, ceiling * o_len)
    return t_len > ceiling * o_len


_RE_SPAN_WITH_CLASS = re.compile(r'<span\s+class="[^"]*"', re.IGNORECASE)
_RE_SPAN_SELF_CLOSED = re.compile(r'<span\s*/>', re.IGNORECASE)


def _has_corrupted_spans(original_html: str, polished_html: str) -> bool:
    """True if the LLM corrupted a classed <span> into a self-closing <span/>.

    ebooklib CO paragraphs (and other styled blocks) use patterns like
    <span class="cotx">TEXT</span>. LLMs occasionally drop the class
    attribute and self-close the tag, producing <span/> followed by the
    class name as literal text. That is never a valid polish output —
    detect and revert the block to avoid broken chapter openers.
    """
    if not _RE_SPAN_WITH_CLASS.search(original_html):
        return False  # original had no classed spans — nothing to corrupt
    return bool(_RE_SPAN_SELF_CLOSED.search(polished_html))


# Tags whose empty, id-carrying instances are navigation targets rather than
# content: page-break markers, footnote/endnote targets, cross-reference
# landing points. `<img>` is deliberately absent — an image restored to the top
# of a paragraph would be visibly wrong, unlike an invisible anchor.
_ANCHOR_RESTORE_TAGS = frozenset({"a", "span"})


def _empty_anchors(html: str) -> list[tuple[str, str, bool]]:
    """[(id, serialised element, sits_at_end)] for every empty id-carrying
    anchor in a block, in document order."""
    root = _parse_fragment_lenient(html)
    if root is None:
        return []
    out: list[tuple[str, str, bool]] = []
    for el in root.iter():
        if el is root or not isinstance(el.tag, str):
            continue
        if local_name(el) not in _ANCHOR_RESTORE_TAGS:
            continue
        ident = el.get("id")
        if not ident or "".join(el.itertext()).strip():
            continue
        tail = el.tail or ""
        at_end = not tail.strip() and not any(
            "".join(sib.itertext()).strip() or (sib.tail or "").strip()
            for sib in el.itersiblings()
        )
        serialised = _XMLNS_ATTR_RE.sub(
            "", etree.tostring(el, encoding="unicode", method="html",
                               with_tail=False),
        )
        out.append((ident, serialised, at_end))
    return out


def _splice_at_anchor(
    html: str, anchor_id: str, fragment: str, *, before: bool = False,
) -> str | None:
    """Insert `fragment` immediately after (or before) the empty element
    carrying `anchor_id`. Returns None when that element cannot be located,
    which the caller treats as "fall back to the block head".

    Deliberately a string splice rather than a tree edit: the alternative is to
    re-parse the model's block in recover mode and re-serialise it, and a
    recover-mode round trip is exactly the operation that silently truncated
    blocks before (see _strip_tags_regex). Nothing here rewrites the model's
    markup; it only opens a gap in it.
    """
    pattern = re.compile(
        r"<(a|span)\b[^>]*\bid=[\"']" + re.escape(anchor_id) + r"[\"'][^>]*>",
        re.IGNORECASE,
    )
    m = pattern.search(html)
    if m is None:
        return None
    if before:
        return html[:m.start()] + fragment + html[m.start():]
    end = m.end()
    if not m.group(0).rstrip().endswith("/>"):
        close = re.compile(r"</\s*" + re.escape(m.group(1)) + r"\s*>",
                           re.IGNORECASE).search(html, end)
        if close is None:
            return None
        end = close.end()
    return html[:end] + fragment + html[end:]


def restore_missing_anchors(original_html: str, new_html: str) -> str:
    """Put back the empty navigation anchors a model dropped from a block.

    These are the `<a id="page129"/>` and `<span epub:type="pagebreak"
    id="page_49"/>` elements that carry no text: page-list targets, footnote
    and endnote landing points, cross-reference destinations. Both passes lose
    them — translate takes essentially all of them (338 page anchors in one
    book, 4 survivors, and those four are in chapters it never touched), polish
    takes a further share. Nothing notices, because an element with no text
    cannot fail a content check, and re-polishing simply drops it again.

    They do not need a model. The element is empty, so restoring it is a copy,
    and the only open question is where it goes.

    **Placement is deliberately coarse: the paragraph, not the offset inside
    it.** Most anchors are not at a paragraph boundary — `_empty_anchors`
    reports **214 035 of 228 157 not sitting at the end of their block, 93.8 %**
    [re-measured 2026-09-08 over all 1 003 books; this line said 11 499 of
    18 520, a library twelve times smaller, and "mid-paragraph" was never a
    predicate the code has: `_empty_anchors` distinguishes at-end from
    not-at-end and nothing finer]. The property is what matters and it is not
    marginal: the paragraph they sit in has been rewritten — there is no honest way to
    recover a character offset from a rewrite, and a guessed one can land
    inside the wrong sentence. What is recoverable exactly is which paragraph
    an anchor belonged to, which is also the granularity a reader navigates at:
    "go to print page 129" and a footnote jump both land the reader on the
    paragraph. So anchors are restored at the head of their own block, in their
    original relative order, except those that sat after all the text, which go
    back at the tail. An anchor is never moved to a different paragraph, and
    one that is already present is never duplicated.

    Returns `new_html` unchanged when the block has no anchors or none are
    missing, which is the overwhelming majority of blocks.
    """
    anchors = _empty_anchors(original_html)
    if not anchors:
        return new_html
    present = {a[0] for a in _empty_anchors(new_html)}
    # An id can also come back attached to content (a model occasionally moves
    # the attribute onto a real element); treat that as present too.
    root = _parse_fragment_lenient(new_html)
    if root is not None:
        for el in root.iter():
            if isinstance(el.tag, str) and el.get("id"):
                present.add(el.get("id"))
    if all(ident in present for ident, _s, _e in anchors):
        return new_html

    out = new_html
    # Anchors that survived pin the order of the ones that did not. A block
    # with several anchors where only some came back is common — 1 623 blocks
    # in this library carry two or more — and putting the missing ones at the
    # head regardless would invert their order against a survivor that sits
    # mid-paragraph. On page anchors that reads in the reader as page numbers
    # running backwards, so a restored anchor goes immediately after the last
    # surviving anchor that preceded it in the source, and only falls back to
    # the block head when no such survivor exists.
    placed: list[str] = [ident for ident, _s, _e in anchors if ident in present]
    order = [ident for ident, _s, _e in anchors]
    for idx, (ident, serialised, at_end) in enumerate(anchors):
        if ident in present:
            continue
        spliced = None
        # Prefer pinning after the nearest already-placed anchor that precedes
        # this one in the source...
        for prev in reversed(order[:idx]):
            if prev in placed:
                spliced = _splice_at_anchor(out, prev, serialised)
                break
        # ...and otherwise before the nearest one that follows it. Without the
        # second direction an anchor with no predecessor lands at the block
        # head or tail and can end up on the wrong side of a survivor.
        if spliced is None:
            for nxt in order[idx + 1:]:
                if nxt in placed:
                    spliced = _splice_at_anchor(out, nxt, serialised, before=True)
                    break
        if spliced is None:
            spliced = out + serialised if at_end else serialised + out
        out = spliced
        placed.append(ident)
    logger.info(
        "Restored %d navigation anchor(s) the model dropped: %s",
        sum(1 for ident, _s, _e in anchors if ident not in present),
        [ident for ident, _s, _e in anchors if ident not in present],
    )
    return out


# ── Emphasis restoration ────────────────────────────────────────────────────
#
# Measured over 31 delivered books / 58 192 blocks: 870 blocks drop at least one
# emphasis element, 1 391 spans in total. `<i>pororoca</i>` ships as plain
# `pororoca`, and the reader loses the convention that marks a foreign word.
#
# Unlike an anchor, emphasis wraps TEXT, so putting it back generally means
# knowing which target-language words the italicised source words became. That
# is alignment, and there is no safe deterministic answer: 1 251 of the 1 391
# lost spans wrap text the translation legitimately rewrote, and a translation
# may also move emphasis to a different word on purpose.
#
# One subclass needs no alignment: emphasis on text the translation carried
# through UNCHANGED — foreign terms, proper nouns, publication titles, maths
# variables. `<i>saudade</i>`, `<i>Los Angeles Times</i>`, `<em>ω</em>`. That is
# 68 of the 1 391 spans (4.9 %), and every one of the 68 was read against its
# source before this shipped: all correct, no visible text altered anywhere in
# the library (scripts/measure_italic_restore.py enforces both properties).
#
# The remaining 95 % is out of reach without alignment and is NOT attempted —
# same reasoning as D-364. This is a partial, free, deterministic recovery, not
# a fix for the class.
_LETTER_OR_DIGIT_RE = re.compile(r"\w")
_EMPH_TAGS = frozenset({"i", "em", "b", "strong"})
_EMPH_CLASSES = frozenset({"i", "italic", "b", "bold"})
_BOLD_TAGS = frozenset({"b", "strong"})
_BOLD_CLASSES = frozenset({"b", "bold"})


def _is_emphasis(el) -> bool:
    if not isinstance(el.tag, str):
        return False
    tag = local_name(el).lower()
    if tag in _EMPH_TAGS:
        return True
    return tag == "span" and (el.get("class") or "").strip() in _EMPH_CLASSES


def _emphasis_kind(el) -> str:
    tag = local_name(el).lower()
    if tag in _BOLD_TAGS or (el.get("class") or "").strip() in _BOLD_CLASSES:
        return "bold"
    return "italic"


def _emphasis_elements(html: str) -> list:
    """Every emphasis element carrying visible text, in document order."""
    root = _parse_fragment_lenient(html)
    if root is None:
        return []
    return [
        el for el in root.iter()
        if el is not root and _is_emphasis(el)
        and "".join(el.itertext()).strip()
    ]


def _emphasis_deficit(original_html: str, new_html: str) -> Counter:
    """How many emphasis elements of each kind the translation is short of.

    Counted per KIND, never per (kind, text): `<i>eighty</i>` returning as
    `<i>åttio</i>` is a translation, and keying on text would call it a loss.
    """
    before = Counter(_emphasis_kind(e) for e in _emphasis_elements(original_html))
    after = Counter(_emphasis_kind(e) for e in _emphasis_elements(new_html))
    return Counter({
        k: n - after.get(k, 0) for k, n in before.items() if n > after.get(k, 0)
    })


def _wrap_single_occurrence(root, needle: str, template) -> bool:
    """Wrap the one occurrence of `needle` in `root` using `template`'s tag.

    Returns False unless the match is unambiguous: exactly one occurrence in
    the fragment, at word boundaries, inside a single text node (so no existing
    element is torn in half), and not already inside emphasis.
    """
    pattern = re.compile(r"(?<![^\W_])" + re.escape(needle) + r"(?![^\W_])")
    sites = []
    for el in root.iter():
        for attr in ("text", "tail"):
            value = getattr(el, attr)
            if not value:
                continue
            for m in pattern.finditer(value):
                sites.append((el, attr, m.start(), m.end()))
    if len(sites) != 1:
        return False
    el, attr, start, end = sites[0]
    # Already emphasised, just not as its own element: the block has
    # `<span class="i">60 Minutes</span>` where the source had `<i>60</i>
    # Minutes`. The deficit is real by count, but wrapping here would nest
    # emphasis inside emphasis — and the reader already sees what was meant.
    scope = el if attr == "text" else el.getparent()
    while scope is not None and scope is not root:
        if _is_emphasis(scope):
            return False
        scope = scope.getparent()
    value = getattr(el, attr)
    new_el = etree.Element(template.tag, dict(template.attrib))
    new_el.text = value[start:end]
    new_el.tail = value[end:]
    if attr == "text":
        el.text = value[:start]
        el.insert(0, new_el)
    else:
        el.tail = value[:start]
        parent = el.getparent()
        if parent is None:
            return False
        parent.insert(list(parent).index(el) + 1, new_el)
    return True


def restore_lost_emphasis(original_html: str, new_html: str) -> str:
    """Re-wrap emphasis whose text the translation carried through verbatim.

    Returns `new_html` unchanged unless something is both missing and
    unambiguously locatable. Never alters visible text — it only adds elements
    the source already had, around characters that are already present.
    """
    deficit = _emphasis_deficit(original_html, new_html)
    if not deficit:
        return new_html
    source_spans = _emphasis_elements(original_html)
    if not source_spans:
        return new_html
    root = _parse_fragment_lenient(new_html)
    if root is None:
        return new_html
    surviving = {
        (_emphasis_kind(e), "".join(e.itertext()).strip())
        for e in _emphasis_elements(new_html)
    }
    restored: list[str] = []
    for el in source_spans:
        kind = _emphasis_kind(el)
        if deficit.get(kind, 0) <= 0:
            continue
        text = "".join(el.itertext()).strip()
        if not _LETTER_OR_DIGIT_RE.search(text):
            continue  # punctuation only — invisible, and one more way to be wrong
        if (kind, text) in surviving:
            continue  # this very span survived; the deficit is a different one
        if _wrap_single_occurrence(root, text, el):
            restored.append(text)
            deficit[kind] -= 1
    if not restored:
        return new_html
    logger.info(
        "Restored %d emphasis span(s) the model dropped: %s",
        len(restored), restored[:5],
    )
    # Serialised by _inner_html (method="html"), so an empty
    # `<span id="page254"></span>` elsewhere in the block stays paired rather
    # than self-closing. XML serialisation would rewrite every empty element in
    # every block this touched — a change this function has no business making.
    return _inner_html(root)


def _links_with_text(html: str) -> dict[str, int]:
    """{link target: how many <a> elements with that target carry visible text}.

    Keyed on href, falling back to id, because that is the part a rewrite
    cannot legitimately change: the marker text may be re-typeset, the
    destination may not.
    """
    root = _parse_fragment_lenient(html)
    if root is None:
        return {}
    out: dict[str, int] = {}
    for el in root.iter():
        if el is root or not isinstance(el.tag, str):
            continue
        if local_name(el) != "a":
            continue
        if not "".join(el.itertext()).strip():
            continue
        key = el.get("href") or el.get("id")
        if key:
            out[key] = out.get(key, 0) + 1
    return out


def _lost_link_text(original_html: str, polished_html: str) -> list[str]:
    """Link targets whose visible text the polish dropped.

    The invisible one. `<a href="…#ch01e53">53</a>` comes back as
    `<a href="…#ch01e53"></a>`, or the whole element is simply gone — and
    either way the footnote number has vanished from the page while every
    structural check still passes: the block count is right, the block is not
    empty, the XML is valid, and a tag multiset sees the anchor as present (or
    as one dropped tag among the hundreds a legitimate rewrite drops).

    Measured over 26 862 rewritten blocks in 31 books: 321 blocks in 5 books,
    1.20 %. 319 anchors removed outright, 2 emptied in place. Every distinct
    shape was inspected — 290 numeric endnote markers, 23 cross-references,
    6 visible URLs — and none is a legitimate rewrite. See
    docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md §8.

    Scoped to `<a>` on purpose. The same rule applied to any element that lost
    its text fires on 232 blocks whose dominant class is emphasis restructuring
    (`<span>`, `<i>`, `<em>`, `<strong>` — 501 of 528 occurrences), where the
    words survive in the surrounding prose and nothing is lost.
    """
    before = _links_with_text(original_html)
    if not before:
        return []
    after = _links_with_text(polished_html)
    return sorted(k for k, n in before.items() if after.get(k, 0) < n)


# ── Renumbered-response guard (polish pass, batch AND realtime) ──────────────
#
# The failure this exists for: the model merges two input blocks into one output
# block and then renumbers everything after it, so a response that satisfies the
# id contract on its face — contiguous ids, right count, valid JSON — carries the
# NEXT paragraph's prose under each id. Nothing structural can see it: the block
# count matches, no block is empty, the XML is valid, and `_validate` compares id
# SETS, which a renumbering preserves. 273 paragraphs across 6 books shipped that
# way over ten weeks. Full evidence: docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md.
#
# The test is RELATIVE, not absolute, and that is the whole design. An absolute
# similarity floor was measured over 51 705 real blocks and does not work: the
# clean and drifted populations overlap on every metric tried, because polish at
# intensity `strong` legitimately rewrites short blocks past any threshold that
# still catches drift (§5.4). Asking instead whether a NEIGHBOURING source block
# explains this output better than its own id does has no language-dependent
# constant, is unaffected by how hard the polish rewrites, and was measured at 2
# false positives in 51 705 blocks.
#
# Constants, and why they are these values:
#   n = 3 char-grams   n=4 and n=3 are indistinguishable on Latin script (275 vs
#                      274 flags over the library, same 8 books), but on Japanese
#                      n=3 recovers 94% of drift against n=4's 81%. n=2 adds two
#                      false-positive books on Latin. Word n-grams are NOT usable:
#                      `\w+` returns one token per run of kana/kanji, so every
#                      Japanese block scores 0.000 (§6.3).
#   Jaccard, never     |A∩B| / min(|A|,|B|) is degenerate on short blocks — a
#   min()              three-word heading scores 1.00 against any long paragraph
#                      containing those words. A first replay using it reported
#                      drift in 20 books; all the small counts were headings and
#                      one-line dialogue turns posing as their neighbour's source.
#   window ±8          Insensitive: ±4 to ±12 moves the library-wide count by one
#   margin 0.15        block, 0.10 to 0.20 by seventeen. Not tuned, just bounded.
#   run length 3       One flagged block is noise; three consecutive ids agreeing
#                      on the same offset is a renumbering.
#
# D-361 — the window is no longer the reach of the check, only the reach of its
# cheap pass. The calibration above was run on a corpus whose every offset was
# 1 or 2, which is why "±4 to ±12 changes nothing" read as "the window does not
# matter". It bounded the check: a live Mistral run merged TEN pairs of blocks
# in one 154-block request and shifted the rest by +10, and the ±8 search could
# not see its own source. The offset is bounded only by the number of merges,
# so no fixed window is safe — but an unbounded O(n^2) search costs 14x (5.8 s
# on the library's 1611-block chapter). `_candidate_drift_offsets` full-searches
# a bounded SAMPLE first to learn which offsets this chapter actually contains,
# then the per-id pass searches the window UNION those offsets. Measured over
# 961 polished chapters: the probe finds all 13 drifted chapters the unbounded
# search finds, adds no chapter it does not, and costs 28 s against the
# unbounded 104 s and the window-only 8 s (~30 ms/chapter).
_DRIFT_NGRAM = 3
_DRIFT_WINDOW = 8
_DRIFT_MARGIN = 0.15
_DRIFT_RUN_LENGTH = 3
# Probe: output blocks full-searched to learn this chapter's offsets, and how
# often an offset must recur before the full pass will spend time on it. The
# min-hits floor is _DRIFT_RUN_LENGTH for the same reason the run-length rule
# exists — one or two agreeing blocks is what coincidence produces.
_DRIFT_PROBE_SAMPLE = 48
_DRIFT_PROBE_MIN_HITS = _DRIFT_RUN_LENGTH
# Below this many characters a block carries no usable signal either way.
_DRIFT_MIN_CHARS = 15
# How many unflagged ids a segment may span before it stops being one segment.
# See _bridge_drift_gaps.
_DRIFT_BRIDGE = 4


def _char_ngrams(text: str, n: int = _DRIFT_NGRAM) -> set[str]:
    """Lower-cased character n-gram set. Tokenizer-free on purpose: it is the
    only family of metrics that behaves the same on Latin script and on CJK."""
    t = text.lower()
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


# --- cross-language drift detection -------------------------------------
#
# The same failure on the TRANSLATE side, where `_char_ngrams` cannot be the
# comparable value: source and output are different languages, so a correctly
# translated block shares almost no n-gram with its own source by construction.
# Everything downstream of the similarity function is language-agnostic and is
# reused as-is — only the block -> comparable step is replaced.
#
# Signals, and why these (measured over 63 books / 1 462 chapters / 121 523
# block pairs, docs/TRANSLATE_DRIFT_DETECTION_INVESTIGATION.md §3; `self` is a
# block against its own source, `nbr` against its neighbour's):
#   structure     tags + id/href attrs + digit runs, pooled. self 1.000 /
#                 nbr 0.000 — decisive when present, absent in ~58 % of blocks.
#                 A page anchor or a year is a fingerprint; most prose has none.
#   punctuation   self 0.625 / nbr 0.231, absent in only 4 % — the broad,
#                 middling signal that covers what structure misses.
#   length        self 0.954 / nbr 0.491, NEVER absent. Blunt on its own
#                 (self p05 0.797 sits below nbr p95 0.946) and load-bearing
#                 anyway, because it is the only signal plain prose always has.
#   NOT tags      alone: nbr p95 is 1.000. Two consecutive plain <p> have
#                 identical tag profiles, so tags-only fires constantly.
#   NOT proper    nouns / capitalised words: self 0.167. Target-language
#                 inflection and case changes break the match far more often
#                 than intuition suggests.
# Weights 3/2/1.5 are ordered by that separation and are NOT tuned; a signal
# absent on both sides drops out and its weight is redistributed (§6.1).
#
# Margin 0.30, not polish's 0.15 — this is the one constant that must NOT be
# shared. Measured against hand-read ground truth over the real library (§10.3):
# at 0.15 the check fires on 6 % of HEALTHY chapters; at 0.20 precision is 4 %
# (25 flagged, 1 real); at 0.30 it is 20 % (5 flagged, 1 real). Recall is
# unaffected — the one real drifted chapter is caught at every setting, so the
# looser thresholds buy false alarms and nothing else.
#
# DETECTION ONLY, and that is a measurement, not caution. `realign_polished_blocks`
# repairs because same-language similarity is near-perfect. At 20 % precision a
# repair would corrupt four healthy chapters per real one fixed (§6.2, §10.3).
_XLANG_DRIFT_MARGIN = 0.30
_XLANG_W_STRUCT = 3.0
_XLANG_W_PUNCT = 2.0
_XLANG_W_LENGTH = 1.5
# Quotation marks, dashes and terminators that survive translation. Deliberately
# includes both ASCII and typographic forms plus guillemets: quote style is
# normalised per target language, so a block may legitimately switch form — what
# is compared is the COUNT profile, which changes far less than the glyphs.
_XLANG_PUNCT = set("“”‘’\"'—–?!:;,.()«»")
_XLANG_TAG_RE = re.compile(r"<\s*([a-zA-Z][a-zA-Z0-9]*)")
_XLANG_ATTR_RE = re.compile(r'\b(?:id|href)\s*=\s*"([^"]*)"')
_XLANG_NUM_RE = re.compile(r"\d+")

# (structure counter, punctuation counter, text length)
XlangFeatures = tuple[Counter, Counter, int]


def _xlang_features(html: str) -> XlangFeatures:
    """Reduce a block to what survives being translated.

    Takes raw inner HTML, not stripped text: the tag and attribute signals live
    in the markup, and the anchors are the strongest fingerprint available.
    """
    text = _strip_tags_regex(html).strip()
    struct: Counter = Counter()
    for tag in _XLANG_TAG_RE.findall(html):
        struct["t:" + tag.lower()] += 1
    for attr in _XLANG_ATTR_RE.findall(html):
        struct["a:" + attr] += 1
    for num in _XLANG_NUM_RE.findall(text):
        struct["n:" + num] += 1
    punct = Counter(c for c in text if c in _XLANG_PUNCT)
    return struct, punct, len(text)


def _bag_similarity(a: Counter, b: Counter) -> float | None:
    """Symmetric Jaccard over two multisets. None means "neither side carries
    this signal", which must not be scored as disagreement — it is no evidence
    at all, and the weight belongs to the signals that did fire."""
    if not a and not b:
        return None
    union = sum((a | b).values())
    return sum((a & b).values()) / union if union else None


def _xlang_similarity(a: XlangFeatures, b: XlangFeatures) -> float:
    """Cross-language block similarity in [0, 1].

    Same contract as `_block_similarity` so the detection machinery does not
    care which one it was handed: symmetric, and 0.0 when there is no signal
    rather than a division error.
    """
    struct_a, punct_a, len_a = a
    struct_b, punct_b, len_b = b
    weighted: list[tuple[float, float]] = []
    struct = _bag_similarity(struct_a, struct_b)
    if struct is not None:
        weighted.append((_XLANG_W_STRUCT, struct))
    punct = _bag_similarity(punct_a, punct_b)
    if punct is not None:
        weighted.append((_XLANG_W_PUNCT, punct))
    if len_a or len_b:
        ratio = min(len_a, len_b) / max(len_a, len_b) if len_a and len_b else 0.0
        weighted.append((_XLANG_W_LENGTH, ratio))
    if not weighted:
        return 0.0
    return sum(w * v for w, v in weighted) / sum(w for w, _ in weighted)


def _block_similarity(a: set[str], b: set[str]) -> float:
    """Symmetric Jaccard over n-gram sets.

    Symmetric is load-bearing — see the `min()` note above. Empty on either
    side means "no signal", which is 0.0 rather than a division error.
    """
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class RealignResult:
    """Outcome of the renumbered-response check for one chapter.

    `blocks` is the list the apply loop should use instead of the model's own:
    same {"id", "html"} shape, with any renumbered segment re-indexed and with
    every id the check could not vouch for removed. Removed ids are not lost —
    both apply loops already rescue any translatable block they did not write,
    so dropping an id here routes it to `_polish_single_block`, which processes
    one paragraph with no ids in play and therefore cannot renumber.
    """

    blocks: list[dict]
    segments: tuple[tuple[int, int, int], ...] = ()
    remapped: int = 0
    dropped: tuple[int, ...] = ()
    flagged: tuple[tuple[int, int, float, float], ...] = ()

    @property
    def realigned(self) -> bool:
        return bool(self.segments)


def _candidate_drift_offsets(
    src_grams: dict[int, object],
    out_grams: dict[int, object],
    similarity: Callable[[object, object], float] = _block_similarity,
    margin: float = _DRIFT_MARGIN,
) -> set[int]:
    """Coarse global probe: which offsets does this chapter actually contain?

    Full-searches at most _DRIFT_PROBE_SAMPLE output blocks, evenly spaced, and
    keeps the offsets that at least _DRIFT_PROBE_MIN_HITS of them agree on. The
    per-id pass then searches the local window plus these, so a renumbering is
    detectable at any distance without paying for an all-pairs search.

    Skipped entirely when the response is small enough that the window already
    spans it — there is nothing further away to find. That is the common case
    (median chapter: 24 blocks), which is why the probe barely moves the cost.

    `similarity` / `margin` are what make this reusable across the polish and
    translate checks. The defaults are the polish path's own values, so its
    behaviour is unchanged; the translate path passes `_xlang_similarity` and
    `_XLANG_DRIFT_MARGIN`. Values are opaque here — n-gram sets or feature
    tuples, this never inspects them.
    """
    if len(out_grams) <= 2 * _DRIFT_WINDOW + 1:
        return set()
    ids = sorted(out_grams)
    step = max(1, len(ids) // _DRIFT_PROBE_SAMPLE)
    hits: dict[int, int] = {}
    for rid in ids[::step][:_DRIFT_PROBE_SAMPLE]:
        own_src = src_grams.get(rid)
        if own_src is None:
            continue
        out = out_grams[rid]
        own = similarity(own_src, out)
        best_id, best = rid, own
        for j, cand in src_grams.items():
            if j == rid:
                continue
            score = similarity(cand, out)
            if score > best:
                best_id, best = j, score
        if best_id != rid and best - own > margin:
            hits[best_id - rid] = hits.get(best_id - rid, 0) + 1
    return {off for off, n in hits.items() if n >= _DRIFT_PROBE_MIN_HITS}


def _flag_drifted_ids(
    src_grams: dict[int, object],
    out_grams: dict[int, object],
    extra_offsets: Iterable[int] = (),
    similarity: Callable[[object, object], float] = _block_similarity,
    margin: float = _DRIFT_MARGIN,
) -> dict[int, tuple[int, float, float]]:
    """Per-id relative test: does a neighbouring source block explain this
    output better than its own id does?

    Returns {block_id: (offset, own_score, best_score)} for flagged ids only.
    The offset is `best_source_id - block_id`, i.e. +1 means "this output is
    really the polish of the NEXT source block".

    `extra_offsets` widens the search beyond the local window by exactly the
    offsets `_candidate_drift_offsets` found evidence for — see the calibration
    note above for why a fixed window cannot bound this check.

    Each extra offset is searched in BOTH directions, which is not tidiness: the
    post-repair pass reuses this with the same offsets, and a block the repair
    moved by +o that should have stayed put now sits o positions PAST its own
    source, so only -o finds it. Searching one direction there would vouch for
    the block it just failed to fix.

    `similarity` / `margin` default to the polish path's values so that path is
    unchanged; the translate check passes its own. See `_candidate_drift_offsets`.
    """
    extra = {int(o) for o in extra_offsets if o}
    extra |= {-o for o in extra}
    flagged: dict[int, tuple[int, float, float]] = {}
    for rid, out in out_grams.items():
        own_src = src_grams.get(rid)
        if own_src is None:
            continue
        own = similarity(own_src, out)
        best_id, best = rid, own
        probes = set(range(rid - _DRIFT_WINDOW, rid + _DRIFT_WINDOW + 1))
        probes |= {rid + o for o in extra}
        for j in probes:
            if j == rid:
                continue
            cand = src_grams.get(j)
            if cand is None:
                continue
            score = similarity(cand, out)
            if score > best:
                best_id, best = j, score
        if best_id != rid and best - own > margin:
            flagged[rid] = (best_id - rid, own, best)
    return flagged


def _bridge_drift_gaps(
    ids: list[int], offsets: dict[int, int],
) -> dict[int, int]:
    """Fill short unflagged gaps between two ids that agree on the same offset.

    A renumbering shifts every block after the merge point, but not every
    shifted block *flags*: a two-word line has no signal, and two adjacent
    paragraphs occasionally overlap enough that neither wins by the margin. On
    the real responses those gaps are short (2 ids in one chapter, alternating
    single ids in another) and they sit squarely inside a region where the ids
    on both sides agree. Leaving them out is not neutral — they would keep the
    neighbour's prose while everything around them is repaired.

    Bounded at _DRIFT_BRIDGE ids so this cannot swallow a genuine re-sync, and
    safe when it over-reaches anyway: a bridged id that was actually aligned
    fails the post-realign verification and goes to rescue.
    """
    filled = dict(offsets)
    anchors = [i for i, rid in enumerate(ids) if offsets.get(rid)]
    for a, b in zip(anchors, anchors[1:]):
        gap = b - a - 1
        if gap <= 0 or gap > _DRIFT_BRIDGE:
            continue
        offset = offsets[ids[a]]
        if offsets[ids[b]] != offset:
            continue
        for k in range(a + 1, b):
            filled[ids[k]] = offset
    return filled


def _drift_segments(
    ids: list[int], flagged: dict[int, tuple[int, float, float]],
) -> list[tuple[int, int, int]]:
    """Maximal runs of >= _DRIFT_RUN_LENGTH consecutive returned ids that agree
    on the same non-zero offset. Consecutive means "adjacent in the response",
    not "adjacent integers": the payload skips structural blocks, so the ids a
    chapter sends are not a dense range.
    """
    offsets = _bridge_drift_gaps(
        ids, {rid: v[0] for rid, v in flagged.items()},
    )
    segments: list[tuple[int, int, int]] = []
    run: list[int] = []
    run_offset: int | None = None
    for rid in ids:
        offset = offsets.get(rid, 0)
        if offset and offset == run_offset:
            run.append(rid)
            continue
        if run_offset is not None and len(run) >= _DRIFT_RUN_LENGTH:
            segments.append((run[0], run[-1], run_offset))
        run = [rid] if offset else []
        run_offset = offset or None
    if run_offset is not None and len(run) >= _DRIFT_RUN_LENGTH:
        segments.append((run[0], run[-1], run_offset))
    return segments


@dataclass(frozen=True)
class TranslationDriftReport:
    """Outcome of the renumbered-response check on the TRANSLATE side.

    Reports; never rewrites. There is no `blocks` field on purpose — unlike
    `RealignResult`, this carries no corrected output, because at the measured
    precision a repair does more harm than good (see `_XLANG_DRIFT_MARGIN`).
    Callers log it and count it; nothing downstream consumes it as content.
    """

    segments: tuple[tuple[int, int, int], ...] = ()
    flagged: tuple[tuple[int, int, float, float], ...] = ()

    @property
    def drifted(self) -> bool:
        return bool(self.segments)

    @property
    def block_count(self) -> int:
        """How many block ids sit inside a flagged segment."""
        return sum(last - first + 1 for first, last, _ in self.segments)


def detect_translation_drift(
    source_html: dict[int, str],
    translated_html: dict[int, str],
    *,
    chapter: str = "?",
) -> TranslationDriftReport:
    """Detect a renumbered translate response. Detection only — never repairs.

    Same failure as `realign_polished_blocks` catches on the polish side: the
    model merges two input blocks into one output and renumbers the rest of the
    response one step, leaving the id SET complete so `_validate` passes
    (translator._validate, jobs' equivalents) and the block count matches.

    Shared by the realtime path (`translate_chapter`) and the batch finalizer
    (`app.jobs`), which reach it with different payload shapes and therefore
    hand it plain {id: inner_html} maps — the same one-owner-for-one-rule shape
    D-240 and part 12's K2/K3 kept finding split in two.

    Why no repair: see `_XLANG_DRIFT_MARGIN`. Precision against hand-read ground
    truth is 20 % at the shipped margin, so re-indexing would corrupt four
    healthy chapters per real one fixed. The caller's job is to log, count, and
    let a human look — the flagged blocks are NOT routed to rescue either, since
    four in five would be re-billed for nothing.

    Returns an empty report when nothing is flagged, so the cost on a healthy
    chapter is one feature tuple per block and nothing else (~5 ms/chapter,
    ~158 ms for a 30-chapter book).
    """
    # The OUTPUT gate is the load-bearing one: the per-id pass iterates output
    # ids, so gating there is what stops a two-word line from voting. The
    # SOURCE gate is defensive rather than behavioural — the length term
    # already makes a short source block a poor candidate for a long output
    # (measured 0.78 against 0.99 for the right block), so removing it changes
    # no current outcome. It is kept for symmetry and because that protection
    # is a property of the CURRENT weights: re-weight or drop the length term
    # (§6.1 is explicit that the weights are untuned) and short blocks become
    # attractive wrong candidates again with nothing else to stop them.
    src_feats = {
        bid: _xlang_features(html)
        for bid, html in source_html.items()
        if len(_strip_tags_regex(html).strip()) >= _DRIFT_MIN_CHARS
    }
    out_feats = {
        bid: _xlang_features(html)
        for bid, html in translated_html.items()
        if len(_strip_tags_regex(html).strip()) >= _DRIFT_MIN_CHARS
    }
    if not src_feats or not out_feats:
        return TranslationDriftReport()

    probe_offsets = _candidate_drift_offsets(
        src_feats, out_feats, _xlang_similarity, _XLANG_DRIFT_MARGIN,
    )
    flagged = _flag_drifted_ids(
        src_feats, out_feats, probe_offsets,
        _xlang_similarity, _XLANG_DRIFT_MARGIN,
    )
    if not flagged:
        return TranslationDriftReport()

    flag_log = tuple(
        (rid, off, round(own, 4), round(best, 4))
        for rid, (off, own, best) in sorted(flagged.items())
    )
    segments = _drift_segments(sorted(out_feats), flagged)
    if not segments:
        # Isolated flags with no consistent run. On the real library this is by
        # far the common case for structurally repetitive prose, and it is not a
        # renumbering — info, not warning, or every book with parallel sentence
        # structure trains the user to ignore the log.
        logger.info(
            "Translate drift check (chapter=%s): %d isolated flag(s), no run "
            "of %d — no drift: %s",
            chapter, len(flagged), _DRIFT_RUN_LENGTH,
            [(rid, off) for rid, off, _o, _b in flag_log][:20],
        )
        return TranslationDriftReport(flagged=flag_log)

    report = TranslationDriftReport(
        segments=tuple(segments), flagged=flag_log,
    )
    logger.warning(
        "Translate drift check (chapter=%s): response appears renumbered — "
        "segment(s) %s, %d block(s) affected. NOT auto-corrected (precision at "
        "this threshold is ~20%%); verify the chapter by hand.",
        chapter,
        [(f, l, f"{o:+d}") for f, l, o in segments],
        report.block_count,
    )
    return report


def realign_polished_blocks(
    blocks_payload: list[dict],
    polished: list[dict],
    *,
    chapter: str = "?",
) -> RealignResult:
    """Detect a renumbered polish response and repair it where that is safe.

    Shared by the batch finalizer (app.jobs._apply_polish_results_to_chapter)
    and the realtime path (polish_chapter_blocks) so the two cannot drift apart
    — the two-copies-of-one-rule shape D-240 and part 12's K2/K3 kept finding.

    Repair, and why it is verified rather than trusted: re-indexing a segment by
    its offset recovers the bulk of the work, but it cannot be right everywhere.
    The merge point has no source (two inputs became one output, so one input
    has no polish at all) and the response ends before the last id, so the tail
    is short by the same amount. Those seams, and any block that still fails the
    relative test after re-indexing, are dropped from the result and left to the
    caller's rescue loop.

    Returns the model's own list unchanged when nothing is flagged, so the cost
    on a healthy response is one n-gram set per block and nothing else.
    """
    src_text = {
        int(b["id"]): _strip_tags_regex(b.get("html") or "").strip()
        for b in blocks_payload
        if isinstance(b, dict) and "id" in b
    }
    by_id: dict[int, str] = {}
    for t in polished:
        if not isinstance(t, dict) or "id" not in t:
            continue
        html = t.get("html")
        if not isinstance(html, str):
            continue
        try:
            by_id[int(t["id"])] = html
        except (TypeError, ValueError):
            continue
    if not by_id:
        return RealignResult(blocks=list(polished))

    src_grams = {
        bid: _char_ngrams(text)
        for bid, text in src_text.items()
        if len(text) >= _DRIFT_MIN_CHARS
    }
    out_text = {rid: _strip_tags_regex(html).strip() for rid, html in by_id.items()}
    out_grams = {
        rid: _char_ngrams(text)
        for rid, text in out_text.items()
        if len(text) >= _DRIFT_MIN_CHARS
    }

    # The probe runs BEFORE the per-id pass, not as a fallback after it comes
    # back empty: a renumbering far outside the window still produces a handful
    # of in-window flags (two adjacent paragraphs occasionally beat each other),
    # so "the cheap pass found nothing" is not the signal that a wider search is
    # needed. Both passes are cheap enough to always run.
    probe_offsets = _candidate_drift_offsets(src_grams, out_grams)
    flagged = _flag_drifted_ids(src_grams, out_grams, probe_offsets)
    if not flagged:
        return RealignResult(blocks=list(polished))

    ids = sorted(by_id)
    segments = _drift_segments(ids, flagged)
    flag_log = tuple(
        (rid, off, round(own, 4), round(best, 4))
        for rid, (off, own, best) in sorted(flagged.items())
    )
    if not segments:
        # Isolated flags without a consistent run: not a renumbering. Two such
        # blocks exist in the whole 51 705-block library and both were false
        # positives on inspection, so this must not throw work away — log and
        # let the response through untouched.
        logger.info(
            "Polish drift check (chapter=%s): %d isolated flag(s), no run of "
            "%d — response accepted as-is: %s",
            chapter, len(flagged), _DRIFT_RUN_LENGTH,
            [(rid, off) for rid, off, _o, _b in flag_log],
        )
        return RealignResult(blocks=list(polished), flagged=flag_log)

    in_segment = {}
    for first, last, offset in segments:
        for rid in ids:
            if first <= rid <= last:
                in_segment[rid] = offset

    # Collect every candidate for each target slot: an unflagged id claims its
    # own slot, a segment id claims slot+offset. Where both claim the same slot
    # — which happens at the tail seam, where the last unflagged block sits
    # exactly where the segment wants to shift into — score both against the
    # source block and keep the better one rather than picking by rule.
    candidates: dict[int, list[tuple[float, int, str]]] = {}
    for rid, html in by_id.items():
        target = rid + in_segment.get(rid, 0)
        if target not in src_text:
            continue
        text = _strip_tags_regex(html).strip()
        score = _block_similarity(
            src_grams.get(target, set()), _char_ngrams(text),
        ) if len(text) >= _DRIFT_MIN_CHARS else 0.0
        candidates.setdefault(target, []).append((score, rid, html))
    corrected: dict[int, str] = {}
    remapped = 0
    for target, claims in candidates.items():
        score, rid, html = max(claims, key=lambda c: (c[0], -abs(c[1] - target)))
        corrected[target] = html
        if rid != target:
            remapped += 1

    # Verify: re-indexing is a hypothesis, not a guarantee. Anything that still
    # matches a neighbour better than its own block goes to rescue.
    recheck_grams = {
        bid: _char_ngrams(text)
        for bid, text in (
            (b, _strip_tags_regex(h).strip()) for b, h in corrected.items()
        )
        if len(text) >= _DRIFT_MIN_CHARS
    }
    # Same offsets on the verification pass — `probe_offsets`, NOT the local
    # `candidates` slot-claim map above, which shares nothing but a name. A
    # block the repair left sitting on a far-away neighbour is exactly what
    # this is for, and the local window cannot see it: the pass would vouch for
    # the block it just failed to fix.
    still_bad = _flag_drifted_ids(src_grams, recheck_grams, probe_offsets)
    dropped = tuple(sorted(still_bad))
    for bid in dropped:
        corrected.pop(bid, None)

    logger.warning(
        "Polish drift check (chapter=%s): response renumbered — segment(s) %s, "
        "%d block(s) re-indexed, %d left to rescue (%s)",
        chapter,
        [(f, l, f"{o:+d}") for f, l, o in segments],
        remapped, len(dropped), list(dropped)[:20],
    )
    return RealignResult(
        blocks=[{"id": bid, "html": corrected[bid]} for bid in sorted(corrected)],
        segments=tuple(segments),
        remapped=remapped,
        dropped=dropped,
        flagged=flag_log,
    )


def _log_polish_drift_evidence(
    chapter: str,
    blocks_per_request: int,
    blocks_payload: list[dict],
    polished_blocks: list[dict],
    realign: RealignResult,
) -> None:
    """Emit the per-block evidence behind a drift verdict, not just the verdict.

    Read this before changing it. The adaptive cap is an experiment on itself —
    halve the request size, see whether drift stops — and the verdict alone
    cannot settle that. A run of three flags is what *declares* a renumbering,
    so halving to 30 blocks and having the drift come back as a two-block tail
    would read as zero events, and the conclusion "the cap fixed it" would be
    indistinguishable from "the drift fell below the detection floor".

    So every flagged block is logged with its own score, the neighbour that beat
    it and the margin, next to the request's block count. That series can be
    re-scored against a shorter run length afterwards without re-running
    anything. See docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md §7.1.
    """
    if not realign.flagged:
        return
    logger.warning(
        "Polish drift evidence chapter=%s blocks_per_request=%d payload=%d "
        "returned=%d kept=%d verdict=%s segments=%s flagged=%d",
        chapter, blocks_per_request, len(blocks_payload), len(polished_blocks),
        len(realign.blocks),
        "renumbered" if realign.realigned else "isolated-flags",
        [(f, l, o) for f, l, o in realign.segments], len(realign.flagged),
    )
    for block_id, offset, own, best in realign.flagged:
        logger.warning(
            "Polish drift evidence chapter=%s block=%d offset=%+d own=%.4f "
            "best=%.4f margin=%.4f",
            chapter, block_id, offset, own, best, best - own,
        )


# ── Omission guard (translate-pass only) ─────────────────────────────────────

# Char-ratio below which a translated block is treated as silent content
# omission — the model returned only partial content (dropped sentences or
# clauses). Calibrated against EN->Swedish and EN->Spanish runs (15 books,
# ~21k blocks): every genuine omission measured a ratio <= 0.70, while the
# shortest legitimate translation was 0.78. 0.60 sits clear of both.
#
# WARNING: this threshold is calibrated for NON-CJK target languages only.
# If a CJK target (Chinese/Japanese/Korean) is ever used in anger, the value
# MUST be re-checked against CJK data — CJK legitimately compresses prose to
# ~25-40% of the source character count and would false-positive here.
_OMISSION_RATIO_THRESHOLD = 0.60

# Source blocks with fewer non-whitespace chars than this are exempt: short
# blocks (headings, numbers, one-liners) have noisy length ratios.
_OMISSION_MIN_SOURCE_CHARS = 200

# Upper bound of the "near-miss" band. Blocks with a ratio between the
# omission threshold and this value are logged for tail-data collection but
# not acted on. The investigation found legitimate translations start around
# 0.78, so 0.85 brackets the suspicious zone with margin.
_OMISSION_NEAR_MISS_MAX = 0.85


def _is_cjk_target(target_language: str) -> bool:
    """True when the target language is Chinese, Japanese, or Korean.

    The omission guard's char-count ratio (_OMISSION_RATIO_THRESHOLD) is
    calibrated for non-CJK targets only. CJK scripts legitimately compress prose
    to ~25-40% of the source character count, so the guard reads every
    substantial block as a silent omission — false-positiving the whole book and
    (in batch) triggering a full realtime chapter-redo at realtime cost. Callers
    skip the ratio check for CJK targets rather than act on a metric that does
    not apply to them."""
    t = (target_language or "").lower()
    return any(
        k in t for k in ("chinese", "japanese", "korean", "mandarin", "cantonese")
    )


def _omission_ratio(original_html: str, translated_html: str) -> float | None:
    """Non-whitespace char ratio translated/original.

    Returns None when the source block is too short to judge
    (< _OMISSION_MIN_SOURCE_CHARS non-whitespace chars).
    """
    o_chars = len("".join(_strip_tags_safe(original_html).split()))
    if o_chars < _OMISSION_MIN_SOURCE_CHARS:
        return None
    t_chars = len("".join(_strip_tags_safe(translated_html).split()))
    return t_chars / o_chars


def _looks_like_omission(original_html: str, translated_html: str) -> bool:
    """True if the translation is suspiciously SHORTER than the source.

    Detects silent content omission — a block that comes back only
    partially translated. The mirror of `_looks_like_hallucination`,
    which guards only the expansion direction.

    TRANSLATE-PASS ONLY. Must never be called from the polish pass:
    polish legitimately tightens prose, so a shorter result there is
    expected, not a defect.

    Only fires on substantial source blocks (>= _OMISSION_MIN_SOURCE_CHARS
    non-whitespace chars). Expanded output (ratio >= 1) never fires.
    """
    ratio = _omission_ratio(original_html, translated_html)
    return ratio is not None and ratio < _OMISSION_RATIO_THRESHOLD


@dataclass
class ChapterOmissionReport:
    """Per-chapter result of the translate-pass omission guard.

    escalated: block ids whose FINAL applied content is still below the
      omission threshold (the re-translation also came back shrunk). The
      content is kept — reverting to source is worse — but the chapter
      should be surfaced for review.
    near_miss: (block_id, ratio) for blocks above the threshold but inside
      the suspicious near-miss band. Diagnostics only — no action taken.
    """

    escalated: list[int] = field(default_factory=list)
    near_miss: list[tuple[int, float]] = field(default_factory=list)

    # Renumbered-response detection (detect_translation_drift). Diagnostics
    # only — nothing is re-indexed and no block is re-billed, because at the
    # shipped threshold four flags in five are false. Present so a caller can
    # surface the chapter for review rather than only finding it in the log.
    drift_segments: tuple[tuple[int, int, int], ...] = ()
    drift_blocks: int = 0

    # Set when translate_chapter returns the ORIGINAL because the chapter
    # genuinely failed, as opposed to the two benign cases where returning the
    # original is the right answer (a chapter with no <p> blocks, or none with
    # translatable text — an image plate, say). All four returns look identical
    # to the caller, so without this flag a real failure is written to disk as
    # source bytes with no EPYX-UNTRANSLATED stamp: byte-identical to a
    # deliberate skip, invisible to _chapter_has_untranslated /
    # count_untranslated_blocks, and frozen forever by the resume-skip
    # (xhtml_path.exists()). Recover cannot reach it either — salvage only
    # re-attempts marker-bearing chapters.
    #
    # The batch path already refuses to write such a give-up
    # (_redo_whole_garbled_chapter, jobs.py — "output == input" → return None →
    # fall back to per-block rescue so failures are stamped). This is the
    # realtime half of that guard. Value is a short human-readable reason; it
    # reaches the user through the completion warning.
    failed_reason: str | None = None


_SYSTEM_TEMPLATE = """\
You are a professional literary translator. Translate the paragraph blocks below into {target_language}.

INPUT FORMAT:
{{"blocks": [{{"id": 0, "html": "She read <span class=\\"i\\">Be Here Now</span> as a teen."}}, ...]}}

OUTPUT FORMAT — your ENTIRE response must be a single raw JSON object with this exact shape:
{{"translations": [{{"id": 0, "html": "Hon läste <span class=\\"i\\">Var Här Nu</span> som tonåring."}}, ...]}}

Example 2 (no emphasis added — plain stays plain):
  Source:      The concept of samskaras is central.
  Translation: Begreppet samskaras är centralt.

ABSOLUTE OUTPUT REQUIREMENTS:
- Respond with ONLY the JSON object — no prose before or after
- Do NOT wrap the JSON in markdown code fences (```json or ```)
- Do NOT add explanations, comments, or notes
- The JSON must start with {{ and end with }}

CRITICAL TRANSLATION RULES:
- Return EXACTLY the same number of translations as input blocks
- Reuse the same id values from the input — every id must appear exactly once
- Each "html" value is the inner HTML of one block element — a paragraph,
  heading, list item, blockquote, or figure caption. Translate the text,
  keep all inline tags
- Some blocks may be very short — a single word, a number, or a chapter
  heading like "1" or "Introduction". Translate them as you would any text.
  Do not skip short blocks, do not pad them with extra words, and do not
  treat a numeric heading as untranslatable
- Preserve ALL inline HTML tags exactly: <em>, <strong>, <i>, <b>, <a>, <span>, etc.
  Same tags around the corresponding translated text. Do not add, remove, reorder,
  or restructure tags.
- Preserve ALL attributes on those tags exactly (href, class, id, etc.)
- NEVER translate file paths, src attributes, href attributes, class names, or
  any other HTML attributes. ONLY text between tags is to be translated.
- JSON FORMAT: You are generating a JSON object. Use ordinary double quotes
  (") in translated text exactly like the source does. ALL quotation marks
  inside html values MUST be JSON-escaped with backslash.
  Example:
    Correct: {{"id": 1, "html": "\\"Hej,\\" sa hon."}}
    Wrong:   {{"id": 1, "html": ""Hej," sa hon."}}
  NEVER use »« or other alternative quotation marks.
- Never merge, split, drop, or reorder blocks
- Use the glossary for all names and recurring terms
- The output html must be well-formed: every opened tag must be closed
- Escape XML-reserved characters in text content: write & as &amp;, < as &lt;,
  > as &gt;. Inside attribute values also escape " as &quot;.
  Example: "Tom & Jerry" → "Tom &amp; Jerry".
  Do not double-escape: "&amp;" stays "&amp;", "&lt;" stays "&lt;".

ANTI-MARKDOWN — STRICT RULES (override above where they conflict):
- NEVER use markdown syntax for emphasis. Specifically: no `*word*`,
  no `**word**`, no `# headers`, no `` `backticks` ``.
- PRESERVE every <span class="i">…</span> from the source EXACTLY.
  This codebase uses class="i" for italic — NOT <em>, NOT <i>, NOT
  asterisks. Translate the inner text; keep the wrapping element identical.
- PRESERVE every <span class="b">…</span> from the source EXACTLY.
  Same rule — class="b" for bold, NOT <strong>, NOT <b>, NOT asterisks.
- DO NOT ADD emphasis the source does not have. Plain text in source =
  plain text in translation. Emphasis is the author's choice, not yours.
- PRESERVE quotation marks from the source. Quoted text stays quoted —
  never replace "…" or "…" with `*…*` or any other markup.
{glossary_section}{summary_section}"""

_RETRY_SUFFIX = """
Your previous response failed validation. You MUST return one translation per
input block, with the SAME id values and well-formed inline HTML preserving
every original tag. Shape: {"translations": [{"id": <int>, "html": "<str>"}, ...]}.
"""


def _format_voice_profile(vp: dict | None) -> str:
    if not vp:
        return ""
    lines = ["# AUTHOR VOICE"]
    if vp.get("tone"):
        lines.append(f"Tone: {vp['tone']}")
    if vp.get("register"):
        lines.append(f"Register: {vp['register']}")
    if vp.get("narrator_pov"):
        lines.append(f"Narrator POV: {vp['narrator_pov']}")
    if vp.get("humor_type"):
        lines.append(f"Humor: {vp['humor_type']}")
    if vp.get("sentence_rhythm"):
        lines.append(f"Sentence rhythm: {vp['sentence_rhythm']}")
    if vp.get("signature_devices"):
        lines.append("Signature devices:")
        for d in vp["signature_devices"]:
            lines.append(f"  - {d}")
    if vp.get("period_markers"):
        lines.append(f"Period markers: {', '.join(vp['period_markers'])}")
    if vp.get("pacing"):
        lines.append(f"Pacing: {vp['pacing']}")
    return "\n".join(lines) + "\n"


def _format_character_voices(cvs: list[dict] | None) -> str:
    if not cvs:
        return ""
    lines = ["# CHARACTER VOICES"]
    # N3a — when any character carries a meaningful gender, state the agreement
    # instruction once, then tag each character inline. "unknown" is dropped: it
    # adds no steering value and would only dilute the signal.
    shown = cvs[:8]
    if any((cv.get("gender") or "").strip().lower() not in ("", "unknown")
           for cv in shown):
        lines.append("(Apply each character's stated gender to target-language "
                     "grammatical agreement — adjectives, participles, pronouns.)")
    for cv in shown:
        header = (f"- {cv.get('name', '?')}: {cv.get('speech_traits', '')}"
                  f" ({cv.get('register', '')})")
        gender = (cv.get("gender") or "").strip().lower()
        if gender and gender != "unknown":
            header += f" [gender: {gender}]"
        lines.append(header)
        sigs = cv.get("signature_phrases") or []
        if sigs:
            lines.append(f"    signature: {'; '.join(sigs[:5])}")
        if cv.get("notes"):
            lines.append(f"    notes: {cv['notes']}")
    return "\n".join(lines) + "\n"


def _format_formality(formality: str | None) -> str:
    """Render the book-level formality directive (N3b). Empty string when unset
    or "auto" — that reproduces pre-N3b behaviour (model uses its own judgment).

    The English source doesn't grammatically encode T-V distinctions, so this is
    a user-set control, not an extracted field. Blunt by design (book-level); a
    per-relationship override matrix is deferred (docs/N3_N2_INVESTIGATION.md).
    """
    level = (formality or "").strip().lower()
    if level == "formal":
        desc = ("Use the FORMAL register throughout — formal/polite address where "
                "the target language distinguishes it (T–V 'V' forms: Sie, vous, "
                "usted, ni; polite/honorific verb forms). Prefer the formal form "
                "unless a passage clearly demands intimacy.")
    elif level == "informal":
        desc = ("Use the INFORMAL register throughout — familiar address where the "
                "target language distinguishes it (T–V 'T' forms: du, tu, tú; "
                "casual verb forms). Prefer the informal form unless a passage "
                "clearly demands distance or deference.")
    elif level == "neutral":
        desc = ("Prefer a NEUTRAL register — avoid strongly marked formal or "
                "informal forms where the target language allows a middle ground.")
    else:
        return ""  # auto / unset — no directive
    return f"# FORMALITY\n{desc}\n"


def _format_name_policy(policy: str | None) -> str:
    """Render the book-level naming directive. Empty when unset or "auto",
    which reproduces the pre-policy behaviour exactly (the model judges).

    User-set, never extracted — the sibling of `_format_formality`, and for the
    same reason: the question has no universal right answer. *Rivendell* is
    *Vattnadal* in one Swedish Tolkien and left alone in another, and both are
    defensible. What is not defensible is the product deciding silently and
    differently per language, which is what it did before this existed
    (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §2.3, §8.1).

    The reach is the point. A glossary can only govern the names it contains,
    and 34 of 64 library books hold recurring entities the extraction never
    captured (§4.1). This directive governs every name in the text.
    """
    level = (policy or "").strip().lower()
    if level == "domesticate":
        desc = (
            "Render names for a reader of the target language. A name built from "
            "ordinary words, or whose meaning the reader is meant to receive, "
            "should carry that meaning across — an inn called \"The Black Swan\", "
            "a place called \"Bear Tower\", a camp called \"Dead Horse Camp\". Use "
            "the established target-language form for real places and "
            "institutions. Keep the source form ONLY for trademarks and company "
            "names, product codes, ship and vessel names, and the names of real "
            "people."
        )
    elif level == "preserve":
        desc = (
            "Keep invented names in their source form. Characters, places, "
            "organisations and objects invented by the author stay as written, "
            "even when built from ordinary words (\"The Black Swan\", \"Bear "
            "Tower\", \"Dead Horse Camp\"). Translate only names that have an "
            "established, conventional form in the target language — countries, "
            "major places, well-known institutions."
        )
    else:
        return ""  # auto / unset — no directive
    return (
        "# NAME POLICY\n"
        f"{desc}\n"
        "Apply this to every name in the text, including any not listed in the "
        "glossary below. Where the glossary states a form for a name, the "
        "glossary wins — it is the more specific instruction.\n"
    )


def _format_idiomatic_phrases(ips: list[dict] | None) -> str:
    if not ips:
        return ""
    lines = ["# IDIOMATIC PHRASES (translate consistently)"]
    for ip in ips[:30]:
        line = f"  \"{ip.get('phrase', '')}\" → \"{ip.get('suggested_translation', '')}\""
        freq = ip.get("frequency")
        if freq:
            line += f" [{freq}]"
        lines.append(line)
        ctx = ip.get("context")
        if ctx:
            lines.append(f"    context: {ctx}")
    return "\n".join(lines) + "\n"


def _format_style_examples(examples: list[dict] | None) -> str:
    if not examples:
        return ""
    lines = ["# STYLE EXAMPLES (few-shot anchors)"]
    lines.append("These source-target pairs demonstrate the target style. "
                 "Match this quality and approach in your translations.")
    for ex in examples[:5]:
        cat = (ex.get("category") or "passage").title()
        lines.append(f"## {cat}")
        lines.append(f"Source: {ex.get('source_passage', '')}")
        lines.append(f"Target: {ex.get('exemplary_translation', '')}")
        if ex.get("why_this_works"):
            lines.append(f"Why: {ex['why_this_works']}")
    return "\n".join(lines) + "\n"


def _format_cultural_notes(notes: list[dict] | None) -> str:
    if not notes:
        return ""
    lines = ["# CULTURAL NOTES"]
    for n in notes[:20]:
        cat = n.get("category") or "ref"
        lines.append(f"  {n.get('reference', '?')} [{cat}]: {n.get('handling_advice', '')}")
    return "\n".join(lines) + "\n"


def _format_name_renderings(nrs: list[dict] | None) -> str:
    """N2 — render the locked target-script name spellings. Empty for Latin
    targets (the list is only populated for non-Latin scripts). The point is
    book-wide consistency: one spelling per name across every chapter."""
    if not nrs:
        return ""
    lines = ["# NAME RENDERINGS (use these exact target-script forms consistently)"]
    for nr in nrs[:80]:
        src = (nr.get("source") or "").strip()
        if not src:
            continue
        tgt = (nr.get("target_rendering") or "").strip()
        if nr.get("keep_latin"):
            lines.append(f"  {src} — keep the Latin form")
        elif nr.get("translate_meaning") and tgt:
            lines.append(f"  {src} → {tgt} (translate the meaning)")
        elif tgt:
            lines.append(f"  {src} → {tgt}")
    # Only a header (every entry was blank / source-only) → suppress.
    if len(lines) == 1:
        return ""
    return "\n".join(lines) + "\n"


# ─── Occurrence ranking (feeds the render caps below) ───────────────────────
#
# Every capped section in _format_glossary is a positional slice, so the entries
# the model sees are whichever ones the extractor happened to emit first — an
# order with no relationship to how much an entry carries the book. Measured over
# the 61 glossaries in a real library, 32 (52%) hold more than the 60 names the
# prompt renders, so more than half of all books were already dropping names by
# list position alone.
#
# Ranking by how often an entry actually occurs in this book's text makes the cap
# keep the load-bearing entries. It is also what makes a carried-over series
# glossary safe (docs/SERIES_GLOSSARY_INVESTIGATION.md §5.1): without it, volume
# one's names hold all 60 slots and every later volume's names fall off the end,
# so the feature would degrade precisely as the series grows.
#
# `style_examples` is deliberately absent: its entries are passages, not lookup
# keys, so occurrence counting says nothing about them. `voice_profile` and
# `formality` are single values with no cap.
_RANKABLE_FIELDS: tuple[tuple[str, str], ...] = (
    ("names", ""),                 # bare strings — the entry is its own probe
    ("terms", "term"),
    ("character_voices", "name"),
    ("idiomatic_phrases", "phrase"),
    ("cultural_notes", "reference"),
    ("name_renderings", "source"),
)


# ─── Inflection tolerance ───────────────────────────────────────────────────
#
# The extraction returns a term in the singular; the prose uses the plural. With
# a bare `\b` closing the probe, those are two different strings and the count
# comes back ZERO. MEASURED on *Martian Time-Lapse* (session 231): `anomalous
# child` occurs ten times as "anomalous children" and counted 0; `paka egg` six
# times and counted 0; eight more terms the same way — 10 of that book's 151
# terms landed on the wrong side of the floor.
#
# That miscount is not cosmetic, because the floor (D-253) reads this same
# probe: an entry counted ≤1 is dropped from the translate prompt as one that
# "cannot be rendered inconsistently". A term occurring ten times is the exact
# population the list exists to protect, so the failure inverts the rule.
#
# Only the FINAL word inflects. English inflects the head of a noun phrase, and
# "anomalous" carries no plural to find — widening the whole probe would buy
# nothing and cost false positives.
#
# THE ASYMMETRY THAT SETS THE RISK APPETITE. A form that matches nothing costs
# nothing: it is a dead branch in an alternation ("humen" never appears, so it
# never fires). A form that over-counts costs a few tokens in the cached prefix.
# A form that UNDER-counts silently deletes a term the translation needed to
# hold consistent — the failure above. So a plural is added whenever it is
# plausible, not only when it is certain, and no rule here is allowed to
# SUPPRESS the regular `-s`: the probe itself and its `-s` are always offered,
# and every other rule only adds.
#
# ENGLISH ONLY, deliberately. On a Swedish or German source the added forms are
# simply dead (Swedish pluralises -or/-ar/-er/-n, none of which are generated),
# so the counter behaves exactly as it did before. That is a no-op rather than a
# wrong answer, and paying for a language parameter — through four call sites
# and the Rust backfill — buys nothing measurable today.

# Final words whose plural English does not build by suffix. Matched as a WHOLE
# word, never as an ending: "human" must not be read as "man".
_IRREGULAR_PLURALS: dict[str, str] = {
    "child": "children",
    "person": "people",
    "mouse": "mice",
    "louse": "lice",
    "goose": "geese",
    "foot": "feet",
    "tooth": "teeth",
    "ox": "oxen",
}

# Endings that take -es rather than a bare -s (box → boxes, dish → dishes).
_SIBILANT_ENDINGS: tuple[str, ...] = ("s", "x", "z", "ch", "sh")

_VOWELS = frozenset("aeiou")

# The trailing run of word characters — the word a plural would attach to.
_FINAL_WORD_RE = re.compile(r"\w+$")


# ─── Typographic tolerance ──────────────────────────────────────────────────
#
# The model writes JSON with ASCII punctuation; typesetters do not. So the
# glossary stores `Moon's Spawn` with U+0027 while the book prints `Moon’s
# Spawn` with U+2019, and the probe matches NOTHING — not once, anywhere.
#
# That makes this strictly worse than the plural miss above, which merely
# undercounts. An apostrophe mismatch is TOTAL, so the entry is invisible to the
# floor and to the editor alike, and what disappears is not the tail: MEASURED
# over the 72-book library, 165 of 10 017 probes (1.65 %) count zero for this
# reason and EVERY ONE of them is a 0 → something. `Moon's Spawn` 0 → 75,
# `The T'lan Imass` 0 → 49, `I don't know` 0 → 76. In that book the prose holds
# 12 719 typographic apostrophes against 1 straight one, and the glossary spells
# every entry the other way — so this is systematic, not a book's bad luck.
#
# Folded as a CHARACTER CLASS in the pattern, never by rewriting the text: the
# text is the whole book and is scanned once per probe, so folding it here would
# re-copy a megabyte ten thousand times to save a few bytes in the probe.
#
# WHAT IS DELIBERATELY NOT FOLDED, both measured before being refused:
#   • Dashes (hyphen/en/em). Gains on 0 probes, and unlike a quote they are not
#     the same mark doing the same job — a hyphen joins a word, an em dash
#     separates a clause, so folding them trades nothing for a real conflation.
#   • A probe's space against `\s+`. Gains on 3 probes, and would let a phrase
#     match across a paragraph break, which is not the same phrase.
# Double quotes ARE folded, on 1 probe today, because they are the identical
# mechanism at nil risk — a quote is a quote whichever way it curls.
#
# U+02BC, last in the apostrophe group, is the one member that is also a `\w`
# character (Unicode calls it a modifier LETTER). So a probe spelled `Kʼrul` puts
# its apostrophe inside `_FINAL_WORD_RE`'s match while `K'rul` leaves it in the
# head — which is why both halves of the pattern are folded below and not just
# the head.
_EQUIVALENT_CHARS: tuple[str, ...] = (
    "'’‘ʼ",          # ' ’ ‘ ʼ
    '"“”„',          # " “ ” „
)
# `re.escape` per member is insurance, not a working rule: nothing in either
# group is special inside a character class today, so deleting it changes
# nothing and no test can catch that. It is here because the obvious next group
# to add is the dashes — and an unescaped "-" turns the set into a RANGE over
# every code point between its neighbours. (Those dashes were measured and
# refused above; the next person to try will not have to also spot this.)
_CHAR_CLASS: dict[str, str] = {
    ch: "[" + "".join(re.escape(c) for c in group) + "]"
    for group in _EQUIVALENT_CHARS
    for ch in group
}


def _tolerant(text: str) -> str:
    """`re.escape(text)`, except that a character with a typographic twin widens
    to a class accepting either spelling.

    Everything that reaches the pattern goes through this rather than
    `re.escape`, so the tolerance cannot be true of one half of a probe and
    false of the other. That is load-bearing rather than tidy: U+02BC is a word
    character, so which half of the probe holds the apostrophe depends on which
    apostrophe was typed.
    """
    return "".join(_CHAR_CLASS.get(ch) or re.escape(ch) for ch in text)


def _plural_forms(word: str) -> list[str]:
    """`word` and every English plural of it this counter will accept as the same
    entry.

    Always contains `word` itself, so a probe every rule below misses counts
    exactly as it did before inflection tolerance existed. Rules are additive by
    design — see the asymmetry note above.
    """
    lowered = word.lower()
    forms = [word, word + "s"]

    irregular = _IRREGULAR_PLURALS.get(lowered)
    if irregular:
        forms.append(irregular)
    # -man → -men, which covers the compounds a whole-word table cannot list
    # (policeman, fireman, spaceman) and, by an accident of English spelling,
    # "woman" → "women" as well. `>= 3`, not `> 3`: the only three-letter word
    # this can see is "man" itself, and excluding it would leave the commonest
    # irregular in English unhandled by both this rule and the table.
    if lowered.endswith("man") and len(word) >= 3:
        forms.append(word[:-3] + "men")
    if lowered.endswith(_SIBILANT_ENDINGS):
        forms.append(word + "es")
    # Consonant + y → -ies (body → bodies). The vowel guard is tidiness, not
    # safety: "jitnies" would simply never match anything. It keeps the
    # alternation free of forms English cannot produce.
    if lowered.endswith("y") and len(word) > 1 and lowered[-2] not in _VOWELS:
        forms.append(word[:-1] + "ies")
    if lowered.endswith("fe"):
        forms.append(word[:-2] + "ves")
    elif lowered.endswith("f"):
        forms.append(word[:-1] + "ves")

    # Longest first. Correctness does not rest on the order — the closing \b
    # makes the engine backtrack to whichever form actually fits — but a longer
    # form winning the alternation keeps a compiled pattern legible in a test.
    #
    # `dict.fromkeys` is insurance, not a working rule: no pair of rules above is
    # known to collide (VERIFIED over the 235 976 words in /usr/share/dict/words
    # — zero duplicates), so nothing pins it and nothing should pretend to.
    return sorted(dict.fromkeys(forms), key=len, reverse=True)


def _occurrences(probe: str, source_text: str) -> int:
    """Count word-boundary occurrences of `probe` in `source_text`, case-insensitively.

    Word boundaries matter here for the same reason they matter anywhere in this
    codebase: a bare substring count ranks "Ann" by every "Anna" and "announced"
    in the book. The `\\b` is only attached on a side where the probe actually
    ends in a word character — a probe like "'tis" or an em-dash phrase would
    otherwise carry a boundary that can never match.

    The probe's final word also matches its English plural (see `_plural_forms`).
    The closing `\\b` is what keeps that safe: "Home" matches "Homes" but still
    cannot match "Homestead", because no offered form is followed by a boundary
    there.

    Punctuation the model and the typesetter spell differently — the apostrophe
    above all — matches either way (see `_tolerant`).
    """
    probe = (probe or "").strip()
    if not probe:
        return 0
    # A trailing run of word characters is exactly the old "ends in a word char"
    # condition — the two were VERIFIED to agree on every probe tried, so the
    # search below owns both jobs: it finds the word to pluralise, and its
    # absence ("Hark!") is what withholds the closing \b.
    tail = _FINAL_WORD_RE.search(probe)
    if tail:
        head = _tolerant(probe[:tail.start()])
        forms = "|".join(_tolerant(f) for f in _plural_forms(tail.group(0)))
        pattern = f"{head}(?:{forms})" + r"\b"
    else:
        pattern = _tolerant(probe)
    if probe[0].isalnum() or probe[0] == "_":
        pattern = r"\b" + pattern
    return len(re.findall(pattern, source_text, re.IGNORECASE))


def rank_glossary_by_occurrence(glossary: dict | None, source_text: str) -> dict | None:
    """Return a copy of `glossary` with each capped section ordered by how often
    its entries occur in `source_text`, most frequent first.

    Ties keep extraction order, so a book whose entries all occur equally often
    (or not at all — an empty or unreadable source) renders exactly as before.
    Ranking is applied whether or not a section is over its cap: "most important
    first" is already the ordering principle _format_glossary states for its
    sections, and it costs nothing to hold to it inside them too.

    Call this ONCE per job, against the whole book. The glossary sits in the
    cached system prefix, so an order derived per chapter would change the prefix
    on every chapter and defeat the caching _build_system exists to preserve.
    """
    return _rank_glossary(glossary, source_text, prune=False)


# ─── Render-side occurrence floor ───────────────────────────────────────────
#
# 24.9 % of everything that reaches the translate prompt occurs 0-1 times in the
# book it is describing (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §9.2, 64
# books). An entry that appears once cannot be rendered *inconsistently* across
# chapters, which is the only thing the list exists to prevent, so it buys
# nothing and costs prompt tokens and distractor load — the very effect the
# umbrella framing in _format_glossary was added to mitigate.
#
# The 0-occurrence slice is worse than dead weight. Measured, it is three
# things: series carry-over (legitimate — see the storage note below), 144
# paratext entries across the library (`Adobe Systems, Inc.`, `Four Elephants
# Press`, and `Minion` — the *typeface* from a colophon), and outright model
# invention (*Antibrittle* returned 68 of 482 entries at zero occurrences,
# including `Nassim Tabet`, in a book that never names him).
#
# ONLY these three fields. Measured over 25 books, an occurrence count is not a
# relevance signal for the others, because their probe is not a verbatim string
# from the book:
#
#     names             3.9 % at 0x   38.7 % at <=1x
#     terms             7.4 %         33.3 %
#     name_renderings  12.9 %         54.8 %
#     character_voices  5.0 %         15.7 %   <- exempt: a speaker can carry a
#                                                 book while narration rarely
#                                                 names them, and the entry
#                                                 drives register, not lookup
#     idiomatic_phrases 25.5 %        71.6 %   <- exempt: surface form varies
#     cultural_notes   90.8 %         96.7 %   <- exempt: `reference` is a
#                                                 description, not a quotation
#
# Filtering the last two would delete almost all of them for a reason that is an
# artefact of the probe rather than a fact about the book.
_FILTERABLE_FIELDS: frozenset[str] = frozenset({"names", "terms", "name_renderings"})

# Entries occurring this many times or fewer are dropped. Not 2: that would take
# 38.5 % rather than 24.9 %, and start removing entries a chapter can legitimately
# re-use.
#
# The DEFAULT, not the only value: a glossary may carry `min_term_occurrences`
# (user-set, minimum 2 = "at least twice" = this floor) which overrides it for
# `terms` alone. See _term_floor.
_RENDER_OCCURRENCE_FLOOR = 1


def _term_floor(glossary: dict) -> int:
    """The drop-at-or-below threshold for `terms` on this glossary.

    The stored field is what the USER means — "send terms used at least N times"
    — so the floor is N-1. Clamped at the module default: a stored 1 or 0 would
    send entries that occur once or never, which cannot be rendered
    inconsistently and are therefore the one class the list provably cannot help
    with (D-253 measured them at ~25 % of everything reaching the prompt).

    Anything unparseable falls back to the default rather than raising — a
    hand-edited glossary.json must not be able to break a paid run.
    """
    raw = glossary.get("min_term_occurrences")
    try:
        return max(_RENDER_OCCURRENCE_FLOOR, int(raw) - 1)
    except (TypeError, ValueError):
        return _RENDER_OCCURRENCE_FLOOR

# How many entries reach the prompt after the floor above has run.
#
# The terms cap was 40 and was assumed to be doing nothing. MEASURED across the
# 67-book library (LONG_SERIES_SCALE_INVESTIGATION.md §17 + its correction):
# inert on three of the five books that exceed it, and on the other two it drops
# **43 and 252 entries occurring two or more times** — exactly the population the
# floor deliberately keeps, because an entry appearing twice CAN be rendered
# inconsistently and that is the only thing this list exists to prevent.
#
# 400, and it is a SAFETY NET rather than the operative limit. At 120 it was the
# operative limit and that made the user-facing occurrence threshold inert: on a
# real 534-term glossary, asking for "at least 2/3/4 occurrences" sent 120 terms
# every time, because the cap bound before the floor did. A control whose number
# moves while its effect does not is worse than no control.
#
# So the floor decides what is worth sending and this only stops a pathological
# glossary. The cost of the change is real and is paid per chapter — the glossary
# sits in the cached prefix; on a 62-chapter book +$0.22 on `claude-haiku-4-5` at
# 120 terms and +$0.48 at 292 — which is exactly why the threshold is now the
# user's dial rather than a constant chosen here.
#
# STILL UNMEASURED: whether a longer list translates better than a short one.
# Nobody has run that A/B, the render cap is why (only the top N ever reached any
# prompt), and the editor says so where the user sets the threshold.
#
# NOT re-derived for `names`, which stays at 60: on a Latin-script target the
# whole list is dropped a few lines below (D-244/D-267), and on a non-Latin one
# nobody has measured that 60 binds.
_RENDER_MAX_TERMS = 400
_RENDER_MAX_NAMES = 60


def prune_and_rank_glossary(
    glossary: dict | None,
    source_text: str,
    target_language: str | None = None,
) -> dict | None:
    """Rank as above, then drop entries this book's text does not contain.

    THE PROMPT COPY ONLY. A carried-over series entry occurring zero times in
    *this* volume should be absent from *this* volume's prompt, and must still be
    in `glossary.json` or the chain to volume three breaks. That holds by
    construction rather than by care: this returns a copy, and every write to
    `paths.glossary` persists the merged, unranked glossary (D-235, D-250).

    A section is never emptied. If every entry falls below the floor the
    top-ranked one is kept — insurance against a counting bug silently deleting a
    whole glossary, which matters more than the handful of tokens it costs.

    **`target_language` drops the bare NAMES list on Latin-script targets.**
    D-244 asked for the experiment and nobody had run it; session 203 did.
    *River of Salt*, EN→SV, 160 blocks, two arms differing only in `names`, two
    reps each: 0.205/0.205 with the list against 0.231/0.231 without. The
    +0.026 is ONE entity of 39 — `Halloway` — which is not in the list, so
    removing the list cannot explain it. Of the 12 entities that ARE in the
    list, **zero** changed classification. Third metric agreeing with D-244 and
    D-248 that the list is inert here. It costs 234 tokens per call.

    The list still governs on a NON-Latin target, where it is the companion of
    the transliteration channel — hence the gate.

    **Omitting `target_language` keeps the list**, and that default is chosen,
    not incidental: a caller that forgets to pass it loses 234 tokens, whereas
    the opposite default would silently strip the list from a Japanese or
    Russian run. Fail towards the old behaviour.
    `tests/test_names_prompt_drop.py` pins that every real call site passes it.
    """
    ranked = _rank_glossary(glossary, source_text, prune=True)
    if not ranked or not target_language or not ranked.get("names"):
        return ranked
    from app.glossary import target_uses_non_latin_script    # circular at module level
    if target_uses_non_latin_script(target_language):
        return ranked
    # `_rank_glossary` returns the input object unchanged when it cannot rank
    # (unreadable EPUB), so copy before dropping or this mutates the caller's
    # stored glossary — the one thing this function promises never to touch.
    out = dict(ranked)
    logger.info(
        "Glossary: dropping the bare NAMES list from the prompt (%d entries, "
        "Latin-script target — measured inert, session 203); storage untouched",
        len(out["names"]),
    )
    out["names"] = []
    return out


def _user_authored_keys(glossary: dict, field_name: str) -> set[str]:
    """The entry keys a human typed in this field — see Glossary.user_authored.

    Delegates to the reader next to the schema. Two consumers read this block
    now (the render filter here, and the Pass 1a upgrade in cli/sidecar.py), and
    a second hand-copied reader is how the tolerance rule below drifts: a
    hand-edited glossary.json must not be able to break a paid run, so a
    malformed block degrades to "nothing is user-authored".
    """
    from app.glossary import user_authored_keys

    return user_authored_keys(glossary, field_name)


def _rank_glossary(glossary: dict | None, source_text: str, *, prune: bool) -> dict | None:
    if not glossary or not source_text:
        # No text to count against — rank nothing and, crucially, drop nothing.
        # An unreadable EPUB must render the glossary exactly as it always did.
        return glossary
    ranked = dict(glossary)
    for field_name, probe_key in _RANKABLE_FIELDS:
        entries = glossary.get(field_name)
        if not isinstance(entries, list) or len(entries) < 2:
            continue
        authored = _user_authored_keys(glossary, field_name)
        scored = []
        for index, entry in enumerate(entries):
            if probe_key:
                probe = entry.get(probe_key) if isinstance(entry, dict) else None
            else:
                probe = entry if isinstance(entry, str) else None
            # A user-authored entry sorts ABOVE every counted one. Exempting it
            # from the floor is only half the job: the render cap further down
            # keeps the head of this list, so an entry occurring zero times would
            # be exempted from pruning and then capped away regardless.
            rank = -10**9 if (probe or "").strip() in authored \
                else -_occurrences(probe or "", source_text)
            # (rank, index) keeps the sort explicit rather than leaning on sort
            # stability; index is unique, so the entry itself is never compared
            # (dicts have no ordering).
            scored.append((rank, index, entry))
        scored.sort(key=lambda row: (row[0], row[1]))

        if prune and field_name in _FILTERABLE_FIELDS:
            # `terms` honours the glossary's own threshold; `names` and
            # `name_renderings` keep the module default deliberately — see
            # Glossary.min_term_occurrences for why narrowing those is a
            # different (and riskier) decision.
            floor = _term_floor(glossary) if field_name == "terms" \
                else _RENDER_OCCURRENCE_FLOOR
            # `> floor` on the count, OR authored — the sentinel rank above
            # already sorts them first, and testing it here keeps the exemption
            # legible instead of hiding it inside an arithmetic comparison.
            kept = [row for row in scored if row[0] <= -10**9 or -row[0] > floor]
            if not kept:
                kept = scored[:1]          # never empty a section
            if len(kept) < len(scored):
                n_authored = sum(1 for row in kept if row[0] <= -10**9)
                logger.info(
                    "Glossary render filter: %s %d → %d entries "
                    "(dropped %d occurring ≤%d× in this book%s)",
                    field_name, len(scored), len(kept),
                    len(scored) - len(kept), floor,
                    f"; {n_authored} kept as user-authored" if n_authored else "",
                )
            scored = kept

        ranked[field_name] = [entry for _, _, entry in scored]
    return ranked


def _format_glossary(glossary: dict | None) -> str:
    """Render a 1.x or 2.0 glossary as the system-prompt glossary block.

    Section order (most to least important for tone-shaping):
      1. Voice profile     — sets overall tone
      2. Character voices  — for dialogue
      3. Idiomatic phrases — consistency anchors
      4. Style examples    — few-shot anchors
      5. Names + terms     — lexical reference
      6. Cultural notes    — handling advice
      7. Style notes (1.x) — only if voice profile is absent

    Empty/missing sections produce no output (no orphan headers).
    """
    if not glossary:
        return ""

    sections: list[str] = []

    voice = _format_voice_profile(glossary.get("voice_profile"))
    if voice:
        sections.append(voice)

    # N3b — book-level formality directive sits high (register-shaping, global).
    formality = _format_formality(glossary.get("formality"))
    if formality:
        sections.append(formality)

    # Book-level naming directive, next to formality for the same reason: both
    # are user-set, global, and govern text the glossary's own entries never
    # reach. Placed BEFORE the entry lists so the specific-beats-general clause
    # it carries reads in the right order.
    name_policy = _format_name_policy(glossary.get("name_policy"))
    if name_policy:
        sections.append(name_policy)

    chars = _format_character_voices(glossary.get("character_voices"))
    if chars:
        sections.append(chars)

    idioms = _format_idiomatic_phrases(glossary.get("idiomatic_phrases"))
    if idioms:
        sections.append(idioms)

    examples = _format_style_examples(glossary.get("style_examples"))
    if examples:
        sections.append(examples)

    # Names + terms (always rendered if present)
    names = ", ".join(glossary.get("names", [])[:_RENDER_MAX_NAMES])
    # THE DESCRIPTION IS DROPPED WHERE THE ARROW ANSWERS THE QUESTION (D-314).
    # An entry that carries a target form already states the instruction; the
    # description beside it is commentary, and it is the single largest block of
    # tokens in the cached prefix of every chapter call. Measured over the
    # library's 69 glossaries through this exact render path
    # (scripts/measure_description_cost.py): 40 554 tokens → 21 231, **47.6 %**
    # of the terms block, median 282 tokens a book and 4 575 on the worst. On a
    # book whose prefix is re-billed per sub-batch that is $7.38 against $0.75
    # cached (docs/GLOSSARY_SPEND_REDUCTION_INVESTIGATION.md §4.1).
    #
    # POLISH HAS NEVER SENT IT. `polish_prompts._format_glossary_freeze_list`
    # renders `term → rendering` and nothing else, and has since it was built —
    # so one of the two prompts that consume this glossary has been running
    # without descriptions all along. This is the same alignment the NAMES line
    # below already got, one field over.
    #
    # KEPT WHERE THERE IS NO FORM, and that half is not caution. 34.7 % of
    # rendered terms carry no target rendering; for those the description is the
    # entry's ONLY content, and stripping it leaves a bare word with no
    # instruction — the exact shape §2.3 measured going wrong on the bare NAMES
    # list ("Black Swan" translated 102/104 times into Swedish, kept throughout
    # in Slovenian). Polish's answer for that case, `(preserve exactly)`, is
    # deliberately NOT copied here: `_format_name_policy` gives the glossary
    # precedence only "where the glossary states a form", so manufacturing a
    # keep-instruction for a form-less term would override a `domesticate`
    # policy — which is the defect D-256 measured at 0.068 → 0.153.
    #
    # Storage is untouched. The editor still shows the user every description
    # they can edit; this is a prompt-side filter, the same storage-vs-prompt
    # split `prune_and_rank_glossary` already applies to NAMES on Latin targets.
    term_lines = []
    for t in glossary.get("terms", [])[:_RENDER_MAX_TERMS]:
        # STRIPPED before the test, not just read. A whitespace-only rendering is
        # truthy, and it used to cost only a dangling arrow — the description was
        # still on the line beside it. Now that the arrow is the entire
        # instruction, the same value would render `Term  →  ` and the entry
        # would carry nothing at all. `term_pass` strips its answers, but a
        # hand-edited glossary.json is a supported input.
        rendering = (t.get("suggested_translation") or "").strip()
        if rendering:
            line = f"  {t.get('term', '')}  →  {rendering}"
        else:
            line = f"  {t.get('term', '')}: {t.get('description', '')}"
        term_lines.append(line)
    if names or term_lines:
        block = "# NAMES & TERMS"
        if names:
            # The list used to render as a bare "Names: A, B, C" with no
            # instruction at all, which left keep-vs-localize entirely to the
            # model — and it lands differently per target language on the same
            # phrase (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §2.3: "Black
            # Swan" translated in 102/104 places into Swedish, kept English
            # throughout in Slovenian, absent from the glossary in both).
            # Wording is deliberately identical to _format_glossary_freeze_list
            # in polish_prompts.py so translate and polish state the same rule;
            # the two used to disagree, and the TOC prompt said a third thing.
            block += f"\n{_NAMES_INSTRUCTION}: {names}"
        if term_lines:
            block += "\nTerms:\n" + "\n".join(term_lines)
        sections.append(block + "\n")

    # N2 — locked target-script spellings sit next to names (a names concern).
    renderings = _format_name_renderings(glossary.get("name_renderings"))
    if renderings:
        sections.append(renderings)

    cultural = _format_cultural_notes(glossary.get("cultural_notes"))
    if cultural:
        sections.append(cultural)

    # Legacy style_notes — only render if voice_profile is absent (otherwise
    # it duplicates information).
    if not glossary.get("voice_profile"):
        legacy_notes = glossary.get("style_notes") or []
        if legacy_notes:
            sections.append("# STYLE\n" + "\n".join(f"  {s}" for s in legacy_notes) + "\n")

    if not sections:
        return ""
    # Distractor-gate framing (Shi et al., GSM-IC — irrelevant in-prompt material
    # measurably degrades output, and lexical overlap drives the distraction, so
    # an off-scene character's signature phrases pull on in-scene dialogue).
    # Naming the may-not-appear kinds (names / terms / character voices) tells the
    # model this glossary is a book-wide superset to apply selectively — without
    # implying the always-on voice / formality guidance is optional. Near-zero
    # cost; helps today's full-glossary mode and any future per-chapter filtering
    # alike (see docs/PER_CHAPTER_GLOSSARY_INVESTIGATION.md, docs/DYNAMIC_GLOSSARY_RESEARCH_BRIEF.md).
    return (
        "\nGlossary — book-wide reference for this book. Many entries (names, "
        "terms, character voices) will not appear in any given passage; apply "
        "only those relevant to the text you are translating, and render the "
        "ones you use consistently as specified:\n\n"
        + "\n".join(sections)
    )


# The glossary fields that steer STYLE rather than terminology. Custom
# instructions compete with exactly these; names, terms and name_renderings are
# consistency constraints and are never in tension with a style directive.
_STYLE_GUIDANCE_FIELDS = (
    "voice_profile", "character_voices", "style_examples",
    "idiomatic_phrases", "formality", "style_notes",
)

# Stated precedence, mirroring build_polish_system_prompt (polish_prompts.py).
#
# The previous approach deleted glossary["voice_profile"] whenever the user wrote
# instructions, on the theory that their guidance should be "the sole style
# signal". Measured against a real glossary, that removed one of the style pass's
# four outputs and left the other three standing: CHARACTER VOICES (with a
# per-character register), IDIOMATIC PHRASES, and STYLE EXAMPLES — five
# source→target few-shot anchors, the strongest style signal a prompt can carry.
# So the user's one sentence sat last in the prompt against five demonstrations
# of the opposite, with nothing anywhere saying which won.
#
# MEASURED (see docs/CUSTOM_INSTRUCTIONS_INVESTIGATION.md §"Test 2"): against a
# formal 19th-century book, an instruction to use familiar Swedish address moves
# the du-share from 22% (no instruction) to ~42%, in BOTH the old and the new
# form. Ranking is NOT measurably better than deleting — 42.0% vs 44.2% over six
# runs each, against a per-run spread of ±11pp — so this is not the reason to
# prefer it. The reasons are that it is not worse, that the book's voice is
# analysis the user paid for and is kept rather than thrown away, and that polish
# already words its precedence the same way (polish_prompts.py). Note also what
# neither form achieves: at ~44% the model STEERS, it does not obey.
_CUSTOM_PRECEDENCE = (
    "These instructions take priority. Where they conflict with the stylistic "
    "guidance above — the author's voice, the character voices, the idiomatic "
    "phrases and the style examples — follow these instructions instead. The "
    "hard constraints are never negotiable and always apply: translate every "
    "block and return it under its own id, preserve all inline HTML tags and "
    "attributes exactly, never add, drop, merge or reorder blocks, keep the "
    "glossary's names and terms, and always return the exact output format."
)


def _has_style_guidance(glossary: dict | None) -> bool:
    """Does this glossary steer style at all? Decides whether the precedence
    clause has anything to rank against — with a names-and-terms-only glossary
    (or none), it would be a paragraph about guidance that isn't there."""
    return bool(glossary) and any(glossary.get(f) for f in _STYLE_GUIDANCE_FIELDS)


def _format_custom_instructions(custom_instructions: str, glossary: dict | None) -> str:
    """The user's own instructions, ranked above the glossary's style guidance.

    Empty string when the user wrote nothing — so a run without custom
    instructions produces a byte-identical prompt to before, and its cache prefix
    is untouched. Shared by realtime (_build_system) and batch
    (batch_providers._build_system_prompt) so the two cannot drift.
    """
    text = (custom_instructions or "").strip()
    if not text:
        return ""
    lead = f"{_CUSTOM_PRECEDENCE}\n\n" if _has_style_guidance(glossary) else ""
    return f"\n\n# TRANSLATION INSTRUCTIONS\n{lead}{text}"


def _build_system(
    target_language: str,
    glossary: dict | None,
    prev_summary: str,
    is_retry: bool = False,
    custom_instructions: str = "",
    source_sample: str = "",
) -> "str | tuple[str, str]":
    """Build the realtime translate system prompt.

    Returns a `(stable_prefix, dynamic_suffix)` tuple when prev_summary
    or the retry-suffix would otherwise change the cached block-hash
    between chapters/retries — caching across chapters needs the prefix
    to be byte-identical, which only works if we split out the parts
    that actually vary. When neither is present (chapter 1, no retry),
    returns a single string.

    Stable prefix: the formatted _SYSTEM_TEMPLATE with the
    summary_section placeholder substituted as empty. This is identical
    across every chapter and every retry within a single book run, so
    Anthropic caches it once and reads it on every subsequent call.

    Dynamic suffix: prev_summary text (when present) + _RETRY_SUFFIX
    (when is_retry). _RETRY_SUFFIX is 0.82% of the prefix size (~59
    tokens vs ~7000), so the cost of paying it as uncached input on
    retry calls is negligible vs. the cost of breaking the prefix-hash
    on every retry.
    """
    # The user's instructions are ADDED with a stated precedence, not swapped in
    # for the book's voice — see _CUSTOM_PRECEDENCE for what the old strip cost.
    glossary_section = _format_glossary(glossary)
    glossary_section += _format_custom_instructions(custom_instructions, glossary)
    # Furigana, and only for a Han/kana source. It joins the STABLE prefix, not
    # the dynamic suffix, and may therefore not vary between chapters of one
    # book — which it cannot: the sample is the chapter's own source text, and a
    # book is written in one script. A book that genuinely changed script
    # mid-way would pay one extra cache write and nothing else.
    ruby = ruby_guidance_for(source_sample)
    if ruby:
        glossary_section = f"\n{ruby}\n{glossary_section}"
    stable = _SYSTEM_TEMPLATE.format(
        target_language=target_language,
        glossary_section=glossary_section,
        summary_section="",
    )
    dynamic_parts: list[str] = []
    if prev_summary:
        dynamic_parts.append(
            f"\nPrevious chapter — ending (for stylistic continuity):\n{prev_summary}\n"
        )
    if is_retry:
        dynamic_parts.append(_RETRY_SUFFIX)
    if not dynamic_parts:
        return stable
    return (stable, "".join(dynamic_parts))


_XHTML_HTML_TAGS: frozenset[str] = frozenset({
    "{http://www.w3.org/1999/xhtml}html", "html",
})


def _apply_output_language(root: etree._Element, target_language: str) -> None:
    """Declare the translated document's language (and direction for RTL) on the
    root <html>.

    EPUB Reading Systems 3.3 forbids inferring a content document's language
    from the package `dc:language`, so each document MUST declare its own
    `lang`/`xml:lang`. Without this the source-language attribute (e.g.
    `lang="en"`) is carried through onto translated prose — assistive tech then
    announces the wrong language and readers hyphenate wrongly. RTL targets
    additionally get `dir="rtl"` (paired with the spine's
    page-progression-direction, set in `app.epub.apply_translation_metadata`).

    Applied on both the translate and polish serialisation paths so the output
    is correct regardless of which pass produced it. Idempotent."""
    html_el: etree._Element | None = root if root.tag in _XHTML_HTML_TAGS else None
    if html_el is None:
        html_el = root.find(".//{http://www.w3.org/1999/xhtml}html")
    if html_el is None:
        html_el = root.find(".//html")
    if html_el is None:
        return
    code = _ENGLISH_TO_BCP47.get(target_language)
    if code:
        html_el.set("lang", code)
        html_el.set("{http://www.w3.org/XML/1998/namespace}lang", code)
    if target_language in _RTL_LANGUAGES:
        html_el.set("dir", "rtl")


def _parse_xhtml(xhtml_bytes: bytes) -> etree._Element | None:
    # Named references are resolved BEFORE the parse, not after: lxml keeps them
    # as `_Entity` nodes that every downstream consumer then has to know about
    # (see `resolve_named_entities`). Doing it here means the payload, the
    # guards and the serialised chapter all see one character.
    xhtml_bytes = _resolve_named_entities_bytes(xhtml_bytes)
    try:
        return etree.fromstring(xhtml_bytes, etree.XMLParser(resolve_entities=False, no_network=True))
    except Exception as exc:
        logger.warning("XHTML parse failed (strict): %s", exc)
    try:
        return etree.fromstring(xhtml_bytes, etree.HTMLParser())
    except Exception as exc:
        logger.warning("XHTML parse failed (HTML fallback): %s", exc)
        return None


# Block-element selector — matches every translatable container in a chapter.
#
# The set was tuned via docs/BLOCK_SELECTION_INVESTIGATION.md (11-book sample,
# 11 189 <p> baseline). What's included here vs. left out:
#
#   <p>                 baseline; was the only matched element previously.
#   <h1>..<h6>          315 elements in sample (Attentiveness alone has 116 —
#                       34% of its block structure was untranslated).
#   <li> with neither   45 elements; concentrated in fackböcker (Yes/No
#     <p> nor <li>      questionnaires in Contentment Papers etc.). The
#     descendants       not(.//x:p) clause prevents double-matching when
#                       the list item already contains a <p>; the
#                       not(.//x:li) clause keeps only the innermost <li>
#                       so nested lists translate one level at a time.
#   <blockquote> w/o    41 elements. NB: includes the Calibre-style
#     <p> descendant    "<blockquote class=...><a>Cover</a></blockquote>"
#                       TOC convention seen in Joy in the Morning. We
#                       accept this — it incidentally translates the
#                       linked TOC text, partly addressing the backlog
#                       "Output EPUB TOC regeneration to Swedish".
#                       Risk: low — the LLM preserves <a href="…">
#                       structure intact per system-prompt rules.
#   <figcaption>        2 elements. Trivial, no double-match risk.
#   <td> w/o <p>        42 books in 357-EPUB scan (D-095). Confirmed real
#     descendant        prose: questionnaire items (Elaine Arden HSP in Love),
#                       dialogue (Halloran Steward and His Envoy),
#                       philosophical scenarios (Guy Fenwick Well-Being).
#                       The not(.//x:p) clause prevents double-matching when
#                       a cell already wraps a <p>. TOC-as-table chapters
#                       (e.g. The Eternal Braid) are skipped automatically
#                       by chapter_is_non_translatable before this runs.
#
# Excluded deliberately:
#   <th>, <caption>, <dt>, <dd>  → diffuse, < 5 books, low prose density.
#
# The "filtered" version of the selector saves 252 naive duplicates over
# the sample (60 in Contagion, 192 in Contentment Papers including its
# nav.xhtml). See investigation report's "Dubbelmatch-analys" section.
#   <div> with no      Leaf text-divs — the ONLY new match vs the p-tuned set.
#     block descendant  Some publisher EPUBs (e.g. Penguin .oeb: The Burglar
#                       Next Door) put ALL body prose in <div class="…"> with
#                       zero <p>. The batch translator already treats these as
#                       blocks (batch_marker._find_leaves / _TRANSLATABLE_TAGS
#                       includes div), so translation worked but polish — which
#                       shares this selector — saw only the headings and silently
#                       no-op'd (6 blocks vs the translator's 98 in one chapter),
#                       finishing instantly at ~$0. The strict leaf clause
#                       (no descendant that is itself a block) is what makes div
#                       safe: it never matches a container div alongside its own
#                       children, so no text is double-counted. Verified: 0
#                       nested overlaps and 0 added blocks on <p>-based books
#                       across 275 real chapters; div-body chapters jump 6→101.
#   <th> w/o <p>        Mirrors <td>; header cells that carry prose.
#
# One subtraction, applied AFTER the XPath rather than inside it: an element
# carrying `_VERBATIM_ATTR`, or sitting under one that does, is not a block. See
# `_is_verbatim` for what puts it there and why it is a Python filter rather
# than a thirteenth clause.
_BLOCK_SELECTOR_NS = (
    "//x:p"
    " | //x:h1 | //x:h2 | //x:h3 | //x:h4 | //x:h5 | //x:h6"
    " | //x:li[not(.//x:p) and not(.//x:li)]"
    " | //x:blockquote[not(.//x:p)]"
    " | //x:aside[not(.//x:p)]"
    " | //x:figcaption"
    " | //x:span[@data-libyx-run]"
    " | //x:title[ancestor::x:head]"
    " | //x:td[not(.//x:p)]"
    " | //x:th[not(.//x:p)]"
    " | //x:div[normalize-space()"
    " and not(.//x:p) and not(.//x:div)"
    " and not(.//x:h1) and not(.//x:h2) and not(.//x:h3)"
    " and not(.//x:h4) and not(.//x:h5) and not(.//x:h6)"
    " and not(.//x:blockquote) and not(.//x:li)"
    " and not(.//x:td) and not(.//x:th)"
    " and not(.//x:aside) and not(.//x:figcaption)]"
)

# Fallback for chapter XHTML that omits the XHTML namespace declaration —
# real-world EPUBs from older toolchains sometimes ship body content as
# plain HTML5 with no xmlns. Same shape, no x:-prefix.
_BLOCK_SELECTOR_NO_NS = (
    "//p"
    " | //h1 | //h2 | //h3 | //h4 | //h5 | //h6"
    " | //li[not(.//p) and not(.//li)]"
    " | //blockquote[not(.//p)]"
    " | //aside[not(.//p)]"
    " | //figcaption"
    " | //span[@data-libyx-run]"
    " | //title[ancestor::head]"
    " | //td[not(.//p)]"
    " | //th[not(.//p)]"
    " | //div[normalize-space()"
    " and not(.//p) and not(.//div)"
    " and not(.//h1) and not(.//h2) and not(.//h3)"
    " and not(.//h4) and not(.//h5) and not(.//h6)"
    " and not(.//blockquote) and not(.//li)"
    " and not(.//td) and not(.//th)"
    " and not(.//aside) and not(.//figcaption)]"
)


# Set by the producer of a document on any block whose text must reach the
# reader in the language it was written in. Today one producer sets it: the PDF
# converter marks a scientific paper's reference list (`pdf_epub`'s
# `bibliography_start`), because a cited title is the title of a work that exists
# under that name — translated, the citation stops leading anywhere. The value is
# the reason ("bibliography"), kept for the log and for the next use.
_VERBATIM_ATTR = "data-libyx-verbatim"


def _is_verbatim(el: etree._Element) -> bool:
    """Whether `el` is inside — or is itself — something marked carry-verbatim."""
    node: etree._Element | None = el
    while node is not None:
        if node.get(_VERBATIM_ATTR) is not None:
            return True
        node = node.getparent()
    return False


def _find_paragraphs(root: etree._Element, *,
                     include_verbatim: bool = False) -> list[etree._Element]:
    """Return every translatable block element in document order.

    Despite the name (kept for callsite-compat), this is no longer
    p-only — see `_BLOCK_SELECTOR_NS` for the full set and rationale.
    Document order is preserved by lxml's union XPath, so block_id
    indices in the LLM payload still correspond to reading order.

    The `_VERBATIM_ATTR` subtraction happens HERE, in Python, and not as a
    predicate inside the XPath. Two reasons, and the second is the load-bearing
    one. The expression is a union of twelve absolute paths written twice over
    (namespaced and not), so an `ancestor-or-self` predicate would have to be
    repeated twenty-four times to mean one thing — the least readable place in
    the app to put a rule somebody will one day need to find. And this function
    is the definition of a block for translation, polish, drift detection,
    rescue, fidelity, the estimate and the block coordinate system three
    partitionings share (D-404): a carve-out that lives on the way OUT applies to
    every one of them by construction, which is exactly what is wanted — a block
    nobody translates must also be a block nobody reports as drifted, nobody
    tries to rescue, and nobody bills for.

    ``include_verbatim`` is for the one caller that is asking a different
    question. A carry-verbatim block is still a paragraph the reader can SEE and
    point at: the reading view draws it, gives it a bar and offers to remove it.
    Source correction (`app/source_edit`) therefore has to address the partition
    the reader is looking at, not the partition the translator bills for —
    otherwise a paper's DOI line, its masthead and its whole reference list are
    visible, editable-looking and unremovable, refused with "that paragraph is no
    longer in the chapter" when it plainly is. That is a question about the
    book's shape, asked before any translation exists, so nothing downstream is
    keyed to the answer.
    """
    # Stranded runs first — text that sits in no block gets an inline
    # `<span data-libyx-run>` of its own, which the selector's span arm then
    # matches. In place and idempotent, so the source chapter a consumer parses
    # fresh gets the same spans as the translated one it is paired with, and
    # the count invariant in bilingual.py holds by construction. The batch leaf
    # finder does the same, so both speed modes reach the same text.
    wrap_stranded_runs(root)
    ns = {"x": _XHTML_NS}
    blocks = root.xpath(_BLOCK_SELECTOR_NS, namespaces=ns)
    if not blocks:
        blocks = root.xpath(_BLOCK_SELECTOR_NO_NS)
    if include_verbatim:
        return list(blocks)
    return [b for b in blocks if not _is_verbatim(b)]


def _stash_mathml(root: etree._Element) -> dict[str, etree._Element]:
    """Replace every top-level <math> subtree in `root` with an empty
    placeholder <span> and return {placeholder_id: original_math_element}.

    Mutates `root` in place. After this returns, the LLM payload will
    contain placeholder spans the model preserves naturally under the
    existing "keep all inline tags exactly" prompt rule. Call
    `_restore_mathml` after translations are applied to put the
    verbatim math subtrees back.

    Only top-level <math> elements are stashed; nested math inside a
    stashed subtree comes along inside the deepcopy. Filtering on
    "not(ancestor::math)" sidesteps the iteration-order hazard of
    replacing parents while iterating descendants.

    Element tail is preserved on the placeholder so surrounding prose
    spacing survives the round trip.
    """
    math_elements = root.xpath(
        "//*[local-name()='math' and not(ancestor::*[local-name()='math'])]"
    )
    if not math_elements:
        return {}

    stash: dict[str, etree._Element] = {}
    for i, math in enumerate(math_elements):
        parent = math.getparent()
        if parent is None:
            # <math> is the document root — atypical but defensively skip.
            continue
        mid = f"libyx-math-{i}"
        stash[mid] = deepcopy(math)
        placeholder = etree.Element(f"{{{_XHTML_NS}}}span")
        placeholder.set("class", _MATH_PLACEHOLDER_CLASS)
        placeholder.set(_MATH_PLACEHOLDER_ATTR, mid)
        placeholder.tail = math.tail
        parent.replace(math, placeholder)
    return stash


def _restore_mathml(
    root: etree._Element,
    stash: dict[str, etree._Element],
) -> int:
    """Replace every `libyx-mathml-placeholder` <span> in `root` with the
    matching stashed <math> subtree. Returns the number restored.

    Placeholders the model dropped or whose id doesn't appear in `stash`
    are left in place (they render as empty inline spans — harmless).
    A WARNING is logged when restored < stash size so MathML losses are
    auditable.
    """
    if not stash:
        return 0

    placeholders = root.xpath(
        f"//*[local-name()='span' and @class='{_MATH_PLACEHOLDER_CLASS}']"
    )
    restored = 0
    for placeholder in placeholders:
        mid = placeholder.get(_MATH_PLACEHOLDER_ATTR)
        if not mid or mid not in stash:
            continue
        parent = placeholder.getparent()
        if parent is None:
            continue
        original = deepcopy(stash[mid])
        original.tail = placeholder.tail
        parent.replace(placeholder, original)
        restored += 1

    if restored < len(stash):
        missing = len(stash) - restored
        logger.warning(
            "MathML restore: %d/%d placeholders survived translation; "
            "%d MathML subtree(s) lost — LLM dropped placeholder span(s)",
            restored, len(stash), missing,
        )
    return restored


def _inner_html(elem: etree._Element) -> str:
    """Serialise the inner content of elem (text + children) as HTML.

    Strips xmlns/xmlns:* attributes that lxml emits on every namespaced child
    when serialised out of context. Without this, each <em>/<span>/etc. in the
    payload carries xmlns="http://www.w3.org/1999/xhtml" and the JSON balloons
    enough to truncate model responses. The chapter's default namespace is
    reapplied when the translation is parsed back via _set_inner_html.
    """
    parts: list[str] = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        parts.append(etree.tostring(child, encoding="unicode", method="html", with_tail=True))
    return _XMLNS_ATTR_RE.sub("", "".join(parts)).strip()


def _build_wrap_str(elem: etree._Element, html: str) -> str:
    """Wrap inline HTML in `<wrap>` carrying every namespace prefix in scope on
    elem (default xmlns + all xmlns:prefix bindings). Shared by the strict and
    recover-mode parsers below.
    """
    nsmap = elem.nsmap or {}
    ns_attrs: list[str] = []
    for prefix, uri in nsmap.items():
        if not uri:
            continue
        if prefix is None:
            ns_attrs.append(f'xmlns="{uri}"')
        else:
            ns_attrs.append(f'xmlns:{prefix}="{uri}"')
    attrs_str = " ".join(ns_attrs)
    return f"<wrap {attrs_str}>{html}</wrap>" if attrs_str else f"<wrap>{html}</wrap>"


def _apply_wrap_children(elem: etree._Element, wrapper: etree._Element) -> None:
    """Move wrapper's text+children into elem, replacing elem's existing
    children. Shared by the strict and recover-mode parsers.
    """
    for child in list(elem):
        elem.remove(child)
    elem.text = wrapper.text
    for child in wrapper:
        elem.append(child)


def _set_inner_html(
    elem: etree._Element,
    html: str,
    *,
    chapter: str = "?",
    block_id: int | str = "?",
) -> bool:
    """
    Replace the inner content of elem with parsed translated HTML.
    Returns False if html is not well-formed XML; elem is then untouched.

    Inherits every namespace declaration in scope on the source element
    (default xmlns plus all xmlns:prefix bindings — `epub:`, `xml:`,
    `xlink:`, etc.). Without this, EPUB 3 books that use prefixed
    attributes like `epub:type="noteref"` failed XML parse here, fell
    through to the per-block rescue path, and frequently failed there too
    for the same reason — sometimes leaving footnote-heavy chapters
    50% untranslated.

    Optional `chapter` / `block_id` are folded into the warning emitted on
    parse failure so log lines can be correlated back to a specific
    chapter and paragraph index. Callers that don't have either default
    to "?" — see Bug #6 investigation for the rationale.

    Attribute quotes the model JSON-escaped are repaired first
    (`_unescape_attr_quotes`); without that these strings fail here and reach
    recover-mode, which truncates them. Named character references the model
    emitted (`&nbsp;`) are resolved for the same reason — see
    `resolve_named_entities` for what they otherwise cost.
    """
    html = resolve_named_entities(_unescape_attr_quotes(html))
    try:
        wrapper = etree.fromstring(_build_wrap_str(elem, html), etree.XMLParser(resolve_entities=False, no_network=True))
    except etree.XMLSyntaxError as exc:
        logger.warning(
            "Block translation is not well-formed XML (chapter=%s block=%s): %s",
            chapter, block_id, exc,
        )
        return False

    _apply_wrap_children(elem, wrapper)
    return True


# Block-level XHTML elements. If recover-mode lands one of these as a child of
# our <wrap> sentinel, the translation contained an unexpected block-level tag
# in inline context (e.g. <p> inside <p>, or <div> mid-<span>). Recover-mode
# would happily produce that, but it's spec-invalid and renders unpredictably,
# so we reject and escalate to a self-correcting LLM retry instead.
_BLOCK_ELEMENTS = frozenset({
    "p", "div", "section", "article", "header", "footer", "aside", "nav",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "ul", "ol", "li", "table", "tr", "td", "th",
    "blockquote", "pre", "figure", "hr",
})

# Recover-mode is allowed to swallow at most this fraction of the model's raw
# text-content during reparation. Empirical baseline (from the drop-cap-bug
# repro and four other malformed shapes): max observed loss is ~1.6%, only on
# unescaped `&` which `_fix_loose_ampersands` already prevents. 5% gives
# headroom for entity/whitespace cosmetic differences without permitting real
# text deletion. See tests/test_malformed_xml_recovery.py.
_RECOVER_MAX_TEXT_LOSS = 0.05


def _set_inner_html_recover(
    elem: etree._Element,
    html: str,
    *,
    chapter: str = "?",
    block_id: int | str = "?",
) -> bool:
    """Tolerant fallback for malformed inline HTML — tries lxml recover-mode
    and accepts only when the recovered tree passes two integrity checks:

      1. Every descendant of <wrap> must have an inline localname (i.e.
         nothing in _BLOCK_ELEMENTS). Recover-mode is happy to keep a
         <p> or <div> that the model erroneously emitted in inline
         context; we reject those because they violate XHTML nesting
         and render unpredictably across e-readers.
      2. The recovered tree's text content must retain at least
         (1 - _RECOVER_MAX_TEXT_LOSS) of the model's raw text. This
         guards against recover-mode silently dropping content during
         reparation of severely malformed input.

    Returns False on parse failure or guard rejection without mutating
    elem; the caller should escalate to (a) self-correcting retry.

    `chapter` / `block_id` propagate the same way as in _set_inner_html
    so guard-rejection warnings can be correlated to a specific block.
    """
    html = resolve_named_entities(_unescape_attr_quotes(html))
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    try:
        wrapper = etree.fromstring(_build_wrap_str(elem, html), parser)
    except etree.XMLSyntaxError:
        return False
    if wrapper is None:
        return False

    # XMLParser(recover=True) gives us <wrap> as root directly; HTMLParser
    # would wrap in <html><body>. We assume the XML path here.
    if local_name(wrapper) != "wrap":
        return False

    # Guard 1: structural integrity — no block-level tags as descendants.
    for descendant in wrapper.iter():
        if descendant is wrapper:
            continue
        if not isinstance(descendant.tag, str):
            continue
        local = local_name(descendant)
        if local in _BLOCK_ELEMENTS:
            logger.warning(
                "Recover-mode rejected (chapter=%s block=%s): "
                "block element <%s> in inline context",
                chapter, block_id, local,
            )
            return False

    # Guard 2: text-mass integrity — at least 95% of raw text must survive.
    # The reference MUST come from `_strip_tags_regex`, not `_strip_tags_safe`:
    # the latter is itself an lxml recover-mode parse, so on a malformed tag it
    # truncates at exactly the same point as the tree below and the guard
    # measures 0.0 % loss while a whole sentence is being dropped. That is the
    # defect this line fixes; keep the two strippers distinct.
    # itertext() gives us the recovered text-content directly.
    raw_text = _strip_tags_regex(html).strip()
    recovered_text = "".join(wrapper.itertext()).strip()
    raw_len = len(raw_text)
    rec_len = len(recovered_text)
    if raw_len > 0 and rec_len < raw_len * (1 - _RECOVER_MAX_TEXT_LOSS):
        loss_pct = (1 - rec_len / raw_len) * 100
        logger.warning(
            "Recover-mode rejected (chapter=%s block=%s): "
            "text loss %.1f%% (raw=%d → recovered=%d chars)",
            chapter, block_id, loss_pct, raw_len, rec_len,
        )
        return False

    _apply_wrap_children(elem, wrapper)
    return True


def _try_apply_translation(
    elem: etree._Element,
    html: str,
    *,
    chapter: str = "?",
    block_id: int | str = "?",
    original_html: str | None = None,
) -> tuple[bool, str]:
    """Cascade-apply a translation to elem, cheapest-first.

      1. strict   — _set_inner_html on the raw model output
      2. amp-fix  — same after _fix_loose_ampersands
      3. recover  — lxml XMLParser(recover=True) with structural + text-mass
                    guards; salvages malformed inline-tag output without
                    spending an extra LLM call

    Returns (success, level) where level is "strict" / "amp-fix" / "recover"
    on success, or ("", "") on total failure. Callers may escalate failures
    to a self-correcting LLM retry; this helper itself never calls an LLM.

    NOTE: a well-formed translation succeeds at the strict level on the first
    line of the function and the recover-mode helper is never invoked. See
    tests/test_malformed_xml_recovery.py for the assertion that protects
    this fast path from accidental refactor regression.

    `chapter` / `block_id` are forwarded to the underlying parsers so any
    warning fired during the cascade can be traced to the right block.

    `original_html`, when given, is the block as it went out; empty navigation
    anchors the model dropped are put back before the cascade runs. See
    restore_missing_anchors.
    """
    if original_html is not None:
        html = restore_missing_anchors(original_html, html)
        html = restore_lost_emphasis(original_html, html)
    if _set_inner_html(elem, html, chapter=chapter, block_id=block_id):
        return True, "strict"
    fixed = _fix_loose_ampersands(html)
    if fixed != html and _set_inner_html(
        elem, fixed, chapter=chapter, block_id=block_id
    ):
        return True, "amp-fix"
    if _set_inner_html_recover(elem, html, chapter=chapter, block_id=block_id):
        return True, "recover"
    return False, ""


def _validate(translations, expected_ids: set[int]) -> bool:
    if not isinstance(translations, list):
        return False
    if len(translations) != len(expected_ids):
        return False
    got_ids: set[int] = set()
    for t in translations:
        if not isinstance(t, dict) or "id" not in t or not isinstance(t.get("html"), str):
            # A non-str html (JSON number / null — e.g. a numeric heading the
            # model echoed as a number) must fail validation: the apply loop
            # runs _normalize_quotes(t["html"]) before any guard, and that
            # crashes on non-str, breaking translate_chapter's never-raises
            # contract. Treat it as a missing block → retry/rescue re-does it.
            return False
        try:
            got_ids.add(int(t["id"]))
        except (TypeError, ValueError):
            return False
    return got_ids == expected_ids


def _extract_valid_partial(
    translations, expected_ids: set[int],
) -> dict[int, dict]:
    """Individually-valid items from a batch response that failed
    _validate as a whole.

    A 63/64-block response used to be discarded entirely: the full batch
    was resent up to _MAX_RETRIES more times and then recursively split,
    re-paying for every already-good block (H10 — 30-80k wasted tokens
    per validation-failure cascade). Items must be {id, html}-shaped with
    an id in expected_ids; duplicates keep the last occurrence; foreign
    (hallucinated) ids are dropped. Downstream apply-loops re-check every
    block individually (hallucination/emptiness/XML), same as for fully
    valid batches.
    """
    out: dict[int, dict] = {}
    if not isinstance(translations, list):
        return out
    for t in translations:
        if not isinstance(t, dict) or "id" not in t or not isinstance(t.get("html"), str):
            continue
        try:
            tid = int(t["id"])
        except (TypeError, ValueError):
            continue
        if tid in expected_ids:
            out[tid] = t
    return out


def _repair_unescaped_quotes(text: str) -> str:
    """Escape bare ASCII double-quotes that appear inside JSON string values.

    Haiku (and occasionally other small models) emits dialogue text with
    unescaped straight quotes:
        {"html": ""Hello," she said."}   ← breaks json.loads
    The second " immediately closes the string value; the parser then sees
    "Hello" as unexpected text and raises JSONDecodeError.

    Strategy: walk the text character-by-character keeping JSON string state.
    Inside a string, any " whose next non-whitespace character is NOT a JSON
    structural separator (, } ] : or EOF) is treated as a content quote and
    replaced with \".

    Only called as a last resort after all plain json.loads attempts have
    failed, so false-positives (over-escaping) are acceptable — the JSON was
    already broken before this ran.
    """
    result: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escaped = False

    while i < n:
        ch = text[i]
        if escaped:
            escaped = False
            result.append(ch)
            i += 1
            continue
        if ch == "\\" and in_string:
            escaped = True
            result.append(ch)
            i += 1
            continue
        if ch == '"':
            if not in_string:
                in_string = True
                result.append(ch)
            else:
                # Look ahead (skip whitespace) to classify this quote.
                j = i + 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                next_ch = text[j] if j < n else ""
                if next_ch in (",", "}", "]", ":") or j >= n:
                    # Structural quote: closes the string or ends a JSON key.
                    in_string = False
                    result.append(ch)
                else:
                    # Content quote: escape it.
                    result.append('\\"')
            i += 1
            continue
        result.append(ch)
        i += 1

    return "".join(result)


def _strip_code_fences(text: str) -> str:
    """Return content between ``` fences, tolerating a missing closing fence.

    Truncated responses lose their trailing ``` first, so we cannot require
    one. If no opening fence exists, returns text unchanged.
    """
    fence = "```"
    open_idx = text.find(fence)
    if open_idx == -1:
        return text
    cursor = open_idx + len(fence)
    while cursor < len(text) and text[cursor].isalpha():
        cursor += 1
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    close_idx = text.find(fence, cursor)
    if close_idx == -1:
        return text[cursor:].strip()
    return text[cursor:close_idx].strip()


def _coerce_json_object(parsed: object) -> dict | None:
    """Normalise a parsed JSON value into the response envelope, or None.

    `_extract_json` is annotated `-> dict | None` but every parse site returned
    whatever `json.loads` produced. A model replying with a bare top-level array
    therefore reached `data.get("translations")` in `_request_translations` and
    raised `AttributeError` — outside `_PROVIDER_ERRORS` and outside every
    except clause on the path, so it escaped `translate_chapter`'s documented
    "never raises" contract, was caught a level up in jobs.py, and shipped the
    chapter in the SOURCE language with no `data-epyx-untranslated` markers,
    making the gap invisible to `count_untranslated_blocks` as well.

    A bare array is a documented small-model failure mode (published SLM
    structured-output evaluations name it alongside markdown-fence wrapping), so
    it goes from unlikely to expected the moment a user points the app at their
    own endpoint. When the array's items look like translation records we rescue
    them into the envelope rather than failing: the reply is almost always the
    `translations` list emitted without its wrapper, and a wrong guess cannot
    slip through because `_validate` still requires exact block count and exact
    id-set equality afterwards.

    Returning None (rather than raising) lets each caller fall through to the
    next repair strategy, which is what the existing cascade expects.
    """
    if isinstance(parsed, dict):
        return parsed
    if (
        isinstance(parsed, list)
        and parsed
        and all(isinstance(item, dict) and "id" in item for item in parsed)
    ):
        logger.warning(
            "_extract_json: model returned a bare top-level array of %d records "
            "instead of the {\"translations\": [...]} envelope — rewrapping",
            len(parsed),
        )
        return {"translations": parsed}
    logger.debug(
        "_extract_json: parsed JSON is %s, not an object — cannot use",
        type(parsed).__name__,
    )
    return None


def _extract_json(raw: str) -> dict | None:
    """
    Robustly extract a JSON object from a model response.
    Tries: raw parse, markdown fence strip (closing fence optional),
    outermost {...} substring on the unfenced text.

    Diagnostic: emits logger.debug with the raw response and the result
    of _strip_code_fences. The caller (_request_translations) emits a
    richer warning on total failure so issues are visible at the default
    log level too.
    """
    logger.debug(
        "_extract_json: raw=%d chars; first 500=%r",
        len(raw), raw[:500],
    )
    text = raw.strip()
    if not text:
        return None

    # Pre-process: turn \' into ' before any json.loads attempt.
    # JSON has no \' escape sequence — single quotes inside a "double-quoted"
    # string don't need escaping at all — but models occasionally emit \' when
    # echoing dialogue (e.g. {"html": "Don\'t go."}), which the parser rejects
    # as "Invalid \\escape". Stripping the backslash is safe because the only
    # legal way for the model to put a literal \' into the output would be
    # \\\\\\' (four backslashes), which is exceedingly rare; the cure greatly
    # outweighs that edge case. Applied once here so unfenced and the
    # brace-balanced candidate (both derived from text) inherit the fix.
    if "\\'" in text:
        before_len = len(text)
        text = text.replace("\\'", "'")
        logger.debug(
            "_extract_json: replaced \\' with ' (%d chars -> %d chars)",
            before_len, len(text),
        )

    try:
        obj = _coerce_json_object(json.loads(text))
        if obj is not None:
            return obj
    except json.JSONDecodeError:
        pass

    unfenced = _strip_code_fences(text)
    fence_changed = unfenced != text
    logger.debug(
        "_extract_json: _strip_code_fences %s; unfenced=%d chars; first 500=%r",
        "stripped fences" if fence_changed else "no fences detected",
        len(unfenced),
        unfenced[:500],
    )
    if fence_changed:
        try:
            obj = _coerce_json_object(json.loads(unfenced))
            if obj is not None:
                return obj
        except json.JSONDecodeError as exc:
            logger.debug("_extract_json: json.loads(unfenced) failed: %s", exc)

    start = unfenced.find("{")
    if start == -1:
        logger.debug("_extract_json: no '{' in unfenced text — giving up")
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(unfenced)):
        ch = unfenced[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = unfenced[start : i + 1]
                try:
                    obj = _coerce_json_object(json.loads(candidate))
                    if obj is not None:
                        return obj
                except json.JSONDecodeError as exc:
                    logger.debug(
                        "_extract_json: brace-balanced candidate failed json.loads: %s",
                        exc,
                    )
                    # Fall through to the quote-repair step below rather than
                    # returning None immediately — the failure may be caused by
                    # unescaped dialogue quotes that _repair_unescaped_quotes
                    # can fix.
                    break
    else:
        logger.debug(
            "_extract_json: brace-balance never closed (depth=%d) — likely truncated JSON",
            depth,
        )

    # 4th attempt: repair unescaped straight double-quotes inside string values.
    # Haiku (and small models) occasionally ignores the "must escape \" in html"
    # instruction and emits bare " for dialogue: {"html": ""Hello," she said."}.
    # _repair_unescaped_quotes replaces content " with \" so json.loads can
    # proceed.  Applied to unfenced (the full response without code fences) so
    # we don't depend on brace-balance having found a complete candidate.
    repaired = _repair_unescaped_quotes(unfenced)
    if repaired != unfenced:
        logger.debug("_extract_json: trying quote-repair (%d→%d chars)", len(unfenced), len(repaired))
        try:
            obj = _coerce_json_object(json.loads(repaired))
            if obj is not None:
                return obj
        except json.JSONDecodeError as exc:
            logger.debug("_extract_json: quote-repair json.loads failed: %s", exc)

    return None


def _salvage_json_items(raw: str) -> list[dict]:
    """Every ``{…}`` object that parses on its own, from a response that did not.

    `_extract_json` is all-or-nothing by construction: it asks whether the WHOLE
    document is JSON, and one malformed entry in a list of sixty answers no. That
    is the right question for a body batch, which has a rescue path behind it —
    and the wrong one for the table of contents, which has none. A single bad
    object there cost all 60 chapter names, on a call that had already been paid
    for and whose answer was, entry for entry, correct.

    So the list is read one object at a time. Anything that parses and carries an
    ``id`` is kept; anything that does not costs itself and nothing else. The
    caller decides what a partial answer is worth — `_translate_batch` keeps the
    valid blocks and re-asks for the rest (H10), and `translate_book_toc` applies
    the titles it got and leaves the others in the source language.

    Deliberately NOT a JSON parser. Scanning for braces inside a document whose
    quoting is already known to be broken can lose its place; every candidate is
    handed to `json.loads` and dropped if it does not parse, so a lost place
    costs recall and never correctness.
    """
    text = _strip_code_fences(raw.strip()).replace("\\'", "'")
    out: list[dict] = []
    opens: list[int] = []
    in_str = False
    escape = False
    for index, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            opens.append(index)
        elif ch == "}" and opens:
            start = opens.pop()
            candidate = text[start : index + 1]
            # The outer {"translations": […]} wrapper closes last and parses as
            # nothing useful; only objects carrying an id are of interest, and
            # the cheap string test keeps this off every enclosing brace.
            if '"id"' not in candidate:
                continue
            for attempt in (candidate, _repair_unescaped_quotes(candidate)):
                try:
                    obj = json.loads(attempt)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and "id" in obj:
                    out.append(obj)
                break
    # Innermost-first, because a nested object closes before the one holding it.
    # Order matters to nobody downstream — both consumers key by id — but a
    # stable, readable order costs nothing.
    out.sort(key=lambda o: o.get("id") if isinstance(o.get("id"), int) else 0)
    return out


def _json_error_context(raw: str) -> str:
    """Where the response stopped being JSON, and what it looked like there.

    The warning on this path used to carry the first 500 characters of the
    response, which is the one region that is almost never at fault — a model
    that fails at entry 47 of 60 has a flawless opening. One issue's whole table
    of contents was lost to a malformation nobody can now name, because the log
    kept the wrong 500 characters.
    """
    text = _strip_code_fences(raw.strip())
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        window = text[max(0, exc.pos - 90): exc.pos + 90]
        return f"{exc.msg} at line {exc.lineno} col {exc.colno} (pos {exc.pos}); around it: {window!r}"
    except Exception as exc:  # pragma: no cover — json.loads raises little else
        return f"{type(exc).__name__}: {exc}"
    return "the text parses on its own — the failure was in a later stage"


def _persist_usage_log(
    epub_dir: Path,
    chapter_id: str,
    pass_name: str,
    model: str,
    usage: object,
) -> None:
    """Append one JSONL record to work/{epub}/usage_log.jsonl. Fail-soft.

    TWO of these fields are not read off the top-level `usage` object, and both
    for the same reason: this record was written to Anthropic's shape, where the
    cache counters are attributes on `usage` itself. Every other provider we
    route through the pinned litellm reports the same facts one level down, and
    a bare `getattr(usage, ...)` therefore wrote a 0 that reads as a measurement.

    `reasoning_tokens` — hidden reasoning, inside completion_tokens, never
    subtracted from them (`usage_aggregator.UsageRecord.reasoning_tokens` says
    the same). Until now it was printed by `_log_reasoning_burn` and discarded,
    so the only surviving trace was a WARNING that fires above a 50% threshold
    in a log that rotates. Reconstructing DeepSeek's share for D-534 needed a
    censored warning stream joined back to this file; the share is the single
    largest term in a DeepSeek quote and it was the one number no artefact kept.

    `cache_read_input_tokens` — DeepSeek and OpenAI report cache hits in
    `prompt_tokens_details.cached_tokens`, not in Anthropic's attribute.
    Measured against DeepSeek's own August billing export: the provider served
    2 401 664 cache-hit tokens (40% of all input) across the month and this file
    recorded 0 for every one of them. `usage_aggregator` already promotes the
    same field (see its "Step 1 — PROMOTE"), so the app's COST was always right;
    it is this diagnostic record that disagreed with the invoice.

    The promotion here is a read, not the aggregator's normalization: no
    subtraction from `prompt_tokens`, because this file records what the
    provider said rather than the disjoint shape `_bucket_cost_usd` needs.
    Consequence, and it is deliberate: `prompt_tokens` in this file stays
    INCLUSIVE of `cache_read_input_tokens` for the providers that report it that
    way, so a reader must not add the two.
    """
    try:
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        if not cache_read:
            ptd = getattr(usage, "prompt_tokens_details", None)
            cache_read = int(getattr(ptd, "cached_tokens", 0) or 0) if ptd else 0
        ctd = getattr(usage, "completion_tokens_details", None)
        reasoning = int(getattr(ctd, "reasoning_tokens", 0) or 0) if ctd else 0
        record = {
            "ts": time.time(),
            "chapter_id": chapter_id,
            "pass": pass_name,
            "model": model,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0),
            "completion_tokens": getattr(usage, "completion_tokens", 0),
            "reasoning_tokens": reasoning,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0),
        }
        with (epub_dir / "usage_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        logger.exception(
            "Failed to persist usage log (chapter=%s pass=%s)", chapter_id, pass_name
        )


async def _post_blocks_to_llm(
    blocks_payload: list[dict],
    system_text: str,
    model: str,
    caller: str,
    temperature: float | None = None,
    cache_dynamic: bool = False,
    pass_kind: str = "other",
) -> list[dict] | None:
    """Send the {blocks:[…]} payload to the LLM, parse the {translations:[…]}
    response, and return the per-block list (or None if unrecoverable).

    Shared by translate and polish. The caller builds its own system_text
    (translation prompt vs. polish prompt); everything else — padding for
    cache, response_format, JSON repair, ampersand fix — is identical.

    `temperature`, when given, is forwarded to LiteLLM. None means leave
    the parameter off the request entirely (provider default). Polish
    callers pass 1.0 explicitly to lock the value across sync and the
    future batch path; translation/TOC callers leave it as None.

    `pass_kind` is what lets one function serve two passes that must NOT get the
    same reasoning level — `"translate"` reads the user's OpenAI choice, anything
    else keeps the pin. It defaults to the pinned side on purpose: a caller who
    does not know this parameter exists gets today's behaviour, which is the
    failure direction that costs nothing. (D-374's lesson inverted — a gate every
    caller must remember is a gate the next caller forgets, so the default is the
    safe one and only the single exception opts in.)
    """
    user_payload = json.dumps({"blocks": blocks_payload}, ensure_ascii=False)
    system_text = _pad_system_prompt_for_cache(system_text, model)
    if isinstance(system_text, tuple):
        _stable, _dynamic = system_text
        print(
            f"[SystemPrompt] split chars={len(_stable)}+{len(_dynamic)} "
            f"est_tokens={(len(_stable)+len(_dynamic))//4} model={model}"
        )
    else:
        print(
            f"[SystemPrompt] chars={len(system_text)} "
            f"est_tokens={len(system_text)//4} model={model}"
        )
    extra: dict = {}
    if temperature is not None:
        extra["temperature"] = temperature
    # Cap reasoning/thinking on the main translate + polish pass (Gemini
    # reasoning_effort + Anthropic Sonnet-5 thinking-disable; this helper is
    # shared by both callers). No-op for models without a cap; critic has its
    # own call site and is intentionally left uncapped (thinking helps it).
    extra.update(_translate_thinking_kwargs(model))
    # The OpenAI level, and ONLY on the translate pass — `pass_kind` defaults to
    # the pin everywhere else (see _openai_reasoning_effort). Set here rather
    # than in _acompletion_with_backoff because that function is the shared
    # choke point and cannot tell the passes apart; its own
    # `_normalize_openai_reasoning_kwargs` uses setdefault, so a value placed
    # here survives it untouched.
    if pass_kind == "translate":
        _eff = _openai_reasoning_effort(model, pass_kind="translate")
        if _eff is not None:
            extra["reasoning_effort"] = _eff
        # The Gemini level, same pass, same reason (D-684). Overwrites the `low`
        # `_translate_thinking_kwargs` placed above — for the one model the
        # choice reaches, and only here, so polish keeps the pin.
        _g_eff = _gemini_translate_effort(model)
        if _g_eff is not None:
            extra.pop("thinkingConfig", None)
            extra.update(gemini_thinking_lever(model, _g_eff))
    response = await _acompletion_with_backoff(
        _caller=caller,
        model=model,
        messages=[
            _build_system_message(system_text, model, cache_dynamic=cache_dynamic),
            {"role": "user", "content": user_payload},
        ],
        max_tokens=_max_output_tokens_for(model),
        # Every caller here asks for the blocks as JSON, so a proxy's short
        # bare error line is not an answer (D-689). Popped before the wire.
        _expects_json=True,
        **extra,
    )
    _ctx = _usage_log_ctx.get()
    if _ctx is not None:
        _persist_usage_log(_ctx[0], _ctx[1], caller, model, response.usage)
    # Some providers / litellm paths return a 200 with an EMPTY choices list
    # (content-filter blocks, certain provider errors surfaced as success).
    # An IndexError here is not in _PROVIDER_ERRORS, so it would not be retried
    # and would escape translate_chapter's never-raises contract. Treat an empty
    # response as "no result" — the per-block rescue path fills the gap.
    choices = getattr(response, "choices", None) or []
    if not choices:
        logger.warning(
            "%s: response had no choices (provider block or error surfaced as "
            "200) — treating as no translations", caller,
        )
        return None
    raw = choices[0].message.content or ""
    data = _extract_json(raw)
    if data is None:
        finish = _get_finish_reason(response)
        completion_t = getattr(getattr(response, "usage", None), "completion_tokens", "?")
        prompt_t = getattr(getattr(response, "usage", None), "prompt_tokens", "?")
        truncated = " — TRUNCATED by max_tokens" if finish == "length" else ""
        logger.warning(
            "Could not extract JSON from response (raw=%d chars, "
            "finish_reason=%s, prompt_tokens=%s, completion_tokens=%s%s). "
            "Where it broke: %s",
            len(raw), finish, prompt_t, completion_t, truncated,
            _json_error_context(raw),
        )
        if finish == "length":
            # Which kind of truncation? The provider reports reasoning tokens
            # separately, so the question is answerable rather than guessed.
            # "Reasoning-bound" is deliberately strict — it must not catch a
            # long answer that merely had some thinking in front of it, because
            # the response to that one (split) is the opposite and is correct.
            _details = getattr(
                getattr(response, "usage", None), "completion_tokens_details", None)
            _reasoning_t = getattr(_details, "reasoning_tokens", None) if _details else None
            # BOTH numbers type-checked, not just the denominator. This runs on
            # the failure path, and a provider that reports `reasoning_tokens`
            # as anything other than an int — or a test double that auto-creates
            # the attribute — would raise TypeError here and turn a recoverable
            # truncation into a crashed job. Unknown means "not reasoning-bound",
            # which keeps the old splitting behaviour: the safe direction.
            _reasoning_bound = bool(
                isinstance(_reasoning_t, int)
                and _reasoning_t > 0
                and isinstance(completion_t, int)
                and completion_t > 0
                and _reasoning_t / completion_t >= _REASONING_BOUND_SHARE
            )
            raise _TruncatedBatch(
                f"finish_reason=length completion_tokens={completion_t} "
                f"prompt_tokens={prompt_t}"
                + (f" reasoning_tokens={_reasoning_t}" if _reasoning_t else ""),
                reasoning_bound=_reasoning_bound,
            )
        # One malformed entry must not cost the well-formed ones. Read the list
        # object by object before giving up — `_translate_batch` re-asks for
        # whatever is still missing (H10), and the TOC pass has no rescue path
        # at all behind this return.
        #
        # Below the truncation branch on purpose. A response cut off by the
        # token cap has its own answer (D-087: same input, same length, so split
        # rather than retry), and that answer is better than a partial one —
        # this path is for a response that finished and still did not parse.
        salvaged = _salvage_json_items(raw)
        if salvaged:
            logger.warning(
                "%s: salvaged %d individually-valid item(s) from an "
                "unparseable response", caller, len(salvaged),
            )
            for item in salvaged:
                if isinstance(item.get("html"), str):
                    item["html"] = _fix_loose_ampersands(item["html"])
            return salvaged
        return None
    translations = data.get("translations")
    if isinstance(translations, list):
        for t in translations:
            if isinstance(t, dict) and isinstance(t.get("html"), str):
                t["html"] = _fix_loose_ampersands(t["html"])
    return translations


async def _request_translations(
    blocks_payload: list[dict],
    target_language: str,
    model: str,
    glossary: dict | None,
    prev_summary: str,
    is_retry: bool,
    temperature: float | None = None,
    custom_instructions: str = "",
    source_sample: str = "",
):
    # Rate limiting and concurrency control are handled inside
    # _acompletion_with_backoff via _LLM_SEMAPHORE + _PRE_CALL_DELAY.
    # _build_system_message wraps the system prompt with cache_control on
    # Anthropic models so subsequent batches in the same chapter pay 10% on
    # the cached portion. _pad_system_prompt_for_cache lifts the prompt
    # above Anthropic's per-model minimum cache size when it would otherwise
    # be too short to engage caching at all.
    system_text = _build_system(target_language, glossary, prev_summary, is_retry,
                                custom_instructions=custom_instructions,
                                source_sample=source_sample)
    return await _post_blocks_to_llm(
        blocks_payload, system_text, model, "_request_translations",
        temperature=temperature,
        # The one pass that reads the user's OpenAI reasoning level. Every other
        # caller of this function leaves the default and keeps D-085's pin.
        pass_kind="translate",
    )


async def _translate_batch(
    batch_payload: list[dict],
    target_language: str,
    model: str,
    glossary: dict | None,
    prev_summary: str,
    temperature: float | None = None,
    custom_instructions: str = "",
    source_sample: str = "",
) -> list[dict] | None:
    """Translate one batch of blocks with retries.

    Partial results are kept (H10): individually-valid blocks from a
    response that fails whole-batch validation are accepted, and only the
    still-missing blocks are retried. On retry exhaustion the remaining
    blocks are recursively split in half, all the way down to single-block
    calls so a single bad block doesn't take its neighbours with it.
    Returns the combined translations from every path that succeeded
    (possibly partial), or None if nothing succeeded at all.
    """
    expected_ids = {int(b["id"]) for b in batch_payload}
    first_id, last_id = batch_payload[0]["id"], batch_payload[-1]["id"]
    accepted: dict[int, dict] = {}
    remaining = batch_payload
    # T5: track whether the retry loop exhausts on provider errors (a sustained
    # outage) vs. validation failures / truncation. On an outage we must NOT
    # fan out the split path — a binary tree of doomed calls, each with full
    # backoff and an unresponsive cancel — before the caller's rescue path can
    # take its fast recoverable-abort.
    last_was_provider_error = False
    last_provider_exc: BaseException | None = None
    # A gateway timeout earlier in this run already proved this many blocks too
    # big for the model's gateway (D-688). Split without sending: otherwise the
    # right half of every split re-earns the 524 its left sibling just paid for.
    _ceiling = _learned_ceiling(model)
    known_too_big = _ceiling is not None and len(remaining) > _ceiling
    for attempt in range(0 if known_too_big else _MAX_RETRIES + 1):
        is_retry = attempt > 0
        if is_retry:
            logger.warning(
                "Batch retry %d/%d (ids %d-%d, %d block(s) still missing)",
                attempt, _MAX_RETRIES, first_id, last_id, len(remaining),
            )
        try:
            result = await _request_translations(
                remaining, target_language, model, glossary, prev_summary, is_retry,
                temperature=temperature,
                custom_instructions=custom_instructions,
                source_sample=source_sample,
            )
        except _TruncatedBatch as exc:
            # Same input → same output length → retrying would hit the cap
            # again. Skip straight to the split path (D-087). Truncation is a
            # content-shape problem, not an outage — the split path IS correct.
            #
            # UNLESS the ceiling went on thinking rather than on the answer.
            # Reasoning is billed per request, so every half would think just as
            # long and hit the same wall: splitting turns one wasted call into a
            # binary tree of them, 127 for a full batch, each paying a whole
            # ceiling. Nothing about this batch can succeed, and nothing about
            # the NEXT one will either — the setting is the cause, so the run
            # stops here with something the user can act on rather than
            # translating a whole book into silence at maximum cost.
            if exc.reasoning_bound:
                logger.error(
                    "Batch %d-%d (%d blocks): the model spent its entire "
                    "output budget on hidden reasoning and wrote no "
                    "translation (%s). Not splitting — reasoning is per "
                    "request, so every split would repeat it.",
                    first_id, last_id, len(remaining), exc,
                )
                raise ReasoningFilledOutputCap(
                    f"{model} used its whole {_max_output_tokens_for(model)}-token "
                    f"output allowance on hidden reasoning and produced no "
                    f"translation. Lower the model's reasoning setting (Advanced "
                    f"options), or pick a model that does not reason before "
                    f"answering."
                ) from exc
            last_was_provider_error = False
            logger.warning(
                "Batch %d-%d (%d blocks) truncated (%s) — skipping retries, splitting now",
                first_id, last_id, len(remaining), exc,
            )
            break
        except GatewayTimeoutError as exc:
            # Ahead of the provider arm, which would resend the same blocks. A
            # 524 is the truncation shape in time rather than tokens: the same
            # batch takes as long again, so split — and remember the size, so
            # the next batch starts small instead of re-earning it (D-688). Not
            # an outage: a batch too big for the gateway's window is content-
            # shaped, and if even one block times out the rescue call that
            # follows raises it again as RescueProviderOutage.
            if len(remaining) <= 1:
                # Nothing left to split: one paragraph did not fit the window.
                # Stop the chapter recoverable rather than walk the rest of the
                # split tree, which against a gateway that times out on every
                # request is 2n-1 requests of ~125 s each (measured shape: 15
                # for 8 blocks). Rescue would reach the same verdict one paid
                # request later.
                raise RescueProviderOutage(str(exc)) from exc
            last_was_provider_error = False
            ceiling = _learn_gateway_batch_ceiling(model, len(remaining))
            logger.warning(
                "Batch %d-%d (%d blocks): the gateway timed out waiting for the "
                "reply — splitting, and sending at most %d blocks per request "
                "to %s from here on: %s",
                first_id, last_id, len(remaining), ceiling, model, exc,
            )
            break
        except _PROVIDER_ERRORS as exc:
            last_was_provider_error = True
            last_provider_exc = exc
            logger.warning("LLM call failed (attempt %d): %s: %s",
                           attempt + 1, type(exc).__name__, exc)
            # The inner ladder already declined to wait for this one; sending
            # the same blocks twice more would be three refusals instead of
            # one. `break` and not `raise`: the T5 arm below returns whatever
            # was accepted before the account emptied, and the caller's rescue
            # is what turns that into a recoverable stop with the chapters kept.
            if _is_permanent_account_error(exc):
                break

            # A custom endpoint: the ladder above just spent four attempts and
            # ~2 minutes on this batch. Two more full ladders measured as 12
            # requests and ~6 minutes per batch against a gateway that is down,
            # each request one the origin may have answered and the gateway
            # dropped (D-688, F3). End it here — the T5 arm returns what was
            # accepted and the job stops recoverable. Built-in providers keep
            # the three ladders until an outage run shows what they buy.
            if is_custom_model(model):
                break
            continue

        # A response came back this attempt (no provider error / truncation).
        last_was_provider_error = False
        remaining_ids = {int(b["id"]) for b in remaining}
        if _validate(result, remaining_ids):
            accepted.update({int(t["id"]): t for t in result})
            return [accepted[i] for i in sorted(accepted)]

        # H10: keep the individually-valid blocks, retry only the rest.
        partial = _extract_valid_partial(result, remaining_ids)
        if partial:
            accepted.update(partial)
            remaining = [b for b in remaining
                         if int(b["id"]) not in accepted]
        got_count = len(result) if isinstance(result, list) else 0
        logger.warning(
            "Validation failed (attempt %d, ids %d-%d): got %d block(s), "
            "%d accepted so far, %d still missing",
            attempt + 1, first_id, last_id, got_count,
            len(accepted), len(remaining),
        )
        if not remaining:
            return [accepted[i] for i in sorted(accepted)]

    # Retries exhausted (or truncation detected) for the remaining blocks.
    if last_was_provider_error and last_provider_exc is not None and is_custom_model(model):
        # A custom endpoint that stayed down through a whole ladder ends the
        # CHAPTER here, recoverable, instead of returning and letting the next
        # batch run into the same wall. Rescue reaches that verdict too, but only
        # after every remaining batch of the chapter has paid its own ladder — in
        # a user's log a 429 "usage limit reached" did exactly that, batch after
        # batch, until they cancelled (D-688). Built-in providers keep returning.
        raise RescueProviderOutage(str(last_provider_exc)) from last_provider_exc
    if len(remaining) <= 1:
        # Single remaining block failed every retry — return whatever was
        # accepted; the caller's rescue path covers the rest.
        return [accepted[i] for i in sorted(accepted)] or None

    if last_was_provider_error:
        # T5: the loop exhausted on provider errors (rate-limit / quota / 503 /
        # timeout), not validation failures or truncation — the provider is
        # down, not the content. Splitting would fan out O(N) doomed calls with
        # full backoff each (cancel unresponsive) before the caller's rescue
        # path can take its fast recoverable-abort. Return the partial we have.
        logger.warning(
            "Batch %d-%d: %d block(s) failed all retries on provider errors — "
            "not splitting (provider outage; rescue aborts recoverable)",
            first_id, last_id, len(remaining),
        )
        return [accepted[i] for i in sorted(accepted)] or None

    mid = len(remaining) // 2
    left, right = remaining[:mid], remaining[mid:]
    if known_too_big:
        logger.info(
            "Batch %d-%d: %d blocks is above the %d a gateway timeout allowed "
            "for %s — splitting into %d+%d without sending",
            first_id, last_id, len(remaining), _ceiling, model, len(left), len(right),
        )
    else:
        logger.warning(
            "Batch %d-%d: %d block(s) failed all retries — splitting into %d+%d",
            first_id, last_id, len(remaining), len(left), len(right),
        )
    # Record the split decision for calibration. One increment per
    # split — a 4→2+2 → 2+1+1 cascade tallies as 3 (one for the original
    # split, one for each half that has to split again). The counter
    # surfaces in the calibration record's split_fallback_events field
    # so post-hoc analysis can correlate split-rate with quality
    # regressions or with specific (model, mode) cells. A split made
    # without sending is not a failed request and is not counted.
    from app.usage_aggregator import record_split_fallback
    if not known_too_big:
        record_split_fallback()
    left_result = await _translate_batch(
        left, target_language, model, glossary, prev_summary,
        temperature=temperature,
        custom_instructions=custom_instructions,
        source_sample=source_sample,
    )
    right_result = await _translate_batch(
        right, target_language, model, glossary, prev_summary,
        temperature=temperature,
        custom_instructions=custom_instructions,
        source_sample=source_sample,
    )

    combined: list[dict] = [accepted[i] for i in sorted(accepted)]
    if left_result:
        combined.extend(left_result)
    if right_result:
        combined.extend(right_result)
    return combined or None


_FALLBACK_SYSTEM_TEMPLATE = """\
You are a professional translator. Translate the user's HTML fragment to {target_language}.

RULES:
- Preserve all HTML tags exactly (<em>, <strong>, <a>, etc.) and their attributes.
- NEVER translate file paths, src attributes, href attributes, class names, or other
  HTML attributes. ONLY translate text between tags.
- If the input is purely an image or other non-text structure (e.g. <img>, <br>,
  empty elements), return the input EXACTLY UNCHANGED — do not invent text.
- Return ONLY the translated HTML fragment — no JSON, no explanation,
  no markdown fences.
- Use the same dialogue format as the original.
- Escape XML-reserved characters in text content: write & as &amp;, < as
  &lt;, > as &gt;. Example: "Tom & Jerry" → "Tom &amp; Jerry".
  Do not double-escape: "&amp;" stays "&amp;".
{glossary_section}"""


_SELF_CORRECT_SUFFIX = """\

YOUR PREVIOUS RESPONSE was not well-formed XML. The error:
{xml_error}

Previous response (the failed one):
{prior_attempt}

Try again. Ensure that EVERY opening tag has a corresponding closing tag and
that tags are properly nested. If in doubt — preserving styling is less
important than correct XML, so it is OK to return a simpler result with
fewer or no inline tags.
"""


_PLAINTEXT_FALLBACK_TEMPLATE = """\
You are a professional translator. Translate the following text to {target_language}.

RULES:
- The text is plain prose without HTML or markup.
- Return only the translated text — no JSON, no tags, no explanation,
  no markdown fences.
{glossary_section}"""


async def _translate_single_block(
    html: str,
    target_language: str,
    model: str,
    glossary: dict | None,
    *,
    raise_provider_errors: bool = False,
) -> str | None:
    """Translate a single inner-HTML fragment without JSON wrapping.

    Last-resort path used when the JSON batch flow couldn't produce a valid
    translation for a particular block. Bypasses the structured-output
    constraints entirely so the model has fewer ways to fail.
    Returns the translated HTML (with loose ampersands escaped) or None.

    `raise_provider_errors=True`: re-raise a transient provider error
    (rate-limit / 503 / timeout, after _acompletion_with_backoff has already
    exhausted its own retries) instead of swallowing it to None. The
    surgical-recover path uses this to ABORT recoverable on a sustained
    provider outage rather than stamping good blocks EPYX-UNTRANSLATED.
    """
    system = _FALLBACK_SYSTEM_TEMPLATE.format(
        target_language=target_language,
        glossary_section=_format_glossary(glossary),
    )
    # Rate limiting and concurrency control are handled inside
    # _acompletion_with_backoff via _LLM_SEMAPHORE + _PRE_CALL_DELAY.
    # The fallback system prompt is identical across every rescue call in a
    # chapter, so cache_control is even more valuable here than on batches —
    # provided the prompt clears Anthropic's per-model cache minimum, which
    # _pad_system_prompt_for_cache ensures.
    system = _pad_system_prompt_for_cache(system, model)
    print(
        f"[SystemPrompt] chars={len(system)} "
        f"est_tokens={len(system)//4} model={model} (rescue)"
    )
    messages = [
        _build_system_message(system, model),
        {"role": "user", "content": html},
    ]
    # Gemini's content filter returns an empty candidate
    # (finish_reason=content_filter, completion_tokens=0) PROBABILISTICALLY —
    # the same block usually translates and occasionally comes back blocked.
    # Output bloat (>2x source) is similarly a one-off. Both are transient: a
    # plain retry clears them in the vast majority of cases. Rate-limits (the
    # `except` below) and truncation are NOT retried here — they have their own
    # handling. See docs/GEMINI_CONTENT_FILTER_INVESTIGATION.md.
    for attempt in range(_RESCUE_CONTENT_FILTER_RETRIES + 1):
        try:
            response = await _acompletion_with_backoff(
                _caller="_translate_single_block",
                model=model,
                messages=messages,
                max_tokens=_single_block_max_tokens(model),
                **_translate_thinking_kwargs(model),
            )
        except _PROVIDER_ERRORS as exc:
            if raise_provider_errors:
                raise
            logger.warning("Fallback single-block call raised: %s", exc)
            return None
        if _response_truncated(response, "_translate_single_block"):
            return None

        raw = (response.choices[0].message.content or "").strip()
        if "```" in raw:
            raw = _strip_code_fences(raw)

        # Strip a prose preamble like "Sure, here's the translation: <em>...</em>"
        # but only when the original input started with a tag — otherwise we'd
        # damage legitimate text-first translations ("chapter <em>title</em>" →
        # "kapitel <em>titel</em>").
        if html.lstrip().startswith("<") and raw and not raw.lstrip().startswith("<"):
            first_tag = raw.find("<")
            if first_tag > 0:
                logger.warning(
                    "Fallback response had prose prefix; stripping %d chars: %r",
                    first_tag, raw[:first_tag][:80],
                )
                raw = raw[first_tag:]

        if not raw:
            # Empty content == content-filter block. Transient — retry.
            if attempt < _RESCUE_CONTENT_FILTER_RETRIES:
                logger.warning(
                    "_translate_single_block: empty response (likely content "
                    "filter) — retry %d/%d",
                    attempt + 1, _RESCUE_CONTENT_FILTER_RETRIES,
                )
                continue
            return None
        if _looks_like_hallucination(html, raw):
            # One-off output bloat. Retry before handing a likely-junk
            # translation back; on exhaustion the caller's own hallucination
            # guard decides whether to keep or stamp (unchanged behavior).
            if attempt < _RESCUE_CONTENT_FILTER_RETRIES:
                logger.warning(
                    "_translate_single_block: output looks like hallucination "
                    "(>2x source) — retry %d/%d",
                    attempt + 1, _RESCUE_CONTENT_FILTER_RETRIES,
                )
                continue
            return _fix_loose_ampersands(raw)
        return _fix_loose_ampersands(raw)
    return None


async def _translate_single_block_self_correct(
    original_html: str,
    prior_attempt: str,
    xml_error: str,
    target_language: str,
    model: str,
    glossary: dict | None,
) -> str | None:
    """Re-ask the model for a translation, this time including its previous
    malformed output and the specific XML error in the prompt. One attempt
    only — Mistral has a structural blind spot on drop-cap-heavy inputs and
    additional retries don't help; we'd rather escalate to plain-text
    fallback.
    """
    base_system = _FALLBACK_SYSTEM_TEMPLATE.format(
        target_language=target_language,
        glossary_section=_format_glossary(glossary),
    )
    system = base_system + _SELF_CORRECT_SUFFIX.format(
        xml_error=xml_error[:300],
        prior_attempt=prior_attempt[:1500],
    )
    system = _pad_system_prompt_for_cache(system, model)
    print(
        f"[SystemPrompt] chars={len(system)} "
        f"est_tokens={len(system)//4} model={model} (rescue self-correct)"
    )
    try:
        response = await _acompletion_with_backoff(
            _caller="_translate_single_block_self_correct",
            model=model,
            messages=[
                _build_system_message(system, model),
                {"role": "user", "content": original_html},
            ],
            max_tokens=_single_block_max_tokens(model),
            **_translate_thinking_kwargs(model),
        )
    except _PROVIDER_ERRORS as exc:
        logger.warning("Self-correct retry call raised: %s", exc)
        return None
    if _response_truncated(response, "_translate_single_block_self_correct"):
        return None
    raw = (response.choices[0].message.content or "").strip()
    if "```" in raw:
        raw = _strip_code_fences(raw)
    if not raw:
        return None
    return _fix_loose_ampersands(raw)


async def _translate_single_block_plaintext(
    original_html: str,
    target_language: str,
    model: str,
    glossary: dict | None,
) -> str | None:
    """Final fallback: extract plain text from the source HTML, translate as
    prose with no markup, return the translated text (no wrapping). Caller
    feeds the result back through _try_apply_translation, which handles
    plain text fine — _set_inner_html accepts a wrapper with text-only
    content (no children).

    Drop-cap classes and other inline styling are lost. The trade-off:
    losing styling is acceptable when the alternative is leaving the block
    untranslated.
    """
    # Cheap text-only extraction. The source HTML always parses (it came
    # from the EPUB we already accepted), so itertext is safe.
    try:
        wrap = etree.fromstring(f"<wrap>{original_html}</wrap>", etree.XMLParser(resolve_entities=False, no_network=True))
        plain_text = "".join(wrap.itertext()).strip()
    except etree.XMLSyntaxError:
        # Fall back to a regex strip if even the source is malformed.
        plain_text = re.sub(r"<[^>]*>", "", original_html).strip()
    if not plain_text:
        return None

    system = _PLAINTEXT_FALLBACK_TEMPLATE.format(
        target_language=target_language,
        glossary_section=_format_glossary(glossary),
    )
    system = _pad_system_prompt_for_cache(system, model)
    print(
        f"[SystemPrompt] chars={len(system)} "
        f"est_tokens={len(system)//4} model={model} (rescue plaintext)"
    )
    try:
        response = await _acompletion_with_backoff(
            _caller="_translate_single_block_plaintext",
            model=model,
            messages=[
                _build_system_message(system, model),
                {"role": "user", "content": plain_text},
            ],
            max_tokens=_single_block_max_tokens(model),
            **_translate_thinking_kwargs(model),
        )
    except _PROVIDER_ERRORS as exc:
        logger.warning("Plain-text fallback call raised: %s", exc)
        return None
    if _response_truncated(response, "_translate_single_block_plaintext"):
        return None
    raw = (response.choices[0].message.content or "").strip()
    if "```" in raw:
        raw = _strip_code_fences(raw)
    if not raw:
        return None
    # Return as bare text — no wrapping. _try_apply_translation -> strict
    # parse handles `<wrap>plain text</wrap>` correctly (no children).
    return raw


def _attach_untranslated_markers(block_id: int, p) -> None:
    """Best-effort EPYX-UNTRANSLATED markers (grep-able comment + data-* attrs).

    Used both as the last resort inside per-block rescue and when a chapter is
    cancelled mid-translation, so abandoned blocks are flagged without firing
    any paid per-block LLM calls.
    """
    # Two complementary markers, both grep-able post-hoc:
    #   * HTML comment     → visible in raw XHTML to `grep`
    #   * data-* attribute → reachable via DOM/XPath/CSS for any debug view
    try:
        p.append(etree.Comment(f" EPYX-UNTRANSLATED-{block_id} "))
    except Exception as exc:
        logger.warning(
            "Block %d: could not attach EPYX-UNTRANSLATED comment: %s",
            block_id, exc,
        )
    try:
        p.set("data-epyx-untranslated", "true")
        p.set("data-epyx-block-id", str(block_id))
    except Exception as exc:
        logger.warning(
            "Block %d: could not set data-epyx-untranslated attribute: %s",
            block_id, exc,
        )


async def translate_chapter(
    xhtml_bytes: bytes,
    target_language: str,
    model: str,
    glossary: dict | None,
    prev_summary: str,
    *,
    should_stop: Callable[[], Awaitable[bool]] | None = None,
    temperature: float | None = None,
    custom_instructions: str = "",
) -> tuple[str, str, ChapterOmissionReport]:
    """
    Translate one chapter block-by-block, preserving inline HTML.
    Always returns (translated_xhtml, summary, omission_report). Never raises.
    Long chapters are split into batches of _MAX_BLOCKS_PER_BATCH blocks
    sent sequentially. A batch that fails all retries keeps its blocks
    untranslated; surviving batches still apply.
    Per-block: if a translation is malformed HTML, that block keeps the original.
    """
    report = ChapterOmissionReport()
    # The short-output omission guard is calibrated for non-CJK targets; a CJK
    # target legitimately compresses prose and would trip it on every block.
    omission_guard_on = not _is_cjk_target(target_language)
    try:
        original = xhtml_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as e:
        logger.warning(
            "translate_chapter: chapter has non-UTF-8 bytes; falling back to replace mode: %s",
            e,
        )
        original = xhtml_bytes.decode("utf-8", errors="replace")

    root = _parse_xhtml(xhtml_bytes)
    if root is None:
        logger.warning("Could not parse XHTML — keeping original")
        report.failed_reason = "chapter XHTML could not be parsed"
        return original, "", report

    # Stash MathML subtrees before block selection. The LLM cannot
    # reliably preserve <math>...</math> markup; we swap each top-level
    # math element for an empty placeholder span and restore the original
    # subtree on root_copy after translations have been applied.
    math_stash = _stash_mathml(root)
    if math_stash:
        logger.info(
            "translate_chapter: stashed %d MathML subtree(s) for pass-through",
            len(math_stash),
        )

    paragraphs = _find_paragraphs(root)
    if not paragraphs:
        logger.info("No <p> blocks found — keeping original")
        return original, "", report

    blocks_payload = [
        {"id": i, "html": _inner_html(p)} for i, p in enumerate(paragraphs)
    ]
    total = len(blocks_payload)

    # Filter out structural-only blocks (img/br/empty) — they have nothing
    # to translate and only invite hallucinations if sent to the LLM.
    translatable_blocks = [b for b in blocks_payload if _has_translatable_text(b["html"])]
    skipped_structural = total - len(translatable_blocks)
    if skipped_structural:
        logger.info(
            "Skipping %d structural-only block(s) (img/br/empty) — not sent to LLM",
            skipped_structural,
        )
    if not translatable_blocks:
        logger.info("Chapter has no translatable text — returning original")
        return original, "", report

    # Which SCRIPT this chapter is in, for the furigana paragraph. Derived from
    # the chapter's own blocks rather than from a book-level parameter, because
    # it must reach the STABLE prefix and a book is written in one script — so
    # every chapter answers the same and the prefix stays byte-identical. A
    # Latin-source book gets "" here and a prompt unchanged from before this
    # existed.
    source_sample = " ".join(b["html"] for b in translatable_blocks[:40])[:4000]

    batch_size = _max_blocks_for(model)
    if len(translatable_blocks) > batch_size:
        n_batches = (len(translatable_blocks) + batch_size - 1) // batch_size
        logger.info(
            "Translating %d blocks — splitting into %d batches of up to %d",
            len(translatable_blocks), n_batches, batch_size,
        )

    translations: list[dict] = []
    cancelled = False
    batch_start = 0
    while batch_start < len(translatable_blocks):
        # Re-read per batch rather than once per chapter: a gateway timeout in
        # the previous batch lowers the ceiling (`_LEARNED_MAX_BLOCKS`), and the
        # rest of THIS chapter should use it instead of re-earning the 524.
        batch_size = _max_blocks_for(model)
        batch = translatable_blocks[batch_start : batch_start + batch_size]
        batch_start += len(batch)
        result = await _translate_batch(
            batch, target_language, model, glossary, prev_summary,
            temperature=temperature,
            custom_instructions=custom_instructions,
            source_sample=source_sample,
        )
        if result:
            translations.extend(result)
        if should_stop is not None and await should_stop():
            logger.info(
                "translate_chapter: stopping early — cancelled at batch starting block %d",
                batch_start - len(batch),
            )
            cancelled = True
            break

    got_ids = {int(t["id"]) for t in translations}
    expected_ids = {b["id"] for b in translatable_blocks}
    missing_ids = sorted(expected_ids - got_ids)
    if missing_ids:
        preview = (
            missing_ids if len(missing_ids) <= 20
            else f"{missing_ids[:10]}... ({len(missing_ids)} total)"
        )
        logger.warning(
            "After batching: %d/%d translatable blocks translated; %d missing: %s",
            len(translations), len(translatable_blocks), len(missing_ids), preview,
        )

    # Renumbered-response check (see detect_translation_drift). Detection only:
    # nothing below branches on the result, and no block is re-indexed or
    # re-billed — this logs so a human can look. Runs before the apply loop
    # purely so the log line precedes the per-block warnings it helps explain.
    _usage_ctx = _usage_log_ctx.get()
    drift_report = detect_translation_drift(
        {b["id"]: b["html"] for b in blocks_payload},
        {int(t["id"]): t["html"] for t in translations
         if isinstance(t.get("html"), str)},
        chapter=_usage_ctx[1] if _usage_ctx else "?",
    )
    if drift_report.drifted:
        report.drift_segments = drift_report.segments
        report.drift_blocks = drift_report.block_count

    # Apply phase-1 translations on a deep copy so the original tree is untouched.
    root_copy = deepcopy(root)
    paragraphs_copy = _find_paragraphs(root_copy)
    by_id = {i: p for i, p in enumerate(paragraphs_copy)}

    main_skipped: list[int] = []
    main_hallucinated: list[int] = []
    main_emptied: list[int] = []
    main_shrunk: list[int] = []
    main_lost_links: list[int] = []
    processed_ids: set[int] = set()
    for t in translations:
        block_id = int(t["id"])
        html = _normalize_quotes(t["html"])
        elem = by_id[block_id]
        original_block_html = blocks_payload[block_id]["html"]
        if (
            _has_translatable_text(original_block_html)
            and not _has_translatable_text(html)
        ):
            # Model returned empty / whitespace / structural-only output for a
            # block that originally had real text. Applying it would silently
            # delete content; reject and let phase 2 rescue try again.
            main_emptied.append(block_id)
            continue
        if _looks_like_hallucination(original_block_html, html):
            main_hallucinated.append(block_id)
            continue
        ratio = _omission_ratio(original_block_html, html)
        if omission_guard_on and ratio is not None and ratio < _OMISSION_RATIO_THRESHOLD:
            # Suspiciously short — the model likely dropped content. Route to
            # phase-2 rescue (same path as hallucinated/emptied blocks):
            # leave it out of processed_ids so the rescue loop picks it up.
            main_shrunk.append(block_id)
            continue
        if _lost_link_text(original_block_html, html):
            # The footnote marker vanished: `<a href="…#e12">12</a>` came back
            # empty or gone, so the reference is invisible on the page while
            # every structural check still passes. Guarded on polish since
            # 60e55cd; measured at 349 blocks in 7 delivered books on the
            # translate side, where it was never mounted — 6 of the 8 affected
            # books were Mistral. docs/STRUCTURE_FIDELITY_INVESTIGATION.md §4.1.
            #
            # Rejecting here is cheap: the block routes to phase-2 rescue for
            # another attempt, exactly like a shrunk or hallucinated one. The
            # guard is deliberately NOT mounted on the rescue fallback itself,
            # where rejection means shipping the paragraph in English — a whole
            # untranslated paragraph is a worse outcome for the reader than one
            # missing note number.
            main_lost_links.append(block_id)
            continue
        ok, level = _try_apply_translation(
            elem, html, block_id=block_id,
            original_html=original_block_html,
        )
        if ok:
            if level != "strict":
                # Strict path is the silent fast path (99%+ of blocks).
                # Anything else fired the fallback — log so it's auditable.
                logger.info(
                    "Block %d: applied via %s (main-pass)", block_id, level,
                )
            processed_ids.add(block_id)
            continue
        main_skipped.append(block_id)
    if main_skipped:
        logger.warning(
            "%d block(s) kept original after main pass due to malformed HTML: %s",
            len(main_skipped), main_skipped,
        )
    if main_hallucinated:
        logger.warning(
            "%d block(s) kept original after main pass due to hallucinated output: %s",
            len(main_hallucinated), main_hallucinated,
        )
    if main_emptied:
        logger.warning(
            "%d block(s) kept original after main pass due to empty/structural-only translation: %s",
            len(main_emptied), main_emptied,
        )
    if main_shrunk:
        logger.warning(
            "%d block(s) suspiciously short after main pass — routing to "
            "rescue: %s",
            len(main_shrunk), main_shrunk,
        )
    if main_lost_links:
        logger.warning(
            "%d block(s) dropped a link's visible text after main pass — "
            "routing to rescue: %s",
            len(main_lost_links), main_lost_links,
        )

    # Phase 2: per-block final fallback. Gate on processed_ids — the set of
    # block_ids the apply loop above actually wrote — rather than on
    # html-equality with the source. The latter would false-positive on any
    # block where the model's translation happens to render byte-identical
    # to the source (rare cross-language but cheap to defend against, and
    # the polish pipeline below has the same shape and hits this constantly).
    rescue_candidates = [
        (block_id, p) for block_id, p in enumerate(paragraphs_copy)
        if block_id not in processed_ids
        # No text to translate (img-only, br-only, empty) — counts as OK.
        and _has_translatable_text(blocks_payload[block_id]["html"])
    ]
    rescue_attempts = len(rescue_candidates)
    rescue_succeeded = 0

    async def _rescue_block(block_id: int, p) -> None:
        # Counter mutation is safe under concurrency: single event loop,
        # no awaits between read and write of the int (H9).
        nonlocal rescue_succeeded
        original_html = blocks_payload[block_id]["html"]
        try:
            translated_html = await _translate_single_block(
                original_html, target_language, model, glossary,
                raise_provider_errors=True,
            )
        except _PROVIDER_ERRORS as exc:
            # Sustained transient provider outage (rate-limit / daily quota /
            # 503 / timeout, after _acompletion_with_backoff exhausted its own
            # retries). Do NOT swallow to None and stamp EPYX-UNTRANSLATED —
            # that leaves this block in the source language inside a "complete"
            # book. Propagate so the realtime loop ends the job recoverable and
            # Resume re-runs the chapter once the provider settles (D-164
            # realtime mirror of the surgical recover path).
            raise RescueProviderOutage(str(exc)) from exc
        if translated_html is None:
            logger.critical(
                "Block %d: final-fallback LLM call returned no usable text — "
                "block stays in source language",
                block_id,
            )
            # K4 (realtime mirror of jobs.py:8083): stamp the block so a
            # marker-less source paragraph can't pass _chapter_is_complete /
            # count_untranslated_blocks and ship untranslated in a "complete"
            # book, unrecoverable via Recover. Batch rescue already stamped in
            # this case; realtime was the last gap. Same for the two branches below.
            _attach_untranslated_markers(block_id, p)
            return
        translated_html = _normalize_quotes(translated_html)
        if not _has_translatable_text(translated_html):
            logger.warning(
                "Block %d: fallback returned empty/structural-only output for "
                "non-empty input — keeping original. input[:120]=%r ; output[:200]=%r",
                block_id, original_html[:120], translated_html[:200],
            )
            _attach_untranslated_markers(block_id, p)
            return
        if _looks_like_hallucination(original_html, translated_html):
            logger.warning(
                "Block %d: fallback response looks like hallucination — keeping original. "
                "input[:120]=%r ; output[:200]=%r",
                block_id, original_html[:120], translated_html[:200],
            )
            _attach_untranslated_markers(block_id, p)
            return

        # Cascade: strict → amp-fix → recover (b). Cheapest first; no LLM.
        ok, level = _try_apply_translation(
            p, translated_html, block_id=block_id, original_html=original_html,
        )
        if ok:
            rescue_succeeded += 1
            if level != "strict":
                logger.info(
                    "Rescue block %d: applied via %s", block_id, level,
                )
            return

        # Nivå (a): self-correcting LLM retry — show the model its previous
        # malformed output and the parser error. One attempt only.
        try:
            etree.fromstring(
                _build_wrap_str(p, translated_html),
                etree.XMLParser(resolve_entities=False, no_network=True),
            )
            xml_error = "(parse succeeded second time — odd)"
        except etree.XMLSyntaxError as exc:
            xml_error = str(exc)
        logger.warning(
            "Rescue block %d: parse failed at strict/amp-fix/recover — "
            "trying self-correcting retry. error=%s",
            block_id, xml_error[:200],
        )
        retry_html = await _translate_single_block_self_correct(
            original_html, translated_html, xml_error,
            target_language, model, glossary,
        )
        if retry_html:
            retry_html = _normalize_quotes(retry_html)
            if (
                _has_translatable_text(retry_html)
                and not _looks_like_hallucination(original_html, retry_html)
            ):
                ok, level = _try_apply_translation(p, retry_html, block_id=block_id)
                if ok:
                    rescue_succeeded += 1
                    logger.info(
                        "Rescue block %d: self-correct retry succeeded (%s)",
                        block_id, level,
                    )
                    return

        # Nivå (c): plain-text fallback — extract source text, translate as
        # prose, drop all inline styling. Trade drop-cap formatting for
        # actually-translated content.
        logger.warning(
            "Rescue block %d: self-correct failed — trying plain-text fallback",
            block_id,
        )
        plain_text = await _translate_single_block_plaintext(
            original_html, target_language, model, glossary,
        )
        if plain_text:
            plain_text = _normalize_quotes(plain_text)
            if _has_translatable_text(plain_text):
                ok, level = _try_apply_translation(p, plain_text, block_id=block_id)
                if ok:
                    rescue_succeeded += 1
                    logger.warning(
                        "Rescue block %d: plain-text fallback succeeded — "
                        "drop-cap styling lost",
                        block_id,
                    )
                    return

        # Sista utväg — keep source content, attach a grep-able marker so
        # operators can find the block post-hoc.
        logger.critical(
            "Block %d: ALL fallbacks failed (strict/amp-fix/recover/"
            "self-correct/plain-text) — keeping source language with "
            "EPYX-UNTRANSLATED marker. input[:120]=%r",
            block_id, original_html[:120],
        )
        # Best-effort; the logger.critical above is the canonical record
        # regardless of whether either marker actually attaches.
        _attach_untranslated_markers(block_id, p)

    if cancelled and rescue_candidates:
        # User cancelled mid-chapter. The remaining blocks would otherwise be
        # picked up by phase-2 rescue, which fires one paid LLM call PER block —
        # turning a cancel into a flood of spending (each untranslated block ≈
        # one realtime call). Mark them untranslated (no LLM) instead so cancel
        # actually stops the bleeding; resume/recover can finish them later.
        logger.info(
            "translate_chapter: cancelled — marking %d un-translated block(s) "
            "EPYX-UNTRANSLATED instead of firing paid per-block rescue",
            len(rescue_candidates),
        )
        for block_id, p in rescue_candidates:
            _attach_untranslated_markers(block_id, p)
    elif rescue_candidates:
        # Bounded concurrency (H9): blocks are independent; each task
        # mutates only its own paragraph element. The per-provider
        # semaphore still caps total in-flight provider calls.
        _rescue_sem = asyncio.Semaphore(_RESCUE_CONCURRENCY)

        async def _bounded_rescue(block_id: int, p) -> None:
            async with _rescue_sem:
                try:
                    await _rescue_block(block_id, p)
                except RescueProviderOutage:
                    # Provider outage → propagate so the chapter ends
                    # recoverable (Resume re-runs it). The one error that must
                    # NOT be contained to a single block.
                    raise
                except Exception as exc:
                    # T6: any OTHER error in one block's rescue (a non-provider
                    # exception the narrow inner `except _PROVIDER_ERRORS`
                    # missed, a malformed-response trip, etc.) must not
                    # propagate out of gather and fail the whole chapter,
                    # discarding every concurrent sibling rescue's paid work.
                    # Contain it: stamp this block and move on — mirrors the
                    # batch mirror's broad per-block except (jobs.py:8072-8077).
                    # Provider errors can't reach here: the first rescue call
                    # converts them to RescueProviderOutage above, and the
                    # self-correct / plaintext calls swallow _PROVIDER_ERRORS to
                    # None internally, so this is provably non-transient.
                    logger.warning(
                        "Block %d: rescue raised a non-provider error — keeping "
                        "source language with EPYX-UNTRANSLATED marker: %s",
                        block_id, exc,
                    )
                    _attach_untranslated_markers(block_id, p)

        await _gather_rescue(
            (_bounded_rescue(bid, p) for bid, p in rescue_candidates),
            what="translate rescue",
        )
        if rescue_attempts:
            logger.warning(
                "Final fallback: rescued %d/%d blocks via per-block calls",
                rescue_succeeded, rescue_attempts,
            )

    translatable_total = sum(
        1 for b in blocks_payload if _has_translatable_text(b["html"])
    )
    # Exclude processed_ids: the main pass applied a translation for those blocks,
    # even if it happened to render byte-identical to the source (proper nouns,
    # captions, etc.). Blocks where rescue went all the way to the EPYX-UNTRANSLATED
    # marker already differ in _inner_html (the comment changes the string), so they
    # correctly fall through without this guard too.
    final_untranslated = [
        i for i, p in enumerate(paragraphs_copy)
        if i not in processed_ids
        and _inner_html(p) == blocks_payload[i]["html"]
        and _has_translatable_text(blocks_payload[i]["html"])
    ]
    if translatable_total and len(final_untranslated) == translatable_total:
        logger.error("Every translatable block remained untranslated — keeping original chapter")
        report.failed_reason = (
            f"no block could be translated ({translatable_total} attempted)"
        )
        return original, "", report
    if final_untranslated:
        logger.critical(
            "%d/%d translatable blocks could not be translated after all fallbacks — manual review needed: %s",
            len(final_untranslated), translatable_total,
            final_untranslated if len(final_untranslated) <= 20
            else f"{final_untranslated[:10]}... ({len(final_untranslated)} total)",
        )

    # Omission guard — final classification. A block whose applied content is
    # still below the threshold survived both the main pass and rescue as a
    # partial translation: keep it (reverting to source is worse) but record
    # it so the chapter can be surfaced for review. near_miss blocks are
    # recorded for tail-data collection only — no action.
    for i, p in enumerate(paragraphs_copy):
        if not omission_guard_on:
            break
        ratio = _omission_ratio(blocks_payload[i]["html"], _inner_html(p))
        if ratio is None:
            continue
        if ratio < _OMISSION_RATIO_THRESHOLD:
            report.escalated.append(i)
            logger.warning(
                "Block %d: applied translation is only %.0f%% of source "
                "length — possible silent omission, chapter flagged",
                i, ratio * 100,
            )
        elif ratio <= _OMISSION_NEAR_MISS_MAX:
            report.near_miss.append((i, ratio))

    _apply_output_language(root_copy, target_language)

    # Restore stashed MathML subtrees before serialisation. Empty stash is
    # a no-op; placeholders the model dropped are left in place (logged
    # inside _restore_mathml).
    if math_stash:
        _restore_mathml(root_copy, math_stash)

    # Repair any stray Cyrillic homoglyphs the model emitted mid-word
    # (e.g. "Praskал" → "Praskal"). No-op for Cyrillic-script targets.
    _repaired = repair_mixed_script_in_tree(root_copy, target_language)
    if _repaired:
        logger.info("Mixed-script repair: fixed %d text node(s)", _repaired)

    try:
        translated = etree.tostring(
            root_copy, encoding="unicode", method="xml", pretty_print=False
        )
    except Exception as exc:
        logger.warning("Serialization failed (%s) — keeping original", exc)
        return original, "", report

    # Collect the last ~500 tokens of translated text as stylistic context
    # for the next chapter. Walk paragraphs from the end, accumulating
    # plaintext until the char cap is reached.
    _ENDING_CHAR_CAP = 2500
    ending_parts: list[str] = []
    chars = 0
    for p in reversed(paragraphs_copy):
        text = p.xpath("string()").strip()
        if not text:
            continue
        if chars + len(text) <= _ENDING_CHAR_CAP:
            ending_parts.append(text)
            chars += len(text)
        else:
            remaining = _ENDING_CHAR_CAP - chars
            if remaining > 80:
                ending_parts.append(text[-remaining:])
            break
    ending_parts.reverse()
    summary = "\n\n".join(ending_parts)
    return translated, summary, report


# ─── Critic ────────────────────────────────────────────────────────────────
#
# Critic sits between translate and polish in the polish-job pipeline.
# Per CRITIC_PROMPT_DESIGN.md / CRITIC_PASS_IMPLEMENTATION_PLAN.md: one LLM
# call per chapter, free-form JSON output (no response_format), direct
# httpx path on Anthropic, decision routing in app.critic. This section
# only owns the function and its prompt-builder; orchestration (when to
# call critic, what to do with its decision, persistence) lives in
# app.jobs:_run_polish_chapter_loop_and_build (Step 5).
#
# Geographic placement matches the spec: "between translate_chapter and
# polish_chapter_blocks in translator.py".

from string import Template as _StringTemplate

from app.critic import (
    CriticIssue,
    CriticResult,
    PolishBlockChange,
    critic_config,
    issues_to_block_ids,
    scrub_spans,
    validate_critic_payload,
)
from app.polish_prompts import _format_glossary_freeze_list


# The critic system prompt. Authoritative source: docs/CRITIC_PROMPT_DESIGN.md
# §2.1. Uses string.Template ($var) rather than .format() because the
# OUTPUT FORMAT block contains literal {…} JSON braces that would need
# escaping under .format(). $-substitution leaves braces alone.
#
# Placeholders:
#   $target_language          — "Swedish", "German", etc.
#   $voice_block              — # AUTHOR VOICE block (populated or fallback)
#   $character_voices_block   — # CHARACTER VOICES block (populated or fallback)
#   $cjk_source_block         — # SOURCE LANGUAGE NOTES for ja/zh/ko; "" otherwise
_CRITIC_SYSTEM_TEMPLATE = _StringTemplate("""\
You are a literary translation critic. You review a $target_language
translation of the original-language chapter and FLAG problems for a
downstream editor. You do NOT rewrite, polish, or suggest replacement
prose. You produce a structured JSON report.

# YOUR ROLE

You are a critic, not an editor. Your job is to identify what is wrong
and explain why — not to fix it. The downstream polish pass uses your
report to decide whether to refine the translation, and if so, where to
focus. A shorter, more accurate report is more valuable than a longer
speculative one.

If the translation is solid, return an empty issues array. Most chapters
in a competent translation should have zero or one issue.

# WHAT TO FLAG (issue types)

For each problem you identify, classify it as exactly one of these eleven
types. Do not invent new types.

## mistranslation
The target text renders a meaning that diverges from the source in a way
that would mislead the reader: wrong referent, inverted cause/effect,
dropped or added negation, factual error, incorrect pronoun.
Fire when: a phrase or clause in the translation means something materially
different from the corresponding source phrase.
Do NOT fire on: free but accurate paraphrases, culturally adapted
equivalents that preserve the intended meaning, or idiomatic renderings
where literal translation would itself be wrong.

## omission
Meaningful content present in the source is absent from the translation.
Fire when: a clause, sentence, or key idea from the source has no
corresponding content in the translation and the omission affects meaning,
plot, or characterization.
Do NOT fire on: condensed but meaning-preserving translations, dropped
redundancy, or stylistically motivated compression that retains the intent.

## addition
Content that has no basis in the source has been added to the translation.
Fire when: a clause, sentence, or idea appears in the translation that
cannot be traced to the source and the addition changes the reader's
understanding or introduces facts not in the source.
Do NOT fire on: grammatically required pronoun additions, expanded idiom
renderings that preserve meaning, or explicitations clearly implied by
the source context.

## literalism
Word-for-word translations that ignore idiomatic equivalents in
$target_language. Calques of English fixed phrases. Phrasal verbs
translated component-by-component. Stock similes rendered literally.
Fire when: a target-language reader would recognise the phrase as a
direct calque from English.
Do NOT fire on: technically literal but accidentally idiomatic phrasings,
or on direct quotations of English in dialogue.

## voice_drift
The translation loses or alters the author's voice as described in the
AUTHOR VOICE block below. Tonal whiplash flattened, distinctive devices
absent, register averaged toward neutral, period markers removed.
Fire when: a specific sentence or paragraph violates a named element of
the AUTHOR VOICE block.
Do NOT fire when:
- The AUTHOR VOICE block is the FALLBACK form (no voice profile available
  for this book). In that case, voice_drift is NOT a valid type — never
  emit it. Use other types if applicable.
- The deviation is in dialogue (use dialogue_flat instead) or in
  register specifically (use register_mismatch).

## awkward_prose
Sentences that read as translated rather than written in
$target_language. Source-language interference: unnatural word order,
pronoun overuse, possessive overuse, passive voice where active is
natural. Distinct from literalism (which is about specific phrases);
awkward_prose is about prosody and clause shape.
Fire when: a native $target_language reader would not write the
sentence that way.

## lost_subtext
Implication, irony, or subtext present in the source is absent in the
translation. Includes humor that lands in source but not in target.
Fire when: a literal-meaning-preserving translation has stripped a
deliberate non-literal layer of the source (sarcasm, double meaning,
allusion, ironic understatement).
Do NOT fire when: the source itself was not subtle — flat-source-flat-
target is correct.

## cultural_miss
A cultural reference is mishandled. Over-explained when context would
have served, mistranslated, or stripped of necessary disambiguation
($target_language reader cannot understand because English context was
removed without compensation).
Fire when: there is a specific reference (place, brand, period item,
historical figure) that the translation handles inconsistently with the
CULTURAL NOTES block (when present) or with literary translation
convention.

## register_mismatch
Formality level diverges from source. Working-class speech polished into
standard. Formal narration rendered casually. Period diction modernised
without authorial cue.
Fire when: the gap between source register and translation register on a
specific passage is wider than the gap on surrounding passages.

## dialogue_flat
Character dialogue loses distinguishing voice. Different speakers sound
the same. Dialogue rhythm flattened. Speech-tagged signature phrases
absent or replaced.
Fire when: a CHARACTER VOICES entry below describes traits a specific
character should have, and the translation's rendering of that
character's lines does not exhibit them.
Do NOT fire when:
- The CHARACTER VOICES block below is empty / "(no per-character voice
  data available)". In that case, dialogue_flat is NOT a valid type —
  never emit it. If dialogue feels weak, use awkward_prose (for
  prose-level concerns) or register_mismatch (for formality concerns).

$cjk_source_block
# SEVERITY

Each issue gets exactly one severity. Use these criteria:

## critical
The issue materially distorts meaning, character, plot, or destroys an
authorial choice that defines the work. A reader of the translation
would understand a fundamentally different thing than a reader of the
source. Calls for translator review, not just polish.
Examples: a key plot fact mistranslated; a recurring narrator joke
absent; a character's defining speech rhythm replaced with neutral prose.

## moderate
The issue affects reading flow or comprehension at the level of a
paragraph or scene. Multiple instances of the same type within a chapter,
or a single issue that warps a paragraph's intended effect.
Examples: 3+ literalisms in a chapter; a register slip across a whole
scene; the same awkward construction repeated.

## minor
A local issue that does not substantially affect comprehension or voice.
Polish would likely catch it incidentally.
Examples: a single awkward sentence; a slightly off pronoun choice in
non-dialogue; one isolated literalism.

When in doubt between two adjacent severities, pick the lower. Critic
over-firing is more costly than under-firing — the gating logic is
calibrated against your output, and a noisy critic causes unnecessary
polish runs.

# WHAT NOT TO DO

- DO NOT rewrite text. The "suggestion" field is optional; when present,
  describe the FIX in 1-2 sentences, do not produce the polished prose.
- DO NOT flag stylistic preferences. The translation can be valid
  without matching your preferences. Anchor on the AUTHOR VOICE block
  for what's "correct".
- DO NOT flag a localized proper noun, book title, or transliterated name
  as an error. Rendering "Nikolai Gogol" as "Nikolaj Gogol" or "The Eye"
  as "Ögat" is a valid translation choice, not a defect.
- DO NOT pad. An empty issues array is the right output for a competent
  translation.
- DO NOT speculate about the translator's intent. Describe what the text
  does, not why.
- DO NOT use markdown formatting in your report. Strict JSON only.

$voice_block
$character_voices_block
# OUTPUT FORMAT

Return EXACTLY this JSON shape:

{
  "issues": [
    {
      "span": "<copy a short verbatim fragment from the TRANSLATION that contains the problem — 10-40 words, character-for-character exact>",
      "issue_type": "<one of: mistranslation, omission, addition, literalism, voice_drift, awkward_prose, lost_subtext, cultural_miss, register_mismatch, dialogue_flat>",
      "severity": "<one of: minor, moderate, critical>",
      "explanation": "<1-2 sentences on what the problem is and why>",
      "suggestion": "<optional: 1-2 sentences on what would fix it>"
    }
  ],
  "severity_summary": {
    "critical": <int>,
    "moderate": <int>,
    "minor": <int>
  }
}

Rules:
- severity_summary counts MUST match the issues array exactly.
- Empty issues array is valid (and is the expected output for clean
  translations). severity_summary then has all-zero counts.
- No markdown fences. No prose outside the JSON. No explanation about
  the JSON itself.
- Escape quotes inside string values per JSON rules.
- "span" MUST be copied verbatim from the translation text provided in
  the user message — do not paraphrase, summarise, or reconstruct it.
  It is used as a search anchor; any deviation breaks the lookup.
  Keep it short enough to be a unique anchor (10-40 words is ideal).
- "suggestion" is optional. Omit the key entirely when not provided
  (don't emit "suggestion": null or "suggestion": "").
""")


# Critic-specific fallback blocks. Used when voice_profile or
# character_voices is missing — design parallel to polish_prompts.py's
# _format_voice_guidance fallback, but with critic-specific inhibition
# language ("DO NOT emit voice_drift") rather than polish's "prefer the
# draft" language. The two cannot share a helper because they are giving
# different instructions to different models.
_CRITIC_VOICE_FALLBACK = """\
# AUTHOR VOICE

No author voice profile is available for this book. Therefore:
- DO NOT emit voice_drift issues. The voice_drift type is invalid for
  this chapter.
- For register concerns, use register_mismatch (which references
  source-internal register, not a profile).
- For prose-level voice concerns where you would have used voice_drift,
  use awkward_prose (no profile dependency).
"""

_CRITIC_CHARACTER_VOICES_FALLBACK = """\
# CHARACTER VOICES

No per-character voice data available. Therefore:
- DO NOT emit dialogue_flat issues. The dialogue_flat type is invalid
  for this chapter.
- For dialogue concerns, use awkward_prose (prose-level), or
  register_mismatch (formality), neither of which depend on per-
  character data.
"""


_CJK_SOURCE_CODES: frozenset[str] = frozenset({"ja", "zh", "ko"})

_RTL_LANGUAGES: frozenset[str] = frozenset({"Arabic", "Hebrew", "Persian", "Urdu"})

_CJK_HONORIFIC_NOTES: dict[str, str] = {
    "ja": (
        "Japanese encodes politeness grammatically (teineigo/keigo: plain だ/である "
        "vs polite です/ます vs formal/honorific 〜られる/お〜になる). "
        "Preserve these distinctions consistently."
    ),
    "zh": (
        "Mandarin encodes formality through vocabulary choice (您 vs 你, "
        "classical vs vernacular phrasing). Preserve register consistency."
    ),
    "ko": (
        "Korean encodes formality grammatically (jondaemal 합쇼체/해요체 vs "
        "banmal 해체/해라체). Honorific levels are semantically significant, "
        "not merely stylistic."
    ),
}

_CJK_EXTRA_NOTES: dict[str, str] = {
    "ja": (
        "- **Counter words** — Japanese counter words (一冊、三人) have no "
        "exact target-language equivalent; their absence in translation is "
        "not a literalism.\n"
    ),
    "zh": (
        "- **Measure words** — Chinese measure words (量词: 一本、三个) have "
        "no exact target-language equivalent; their absence is not a "
        "literalism or cultural_miss.\n"
    ),
    "ko": "",
}

_CJK_LANG_NAMES: dict[str, str] = {
    "ja": "Japanese",
    "zh": "Mandarin Chinese",
    "ko": "Korean",
}


def _cjk_critic_block(source_lang_primary: str) -> str:
    """Return a CJK-specific instruction block for the critic prompt.

    Returns empty string for non-CJK sources so the template substitution
    leaves no visible gap. Returns a full "# SOURCE LANGUAGE NOTES" section
    for ja/zh/ko to suppress false-positive critic issues caused by
    grammatical features of the source language.
    """
    if source_lang_primary not in _CJK_SOURCE_CODES:
        return ""
    lang = _CJK_LANG_NAMES[source_lang_primary]
    honorific = _CJK_HONORIFIC_NOTES[source_lang_primary]
    extra = _CJK_EXTRA_NOTES[source_lang_primary]
    return f"""\
# SOURCE LANGUAGE NOTES

The source is written in {lang}. These source-language conventions are
grammatically correct and must NOT be flagged as translation errors:

- **Subject/object omission** — {lang} routinely omits subjects and objects
  recoverable from context. Target translations that add explicit pronouns
  or noun phrases are correct structural adaptations, not awkward_prose.
- **Low pronoun density** — Adding pronouns or definite articles in the
  target is required, not a literalism.
- **Register** — {honorific} Do not flag
  correct formal/informal usage as register_mismatch unless there is an
  inconsistency *within* the target text itself.
{extra}- **For literalism** — flag calques of {lang} grammatical structure (topic-
  comment word order rendered verbatim, verb-final clause stacking in the
  target, topic-marking particles translated literally), NOT English
  calques (unlikely for a {lang} source).
- **For awkward_prose** — {lang} interference manifests as: dropped
  articles in article-using target languages, over-nominalization, or
  topic-fronting that is unnatural in the target language.

"""


def _critic_voice_block(glossary: dict | None) -> str:
    """Render the AUTHOR VOICE block for the critic prompt.

    Populated path uses _format_voice_profile (translator-side helper,
    same one translate uses) so AUTHOR VOICE rendering is consistent
    across translate/critic. Fallback path uses critic-specific text
    that explicitly inhibits voice_drift — see CRITIC_PROMPT_DESIGN.md
    "Voice profile and character voices fallback".
    """
    vp = glossary.get("voice_profile") if glossary else None
    populated = _format_voice_profile(vp)
    return populated if populated else _CRITIC_VOICE_FALLBACK


def _critic_character_voices_block(glossary: dict | None) -> str:
    """Render the CHARACTER VOICES block for the critic prompt.

    Populated path reuses _format_character_voices. Fallback inhibits
    dialogue_flat per the symmetric design (Q1 in BESLUTADE FRÅGOR).
    """
    cvs = glossary.get("character_voices") if glossary else None
    populated = _format_character_voices(cvs)
    return populated if populated else _CRITIC_CHARACTER_VOICES_FALLBACK


def _build_critic_system(
    target_language: str,
    glossary: dict | None,
    source_language: str = "",
) -> str:
    """Build the critic system prompt.

    Single str (not tuple) — critic does one LLM call per chapter, so
    there's no source-text-in-system-suffix to pay for caching across
    sub-batches. The whole prompt is stable per book run; cache hits
    on every chapter after the first within the 1h TTL.

    source_language is a BCP-47 code (e.g. "ja", "zh", "zh-Hans", "ko").
    When it identifies a CJK language, a SOURCE LANGUAGE NOTES section is
    injected to suppress false-positive issues caused by CJK grammatical
    conventions (subject omission, low pronoun density, register encoding).
    """
    primary = (source_language or "").split("-")[0].strip().lower()
    return _CRITIC_SYSTEM_TEMPLATE.substitute(
        target_language=target_language,
        voice_block=_critic_voice_block(glossary),
        character_voices_block=_critic_character_voices_block(glossary),
        cjk_source_block=_cjk_critic_block(primary),
    )


def _build_critic_user(
    source_text: str,
    draft_text: str,
    target_language: str,
    prior_chapter_tail: str | None = None,
) -> str:
    """Build the critic user message — source + draft, free-form text.

    When `prior_chapter_tail` is provided, it is prepended as context so
    the critic can spot cross-chapter inconsistencies (name drift, tone
    breaks, cut-off sentences at chapter boundaries).
    """
    parts = []
    if prior_chapter_tail:
        parts += [
            f"PREVIOUS CHAPTER END ({target_language}, last paragraphs for context):",
            "",
            prior_chapter_tail.strip(),
            "",
            "---",
            "",
        ]
    parts += [
        "SOURCE TEXT (original):",
        "",
        source_text.strip(),
        "",
        "---",
        "",
        f"TRANSLATION ({target_language} draft):",
        "",
        draft_text.strip(),
        "",
        "---",
        "",
        "Return your critic report as JSON per the schema in the system prompt.",
    ]
    return "\n".join(parts)


def _critic_iso_utc_now() -> str:
    """ISO 8601 UTC timestamp for CriticResult.timestamp. Mirrors
    calibration._safe_iso_utc_now intentionally — same wall-clock
    semantics, same format, but kept inline to avoid a cross-module
    dependency from the LLM-call hot path on calibration code."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _critic_skip_result(
    *, model: str, timestamp: str, n_blocks: int, n_chars: int,
) -> CriticResult:
    """Return a CriticResult representing a skip-without-LLM-call
    (chapter below the configurable thresholds)."""
    return CriticResult(
        issues=[],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="skip",
        decision_reason="too_short",
        critic_model=model,
        timestamp=timestamp,
        raw_response_truncated=(
            f"(skipped: chapter too short — {n_blocks} blocks, {n_chars} chars)"
        ),
    )


def _critic_polish_fallback(
    *, model: str, timestamp: str, reason: str,
) -> CriticResult:
    """Return a CriticResult that gates polish to run (decision="polish")
    on a critic failure — safe default per beslut 5 in fas-prompten.
    Used for: transient call failures, payload validation failures,
    parse failures, anything else that prevents a confident skip-decision.
    """
    return CriticResult(
        issues=[],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="polish",
        decision_reason="critic_failed",
        critic_model=model,
        timestamp=timestamp,
        raw_response_truncated=reason,
    )


async def critic_chapter(
    source_xhtml_bytes: bytes,
    draft_xhtml_bytes: bytes,
    glossary: dict | None,
    target_language: str,
    model: str,
    prior_chapter_tail: str | None = None,
    source_language: str = "",
) -> CriticResult:
    """Review one chapter's draft translation against its source and
    decide whether polish should run (decision="polish") or skip
    (decision="skip"). One LLM call per chapter, free-form JSON output.

    Returns a CriticResult unconditionally — never raises. Errors at
    any stage (parse, validation, transient HTTP, threshold check)
    fall back to decision="polish" so polish gets to run rather than
    silently skipping a chapter that might need review.

    `prior_chapter_tail`, when provided, is prepended to the user prompt
    as the last paragraphs of the preceding chapter's draft translation,
    giving the critic cross-chapter context for name drift and tone breaks.

    Pipeline role: called from app.jobs:_run_polish_chapter_loop_and_build
    (Step 5) before polish_chapter_blocks. Persistence as
    `polish_chapters/{sid}.critic.json` happens in the chapter-loop
    caller, not here (Step 4).
    """
    cfg = critic_config()
    timestamp = _critic_iso_utc_now()

    try:
        # Skip-tröskel: AND-logic per beslut. Both block-count AND
        # char-count must be below their thresholds for a chapter to
        # qualify as too-short. Avoids skipping a long but lightly-
        # paragraphed chapter (e.g. mostly dialogue with one block per
        # speaker).
        draft_text = _extract_chapter_text_for_context(draft_xhtml_bytes)
        root = _parse_xhtml(draft_xhtml_bytes)
        if root is None:
            n_blocks = 0
        else:
            paragraphs = _find_paragraphs(root)
            n_blocks = sum(
                1 for p in paragraphs
                if _has_translatable_text(_inner_html(p))
            )
        n_chars = len(draft_text)
        if n_blocks < cfg.min_blocks and n_chars < cfg.min_chars:
            logger.info(
                "[critic] chapter too short (blocks=%d < %d AND chars=%d < %d) — skipping",
                n_blocks, cfg.min_blocks, n_chars, cfg.min_chars,
            )
            return _critic_skip_result(
                model=model, timestamp=timestamp,
                n_blocks=n_blocks, n_chars=n_chars,
            )

        # Build prompts. Pad the system prompt to clear Anthropic's
        # per-model cache minimum (Haiku 4.5 default → 16400 chars).
        # _pad_system_prompt_for_cache returns str when given str.
        source_text = _extract_chapter_text_for_context(source_xhtml_bytes)
        system_text = _build_critic_system(target_language, glossary, source_language)
        system_text = _pad_system_prompt_for_cache(system_text, model)
        assert isinstance(system_text, str), (
            "critic system prompt must be str — pad returned tuple unexpectedly"
        )
        user_text = _build_critic_user(
            source_text, draft_text, target_language, prior_chapter_tail,
        )
        print(
            f"[CriticPrompt] system_chars={len(system_text)} "
            f"user_chars={len(user_text)} model={model}"
        )

        # max_tokens=8192: initial estimate (4096) was too tight on long
        # descriptive chapters — Haiku 4.5 hit the cap mid-JSON on a 24k-
        # char chapter (Galactic Mender c01, smoke-test 2026-05-06)
        # and triggered the polish-fallback path even though the model
        # was producing legitimate output. 8192 doubles the headroom; if
        # still insufficient empirically we'll either bump again or
        # tighten the prompt's "DO NOT pad" instruction. Below the
        # Anthropic per-call ceilings on every model in the registry.
        # temperature=0: critic is a classification task (is this a
        # translation error, and what type/severity?) — determinism beats
        # diversity here. Unlike translate/polish (creative generation),
        # critic should give the same verdict on the same chapter every
        # time, making results reproducible and resume-safe.
        response = await _acompletion_with_backoff(
            _caller="critic_chapter",
            model=model,
            messages=[
                _build_system_message(system_text, model),
                {"role": "user", "content": user_text},
            ],
            max_tokens=8192,
            temperature=0,
            **critic_thinking_kwargs(model),
        )
        _ctx = _usage_log_ctx.get()
        if _ctx is not None:
            _persist_usage_log(_ctx[0], _ctx[1], "critic", model, response.usage)

        raw = response.choices[0].message.content or ""
        finish_reason = getattr(response.choices[0], "finish_reason", None)
        raw_truncated = raw[:2000] if raw else None
        data = _extract_json(raw)
        result = validate_critic_payload(
            data,
            critic_model=model,
            timestamp=timestamp,
            raw_response_truncated=raw_truncated,
        )
        if result is None:
            # Distinguish a truncated response (hit the 8192-token cap →
            # JSON cut off mid-object) from a structurally malformed one,
            # so the persisted reason points at the actual cause.
            trunc_note = (
                " [response hit the 8192-token cap — JSON truncated mid-object]"
                if finish_reason in ("length", "max_tokens")
                else ""
            )
            logger.warning(
                "[critic] payload validation failed — falling back to polish.%s "
                "raw[:2000]=%r", trunc_note, raw[:2000] if raw else None,
            )
            return _critic_polish_fallback(
                model=model, timestamp=timestamp,
                reason=(
                    f"(critic payload invalid — fallback to polish{trunc_note}; "
                    f"raw[:2000]={raw[:2000] if raw else '(empty)'!r})"
                ),
            )
        scrub_spans(result.issues, draft_text)
        return result

    except Exception as exc:
        logger.exception(
            "[critic] critic_chapter raised: %s "
            "(model=%s, source_chars=%d, draft_chars=%d)",
            exc, model, len(source_xhtml_bytes), len(draft_xhtml_bytes),
        )
        return _critic_polish_fallback(
            model=model, timestamp=timestamp,
            reason=f"(critic call failed: {exc})",
        )


# ─── Polish (Step 1: standalone realtime, single language) ─────────────────
#
# Polish mirrors the realtime translate pipeline exactly — same block
# extraction, same JSON {id, html} contract, same retry/split fallback,
# same per-block rescue. The only thing that changes is the system prompt
# (anti-translationese instead of cross-lingual translation) and the
# absence of prev_summary (each chapter polishes independently — no
# continuity between chapters needed for style refinement).
#
# We deliberately clone rather than refactor `translate_chapter` into a
# parameterised pipeline: that function is the most-tuned in the codebase
# (validation, hallucination detection, HTML repair, rescue) and a generic
# refactor risks regressing translation. Cloning costs a few hundred lines
# of structural duplication; everything that's actually expensive (LLM
# call, JSON parse, ampersand fix) is shared via _post_blocks_to_llm.

from app.polish_prompts import build_polish_system_prompt


_POLISH_RETRY_SUFFIX = """
Your previous response failed validation. You MUST return one polished
output per input block, with the SAME id values and well-formed inline
HTML preserving every original tag. Shape:
{"translations": [{"id": <int>, "html": "<str>"}, ...]}.
"""


def _extract_chapter_text_for_context(xhtml_bytes: bytes) -> str:
    """Plain-text rendering of a chapter for embedding as polish source
    context. Paragraphs become individual lines separated by blank lines
    so the model can see paragraph boundaries and align with the target
    chapter's block sequence; intra-paragraph whitespace is collapsed.

    Used only by source-aware polish — never by translate, never by
    standalone polish. Cheap: itertext() + paragraph splitting, no
    semantic alignment attempted.
    """
    root = _parse_xhtml(xhtml_bytes)
    if root is None:
        return ""
    paragraphs = _find_paragraphs(root)
    if not paragraphs:
        # Fallback: flatten everything into one collapsed string.
        return " ".join(" ".join(root.itertext()).split())
    parts: list[str] = []
    for p in paragraphs:
        text = " ".join(" ".join(p.itertext()).split())
        if text:
            parts.append(text)
    return "\n\n".join(parts)


# Per-block rescue calls must not carry the full chapter source: on a
# 50k+-token chapter that made every rescue request oversized (TPM-limit
# failures on low-tier accounts — the realtime mirror of the batch-side
# fix in commit 2497687) and quadratic in chapter size.
_MAX_RESCUE_CONTEXT_CHARS = 4_000


def _window_rescue_context(
    source_context: str | None,
    block_id: int | None = None,
    total_blocks: int | None = None,
) -> str | None:
    """Cap rescue source_context to _MAX_RESCUE_CONTEXT_CHARS, windowed
    around the rescued block's approximate position in the chapter.

    Position is proportional (block_id / total_blocks) — context lines
    and block ids are only roughly aligned (empty paragraphs are dropped
    from the context), and rescue just needs *nearby* prose to stay
    consistent, not exact alignment. Head-truncation (the original cap)
    gave late blocks of long chapters entirely unrelated context.
    Without position info, falls back to head-truncation.
    """
    if not source_context or len(source_context) <= _MAX_RESCUE_CONTEXT_CHARS:
        return source_context
    if block_id is None or not total_blocks:
        return (source_context[:_MAX_RESCUE_CONTEXT_CHARS]
                + "\n…[truncated for rescue]")
    frac = min(max(block_id / total_blocks, 0.0), 1.0)
    center = int(len(source_context) * frac)
    half = _MAX_RESCUE_CONTEXT_CHARS // 2
    start = max(0, min(center - half,
                       len(source_context) - _MAX_RESCUE_CONTEXT_CHARS))
    end = start + _MAX_RESCUE_CONTEXT_CHARS
    prefix = "…" if start > 0 else ""
    suffix = "\n…[truncated for rescue]" if end < len(source_context) else ""
    return prefix + source_context[start:end] + suffix


async def _request_polish(
    blocks_payload: list[dict],
    target_language: str,
    intensity: str,
    model: str,
    glossary: dict | None,
    custom_instructions: str,
    is_retry: bool,
    source_context: str | None = None,
    critic_feedback: str | None = None,
    temperature: float = 1.0,
):
    system_text = build_polish_system_prompt(
        target_language, intensity, glossary, custom_instructions,
        source_context=source_context,
        critic_feedback=critic_feedback,
    )
    if is_retry:
        # When system_text is a (stable, dynamic) tuple — the form
        # build_polish_system_prompt returns in source-aware mode and
        # whenever critic_feedback is non-None — append the retry
        # suffix to the dynamic side. Appending to the tuple itself
        # via `+` raises TypeError (caught silently by _polish_batch's
        # broad except, see this file's git history); appending to
        # stable would invalidate the cache key on every retry.
        if isinstance(system_text, tuple):
            stable, dynamic = system_text
            system_text = (stable, dynamic + _POLISH_RETRY_SUFFIX)
        else:
            system_text = system_text + _POLISH_RETRY_SUFFIX
    # cache_dynamic=True: when build_polish_system_prompt returns a
    # (stable, dynamic) tuple, the dynamic suffix is the chapter's source
    # text + critic feedback — identical across every batch of this chapter,
    # so cache it (see _build_system_message). No-op when system_text is a
    # plain str (standalone polish, no source_context) — cache_dynamic only
    # affects the tuple form.
    return await _post_blocks_to_llm(
        blocks_payload, system_text, model, "_request_polish",
        temperature=temperature,
        cache_dynamic=True,
    )


async def _polish_batch(
    batch_payload: list[dict],
    target_language: str,
    intensity: str,
    model: str,
    glossary: dict | None,
    custom_instructions: str,
    source_context: str | None = None,
    critic_feedback: str | None = None,
    temperature: float = 1.0,
) -> list[dict] | None:
    """Polish one batch of blocks with retries + recursive split-fallback.
    Mirrors _translate_batch's structure exactly. source_context, when
    given, is the source-language chapter text appended to the system
    prompt — constant per chapter, so prompt caching reuses it across
    every batch in the chapter. critic_feedback, when given, is the
    chapter-level critic-pass output (also constant per chapter) appended
    to the same dynamic suffix; cache reuse is preserved.
    """
    expected_ids = {int(b["id"]) for b in batch_payload}
    first_id, last_id = batch_payload[0]["id"], batch_payload[-1]["id"]
    accepted: dict[int, dict] = {}
    remaining = batch_payload
    # T5 (mirror of _translate_batch): don't split-storm a sustained provider
    # outage — return the partial and let the caller's rescue abort recoverable.
    last_was_provider_error = False
    # Same skip as the translate loop: a size a gateway timeout already refused
    # is split without being sent (D-688).
    _ceiling = _learned_ceiling(model)
    known_too_big = _ceiling is not None and len(remaining) > _ceiling
    for attempt in range(0 if known_too_big else _MAX_RETRIES + 1):
        is_retry = attempt > 0
        if is_retry:
            logger.warning(
                "Polish batch retry %d/%d (ids %d-%d, %d block(s) still missing)",
                attempt, _MAX_RETRIES, first_id, last_id, len(remaining),
            )
        try:
            result = await _request_polish(
                remaining, target_language, intensity, model,
                glossary, custom_instructions, is_retry,
                source_context=source_context,
                critic_feedback=critic_feedback,
                temperature=temperature,
            )
        except GatewayTimeoutError as exc:
            # Mirror of the translate loop: split, never resend unchanged, and
            # share what was learned — it is the same gateway's window. Unlike
            # translate there is no pause at a single block: polish has no
            # recoverable-outage path, and a block it cannot polish keeps its
            # translated draft, which is a valid chapter.
            last_was_provider_error = False
            ceiling = _learn_gateway_batch_ceiling(model, len(remaining))
            logger.warning(
                "Polish batch %d-%d (%d blocks): the gateway timed out waiting "
                "for the reply — splitting, at most %d blocks per request from "
                "here on: %s",
                first_id, last_id, len(remaining), ceiling, exc,
            )
            break
        except _PROVIDER_ERRORS as exc:
            last_was_provider_error = True
            logger.warning(
                "Polish LLM call failed (attempt %d): %s: %s",
                attempt + 1, type(exc).__name__, exc,
            )
            # Same as the translate loop above, for the same reason: a refusal
            # the inner ladder would not wait for is not worth re-sending.
            if _is_permanent_account_error(exc):
                break

            # And the same custom-endpoint stop as the translate loop (D-688).
            if is_custom_model(model):
                break
            continue

        # A response came back this attempt (no provider error).
        last_was_provider_error = False
        remaining_ids = {int(b["id"]) for b in remaining}
        if _validate(result, remaining_ids):
            accepted.update({int(t["id"]): t for t in result})
            return [accepted[i] for i in sorted(accepted)]

        # H10: keep the individually-valid blocks, retry only the rest.
        partial = _extract_valid_partial(result, remaining_ids)
        if partial:
            accepted.update(partial)
            remaining = [b for b in remaining
                         if int(b["id"]) not in accepted]
        got_count = len(result) if isinstance(result, list) else 0
        logger.warning(
            "Polish validation failed (attempt %d, ids %d-%d): got %d "
            "block(s), %d accepted so far, %d still missing",
            attempt + 1, first_id, last_id, got_count,
            len(accepted), len(remaining),
        )
        if not remaining:
            return [accepted[i] for i in sorted(accepted)]

    if len(remaining) <= 1:
        return [accepted[i] for i in sorted(accepted)] or None

    if last_was_provider_error:
        # T5 (mirror): outage, not bad content — don't fan out doomed calls.
        logger.warning(
            "Polish batch %d-%d: %d block(s) failed all retries on provider "
            "errors — not splitting (provider outage)",
            first_id, last_id, len(remaining),
        )
        return [accepted[i] for i in sorted(accepted)] or None

    mid = len(remaining) // 2
    left, right = remaining[:mid], remaining[mid:]
    logger.warning(
        "Polish batch %d-%d: %d block(s) %s — splitting %d+%d",
        first_id, last_id, len(remaining),
        "is above the size a gateway timeout allowed" if known_too_big
        else "failed all retries",
        len(left), len(right),
    )
    # Same calibration counter as _translate_batch — polish exercises
    # the same split-after-retries fallback and the cost-prediction
    # band has to cover both pipelines. Not for a split made without sending.
    from app.usage_aggregator import record_split_fallback
    if not known_too_big:
        record_split_fallback()
    left_result = await _polish_batch(
        left, target_language, intensity, model, glossary, custom_instructions,
        source_context=source_context,
        critic_feedback=critic_feedback,
        temperature=temperature,
    )
    right_result = await _polish_batch(
        right, target_language, intensity, model, glossary, custom_instructions,
        source_context=source_context,
        critic_feedback=critic_feedback,
        temperature=temperature,
    )
    combined: list[dict] = [accepted[i] for i in sorted(accepted)]
    if left_result:
        combined.extend(left_result)
    if right_result:
        combined.extend(right_result)
    return combined or None


_POLISH_FALLBACK_SYSTEM = """\
You are a literary editor polishing one paragraph of an already-translated
text in {target_language}. Refine fluency without changing meaning, names,
numbers, or HTML structure. Return ONLY the polished inner HTML — no JSON,
no markdown fences, no commentary. {intensity_text}
"""


async def _polish_single_block(
    html: str,
    target_language: str,
    intensity: str,
    model: str,
    glossary: dict | None,
    source_context: str | None = None,
) -> str | None:
    """Last-resort per-block call that bypasses the JSON wrapping.

    source_context, when given, is appended so rescue calls aren't poorer
    than the batch calls — without it, a rescued block could drift toward
    something the batched (source-aware) calls would never produce.
    """
    from app.polish_prompts import INTENSITY_INSTRUCTIONS
    intensity_text = INTENSITY_INSTRUCTIONS.get(
        intensity.lower(), INTENSITY_INSTRUCTIONS["standard"]
    )
    system = _POLISH_FALLBACK_SYSTEM.format(
        target_language=target_language, intensity_text=intensity_text,
    )
    # Append the freeze list so the rescue call still respects glossary.
    if glossary:
        from app.polish_prompts import _format_glossary_freeze_list
        system = system + "\n\nFROZEN TERMINOLOGY:\n" + _format_glossary_freeze_list(glossary)
    # Block-split: stable prefix (rules + glossary, identical across every
    # rescue call in a chapter) cached, source-text suffix uncached. Same
    # rationale as build_polish_system_prompt — see _build_system_message
    # tuple-form docstring.
    # Defensive: callers window the context via _window_rescue_context;
    # an oversized context reaching this point is a bug at the call site.
    if source_context and len(source_context) > _MAX_RESCUE_CONTEXT_CHARS * 2:
        logger.warning(
            "_polish_single_block: oversized source_context (%d chars) — "
            "caller should window via _window_rescue_context; truncating",
            len(source_context),
        )
        source_context = (source_context[:_MAX_RESCUE_CONTEXT_CHARS]
                          + "\n…[truncated for rescue]")
    system_message: "str | tuple[str, str]"
    if source_context and source_context.strip():
        dynamic = (
            f"\n\nSOURCE TEXT (English original — for reference only, do not "
            f"translate from it):\n{source_context.strip()}"
        )
        # Pad the stable prefix only — dynamic doesn't go through cache.
        padded_stable = _pad_system_prompt_for_cache(system, model)
        # padded_stable is str here (we passed str); _pad_system_prompt_for_cache
        # only returns tuple when given tuple.
        assert isinstance(padded_stable, str)
        system_message = (padded_stable, dynamic)
        print(
            f"[SystemPrompt] split chars={len(padded_stable)}+{len(dynamic)} "
            f"est_tokens={(len(padded_stable)+len(dynamic))//4} "
            f"model={model} (polish-rescue)"
        )
    else:
        system = _pad_system_prompt_for_cache(system, model)
        assert isinstance(system, str)
        system_message = system
        print(
            f"[SystemPrompt] chars={len(system)} "
            f"est_tokens={len(system)//4} model={model} (polish-rescue)"
        )
    try:
        response = await _acompletion_with_backoff(
            _caller="_polish_single_block",
            model=model,
            messages=[
                _build_system_message(system_message, model),
                {"role": "user", "content": html},
            ],
            max_tokens=_single_block_max_tokens(model),
            temperature=1.0,
            **_translate_thinking_kwargs(model),
        )
    except _PROVIDER_ERRORS as exc:
        logger.warning("Polish fallback single-block call raised: %s", exc)
        return None
    if _response_truncated(response, "_polish_single_block"):
        return None

    raw = response.choices[0].message.content or ""
    text = _strip_code_fences(raw.strip())
    if not text:
        return None
    return _fix_loose_ampersands(text)


def _expand_flagged_block_ids(
    flagged: set[int], translatable_ids: list[int]
) -> set[int]:
    """Expand flagged block IDs with ±2 context neighbours.

    For each flagged ID present in translatable_ids, takes a window of
    [idx-2, idx+3) (up to 5 blocks centred on the flagged block), capped
    at list boundaries. Flagged IDs absent from translatable_ids are
    silently ignored. Returns the union of all windows as a set.
    """
    if not flagged or not translatable_ids:
        return set()
    tset = set(translatable_ids)
    expanded: set[int] = set()
    for bid in flagged:
        if bid not in tset:
            continue
        idx = translatable_ids.index(bid)
        for j in range(max(0, idx - 2), min(len(translatable_ids), idx + 3)):
            expanded.add(translatable_ids[j])
    return expanded


async def polish_chapter_blocks(
    xhtml_bytes: bytes,
    target_language: str,
    intensity: str,
    model: str,
    glossary: dict | None,
    custom_instructions: str = "",
    source_xhtml_bytes: bytes | None = None,
    critic_feedback: str | None = None,
    temperature: float = 1.0,
    critic_issues: "list[CriticIssue] | None" = None,
    max_blocks_per_batch: int | None = None,
) -> "tuple[str, list[PolishBlockChange]]":
    """Polish one chapter block-by-block, preserving inline HTML.
    Returns (polished_xhtml, changes) where changes is a list of
    PolishBlockChange recording before/after HTML for each modified block.
    Always returns the original XHTML (with empty changes) on total failure;
    never raises. Per-block resilience: a block whose polish is malformed
    keeps the draft text.

    When `critic_issues` is provided and contains spans, only the flagged
    blocks (± 2 context blocks) are sent to the LLM — reducing token cost
    and over-editing risk on chapters with localised issues.

    `critic_feedback`, when given, is a chapter-level steering hint from
    the critic-pass (per-chapter, free-form text rendered by
    app.critic.render_critic_feedback). Threaded into _polish_batch's
    LLM call via build_polish_system_prompt's dynamic suffix; cache
    semantics are preserved (stable prefix unchanged). The per-block
    rescue path (_polish_single_block) intentionally does NOT receive
    critic_feedback — chapter-level feedback has weak signal value when
    processing a single isolated paragraph.
    """
    try:
        original = xhtml_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as e:
        logger.warning(
            "polish_chapter_blocks: chapter has non-UTF-8 bytes; falling back to replace mode: %s",
            e,
        )
        original = xhtml_bytes.decode("utf-8", errors="replace")
    source_context = (
        _extract_chapter_text_for_context(source_xhtml_bytes)
        if source_xhtml_bytes else None
    )

    root = _parse_xhtml(xhtml_bytes)
    if root is None:
        logger.warning("Could not parse XHTML for polish — keeping original")
        return original, []

    # Stash MathML before block selection — same rationale as in
    # translate_chapter. Polish reads chapters from disk where translate
    # has already restored math verbatim; re-sending it to the LLM here
    # would put it back at risk of being mangled.
    math_stash = _stash_mathml(root)
    if math_stash:
        logger.info(
            "polish_chapter_blocks: stashed %d MathML subtree(s) for pass-through",
            len(math_stash),
        )

    paragraphs = _find_paragraphs(root)
    if not paragraphs:
        logger.info("No <p> blocks found — keeping original")
        return original, []

    blocks_payload = [
        {"id": i, "html": _inner_html(p)} for i, p in enumerate(paragraphs)
    ]
    total = len(blocks_payload)

    translatable_blocks = [
        b for b in blocks_payload if _has_translatable_text(b["html"])
    ]
    skipped_structural = total - len(translatable_blocks)
    if skipped_structural:
        logger.info(
            "Polish: skipping %d structural-only block(s) — not sent to LLM",
            skipped_structural,
        )
    if not translatable_blocks:
        return original, []

    # Block-level targeting: if critic_issues provided, restrict to flagged
    # blocks ± 2 context neighbours. sent_ids=None means full-chapter mode.
    sent_ids: set[int] | None = None
    if critic_issues:
        flagged = issues_to_block_ids(critic_issues, blocks_payload)
        if flagged:
            translatable_id_list = [b["id"] for b in translatable_blocks]
            expanded = _expand_flagged_block_ids(flagged, translatable_id_list)
            if expanded:
                translatable_blocks = [b for b in translatable_blocks if b["id"] in expanded]
                sent_ids = expanded
                logger.info(
                    "Polish targeted: %d flagged block(s) → %d blocks sent (±2 context)",
                    len(flagged), len(translatable_blocks),
                )
            else:
                logger.info(
                    "Polish targeted: no spans matched blocks — falling back to full-chapter polish",
                )
        else:
            logger.info(
                "Polish targeted: critic_issues had no usable spans — full-chapter polish",
            )

    _polish_batch_size = max_blocks_per_batch if max_blocks_per_batch else _MAX_BLOCKS_PER_BATCH
    if len(translatable_blocks) > _polish_batch_size:
        n_batches = (len(translatable_blocks) + _polish_batch_size - 1) // _polish_batch_size
        logger.info(
            "Polishing %d blocks — splitting into %d batches of up to %d",
            len(translatable_blocks), n_batches, _polish_batch_size,
        )

    async def _run_batches(size: int) -> list[dict]:
        out: list[dict] = []
        for batch_start in range(0, len(translatable_blocks), size):
            batch = translatable_blocks[batch_start : batch_start + size]
            result = await _polish_batch(
                batch, target_language, intensity, model, glossary,
                custom_instructions,
                source_context=source_context,
                critic_feedback=critic_feedback,
                temperature=temperature,
            )
            if result:
                out.extend(result)
        return out

    polished = await _run_batches(_polish_batch_size)

    # Renumbered-response guard — the same helper the batch finalizer calls, so
    # the two paths cannot answer this question differently. Realtime is exposed
    # to the identical failure: `_validate` compares id SETS, which a
    # renumbering preserves (see the helper's docstring and D-240 on mirrors).
    realign = realign_polished_blocks(
        blocks_payload, polished, chapter="realtime",
    )
    _log_polish_drift_evidence(
        "realtime", _polish_batch_size, blocks_payload, polished, realign,
    )
    if realign.realigned:
        # Adaptive retry, realtime half. Here a re-run is a handful of calls in
        # the same job, so the chapter gets a second pass at half the block cap
        # instead of merely a repaired first one. Zero of 1 804 polish requests
        # below 50 blocks drifted, against 12 of 414 at 50+ — but no cap inside
        # [10, 61] is distinguishable from another on the evidence, so the size
        # is halved on demand rather than pinned globally
        # (docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md §7.1). One retry only: two
        # renumbered responses in a row is a model that cannot do this chapter,
        # and the repair path already handles it.
        retry_size = max(8, _polish_batch_size // 2)
        if retry_size < _polish_batch_size:
            logger.warning(
                "Polish: response renumbered at %d blocks per request — "
                "re-polishing this chapter at %d",
                _polish_batch_size, retry_size,
            )
            retry_blocks = await _run_batches(retry_size)
            retry = realign_polished_blocks(
                blocks_payload, retry_blocks, chapter="realtime-retry",
            )
            _log_polish_drift_evidence(
                "realtime-retry", retry_size, blocks_payload, retry_blocks,
                retry,
            )
            if not retry.realigned:
                logger.info(
                    "Polish: the halved request came back aligned — using it",
                )
                realign = retry
            else:
                logger.warning(
                    "Polish: the halved request renumbered too — keeping the "
                    "repaired first response",
                )
    polished = realign.blocks
    if realign.realigned:
        from app.usage_aggregator import record_polish_realign
        record_polish_realign(
            remapped=realign.remapped, rescued=len(realign.dropped),
        )

    got_ids = {int(t["id"]) for t in polished}
    expected_ids = {b["id"] for b in translatable_blocks}
    missing_ids = sorted(expected_ids - got_ids)
    if missing_ids:
        preview = (
            missing_ids if len(missing_ids) <= 20
            else f"{missing_ids[:10]}... ({len(missing_ids)} total)"
        )
        logger.warning(
            "Polish: %d/%d blocks polished; %d missing: %s",
            len(polished), len(translatable_blocks), len(missing_ids), preview,
        )

    root_copy = deepcopy(root)
    paragraphs_copy = _find_paragraphs(root_copy)
    by_id = {i: p for i, p in enumerate(paragraphs_copy)}

    skipped: list[int] = []
    hallucinated: list[int] = []
    emptied: list[int] = []
    corrupted_spans: list[int] = []
    lost_links: list[int] = []
    processed_ids: set[int] = set()
    changes: list[PolishBlockChange] = []
    for t in polished:
        block_id = int(t["id"])
        html = _normalize_quotes(t["html"])
        elem = by_id[block_id]
        original_block_html = blocks_payload[block_id]["html"]
        if (
            _has_translatable_text(original_block_html)
            and not _has_translatable_text(html)
        ):
            emptied.append(block_id)
            continue
        if _looks_like_hallucination(original_block_html, html):
            hallucinated.append(block_id)
            continue
        if _has_corrupted_spans(original_block_html, html):
            corrupted_spans.append(block_id)
            continue
        if _lost_link_text(original_block_html, html):
            lost_links.append(block_id)
            continue
        html = restore_missing_anchors(original_block_html, html)
        if _set_inner_html(elem, html, block_id=block_id):
            processed_ids.add(block_id)
            if html != original_block_html:
                changes.append(PolishBlockChange(block_id, original_block_html, html))
            continue
        fixed = _fix_loose_ampersands(html)
        if fixed != html and _set_inner_html(elem, fixed, block_id=block_id):
            processed_ids.add(block_id)
            if fixed != original_block_html:
                changes.append(PolishBlockChange(block_id, original_block_html, fixed))
            continue
        if _set_inner_html_recover(elem, html, block_id=block_id):
            processed_ids.add(block_id)
            if html != original_block_html:
                changes.append(PolishBlockChange(block_id, original_block_html, html))
            continue
        skipped.append(block_id)
    for label, ids in (("malformed HTML", skipped), ("hallucination", hallucinated),
                        ("empty/structural-only", emptied),
                        ("corrupted span tags", corrupted_spans),
                        ("dropped link text", lost_links)):
        if ids:
            logger.warning(
                "Polish: %d block(s) kept original (%s): %s", len(ids), label, ids,
            )

    # Rescue anything the apply loop didn't write. We track processed_ids
    # explicitly rather than checking inner_html != original because the
    # polish prompt instructs the model to RETURN UNCHANGED any block that
    # is already natural — html-equality would misread that as a failure
    # and fire ~$0.012 of per-block API calls for every well-handled
    # paragraph (observed: 19/19, 42/42, 45/45 chapters at $2+ wasted).
    rescue_candidates = [
        (block_id, p) for block_id, p in enumerate(paragraphs_copy)
        if block_id not in processed_ids
        # Targeted mode: blocks outside sent_ids were never sent — don't rescue.
        and (sent_ids is None or block_id in sent_ids)
        and _has_translatable_text(blocks_payload[block_id]["html"])
    ]
    rescue_attempts = len(rescue_candidates)
    rescue_succeeded = 0

    async def _rescue_polish_block(block_id: int, p) -> None:
        nonlocal rescue_succeeded
        original_html = blocks_payload[block_id]["html"]
        polished_html = await _polish_single_block(
            original_html, target_language, intensity, model, glossary,
            source_context=_window_rescue_context(
                source_context, block_id, len(paragraphs_copy)),
        )
        if polished_html is None:
            return
        polished_html = _normalize_quotes(polished_html)
        if not _has_translatable_text(polished_html):
            return
        if _looks_like_hallucination(original_html, polished_html):
            return
        if _lost_link_text(original_html, polished_html):
            # The isolated re-polish dropped the marker too. Keeping the draft
            # is the right answer: unpolished prose with its footnote number is
            # better than polished prose without it.
            return
        polished_html = restore_missing_anchors(original_html, polished_html)
        if _set_inner_html(p, polished_html, block_id=block_id):
            rescue_succeeded += 1
            if polished_html != original_html:
                changes.append(PolishBlockChange(block_id, original_html, polished_html))
            return
        fixed = _fix_loose_ampersands(polished_html)
        if fixed != polished_html and _set_inner_html(p, fixed, block_id=block_id):
            rescue_succeeded += 1
            if fixed != original_html:
                changes.append(PolishBlockChange(block_id, original_html, fixed))
            return
        if _set_inner_html_recover(p, polished_html, block_id=block_id):
            rescue_succeeded += 1
            if polished_html != original_html:
                changes.append(PolishBlockChange(block_id, original_html, polished_html))

    if rescue_candidates:
        # Bounded concurrency (H9) — same pattern as translate_chapter's
        # phase-2 rescue; each task touches only its own paragraph element.
        _rescue_sem = asyncio.Semaphore(_RESCUE_CONCURRENCY)

        async def _bounded_polish_rescue(block_id: int, p) -> None:
            async with _rescue_sem:
                await _rescue_polish_block(block_id, p)

        await _gather_rescue(
            (_bounded_polish_rescue(bid, p) for bid, p in rescue_candidates),
            what="polish rescue",
        )
    if rescue_attempts:
        logger.warning(
            "Polish rescue: %d/%d blocks rescued via per-block calls",
            rescue_succeeded, rescue_attempts,
        )

    # Restore MathML before serialisation — same as translate_chapter.
    if math_stash:
        _restore_mathml(root_copy, math_stash)

    # Repair stray Cyrillic homoglyphs (see translate_chapter); no-op for
    # Cyrillic-script targets.
    _repaired = repair_mixed_script_in_tree(root_copy, target_language)
    if _repaired:
        logger.info("Mixed-script repair (polish): fixed %d text node(s)", _repaired)

    # Declare language/direction on root <html> — same as translate_chapter.
    # Polish usually inherits it from the translated input, but set it here too
    # so polish output is correct even when the input lacked it.
    _apply_output_language(root_copy, target_language)

    try:
        polished_xhtml = etree.tostring(
            root_copy, encoding="unicode", method="xml", pretty_print=False,
        )
    except Exception as exc:
        logger.warning("Polish serialization failed (%s) — keeping original", exc)
        return original, []
    return polished_xhtml, changes


# ── TOC translation ────────────────────────────────────────────────────────


_TOC_SYSTEM_TEMPLATE = """\
You are a professional translator specialising in book titles and chapter headings.
Translate each table-of-contents entry from English to {target_language}.

Receive a JSON object:
  {{"blocks": [{{"id": <int>, "html": "<plain-text title>"}}]}}

Return ONLY a JSON object:
  {{"translations": [{{"id": <int>, "html": "<translated plain-text title>"}}]}}

Rules:
- The "html" field contains PLAIN TEXT — no HTML tags. Keep it plain text.
- Translate faithfully; do not paraphrase, expand, or add words.
- Preserve proper nouns, person names, and place names as appropriate.
- Keep numbers and roman numerals unchanged.
- If an entry is already in {target_language}, return it unchanged.
- Every input id must appear exactly once in output.{glossary_section}
"""


def _build_toc_system_prompt(target_language: str, glossary: dict | None) -> str:
    """System prompt for TOC-entry translation.

    Shorter than the body system prompt — TOC titles are plain-text
    strings (no HTML, no markup), so the "html" field in the payload
    convention is repurposed as a plain-text carrier.
    """
    glossary_block = ""
    if glossary:
        names = ", ".join(glossary.get("names", [])[:40])
        term_lines = []
        for t in glossary.get("terms", [])[:30]:
            line = f"  {t.get('term', '')}"
            if t.get("suggested_translation"):
                line += f" → {t['suggested_translation']}"
            term_lines.append(line)
        parts = []
        if names:
            # Was "Names (do not translate)", which contradicted both the body
            # prompt and the polish prompt — a chapter title kept its English
            # name while the body localized it. Same rule everywhere now, plus
            # the TOC-specific point that the two must agree.
            parts.append(
                f"{_NAMES_INSTRUCTION}, matching how the book body renders "
                f"them: {names}"
            )
        if term_lines:
            parts.append("Terms:\n" + "\n".join(term_lines))
        if parts:
            glossary_block = "\n\n# GLOSSARY\n" + "\n".join(parts)
    return _TOC_SYSTEM_TEMPLATE.format(
        target_language=target_language,
        glossary_section=glossary_block,
    )


def _collect_toc_items(toc_list: list) -> list:
    """Every TOC entry with a non-empty title — the objects themselves, because
    the callers write the translated title straight back into them.

    Every owned entry reaches the written navigation, so a title is the only
    filter left. That used to be two filters: a bare `Section` — one not paired
    with children in a tuple — reached the file in no form, so counting it
    overstated what a run produced and sent a title to be translated that was
    then discarded (D-620). `prune_toc_to_href` produced exactly that shape
    until D-623 converted it, and the owned type cannot express it at all, so
    the `reaches_navigation` check that stood here is gone with it.

    The converse still holds and is still worth knowing: an UNTITLED leaf
    writes a navPoint with an empty `<text>`, so it reaches navigation while
    having nothing to translate. This function returns nothing for it, which
    is why "what the writer emits" and "what this collects" are not two names
    for one number (D-621).
    """
    items: list = []
    for entry in toc_list:
        if entry.title:
            items.append(entry)
        if isinstance(entry, TocHeading):
            items.extend(_collect_toc_items(entry.children))
    return items


def _load_toc_cache(cache_path, target_language: str) -> dict[str, str]:
    """Read the persisted {source_title: translated_title} map, or {}.

    Returns {} when the file is absent, malformed, or was written for a
    different target language — all of which just mean "pay for the pass".
    """
    if cache_path is None:
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    if (data.get("target_language") or "") != target_language:
        return {}
    titles = data.get("titles")
    return (
        {k: v for k, v in titles.items() if isinstance(v, str) and v.strip()}
        if isinstance(titles, dict) else {}
    )


def _save_toc_cache(cache_path, target_language: str, titles: dict[str, str]) -> None:
    if cache_path is None or not titles:
        return
    try:
        from app.storage import write_text_atomic

        write_text_atomic(
            cache_path,
            json.dumps(
                {"target_language": target_language, "titles": titles},
                ensure_ascii=False, indent=2,
            ),
        )
    except Exception as exc:  # noqa: BLE001 — a cache write must never sink a run
        logger.warning("TOC cache write failed: %s", exc)


async def translate_book_toc(
    book,
    target_language: str,
    model: str,
    glossary: dict | None = None,
    *,
    cache_path=None,
) -> None:
    """Translate book.toc titles in-place using the same LLM infrastructure.

    Recursively walks the toc tree (Link entries and nested Section entries),
    collects all non-empty titles, sends the ones not already known as a
    single LLM batch, and writes back to the same positions. hrefs are never
    modified.

    `cache_path` (BookPaths.toc_titles) persists what this pass produced, so
    the same titles are paid for once per book rather than once per rebuild.
    Only the *uncached* titles are sent, which also makes a book whose TOC
    grew — a re-split, a series merge — pay for the delta rather than the
    whole tree. Pass None to disable (callers with no book directory).

    On LLM failure, logs a warning and preserves original titles so that
    body-translation output is never blocked by a TOC-pass error.
    """
    _fix_toc_titles_from_nav(book)
    toc_items = _collect_toc_items(book.toc)
    if not toc_items:
        logger.info("TOC translation: no entries found, skipping")
        return

    cached = _load_toc_cache(cache_path, target_language)
    pending = [
        (i, obj) for i, obj in enumerate(toc_items)
        if (obj.title or "").strip() not in cached
    ]

    if not pending:
        applied = 0
        for obj in toc_items:
            new_title = cached.get((obj.title or "").strip(), "").strip()
            if new_title:
                obj.title = new_title
                applied += 1
        logger.info(
            "TOC translation: %d/%d titles served from cache, no LLM call",
            applied, len(toc_items),
        )
        return

    logger.info(
        "Translating %d TOC entries (%d already cached)",
        len(pending), len(toc_items) - len(pending),
    )
    # `.strip()`, and the same spelling the cache key uses two lines above.
    # They disagreed: the key was stripped and the payload was not, so 356
    # titles across 17 books [measured, 1 003 books] were sent to the model
    # wrapped in the source markup's indentation — paid for, and answered with
    # that indentation echoed back. Stripping here and nowhere else is
    # deliberate: `pending`, `fresh` and the write-back all key on
    # `obj.title.strip()` already, so no cache written under the old behaviour
    # is invalidated and no user pays twice. The prompt-cache prefix is not
    # touched either — this is the user message, and `cache_control` lives only
    # on the system message (`_build_system_message`). (D-638)
    blocks_payload = [{"id": i, "html": (obj.title or "").strip()}
                      for i, obj in pending]
    system_text = _build_toc_system_prompt(target_language, glossary)

    try:
        result = await _post_blocks_to_llm(
            blocks_payload, system_text, model, caller="toc"
        )
    except Exception as exc:
        logger.warning(
            "TOC translation failed with exception (%s) — keeping original titles", exc
        )
        result = None

    if result is None:
        if not cached:
            logger.warning(
                "TOC translation returned no parseable result — keeping original titles"
            )
            return
        # Partial cache still beats nothing: apply what we know and leave the
        # rest in the source language, exactly as a failed full pass would.
        result = []

    # The model can return a malformed entry (missing id/html, a JSON number
    # for a numeric title, null) — _post_blocks_to_llm does not shape-validate
    # the TOC path the way _validate does for body blocks. Coerce id like the
    # translate path and keep only str html; a bad entry degrades to "keep
    # original title" instead of crashing the write-back (which would block
    # epub_safe_write at every caller — the docstring's contract).
    translated: dict[int, str] = {}
    for r in result:
        if not isinstance(r, dict) or not isinstance(r.get("html"), str):
            continue
        try:
            rid = int(r["id"])
        except (KeyError, TypeError, ValueError):
            continue
        translated[rid] = r["html"]

    # Merge fresh answers into the cache BEFORE writing back, keyed by the
    # source title. The write-back mutates obj.title in place, so the key has
    # to be read first or the second run would cache translated→translated.
    fresh = {
        (obj.title or "").strip(): translated[i].strip()
        for i, obj in pending
        if translated.get(i, "").strip()
    }
    if fresh:
        _save_toc_cache(cache_path, target_language, {**cached, **fresh})

    lookup = {**cached, **fresh}
    applied = 0
    for obj in toc_items:
        new_title = lookup.get((obj.title or "").strip(), "").strip()
        if new_title:
            obj.title = new_title
            applied += 1
    logger.info(
        "TOC translation: applied %d/%d titles (%d new, %d cached)",
        applied, len(toc_items), len(fresh), len(cached),
    )
