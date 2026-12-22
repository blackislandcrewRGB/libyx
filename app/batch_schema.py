"""Batch requests that come back as validated JSON.

The third batch family. `batch_providers.submit_batch_job` builds a translation
prompt internally and `_submit_*_polish_batch` builds a polish one; neither can
carry an arbitrary schema-constrained request, which is what every pass in the
glossary chain is. Rather than grow a third set of prompt-shaped submitters,
this one takes the prompt as data and knows only about the schema plumbing.

ANTHROPIC, OPENAI AND GOOGLE

Anthropic was first because it is the default chain (Haiku 4.5 for extraction,
Opus 4.8 for voice), and one provider proven end to end beat four written from
the docs — a judgement the two corrections below repaid.

OpenAI was second because it takes a model PER REQUEST and reports per-request
completion counts, which is what turns "waiting" into "6 of 12 slices back" on
the term pass.

Google was third, and the reason it took three tries is worth keeping: it was
excluded on the grounds that Gemini takes one model per JOB, so extraction and
voice "could never share a batch". True about Gemini, and irrelevant to the
chain — `_submit_stage` sends one STAGE per job and every request in a stage
carries the same model, so a per-job provider only has to refuse a mixed list.
Gemini exposes no per-request counts, so its term pass shows a spinner instead
of a fraction; the poller has always tolerated that (`batch_progress` returns
None for Google).

Mistral was fourth and last, and it is the SIMPLEST of the four — no schema
translation (unlike Anthropic), no field ambiguity (unlike Google), a per-job
model it already obeys, and per-request counts it already reports. It was out
only because nothing had been measured against its queue. It has now been. See
the Mistral block below and docs/MISTRAL_GLOSSARY_BATCH_INVESTIGATION.md.

WHAT IS DELIBERATELY *NOT* SENT

No `temperature`. The realtime `_call_json_schema` sets none, and the translate
batch's own temperature handling belongs to translation rather than extraction.

Thinking is NOT in that category, and this header used to say it was. Realtime
sends thinking parameters for exactly two families — every gemini-3 model and
claude-sonnet-5 — so "we send none because realtime sends none" was true of
OpenAI, true of most Anthropic models, and quietly wrong for the rest. See
`_extraction_thinking`, which is now the single owner every arm asks.

HOW A SCHEMA BECOMES AN ANTHROPIC REQUEST

The realtime path sends `response_format={"type": "json_schema", ...}` and lets
litellm translate. Anthropic has no such field: litellm turns it into a
single-tool call with `tool_choice` forcing that tool, and the model's answer
arrives as the tool's `input`. This module does the same translation by hand,
against the SAME schema dict the realtime path passes — `model_json_schema()`
output, unmodified — because the point of batching is that it is the same
request in a different queue.

`cache_control` is the one field that IS decided differently from realtime, and
deliberately: it is a billing field, not a sampling one, so it cannot change the
answer. Realtime wraps every system prompt in a cached block because a book run
makes several calls behind the same prompt; a batch of one has nothing to
amortise the write against, and an Anthropic write costs 2x input. So it is set
per batch, on prompts more than one request shares — which is nothing today and
the whole term pass tomorrow. See `_shared_system_prompts`.

VERIFIED AGAINST THE LIVE API (2026-08-07, batch
`msgbatch_01ExampleHaikuPass1b`). One Pass 1b request on Haiku 4.5 over a
1 200-character sample: submitted, completed in 2.06 min, fetched and parsed
into a valid StyleAnalysis. Two things the run settled that no fake client
could: Anthropic accepts pydantic's nested `$defs`/`$ref` schema as a tool
`input_schema` unchanged, and the input side is byte-identical to realtime —
2 139 prompt tokens in both arms, on the same sample and prompt.

And one thing it CORRECTED. The model answered in FOUR tool_use blocks, one per
top-level field, so reading "the tool call" as the first block returned a voice
profile and discarded the character voices, style examples and cultural notes —
paid for and thrown away. See `_tool_input`.

A second correction arrived later, from a live *Bone Music* chain: Pass 1a's
answer came back wrapped in a single key called `parameter` — litellm's own
argument name for the tool this module deliberately mirrors — and every
`FastGlossary` field has a default (D-316), so validating the WRAPPER returned
four empty lists and PASSED. 42 names, 40 forms, 12 terms and 12 idioms billed
and discarded without an error. Peeled by `glossary.validate_batch_payload` now,
for every stage rather than only that one.

THE OPENAI ARM, VERIFIED AGAINST THE LIVE API (2026-08-07). One Pass 1a-shaped request on
gpt-4.1-mini over a ~1.2k-character sample: submitted, completed in 84 s,
1 succeeded / 0 failed, 705 prompt + 274 completion tokens, fetched and parsed
into a valid FastGlossary (6 names, 6 terms, 1 idiom).

Three things the run settled that no fake client could:

  * OpenAI accepts pydantic's nested `$defs`/`$ref` schema in a batch body under
    `strict: False` — not merely at create time, which validates little, but
    through processing: the request SUCCEEDED rather than erroring.
  * The answer arrives as a JSON string in `message.content`, as assumed.
  * All four top-level keys came back at the top level. There was **no
    envelope** — the `parameter` wrapper is an artefact of the tool indirection
    litellm uses for Anthropic and does not arise here. The unwrap in
    `glossary.validate_batch_payload` still runs over this arm, harmlessly, and
    is worth keeping: it is the same guard for a shape nobody predicted once
    already.

One thing it did NOT settle: whether per-request counts move incrementally on a
fan-out. A single request cannot show that. `poll_glossary_batches` logs each
change, so the first real term pass answers it.

THE GEMINI ARM, VERIFIED AGAINST THE LIVE API (2026-08-08, three batch jobs and
four realtime calls on gemini-3.1-flash-lite, $0.0078 in total). It is the only
arm whose central decision was made BY the live run rather than confirmed by it:
the queue ignores `response_json_schema`, which is the field every written
source points at. See the block comment above `_gemini_thinking_config`, and
docs/GEMINI_GLOSSARY_BATCH_INVESTIGATION.md §6 for the arms.

What the run settled beyond that: prompt tokens 846 in batch against 845-846 in
realtime on the same sample, so the "same request in another queue" claim holds
here too; one part per answer over six answers, so nothing like Anthropic's
four-block split; no envelope key; `StyleAnalysis` — the largest schema in the
chain — validates with all four top-level fields populated.

THE MISTRAL ARM, VERIFIED AGAINST THE LIVE API (2026-08-08, two batch jobs and
one realtime call on mistral-small-latest, well under a cent in total). Job
`d7a69728-35da-45aa-90fb-0978e29f3c99` carried FOUR arms of the same Pass 1a
prompt and sample so no arm could blame the hour — 4 succeeded / 0 failed in
169 s:

    A  response_format json_schema  -> keys "names"/"terms"/... , validates
    B  response_format json_object  -> keys "NAMES"/"TERMS"/"IDIOMATIC_PHRASES"
    C  no response_format (CONTROL) -> the same prompt headings, AND fenced
    D  A with max_tokens=48         -> finish_reason "length"

A differs from C, which is what makes A an answer rather than a hope; the
Gemini block above is what happens when it does not. And B is worth reading
twice: `json_object` is not a fallback for A, it IS the failure mode — the
model answers the prompt's section headings, every `FastGlossary` field has a
default (D-316), and the result validates into four empty lists.

Job `c47b2d71-4859-4a00-b7e2-2025b3c8063d` put `StyleAnalysis` — the chain's
largest and most nested schema, the one Claude splits across four tool_use
blocks — through the same queue: one answer, no envelope, all four top-level
fields populated, `StyleAnalysis.model_validate` accepts it.

Realtime control on the identical prompt and sample: **915 prompt tokens in
both arms**, same top-level keys, unfenced in both. Same request, other queue.

Two things the run settled that no reading of the docs could:

  * Only the CONTROL arm came back inside ``` fences. `_extract_mistral_message`
    strips them on the translate path and says Mistral "occasionally" fences —
    that is a `json_object`-era observation, and under a schema it did not
    happen. `_mistral_text` strips anyway: the call is a no-op on unfenced text
    and the alternative is filing a paid, valid answer in the *refused* bucket,
    which means "re-sending will not help".
  * `prompt_tokens_details.cached_tokens` is REPORTED on a schema batch, and it
    was **0 on all four requests** although all four sent the identical
    915-token prompt. Mistral's auto-cache did not fire at glossary prompt
    sizes; the translate path's observed caches run 5 168-7 680 tokens. See
    `_mistral_usage` for what this arm does with the number and what it
    deliberately leaves to `pricing._with_estimated_mistral_batch_cache`.
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from app.anthropic_schema import output_format, refuses_forced_tool
from app.batch_providers import (
    _anthropic_batches_api,
    _anthropic_client,
    _iter_preserving_partial,
    _strip_litellm_prefix,
)

logger = logging.getLogger(__name__)


class SchemaBatchUnsupported(RuntimeError):
    """This provider has no schema-batch integration yet.

    Its own type rather than ValueError so a caller can offer the user the one
    thing that always works — running the pass in realtime — instead of
    surfacing an error that reads like a bug.
    """


@dataclass(frozen=True)
class SchemaRequest:
    """One schema-constrained request inside a batch.

    `model` sits on the REQUEST, not on the submit call, because that is the
    shape the chain needs and because two of the four providers allow it:
    Anthropic and OpenAI take a model per request, Mistral and Gemini take one
    per job.

    A per-job provider is NOT a reason to exclude one, and reading it as one is
    the mistake this docstring used to make. The chain never puts two models in
    one batch: `_submit_stage` sends one STAGE at a time and `_STAGE_MODEL_KEY`
    gives every stage exactly one of the row's two models, so a per-job
    submitter only has to REFUSE a mixed list — which is a guard, not a
    limitation. `_submit_gemini_schema` raises on one.
    """

    custom_id: str
    model: str
    system_prompt: str
    user_content: str
    schema: dict
    schema_name: str
    max_tokens: int
    # Whether this request is an EXTRACTION step (cap the model's thinking) or
    # a judgement one (leave the provider's default alone). The same switch
    # realtime's `_call_json_schema` takes, defaulted the same way and set by
    # the same builders — `build_style_batch_request` passes False, everything
    # else inherits True.
    #
    # It has to live on the request rather than be inferred by a submitter,
    # because only the builder knows which kind of question it is asking. See
    # `_extraction_thinking` for what each provider does with it — and note
    # that "nothing" is the right answer for OpenAI and for most Anthropic
    # models, which is why this field looked unnecessary until Gemini.
    cap_thinking: bool = True


@dataclass
class SchemaFetchResult:
    """What came back, split by what went wrong.

    Four buckets rather than "results and errors" because the caller's response
    differs for each: a *failed* request can be re-sent, a *truncated* one needs
    a bigger cap or a smaller input, a *refused* one (the model answered in prose
    instead of calling the tool) is a prompt problem, and a *missing* one never
    arrived at all. Collapsing them would leave the collector guessing.
    """

    payload_by_custom_id: dict[str, Any] = field(default_factory=dict)
    failed_custom_ids: list[str] = field(default_factory=list)
    truncated_custom_ids: list[str] = field(default_factory=list)
    refused_custom_ids: list[str] = field(default_factory=list)
    usage_records: list[dict] = field(default_factory=list)

    @property
    def ok_count(self) -> int:
        return len(self.payload_by_custom_id)

    @property
    def problem_count(self) -> int:
        return (len(self.failed_custom_ids) + len(self.truncated_custom_ids)
                + len(self.refused_custom_ids))


# ── Thinking, shared by every arm ────────────────────────────────────────────


def _extraction_thinking(req: SchemaRequest) -> dict:
    """What realtime would send this request as thinking parameters.

    ONE owner, asked by every arm, and the header of this module used to be
    wrong for want of it. "No temperature and no thinking, because realtime
    sends neither" is true of OpenAI and of most Anthropic models, and it is
    FALSE in two places that both cost money:

      * every gemini-3 model — `reasoning_effort="none"`, which D-278 measured
        at 16-18x fewer output tokens than the default on gemini-3.6-flash
        (816 -> 51) and 3-6x fewer than `low`;
      * claude-sonnet-5 — `thinking={"type": "disabled"}`, the ~12x blowup
        D-…'s `_ANTHROPIC_THINKS_BY_DEFAULT` exists to prevent.

    So the Anthropic arm has been sampling differently from realtime for any
    user whose extraction model is Sonnet 5, quietly, since it shipped. Found
    while building the Gemini arm, and fixed here rather than there because a
    second copy of this question is how the two would drift again.

    `_extraction_thinking_kwargs` is realtime's own owner and is asked directly
    rather than mirrored — the arms translate its answer into their provider's
    shape, they do not re-derive which models need it.

    Returns {} for a request that must not be capped (`cap_thinking=False`,
    which is Pass 1b: a judgement task, deliberately left at the provider's
    default — see `_call_json_schema`).
    """
    if not req.cap_thinking:
        return {}
    from app.translator import _extraction_thinking_kwargs

    return _extraction_thinking_kwargs(req.model)


# ── Anthropic ────────────────────────────────────────────────────────────────

# The tool name litellm uses when it translates `response_format=json_schema`
# for Anthropic, mirrored from `litellm.constants.RESPONSE_FORMAT_TOOL_NAME`
# rather than imported, so this module does not pull litellm in to build a dict.
# `test_the_tool_name_matches_what_litellm_sends` pins the two together.
#
# It has to be litellm's name and not the schema's, and finding that out is why
# this module exists as a translation rather than an invention: the tool name is
# part of what the model reads. A batch answering a tool called "StyleAnalysis"
# while realtime answered one called "json_tool_call" is a prompt difference,
# and prompt differences are exactly what "the same request in another queue"
# promises there are none of.
_RESPONSE_FORMAT_TOOL_NAME = "json_tool_call"


def _anthropic_params(req: SchemaRequest, *, cache_system: bool) -> dict:
    """The `params` block for one Anthropic batch request.

    Its own function so the test that pins "no temperature, no thinking, and
    litellm's tool shape" reads the exact dict that goes on the wire rather than
    a reconstruction of it.

    `cache_system` is required rather than defaulted. A default would be a
    silent policy this function has no business holding — the decision needs
    the whole batch to make (see `_shared_system_prompts`), and an unused
    default is also a line no test can meaningfully cover.
    """
    # litellm starts from {"type": "object"} and updates with the caller's
    # schema; copied rather than paraphrased, because a schema that omits `type`
    # would otherwise reach Anthropic without one and be rejected.
    input_schema = {"type": "object", **req.schema}
    # Sonnet 5 defaults adaptive thinking ON and realtime turns it off for
    # extraction; every other Anthropic model gets {} here and the request is
    # byte-identical to what it was before this line existed. See
    # `_extraction_thinking`.
    thinking = _extraction_thinking(req)
    system: Any = req.system_prompt
    if cache_system:
        system = [{
            "type": "text",
            "text": req.system_prompt,
            # ttl 1h, matching every other Anthropic cache_control in the repo:
            # the batch API spreads requests over a window that routinely
            # outlives the 5-minute default, which is what made the translate
            # batch re-cache ~18 times over 34 calls before D-… fixed it.
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }]
    base = {
        "model": _strip_litellm_prefix(req.model),
        "max_tokens": req.max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": req.user_content}],
    }
    if refuses_forced_tool(req.model):
        # Same swap as realtime (`_acompletion_with_backoff`), and merged for
        # the same reason: 5.6 carries its effort level in this field.
        return {**base, **thinking, "output_config": {
            **thinking.get("output_config", {}),
            "format": output_format(req.schema),
        }}
    return {
        **base,
        # The json_schema → tool translation, in litellm's exact shape: its
        # name, and no `description` field (litellm sends none, so neither do
        # we — a description is instruction text the realtime call never
        # carries).
        "tools": [{
            "name": _RESPONSE_FORMAT_TOOL_NAME,
            "input_schema": input_schema,
        }],
        # What makes the schema an answer rather than an option. litellm sets
        # this too, and only when thinking is off — which is the state every
        # caller here is in: `_extraction_thinking` either returns {} or
        # disables thinking outright, never enables it.
        "tool_choice": {"type": "tool", "name": _RESPONSE_FORMAT_TOOL_NAME},
        # Spread LAST and usually empty, so the dict above is unchanged for
        # every model but Sonnet 5.
        **thinking,
    }


def _shared_system_prompts(requests: list[SchemaRequest]) -> set[str]:
    """System prompts that more than one request in this batch sends.

    The whole cache decision, and it is a decision rather than a copy of what
    realtime does. The realtime path wraps EVERY system prompt in a cached block
    (`_build_system_message`), which is right there: a book run makes several
    `_call_json_schema` calls behind the same prompt — the strict attempt, its
    self-correction, the permissive fallback — so the write is amortised.

    A batch of one has nothing to amortise it against, and an Anthropic cache
    write costs 2x input at 1h TTL. Copying realtime blindly would therefore
    make a single-request batch strictly MORE expensive, for a field that cannot
    change the answer — it is billing, not sampling, which is why diverging here
    is safe in a way that diverging on the prompt or the schema would not be.

    Reuse within the batch is the honest condition, and it generalises: the term
    pass is up to twelve requests behind one identical system prompt, which is
    exactly where the write pays for itself.
    """
    seen: set[str] = set()
    shared: set[str] = set()
    for r in requests:
        if r.system_prompt in seen:
            shared.add(r.system_prompt)
        seen.add(r.system_prompt)
    return shared


def _submit_anthropic_schema(requests: list[SchemaRequest], api_key: str) -> str:
    client = _anthropic_client(api_key)
    batches_api = _anthropic_batches_api(client)
    shared = _shared_system_prompts(requests)
    payload = [
        {
            "custom_id": r.custom_id,
            "params": _anthropic_params(
                r, cache_system=r.system_prompt in shared),
        }
        for r in requests
    ]
    batch = batches_api.create(requests=payload)
    logger.info(
        "Anthropic schema batch submitted: id=%s requests=%d models=%s "
        "cached_prompts=%d",
        batch.id, len(payload), sorted({r.model for r in requests}),
        len(shared),
    )
    return batch.id


def _fetch_anthropic_schema(provider_batch_id: str,
                            api_key: str) -> SchemaFetchResult:
    client = _anthropic_client(api_key)
    batches_api = _anthropic_batches_api(client)
    out = SchemaFetchResult()

    for result in _iter_preserving_partial(
        batches_api.results(provider_batch_id),
        label="Anthropic schema", batch_id=provider_batch_id,
    ):
        cid = getattr(result, "custom_id", None)
        if cid is None:
            continue

        # succeeded | errored | canceled | expired. Only the first carries a
        # message; the rest are the provider declining to answer this request.
        if getattr(result.result, "type", None) != "succeeded":
            out.failed_custom_ids.append(cid)
            logger.debug(
                "Anthropic schema result not succeeded: custom_id=%s type=%s",
                cid, getattr(result.result, "type", None),
            )
            continue

        msg = getattr(result.result, "message", None)
        if msg is None:
            out.failed_custom_ids.append(cid)
            continue

        # Usage first, and unconditionally: the tokens were spent whatever the
        # content turned out to be, and a truncated or refused answer that
        # quietly reported no cost would under-state the bill on exactly the
        # requests the user is most likely to re-run.
        usage = getattr(msg, "usage", None)
        if usage is not None:
            record: dict[str, Any] = {
                "custom_id": cid,
                "model": getattr(msg, "model", "") or "",
                "usage": {
                    "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                    "output_tokens": getattr(usage, "output_tokens", 0) or 0,
                },
            }
            for src, dst in (("cache_read_input_tokens", "cache_read_input_tokens"),
                             ("cache_creation_input_tokens",
                              "cache_creation_input_tokens")):
                val = getattr(usage, src, None)
                if val is not None:
                    record["usage"][dst] = int(val)
            out.usage_records.append(record)

        # A cap hit mid-object leaves the tool input incomplete, and pydantic
        # would reject it with a confusing "field required" rather than the true
        # cause. Recorded before the payload is even looked at, so the collector
        # can re-send with more room instead of chasing a schema error.
        if (getattr(msg, "stop_reason", None) or "") == "max_tokens":
            logger.warning(
                "Anthropic schema batch truncated: custom_id=%s "
                "(raise max_tokens or shorten the input)", cid,
            )
            out.truncated_custom_ids.append(cid)
            continue

        # A 200 whose answer broke the schema; resending can succeed, so it is a
        # failure and not a refusal.
        if getattr(msg, "stop_reason", None) == "schema_enforcement_failed":
            logger.warning("Anthropic schema batch: custom_id=%s broke the "
                           "schema", cid)
            out.failed_custom_ids.append(cid)
            continue

        payload = _tool_input(msg)
        if payload is None:
            payload = _json_text(msg)
        if payload is None:
            # The model answered without calling the forced tool. Its own
            # bucket: this is a prompt or schema problem, and re-sending the
            # identical request would reproduce it.
            logger.warning(
                "Anthropic schema batch: custom_id=%s answered without using "
                "the tool — no structured payload", cid,
            )
            out.refused_custom_ids.append(cid)
            continue

        out.payload_by_custom_id[cid] = payload

    if out.problem_count:
        logger.info(
            "Anthropic schema batch %s: %d ok, %d failed, %d truncated, "
            "%d refused",
            provider_batch_id, out.ok_count, len(out.failed_custom_ids),
            len(out.truncated_custom_ids), len(out.refused_custom_ids),
        )
    return out


def _json_text(msg) -> "dict | None":
    """The answer to an `output_config.format` request: JSON as plain text."""
    text = "".join(
        b.text for b in (getattr(msg, "content", None) or [])
        if getattr(b, "type", None) == "text" and isinstance(getattr(b, "text", None), str))
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _tool_input(msg) -> "dict | None":
    """The forced tool's answer, merged across every `tool_use` block.

    MEASURED, not assumed. The first live Pass 1b batch came back as FOUR
    tool_use blocks, one per top-level field:

        {"voice_profile": {...}}
        {"character_voices": [...]}
        {"style_examples": [...]}
        {"cultural_notes": [...]}

    Taking the first block — which is what this did, and what "find the tool
    call" naturally reads as — returned a StyleAnalysis with a voice profile and
    nothing else: no character voices, no style examples, no cultural notes.
    That is most of what Pass 1b exists to produce, thrown away after being paid
    for (1 549 output tokens billed, 940 characters' worth kept).

    It is not a quirk of one run either: splitting a large schema across several
    tool calls is ordinary Claude behaviour, and the term pass — whose answer is
    a long list — is the stage most likely to do it.

    Scanning rather than indexing content[0] still matters for the same reason
    as before: a text block may precede the tool calls, and indexing would read
    an ordinary answer as a refusal.
    """
    merged: dict = {}
    found = False
    for block in (getattr(msg, "content", None) or []):
        if getattr(block, "type", None) != "tool_use":
            continue
        data = getattr(block, "input", None)
        if not isinstance(data, dict):
            continue
        found = True
        for key, value in data.items():
            if key not in merged:
                merged[key] = value
                continue
            # A repeated key. Two lists are two halves of one answer, so they
            # join; anything else is the model contradicting itself, where the
            # first block is its primary answer and the collision is worth
            # seeing in the log rather than silently resolving.
            if isinstance(merged[key], list) and isinstance(value, list):
                merged[key].extend(value)
            else:
                logger.warning(
                    "Anthropic tool_use blocks disagree on %r — keeping the "
                    "first (%s vs %s)", key,
                    type(merged[key]).__name__, type(value).__name__,
                )
    return merged if found else None


# ── OpenAI ───────────────────────────────────────────────────────────────────
#
# SIMPLER THAN ANTHROPIC, AND THAT IS THE WHOLE STORY.
#
# Anthropic has no schema field, so the arm above translates the schema into a
# forced tool call by hand and reads the answer out of `tool_use` blocks. Both
# of that arm's real defects came from that indirection: an answer split across
# four blocks, and an answer wrapped in a key called `parameter`.
#
# OpenAI takes the schema directly. The body below carries the SAME
# `response_format` dict the realtime path sends — `strict: False` included,
# which is what lets pydantic's `$defs`/`$ref` schema through unchanged — so
# there is no translation to get wrong. The answer is a JSON string in
# `message.content`.
#
# WHAT MUST NOT BE COPIED FROM THE TRANSLATE SUBMITTER
#
# `_submit_openai` sets `reasoning_effort`, and copying it here would be the one
# mistake this module exists to avoid. `_extraction_thinking_kwargs` returns {}
# for every OpenAI model, so the realtime extraction call sends no reasoning
# parameter at all — adding one would make the batch and realtime answers come
# from different sampling. Same reasoning as the missing `temperature`.


def _openai_body(req: SchemaRequest) -> dict:
    """One JSONL body, as the realtime call would have been sent.

    Its own function so the test that pins "same request, different queue" reads
    the exact dict that goes on the wire.
    """
    from app.batch_providers import _openai_uses_max_completion_tokens

    body: dict[str, Any] = {
        "model": _strip_litellm_prefix(req.model),
        "messages": [
            {"role": "system", "content": req.system_prompt},
            {"role": "user", "content": req.user_content},
        ],
        # Byte-for-byte what `_call_json_schema` passes. `strict: False` is
        # load-bearing: OpenAI's strict mode demands `additionalProperties:
        # false` and every property required, which `model_json_schema()` does
        # not produce — under strict the same schema would be rejected outright.
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": req.schema_name,
                "schema": req.schema,
                "strict": False,
            },
        },
    }
    # GPT-5.x and the o-series reject `max_tokens` with a 400 (D-086); GPT-4.1
    # rejects `max_completion_tokens`. One helper, already the single owner of
    # this question for the translate batch.
    if _openai_uses_max_completion_tokens(req.model):
        body["max_completion_tokens"] = req.max_tokens
    else:
        body["max_tokens"] = req.max_tokens
    return body


def _submit_openai_schema(requests: list[SchemaRequest], api_key: str) -> str:
    from app.batch_providers import _openai_client

    client = _openai_client(api_key)
    jsonl = "\n".join(
        json.dumps({
            "custom_id": r.custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": _openai_body(r),
        }, ensure_ascii=False)
        for r in requests
    )
    buf = io.BytesIO(jsonl.encode("utf-8"))
    buf.name = "libyx_schema_batch.jsonl"

    upload = client.files.create(file=buf, purpose="batch")
    batch = client.batches.create(
        input_file_id=upload.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    logger.info(
        "OpenAI schema batch submitted: id=%s requests=%d models=%s",
        batch.id, len(requests), sorted({r.model for r in requests}),
    )
    return batch.id


def _fetch_openai_schema(provider_batch_id: str,
                         api_key: str) -> SchemaFetchResult:
    """Download and parse the batch's output NDJSON into the four buckets.

    The buckets are the same questions as Anthropic's, answered by different
    fields: a non-200 line or the error file is *failed*, `finish_reason ==
    "length"` is *truncated*, and content that is not JSON — or an explicit
    `refusal` — is *refused*.

    `refusal` has no Anthropic counterpart. Structured outputs let the model
    decline in a dedicated field rather than by answering in prose, and it must
    not read as a parse failure: re-sending the identical request would
    reproduce it, which is what the refused bucket means.
    """
    from app.batch_providers import _openai_client

    client = _openai_client(api_key)
    batch = client.batches.retrieve(provider_batch_id)
    out = SchemaFetchResult()

    def _absorb(file_id: str, *, is_error_file: bool) -> None:
        try:
            raw = client.files.content(file_id).content
        except Exception as exc:  # noqa: BLE001 — preserve whatever else parsed
            logger.warning(
                "OpenAI schema batch %s: could not download %s file %s: %s",
                provider_batch_id,
                "error" if is_error_file else "output", file_id, exc,
            )
            return
        for line_bytes in raw.splitlines():
            line = (line_bytes.decode("utf-8", errors="replace")
                    if isinstance(line_bytes, (bytes, bytearray))
                    else str(line_bytes)).strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(
                    "OpenAI schema batch %s: undecodable output line (%r)",
                    provider_batch_id, line[:200])
                continue
            cid = obj.get("custom_id")
            if not cid:
                continue

            if is_error_file:
                err = obj.get("error") or {}
                if not err:
                    err = ((obj.get("response") or {}).get("body") or {}
                           ).get("error") or {}
                logger.warning(
                    "OpenAI schema batch failure: custom_id=%s code=%s msg=%s",
                    cid, err.get("code"), err.get("message"))
                out.failed_custom_ids.append(cid)
                continue

            response = obj.get("response") or {}
            if response.get("status_code") != 200:
                logger.warning(
                    "OpenAI schema batch non-200: custom_id=%s status=%s",
                    cid, response.get("status_code"))
                out.failed_custom_ids.append(cid)
                continue
            body = response.get("body") or {}

            # Usage first and unconditionally — the tokens were spent whatever
            # the content turned out to be, and a truncated or refused answer
            # reporting no cost would under-state the bill on exactly the
            # requests the user is most likely to re-run. Same order and same
            # reason as the Anthropic arm.
            usage = body.get("usage") or {}
            if usage:
                record: dict[str, Any] = {
                    "custom_id": cid,
                    "model": body.get("model") or "",
                    "usage": {
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(
                            usage.get("completion_tokens") or 0),
                    },
                }
                cached = (usage.get("prompt_tokens_details") or {}).get(
                    "cached_tokens")
                if cached:
                    record["usage"]["cached_tokens"] = int(cached)
                out.usage_records.append(record)

            choices = body.get("choices") or []
            if not choices:
                out.failed_custom_ids.append(cid)
                continue
            choice = choices[0]
            message = choice.get("message") or {}

            if (choice.get("finish_reason") or "") == "length":
                logger.warning(
                    "OpenAI schema batch truncated: custom_id=%s "
                    "(raise max_tokens or shorten the input)", cid)
                out.truncated_custom_ids.append(cid)
                continue

            if message.get("refusal"):
                logger.warning(
                    "OpenAI schema batch refusal: custom_id=%s — %s",
                    cid, str(message["refusal"])[:200])
                out.refused_custom_ids.append(cid)
                continue

            content = message.get("content")
            if not content or not str(content).strip():
                out.refused_custom_ids.append(cid)
                continue
            try:
                out.payload_by_custom_id[cid] = json.loads(content)
            except json.JSONDecodeError:
                # Answered, but not in JSON. A prompt/schema problem rather
                # than a transport one, so re-sending would reproduce it.
                logger.warning(
                    "OpenAI schema batch: custom_id=%s answered with non-JSON "
                    "content (%r)", cid, str(content)[:200])
                out.refused_custom_ids.append(cid)

    if getattr(batch, "output_file_id", None):
        _absorb(batch.output_file_id, is_error_file=False)
    if getattr(batch, "error_file_id", None):
        _absorb(batch.error_file_id, is_error_file=True)

    if out.problem_count:
        logger.info(
            "OpenAI schema batch %s: %d ok, %d failed, %d truncated, "
            "%d refused",
            provider_batch_id, out.ok_count, len(out.failed_custom_ids),
            len(out.truncated_custom_ids), len(out.refused_custom_ids),
        )
    return out


# ── Google Gemini ────────────────────────────────────────────────────────────
#
# THE ONE LINE THAT MATTERS IS `response_schema`, AND EVERY WRITTEN SOURCE SAYS
# OTHERWISE.
#
# google-genai exposes two schema fields. `response_json_schema` is the modern
# one: its own docstring lists `$defs` and `$ref` as supported, litellm selects
# it for every gemini-2.0+ model, and 103 provenance entries in the library
# prove it works. In REALTIME. Gemini's BATCH queue silently ignores it.
#
# Measured 2026-08-08, three requests in ONE job so no arm can blame the hour
# (docs/GEMINI_GLOSSARY_BATCH_INVESTIGATION.md §6):
#
#   response_json_schema  ->  keys "NAMES"/"TERMS"/"IDIOMATIC_PHRASES"
#   response_schema       ->  keys "names"/"terms"/... , validates
#   no schema at all      ->  keys "NAMES"/"TERMS"/"IDIOMATIC_PHRASES"
#
# The first and the third are indistinguishable: the model answers the PROMPT's
# section headings instead of the schema's field names. And the failure is not
# loud — every `FastGlossary` field has a default (D-316), so an answer whose
# keys are all wrong-cased validates into four empty lists. That is D-325 F1's
# silent collapse, arrived at from a new direction.
#
# So: `response_schema`, with the same dict `SchemaRequest` already carries
# (verified on `FastGlossary` and on `StyleAnalysis`, the largest and most
# nested schema in the chain — `$defs`/`$ref` are no obstacle on this field
# either). `test_gemini_sends_response_schema_not_response_json_schema` is what
# stops the next reader from "modernising" it, because doing so raises nothing.


def _gemini_thinking_config(req: SchemaRequest):
    """`ThinkingConfig` for one request, or None to leave the default alone.

    A hand-written mirror of what litellm does with the `reasoning_effort` that
    `_extraction_thinking` reports, for the same reason
    `_RESPONSE_FORMAT_TOOL_NAME` is a mirror rather than an import: reaching
    into a pinned dependency's private mapper would break on a bump, and the
    repo's answer to that is to copy the value and pin the copy with a test.
    `test_the_gemini_thinking_config_matches_what_litellm_sends` drives
    litellm's own mapper and compares.

    NOT `batch_providers._gemini_thinking_config`, which is the same words for
    a different question: that one is the TRANSLATE path's answer and hardcodes
    `thinking_level="low"` for all of gemini-3 (D-166/D-241). On extraction,
    D-278 measured `low` at 3-6x the output tokens of `none` on the two models
    it matters for. Reusing it would have been the most natural mistake here.
    """
    from google.genai import types as genai_types

    from app.translator import gemini_caps
    caps = gemini_caps(req.model)
    if caps is not None:
        # D-727: the floor level, the same thing realtime extraction sends.
        return genai_types.ThinkingConfig(thinking_level=caps.floor)

    effort = _extraction_thinking(req).get("reasoning_effort")
    if effort is None:
        return None

    m = _strip_litellm_prefix(req.model).lower()
    if "gemini-3" in m:
        # gemini-3 takes a LEVEL, not a budget, and cannot fully disable
        # thinking — "minimal" is the floor on flash, "low" on everything else.
        # A numeric `thinking_budget=0` here is the D-241 crash: 400
        # INVALID_ARGUMENT on gemini-3.5-flash-lite and gemini-3.6-flash, per
        # request, surfacing only at finalize.
        #
        # Only "none" ever reaches here — that is what
        # `_extraction_thinking_kwargs` returns for the whole gemini-3 fleet —
        # so there is deliberately no branch for the other efforts. A
        # `level = effort` shortcut would look more general and be WRONG:
        # litellm maps "medium" to "high" on models that are neither
        # gemini-3.1-pro nor flash. If realtime ever sends something else, the
        # pin test goes red and the mapping gets written then, against a real
        # case rather than a guessed one.
        #
        # D-684 added the one exception: gemini-3.8-flash rejects MINIMAL, so
        # realtime asks it for "low" instead — and "low" maps to low on every
        # gemini-3 id, which the pin test above checks against litellm.
        level = "low" if effort == "low" else ("minimal" if "flash" in m else "low")
        return genai_types.ThinkingConfig(
            thinking_level=level, include_thoughts=False)

    # gemini-2.5 and older take the numeric budget. No 2.5 model is in the
    # picker (D-236), so this is a path for a model id that reaches us from
    # somewhere else rather than a supported configuration.
    budget = 0 if effort == "none" else 1024
    return genai_types.ThinkingConfig(
        thinking_budget=budget, include_thoughts=False)


def _gemini_config(req: SchemaRequest):
    """The `GenerateContentConfig` for one request.

    Its own function so the test that pins "response_schema, not
    response_json_schema" reads the exact object that goes on the wire.
    """
    from google.genai import types as genai_types

    return genai_types.GenerateContentConfig(
        system_instruction=req.system_prompt,
        max_output_tokens=req.max_tokens,
        # Required whenever a schema is set; without it the schema is ignored
        # and the model answers in prose.
        response_mime_type="application/json",
        # See the block comment above. Do not "upgrade" this to
        # response_json_schema — it is the right field in realtime and the
        # wrong one here, and the wrong one fails silently.
        response_schema=req.schema,
        thinking_config=_gemini_thinking_config(req),
    )


def _is_free_tier_refusal(exc: Exception) -> bool:
    """True for the 400 a free Gemini key gets from the Batch API.

    Google's Batch API is Tier 1+. A free key fails at CREATE with a bare
    "400 FAILED_PRECONDITION. Precondition check failed." — no mention of
    tiers, quotas or batching (measured with a real free key, see
    docs/GEMINI_FREE_TIER_CACHE_INVESTIGATION.md §13). Left unclassified it
    reaches the user as that string, on a run the badge quoted at half price.
    """
    text = str(exc)
    return "FAILED_PRECONDITION" in text or "Precondition check failed" in text


def _submit_gemini_schema(requests: list[SchemaRequest], api_key: str) -> str:
    from google.genai import types as genai_types

    from app.batch_providers import _gemini_client

    # One model per JOB is Gemini's rule, and the chain already obeys it — every
    # request in a stage carries `_stage_model(meta, <that stage>)`. Asserting it
    # rather than reading `requests[0].model` is the difference between a caller
    # that breaks the invariant getting an error and getting a batch silently
    # billed against the wrong model. The translate path has paid for that
    # distinction once already (D-323: the term pass on the voice model, ~20x).
    models = sorted({_strip_litellm_prefix(r.model) for r in requests})
    if len(models) > 1:
        raise SchemaBatchUnsupported(
            f"Gemini runs one model per batch job, and this batch names "
            f"{len(models)}: {', '.join(models)}. Each glossary stage uses a "
            f"single model, so this is a caller error rather than a Gemini "
            f"limitation."
        )
    model = models[0]

    client = _gemini_client(api_key)
    src = [
        genai_types.InlinedRequest(
            contents=r.user_content,
            # Gemini has no `custom_id`; `metadata` is the round-trip channel,
            # and "chapter_key" is the key `_fetch_gemini` already reads on the
            # translate path. Kept identical so one convention covers both.
            metadata={"chapter_key": r.custom_id},
            config=_gemini_config(r),
        )
        for r in requests
    ]

    try:
        job = client.batches.create(
            model=model, src=src,
            config=genai_types.CreateBatchJobConfig(
                display_name="libyx-glossary-batch"),
        )
    except Exception as exc:
        if _is_free_tier_refusal(exc):
            raise SchemaBatchUnsupported(
                "Google's Batch API needs a paid Gemini key (Tier 1 or "
                "above) — a free key is refused before the job starts. This "
                "glossary runs in real time instead, at the usual price."
            ) from exc
        raise

    logger.info(
        "Gemini schema batch submitted: id=%s requests=%d model=%s",
        job.name, len(src), model,
    )
    return job.name


def _fetch_gemini_schema(provider_batch_id: str,
                         api_key: str) -> SchemaFetchResult:
    """Parse a finished Gemini batch into the same four buckets.

    The bucket questions are the other arms'; only the signals differ. The
    dividing line is "would re-sending this identical request help?" — a
    transport-level error is *failed*, a cap hit is *truncated*, and a safety
    block or a non-JSON answer is *refused*, because those reproduce.
    """
    from app.batch_providers import _gemini_client

    client = _gemini_client(api_key)
    job = client.batches.get(name=provider_batch_id)
    out = SchemaFetchResult()

    inlined = (job.dest.inlined_responses or []) if job.dest else []
    for r in inlined:
        cid = (r.metadata or {}).get("chapter_key")
        if not cid:
            continue

        if getattr(r, "error", None):
            logger.warning("Gemini schema batch failure: custom_id=%s error=%s",
                           cid, r.error)
            out.failed_custom_ids.append(cid)
            continue

        resp = getattr(r, "response", None)

        # Usage first and unconditionally, for the third time in this module and
        # the same reason: the tokens were spent whatever the content turned out
        # to be, and a refused answer reporting no cost under-states the bill on
        # exactly the request the user is most likely to re-run.
        um = getattr(resp, "usage_metadata", None) if resp is not None else None
        if um is not None:
            prompt_total = getattr(um, "prompt_token_count", None) or 0
            cached = min(getattr(um, "cached_content_token_count", None) or 0,
                         prompt_total)
            out.usage_records.append({
                "custom_id": cid,
                "model": getattr(resp, "model_version", "") or "",
                "usage": {
                    # Gemini bills thinking at the output rate, so thoughts join
                    # completion rather than hiding — same split `_fetch_gemini`
                    # uses on the translate path.
                    "prompt_tokens": prompt_total - cached,
                    "completion_tokens": (
                        (getattr(um, "candidates_token_count", None) or 0)
                        + (getattr(um, "thoughts_token_count", None) or 0)),
                    "cache_read_input_tokens": cached,
                },
            })

        candidates = getattr(resp, "candidates", None) or []
        if not candidates:
            # Billed, but the provider declined to answer at all — a
            # prompt-level safety block. Re-sending reproduces it.
            logger.warning(
                "Gemini schema batch: custom_id=%s came back with no "
                "candidates", cid)
            out.refused_custom_ids.append(cid)
            continue
        cand = candidates[0]

        fr = getattr(cand, "finish_reason", None)
        finish = (getattr(fr, "name", None)
                  or (str(fr) if fr is not None else ""))
        # CONTINUATION is Argon's word for the cap at its 32 768 ceiling (D-727).
        if "MAX_TOKENS" in finish.upper() or "CONTINUATION" in finish.upper():
            # A cap hit mid-object leaves the JSON unclosed, and json.loads
            # would report it as a syntax error rather than the true cause.
            logger.warning(
                "Gemini schema batch truncated: custom_id=%s "
                "(raise max_tokens or shorten the input)", cid)
            out.truncated_custom_ids.append(cid)
            continue

        parts = getattr(getattr(cand, "content", None), "parts", None) or []
        # `thought is True`, not truthiness and not `is False`: google-genai
        # types `Part.thought` as Optional[bool] defaulting to None, so an
        # ordinary text part carries None and an `is False` test would filter
        # nothing. `thought_signature` is NOT usable as the marker — it rides
        # on ordinary parts too, so filtering on it would discard the answer.
        # Same rule and same reasoning as `_fetch_gemini`.
        text = "".join(p.text for p in parts
                       if getattr(p, "text", None)
                       and getattr(p, "thought", None) is not True)
        if not text.strip():
            logger.warning(
                "Gemini schema batch: custom_id=%s returned no usable text "
                "(finish_reason=%s)", cid, finish or "?")
            out.refused_custom_ids.append(cid)
            continue

        try:
            out.payload_by_custom_id[cid] = json.loads(text)
        except json.JSONDecodeError:
            logger.warning(
                "Gemini schema batch: custom_id=%s answered with non-JSON "
                "content (%r)", cid, text[:200])
            out.refused_custom_ids.append(cid)

    if out.problem_count:
        logger.info(
            "Gemini schema batch %s: %d ok, %d failed, %d truncated, "
            "%d refused",
            provider_batch_id, out.ok_count, len(out.failed_custom_ids),
            len(out.truncated_custom_ids), len(out.refused_custom_ids),
        )
    return out


# ── Mistral ──────────────────────────────────────────────────────────────────
#
# THE SIMPLEST ARM, AND THE ONE WITH THE LEAST ROOM TO GO WRONG.
#
# litellm passes `response_format` through UNCHANGED for every Mistral model —
# `MistralConfig.map_openai_params` does exactly `optional_params[
# "response_format"] = value` — and `_build_system_message` collapses to a plain
# string for anything that is not Anthropic or Gemini. So the realtime request
# for a Mistral model is already the OpenAI arm's body, and the batch body is
# that same dict in a JSONL line. There is no translation to get wrong, which is
# where both of the Anthropic arm's real defects came from.
#
# WHAT DIFFERS FROM THE OPENAI ARM, AND WHY EACH IS NOT A COPY
#
#   * The model is on the JOB, not on the request (`batch.jobs.create(model=)`),
#     so a mixed list is refused — the same guard as Gemini, same reasoning.
#   * `files.upload` takes a dict, not a file object, and the download comes back
#     as lines rather than bytes.
#   * There is no `refusal` field. Structured outputs let OpenAI decline in a
#     dedicated field; Mistral has no counterpart, so *refused* here means
#     "answered, but not in JSON".
#   * `max_tokens` always, never `max_completion_tokens`. Reaching for
#     `_openai_uses_max_completion_tokens` would return the right answer today
#     for the wrong reason — it is an OpenAI question about o-series and GPT-5.x.
#   * The answer may be fenced (see `_mistral_text`).
#   * Cached tokens are nested and their SEMANTICS DIFFER (see `_mistral_usage`).


def _mistral_body(req: SchemaRequest) -> dict:
    """One JSONL body, as the realtime call would have been sent.

    Its own function for the same reason `_openai_body` is: the test that pins
    "same request, different queue" should read the exact dict that goes on the
    wire. Measured — 915 prompt tokens in this shape and in realtime, on the
    same prompt and sample.

    No temperature and no thinking, and here that is not merely inherited from
    the module header: `_extraction_thinking` returns {} for every Mistral model
    in the picker, because `_extraction_thinking_kwargs` has no Mistral branch.
    It is asked anyway rather than skipped — litellm gives `magistral` models
    `reasoning_effort`, and if one ever enters the picker this arm must follow
    realtime rather than quietly stop.
    """
    thinking = _extraction_thinking(req)
    return {
        "model": _strip_litellm_prefix(req.model),
        "messages": [
            {"role": "system", "content": req.system_prompt},
            {"role": "user", "content": req.user_content},
        ],
        # Byte-for-byte what `_call_json_schema` passes, and litellm forwards it
        # to Mistral untouched. `strict: False` is as load-bearing as on OpenAI:
        # `model_json_schema()` emits neither `additionalProperties: false` nor
        # an all-required property list.
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": req.schema_name,
                "schema": req.schema,
                "strict": False,
            },
        },
        "max_tokens": req.max_tokens,
        # Spread LAST and empty for every model the picker offers.
        **thinking,
    }


def _submit_mistral_schema(requests: list[SchemaRequest], api_key: str) -> str:
    from app.batch_providers import _mistral_client

    # One model per JOB is Mistral's rule as much as Gemini's — `jobs.create`
    # takes `model=`, not the JSONL line. Asserted rather than read off
    # requests[0] for the reason D-323 paid for once: a caller that breaks the
    # invariant should get an error, not a batch billed against the wrong model.
    models = sorted({_strip_litellm_prefix(r.model) for r in requests})
    if len(models) > 1:
        raise SchemaBatchUnsupported(
            f"Mistral runs one model per batch job, and this batch names "
            f"{len(models)}: {', '.join(models)}. Each glossary stage uses a "
            f"single model, so this is a caller error rather than a Mistral "
            f"limitation."
        )
    model = models[0]

    client = _mistral_client(api_key)
    jsonl = "\n".join(
        json.dumps({"custom_id": r.custom_id, "body": _mistral_body(r)},
                   ensure_ascii=False)
        for r in requests
    )
    # The dict form, which is what mistralai >=1.0 wants and what
    # `_submit_mistral` has been sending on the translate path since D-117.
    # The older file-object fallbacks that function carries are deliberately not
    # repeated: they exist for SDKs this repo no longer pins, and an untested
    # fallback is a branch that fails the first time it is needed.
    upload = client.files.upload(
        file={"file_name": "libyx_schema_batch.jsonl",
              "content": jsonl.encode("utf-8")},
        purpose="batch",
    )
    input_file_id = getattr(upload, "id", None) or upload["id"]
    job = client.batch.jobs.create(
        input_files=[input_file_id],
        endpoint="/v1/chat/completions",
        model=model,
        # Values must be strings — the SDK rejects ints. Same constraint
        # `_submit_mistral` documents.
        metadata={"job_type": "libyx_glossary_batch",
                  "request_count": str(len(requests))},
    )
    logger.info(
        "Mistral schema batch submitted: id=%s requests=%d model=%s",
        job.id, len(requests), model,
    )
    return job.id


def _mistral_text(content) -> str:
    """The answer's text, with a markdown fence removed if there is one.

    `_strip_code_fences` is a no-op on unfenced text, and that is why this is
    unconditional. The probe measured fences on the CONTROL arm only — no
    `response_format`, prompt-heading keys, ``` wrapper — and not on any of the
    three schema-constrained arms. So the fence is a `json_object`-era habit
    that a schema appears to suppress.

    "Appears to" is the whole reason the call stays. If a fenced answer ever
    does arrive, `json.loads` fails and the request lands in *refused*, the
    bucket whose meaning is "re-sending this will not help" — so a paid, valid,
    complete glossary would be thrown away as a prompt defect. The asymmetry is
    total: the guard costs a string scan, and its absence costs the answer.
    """
    from app.translator import _strip_code_fences

    if not isinstance(content, str):
        return ""
    return _strip_code_fences(content)


def _mistral_usage(cid: str, body: dict) -> "dict | None":
    """One usage record, or None when the response carried no usage at all.

    THE CACHED-TOKEN FIELD IS THE ONLY SUBTLE LINE IN THIS ARM, AND IT WAS
    WRITTEN BACKWARDS ONCE.

    Mistral nests it (`prompt_tokens_details.cached_tokens`) exactly as OpenAI
    does, and it MEANS the same thing: the cached prefix is counted INSIDE
    `prompt_tokens`. So this flattens it to a top-level `cached_tokens`, which
    is what `record_batch_usage` promotes — moving it to `cache_read_input_
    tokens` AND subtracting it from the prompt total, so the cached portion is
    billed at the cache rate instead of twice at the full input rate.

    SETTLED AGAINST THE CONSOLE (2026-08-08), because the API's own per-record
    numbers point the other way and are not trustworthy on their own. One batch
    job on 2026-08-05, the only mistral-large batch that day, all three console
    lines against this repo's stored usage:

        Output  console 188 tn   ours 188 280                  <- the anchor
        Cached  console 186 tn   ours 186 048                  <- sum is real
        Input   console 252 tn   prompt - cached = 252 321     <- MATCH
                                 prompt          = 438 369     <- not this

    Three lines, three matches, on a day with one job. That is the reading.

    WHAT MISLED THE FIRST VERSION, kept here because it will mislead the next
    reader too. Per record, `cached_tokens` is near-CONSTANT within a job (one
    or two distinct values — 5 168, or 6 944, or 7 648/7 680), i.e. it reports
    the shared prefix rather than a per-request share, and on some July jobs it
    even exceeds that request's `prompt_tokens`, which is impossible if it were
    contained in it. Those anomalies are real and unexplained; they are also
    not a basis for a billing convention. And the "mean prompt_tokens is the
    same on a hit as on a miss" observation, read as evidence for the opposite
    convention, actually argues FOR this one: if the prefix is counted inside
    `prompt_tokens`, it is counted on hits and misses alike, so equal means is
    exactly what it predicts.

    WHAT THIS DELIBERATELY DOES NOT FIX. Two things, both outside this arm and
    both now measurable rather than guessed:

      * `batch_providers._extract_mistral_usage` passes the nested field
        through unflattened, so the shipped translate and polish paths never
        read it and bill the cached prefix at the full input rate.
      * `pricing._with_estimated_mistral_batch_cache` compensates for that with
        a `min(prompt, 2400 x calls)` guess whose stated precondition —
        "Mistral batch doesn't report cached tokens" — has been false since
        2026-07-08. It is directionally right and badly calibrated: 3.5-9.6x
        the glossary chain's shared system prompt (423 tokens on Pass 1a, 249
        on candidates, 680 on the term pass, over 71 books).

    Neither is touched here because a paid stage's receipt is this function's
    business and the translate path's accounting is not. See
    docs/MISTRAL_GLOSSARY_BATCH_INVESTIGATION.md §6.
    """
    usage = body.get("usage") or {}
    if not usage:
        return None
    record: dict[str, Any] = {
        "custom_id": cid,
        "model": body.get("model") or "",
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
        },
    }
    cached = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    if cached:
        # Flat, exactly as `_fetch_openai_schema` emits it. `record_batch_usage`
        # owns the promotion and the subtraction for both providers, so there is
        # one place where "what does cached mean" is answered.
        record["usage"]["cached_tokens"] = cached
    return record


def _fetch_mistral_schema(provider_batch_id: str,
                          api_key: str) -> SchemaFetchResult:
    """Parse a finished Mistral batch into the same four buckets.

    Reads `output_file` and `error_file` directly, and does NOT reuse
    `_fetch_mistral`'s three-path fallback. That is a measurement, not a
    preference: on the pinned mistralai 1.5.0 `BatchJobOut` exposes neither
    `outputs` nor `results` and forbids extra fields, so two of that function's
    three paths cannot fire — and it never reads `error_file` at all, which is
    survivable on the translate path (a missing chapter is rescued) and is not
    here, because the *failed* bucket is how the collector tells "the provider
    declined this request" from "this request never arrived".

    The bucket questions are the other arms'; only the signals differ. The
    dividing line is "would re-sending this identical request help?" — a
    transport-level error or a non-200 is *failed*, `finish_reason == "length"`
    is *truncated*, and content that is not JSON is *refused*.
    """
    from app.batch_providers import _mistral_client

    client = _mistral_client(api_key)
    job = client.batch.jobs.get(job_id=provider_batch_id)
    out = SchemaFetchResult()

    def _lines(file_id: str):
        """The file's parsed JSONL rows. The SDK's return type has moved
        between releases, so all three shapes are handled — unlike the upload
        fallbacks, these cost nothing and the download is the ONLY way results
        reach us on this SDK."""
        resp = client.files.download(file_id=file_id)
        if hasattr(resp, "iter_lines") and callable(resp.iter_lines):
            raw = resp.iter_lines()
        elif hasattr(resp, "text"):
            raw = resp.text.splitlines()
        else:
            raw = str(resp).splitlines()
        for line in raw:
            if isinstance(line, (bytes, bytearray)):
                line = line.decode("utf-8", errors="replace")
            line = str(line).strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                logger.warning(
                    "Mistral schema batch %s: undecodable output line (%r)",
                    provider_batch_id, line[:200])

    def _absorb(obj: dict, *, is_error_file: bool) -> None:
        cid = obj.get("custom_id")
        if not cid:
            return

        # `error` rides on the OUTPUT line too, not only in the error file —
        # measured on a real job, where every succeeded row carried
        # `"error": null`. So it is checked on both paths rather than assumed
        # to be the error file's business.
        err = obj.get("error")
        response = obj.get("response") or {}
        if is_error_file or err or (
            response.get("status_code") not in (None, 200)
        ):
            logger.warning(
                "Mistral schema batch failure: custom_id=%s status=%s error=%s",
                cid, response.get("status_code"), str(err)[:200])
            out.failed_custom_ids.append(cid)
            return

        body = response.get("body") or {}

        # Usage first and unconditionally, for the fourth time in this module
        # and the same reason: the tokens were spent whatever the content turned
        # out to be, and a truncated or refused answer reporting no cost would
        # under-state the bill on exactly the request the user is most likely to
        # re-run.
        record = _mistral_usage(cid, body)
        if record is not None:
            out.usage_records.append(record)

        choices = body.get("choices") or []
        if not choices:
            out.failed_custom_ids.append(cid)
            return
        choice = choices[0]

        if (choice.get("finish_reason") or "") == "length":
            # A cap hit mid-object leaves the JSON unclosed, and json.loads
            # would report a syntax error rather than the true cause. Measured:
            # arm D of the probe, max_tokens=48, came back exactly this way.
            logger.warning(
                "Mistral schema batch truncated: custom_id=%s "
                "(raise max_tokens or shorten the input)", cid)
            out.truncated_custom_ids.append(cid)
            return

        text = _mistral_text((choice.get("message") or {}).get("content"))
        if not text.strip():
            out.refused_custom_ids.append(cid)
            return
        try:
            out.payload_by_custom_id[cid] = json.loads(text)
        except json.JSONDecodeError:
            # Answered, but not in JSON. A prompt or schema problem rather than
            # a transport one, so re-sending would reproduce it.
            logger.warning(
                "Mistral schema batch: custom_id=%s answered with non-JSON "
                "content (%r)", cid, text[:200])
            out.refused_custom_ids.append(cid)

    for file_id, is_err in ((getattr(job, "output_file", None), False),
                            (getattr(job, "error_file", None), True)):
        if not file_id:
            continue
        try:
            for obj in _lines(file_id):
                _absorb(obj, is_error_file=is_err)
        except Exception as exc:  # noqa: BLE001 — preserve whatever else parsed
            logger.warning(
                "Mistral schema batch %s: could not read %s file %s: %s",
                provider_batch_id, "error" if is_err else "output",
                file_id, exc)

    if out.problem_count:
        logger.info(
            "Mistral schema batch %s: %d ok, %d failed, %d truncated, "
            "%d refused",
            provider_batch_id, out.ok_count, len(out.failed_custom_ids),
            len(out.truncated_custom_ids), len(out.refused_custom_ids),
        )
    return out


# ── Dispatch ─────────────────────────────────────────────────────────────────

# All four built-in providers. What is left outside is OpenRouter and a custom
# endpoint, and those are not "not yet" — neither exposes a batch API at all, so
# this tuple is now a closed set rather than a running total.
_SUPPORTED = ("anthropic", "openai", "google", "mistral")


def supports_schema_batch(provider: str) -> bool:
    return provider in _SUPPORTED


def submit_schema_batch(provider: str, requests: list[SchemaRequest],
                        api_key: str) -> str:
    """Send a batch of schema-constrained requests. Returns the provider id.

    Raises SchemaBatchUnsupported for a provider with no integration yet, and
    ValueError for an empty list — an empty batch is a caller bug, and every
    provider rejects one anyway with a less useful message.
    """
    if not requests:
        raise ValueError("submit_schema_batch called with no requests")
    if provider == "anthropic":
        return _submit_anthropic_schema(requests, api_key)
    if provider == "openai":
        return _submit_openai_schema(requests, api_key)
    if provider == "google":
        return _submit_gemini_schema(requests, api_key)
    if provider == "mistral":
        return _submit_mistral_schema(requests, api_key)
    raise SchemaBatchUnsupported(
        f"Batch glossary passes are not available on {provider} — only "
        f"Anthropic, OpenAI, Google and Mistral have a batch API. Run this "
        f"pass in realtime, or pick a model from one of those for it."
    )


def fetch_schema_batch(provider: str, provider_batch_id: str,
                       api_key: str) -> SchemaFetchResult:
    if provider == "anthropic":
        return _fetch_anthropic_schema(provider_batch_id, api_key)
    if provider == "openai":
        return _fetch_openai_schema(provider_batch_id, api_key)
    if provider == "google":
        return _fetch_gemini_schema(provider_batch_id, api_key)
    if provider == "mistral":
        return _fetch_mistral_schema(provider_batch_id, api_key)
    raise SchemaBatchUnsupported(
        f"No schema-batch fetch for {provider}; only Anthropic, OpenAI, "
        f"Google and Mistral are integrated."
    )


__all__ = [
    "SchemaBatchUnsupported",
    "SchemaRequest",
    "SchemaFetchResult",
    "fetch_schema_batch",
    "submit_schema_batch",
    "supports_schema_batch",
]
