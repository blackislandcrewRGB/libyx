"""Ask a model about ONE paragraph, from inside the compare view.

Everything else that dialog can do is free and offline by construction — the
sidecar is spawned without API keys, and `app/rebuild.py` never calls the TOC
translator. These three actions are the exception, and the exception is the
design: they run on the user's own key, one paragraph at a time, only when
somebody presses the button, and the receipt says what it cost.

Three actions, and the split between them is what a person editing a
translation actually asks:

  * **retranslate** — "do this one again". The cheapest of the three and the
    only one that reuses a path the pipeline already trusts:
    `_translate_single_block` is the per-block rescue call, complete with its
    code-fence stripping, prose-preamble stripping, content-filter retry and
    hallucination guard.
  * **alternatives** — "give me some options". One call, N renderings, because
    the useful thing about a second opinion is having several at once.
  * **explain** — "what does the original actually say?". Returns prose, never
    a replacement: it is the one action whose answer is not something you can
    accept into the book, and it must not look like one.

Nothing here writes to disk. The caller decides whether a suggestion becomes an
edit, and if it does it travels the ordinary overlay path in `app/rebuild.py` —
marked, counted in the colophon, revertable. A model's suggestion that the user
accepted is a human edit; that is the honest classification, and it is also the
only one that keeps Undo working.
"""

from __future__ import annotations

import contextlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

ACTION_RETRANSLATE = "retranslate"
ACTION_ALTERNATIVES = "alternatives"
ACTION_EXPLAIN = "explain"
ACTION_APPLY_TERM = "apply_term"
ACTIONS = frozenset({
    ACTION_RETRANSLATE, ACTION_ALTERNATIVES, ACTION_EXPLAIN, ACTION_APPLY_TERM,
})

# Not an "action": it answers a question about the BOOK rather than about one
# paragraph, and it takes a sample of pairs instead of a single pair.
ACTION_TERM_MAP = "term_map"

# How many paragraph pairs the form map is derived from.
#
# The map has to see every inflected form the translation actually uses, and
# that is a coupon-collector problem, not a precision one — a Swedish noun has
# four or five forms in practice and they recur constantly. Fifteen pairs cost a
# few thousand tokens and catch the common ones; the tail is handled by RE-SCAN
# rather than by a bigger sample, because a form the sample missed is detectable
# exactly (no map key matched that paragraph) and can be escalated per paragraph.
TERM_MAP_SAMPLE = 15

# How many renderings the alternatives action asks for. Three is the number
# every writing tool converged on: two reads as a coin toss, five is a list to
# be worked through rather than a choice to be made.
_ALTERNATIVE_COUNT = 3

# A paragraph is a paragraph. Measured over the reference library, p99 is 1459
# characters and the maximum is 3766 (EDITOR_EXPORT_INVESTIGATION §8.3), so this
# refuses only what was never one block to begin with.
_MAX_INPUT_CHARS = 8000


@dataclass
class ParagraphResult:
    action: str
    suggestions: list[str] = field(default_factory=list)
    explanation: str = ""
    usage_by_model: dict[str, Any] = field(default_factory=dict)
    cost_usd: float = 0.0
    error: str = ""


def _system_preamble(target_language: str, source_language: str,
                     glossary: dict | None) -> str:
    """The shared framing: which languages, and the book's own glossary.

    The glossary matters more here than anywhere else in the app. A paragraph
    re-translated in isolation has none of the chapter's context and none of the
    continuity summary the pipeline carries — the glossary is the only thing
    keeping a re-done paragraph using the same name for the same character as
    the forty chapters around it.
    """
    from app.translator import _format_glossary

    src = source_language or "the source language"
    return (
        f"You are helping a human editor improve a literary translation from "
        f"{src} into {target_language}.\n"
        f"{_format_glossary(glossary)}"
    )


@contextlib.contextmanager
def _metered():
    """Bind a fresh aggregator for the duration of one action.

    `_acompletion_with_backoff` already reports every response into whatever
    aggregator is bound for the current task (`record_usage`, called from
    `_log_response_diagnostics`), so binding one here meters EVERY call an
    action makes — including the ones inside `_translate_single_block`, which
    retries on a content filter and would otherwise bill silently.
    """
    from app.usage_aggregator import UsageAggregator, set_current_aggregator

    agg = UsageAggregator()
    token = set_current_aggregator(agg)
    try:
        yield agg
    finally:
        from app.usage_aggregator import _aggregator
        _aggregator.reset(token)


def _billed(agg) -> tuple[dict[str, Any], float]:
    from app.pricing import compute_cost_usd

    snapshot = agg.snapshot()
    return snapshot, compute_cost_usd(snapshot)


async def _call(model: str, messages: list[dict], *, max_tokens: int,
                caller: str, thinking: str = "structured") -> Any:
    """One model call, with an explicit reasoning policy.

    **Not optional, and this is why.** Session 275, a real sweep on DeepSeek V4
    Pro: `completion_tokens: 2042` of a 2048 cap, of which `reasoning_tokens:
    2042`. The model spent the ENTIRE output budget thinking and returned no
    answer at all — which arrived here as "the answer could not be read", a
    sentence about parsing that had nothing to do with what went wrong.

    That is D-371's rule in a new place: `max_tokens` caps reasoning PLUS answer,
    and every ceiling in this app was set before models thought before answering.
    A call that asks for a short structured answer therefore has to say so.

    `structured` — JSON or a couple of sentences. Uses the glossary path's
    policy, which honours the job's DeepSeek level.

    `prose` — a rewritten paragraph, where the pipeline's own translation policy
    applies because the task is a translation task.

    `none` — reasoning off outright, and used only where that has been MEASURED
    to cost nothing. The form map is the one such case so far. Same book, same
    15 paragraph pairs, same prompt, three levels:

    | level | elapsed | cost | reasoning tokens | forms returned |
    |---|---|---|---|---|
    | **off** | **5 s** | $0.0042 | 0 | **6** |
    | low | 64 s | $0.0029 | 3 218 | 5 |
    | high (the default) | 217 s | $0.0097 | 10 963 | 5 |

    Thinking bought nothing and cost 43× the wall-clock — `off` even returned one
    form the other two missed. That is the same shape D-166 measured on Gemini
    extraction, on a prompt that asks the model to READ a list rather than
    compose anything. It deliberately says nothing about `alternatives` or
    `explain`, which ask for new prose and where the question is open.
    """
    from app.translator import (
        _DEEPSEEK_THINKING_OFF,
        _acompletion_with_backoff,
        _deepseek_disable_thinking,
        _extraction_max_tokens,
        _extraction_thinking_kwargs,
        _gemini_low_thinking,
        _mistral_low_thinking,
        _translate_thinking_kwargs,
        anthropic_thinking_off,
        gemini_caps,
    )

    if thinking == "none":
        kw: dict[str, Any] = dict(_gemini_low_thinking(model))
        # Not for a caps Gemini: litellm refuses `thinking` for it outright
        # (UnsupportedParamsError) — its off is the `low` level above (D-727).
        if gemini_caps(model) is None:
            kw.update(anthropic_thinking_off(model))
        # DeepSeek's field goes to DeepSeek only: OpenAI, Google, Anthropic and
        # Mistral each 400/422 on it, so this call failed on all four (D-737).
        if _deepseek_disable_thinking(model):
            kw.setdefault("extra_body", {}).update(_DEEPSEEK_THINKING_OFF)
        kw.update(_mistral_low_thinking(model))
    else:
        kw = (_translate_thinking_kwargs(model) if thinking == "prose"
              else _extraction_thinking_kwargs(model))
    # THE CEILING AND THE REASONING LEVEL SHIP TOGETHER. `_extraction_thinking_kwargs`
    # honours the job's DeepSeek level — which now defaults to `high` (D-396) —
    # and its own source says in as many words that doing so against a ceiling
    # sized for the answer alone is the 2026-08-11 configuration that returned no
    # JSON at all. This module reproduced exactly that: 4092 reasoning tokens of a
    # 4096 cap, no answer. `_extraction_max_tokens` is the other half, and the two
    # must never be separated again.
    return await _acompletion_with_backoff(
        _caller=caller, model=model, messages=messages,
        max_tokens=_extraction_max_tokens(model, max_tokens), **kw,
    )


def _truncated(response: Any, caller: str) -> bool:
    """Did the model run out of room before it finished?

    Reported separately from "unparseable" because they call for opposite things
    from the user: a truncated answer is a ceiling to raise or a model to change,
    an unparseable one is a model that answered badly.
    """
    try:
        from app.translator import _response_truncated
        return _response_truncated(response, caller)
    except Exception:  # noqa: BLE001 — a diagnostic must never sink the action
        return False


def _content(response: Any) -> str:
    try:
        return (response.choices[0].message.content or "").strip()
    except (AttributeError, IndexError, TypeError):
        return ""


async def retranslate(
    *, source_html: str, target_language: str, source_language: str,
    model: str, glossary: dict | None,
) -> ParagraphResult:
    """Translate this paragraph again, from the original.

    From the ORIGINAL and not from the existing translation, which is the whole
    point: re-writing a translation produces a paraphrase of a paraphrase, and
    the second pass inherits every misreading of the first.
    """
    from app.translator import _translate_single_block

    with _metered() as agg:
        out = await _translate_single_block(
            source_html, target_language, model, glossary)
    snapshot, cost = _billed(agg)

    if not out:
        # Still reports the cost: a content-filtered or truncated attempt was
        # paid for, and a receipt that only appears on success under-reports
        # exactly the runs the user is most annoyed by.
        return ParagraphResult(
            action=ACTION_RETRANSLATE, usage_by_model=snapshot, cost_usd=cost,
            error="The model did not return a translation for this paragraph.")
    return ParagraphResult(
        action=ACTION_RETRANSLATE, suggestions=[out],
        usage_by_model=snapshot, cost_usd=cost)


async def alternatives(
    *, source_html: str, current_html: str, target_language: str,
    source_language: str, model: str, glossary: dict | None,
    count: int = _ALTERNATIVE_COUNT,
) -> ParagraphResult:
    """Several ways this paragraph could read, in one call."""
    system = _system_preamble(target_language, source_language, glossary) + (
        f"\n\nGive exactly {count} alternative {target_language} renderings of "
        f"the paragraph below. They must differ from each other in rhythm, "
        f"register or word choice — not merely in punctuation.\n"
        f"Preserve the inline HTML tags exactly as they appear in the source "
        f"(<em>, <i>, <a>, <sup> and so on), including their attributes.\n"
        f'Answer with JSON only: {{"alternatives": ["…", "…"]}}'
    )
    user = (
        f"ORIGINAL ({source_language or 'source'}):\n{source_html}\n\n"
        f"CURRENT TRANSLATION ({target_language}):\n{current_html}"
    )
    with _metered() as agg:
        response = await _call(
            model,
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            max_tokens=4096, caller="paragraph_actions.alternatives")
    snapshot, cost = _billed(agg)

    if _truncated(response, "alternatives"):
        return ParagraphResult(
            action=ACTION_ALTERNATIVES, usage_by_model=snapshot, cost_usd=cost,
            error="The model ran out of room before it answered.")
    raw = _content(response)
    out: list[str] = []
    try:
        from app.translator import _strip_code_fences
        parsed = json.loads(_strip_code_fences(raw) if "```" in raw else raw)
        for item in (parsed.get("alternatives") or []):
            text = str(item).strip()
            if text:
                out.append(text)
    except (json.JSONDecodeError, AttributeError, TypeError) as exc:
        logger.warning("paragraph alternatives: unparseable response (%s)", exc)
        return ParagraphResult(
            action=ACTION_ALTERNATIVES, usage_by_model=snapshot, cost_usd=cost,
            error="The model's answer could not be read as a list of options.")

    return ParagraphResult(
        action=ACTION_ALTERNATIVES, suggestions=out[:count],
        usage_by_model=snapshot, cost_usd=cost)


async def explain(
    *, source_html: str, current_html: str, target_language: str,
    source_language: str, model: str, glossary: dict | None,
) -> ParagraphResult:
    """Say what the original holds that the translation does not, in prose.

    Deliberately returns no suggestion. The editor asking this question is
    trying to decide something, and handing them a replacement to click would
    answer a question they did not ask.
    """
    system = _system_preamble(target_language, source_language, glossary) + (
        "\n\nCompare the translation with the original and explain, in at most "
        "four sentences, what differs in meaning, tone or emphasis. Name what "
        "the translation handles well too — an editor deciding whether to "
        "change a sentence needs to know what they would be giving up.\n"
        "If the two say the same thing, say so plainly.\n"
        "Write your answer in " + (target_language or "English") + ". "
        "Plain prose, no markup, no headings, no bullet list."
    )
    user = (
        f"ORIGINAL ({source_language or 'source'}):\n{source_html}\n\n"
        f"TRANSLATION ({target_language}):\n{current_html}"
    )
    with _metered() as agg:
        response = await _call(
            model,
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            max_tokens=2048, caller="paragraph_actions.explain")
    snapshot, cost = _billed(agg)

    if _truncated(response, "explain"):
        return ParagraphResult(
            action=ACTION_EXPLAIN, usage_by_model=snapshot, cost_usd=cost,
            error="The model ran out of room before it answered.")
    text = _content(response)
    if not text:
        return ParagraphResult(
            action=ACTION_EXPLAIN, usage_by_model=snapshot, cost_usd=cost,
            error="The model returned nothing for this paragraph.")
    return ParagraphResult(action=ACTION_EXPLAIN, explanation=text,
                           usage_by_model=snapshot, cost_usd=cost)


@dataclass
class TermFormMap:
    """How to swap one rendering of a term for another, form by form.

    `forms` maps a word EXACTLY as it appears in the current translation to the
    grammatically matching form of the new term. `safe_in_place` is the veto:
    false means substituting the words alone would leave the sentence wrong, and
    the caller must not do the cheap replacement at all.
    """
    forms: dict[str, str] = field(default_factory=dict)
    safe_in_place: bool = True
    note: str = ""
    usage_by_model: dict[str, Any] = field(default_factory=dict)
    cost_usd: float = 0.0
    error: str = ""


async def term_form_map(
    *, source_term: str, target_term: str, samples: list[dict],
    target_language: str, source_language: str, model: str,
    glossary: dict | None,
) -> TermFormMap:
    """One call for the whole book: which word forms to swap for which.

    The alternative — rewriting every matching paragraph with a model — costs one
    call per paragraph and is what this exists to avoid. A term occurring 66
    times in a book is 66 calls that way and one call this way, because the thing
    that actually varies between those 66 paragraphs is grammatical form, and a
    language has only a handful of those.

    **The veto matters more than the map.** Swapping a neuter noun for a common-
    gender one in Swedish changes the article and every adjective agreeing with
    it — `det stora valvet` must become `den stora kupolen`, which no word-level
    substitution can do. So the model is asked whether the swap is safe in place,
    and a `false` there is a hard stop rather than a warning: the caller falls
    back to rewriting those paragraphs properly.
    """
    if not source_term.strip() or not target_term.strip():
        return TermFormMap(error="Both the original word and its replacement are needed.")
    if not samples:
        return TermFormMap(error="No paragraphs to learn the word forms from.")

    pairs = []
    for i, s in enumerate(samples[:TERM_MAP_SAMPLE], 1):
        src = str(s.get("source") or "").strip()
        tgt = str(s.get("translation") or "").strip()
        if src and tgt:
            pairs.append(f"{i}. {source_language or 'SOURCE'}: {src}\n"
                         f"   {target_language}: {tgt}")
    if not pairs:
        return TermFormMap(error="No paragraphs to learn the word forms from.")

    system = _system_preamble(target_language, source_language, glossary) + (
        f"\n\nThe editor wants the {source_language or 'source'} word "
        f"\"{source_term}\" to be rendered as \"{target_term}\" in "
        f"{target_language} throughout the book.\n\n"
        f"From the paragraph pairs below, work out which {target_language} word "
        f"forms are currently being used for \"{source_term}\", and for each one "
        f"give the form of \"{target_term}\" with the SAME grammatical "
        f"properties (definiteness, number, case, and any compound the word "
        f"appears in).\n\n"
        f"Rules:\n"
        f"- \"from\" must be the word EXACTLY as it appears in the "
        f"{target_language} text, in the same case and spelling.\n"
        f"- Include compounds as their own entries when you see them.\n"
        f"- List each distinct form once.\n"
        f"- Set \"safe_in_place\" to false ONLY if you can name a concrete reason "
        f"that swapping these words alone would leave the surrounding text "
        f"wrong — the grammatical gender differs, so articles or adjectives "
        f"beside the word would have to change too, or the number/declension "
        f"behaves differently. General caution is not a reason: if the two words "
        f"behave the same way grammatically, answer true.\n"
        f"- Put the reason, or the fact that there is none, in \"note\".\n\n"
        f'Answer with JSON only: {{"forms": [{{"from": "…", "to": "…"}}], '
        f'"safe_in_place": true, "note": "one short sentence"}}'
    )
    with _metered() as agg:
        response = await _call(
            model,
            [{"role": "system", "content": system},
             {"role": "user", "content": "\n\n".join(pairs)}],
            max_tokens=4096, caller="paragraph_actions.term_form_map",
            thinking="none")
    snapshot, cost = _billed(agg)

    if _truncated(response, "term_form_map"):
        return TermFormMap(
            usage_by_model=snapshot, cost_usd=cost,
            error="The model ran out of room before it answered. Try a model "
                  "that spends less of its budget thinking.")
    raw = _content(response)
    try:
        from app.translator import _strip_code_fences
        parsed = json.loads(_strip_code_fences(raw) if "```" in raw else raw)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("term map: unparseable response (%s)", exc)
        return TermFormMap(
            usage_by_model=snapshot, cost_usd=cost,
            error="The model's answer could not be read as a list of word forms.")

    # Every `from` has to be a word the sample translations ACTUALLY contain.
    #
    # Measured, not defensive: asked about `dome` → `pod`, the model returned
    # `domare` → `podare` among the real forms. `domare` is the Swedish for
    # JUDGE — a different word that merely shares a stem with the borrowed `dom`.
    # Applied literally it would have rewritten judges into nonsense. The map is
    # supposed to describe what this translation uses, so anything not in front
    # of the model when it answered is something it made up.
    #
    # A legitimate form the sample happened not to show is dropped too, and that
    # is the right outcome: its paragraphs then fall through to the re-scan and
    # get rewritten properly instead of being mapped on a guess.
    seen_text = "\n".join(str(s.get("translation") or "") for s in samples).lower()

    forms: dict[str, str] = {}
    invented: list[str] = []
    for item in (parsed.get("forms") or []):
        if not isinstance(item, dict):
            continue
        old = str(item.get("from") or "").strip()
        new = str(item.get("to") or "").strip()
        # A form that maps to itself is not a change, and one that maps to
        # nothing would delete the word.
        if not old or not new or old == new:
            continue
        if old.lower() not in seen_text:
            invented.append(old)
            continue
        forms[old] = new
    if invented:
        logger.warning(
            "term map: dropped %d form(s) absent from the sampled text: %s",
            len(invented), ", ".join(invented[:8]))
    safe = bool(parsed.get("safe_in_place", True))
    if not forms and safe:
        return TermFormMap(
            usage_by_model=snapshot, cost_usd=cost, safe_in_place=safe,
            note=str(parsed.get("note") or ""),
            error="The model found no word forms to change.")
    return TermFormMap(
        forms=forms, safe_in_place=safe, note=str(parsed.get("note") or ""),
        usage_by_model=snapshot, cost_usd=cost)


async def apply_term(
    *, source_html: str, current_html: str, source_term: str, target_term: str,
    target_language: str, source_language: str, model: str,
    glossary: dict | None,
) -> ParagraphResult:
    """Rewrite ONE paragraph so it uses the term the editor chose.

    The expensive half of the term sweep, and the reason the cheap half can be
    cheap: it is called only for the paragraphs the form map could not reach —
    a form the sample never showed, a compound, or a swap the model itself
    vetoed as unsafe to do word-by-word.
    """
    system = _system_preamble(target_language, source_language, glossary) + (
        f"\n\nRewrite the {target_language} translation below so that the "
        f"{source_language or 'source'} word \"{source_term}\" is rendered as "
        f"\"{target_term}\", in whatever grammatical form the sentence requires "
        f"(definiteness, number, case, compounds).\n"
        f"Change NOTHING else: keep the same sentence structure, the same "
        f"wording everywhere the term does not appear, and the inline HTML tags "
        f"exactly as they are. Adjust articles and adjectives ONLY where the new "
        f"word's grammar forces it.\n"
        f"Answer with the rewritten paragraph and nothing else — no preamble, "
        f"no quotes around it, no explanation."
    )
    user = (
        f"ORIGINAL ({source_language or 'source'}):\n{source_html}\n\n"
        f"TRANSLATION ({target_language}):\n{current_html}"
    )
    with _metered() as agg:
        response = await _call(
            model,
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            max_tokens=4096, caller="paragraph_actions.apply_term",
            thinking="prose")
    snapshot, cost = _billed(agg)

    if _truncated(response, "apply_term"):
        return ParagraphResult(
            action=ACTION_APPLY_TERM, usage_by_model=snapshot, cost_usd=cost,
            error="The model ran out of room before it answered.")
    text = _content(response)
    if "```" in text:
        from app.translator import _strip_code_fences
        text = _strip_code_fences(text).strip()
    if not text:
        return ParagraphResult(
            action=ACTION_APPLY_TERM, usage_by_model=snapshot, cost_usd=cost,
            error="The model returned nothing for this paragraph.")
    return ParagraphResult(
        action=ACTION_APPLY_TERM, suggestions=[text],
        usage_by_model=snapshot, cost_usd=cost)


async def run_action(
    *, action: str, source_html: str, current_html: str,
    target_language: str, source_language: str, model: str,
    glossary: dict | None,
    source_term: str = "", target_term: str = "",
) -> ParagraphResult:
    """Dispatch, with the guards every one of the actions shares."""
    if action not in ACTIONS:
        return ParagraphResult(action=action, error=f"Unknown action: {action}")
    if not (source_html or "").strip():
        return ParagraphResult(
            action=action,
            error="This paragraph has no original text to work from.")
    if len(source_html) > _MAX_INPUT_CHARS or len(current_html) > _MAX_INPUT_CHARS:
        return ParagraphResult(
            action=action,
            error="This paragraph is too long to send on its own.")

    if action == ACTION_APPLY_TERM:
        if not source_term.strip() or not target_term.strip():
            return ParagraphResult(
                action=action,
                error="Both the original word and its replacement are needed.")
        return await apply_term(
            source_html=source_html, current_html=current_html,
            source_term=source_term, target_term=target_term,
            target_language=target_language, source_language=source_language,
            model=model, glossary=glossary)
    if action == ACTION_RETRANSLATE:
        return await retranslate(
            source_html=source_html, target_language=target_language,
            source_language=source_language, model=model, glossary=glossary)
    if action == ACTION_ALTERNATIVES:
        return await alternatives(
            source_html=source_html, current_html=current_html,
            target_language=target_language, source_language=source_language,
            model=model, glossary=glossary)
    return await explain(
        source_html=source_html, current_html=current_html,
        target_language=target_language, source_language=source_language,
        model=model, glossary=glossary)
