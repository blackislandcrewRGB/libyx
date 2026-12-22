"""The line-break hyphens a book cannot decide, decided by a model.

`pdf_extract._join_hyphenated` asks a book four questions about a word broken
over a line end — is the second element capitalised, is the first a single
letter, does the book write the closed form anywhere, does it write the
hyphenated one — and when all four come back empty it guesses "join", on the
sound ground that a typesetter's hyphens vastly outnumber an author's.

Measured over 26 dual-format books: **1,796 guesses, 69 per book**, and against
the publishers' own EPUBs of the same titles the guess is right 64.7% of the
time. That is not a rule waiting to be improved. The candidate set is BY
CONSTRUCTION the set where the book's own evidence is exhausted, and "is
`meantime` a word" is a fact about the language, in one of 22 source languages,
that no amount of further reading of the book can supply. Three deterministic
rules were tried on 2026-08-19; one was kept, two measured harmful, and the
last of them exactly backwards.

**The contract this module keeps.**

* It sees the CANDIDATES, never the book — a couple of hundred bytes each.
* It returns a DECISION, `join` or `keep`, and never text. There is no channel
  through which it could write anything into the source.
* Any failure — no key, no eligible model, a refused request, a malformed
  answer — falls back to the rule. The floor is today's behaviour, so an import
  cannot come out worse than it does now.

See `docs/HYPHEN_REPAIR_INVESTIGATION.md` and
`scripts/measure_hyphen_repair.py`, which reproduces every number here.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Which model answers, and it is NOT the one the user picked for translating.
# Measured over 1,260 decisions with publisher ground truth, same prompt:
#
#     gemini-3.1-flash-lite    97.0%      <- and the cheapest tried
#     deepseek-v4-flash        75.8%
#     gpt-5.4-mini             73.1%
#     claude-haiku-4.5         68.7%
#     mistral-small            53.7%
#     gpt-5.4-nano             34.1%      <- worse than always-join (54.4%)
#
# The bottom two invert the task and answer "keep" to nearly everything, which
# is worse than not asking. Price is not the predictor and neither is size:
# gemini-3.6-flash scores 95.2% at 2.8x the cost, and DeepSeek with reasoning
# on HIGH scores 76.9% at 25x while running out of output budget on 12 of 32
# requests. So this is an allowlist with a measured floor, not a preference.
#
# One caveat, stated because it matters for anyone adding a row: the prompt
# below was tuned against Gemini (90.2% -> 95.3% -> 97.0% over three versions),
# so the other providers are very likely under-measured. A new row needs its own
# prompt work AND a full run of the measurement script, not a guess.
MIN_MEASURED_ACCURACY = 0.90
ELIGIBLE_MODELS: tuple[tuple[str, str, float], ...] = (
    # (env var that must be set, model id, measured accuracy)
    ("GEMINI_API_KEY", "gemini/gemini-3.1-flash-lite", 0.970),
)

# What the user may CHOOSE, which is a wider question than what Libyx picks on
# its own. `ELIGIBLE_MODELS` answers "what should happen if nobody says", and
# 0.90 is the right bar for that. But a user with no Gemini key gets nothing
# from that list and keeps the rule at 64.7% — while gpt-5.4-mini measured
# 73.1% and deepseek-v4-flash 75.8% on the same 1,260 decisions. Refusing to
# offer them is refusing an improvement the measurement supports.
#
# The floor here is therefore the RULE's own score, not a round number: a model
# that answers worse than the rule is worse than not asking, and offering it
# would be offering a trap. That is what keeps mistral-small (53.7%) and
# gpt-5.4-nano (34.1%) off this list too — they invert the task, and 34.1% is
# below even always-join (54.4%).
#
# Ordered best first: the UI shows this order and marks the head of it.
SELECTABLE_MODELS: tuple[tuple[str, str, float], ...] = (
    ("GEMINI_API_KEY",   "gemini/gemini-3.1-flash-lite", 0.970),
    # Replaced 3.6 Flash's 0.952 row with the picker swap (D-684). Measured
    # 2026-09-10 through scripts/measure_hyphen_repair.py on the dual-format
    # pairs, which now yield 1,274 decisions (the rule 64.9%, the 3.1 Flash-Lite
    # control 96.5% — the 97.0% above, within noise): 1,223/1,274, none fell
    # back, at 3.0x Flash-Lite's cost. Sent `low` rather than `disable`, which
    # this model rejects (see `_ask`).
    ("GEMINI_API_KEY",   "gemini/gemini-3.8-flash",      0.960),
    ("DEEPSEEK_API_KEY", "deepseek/deepseek-v4-flash",   0.758),
    ("OPENAI_API_KEY",   "gpt-5.4-mini",                 0.731),
    ("ANTHROPIC_API_KEY", "claude-haiku-4-5-20251001",   0.687),
)
# What `pdf_extract`'s own rule scores on the same 1,260 decisions, and so the
# bar a model has to clear to be worth its money at all.
RULE_ACCURACY = 0.647
assert all(a > RULE_ACCURACY for _, _, a in SELECTABLE_MODELS)
assert set(ELIGIBLE_MODELS) <= set(SELECTABLE_MODELS)

# Decisions per request. The instructions are the same size either way and each
# answer is two words, so batching is nearly free; 40 keeps one failure cheap
# and stays far under any model's ability to hold a numbered list.
BATCH = 40
# Enough for 40 short answers and nothing else. Reasoning is off by construction
# (see the prompt note); if a model ignores that, this cap is what stops it from
# spending the whole budget thinking and returning nothing — D-371's rule, and
# the exact failure DeepSeek showed at 306 thinking tokens per decision.
MAX_TOKENS = 1024
# One request should not hold up an import. A timeout falls back to the rule.
TIMEOUT_SECONDS = 60.0

PROMPT = """A book was typeset with words broken across line ends. Below, the \
line ended after PREFIX and the next line began with SUFFIX, with a hyphen \
between them. Decide what that hyphen was.

Ask one question: is PREFIXSUFFIX, written as a single unbroken word, an \
ordinary word of this language?

  YES -> "join". The hyphen was the typesetter's, put there only to fit the
         line. footnote, rainbows, workouts, department, within, financial,
         overthrew, commitment, Romanized, abovementioned.
  NO  -> "keep". The hyphen is the author's and part of the text: running the
         two together would give a word nobody writes. long-term, in-group,
         shaggy-haired, power-starved, battery-powered, fifth-highest,
         under-achievers, puppy-love, suicide-bombing, by-product.

Two shapes settle themselves:

  * If PREFIX on its own is not a word — Ca-, Methu-, Chat-, Ver-, Santay- —
    then it cannot be the first element of a compound, and the answer is
    "join" whatever the rest looks like.
  * A NAME broken across the line end is always "join": Caligula, Verlaine,
    Methuselah, Babylonians, Santayana.

Judge the WORD, not the sentence: the context is there only to disambiguate. \
Line-break hyphens outnumber real ones, so prefer "join" when the closed form \
is a word you recognise — but a compound of two independent words that is not \
itself a dictionary word is always "keep".

Answer with one line per item: the item number, a space, and join or keep. \
Nothing else.

"""


@dataclass(frozen=True)
class Candidate:
    """One hyphen the book's own vocabulary could not decide.

    `rule` is what `_join_hyphenated` did with it, which is also what happens
    if this module cannot reach a model.
    """

    prefix: str
    suffix: str
    before: str
    after: str
    rule: str  # "join" | "keep"

    @property
    def joined(self) -> str:
        return f"{self.prefix}{self.suffix}"

    @property
    def hyphenated(self) -> str:
        return f"{self.prefix}-{self.suffix}"

    def form(self, verdict: str) -> str:
        return self.hyphenated if verdict == "keep" else self.joined


def choose_model(environ: dict[str, str] | None = None, *,
                 preferred: str | None = None) -> str | None:
    """The model to ask, or None to keep the rule's answers.

    None is a normal outcome, not an error: a user with no key for any of these
    keeps the rule, which is what they have today.

    ``preferred`` is the user's own pick, and it wins over the automatic choice
    even when it measured below `MIN_MEASURED_ACCURACY` — that bar governs what
    Libyx does when nobody said, not what a user is allowed to say. It still has
    to be a model on the measured list and still has to have its key: an id from
    nowhere is ignored rather than sent, so a stale setting degrades to the
    automatic choice instead of failing an import.
    """
    env = os.environ if environ is None else environ
    if preferred:
        for variable, model, _accuracy in SELECTABLE_MODELS:
            if model == preferred and (env.get(variable) or "").strip():
                return model
        logger.info("hyphen_repair: %r is not a usable choice here — falling "
                    "back to the automatic one", preferred)
    for variable, model, accuracy in ELIGIBLE_MODELS:
        if accuracy >= MIN_MEASURED_ACCURACY and (env.get(variable) or "").strip():
            return model
    return None


def render(items: list[Candidate]) -> str:
    lines = [f"{n}. …{c.before} [{c.prefix}-{c.suffix}] {c.after}…"
             for n, c in enumerate(items, 1)]
    return PROMPT + "\n".join(lines)


def parse(reply: str, count: int) -> list[str | None]:
    """One verdict per item, None where none came back.

    Keyed on the number the model itself wrote, so an item it silently skips
    leaves a hole rather than shifting every answer after it by one.
    """
    verdicts: dict[int, str] = {}
    for line in reply.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].rstrip(".").isdigit():
            answer = parts[-1].strip().lower().strip('."')
            if answer in ("join", "keep"):
                verdicts[int(parts[0].rstrip("."))] = answer
    return [verdicts.get(n) for n in range(1, count + 1)]


async def _ask(model: str, items: list[Candidate]) -> list[str | None]:
    import litellm

    kwargs: dict = {
        "model": model,
        "messages": [{"role": "user", "content": render(items)}],
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS,
    }
    # Reasoning off, deliberately and measured: the task is a lookup, not a
    # derivation, and the one provider tried with it on spent 306 output tokens
    # per decision to score a point WORSE than with it off.
    from app.translator import gemini_caps, gemini_thinking_lever
    if gemini_caps(model) is not None:
        # D-727: thinkingConfig at the floor; temperature is ignored there and
        # announced to be rejected, so it goes.
        kwargs.pop("temperature", None)
        kwargs.update(gemini_thinking_lever(model, gemini_caps(model).floor))
    elif model.startswith("gemini/"):
        # "disable" becomes thinking_level MINIMAL on a gemini-3 flash id, and
        # 3.8 Flash rejects MINIMAL with a 400 — `low` is its floor (D-684).
        from app.translator import _gemini_rejects_minimal
        kwargs["reasoning_effort"] = ("low" if _gemini_rejects_minimal(model)
                                      else "disable")
    elif model.startswith("deepseek/"):
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    reply = await asyncio.wait_for(litellm.acompletion(**kwargs), TIMEOUT_SECONDS)
    return parse(reply.choices[0].message.content or "", len(items))


async def decide(model: str, candidates: list[Candidate]) -> dict[str, str]:
    """`{"mean-time": "join", …}`, keyed on the hyphenated form.

    One key per distinct pair, not per occurrence: the same broken word must be
    spelled the same way wherever it fell.
    """
    unique: dict[str, Candidate] = {}
    for c in candidates:
        unique.setdefault(c.hyphenated, c)
    items = list(unique.values())
    batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    results = await asyncio.gather(
        *(_ask(model, batch) for batch in batches), return_exceptions=True
    )
    out: dict[str, str] = {}
    for batch, result in zip(batches, results):
        if isinstance(result, BaseException):
            logger.warning("hyphen_repair: a batch fell back to the rule — %s",
                           result)
            continue
        for candidate, verdict in zip(batch, result):
            if verdict is not None:
                out[candidate.hyphenated] = verdict
    return out


def _rewrite(text: str, was: str, now: str) -> tuple[str, int]:
    """Replace whole-word ``was`` with ``now``, reporting how often.

    Whole-word, and safe to do globally: neither form appears anywhere in the
    book — that is what made the word a candidate — so every occurrence in the
    finished text is one the rule created at a line break, and they must all
    agree.

    A neighbouring HYPHEN does not end the word here, and that is deliberate.
    The break can fall inside a longer chain — "Rhine-" | "land-Palatinate" —
    where the candidate is only the first two elements. Refusing to match
    before a hyphen left that one alone while the model had answered it
    correctly, which is the only way this can silently do nothing.
    """
    pattern = re.compile(rf"(?<!\w){re.escape(was)}(?!\w)")
    return pattern.subn(now, text)


def apply(blocks, candidates: list[Candidate],
          decisions: dict[str, str]) -> tuple[list, int]:
    """Rewrite the blocks the model disagreed with. Returns (blocks, changed)."""
    from dataclasses import replace as _replace

    overrides: dict[str, str] = {}
    for c in candidates:
        verdict = decisions.get(c.hyphenated)
        if verdict is None or verdict == c.rule:
            continue
        overrides[c.form(c.rule)] = c.form(verdict)
    if not overrides:
        return blocks, 0

    out, changed = [], 0
    for block in blocks:
        text = block.text
        for was, now in overrides.items():
            text, hits = _rewrite(text, was, now)
            changed += hits
        out.append(block if text == block.text else _replace(block, text=text))
    return out, changed


def repair(extracted, *, model: str | None = None,
           preferred: str | None = None) -> tuple[list, int]:
    """Decide `extracted`'s undecidable hyphens. Returns (blocks, rewritten).

    Returns rather than mutates — `ExtractedBook` is frozen, and a step that can
    legitimately do nothing should not be able to half-do it either.

    Synchronous on purpose: the conversion path is a one-shot sidecar command
    with no event loop of its own, and this is the only network call in it.
    """
    blocks = list(extracted.blocks)
    candidates = getattr(extracted, "hyphen_candidates", None) or []
    if not candidates:
        return blocks, 0
    model = model or choose_model(preferred=preferred)
    if model is None:
        logger.info("hyphen_repair: no eligible model — keeping the rule's "
                    "answer for %d hyphens", len(candidates))
        return blocks, 0
    try:
        decisions = asyncio.run(decide(model, candidates))
    except Exception as exc:  # noqa: BLE001 — an import must never fail on this
        logger.warning("hyphen_repair: %s — keeping the rule's answers", exc)
        return blocks, 0
    blocks, changed = apply(blocks, candidates, decisions)
    logger.info("hyphen_repair: %s decided %d of %d hyphens, %d words rewritten",
                model, len(decisions), len(candidates), changed)
    return blocks, changed
