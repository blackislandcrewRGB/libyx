#!/usr/bin/env python3
"""Can a model decide the line-break hyphens the book itself cannot?

`app/pdf_extract._join_hyphenated` asks a book four questions about a word
broken over a line end — is the second element capitalised, is the first a
single letter, does the book write the closed form, does it write the
hyphenated one — and when all four come back empty it guesses. This measures
that guess, and what a model would do instead.

**The ground truth is not hand-labelled.** 31 of the corpus books exist as a
real EPUB of the same title, where the publisher's own text has the word whole
and spelled its own way. A candidate counts only when exactly one of the two
forms appears there; both, or neither, and the book has not answered either.

    .venv/bin/python scripts/measure_hyphen_repair.py pairs.json --model gemini/gemini-3.1-flash-lite

Without --model it reports the rule alone, costs nothing and needs no key.

What to read: the model has to beat BOTH the rule and "always join", and it has
to beat them in both directions. A pass that repairs "meantime" by hyphenating
everything is not a repair.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")

from app import pdf_extract as P  # noqa: E402
from app.epub_backend import documents

# Items per request. The prompt is the same size either way and the answers are
# two words each, so batching is nearly free; 40 keeps one failure cheap.
BATCH = 40
# input, output tokens per request, for the cost line
USAGE: list[tuple[int, int]] = []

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

# The same question with the book's own style sheet attached. Where both
# spellings are ordinary English — nonbiological/non-biological,
# lawmakers/law-makers — the answer is not a fact about the language but about
# the publisher, and the book's neighbouring compounds are the only witness.
PROMPT_STYLE = PROMPT.replace(
    "Answer with one line per item",
    "Some items carry a note of how THIS book spells its other compounds built\n"
    "on the same elements. Where both spellings are ordinary English — \n"
    "nonbiological and non-biological, lawmakers and law-makers — that note is\n"
    "the deciding evidence: follow the book's own habit.\n\n"
    "Answer with one line per item")


def _house_style(prefix: str, suffix: str, words: set[str],
                 hyphenated: set[str], limit: int = 6) -> list[str]:
    """How this book spells its other compounds on the same two elements.

    "nonbiological" against "non-biological" is not a fact about English — both
    are written — it is a fact about the publisher's style sheet. The book does
    not contain THIS compound (that is what makes it a candidate) but it very
    often contains its neighbours: nonprofit, non-linear, lawmaker, down-payment.
    """
    head, tail = prefix.lower(), suffix.lower()
    found: list[str] = []
    for form in hyphenated:
        parts = form.split("-")
        if parts[0] == head or parts[-1] == tail:
            found.append(form)
    for word in words:
        if len(word) > len(head) + 2 and word.startswith(head):
            found.append(word)
        elif len(word) > len(tail) + 2 and word.endswith(tail):
            found.append(word)
        if len(found) > limit * 4:
            break
    return sorted(set(found), key=len)[:limit]


def harvest(pdf: Path) -> list[dict]:
    """Every hyphen in one PDF that the book's own vocabulary cannot decide."""
    pages = P.read_pages(pdf)
    typo = P.measure_typography(
        [pages[i] for i in P._sample_pages(len(pages), P.TYPOGRAPHY_SAMPLE_PAGES)]
    )
    pages = P._drop_subvisible(pages, typo)
    body = P._strip_furniture(pages, P.find_furniture(pages, typo), typo)
    words, hyphenated = P.build_vocabulary(body)
    seconds = P.second_elements(hyphenated)

    out: list[dict] = []
    for page in body:
        for above, below in zip(page, page[1:]):
            match = P._TRAILING_HYPHEN_RE.search(above.text)
            if not match:
                continue
            tail = re.match(f"[{re.escape(P.FLOW_MARKS)}\\s]*([^\\W\\d_]+)", below.text)
            if not tail:
                continue
            prefix, suffix = match.group(1), tail.group(1)
            # The four questions the rule answers on its own.
            if P._letters(prefix) == 1 or suffix[:1].isupper():
                continue
            if f"{prefix}{suffix}".lower() in words:
                continue
            if f"{prefix}-{suffix}".lower() in hyphenated:
                continue
            out.append({
                "prefix": prefix, "suffix": suffix, "page": above.page,
                "before": " ".join(above.text[: match.start()].split()[-8:]),
                "after": " ".join(below.text[tail.end():].split()[:8]),
                # what `_join_hyphenated` does with it today
                "rule": "keep" if suffix.lower() in seconds else "join",
                # …and how this book spells its OTHER compounds built on the
                # same two elements. Not an answer — the answer is what is
                # missing, by definition — but the house style around it.
                "style": _house_style(prefix, suffix, words, hyphenated),
            })
    return out


def epub_text(path: Path) -> str:
    """The publisher's own words, soft hyphens and line breaks flattened out."""
    from lxml import etree

    from app.epub import safe_read_epub

    parts = []
    for item in documents(safe_read_epub(path)):
        try:
            root = etree.fromstring(item.get_content(), etree.HTMLParser())
        except Exception:
            continue
        if root is not None:
            parts.append(root.xpath("string()"))
    return re.sub(r"[­\s]+", " ", " ".join(parts)).lower()


def label(candidates: list[dict], body: str) -> list[dict]:
    """Answer each candidate from the EPUB, or drop it as unanswered."""
    out = []
    for c in candidates:
        joined = re.escape(f"{c['prefix']}{c['suffix']}".lower())
        hyphen = re.escape(f"{c['prefix']}-{c['suffix']}".lower())
        has_joined = re.search(rf"(?<![\w-]){joined}(?![\w-])", body) is not None
        has_hyphen = re.search(rf"(?<![\w-]){hyphen}(?![\w-])", body) is not None
        if has_joined != has_hyphen:
            out.append({**c, "truth": "join" if has_joined else "keep"})
    return out


def render(items: list[dict], with_style: bool = False) -> str:
    lines = []
    for n, c in enumerate(items, 1):
        line = f'{n}. …{c["before"]} [{c["prefix"]}-{c["suffix"]}] {c["after"]}…'
        if with_style and c.get("style"):
            line += f'\n     (this book also writes: {", ".join(c["style"])})'
        lines.append(line)
    return (PROMPT_STYLE if with_style else PROMPT) + "\n".join(lines)


async def ask(model: str, items: list[dict], *, effort: str = "off",
              max_tokens: int = 4096,
              with_style: bool = False) -> list[str | None]:
    """One request. Returns a verdict per item, or None where none came back."""
    import litellm

    kwargs = dict(model=model, temperature=0.0, max_tokens=max_tokens,
                  messages=[{"role": "user", "content": render(items, with_style)}])
    if effort == "off":
        # Reasoning off, deliberately: the task is a lookup, not a derivation.
        if model.startswith("gemini/"):
            # The app's own lever (app/hyphen_repair._ask): MINIMAL is a 400 on
            # 3.8 Flash, so it gets `low` (D-684).
            from app.translator import _gemini_rejects_minimal
            kwargs["reasoning_effort"] = ("low" if _gemini_rejects_minimal(model)
                                          else "disable")
        elif model.startswith("deepseek/"):
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    elif model.startswith("deepseek/"):
        # DeepSeek's lever travels in extra_body, and its ceiling covers
        # THINKING PLUS ANSWER (D-371) — hence the raised max_tokens.
        kwargs["extra_body"] = {"thinking": {"type": "enabled"},
                                "reasoning_effort": effort}
    else:
        kwargs["reasoning_effort"] = effort
    reply = await litellm.acompletion(**kwargs)
    usage = getattr(reply, "usage", None)
    USAGE.append((getattr(usage, "prompt_tokens", 0) or 0,
                  getattr(usage, "completion_tokens", 0) or 0))
    verdicts: dict[int, str] = {}
    for line in (reply.choices[0].message.content or "").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].rstrip(".").isdigit():
            answer = parts[-1].strip().lower().strip('."')
            if answer in ("join", "keep"):
                verdicts[int(parts[0].rstrip("."))] = answer
    return [verdicts.get(n) for n in range(1, len(items) + 1)]


async def run_model(model: str, facit: list[dict], *, effort: str = "off",
                    max_tokens: int = 4096,
                    with_style: bool = False) -> list[str | None]:
    batches = [facit[i:i + BATCH] for i in range(0, len(facit), BATCH)]
    results = await asyncio.gather(*(ask(model, b, effort=effort,
                                         max_tokens=max_tokens,
                                         with_style=with_style)
                                     for b in batches),
                                   return_exceptions=True)
    out: list[str | None] = []
    for batch, result in zip(batches, results):
        if isinstance(result, Exception):
            print(f"  a batch failed and fell back to the rule: {result}",
                  file=sys.stderr)
            out += [None] * len(batch)
        else:
            out += result
    return out


def load_keys() -> None:
    """The app's own key store, read the way the sidecar would read it."""
    from app.paths import work_dir

    path = Path(work_dir()) / "api_keys.json"
    if not path.exists():
        return
    keys = json.loads(path.read_text())
    for provider, variable in (("anthropic", "ANTHROPIC_API_KEY"),
                               ("openai", "OPENAI_API_KEY"),
                               ("gemini", "GEMINI_API_KEY"),
                               ("deepseek", "DEEPSEEK_API_KEY"),
                               ("mistral", "MISTRAL_API_KEY")):
        if keys.get(provider):
            os.environ[variable] = keys[provider]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", type=Path, help="JSON of [score, pdf, epub]")
    parser.add_argument("--model", help="ask this model; omit to score the rule")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--effort", default="off",
                        help="off (default), low, medium, high")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--style", action="store_true",
                        help="show the book's own spelling of neighbouring compounds")
    args = parser.parse_args()

    facit: list[dict] = []
    for _score, pdf, epub in json.loads(args.pairs.read_text()):
        try:
            candidates = harvest(Path(pdf))
            answered = label(candidates, epub_text(Path(epub)))
        except Exception as exc:
            print(f"  {Path(pdf).name[:40]:40} FAILED {exc}", file=sys.stderr)
            continue
        print(f"  {Path(pdf).name[:40]:40} {len(candidates):4d} undecidable, "
              f"{len(answered):4d} answered by its EPUB", file=sys.stderr)
        facit += answered
        if args.limit and len(facit) >= args.limit:
            facit = facit[: args.limit]
            break

    if not facit:
        print("no ground truth found", file=sys.stderr)
        return 1

    total = len(facit)
    truth = Counter(c["truth"] for c in facit)
    rule_ok = sum(1 for c in facit if c["rule"] == c["truth"])
    print(f"\n{total} decisions with publisher ground truth "
          f"({truth['join']} join, {truth['keep']} keep)")
    print(f"  always join     {truth['join'] / total:6.1%}")
    print(f"  the rule today  {rule_ok / total:6.1%}   ({rule_ok}/{total})")

    if not args.model:
        return 0

    load_keys()
    verdicts = asyncio.run(run_model(args.model, facit,
                                     effort=args.effort,
                                     max_tokens=args.max_tokens,
                                     with_style=args.style))
    fell_back = sum(1 for v in verdicts if v is None)
    model_ok = sum(1 for c, v in zip(facit, verdicts)
                   if (v or c["rule"]) == c["truth"])
    incoming = sum(a for a, _ in USAGE)
    outgoing = sum(b for _, b in USAGE)
    try:
        from app.pricing import compute_cost_usd
        cost = compute_cost_usd({args.model: {"prompt_tokens": incoming,
                                              "completion_tokens": outgoing}})
    except Exception:
        cost = None
    print(f"  {args.model:15.15}  {model_ok / total:6.1%}   ({model_ok}/{total})"
          f"   [{fell_back} fell back to the rule]")
    print(f"  reasoning={args.effort}  {incoming:,} in + {outgoing:,} out"
          + (f" = ${cost:.4f} for {total} decisions" if cost is not None else ""))
    print("\n  what it still gets wrong:")
    for c, v in zip(facit, verdicts):
        if (v or c["rule"]) != c["truth"]:
            print(f"    {c['prefix']}-{c['suffix']:<20} publisher={c['truth']:<5} "
                  f"model={v or c['rule']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
