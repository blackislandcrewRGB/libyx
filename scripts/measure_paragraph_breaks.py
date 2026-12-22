#!/usr/bin/env python3
"""Can a model decide the paragraph breaks the geometry cannot?

`app/pdf_extract._starts_paragraph` opens a paragraph when the white space
between two lines exceeds the book's own `para_gap`. Near that threshold the
answer is a coin flip: one passage of a magazine is set on a looser lead than
the rest, reads 1.8 and 2.0pt against a threshold of 1.6, and gets cut in three.
The alternative reading was measured and agrees with this one on 100% of the
issue's openings, so there is nothing left to trade.

**Ground truth is not hand-labelled.** The same book as a real EPUB has the
publisher's own paragraphing. For each near-threshold pair we ask where the
publisher put the boundary: inside one paragraph (join) or between two (break).

    .venv/bin/python scripts/measure_paragraph_breaks.py pairs.json \
        --model gemini/gemini-3.1-flash-lite

Without --model it reports the rule alone, costs nothing and needs no key.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.disable(logging.CRITICAL)
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

from app import pdf_extract as P  # noqa: E402
from app.epub_backend import documents

# How far either side of the threshold counts as undecidable. Read off the
# distribution rather than chosen: over six books the gaps pile up at 0.6-0.7x
# the threshold — that is ordinary leading, 64,502 of them — and then all but
# vanish until a clear paragraph gap well above it. The band between is where
# the rule is guessing, and it is where the magazine's own worst case sits, at
# 1.13x and 1.25x. A wider band measures the easy cases and says nothing:
# 0.6-1.8 collected 138,511 pairs, of which 92% are the same answer.
NEAR_LOW, NEAR_HIGH = 0.8, 1.6
# Words of each side used to find the pair again in the EPUB. Long enough to be
# unique in a book, short enough to survive a line the extractor read slightly
# differently.
ANCHOR = 6
BATCH = 30

PROMPT = """Below are pairs of consecutive lines from a book. The printer's \
spacing between them is ambiguous, so it cannot be seen from the page whether \
the second line CONTINUES the paragraph or STARTS a new one. Decide from the \
language.

"join"  — one paragraph. The second line carries on the same sentence or the
          same thought: it completes a clause, continues a list, or follows on
          from a sentence that plainly has not finished with its subject.
"break" — a new paragraph. The second line opens a new subject, a new speaker,
          a new scene or a new step in the argument.

Dialogue almost always breaks: a new speaker is a new paragraph. A line \
beginning mid-sentence, or with a lower-case word, or with "and", "but", "which", \
"that" almost always joins.

Answer with one line per item: the item number, a space, and join or break. \
Nothing else.

"""


def normalise(text: str) -> str:
    """Down to letters and single spaces, so two readings of a line can meet."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("­", "").replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^\w\s']", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def harvest(pdf: Path) -> list[dict]:
    """Line pairs whose gap sits too near the threshold to decide."""
    pages = P.read_pages(pdf)
    typo = P.measure_typography(
        [pages[i] for i in P._sample_pages(len(pages), P.TYPOGRAPHY_SAMPLE_PAGES)]
    )
    if "gap" not in typo.signals or not typo.para_gap:
        return []
    pages = P._drop_subvisible(pages, typo)
    body = P._strip_furniture(pages, P.find_furniture(pages, typo), typo)

    out: list[dict] = []
    for page in body:
        for above, below in zip(page, page[1:]):
            # A frame change is a different question — the gap there is a jump
            # between coordinate systems, and `_crosses_column` owns it.
            if P._changes_frame(above, below, typo):
                continue
            # So is a change of size or face: those are decided, not guessed.
            if P._starts_paragraph(above, below, typo) != (
                    P._leading_gap(above, below) > typo.para_gap):
                continue
            gap = P._leading_gap(above, below)
            share = gap / typo.para_gap
            if not (NEAR_LOW <= share <= NEAR_HIGH):
                continue
            out.append({
                "above": " ".join(above.text.split()[-ANCHOR:]),
                "below": " ".join(below.text.split()[:ANCHOR]),
                "share": round(share, 2),
                # what the rule does with it today
                "rule": "break" if gap > typo.para_gap else "join",
            })
    return out


def epub_paragraphs(path: Path) -> list[str]:
    from lxml import etree

    from app.epub import safe_read_epub
    from app.translator import _find_paragraphs

    out = []
    for item in documents(safe_read_epub(path)):
        try:
            root = etree.fromstring(item.get_content(), etree.HTMLParser())
        except Exception:
            continue
        if root is None:
            continue
        for element in _find_paragraphs(root):
            text = normalise(element.xpath("string()"))
            if text:
                out.append(text)
    return out


def label(candidates: list[dict], paragraphs: list[str]) -> list[dict]:
    """Where did the publisher put the boundary? Unanswered candidates go.

    A pair counts only when its two halves are found ONCE between them: twice
    and we cannot tell which occurrence the PDF meant.
    """
    joined_index = "\n".join(paragraphs)
    out = []
    for c in candidates:
        above, below = normalise(c["above"]), normalise(c["below"])
        if len(above) < 12 or len(below) < 12:
            continue
        # inside one paragraph: the two run together with a single space
        run_on = f"{above} {below}"
        # across a boundary: one paragraph ends here, the next starts there
        across = f"{above}\n{below}"
        n_join = joined_index.count(run_on)
        n_break = joined_index.count(across)
        if n_join == 1 and n_break == 0:
            out.append({**c, "truth": "join"})
        elif n_break == 1 and n_join == 0:
            out.append({**c, "truth": "break"})
    return out


def render(items: list[dict]) -> str:
    lines = [f'{n}. …{c["above"]} ||| {c["below"]}…' for n, c in enumerate(items, 1)]
    return PROMPT + "\n".join(lines)


def parse(reply: str, count: int) -> list[str | None]:
    verdicts: dict[int, str] = {}
    for line in reply.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].rstrip(".").isdigit():
            answer = parts[-1].strip().lower().strip('."')
            if answer in ("join", "break"):
                verdicts[int(parts[0].rstrip("."))] = answer
    return [verdicts.get(n) for n in range(1, count + 1)]


async def ask(model: str, items: list[dict]) -> list[str | None]:
    import litellm

    kwargs: dict = dict(model=model, temperature=0.0, max_tokens=2048,
                        messages=[{"role": "user", "content": render(items)}])
    if model.startswith("gemini/"):
        kwargs["reasoning_effort"] = "disable"
    reply = await litellm.acompletion(**kwargs)
    return parse(reply.choices[0].message.content or "", len(items))


def load_keys() -> None:
    from app.paths import work_dir

    path = Path(work_dir()) / "api_keys.json"
    if not path.exists():
        return
    keys = json.loads(path.read_text())
    for provider, variable in (("gemini", "GEMINI_API_KEY"),
                               ("openai", "OPENAI_API_KEY"),
                               ("anthropic", "ANTHROPIC_API_KEY"),
                               ("deepseek", "DEEPSEEK_API_KEY"),
                               ("mistral", "MISTRAL_API_KEY")):
        if keys.get(provider):
            os.environ[variable] = keys[provider]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()

    if args.cache and args.cache.exists():
        facit = json.loads(args.cache.read_text())
    else:
        facit = []
        for _score, pdf, epub in json.loads(args.pairs.read_text()):
            try:
                found = label(harvest(Path(pdf)), epub_paragraphs(Path(epub)))
            except Exception as exc:
                print(f"  {Path(pdf).name[:40]:40} FAILED {exc}", file=sys.stderr)
                continue
            print(f"  {Path(pdf).name[:40]:40} {len(found):4d} answered",
                  file=sys.stderr)
            facit += found
        if args.cache:
            args.cache.write_text(json.dumps(facit, ensure_ascii=False))

    if not facit:
        print("no ground truth found", file=sys.stderr)
        return 1
    total = len(facit)
    truth = Counter(c["truth"] for c in facit)
    rule_ok = sum(1 for c in facit if c["rule"] == c["truth"])
    majority = max(truth.values()) / total
    print(f"\n{total} near-threshold breaks with publisher ground truth "
          f"({truth['join']} join, {truth['break']} break)")
    print(f"  always the majority  {majority:6.1%}")
    print(f"  the rule today       {rule_ok / total:6.1%}   ({rule_ok}/{total})")
    if not args.model:
        return 0

    load_keys()
    batches = [facit[i:i + BATCH] for i in range(0, len(facit), BATCH)]

    async def run_all():
        return await asyncio.gather(*(ask(args.model, b) for b in batches),
                                    return_exceptions=True)

    results = asyncio.run(run_all())
    verdicts: list[str | None] = []
    for batch, result in zip(batches, results):
        verdicts += ([None] * len(batch) if isinstance(result, BaseException)
                     else result)
    model_ok = sum(1 for c, v in zip(facit, verdicts)
                   if (v or c["rule"]) == c["truth"])
    fell_back = sum(1 for v in verdicts if v is None)
    print(f"  {args.model:19.19} {model_ok / total:6.1%}   ({model_ok}/{total})"
          f"   [{fell_back} fell back]")
    print("\n  a sample of what it still gets wrong:")
    shown = 0
    for c, v in zip(facit, verdicts):
        if (v or c["rule"]) != c["truth"] and shown < 10:
            shown += 1
            print(f"    gap={c['share']:.2f}x publisher={c['truth']:<5} "
                  f"model={v or c['rule']:<5} …{c['above'][-40:]} ||| "
                  f"{c['below'][:40]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
