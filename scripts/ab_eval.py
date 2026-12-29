#!/usr/bin/env python3
"""A/B evaluation harness — pairwise LLM-judge comparison of two translations.

Dev-only measurement tool (never bundled in the sidecar — see libyx-sidecar.spec).
It converts "is config B better than config A?" from opinion into an experiment,
so changes like thinking-mode toggles, judge-model tiers, temperature, quotation
typography (N1), or glossary gender/formality fields (N3) can be validated instead
of guessed. It answers the N13 research question with the pragmatic v1 recommended
there: **LLM-judge only, no COMET/torch dependency.**

What it does
------------
Given two already-translated copies of the SAME book (two run directories that
share one source.epub), it:

  1. Aligns them block-by-block against the source (Libyx's pipeline invariant
     guarantees source, A and B all have identical block counts per chapter —
     `_set_inner_html` never adds/removes blocks; see app/bilingual.py).
  2. Samples ~100-200 matched (source, A, B) paragraph triples across the book.
  3. Asks an LLM judge, per segment, which translation is better on a fixed
     rubric (accuracy · fluency · style/voice · dialogue).
  4. Reports an A-vs-B preference with a bootstrap confidence interval.

Bias mitigations (from the N13 findings — single-trial LLM judging is too noisy)
--------------------------------------------------------------------------------
  * Position swap: every segment is judged in BOTH orders (A first, then B first)
    and the votes averaged — the single most important fix for position bias.
  * Multiple trials per order (majority via a continuous margin score), so the
    judge model must honour `temperature` for the trials to vary (the default
    judge, Mistral Medium, does; Claude Opus/Sonnet-5 strip temperature, so extra trials
    add little there — pick a temperature-honouring judge, ideally a family
    DIFFERENT from both translators to avoid self-enhancement bias).
  * Paired bootstrap over segments for a 95% CI on the mean preference.

This is NOT ground truth — it is a cheap, repeatable signal. Treat a CI that
excludes 0 as "measurable preference", and escalate to human/MQM review when the
CI is inconclusive or the two signals you care about disagree.

Usage
-----
    # Two runs of the same book in the Libyx data dir, by epub_id:
    python3 scripts/ab_eval.py <epub_id_A> <epub_id_B>

    # Or by explicit run-directory path:
    python3 scripts/ab_eval.py /path/to/runA /path/to/runB --label-a sonnet --label-b opus

    # Sanity-check the sample + call count + token estimate, no model calls:
    python3 scripts/ab_eval.py A B --dry-run

    # Stronger judge from a third family, more segments/trials, save full JSON:
    python3 scripts/ab_eval.py A B --judge-model gemini/gemini-2.5-pro \
        --segments 200 --trials 5 --out ab.json

Both inputs must be translations of the *same* source.epub (same block structure),
otherwise segment alignment is meaningless.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from app.epub_backend import Book, documents

# Run as `python3 scripts/ab_eval.py …` from the repo root: put the repo root on
# the path so `import app.*` resolves (scripts/ is not a package).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── Defaults ─────────────────────────────────────────────────────────────────

# The judge must honour `temperature` (so the multi-trial majority works) and not
# reason (no hidden-token cost). gpt-4.1 filled the seat until OpenAI announced its
# shutdown for 2027-01-14; the GPT-5 family strips temperature, so the seat goes to
# Mistral Medium. Results judged by the two are NOT comparable (D-737).
DEFAULT_JUDGE_MODEL = "mistral/mistral-medium-latest"
DEFAULT_SEGMENTS = 100
DEFAULT_TRIALS = 3           # per position order → 2×trials judgments per segment
DEFAULT_MIN_CHARS = 120      # skip headings / one-liners with little signal
DEFAULT_JUDGE_TEMPERATURE = 0.7
DEFAULT_JUDGE_MAX_TOKENS = 512
BOOTSTRAP_RESAMPLES = 5000

# api_keys.json uses provider-name keys; map them to the env vars litellm reads
# (mirrors app/api_key_storage.PROVIDERS + batch_providers.get_api_key).
PROVIDER_TO_ENV: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


# ── API keys ─────────────────────────────────────────────────────────────────


def _load_keys_into_env() -> list[str]:
    """Populate os.environ with provider keys for litellm, without overwriting
    anything already set (Tauri sets them in production; here we read the same
    api_keys.json + project .env the app uses). Returns the env-var names set."""
    set_vars: list[str] = []

    # 1) project-root .env (dev machines / CI) — reuse the app's own reader.
    try:
        from app.api_key_storage import read_env_keys
        for name, value in read_env_keys().items():
            if value and not os.environ.get(name):
                os.environ[name] = value
                set_vars.append(name)
    except Exception:  # noqa: BLE001 — best-effort; api_keys.json may still cover it
        pass

    # 2) api_keys.json in the Libyx data dir (same source calibrate_output_expansion uses).
    try:
        import platformdirs
        base = Path(platformdirs.user_data_dir("Libyx"))
    except Exception:  # noqa: BLE001
        base = Path.home() / "Library" / "Application Support" / "Libyx"
    try:
        raw = json.loads((base / "api_keys.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raw = {}
    for provider, env_var in PROVIDER_TO_ENV.items():
        val = raw.get(provider)
        if val and not os.environ.get(env_var):
            os.environ[env_var] = val
            set_vars.append(env_var)

    return set_vars


# ── Book resolution + block extraction ────────────────────────────────────────


@dataclass(frozen=True)
class BookRef:
    label: str
    source: Path
    chapters: Path
    meta: Path


def resolve_book(arg: str, label: str) -> BookRef:
    """Accept either an epub_id (looked up under WORK_DIR) or a path to a run
    directory. Returns the source.epub / chapters / meta.json locations."""
    p = Path(arg).expanduser()
    if p.is_dir():
        root = p
    else:
        from app.storage import book_paths
        root = book_paths(arg).root
    ref = BookRef(
        label=label,
        source=root / "source.epub",
        chapters=root / "chapters",
        meta=root / "meta.json",
    )
    if not ref.source.exists():
        raise SystemExit(f"error: source.epub not found for {label}: {ref.source}")
    if not ref.chapters.is_dir():
        raise SystemExit(f"error: chapters/ not found for {label}: {ref.chapters}")
    return ref


def _block_texts(xhtml: bytes | str | None) -> list[str]:
    """Ordered plaintext of each block element (p/h*/li/td/blockquote/…), using
    the pipeline's own block notion so counts line up across source/A/B."""
    from app.translator import _find_paragraphs, _parse_xhtml
    if xhtml is None:
        return []
    # lxml rejects a `str` that still carries an XML encoding declaration, so
    # always hand `_parse_xhtml` bytes (the same thing the pipeline passes it).
    if isinstance(xhtml, str):
        xhtml = xhtml.encode("utf-8")
    root = _parse_xhtml(xhtml)
    if root is None:
        return []
    out: list[str] = []
    for el in _find_paragraphs(root):
        text = "".join(el.itertext())
        out.append(re.sub(r"\s+", " ", text).strip())
    return out


@dataclass(frozen=True)
class Segment:
    chapter: str
    block_idx: int
    source: str
    a: str
    b: str


def _read_target_language(*refs: BookRef) -> str:
    for ref in refs:
        try:
            meta = json.loads(ref.meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        lang = (meta.get("target_language") or "").strip()
        if lang:
            return lang
    return "the target language"


def collect_segments(book_a: BookRef, book_b: BookRef, *, min_chars: int) -> list[Segment]:
    """Align source/A/B block-by-block per chapter and return eligible triples.

    A segment is eligible when: the chapter exists in both A and B, source/A/B
    have matching block counts (Libyx invariant — else the chapter is skipped
    with a warning), the source block is at least `min_chars`, and A and B differ
    (identical renderings carry no A-vs-B signal)."""

    from app.epub import safe_read_epub
    from app.storage import safe_id

    book = safe_read_epub(book_a.source)
    segments: list[Segment] = []
    skipped_missing = 0
    skipped_mismatch = 0

    for item in documents(book):
        sid = safe_id(item.get_id())
        a_path = book_a.chapters / f"{sid}.xhtml"
        b_path = book_b.chapters / f"{sid}.xhtml"
        if not a_path.exists() or not b_path.exists():
            skipped_missing += 1
            continue

        src_blocks = _block_texts(item.get_content())
        a_blocks = _block_texts(a_path.read_bytes())
        b_blocks = _block_texts(b_path.read_bytes())
        if not (len(src_blocks) == len(a_blocks) == len(b_blocks)):
            skipped_mismatch += 1
            continue

        name = item.get_name()
        for idx, (s, a, b) in enumerate(zip(src_blocks, a_blocks, b_blocks)):
            if len(s) < min_chars:
                continue
            if a == b:
                continue
            segments.append(Segment(chapter=name, block_idx=idx, source=s, a=a, b=b))

    if skipped_missing:
        print(f"[info] {skipped_missing} chapter(s) missing in one side — skipped",
              file=sys.stderr)
    if skipped_mismatch:
        print(f"[warn] {skipped_mismatch} chapter(s) had mismatched block counts "
              "(different source?) — skipped", file=sys.stderr)
    return segments


def sample_segments(segments: list[Segment], n: int, seed: int) -> list[Segment]:
    """Uniform random sample of `n` segments (deterministic given `seed`)."""
    if len(segments) <= n:
        return list(segments)
    rng = random.Random(seed)
    return rng.sample(segments, n)


# ── Judge ──────────────────────────────────────────────────────────────────────

_JUDGE_SYSTEM = (
    "You are an expert literary-translation evaluator. You will see a SOURCE "
    "passage (English) and two candidate translations into {lang}, labelled "
    "Translation 1 and Translation 2. Decide which is the better translation, "
    "judging on: accuracy (meaning preserved, no mistranslation/omission/"
    "addition), fluency (natural, idiomatic {lang} prose — not translationese), "
    "style & voice (tone and register faithful to the source), and dialogue "
    "naturalness. Base the decision only on the text shown. If they are "
    "genuinely equal, answer \"tie\" — do not invent a preference.\n\n"
    "Respond with ONLY a JSON object, no other text:\n"
    '{{"winner": "1" | "2" | "tie", "reason": "<one short sentence>"}}'
)


def _judge_user_prompt(source: str, t1: str, t2: str) -> str:
    return (
        f"SOURCE:\n{source}\n\n"
        f"Translation 1:\n{t1}\n\n"
        f"Translation 2:\n{t2}\n\n"
        "Which translation is better? Reply with the JSON object only."
    )


_VERDICT_RE = re.compile(r'"winner"\s*:\s*"(1|2|tie)"', re.IGNORECASE)


def parse_verdict(text: str | None) -> str | None:
    """Extract "1" / "2" / "tie" from a judge reply, tolerating markdown fences
    or stray prose around the JSON. Returns None if no verdict is found."""
    if not text:
        return None
    m = _VERDICT_RE.search(text)
    if m:
        return m.group(1).lower()
    # Last-ditch: a bare token on its own (some models ignore the JSON ask).
    stripped = text.strip().strip("`").strip().lower()
    if stripped in ("1", "2", "tie"):
        return stripped
    return None


async def _judge_once(
    model: str, lang: str, source: str, t1: str, t2: str,
    *, temperature: float, sem: asyncio.Semaphore,
) -> str | None:
    """One judge call for a specific (t1, t2) ordering. Returns "1"/"2"/"tie"/None."""
    from app.translator import _acompletion_with_backoff
    async with sem:
        try:
            resp = await _acompletion_with_backoff(
                "ab_eval_judge",
                model=model,
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM.format(lang=lang)},
                    {"role": "user", "content": _judge_user_prompt(source, t1, t2)},
                ],
                temperature=temperature,
                max_tokens=DEFAULT_JUDGE_MAX_TOKENS,
            )
        except Exception as exc:  # noqa: BLE001 — a dead judge call drops the vote
            print(f"[warn] judge call failed: {exc}", file=sys.stderr)
            return None
    try:
        content = resp.choices[0].message.content
    except (AttributeError, IndexError, KeyError):
        return None
    return parse_verdict(content)


@dataclass
class SegmentResult:
    segment: Segment
    a_votes: int
    b_votes: int
    tie_votes: int
    failed: int = 0

    @property
    def total(self) -> int:
        return self.a_votes + self.b_votes + self.tie_votes

    @property
    def score(self) -> float:
        """Continuous preference in [-1, 1]: +1 all-A, -1 all-B, 0 all-tie.
        Ties sit in the denominator so they damp the margin toward 0."""
        if self.total == 0:
            return 0.0
        return (self.a_votes - self.b_votes) / self.total


async def judge_segment(
    seg: Segment, model: str, lang: str,
    *, trials: int, temperature: float, sem: asyncio.Semaphore,
) -> SegmentResult:
    """Judge one segment in both orders × `trials`, tallying votes for A/B/tie.

    Order "AB": position1=A, position2=B → verdict "1"→A, "2"→B.
    Order "BA": position1=B, position2=A → verdict "1"→B, "2"→A.
    """
    tasks = []
    orders: list[str] = []
    for _ in range(trials):
        tasks.append(_judge_once(model, lang, seg.source, seg.a, seg.b,
                                 temperature=temperature, sem=sem))
        orders.append("AB")
        tasks.append(_judge_once(model, lang, seg.source, seg.b, seg.a,
                                 temperature=temperature, sem=sem))
        orders.append("BA")

    verdicts = await asyncio.gather(*tasks)
    a = b = tie = failed = 0
    for order, v in zip(orders, verdicts):
        if v is None:
            failed += 1
        elif v == "tie":
            tie += 1
        elif (order == "AB" and v == "1") or (order == "BA" and v == "2"):
            a += 1
        else:
            b += 1
    return SegmentResult(segment=seg, a_votes=a, b_votes=b, tie_votes=tie, failed=failed)


# ── Statistics (pure) ──────────────────────────────────────────────────────────


def bootstrap_ci(
    scores: list[float], *, resamples: int, seed: int, alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Paired bootstrap over per-segment scores → (mean, lo, hi) at 1-alpha.

    Resamples segments with replacement `resamples` times and takes the mean each
    time; the CI is the empirical percentile interval. `mean` is the point
    estimate on the original sample."""
    if not scores:
        return 0.0, 0.0, 0.0
    n = len(scores)
    mean = sum(scores) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += scores[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int((alpha / 2) * resamples)]
    hi = means[min(resamples - 1, int((1 - alpha / 2) * resamples))]
    return mean, lo, hi


def summarize_results(
    results: list[SegmentResult], *, seed: int,
) -> dict:
    """Aggregate per-segment results into headline numbers + bootstrap CI."""
    scores = [r.score for r in results]
    a_pref = sum(1 for r in results if r.score > 0)
    b_pref = sum(1 for r in results if r.score < 0)
    ties = sum(1 for r in results if r.score == 0)
    decisive = a_pref + b_pref
    mean, lo, hi = bootstrap_ci(scores, resamples=BOOTSTRAP_RESAMPLES, seed=seed)
    significant = lo > 0 or hi < 0
    return {
        "segments": len(results),
        "a_preferred": a_pref,
        "b_preferred": b_pref,
        "ties": ties,
        "a_win_rate_decisive": (a_pref / decisive) if decisive else None,
        "mean_preference": mean,   # >0 favours A, <0 favours B
        "ci95": [lo, hi],
        "significant": significant,
        "judge_failures": sum(r.failed for r in results),
    }


# ── Run ────────────────────────────────────────────────────────────────────────


async def run(args: argparse.Namespace) -> int:
    book_a = resolve_book(args.book_a, args.label_a or "A")
    book_b = resolve_book(args.book_b, args.label_b or "B")
    lang = _read_target_language(book_a, book_b)

    segments = collect_segments(book_a, book_b, min_chars=args.min_chars)
    if not segments:
        print("error: no eligible segments — are these two translations of the "
              "same source, and do the chapters/ dirs overlap?", file=sys.stderr)
        return 2

    sample = sample_segments(segments, args.segments, args.seed)
    n_calls = len(sample) * 2 * args.trials
    approx_in = sum(len(s.source) + len(s.a) + len(s.b) for s in sample) // 4 * 2 * args.trials
    approx_in += n_calls * 200  # rubric/system overhead

    print(f"\nA/B evaluation — {book_a.label} (A) vs {book_b.label} (B), target: {lang}")
    print(f"  eligible segments : {len(segments)}  (differing, ≥{args.min_chars} chars)")
    print(f"  sampled           : {len(sample)}  (seed {args.seed})")
    print(f"  judge model       : {args.judge_model}  (temp {args.judge_temperature})")
    print(f"  plan              : {len(sample)} × 2 orders × {args.trials} trials "
          f"= {n_calls} judge calls")
    print(f"  est. tokens       : ~{approx_in:,} in / ~{n_calls * 150:,} out\n")

    if args.dry_run:
        print("[dry-run] no model calls made.")
        return 0

    keys = _load_keys_into_env()
    print(f"[info] provider keys available: "
          f"{', '.join(sorted(keys)) or 'none found — expect auth errors'}\n")

    sem = asyncio.Semaphore(args.concurrency)
    tasks = [
        judge_segment(seg, args.judge_model, lang,
                      trials=args.trials, temperature=args.judge_temperature, sem=sem)
        for seg in sample
    ]
    results: list[SegmentResult] = []
    done = 0
    for coro in asyncio.as_completed(tasks):
        results.append(await coro)
        done += 1
        if done % 10 == 0 or done == len(tasks):
            print(f"  judged {done}/{len(tasks)} segments", file=sys.stderr)

    summary = summarize_results(results, seed=args.seed)
    _print_summary(book_a, book_b, args, summary)

    if args.out:
        payload = {
            "book_a": {"label": book_a.label, "arg": args.book_a},
            "book_b": {"label": book_b.label, "arg": args.book_b},
            "target_language": lang,
            "judge_model": args.judge_model,
            "judge_temperature": args.judge_temperature,
            "trials": args.trials,
            "seed": args.seed,
            "summary": summary,
            "segments": [
                {
                    "chapter": r.segment.chapter,
                    "block_idx": r.segment.block_idx,
                    "a_votes": r.a_votes, "b_votes": r.b_votes,
                    "tie_votes": r.tie_votes, "failed": r.failed,
                    "score": r.score,
                    "source": r.segment.source,
                    "a": r.segment.a,
                    "b": r.segment.b,
                }
                for r in results
            ],
        }
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"\nWrote {args.out}", file=sys.stderr)

    return 0


def _print_summary(book_a: BookRef, book_b: BookRef, args, summary: dict) -> None:
    la, lb = book_a.label, book_b.label
    mean = summary["mean_preference"]
    lo, hi = summary["ci95"]
    print("\n" + "=" * 60)
    print(f"RESULT — {la} (A) vs {lb} (B), n={summary['segments']}")
    print("=" * 60)
    print(f"  {la} preferred : {summary['a_preferred']}")
    print(f"  {lb} preferred : {summary['b_preferred']}")
    print(f"  ties           : {summary['ties']}")
    if summary["a_win_rate_decisive"] is not None:
        wr = summary["a_win_rate_decisive"]
        print(f"  {la} win-rate among decisive : {wr:.1%}")
    print(f"\n  mean preference : {mean:+.3f}   "
          f"(>0 favours {la}, <0 favours {lb}; range −1…+1)")
    print(f"  95% CI          : [{lo:+.3f}, {hi:+.3f}]")
    if summary["significant"]:
        winner = la if mean > 0 else lb
        print(f"  → CI excludes 0: measurable preference for {winner}.")
    else:
        print("  → CI includes 0: no measurable preference at this sample size.")
    if summary["judge_failures"]:
        print(f"\n  [{summary['judge_failures']} judge call(s) failed and were dropped]")
    print("\n  Reminder: LLM-judge is a signal, not ground truth. For a close or "
          "\n  high-stakes call, escalate to human/MQM review.")


def main(argv: list[str] | None = None) -> int:
    import warnings
    warnings.filterwarnings("ignore", message=".*incorrectly ignores the root element.*")

    ap = argparse.ArgumentParser(
        prog="python3 scripts/ab_eval.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("book_a", help="epub_id or run-dir path for translation A")
    ap.add_argument("book_b", help="epub_id or run-dir path for translation B")
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                    help=f"litellm model id for the judge (default {DEFAULT_JUDGE_MODEL}); "
                         "pick a family different from both translators")
    ap.add_argument("--segments", type=int, default=DEFAULT_SEGMENTS,
                    help=f"segments to sample (default {DEFAULT_SEGMENTS})")
    ap.add_argument("--trials", type=int, default=DEFAULT_TRIALS,
                    help=f"trials per position order (default {DEFAULT_TRIALS})")
    ap.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS,
                    help=f"skip source blocks shorter than this (default {DEFAULT_MIN_CHARS})")
    ap.add_argument("--judge-temperature", type=float, default=DEFAULT_JUDGE_TEMPERATURE,
                    help=f"judge sampling temperature (default {DEFAULT_JUDGE_TEMPERATURE}); "
                         "must be >0 for multiple trials to vary")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="max concurrent judge calls (default 8; per-provider "
                         "semaphores in the translator apply on top)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (default 0)")
    ap.add_argument("--label-a", default=None, help="human label for A")
    ap.add_argument("--label-b", default=None, help="human label for B")
    ap.add_argument("--out", default=None, help="write full JSON results to this path")
    ap.add_argument("--dry-run", action="store_true",
                    help="sample + print the plan and token estimate, no model calls")
    args = ap.parse_args(argv)

    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
