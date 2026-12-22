#!/usr/bin/env python3
"""What each reasoning level costs on the POLISH pass.

Reasoning tokens have no price of their own — they are billed as output
tokens, at the model's normal output rate (`app/pricing.py:209`). On
`gpt-5.6-sol` that rate is $30/Mtok, six times its own input rate, so the
whole cost curve of a reasoning level is "how many hidden thinking tokens
does it produce before the visible answer". That number is already in
`completion_tokens` — the SDK folds reasoning into it — so this probe needs
no new instrumentation. It runs the real polish call at each level and reads
the number Libyx already records.

Do NOT assume the levels are ordered the way they read. Session 210 measured
the glossary path and found `reasoning_effort="low"` is a FLOOR on Gemini, not
a ceiling: it turns thinking on at a low level rather than trimming it down,
and `low` cost 6x more than the provider default on gemini-3.6-flash. That is
why `none` is in the default level set — the cheapest outcome here may be a
level the codebase does not currently send. See
`translator._extraction_thinking_kwargs` for that table.

Scope: models that take `reasoning_effort` (OpenAI o-series + GPT-5.x, and
Gemini). Anthropic's lever is a differently-shaped `thinking` block and Opus
4.8's `effort` cannot be threaded through the pinned litellm at all, so this
probe refuses those models rather than guessing.

SAFETY
------
  * Never writes inside WORK_DIR. It reads chapters and asserts its output
    directory is outside the library before doing anything.
  * SPENDS REAL MONEY. Dry-run is the default: it prints the plan and a cost
    ceiling and exits. `--run` is required to make network calls.
  * Persists every result to JSONL as it goes, BEFORE any scoring — session
    203 lost two runs' evidence to a scorer that ran on discarded output.
    `--score-only <file>` re-reads that JSONL and reprints the table.

USAGE
-----
    python3 scripts/diag/reasoning_effort_cost.py --list
    python3 scripts/diag/reasoning_effort_cost.py --book <epub_id> --model gpt-5.6-sol
    python3 scripts/diag/reasoning_effort_cost.py --book <epub_id> --model gpt-5.6-sol --run
    python3 scripts/diag/reasoning_effort_cost.py --score-only out/probe-....jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

# Levels worth measuring.
#
#   "default"  — what Libyx sends TODAY. On OpenAI reasoning models that is
#                reasoning_effort='low', pinned by _openai_reasoning_effort;
#                on Gemini it is whatever _gemini_low_thinking sets. This is
#                the baseline every other arm is measured against.
#   "provider"  — the pin REMOVED, so the provider's own default applies
#                (medium on GPT-5.x). Not reachable from the app today, and
#                the arm D-278 showed can be *cheaper* than an explicit level:
#                on gemini-3.6-flash the provider default cost 6x less than
#                'low'. Without this arm you cannot tell whether Libyx's pin
#                is saving money or spending it.
#   the rest    — explicit levels, in the order they read.
DEFAULT_LEVELS = ("default", "provider", "none", "low", "medium", "high")

# How many chapters, and how they are chosen: shortest / median / longest of
# the book, so a multiplier that scales with input length shows up as a spread
# rather than hiding in a single sample.
DEFAULT_CHAPTERS = 3


@dataclass
class Cell:
    """One (chapter, level, repeat) measurement. Serialised verbatim to JSONL."""
    book: str
    chapter: str
    chapter_chars: int
    model: str
    level: str
    repeat: int
    ok: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_tokens: int = 0
    calls: int = 0
    seconds: float = 0.0
    cost_usd: float | None = None
    error: str = ""
    by_model: dict = field(default_factory=dict)


# ── Library access (read-only) ─────────────────────────────────────────────

def _work_dir() -> Path:
    from app.paths import work_dir
    return Path(work_dir())


def _books(work: Path) -> list[tuple[str, int, str]]:
    """(epub_id, translated-chapter count, title) for every usable book."""
    out = []
    for d in sorted(p for p in work.iterdir() if p.is_dir()):
        chapters = list((d / "chapters").glob("*.xhtml"))
        if not chapters:
            continue
        title = ""
        meta = d / "meta.json"
        if meta.exists():
            try:
                title = json.loads(meta.read_text()).get("title") or ""
            except Exception:
                pass
        out.append((d.name, len(chapters), title))
    return out


def _pick_chapters(book_dir: Path, n: int) -> list[Path]:
    """Shortest, median and longest PROSE chapter — see DEFAULT_CHAPTERS.

    Front and back matter must be excluded or the probe measures the wrong
    thing: a table of contents and a 46 kB index are both "chapters" on disk,
    and polish treats neither like prose. `chapter_is_non_translatable` is the
    canonical filter the pipeline itself uses, so the probe borrows it rather
    than inventing a name heuristic.
    """
    from app.epub import chapter_is_non_translatable

    # The book's own record of what it passed through untranslated. Chapter
    # names there are hrefs ("Text/contents.xhtml") while files on disk are
    # named from the manifest id ("contents_98bf7d.xhtml"), so the two are
    # matched on the basename stem — good enough for picking a probe, and it
    # catches what the epub:type check alone misses (the marker is stripped
    # from written chapters, C1's mechanism).
    skipped_stems: set[str] = set()
    for name in ("production_summary.json", "polish_summary.json"):
        p = book_dir / name
        if not p.exists():
            continue
        try:
            for href in json.loads(p.read_text()).get("skipped_chapters") or []:
                skipped_stems.add(Path(str(href)).stem.lower())
        except Exception:
            pass

    files = sorted((book_dir / "chapters").glob("*.xhtml"), key=lambda p: p.stat().st_size)
    files = [f for f in files if f.stat().st_size > 2_000]
    prose = []
    for f in files:
        stem = f.stem.rsplit("_", 1)[0].lower()
        if stem in skipped_stems:
            continue
        try:
            skip, _reason = chapter_is_non_translatable(f.read_bytes(), filename=f.name)
        except Exception:
            skip = False
        if not skip:
            prose.append(f)
    files = prose or files
    if not files:
        return []
    if n >= len(files):
        return files
    if n == 1:
        return [files[len(files) // 2]]
    idx = [round(i * (len(files) - 1) / (n - 1)) for i in range(n)]
    return [files[i] for i in sorted(set(idx))]


def _book_settings(book_dir: Path) -> tuple[str, str, dict | None]:
    """(target_language, intensity, glossary) as the book was actually run."""
    target, intensity = "Swedish", "standard"
    for name in ("polish_summary.json", "production_summary.json"):
        p = book_dir / name
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        intensity = d.get("intensity") or intensity
        break
    meta = book_dir / "meta.json"
    if meta.exists():
        try:
            target = json.loads(meta.read_text()).get("target_language") or target
        except Exception:
            pass
    glossary = None
    gp = book_dir / "glossary.json"
    if gp.exists():
        try:
            glossary = json.loads(gp.read_text())
        except Exception:
            glossary = None
    return target, intensity, glossary


# ── The effort override ────────────────────────────────────────────────────

def _install_effort(level: str):
    """Patch the choke points every translate/polish call passes through.

    Two of them, because the levers live in different places:

      * `_translate_thinking_kwargs(model)` is merged into the request kwargs
        by `_post_blocks_to_llm`, and the OpenAI normaliser downstream uses
        `setdefault` — so a value injected here wins over Libyx's pinned 'low'.
      * `_openai_reasoning_effort(model)` is that pin. The "provider" arm has
        to neutralise it, since `setdefault` means you cannot remove a value
        by injecting one.

    Returns a restore token. `level == "default"` patches nothing.
    """
    from app import translator
    token = (translator._translate_thinking_kwargs,
             translator._openai_reasoning_effort)
    if level == "default":
        return token

    if level == "provider":
        # Send no reasoning_effort at all and let the provider decide.
        translator._openai_reasoning_effort = lambda model: None
        original_kw = token[0]

        def unpinned(model: str) -> dict:
            kw = dict(original_kw(model))
            kw.pop("reasoning_effort", None)
            return kw

        translator._translate_thinking_kwargs = unpinned
        return token

    original_kw = token[0]

    def patched(model: str) -> dict:
        kw = dict(original_kw(model))
        kw["reasoning_effort"] = level
        return kw

    translator._translate_thinking_kwargs = patched
    return token


def _restore_effort(token) -> None:
    from app import translator
    translator._translate_thinking_kwargs, translator._openai_reasoning_effort = token


def _supports_effort(model: str) -> tuple[bool, str]:
    from app import translator
    if translator._openai_uses_max_completion_tokens(model):
        return True, ""
    if "gemini" in model:
        return True, ""
    if "claude" in model or "anthropic" in model:
        return False, (
            "Anthropic's lever is a `thinking` block, not reasoning_effort, and "
            "Opus 4.8's `effort` cannot be threaded through the pinned litellm "
            "1.83.14 at all. Measuring it needs a different probe."
        )
    return False, f"{model} is not a reasoning model — there is no level to vary."


# ── Running one cell ───────────────────────────────────────────────────────

async def _run_cell(
    *, book: str, chapter: Path, model: str, level: str, repeat: int,
    target_language: str, intensity: str, glossary: dict | None,
) -> Cell:
    from app.translator import polish_chapter_blocks
    from app.usage_aggregator import UsageAggregator, set_current_aggregator

    xhtml = chapter.read_bytes()
    cell = Cell(
        book=book, chapter=chapter.name, chapter_chars=len(xhtml),
        model=model, level=level, repeat=repeat, ok=False,
    )

    agg = UsageAggregator()
    set_current_aggregator(agg)
    original = _install_effort(level)
    t0 = time.monotonic()
    try:
        await polish_chapter_blocks(
            xhtml_bytes=xhtml,
            target_language=target_language,
            intensity=intensity,
            model=model,
            glossary=glossary,
        )
        cell.ok = True
    except Exception as exc:                                  # noqa: BLE001
        cell.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        _restore_effort(original)
        set_current_aggregator(None)
    cell.seconds = round(time.monotonic() - t0, 1)

    snap = agg.snapshot()
    cell.by_model = snap
    for bucket in snap.values():
        cell.prompt_tokens += int(bucket.get("prompt_tokens", 0) or 0)
        cell.completion_tokens += int(bucket.get("completion_tokens", 0) or 0)
        cell.cache_read_tokens += int(bucket.get("cache_read_input_tokens", 0) or 0)
        cell.calls += int(bucket.get("calls", 0) or 0)
    try:
        from app.pricing import compute_cost_usd
        cell.cost_usd = round(compute_cost_usd(snap), 6)
    except Exception:
        cell.cost_usd = None

    # polish_chapter_blocks never raises — a zero-call cell means the provider
    # refused this level, which is a finding, not a crash.
    if cell.ok and cell.calls == 0:
        cell.ok = False
        cell.error = cell.error or "no LLM calls recorded — level likely rejected"
    return cell


# ── Scoring ────────────────────────────────────────────────────────────────

def _table(cells: list[Cell]) -> None:
    from app.pricing import PRICING, normalize_model_name

    good = [c for c in cells if c.ok and c.completion_tokens]
    if not good:
        print("\nNo successful cells to score.")
        for c in cells:
            if c.error:
                print(f"   {c.level:8} {c.chapter:28} {c.error}")
        return

    levels, by_level = [], {}
    for c in good:
        by_level.setdefault(c.level, []).append(c)
        if c.level not in levels:
            levels.append(c.level)

    baseline = None
    for candidate in ("default", "low"):
        if candidate in by_level:
            baseline = statistics.median(
                c.completion_tokens for c in by_level[candidate])
            base_name = candidate
            break

    print(f"\n{'level':>9} {'cells':>6} {'out tok (median)':>17} {'x base':>8} "
          f"{'in tok':>9} {'$/chapter':>10} {'sec':>6}")
    print("-" * 72)
    rows = []
    for lvl in levels:
        cs = by_level[lvl]
        out = statistics.median(c.completion_tokens for c in cs)
        inp = statistics.median(c.prompt_tokens for c in cs)
        cost = [c.cost_usd for c in cs if c.cost_usd is not None]
        med_cost = statistics.median(cost) if cost else float("nan")
        secs = statistics.median(c.seconds for c in cs)
        mult = (out / baseline) if baseline else float("nan")
        rows.append((lvl, med_cost))
        print(f"{lvl:>9} {len(cs):>6} {out:>17,.0f} {mult:>7.2f}x {inp:>9,.0f} "
              f"{med_cost:>10.3f} {secs:>6.0f}")

    if baseline:
        print(f"\n  x base is relative to '{base_name}'.")
    model = good[0].model
    p = PRICING.get(normalize_model_name(model))
    if p:
        print(f"  {model}: ${p.input_per_mtok}/Mtok in, ${p.output_per_mtok}/Mtok out")
    print("\n  extrapolated to a 20-chapter book:")
    for lvl, med_cost in rows:
        if med_cost == med_cost:                              # not NaN
            print(f"     {lvl:>9}  ${med_cost * 20:>7.2f}")

    spread = [c for c in good if len(by_level.get(c.level, [])) > 1]
    if spread:
        print("\n  per-cell detail (a multiplier that grows with chapter length "
              "shows up here, not in the medians):")
        for lvl in levels:
            for c in sorted(by_level[lvl], key=lambda x: x.chapter_chars):
                print(f"     {lvl:>9} {c.chapter_chars:>8,} chars -> "
                      f"{c.completion_tokens:>8,} out tok  ({c.calls} calls)")

    failed = [c for c in cells if not c.ok]
    if failed:
        print("\n  cells that did not produce a measurement:")
        for c in failed:
            print(f"     {c.level:>9} {c.chapter:28} {c.error}")


def _load_jsonl(path: Path) -> list[Cell]:
    cells = []
    for line in path.read_text().splitlines():
        if line.strip():
            cells.append(Cell(**json.loads(line)))
    return cells


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list books and exit")
    ap.add_argument("--book", help="epub_id from --list")
    ap.add_argument("--model", default="gpt-5.6-sol")
    ap.add_argument("--levels", default=",".join(DEFAULT_LEVELS))
    ap.add_argument("--chapters", type=int, default=DEFAULT_CHAPTERS)
    ap.add_argument("--repeat", type=int, default=1,
                    help="repeats per cell; use 3 on the decisive levels once "
                         "you know which they are (session 210's discipline)")
    ap.add_argument("--out", default=str(REPO_ROOT / "reasoning_probe_out"))
    ap.add_argument("--run", action="store_true",
                    help="actually make the calls. Without it this is a dry run.")
    ap.add_argument("--score-only", help="re-score an existing JSONL and exit")
    args = ap.parse_args()

    if args.score_only:
        _table(_load_jsonl(Path(args.score_only)))
        return 0

    work = _work_dir()
    if args.list or not args.book:
        print(f"WORK_DIR: {work}\n")
        print(f"{'epub_id':14} {'chapters':>9}  title")
        for eid, n, title in _books(work):
            print(f"{eid:14} {n:>9}  {title[:60]}")
        if not args.book:
            print("\nPick one with --book <epub_id>.")
        return 0

    out_dir = Path(args.out).resolve()
    if work.resolve() in out_dir.parents or out_dir == work.resolve():
        print(f"REFUSING: --out {out_dir} is inside WORK_DIR ({work}).")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    ok, why = _supports_effort(args.model)
    if not ok:
        print(f"REFUSING: {why}")
        return 2

    book_dir = work / args.book
    if not book_dir.is_dir():
        print(f"No such book: {args.book}")
        return 2
    chapters = _pick_chapters(book_dir, args.chapters)
    if not chapters:
        print(f"{args.book} has no translated chapters over 2 kB.")
        return 2
    levels = [l.strip() for l in args.levels.split(",") if l.strip()]
    target, intensity, glossary = _book_settings(book_dir)

    n_cells = len(chapters) * len(levels) * args.repeat
    print(f"book        {args.book}  ({target}, intensity={intensity}, "
          f"glossary={'yes' if glossary else 'no'})")
    print(f"model       {args.model}")
    print(f"levels      {', '.join(levels)}")
    print(f"chapters    " + ", ".join(f"{c.name} ({c.stat().st_size:,} B)"
                                      for c in chapters))
    print(f"cells       {n_cells}  ({len(chapters)} chapters x {len(levels)} "
          f"levels x {args.repeat} repeat)")
    print(f"output      {out_dir}")

    _print_ceiling(args.model, chapters, n_cells, len(levels))

    if not args.run:
        print("\nDRY RUN — nothing was sent. Re-run with --run to spend.")
        return 0

    from app.api_key_storage import read_env_keys, update_environ
    keys = read_env_keys()
    if keys:
        update_environ(keys)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_file = out_dir / f"probe-{args.book}-{args.model}-{stamp}.jsonl"
    print(f"\nwriting each cell to {out_file} as it completes\n")

    async def _drive() -> list[Cell]:
        cells: list[Cell] = []
        # Serial by design: cells must not overlap, because the effort patch is
        # a module global. Session 198 hit exactly this with feature toggles.
        for level in levels:
            for chapter in chapters:
                for rep in range(1, args.repeat + 1):
                    print(f"  {level:>8} | {chapter.name} | rep {rep} ... ",
                          end="", flush=True)
                    cell = await _run_cell(
                        book=args.book, chapter=chapter, model=args.model,
                        level=level, repeat=rep, target_language=target,
                        intensity=intensity, glossary=glossary,
                    )
                    # Persist BEFORE scoring. Non-negotiable.
                    with out_file.open("a") as fh:
                        fh.write(json.dumps(asdict(cell), ensure_ascii=False) + "\n")
                    cells.append(cell)
                    if cell.ok:
                        print(f"{cell.completion_tokens:,} out tok, "
                              f"${cell.cost_usd or 0:.3f}, {cell.seconds:.0f}s")
                    else:
                        print(f"FAILED — {cell.error}")
        return cells

    cells = asyncio.run(_drive())
    _table(cells)
    print(f"\nraw: {out_file}")
    print(f"re-score: python3 {Path(__file__).name} --score-only {out_file}")
    return 0


# Measured on one book (3 prose chapters, 61 446 B on disk → 22 412 prompt
# tokens and 13 251 tokens of block text across 4 calls), by running the real
# polish path with litellm faked. Prompt tokens include the ~2 065-token system
# prompt re-sent per call, which is why the input ratio exceeds a naive
# bytes/4. Good enough to size a probe; the arms themselves report actuals.
_PROMPT_TOK_PER_BYTE = 0.365
_BODY_TOK_PER_BYTE = 0.216


def _print_ceiling(model: str, chapters: list[Path], n_cells: int,
                   n_levels: int) -> None:
    """What --run will cost, so authorising it is never a guess.

    Two numbers, because one alone misleads. The floor is every arm doing zero
    thinking — the irreducible cost of sending this text six times. The ceiling
    is every arm thinking 16x the visible output, the top of the range session
    210 measured on Gemini; it cannot actually happen, since 'none' and 'low'
    are the floor by construction. The real total lands between, nearer the
    floor.
    """
    from app.pricing import PRICING, normalize_model_name
    p = PRICING.get(normalize_model_name(model))
    if not p:
        print("\n(no pricing entry for this model — cannot estimate)")
        return
    total_bytes = sum(c.stat().st_size for c in chapters)
    reps = max(1, n_cells // max(1, len(chapters) * n_levels))
    in_tok = total_bytes * _PROMPT_TOK_PER_BYTE * n_levels * reps
    visible = total_bytes * _BODY_TOK_PER_BYTE * n_levels * reps

    def _cost(thinking_multiple: float) -> float:
        out = visible * (1 + thinking_multiple)
        return in_tok / 1e6 * p.input_per_mtok + out / 1e6 * p.output_per_mtok

    print(f"\nestimated spend for {n_cells} cells on {model}:")
    print(f"   floor    ${_cost(0):>6.2f}   (no thinking anywhere — just the "
          f"text, sent {n_levels}x)")
    print(f"   likely   ${_cost(1.7):>6.2f}   (thinking averaging ~1.7x the "
          f"visible output across the arms)")
    print(f"   ceiling  ${_cost(16):>6.2f}   (16x on EVERY arm — cannot happen, "
          f"'none' and 'low' are the floor)")


if __name__ == "__main__":
    sys.exit(main())
