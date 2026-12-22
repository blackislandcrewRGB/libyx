#!/usr/bin/env python3
"""How much of the translate prompt is the voice & style half?

Every glossary programme decision since D-244 has been about names and terms.
This counts what the *other* half occupies, by rendering each glossary in the
local library through the real formatters — the same ones translate calls — and
again through `prune_and_rank_glossary`, which is what actually ships.

Three views, in the order the numbers matter:

  1. per-field entry counts, and how often the render caps bite
  2. the voice share of the rendered block: as stored, and as shipped to a
     Latin-script and a non-Latin-script target
  3. the split inside the voice block, which is also the split between what
     reaches polish (`voice_profile`) and what does not (everything else)

    python scripts/measure_voice_share.py [WORK_DIR]

Offline: no LLM calls, no writes, no keys. Produced §2 and V6 of
docs/VOICE_STYLE_INVESTIGATION.md.

The shipped view needs each book's source EPUB on disk (the occurrence filter
counts against the real text), so it covers fewer books than the stored view.
"""
from __future__ import annotations

import json
import statistics
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.epub import extract_book_chapters                        # noqa: E402
from app.translator import (                                      # noqa: E402
    _format_character_voices,
    _format_cultural_notes,
    _format_glossary,
    _format_style_examples,
    _format_voice_profile,
    prune_and_rank_glossary,
)


def default_work_dir() -> Path:
    from app.storage import WORK_DIR
    return Path(WORK_DIR)


def voice_chars(g: dict) -> int:
    """The four Pass 1b sections as translate renders them."""
    return sum(voice_parts(g).values())


def voice_parts(g: dict) -> dict[str, int]:
    return {
        "voice_profile":    len(_format_voice_profile(g.get("voice_profile"))),
        "character_voices": len(_format_character_voices(g.get("character_voices") or [])),
        "style_examples":   len(_format_style_examples(g.get("style_examples") or [])),
        "cultural_notes":   len(_format_cultural_notes(g.get("cultural_notes") or [])),
    }


def spread(vals: list[float], pct: bool = False) -> str:
    if not vals:
        return "-"
    v = sorted(vals)
    p90 = v[int(0.9 * (len(v) - 1))]
    f = (lambda x: f"{x:.1%}") if pct else (lambda x: f"{x:,.0f}")
    return (f"min {f(v[0])}   med {f(statistics.median(v))}   "
            f"p90 {f(p90)}   max {f(v[-1])}")


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else default_work_dir()
    if not root.is_dir():
        print(f"no work dir at {root}", file=sys.stderr)
        return 1

    books = []
    for b in sorted(root.iterdir()):
        gp = b / "glossary.json"
        if not gp.is_file():
            continue
        try:
            g = json.loads(gp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(g, dict):
            books.append((b, g))

    with_voice = [(b, g) for b, g in books if g.get("voice_profile")]
    print(f"glossaries: {len(books)}   with a voice profile: {len(with_voice)}\n")
    if not with_voice:
        return 0

    # ── 1. counts, and whether the caps bite ────────────────────────────────
    counts = {k: [len(g.get(k) or []) for _, g in with_voice]
              for k in ("character_voices", "style_examples", "cultural_notes")}
    print("entries per book")
    for k, v in counts.items():
        print(f"  {k:18s} {spread(v)}")

    # The caps live in app/translator.py's formatters; mirrored here so the
    # report says which limit it is testing rather than asserting a number.
    print("\nover the render cap (stored and paid for, never rendered)")
    for k, cap in (("character_voices", 8), ("style_examples", 5),
                   ("cultural_notes", 20)):
        over = [n for n in counts[k] if n > cap]
        print(f"  {k:18s} > {cap:2d}: {len(over):3d} books, "
              f"{sum(n - cap for n in over):3d} entries dropped")

    # ── 2. share of the rendered block ──────────────────────────────────────
    stored = [voice_chars(g) / len(_format_glossary(g)) for _, g in with_voice
              if len(_format_glossary(g))]
    print("\nvoice as a share of the rendered glossary block")
    print(f"  {'as stored':28s} {spread(stored, pct=True)}")

    latin, nonlatin, n = [], [], 0
    for b, g in with_voice:
        sp = b / "source.epub"
        if not sp.is_file():
            continue
        try:
            text = "\n\n".join(extract_book_chapters(sp))
        except Exception:
            continue
        if not text.strip():
            continue
        v = voice_chars(g)
        for target, out in (("Swedish", latin), ("Japanese", nonlatin)):
            whole = len(_format_glossary(prune_and_rank_glossary(g, text, target)))
            if whole:
                out.append(v / whole)
        n += 1
    if latin:
        print(f"  {'as shipped, Latin':28s} {spread(latin, pct=True)}")
        print(f"  {'as shipped, non-Latin':28s} {spread(nonlatin, pct=True)}")
        print(f"  (shipped views cover the {n} books whose source EPUB is on disk;")
        print("   the share RISES because the occurrence filter and the Latin-target")
        print("   names drop touch only names/terms — never the voice fields)")

    chars = [voice_chars(g) for _, g in with_voice]
    print(f"\nvoice block size, chars: {spread(chars)}")
    print(f"  ≈ {statistics.median(chars) / 4:,.0f} tokens at the median, "
          "inside the cached system prefix")

    # ── 3. inside the voice block ───────────────────────────────────────────
    parts: dict[str, list[float]] = {k: [] for k in voice_parts(with_voice[0][1])}
    for _, g in with_voice:
        p = voice_parts(g)
        t = sum(p.values()) or 1
        for k, x in p.items():
            parts[k].append(x / t)
    print("\nshare of the VOICE block by field")
    for k, v in sorted(parts.items(), key=lambda kv: -statistics.median(kv[1])):
        reaches = "→ polish" if k == "voice_profile" else "  withheld from polish"
        print(f"  {k:18s} {statistics.median(v):6.1%}   {reaches}")
    withheld = [1 - x for x in parts["voice_profile"]]
    print(f"\n  withheld from polish in total: {statistics.median(withheld):.1%} "
          "of the voice block (app/polish_prompts.py `_format_glossary_freeze_list`)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
