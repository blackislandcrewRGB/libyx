#!/usr/bin/env python3
"""Do two runs of Pass 1b on the same book produce the same voice profile?

Free: it compares glossaries already on disk. Several books in a real library
have been analysed more than once (a re-run, a preview then a full translation,
a discarded attempt), and each of those pairs is a paid-for repeat measurement
nobody looked at.

It matters because the profile is the largest block in the translate prompt
(see measure_voice_share.py) and because "does it steer the translation?" has a
companion question if the answer changes between runs: *which* profile.

    python scripts/measure_voice_stability.py [WORK_DIR] [--verbose]

Offline: no LLM calls, no writes, no keys. Produced V8 of
docs/VOICE_STYLE_INVESTIGATION.md.

READ THE COMPARISON HONESTLY. Character voices and style examples are compared
on a key (the name, the passage's first 60 characters) and those numbers mean
what they say. `signature_devices` is compared as whole strings, which
OVERSTATES the disagreement: two runs can name the same device in different
words. Use --verbose and read them — measured on Lying, the runs overlap in
substance (thought experiments in all three) while sharing almost no wording,
and the wording is what goes into the prompt as a directive.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def default_work_dir() -> Path:
    from app.storage import WORK_DIR
    return Path(WORK_DIR)


def _keys(glossaries: list[dict], field: str, key: str | None,
          nested: bool = False) -> tuple[list[int], int, int]:
    """Per-run sizes, distinct across runs, and how many appear in EVERY run."""
    sets = []
    for g in glossaries:
        src = (g.get("voice_profile") or {}).get(field) if nested else g.get(field)
        entries = src or []
        sets.append({
            ((e.get(key) or "")[:60] if key else str(e)).strip().lower()
            for e in entries
        })
    if not sets:
        return [], 0, 0
    return [len(s) for s in sets], len(set().union(*sets)), len(set.intersection(*sets))


def main() -> int:
    argv = [a for a in sys.argv[1:] if a != "--verbose"]
    verbose = "--verbose" in sys.argv
    root = Path(argv[0]) if argv else default_work_dir()
    if not root.is_dir():
        print(f"no work dir at {root}", file=sys.stderr)
        return 1

    by_title: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for b in sorted(root.iterdir()):
        gp, mp = b / "glossary.json", b / "meta.json"
        if not (gp.is_file() and mp.is_file()):
            continue
        try:
            g = json.loads(gp.read_text(encoding="utf-8"))
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(g, dict) and g.get("voice_profile"):
            by_title[m.get("filename") or b.name].append((b.name, g))

    repeats = {t: r for t, r in by_title.items() if len(r) > 1}
    if not repeats:
        print("no book in this library has been analysed more than once")
        return 0

    print(f"{'book':38s} {'runs':>4} | {'character voices':>22} | "
          f"{'style examples':>22} | {'devices':>11}")
    print(f"{'':38s} {'':>4} | {'per run  distinct  ALL':>22} | "
          f"{'per run  distinct  ALL':>22} | {'dist  ALL':>11}")
    print("-" * 108)
    for title, runs in sorted(repeats.items()):
        gs = [g for _, g in runs]
        cvp, cvu, cvc = _keys(gs, "character_voices", "name")
        exp, exu, exc = _keys(gs, "style_examples", "source_passage")
        _, dvu, dvc = _keys(gs, "signature_devices", None, nested=True)
        print(f"{title[:38]:38s} {len(runs):4d} | "
              f"{str(cvp)[:12]:>12}{cvu:5d}{cvc:5d} | "
              f"{str(exp)[:12]:>12}{exu:5d}{exc:5d} | {dvu:5d}{dvc:6d}")

    print("\n'ALL' = entries every run agreed on. The cast is largely stable — it is")
    print("a fact about the book. What the pass adds on top is not.")

    if verbose:
        for title, runs in sorted(repeats.items()):
            print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
            for bid, g in runs:
                vp = g.get("voice_profile") or {}
                print(f"\n  [{bid[:8]}] tone: {(vp.get('tone') or '')[:88]}")
                print(f"{'':13}register: {(vp.get('register') or '')[:88]}")
                for d in vp.get("signature_devices") or []:
                    print(f"{'':15}· {d[:88]}")
    else:
        print("\nRe-run with --verbose to read the tone/register/device strings "
              "side by side —\nthe device counts overstate the disagreement "
              "(see this file's docstring).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
