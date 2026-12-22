#!/usr/bin/env python3
"""Can lost emphasis be put back deterministically, and how often?

`restore_missing_anchors` works because an anchor is INVISIBLE: it carries no
text, so putting it back at the head of its own block is always safe. Emphasis
wraps words, so restoring it means knowing which target-language words the
italicised source words became — an alignment problem with no safe general
answer. A translation may legitimately move emphasis to a different word.

But one subclass needs no alignment at all: emphasis on text the translation
passes through UNCHANGED. Foreign terms, proper nouns, single letters, titles
left in the original — `<i>pororoca</i>`, `<i>buriti</i>`, `<i>Z</i>`. If the
italicised source string still occurs in the translated block, verbatim and
exactly once, it can be re-wrapped with no judgement call.

This measures that subclass over the delivered library: how many of the lost
emphasis spans it covers (recall), and — by dumping every rewrite for reading —
whether it is ever wrong (precision).

Usage:
    python scripts/measure_italic_restore.py [--limit N] [--dump N]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lxml import etree  # noqa: E402

from app.epub import _read_spine_documents  # noqa: E402
from app.translator import (  # noqa: E402
    _emphasis_deficit,
    _emphasis_elements,
    _find_paragraphs,
    _has_translatable_text,
    _inner_html,
    restore_lost_emphasis,
    _parse_xhtml,
)

def _byte_delta(before: str, after: str) -> int:
    """How many emphasis elements `after` gained over `before`.

    Used as a collateral-damage check: the restore must add exactly the spans
    it reports and touch nothing else.
    """
    strip = re.compile(r"<[^>]+>")
    if strip.sub("", before) != strip.sub("", after):
        return -1  # visible text changed — always a bug
    return len(_emphasis_elements(after)) - len(_emphasis_elements(before))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dump", type=int, default=60)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    work_dir = args.work_dir
    if work_dir is None:
        from app.paths import work_dir as _wd
        work_dir = Path(_wd())

    dirs = sorted(d for d in work_dir.iterdir() if d.is_dir())
    if args.limit:
        dirs = dirs[: args.limit]

    blocks_with_loss = 0
    spans_lost = 0
    spans_restored = 0
    blocks_fully_restored = 0
    blocks_partly = 0
    examples: list[dict] = []

    for d in dirs:
        source = d / "source.epub"
        if not source.exists():
            continue
        try:
            meta = json.loads((d / "meta.json").read_text("utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
        out = None
        for key in ("polish_output_filename", "output_filename"):
            if meta.get(key) and (d / meta[key]).exists():
                out = d / meta[key]
        if out is None:
            cands = [p for p in d.glob("*.epub") if p.name != "source.epub"]
            out = cands[0] if len(cands) == 1 else None
        if out is None:
            continue
        try:
            src_items, *_ = _read_spine_documents(source)
            out_items, *_ = _read_spine_documents(out)
        except Exception:  # noqa: BLE001
            continue
        out_by_id = {cid: c for cid, _n, c in out_items}
        for cid, name, content in src_items:
            if cid not in out_by_id:
                continue
            sroot, oroot = _parse_xhtml(content), _parse_xhtml(out_by_id[cid])
            if sroot is None or oroot is None:
                continue
            sblocks, oblocks = _find_paragraphs(sroot), _find_paragraphs(oroot)
            if len(sblocks) != len(oblocks):
                continue
            for sb, ob in zip(sblocks, oblocks):
                if ob.get("data-epyx-untranslated") == "true":
                    continue
                bh, ah = _inner_html(sb), _inner_html(ob)
                if bh == ah or not _has_translatable_text(bh):
                    continue
                lost = sum(_emphasis_deficit(bh, ah).values())
                if not lost:
                    continue
                blocks_with_loss += 1
                spans_lost += lost
                fixed = restore_lost_emphasis(bh, ah)
                n = max(0, _byte_delta(ah, fixed))
                spans_restored += n
                if fixed != ah and _byte_delta(ah, fixed) <= 0:
                    # The rewrite changed visible text, or added nothing while
                    # still rewriting the block. Either is a bug. Never seen;
                    # the check stays so a future edit that reintroduces XML
                    # serialisation is caught by the measure rather than by a
                    # reader.
                    print(f"  !! collateral rewrite in {d.name}/{name}")
                if n:
                    blocks_fully_restored += 1 if n == lost else 0
                    blocks_partly += 1 if n < lost else 0
                    if len(examples) < args.dump:
                        examples.append({
                            "book": d.name, "chapter": name,
                            "restored": n, "lost": lost,
                            "source": bh, "delivered": ah, "fixed": fixed,
                        })

    print(f"blocks with emphasis loss : {blocks_with_loss}")
    print(f"emphasis spans lost       : {spans_lost}")
    print(f"spans restorable verbatim : {spans_restored} "
          f"({100.0 * spans_restored / spans_lost:.1f}%)" if spans_lost else "")
    print(f"blocks fully restored     : {blocks_fully_restored}")
    print(f"blocks partly restored    : {blocks_partly}")
    if args.json:
        args.json.write_text(json.dumps({
            "blocks_with_loss": blocks_with_loss,
            "spans_lost": spans_lost,
            "spans_restored": spans_restored,
            "blocks_fully_restored": blocks_fully_restored,
            "blocks_partly_restored": blocks_partly,
            "examples": examples,
        }, ensure_ascii=False, indent=2), "utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
