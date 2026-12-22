"""STEP 4 — Batch envelope headroom. Decides #22.

The map (§9) records that nothing checks the providers' batch envelopes:
"Nothing checks Anthropic's 100k-request/256MB envelope, OpenAI's 50k/200MB,
or Gemini's inline limits. The only acknowledgement is a docstring: 'suitable
for <=200 chapters / ~100 MB' (app/batch_providers.py:1650) — advisory,
unenforced."

This measures the real books in WORK_DIR against those limits.

Request count is modelled the way app/jobs.py:6862-6865 splits: per chapter,
by BOTH block count (_MAX_BLOCKS_PER_BATCH = 64, app/translator.py:35) and a
char budget (_sub_batch_char_budget, app/batch_providers.py:263-282). Block
count is measured by parsing the source XHTML with the same block tags
translator._BLOCK_SELECTOR_NS uses (app/translator.py:1898-1915).

ENVELOPE LIMITS ARE EXTERNAL FACTS, not derivable from this repo. They are the
providers' documented limits as of 2026-07 and should be re-checked before any
decision rests on them.

Read-only. No writes, no network.
"""

from __future__ import annotations

import math
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lxml import etree  # noqa: E402

from scripts.diag._common import iter_books, rule  # noqa: E402

MAX_BLOCKS_PER_BATCH = 64  # app/translator.py:35

# app/batch_providers.py:263-282 — _batch_max_tokens * 1.25 * density factor.
# 64000 is the common cap (app/batch_providers.py:161-206); factor 1.0 for a
# Latin-script target, which is the calibrated case (:257-259).
SUB_BATCH_CHAR_BUDGET = int(64000 * 1.25)

# External, documented provider limits (2026-07). NOT verifiable from this repo.
ENVELOPES = {
    "anthropic": {"requests": 100_000, "bytes": 256 * 1024 * 1024},
    "openai": {"requests": 50_000, "bytes": 200 * 1024 * 1024},
}

BLOCK_TAGS = {
    "p", "h1", "h2", "h3", "h4", "h5", "h6",
    "li", "blockquote", "aside", "figcaption", "td", "th", "div",
}


def _count_blocks_and_chars(xhtml: bytes) -> tuple[int, int]:
    try:
        root = etree.fromstring(xhtml, etree.XMLParser(recover=True))
    except Exception:  # noqa: BLE001
        return 0, len(xhtml)
    if root is None:
        return 0, len(xhtml)
    n = 0
    for el in root.iter():
        tag = etree.QName(el).localname.lower() if isinstance(el.tag, str) else ""
        if tag in BLOCK_TAGS and (el.text or "").strip():
            n += 1
    return n, len(xhtml)


def main() -> int:
    rows = []
    for book in iter_books():
        src = book / "source.epub"
        chapters = 0
        blocks = 0
        nbytes = 0
        requests = 0
        try:
            with zipfile.ZipFile(src) as z:
                for info in z.infolist():
                    low = info.filename.lower()
                    if not low.endswith((".xhtml", ".html", ".htm")):
                        continue
                    if low.startswith("meta-inf/"):
                        continue
                    data = z.read(info)
                    b, c = _count_blocks_and_chars(data)
                    if b == 0:
                        continue
                    chapters += 1
                    blocks += b
                    nbytes += c
                    by_count = math.ceil(b / MAX_BLOCKS_PER_BATCH)
                    by_chars = math.ceil(c / SUB_BATCH_CHAR_BUDGET)
                    requests += max(1, by_count, by_chars)
        except Exception as exc:  # noqa: BLE001
            print(f"  !! {book.name}: {exc}", file=sys.stderr)
            continue
        if chapters:
            rows.append((book.name, chapters, blocks, nbytes, requests))

    if not rows:
        print("No readable books under WORK_DIR.")
        return 0

    rule(f"A. Corpus of books measured: {len(rows)}")
    rows.sort(key=lambda r: -r[4])
    print(f"  {'epub_id':14s} {'chapters':>8s} {'blocks':>8s} {'MB':>7s} {'requests':>9s}")
    for name, ch, bl, nb, rq in rows[:12]:
        print(f"  {name:14s} {ch:8d} {bl:8d} {nb / 1048576:7.2f} {rq:9d}")
    print(f"  ... {max(0, len(rows) - 12)} more")

    rule("B. Worst case in the library vs each provider envelope")
    max_req = max(r[4] for r in rows)
    max_bytes = max(r[3] for r in rows)
    max_req_book = next(r[0] for r in rows if r[4] == max_req)
    max_b_book = next(r[0] for r in rows if r[3] == max_bytes)
    print(f"  most requests : {max_req:,} ({max_req_book})")
    print(f"  most bytes    : {max_bytes / 1048576:.2f} MB ({max_b_book})")
    print()
    print(f"  {'provider':10s} {'limit req':>10s} {'headroom':>9s} "
          f"{'limit MB':>9s} {'headroom':>9s}")
    worst = 1e9
    for prov, env in ENVELOPES.items():
        hr = env["requests"] / max_req if max_req else 1e9
        hb = env["bytes"] / max_bytes if max_bytes else 1e9
        worst = min(worst, hr, hb)
        print(f"  {prov:10s} {env['requests']:10,d} {hr:8.0f}x "
              f"{env['bytes'] / 1048576:9.0f} {hb:8.0f}x")

    rule("C. Also check the docstring's own advisory bound")
    print("  app/batch_providers.py:1650 — 'suitable for <=200 chapters / ~100 MB'")
    over_ch = [r for r in rows if r[1] > 200]
    over_mb = [r for r in rows if r[3] > 100 * 1048576]
    print(f"  books over 200 chapters : {len(over_ch)}"
          + (f"  -> {', '.join(f'{r[0]}({r[1]})' for r in over_ch[:5])}" if over_ch else ""))
    print(f"  books over 100 MB       : {len(over_mb)}")

    rule("VERDICT")
    print(f"  smallest headroom against any modelled envelope: {worst:.0f}x")
    print()
    if worst >= 10:
        print(f"  #22 batch envelope planner : DEAD — nothing is within 10x of a limit.")
    else:
        print(f"  #22 batch envelope planner : ALIVE — headroom {worst:.1f}x < 10x.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
