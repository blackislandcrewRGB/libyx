"""How big are the two glossary supplement prompts, really? (session 201)

Read-only. Answers the question behind the estimate constants added in D-260:
`build_glossary_fast` makes three calls on the extraction model — Pass 1a, the
candidate pass (app/glossary_candidates.py) and the name-form top-up — and
src/main.ts priced only the first.

Both supplement prompts are built by **pure code** from the book and the existing
glossary, so their input size is exactly computable offline; no model is called
and nothing is written. Output row COUNTS are likewise exact for the top-up (one
row per name asked about). The candidate pass's keep *rate* is a model property
and is deliberately NOT estimated here — main.ts uses the merge cap instead.

Units are tokens at TOKENS_PER_CHAR = 0.33, the same conversion src/main.ts
estimates in, so the numbers can be pasted into that file's constants.

Run from the repo root:

    .venv/bin/python scripts/diag/glossary_supplement_prompt_sizes.py

(Use the venv — the system interpreter has no pytest-asyncio and a different
dependency set. `.venv/bin/python` is correct here; only the `pip` shim is
broken.)

RESULT, 2026-07-30, over the 64 books in the local library
(63 reach the candidate pass's 10-candidate floor, 61 the top-up's 3-name floor):

    candidate-pass INPUT       median 1 366   mean 1 341   p90 1 883   max 2 237
    candidate-pass candidates  median   207   mean   196   p90   300   max   300
    top-up INPUT               median   553   mean   607   p90   855   max 1 276
    top-up rows asked          median    64   mean    74   p90   139   max   194

    top-up output row ≈ 28 tok  → median book ≈ 1 792 tok, p90 ≈ 3 892 tok
    candidate output row ≈ 40 tok → 40 rows (the merge cap) ≈ 1 600 tok

Note both floors are cleared by almost every book: these calls are the norm, not
the exception, which is why the estimate prices them unconditionally with the
glossary rather than probabilistically.
"""
from __future__ import annotations

import json
import os
import pathlib
import statistics as st
import time

from app.epub import extract_book_chapters
from app.glossary import (Glossary, _name_rendering_extraction_instruction,
                          missing_name_renderings)
from app.glossary_candidates import (_MAX_CANDIDATES, _MIN_CANDIDATES, _SYSTEM,
                                     survivors)

TOKENS_PER_CHAR = 0.33          # mirrors src/main.ts
TOPUP_MIN_MISSING = 3           # mirrors _RENDERING_TOPUP_MIN_MISSING
TOPUP_MAX_NAMES = 200           # mirrors _RENDERING_TOPUP_MAX_NAMES

# A realistic row of each response shape, measured rather than assumed.
TOPUP_ROW = ('{"source": "House Absolute", "target_rendering": '
             '"House Absolute", "keep_latin": true},')
CANDIDATE_ROW = ('{"source": "Bear Tower", "kind": "term", "target_rendering": '
                 '"Bj\\u00f6rntornet", "description": "an inn on the north road"},')
MERGE_CAP = 40                  # mirrors _MAX_MERGED


def _toks(text: str) -> int:
    return int(len(text) * TOKENS_PER_CHAR)


def _show(label: str, xs: list[int]) -> None:
    if not xs:
        print(f"{label}: no data")
        return
    xs = sorted(xs)
    print(f"{label}: n={len(xs)} median={st.median(xs):.0f} mean={st.mean(xs):.0f} "
          f"p90={xs[int(len(xs) * 0.9) - 1]:.0f} max={max(xs)}")


def main() -> None:
    root = pathlib.Path(
        os.environ.get("LIBYX_WORK_DIR")
        or os.path.expanduser("~/Library/Application Support/Libyx")
    )
    books = sorted(d for d in root.iterdir()
                   if d.is_dir() and (d / "glossary.json").exists()
                   and (d / "source.epub").exists())

    cand_in: list[int] = []
    cand_n: list[int] = []
    top_in: list[int] = []
    top_rows: list[int] = []
    skipped = 0
    started = time.time()

    for book in books:
        try:
            glossary = Glossary.model_validate(
                json.loads((book / "glossary.json").read_text(encoding="utf-8")))
            chapters = extract_book_chapters((book / "source.epub").read_bytes())
        except Exception:                       # a 1.x glossary or unreadable epub
            skipped += 1
            continue

        found = survivors(chapters, glossary, _MAX_CANDIDATES)
        if len(found) >= _MIN_CANDIDATES:
            listing = "\n".join(f"{phrase} ({count})" for phrase, count in found)
            cand_in.append(_toks(_SYSTEM + listing))
            cand_n.append(len(found))

        missing = missing_name_renderings(glossary)
        if len(missing) >= TOPUP_MIN_MISSING:
            asked = missing[:TOPUP_MAX_NAMES]
            top_in.append(_toks("Names still needing a form:\n" + "\n".join(asked)
                                + _name_rendering_extraction_instruction("Swedish")))
            top_rows.append(len(asked))

    print(f"{len(books)} books, {skipped} unreadable, "
          f"{time.time() - started:.0f}s\n")
    _show("candidate-pass INPUT tokens      ", cand_in)
    _show("candidate-pass candidates        ", cand_n)
    _show("top-up INPUT tokens              ", top_in)
    _show("top-up rows asked (= output rows)", top_rows)

    if top_rows:
        rows = sorted(top_rows)
        p90 = rows[int(len(rows) * 0.9) - 1]
        print(f"\ntop-up output row ≈ {_toks(TOPUP_ROW)} tok → "
              f"median book {st.median(rows) * _toks(TOPUP_ROW):.0f} tok, "
              f"p90 {p90 * _toks(TOPUP_ROW)} tok")
        print(f"candidate output row ≈ {_toks(CANDIDATE_ROW)} tok → "
              f"{MERGE_CAP} rows (the merge cap) = "
              f"{MERGE_CAP * _toks(CANDIDATE_ROW)} tok")


if __name__ == "__main__":
    main()
