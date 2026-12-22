"""Backfill: apply `_log_answer_normalisation`'s repairs to glossaries on disk.

Every glossary built before those repairs shipped carries what they fix, and
nothing migrates it — the code only cleans a FRESH extraction, so a book
already in the library keeps its notes and its duplicates until it is rebuilt.
See docs/GLOSSARY_ZERO_COUNTS_INVESTIGATION.md §5 and §8, and
docs/GLOSSARY_REVIEW_INVESTIGATION.md G2.

    python3 scripts/backfill_glossary_annotations.py            # dry run
    python3 scripts/backfill_glossary_annotations.py --apply     # write

Three passes, in the order `_log_answer_normalisation` runs them:

  answers   `normalize_term_answers` + `normalize_rendering_answers` — the
            suggested rendering reduced to ONE form, the commentary moved to
            `description`/`notes`. Shipped 2026-07-27 (D-249); every annotated
            target form in one 72-book library predates that day.
  sources   `strip_entry_annotations` — `term` and each `names` string reduced
            to the string the book prints, the note filed or promoted.
  dupes     `dedupe_glossary_entries` — the same entity returned twice by the
            extraction, first occurrence winning WHOLE. Measured before the
            fix: 93 duplicate entries across 18 of 74 books (finding G2).
            Runs last, because stripping a note can create the collision.

Both are the SHIPPED functions, imported, never reimplemented: a backfill that
carried its own copy of the rules would drift from the code it exists to catch up
with, and the drift would be invisible because only old books run through it.

`glossary_occurrences.json` is recomputed for every book that changes — the
counts are what the review editor ranks by, and a rewritten entry has a different
one by definition.

SAFE BY CONSTRUCTION:
  * a book with ANY hand-edited entry is skipped whole. `user_authored` marks
    decisions a person made, and merging a normaliser into them is a policy no
    test covers. Reported, never guessed at.
  * the result is validated as a `Glossary` before it replaces anything; a book
    that would not validate is skipped and named.
  * every write goes through `write_text_atomic` (the repo's only disk-write path).
  * `--apply` tars the whole library's glossary files first.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.glossary import (Glossary, FastGlossary,        # noqa: E402
                          dedupe_glossary_entries,
                          normalize_rendering_answers, normalize_term_answers,
                          strip_entry_annotations, user_authored_keys)
from app.paths import work_dir                           # noqa: E402
from app.storage import write_text_atomic                # noqa: E402

FIELDS = ("names", "terms", "idiomatic_phrases", "name_renderings")


def backup(root: Path) -> Path:
    """One tarball of every glossary file in the library, before anything moves."""
    dest = root / f".glossary-backup-{time.strftime('%Y%m%d-%H%M%S')}.tar.gz"
    with tarfile.open(dest, "w:gz") as tar:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            for name in ("glossary.json", "glossary_occurrences.json"):
                f = d / name
                if f.exists():
                    tar.add(f, arcname=f"{d.name}/{name}")
    return dest


def normalise(stored: dict) -> tuple[dict, dict[str, int]]:
    """(the rewritten glossary dict, what changed). Input is not mutated."""
    projection = FastGlossary.model_validate(
        {f: stored.get(f) or [] for f in FIELDS})

    changed: dict[str, int] = {}
    n = normalize_term_answers(projection.terms)
    if n:
        changed["term answers"] = n
    n = normalize_rendering_answers(projection.name_renderings or [])
    if n:
        changed["name forms"] = n
    for field, count in strip_entry_annotations(projection).items():
        changed[f"{field} (annotation)"] = count
    # LAST, and that is the order `_log_answer_normalisation` runs them in for a
    # reason: stripping an editorial note can turn two entries into one key
    # (`Zip (Charlie)` and `Zip`), so a deduper that ran first would miss them.
    #
    # This step was the gap this whole backfill existed to close and didn't:
    # `dedupe_glossary_entries` shipped inside the same helper as the two
    # normalisers above, and its docstring records that the measurement behind
    # it — "72 duplicate names and 23 duplicate terms over 19 books" — was taken
    # over glossaries ALREADY ON DISK. Shipping it stopped new duplicates being
    # created; nothing removed the existing ones, and this script migrated the
    # functions either side of it. Re-measured before the fix: 93 duplicate
    # entries across 18 of 74 books, one carrying 21 (bug-hunt finding G2).
    for field, count in dedupe_glossary_entries(projection).items():
        changed[f"{field} (duplicate)"] = count

    if not changed:
        return stored, {}

    out = dict(stored)
    out["names"] = list(projection.names)
    out["terms"] = [t.model_dump(by_alias=True) for t in projection.terms]
    out["name_renderings"] = [
        r.model_dump(by_alias=True) for r in (projection.name_renderings or [])]
    return out, changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="write the changes; without it nothing is touched")
    args = ap.parse_args()

    root = work_dir()
    books = [d for d in sorted(root.iterdir()) if d.is_dir()
             and (d / "glossary.json").exists()]
    print(f"{len(books)} book(s) with a glossary in {root}\n")

    if args.apply:
        tar = backup(root)
        print(f"backup: {tar}  ({tar.stat().st_size / 1e6:.1f} MB)\n")

    touched = skipped_authored = skipped_invalid = recounted = 0
    totals: dict[str, int] = {}
    for d in books:
        gp = d / "glossary.json"
        title = "?"
        if (d / "meta.json").exists():
            title = json.loads((d / "meta.json").read_text(
                encoding="utf-8")).get("title", "?")
        stored = json.loads(gp.read_text(encoding="utf-8"))

        authored = {f: user_authored_keys(stored, f) for f in FIELDS}
        if any(authored.values()):
            skipped_authored += 1
            print(f"  SKIP (hand-edited) {title[:40]}")
            continue

        out, changed = normalise(stored)
        if not changed:
            continue
        try:
            Glossary.model_validate(out)
        except Exception as exc:
            skipped_invalid += 1
            print(f"  SKIP (would not validate) {title[:40]}: {exc}")
            continue

        touched += 1
        for k, v in changed.items():
            totals[k] = totals.get(k, 0) + v
        print(f"  {title[:44]:44s} "
              + ", ".join(f"{k} ×{v}" for k, v in sorted(changed.items())))

        if not args.apply:
            continue
        write_text_atomic(gp, json.dumps(out, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        # The counts rank the review editor's lists, and a rewritten entry has a
        # different one by definition. Best-effort: a book whose source EPUB is
        # gone keeps the counts it had rather than losing the glossary fix too.
        src = d / "source.epub"
        if src.exists():
            from app.epub import extract_book_chapters
            from app.glossary_occurrences import write_occurrences
            try:
                write_occurrences(d, out, extract_book_chapters(src))
                recounted += 1
            except Exception as exc:
                print(f"      (recount failed: {exc})")

    verb = "changed" if args.apply else "would change"
    print(f"\n{verb}: {touched} book(s)")
    for k, v in sorted(totals.items()):
        print(f"  {k:26s} {v}")
    if skipped_authored:
        print(f"skipped, hand-edited: {skipped_authored}")
    if skipped_invalid:
        print(f"skipped, would not validate: {skipped_invalid}")
    if args.apply:
        print(f"occurrence files recomputed: {recounted}")
    else:
        print("\nDRY RUN — nothing written. Re-run with --apply.")


if __name__ == "__main__":
    main()
