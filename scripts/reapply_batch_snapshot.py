"""Re-apply a paid batch snapshot to blocks a guard wrongly rejected.

When a validation guard rejects a translation, `finalize_batch_job` stamps the
block `EPYX-UNTRANSLATED` and writes the SOURCE text into the chapter. The
model's answer is not lost: `_persist_batch_raw` has already written every
returned block to `work/<epub_id>/batch_raw/<provider>_<batch>_<ts>.json`, and
that file is permanent. So after a guard is fixed, the affected books can be
repaired from what the user already paid for — no provider call, no new bill.

Written for the books damaged by the pre-D-560 expansion guard, which reverted
655 of one book's 668 long Japanese paragraphs. It is not specific to that bug:
any book whose blocks were stamped by a guard that has since been corrected can
be repaired the same way, because the check each block is re-tested against is
whatever `_looks_like_hallucination` says TODAY.

    python3 scripts/reapply_batch_snapshot.py <epub_id>            # dry run
    python3 scripts/reapply_batch_snapshot.py <epub_id> --apply    # write

Reads WORK_DIR the way the app does (`LIBYX_WORK_DIR`, else the platform data
dir). Rebuild the EPUB afterwards with `app.rebuild.rebuild_output_epub`, or by
pressing Recover in the Library — the chapters on disk are what it assembles.

Two traps, both hit while writing this, both worth keeping in mind if you adapt
it: the stamped elements must be collected BEFORE the loop that rewrites them
(mutating the tree under `iter()` silently ends the walk), and the snapshot must
be chosen by the timestamp INSIDE the file and filtered to this book's own
`provider_batch_id` — a work-dir that has been copied around has lost its
mtimes, and a book that was attempted twice holds snapshots from both providers.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lxml import etree  # noqa: E402

from app.rebuild import _clear_untranslated_marker  # noqa: E402
from app.storage import book_paths, safe_id, write_text_atomic  # noqa: E402
from app.translator import (  # noqa: E402
    _inner_html,
    _looks_like_hallucination,
    _try_apply_translation,
)

MARKER = re.compile(r"⟦P(\d+)⟧(.*?)⟦/P\1⟧", re.DOTALL)
COMMENT = re.compile(r"<!--\s*EPYX-UNTRANSLATED-\d+\s*-->")


def newest_snapshot(paths, provider_batch_id: str) -> Path | None:
    """Newest snapshot OF THIS BATCH, by the timestamp inside the file."""
    best: tuple[int, Path] | None = None
    for p in (paths.root / "batch_raw").glob("*.json"):
        try:
            data = json.loads(p.read_text("utf-8"))
        except Exception:
            continue
        if data.get("provider_batch_id") != provider_batch_id:
            continue
        ts = int(data.get("fetched_at_unix") or 0)
        if best is None or ts > best[0]:
            best = (ts, p)
    return best[1] if best else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("epub_id")
    ap.add_argument("--apply", action="store_true",
                    help="write the chapters (default: report only)")
    args = ap.parse_args()

    paths = book_paths(args.epub_id)
    meta_path = paths.root / "batch_metadata.json"
    if not meta_path.exists():
        print(f"no batch_metadata.json under {paths.root} — nothing to re-apply")
        return 2
    meta = json.loads(meta_path.read_text("utf-8"))
    custom_id_map: dict[str, str] = meta.get("custom_id_map") or {}

    snap_path = newest_snapshot(paths, meta.get("provider_batch_id"))
    if snap_path is None:
        print(f"no batch_raw snapshot for batch {meta.get('provider_batch_id')}")
        return 2
    text_by_cid: dict[str, str] = json.loads(
        snap_path.read_text("utf-8")).get("text_by_custom_id") or {}
    print(f"snapshot: {snap_path.name}  ({len(text_by_cid)} requests)"
          + ("" if args.apply else "   [dry run — nothing will be written]"))

    by_chapter: dict[str, dict[int, str]] = {}
    for cid, chapter in custom_id_map.items():
        body = text_by_cid.get(cid)
        if not body:
            continue
        slot = by_chapter.setdefault(chapter, {})
        for m in MARKER.finditer(body):
            slot[int(m.group(1))] = m.group(2)

    repaired = kept = absent = 0
    for chapter, translations in sorted(by_chapter.items()):
        path = paths.chapters / f"{safe_id(chapter)}.xhtml"
        if not path.exists():
            print(f"  {chapter}: no chapter file — skipped")
            continue
        root = etree.fromstring(path.read_text("utf-8").encode("utf-8"))

        # Collected BEFORE the loop: applying a translation replaces the
        # element's children, and mutating the tree under `iter()` ends the walk.
        stamped = [
            el for el in root.iter()
            if isinstance(el.tag, str)
            and el.get("data-epyx-untranslated") is not None
        ]

        ch_fixed = ch_kept = ch_absent = 0
        for elem in stamped:
            bid = elem.get("data-epyx-block-id")
            if bid is None or not bid.isdigit():
                ch_kept += 1
                continue
            translated = translations.get(int(bid))
            if not translated:
                ch_absent += 1
                continue
            # The stamped element still holds the SOURCE inner HTML, minus the
            # comment the stamp appended. Strip it before measuring, then let
            # today's guard decide — a block it still rejects stays stamped
            # rather than being force-fed.
            source_inner = COMMENT.sub("", _inner_html(elem))
            if _looks_like_hallucination(source_inner, translated):
                ch_kept += 1
                continue
            if not args.apply:
                ch_fixed += 1
                continue
            ok, _level = _try_apply_translation(
                elem, translated, chapter=chapter, block_id=int(bid),
                original_html=source_inner,
            )
            if not ok:
                ch_kept += 1
                continue
            _clear_untranslated_marker(elem)
            ch_fixed += 1

        if ch_fixed and args.apply:
            write_text_atomic(
                path,
                etree.tostring(root, encoding="unicode", xml_declaration=False),
            )
        left = len(COMMENT.findall(path.read_text("utf-8")))
        print(f"  {chapter}: {'repaired' if args.apply else 'repairable'} "
              f"{ch_fixed}, still stamped {left}"
              + (f", not in snapshot {ch_absent}" if ch_absent else ""))
        repaired += ch_fixed
        kept += ch_kept
        absent += ch_absent

    verb = "repaired" if args.apply else "repairable"
    print(f"\n{verb} {repaired} blocks; {kept} left stamped by the current guard; "
          f"{absent} had no translation in the snapshot")
    if repaired and not args.apply:
        print("re-run with --apply to write, then rebuild the EPUB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
