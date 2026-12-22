"""How much of the SOURCE script survives into a finished translation?

A Japanese book translated into English should contain no Japanese. Nothing in
the pipeline ever checked: `count_untranslated_blocks` sees only blocks the
translator itself stamped, and `app/language_check.py` is a per-chapter
aggregate deliberately too coarse to notice a handful of words
(its own docstring: per-paragraph checking "would produce a stream of false
alarms").

Two defects this session would both have been caught by it, on one book:

  * 52 passages that lived outside every translatable block and were never sent
    to a model at all (docs/STRANDED_TEXT_INVESTIGATION.md);
  * a handful of <ruby> bases the model left in Japanese
    (docs/RUBY_FURIGANA_INVESTIGATION.md).

METHOD. The script is read off the SOURCE text, never off metadata — the book
that motivated this declares `"language": "en"` in its OPF for a wholly Japanese
novel. Same ranges and same 0.30 share threshold as `_expansion_ceiling`
(app/translator.py), so the two cannot disagree about what a Japanese book is.

Text inside <rt> does not count. Furigana over an English word is the model
using ruby as a translator's gloss — <ruby>soy sauce<rt>shōyu</rt></ruby> — and
73 of the 82 surviving ruby elements in the one Japanese book here are that.

READ-ONLY. Opens files under WORK_DIR (and any directory given), writes nothing,
makes no network call.

    .venv/bin/python scripts/diag/source_script_residue.py            # WORK_DIR
    .venv/bin/python scripts/diag/source_script_residue.py --epub FILE.epub
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lxml import etree  # noqa: E402

from app.source_script import (  # noqa: E402
    residue_in_documents,
    script_of,
)

_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, recover=True)


def _docs_from_dir(d: Path) -> list[bytes]:
    return [p.read_bytes() for p in sorted(d.glob("*.xhtml"))]


def _docs_from_epub(p: Path) -> list[bytes]:
    z = zipfile.ZipFile(p)
    return [z.read(n) for n in sorted(z.namelist())
            if n.endswith((".xhtml", ".html"))]


def scan_workdir(root: Path) -> list[tuple[str, str, str, int, int]]:
    """(epub_id, target, script, residue chars, residue nodes) per book."""
    rows = []
    for meta_path in sorted(root.glob("*/meta.json")):
        d = meta_path.parent
        out, src = d / "chapters", d / "chapters" / "source"
        if not out.is_dir():
            continue
        try:
            target = json.loads(meta_path.read_text()).get("target_language")
        except Exception:
            target = None
        # `chapters/source/` is written by the live side-by-side view and so
        # exists only on recent runs — 17 of the 114 books here. Falling back to
        # source.epub is what makes this a corpus-wide negative control rather
        # than a spot check, and it reads the same bytes the extractor did.
        source_docs = _docs_from_dir(src) if src.is_dir() else []
        if not source_docs and (d / "source.epub").is_file():
            try:
                source_docs = _docs_from_epub(d / "source.epub")
            except Exception:
                source_docs = []
        if not source_docs or not _docs_from_dir(out):
            continue
        script = script_of(source_docs)
        chars, nodes = residue_in_documents(_docs_from_dir(out), script, target)
        rows.append((d.name, target or "?", script or "latin", chars, nodes))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir")
    ap.add_argument("--epub", help="score one finished EPUB against a source EPUB")
    ap.add_argument("--source", help="the source EPUB for --epub")
    ap.add_argument("--target", default="English")
    args = ap.parse_args()

    if args.epub:
        src = _docs_from_epub(Path(args.source or args.epub))
        script = script_of(src)
        chars, nodes = residue_in_documents(
            _docs_from_epub(Path(args.epub)), script, args.target)
        print(f"source script : {script or 'latin'}")
        print(f"residue       : {chars} chars over {nodes} text node(s)")
        return 0

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _common import work_dir
    root = Path(args.work_dir) if args.work_dir else work_dir()
    rows = scan_workdir(root)
    print(f"books with both source and output chapters: {len(rows)}\n")
    by_script: dict[str, int] = {}
    dirty = []
    for _eid, _t, script, chars, _n in rows:
        by_script[script] = by_script.get(script, 0) + 1
        if chars:
            dirty.append((_eid, _t, script, chars, _n))
    for k, v in sorted(by_script.items()):
        print(f"  source script {k:8} {v:4} book(s)")
    print(f"\nbooks reporting ANY residue: {len(dirty)}")
    for eid, t, script, chars, n in sorted(dirty, key=lambda r: -r[3])[:20]:
        print(f"  {eid}  -> {t:12} {script:8} {chars:6} chars / {n} node(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
