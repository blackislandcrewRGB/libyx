"""Run the deterministic glossary-adherence check against an already-translated
book on disk — no translation, no model calls, read-only by default.

This exercises the *same* code path the live pipeline uses
(jobs._xhtml_plaintext + glossary_check.check_chapter_glossary), so the output
matches what translate/finalize would have flagged — it just runs after the
fact against chapters already on disk.

Usage:

    # Report flags for a book already in the work dir:
    python -m cli.check_glossary <epub_id>

    # Machine-readable:
    python -m cli.check_glossary <epub_id> --json

    # Also persist {sid}.glossary_check.json next to each flagged chapter
    # (same artefact the pipeline writes):
    python -m cli.check_glossary <epub_id> --write

    # Skip idiomatic_phrases (highest false-positive class):
    python -m cli.check_glossary <epub_id> --no-idioms

    # List the books available in the work dir:
    python -m cli.check_glossary

Pairs each translated chapter (chapters/<safe_id>.xhtml) with its source
chapter from source.epub by EPUB document id — the same mapping the rebuild
step uses.

Exit codes: 0 = no flags, 1 = flags found, 2 = usage / nothing to check.
"""

from __future__ import annotations

import argparse
import json
import sys
from app.epub_backend import documents


def _list_books() -> int:
    from app.storage import WORK_DIR

    rows: list[tuple[str, str]] = []
    if WORK_DIR.exists():
        for child in sorted(WORK_DIR.iterdir()):
            if not (child / "chapters").is_dir():
                continue
            title = ""
            meta = child / "meta.json"
            if meta.exists():
                try:
                    title = json.loads(meta.read_text(encoding="utf-8")).get("title", "")
                except Exception:
                    title = ""
            rows.append((child.name, title))
    if not rows:
        print(f"No books found under {WORK_DIR}", file=sys.stderr)
        return 2
    print(f"Books in {WORK_DIR}:")
    for epub_id, title in rows:
        print(f"  {epub_id}  {title}")
    print("\nRun: python -m cli.check_glossary <epub_id>")
    return 0


def _load_glossary(paths) -> "dict | None":
    """Prefer the schema-validated glossary the pipeline would pass at
    translation time; fall back to the raw JSON so a glossary that fails strict
    validation can still be checked (the matcher only reads names/terms/idioms).
    """
    from app.storage import existing_valid_glossary, load_glossary

    g = existing_valid_glossary(paths)
    if g is not None:
        return g
    raw = load_glossary(paths)
    if raw is not None:
        print("note: glossary.json failed strict schema validation — "
              "using raw JSON for the check", file=sys.stderr)
    return raw


def _check_book(epub_id: str, *, include_idioms: bool, write: bool) -> dict:
    """Run the check across every translated chapter on disk. Returns a
    structured result dict (also used for --json output).
    """

    from app.epub import safe_read_epub
    from app.glossary_check import check_chapter_glossary, summarize
    from app.jobs import _run_glossary_check, _xhtml_plaintext
    from app.storage import book_paths, safe_id

    def _fail(msg: str) -> "SystemExit":
        print(msg, file=sys.stderr)
        return SystemExit(2)

    paths = book_paths(epub_id)
    if not paths.root.is_dir():
        raise _fail(f"error: no book under {paths.root}")
    if not paths.source.exists():
        raise _fail(f"error: source EPUB missing: {paths.source}")

    glossary = _load_glossary(paths)
    if not glossary:
        raise _fail(f"error: no glossary.json for {epub_id} — nothing to check")

    book = safe_read_epub(paths.source)
    chapters: list[dict] = []
    checked = 0
    for item in documents(book):
        sid = safe_id(item.get_id())
        translated_path = paths.chapters / f"{sid}.xhtml"
        if not translated_path.exists():
            continue  # not translated (skipped chapter or partial book)
        checked += 1
        source_bytes = item.get_content()
        translated_xhtml = translated_path.read_text(encoding="utf-8")

        if write:
            # Persist via the exact pipeline helper (writes only on a flag).
            _run_glossary_check(
                paths=paths, sid=sid, chapter_id=item.get_id(),
                chapter_name=item.get_name(),
                source_bytes=source_bytes, translated_xhtml=translated_xhtml,
                glossary=glossary,
            )

        violations = check_chapter_glossary(
            _xhtml_plaintext(source_bytes),
            _xhtml_plaintext(translated_xhtml),
            glossary,
            include_idioms=include_idioms,
        )
        if violations:
            chapters.append({
                "chapter_id": item.get_id(),
                "chapter_name": item.get_name(),
                "summary": summarize(violations),
                "violations": [
                    {
                        "kind": v.kind,
                        "source_form": v.source_form,
                        "expected_target": v.expected_target,
                        "preserve_exactly": v.preserve_exactly,
                        "detail": v.detail,
                    }
                    for v in violations
                ],
            })

    by_kind = {"name": 0, "term": 0, "idiom": 0}
    for ch in chapters:
        for k in ("name", "term", "idiom"):
            by_kind[k] += ch["summary"][k]

    return {
        "epub_id": epub_id,
        "glossary": {
            "names": len(glossary.get("names") or []),
            "terms": len(glossary.get("terms") or []),
            "idioms": len(glossary.get("idiomatic_phrases") or []),
        },
        "chapters_checked": checked,
        "chapters_with_flags": len(chapters),
        "total_flags": sum(ch["summary"]["total"] for ch in chapters),
        "by_kind": by_kind,
        "chapters": chapters,
    }


def _print_human(result: dict, *, quiet: bool) -> None:
    g = result["glossary"]
    print(f"Glossary-adherence check — epub_id={result['epub_id']}")
    print(f"Glossary: {g['names']} names, {g['terms']} terms, {g['idioms']} idioms")
    print(f"Chapters: {result['chapters_checked']} translated on disk\n")

    chapters = result["chapters"]
    if not chapters:
        print("No glossary-adherence flags. ✓")
        return

    print(f"  {'flags':>5}  chapter")
    print(f"  {'-' * 5}  {'-' * 44}")
    for ch in chapters:
        s = ch["summary"]
        parts = [f"{s[k]} {k}" for k in ("name", "term", "idiom") if s[k]]
        breakdown = f"  ({', '.join(parts)})" if parts else ""
        print(f"  {s['total']:>5}  {ch['chapter_name']}{breakdown}")
    print(f"  {'-' * 5}  {'-' * 44}")
    print(f"  {result['total_flags']} flag(s) across "
          f"{result['chapters_with_flags']}/{result['chapters_checked']} chapter(s)")

    if quiet:
        return
    for ch in chapters:
        print(f"\n{ch['chapter_name']}:")
        for v in ch["violations"]:
            if v["preserve_exactly"]:
                arrow = "(preserve exactly)"
            else:
                arrow = f"→ {v['expected_target']!r}"
            print(f"  • [{v['kind']}] {v['source_form']!r} {arrow} — "
                  f"absent from translation")


def main(argv: "list[str] | None" = None) -> int:
    # ebooklib emits a FutureWarning about its container.xml XPath on every
    # read; it's library-internal and irrelevant to this report.
    import warnings
    warnings.filterwarnings(
        "ignore", message=".*incorrectly ignores the root element.*",
    )

    parser = argparse.ArgumentParser(
        prog="python -m cli.check_glossary",
        description="Deterministic glossary-adherence check against an "
                    "already-translated book on disk (read-only by default).",
    )
    parser.add_argument("epub_id", nargs="?",
                        help="book id in the work dir; omit to list books")
    parser.add_argument("--json", action="store_true",
                        help="emit machine-readable JSON")
    parser.add_argument("--no-idioms", action="store_true",
                        help="skip idiomatic_phrases (highest false-positive class)")
    parser.add_argument("--write", action="store_true",
                        help="also persist {sid}.glossary_check.json per flagged "
                             "chapter (same artefact the pipeline writes)")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="summary table only, no per-violation detail")
    args = parser.parse_args(argv)

    if not args.epub_id:
        return _list_books()

    result = _check_book(
        args.epub_id, include_idioms=not args.no_idioms, write=args.write,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_human(result, quiet=args.quiet)

    return 1 if result["chapters_with_flags"] else 0


if __name__ == "__main__":
    sys.exit(main())
