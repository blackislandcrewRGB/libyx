"""Does the CONTAINER of `book.toc` reach the file the three PDF builders write?

`app/pdf_epub.py` assigned a *tuple* of TOC entries at all three of its build
sites until session 365, and now assigns a list. The corpus fingerprint cannot
answer whether that mattered: its `_pdf` block records the written bytes and
the re-read projection, never the in-memory container, so its zero-diff says
nothing about the change. The standing claim was an argument — "nothing reads
`book.toc` between the assignment and the write" — and an argument is not a
measurement.

This measures it, and it does not count reads to do so. Counting reads would
answer a harder question badly: `epub_safe_write` genuinely READS `book.toc`
(the D-619 guard, then `ensure_toc_uids`), so the claim was never "no reads" —
it was "no read whose behaviour depends on the container". So the container is
varied instead, and the bytes are compared:

  * each builder is run normally;
  * each is run again with `book.toc` coerced to a `tuple` immediately before
    `epub_safe_write`, which is the last point anything can observe it;
  * every entry of the two output zips is hashed and compared.

Identical bytes mean the container is unobservable from the assignment to the
file — which is the whole of what the argument claimed, decided by the output
rather than by reading three functions.

Deterministic and corpus-free: the fixture PDF is built in-process, and the
`uuid4` both builders stamp as the identifier is pinned, exactly as
`toc_fingerprint.py` pins it.

Usage (repo root, the venv interpreter):

    .venv/bin/python scripts/diag/pdf_toc_container.py
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import tempfile
import uuid as _uuid
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import app.epub as appepub  # noqa: E402
import app.pdf_epub as pdf_epub  # noqa: E402

_FIXED_UUID = _uuid.UUID("00000000-0000-4000-8000-000000000000")


def zip_entries(path: Path) -> list:
    """Every entry of the written EPUB, hashed. `dcterms:modified` is the one
    field a write puts in the file that is a function of the clock, so it is
    normalised out — the same normalisation `toc_fingerprint.py` makes."""
    import re
    out = []
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            data = zf.read(info.filename)
            if info.filename.endswith(".opf"):
                data = re.sub(
                    rb'<meta property="dcterms:modified">[^<]*</meta>',
                    b'<meta property="dcterms:modified">X</meta>', data)
            out.append([info.filename,
                        hashlib.sha256(data).hexdigest()[:16]])
    return out


def build_all(tmp: Path, *, coerce_to_tuple: bool) -> dict:
    """The three builders, optionally with the container swapped at the seam.

    The swap is made in a wrapper around `epub_safe_write` rather than at the
    three assignments, because the assignment is not the only thing that could
    care: everything from the assignment to the moment ebooklib serialises is
    inside this window, and the wrapper is the last point in it.
    """
    from fixtures.build_pdf import book_pages, build_pdf

    real_write = appepub.epub_safe_write
    seen: dict[str, str] = {}
    sizes: dict[str, int] = {}

    def wrapper(book, path, **kw):
        seen[Path(path).stem] = type(book.toc).__name__
        sizes[Path(path).stem] = len(book.toc)
        if coerce_to_tuple:
            book.toc = tuple(book.toc)
        return real_write(book, path, **kw)

    src = tmp / "fixture.pdf"
    src.write_bytes(build_pdf(book_pages(8)))
    out: dict = {"containers_at_write": seen, "toc_sizes": sizes, "zips": {}}

    fixed = patch("app.pdf_epub.uuid.uuid4", lambda: _FIXED_UUID)
    with patch.object(appepub, "epub_safe_write", wrapper):
        for mode in ("book", "article"):
            dest = tmp / f"{mode}.epub"
            with fixed:
                pdf_epub.convert(src, dest, mode=mode, repair_hyphens=False)
            out["zips"][mode] = zip_entries(dest)
            dest.unlink()

        # Magazine segmentation keys on type size and the fixture sets one
        # size, so `convert` cannot reach the third builder — it is driven
        # from blocks, the way `tests/test_pdf_magazine.py` drives it.
        from app.pdf_extract import Block, ExtractedBook, Typography
        from app.pdf_magazine import segment
        body, headline = 9.0, 18.0
        # Public domain: Thoreau, *Walden* (1854), replacing a real
        # magazine's prose (D-643). The probe needs a body-sized block.
        prose = ("I went to the woods because I wished to live deliberately, "
                 "to front only the essential facts of life, and see if I "
                 "could not learn what it had to teach. " * 4)
        blocks = []
        for n, title in enumerate(("First piece", "Second piece", "Third piece")):
            blocks.append(Block("heading", title, n * 2, headline))
            blocks.append(Block("paragraph", prose, n * 2, body))
        issue = segment(ExtractedBook(
            blocks=blocks,
            typography=Typography(0.0, 0.0, False, None, 0.0, None, body,
                                  ("measure",)),
            furniture=[], pages=6, stats={}))
        dest = tmp / "magazine.epub"
        with fixed:
            pdf_epub.build_magazine_epub(src, issue, dest)
        out["zips"]["magazine"] = zip_entries(dest)
        dest.unlink()
    src.unlink()
    return out


def main() -> None:
    # Quieting the run is `main`'s business, not the module's. At import time
    # it would be the whole process's: `tests/test_pdf_toc_container_is_inert.py`
    # imports this module, and a `logging.disable` here silenced every
    # `caplog` assertion in the suite — two unrelated tests failed under the
    # random-order run and passed alone.
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        as_is = build_all(tmp, coerce_to_tuple=False)
        as_tuple = build_all(tmp, coerce_to_tuple=True)

    print("container the builders hand the writer, as they are:")
    for name, kind in sorted(as_is["containers_at_write"].items()):
        print(f"  {name:<10} {kind}  ({as_is['toc_sizes'][name]} entries)")
    print("container after the probe's coercion:")
    for name, kind in sorted(as_tuple["containers_at_write"].items()):
        print(f"  {name:<10} {kind}  (coerced to tuple after this reading)")

    verdict = True
    for mode in ("book", "article", "magazine"):
        a, b = as_is["zips"][mode], as_tuple["zips"][mode]
        same = a == b
        verdict &= same
        moved = [x[0] for x, y in zip(a, b) if x != y] if len(a) == len(b) else ["<entry count differs>"]
        print(f"  {mode:<10} {len(a):>2} zip entries · "
              f"{'IDENTICAL' if same else 'DIFFERS: ' + json.dumps(moved)}")

    print("\nVERDICT: the container is "
          + ("UNOBSERVABLE from the assignment to the file"
             if verdict else "OBSERVABLE — the argument was wrong"))
    raise SystemExit(0 if verdict else 1)


if __name__ == "__main__":
    main()
