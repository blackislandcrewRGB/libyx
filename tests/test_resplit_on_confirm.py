"""Cutting a converted book where the reader confirmed it, not at Start.

The re-split was staged in the frontend and applied by `_read_epub_bytes` when
the run started. What that cost is measured here rather than argued: a Proof &
Fix dismissal is keyed on `chapter_id`, the cut mints new ids, and a dismissal
made in the window between the two never matches again.
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path

import pytest
from app.epub_backend import Book, new_book, new_document, new_ncx, new_nav, TocLink

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests" / "fixtures"))

warnings.filterwarnings("ignore")

from app.chapter_detect import (  # noqa: E402
    flatten_content_blocks,
    ranked_heading_boundaries,
)
from app.epub import safe_read_epub, spine_documents_from_book  # noqa: E402
from app.epub_resplit import resplit_uploaded_epub  # noqa: E402
from app.proof_flags import flag_key  # noqa: E402


def _monolith(tmp_path: Path, n_chapters: int = 6) -> bytes:
    """One document whose chapter openings are marked the way a book-mode PDF
    conversion marks them.

    Six chapters of 3 000 words, because `detect_monolith` only offers a
    re-split to a body carrying `MONOLITH_MIN_WORDS` (15 000) — a smaller
    fixture returns unchanged bytes and every assertion below passes for the
    wrong reason.
    """
    from app.pdf_epub import accepted_book_sections, blocks_to_xhtml
    from app.pdf_extract import Block

    blocks: list[Block] = []
    for i in range(n_chapters):
        blocks.append(Block("heading", f"Chapter Title {i}", 0, size=16.0))
        blocks.append(Block("paragraph", " ".join(["word"] * 3000), 0, size=10.0))
    starts = frozenset(accepted_book_sections(blocks))
    assert starts, "the fixture must be accepted by the gate"

    book = new_book()
    book.set_identifier("mono")
    book.set_title("A Book")
    book.set_language("en")
    doc = new_document(title="A Book", file_name="book.xhtml", lang="en")
    doc.set_content(blocks_to_xhtml(blocks, "A Book", chapter_starts=starts).encode("utf-8"))
    book.add_item(doc)
    book.toc = (TocLink("book.xhtml", "A Book", "book"),)
    book.add_item(new_ncx())
    book.add_item(new_nav())
    book.spine = ["nav", doc]
    from app.epub import epub_safe_write
    out = tmp_path / "mono.epub"
    epub_safe_write(book, out)
    return out.read_bytes()


def _boundaries(data: bytes, tmp_path: Path) -> list[dict]:
    p = tmp_path / "probe.epub"
    p.write_bytes(data)
    docs, *_ = spine_documents_from_book(safe_read_epub(str(p)))
    return [{"block_index": b.block_index, "title": b.title, "kind": b.kind,
             "anchor": b.anchor}
            for b in ranked_heading_boundaries(flatten_content_blocks(docs))]


def test_a_dismissal_made_before_the_cut_is_orphaned_by_it(tmp_path):
    """The defect, stated as a measurement. This is why the cut had to move."""
    data = _monolith(tmp_path)
    before_path = tmp_path / "before.epub"
    before_path.write_bytes(data)
    before, *_ = spine_documents_from_book(safe_read_epub(str(before_path)))
    stored = flag_key(before[0][0], "…the upper", "the lower…")

    after = resplit_uploaded_epub(data, _boundaries(data, tmp_path))
    after_path = tmp_path / "after.epub"
    after_path.write_bytes(after)
    docs, *_ = spine_documents_from_book(safe_read_epub(str(after_path)))
    looked_up = flag_key(docs[0][0], "…the upper", "the lower…")

    assert before[0][0] != docs[0][0], "the cut must mint new chapter ids"
    assert stored != looked_up, (
        "if these ever match, the orphaning is gone and this test should say so"
    )


# ── The command that moves the cut ──────────────────────────────────────────

def _folder(tmp_path: Path, data: bytes) -> Path:
    """A conversion folder, hard-linked pair and all."""
    root = tmp_path / "conv"
    root.mkdir()
    (root / "source.epub").write_bytes(data)
    (root / "A Book.epub").hardlink_to(root / "source.epub")
    (root / "meta.json").write_text("{}", encoding="utf-8")
    return root


def _run_resplit(root: Path, bounds: list[dict], tmp_path: Path) -> dict:
    payload = tmp_path / "b.json"
    payload.write_text(json.dumps({"boundaries": bounds}), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(REPO / "cli" / "sidecar.py"), "resplit",
         str(root), str(payload)],
        capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
        env={**dict(__import__("os").environ),
             "LIBYX_WORK_DIR": str(tmp_path / "work"),
             "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return json.loads(proc.stdout.strip() or "{}")


def test_the_command_cuts_the_book_in_place(tmp_path):
    data = _monolith(tmp_path)
    root = _folder(tmp_path, data)
    out = _run_resplit(root, _boundaries(data, tmp_path), tmp_path)
    assert out.get("ok") is True, out
    assert out["chapters"] == 6
    assert out["changed"] is True
    docs, *_ = spine_documents_from_book(safe_read_epub(str(root / "source.epub")))
    assert len(docs) == 6


def test_the_hard_linked_twin_is_cut_too(tmp_path):
    """The folder holds the book under two names sharing one inode — the reading
    view reads one, the run registers the other. A bare atomic write breaks the
    link and leaves them looking at different bytes."""
    data = _monolith(tmp_path)
    root = _folder(tmp_path, data)
    _run_resplit(root, _boundaries(data, tmp_path), tmp_path)
    a = (root / "source.epub").stat()
    b = (root / "A Book.epub").stat()
    assert a.st_ino == b.st_ino, "the two names came apart"
    docs, *_ = spine_documents_from_book(safe_read_epub(str(root / "A Book.epub")))
    assert len(docs) == 6


def test_cutting_an_already_cut_book_changes_nothing(tmp_path):
    """The frontend clears its staged boundaries after a successful cut, but a
    resume, a retry or a second confirm must not cut twice."""
    data = _monolith(tmp_path)
    root = _folder(tmp_path, data)
    bounds = _boundaries(data, tmp_path)
    _run_resplit(root, bounds, tmp_path)
    once = (root / "source.epub").read_bytes()
    second = _run_resplit(root, bounds, tmp_path)
    assert second["changed"] is False
    assert (root / "source.epub").read_bytes() == once


def test_a_folder_without_a_source_is_refused(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    out = _run_resplit(root, [], tmp_path)
    assert out.get("ok") is False
    assert "source.epub" in out.get("error", "")


def test_the_cut_book_no_longer_claims_to_have_no_chapters(tmp_path):
    """The visible half of the bug: a scorecard reading "18 of 18" that still
    carried "No chapter divisions" and a large-chapter warning, because only
    `rep.chapters` had been patched. Re-measuring is what clears them."""
    from app.translatability import assess_epub
    data = _monolith(tmp_path)
    root = _folder(tmp_path, data)
    _run_resplit(root, _boundaries(data, tmp_path), tmp_path)
    rep = assess_epub(root / "source.epub")
    assert rep.n_chapters == 6
    assert not rep.is_monolith
    assert "monolith_no_chapters" not in {s.key for s in rep.signals}
    assert "large_chapters" not in {s.key for s in rep.signals}
