"""Regression tests for the atomic-write helpers used everywhere chapter
output gets persisted.

Origin: Fix C investigation (docs/FIX_C_INVESTIGATION.md). On arq retry,
a worker that crashed mid-write to chapters/*.xhtml would leave a
half-written file that the resume logic then treated as "complete".
write_text_atomic / write_bytes_atomic move the write to a sibling .tmp
file, then os.replace it into place. POSIX guarantees os.replace is
atomic — observers see either the old contents or the new contents,
never a partial file.

epub_safe_write follows the same pattern for the rebuilt EPUB.

Run with: python3 -m pytest tests/test_atomic_writes.py -v
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from app.storage import write_bytes_atomic, write_text_atomic
from app.epub_backend import (
    BackendError, TocLeaf, new_book, new_document, new_ncx, new_nav)


# ── write_text_atomic ────────────────────────────────────────────────────


def test_write_text_atomic_creates_file_with_content(tmp_path: Path) -> None:
    target = tmp_path / "ch01.xhtml"
    write_text_atomic(target, "<p>Hej</p>")
    assert target.read_text(encoding="utf-8") == "<p>Hej</p>"


def test_write_text_atomic_overwrites_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "ch01.xhtml"
    target.write_text("old content", encoding="utf-8")
    write_text_atomic(target, "new content")
    assert target.read_text(encoding="utf-8") == "new content"


def test_write_text_atomic_leaves_no_tmp_on_success(tmp_path: Path) -> None:
    """The .tmp sibling must be cleaned up by the os.replace step. If a
    .tmp survives a successful write, a future retry might pick it up
    by accident or operators might mistake it for partial state."""
    target = tmp_path / "ch01.xhtml"
    write_text_atomic(target, "content")
    siblings = sorted(p.name for p in tmp_path.iterdir())
    assert siblings == ["ch01.xhtml"], (
        f"expected only ch01.xhtml, got {siblings}"
    )


def test_write_text_atomic_creates_parent_directories(tmp_path: Path) -> None:
    """Helper makes the parent dir if missing — same contract as
    Path.write_text after a typical mkdir(parents=True) call site."""
    target = tmp_path / "deep" / "nested" / "dir" / "ch01.xhtml"
    write_text_atomic(target, "content")
    assert target.read_text(encoding="utf-8") == "content"


def test_write_text_atomic_does_not_touch_destination_on_write_failure(
    tmp_path: Path,
) -> None:
    """If the .tmp write itself raises (e.g. disk full mid-write), the
    destination file must still hold the previous content. This is the
    core property the helper protects: never expose a half-written
    file to the next retry."""
    target = tmp_path / "ch01.xhtml"
    target.write_text("previous version", encoding="utf-8")

    with patch("pathlib.Path.write_text", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            write_text_atomic(target, "new content")

    assert target.read_text(encoding="utf-8") == "previous version", (
        "destination must remain at previous content on write failure"
    )


def test_write_text_atomic_does_not_touch_destination_on_replace_failure(
    tmp_path: Path,
) -> None:
    """Same property when os.replace itself fails (e.g. permission error
    on rename). The .tmp file may or may not survive — that's a
    cleanup nicety, not a correctness property — but the destination
    must be untouched."""
    target = tmp_path / "ch01.xhtml"
    target.write_text("previous version", encoding="utf-8")

    with patch("os.replace", side_effect=OSError("EXDEV cross-device")):
        with pytest.raises(OSError):
            write_text_atomic(target, "new content")

    assert target.read_text(encoding="utf-8") == "previous version"


def test_write_text_atomic_handles_path_without_suffix(tmp_path: Path) -> None:
    """Edge case: chapters get .xhtml suffix, but a file with no suffix
    should still work. with_suffix('' + '.tmp') gives '.tmp', which is
    a valid filename suffix."""
    target = tmp_path / "noext"
    write_text_atomic(target, "content")
    assert target.read_text(encoding="utf-8") == "content"


# ── write_bytes_atomic ───────────────────────────────────────────────────


def test_write_bytes_atomic_creates_file_with_content(tmp_path: Path) -> None:
    target = tmp_path / "ch01.xhtml"
    write_bytes_atomic(target, b"<p>Bytes</p>")
    assert target.read_bytes() == b"<p>Bytes</p>"


def test_write_bytes_atomic_does_not_touch_destination_on_failure(
    tmp_path: Path,
) -> None:
    target = tmp_path / "ch01.xhtml"
    target.write_bytes(b"previous bytes")

    with patch("pathlib.Path.write_bytes", side_effect=OSError("io error")):
        with pytest.raises(OSError):
            write_bytes_atomic(target, b"new bytes")

    assert target.read_bytes() == b"previous bytes"


def test_write_bytes_atomic_leaves_no_tmp_on_success(tmp_path: Path) -> None:
    target = tmp_path / "ch01.xhtml"
    write_bytes_atomic(target, b"content")
    siblings = sorted(p.name for p in tmp_path.iterdir())
    assert siblings == ["ch01.xhtml"]


# ── epub_safe_write atomicity ────────────────────────────────────────────


def test_epub_safe_write_writes_via_tmp_path(tmp_path: Path) -> None:
    """The rebuilt EPUB must also be atomically replaced — a partial
    output.epub on disk is read by ebooklib later in the same job and
    causes downstream BackendError crashes that look like "corrupt
    EPUB" but are really "we crashed mid-write last time"."""
    from app.epub import epub_safe_write

    book = new_book()
    book.set_identifier("test-uid")
    book.set_title("Test")
    book.set_language("en")
    chap = new_document(
        title="ch1", file_name="ch1.xhtml", lang="en",
    )
    chap.content = "<html><body><p>hej</p></body></html>"
    book.add_item(chap)
    book.spine = ["nav", chap]
    # A leaf, not the document object: `book.toc` holds owned entries between
    # `read_book` and `write_book`. ebooklib's writers accept a content
    # document sitting directly in the TOC and `from_backend` still converts
    # one (see `test_a_content_document_in_the_toc_converts_to_a_leaf`), but
    # nothing in Libyx produces that and this test is about the write being
    # atomic, not about the shape.
    book.toc = [TocLeaf(chap.file_name, chap.title, chap.get_id())]
    book.add_item(new_ncx())
    book.add_item(new_nav())

    target = tmp_path / "book.epub"
    epub_safe_write(book, target)

    # Destination exists, no leftover .epub.tmp.
    siblings = sorted(p.name for p in tmp_path.iterdir())
    assert siblings == ["book.epub"], siblings
    assert target.stat().st_size > 0


def test_epub_safe_write_keeps_previous_file_on_failure(
    tmp_path: Path,
) -> None:
    """If the backend's write raises, the destination must hold the
    previous version. We don't try to verify EPUB structure here —
    just the atomicity property."""
    from app.epub import epub_safe_write


    target = tmp_path / "book.epub"
    target.write_bytes(b"PREVIOUS")  # not a real EPUB; we just need bytes

    book = new_book()
    book.set_identifier("test-uid")
    book.set_title("Test")
    book.set_language("en")

    with patch(
        "app.epub_libyx.write_book", side_effect=OSError("simulated"),
    ):
        with pytest.raises(OSError):
            epub_safe_write(book, target)

    assert target.read_bytes() == b"PREVIOUS"


# ── .tmp cleanup on failure (R-04) ──────────────────────────────────────────


def test_write_text_atomic_removes_tmp_on_replace_failure(tmp_path: Path) -> None:
    """When os.replace raises, the .tmp sibling must be removed.

    Before R-04 the .tmp would be left on disk; the try/finally now
    guarantees cleanup even in the cross-device-rename failure path."""
    target = tmp_path / "ch01.xhtml"

    with patch("os.replace", side_effect=OSError("EXDEV cross-device")):
        with pytest.raises(OSError):
            write_text_atomic(target, "new content")

    leftover = list(tmp_path.glob("*.tmp"))
    assert leftover == [], f"stale .tmp files remain after failure: {leftover}"


def test_write_bytes_atomic_removes_tmp_on_replace_failure(tmp_path: Path) -> None:
    """Same cleanup guarantee for the bytes variant."""
    target = tmp_path / "ch01.xhtml"

    with patch("os.replace", side_effect=OSError("EXDEV cross-device")):
        with pytest.raises(OSError):
            write_bytes_atomic(target, b"new bytes")

    leftover = list(tmp_path.glob("*.tmp"))
    assert leftover == [], f"stale .tmp files remain after failure: {leftover}"


# ── sweep_stale_tmp_files (R-04) ─────────────────────────────────────────────


def test_sweep_stale_tmp_files_removes_orphans(tmp_path: Path) -> None:
    """Orphan .tmp files under root are removed; real files are untouched."""
    from app.storage import sweep_stale_tmp_files

    real = tmp_path / "a" / "ch01.xhtml"
    real.parent.mkdir()
    real.write_text("real content", encoding="utf-8")

    orphan1 = tmp_path / "a" / "ch01.xhtml.tmp"
    orphan1.write_text("stale", encoding="utf-8")
    orphan2 = tmp_path / "b" / "meta.json.tmp"
    orphan2.parent.mkdir()
    orphan2.write_text("stale", encoding="utf-8")

    count = sweep_stale_tmp_files(tmp_path)

    assert count == 2
    assert not orphan1.exists(), "orphan1 must be removed"
    assert not orphan2.exists(), "orphan2 must be removed"
    assert real.read_text(encoding="utf-8") == "real content", "real file must be untouched"


def test_sweep_stale_tmp_files_returns_zero_when_clean(tmp_path: Path) -> None:
    """Returns 0 when there are no .tmp files to sweep."""
    from app.storage import sweep_stale_tmp_files

    (tmp_path / "ch01.xhtml").write_text("content")
    assert sweep_stale_tmp_files(tmp_path) == 0


def test_sweep_stale_tmp_files_handles_empty_dir(tmp_path: Path) -> None:
    """Does not crash on an empty directory."""
    from app.storage import sweep_stale_tmp_files
    assert sweep_stale_tmp_files(tmp_path) == 0


# ── the backend stops swallowing a failed write (D-631) ────────────────────


def test_write_book_raises_when_the_write_produced_no_file(tmp_path: Path) -> None:
    """ebooklib's `write_epub` ends in `try: write() except IOError: pass`, and
    FileNotFoundError / PermissionError / ENOSPC are all OSError — so a missing
    output folder, a read-only target or a full disk returned normally and the
    caller saw success.

    `epub_safe_write` checked afterwards and nothing else did, so every other
    caller learned of the failure only when something later tried to open the
    file. The check lives at the backend now, which is the only place every
    caller goes through.
    """
    import errno

    from app.epub_backend import write_book

    book = new_book()
    book.set_identifier("x"); book.set_title("T"); book.set_language("en")
    chap = new_document(title="ch1", file_name="ch1.xhtml", lang="en")
    chap.content = "<html><body><p>hej</p></body></html>"
    book.add_item(chap); book.add_item(new_ncx()); book.add_item(new_nav())
    book.spine = ["nav", chap]
    book.toc = [TocLeaf(chap.file_name, chap.title, chap.get_id())]

    missing = tmp_path / "no-such-folder" / "out.epub"
    with pytest.raises(OSError) as caught:
        write_book(book, missing)
    assert caught.value.errno == errno.ENOENT
    assert "produced no file" in str(caught.value)
    assert not missing.exists()


def test_write_book_raises_when_the_write_left_an_empty_file(tmp_path: Path) -> None:
    """The other half of the guard, and the half no test reached.

    `write_book` asks two things — that the file exists and that it is not
    empty — and only the first had a test. The second is the shape a write
    that started and died produces: the writer opens the archive, the disk
    fills or the process is stopped, and what is left on disk is a zero-byte
    file that `exists()` answers yes to.

    The writer is patched rather than the disk, because the condition is
    "the backend returned normally and there are no bytes" and that is what
    the patch reproduces exactly. The previous backend swallowed `IOError`
    inside its writer, so the absent file was the only signal — which is why
    the check lives at the seam and stays there (D-631).
    """
    import errno
    from unittest.mock import patch

    from app.epub_backend import write_book

    book = new_book()
    book.set_identifier("x"); book.set_title("T"); book.set_language("en")
    chap = new_document(title="ch1", file_name="ch1.xhtml", lang="en")
    chap.content = "<html><body><p>hej</p></body></html>"
    book.add_item(chap); book.add_item(new_ncx()); book.add_item(new_nav())
    book.spine = ["nav", chap]
    book.toc = [TocLeaf(chap.file_name, chap.title, chap.get_id())]

    out = tmp_path / "out.epub"

    def _writes_nothing(_book, path, **_options):
        Path(path).write_bytes(b"")

    with patch("app.epub_libyx.write_book", _writes_nothing):
        with pytest.raises(OSError) as caught:
            write_book(book, out)
    assert caught.value.errno == errno.ENOENT
    assert "produced no file" in str(caught.value)
    assert out.exists() and out.stat().st_size == 0


def test_write_book_restores_the_owned_toc_even_when_the_write_fails(
    tmp_path: Path,
) -> None:
    """`write_book` swaps `book.toc` to the backend shape for the duration of
    the write and restores the owned one in a `finally`. The raise added by
    D-631 happens AFTER that block, so the restoration must still have run —
    otherwise a caller that catches the error is handed a book whose TOC is
    the wrong type.
    """
    from app.epub_backend import write_book

    book = new_book()
    book.set_identifier("x"); book.set_title("T"); book.set_language("en")
    chap = new_document(title="ch1", file_name="ch1.xhtml", lang="en")
    chap.content = "<html><body><p>hej</p></body></html>"
    book.add_item(chap); book.add_item(new_ncx()); book.add_item(new_nav())
    book.spine = ["nav", chap]
    owned = [TocLeaf(chap.file_name, chap.title, chap.get_id())]
    book.toc = owned

    with pytest.raises(OSError):
        write_book(book, tmp_path / "no-such-folder" / "out.epub")
    assert book.toc == owned
    assert all(isinstance(e, TocLeaf) for e in book.toc)


def test_write_book_returns_normally_when_the_file_is_there(tmp_path: Path) -> None:
    """The other side, so the check cannot become a blanket refusal."""
    from app.epub_backend import write_book

    book = new_book()
    book.set_identifier("x"); book.set_title("T"); book.set_language("en")
    chap = new_document(title="ch1", file_name="ch1.xhtml", lang="en")
    chap.content = "<html><body><p>hej</p></body></html>"
    book.add_item(chap); book.add_item(new_ncx()); book.add_item(new_nav())
    book.spine = ["nav", chap]
    book.toc = [TocLeaf(chap.file_name, chap.title, chap.get_id())]

    out = tmp_path / "out.epub"
    write_book(book, out)
    assert out.exists() and out.stat().st_size > 0
