"""A book that loses its harvested TOC titles says so (D-637).

`harvest_toc_titles` seeds `toc_titles.json` from an EPUB the book already
produced, so a rebuild does not either ship a source-language table of contents
or send a paid request behind a button the user has every reason to think is
free. When either read raises it returns 0 — correctly, because a harvest
failure should cost a table of contents and not the book.

The defect was the silence. One line, `could not read a book (%s)`, named no
book and did not distinguish the two reads. Measured over all 1 003 books: the
delivered read fails for exactly **one**, the book D-634 left as a named
exception, and its warning was indistinguishable from any other. The
distinction matters more than it looks — a failed *source* read is the user's
book being malformed, a failed *delivered* read is Libyx unable to read back
what Libyx just wrote, and only the second is our defect.

Redaction is part of the contract: an ebooklib error carries the path it could
not find, and this line is meant to survive into a bug report (D-610).
"""
from __future__ import annotations

import logging

import pytest

import app.rebuild as rb
from app.storage import BookPaths


def _paths(tmp_path) -> BookPaths:
    root = tmp_path / "book"
    root.mkdir(parents=True, exist_ok=True)
    return BookPaths(epub_id="abc123def456", root=root)


class _Book:
    def __init__(self, toc) -> None:
        self.toc = toc


def _both_files(tmp_path):
    paths = _paths(tmp_path)
    paths.source.write_bytes(b"x")
    delivered = tmp_path / "out.epub"
    delivered.write_bytes(b"y")
    return paths, delivered


def test_a_failed_delivered_read_names_the_book_and_the_exception(
        tmp_path, monkeypatch, caplog) -> None:
    paths, delivered = _both_files(tmp_path)
    seen = []

    def read(p):
        seen.append(p)
        if p == delivered:
            raise KeyError("There is no item named 'js/kobo.js' in the archive")
        return _Book([])

    monkeypatch.setattr(rb, "safe_read_epub", read)
    with caplog.at_level(logging.WARNING, logger="app.rebuild"):
        assert rb.harvest_toc_titles(paths, delivered, "Swedish") == 0

    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "delivered" in msg, "which of the two reads failed must be in the line"
    assert "out.epub" in msg, "the book must be named"
    assert "KeyError" in msg, "the exception type must be named"
    assert "kobo.js" in msg, "the underlying reason must survive"


def test_a_failed_source_read_is_reported_as_the_source(
        tmp_path, monkeypatch, caplog) -> None:
    """And it short-circuits: the delivered EPUB is never opened, because there
    is nothing left to pair it against."""
    paths, delivered = _both_files(tmp_path)
    opened = []

    def read(p):
        opened.append(p)
        raise ValueError("bad zip")

    monkeypatch.setattr(rb, "safe_read_epub", read)
    with caplog.at_level(logging.WARNING, logger="app.rebuild"):
        assert rb.harvest_toc_titles(paths, delivered, "Swedish") == 0

    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "source" in msg and "delivered" not in msg
    assert opened == [paths.source], "the delivered read must not be attempted"


def test_the_line_is_redacted(tmp_path, monkeypatch, caplog) -> None:
    """Both the path and the exception message go through `redact_paths`. The
    exception is the one that has bitten five times: it carries a path Libyx
    never chose to log."""
    paths, delivered = _both_files(tmp_path)

    def read(_p):
        raise FileNotFoundError("/Users/someone/Books/A Book.epub is missing")

    monkeypatch.setattr(rb, "safe_read_epub", read)
    with caplog.at_level(logging.WARNING, logger="app.rebuild"):
        rb.harvest_toc_titles(paths, delivered, "Swedish")

    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "/Users/someone/" not in msg
    assert "/Users/<USER>/" in msg


def test_it_still_does_not_raise(tmp_path, monkeypatch) -> None:
    """Tolerance was never the defect. A harvest failure costs a table of
    contents; aborting the rebuild over it would cost the book."""
    paths, delivered = _both_files(tmp_path)
    monkeypatch.setattr(
        rb, "safe_read_epub",
        lambda _p: (_ for _ in ()).throw(RuntimeError("anything at all")))
    assert rb.harvest_toc_titles(paths, delivered, "Swedish") == 0


def test_a_missing_delivered_file_is_not_a_failure(tmp_path, monkeypatch,
                                                   caplog) -> None:
    """`return 0` before either read, and no warning: there is no delivery to
    harvest from, which is the ordinary state of a book that has never been
    translated."""
    paths = _paths(tmp_path)
    paths.source.write_bytes(b"x")
    with caplog.at_level(logging.WARNING, logger="app.rebuild"):
        assert rb.harvest_toc_titles(paths, tmp_path / "nope.epub", "Swedish") == 0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
