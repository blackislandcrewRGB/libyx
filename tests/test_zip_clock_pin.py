"""The written EPUB's archive clock is the book's, not the machine's (D-645).

`zipfile.writestr` given a string name stamps the entry with
`time.localtime()`, and ebooklib passes strings for every entry it writes. So
the delivered archive carried the wall clock in a field `unzip -l` shows,
differing between two runs of an unchanged tree — the one rule of 26 that
stopped `docs/FINGERPRINT_INSTRUMENT_AUDIT.md`.

What is pinned here: the derivation is a pure function of the book, the stamp
reaches every entry of the delivered file, the patch changes nothing but the
clock, and the three post-write rewriters do not put the wall clock back.
"""
from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from app.epub_backend import (
    TocLeaf, _pinned_date_time, new_book, new_document, new_nav, new_ncx,
    new_resource, pin_zip_timestamps, write_book,
)

REPO = Path(__file__).resolve().parents[1]


def _book(uid: str = "urn:isbn:9780000000001"):
    book = new_book()
    book.set_identifier(uid); book.set_title("Tiny"); book.set_language("en")
    ch = new_document(uid="ch1", file_name="ch1.xhtml", title="One", lang="en")
    ch.set_content(b"<html><body><p>Hello there, reader.</p></body></html>")
    book.add_item(ch)
    book.add_item(new_resource(uid="css", file_name="s.css",
                               media_type="text/css", content=b"p{margin:0}"))
    book.add_item(new_ncx()); book.add_item(new_nav())
    book.toc = [TocLeaf("ch1.xhtml", "One", "ch1")]
    book.spine = ["nav", ch]
    return book


def _stamps(path: Path) -> set[tuple]:
    with zipfile.ZipFile(path) as zf:
        return {i.date_time for i in zf.infolist()}


# ── the derivation ──────────────────────────────────────────────────────────


def test_the_same_uid_always_gives_the_same_six_numbers():
    assert _pinned_date_time("urn:isbn:1") == _pinned_date_time("urn:isbn:1")


def test_different_books_get_different_stamps():
    seen = {_pinned_date_time(f"urn:isbn:{n}") for n in range(200)}
    assert len(seen) > 190, "the derivation collapses distinct books together"


def test_the_stamp_is_in_the_past_and_inside_the_dos_range():
    for n in range(500):
        y, mo, d, h, mi, s = _pinned_date_time(f"urn:uuid:{n}")
        assert 1980 <= y <= 2009, y
        datetime(y, mo, d, h, mi, s)          # raises on an impossible date
        assert s % 2 == 0, "DOS time stores seconds in two-second units"


def test_a_book_with_no_identifier_still_gets_a_stamp():
    assert _pinned_date_time(None) == _pinned_date_time("")


def test_the_derivation_reads_no_clock_and_no_timezone(tmp_path):
    """Two interpreters, two timezones, one answer — the whole point."""
    code = ("import sys; sys.path.insert(0, %r);"
            "from app.epub_backend import _pinned_date_time;"
            "print(_pinned_date_time('urn:isbn:9780000000001'))" % str(REPO))
    got = []
    for tz in ("UTC", "Pacific/Kiritimati"):
        env = {**os.environ, "TZ": tz}
        got.append(subprocess.run([sys.executable, "-c", code], env=env,
                                  capture_output=True, text=True,
                                  encoding="utf-8",
                                  cwd=str(REPO)).stdout.strip())
    assert got[0] and got[0] == got[1], got


# ── it reaches the delivered file ───────────────────────────────────────────


def test_every_entry_of_the_written_book_carries_the_pinned_stamp(tmp_path):
    book = _book()
    out = tmp_path / "a.epub"
    write_book(book, out)
    assert _stamps(out) == {_pinned_date_time(book.uid)}


def test_two_writes_of_one_book_agree_on_the_clock(tmp_path):
    a, b = tmp_path / "a.epub", tmp_path / "b.epub"
    write_book(_book(), a)
    write_book(_book(), b)
    assert _stamps(a) == _stamps(b)


def test_two_different_books_do_not(tmp_path):
    a, b = tmp_path / "a.epub", tmp_path / "b.epub"
    write_book(_book("urn:isbn:9780000000001"), a)
    write_book(_book("urn:isbn:9780000000002"), b)
    assert _stamps(a) != _stamps(b)


# ── the patch changes the clock and nothing else ────────────────────────────


def test_pinning_leaves_every_crc_and_every_byte_of_content(tmp_path):
    src = tmp_path / "a.epub"
    write_book(_book(), src)
    with zipfile.ZipFile(src) as zf:
        before = {i.filename: (i.CRC, i.compress_type, i.compress_size,
                               zf.read(i.filename)) for i in zf.infolist()}
        order_before = zf.namelist()
    stamped = pin_zip_timestamps(src, (1999, 12, 31, 23, 59, 58))
    with zipfile.ZipFile(src) as zf:
        after = {i.filename: (i.CRC, i.compress_type, i.compress_size,
                              zf.read(i.filename)) for i in zf.infolist()}
        order_after = zf.namelist()
    assert stamped == len(before)
    assert before == after
    assert order_before == order_after
    assert _stamps(src) == {(1999, 12, 31, 23, 59, 58)}


def test_the_pinned_archive_still_passes_zipfile_s_own_check(tmp_path):
    src = tmp_path / "a.epub"
    write_book(_book(), src)
    pin_zip_timestamps(src, (1999, 12, 31, 23, 59, 58))
    with zipfile.ZipFile(src) as zf:
        assert zf.testzip() is None
        assert zf.namelist()[0] == "mimetype"
        assert zf.infolist()[0].compress_type == zipfile.ZIP_STORED


# ── the rewriters that run after the write ──────────────────────────────────


@pytest.mark.parametrize("path", ["app/epub.py", "app/typography.py"])
def test_no_rewriter_re_mints_the_mimetype_header(path):
    """Three post-write rewriters rebuild the archive entry by entry, and each
    carried `info.date_time` for every entry except `mimetype`, which it minted
    fresh — putting the wall clock back into one header of every book they
    touch. The pin is only worth having if none of them does that."""
    text = (REPO / path).read_text(encoding="utf-8")
    assert 'ZipInfo("mimetype")' not in text, (
        f"{path} re-mints the mimetype header without a date_time; carry "
        "`info.date_time` like every other entry (D-645)")
