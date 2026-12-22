"""Size caps for large (illustrated / magazine) EPUBs — D-273.

Two things are pinned here:

  1. **Both** surfaces that can refuse an oversized file apply the same caps.
     Before D-273 only the job-start upload preflight checked. The drop-time
     assess had no gate at all, so a 350 MB magazine assessed green, rendered a
     scorecard, a chapter picker and a price — and the refusal landed only when
     the user pressed Start. Same failure shape as D-272: one surface gated, the
     sibling forgotten. The `test_every_size_gate_goes_through_the_shared_helper`
     test is the structural guard: a third surface that hand-rolls its own
     comparison against the constants fails here rather than shipping half-gated.

  2. The bytes-vs-path extractors agree. `_as_epub_path` exists to keep a 500 MB
     book from being copied twice per call; if the path branch ever diverged
     from the bytes branch, the glossary and voice passes would silently read a
     different book than the tests do.

The caps themselves are deliberately NOT asserted at an exact value — that is a
tuning number. What is asserted is the invariant that makes them coherent: the
uncompressed cap must exceed the on-disk cap, or the zip-bomb guard would reject
every file the size guard admits.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import zipfile
from pathlib import Path

import pytest

from app import epub as epub_module
from app import epub_backend as _backend
from app.epub import extract_book_chapters, extract_book_text
from app.job_runner import JobRunner
from cli import sidecar
from tests.fixtures.build_epub import build_epub_with_landmarks

REPO_ROOT = Path(__file__).resolve().parents[1]


def _valid_epub_bytes() -> bytes:
    return build_epub_with_landmarks([("bodymatter", "ch1.xhtml", "Chapter 1")])


# ── the caps themselves ─────────────────────────────────────────────────────

def test_cap_admits_a_real_illustrated_magazine():
    # The reported case that motivated the raise: 250-500 MB reflowable
    # magazines. 200 MB refused them; the pipeline was measured linear and
    # comfortable at 501 MB (docs/LARGE_EPUB_MAGAZINE_INVESTIGATION.md §4).
    assert sidecar._MAX_EPUB_BYTES >= 500 * 1024 * 1024


def test_uncompressed_cap_exceeds_disk_cap():
    # Otherwise the zip-bomb guard would refuse every file the size guard lets
    # through — an EPUB never compresses to smaller than nothing.
    assert sidecar._MAX_EPUB_UNCOMPRESSED_BYTES > sidecar._MAX_EPUB_BYTES


# ── the shared helper ───────────────────────────────────────────────────────

def test_size_error_none_for_normal_book(tmp_path):
    p = tmp_path / "ok.epub"
    p.write_bytes(_valid_epub_bytes())
    assert sidecar._epub_size_error(p) is None


def test_size_error_message_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setattr(sidecar, "_MAX_EPUB_BYTES", 10)
    p = tmp_path / "big.epub"
    p.write_bytes(_valid_epub_bytes())
    msg = sidecar._epub_size_error(p)
    assert msg is not None
    # Says the actual size, the actual limit, and what the user can do.
    assert "Libyx opens files up to" in msg
    assert "downsampling" in msg


def test_size_error_is_silent_on_unreadable_input(tmp_path):
    # The helper must never be the thing that refuses a book it cannot measure —
    # the callers own those error paths and produce better messages.
    junk = tmp_path / "junk.epub"
    junk.write_bytes(b"not a zip at all")
    assert sidecar._epub_size_error(junk) is None
    assert sidecar._epub_size_error(tmp_path / "missing.epub") is None


def test_size_error_catches_zip_bomb(tmp_path, monkeypatch):
    monkeypatch.setattr(sidecar, "_MAX_EPUB_UNCOMPRESSED_BYTES", 10)
    p = tmp_path / "bomb.epub"
    p.write_bytes(_valid_epub_bytes())
    msg = sidecar._epub_size_error(p)
    assert msg is not None and "expands" in msg


# ── both surfaces, same caps (the D-272 lesson) ─────────────────────────────

def test_upload_preflight_refuses_oversized(tmp_path, monkeypatch):
    monkeypatch.setattr(sidecar, "_MAX_EPUB_BYTES", 10)
    p = tmp_path / "big.epub"
    p.write_bytes(_valid_epub_bytes())

    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            out = await sidecar._validate_and_read_epub_upload(
                runner, "job1", p, cmd="start",
            )
            assert out is None
            row = await runner.get_state("job1")
            assert row["status"] == "failed"
            assert "Libyx opens files up to" in row["error"]
        finally:
            await runner.stop()

    asyncio.run(_inner())


def test_assess_refuses_oversized_at_drop_time(tmp_path, monkeypatch, capfd):
    """The surface that had no gate at all before D-273.

    `_run_assess` writes its JSON to the real fd 1, so the payload is read back
    through capfd rather than a return value.
    """
    monkeypatch.setattr(sidecar, "_MAX_EPUB_BYTES", 10)
    p = tmp_path / "big.epub"
    p.write_bytes(_valid_epub_bytes())

    rc = sidecar._run_assess(str(p))
    assert rc == 0
    payload = json.loads(capfd.readouterr().out.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "Libyx opens files up to" in payload["error"]


def test_assess_still_reports_a_normal_book(tmp_path, capfd):
    # The gate must not have cost the happy path its report.
    p = tmp_path / "ok.epub"
    p.write_bytes(_valid_epub_bytes())

    rc = sidecar._run_assess(str(p))
    assert rc == 0
    payload = json.loads(capfd.readouterr().out.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert "chapters" in payload["report"]


def test_every_size_gate_goes_through_the_shared_helper():
    """Structural pin: the caps are compared in exactly ONE place.

    D-272's lesson, made mechanical. A future surface that needs to refuse an
    oversized book must call `_epub_size_error`; hand-rolling
    `size > _MAX_EPUB_BYTES` somewhere else is how the drop-time gap happened in
    the first place, and it fails here instead of shipping.
    """
    src = (REPO_ROOT / "cli" / "sidecar.py").read_text(encoding="utf-8")
    # Strip the definition block so its own comparisons don't count.
    body = src.split("def _epub_size_error", 1)[1]
    after_helper = body.split("\ndef ", 2)
    helper_src, rest = after_helper[0], "def ".join(after_helper[1:])
    assert "_MAX_EPUB_BYTES" in helper_src, "helper must be the one doing the compare"

    for const in ("_MAX_EPUB_BYTES", "_MAX_EPUB_UNCOMPRESSED_BYTES"):
        stray = [
            ln for ln in rest.splitlines()
            if const in ln and re.search(r"[<>]=?\s*" + const + r"|" + const + r"\s*[<>]", ln)
        ]
        assert not stray, (
            f"{const} is compared outside _epub_size_error: {stray}. "
            "Call the helper instead — see this test's docstring."
        )


# ── bytes vs path must agree ────────────────────────────────────────────────

def test_extractors_accept_a_path_and_agree_with_bytes(tmp_path):
    body = build_epub_with_landmarks([
        ("bodymatter", "ch1.xhtml", "Chapter One"),
        ("bodymatter", "ch2.xhtml", "Chapter Two"),
    ])
    p = tmp_path / "book.epub"
    p.write_bytes(body)

    assert extract_book_chapters(p) == extract_book_chapters(body)
    assert extract_book_text(p) == extract_book_text(body)
    assert extract_book_chapters(p), "fixture must actually yield chapter text"


def test_path_input_writes_no_temp_file(tmp_path, monkeypatch):
    """The whole point of the path branch: no whole-file copy.

    Measured cost of the copies on a 501 MB book was 1 753 MB peak RSS vs the
    ~540 MB a plain read costs (D-273). A regression here is invisible on the
    2 MB novels the suite otherwise uses, so it is pinned rather than measured.
    """
    p = tmp_path / "book.epub"
    p.write_bytes(_valid_epub_bytes())

    import app.epub as E

    calls = []
    real = E.tempfile.NamedTemporaryFile

    def _spy(*a, **kw):
        calls.append(kw.get("suffix"))
        return real(*a, **kw)

    monkeypatch.setattr(E.tempfile, "NamedTemporaryFile", _spy)

    extract_book_chapters(p)
    assert calls == [], "a path input must not be spooled through a temp file"

    extract_book_chapters(p.read_bytes())
    assert calls == [".epub"], "a bytes input still needs the temp-file shape"


def test_assess_opens_the_book_exactly_once(tmp_path, monkeypatch):
    """The drop-time assessment must parse the EPUB once, not four times.

    ebooklib holds every manifest item's bytes in memory, so each redundant
    open is a full copy of the book. Measured on a 501 MB illustrated book:
    four opens peaked at 1 753 MB, one open at 560 MB — the difference between
    ~3.5x and ~1.1x the file size, and the reason the 1 GB cap is safe (D-273).

    Counted at `ebooklib.epub.read_epub`, the single bottom of every path
    (`safe_read_epub`, `extract_epub_metadata`, `read_epub_cover_data_url` all
    funnel here), so a new re-open anywhere under assess trips this.
    """


    p = tmp_path / "book.epub"
    p.write_bytes(build_epub_with_landmarks([
        ("bodymatter", "ch1.xhtml", "Chapter One"),
        ("bodymatter", "ch2.xhtml", "Chapter Two"),
    ]))

    # **Counted at the adapter, not at ebooklib.** The invariant is "the book
    # is opened once", which is true of whichever backend is selected; spying
    # on `ebooklib.epub.read_epub` measured it only for the default one and
    # counted a comfortable zero for any other. `read_book` is the seam both
    # go through, and it is patched in each module that imported the name.
    opens = []
    real = _backend.read_book

    def _spy(path, *a, **kw):
        opens.append(str(path))
        return real(path, *a, **kw)

    import app.storage as S
    for holder in (_backend, epub_module, S):
        monkeypatch.setattr(holder, "read_book", _spy, raising=False)

    from app.translatability import assess_epub
    report = assess_epub(str(p))

    assert report.chapters, "assessment must still produce its report"
    assert len(opens) == 1, (
        f"assess_epub opened the EPUB {len(opens)} time(s); it must reuse the "
        "one parsed book — pass `book=` / spine_documents_from_book instead of "
        "re-reading the path."
    )


@pytest.mark.parametrize("fn_name", ["extract_epub_metadata", "read_epub_cover_data_url"])
def test_storage_readers_accept_an_open_book(tmp_path, monkeypatch, fn_name):
    """`book=` must actually short-circuit the open, not just be accepted."""

    import app.storage as S
    from app.epub import safe_read_epub

    p = tmp_path / "book.epub"
    p.write_bytes(_valid_epub_bytes())
    book = safe_read_epub(p)

    opens = []
    real = _backend.read_book
    for holder in (_backend, epub_module, S):
        monkeypatch.setattr(
            holder, "read_book",
            lambda path, *a, **kw: (opens.append(str(path)), real(path, *a, **kw))[1],
            raising=False,
        )

    getattr(S, fn_name)(p, book=book)
    assert opens == [], f"{fn_name}(book=…) must not re-open the file"

    # …and without it, the path branch still works.
    getattr(S, fn_name)(p)
    assert len(opens) == 1


def test_no_production_caller_re_reads_the_file_into_bytes():
    """Pin the call sites the raise depends on.

    `extract_book_chapters(paths.source.read_bytes())` is the shape that made
    the glossary and voice passes cost ~2x the file in RAM. Six call sites were
    converted; this fails if one comes back.
    """
    offenders = []
    for rel in ("app/jobs.py", "app/calibration.py", "cli/sidecar.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for m in re.finditer(
            r"extract_(?:book_chapters|book_text|chapters)\([^)]*read_bytes\(\)", text
        ):
            line = text[:m.start()].count("\n") + 1
            offenders.append(f"{rel}:{line}")
    assert not offenders, (
        "pass the Path, not its bytes — see app.epub._as_epub_path: " + ", ".join(offenders)
    )
