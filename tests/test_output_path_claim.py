"""One live job per destination file (D-703).

Ron's report: two books translated at once, both cancelled, both resumed with a
new model, both finished — and one file on disk, with both Library cards
revealing it. `docs/OUTPUT_PATH_COLLISION_INVESTIGATION.md` walked every layer
and found each one keying correctly on `epub_id`/`job_id`. The destination file
is the single value in the chain that is NOT derived from the book: it comes
from the Save dialog, is taken verbatim, and was never checked against anyone
else's.

The only guard that existed was the OS dialog's "file exists — overwrite?", and
concurrency is exactly what disarms it: both dialogs are shown at start, before
either run has written anything, so neither file exists to ask about. That is
why the bug needed Ron's steps 1-6 and not fewer.

Asserted here:

1. Two spellings of one path compare equal — the Windows extended-length prefix
   that `validate_output_path` returns is the one that actually occurs
   (measured: every recorded destination on the reporter's own shelf carries it).
2. A live job's claim blocks a second job and names it.
3. A finished, failed or cancelled job blocks nothing — the claim is released by
   the status, so no handler has to remember to let go.
4. The refusal happens before the handler spends anything, and says so.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from app.job_runner import JobRunner, normalise_output_path
from cli import sidecar


@pytest.fixture
def runner(tmp_path):
    return JobRunner(str(tmp_path / "state.db"))


# ── the comparison ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("prefixed, bare", [
    # What `validate_output_path` (lib.rs) hands back, via std::fs::canonicalize,
    # against what an older build stored. Both name one file — and the prefixed
    # spelling is not hypothetical: every destination recorded on the reporter's
    # own shelf carries it.
    (r"\\?\D:\shelf\Ax (Swedish).epub",
     r"D:\shelf\Ax (Swedish).epub"),
    (r"\\?\UNC\server\share\Ax.epub", r"\\server\share\Ax.epub"),
])
def test_the_extended_length_prefix_names_the_same_file(prefixed, bare):
    """Platform-independent: the prefix is stripped before any path parsing."""
    assert normalise_output_path(prefixed) == normalise_output_path(bare)


@pytest.mark.skipif(os.name != "nt", reason="Windows path parsing")
def test_a_detour_through_the_parent_is_the_same_file():
    assert (normalise_output_path(r"D:\shelf\archive\..\Ax.epub")
            == normalise_output_path(r"D:\shelf\Ax.epub"))


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive on Windows only")
def test_case_alone_does_not_make_a_second_file():
    assert (normalise_output_path(r"D:\shelf\AX.EPUB")
            == normalise_output_path(r"d:\shelf\ax.epub"))


def test_two_different_files_stay_different():
    assert (normalise_output_path("/tmp/Ax.epub")
            != normalise_output_path("/tmp/Shotgun.epub"))


# ── the claim ───────────────────────────────────────────────────────────────

DEST = "/tmp/books/Ax (Swedish).epub"


@pytest.mark.asyncio
async def test_a_live_job_owns_its_destination(runner):
    await runner.start()
    try:
        await runner.set_state("job-a", status="running", epub_id="book-a",
                               output_path_claim=DEST)
        assert await runner.get_running_job_for_output_path(DEST) == "job-a"
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_job_does_not_block_itself(runner):
    """A restart of the same job_id is not a collision — F2's rule, reused."""
    await runner.start()
    try:
        await runner.set_state("job-a", status="running", epub_id="book-a",
                               output_path_claim=DEST)
        assert await runner.get_running_job_for_output_path(
            DEST, exclude_job_id="job-a") is None
    finally:
        await runner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["complete", "failed", "cancelled",
                                    "interrupted"])
async def test_a_finished_job_releases_its_destination(runner, status):
    """No explicit release anywhere: the status IS the claim's lifetime.

    This is why the guard needs no `finally` in four handlers — the shape that
    leaks a claim forever the first time an exit path is missed.
    """
    await runner.start()
    try:
        await runner.set_state("job-a", status="running", epub_id="book-a",
                               output_path_claim=DEST)
        await runner.set_state("job-a", status=status)
        assert await runner.get_running_job_for_output_path(DEST) is None
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_another_book_writing_elsewhere_is_no_obstacle(runner):
    await runner.start()
    try:
        await runner.set_state("job-a", status="running", epub_id="book-a",
                               output_path_claim="/tmp/books/Shotgun.epub")
        assert await runner.get_running_job_for_output_path(DEST) is None
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_running_job_with_no_claim_is_ignored(runner):
    """Every job that predates this feature has a row and no claim."""
    await runner.start()
    try:
        await runner.set_state("job-old", status="running", epub_id="book-a")
        assert await runner.get_running_job_for_output_path(DEST) is None
    finally:
        await runner.stop()


# ── the refusal ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_second_book_is_refused_and_told_which_file(runner):
    await runner.start()
    try:
        await runner.set_state("job-a", status="running", epub_id="book-a",
                               output_path_claim=DEST)
        refused = await sidecar._refuse_if_output_claimed(
            runner, "job-b", DEST, cmd="start")
        assert refused is True

        state = await runner.get_state("job-b")
        assert state["status"] == "failed"
        assert state["error_key"] == "error.outputPathClaimed"
        assert state["error_params"]["filename"] == "Ax (Swedish).epub"
        # The English fallback names the blocking job, for the log and for a
        # frontend too old to know the key.
        assert "job-a" in state["error"]
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_free_destination_is_not_refused(runner):
    await runner.start()
    try:
        assert await sidecar._refuse_if_output_claimed(
            runner, "job-b", DEST, cmd="start") is False
        assert (await runner.get_state("job-b")).get("status") != "failed"
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_no_destination_at_all_is_not_refused(runner):
    """A run with no chosen path writes inside its own book folder
    (`resolve_output_path`), which cannot collide by construction."""
    await runner.start()
    try:
        assert await sidecar._refuse_if_output_claimed(
            runner, "job-b", None, cmd="start") is False
    finally:
        await runner.stop()


GUARDED_HANDLERS = ("_handle_start", "_handle_start_batch",
                    "_handle_start_polish", "_handle_start_polish_batch")


def _handler_body(src: str, name: str) -> str:
    """One handler's source, from its `async def` to the next top-level one."""
    start = src.index(f"async def {name}(runner")
    nxt = src.find("\nasync def ", start + 1)
    return src[start:nxt if nxt != -1 else len(src)]


@pytest.mark.parametrize("handler", GUARDED_HANDLERS)
def test_every_handler_that_takes_a_destination_asks_and_claims(handler):
    """Asserted on source because executing these means a full paid start.

    The two preview handlers are deliberately absent: they write into the
    book's own preview/ folder, never a path the user picked, so they cannot
    collide with anything.
    """
    src = Path(sidecar.__file__).read_text(encoding="utf-8")
    body = _handler_body(src, handler)
    assert "_refuse_if_output_claimed(" in body, f"{handler} does not ask"
    assert "output_path_claim=str(output_path)" in body, f"{handler} claims nothing"
    # The refusal must come before the claim is written, and both before the
    # book is touched — a guard after the spend is not a guard.
    assert (body.index("_refuse_if_output_claimed(")
            < body.index("output_path_claim=str(output_path)"))


def test_the_guard_sits_beside_the_one_that_guards_the_book():
    """Two questions, one place, so neither can be added without the other.

    They refuse for different reasons — that book is busy / that file is taken
    — and a start handler that asked only the first is what shipped.
    """
    src = Path(sidecar.__file__).read_text(encoding="utf-8")
    for handler in GUARDED_HANDLERS:
        body = _handler_body(src, handler)
        assert re.search(
            r"_refuse_if_book_busy\([^)]*\):\n\s+return\n"
            r"\s+if await _refuse_if_output_claimed\(", body, re.S), handler
