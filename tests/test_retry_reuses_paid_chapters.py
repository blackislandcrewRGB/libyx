"""Try again, on a failed run, must not buy the finished chapters a second time.

The failed screen renders a debrief that says, in as many words, "Chapters kept:
6 of 12 — saved, and already paid for" (`_renderFailureDebrief`). Directly under
that sentence sits the filled button, and until this was fixed it re-translated
all twelve.

The mechanism, because the fix is one line in `retryJob` and the reason it
matters is spread across three files:

  * The chapters are reused by a run that TARGETS the same `epub_id` — the
    translate loop's `xhtml_path.exists()` skip (app/jobs.py) is a test against
    the paths of the book the job was pointed at.
  * `retryJob` re-entered the config screen by PATH, leaving `pendingReuseEpubId`
    null, so the start payload carried `epub_path` and no `epub_id`.
  * `cli/sidecar.py`'s start handler has no dedupe on a path: the `else` arm
    calls `new_book`, which mints a fresh `uuid4` with an empty `chapters/`. The
    resume-skip then finds nothing, and the user pays twice and gets a duplicate
    Library card.

Section 3 pins that third step, because it is what makes the first two
load-bearing: if a future dedupe made a by-path retry safe, these assertions
should be re-read rather than deleted.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")
SIDECAR = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")


def _fn(source: str, head: str) -> str:
    """The body of a top-level function, up to its closing brace at column 0."""
    assert head in source, f"{head!r} not found — the function was renamed"
    return source.split(head, 1)[1].split("\n}\n", 1)[0]


def _code(body: str) -> str:
    """Drop comment lines — every assertion is about what the code does, and the
    comments quote the very identifiers being searched for."""
    return "\n".join(
        ln for ln in body.splitlines()
        if not ln.lstrip().startswith(("//", "*", "/*", "///"))
    )


RETRY = _code(_fn(MAIN, "function retryJob("))


# ─── 1. retryJob keeps the failed run's book ────────────────────────────────

def test_retry_captures_the_epub_id_before_clearing_it():
    """`lastEpubId` is the failed run's book and `retryJob` resets it. The
    capture has to come first, or the reuse target is always null."""
    capture = RETRY.find("const failedEpubId")
    clear = RETRY.find("lastEpubId = null")
    assert capture != -1, "retryJob no longer captures the failed run's epub_id"
    assert clear != -1, "retryJob no longer resets lastEpubId"
    assert capture < clear, (
        "retryJob captures the epub_id AFTER clearing lastEpubId, so the reuse "
        "target is null on every retry and the by-path branch runs"
    )


def test_retry_goes_through_the_shared_reuse_door():
    """Not a second reuse path beside the Library's — `enterTranslateReuse` is
    what binds `pendingReuseEpubId`, which every downstream reader depends on."""
    assert "enterTranslateReuse(" in RETRY, (
        "retryJob no longer reuses the registered book; a retry by path "
        "re-registers it and re-pays for every finished chapter"
    )


def test_the_by_path_retry_is_only_the_no_book_fallback():
    """A failure that never registered a book (unreadable EPUB, a refusal before
    the upload) has nothing on disk to reuse and keeps the old behaviour. That
    branch must sit AFTER the reuse one, never in front of it."""
    reuse = RETRY.find("enterTranslateReuse(")
    by_path = RETRY.find("path: lastFile.path")
    assert by_path != -1, "the no-book fallback is gone"
    # Checked explicitly: `find` answers -1 for a missing needle, and -1 sorts
    # before every real index — so the ordering assertion below PASSES on the
    # very code this test exists to fail (a retryJob with no reuse branch at
    # all). Caught by reverting the fix and re-running.
    assert reuse != -1, "retryJob has no reuse branch to put first"
    assert reuse < by_path, (
        "the by-path re-registration runs before the reuse branch, so a "
        "registered book is re-uploaded and re-paid for anyway"
    )


def test_a_polish_retry_never_takes_the_translate_reuse_door():
    """`enterTranslateReuse` targets the translate config screen. A polish run's
    `lastEpubId` is a real book id, so without this guard a polish retry whose
    `selectedPolishBook` had been cleared would land on the wrong screen."""
    assert 'jobKind === "polish" ? null : lastEpubId' in RETRY, (
        "the polish guard on the captured epub_id is gone"
    )


# ─── 2. The binding reaches the start payload ───────────────────────────────

def test_entering_reuse_binds_the_pending_epub_id():
    body = _code(_fn(MAIN, "async function enterTranslateReuse("))
    assert "applyGlossaryReusePrefill(" in body, (
        "enterTranslateReuse no longer calls the function that sets "
        "pendingReuseEpubId — the retry would render a reuse screen that "
        "starts a fresh registration"
    )
    prefill = _code(_fn(MAIN, "async function applyGlossaryReusePrefill("))
    assert "pendingReuseEpubId = epubId" in prefill


def test_both_start_paths_send_the_id_instead_of_the_path():
    """The payload is what the sidecar branches on. Both speeds, because a
    failed batch run retries into a batch start."""
    for head in ("async function startRealtimeTranslation(",
                 "async function startBatchTranslation("):
        body = _code(_fn(MAIN, head))
        assert "epubPath:" in body and "reuseEpubId ? null : s.path" in body, (
            f"{head} no longer suppresses epub_path on a reuse run"
        )
        assert "epubId:" in body and "reuseEpubId ?? null" in body, (
            f"{head} no longer sends the reused epub_id"
        )


# ─── 3. Why the path branch is not safe ─────────────────────────────────────

def test_the_sidecar_registers_a_fresh_book_for_every_path_payload():
    """No dedupe on `epub_path`. This is the premise the whole fix rests on: if
    it ever stops being true, re-read the assertions above rather than trusting
    them."""
    start = SIDECAR.split("async def _handle_start(", 1)
    assert len(start) == 2, "the start handler was renamed"
    body = start[1].split("\nasync def ", 1)[0]
    assert "if epub_id_in:" in body, "the reuse arm is gone"
    assert "new_book(" in body, "the fresh-registration arm is gone"
    reuse_arm = body.find("if epub_id_in:")
    register = body.find("new_book(")
    assert reuse_arm < register, (
        "the start handler registers before it checks for a reused id"
    )


def test_the_resume_skip_is_keyed_on_the_targeted_book():
    """`xhtml_path` is built from the job's own BookPaths, so a new epub_id means
    an empty chapters/ and a full re-translation — the cost this fix avoids."""
    jobs = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    assert "if xhtml_path.exists():" in jobs, (
        "the per-chapter resume-skip is gone; Resume, Recover and a retry all "
        "stop being free"
    )
