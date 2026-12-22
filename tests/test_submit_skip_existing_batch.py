"""Integration tests for Fix C step 2 — translate_book_batch_job must not
resubmit when an in-flight batch already exists.

Origin: Fix C investigation §3.1. arq retries the submit job whenever
the worker dies between submit_batch_job returning and set_batch_state
persisting. Without the skip, the provider gets a second batch and the
user pays twice. Skip activates when batch_metadata.json (or the SQLite
mirror) shows status in {"submitted", "polling", "ready_to_finalize"}.

Session 6: migrated from _FakeRedis+ctx to make_runner (JobRunner).

Run with: python3 -m pytest tests/test_submit_skip_existing_batch.py -v
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402
from app.epub_backend import write_book, new_book, new_document, new_ncx, new_nav


def _setup_book_with_existing_batch_meta(
    work_root: Path,
    epub_id: str,
    *,
    status: str,
    provider_batch_id: str = "existing-batch-id",
) -> Path:
    """Build a minimal book directory with batch_metadata.json already
    in place — simulating the state after a previous submit attempt
    succeeded but the worker died before returning."""
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)

    epub_bytes = build_epub_with_landmarks([
        ("bodymatter", "html/ch1.xhtml", "Kapitel 1"),
    ])
    (book_root / "source.epub").write_bytes(epub_bytes)

    meta = {
        "epub_id": epub_id,
        "job_id": "test-job-id",
        "provider": "mistral",
        "provider_batch_id": provider_batch_id,
        "model": "mistral/mistral-large-latest",
        "target_language": "svenska",
        "submitted_at": 0.0,
        "next_check_at": 0.0,
        "poll_step": 0,
        "total_chapters": 1,
        "custom_id_map": {"chapter_0000": "chap1"},
        "status": status,
    }
    (book_root / "batch_metadata.json").write_text(
        json.dumps(meta), encoding="utf-8",
    )
    return book_root


def _run_submit(epub_id: str, work_root: Path, make_runner) -> tuple[dict, list]:
    """Run translate_book_batch_job with the providers stubbed out and
    return (result_dict, list_of_submit_calls)."""
    from app import jobs
    from app.storage import BookPaths

    fake_paths = BookPaths(epub_id=epub_id, root=work_root / epub_id)
    submit_calls: list = []

    def fake_submit(*args, **kwargs):
        submit_calls.append((args, kwargs))
        return ("new-batch-id", {})

    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.submit_batch_job", side_effect=fake_submit), \
             patch("app.jobs.save_batch_metadata"):
            return await jobs.translate_book_batch_job(
                runner,
                job_id="test-job-id",
                epub_id=epub_id,
                target_language="svenska",
                model="mistral/mistral-large-latest",
                glossary_mode="single",
            )

    return asyncio.run(_run()), submit_calls


# ── tests ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("status", ["submitted", "polling", "ready_to_finalize"])
def test_submit_skips_when_batch_in_flight(
    tmp_path: Path, status: str, make_runner,
) -> None:
    """For each status that means "the provider has a batch and we're
    expecting it to make progress", the retry must early-return with
    the existing provider_batch_id and not call submit_batch_job."""
    epub_id = f"test-{status}"
    work_root = tmp_path / "work"
    _setup_book_with_existing_batch_meta(
        work_root, epub_id, status=status,
        provider_batch_id="existing-batch-id",
    )

    result, submit_calls = _run_submit(epub_id, work_root, make_runner)

    assert submit_calls == [], (
        f"submit_batch_job must not run when status={status!r}; "
        f"got {len(submit_calls)} call(s)"
    )
    assert result["provider_batch_id"] == "existing-batch-id"
    assert result.get("skipped_resubmit") is True
    assert result["total_chapters"] == 1


def test_submit_runs_when_no_existing_batch_meta(
    tmp_path: Path, make_runner,
) -> None:
    """If there's no prior batch_metadata.json (genuinely first run),
    submit must proceed normally — the skip is opt-in for retries,
    not a general gate."""
    from app import jobs
    from app.storage import BookPaths

    epub_id = "fresh-run"
    work_root = tmp_path / "work"
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([
            ("bodymatter", "html/ch1.xhtml", "Kapitel 1"),
        ]),
    )

    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    submit_calls: list = []

    def fake_submit(*args, **kwargs):
        submit_calls.append((args, kwargs))
        return ("new-batch-id-fresh", {"chapter_0000": "chap1"})

    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.submit_batch_job", side_effect=fake_submit), \
             patch("app.jobs.save_batch_metadata"):
            return await jobs.translate_book_batch_job(
                runner,
                job_id="fresh-job-id",
                epub_id=epub_id,
                target_language="svenska",
                model="mistral/mistral-large-latest",
                glossary_mode="single",
            )

    result = asyncio.run(_run())

    assert len(submit_calls) == 1, (
        f"submit_batch_job must run on a fresh job; got {len(submit_calls)}"
    )
    assert result["provider_batch_id"] == "new-batch-id-fresh"
    assert result.get("skipped_resubmit") is None


def test_total_translatable_chapters_counts_chapters_not_sub_batches(
    tmp_path: Path, make_runner,
) -> None:
    """D-172 regression: a chapter large enough to split into multiple
    sub-batches must still count as ONE translatable chapter.

    Pre-fix the submit loop recorded `len(chapters)` — the flattened sub-batch
    list (one entry per split piece) — so a book with big chapters logged more
    translatable_chapters than it had (e.g. 36 chapters → 51 sub-batches,
    yielding the impossible translatable > total). The polish cost estimate
    reads this as book.chapter_count, inflating the quote.
    """

    from app import jobs
    from app.storage import BookPaths
    from app.jobs import _translate_sub_batch_max_blocks

    # One prose chapter with more blocks than THIS MODEL's cap → splits into
    # >= 2 sub-batches. Built via ebooklib directly (the build_epub fixture
    # stubs body text, so it can't produce multi-block content).
    #
    # Derived from the same function the submit loop calls, not from the bare
    # constant. It was `_MAX_BLOCKS_PER_BATCH + 6` and went stale the moment the
    # cap became provider-gated (D-313): 70 blocks no longer split on Mistral,
    # the fixture stopped producing the condition under test, and the test failed
    # on its own precondition rather than on D-172's invariant — which is
    # untouched, and is the only thing this test is about.
    n_blocks = _translate_sub_batch_max_blocks("mistral/mistral-large-latest") + 6
    ps = "".join(
        f"<p>Mening nummer {i} med tillracklig svensk text har for ett eget block.</p>"
        for i in range(n_blocks)
    )
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Kapitel</title>'
        f'</head><body>{ps}</body></html>'
    ).encode("utf-8")
    epub_id = "split-chapter"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    book = new_book()
    book.set_identifier("split-1"); book.set_title("Split"); book.set_language("sv")
    item = new_document(uid="ch1", file_name="ch1.xhtml", lang="sv")
    item.set_content(content)
    book.add_item(item)
    book.spine = [item]
    book.add_item(new_ncx()); book.add_item(new_nav())
    write_book(book, book_root / "source.epub")

    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.submit_batch_job",
                   side_effect=lambda *a, **k: ("split-batch-id", {})), \
             patch("app.jobs.save_batch_metadata"):
            result = await jobs.translate_book_batch_job(
                runner, job_id="split-job", epub_id=epub_id,
                target_language="svenska",
                model="mistral/mistral-large-latest",
                glossary_mode="single",
            )
        return result, await runner.get_state("split-job")

    result, state = asyncio.run(_run())

    # The chapter genuinely split — more batch requests than chapters. This is
    # what made len(chapters) diverge from the chapter count.
    assert result["total_chapters"] >= 2, "fixture must split the one chapter"
    # The fix: translatable_chapters is the CHAPTER count (1), not sub-batches.
    assert state["total_translatable_chapters"] == 1


@pytest.mark.parametrize("status", ["failed", "cancelled", "finalized"])
def test_submit_runs_when_status_is_terminal(
    tmp_path: Path, status: str, make_runner,
) -> None:
    """Terminal statuses don't gate a resubmit — a "failed" batch is
    not in flight, so a fresh attempt must be allowed to start a new
    batch. (Operational policy choice; could be tightened later.)"""
    epub_id = f"terminal-{status}"
    work_root = tmp_path / "work"
    _setup_book_with_existing_batch_meta(
        work_root, epub_id, status=status,
        provider_batch_id="dead-batch-id",
    )

    result, submit_calls = _run_submit(epub_id, work_root, make_runner)

    assert len(submit_calls) == 1, (
        f"submit_batch_job must run when prior status={status!r}; "
        f"got {len(submit_calls)} call(s)"
    )
    assert result["provider_batch_id"] == "new-batch-id"
