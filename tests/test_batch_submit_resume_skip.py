"""BS — translate_book_batch_job must not re-submit chapters already on disk.

The submit loop walked the whole spine and sent every chapter the picker had
not deselected, regardless of what `chapters/` already held. Finalize then
skipped each chapter that already had a file, so the provider was paid for
translations that were fetched and thrown away unread:

  * a targeted re-translation (chapter review view, D-232) paid for the WHOLE
    book and updated the one chapter whose file had been deleted;
  * every resume of a half-finished batch re-paid for the chapters it had;
  * the estimate did not catch either — it scales on `willBeTranslated`, which
    prices only the chapters whose files are gone (~50x understated).

Realtime never had this: its resume-skip is a file-existence check
(`xhtml_path.exists()` in translate_book_job). These tests pin the same
mechanism onto the batch submit path, and pin the two things that must NOT
change with it: the book-level translatable count and the run's record of what
it passed through untranslated.

Run with: python3 -m pytest tests/test_batch_submit_resume_skip.py -v
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

_TRANSLATED = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Kapitel</title>'
    "</head><body><p>Detta kapitel ar redan oversatt till svenska.</p></body>"
    "</html>"
).encode("utf-8")


def _build_book(work_root: Path, epub_id: str, n_chapters: int = 3):
    """A book with `n_chapters` ordinary bodymatter chapters, nothing on disk."""
    from app.storage import BookPaths

    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([
            ("bodymatter", f"html/ch{i}.xhtml", f"Kapitel {i}")
            for i in range(1, n_chapters + 1)
        ]),
    )
    return BookPaths(epub_id=epub_id, root=book_root)


def _spine_chapter_ids(paths) -> list[str]:
    """The PROSE chapter_ids the submit loop will iterate, in spine order.

    The fixture's nav document rides along in the spine and is classified
    non-translatable on every run (that is correct — it is the navigation
    document), so it is dropped here to keep each assertion about the chapters
    the test actually controls."""
    from app.jobs import _read_spine_documents

    doc_items, _landmarks, _toc, _fixed = _read_spine_documents(paths.source)
    return [cid for cid, name, _raw in doc_items if name != "nav.xhtml"]


def _prewrite(paths, chapter_ids: list[str]) -> None:
    """Put translated chapter files on disk, as a previous run would have."""
    from app.storage import safe_id

    paths.chapters.mkdir(parents=True, exist_ok=True)
    for cid in chapter_ids:
        (paths.chapters / f"{safe_id(cid)}.xhtml").write_bytes(_TRANSLATED)


def _run_submit(paths, make_runner, *, job_id: str = "bs-job",
                chapter_overrides: "dict[str, bool] | None" = None):
    """Run the submit job with the provider stubbed; return
    (result, submitted_chapter_ids, job_state)."""
    from app import jobs

    submitted: list[list[str]] = []

    def fake_submit(*_args, **kwargs):
        submitted.append([c["chapter_id"] for c in kwargs["chapters"]])
        return ("stub-batch-id", {})

    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.submit_batch_job", side_effect=fake_submit), \
             patch("app.jobs.save_batch_metadata"):
            result = await jobs.translate_book_batch_job(
                runner,
                job_id=job_id,
                epub_id=paths.epub_id,
                target_language="svenska",
                model="mistral/mistral-large-latest",
                glossary_mode="single",
                chapter_overrides=chapter_overrides,
            )
        return result, await runner.get_state(job_id)

    result, state = asyncio.run(_run())
    return result, (submitted[0] if submitted else None), state


# ── the money fix ────────────────────────────────────────────────────────


def test_only_chapters_missing_from_disk_are_submitted(
    tmp_path: Path, make_runner,
) -> None:
    """The core of BS: two of three chapters are already translated, so only
    the third may reach the provider. Pre-fix all three were submitted."""
    paths = _build_book(tmp_path / "work", "bs-partial", n_chapters=3)
    ids = _spine_chapter_ids(paths)
    assert len(ids) == 3, "fixture must yield three spine chapters"
    _prewrite(paths, ids[:2])

    result, submitted, state = _run_submit(paths, make_runner)

    assert submitted == [ids[2]], (
        f"only the chapter without a file may be submitted; got {submitted}"
    )
    assert result["total_chapters"] == 1
    assert state["reused_chapters"] == 2


def test_fresh_book_still_submits_every_chapter(
    tmp_path: Path, make_runner,
) -> None:
    """The skip is a resume mechanism, not a general gate — a book with an
    empty chapters/ must still go to the provider whole."""
    paths = _build_book(tmp_path / "work", "bs-fresh", n_chapters=3)
    ids = _spine_chapter_ids(paths)

    result, submitted, state = _run_submit(paths, make_runner)

    assert submitted == ids
    assert result["total_chapters"] == 3
    assert state.get("reused_chapters", 0) == 0


def test_targeted_redo_submits_only_the_invalidated_chapter(
    tmp_path: Path, make_runner,
) -> None:
    """End-to-end shape of the chapter review view's re-do: every chapter is
    translated, the user ticks one, `invalidate_chapters_for_retranslate`
    deletes its file — and exactly that chapter is re-submitted. This is the
    flow that used to bill the whole book for one chapter's worth of work."""
    from app.storage import invalidate_chapters_for_retranslate

    paths = _build_book(tmp_path / "work", "bs-redo", n_chapters=3)
    ids = _spine_chapter_ids(paths)
    _prewrite(paths, ids)

    cleared = invalidate_chapters_for_retranslate(paths, [ids[1]])
    assert cleared == 1, "the review view's invalidation must remove the file"

    result, submitted, _state = _run_submit(paths, make_runner)

    assert submitted == [ids[1]]
    assert result["total_chapters"] == 1


# ── what must NOT change with it ─────────────────────────────────────────


def test_reused_chapters_are_not_recorded_as_skipped(
    tmp_path: Path, make_runner,
) -> None:
    """`skipped_chapter_names` is the run's record of what it passed through
    UNTRANSLATED, and chapter_status._unchanged_intent reads it as "the user
    chose to skip this". A reused chapter holds a translation; naming it there
    would make the chapter review view report it as skipped."""
    paths = _build_book(tmp_path / "work", "bs-names", n_chapters=3)
    ids = _spine_chapter_ids(paths)
    _prewrite(paths, ids[:2])

    _result, _submitted, state = _run_submit(paths, make_runner)

    # Nothing at all. The nav document used to stand here — it is no longer a
    # chapter (`epub.spine_documents_from_book`), and neither reused chapter may
    # take its place.
    assert state.get("skipped_chapter_names") == [], (
        "reused chapters must not be reported as skipped: "
        f"{state.get('skipped_chapter_names')}"
    )
    assert state.get("skipped_non_translatable") == 0


def test_a_non_translatable_verdict_never_overwrites_an_existing_file(
    tmp_path: Path, make_runner,
) -> None:
    """The classifier can change its mind between runs (skip_boilerplate
    toggled, heuristic changed). Realtime survives that — its resume-skip runs
    BEFORE the classifier, so an earlier run's translation stays. Batch wrote
    the source straight over it and the paid translation was gone.

    The chapter is still named in skipped_chapter_names: that list is the run's
    record of what it did not translate, and the chapter review view reads it as
    the only evidence of "the user skipped this". A preserved translation is not
    mislabelled by it — compute_chapter_states compares content first.
    """
    from app.storage import safe_id

    paths = _build_book(tmp_path / "work", "bs-preserve", n_chapters=2)
    ids = _spine_chapter_ids(paths)
    _prewrite(paths, [ids[0]])
    before = (paths.chapters / f"{safe_id(ids[0])}.xhtml").read_bytes()

    # Force the classifier to call that same chapter non-translatable.
    _result, submitted, state = _run_submit(
        paths, make_runner, chapter_overrides={ids[0]: False},
    )

    after = (paths.chapters / f"{safe_id(ids[0])}.xhtml").read_bytes()
    assert after == before, (
        "a non-translatable verdict must not overwrite an existing translation"
    )
    assert submitted == [ids[1]]
    # …and the run still records that it passed the chapter through.
    assert ids[0] not in (submitted or [])
    names = state.get("skipped_chapter_names") or []
    assert len(names) == 1, (
        f"the deselected chapter must be recorded; got {names}"
    )


def test_translatable_count_stays_book_level_across_a_resume(
    tmp_path: Path, make_runner,
) -> None:
    """total_translatable_chapters means "chapters this BOOK can translate"
    (Rust reads it as chapter_count for the polish estimate; the colophon
    prints it as "x of y" — D-172), not "chapters this run submitted". A
    resume that skips two of three must still report three, or the book
    shrinks every time it is resumed."""
    paths = _build_book(tmp_path / "work", "bs-count", n_chapters=3)
    ids = _spine_chapter_ids(paths)
    _prewrite(paths, ids[:2])

    _result, _submitted, state = _run_submit(paths, make_runner)

    assert state["total_translatable_chapters"] == 3


# ── nothing left to submit ───────────────────────────────────────────────


def test_all_chapters_present_completes_without_creating_a_batch(
    tmp_path: Path, make_runner,
) -> None:
    """The picker openly offers this ("all N reused"), so it must not fail.
    Nothing is submitted, nothing is billed, and the already-built EPUB is
    handed back. Pre-fix this path submitted — and paid for — the whole book."""
    from app.storage import resolve_output_path

    paths = _build_book(tmp_path / "work", "bs-nothing", n_chapters=3)
    ids = _spine_chapter_ids(paths)
    _prewrite(paths, ids)
    output = resolve_output_path(paths, "svenska")
    output.write_bytes(b"PK\x03\x04 pretend epub")

    result, submitted, state = _run_submit(paths, make_runner)

    assert submitted is None, "no batch may be created when there is nothing to do"
    assert result["status"] == "complete"
    assert result["submitted_requests"] == 0
    assert result["reused_chapters"] == 3
    assert result["output_path"] == str(output)
    assert state["status"] == "complete"


def test_all_chapters_present_but_no_epub_ends_terminally(
    tmp_path: Path, make_runner,
) -> None:
    """Chapters complete but never assembled (a run interrupted between the
    chapter writes and the rebuild): there is no file to hand over, so the job
    must not claim a translation it cannot produce — and must still not create
    a batch.

    It ends 'failed', not 'skipped': "skipped" is absent from is_terminal
    (lib.rs) and from the frontend's terminal check, so a job ending there
    leaves the progress screen spinning. The message says what to do and that
    nothing was charged."""
    paths = _build_book(tmp_path / "work", "bs-noepub", n_chapters=2)
    _prewrite(paths, _spine_chapter_ids(paths))

    result, submitted, state = _run_submit(paths, make_runner)

    assert submitted is None, "no batch may be created when there is nothing to do"
    assert result["status"] == "failed"
    assert state["status"] == "failed"
    assert state["error_key"] == "error.batchAllTranslatedNoEpub"
    assert "nothing was charged" in state["error"]


def test_no_output_failure_key_exists_in_en_json() -> None:
    """The failure above is user-facing, so its i18n key must resolve. A key
    that only exists in the Python call site renders as the raw key string."""
    import json

    en = json.loads(
        (Path(__file__).parent.parent / "src/i18n/locales/en.json")
        .read_text(encoding="utf-8"),
    )
    assert "error.batchAllTranslatedNoEpub" in en


def test_book_with_no_translatable_chapters_still_fails(
    tmp_path: Path, make_runner,
) -> None:
    """The empty-submit branch must not swallow the genuine error: a book with
    nothing translatable and nothing on disk still fails loudly."""
    from app import jobs
    from app.storage import BookPaths

    book_root = tmp_path / "work" / "bs-empty"
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([("copyright-page", "html/c.xhtml", "Copyright")]),
    )
    paths = BookPaths(epub_id="bs-empty", root=book_root)

    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.submit_batch_job",
                   side_effect=AssertionError("must not submit")), \
             patch("app.jobs.save_batch_metadata"):
            with pytest.raises(RuntimeError, match="No translatable chapters"):
                await jobs.translate_book_batch_job(
                    runner, job_id="bs-empty-job", epub_id="bs-empty",
                    target_language="svenska",
                    model="mistral/mistral-large-latest",
                    glossary_mode="single",
                )
        return await runner.get_state("bs-empty-job")

    state = asyncio.run(_run())
    assert state["status"] == "failed"
