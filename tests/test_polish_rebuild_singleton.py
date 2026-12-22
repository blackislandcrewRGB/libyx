"""Regression + port tests for the polish chapter-loop and outer job.

Regression: polish rebuild calls colophon/TOC/EPUB-write once per book,
not once per ITEM_DOCUMENT.

A 2026-05-08 refactor (commit ae9b93c) removed a `with tempfile/try`
wrapper around the rebuild block but left the body indented at the
for-loop's level. Result: _try_inject_colophon, translate_book_toc,
and epub_safe_write all ran inside `for item in
book.get_items_of_type(ebooklib.ITEM_DOCUMENT):` — producing N stacked
colophon pages, N× TOC translations, and N× EPUB writes for an N-doc
book. Trump book ended up with 53 colophon pages.

This test asserts each operation is called exactly once for a
multi-document book.

Session 5: migrated from _FakeRedis+ctx to JobRunner (make_runner);
added state-roundtrip, cancel-flow, and intensity cross-function tests.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


def test_polish_rebuild_calls_colophon_and_toc_once_per_book(
    tmp_path: Path,
    make_runner,
) -> None:
    from app import jobs
    from app.storage import BookPaths, safe_id

    epub_id = "polish-rebuild-test"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)

    # 4 chapters — without the fix this triggers 5+ rebuild iterations
    # (one per ITEM_DOCUMENT, including nav.xhtml). With the fix: 1.
    landmarks = [
        ("bodymatter", f"html/ch{i}.xhtml", f"Kapitel {i}")
        for i in range(1, 5)
    ]
    epub_bytes = build_epub_with_landmarks(landmarks)
    source_path = book_root / "source.epub"
    source_path.write_bytes(epub_bytes)

    (book_root / "meta.json").write_text(
        json.dumps({
            "epub_id": epub_id,
            "title": "Test Book",
            "author": "Test Author",
            "language": "en",
            "filename": "test.epub",
        }),
        encoding="utf-8",
    )

    # Pre-populate polish_chapters so the per-chapter loop short-circuits
    # via xhtml_path.exists() — we only care about the rebuild block.
    polish_chapters = book_root / "polish_chapters"
    polish_chapters.mkdir()
    chapter_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        '<head><title>x</title></head><body><p>polished</p></body></html>'
    )
    # NB: the loop keys on safe_id(chapter_id), not the bare id. Writing
    # "ch1.xhtml" here never short-circuited anything: every chapter went to
    # polish_chapter_blocks and made a REAL network call, whose 401 the broad
    # per-chapter `except Exception` swallowed. The test passed on the rebuild
    # assertions while doing live provider I/O. Surfaced when F4 narrowed that
    # except and the auth error stopped being silent.
    for i in range(1, 5):
        (polish_chapters / f"{safe_id(f'ch{i}')}.xhtml").write_text(
            chapter_xhtml, encoding="utf-8",
        )

    paths = BookPaths(epub_id=epub_id, root=book_root)

    doc_items = [
        (
            f"ch{i}",
            f"html/ch{i}.xhtml",
            chapter_xhtml.encode("utf-8"),
        )
        for i in range(1, 5)
    ]

    runner = make_runner()

    inject_colophon_calls: list = []
    translate_toc_calls: list = []
    epub_write_calls: list = []

    def _spy_inject(*args, **kwargs) -> None:
        inject_colophon_calls.append((args, kwargs))

    async def _spy_translate_toc(*args, **kwargs) -> None:
        translate_toc_calls.append((args, kwargs))

    def _spy_epub_write(*args, **kwargs) -> None:
        epub_write_calls.append((args, kwargs))

    async def _run():
        await runner.start()
        await jobs._run_polish_chapter_loop_and_build(
            runner=runner,
            job_id="test-job",
            epub_id=epub_id,
            target_language="svenska",
            intensity="standard",
            model="mistral/mistral-large-latest",
            custom_instructions="",
            glossary_dict=None,
            doc_items=doc_items,
            source_by_chapter_id=None,
            structural_source_path=source_path,
            landmarks_map={},
            include_colophon=True,
        )

    with (
        patch("app.jobs.book_paths", return_value=paths),
        patch("app.jobs._try_inject_colophon", side_effect=_spy_inject),
        patch("app.jobs.translate_book_toc", side_effect=_spy_translate_toc),
        patch("app.jobs.epub_safe_write", side_effect=_spy_epub_write),
        patch("app.jobs._try_normalize_asterisks", return_value=None),
        patch("app.jobs._post_normalize_finalise", return_value=None),
        patch("app.jobs._save_polish_summary"),
        patch(
            "app.jobs._emit_single_pass_calibration",
            new=AsyncMock(return_value=None),
        ),
    ):
        asyncio.run(_run())

    assert len(inject_colophon_calls) == 1, (
        f"_try_inject_colophon ran {len(inject_colophon_calls)}× — should be 1. "
        "Indentation regression: the rebuild block leaked back into the "
        "ITEM_DOCUMENT loop."
    )
    assert len(translate_toc_calls) == 1, (
        f"translate_book_toc ran {len(translate_toc_calls)}× — should be 1."
    )
    assert len(epub_write_calls) == 1, (
        f"epub_safe_write ran {len(epub_write_calls)}× — should be 1."
    )


# ── state-roundtrip ─────────────────────────────────────────────────────────


def test_polish_chapter_loop_final_state_lands_in_runner(
    tmp_path: Path,
    make_runner,
) -> None:
    """After a successful run (all chapters pre-polished), get_state must
    reflect status=complete, phase=done, and output_path set."""
    from app import jobs
    from app.storage import BookPaths, safe_id

    epub_id = "roundtrip-polish"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)

    source_path = book_root / "source.epub"
    source_path.write_bytes(
        build_epub_with_landmarks([
            ("bodymatter", "html/ch1.xhtml", "Chapter 1"),
        ])
    )
    (book_root / "meta.json").write_text(
        json.dumps({"epub_id": epub_id, "title": "T", "author": "A",
                    "language": "en", "filename": "t.epub"}),
        encoding="utf-8",
    )
    polish_chapters = book_root / "polish_chapters"
    polish_chapters.mkdir()
    chapter_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        '<head><title>x</title></head><body><p>polished</p></body></html>'
    )
    # safe_id, not the bare id — see the note in the test above.
    (polish_chapters / f"{safe_id('ch1')}.xhtml").write_text(
        chapter_xhtml, encoding="utf-8",
    )

    doc_items = [("ch1", "html/ch1.xhtml", chapter_xhtml.encode("utf-8"))]
    paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        await jobs._run_polish_chapter_loop_and_build(
            runner=runner,
            job_id="roundtrip-job",
            epub_id=epub_id,
            target_language="Swedish",
            intensity="thorough",
            model="claude-sonnet-4-6",
            custom_instructions="",
            glossary_dict=None,
            doc_items=doc_items,
            source_by_chapter_id=None,
            structural_source_path=source_path,
            landmarks_map={},
        )
        return await runner.get_state("roundtrip-job")

    with (
        patch("app.jobs.book_paths", return_value=paths),
        patch("app.jobs._try_inject_colophon"),
        patch("app.jobs.translate_book_toc", new=AsyncMock()),
        patch("app.jobs.epub_safe_write"),
        patch("app.jobs._try_normalize_asterisks", return_value=None),
        patch("app.jobs._post_normalize_finalise", return_value=None),
        patch("app.jobs._save_polish_summary"),
        patch("app.jobs._emit_single_pass_calibration", new=AsyncMock()),
    ):
        state = asyncio.run(_run())

    assert state["status"] == "complete"
    assert state["phase"] == "done"
    assert state["phase_label"] == "Polish ready"
    assert state.get("output_path") is not None


# ── cancel-flow ──────────────────────────────────────────────────────────────


def test_polish_chapter_loop_cancel_flow(
    tmp_path: Path,
    make_runner,
) -> None:
    """When runner.cancel(job_id) is called before the chapter loop starts,
    the first chapter cancel-check fires, the job returns early with
    status='cancelled', and cancelled_at_chapter is persisted in state."""
    from app import jobs
    from app.storage import BookPaths, safe_id

    epub_id = "cancel-polish"
    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)

    source_path = book_root / "source.epub"
    source_path.write_bytes(
        build_epub_with_landmarks([
            ("bodymatter", "html/ch1.xhtml", "Ch1"),
            ("bodymatter", "html/ch2.xhtml", "Ch2"),
        ])
    )
    chapter_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        '<head><title>x</title></head><body><p>text</p></body></html>'
    )
    doc_items = [
        ("ch1", "html/ch1.xhtml", chapter_xhtml.encode("utf-8")),
        ("ch2", "html/ch2.xhtml", chapter_xhtml.encode("utf-8")),
    ]
    paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        await runner.cancel("cancel-polish-job")
        result = await jobs._run_polish_chapter_loop_and_build(
            runner=runner,
            job_id="cancel-polish-job",
            epub_id=epub_id,
            target_language="Swedish",
            intensity="standard",
            model="claude-sonnet-4-6",
            custom_instructions="",
            glossary_dict=None,
            doc_items=doc_items,
            source_by_chapter_id=None,
            structural_source_path=source_path,
            landmarks_map={},
        )
        state = await runner.get_state("cancel-polish-job")
        return result, state

    with patch("app.jobs.book_paths", return_value=paths):
        result, state = asyncio.run(_run())

    assert result["status"] == "cancelled"
    assert result["chapters_completed"] == 0
    assert state["status"] == "cancelled"
    assert state["phase"] == "cancelled"
    # cancelled_at_chapter routes to extra (not hot) — verifies extra roundtrip.
    assert state.get("cancelled_at_chapter") == 1


# ── cross-function intensity roundtrip ───────────────────────────────────────


def test_intensity_survives_extra_json_roundtrip(
    tmp_path: Path,
    make_runner,
) -> None:
    """intensity is not a hot column (not in _JOB_HOT_COLS) so it is
    stored in the `extra` JSON column. This test verifies the full
    roundtrip: outer function writes it via set_state, inner function
    reads it back via get_state (the same path _build_run_stats uses),
    and it survives the JSON serialisation in extra without corruption.

    This mirrors the production path where polish_book_job_source_aware
    writes intensity in the initial set_state call and
    _run_polish_chapter_loop_and_build reads it back for _build_run_stats.
    """
    from app.job_runner import JobRunner

    runner = make_runner()

    async def _run():
        await runner.start()
        # Simulate what polish_book_job_source_aware does: write intensity
        # alongside hot cols in the initial set_state.
        await runner.set_state(
            "intensity-job",
            status="running", phase="reading_epub",
            epub_id="some-book", target_language="Swedish",
            model="claude-sonnet-4-6", mode="polish-source-aware",
            intensity="thorough",          # → extra (not hot)
            submitted_at=1234567890.0,
        )
        # Simulate what _run_polish_chapter_loop_and_build does: mid-flight
        # get_state for _build_run_stats.
        state = await runner.get_state("intensity-job")
        return state

    state = asyncio.run(_run())

    assert state.get("intensity") == "thorough", (
        f"intensity must survive extra JSON roundtrip, got {state.get('intensity')!r}"
    )
    # Hot cols must also be intact.
    assert state["status"] == "running"
    assert state["model"] == "claude-sonnet-4-6"
    assert state["submitted_at"] == 1234567890.0
