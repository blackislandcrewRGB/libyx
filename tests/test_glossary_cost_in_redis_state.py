"""Tests for glossary_cost_usd seeding into job state at translate-job start.

The live "Cost so far" panel in `_side_active.html` reads `usage_by_model`
from job state and multiplies by per-Mtok rates client-side
(`app/static/js/epyx.js`). Glossary calls happened in a separate prior
job and never make it into translate's `usage_by_model`, so without this
seed the live panel under-reports total spend by the glossary cost
(typically €0.05–€0.30) for the entire run.

`translate_book_job` now loads `_load_glossary_calibration` once at job
start and pushes `glossary_cost_usd` into state via the initial
`set_state` call. The JS adds it on top of `computeCostEur(usage_by_model)`
when rendering `stat-cost`.

Post-completion, `_attach_glossary_stats` continues to fold the same
glossary cost into `production_summary.json` for the colophon and
Files & Jobs row — that path was already correct; this test only covers
the live-panel gap.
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

from app import jobs
from app.storage import BookPaths
from app.translator import ChapterOmissionReport


def _setup_book(work_root: Path, epub_id: str) -> Path:
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([
            ("bodymatter", "html/ch1.xhtml", "Kapitel 1"),
        ]),
    )
    return book_root


def _write_calibration(
    book_root: Path,
    *,
    job_id: str = "test-glossary-job",
    total_cost_usd: float = 0.50,
) -> None:
    """Write a glossary calibration file matching what generate_glossary_job
    persists on completion."""
    cal = book_root / f"calibration_{job_id}.json"
    cal.write_text(
        json.dumps({
            "job_kind": "glossary",
            "job_id": job_id,
            "total_cost_usd": total_cost_usd,
            "cache_savings_usd": 0.0,
            "usage_by_model_full": {
                "claude-sonnet-4-6": {
                    "calls": 1, "prompt_tokens": 1000,
                    "completion_tokens": 100,
                },
            },
        }),
        encoding="utf-8",
    )


# ── shared async helper ────────────────────────────────────────────────


async def _run_translate_until_epub_read(
    runner,
    fake_paths: BookPaths,
    job_id: str = "test-translate-job",
) -> dict:
    """Run translate_book_job up to the EPUB-read step (which we force
    to raise) so we can inspect the early state seed without paying for
    an LLM call. Returns the post-state dict.

    The seed of interest is the initial runner.set_state call (glossary_cost_usd),
    which fires before epub.read_epub. Patching read_epub to raise lets the
    test exit immediately after the seed.
    """
    await runner.start()
    try:
        await jobs.translate_book_job(
            runner,
            job_id=job_id,
            epub_id=fake_paths.epub_id,
            target_language="Swedish",
            model="claude-sonnet-4-6",
            glossary_mode="standard",
        )
    except RuntimeError as exc:
        if "stop after seed" not in str(exc):
            raise
    return await runner.get_state(job_id)


# ── seed behaviour ────────────────────────────────────────────────────


def test_translate_seeds_glossary_cost_when_calibration_exists(
    tmp_path: Path,
    make_runner,
) -> None:
    """When a glossary calibration file is on disk, translate_book_job
    pushes its total_cost_usd as `glossary_cost_usd` into state
    so the live UI panel can include it."""
    book_root = _setup_book(tmp_path, "with-glossary")
    _write_calibration(book_root, total_cost_usd=0.50)
    fake_paths = BookPaths(epub_id="with-glossary", root=book_root)
    runner = make_runner()

    with patch("app.jobs.book_paths", return_value=fake_paths), \
         patch("app.jobs.safe_read_epub",
               side_effect=RuntimeError("stop after seed")):
        state = asyncio.run(_run_translate_until_epub_read(runner, fake_paths))

    assert state.get("glossary_cost_usd") == 0.50


def test_translate_seeds_zero_when_no_calibration(
    tmp_path: Path,
    make_runner,
) -> None:
    """No calibration file (e.g., glossary_mode='off') → glossary_cost_usd=0.0
    is seeded so the JS coercion `Number(s.glossary_cost_usd) || 0` evaluates
    to 0 (no-op add) and the live cost matches the translate-only spend."""
    book_root = _setup_book(tmp_path, "no-glossary")
    fake_paths = BookPaths(epub_id="no-glossary", root=book_root)
    runner = make_runner()

    with patch("app.jobs.book_paths", return_value=fake_paths), \
         patch("app.jobs.safe_read_epub",
               side_effect=RuntimeError("stop after seed")):
        state = asyncio.run(_run_translate_until_epub_read(runner, fake_paths))

    assert state.get("glossary_cost_usd") == 0.0


def test_translate_seeds_zero_when_calibration_lacks_cost_field(
    tmp_path: Path,
    make_runner,
) -> None:
    """A malformed calibration that's missing total_cost_usd (or has it
    set to None) coerces to 0.0 — never raises and never propagates None
    into state where it would crash the JS Number() coercion."""
    book_root = _setup_book(tmp_path, "bad-cal")
    cal = book_root / "calibration_x.json"
    cal.write_text(
        json.dumps({"job_kind": "glossary", "job_id": "x"}),  # no cost field
        encoding="utf-8",
    )
    fake_paths = BookPaths(epub_id="bad-cal", root=book_root)
    runner = make_runner()

    with patch("app.jobs.book_paths", return_value=fake_paths), \
         patch("app.jobs.safe_read_epub",
               side_effect=RuntimeError("stop after seed")):
        state = asyncio.run(_run_translate_until_epub_read(runner, fake_paths))

    assert state.get("glossary_cost_usd") == 0.0


def test_translate_seeds_zero_when_total_cost_usd_is_null(
    tmp_path: Path,
    make_runner,
) -> None:
    """`{"total_cost_usd": null}` in JSON → `(cal or {}).get(...)` returns
    None → `None or 0.0` gives 0.0. Verifies the explicit-null path."""
    book_root = _setup_book(tmp_path, "null-cost")
    cal = book_root / "calibration_x.json"
    cal.write_text(
        json.dumps({
            "job_kind": "glossary", "job_id": "x", "total_cost_usd": None,
        }),
        encoding="utf-8",
    )
    fake_paths = BookPaths(epub_id="null-cost", root=book_root)
    runner = make_runner()

    with patch("app.jobs.book_paths", return_value=fake_paths), \
         patch("app.jobs.safe_read_epub",
               side_effect=RuntimeError("stop after seed")):
        state = asyncio.run(_run_translate_until_epub_read(runner, fake_paths))

    assert state.get("glossary_cost_usd") == 0.0


def test_translate_seed_is_idempotent_on_retry(
    tmp_path: Path,
    make_runner,
) -> None:
    """arq retries translate_book_job from line 1; the calibration file
    is durable, so the same value seeds twice. Second seed must equal
    the first (set_state is idempotent for identical values — upsert
    overwrites with same value)."""
    book_root = _setup_book(tmp_path, "retry-test")
    _write_calibration(book_root, total_cost_usd=0.27)
    fake_paths = BookPaths(epub_id="retry-test", root=book_root)
    runner = make_runner()

    async def _run_twice():
        # Both calls share the same runner instance to stay within one
        # event loop (aiosqlite connections are loop-bound).
        state1 = await _run_translate_until_epub_read(runner, fake_paths)
        state2 = await _run_translate_until_epub_read(runner, fake_paths)
        return state1, state2

    with patch("app.jobs.book_paths", return_value=fake_paths), \
         patch("app.jobs.safe_read_epub",
               side_effect=RuntimeError("stop after seed")):
        state1, state2 = asyncio.run(_run_twice())

    assert state1.get("glossary_cost_usd") == 0.27
    assert state2.get("glossary_cost_usd") == 0.27


# ── state roundtrip + skipped_chapter_names type check ───────────────


def test_translate_job_final_state_and_skipped_chapters_type(
    tmp_path: Path,
    make_runner,
) -> None:
    """After a run with one skipped (non-translatable) chapter alongside one
    translatable chapter, the final state must reflect status=complete and
    skipped_chapter_names must round-trip as a list (not a JSON string).

    This catches JSON-decode glitches in the extra-path: if set_state
    stored the list as a string and get_state returned it as a string,
    _build_run_stats would silently receive a str instead of a list and
    produce an empty colophon row.

    The EPUB has two chapters: one with landmark-type "toc" (skipped) and
    one with landmark-type "bodymatter" (translatable). This satisfies the
    all-chapters-skipped preflight guard (at least one translatable chapter
    must exist) while still producing a non-empty skipped_chapter_names.
    """
    from unittest.mock import AsyncMock

    epub_id = "roundtrip-translate"
    work_root = tmp_path / "work"
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    # One non-translatable (toc) + one translatable (bodymatter) chapter.
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([
            ("toc", "html/toc.xhtml", "Contents"),
            ("bodymatter", "html/ch1.xhtml", "Chapter 1"),
        ]),
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.translate_chapter", new_callable=AsyncMock,
                   return_value=("<p>Translated.</p>", "", ChapterOmissionReport())), \
             patch("app.jobs._emit_single_pass_calibration"), \
             patch("app.jobs.translate_book_toc"), \
             patch("app.jobs.epub_safe_write"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._build_run_stats", return_value={}):
            await jobs.translate_book_job(
                runner,
                job_id="roundtrip-job",
                epub_id=epub_id,
                target_language="Swedish",
                model="claude-haiku-4-5-20251001",
            )
        return await runner.get_state("roundtrip-job")

    state = asyncio.run(_run())

    assert state["status"] == "complete"
    assert state["phase"] == "done"
    skipped = state.get("skipped_chapter_names")
    assert isinstance(skipped, list), (
        f"skipped_chapter_names must be list, got {type(skipped).__name__!r}"
    )


# ── cancel flow ──────────────────────────────────────────────────────


def test_translate_job_cancel_flow(
    tmp_path: Path,
    make_runner,
) -> None:
    """When runner.cancel(job_id) is called before the chapter loop starts,
    translate_book_job must return early with status='cancelled' and both
    the return value and the persisted state must reflect the cancellation."""
    epub_id = "cancel-test"
    work_root = tmp_path / "work"
    book_root = work_root / epub_id
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([
            ("bodymatter", "html/ch1.xhtml", "Chapter 1"),
            ("bodymatter", "html/ch2.xhtml", "Chapter 2"),
        ]),
    )
    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()

    async def _run():
        await runner.start()
        # Cancel before the job's first set_state — cancel() upserts the row
        # so the flag is never silently lost.
        await runner.cancel("cancel-job")
        with patch("app.jobs.book_paths", return_value=fake_paths):
            result = await jobs.translate_book_job(
                runner,
                job_id="cancel-job",
                epub_id=epub_id,
                target_language="Swedish",
                model="claude-haiku-4-5-20251001",
            )
        state = await runner.get_state("cancel-job")
        return result, state

    result, state = asyncio.run(_run())

    assert result["status"] == "cancelled"
    assert result["chapters_completed"] == 0
    # State written by the cancel branch must also be persisted.
    assert state["status"] == "cancelled"
    assert state["phase"] == "cancelled"
