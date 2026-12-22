"""A chapter that genuinely failed must not be persisted as silent source.

`translate_chapter` returns `(original, "", report)` for FOUR different reasons.
Two are correct — a chapter with no `<p>` blocks, or none carrying translatable
text (an image plate) — and returning the source is the right answer. Two are
genuine failures. All four looked identical to the caller.

The realtime loop wrote all four through unconditionally, so a failure landed on
disk as source bytes with **no** EPYX-UNTRANSLATED stamp. That file is:

  * byte-identical to a deliberately-skipped chapter, so nothing can tell them
    apart after the fact;
  * invisible to `_chapter_has_untranslated` / `count_untranslated_blocks`;
  * frozen forever by the resume-skip (`xhtml_path.exists()`), which never looks
    inside the file;
  * unreachable by Recover, whose salvage pass only re-attempts chapters that
    carry a marker.

The batch path already refuses to write such a give-up
(`_redo_whole_garbled_chapter`: `output == input` → `return None` → fall back to
per-block rescue so failures are stamped). These tests pin the realtime half.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from app.job_runner import JobRunner
from app.jobs import translate_book_job
from app.storage import book_paths
from app.translator import ChapterOmissionReport, translate_chapter
from tests.test_d021_error_policy import build_epub_n_chapters

# No <title>: _find_paragraphs treats it as a translatable block, so a chapter
# carrying one would reach the model and defeat the point of these fixtures.
_CHAPTER = (
    b'<?xml version="1.0" encoding="utf-8"?>'
    b'<html xmlns="http://www.w3.org/1999/xhtml"><head/>'
    b'<body>%s</body></html>'
)


async def _translate(xhtml: bytes):
    return await translate_chapter(
        xhtml_bytes=xhtml,
        target_language="Swedish",
        model="claude-sonnet-4-6",
        glossary=None,
        prev_summary="",
    )


# ── translate_chapter: which returns are failures ───────────────────────────


def test_unparseable_chapter_is_flagged_as_failed() -> None:
    """Neither the strict XML parser nor the HTML fallback can read it. Today
    this shipped as source with no trace but a log line."""
    out, summary, report = asyncio.run(_translate(b""))
    assert report.failed_reason is not None
    assert "pars" in report.failed_reason  # "could not be parsed"
    assert out == ""          # the original is still returned...
    assert summary == ""      # ...the caller just must not persist it


def test_chapter_without_blocks_is_not_flagged() -> None:
    """No block element at all. Returning the source is CORRECT — an unflagged
    pass-through, exactly like a deliberate skip.

    NB an empty body, not a <div>: since D-198 <div> body text IS a translatable
    block, so a <div> fixture would reach the model."""
    out, _summary, report = asyncio.run(_translate(_CHAPTER % b""))
    assert report.failed_reason is None
    assert out


def test_chapter_without_translatable_text_is_not_flagged() -> None:
    """Structural-only blocks (an image plate). Also correct to pass through —
    flagging this would turn every plate into a phantom failure."""
    xhtml = _CHAPTER % b'<p><img src="plate.jpg"/></p><p><br/></p>'
    out, _summary, report = asyncio.run(_translate(xhtml))
    assert report.failed_reason is None
    assert out


def test_report_defaults_to_not_failed() -> None:
    """Additive field: every existing construction site stays a success."""
    assert ChapterOmissionReport().failed_reason is None


# ── the realtime loop: what the caller does with the flag ───────────────────


async def _run(tmp_path: Path, *, side_effect, chapters: int = 2):
    epub_id, job_id = "guard-epub", "guard-job"
    runner = JobRunner()
    await runner.start()
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.source.write_bytes(build_epub_n_chapters(chapters))
    try:
        with (
            patch("app.jobs.translate_chapter",
                  new_callable=AsyncMock, side_effect=side_effect),
            patch("app.jobs.translate_book_toc", AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs._emit_single_pass_calibration",
                  AsyncMock(return_value=None)),
        ):
            await translate_book_job(
                runner=runner, job_id=job_id, epub_id=epub_id,
                target_language="Swedish", model="claude-sonnet-4-6",
                glossary_mode="off",
            )
    finally:
        state = await runner.get_state(job_id)
        await runner.stop()
    return state, paths


def _ok(*_a, **_k):
    return ("<html><body><p>översatt</p></body></html>", "sum",
            ChapterOmissionReport())


def _failed(*_a, **_k):
    r = ChapterOmissionReport()
    r.failed_reason = "no block could be translated (3 attempted)"
    return ("<html><body><p>source</p></body></html>", "", r)


def _translated_files(paths) -> list[str]:
    """Chapter files, excluding nav.xhtml — the nav is non-translatable and is
    written through as source by design, in every scenario here."""
    return sorted(
        f.name for f in paths.chapters.glob("*.xhtml")
        if not f.name.startswith("nav")
    )


def test_failed_chapter_is_not_written_to_disk(tmp_path, monkeypatch) -> None:
    """The whole point: no file means the resume-skip cannot freeze it, so a
    later Resume genuinely re-translates the chapter."""
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
    _state, paths = asyncio.run(_run(tmp_path, side_effect=_failed))
    assert _translated_files(paths) == []
    assert [f.name for f in paths.chapters.glob("*.summary")
            if not f.name.startswith("nav")] == []


def test_failed_chapter_is_named_to_the_user(tmp_path, monkeypatch) -> None:
    """It must reach the completion warning — an invisible failure is the
    defect being fixed, so silence here would miss the point."""
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
    state, _paths = asyncio.run(_run(tmp_path, side_effect=_failed))
    # Both chapters failed → the >=50% branch marks the job failed (D-021).
    assert state["status"] == "failed"
    assert "no block could be translated" in (state.get("error") or "")


def test_one_failed_chapter_still_ships_the_rest(tmp_path, monkeypatch) -> None:
    """Under the D-021 threshold the book completes, the good chapters are on
    disk, and the failed one is named rather than silently sourced.

    Three chapters, one failure: 1/3 stays below D-021's >=50% abort rate (at
    1-of-2 the whole job would be marked failed instead)."""
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
    calls = iter([_failed(), _ok(), _ok()])
    state, paths = asyncio.run(
        _run(tmp_path, side_effect=lambda *a, **k: next(calls), chapters=3),
    )
    assert state["status"] == "complete"
    assert len(_translated_files(paths)) == 2  # the two that worked
    assert "could not be translated" in (state.get("error") or "")


def test_successful_chapter_is_still_written(tmp_path, monkeypatch) -> None:
    """Regression guard: the common path must be untouched."""
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
    state, paths = asyncio.run(_run(tmp_path, side_effect=_ok))
    assert state["status"] == "complete"
    assert len(_translated_files(paths)) == 2
    assert not state.get("error")
