"""Tests for preview_chapter_job — mocked LLM calls, real filesystem I/O."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.translator import ChapterOmissionReport  # noqa: E402


def _ch_xhtml(title: str, n_words: int) -> bytes:
    body = " ".join(f"word{i}" for i in range(n_words))
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        f"<head><title>{title}</title></head>"
        f"<body><p>{body}</p></body>"
        "</html>"
    ).encode()


def _make_epub_bytes() -> bytes:
    return build_epub_with_landmarks(
        [
            ("bodymatter", "html/ch1.xhtml", "Chapter 1"),
            ("bodymatter", "html/ch2.xhtml", "Chapter 2"),
        ],
        extra_files={
            "html/ch1.xhtml": _ch_xhtml("Chapter 1", 2000),
            "html/ch2.xhtml": _ch_xhtml("Chapter 2", 1600),
        },
    )


def _run_preview(tmp_path, make_runner, **overrides):
    from app.jobs import preview_chapter_job
    from app.storage import new_book

    epub_bytes = _make_epub_bytes()
    paths = new_book("test.epub", epub_bytes)

    async def _run():
        runner = make_runner()
        await runner.start()

        with (
            patch(
                "app.jobs.translate_chapter",
                new=AsyncMock(return_value=("<p>translated</p>", "", ChapterOmissionReport())),
            ),
            patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs._try_inject_colophon"),
            patch("app.jobs._install_usage_aggregator"),
            patch("app.jobs.current_aggregator", return_value=None),
            patch("app.jobs._build_run_stats", return_value={"kind": "translate", "finished_at": 0}),
        ):
            result = await preview_chapter_job(
                runner,
                job_id="preview-test",
                epub_id=paths.epub_id,
                target_language="Swedish",
                model="claude-haiku-4-5-20251001",
                enable_glossary=False,
                **overrides,
            )
        return result, paths, runner

    return asyncio.run(_run())


def test_preview_returns_chapter_info(tmp_path, make_runner):
    result, paths, _ = _run_preview(tmp_path, make_runner)
    assert result["epub_id"] == paths.epub_id
    assert "chapter_name" in result
    assert "selection_reason" in result
    assert "word_count" in result
    # Cost-extrapolation fields
    assert "preview_chapter_tokens" in result
    assert result["preview_chapter_tokens"] > 0
    assert "total_book_words" in result
    assert result["total_book_words"] >= result["word_count"]
    assert "total_book_tokens" in result
    assert result["total_book_tokens"] >= result["preview_chapter_tokens"]
    # chapter_sid needed by Rust to locate translated file
    assert "chapter_sid" in result
    assert len(result["chapter_sid"]) > 0
    # source chapter saved for two-column view
    from app.storage import book_paths
    p = book_paths(paths.epub_id)
    assert (p.preview_root / "source_chapter.xhtml").exists()


def test_preview_selects_first_long_chapter(tmp_path, make_runner):
    result, _, _ = _run_preview(tmp_path, make_runner)
    assert result["selection_reason"] == "first_chapter_meeting_threshold"


def test_preview_runs_voice_analysis_without_a_glossary(
    tmp_path, make_runner, monkeypatch,
):
    """This used to raise: the preview asserted that voice analysis "is a Pass
    1b extension of Pass 1a". MEASURED false — Pass 1b returns a complete
    profile from an empty glossary on 3/3 books
    (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md §4).

    What actually kept the restriction here was the PROMOTION: the preview
    write-once-promotes its glossary to the book's own, and until the
    idempotency rule gained a names upgrade, promoting one without Pass 1a
    froze the book in a state no later run could complete. That is fixed
    (`_upgrade_glossary_names`), so this now asserts the choice is forwarded
    rather than refused.
    """
    import app.jobs as J
    from app.jobs import preview_chapter_job
    from app.storage import new_book

    epub_bytes = _make_epub_bytes()
    paths = new_book("test2.epub", epub_bytes)
    seen = {}

    async def fake_prepare(**kw):
        seen.update(kw)
        raise J.PreviewGlossaryError("stop here — the forwarding is the point")

    monkeypatch.setattr(J, "_prepare_preview_glossary", fake_prepare)

    async def _run():
        runner = make_runner()
        await runner.start()
        with pytest.raises(RuntimeError):     # the PreviewGlossaryError above
            await preview_chapter_job(
                runner,
                job_id="preview-voice-only",
                epub_id=paths.epub_id,
                target_language="Swedish",
                model="claude-haiku-4-5-20251001",
                enable_glossary=False,
                enable_voice_analysis=True,
            )

    asyncio.run(_run())
    assert seen, "the glossary phase was skipped entirely on a voice-only preview"
    assert seen["run_fast_pass"] is False
    assert seen["run_style_pass"] is True


def test_preview_blocks_when_job_running(tmp_path, make_runner):
    from app.jobs import preview_chapter_job
    from app.storage import new_book

    epub_bytes = _make_epub_bytes()
    paths = new_book("test3.epub", epub_bytes)

    async def _run():
        runner = make_runner()
        await runner.start()
        # Inject a running job for the same epub_id
        await runner.set_state("blocking-job", status="running", epub_id=paths.epub_id)
        with pytest.raises(RuntimeError, match="already running"):
            await preview_chapter_job(
                runner,
                job_id="preview-blocked",
                epub_id=paths.epub_id,
                target_language="Swedish",
                model="claude-haiku-4-5-20251001",
                enable_glossary=False,
            )

    asyncio.run(_run())


def test_preview_polish_skips_critic_and_polishes_whole_chapter(tmp_path, make_runner):
    """Preview polish must NOT run the critic gate — it polishes the whole
    chapter directly, mirroring a default real polish (critic is bound to
    'Add translation notes'). Regression guard for the critic-default flip."""
    from app.jobs import preview_chapter_job
    from app.storage import book_paths, new_book

    epub_bytes = _make_epub_bytes()
    paths = new_book("test-polish.epub", epub_bytes)

    critic_mock = AsyncMock()
    polish_mock = AsyncMock(return_value=("<p>polished</p>", []))

    async def _run():
        runner = make_runner()
        await runner.start()
        with (
            patch(
                "app.jobs.translate_chapter",
                new=AsyncMock(return_value=("<p>translated</p>", "", ChapterOmissionReport())),
            ),
            patch("app.jobs.critic_chapter", new=critic_mock),
            patch("app.jobs.polish_chapter_blocks", new=polish_mock),
            patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs.reinject_heads_in_output_epub"),
            patch("app.jobs._try_inject_colophon"),
            patch("app.jobs._install_usage_aggregator"),
            patch("app.jobs.current_aggregator", return_value=None),
            patch("app.jobs._build_run_stats", return_value={"kind": "translate", "finished_at": 0}),
        ):
            await preview_chapter_job(
                runner,
                job_id="preview-polish",
                epub_id=paths.epub_id,
                target_language="Swedish",
                model="claude-haiku-4-5-20251001",
                enable_glossary=False,
                enable_polish=True,
            )

    asyncio.run(_run())
    critic_mock.assert_not_awaited()
    polish_mock.assert_awaited_once()
    # Whole-chapter polish was written, not the bare translation.
    p = book_paths(paths.epub_id)
    sid = next(p.preview_polish_chapters.glob("*.xhtml"))
    assert "polished" in sid.read_text(encoding="utf-8")


def test_preview_status_complete_on_success(tmp_path, make_runner):
    _, paths, runner = _run_preview(tmp_path, make_runner)

    async def _check():
        state = await runner.get_state("preview-test")
        return state

    state = asyncio.run(_check())
    assert state.get("status") == "complete"
    assert state.get("job_kind") == "preview"


def test_preview_aborts_when_requested_glossary_fails(tmp_path, make_runner):
    """A requested glossary whose Pass 1a errors (e.g. a provider 503 that
    outlived the translator's own retries) must FAIL the whole preview — not
    silently translate the sample without a glossary. A silent no-glossary
    preview lands in the Library as a misleading "Preview · No glossary" card
    with no hint the step the user asked for failed."""
    from app.jobs import preview_chapter_job
    from app.storage import book_paths, new_book

    paths = new_book("test.epub", _make_epub_bytes())

    translate_mock = AsyncMock(
        return_value=("<p>translated</p>", "", ChapterOmissionReport())
    )

    async def _run():
        runner = make_runner()
        await runner.start()
        with (
            patch("app.jobs.translate_chapter", new=translate_mock),
            patch("app.jobs._install_usage_aggregator"),
            patch("app.jobs.current_aggregator", return_value=None),
            patch(
                "app.epub.extract_book_chapters",
                return_value=["Chapter one text. " * 50],
            ),
            patch(
                "app.glossary.build_glossary_fast",
                new=AsyncMock(side_effect=RuntimeError("GeminiException - 503 overloaded")),
            ),
        ):
            with pytest.raises(RuntimeError, match="Glossary extraction failed"):
                await preview_chapter_job(
                    runner,
                    job_id="preview-glossfail",
                    epub_id=paths.epub_id,
                    target_language="Swedish",
                    model="claude-haiku-4-5-20251001",
                    enable_glossary=True,
                    enable_voice_analysis=False,
                )
        return await runner.get_state("preview-glossfail")

    state = asyncio.run(_run())
    # Job marked failed with a user-readable reason.
    assert state.get("status") == "failed"
    assert "glossary" in (state.get("error") or "").lower()
    # No silent degradation: the sample chapter was never translated, and no
    # glossary was promoted to the parent (so the Library shows no stale card).
    p = book_paths(paths.epub_id)
    assert not p.glossary.exists()
    assert not list(p.preview_chapters.glob("*.xhtml")) if p.preview_chapters.exists() else True
    translate_mock.assert_not_awaited()


def test_start_preview_reuses_book_by_epub_id(tmp_path, make_runner):
    """The review-glossary preview pause runs start_glossary first (registering a
    book + promoting glossary.json + letting the user edit it), then previews by
    epub_id — reusing that book instead of registering a fresh one, so the edited
    glossary is applied. A stale preview/ from an earlier run is cleared."""
    from cli import sidecar
    from app.storage import book_paths, new_book

    paths = new_book("reuse.epub", _make_epub_bytes())
    epub_id = paths.epub_id
    paths.glossary.write_text('{"names": ["Ada"], "terms": []}', encoding="utf-8")
    stale = paths.preview_root / "chapters"
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "old.xhtml").write_text("stale", encoding="utf-8")

    captured: dict = {}

    async def _fake_preview(runner, **kw):
        captured.update(kw)
        return {"epub_id": kw["epub_id"], "status": "complete"}

    async def _run():
        runner = make_runner()
        await runner.start()
        jobs_map: dict = {}
        with patch("app.jobs.preview_chapter_job", new=_fake_preview):
            await sidecar._handle_start_preview(runner, jobs_map, {
                "job_id": "pv-reuse",
                "epub_id": epub_id,
                "model": "claude-haiku-4-5-20251001",
                "target_language": "Swedish",
                "enable_glossary": True,
            })
            await jobs_map["pv-reuse"]   # drain the spawned preview task

    asyncio.run(_run())
    # Previewed against the reused book, not a freshly-registered one.
    assert captured.get("epub_id") == epub_id
    p = book_paths(epub_id)
    # Stale preview/ cleared; the promoted (edited) glossary at the root survives.
    assert not (p.preview_root / "chapters" / "old.xhtml").exists()
    assert p.glossary.exists()


def test_start_preview_reuse_missing_book_fails_cleanly(tmp_path, make_runner):
    """Reuse against an epub_id with no registered source fails the job with a
    readable message instead of raising deep in the pipeline."""
    from cli import sidecar

    async def _run():
        runner = make_runner()
        await runner.start()
        jobs_map: dict = {}
        await sidecar._handle_start_preview(runner, jobs_map, {
            "job_id": "pv-missing",
            "epub_id": "deadbeef0000",
            "model": "claude-haiku-4-5-20251001",
            "target_language": "Swedish",
            "enable_glossary": True,
        })
        # No task spawned — handler returned before create_task.
        assert "pv-missing" not in jobs_map
        return await runner.get_state("pv-missing")

    state = asyncio.run(_run())
    assert state.get("status") == "failed"
    assert "not found" in (state.get("error") or "").lower()
