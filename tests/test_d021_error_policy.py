"""Tests for D-021: per-chapter error classification in translate_book_job.

Policy:
  - Fatal LiteLLM errors (AuthenticationError, PermissionDeniedError,
    BudgetExceededError, NotFoundError) re-raise immediately.
  - Non-fatal errors accumulate in `errors`; ≥50% failure rate → status=failed.
  - <50% failure rate → status=complete with a warning string in the error field.
  - EPUB is always written (even on status=failed).
"""
from __future__ import annotations

import asyncio
import io
import shutil
import zipfile
from itertools import count
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import litellm

import app.jobs as _jobs_module
from app.job_runner import JobRunner
from app.jobs import translate_book_job
from app.storage import book_paths
from app.translator import ChapterOmissionReport


# ── EPUB fixture helpers ───────────────────────────────────────────────────────

def _make_chapter_xhtml(title: str, body: str) -> bytes:
    return (
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<html xmlns="http://www.w3.org/1999/xhtml">'
        f'<head><title>{title}</title></head>'
        f'<body><p>{body}</p></body>'
        f'</html>'
    ).encode()


def build_epub_n_chapters(n: int) -> bytes:
    """Build a minimal EPUB with n translatable chapters (no landmarks)."""
    chapter_ids = [f"chap{i}" for i in range(1, n + 1)]
    chapter_hrefs = [f"chap{i}.xhtml" for i in range(1, n + 1)]

    manifest_items = '\n'.join(
        f'<item id="{cid}" href="{href}" media-type="application/xhtml+xml"/>'
        for cid, href in zip(chapter_ids, chapter_hrefs)
    )
    manifest_items += (
        '\n<item id="nav" href="nav.xhtml" '
        'media-type="application/xhtml+xml" properties="nav"/>'
    )
    spine_items = '\n'.join(
        f'<itemref idref="{cid}"/>' for cid in chapter_ids
    )

    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">test</dc:identifier>'
        '<dc:title>Test</dc:title>'
        '<dc:language>en</dc:language>'
        '<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>'
        '</metadata>'
        f'<manifest>{manifest_items}</manifest>'
        f'<spine>{spine_items}</spine>'
        '</package>'
    )
    nav = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"'
        ' xmlns:epub="http://www.idpf.org/2007/ops">'
        '<head><title>Nav</title></head>'
        '<body><nav epub:type="toc"><ol>'
        + ''.join(f'<li><a href="{h}">Chapter {i}</a></li>'
                  for i, h in enumerate(chapter_hrefs, 1))
        + '</ol></nav></body></html>'
    )
    container = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
        '<rootfiles>'
        '<rootfile full-path="OEBPS/content.opf"'
        ' media-type="application/oebps-package+xml"/>'
        '</rootfiles>'
        '</container>'
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip",
                    compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/nav.xhtml", nav)
        for i, href in enumerate(chapter_hrefs, 1):
            zf.writestr(
                f"OEBPS/{href}",
                _make_chapter_xhtml(f"Chapter {i}", f"Hello chapter {i}."),
            )
    return buf.getvalue()


# ── Test helpers ───────────────────────────────────────────────────────────────

async def _run_job(tmp_path: Path, epub_bytes: bytes, *, side_effect):
    """Set up a job with a mocked translate_chapter and return (state, result, exc).

    Downstream helpers (TOC translation, EPUB write, calibration) are patched
    to no-ops — these are tested elsewhere; here we verify only the chapter-level
    error classification and threshold logic.
    """
    epub_id = "test-epub"
    job_id = "test-job"

    runner = JobRunner()
    await runner.start()

    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.source.write_bytes(epub_bytes)

    result = None
    exc_caught = None
    try:
        with (
            patch("app.jobs.translate_chapter",
                  new_callable=AsyncMock, side_effect=side_effect),
            patch("app.jobs.translate_book_toc", AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs._emit_single_pass_calibration",
                  AsyncMock(return_value=None)),
        ):
            result = await translate_book_job(
                runner=runner,
                job_id=job_id,
                epub_id=epub_id,
                target_language="Swedish",
                model="claude-sonnet-4-6",
                glossary_mode="off",
            )
    except Exception as e:
        exc_caught = e

    state = await runner.get_state(job_id)
    await runner.stop()
    return state, result, exc_caught


# ── Tests ─────────────────────────────────────────────────────────────────────

def _make_litellm_exc(exc_cls) -> Exception:
    """Construct a LiteLLM exception regardless of constructor differences."""
    try:
        return exc_cls("test", llm_provider="anthropic", model="claude-sonnet-4-6")
    except TypeError:
        pass
    try:
        import httpx
        resp = httpx.Response(
            403, request=httpx.Request("POST", "https://api.example.com")
        )
        return exc_cls("test", response=resp,
                       llm_provider="anthropic", model="claude-sonnet-4-6")
    except TypeError:
        pass
    return exc_cls("test")


class TestFatalErrors:
    """AuthenticationError and friends must re-raise immediately."""

    @pytest.mark.parametrize("exc_cls", [
        litellm.AuthenticationError,
        litellm.PermissionDeniedError,
        litellm.NotFoundError,
    ])
    def test_fatal_error_reraises(self, tmp_path, monkeypatch, exc_cls):
        monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
        epub = build_epub_n_chapters(1)

        exc = _make_litellm_exc(exc_cls)
        state, result, caught = asyncio.run(
            _run_job(tmp_path, epub, side_effect=exc)
        )

        assert isinstance(caught, exc_cls), (
            f"Expected {exc_cls.__name__} to propagate, got {type(caught)}"
        )
        # status is "running" because no sidecar wrapper sets it to "failed"
        # in this test context — the real sidecar.py _run() does that.
        assert state.get("status") in ("running", None)

    def test_fatal_tuple_covers_expected_classes(self):
        _jobs_module._ensure_litellm()
        fatal = _jobs_module._FATAL_TRANSLATION_ERRORS
        assert litellm.AuthenticationError in fatal
        assert litellm.PermissionDeniedError in fatal
        assert litellm.BudgetExceededError in fatal
        assert litellm.NotFoundError in fatal

    def test_runtime_error_is_not_fatal(self, tmp_path, monkeypatch):
        """RuntimeError (non-fatal transient) must be swallowed, not re-raised."""
        monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
        epub = build_epub_n_chapters(1)

        state, result, caught = asyncio.run(
            _run_job(tmp_path, epub, side_effect=RuntimeError("blip"))
        )

        assert caught is None, "RuntimeError must NOT propagate"
        assert state.get("status") == "failed"   # 1/1 = 100% ≥ 50%


class TestThreshold:
    """≥50% chapter failure → status=failed; <50% → status=complete with warning."""

    def test_all_chapters_fail_gives_failed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
        epub = build_epub_n_chapters(2)

        state, result, caught = asyncio.run(
            _run_job(tmp_path, epub, side_effect=RuntimeError("net error"))
        )

        assert caught is None
        assert state["status"] == "failed"
        err = state.get("error", "")
        assert "chapters failed" in err
        assert "translation aborted" in err
        # EPUB still written
        errors_list = state.get("errors", [])
        assert len(errors_list) == 2

    def test_exactly_half_fail_gives_failed(self, tmp_path, monkeypatch):
        """2/4 = 50% ≥ 0.5 → failed."""
        monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
        epub = build_epub_n_chapters(4)

        call_count = count()
        async def _side_effect(*a, **kw):
            n = next(call_count)
            if n < 2:
                raise RuntimeError(f"fail {n}")
            return "<html><body>ok</body></html>", "summary", ChapterOmissionReport()

        state, result, caught = asyncio.run(
            _run_job(tmp_path, epub, side_effect=_side_effect)
        )

        assert caught is None
        assert state["status"] == "failed"

    def test_under_threshold_gives_complete_with_warning(self, tmp_path, monkeypatch):
        """1/3 = 33% < 50% → status=complete with warning string."""
        monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
        epub = build_epub_n_chapters(3)

        call_count = count()
        async def _side_effect(*a, **kw):
            n = next(call_count)
            if n == 0:
                raise RuntimeError("chapter failed")
            return "<html><body>ok</body></html>", "summary", ChapterOmissionReport()

        state, result, caught = asyncio.run(
            _run_job(tmp_path, epub, side_effect=_side_effect)
        )

        assert caught is None
        assert state["status"] == "complete"
        err = state.get("error", "")
        # Warning must name the consequence (source-language chapters) + a retry
        # path, not just a bare count (fix 3, UX cold-start).
        assert "left in the original language" in err
        assert "1 chapter(s)" in err
        assert "reused for free" in err

    def test_happy_path_no_warning(self, tmp_path, monkeypatch):
        """All chapters succeed → status=complete, error field is None."""
        monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
        epub = build_epub_n_chapters(2)

        async def _ok(*a, **kw):
            return "<html><body>Translated</body></html>", "summary", ChapterOmissionReport()

        state, result, caught = asyncio.run(
            _run_job(tmp_path, epub, side_effect=_ok)
        )

        assert caught is None
        assert state["status"] == "complete"
        assert state.get("error") is None

    def test_escalated_omission_sets_job_state_flag(self, tmp_path, monkeypatch):
        """A chapter whose omission guard escalates is recorded (0-based) in
        job_state.omission_indices; the job still completes — not failed."""
        monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
        epub = build_epub_n_chapters(2)

        call_count = count()

        async def _side_effect(*a, **kw):
            n = next(call_count)
            report = (
                ChapterOmissionReport(escalated=[0]) if n == 0
                else ChapterOmissionReport()
            )
            return "<html><body>ok</body></html>", "summary", report

        state, result, caught = asyncio.run(
            _run_job(tmp_path, epub, side_effect=_side_effect)
        )

        assert caught is None
        assert state["status"] == "complete"
        assert state.get("omission_indices") == [0]


# ── Cancellation: partial chapter must not be persisted (MEDIUM M3) ───────────

def test_cancel_mid_chapter_discards_partial_for_clean_resume(tmp_path, monkeypatch):
    """Regression (MEDIUM M3, session 137): when the user cancels while a chapter
    is translating, translate_chapter returns a PARTIAL result (abandoned blocks
    flagged EPYX-UNTRANSLATED). The job loop must NOT persist that chapter — a
    written file satisfies the resume-skip (xhtml_path.exists()), so the
    half-translated chapter would be treated as done forever and a later Resume
    would never finish it. The partial chapter file must be absent, and the job
    must end 'cancelled' so Resume re-translates that chapter in full."""
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
    epub = build_epub_n_chapters(3)

    async def _run():
        epub_id = "cancel-epub"
        job_id = "cancel-job"
        runner = JobRunner()
        await runner.start()
        paths = book_paths(epub_id)
        paths.root.mkdir(parents=True, exist_ok=True)
        paths.source.write_bytes(epub)

        call_n = count()

        async def fake_translate_chapter(*args, **kwargs):
            n = next(call_n)
            if n == 1:
                # User cancels while the SECOND chapter is mid-flight;
                # translate_chapter returns whatever it managed (a partial).
                await runner.cancel(job_id)
            return (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                '<p>partial</p></body></html>',
                "",
                ChapterOmissionReport(),
            )

        with (
            patch("app.jobs.translate_chapter",
                  new_callable=AsyncMock, side_effect=fake_translate_chapter),
            patch("app.jobs.translate_book_toc", AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs._emit_single_pass_calibration",
                  AsyncMock(return_value=None)),
        ):
            result = await translate_book_job(
                runner=runner, job_id=job_id, epub_id=epub_id,
                target_language="Swedish", model="claude-sonnet-4-6",
                glossary_mode="off",
            )

        state = await runner.get_state(job_id)
        written = sorted(p.name for p in paths.chapters.glob("*.xhtml"))
        await runner.stop()
        return result, state, written

    result, state, written = asyncio.run(_run())

    # Only the first (completed) chapter is persisted; the cancelled second
    # chapter's partial is discarded so Resume re-translates it.
    assert len(written) == 1, f"expected only chapter 1 written, got {written}"
    assert result["status"] == "cancelled"
    assert result["chapters_completed"] == 1
    assert state["status"] == "cancelled"
