"""Translate-path review: when review_translation=True (and final=True), the
critic runs on the finished translation and the analysis afterword is injected
into the output EPUB. When off, neither runs. LLM calls are mocked.

See docs/LITERARY_FIDELITY_INVESTIGATION.md §12.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.critic import CriticIssue, CriticResult  # noqa: E402
from app.storage import safe_id  # noqa: E402
from app.translator import ChapterOmissionReport  # noqa: E402


def _make_epub(tmp_path: Path) -> bytes:
    return build_epub_with_landmarks(
        [("bodymatter", "html/ch1.xhtml", "Chapter 1")]
    )


def _review_result() -> CriticResult:
    return CriticResult(
        issues=[
            CriticIssue(
                issue_type="cultural_miss",
                severity="moderate",
                explanation="Refers to the Swedish Midsummer tradition.",
                span="glad midsommar",
            )
        ],
        severity_summary={"critical": 0, "moderate": 1, "minor": 0},
        decision="polish",
        decision_reason="moderate_1",
        critic_model="claude-haiku-4-5-20251001",
        timestamp="2026-01-01T00:00:00Z",
    )


def _run(tmp_path, make_runner, *, review_translation: bool):
    from app.jobs import translate_book_job
    from app.storage import new_book

    paths = new_book("test.epub", _make_epub(tmp_path))
    afterword_xhtml: list[str] = []

    # Key the critic result by the actual chapter ids passed in, so the test is
    # robust to whatever ids the fixture EPUB assigns.
    async def _critic_side_effect(**kwargs):
        doc_items = kwargs.get("doc_items", [])
        return {safe_id(cid): _review_result() for cid, _name, _b in doc_items}

    critic_mock = AsyncMock(side_effect=_critic_side_effect)

    def _spy_inject(book, xhtml, **kwargs):
        afterword_xhtml.append(xhtml)
        return True

    async def _go():
        runner = make_runner()
        await runner.start()
        with (
            patch(
                "app.jobs.translate_chapter",
                new=AsyncMock(return_value=(
                    "<p>Han önskade alla en glad midsommar.</p>", "{}",
                    ChapterOmissionReport(),
                )),
            ),
            patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs._emit_single_pass_calibration", new=AsyncMock(return_value=None)),
            patch("app.jobs._run_critic_for_all_chapters", new=critic_mock),
            patch("app.jobs.inject_afterword", side_effect=_spy_inject),
        ):
            await translate_book_job(
                runner,
                job_id="rev-test",
                epub_id=paths.epub_id,
                target_language="svenska",
                model="claude-haiku-4-5-20251001",
                output_path=tmp_path / "out.epub",
                review_translation=review_translation,
                review_model="claude-haiku-4-5-20251001",
            )

    asyncio.run(_go())
    return critic_mock, afterword_xhtml


def test_review_on_runs_critic_and_injects_afterword(tmp_path, make_runner):
    critic_mock, afterword = _run(tmp_path, make_runner, review_translation=True)
    assert critic_mock.await_count == 1
    assert len(afterword) == 1
    assert "Midsummer" in afterword[0]
    assert 'epub:type="afterword"' in afterword[0]


def test_review_off_skips_critic_and_afterword(tmp_path, make_runner):
    critic_mock, afterword = _run(tmp_path, make_runner, review_translation=False)
    assert critic_mock.await_count == 0
    assert afterword == []
