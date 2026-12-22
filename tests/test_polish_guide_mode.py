"""Tests for the polish loop's "guide" mode and analysis-afterword injection.

Guide mode (critic_guidance_only=True): the critic runs for steering only —
no chapter is skipped, and polish is NOT narrowed to flagged blocks. The
critic findings reach polish purely via critic_feedback. include_analysis
injects the reader-facing "About this translation" afterword built from those
same findings. See docs/LITERARY_FIDELITY_INVESTIGATION.md §10–§11.
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.critic import CriticIssue, CriticResult
from app.storage import safe_id


# ── fixtures / helpers ───────────────────────────────────────────────

_CHAPTER_XHTML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml">'
    "<head><title>x</title></head>"
    "<body><p>A reasonably long paragraph of body text to translate.</p></body>"
    "</html>"
)


def _skip_result():
    return CriticResult(
        issues=[],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="skip",
        decision_reason="clean",
        critic_model="claude-haiku-4-5-20251001",
        timestamp="2026-01-01T00:00:00Z",
    )


def _polish_result():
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


def _setup_book(tmp_path: Path, epub_id: str, chapter_ids):
    from app.storage import BookPaths

    book_root = tmp_path / "work" / epub_id
    book_root.mkdir(parents=True)
    landmarks = [
        ("bodymatter", f"html/{cid}.xhtml", f"Chapter {cid}") for cid in chapter_ids
    ]
    (book_root / "source.epub").write_bytes(build_epub_with_landmarks(landmarks))
    (book_root / "meta.json").write_text(
        json.dumps({
            "epub_id": epub_id, "title": "T", "author": "A",
            "language": "en", "filename": "t.epub",
        }),
        encoding="utf-8",
    )
    doc_items = [
        (cid, f"html/{cid}.xhtml", _CHAPTER_XHTML.encode("utf-8"))
        for cid in chapter_ids
    ]
    return BookPaths(epub_id=epub_id, root=book_root), doc_items


def _assembly_patches():
    """Patches for the post-loop rebuild so no real EPUB I/O happens."""
    return [
        patch("app.jobs._try_inject_colophon"),
        patch("app.jobs.translate_book_toc", new=AsyncMock()),
        patch("app.jobs.epub_safe_write"),
        patch("app.jobs._try_normalize_asterisks", return_value=None),
        patch("app.jobs._post_normalize_finalise", return_value=None),
        patch("app.jobs._save_polish_summary"),
        patch("app.jobs._emit_single_pass_calibration", new=AsyncMock(return_value=None)),
    ]


def _run_loop(paths, critic_map, *, extra_patches, **loop_kwargs):
    """Drive _run_polish_chapter_loop_and_build with the critic phase and EPUB
    rebuild stubbed out. extra_patches are entered on top of the standard set.
    """
    from app import jobs

    runner = loop_kwargs.pop("runner")
    source_by_chapter_id = loop_kwargs.pop("source_by_chapter_id", None)

    async def _run():
        await runner.start()
        await jobs._run_polish_chapter_loop_and_build(
            runner=runner,
            job_id="j",
            epub_id=paths.epub_id,
            target_language="Swedish",
            intensity="standard",
            model="claude-sonnet-4-6",
            custom_instructions="",
            glossary_dict=None,
            source_by_chapter_id=source_by_chapter_id,
            structural_source_path=paths.source,
            landmarks_map={},
            **loop_kwargs,
        )

    with ExitStack() as stack:
        stack.enter_context(patch("app.jobs.book_paths", return_value=paths))
        stack.enter_context(
            patch("app.jobs._run_critic_for_all_chapters",
                  new=AsyncMock(return_value=critic_map))
        )
        for p in _assembly_patches() + list(extra_patches):
            stack.enter_context(p)
        asyncio.run(_run())


# ── guide vs gate routing ────────────────────────────────────────────


def test_guide_mode_polishes_skip_chapter_and_does_not_narrow(tmp_path, make_runner):
    paths, doc_items = _setup_book(tmp_path, "guide-book", ["ch1", "ch2"])
    critic_map = {safe_id("ch1"): _skip_result(), safe_id("ch2"): _polish_result()}
    polish_mock = AsyncMock(return_value=("<x/>", []))

    _run_loop(
        paths, critic_map,
        extra_patches=[patch("app.jobs.polish_chapter_blocks", new=polish_mock)],
        runner=make_runner(), doc_items=doc_items, critic_guidance_only=True,
    )

    # Both chapters polished — the "skip"-decision chapter was NOT gated out.
    assert polish_mock.await_count == 2
    # No call narrowed polish to flagged blocks (critic_issues is None).
    for call in polish_mock.await_args_list:
        assert call.kwargs["critic_issues"] is None
    # The polish-decision chapter still received steering feedback.
    feedbacks = [c.kwargs["critic_feedback"] for c in polish_mock.await_args_list]
    assert any(fb is not None for fb in feedbacks)


def test_gate_mode_skips_clean_chapter_and_narrows(tmp_path, make_runner):
    paths, doc_items = _setup_book(tmp_path, "gate-book", ["ch1", "ch2"])
    critic_map = {safe_id("ch1"): _skip_result(), safe_id("ch2"): _polish_result()}
    polish_mock = AsyncMock(return_value=("<x/>", []))

    _run_loop(
        paths, critic_map,
        extra_patches=[patch("app.jobs.polish_chapter_blocks", new=polish_mock)],
        runner=make_runner(), doc_items=doc_items, critic_guidance_only=False,
    )

    # Only the flagged chapter is polished; the clean one is skipped.
    assert polish_mock.await_count == 1
    # Gate mode narrows polish to the flagged blocks (critic_issues passed).
    assert polish_mock.await_args_list[0].kwargs["critic_issues"] is not None


# ── analysis-afterword injection ─────────────────────────────────────


def test_include_analysis_injects_afterword_with_findings(tmp_path, make_runner):
    paths, doc_items = _setup_book(tmp_path, "afterword-book", ["ch1"])
    critic_map = {safe_id("ch1"): _polish_result()}
    captured: list = []

    def _spy_inject(book, xhtml, **kwargs):
        captured.append(xhtml)
        return True

    _run_loop(
        paths, critic_map,
        extra_patches=[
            patch("app.jobs.polish_chapter_blocks", new=AsyncMock(return_value=("<x/>", []))),
            patch("app.jobs.inject_afterword", side_effect=_spy_inject),
        ],
        runner=make_runner(), doc_items=doc_items, include_analysis=True,
    )

    assert len(captured) == 1
    assert "Midsummer" in captured[0]
    assert 'epub:type="afterword"' in captured[0]


# ── batch prep: guide vs gate (mirrors the realtime loop) ────────────

_CH2_XHTML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>x</title></head>'
    "<body><p>En lång inledande mening som fyller ut stycket ordentligt nog.</p>"
    "<p>Han önskade alla en glad midsommar vid sjön den kvällen.</p></body></html>"
)


def _batch_doc_items(paths):
    paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    return [
        ("ch1", "html/ch1.xhtml", _CHAPTER_XHTML.encode("utf-8")),
        ("ch2", "html/ch2.xhtml", _CH2_XHTML.encode("utf-8")),
    ]


def _build_specs(paths, doc_items, *, critic_guidance_only):
    from app.jobs import _build_polish_chapter_specs

    return _build_polish_chapter_specs(
        doc_items=doc_items,
        paths=paths,
        landmarks_map={},
        source_by_chapter_id=None,
        critic_results={safe_id("ch1"): _skip_result(), safe_id("ch2"): _polish_result()},
        target_language="Swedish",
        intensity="standard",
        glossary_dict=None,
        custom_instructions="",
        model="claude-sonnet-4-6",
        critic_guidance_only=critic_guidance_only,
    )


def test_batch_gate_skips_clean_chapter_and_narrows(tmp_path):
    paths, _ = _setup_book(tmp_path, "batch-gate", ["ch1", "ch2"])
    specs, skipped, targets = _build_specs(
        paths, _batch_doc_items(paths), critic_guidance_only=False
    )
    assert {s["chapter_id"] for s in specs} == {"ch2"}   # clean chapter gated out
    # The clean chapter's draft is written straight to polish_chapters/ (not polished).
    assert (paths.polish_chapters / f"{safe_id('ch1')}.xhtml").exists()
    assert "ch2" in targets                              # flagged chapter narrowed


def test_batch_guide_polishes_all_and_does_not_narrow(tmp_path):
    paths, _ = _setup_book(tmp_path, "batch-guide", ["ch1", "ch2"])
    specs, skipped, targets = _build_specs(
        paths, _batch_doc_items(paths), critic_guidance_only=True
    )
    assert {s["chapter_id"] for s in specs} == {"ch1", "ch2"}  # nothing gated out
    assert skipped == []
    assert targets == {}                                       # no block narrowing


def test_no_analysis_when_flag_off(tmp_path, make_runner):
    paths, doc_items = _setup_book(tmp_path, "no-afterword-book", ["ch1"])
    critic_map = {safe_id("ch1"): _polish_result()}
    inject_mock = AsyncMock(return_value=True)

    _run_loop(
        paths, critic_map,
        extra_patches=[
            patch("app.jobs.polish_chapter_blocks", new=AsyncMock(return_value=("<x/>", []))),
            patch("app.jobs.inject_afterword", new=inject_mock),
        ],
        runner=make_runner(), doc_items=doc_items, include_analysis=False,
    )

    inject_mock.assert_not_called()


# ── untranslated-chapter guard ───────────────────────────────────────
# A chapter the user deselected during translate is written through as source
# bytes (jobs.py source-passthrough). It looks translatable to the heuristic and
# the critic may say "polish", so without an explicit guard it would reach the
# polish LLM — polishing source as target. Both polish paths now skip a chapter
# whose draft is byte-identical to the source EPUB's content.

# A made-up source that differs from the draft → a genuinely translated chapter.
_OTHER_SOURCE = b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>n.</p></body></html>'


def test_batch_skips_untranslated_chapter(tmp_path):
    paths, _ = _setup_book(tmp_path, "batch-untrans", ["ch1", "ch2"])
    doc_items = _batch_doc_items(paths)
    # ch1's draft == source (deselected during translate); ch2's source differs.
    # Both critics say "polish", so only the equality guard can keep ch1 out.
    source_by_chapter_id = {
        "ch1": _CHAPTER_XHTML.encode("utf-8"),
        "ch2": _OTHER_SOURCE,
    }
    from app.jobs import _build_polish_chapter_specs

    specs, skipped, _targets = _build_polish_chapter_specs(
        doc_items=doc_items,
        paths=paths,
        landmarks_map={},
        source_by_chapter_id=source_by_chapter_id,
        critic_results={safe_id("ch1"): _polish_result(), safe_id("ch2"): _polish_result()},
        target_language="Swedish",
        intensity="standard",
        glossary_dict=None,
        custom_instructions="",
        model="claude-sonnet-4-6",
        critic_guidance_only=False,
    )

    assert {s["chapter_id"] for s in specs} == {"ch2"}   # untranslated ch1 not polished
    assert "html/ch1.xhtml" in skipped
    draft = (paths.polish_chapters / f"{safe_id('ch1')}.xhtml").read_text(encoding="utf-8")
    assert draft == _CHAPTER_XHTML                       # kept verbatim


def test_sync_loop_skips_untranslated_chapter(tmp_path, make_runner):
    paths, doc_items = _setup_book(tmp_path, "sync-untrans", ["ch1", "ch2"])
    # Both drafts are _CHAPTER_XHTML; mark ch1 untranslated by giving it an
    # identical source, ch2 translated by giving it a different source.
    source_by_chapter_id = {
        "ch1": _CHAPTER_XHTML.encode("utf-8"),
        "ch2": _OTHER_SOURCE,
    }
    critic_map = {safe_id("ch1"): _polish_result(), safe_id("ch2"): _polish_result()}
    polish_mock = AsyncMock(return_value=("<x/>", []))

    _run_loop(
        paths, critic_map,
        extra_patches=[patch("app.jobs.polish_chapter_blocks", new=polish_mock)],
        runner=make_runner(), doc_items=doc_items, critic_guidance_only=False,
        source_by_chapter_id=source_by_chapter_id,
    )

    # Only the genuinely-translated ch2 is polished; untranslated ch1 is skipped.
    assert polish_mock.await_count == 1
