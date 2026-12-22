"""Tests for `_run_critic_for_all_chapters` — Phase A of the polish pipeline.

The helper is the parallel critic phase shared by sync-polish and
batch-polish (FAS 1 of the batch-polish implementation; see
docs/BATCH_POLISH_INVESTIGATION.md §7.2).

These are unit tests; no live LLM calls. `critic_chapter` is monkeypatched
so each test asserts on what the helper passes in and what it persists.

Session 5: migrated from fake_redis AsyncMock to make_runner (JobRunner).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.critic import CriticIssue, CriticResult, persist_critic


@dataclass
class _StubPaths:
    """Duck-typed stand-in for app.storage.BookPaths — only the field
    _run_critic_for_all_chapters touches is needed."""
    polish_chapters: Path


def _ok_result(_chapter_id: str = "ch01") -> CriticResult:
    return CriticResult(
        issues=[
            CriticIssue(
                issue_type="voice_drift",
                severity="moderate",
                explanation="ok",
                suggestion=None,
            ),
        ],
        severity_summary={"critical": 0, "moderate": 1, "minor": 0},
        decision="polish",
        decision_reason="moderate_1",
        critic_model="claude-haiku-4-5-20251001",
        timestamp="2026-05-09T00:00:00Z",
    )


@pytest.fixture
def paths(tmp_path: Path) -> _StubPaths:
    pc = tmp_path / "polish_chapters"
    pc.mkdir()
    return _StubPaths(polish_chapters=pc)


def test_loads_existing_critic_result_skips_llm_call(
    paths, make_runner, monkeypatch,
):
    """Idempotency: if {sid}.critic.json exists, the helper loads it
    instead of calling critic_chapter. Resumed runs do zero LLM work."""
    from app import jobs

    from app.storage import safe_id

    sid = safe_id("ch01")
    pre_existing = _ok_result("ch01")
    persist_critic(paths, sid, pre_existing, chapter_id="ch01")

    critic_called = AsyncMock()
    monkeypatch.setattr(jobs, "critic_chapter", critic_called)
    monkeypatch.setattr(
        jobs, "chapter_is_non_translatable", lambda *_a, **_kw: (False, ""),
    )

    runner = make_runner()

    async def _run():
        await runner.start()
        return await jobs._run_critic_for_all_chapters(
            runner=runner, job_id="job-1", paths=paths,
            doc_items=[("ch01", "Chapter 1", b"<html><p>draft</p></html>")],
            source_by_chapter_id={"ch01": b"<html><p>source</p></html>"},
            landmarks_map={},
            glossary_dict=None,
            target_language="Swedish",
        )

    out = asyncio.run(_run())

    assert sid in out
    assert out[sid] is not None
    assert out[sid].decision == "polish"
    critic_called.assert_not_called()


def test_resume_skips_chapter_when_xhtml_already_present(
    paths, make_runner, monkeypatch,
):
    """Resume-skip: if {sid}.xhtml is already in polish_chapters/, the
    chapter is omitted from the work-list — no critic call, not even
    a None entry in the returned dict."""
    from app import jobs
    from app.storage import safe_id

    sid = safe_id("ch01")
    (paths.polish_chapters / f"{sid}.xhtml").write_text("polished")

    monkeypatch.setattr(
        jobs, "critic_chapter", AsyncMock(side_effect=AssertionError("must not run")),
    )
    monkeypatch.setattr(
        jobs, "chapter_is_non_translatable", lambda *_a, **_kw: (False, ""),
    )

    runner = make_runner()

    async def _run():
        await runner.start()
        return await jobs._run_critic_for_all_chapters(
            runner=runner, job_id="job-1", paths=paths,
            doc_items=[("ch01", "Ch 1", b"<html/>")],
            source_by_chapter_id={"ch01": b"<html/>"},
            landmarks_map={},
            glossary_dict=None,
            target_language="Swedish",
        )

    out = asyncio.run(_run())

    assert out == {}


def test_non_translatable_chapter_excluded(paths, make_runner, monkeypatch):
    """Non-translatable-skip mirrors sync polish's chapter_is_non_translatable
    filter: chapters classified as index/copyright/etc. are not iterated."""
    from app import jobs

    monkeypatch.setattr(
        jobs, "critic_chapter", AsyncMock(side_effect=AssertionError("must not run")),
    )
    monkeypatch.setattr(
        jobs, "chapter_is_non_translatable",
        lambda _bytes, **_kw: (True, "index"),
    )

    runner = make_runner()

    async def _run():
        await runner.start()
        return await jobs._run_critic_for_all_chapters(
            runner=runner, job_id="job-1", paths=paths,
            doc_items=[("ch01", "Index", b"<html/>")],
            source_by_chapter_id={"ch01": b"<html/>"},
            landmarks_map={"ch01": "index"},
            glossary_dict=None,
            target_language="Swedish",
        )

    out = asyncio.run(_run())

    assert out == {}


def test_no_source_returns_none_without_llm_call(
    paths, make_runner, monkeypatch,
):
    """Standalone polish (source_by_chapter_id=None) — helper returns
    None per chapter without calling critic_chapter."""
    from app import jobs
    from app.storage import safe_id

    monkeypatch.setattr(
        jobs, "critic_chapter", AsyncMock(side_effect=AssertionError("must not run")),
    )
    monkeypatch.setattr(
        jobs, "chapter_is_non_translatable", lambda *_a, **_kw: (False, ""),
    )

    runner = make_runner()

    async def _run():
        await runner.start()
        return await jobs._run_critic_for_all_chapters(
            runner=runner, job_id="job-1", paths=paths,
            doc_items=[("ch01", "Ch 1", b"<html/>")],
            source_by_chapter_id=None,
            landmarks_map={},
            glossary_dict=None,
            target_language="Swedish",
        )

    out = asyncio.run(_run())

    assert out == {safe_id("ch01"): None}


def test_disabled_skips_all_chapters(paths, make_runner, monkeypatch):
    """EPYX_CRITIC_DISABLE=1 → every iterated chapter returns None
    without calling critic_chapter. record_critic_disabled fires per
    chapter (matches sync polish's per-chapter accounting)."""
    from app import critic, jobs, usage_aggregator

    cfg = critic.CriticConfig(
        model="claude-haiku-4-5-20251001",
        min_blocks=1, min_chars=1,
        disabled=True,
    )
    monkeypatch.setattr(jobs, "critic_config", lambda: cfg)
    monkeypatch.setattr(
        jobs, "critic_chapter", AsyncMock(side_effect=AssertionError("must not run")),
    )
    monkeypatch.setattr(
        jobs, "chapter_is_non_translatable", lambda *_a, **_kw: (False, ""),
    )

    disabled_recorded: list[int] = []
    monkeypatch.setattr(
        jobs, "record_critic_disabled",
        lambda: disabled_recorded.append(1),
    )

    from app.storage import safe_id

    runner = make_runner()

    async def _run():
        await runner.start()
        return await jobs._run_critic_for_all_chapters(
            runner=runner, job_id="job-1", paths=paths,
            doc_items=[
                ("ch01", "Ch 1", b"<html/>"),
                ("ch02", "Ch 2", b"<html/>"),
            ],
            source_by_chapter_id={"ch01": b"<html/>", "ch02": b"<html/>"},
            landmarks_map={},
            glossary_dict=None,
            target_language="Swedish",
        )

    out = asyncio.run(_run())

    assert out == {safe_id("ch01"): None, safe_id("ch02"): None}
    assert len(disabled_recorded) == 2


def test_fresh_call_persists_critic_json(paths, make_runner, monkeypatch):
    """Fresh critic_chapter call → result persisted to disk so a
    subsequent run is idempotent. The helper writes the file itself,
    not relying on the downstream sync loop."""
    from app import jobs
    from app.critic import load_persisted_critic
    from app.storage import safe_id

    monkeypatch.setattr(
        jobs, "chapter_is_non_translatable", lambda *_a, **_kw: (False, ""),
    )
    fresh = _ok_result("ch01")
    monkeypatch.setattr(jobs, "critic_chapter", AsyncMock(return_value=fresh))

    runner = make_runner()

    async def _run():
        await runner.start()
        return await jobs._run_critic_for_all_chapters(
            runner=runner, job_id="job-1", paths=paths,
            doc_items=[("ch01", "Ch 1", b"<html/>")],
            source_by_chapter_id={"ch01": b"<html/>"},
            landmarks_map={},
            glossary_dict=None,
            target_language="Swedish",
        )

    out = asyncio.run(_run())

    sid = safe_id("ch01")
    assert out[sid] is fresh

    reloaded = load_persisted_critic(paths, sid)
    assert reloaded is not None
    assert reloaded.decision == "polish"
    assert reloaded.critic_model == fresh.critic_model
