"""Tests for the post-polish critic (Phase B) and variant-aware critic
persistence — D-139.

Phase B (`_run_post_polish_critic`) re-reviews the *polished* chapter text
against the original source so the analysis afterword + in-app quality report
can show a before→after comparison. It writes `{sid}.critic.after.json`
(variant="after"), kept separate from the pre-polish `{sid}.critic.json` so a
later polish never reuses a post-polish verdict as its baseline.

Unit tests; no live LLM calls. `critic_chapter` is monkeypatched.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.critic import (
    CriticIssue,
    CriticResult,
    _critic_path,
    load_persisted_critic,
    persist_critic,
)
from app.storage import safe_id


@dataclass
class _StubPaths:
    polish_chapters: Path


def _result(model: str = "claude-haiku-4-5-20251001", *, moderate: int = 1) -> CriticResult:
    return CriticResult(
        issues=[
            CriticIssue(
                issue_type="voice_drift",
                severity="moderate",
                explanation="ok",
                suggestion=None,
            )
        ] * moderate,
        severity_summary={"critical": 0, "moderate": moderate, "minor": 0},
        decision="polish" if moderate else "skip",
        decision_reason=f"moderate_{moderate}",
        critic_model=model,
        timestamp="2026-06-24T00:00:00Z",
    )


@pytest.fixture
def paths(tmp_path: Path) -> _StubPaths:
    pc = tmp_path / "polish_chapters"
    pc.mkdir()
    return _StubPaths(polish_chapters=pc)


# ── Variant-aware persistence ────────────────────────────────────────────

def test_variant_path_is_namespaced(paths):
    sid = safe_id("ch01")
    assert _critic_path(paths, sid).name == f"{sid}.critic.json"
    assert _critic_path(paths, sid, "after").name == f"{sid}.critic.after.json"


def test_variant_persist_and_load_roundtrip_does_not_collide(paths):
    """The 'after' file is independent of the pre-polish 'before' file —
    writing one never clobbers the other, and each reads back its own."""
    sid = safe_id("ch01")
    before = _result("claude-haiku-4-5-20251001", moderate=3)
    after = _result("claude-haiku-4-5-20251001", moderate=1)

    persist_critic(paths, sid, before, chapter_id="ch01")
    persist_critic(paths, sid, after, chapter_id="ch01", variant="after")

    assert (paths.polish_chapters / f"{sid}.critic.json").exists()
    assert (paths.polish_chapters / f"{sid}.critic.after.json").exists()

    loaded_before = load_persisted_critic(paths, sid)
    loaded_after = load_persisted_critic(paths, sid, variant="after")
    assert loaded_before is not None and loaded_after is not None
    assert loaded_before.severity_summary["moderate"] == 3
    assert loaded_after.severity_summary["moderate"] == 1
    # Loading the default variant never sees the after-file.
    assert load_persisted_critic(paths, sid).severity_summary["moderate"] == 3


# ── Phase B: _run_post_polish_critic ─────────────────────────────────────

def _run_phase_b(paths, make_runner, **kwargs):
    from app import jobs

    runner = make_runner()

    async def _run():
        await runner.start()
        defaults = dict(
            runner=runner, job_id="job-1", paths=paths,
            glossary_dict=None, target_language="Swedish",
        )
        defaults.update(kwargs)
        return await jobs._run_post_polish_critic(**defaults)

    return asyncio.run(_run())


def test_only_changed_chapters_are_rejudged(paths, make_runner, monkeypatch):
    """A chapter polish left untouched is not re-reviewed — its 'after'
    equals its 'before', so the report reuses the before-counts."""
    from app import jobs

    # Both chapters have a polished xhtml + a before-file on disk.
    for cid in ("ch01", "ch02"):
        sid = safe_id(cid)
        (paths.polish_chapters / f"{sid}.xhtml").write_bytes(
            b"<html><body><p>polished</p></body></html>"
        )
        persist_critic(paths, sid, _result(), chapter_id=cid)

    fresh = _result(moderate=0)
    critic_mock = AsyncMock(return_value=fresh)
    monkeypatch.setattr(jobs, "critic_chapter", critic_mock)

    out = _run_phase_b(
        paths, make_runner,
        doc_items=[
            ("ch01", "Ch 1", b"<html><body><p>draft</p></body></html>"),
            ("ch02", "Ch 2", b"<html><body><p>draft</p></body></html>"),
        ],
        changed_chapter_ids={"ch01"},  # only ch01 changed
        source_by_chapter_id={"ch01": b"<html/>", "ch02": b"<html/>"},
    )

    assert set(out) == {safe_id("ch01")}
    assert critic_mock.await_count == 1
    # The after-file is written only for the changed chapter.
    assert (paths.polish_chapters / f"{safe_id('ch01')}.critic.after.json").exists()
    assert not (paths.polish_chapters / f"{safe_id('ch02')}.critic.after.json").exists()


def test_idempotent_reuse_of_after_file_skips_llm(paths, make_runner, monkeypatch):
    """Resume: an existing {sid}.critic.after.json is reloaded, no LLM call."""
    from app import jobs

    sid = safe_id("ch01")
    (paths.polish_chapters / f"{sid}.xhtml").write_bytes(b"<html><p>polished</p></html>")
    persist_critic(paths, sid, _result(), chapter_id="ch01")
    persist_critic(paths, sid, _result(moderate=0), chapter_id="ch01", variant="after")

    critic_mock = AsyncMock(side_effect=AssertionError("must not run on resume"))
    monkeypatch.setattr(jobs, "critic_chapter", critic_mock)

    out = _run_phase_b(
        paths, make_runner,
        doc_items=[("ch01", "Ch 1", b"<html><p>draft</p></html>")],
        changed_chapter_ids={"ch01"},
        source_by_chapter_id={"ch01": b"<html/>"},
    )

    assert out[sid].decision == "skip"  # reloaded after-file (moderate=0)
    critic_mock.assert_not_called()


def test_after_pass_uses_before_file_model(paths, make_runner, monkeypatch):
    """Before→after is an apples-to-apples comparison: the after-pass re-judges
    with the SAME model that produced the chapter's before-file, ignoring a
    differently-picked critic_model when a before-file exists."""
    from app import jobs

    sid = safe_id("ch01")
    (paths.polish_chapters / f"{sid}.xhtml").write_bytes(b"<html><p>polished</p></html>")
    persist_critic(paths, sid, _result("claude-sonnet-4-6"), chapter_id="ch01")

    seen_models: list[str] = []

    async def _capture(**kwargs):
        seen_models.append(kwargs["model"])
        return _result(kwargs["model"], moderate=0)

    monkeypatch.setattr(jobs, "critic_chapter", _capture)

    _run_phase_b(
        paths, make_runner,
        doc_items=[("ch01", "Ch 1", b"<html><p>draft</p></html>")],
        changed_chapter_ids={"ch01"},
        source_by_chapter_id={"ch01": b"<html/>"},
        critic_model="claude-haiku-4-5-20251001",  # different from before-file
    )

    assert seen_models == ["claude-sonnet-4-6"]


def test_no_source_returns_empty(paths, make_runner, monkeypatch):
    from app import jobs
    monkeypatch.setattr(
        jobs, "critic_chapter", AsyncMock(side_effect=AssertionError("must not run")),
    )
    out = _run_phase_b(
        paths, make_runner,
        doc_items=[("ch01", "Ch 1", b"<html/>")],
        changed_chapter_ids={"ch01"},
        source_by_chapter_id=None,
    )
    assert out == {}


def test_no_changed_chapters_returns_empty(paths, make_runner, monkeypatch):
    from app import jobs
    monkeypatch.setattr(
        jobs, "critic_chapter", AsyncMock(side_effect=AssertionError("must not run")),
    )
    out = _run_phase_b(
        paths, make_runner,
        doc_items=[("ch01", "Ch 1", b"<html/>")],
        changed_chapter_ids=set(),
        source_by_chapter_id={"ch01": b"<html/>"},
    )
    assert out == {}
