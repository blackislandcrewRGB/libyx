"""Tests for the polish-batch finalize pipeline (FAS 3 of the
batch-polish implementation; see docs/BATCH_POLISH_INVESTIGATION.md §7.2).

Covers:
- _apply_polish_results_to_chapter (apply + post-processing + rescue)
- _apply_polish_results_to_chapter PolishBlockChange collection (J-H02)
- finalize_polish_batch_job idempotency (status=="complete" short-circuit
  + wrong kind refusal)
- finalize_polish_batch_job diff-file writing (J-H02)

Mock-based: no live LLM calls, no network. The two heavy collaborators
(`fetch_batch_results`, the rebuild helpers) are not exercised end-to-end
here — that integration belongs in a future smoke test.

Session 6: migrated finalize_polish_batch_job tests from _FakeRedis+ctx
to make_runner (JobRunner).
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from app import jobs
from app.critic import PolishBlockChange


# ─── _apply_polish_results_to_chapter ─────────────────────────────────────


_RAW_CHAPTER = (
    b'<?xml version="1.0"?>'
    b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    b'<p>The first paragraph.</p>'
    b'<p>The second paragraph.</p>'
    b'<p>The third paragraph.</p>'
    b'</body></html>'
)


def test_apply_writes_polished_blocks(monkeypatch):
    """Happy path: every block has a clean translation, none triggers
    rescue. Output XHTML carries the polished text."""
    polished = [
        {"id": 0, "html": "Den första texten."},
        {"id": 1, "html": "Den andra texten."},
        {"id": 2, "html": "Den tredje texten."},
    ]
    monkeypatch.setattr(
        jobs, "_polish_single_block",
        AsyncMock(side_effect=AssertionError("rescue should not run")),
    )

    out, _changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    assert "Den första texten." in out
    assert "Den andra texten." in out
    assert "Den tredje texten." in out


def test_apply_skips_hallucinated_block_and_rescues(monkeypatch):
    """A block whose polished text trips _looks_like_hallucination is
    kept as the original draft AND routed to rescue. _polish_single_block
    fires for that block."""
    polished = [
        {"id": 0, "html": "Clean translation."},
        {
            "id": 1,
            # Massive expansion — _looks_like_hallucination flags this.
            "html": "Padded " * 200,
        },
        {"id": 2, "html": "Third clean."},
    ]

    rescue_calls: list[str] = []

    async def _rescue(html, *_args, **_kwargs):
        rescue_calls.append(html)
        return "Rescued tredje."

    monkeypatch.setattr(jobs, "_polish_single_block", _rescue)

    out, _changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    # Rescue triggered for the hallucinated block.
    assert any("second" in c for c in rescue_calls), rescue_calls
    # Output contains the rescue text (or fallback if rescue fails),
    # never the hallucination padding.
    assert "Padded Padded" not in out


def test_apply_rescues_missing_block(monkeypatch):
    """Block 1 is missing from polished_blocks entirely (provider failure
    or unparseable JSON for that batch). Rescue fires for block 1 only."""
    polished = [
        {"id": 0, "html": "First polished."},
        # block 1 missing entirely
        {"id": 2, "html": "Third polished."},
    ]

    rescue_calls: list[str] = []

    async def _rescue(html, *_args, **_kwargs):
        rescue_calls.append(html)
        return "Rescued second."

    monkeypatch.setattr(jobs, "_polish_single_block", _rescue)

    out, _changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    assert len(rescue_calls) == 1
    assert "second" in rescue_calls[0]
    assert "First polished." in out
    assert "Rescued second." in out
    assert "Third polished." in out


def test_apply_skips_emptied_block_and_rescues(monkeypatch):
    """A block whose polished html lacks translatable text (model dropped
    the content) is kept as the draft AND routed to rescue."""
    polished = [
        {"id": 0, "html": "First polished."},
        {"id": 1, "html": "   "},  # whitespace-only — emptied
        {"id": 2, "html": "Third polished."},
    ]

    rescue_calls: list[str] = []

    async def _rescue(html, *_args, **_kwargs):
        rescue_calls.append(html)
        return None  # rescue itself fails — original draft retained

    monkeypatch.setattr(jobs, "_polish_single_block", _rescue)

    out, _changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    assert len(rescue_calls) == 1
    # Whitespace-only never reaches the output.
    assert "   " not in out.replace("\n", "")[:1000]
    # Original draft (English) is what stays for the emptied block.
    assert "second paragraph" in out


def test_apply_returns_original_when_xhtml_unparseable(monkeypatch):
    """Malformed XHTML → return the original decoded string unchanged
    rather than raising. Covers the "polish input was already broken"
    edge case."""
    monkeypatch.setattr(
        jobs, "_polish_single_block",
        AsyncMock(side_effect=AssertionError("must not run")),
    )

    out, changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=b"<<<not html at all>>>",
        polished_blocks=[],
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    assert out == "<<<not html at all>>>"
    assert changes == []


# ─── Realtime-rescue progress (Applying step) ─────────────────────────────


def test_count_translatable_blocks_counts_prose_paragraphs():
    """The upfront rescue denominator counts paragraph blocks with real text."""
    assert jobs._count_translatable_blocks_in_xhtml(_RAW_CHAPTER) == 3


def test_count_translatable_blocks_skips_empty_and_unparseable():
    """Whitespace-only blocks don't count; unparseable input is 0 (not a crash)."""
    raw = (
        b'<?xml version="1.0"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b'<p>Real prose here.</p>'
        b'<p>   </p>'          # whitespace-only — not translatable
        b'<p></p>'             # empty — not translatable
        b'</body></html>'
    )
    assert jobs._count_translatable_blocks_in_xhtml(raw) == 1
    assert jobs._count_translatable_blocks_in_xhtml(b"<<<not html>>>") == 0


# ─── PolishBlockChange collection (J-H02) ─────────────────────────────────


def test_apply_changes_populated_for_changed_blocks(monkeypatch):
    """Changed blocks appear in the returned PolishBlockChange list."""
    polished = [
        {"id": 0, "html": "Den första texten."},   # changed
        {"id": 1, "html": "The second paragraph."},  # unchanged (same as original)
        {"id": 2, "html": "Den tredje texten."},   # changed
    ]
    monkeypatch.setattr(
        jobs, "_polish_single_block",
        AsyncMock(side_effect=AssertionError("rescue should not run")),
    )

    _out, changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    assert all(isinstance(c, PolishBlockChange) for c in changes)
    changed_ids = {c.block_id for c in changes}
    assert 0 in changed_ids, "block 0 was changed and should appear"
    assert 2 in changed_ids, "block 2 was changed and should appear"
    assert 1 not in changed_ids, "block 1 was unchanged and must not appear"

    # before/after semantics
    ch0 = next(c for c in changes if c.block_id == 0)
    assert "first paragraph" in ch0.before_html
    assert "Den första texten." in ch0.after_html


def test_apply_changes_empty_when_all_blocks_unchanged(monkeypatch):
    """If the model returns every block unchanged, changes list is empty."""
    polished = [
        {"id": 0, "html": "The first paragraph."},
        {"id": 1, "html": "The second paragraph."},
        {"id": 2, "html": "The third paragraph."},
    ]
    monkeypatch.setattr(
        jobs, "_polish_single_block",
        AsyncMock(side_effect=AssertionError("rescue should not run")),
    )

    _out, changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    assert changes == []


def test_apply_changes_populated_for_rescued_blocks(monkeypatch):
    """Blocks fixed by the rescue path (_polish_single_block) also appear
    in the PolishBlockChange list when they differ from original."""
    polished = [
        {"id": 0, "html": "First polished."},
        # block 1 missing — will trigger rescue
        {"id": 2, "html": "Third polished."},
    ]

    async def _rescue(html, *_args, **_kwargs):
        return "Rescued second paragraph."

    monkeypatch.setattr(jobs, "_polish_single_block", _rescue)

    _out, changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    changed_ids = {c.block_id for c in changes}
    assert 1 in changed_ids, "rescued block 1 should appear in changes"
    ch1 = next(c for c in changes if c.block_id == 1)
    assert "second paragraph" in ch1.before_html
    assert "Rescued second paragraph." in ch1.after_html


def test_apply_changes_empty_when_xhtml_unparseable(monkeypatch):
    """Unparseable XHTML → early return with empty changes."""
    monkeypatch.setattr(
        jobs, "_polish_single_block",
        AsyncMock(side_effect=AssertionError("must not run")),
    )

    _out, changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=b"<<<not html>>>",
        polished_blocks=[{"id": 0, "html": "irrelevant"}],
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    assert changes == []


# ─── finalize_polish_batch_job: idempotency + wrong-kind ──────────────────


def _seed_batch_meta(runner, epub_id: str, meta: dict):
    """Seed batch state into runner synchronously via asyncio.run."""
    async def _seed():
        await runner.start()
        await runner.set_batch_state(epub_id, **meta)
    asyncio.run(_seed())


def test_finalize_short_circuits_when_already_complete(
    monkeypatch, tmp_path, make_runner,
):
    """Idempotency: if status=='complete' in batch state, finalize returns
    immediately without touching the network or rebuilding."""
    epub_id = "some-epub"
    runner = make_runner()

    async def _seed():
        await runner.start()
        await runner.set_batch_state(
            epub_id,
            kind="polish",
            status="complete",
            provider="anthropic",
            provider_batch_id="batch-already-done",
            model="claude-sonnet-4-6",
            target_language="Swedish",
            job_id="job-1",
        )

    asyncio.run(_seed())

    # If finalize tried to fetch results, this would raise.
    monkeypatch.setattr(
        jobs, "fetch_batch_results",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not fetch")),
    )

    async def _run():
        return await jobs.finalize_polish_batch_job(
            runner, job_id="job-1", epub_id=epub_id,
        )

    result = asyncio.run(_run())

    assert result == {
        "epub_id": epub_id,
        "status": "skipped_already_complete",
    }


def test_finalize_refuses_wrong_kind(monkeypatch, tmp_path, make_runner):
    """If a translate-batch's metadata accidentally lands here, refuse
    rather than corrupt translation chapters."""
    epub_id = "some-epub"
    runner = make_runner()

    async def _seed():
        await runner.start()
        await runner.set_batch_state(
            epub_id,
            kind="translate",
            status="submitted",
            provider="anthropic",
            provider_batch_id="batch-translate",
            model="claude-sonnet-4-6",
            target_language="Swedish",
            job_id="job-1",
        )

    asyncio.run(_seed())

    monkeypatch.setattr(
        jobs, "fetch_batch_results",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not fetch")),
    )

    async def _run():
        return await jobs.finalize_polish_batch_job(
            runner, job_id="job-1", epub_id=epub_id,
        )

    result = asyncio.run(_run())

    assert result == {"error": "wrong_kind"}


def test_finalize_returns_no_metadata_when_meta_missing(
    monkeypatch, tmp_path, make_runner,
):
    """Both SQLite and disk-mirror empty → return no_metadata error
    rather than crash. Translation finalize has the same behaviour."""
    epub_id = "some-epub"
    runner = make_runner()

    monkeypatch.setattr(
        jobs, "load_batch_metadata", lambda paths: None,
    )
    monkeypatch.setattr(
        jobs, "book_paths", lambda epub_id: __import__("types").SimpleNamespace(
            polish_chapters=tmp_path,
        ),
    )

    async def _run():
        await runner.start()
        return await jobs.finalize_polish_batch_job(
            runner, job_id="finalize-1", epub_id=epub_id,
        )

    result = asyncio.run(_run())

    assert result == {"error": "no_metadata"}


# ─── _write_chapter_polish_diff / _write_book_polish_diff (J-H02) ─────────


def test_write_chapter_polish_diff_produces_valid_json(tmp_path):
    """_write_chapter_polish_diff writes a JSON file with the expected
    schema: chapter_id, chapter_name, change_count, changes[]."""
    from app.storage import BookPaths
    import types

    # Minimal paths mock — only polish_chapters is needed.
    paths = types.SimpleNamespace(polish_chapters=tmp_path)

    changes = [
        PolishBlockChange(0, "Original first.", "Polished first."),
        PolishBlockChange(2, "Original third.", "Polished third."),
    ]
    jobs._write_chapter_polish_diff(
        paths, "ch01", "chapter-1", "Chapter One", changes,
    )

    diff_file = tmp_path / "ch01.polish_diff.json"
    assert diff_file.exists(), "diff JSON file must be written"

    data = json.loads(diff_file.read_text(encoding="utf-8"))
    assert data["chapter_id"] == "chapter-1"
    assert data["chapter_name"] == "Chapter One"
    assert data["change_count"] == 2
    assert len(data["changes"]) == 2
    assert data["changes"][0] == {
        "block_id": 0,
        "before": "Original first.",
        "after": "Polished first.",
    }
    assert data["changes"][1]["block_id"] == 2


def test_write_book_polish_diff_produces_valid_markdown(tmp_path):
    """_write_book_polish_diff writes polish_diff.md at paths.root with
    a summary header and per-chapter sections."""
    import types

    paths = types.SimpleNamespace(root=tmp_path)

    all_chapter_diffs = [
        {
            "chapter_id": "ch01",
            "chapter_name": "Chapter One",
            "changes": [
                PolishBlockChange(0, "Before A.", "After A."),
            ],
        },
        {
            "chapter_id": "ch02",
            "chapter_name": "Chapter Two",
            "changes": [
                PolishBlockChange(1, "Before B.", "After B."),
                PolishBlockChange(3, "Before C.", "After C."),
            ],
        },
    ]
    jobs._write_book_polish_diff(paths, all_chapter_diffs)

    md_file = tmp_path / "polish_diff.md"
    assert md_file.exists(), "polish_diff.md must be written"

    text = md_file.read_text(encoding="utf-8")
    assert "Total changes: **3**" in text
    assert "**2** chapter(s)" in text
    assert "Chapter One" in text
    assert "Chapter Two" in text
    assert "Before A." in text
    assert "After B." in text


# ─── Batch Y: target_block_ids in _apply_polish_results_to_chapter ────────


def test_apply_skips_rescue_for_untargeted_block(monkeypatch):
    """Rescue must not fire for blocks not in target_block_ids.

    Chapter has 3 blocks. Only blocks 0 and 2 are targeted. Block 1 is
    missing from polished_blocks (would normally trigger rescue). With
    targeting active, rescue for block 1 must be suppressed.
    """
    polished = [
        {"id": 0, "html": "Den första texten."},
        # block 1 missing — NOT in target_block_ids, rescue must be skipped
        {"id": 2, "html": "Den tredje texten."},
    ]

    rescue_calls: list[int] = []

    async def _rescue(html, *_args, **_kwargs):
        rescue_calls.append(html)
        return "Should not be called."

    monkeypatch.setattr(jobs, "_polish_single_block", _rescue)

    _out, _changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
        target_block_ids={0, 2},
    ))

    assert rescue_calls == [], (
        f"rescue fired for untargeted block(s): {rescue_calls}"
    )


def test_apply_rescues_targeted_missing_block(monkeypatch):
    """Rescue fires for a targeted block that is absent from polished_blocks."""
    polished = [
        {"id": 0, "html": "Den första texten."},
        # block 1 missing AND in target_block_ids → rescue must fire
        {"id": 2, "html": "Den tredje texten."},
    ]

    rescue_calls: list[str] = []

    async def _rescue(html, *_args, **_kwargs):
        rescue_calls.append(html)
        return "Rescued andra texten."

    monkeypatch.setattr(jobs, "_polish_single_block", _rescue)

    out, _changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
        target_block_ids={0, 1, 2},
    ))

    assert len(rescue_calls) == 1, f"expected 1 rescue call, got {rescue_calls}"
    assert "second" in rescue_calls[0]
    assert "Rescued andra texten." in out


def test_apply_none_target_block_ids_rescues_all(monkeypatch):
    """target_block_ids=None (backward-compat / full-chapter) — rescue fires
    for all translatable blocks that the apply loop didn't write."""
    polished = [
        {"id": 0, "html": "Den första texten."},
        # blocks 1 and 2 missing → both should be rescued
    ]

    rescue_calls: list[str] = []

    async def _rescue(html, *_args, **_kwargs):
        rescue_calls.append(html)
        return "Rescued."

    monkeypatch.setattr(jobs, "_polish_single_block", _rescue)

    _out, _changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
        target_block_ids=None,
    ))

    assert len(rescue_calls) == 2, (
        f"expected 2 rescue calls (full-chapter), got {len(rescue_calls)}"
    )


# ─── Batch Y: chapter_targets round-trip via batch_metadata ───────────────


def test_chapter_targets_roundtrip_via_batch_metadata(tmp_path):
    """chapter_targets survives save_batch_metadata → load_batch_metadata."""
    import types
    from app.storage import save_batch_metadata, load_batch_metadata

    fake_paths = types.SimpleNamespace(
        root=tmp_path,
        batch_metadata=tmp_path / "batch_metadata.json",
    )

    targets = {
        "chapter-01": [0, 1, 2, 4, 6],
        "chapter-02": [3, 5],
    }
    save_batch_metadata(fake_paths, {
        "epub_id": "test",
        "kind": "polish",
        "chapter_targets": targets,
    })

    loaded = load_batch_metadata(fake_paths)
    assert loaded is not None
    assert loaded["chapter_targets"] == targets


def test_chapter_targets_missing_key_falls_back_to_full_chapter(monkeypatch):
    """finalize treats absent chapter_targets as full-chapter mode.

    Concretely: target_block_ids derived from a missing chapter key is
    None, so rescue fires for all translatable blocks. We verify this
    by checking that rescue is called when the chapter is NOT in
    chapter_targets.
    """
    polished: list[dict] = []  # no polished blocks at all → full rescue

    rescue_calls: list[str] = []

    async def _rescue(html, *_args, **_kwargs):
        rescue_calls.append(html)
        return "Rescued."

    monkeypatch.setattr(jobs, "_polish_single_block", _rescue)

    # raw_chapter_targets has a DIFFERENT chapter_id, so this chapter falls back.
    raw_ids = {}.get("some-other-chapter")  # → None
    target_block_ids = set(raw_ids) if raw_ids else None

    _out, _changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
        target_block_ids=target_block_ids,  # None → full-chapter
    ))

    assert len(rescue_calls) == 3, (
        f"full-chapter fallback must rescue all 3 blocks, got {len(rescue_calls)}"
    )


# ─── D-084 fail-guard for polish-batch finalize ───────────────────────────────


class _FakeRunnerP:
    """Minimal JobRunner stand-in for the polish D-084 guard tests."""

    def __init__(self, *, batch_meta=None):
        self._batch_meta = batch_meta or {}
        self.state_calls: list[dict] = []
        self.batch_state_calls: list[dict] = []

    async def is_cancelled(self, job_id):
        return False

    async def get_batch_state(self, epub_id):
        return dict(self._batch_meta)

    async def set_state(self, job_id, **kw):
        self.state_calls.append({"job_id": job_id, **kw})

    async def set_batch_state(self, epub_id, **kw):
        self.batch_state_calls.append({"epub_id": epub_id, **kw})


def _make_polish_batch_meta(num_chapters: int) -> tuple[dict, dict]:
    """Build a minimal polish batch_state meta with `num_chapters` chapters."""
    custom_id_map = {f"ch_{i:04d}_b00": f"chap_{i}" for i in range(num_chapters)}
    meta = {
        "kind": "polish",
        "provider": "mistral",
        "provider_batch_id": "mistral-batch-x",
        "target_language": "Swedish",
        "model": "mistral/mistral-large-latest",
        "custom_id_map": custom_id_map,
        "chapter_targets": {f"chap_{i}": [0, 1] for i in range(num_chapters)},
        "bilingual_mode": False,
        "bilingual_order": "translation_first",
        "include_colophon": False,
        "intensity": "standard",
        "custom_instructions": "",
    }
    return custom_id_map, meta


def test_polish_finalize_auto_rescues_one_truncated_chapter():
    """D-161: a SMALL number of truncated chapters (≤ _AUTO_RESCUE_MAX_TRUNCATED)
    must NOT abort polish finalize — it gets past the guard into the per-block
    rescue path (which cannot truncate; a chapter that still can't be polished
    keeps its translated draft). Mirrors the translate-batch auto-rescue test."""
    from unittest.mock import patch
    from app.batch_providers import BatchFetchResult

    _, meta = _make_polish_batch_meta(5)
    runner = _FakeRunnerP(batch_meta=meta)

    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}_b00": f"text_{i}" for i in range(4)},
        truncated_count=1,
        truncated_custom_ids=["ch_0004_b00"],
    )

    sentinel = RuntimeError("passed the D-084 guard — expected")

    async def _run():
        with patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "_install_usage_aggregator"), \
             patch.object(jobs, "safe_read_epub", side_effect=sentinel):
            await jobs.finalize_polish_batch_job(
                runner, job_id="job-p1", epub_id="epub-p1",
            )

    with pytest.raises(RuntimeError, match="passed the D-084 guard"):
        asyncio.run(_run())

    fail_calls = [c for c in runner.state_calls if c.get("status") == "failed"]
    assert not fail_calls, "one truncated chapter must auto-rescue, not abort"


def test_polish_finalize_fails_when_many_chapters_truncated():
    """D-161: MORE than _AUTO_RESCUE_MAX_TRUNCATED truncated chapters aborts
    polish finalize even when the miss-ratio alone stays under 50%. Mirrors
    test_finalize_fails_when_many_chapters_truncated for translate-batch."""
    from unittest.mock import patch
    from app.batch_providers import BatchFetchResult

    # 10 chapters, 7 clean, 3 truncated → miss-ratio 0.3 but truncated 3 (> 2).
    _, meta = _make_polish_batch_meta(10)
    runner = _FakeRunnerP(batch_meta=meta)

    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}_b00": f"text_{i}" for i in range(7)},
        truncated_count=3,
        truncated_custom_ids=["ch_0007_b00", "ch_0008_b00", "ch_0009_b00"],
    )

    async def _run():
        with patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "_install_usage_aggregator"):
            return await jobs.finalize_polish_batch_job(
                runner, job_id="job-p1", epub_id="epub-p1",
            )

    out = asyncio.run(_run())

    assert out["status"] == "failed"
    assert "truncated" in out["error"].lower()
    assert "chap_7" in out["truncated"]
    fail_calls = [c for c in runner.state_calls if c.get("status") == "failed"]
    assert fail_calls, "many truncations must call set_state(status='failed')"
    fail_batch = [c for c in runner.batch_state_calls if c.get("status") == "failed"]
    assert fail_batch, "many truncations must call set_batch_state(status='failed')"


def test_polish_finalize_fails_when_more_than_half_missing():
    """If >50% of submitted chapters are missing, polish finalize must abort.
    Mirrors test_finalize_fails_when_more_than_half_missing for translate-batch."""
    from unittest.mock import patch
    from app.batch_providers import BatchFetchResult

    # 10 chapters submitted, only 4 returned → 60% missing.
    _, meta = _make_polish_batch_meta(10)
    runner = _FakeRunnerP(batch_meta=meta)

    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}_b00": f"text_{i}" for i in range(4)},
    )

    async def _run():
        with patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "_install_usage_aggregator"):
            return await jobs.finalize_polish_batch_job(
                runner, job_id="job-p2", epub_id="epub-p2",
            )

    out = asyncio.run(_run())

    assert out["status"] == "failed"
    assert "missing" in out["error"].lower()


def test_polish_finalize_does_not_fail_when_few_missing_no_truncation():
    """A small miss-ratio (1/10) without truncation must NOT trip the guard —
    the rescue path should still run for legitimate per-request failures.
    Mirrors test_finalize_does_not_fail_when_few_missing_no_truncation."""
    from unittest.mock import patch
    from app.batch_providers import BatchFetchResult

    _, meta = _make_polish_batch_meta(10)
    runner = _FakeRunnerP(batch_meta=meta)

    # 9/10 returned, no truncation → miss ratio 10%, well below threshold.
    results = BatchFetchResult(
        text_by_custom_id={f"ch_{i:04d}_b00": f"text_{i}" for i in range(9)},
    )

    sentinel = RuntimeError("passed the D-084 guard — expected")

    async def _run():
        with patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "_install_usage_aggregator"), \
             patch.object(jobs, "safe_read_epub", side_effect=sentinel):
            await jobs.finalize_polish_batch_job(
                runner, job_id="job-p3", epub_id="epub-p3",
            )

    with pytest.raises(RuntimeError, match="passed the D-084 guard"):
        asyncio.run(_run())

    fail_calls = [c for c in runner.state_calls if c.get("status") == "failed"]
    assert not fail_calls, "guard must not fire for low miss-ratio without truncation"


# ─── Phase A: salvage garbled batch responses (RESCUE_IMPROVEMENT §A) ──────
#
# A "garbled" polish chapter usually still contains its translated blocks; only
# the JSON wrapping is broken. _salvage_polish_translations recovers the intact
# blocks with zero API calls, so one truncated tail doesn't dump the whole
# chapter to per-block realtime rescue (the burst that trips provider RPM caps).


def _ids(objs):
    return [o["id"] for o in objs]


def test_salvage_recovers_blocks_before_a_truncated_tail():
    """Provider cut the response mid-array — the complete blocks before the cut
    are recovered; the truncated last block is dropped (rescued later)."""
    raw = ('{"translations": [{"id": 0, "html": "<p>A</p>"}, '
           '{"id": 1, "html": "<p>B</p>"}, {"id": 2, "html": "<p>Tr')
    assert _ids(jobs._salvage_polish_translations(raw)) == [0, 1]


def test_salvage_tolerates_trailing_comma():
    """A trailing comma fails strict json.loads but the blocks are intact."""
    raw = ('{"translations": [{"id": 0, "html": "<p>A</p>"}, '
           '{"id": 1, "html": "<p>B</p>"},]}')
    assert _ids(jobs._salvage_polish_translations(raw)) == [0, 1]


def test_salvage_ignores_braces_inside_html_values():
    """Braces inside an html string must not confuse the scan (raw_decode is
    quote-aware)."""
    raw = ('{"translations": [{"id": 0, "html": "<p>if (x) { y }</p>"}, '
           '{"id": 1, "html": "<span>{z}</span>"}]} trailing garbage')
    got = jobs._salvage_polish_translations(raw)
    assert _ids(got) == [0, 1]
    assert got[0]["html"] == "<p>if (x) { y }</p>"


def test_salvage_skips_one_broken_block_keeps_the_rest():
    """An unescaped quote breaks ONE block's JSON; the surrounding intact blocks
    still survive (only the broken one falls through to rescue)."""
    raw = ('{"translations": [{"id": 0, "html": "<p>ok</p>"}, '
           '{"id": 1, "html": "<p>he said "hi"</p>"}, '
           '{"id": 2, "html": "<p>fine</p>"}]}')
    assert _ids(jobs._salvage_polish_translations(raw)) == [0, 2]


def test_salvage_recovers_from_valid_and_fenced_payloads():
    """Belt-and-suspenders: fully valid JSON (and markdown-fenced) recover all
    blocks even though _extract_json would normally handle those."""
    valid = '{"translations": [{"id": 0, "html": "<p>x</p>"}, {"id": 1, "html": "<p>y</p>"}]}'
    fenced = '```json\n{"translations": [{"id": 0, "html": "<p>a</p>"}]}\n```'
    assert _ids(jobs._salvage_polish_translations(valid)) == [0, 1]
    assert _ids(jobs._salvage_polish_translations(fenced)) == [0]


def test_salvage_returns_empty_on_unrecoverable_garbage():
    """No id+html objects anywhere → [] (chapter falls through to whole-chapter
    rescue, as before)."""
    assert jobs._salvage_polish_translations("not json at all <<<>>>") == []
    assert jobs._salvage_polish_translations("") == []
    # A dict with no id+html blocks (e.g. an error envelope) recovers nothing.
    assert jobs._salvage_polish_translations('{"error": "rate limited"}') == []


def test_salvage_drops_objects_missing_html_or_id():
    """Only objects with both an id and a string html are kept."""
    raw = ('[{"id": 0, "html": "<p>keep</p>"}, {"id": 1}, '
           '{"html": "<p>no id</p>"}, {"id": 2, "html": null}]')
    assert _ids(jobs._salvage_polish_translations(raw)) == [0]


# ─── Phase B: whole-garbled chapter → chapter-level re-do, not per-block ────


class _FakeDoc:
    def __init__(self, cid, name, content):
        self._id, self._name, self._content = cid, name, content
    def get_id(self):
        return self._id
    def get_name(self):
        return self._name
    def get_content(self):
        return self._content


class _FakeBook:
    def __init__(self, docs):
        self._docs = docs
        self.spine = [(d.get_id(), "yes") for d in docs]
        self.language = "en"
        self.toc = []
    def get_items_of_type(self, _t):
        return list(self._docs)


def test_phaseB_garbled_chapter_uses_chapter_level_repolish(monkeypatch, tmp_path):
    """A chapter whose batch JSON is unparseable (and unsalvageable) must be
    re-polished in ONE chapter-level call (polish_chapter_blocks), NOT dumped to
    the per-block path (_apply_polish_results_to_chapter). This is what turns
    ~50 rate-limit-bursting realtime calls into ~1–2. See RESCUE_IMPROVEMENT §B.
    """
    import types

    from unittest.mock import patch
    from app.batch_providers import BatchFetchResult

    chapter_id = "c1"
    cid = "ch0000_b00"
    sid = jobs.safe_id(chapter_id)

    chapters = tmp_path / "chapters"
    chapters.mkdir()
    translated = (
        '<?xml version="1.0"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        '<p>Den översatta texten.</p></body></html>'
    )
    (chapters / f"{sid}.xhtml").write_text(translated, encoding="utf-8")

    paths = types.SimpleNamespace(
        source=tmp_path / "source.epub",
        chapters=chapters,
        polish_chapters=tmp_path / "polish_chapters",
        root=tmp_path,
    )
    meta = {
        "kind": "polish", "provider": "mistral",
        "provider_batch_id": "b-x", "target_language": "Swedish",
        "model": "mistral/mistral-large-latest",
        "custom_id_map": {cid: chapter_id},
        "chapter_targets": {}, "intensity": "standard",
        "custom_instructions": "", "bilingual_mode": False,
        "include_colophon": False, "include_analysis": False,
    }
    runner = _FakeRunnerP(batch_meta=meta)

    # Garbled JSON that salvage also can't recover → whole-chapter rescue.
    results = BatchFetchResult(text_by_custom_id={cid: "totally not json {{{"})
    book = _FakeBook([_FakeDoc(chapter_id, "c1.xhtml", b"<html><body><p>src</p></body></html>")])

    chapter_level_calls: list[bytes] = []
    per_block_calls: list = []

    async def _spy_chapter_level(*, xhtml_bytes, **_kw):
        chapter_level_calls.append(xhtml_bytes)
        return "<html><body><p>Polerad.</p></body></html>", []

    async def _spy_per_block(**_kw):
        per_block_calls.append(_kw)
        return "<html/>", []

    class _Stop(RuntimeError):
        pass

    async def _run():
        with patch.object(jobs, "book_paths", return_value=paths), \
             patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "_install_usage_aggregator"), \
             patch.object(jobs, "safe_read_epub", return_value=book), \
             patch.object(jobs, "polish_chapter_blocks", _spy_chapter_level), \
             patch.object(jobs, "_apply_polish_results_to_chapter", _spy_per_block), \
             patch.object(jobs, "enrich_meta_if_needed", side_effect=_Stop):
            await jobs.finalize_polish_batch_job(
                runner, job_id="job-b1", epub_id="epub-b1")

    with pytest.raises(_Stop):
        asyncio.run(_run())

    assert len(chapter_level_calls) == 1, "garbled chapter must re-polish at chapter level"
    assert chapter_level_calls[0] == translated.encode("utf-8"), \
        "chapter-level re-polish must receive the translated chapter bytes"
    assert per_block_calls == [], "must NOT fall through to the per-block path"
    # Progress advanced by the chapter's block count (1 <p>).
    done = [c for c in runner.state_calls if c.get("rescue_blocks_done")]
    assert any(c["rescue_blocks_done"] >= 1 for c in done), "rescue progress must advance"


# ─── B1 (part-2 review): corrupted-span guard parity with sync polish ──────


def test_apply_reverts_corrupted_span_block(monkeypatch):
    """A polished block that self-closes a classed <span> (the drop-cap
    corruption _has_corrupted_spans catches) must NOT be written — the block is
    kept as the translated original and routed to rescue, matching sync
    polish_chapter_blocks. Without the guard the '<span/>' corruption shipped
    into the output EPUB (batch-polish's apply loop lacked the check)."""
    raw = (
        b'<?xml version="1.0"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b'<p><span class="cotx">O</span>nce upon a time, he said, nicely.</p>'
        b'</body></html>'
    )
    # The model dropped the class attr and self-closed the tag, spilling the
    # class name out as literal text — well-formed XML, so it would otherwise
    # apply straight through _set_inner_html.
    polished = [
        {"id": 0, "html": '<span/>cotx">Once upon a time, he said, politely.'},
    ]

    rescue_calls: list[str] = []

    async def _rescue(html, *_args, **_kwargs):
        rescue_calls.append(html)
        return None  # rescue gives up → the translated original is retained

    monkeypatch.setattr(jobs, "_polish_single_block", _rescue)

    out, _changes = asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=raw,
        polished_blocks=polished,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=None,
    ))

    # The corrupted self-closed span never reaches the output...
    assert "<span/>" not in out and "<span />" not in out
    # ...the original classed span is preserved...
    assert 'class="cotx"' in out
    # ...and the block was routed to rescue (kept-original path, not applied).
    assert len(rescue_calls) == 1


# ─── B4 (part-2 review): finalize resolves legacy-named translated chapters ─


def test_finalize_finds_legacy_named_translated_chapter(monkeypatch, tmp_path):
    """finalize must resolve a LEGACY-named translated chapter (plain sanitised
    stem, no safe_id MD5 suffix) via the same fallback the submit path uses.
    Without it, a migrated book submits + bills every chapter but finds none
    here → the rebuild ships untranslated source, marked complete."""
    import re as _re
    import types
    from unittest.mock import patch
    from app.batch_providers import BatchFetchResult

    chapter_id = "c1"
    cid = "ch0000_b00"
    legacy_stem = _re.sub(r"[^A-Za-z0-9_-]", "_", chapter_id)  # "c1"
    assert jobs.safe_id(chapter_id) != legacy_stem  # they diverge (md5 suffix)

    chapters = tmp_path / "chapters"
    chapters.mkdir()
    translated = (
        '<?xml version="1.0"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        '<p>Den oversatta texten.</p></body></html>'
    )
    # ONLY the legacy-named file exists (no safe_id file) — the migrated-book
    # case. safe_id("c1") = "c1_<md5>" would miss; the legacy fallback finds it.
    (chapters / f"{legacy_stem}.xhtml").write_text(translated, encoding="utf-8")

    paths = types.SimpleNamespace(
        source=tmp_path / "source.epub",
        chapters=chapters,
        polish_chapters=tmp_path / "polish_chapters",
        root=tmp_path,
    )
    meta = {
        "kind": "polish", "provider": "mistral",
        "provider_batch_id": "b-x", "target_language": "Swedish",
        "model": "mistral/mistral-large-latest",
        "custom_id_map": {cid: chapter_id},
        "chapter_targets": {}, "intensity": "standard",
        "custom_instructions": "", "bilingual_mode": False,
        "include_colophon": False, "include_analysis": False,
    }
    runner = _FakeRunnerP(batch_meta=meta)

    # A clean, parseable result → routed to the per-block apply path.
    results = BatchFetchResult(text_by_custom_id={
        cid: '{"translations": [{"id": 0, "html": "<p>Polerad.</p>"}]}'})
    book = _FakeBook([_FakeDoc(chapter_id, "c1.xhtml",
                               b"<html><body><p>src</p></body></html>")])

    apply_calls: list[bytes] = []

    async def _spy_apply(*, raw_xhtml_bytes, **_kw):
        apply_calls.append(raw_xhtml_bytes)
        return "<html><body><p>Polerad.</p></body></html>", []

    class _Stop(RuntimeError):
        pass

    async def _run():
        with patch.object(jobs, "book_paths", return_value=paths), \
             patch.object(jobs, "get_api_key", return_value="key"), \
             patch.object(jobs, "existing_valid_glossary", return_value=None), \
             patch.object(jobs, "fetch_batch_results", return_value=results), \
             patch.object(jobs, "record_batch_usage"), \
             patch.object(jobs, "_install_usage_aggregator"), \
             patch.object(jobs, "safe_read_epub", return_value=book), \
             patch.object(jobs, "_apply_polish_results_to_chapter", _spy_apply), \
             patch.object(jobs, "enrich_meta_if_needed", side_effect=_Stop):
            await jobs.finalize_polish_batch_job(
                runner, job_id="job-legacy", epub_id="epub-legacy")

    with pytest.raises(_Stop):
        asyncio.run(_run())

    assert len(apply_calls) == 1, (
        "legacy-named translated chapter must be found + polished, not dropped")
    assert apply_calls[0] == translated.encode("utf-8"), (
        "finalize must feed the legacy chapter's translated bytes to the apply loop")
