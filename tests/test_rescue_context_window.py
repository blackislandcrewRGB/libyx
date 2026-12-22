"""H11 + H12 from the 2026-06-10 audit.

H11 — the 4k rescue source_context cap (commit 2497687) existed only in
the polish-batch finalize path; sync-polish rescue sent the full chapter
source per block (TPM failures, cost quadratic in chapter size). Both
paths now share _window_rescue_context, which also windows the context
around the block's position instead of always keeping the chapter head
(audit L3).

H12 — a preview-generated glossary lived only under preview/, so the
full run re-paid Pass 1a+1b for the same book. The final preview glossary
is now promoted (write-once) to {epub_id}/glossary.json, and preview
Pass 1a uses the same proportional spread sampling as the main job
(audit L4) so the promoted glossary has main-path quality.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from app.translator import _MAX_RESCUE_CONTEXT_CHARS, _window_rescue_context


# ── H11: _window_rescue_context unit behavior ────────────────────────────────


def test_short_context_passes_through_unchanged():
    assert _window_rescue_context(None) is None
    assert _window_rescue_context("") == ""
    short = "x" * (_MAX_RESCUE_CONTEXT_CHARS - 1)
    assert _window_rescue_context(short, 5, 10) == short


def test_no_position_falls_back_to_head_truncation():
    long = "a" * 10_000
    out = _window_rescue_context(long)
    assert out is not None
    assert out.startswith("a" * 100)
    assert out.endswith("…[truncated for rescue]")
    assert len(out) <= _MAX_RESCUE_CONTEXT_CHARS + 50


def test_early_block_gets_chapter_head():
    long = "".join(str(i % 10) for i in range(20_000))
    out = _window_rescue_context(long, block_id=0, total_blocks=100)
    assert out is not None
    assert out.startswith(long[:100])  # no leading ellipsis at position 0


def test_late_block_gets_late_context():
    """The whole point of windowing: a block near the end must see prose
    from near the end, not the chapter head."""
    head = "HEAD" * 2_000   # 8k chars
    tail = "TAIL" * 2_000   # 8k chars
    long = head + tail
    out = _window_rescue_context(long, block_id=99, total_blocks=100)
    assert out is not None
    assert "TAIL" in out
    assert "HEAD" not in out
    assert out.startswith("…")


def test_window_respects_cap():
    long = "b" * 50_000
    for block_id in (0, 25, 50, 99):
        out = _window_rescue_context(long, block_id, 100)
        assert out is not None
        assert len(out) <= _MAX_RESCUE_CONTEXT_CHARS + 50, block_id


# ── H11: the polish-batch rescue path windows per block ──────────────────────


_RAW_CHAPTER = (
    b'<?xml version="1.0"?>'
    b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    b'<p>The first paragraph.</p>'
    b'<p>The second paragraph.</p>'
    b'</body></html>'
)


def test_apply_polish_rescue_caps_source_context(monkeypatch):
    """_apply_polish_results_to_chapter must never pass a full oversized
    chapter source to _polish_single_block."""
    from app import jobs

    seen_contexts: list[str | None] = []

    async def fake_single_block(html, target_language, intensity, model,
                                glossary, source_context=None):
        seen_contexts.append(source_context)
        return "Räddad text."

    monkeypatch.setattr(jobs, "_polish_single_block", fake_single_block)

    # Oversized source chapter: two huge paragraphs (>4k context total).
    big_para = "Källtext. " * 1_500  # ~15k chars
    source = (
        '<?xml version="1.0"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        f"<p>{big_para}</p><p>{big_para}</p>"
        "</body></html>"
    ).encode("utf-8")

    # No polished blocks at all → every block goes to rescue.
    asyncio.run(jobs._apply_polish_results_to_chapter(
        raw_xhtml_bytes=_RAW_CHAPTER,
        polished_blocks=[],
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary_dict=None,
        source_xhtml_bytes=source,
    ))

    assert seen_contexts, "rescue should have run"
    for ctx in seen_contexts:
        assert ctx is not None
        assert len(ctx) <= _MAX_RESCUE_CONTEXT_CHARS + 50, len(ctx)


def test_sync_polish_rescue_caps_source_context(monkeypatch):
    """polish_chapter_blocks' own rescue loop (the H11 gap) must window
    the context too."""
    from app import translator

    seen_contexts: list[str | None] = []

    async def fake_single_block(html, target_language, intensity, model,
                                glossary, source_context=None):
        seen_contexts.append(source_context)
        return "Räddad text."

    monkeypatch.setattr(translator, "_polish_single_block", fake_single_block)
    # Batch polish returns nothing → all blocks go to rescue.
    monkeypatch.setattr(
        translator, "_polish_batch", AsyncMock(return_value=[]))

    big_para = "Källtext. " * 1_500
    source = (
        '<?xml version="1.0"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        f"<p>{big_para}</p><p>{big_para}</p>"
        "</body></html>"
    ).encode("utf-8")

    asyncio.run(translator.polish_chapter_blocks(
        _RAW_CHAPTER,
        target_language="Swedish",
        intensity="standard",
        model="claude-sonnet-4-6",
        glossary=None,
        source_xhtml_bytes=source,
    ))

    assert seen_contexts, "rescue should have run"
    for ctx in seen_contexts:
        assert ctx is not None
        assert len(ctx) <= _MAX_RESCUE_CONTEXT_CHARS + 50, len(ctx)


# ── H12: preview glossary promotion ──────────────────────────────────────────


def _fast_glossary():
    from app.glossary import FastGlossary
    return FastGlossary(names=["Ada Lovelace"], terms=[])


async def _run_prepare(runner, paths, *, run_style_pass: bool):
    from app import jobs

    with (
        patch("app.epub.extract_book_chapters",
              return_value=["Chapter one text. " * 50]),
        patch("app.glossary.build_glossary_fast",
              new=AsyncMock(return_value=_fast_glossary())),
        patch("app.glossary.build_style_analysis_realtime",
              new=AsyncMock(side_effect=RuntimeError("style pass not mocked"))),
    ):
        return await jobs._prepare_preview_glossary(
            runner, "job-pg", paths,
            target_language="Swedish",
            fast_model="claude-haiku-4-5-20251001",
            style_model="claude-opus-4-8",
            run_style_pass=run_style_pass,
        )


def test_fresh_preview_glossary_is_promoted_to_parent(tmp_path, make_runner):
    from app.storage import BookPaths

    book_root = tmp_path / "work" / "pg1"
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(b"fake")
    paths = BookPaths(epub_id="pg1", root=book_root)

    runner = make_runner()

    async def _go():
        await runner.start()
        return await _run_prepare(runner, paths, run_style_pass=False)

    result = asyncio.run(_go())
    assert result is not None
    assert "Ada Lovelace" in result["names"]

    # Promoted: parent glossary.json exists and matches the preview copy.
    assert paths.glossary.exists(), "preview glossary must be promoted (H12)"
    parent = json.loads(paths.glossary.read_text(encoding="utf-8"))
    preview = json.loads(paths.preview_glossary.read_text(encoding="utf-8"))
    assert parent == preview


def test_style_failure_still_promotes_fast_only(tmp_path, make_runner):
    from app.storage import BookPaths

    book_root = tmp_path / "work" / "pg2"
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(b"fake")
    paths = BookPaths(epub_id="pg2", root=book_root)

    runner = make_runner()

    async def _go():
        await runner.start()
        return await _run_prepare(runner, paths, run_style_pass=True)

    result = asyncio.run(_go())
    assert result is not None
    assert paths.glossary.exists()
    parent = json.loads(paths.glossary.read_text(encoding="utf-8"))
    assert "Ada Lovelace" in parent["names"]


def test_existing_parent_glossary_is_never_overwritten(tmp_path, make_runner):
    """The D-056 invariant: a pre-existing parent glossary is reused
    (hybrid copy) and never modified by a preview run."""
    from app.storage import BookPaths

    book_root = tmp_path / "work" / "pg3"
    book_root.mkdir(parents=True)
    (book_root / "source.epub").write_bytes(b"fake")
    paths = BookPaths(epub_id="pg3", root=book_root)

    existing = {
        "names": ["Existing Name"],
        "terms": [],
        "style_notes": [],
    }
    paths.glossary.write_text(
        json.dumps(existing, ensure_ascii=False), encoding="utf-8")
    before = paths.glossary.read_text(encoding="utf-8")

    runner = make_runner()

    async def _go():
        await runner.start()
        return await _run_prepare(runner, paths, run_style_pass=False)

    result = asyncio.run(_go())
    assert result is not None
    assert result["names"] == ["Existing Name"]  # hybrid copy path
    assert paths.glossary.read_text(encoding="utf-8") == before
