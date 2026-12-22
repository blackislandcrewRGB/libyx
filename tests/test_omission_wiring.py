"""Wiring tests for the omission guard inside translate_chapter.

A block that comes back from the LLM suspiciously short is routed to the
phase-2 rescue. If the rescue ALSO comes back short, the result is applied
anyway (reverting to source is worse) and the block is recorded in the
returned ChapterOmissionReport so the chapter can be surfaced for review.
See backlog #18 and docs/SILENT_SHRINKAGE_INVESTIGATION.md.

Both LLM-touching functions (_translate_batch, _translate_single_block) are
mocked — no network, no real model calls.
"""
from __future__ import annotations

import asyncio
from unittest.mock import patch

from app.translator import translate_chapter

_KW = dict(
    target_language="Swedish",
    model="mistral/mistral-small-latest",
    glossary=None,
    prev_summary="",
)

# Substantial source block: 300 non-whitespace chars, well over the 200 min.
_SRC = "x" * 300


def _chapter(*block_texts: str) -> bytes:
    paras = "".join(f"<p>{t}</p>" for t in block_texts)
    return (
        "<?xml version='1.0' encoding='utf-8'?>"
        "<html xmlns='http://www.w3.org/1999/xhtml'><body>"
        f"{paras}</body></html>"
    ).encode()


def _batch_returning(by_id: dict[int, str]):
    """A _translate_batch side_effect mapping block id -> output html."""
    def _fake(batch, *_a, **_kw):
        return [{"id": b["id"], "html": by_id[b["id"]]} for b in batch]
    return _fake


def _run(xhtml: bytes):
    return asyncio.run(translate_chapter(xhtml_bytes=xhtml, **_KW))


def test_escalates_when_rescue_also_shrinks() -> None:
    """Main pass shrinks -> phase-2 rescue -> rescue ALSO shrinks -> block
    applied anyway, recorded in report.escalated, chapter not failed."""
    with patch("app.translator._translate_batch",
               side_effect=_batch_returning({0: "y" * 90})), \
         patch("app.translator._translate_single_block",
               return_value="z" * 90):
        xhtml_out, _summary, report = _run(_chapter(_SRC))
    assert report.escalated == [0]
    assert report.near_miss == []
    assert isinstance(xhtml_out, str) and "z" * 90 in xhtml_out


def test_no_escalation_when_rescue_recovers() -> None:
    """Main pass shrinks -> phase-2 rescue returns a full translation ->
    nothing escalated."""
    with patch("app.translator._translate_batch",
               side_effect=_batch_returning({0: "y" * 90})), \
         patch("app.translator._translate_single_block",
               return_value="z" * 300):
        _xhtml, _summary, report = _run(_chapter(_SRC))
    assert report.escalated == []


def test_near_miss_recorded_not_escalated() -> None:
    """A block at ratio 0.75 is over the omission threshold but inside the
    near-miss band: recorded in near_miss, applied normally, never rescued."""
    with patch("app.translator._translate_batch",
               side_effect=_batch_returning({0: "y" * 225})), \
         patch("app.translator._translate_single_block",
               return_value=None) as ms:
        _xhtml, _summary, report = _run(_chapter(_SRC))
    assert report.escalated == []
    assert len(report.near_miss) == 1
    blk, ratio = report.near_miss[0]
    assert blk == 0
    assert 0.60 <= ratio <= 0.85
    ms.assert_not_called()


def test_healthy_translation_empty_report() -> None:
    with patch("app.translator._translate_batch",
               side_effect=_batch_returning({0: "y" * 300})), \
         patch("app.translator._translate_single_block", return_value=None):
        _xhtml, _summary, report = _run(_chapter(_SRC))
    assert report.escalated == []
    assert report.near_miss == []


def test_short_block_exempt() -> None:
    """A source block under the 200-char minimum is never flagged, even if
    the translation is tiny."""
    with patch("app.translator._translate_batch",
               side_effect=_batch_returning({0: "y" * 5})), \
         patch("app.translator._translate_single_block", return_value=None):
        _xhtml, _summary, report = _run(_chapter("x" * 150))
    assert report.escalated == []
    assert report.near_miss == []
