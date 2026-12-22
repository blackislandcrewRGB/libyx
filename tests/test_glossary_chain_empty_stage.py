"""A chain stage with nothing to send is skipped, not failed.

A user queued a very short single-chapter EPUB and the job died with
"Nothing for the candidate pass to classify in this book." The candidate pass
is a free generator in front of a paid classifier, and on a book with fewer
than ten candidate phrases it has nothing to ask. In realtime
`classify_candidates` returns 0 and the run carries on. As a chain stage the
same book raised `GlossaryBatchUnavailable`, and the collector reads that as
"the chain cannot continue" and fails the row — so Batch speed could not build
a glossary for a book that Realtime handled without comment.

Three stages can be empty this way: candidates (too few phrases), topups (every
entry already carries a target form) and terms (no prose to slice). They now
raise `GlossaryStageEmpty`, a subclass — so the chain-START gate still reads it
as "not batchable" and falls back to realtime, which is right when the FIRST
stage is the empty one.
"""

from __future__ import annotations

import asyncio


import pytest

import app.glossary_batch as gb
from app.storage import BookPaths

_MODEL = "claude-haiku-4-5-20251001"


class _Fetched:
    def __init__(self, payloads=None):
        self.payload_by_custom_id = payloads or {}
        self.failed_custom_ids = []
        self.truncated_custom_ids = []
        self.refused_custom_ids = []
        self.usage_records = []

    @property
    def ok_count(self):
        return len(self.payload_by_custom_id)


@pytest.fixture
def book(tmp_path, monkeypatch):
    root = tmp_path / "bookdir"
    root.mkdir()
    paths = BookPaths(epub_id="abc123def456", root=root)
    monkeypatch.setattr("app.storage.book_paths", lambda _eid: paths)
    return paths


def _collect_after_pass1a(make_runner, monkeypatch, paths, *, empty_stages):
    """Collect the pass1a stage of a four-stage chain and report what the
    collector then submitted. `empty_stages` raise GlossaryStageEmpty."""
    submitted: list[str] = []

    async def fake_submit(_runner, *, epub_id, meta, stage):
        if stage in empty_stages:
            raise gb.GlossaryStageEmpty(f"nothing to send for {stage}")
        submitted.append(stage)
        return "mb_next"

    monkeypatch.setattr(gb, "_submit_stage", fake_submit)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    monkeypatch.setattr("app.storage.existing_valid_glossary", lambda _p: None)
    monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                        lambda *a, **k: _Fetched({"pass1a": {"names": ["Ulver"]}}))

    runner = make_runner()
    state: dict = {}

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            paths.epub_id, job_id="j", status="ready_to_collect",
            stage="pass1a",
            stage_plan=["pass1a", "candidates", "terms", "pass1b"],
            provider="anthropic", model=_MODEL, fast_model=_MODEL,
            style_model=_MODEL, provider_batch_id="mb_1",
            target_language="Swedish", submitted_at=1000.0)
        result = await gb.collect_glossary_batch(runner, paths.epub_id)
        state["result"] = result
        state["job"] = await runner.get_state("j")
        await runner.stop()

    asyncio.run(go())
    return submitted, state


def test_an_empty_stage_is_skipped_and_the_chain_goes_on(make_runner, monkeypatch, book):
    """The reported case: the candidate pass has nothing to classify."""
    submitted, state = _collect_after_pass1a(
        make_runner, monkeypatch, book, empty_stages={"candidates"})
    assert submitted == ["terms"], submitted
    assert state["job"]["status"] != "failed", state["job"].get("error")


def test_every_remaining_stage_empty_ends_the_chain_as_done(make_runner, monkeypatch, book):
    """A short book can have nothing left for any later stage. What pass1a
    wrote is a glossary, and the job is finished rather than failed."""
    submitted, state = _collect_after_pass1a(
        make_runner, monkeypatch, book,
        empty_stages={"candidates", "terms", "pass1b"})
    assert submitted == []
    assert state["job"]["status"] == "complete", state["job"].get("error")


def test_a_stage_that_really_cannot_be_batched_still_fails(make_runner, monkeypatch, book):
    """The distinction the subclass exists for: a missing key is not an empty
    stage, and the chain must stop rather than quietly drop paid passes."""
    async def fake_submit(_runner, *, epub_id, meta, stage):
        raise gb.GlossaryBatchUnavailable("No anthropic API key — add one in Settings.")

    monkeypatch.setattr(gb, "_submit_stage", fake_submit)
    monkeypatch.setattr(gb, "get_api_key", lambda _p: "k")
    monkeypatch.setattr("app.storage.existing_valid_glossary", lambda _p: None)
    monkeypatch.setattr("app.batch_schema.fetch_schema_batch",
                        lambda *a, **k: _Fetched({"pass1a": {"names": ["Ulver"]}}))
    runner = make_runner()
    state: dict = {}

    async def go():
        await runner.start()
        await runner.set_state("j", status="running")
        await runner.set_glossary_batch_state(
            book.epub_id, job_id="j", status="ready_to_collect", stage="pass1a",
            stage_plan=["pass1a", "candidates"], provider="anthropic",
            model=_MODEL, fast_model=_MODEL, style_model=_MODEL,
            provider_batch_id="mb_1", target_language="Swedish",
            submitted_at=1000.0)
        await gb.collect_glossary_batch(runner, book.epub_id)
        state["job"] = await runner.get_state("j")
        await runner.stop()

    asyncio.run(go())
    assert state["job"]["status"] == "failed"


def test_the_empty_stage_type_is_a_subclass_so_chain_start_still_falls_back():
    """`submit_glossary_chain`'s caller catches GlossaryBatchUnavailable and
    runs the glossary in realtime. An empty FIRST stage must keep landing
    there — the book still needs a glossary, it just cannot be queued."""
    assert issubclass(gb.GlossaryStageEmpty, gb.GlossaryBatchUnavailable)


def test_the_three_empty_conditions_raise_the_skippable_type():
    """Read from the source, because each of these is a `raise` in a builder
    that only a live provider would otherwise reach."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent
           / "app/glossary_batch.py").read_text(encoding="utf-8")
    for message in ("Nothing for the candidate pass to classify in this book.",
                    "Nothing left without a target form in this book's glossary.",
                    "No readable prose in this book."):
        # rindex: the class docstring quotes the candidate message too.
        i = src.rindex(message)
        raiser = src.rindex("raise ", 0, i)
        assert src[raiser:i].startswith("raise GlossaryStageEmpty"), \
            f"{message!r} still fails the whole chain"
