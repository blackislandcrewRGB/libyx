"""The glossary ranking must not block the sidecar's event loop.

`_ranked_glossary` scans the whole book once per glossary entry, so its cost is
the product of book size and glossary size — both of which grow in a long series
(docs/LONG_SERIES_SCALE_INVESTIGATION.md §5.1). Measured on *The Vigil*
(2.55 M chars): 21 s at 300 entries per section, 62 s at 1 000, 119 s at 2 000.

Called synchronously from the job body, that time was spent with the loop
blocked: no `cancel` answered, no state written, no phase shown. These tests pin
the two things `_ranked_glossary_async` adds — the loop keeps running, and the
stall is visible — plus the invariant that neither changed the ranking itself.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path

import pytest

from app.jobs import _ranked_glossary, _ranked_glossary_async
from app.storage import BookPaths

_REPO = Path(__file__).resolve().parents[1]


class _Runner:
    """Records set_state calls. Async, like the real JobRunner."""

    def __init__(self) -> None:
        self.states: list[dict] = []

    async def set_state(self, job_id: str, **fields) -> None:
        self.states.append({"job_id": job_id, **fields})


def _book(tmp_path, stored: dict) -> BookPaths:
    root = tmp_path / "book"
    root.mkdir()
    (root / "glossary.json").write_text(json.dumps(stored), encoding="utf-8")
    (root / "source.epub").write_bytes(b"not really an epub")
    return BookPaths(epub_id="b", root=root)


STORED = {"names": ["Corvian", "Witches' Keep", "Corpse Door"], "terms": []}
TEXT = ["Corvian walked. Corvian slept. Corvian woke."]


@pytest.mark.asyncio
async def test_the_loop_keeps_running_while_the_ranking_scans(tmp_path, monkeypatch):
    """The property the whole change exists for.

    A ticker coroutine counts how many times it gets scheduled while a
    deliberately slow ranking runs. Blocking the loop gives 0 or 1 tick; running
    off-thread lets it advance. Asserting a *floor* rather than an exact count
    keeps this from being timing-flaky on a loaded machine — the failing case
    (blocked) cannot reach it at all.
    """
    def slow(_book):
        time.sleep(0.5)                    # stands in for the scan, not the parse
        return TEXT

    monkeypatch.setattr("app.jobs.extract_book_chapters", slow)

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    beat = asyncio.create_task(ticker())
    try:
        out = await _ranked_glossary_async(
            _Runner(), "job-1", _book(tmp_path, STORED), STORED, "Russian")
    finally:
        beat.cancel()

    assert ticks >= 10, (
        f"the event loop only advanced {ticks} tick(s) during a 0.5 s ranking — "
        "it is being run on the loop, not in a thread"
    )
    assert out["names"] == ["Corvian"]


@pytest.mark.asyncio
async def test_it_ranks_exactly_as_the_synchronous_function_does(tmp_path, monkeypatch):
    """The wrapper adds a thread and a label, and must change nothing else —
    including leaving glossary.json alone, which is what keeps a series seed
    alive for the next volume."""
    monkeypatch.setattr("app.jobs.extract_book_chapters", lambda _b: TEXT)

    paths = _book(tmp_path, STORED)
    direct = _ranked_glossary(paths, STORED, "Russian")
    through_wrapper = await _ranked_glossary_async(
        _Runner(), "job-1", paths, STORED, "Russian")

    assert through_wrapper == direct
    assert json.loads(paths.glossary.read_text(encoding="utf-8")) == STORED


@pytest.mark.asyncio
async def test_the_phase_is_emitted_while_there_is_something_to_rank(tmp_path, monkeypatch):
    monkeypatch.setattr("app.jobs.extract_book_chapters", lambda _b: TEXT)
    runner = _Runner()

    await _ranked_glossary_async(
        runner, "job-1", _book(tmp_path, STORED), STORED, "Russian")

    assert [s["phase"] for s in runner.states] == ["ranking_glossary"]
    # An English fallback travels with the phase for a frontend that predates
    # the PHASE_LABELS entry (resolvePhaseLabel prefers the localized map).
    assert runner.states[0]["phase_label"]


@pytest.mark.asyncio
async def test_no_phase_when_there_is_no_glossary(tmp_path, monkeypatch):
    """With nothing to rank the scan returns immediately, and a phase that
    appears and vanishes in the same tick is worse than none."""
    monkeypatch.setattr("app.jobs.extract_book_chapters", lambda _b: TEXT)
    runner = _Runner()

    paths = _book(tmp_path, STORED)
    for empty in (None, {}):
        assert await _ranked_glossary_async(
            runner, "job-1", paths, empty, "Russian") == empty

    assert runner.states == []


@pytest.mark.asyncio
async def test_a_failed_phase_write_never_fails_the_run(tmp_path, monkeypatch):
    """The ranking is on the paid path; a progress label is not worth losing it."""
    monkeypatch.setattr("app.jobs.extract_book_chapters", lambda _b: TEXT)

    class _Broken(_Runner):
        async def set_state(self, job_id: str, **fields) -> None:
            raise RuntimeError("state db is gone")

    out = await _ranked_glossary_async(
        _Broken(), "job-1", _book(tmp_path, STORED), STORED, "Russian")

    assert out["names"] == ["Corvian"]


def test_the_phase_reaches_a_localized_label():
    """The frontend half of the chain, pinned as text because it cannot be clicked.

    `npm run tauri dev` has no sidecar (D-185), so a preview can never exercise a
    phase the sidecar emits — and a listener the preview cannot reach is exactly
    how this repo has shipped dead controls before (D-264). Three files have to
    agree or the user sees a raw phase name mid-run:

        jobs.py  phase="ranking_glossary"
        main.ts  PHASE_LABELS[ranking_glossary] -> t("phase.rankingGlossary")
        en.json  "phase.rankingGlossary"

    Only en.json is checked. The other 41 locales are filled by the release-time
    sweep and fall back to English until then (`fallbackLng: "en"`).
    """
    jobs = (_REPO / "app" / "jobs.py").read_text(encoding="utf-8")
    main_ts = (_REPO / "src" / "main.ts").read_text(encoding="utf-8")
    en = json.loads((_REPO / "src" / "i18n" / "locales" / "en.json")
                    .read_text(encoding="utf-8"))

    assert 'phase="ranking_glossary"' in jobs

    entry = re.search(r"^\s*ranking_glossary:\s*t\(\"([^\"]+)\"\)", main_ts, re.M)
    assert entry, "PHASE_LABELS has no ranking_glossary entry"
    assert entry.group(1) in en, f"{entry.group(1)} missing from en.json"
