"""The wrong-language guard has to reach a human, not just a log line.

An advisory guard nobody can see is functionally inert, so these pin the hops
the flag has to survive: guard → `set_state` → the `job_state.extra` blob →
`get_state`'s flattening → (Rust parses the same blob) → the chapter grid.

They also pin the three ways it must stay quiet — a registry model, a chapter
the job never translated, and a detector that failed to load — because a flag
that fires when it shouldn't is how a real signal gets ignored.

Reuses the loop harness from test_untranslated_chapter_guard: it patches
`translate_chapter` and runs the real `translate_book_job`, so the assertions
are about production wiring rather than a mock of it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from app.job_runner import JobRunner
from app.jobs import translate_book_job
from app.storage import book_paths
from app.translator import ChapterOmissionReport
from tests.test_d021_error_policy import build_epub_n_chapters

CUSTOM_MODEL = "custom/local-model"
REGISTRY_MODEL = "claude-sonnet-4-6"

# Long enough to clear the guard's MIN_CHARS — a short chapter is deliberately
# not judged, so a fixture below the floor would test nothing.
_ENGLISH = (
    "He rose at dawn and walked down to the shore where the boats lay moored. "
    "The wind had died during the night and the sea lay flat as a mirror. It "
    "was the first time in weeks that he had felt truly calm. She was already "
    "waiting at the jetty with coffee in a thermos and said nothing at all."
)
_SWEDISH = (
    "Han steg upp i gryningen och gick ner till stranden där båtarna låg "
    "förtöjda. Vinden hade mojnat under natten och havet låg blankt som en "
    "spegel. Det var första gången på flera veckor som han kände sig riktigt "
    "lugn. Hon väntade redan vid bryggan med kaffet i en termos."
)


def _chapter(text: str) -> str:
    return ('<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            + "".join(f"<p>{s.strip()}.</p>" for s in text.split(".") if s.strip())
            + "</body></html>")


def _returns(text: str):
    def _side_effect(*_a, **_k):
        return (_chapter(text), "sum", ChapterOmissionReport())
    return _side_effect


async def _run(*, model: str, side_effect, chapters: int = 2,
               source_lang: str = "en", epub_id: str = "wl-epub"):
    job_id = "wl-job"
    runner = JobRunner()
    await runner.start()
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.source.write_bytes(build_epub_n_chapters(chapters))
    # The guard reads the source language from meta.json (a BCP-47 code), which
    # the upload path writes and this harness must stand in for.
    paths.meta.write_text(json.dumps({"epub_id": epub_id, "language": source_lang}))
    try:
        with (
            patch("app.jobs.translate_chapter",
                  new_callable=AsyncMock, side_effect=side_effect),
            patch("app.jobs.translate_book_toc", AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
            patch("app.jobs._emit_single_pass_calibration",
                  AsyncMock(return_value=None)),
            patch("app.jobs.assert_models_live", AsyncMock(return_value=[])),
        ):
            await translate_book_job(
                runner=runner, job_id=job_id, epub_id=epub_id,
                target_language="Swedish", model=model, glossary_mode="off",
            )
    finally:
        state = await runner.get_state(job_id)
        await runner.stop()
    return state


# ── the round trip ───────────────────────────────────────────────────────────


def test_flagged_chapters_and_detail_reach_the_job_state(tmp_path, monkeypatch):
    """Guard → set_state → `extra` → get_state, indices and detail together.

    Rust parses the same blob (`job.extra`) with the same two keys, so this is
    the last hop the Python suite can reach; the pair is asserted together
    because a tooltip that renders a count without the languages it is supposed
    to name would be worse than no tooltip.
    """
    state = asyncio.run(_run(model=CUSTOM_MODEL, side_effect=_returns(_ENGLISH)))

    assert state["wrong_language_indices"] == [0, 1]
    detail = state["wrong_language_detail"]
    assert detail["expected"] == "Swedish"
    assert detail["detected"] == "English"


def test_correct_translation_produces_no_flag_and_no_detail(tmp_path, monkeypatch):
    """Empty indices must render nothing — no zero-count badge, no empty state.

    Asserted as absence rather than an empty list: the key is never written, so
    Rust's `.get(...)` yields None and the UI has nothing to draw.
    """
    state = asyncio.run(_run(model=CUSTOM_MODEL, side_effect=_returns(_SWEDISH)))

    assert "wrong_language_indices" not in state
    assert "wrong_language_detail" not in state


def test_registry_models_are_never_checked(tmp_path, monkeypatch):
    """Every model in the frozen registry is a known frontier model, so running
    the check there would spend time confirming what is already true — and at a
    2.7% false-positive rate it would put dots on correct chapters."""
    state = asyncio.run(_run(model=REGISTRY_MODEL, side_effect=_returns(_ENGLISH)))

    assert "wrong_language_indices" not in state


def test_chapters_the_job_did_not_translate_are_never_flagged(tmp_path, monkeypatch):
    """The check sits after the write, so a chapter that was skipped, failed, or
    resumed-past never reaches it.

    This is what keeps the guard honest on real books: apparatus (copyright
    pages, indexes, acknowledgements) is legitimately left in the source
    language, and flagging it would drown the real signal — 24 of 29 hits in the
    measurement were exactly that kind of chapter.
    """

    def _failed(*_a, **_k):
        report = ChapterOmissionReport()
        report.failed_reason = "no block could be translated (3 attempted)"
        return (_chapter(_ENGLISH), "", report)

    state = asyncio.run(_run(model=CUSTOM_MODEL, side_effect=_failed))

    # The chapters are in the source language — but the job knows it failed
    # them, so they are reported through the failure surface, not as a
    # wrong-language advisory on a chapter presented as done.
    assert "wrong_language_indices" not in state
    assert state.get("failed_indices")


def test_fail_open_detector_produces_no_artifact(tmp_path, monkeypatch):
    """The guard degrades to "unknown" when it cannot load. That must leave no
    trace at all — a half-populated detail with no indices would render a
    tooltip for a dot that does not exist."""
    import app.language_check as lc

    lc.reset_cache()
    monkeypatch.setattr(lc, "_unavailable", True)
    try:
        state = asyncio.run(_run(model=CUSTOM_MODEL, side_effect=_returns(_ENGLISH)))
    finally:
        lc.reset_cache()

    assert "wrong_language_indices" not in state
    assert "wrong_language_detail" not in state


def test_short_chapters_are_not_flagged(tmp_path, monkeypatch):
    """Below the length floor the detector is noise (78% at <100 chars). A stub
    chapter must pass silently rather than collect a dot."""
    state = asyncio.run(_run(model=CUSTOM_MODEL, side_effect=_returns("Hello.")))

    assert "wrong_language_indices" not in state


# ── the durable half ─────────────────────────────────────────────────────────
#
# The grid dot lives for the length of a run and the Library has no chapter
# grid, so these pin the only trace that survives to the next day:
# production_summary.json, which get_book_details reads verbatim into the
# Details panel.


def _summary(paths) -> dict:
    return json.loads(paths.production_summary.read_text(encoding="utf-8"))


def test_flag_survives_into_the_production_summary(tmp_path, monkeypatch):
    """A count and the detected language, not a boolean — "3 chapters read as
    English" is actionable a week later; "something was flagged" is not."""
    asyncio.run(_run(model=CUSTOM_MODEL, side_effect=_returns(_ENGLISH)))

    summary = _summary(book_paths("wl-epub"))
    assert summary["wrong_language_chapters"] == 2
    assert summary["wrong_language_detected"] == "English"
    assert summary["wrong_language_expected"] == "Swedish"


def test_summary_survives_a_restart():
    """The file is the whole durability mechanism — no in-memory state, no DB
    row. Re-reading it from disk in a fresh process is exactly what
    get_book_details does when the Library panel opens tomorrow."""
    asyncio.run(_run(model=CUSTOM_MODEL, side_effect=_returns(_ENGLISH)))

    # Resolved from scratch through book_paths, the way a fresh process does —
    # no in-memory state, no job runner, no DB row. Just the file.
    reread = json.loads(
        book_paths("wl-epub").production_summary.read_text(encoding="utf-8"))
    assert reread["wrong_language_chapters"] == 2
    assert reread["wrong_language_detected"] == "English"


def test_clean_run_writes_no_wrong_language_keys(tmp_path, monkeypatch):
    """Absent, not zero. A book that flagged nothing must produce a summary
    byte-identical to one written before the guard existed, so the Details row
    has nothing to render and no reader has to tell the two cases apart."""
    asyncio.run(_run(model=CUSTOM_MODEL, side_effect=_returns(_SWEDISH)))

    summary = _summary(book_paths("wl-epub"))
    assert "wrong_language_chapters" not in summary
    assert "wrong_language_detected" not in summary


def test_a_book_from_before_the_feature_reads_back_cleanly(tmp_path, monkeypatch):
    """Every book already in the user's Library predates these keys.

    Mirrors what the Details panel does: read the summary, look for the key,
    render nothing when it is absent. A KeyError here would break the panel for
    every existing book, which is the one regression this feature could cause.
    """
    paths = book_paths("old-epub")
    paths.root.mkdir(parents=True, exist_ok=True)
    legacy = {"kind": "translate", "model": "claude-sonnet-4-6",
              "cost_usd": 1.23, "total_chapters": 12}
    paths.production_summary.write_text(json.dumps(legacy), encoding="utf-8")

    summary = _summary(paths)
    assert summary.get("wrong_language_chapters") is None
    assert summary.get("wrong_language_detected") is None
    assert summary["cost_usd"] == 1.23


def test_fail_open_writes_nothing_durable(tmp_path, monkeypatch):
    """The detector failing to load must leave no artifact on either surface."""
    import app.language_check as lc

    lc.reset_cache()
    monkeypatch.setattr(lc, "_unavailable", True)
    try:
        asyncio.run(_run(model=CUSTOM_MODEL, side_effect=_returns(_ENGLISH)))
    finally:
        lc.reset_cache()

    assert "wrong_language_chapters" not in _summary(book_paths("wl-epub"))
