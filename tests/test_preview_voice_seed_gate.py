"""The preview must skip Pass 1b for a seed that already carries a voice.

D-293 gave the FULL run this rule: a series volume inherits the earlier book's
voice, so Pass 1b does not run — but only when the seed actually has one to hand
down (`seed_carries_voice`). The preview chain never got it, and the preview is
not a cheaper copy of the full run here: it merges the seed exactly the same way
(`_apply_seed` → `apply_series_seed` → `merge_series_glossary`), and that merge
gives the SEED every collision. So the pass was billed and its result was then
overwritten by the profile it had just been paid to duplicate.

The asymmetry that made it a bug rather than a choice: the same configuration
with "Review glossary before translating" ticked routes through `start_glossary`
→ `_run_glossary_as_phase`, which HAS the gate. Ticking the pause made the run
free; leaving it unticked cost the expensive half of the glossary bill
(median $0.082/book, D-234, against Pass 1a's ~$0.06).

Two tests, and the first is the load-bearing one: it proves the waste is real,
so nobody removes the gate later on the theory that it only saves a redundant
write.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

REPO = Path(__file__).resolve().parent.parent
JOBS_PY = REPO / "app" / "jobs.py"


VOLUME_ONE = {
    "names": ["Corvian"],
    "terms": [{"term": "atramen", "description": "a colour"}],
    "voice_profile": {"tone": "elegiac", "language_register": "high",
                      "narrator_pov": "first", "sentence_rhythm": "long"},
    "schema_version": "2.0",
}


class _StubRunner:
    async def set_state(self, *_a, **_kw) -> None:
        return None


@pytest.fixture
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("app.storage.WORK_DIR", tmp_path)
    return tmp_path


def _book(epub_id: str, *, glossary=None, meta=None):
    from app.storage import book_paths, save_meta

    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    save_meta(paths, {"epub_id": epub_id, "filename": f"{epub_id}.epub",
                      **(meta or {})})
    if glossary is not None:
        paths.glossary.write_text(json.dumps(glossary, ensure_ascii=False),
                                  encoding="utf-8")
    return paths


def test_a_pass_1b_run_on_a_voice_carrying_seed_is_thrown_away(work_dir):
    """Why the gate exists, demonstrated rather than asserted.

    Run the preview glossary WITH the style pass on and a seed that has a voice.
    The pass returns a profile ("clipped"); the merge keeps the seed's
    ("elegiac"). Every token spent on Pass 1b bought a value that was then
    discarded — which is what the gate in `preview_chapter_job` now prevents by
    not making the call at all.
    """
    from app import jobs
    from app.glossary import FastGlossary, StyleAnalysis

    _book("vol1", glossary=VOLUME_ONE, meta={"target_language": "Swedish"})
    vol2 = _book("vol2")

    fresh = FastGlossary(names=["Baldanders"], terms=[])
    style = StyleAnalysis.model_validate({
        "voice_profile": {"tone": "clipped", "language_register": "low",
                          "narrator_pov": "third", "sentence_rhythm": "short"},
        "character_voices": [], "style_examples": [], "cultural_notes": [],
    })
    style_call = AsyncMock(return_value=(style, None))

    with patch("app.epub.extract_book_chapters", return_value=["Some prose."]), \
         patch("app.glossary.build_glossary_fast",
               new=AsyncMock(return_value=fresh)), \
         patch("app.glossary.build_style_analysis_realtime", new=style_call):
        result = asyncio.run(jobs._prepare_preview_glossary(
            runner=_StubRunner(), job_id="preview-job", paths=vol2,
            target_language="Swedish", fast_model="m", style_model="m",
            run_style_pass=True, series_seed_epub_id="vol1",
        ))

    assert style_call.await_count == 1, "the arrangement under test did not run"
    assert result["voice_profile"]["tone"] == "elegiac", (
        "the seed no longer wins the voice — if merge_series_glossary changed, "
        "the gate this file guards may no longer be free of cost"
    )
    on_disk = json.loads(vol2.glossary.read_text(encoding="utf-8"))
    assert on_disk["voice_profile"]["tone"] == "elegiac"


def test_a_seedless_preview_keeps_the_profile_it_paid_for(work_dir):
    """The control. Without a seed there is nothing to inherit, so the paid pass
    is exactly what lands — the gate must not reach this case."""
    from app import jobs
    from app.glossary import FastGlossary, StyleAnalysis

    vol2 = _book("vol2")
    fresh = FastGlossary(names=["Baldanders"], terms=[])
    style = StyleAnalysis.model_validate({
        "voice_profile": {"tone": "clipped", "language_register": "low",
                          "narrator_pov": "third", "sentence_rhythm": "short"},
        "character_voices": [], "style_examples": [], "cultural_notes": [],
    })

    with patch("app.epub.extract_book_chapters", return_value=["Some prose."]), \
         patch("app.glossary.build_glossary_fast",
               new=AsyncMock(return_value=fresh)), \
         patch("app.glossary.build_style_analysis_realtime",
               new=AsyncMock(return_value=(style, None))):
        result = asyncio.run(jobs._prepare_preview_glossary(
            runner=_StubRunner(), job_id="preview-job", paths=vol2,
            target_language="Swedish", fast_model="m", style_model="m",
            run_style_pass=True, series_seed_epub_id=None,
        ))

    assert result["voice_profile"]["tone"] == "clipped"


def test_the_preview_job_switches_the_pass_off_before_anything_reads_the_flag():
    """The gate itself, and its placement.

    Assigned once at the top of `preview_chapter_job` rather than at the
    `run_style_pass=` call site, because four other things read
    `enable_voice_analysis`: the custom-endpoint pre-flight (probing a style
    model this run will not call is how a preview fails over a model it never
    uses), the glossary-phase gate, the mode label, and the colophon's list of
    active toggles.
    """
    src = JOBS_PY.read_text(encoding="utf-8")
    body = src.split("async def preview_chapter_job(", 1)[1] \
              .split("\nasync def ", 1)[0]

    m = re.search(r"if series_seed_epub_id and enable_voice_analysis and "
                  r"seed_carries_voice\(", body)
    assert m, "the preview no longer skips Pass 1b for a voice-carrying seed"
    assert "enable_voice_analysis = False" in body, \
        "the gate does not actually switch the flag off"

    gate_at = m.start()
    for consumer, what in (
        ("assert_models_live", "the custom-endpoint pre-flight"),
        ("run_style_pass=enable_voice_analysis", "the glossary phase"),
        ('active_toggles.append("voice analysis")', "the colophon's toggle list"),
    ):
        at = body.find(consumer)
        assert at != -1, f"{what} is gone — re-check this test"
        assert gate_at < at, f"{what} reads the flag before the gate sets it"


def test_the_frontend_does_not_offer_a_pass_the_backend_will_skip():
    """The other half. A backend-only fix leaves a dead control, which is what
    D-201 rule 1 forbids — and the preview screen shares the translate screen's
    seed, so the user picks it somewhere this screen has no listener for."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    body = ts.split("function setPreviewVoiceInheritanceUi(", 1)[1] \
              .split("\n}", 1)[0]
    assert "seriesInheritsVoice()" in body, \
        "the preview lock re-derives the inheritance test instead of reading it"
    assert "previewVoiceToggle.disabled = inherits" in body
    assert "previewVoiceInheritedNote.hidden" in body, \
        "nothing tells the user why the toggle is locked"

    # Reached from the one hook that fires on both toggles AND on screen entry —
    # the seed is chosen on the translate screen, so entering this one is the
    # only moment that term can have changed with no listener here firing.
    hook = ts.split("function refreshPreviewReviewState(", 1)[1].split("\n}", 1)[0]
    assert "setPreviewVoiceInheritanceUi()" in hook, \
        "the preview lock is never re-derived"

    html = (REPO / "index.html").read_text(encoding="utf-8")
    assert 'id="preview-voice-inherited-note"' in html
    # Deliberately the translate card's key: one sentence, one translation, and
    # the 41 catalogues already carry it (no i18n sweep outside a release).
    assert html.count('data-i18n="glossary.series.voiceInherited"') == 2, \
        "the preview note does not reuse the translate card's string"
