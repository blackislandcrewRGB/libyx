"""A glossary must never reach a state no later run can complete.

The idempotency rule in `_run_glossary_as_phase` skips all LLM work when a valid
glossary is on disk. It had one carve-out — add voice to a glossary that lacks
it — written because a failed Pass 1b could otherwise freeze a book forever. The
moment voice-only runs became possible (session 211: Auto-glossary off + Voice &
style on) the same hazard opened in the other direction, and nothing covered it:
a glossary with a voice profile and no names satisfied `existing.get(
"voice_profile")` and was skipped, so Pass 1a could never run for that book
again.

The load-bearing test is `test_a_voice_only_glossary_is_not_a_dead_end`.

The second theme is the MARKER. "Has no names" is not the probe — a real Pass 1a
can legitimately return an empty list, and using emptiness would re-run and
re-bill the pass on every future job for such a book. The probe is provenance:
`extracted_by["names"]`, written by Pass 1a and by nothing else, present on all
67 glossaries in the reference library. Two paths could stamp it falsely — the
preview's fast_only block and `merge_glossaries` — and both are pinned below.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


class _Runner:
    def __init__(self): self.states = []

    async def set_state(self, job_id, **kw):
        assert kw.get("status") != "complete", "the phase wrote a terminal status"
        self.states.append(kw)


def _voice_only(**over):
    """What "Auto-glossary off + Voice & style on" writes."""
    g = {
        "names": [], "terms": [], "schema_version": "2.0",
        "voice_profile": {"tone": "wry", "register": "informal", "narrator_pov": "first",
                          "sentence_rhythm": "clipped"},
        "extracted_by": {"voice_profile": "m", "character_voices": "m",
                         "style_examples": "m", "cultural_notes": "m"},
    }
    g.update(over)
    return g


# ─── the dead end ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_voice_only_glossary_is_not_a_dead_end(monkeypatch, tmp_path):
    """A later run that asks for names must get them, not be skipped."""
    import cli.sidecar as S

    class _Paths:
        root = tmp_path
        source = tmp_path / "b.epub"
        glossary = tmp_path / "glossary.json"
        glossary_scope = tmp_path / "glossary_scope.json"

    _Paths.glossary.write_text(json.dumps(_voice_only()), encoding="utf-8")
    monkeypatch.setattr("app.storage.book_paths", lambda _id: _Paths)

    called = {}

    async def fake_names_upgrade(runner, **kw):
        called["names"] = True
        return True

    monkeypatch.setattr(S, "_upgrade_glossary_names", fake_names_upgrade)
    await S._run_glossary_as_phase(
        _Runner(), job_id="j", epub_id="e", target_language="Swedish",
        run_fast_pass=True, run_style_pass=False,
    )
    assert called.get("names"), \
        "the run asked for names, the glossary had none, and nothing ran"


@pytest.mark.asyncio
async def test_a_complete_glossary_is_still_skipped(monkeypatch, tmp_path):
    """The whole point of the rule: never re-bill a book that is already done."""
    import cli.sidecar as S

    class _Paths:
        root = tmp_path
        source = tmp_path / "b.epub"
        glossary = tmp_path / "glossary.json"
        glossary_scope = tmp_path / "glossary_scope.json"

    _Paths.glossary.write_text(json.dumps({
        "names": ["Ahab"], "terms": [], "schema_version": "2.0",
        "voice_profile": {"tone": "wry", "register": "informal", "narrator_pov": "first",
                          "sentence_rhythm": "clipped"},
        "extracted_by": {"names": "m", "voice_profile": "m"},
    }), encoding="utf-8")
    monkeypatch.setattr("app.storage.book_paths", lambda _id: _Paths)

    async def boom(*a, **k):
        raise AssertionError("should not run — the glossary is complete")

    monkeypatch.setattr(S, "_upgrade_glossary_names", boom)
    monkeypatch.setattr(S, "_upgrade_glossary_voice_style", boom)
    await S._run_glossary_as_phase(
        _Runner(), job_id="j", epub_id="e", target_language="Swedish",
        run_fast_pass=True, run_style_pass=True,
    )


@pytest.mark.asyncio
async def test_a_names_only_glossary_still_gets_its_voice(monkeypatch, tmp_path):
    """The original carve-out, which must survive the rewrite."""
    import cli.sidecar as S

    class _Paths:
        root = tmp_path
        source = tmp_path / "b.epub"
        glossary = tmp_path / "glossary.json"
        glossary_scope = tmp_path / "glossary_scope.json"

    _Paths.glossary.write_text(json.dumps({
        "names": ["Ahab"], "terms": [], "schema_version": "2.0",
        "extracted_by": {"names": "m"},
    }), encoding="utf-8")
    monkeypatch.setattr("app.storage.book_paths", lambda _id: _Paths)

    called = {}

    async def fake_voice(runner, **kw):
        called["voice"] = True
        return True

    monkeypatch.setattr(S, "_upgrade_glossary_voice_style", fake_voice)
    await S._run_glossary_as_phase(
        _Runner(), job_id="j", epub_id="e", target_language="Swedish",
        run_fast_pass=True, run_style_pass=True,
    )
    assert called.get("voice")


@pytest.mark.asyncio
async def test_the_voice_step_sees_the_names_the_step_before_added(
    monkeypatch, tmp_path,
):
    """Both halves missing. The voice merge writes onto a dict, so handing it
    the PRE-upgrade one would write the names straight back out."""
    import cli.sidecar as S

    class _Paths:
        root = tmp_path
        source = tmp_path / "b.epub"
        glossary = tmp_path / "glossary.json"
        glossary_scope = tmp_path / "glossary_scope.json"

    _Paths.glossary.write_text(json.dumps({
        "names": [], "terms": [], "schema_version": "2.0", "extracted_by": {},
    }), encoding="utf-8")
    monkeypatch.setattr("app.storage.book_paths", lambda _id: _Paths)

    async def fake_names(runner, *, paths, **kw):
        paths.glossary.write_text(json.dumps({
            "names": ["Ahab"], "terms": [], "schema_version": "2.0",
            "extracted_by": {"names": "m"},
        }), encoding="utf-8")
        return True

    seen = {}

    async def fake_voice(runner, *, existing, **kw):
        seen["names"] = list(existing.get("names") or [])
        return True

    monkeypatch.setattr(S, "_upgrade_glossary_names", fake_names)
    monkeypatch.setattr(S, "_upgrade_glossary_voice_style", fake_voice)
    await S._run_glossary_as_phase(
        _Runner(), job_id="j", epub_id="e", target_language="Swedish",
        run_fast_pass=True, run_style_pass=True,
    )
    assert seen["names"] == ["Ahab"], \
        "the voice step got the pre-upgrade glossary and would erase the names"


# ─── the marker ─────────────────────────────────────────────────────────────

def test_the_probe_is_provenance_not_emptiness():
    """An empty names list is a legitimate Pass 1a result. Using it as the probe
    would re-run and re-bill the pass on that book forever."""
    # Asserted on the decision itself rather than on the source text that used
    # to express it: the rule now has an owner (`glossary_work_owed`), and a
    # behavioural check fires on a semantic change instead of on a refactor.
    from app.glossary import glossary_work_owed

    # A real extraction that found no proper nouns: list empty, provenance
    # present. The emptiness probe would re-bill Pass 1a here on every run.
    barren = {"names": [], "extracted_by": {"names": "fast"}}
    assert glossary_work_owed(
        barren, run_fast_pass=True, run_style_pass=False)[0] is False, \
        "the idempotency rule probes the names LIST rather than its provenance"

    # And the mirror: a populated list with no provenance is still owed.
    handwritten = {"names": ["Anna"], "extracted_by": {}}
    assert glossary_work_owed(
        handwritten, run_fast_pass=True, run_style_pass=False)[0] is True


def test_a_voice_only_preview_does_not_claim_pass_1a_ran():
    """Two places stamp the provenance, and both would freeze the book again by
    telling every later run the extraction had already happened."""
    src = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    fn = src.split("async def _prepare_preview_glossary(", 1)[1] \
            .split("\nasync def ", 1)[0]
    # the fast_only write
    assert "if run_fast_pass else {}" in fn
    # and the merge, which stamps unconditionally inside merge_glossaries
    assert "if not run_fast_pass:" in fn.split("merged_dict =", 1)[1]
    assert 'pop(_f, None)' in fn


def test_merge_glossaries_really_does_stamp_it_unconditionally():
    """The premise of the strip above. If this ever changes, the strip becomes
    dead code rather than a silent bug — but it should be noticed either way."""
    from app.glossary import (FastGlossary, StyleAnalysis, VoiceProfile,
                              merge_glossaries)

    merged = merge_glossaries(
        FastGlossary(names=[], terms=[]),
        StyleAnalysis(voice_profile=VoiceProfile(
            tone="wry", register="informal", narrator_pov="first",
            sentence_rhythm="clipped")),
        "fast-m", "style-m")
    assert merged.extracted_by.get("names") == "fast-m"


# ─── the preview gate is gone ───────────────────────────────────────────────

def test_the_preview_no_longer_refuses_voice_without_a_glossary():
    src = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    assert "enable_voice_analysis requires enable_glossary" not in src
    # FOUR ways in now. Three are passes the user asked for, matching the full
    # run's gate in cli/sidecar.py (`auto_glossary or series_seed_epub_id or
    # deep_analysis`); the seed term arrived after a carry-over-only preview
    # skipped the phase entirely (session 216).
    #
    # The fourth is not a pass at all — it is a glossary already on disk. The
    # full run reads one whatever the toggles say, so without this term a book
    # with a glossary and two unticked boxes previewed WITHOUT it, and the
    # sample did not match the book it was previewing.
    gate = src[src.index("if (enable_glossary or enable_voice_analysis"):]
    gate = gate[:gate.index("):") + 2]
    for term in ("series_seed_epub_id", "paths.glossary.exists()"):
        assert term in gate, \
            f"the preview's glossary gate lost {term!r}: {gate!r}"


def test_the_preview_forwards_the_choice():
    src = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    call = src.split("glossary = await _prepare_preview_glossary(", 1)[1] \
              .split(")", 1)[0]
    assert "run_fast_pass=enable_glossary" in call
    assert "run_style_pass=enable_voice_analysis" in call


def test_the_preview_ui_no_longer_gates_the_voice_toggle_on_the_glossary():
    """The voice pass does not need Pass 1a (D-281, measured on 3/3 books), so
    nothing may disable this toggle because of the glossary.

    This used to assert `previewVoiceToggle.disabled` appeared NOWHERE, which
    said the right thing in the only way that was true at the time — there was
    then no other reason to lock it. There is one now, and it is the same reason
    the translate screen has always had: a series seed that carries a voice
    means the backend skips Pass 1b, so offering the pass is offering a control
    that changes nothing. So the rule is narrowed to what it always meant, and
    the legitimate reason is pinned rather than merely permitted.
    """
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    writes = re.findall(r"previewVoiceToggle\.disabled\s*=\s*([^;]+);", src)
    for expr in writes:
        assert "glossary" not in expr.lower(), \
            f"the preview voice toggle is gated on the glossary again: {expr!r}"
    assert len(writes) == 1, \
        f"expected exactly one owner of the preview voice lock, found {len(writes)}"
    assert "inherits" in writes[0], \
        "the lock no longer reads the series voice-inheritance answer"
    html = (REPO / "index.html").read_text(encoding="utf-8")
    assert '<input type="checkbox" id="preview-voice-toggle" />' in html


def test_both_preview_listeners_derive_the_same_review_predicate():
    """One surface honouring a choice and its sibling not is the shape D-272 was
    four bugs of.

    This test used to assert that the inline predicate `previewGlossaryToggle
    .checked || previewVoiceToggle.checked` appeared at least once, and that both
    listeners touched the toggle. It passed for months while the bug was live:
    it counted the sites that DERIVE the answer and never looked at the one that
    ACTS on it — the Run button, which required `glossary && review` and so ran a
    voice-only preview straight past its own promised pause. Same blind spot
    D-294 found on the translate screen, same test shape that missed it.

    Now the predicate has one owner and this asserts the consumers read it.
    """
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    for listener in ("previewGlossaryToggle.addEventListener",
                     "previewVoiceToggle.addEventListener"):
        body = src.split(listener, 1)[1].split("\n  });", 1)[0]
        assert "refreshPreviewReviewState()" in body, \
            f"{listener} does not maintain the review toggle"


def test_the_run_button_asks_the_same_question_the_checkbox_answered():
    """The assertion whose absence let the bug ship. The actor is not a deriving
    site, so no amount of counting listeners reaches it."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    body = src.split("runPreviewBtn.addEventListener", 1)[1].split("\n  });", 1)[0]
    assert "previewWillBuildGlossary()" in body, \
        "the Run button re-derives the review predicate instead of reading it"
    assert "previewGlossaryToggle.checked &&" not in body, \
        "the Run button still carries its own narrower copy of the predicate"


def test_nothing_rebuilds_the_preview_predicate_inline():
    """Mirrors test_review_before_translate_gate.py's rule for the translate
    screen: the shape itself is banned outside the owner, because a fourth copy
    is simply the next one to drift."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    copies = re.findall(
        r"previewGlossaryToggle\.checked\s*\|\|\s*previewVoiceToggle\.checked", src)
    assert not copies, (
        f"{len(copies)} inline copies of the preview review predicate — "
        "call previewWillBuildGlossary() instead")
    owner = src.split("function previewWillBuildGlossary(", 1)[1] \
               .split("\n}", 1)[0]
    for term in ("previewGlossaryToggle.checked", "selectedSeriesSeed()",
                 "previewVoiceToggle.checked"):
        assert term in owner, f"previewWillBuildGlossary no longer counts {term}"
