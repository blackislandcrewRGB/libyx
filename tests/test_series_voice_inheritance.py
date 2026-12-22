"""A series run skips Pass 1b to inherit the voice — but only if there is one.

A book is offered as a seed when it has names OR terms OR voice
(`db::list_series_seeds`), so a terminology-only glossary is a legal seed. The
skip was unconditional, which turned that case into: the Voice & style toggle
locks itself, the card says "Inherited from the earlier book", and the volume
ends up with no voice analysis at all. MEASURED on the 68 seedable books in the
reference library: 5 have nothing to inherit, one of them a 208-name /
534-term glossary — the obvious first volume of a saga.

Three things pinned here:

1. The predicate, and that it matches the Rust one the picker row already reads.
   Two definitions of "has a voice" that nothing compares is the D-240 shape.
2. The phase gates the skip on it, and the frontend gates its lock on the same
   flag — one surface updated and its sibling forgotten is the D-272 shape, and
   this change touches exactly such a pair.
3. Pass 1b, now that it can run on a series volume, does not overwrite the
   carry-over. `merge_glossaries` builds from this volume's Pass 1a object, not
   from the file on disk.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.jobs import seed_carries_voice
from app.storage import book_paths, save_meta

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("app.storage.WORK_DIR", tmp_path)
    return tmp_path


def _seed(epub_id: str, glossary: dict):
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    save_meta(paths, {"epub_id": epub_id, "filename": f"{epub_id}.epub"})
    paths.glossary.write_text(json.dumps(glossary, ensure_ascii=False),
                              encoding="utf-8")
    return paths


_TERMS_ONLY = {
    "names": ["Corvian"],
    "terms": [{"term": "atramen", "description": "a colour"}],
    "schema_version": "2.0",
}


# ── 1. The predicate ────────────────────────────────────────────────────────

def test_a_terminology_only_seed_has_no_voice_to_hand_down(work_dir):
    _seed("vol1", _TERMS_ONLY)
    assert seed_carries_voice("vol1") is False


@pytest.mark.parametrize("extra", [
    {"voice_profile": {"tone": "elegiac", "register": "high",
                       "narrator_pov": "first", "sentence_rhythm": "long"}},
    {"character_voices": [{"name": "Corvian", "speech_traits": "formal",
                           "register": "high"}]},
    {"style_examples": [{"source_passage": "The bell had not yet rung…",
                         "why_notable": "the recurring cadence"}]},
])
def test_any_of_the_three_voice_fields_counts(work_dir, extra):
    """All three, not just voice_profile: a Pass 1b that produced character
    voices but no profile still gives the next volume something to inherit, and
    the picker row promises exactly this set."""
    _seed("vol1", {**_TERMS_ONLY, **extra})
    assert seed_carries_voice("vol1") is True


def test_empty_voice_sections_do_not_count(work_dir):
    """Present-but-empty is what a fast-only glossary written by an older build
    looks like. Truthiness, not key presence — inheriting `[]` would skip the
    pass in order to hand down nothing, the exact bug this guards.

    (A literal `voice_profile: {}` cannot occur here: the schema requires the
    profile's fields once the key is present, so such a file is not a valid
    glossary and `resolve_series_seed` refuses the whole run before any of this
    matters.)"""
    _seed("vol1", {**_TERMS_ONLY, "character_voices": [], "style_examples": []})
    assert seed_carries_voice("vol1") is False


def test_a_missing_seed_keeps_the_pass_switched_off(work_dir):
    """Fail towards today's behaviour. The run is about to be stopped by
    `resolve_series_seed` anyway, and billing for a pass on the strength of a
    file we could not read is the worse way to be wrong."""
    assert seed_carries_voice("never-existed") is True


def test_the_python_and_rust_definitions_use_the_same_three_fields():
    """`db::list_series_seeds` computes `voice_style` for the picker row and
    `seed_carries_voice` computes the same thing for the run. Hand-mirrored
    across the language boundary — pinned so they cannot drift the way the
    target-language list did in three places (D-240)."""
    rust = (REPO / "src-tauri/src/db.rs").read_text(encoding="utf-8")
    block = rust.split("let voice_style = glossary", 1)[1].split(";", 1)[0]
    for field in ("voice_profile", "character_voices", "style_examples"):
        assert field in block, f"Rust voice_style no longer reads {field}"

    py = (REPO / "app/jobs.py").read_text(encoding="utf-8")
    body = py.split("def seed_carries_voice(", 1)[1].split("\ndef ", 1)[0]
    for field in ("voice_profile", "character_voices", "style_examples"):
        assert field in body, f"seed_carries_voice no longer reads {field}"


# ── 2. Both surfaces gate on it ─────────────────────────────────────────────

def _glossary_phase_source() -> str:
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    return src.split("async def _run_glossary_as_phase", 1)[1].split("\nasync def ", 1)[0]


def test_the_phase_only_forces_the_pass_off_for_a_seed_that_has_a_voice():
    phase = _glossary_phase_source()
    m = re.search(r"if series_seed_epub_id[^\n]*:\n\s+run_style_pass = False", phase)
    assert m, "the run_style_pass force is gone or reshaped — re-check this test"
    assert "seed_carries_voice(series_seed_epub_id)" in m.group(0), \
        "the style pass is switched off for seeds that have no voice to inherit"


def test_the_frontend_locks_voice_and_style_on_the_same_flag():
    """`setSeriesInheritanceUi` dims and disables the Voice & style card. Gated
    on a seed being SELECTED, it locked away a pass that was going to run.

    Reads through `seriesInheritsVoice()` since that became the shared owner of
    the question — so the `voice_style` assertion moved to the helper. It is
    checked there rather than here on purpose: this function's body still
    CONTAINS the string "voice_style" in a comment, so asserting on it here
    would go green on prose after the logic had left.
    """
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    body = ts.split("function setSeriesInheritanceUi(", 1)[1].split("\nfunction ", 1)[0]
    assert "seriesInheritsVoice()" in body, \
        "the lock no longer reads the shared voice-inheritance answer"
    assert "deepAnalysisToggle.disabled = inheritsVoice" in body, \
        "the toggle is disabled on seed-selected rather than on voice-inherited"
    assert "seriesVoiceMissingNote.hidden" in body, \
        "nothing tells the user why the pass is still live"


def test_one_owner_answers_whether_the_seed_hands_down_a_voice():
    """Four surfaces ask it: the translate lock, the preview lock, and both cost
    estimates. Three of them used to answer it inline, each differently, and
    none matched the backend — which is how a terminology-only seed got a $0
    quote for a pass it pays for and a voice-carrying one got billed twice on
    the preview."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    owner = ts.split("function seriesInheritsVoice(", 1)[1].split("\n}", 1)[0]
    assert "voice_style" in owner, \
        "the owner no longer reads the seed's voice_style flag"
    assert "?? true" in owner, \
        "an unknown seed must fall back to inheriting, like the backend does"
    # Nothing outside the owner may re-derive it.
    copies = re.findall(r"voice_style\s*\?\?\s*true", ts)
    assert len(copies) == 1, \
        f"{len(copies)} inline copies of the inheritance test — call seriesInheritsVoice()"


def test_both_cost_estimates_price_pass_1b_by_the_shipped_rule():
    """The headline estimate and the per-model cards must agree, and agree with
    what the backend actually bills. They carried two different two-term
    approximations: `!seriesOn && deep` (true only before D-293) and `deep`
    alone. `runWillPayPass1b()` is now the single answer, and the free-tier
    banner reads it too — that one does not misprice the run, it replaces the
    price with the word "Free"."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    owner = ts.split("function runWillPayPass1b(", 1)[1].split("\n}", 1)[0]
    for term in ("pendingReuseEpubId", "deepAnalysisToggle.checked",
                 "seriesInheritsVoice()"):
        assert term in owner, f"runWillPayPass1b no longer weighs {term}"
    for consumer in ("function estimateTotalUsd(",
                     "function translateRunIsFree("):
        body = ts.split(consumer, 1)[1].split("\n}", 1)[0]
        assert "runWillPayPass1b()" in body, \
            f"{consumer} re-derives the Pass 1b rule instead of reading it"
    # The model cards live inside a longer function; assert on the assignment.
    assert ts.count("const deepOn = runWillPayPass1b();") >= 1, \
        "the per-card estimate no longer reads the shared rule"
    assert not re.search(r"deepOn\s*=\s*!reusing\s*&&\s*!seriesOn", ts), \
        "the pre-D-293 rule is back in an estimate"


def test_the_no_voice_note_exists_in_both_the_markup_and_english():
    html = (REPO / "index.html").read_text(encoding="utf-8")
    assert 'id="series-voice-missing-note"' in html
    assert 'data-i18n="glossary.series.voiceNotInherited"' in html
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert "glossary.series.voiceNotInherited" in en


# ── 3. Pass 1b must not overwrite the carry-over ────────────────────────────

def test_pass_1b_re_merges_the_seed_instead_of_writing_over_it():
    """`merge_glossaries` builds from this volume's Pass 1a object, so writing
    its result straight to glossary.json would erase the merge that ran after
    Pass 1a. Unreachable while a seed always switched Pass 1b off; reachable now.
    """
    phase = _glossary_phase_source()
    tail = phase.split("merged = merge_glossaries(", 1)[1]
    merge_at = tail.find("apply_series_seed(")
    write_at = tail.find("write_text_atomic(")
    assert merge_at != -1, "Pass 1b's result is no longer re-merged with the seed"
    assert merge_at < write_at or write_at == -1, \
        "the unconditional write still runs before the re-merge"
    assert "if series_seed_epub_id:" in tail[:merge_at], \
        "the re-merge is not gated on there being a seed"


# ── 4. Carry-over must not cancel the voice pass (P8) ───────────────────────
#
# The gate in section 2 stopped `run_style_pass` being forced off for a seed
# with nothing to hand down — and then the carry-over branch threw the pass away
# anyway, because with Auto-glossary off it returned before the voice branch was
# reached whatever the toggle said. So the fix was visible in the toggle and
# absent from the run: the UI note for exactly this seed shape says "this run
# does its own if you leave this on", and it did not.
#
# Behavioural, not structural. The two structural tests above both stayed green
# through the whole life of the bug — one of them by pinning the early return as
# though it were the invariant.


def _voice_result():
    from app.glossary import StyleAnalysis
    return StyleAnalysis.model_validate({
        "voice_profile": {"tone": "elegiac", "register": "high",
                          "narrator_pov": "first", "sentence_rhythm": "long"},
        "character_voices": [{"name": "Corvian", "speech_traits": "formal",
                              "register": "high"}],
        "style_examples": [],
        "cultural_notes": [],
    })


@pytest.fixture
def stub_pass_1b(monkeypatch):
    """Stand in for Pass 1b and the EPUB it reads. Records its calls so the test
    can assert the pass RAN — the bug's whole signature is zero calls."""
    import app.epub
    import app.glossary

    calls: list[dict] = []

    async def _fake_style(samples_text, fast_glossary, model, target_language,
                          failure_log_path=None, should_stop=None):
        calls.append({"model": model,
                      "names": list(fast_glossary.names),
                      "terms": [t.term for t in fast_glossary.terms]})
        return _voice_result(), 1

    monkeypatch.setattr(app.glossary, "build_style_analysis_realtime", _fake_style)
    monkeypatch.setattr(app.epub, "extract_book_chapters",
                        lambda *_a, **_k: ["Corvian walked the atramen halls."])
    return calls


class _Runner:
    def __init__(self):
        self.state: dict = {}

    async def set_state(self, _job_id, **kw):
        self.state.update(kw)


async def _run_carry_over(work_dir, *, run_style_pass: bool):
    """Auto-glossary off + a terminology-only seed, which is the configuration
    the UI note is written for."""
    import cli.sidecar as S
    from app.storage import book_paths, save_meta

    _seed("vol1", _TERMS_ONLY)
    paths = book_paths("vol2")
    paths.root.mkdir(parents=True, exist_ok=True)
    save_meta(paths, {"epub_id": "vol2", "filename": "vol2.epub"})

    runner = _Runner()
    await S._run_glossary_as_phase(
        runner, job_id="j", epub_id="vol2", target_language="Swedish",
        run_fast_pass=False, run_style_pass=run_style_pass,
        series_seed_epub_id="vol1", style_model="style-model",
    )
    return runner, json.loads(paths.glossary.read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_a_terminology_only_seed_still_gets_its_own_voice_pass(
        work_dir, stub_pass_1b):
    _runner, glossary = await _run_carry_over(work_dir, run_style_pass=True)

    assert len(stub_pass_1b) == 1, \
        "Pass 1b did not run — the carry-over cancelled the pass the UI promised"
    assert glossary["voice_profile"]["tone"] == "elegiac", \
        "the voice this run paid for is not on the glossary"
    assert glossary["names"] == ["Corvian"], "the inherited names were lost"
    assert [t["term"] for t in glossary["terms"]] == ["atramen"], \
        "the inherited terms were lost"


@pytest.mark.asyncio
async def test_the_inherited_entries_are_what_pass_1b_is_given(
        work_dir, stub_pass_1b):
    """The carried glossary is the better base, not merely a surviving one: the
    pass is told which names the series already fixed, exactly as it is told
    this volume's fresh ones on the full path."""
    await _run_carry_over(work_dir, run_style_pass=True)
    assert stub_pass_1b[0]["names"] == ["Corvian"]
    assert stub_pass_1b[0]["terms"] == ["atramen"]


@pytest.mark.asyncio
async def test_carry_over_alone_still_reads_nothing_and_pays_nothing(
        work_dir, stub_pass_1b):
    """The free option has to stay free — "carry the earlier volume over, read
    nothing new" is the whole meaning of Auto-glossary off on a series run."""
    _runner, glossary = await _run_carry_over(work_dir, run_style_pass=False)
    assert stub_pass_1b == [], "a carry-over-only run paid for a voice pass"
    assert glossary["names"] == ["Corvian"]
    assert not glossary.get("voice_profile")


@pytest.mark.asyncio
async def test_a_failed_voice_pass_leaves_the_carry_over_intact_and_flags_it(
        work_dir, monkeypatch):
    """Not an abort: D-209's abort is about Pass 1a, where the alternative is a
    whole book with drifting names. Here the terminology is already on disk and
    the run continues — but `voice_degraded` has to say the promised step
    produced nothing, or the banner is the only thing that ever knew."""
    import app.epub
    import app.glossary

    async def _boom(*_a, **_k):
        raise RuntimeError("provider 503")

    monkeypatch.setattr(app.glossary, "build_style_analysis_realtime", _boom)
    monkeypatch.setattr(app.epub, "extract_book_chapters",
                        lambda *_a, **_k: ["Corvian walked the atramen halls."])

    runner, glossary = await _run_carry_over(work_dir, run_style_pass=True)
    assert runner.state.get("voice_degraded") is True
    assert glossary["names"] == ["Corvian"], \
        "a failed voice pass took the carry-over down with it"
