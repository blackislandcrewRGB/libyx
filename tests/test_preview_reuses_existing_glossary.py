"""The preview must translate with the glossary the full run would use.

A user asked why the Preview-chapter screen still offers "Auto-glossary" and
"Voice & style analysis" on a book that already has both, and whether ticking
them pays for the passes again. Tracing it produced a better answer than the
question expected:

  * Ticking them costs NOTHING. `_prepare_preview_glossary` checks the book's
    own glossary.json before anything else and reuses it. The toggles only
    decide what gets built when there is nothing to reuse.

  * UNTICKING them was the bug. The whole glossary block was gated on
    `enable_glossary or enable_voice_analysis or series_seed_epub_id`, so a book
    with a glossary and two unticked boxes produced a sample translated with NO
    glossary — while the full run reads it from disk whatever the toggle says
    ("glossary_mode is recorded in state for the side-panel pills only — the
    actual glossary is read from disk regardless", translate_book_job).

    So the preview showed something other than what it was previewing, on the
    screen whose entire purpose is "check quality before committing".

The gate now also fires on `paths.glossary.exists()`. That cannot spend money:
the reuse branch returns before any call, and a present-but-unreadable file
falls to the fresh path with both passes off, which builds an empty glossary
without a single LLM call.
"""
from __future__ import annotations

import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
JOBS = (REPO / "app" / "jobs.py").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
HTML = (REPO / "index.html").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _preview_job() -> str:
    body = JOBS[JOBS.index("async def preview_chapter_job("):]
    return body[:body.index("\nasync def ", 10)]


def test_an_existing_glossary_opens_the_gate_on_its_own() -> None:
    """The fix. Without this term, two unticked boxes mean the sample is
    translated with no glossary on a book that has one."""
    gate = _preview_job()
    gate = gate[gate.index("if (enable_glossary"):]
    gate = gate[:gate.index(":\n") + 1]
    assert "paths.glossary.exists()" in gate, (
        "the preview's glossary gate ignores a glossary already on disk — the "
        "sample will not match what the full run produces"
    )


def test_the_reuse_branch_runs_before_anything_is_paid_for() -> None:
    """Why widening the gate is free. The existing-glossary check has to come
    before the first LLM call, or the fix would buy a pass per preview."""
    fn = JOBS[JOBS.index("async def _prepare_preview_glossary("):]
    fn = fn[:fn.index("\n    # Generate fresh glossary")]
    assert "if paths.glossary.exists():" in fn
    # The CALL form, not the name: all three are imported at the top of the
    # function, so a bare substring finds the import and fails on correct code.
    for spender in ("build_glossary_fast(", "build_style_analysis_realtime(",
                    "extract_book_chapters("):
        assert spender not in fn, (
            f"{spender} runs before the reuse check — every preview on a book "
            f"with a glossary would pay for it again"
        )


def test_both_passes_off_makes_no_llm_call() -> None:
    """The other half of "free": a present-but-invalid glossary falls through to
    the fresh path with both passes off. That path must build an empty glossary
    rather than call anything."""
    fn = JOBS[JOBS.index("async def _prepare_preview_glossary("):]
    fn = fn[:fn.index("\nasync def ", 10)]
    off = fn[fn.index("if not run_fast_pass:"):]
    off = off[:off.index("else:")]
    assert "FastGlossary(names=[], terms=[])" in off, (
        "the no-passes path no longer short-circuits — it would call the model"
    )


def test_the_preview_and_the_full_run_agree_about_reading_from_disk() -> None:
    """The invariant the bug broke, asserted on both sides so they cannot drift
    apart again silently."""
    assert "the actual glossary is read from disk regardless" in JOBS, (
        "translate_book_job's contract changed — if the full run now honours "
        "the toggle, the preview's gate has to change with it"
    )
    assert "existing_valid_glossary(paths)" in JOBS


# ── The screen itself ───────────────────────────────────────────────────────

def test_the_screen_says_when_a_glossary_is_already_there() -> None:
    """The confusion that started this: two build-toggles on a book that needs
    no building, with nothing on screen saying so."""
    assert 'id="preview-glossary-existing"' in HTML
    # CALLED from the screen's own render branch, not merely defined. A dead
    # function passes every other assertion in this file — an earlier version of
    # this test proved only that someone had once written it.
    branch = TS[TS.index('case "preview-config": {'):]
    branch = branch[:branch.index("\n    }")]
    assert "refreshPreviewExistingGlossary()" in branch, (
        "entering the preview screen no longer refreshes the notice — it would "
        "show the previous book's glossary, or nothing at all"
    )
    fn = TS[TS.index("async function refreshPreviewExistingGlossary"):]
    fn = fn[:fn.index("\n}\n")]
    assert "get_glossary" in fn, "the notice does not read the actual glossary"
    assert "voice_profile" in fn, (
        "the notice ignores the voice profile — a glossary can carry one with "
        "no names at all (D-281), and '0 names' would read as 'you have nothing'"
    )


def test_the_notice_is_localized_and_says_it_is_free() -> None:
    for key in ("previewOpts.existingGlossary", "previewOpts.existingVoice"):
        assert key in EN, f"{key} missing from en.json"
        assert f't("{key}"' in TS, f"{key} is not used by main.ts"
    msg = EN["previewOpts.existingGlossary"]
    assert "free" in msg.lower(), (
        "the notice does not say the reuse is free — that is the whole question "
        "the user asked"
    )
    for slot in ("{{names}}", "{{terms}}"):
        assert slot in msg


def test_the_notice_only_claims_what_it_can_know() -> None:
    """A fresh file drop has no epub_id and no glossary. Promising a reuse there
    would be a worse lie than the silence it replaced."""
    fn = TS[TS.index("async function refreshPreviewExistingGlossary"):]
    fn = fn[:fn.index("\n}\n")]
    assert "pendingReuseEpubId" in fn
    assert 'lastFile?.path === ""' in fn, (
        "the notice is not gated on the book being a registered one"
    )
