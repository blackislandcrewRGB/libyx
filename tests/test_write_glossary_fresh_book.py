"""The door into the glossary editor for a book that has never been run.

D-298 shipped *Write glossary* on the Library card. It could only ever appear
there: the editor's Save refuses anything but a REGISTERED book
(`_save_glossary_impl` → `paths.source.exists()`), and registration — copy the
EPUB into the work dir, allocate an epub_id, write meta.json — happens only
inside a job (`new_book` has four callers, all job handlers). A dropped file is
not registered; `_run_assess` reads it where it lies. So the first book a user
brings had no way in, which is the whole of WG.

The mechanism needed no new backend: `start_glossary` with Auto-glossary off,
Voice & style off and no series seed lands in the glossary phase's "nothing to
do" branch, which registers the book and returns before any provider call. What
was missing was a way to ask for it.

The rule that decides WHERE the button can live, and the reason two of these
tests exist: the editor's "Start translation →" resumes by reading the translate
form (`resumeTranslationFromEditor` → `startTranslation`, no reuse prefill in
between). So the form state that opens the pause must be the form state that
resumes it. A button that quietly forced Auto-glossary off for its own job while
leaving a ticked box in the form would hand back a run that bills a Pass 1a —
and that Pass 1a replaces the names and terms it finds (see
test_user_authored_glossary.py for the other half of that story).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from app.job_runner import JobRunner
from app.storage import book_paths, existing_valid_glossary
from app.usage_aggregator import set_current_aggregator
from cli import sidecar

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def _ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def _fn_body(src: str, signature: str) -> str:
    """The text of one top-level function, up to its closing brace."""
    assert signature in src, f"{signature} is gone"
    return src.split(signature, 1)[1].split("\n}", 1)[0]


# ── the mechanism: a job that registers a book and reads nothing ─────────────

def test_everything_off_registers_the_book_and_calls_no_model(monkeypatch, tmp_path):
    """The load-bearing measurement. Runs the REAL glossary phase — only the two
    extraction passes are replaced, with functions that fail the test if they are
    reached."""
    epub_file = tmp_path / "drop.epub"
    epub_file.write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    )

    called: list[str] = []

    def _trip(name):
        async def _f(*a, **kw):
            called.append(name)
            raise AssertionError(f"{name} must not run")
        return _f

    monkeypatch.setattr("app.glossary.build_glossary_fast", _trip("pass 1a"))
    monkeypatch.setattr(
        "app.glossary.build_style_analysis_realtime", _trip("pass 1b"))
    # The usage aggregator is a ContextVar, and several suites bind one at test
    # level without resetting it (test_usage_aggregator, test_openai_cache,
    # test_mistral_cache, …). asyncio.run copies the calling context, so the
    # glossary phase would find a stale aggregator already bound, skip installing
    # a fresh one, and price ANOTHER test's tokens onto this job — $0.0875 on a
    # run that made no call. Unbinding here is what makes the cost assertion
    # below mean anything in a full-suite run.
    set_current_aggregator(None)

    async def _inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            jobs: dict = {}
            await sidecar._dispatch(runner, jobs, json.dumps({
                "cmd": "start_glossary",
                "job_id": "wg",
                "epub_path": str(epub_file),
                "target": "Swedish",
                "auto_glossary": False,
                "deep_analysis": False,
                "series_seed_epub_id": None,
            }))
            await asyncio.gather(*jobs.values(), return_exceptions=True)
            return await runner.get_state("wg")
        finally:
            await runner.stop()

    state = asyncio.run(_inner())

    assert called == [], called
    assert state.get("status") == "complete", state
    assert state.get("job_kind") == "glossary", state
    epub_id = state.get("epub_id")
    assert epub_id, state
    # Registered — which is the entire point, and what the editor's Save needs.
    paths = book_paths(epub_id)
    assert paths.source.exists(), "the book was not registered"
    assert paths.meta.exists()
    # …and nothing was invented on the book's behalf. An empty glossary.json
    # would make the book seedable in list_series_seeds and flip the Library's
    # glossary badge, both on the strength of a run that read nothing.
    assert existing_valid_glossary(paths) is None
    assert state.get("glossary_generated") is False
    # No figure rather than a fabricated $0.00 (D-230).
    assert state.get("cost_usd") in (None, 0, 0.0), state


def test_the_nothing_to_do_branch_is_a_supported_path_now():
    """It was written as a defensive `logger.warning` whose comment says the
    combination 'should not reach here'. It is now the mechanism a shipped button
    depends on, and a warning describing a defect would mislead the next person
    reading a log."""
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    # Anchored on the message rather than on the branch's letter: the branch was
    # (c) when this was written and is (b) since P8 split the carry-over in two,
    # and an anchor that renumbers fails the test for the wrong reason.
    head = src.split('"[%s] No pass requested', 1)[0]
    assert head.rstrip().endswith("logger.info("), (
        "the no-pass branch still logs a warning — it is a supported path since "
        "the Write-glossary button shipped"
    )


# ── one owner for both surfaces ─────────────────────────────────────────────

def test_both_surfaces_are_derived_in_one_place():
    """D-294 and D-272 in one: the review pause and this row answer the same
    question with opposite signs, so a second site deriving either of them is how
    they end up both offered, or both missing."""
    src = _ts()
    body = _fn_body(src, "function applyReviewBeforeState(")
    assert "writeGlossaryRow.hidden" in body, \
        "the write-glossary row is no longer owned by applyReviewBeforeState"
    assert src.count("writeGlossaryRow.hidden") == 1, \
        "a second site sets the write-glossary row's visibility"


def test_the_row_is_the_complement_of_the_pause_not_a_copy_of_it():
    body = _fn_body(_ts(), "function applyReviewBeforeState(")
    assert "reviewBeforeTranslateToggle.disabled = !(willBuild && fresh);" in body, body
    assert "writeGlossaryRow.hidden = willBuild || !fresh;" in body, body


def test_the_row_does_not_survive_onto_the_empty_screen():
    """The glossary options live in translate-layout's left column, which the
    idle screen shares with file-picked — the same reason clearTranslateForm has
    to reset the reuse lock. Without this the row (and the review checkbox)
    lingered after Start over, on a screen with no book: a button that acts on a
    picked file and silently returns when there is none."""
    body = _fn_body(_ts(), 'case "idle": {')
    assert "applyReviewBeforeState(willBuildGlossary(), false)" in body, body


def test_the_button_is_actually_wired():
    """This repo has shipped two dead controls (D-201 rule 1, D-264): a preview
    cannot exercise a listener, so the wiring is asserted here instead."""
    src = _ts()
    assert 'writeGlossaryBtn.addEventListener("click"' in src, \
        "the Write-glossary button has no listener"
    assert "writeGlossaryForFreshBook()" in src


# ── the rule that keeps it from becoming a billing trap ─────────────────────

def test_the_button_does_not_override_the_form():
    """The trap this design exists to avoid. `resumeTranslationFromEditor` calls
    `startTranslation`, which reads the form fresh — and the file-picked render
    then LOCKS a ticked Auto-glossary on (`applyReuseGlossaryLock`:
    `settled = glossaryToggle.checked`). So a button that set the toggles for its
    own job only would hand back a locked control that pays for an extraction on
    a list the user just typed."""
    body = _fn_body(_ts(), "async function writeGlossaryForFreshBook(")
    for forbidden in ("glossaryToggle.checked =", "deepAnalysisToggle.checked =",
                      "seriesToggle.checked ="):
        assert forbidden not in body, (
            f"the button assigns {forbidden!r} — the resume reads the form, so "
            "overriding it here desynchronises the pause from its own resume"
        )


def test_the_job_it_starts_still_sends_the_form_s_own_answer():
    """The other half: `runGlossaryForReview` must keep forwarding the toggles
    rather than hard-coding them. If it ever sends a literal, the row's gate
    (`!willBuildGlossary()`) stops being what decides whether a pass is paid
    for."""
    body = _fn_body(_ts(), "async function runGlossaryForReview(")
    assert "autoGlossary: glossaryToggle.checked" in body, body
    assert "deepAnalysis," in body, body


def test_one_click_registers_one_book():
    """Every click mints a fresh epub_id. No money is at stake — the job is free,
    which is what separates this from the duplicate-job case — but a double click
    leaves an orphan Library card the user has to clean up."""
    body = _fn_body(_ts(), "async function writeGlossaryForFreshBook(")
    assert "if (writeGlossaryBtn.disabled) return;" in body, body
    assert "writeGlossaryBtn.disabled = true;" in body, body
    # Re-armed on the next entry to the screen, not in a finally — a finally runs
    # while the editor is already open and would re-arm a button nobody can see.
    assert "writeGlossaryBtn.disabled = false" in \
        _fn_body(_ts(), "function applyReviewBeforeState("), \
        "nothing re-arms the button, so it is single-use per app launch"


# ── copy ────────────────────────────────────────────────────────────────────

def test_the_copy_exists_and_says_it_costs_nothing():
    en = json.loads(
        (REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert "glossary.writeOwn.btn" in en
    hint = en["glossary.writeOwn.hint"].lower()
    assert "charges nothing" in hint or "costs nothing" in hint, hint
    html = (REPO / "index.html").read_text(encoding="utf-8")
    assert 'data-i18n="glossary.writeOwn.btn"' in html
    assert 'data-i18n="glossary.writeOwn.hint"' in html
