"""The review-before-translate pause fires for every run that builds a glossary.

Voice & style became independent of Auto-glossary in D-281, and the toggle's
enable logic followed: `canReview` grew from one term to three (glossary OR a
series seed OR voice & style), the card's own text was rewritten to promise it
("Needs Auto-glossary or Voice & style"), and the job it starts has taken an
`autoGlossary` argument since it was written.

The site that ACTS on the answer was never updated. `startTranslation` gated the
pause on `glossaryToggle.checked` alone, so a voice-only run showed an enabled,
ticked checkbox, promised a pause in the card, and then translated straight
past it — silently. The four deriving sites carried a comment reading "all three
must agree"; the acting site was not one of the three, which is why counting
them did not catch it.

Pinned here:

1. One definition of the predicate, and the pause reads it.
2. The job still carries `autoGlossary`, because on this path a dropped argument
   is not a display bug — the sidecar defaults it True and Pass 1a would run and
   bill on a run that asked for no name list.
3. The editor says what a voice-only glossary is, once. It used to print
   "No names or terms were extracted" twice (two blocks, the wider one strictly
   containing the narrower) on a screen whose only tab was full of content.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def _fn(src: str, decl: str) -> str:
    """The body of a top-level `function name(` up to the next one."""
    assert decl in src, f"{decl} is gone — re-check this test"
    return src.split(decl, 1)[1].split("\nfunction ", 1)[0]


# ── 1. One predicate, and the pause reads it ────────────────────────────────

def test_the_predicate_lists_all_three_ways_a_run_gets_a_glossary():
    body = _fn(_ts(), "function willBuildGlossary(")
    for term in ("glossaryToggle.checked", "selectedSeriesSeed()",
                 "deepAnalysisToggle.checked"):
        assert term in body, f"willBuildGlossary no longer counts {term}"


def test_nothing_rebuilds_the_predicate_inline():
    """The bug was five definitions of one question. Any new hand-rolled copy is
    the next one to drift, so the shape itself is banned outside the owner."""
    src = _ts()
    copies = re.findall(
        r"glossaryToggle\.checked\s*\|\|\s*selectedSeriesSeed\(\)", src)
    assert len(copies) == 1, (
        f"{len(copies)} inline copies of the review predicate — "
        "call willBuildGlossary() instead")
    # …and the one that remains is the owner.
    assert re.search(
        r"function willBuildGlossary\(\)[^}]*glossaryToggle\.checked\s*\n?\s*\|\|"
        r"\s*selectedSeriesSeed\(\)", src), \
        "the surviving copy is not the one inside willBuildGlossary()"


def test_the_pause_is_gated_on_the_predicate_not_on_the_glossary_toggle():
    src = _ts()
    m = re.search(
        r"if \(reuse === undefined && (.+?) && "
        r"reviewBeforeTranslateToggle\.checked", src)
    assert m, "the review-before-translate branch is gone or reshaped"
    assert m.group(1).strip() == "willBuildGlossary()", (
        f"the pause gates on `{m.group(1).strip()}` — a voice-only run reaches "
        "Start with the box ticked and must stop there")


def test_the_review_job_still_tells_the_sidecar_whether_pass_1a_runs():
    """`autoGlossary` is the difference between "read the book for names" and
    "don't". The sidecar defaults it True, so dropping it here would bill Pass 1a
    on precisely the run that turned it off."""
    body = _fn(_ts(), "async function runGlossaryForReview(")
    assert "autoGlossary: glossaryToggle.checked" in body, \
        "runGlossaryForReview no longer forwards the Auto-glossary choice"


def _change_listener(src: str, target: str) -> str:
    """One `x.addEventListener("change", …)` registration, up to the next one."""
    marker = f'{target}.addEventListener("change"'
    assert marker in src, f"{target}'s change listener is gone or reshaped"
    rest = src[src.index(marker):]
    nxt = re.search(r"\n  [A-Za-z]+\.addEventListener", rest[1:])
    return rest[:nxt.start() + 1] if nxt else rest[:800]


def test_every_listener_that_can_change_the_answer_refreshes_the_toggle():
    src = _ts()
    for toggle in ("glossaryToggle", "deepAnalysisToggle", "seriesSeedSelect"):
        body = _change_listener(src, toggle)
        assert "refreshReviewBeforeState()" in body, \
            f"{toggle} can change willBuildGlossary() without re-deriving the toggle"


# ── 2. The wording follows the run ──────────────────────────────────────────

def test_voice_only_is_the_narrow_case_of_the_predicate():
    """A run with a seed, or with Auto-glossary on, is not voice-only however the
    voice toggle is set — otherwise the card would rename itself mid-series."""
    body = _fn(_ts(), "function reviewIsVoiceOnly(")
    assert "deepAnalysisToggle.checked" in body
    assert "!glossaryToggle.checked" in body
    assert "selectedSeriesSeed() == null" in body


def test_the_new_strings_exist_and_are_used():
    catalog = json.loads(
        (REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    src = _ts()
    for key in ("glossary.review.title.voice", "glossary.review.desc.voice",
                "glossaryEdit.title.voice", "glossaryEdit.subtitle.voice"):
        assert key in catalog, f"{key} missing from en.json — the UI shows the raw key"
        assert f'"{key}"' in src, f"{key} is in the catalog but nothing renders it"


def test_the_swapped_elements_exist_in_the_markup():
    """`$()` non-null-asserts, so a renamed id fails as a silently skipped swap
    (setI18nText's null guard) rather than as an error."""
    html = (REPO / "index.html").read_text(encoding="utf-8")
    for el_id in ("review-before-translate-title", "review-before-translate-desc",
                  "glossary-edit-title", "glossary-edit-sub"):
        assert f'id="{el_id}"' in html, f"#{el_id} is gone — its runtime swap is dead"


def test_the_swap_moves_the_data_i18n_attribute_too():
    """translateDOM() re-applies data-i18n from the attribute. Writing only
    textContent would let a language switch restore the key that is now false."""
    body = _fn(_ts(), "function setI18nText(")
    assert 'setAttribute("data-i18n", key)' in body
    assert "textContent = t(key)" in body


# ── 3. The editor says it once ──────────────────────────────────────────────

def test_the_empty_state_is_emitted_once():
    src = _ts()
    n = src.count('t("glossaryEdit.emptyState")')
    assert n == 1, f"the empty-state line is written {n} times, not once"


def test_a_voice_only_glossary_is_not_reported_as_empty():
    src = _ts()
    m = re.search(r"if \(names\.length === 0 && terms\.length === 0[^)]*\) \{\s*\n"
                  r"[^}]*glossaryEdit\.emptyState", src)
    assert m, "the empty-state condition is gone or reshaped"
    assert "!hasVoice" in m.group(0), (
        "a voice-only glossary is reported as empty on a screen whose only tab "
        "is full")


def test_the_editor_heading_follows_the_content_not_the_flow():
    """Derived from the loaded glossary, so a voice-only book opened from the
    Library gets the same heading as one paused mid-run."""
    body = _fn(_ts(), "function renderGlossaryEditor(")
    m = re.search(r"const voiceOnly = ([^;]+);", body)
    assert m, "renderGlossaryEditor no longer derives voiceOnly"
    assert "hasVoice" in m.group(1)
    assert "names.length === 0" in m.group(1)
    assert "terms.length === 0" in m.group(1)
    assert 'setI18nText(glossaryEditTitleEl, voiceOnly ? "glossaryEdit.title.voice"' \
        in body
