"""Build glossary only — the standalone glossary run, and the door it opens.

The engine has always allowed "build the glossary now, translate later": a
`start_glossary` job registers the book and writes glossary.json, a completed
such run surfaces in the Library as `status="glossary"` (the one status that
offers "Continue translation →"), and that continuation reads the on-disk
glossary regardless of the Auto-glossary setting, because `glossary_mode="off"`
has never meant "use no glossary" (D-298). The only route in was
"Review before translating", which builds exactly the same artifact but
describes itself as a pause inside a translation.

What is pinned here is not the button's existence but the three ways this could
have been built wrong:

1. **It must run the SAME job**, not a leaner one of its own. Two paths means two
   copies of the toggle → payload mapping, and D-315 is the receipt: two of four
   registering commands silently dropped `resplit_boundaries` for months because
   each built its own payload. Verified live in the dev harness as well — the
   payload the button submits was diffed key-for-key against the review pause's
   and came back identical on all 11 keys.
2. **It must read `willBuildGlossary()`**, not re-derive "will this build
   anything?". That predicate has one owner precisely because it grew from one
   term to three and the site that ACTED on it was left behind
   (test_review_before_translate_gate).
3. **The editor's primary action must follow the resume target**, not the file
   path. The path was a proxy — a Library edit is the case with no local file —
   and it stopped being a faithful one the moment a standalone build could start
   FROM a picked file. Both would have rendered "Start translation →" as the
   primary action on a screen with no translation to go back to.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def _html() -> str:
    return (REPO / "index.html").read_text(encoding="utf-8")


def _fn(src: str, decl: str) -> str:
    """The body of a top-level `function name(` up to the next one."""
    assert decl in src, f"{decl} is gone — re-check this test"
    return src.split(decl, 1)[1].split("\nfunction ", 1)[0]


# ── 1. It runs the same job as the review pause ─────────────────────────────

def test_the_button_delegates_to_the_shared_glossary_run():
    """A second payload builder is the D-315 defect waiting to happen."""
    body = _fn(_ts(), "async function buildGlossaryOnly(")
    assert "runGlossaryForReview(s, \"library\")" in body, \
        "the standalone build no longer delegates to the shared glossary run"
    assert "invoke(" not in body, \
        "buildGlossaryOnly builds its own payload — that is two copies of the " \
        "toggle→payload mapping, which is exactly how D-315 lost a field"


def test_only_one_place_invokes_start_glossary_for_a_full_translation():
    """`start_glossary` has two legitimate call sites — the translate flow and
    the preview flow. A third would mean the standalone button grew its own."""
    src = _ts()
    assert len(re.findall(r'invoke\(\s*"start_glossary"', src)) == 2, \
        "a new start_glossary call site appeared; the standalone build is " \
        "supposed to reuse runGlossaryForReview"


def test_the_shared_run_takes_the_resume_target_and_defaults_to_translate():
    """Defaulting matters: `writeGlossaryForFreshBook` deliberately keeps the
    translate target (its editor opens with "Start translation →" because the
    user brought a book to translate and only wants to write the list by hand
    first). A required parameter would have forced that decision to be restated
    at a call site that had already made it."""
    src = _ts()
    decl = src.split("async function runGlossaryForReview(", 1)[1].split(")", 1)[0]
    assert 'resumeTarget: "translate" | "library" = "translate"' in decl, \
        f"runGlossaryForReview's resume-target parameter changed: {decl!r}"
    write_own = _fn(src, "async function writeGlossaryForFreshBook(")
    assert "runGlossaryForReview(s)" in write_own, \
        "Write-your-own now passes a target; its editor is supposed to open " \
        "with Start translation as the primary action"


# ── 2. It reads the owner rather than re-deriving ───────────────────────────

def test_the_button_is_gated_on_the_predicate_owner():
    body = _fn(_ts(), "function updateStartBtnState(")
    assert "willBuildGlossary()" in body, \
        "the Build-glossary button no longer reads willBuildGlossary()"
    assert "buildGlossaryBtn.disabled = startBtn.disabled" in body, \
        "the button re-derives the key/model blockers instead of inheriting " \
        "the row's; the extraction model defaults to the translate model's " \
        "provider, so the two must not be able to disagree"


def test_the_button_does_not_hand_roll_the_predicate():
    """The sweep in test_voice_only_and_occurrence_backfill counts `canReview =`
    and `willHaveGlossary =`; this is the same guard for the terms this button
    could have been written with."""
    src = _ts()
    body = _fn(src, "async function buildGlossaryOnly(")
    for term in ("glossaryToggle.checked", "deepAnalysisToggle.checked",
                 "selectedSeriesSeed()"):
        assert term not in body, \
            f"buildGlossaryOnly re-derives the predicate ({term}) instead of " \
            f"relying on the disabled state updateStartBtnState owns"


def test_the_button_is_hidden_on_a_reuse_run():
    """A Continue/reuse run already has the glossary and says so in the reuse
    banner. Hidden, not disabled: a greyed-out "build it" next to a banner
    explaining it is unnecessary is a control with no reachable action."""
    body = _fn(_ts(), "function applyReviewBeforeState(")
    assert "buildGlossaryBtn.hidden = !fresh" in body, \
        "the standalone build is offered on a reuse run, or is no longer " \
        "derived from the same `fresh` the write-your-own row uses"


def test_a_double_click_cannot_start_two_paid_jobs():
    """Stronger than the write-your-own case: that job is free, so a double
    click costs a stray Library card. This one reads the book and bills."""
    body = _fn(_ts(), "async function buildGlossaryOnly(")
    assert "if (buildGlossaryBtn.disabled) return;" in body
    assert "buildGlossaryBtn.disabled = true;" in body


# ── 3. The editor's primary action follows the resume target ────────────────

def test_the_editor_discriminates_on_the_resume_target_not_the_path():
    src = _ts()
    assert 'const inlineReview = glossaryReviewResumeTarget !== "library";' in src, \
        "the editor is back to deciding its primary action from the file path, " \
        "which a standalone build from a picked file makes wrong"


def test_every_entry_into_the_editor_sets_the_resume_target():
    """The Library edit used to set nothing and inherit the previous run's
    value. Harmless while the editor read the path instead; live and wrong the
    moment it reads the target."""
    src = _ts()
    lib = _fn(src, "async function editGlossaryFromLibrary(")
    assert 'glossaryReviewResumeTarget = "library";' in lib, \
        "the Library glossary editor inherits a stale resume target again"
    preview = src.split("glossaryReviewResumeTarget = \"preview\"", 1)
    assert len(preview) == 2, "the preview flow no longer sets its resume target"


def test_the_resume_target_type_carries_all_three_destinations():
    src = _ts()
    decl = re.search(r"let glossaryReviewResumeTarget:\s*([^=]+)=", src)
    assert decl, "the resume-target declaration moved"
    for dest in ('"translate"', '"preview"', '"library"'):
        assert dest in decl.group(1), \
            f"{dest} is missing from the resume-target type: {decl.group(1)!r}"


# ── 4. The price on the button ──────────────────────────────────────────────

def test_the_button_prices_both_passes_not_just_the_glossary():
    """A voice-only build (Auto-glossary off, Voice & style on) is an ordinary
    configuration since D-303, and it is the one where the voice pass is the
    ENTIRE bill — measured $0.22 of $0.22 on the default voice model. Quoting
    `est.glossary` alone would have shown nothing at all for it."""
    body = _fn(_ts(), "function renderOptionCostBadges(")
    assert "est.glossary + est.voice" in body, \
        "the Build-glossary button no longer prices both passes"
    assert "estimateTotalUsd()" in body, \
        "the badges no longer read one shared estimate; the parts can now " \
        "drift from the sum they belong to"


def test_the_button_states_its_own_total_not_an_addition():
    """`optionCard.addsCost` reads "+$0.42" — what an option ADDS to a larger
    run. This button's figure is the whole price of what it does, so it must
    not borrow that wording."""
    body = _fn(_ts(), "function renderOptionCostBadges(")
    build_half = body.split("build-glossary-cost", 1)[0].split("const buildCost", 1)[-1]
    assert "optionCard.addsCost" not in build_half + body.split("buildCostEl.textContent", 1)[1][:200], \
        "the standalone build's price is quoted as an addition to a run it " \
        "does not perform"
    assert "actions.buildGlossary.cost" in body


def test_the_price_disappears_rather_than_reading_zero():
    """Hidden, not "$0.00": a zero is a claim ("this is free"), and for an
    OpenRouter or custom-endpoint model it is the one thing we cannot say."""
    body = _fn(_ts(), "function renderOptionCostBadges(")
    assert "buildCost == null || buildCost <= 0" in body


# ── 5. Markup ───────────────────────────────────────────────────────────────

def test_the_button_lives_in_the_start_row():
    """Not in the Glossary section: it starts a paid job, and this row is where
    the run decisions already live (Preview chapter is the same kind of thing).
    The cost box beside it is why the price can sit here honestly (D-321)."""
    html = _html()
    row = html.split('<div class="start-row">', 1)[1].split("</div>", 1)[0]
    assert 'id="build-glossary-btn"' in row, \
        "the Build-glossary button left the start row"
    assert row.index('id="build-glossary-btn"') > row.index('id="preview-btn"')
    assert row.index('id="build-glossary-btn"') < row.index('id="start-btn"'), \
        "the standalone build should sit between the two actions it ranks " \
        "between — cheaper than Start, larger than Preview"


def test_the_label_is_a_child_span_so_translation_cannot_eat_the_price():
    """data-i18n on the button itself writes textContent for a bare key, which
    deletes the cost badge on the first translateDOM. Exactly the trap D-321
    documented on .option-card-title."""
    html = _html()
    btn = html.split('id="build-glossary-btn"', 1)[1].split("</button>", 1)[0]
    assert 'data-i18n="actions.buildGlossary"' in btn
    assert re.search(r'<button id="build-glossary-btn"[^>]*data-i18n="actions\.buildGlossary"',
                     html) is None, \
        "data-i18n moved onto the button element; it will wipe the cost badge"


def test_the_new_strings_are_in_the_english_catalogue():
    cat = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    for key in ("actions.buildGlossary", "actions.buildGlossary.title",
                "actions.buildGlossary.cost", "start.blocker.nothingToBuild"):
        assert key in cat, f"{key} is missing from en.json"
    assert "{{amount}}" in cat["actions.buildGlossary.cost"]


# ── 6. The "?" ──────────────────────────────────────────────────────────────
#
# The price says what the run costs and the batch note says why it might not be
# halved, but neither says what the run IS. Three things a user has to know
# before clicking: it translates nothing, the queue is provider-dependent, and
# the queue is slow.

def test_the_help_trigger_sits_with_the_button():
    html = _html()
    # Sliced to the next sibling button rather than to a `</span>`: the label and
    # the cost badge are spans too, so the first closer is inside the button.
    cluster = html.split('id="build-glossary-cluster"', 1)[1] \
                  .split('id="start-btn"', 1)[0]
    assert 'id="build-glossary-btn"' in cluster
    assert 'id="build-glossary-info-btn"' in cluster, \
        "the ? left the cluster; hiding the button will now orphan it"


def test_hiding_the_button_hides_its_question_mark():
    """The "?" is a sibling, so `buildGlossaryBtn.hidden` alone leaves a lone
    question mark in the row offering help about a control that is not there —
    the same defect the batch note beside it already records having had."""
    body = _fn(_ts(), "function applyReviewBeforeState(")
    assert 'buildGlossaryBtn.closest(".btn-with-info")' in body, \
        "the cluster is no longer derived from the button; the two can drift"
    assert re.search(r"buildCluster\.hidden = !fresh", body), \
        "the ? no longer follows its button out of the row"


def test_the_help_opens_as_a_dialog_not_an_inline_panel():
    """An expanding panel in the Start row appends four paragraphs directly under
    the button and pushes "Your selection" down while it is being read — and the
    Start row is the one place on the screen that has to stay put, because it is
    where the decision is made. The three section modals already do it this way;
    this is the same choice for the same reason."""
    ts, html = _ts(), _html()
    assert 'registerHelpModal(\n    document.getElementById("build-glossary-info-btn")' in ts, \
        "the help is back on registerInfoPopover, which renders inline"
    assert 'document.getElementById("build-glossary-help-modal")' in ts
    assert 'document.getElementById("build-glossary-help-modal-close")' in ts
    assert '<dialog id="build-glossary-help-modal" class="help-modal"' in html, \
        "the help is no longer a <dialog>"
    assert 'id="build-glossary-info-popover"' not in html, \
        "the old inline popover is still in the markup — two help surfaces for " \
        "one button, and only one of them wired"
    trigger = html.split('id="build-glossary-info-btn"', 1)[1].split(">", 1)[0]
    assert 'aria-haspopup="dialog"' in trigger, \
        "the trigger still advertises an expanding panel to a screen reader"
    assert "aria-expanded" not in trigger


def test_the_help_answers_the_three_questions_it_exists_for():
    """Content, not presence. Each of these is something the surrounding UI
    cannot say: the cost badge cannot say "nothing is translated", and the batch
    note only fires once a model that CANNOT queue has been picked — so before
    choosing one, this is the only place the answer lives."""
    cat = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    body = " ".join(cat[f"prose.buildGlossaryHelp.{k}"]
                    for k in ("title", "p1", "p2", "p3", "footer")).lower()
    assert "without translating" in body, "it must say that nothing is translated"
    assert "claude" in body and "openai" in body, \
        "it must name which providers can queue the glossary"
    assert "minutes" in body, "it must say the queue trades time for money"


def test_the_help_does_not_promise_an_unattended_run():
    """The chain advances only while Libyx is open: the poll loop lives in the
    sidecar, and `resume_glossary_batches` exists precisely because a restart has
    to pick up stages that finished while the app was gone. Copy that says
    otherwise is a promise the engine does not keep — this file's own tooltip
    made it until session 231."""
    cat = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    for key in ("actions.buildGlossary.title.queued",
                "prose.buildGlossaryHelp.p3"):
        text = cat[key].lower()
        assert "while libyx is open" in text, \
            f"{key} no longer states the one condition on the queue finishing"
        assert "you can close libyx while it runs" not in text, \
            f"{key} promises an unattended run again"


def test_the_start_row_reflows_whole_buttons_instead_of_breaking_labels():
    """Measured in the dev harness: a third action made all three labels wrap
    mid-phrase at 860px and below (row 39px → 62px) while the row itself stayed
    one tidy line of squashed buttons. flex-wrap alone would not fix it — flex
    shrinks before it wraps — so the buttons need flex:none too."""
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    row = css.split(".start-row {", 1)[1].split("}", 1)[0]
    assert "flex-wrap: wrap" in row
    rule = css.split(".start-row > button,", 1)[1].split("}", 1)[0]
    assert "white-space: nowrap" in rule and "flex: none" in rule, \
        "the start row's buttons can be squashed until their labels break again"
