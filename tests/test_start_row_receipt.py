"""The commit-point receipt, and the price on the Preview button.

docs/START_ROW_RECEIPT_UX_INVESTIGATION.md. `renderTranslateSummary` had NO
tests, which is exactly how it kept a shape D-281 invalidated: the Voice & style
row was nested inside the glossary branch, so a voice-only run — the one
configuration where the voice pass is the entire optional bill — got a receipt
that never mentioned it. Everything below exists so that cannot recur silently.
"""
from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
JOBS = (REPO / "app" / "jobs.py").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _fn(src: str, sig: str) -> str:
    """A function's source, from its signature to its closing brace.

    Two things are NOT the body and both bit: the parameter list can hold type
    literals (`opts: { forceRealtime?: boolean } = {}`), and so can the return
    annotation (`: { total: number; ... } | null`). Both sit at paren depth 0 or
    inside the parens, and either one taken as the body yields a green-looking
    extraction of the wrong six words.

    What separates them: a type literal in this file is written inline, so the
    character after its `{` is a space. A function body's `{` is always followed
    by a newline.
    """
    i = src.index(sig)
    parens = 0
    body_start = None
    for k in range(i, len(src)):
        c = src[k]
        if c == "(":
            parens += 1
        elif c == ")":
            parens -= 1
        elif c == "{" and parens == 0 and src[k + 1] == "\n":
            body_start = k
            break
    assert body_start is not None, f"no body brace found after {sig!r}"
    depth = 0
    for k in range(body_start, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise AssertionError(f"unbalanced braces after {sig!r}")


RECEIPT = _fn(TS, "function renderTranslateSummary(")


# ── R1. The bug: a voice-only run's receipt named no paid pass ──────────────

def test_the_voice_row_is_not_nested_in_the_glossary_branch():
    """D-281 measured Pass 1b returning a complete profile from an EMPTY
    glossary, and D-234 measured voice as the EXPENSIVE half ($0.082 against
    ~$0.06). Nested, a voice-only run printed "Glossary: Off" and stopped."""
    # The row that READS THE TOGGLE, exactly once. Two things had to be got
    # right here. Counting every `summary.voiceStyle` is wrong — the reuse
    # branch legitimately has its own voice row saying "reused free" — and
    # depth-counting alone is also wrong, because a mutation that ADDS a nested
    # copy while leaving the original in place keeps the first occurrence at
    # depth zero and sails through. So: the toggle-reading row is the marker,
    # it appears once, and that one is not inside the glossary branch.
    marker = 't("summary.voiceStyle"), deepAnalysisToggle.checked'
    assert RECEIPT.count(marker) == 1, \
        f"expected exactly one toggle-reading Voice & style row, found " \
        f"{RECEIPT.count(marker)} — a nested copy is back"
    glossary_if = RECEIPT.index("if (glossaryToggle.checked)")
    voice_row = RECEIPT.index(marker)
    depth = 0
    for ch in RECEIPT[glossary_if:voice_row]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    assert depth <= 0, \
        "the Voice & style row is nested inside the glossary branch again — a " \
        "voice-only run would bill a pass its own receipt never names"


def test_the_voice_row_reads_its_own_toggle():
    assert "deepAnalysisToggle.checked" in RECEIPT, \
        "the voice row no longer reads the voice toggle"


# ── R2. The receipt is complete ─────────────────────────────────────────────

def test_every_decision_that_changes_the_run_has_a_row():
    """The sweep that fails when a new decision joins the form without reaching
    the recap. Each reader is the SAME getter the submit payload uses, so the
    receipt cannot describe a different run than the one that would start."""
    for reader in ("chapterSelectionSummary(", "effectiveNamePolicy()",
                   "selectedSeriesSeed()", "glossaryToggle.checked",
                   "deepAnalysisToggle.checked", "pendingReuseEpubId",
                   "reviewTranslationToggle.checked"):
        assert reader in RECEIPT, \
            f"the receipt does not read {reader} — that decision is invisible " \
            f"at the moment the user pays for it"


def test_the_chapter_row_quotes_the_existing_owner():
    """Third reader of one string — the Book-card chip and the modal subtitle
    are the other two. A fourth derivation of "84 of 94" is how two surfaces
    end up disagreeing about the same book."""
    assert "chapterSelectionSummary(chapters)" in RECEIPT
    assert "estimateBookChars" not in RECEIPT, \
        "the receipt is re-deriving the selection instead of reading it"


def test_a_reuse_run_does_not_claim_passes_it_will_not_run():
    """Continue/reuse force-locks the toggles ON (setGlossaryReuseLock), so
    reading them printed "On · Claude Sonnet 4.6" for work that is reused free
    — while the glossary section one screen up said the run skips it."""
    assert "const reusing = pendingReuseEpubId != null;" in RECEIPT
    assert 't("summary.reusedFree")' in RECEIPT
    assert EN.get("summary.reusedFree"), "the reuse wording is not in the catalogue"


def test_the_names_row_is_unconditional():
    """The one setting that applies with everything else off — the directive
    reaches the prompt regardless. D-336 made the glossary section's own line
    always carry it; the commit point has the same duty."""
    # Pinned as a TOP-LEVEL statement by its line start. Brace-depth counting
    # cannot see `if (false) rows.push(...)` or `if (policy) rows.push(...)` —
    # a single-line conditional adds no braces, so the depth stays 0 and the
    # row silently stops rendering. The line's own shape is the only thing that
    # distinguishes them.
    assert '\n  rows.push([t("summary.names"),' in RECEIPT, \
        "the names row is no longer an unconditional top-level statement"
    tail = RECEIPT[RECEIPT.index('t("summary.names")'):]
    assert "glossary.summary.namesAuto" in tail, \
        "the default names case has no wording"


def test_the_new_rows_are_catalogue_strings():
    for key in ("summary.chapters", "summary.names", "summary.series",
                "summary.reusedFree"):
        assert key in EN, f"{key} missing from the catalogue"
        assert key in TS, f"{key} is in the catalogue but on no screen"


# ── R3. The Preview button's price ──────────────────────────────────────────

def test_the_preview_badge_is_not_one_chapter_of_translation():
    """The number a first reading suggests, and the reason this needed
    measuring: preview_chapter_job ALSO runs Pass 1a and 1b when they are on,
    priced against the whole book. On the reported book that is a few cents of
    translation against $0.77 of glossary — printing the chapter alone would
    understate the button by more than ten times."""
    fn = _fn(TS, "function renderPreviewCostBadge(")
    assert "est.glossary + est.voice" in fn, \
        "the preview price dropped the one-time passes it actually runs"
    assert "est.translate * share" in fn, \
        "the translate term is no longer scaled to one chapter"


def test_the_preview_badge_never_quotes_the_batch_discount():
    """The preview is always realtime (preview_chapter_job's docstring), so the
    Speed card's half-price must not reach this figure."""
    fn = _fn(TS, "function renderPreviewCostBadge(")
    assert "forceRealtime: true" in fn, \
        "the preview badge inherits the batch discount on a realtime run"
    owner = _fn(TS, "function estimateTotalUsd(")
    assert "const batched = mode === \"batch\" && !opts.forceRealtime;" in owner, \
        "forceRealtime no longer suppresses the discount"


def test_the_preview_threshold_matches_the_backend():
    """PREVIEW_WORD_THRESHOLD is hand-mirrored from select_preview_chapter. The
    repo has shipped a hand-mirrored list that drifted three times; this is the
    gate that stops the fourth."""
    m = re.search(r"const PREVIEW_WORD_THRESHOLD = (\d+);", TS)
    assert m, "the mirrored threshold vanished"
    py = re.search(r"word_threshold: int = (\d+)", JOBS)
    assert py, "select_preview_chapter's threshold vanished"
    assert m.group(1) == py.group(1), (
        f"the frontend predicts the preview chapter with a threshold of "
        f"{m.group(1)} while the job uses {py.group(1)}")


def test_the_prediction_mirrors_the_backend_rule():
    """First translatable chapter over the threshold, else the longest."""
    fn = _fn(TS, "function previewChapterChars(")
    assert "!c.default_skip" in fn, "the prediction ignores the skip defaults"
    assert "c.words >= PREVIEW_WORD_THRESHOLD" in fn, "the threshold rule is gone"
    assert "reduce" in fn, "the longest-chapter fallback is gone"


def test_the_cost_surfaces_refresh_when_the_assessment_lands():
    """Reported from a real build: the Preview badge never appeared. It was
    computed on the file-picked render, seconds BEFORE the assessment returns,
    where the chapter list it needs does not exist yet — and nothing brought the
    cost surfaces back afterwards.

    It was never only the badge. `selectedCharsFactor()` returns 1 with no
    report, so until the user happened to touch a control the run total priced
    every chapter including the apparatus the defaults skip."""
    for fn_name in ("async function runTranslatabilityCheck(",
                    "function showCachedAssessment("):
        fn = _fn(TS, fn_name)
        assert "updateTimeEstimate()" in fn, (
            f"{fn_name} does not refresh the cost surfaces — the Preview badge "
            f"stays hidden and the total ignores the chapter selection")
        # After the report is in hand, not before it: refreshing first would
        # recompute against the same missing data.
        assert fn.index("appendGlossaryCoverage") < fn.index("updateTimeEstimate()"), \
            f"{fn_name} refreshes before the report is applied"


def test_clearing_the_book_blanks_every_cost_surface():
    """Reported from a real build: after removing the book, the option chips
    still read "+$2.02", the box still said "This run will cost about $7.71",
    the Preview badge still showed a price and the long-book tip was still
    there — beside a dropzone with no book in it.

    The idle screen shares translate-layout's left column with file-picked, so
    nothing is repainted on the way out; render()'s idle case already carries a
    comment about this exact trap for the review controls. The fix is that
    updateTimeEstimate's not-file-picked branch blanks what it owns instead of
    hiding one thing and returning."""
    fn = _fn(TS, "function updateTimeEstimate(")
    idle = fn[:fn.index("// Refresh per-model cost/fit marks")]
    for writer in ("annotateModelCards(null)", "appendGlossaryCoverage(null)",
                   "renderOptionCostBadges()", "updateStartBtnState()"):
        assert writer in idle, \
            f"the idle branch does not clear via {writer} — that surface keeps " \
            f"the removed book's figures"
    # And the idle screen has to actually reach it.
    render_fn = _fn(TS, "function render(next: AppState)")
    idle_case = render_fn[render_fn.index('case "idle"'):]
    idle_case = idle_case[:idle_case.index('case "file-picked"')]
    assert "updateTimeEstimate()" in idle_case, \
        "the idle screen never asks for the surfaces to be blanked"


def test_the_cost_box_is_blanked_by_its_own_writer():
    """One owner: updateStartBtnState writes that box, so it clears it. Reaching
    for #start-hint from updateTimeEstimate would be a second writer of a
    surface this file has already had drift on.

    The ownership now runs through `renderStartHint`, which also owns the "?"
    button living INSIDE the chip — a textContent write on the <p> would delete
    it (the D-321 lesson, fourth occurrence). So the invariant is asserted at
    its real boundary: exactly one place in the file reaches for the element,
    and the idle path clears it by calling that place with null.
    """
    fn = _fn(TS, "function updateStartBtnState(")
    head = fn[:fn.index("const provider")]
    assert "renderStartHint(null)" in head, \
        "the cost box is not cleared when there is no book"

    # `"start-hint"` also appears inside `"polish-start-hint"`, which is a
    # different element with its own writer — match the exact lookup.
    lookups = re.findall(r'getElementById\("start-hint"\)', TS)
    assert len(lookups) == 1, (
        f"#start-hint is reached for in {len(lookups)} places; renderStartHint "
        "must be the only one, or the '?' button inside the chip gets deleted "
        "by whichever writer runs last"
    )
    assert 'getElementById("start-hint")' in _fn(TS, "function renderStartHint("), \
        "the one lookup is not inside renderStartHint"


def test_the_preview_badge_survives_translatedom():
    """A bare data-i18n on the button would write textContent and delete the
    badge on the first translation pass — the D-321 lesson, third occurrence."""
    m = re.search(r'<button id="preview-btn"[^>]*>', HTML)
    assert m and "data-i18n" not in m.group(0), \
        "data-i18n is back on the button itself; it must sit on the inner span"
    assert '<span data-i18n="actions.preview">' in HTML
    assert 'id="preview-cost"' in HTML
    assert EN.get("actions.preview.cost"), "the badge has no catalogue string"
