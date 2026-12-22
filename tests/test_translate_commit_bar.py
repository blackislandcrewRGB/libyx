"""The commit bar follows the page down, and its figure shows its arithmetic.

docs/TRANSLATE_VIEW_INTERACTIVITY_UX_INVESTIGATION.md, R1/R2/R3.

The Translate view already told the truth about money — D-321 reduced it to one
surface at the commit point, D-340 made the recap name every billed pass. What
it did not do was ANSWER: the figure sat below five sections and a provider box,
so every control that moved it was on a different screen from the number it
moved, and the number itself was a total with no parts.

Three properties carry this change and none of them is visible in a screenshot:

1. **One estimator.** The receipt, the two Speed cards and the High card all
   quote `estimateTotalUsd`. The moment any of them computes its own figure they
   can disagree, which is the exact bug D-321 spent a session removing one level
   up (`test_cost_surfaces_stay_in_lockstep.py` holds that level).
2. **The what-ifs do not touch the controls.** A Speed card states the price at
   the speed that is NOT selected, and the High card states what High would add
   while Low is selected. Both are read-only overrides passed into the
   estimator; anything that reached for the control instead would move the
   user's settings to price them.
3. **The cards are a view of the select, not a second store.** The reasoning
   control keeps its `<select>` as the sr-only source of truth (the shape
   `#model-select` has under the model cards), so the commit path is unchanged
   and a card click goes through it. Two stores of one value is the shape of
   D-235's dead checkbox and D-249's unreachable control.
"""
from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src" / "styles.css").read_text(encoding="utf-8")
EN = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))


def _fn(src: str, sig: str) -> str:
    """A function's body, by brace matching from its signature.

    Same rule the sibling suites use: the body's opening brace is the first `{`
    that ends a line, because a type literal in this file is written inline.
    """
    start = src.index(sig)
    i = re.search(r"\{[ \t]*\r?\n", src[start:]).start() + start
    depth, j = 0, i
    while j < len(src):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return src[i:j]


# ── 1. The bar ──────────────────────────────────────────────────────────────

def test_the_bar_sticks_only_when_there_is_something_to_commit():
    """The idle screen's row is an empty strip of disabled buttons; pinning it
    would put chrome over the dropzone. The class is written on both branches of
    the one function that already asks "is a book loaded?", so the two answers
    cannot drift."""
    assert ".start-row.is-committing {" in CSS
    rule = CSS.split(".start-row.is-committing {", 1)[1].split("}", 1)[0]
    assert "position: sticky" in rule and "bottom: 0" in rule

    fn = _fn(TS, "function updateStartBtnState(")
    # The guard branch returns; everything after that `return;` is the
    # file-picked path.
    guard, rest = fn.split("return;\n  }", 1)
    assert "setCommitBarSticky(false)" in guard, \
        "the idle branch does not unpin the row"
    assert "setCommitBarSticky(true)" in rest, \
        "the file-picked path never pins the row"


def test_the_bar_is_found_through_the_translate_layout():
    """There are three `.start-row`s in index.html — translate, the preview
    config screen, and polish. A bare class lookup would find whichever comes
    first in the document, and two of them belong to other state machines."""
    assert HTML.count('<div class="start-row">') == 3, \
        "the number of start rows moved; re-check the scoping below"
    fn = _fn(TS, "function setCommitBarSticky(")
    assert '"#translate-layout .start-row"' in fn, \
        "the sticky class is applied through an unscoped lookup"


def test_the_receipt_is_last_in_the_row():
    """Two sibling suites read this row as
    `split('<div class="start-row">')[1].split('</div>')[0]` to assert which
    buttons live in it. Anything carrying a `</div>` before the buttons
    truncates what they see, and they would pass or fail for reasons unrelated
    to their subject."""
    row = HTML.split('<div class="start-row">', 1)[1].split("</div>", 1)[0]
    for wanted in ('id="start-hint"', 'id="preview-btn"',
                   'id="build-glossary-btn"', 'id="start-btn"', 'id="advanced-btn"'):
        assert wanted in row, f"{wanted} fell outside the readable part of the row"
    assert row.index('id="start-hint-receipt"') > row.index('id="advanced-btn"'), \
        "the receipt moved ahead of the buttons; the sibling suites go blind"


# ── 2. The figure, and what it is made of ───────────────────────────────────

def test_the_figure_is_the_control_and_keeps_its_one_writer():
    """#start-hint-text is a button now. It keeps its id, so renderStartHint is
    still the only thing that writes it (pinned next door in
    test_start_row_receipt.py), and the caret is a CSS pseudo-element so no
    textContent write can delete it — the D-321 lesson from the other side."""
    m = re.search(r'<button[^>]*id="start-hint-text"[^>]*>', HTML)
    assert m, "the cost figure is no longer a button"
    assert 'aria-controls="start-hint-receipt"' in m.group(0)
    assert "data-i18n" not in m.group(0), \
        "a bare data-i18n here would overwrite the figure on every translateDOM"
    assert ".start-hint-figure::after" in CSS, \
        "the caret is markup again; a textContent write will delete it"


def test_a_branch_with_no_figure_has_no_breakdown_to_open():
    """A blocker ("add an API key") and a free run have no lines. The same
    condition that stops offering the "?" stops the figure being a control, so
    the two cannot drift into a button that opens an empty panel."""
    fn = _fn(TS, "function renderStartHint(")
    assert 'span.classList.toggle("is-static", !opts.showInfo)' in fn
    assert "if (!opts.showInfo) setCostReceiptOpen(false)" in fn, \
        "an open receipt survives a switch to a branch that quotes no figure"


def test_the_receipt_reads_the_estimate_it_is_handed():
    """It is passed the same `est` the chip is about to quote. The single
    exception is the reasoning what-if, which is the SAME estimator asked the
    same question with one input overridden — see the next test."""
    fn = _fn(TS, "function renderCostReceipt(")
    calls = re.findall(r"estimate(?:Total|JobCost)Usd\(", fn)
    assert len(calls) == 1, (
        f"renderCostReceipt makes {len(calls)} estimator calls; exactly one is "
        "allowed (the reasoning what-if) and every other figure must come from "
        "the `est` argument"
    )
    # One call, two what-ifs: OpenAI High or Gemini 3.8 Flash's raised level
    # (D-684). A model is in at most one family, so one question is enough.
    assert '{ geminiThinking: "low" } : { openaiHigh: false })' in fn


def test_the_reasoning_line_is_a_difference_not_a_percentage():
    """`est.translate` at High minus `est.translate` at Low. A share of the
    TOTAL would silently include the glossary, voice and review lines, which
    reasoning does not touch — the same error D-321 §5 removed from the model
    cards, where a per-card price was quoting a glossary the card would not
    use."""
    fn = _fn(TS, "function renderCostReceipt(")
    assert "est.translate - withoutThinking.translate" in fn, \
        "the reasoning share is no longer the difference of two translate lines"
    assert "openaiReasoningHighFitsModel(model)" in fn, \
        "the line would show on a model that silently runs at Low"


def test_a_pass_that_is_off_gets_no_line():
    """D-336: a line that is always present says nothing when it is present. An
    "Auto-glossary $0.00" row would be four words of noise on the majority of
    runs, since the option ships off (D-303)."""
    fn = _fn(TS, "function renderCostReceipt(")
    for part in ("glossary", "voice", "review"):
        assert f"if (est.{part} > 0)" in fn, \
            f"the {part} line is rendered unconditionally"


def test_batch_is_a_rate_not_a_line_item():
    """The lines above it are already quoted at the discounted rate. A
    "−$0.63" row would invite the reader to subtract it a second time."""
    fn = _fn(TS, "function renderCostReceipt(")
    batch = fn[fn.index('if (mode === "batch")'):]
    assert 'estimate.receipt.batchApplied' in batch[:400]
    assert "already applied" in EN["estimate.receipt.batchApplied"], \
        "the Batch line stopped saying the discount is already in the numbers"


# ── 3. Money at the control ─────────────────────────────────────────────────

def test_the_speed_cards_price_the_run_twice_instead_of_halving_it():
    """Halving would be wrong by a knowable amount: the glossary and voice
    passes run in realtime inside a batch job and take no discount, so on a run
    with both options on the discount lands on a fraction of the bill."""
    fn = _fn(TS, "function renderSpeedCardTotals(")
    assert 'estimateTotalUsd({ asSpeed: "batch" })' in fn
    assert 'estimateTotalUsd({ asSpeed: "realtime" })' in fn
    assert "* 0.5" not in fn and "/ 2" not in fn, \
        "one Speed card's figure is derived from the other's"


def test_a_blocked_batch_card_stops_quoting_a_price():
    """The block reason has already replaced its sales copy; a figure underneath
    would be the one part of the pitch that survived."""
    fn = _fn(TS, "function renderSpeedCardTotals(")
    assert "modeBatch.disabled" in fn, \
        "a batch card the provider cannot honour still quotes a price"


def test_the_high_card_prices_the_level_it_is_not_set_to():
    """The point of the figure is to answer "what would this cost me?" BEFORE
    the switch. Both sides come from the estimator with the level overridden —
    nothing here reads or moves the control to find out."""
    fn = _fn(TS, "function renderReasoningCostBadge(")
    assert "estimateTotalUsd({ openaiHigh: true })" in fn
    assert "estimateTotalUsd({ openaiHigh: false })" in fn
    assert "openaiReasoningInlineSelect.value =" not in fn, \
        "the badge moves the control to price it"
    assert "openaiReasoningHighFitsModel(model)" in fn, \
        "the badge would quote a level this model silently downgrades"


def test_the_override_actually_reaches_the_multiplier():
    """A parameter that is threaded but never read is the quiet version of this
    whole feature failing — every what-if would return the committed price and
    every delta would be zero."""
    assert ("openaiHighOverride ?? (openaiReasoningEffective() === \"high\")"
            in TS), "the reasoning override no longer reaches thinkingOutputMult"


def test_the_what_ifs_do_not_disturb_the_preview_flag():
    """`forceRealtime` means "this job never goes to the queue" (the Preview
    button); `asSpeed` means "price it as if the card said this". Collapsing
    them would give one flag two meanings on surfaces that need them apart."""
    fn = _fn(TS, "function estimateTotalUsd(")
    assert 'const batched = mode === "batch" && !opts.forceRealtime;' in fn, \
        "the Preview button's flag was rewritten"
    assert 'opts.asSpeed != null ? opts.asSpeed === "batch" : batched' in fn


def test_the_estimate_options_object_stays_on_one_line():
    """Two sibling suites find `estimateTotalUsd`'s body by "the first `{` that
    ends a line", on the stated grounds that a type literal here is written
    inline. A wrapped parameter type makes them extract the TYPE instead of the
    body — both failed on the first draft of this change, one of them vacuously.
    """
    sig = TS.index("function estimateTotalUsd(opts:")
    first_line = TS[sig:TS.index("\n", sig)]
    assert first_line.count("{") == first_line.count("}"), \
        "the options type wrapped across lines; two sibling suites go blind"


# ── 4. The cards are a view of the select ───────────────────────────────────

def test_the_reasoning_select_survives_as_the_source_of_truth():
    """sr-only, like #model-select under the model cards. Every existing owner
    keeps reading and writing `.value`, so the cards add a surface and change no
    wiring."""
    m = re.search(r'<select id="openai-reasoning-inline-select"[^>]*>', HTML)
    assert m, "the reasoning select is gone; its owners write into nothing"
    assert 'class="sr-only"' in m.group(0) and 'aria-hidden="true"' in m.group(0)
    assert 'id="openai-reasoning-inline-cards"' in HTML
    # The commit path is still the select's own change handler.
    assert "openaiReasoning = loadOpenaiReasoningFrom(openaiReasoningInlineSelect.value);" in TS


def test_a_card_click_goes_through_the_select():
    """Not a second commit path. The card knows which value was picked; the
    select's handler knows how to load, save, re-note and re-estimate it."""
    block = TS.split("#openai-reasoning-inline-cards input[type=\"radio\"]", 2)[2]
    block = block[:block.index("}));")]
    assert "openaiReasoningInlineSelect.value = radio.value;" in block
    assert 'dispatchEvent(new Event("change"))' in block


def test_the_cards_are_resynced_when_the_committed_level_is_restored():
    """applyInlineProviderOptions is what puts the stored level back on screen —
    on boot, and on every model change. A card left checked from the previous
    model is a control lying about what will run."""
    fn = _fn(TS, "function applyInlineProviderOptions(")
    assert "syncReasoningCards();" in fn
    assert "renderConcurrencyCards(shown);" in fn


def test_the_concurrency_cards_are_built_from_the_filtered_options():
    """How many answers exist is per provider (CHAPTER_CONCURRENCY_CAPS), and
    `fitConcurrencySelect` has already applied that cap one line above the call.
    Hand-written cards filtered separately would be the second copy of a cap —
    the hand-mirrored-list failure D-523 and D-525 are named after."""
    fn = _fn(TS, "function renderConcurrencyCards(")
    assert "chapterConcurrencyInlineSelect.options" in fn, \
        "the cards no longer read the options the cap left behind"
    assert "chapterConcurrencyInlineSelect.value = input.value;" in fn


def test_the_card_labels_are_their_own_strings():
    """Not the option text sliced at its em dash: "One at a time — the default"
    splits cleanly in English and in none of the other 41 catalogues, where the
    dash may not be there at all."""
    for n in ("1", "2", "4", "8"):
        assert EN.get(f"adv.chapterConcurrency.card.{n}"), n
    fn = _fn(TS, "function renderConcurrencyCards(")
    assert '.split("—")' not in fn and ".split(' — ')" not in fn


# ── 5. The chapter strip ────────────────────────────────────────────────────

def test_the_strip_repaints_on_the_same_signal_as_the_chip():
    """They are the same selection. Missing this leaves a picture of the old
    selection under a caption describing the new one."""
    fn = _fn(TS, "function syncChapterUI(")
    assert "renderChapterStrip(" in fn, \
        "the strip goes stale the moment a chapter is ticked in the picker"
    assert "chapter-chip-sub" in fn, "the chip's own refresh went missing"


def test_the_strip_says_when_it_is_showing_only_part_of_the_book():
    """Median section count in the measured library is 31 and p90 is 108, so the
    cap is reached by real books. A strip that silently stopped would read as a
    72-section book."""
    fn = _fn(TS, "function renderChapterStrip(")
    assert "CHAPTER_STRIP_MAX_TILES" in fn
    assert "chapterStrip.more" in fn
    assert EN.get("chapterStrip.more"), "the overflow tile has no catalogue string"


def test_the_strip_is_not_a_second_picker():
    """Three states and no more. Everything a chapter can BE — its prior state,
    a redo, what discarding it costs — stays in the modal the tiles open."""
    fn = _fn(TS, "function renderChapterStrip(")
    assert fn.count("cs-skip") == 1 and fn.count("cs-on") == 1 and fn.count("cs-reused") == 1
    assert "setRowSelected" not in fn, \
        "the strip can change the selection; it is a summary, not a picker"
    assert "openChapterPickerAt" in fn


def test_the_strip_stays_out_of_the_tab_order():
    """Up to 72 tiles between the Book card and the next control. Every fact the
    strip carries is in the chip's sentence directly below it, and the picker is
    one stop away from that chip."""
    fn = _fn(TS, "function renderChapterSelectionPanel(")
    assert 'strip.setAttribute("aria-hidden", "true")' in fn
    tile_fn = _fn(TS, "function renderChapterStrip(")
    assert "tabIndex = -1" in tile_fn


def test_a_tile_opens_the_picker_at_its_own_chapter():
    """A tile that opened the modal at the top would make the reader find the
    chapter they had just pointed at."""
    assert 'row.dataset.chapterOrder = String(entry.order);' in TS, \
        "the picker rows lost the anchor the strip finds them by"
    fn = _fn(TS, "function openChapterPickerAt(")
    assert 'data-chapter-order=' in fn


# ── 6. Copy ─────────────────────────────────────────────────────────────────

def test_the_new_strings_are_in_the_english_catalogue():
    for key in ("estimate.receipt.heading", "estimate.receipt.translate",
                "estimate.receipt.reasoning", "estimate.receipt.glossary",
                "estimate.receipt.voice", "estimate.receipt.review",
                "estimate.receipt.batch", "estimate.receipt.batchApplied",
                "estimate.receipt.total", "estimate.receipt.foot",
                "estimate.receipt.more", "estimate.receipt.aria",
                "speed.card.thisBook",
                "adv.openaiReasoning.card.off.title",
                "adv.openaiReasoning.card.low.title",
                "adv.openaiReasoning.card.high.title",
                "adv.openaiReasoning.card.high.cost",
                "adv.openaiReasoning.group.aria",
                "adv.chapterConcurrency.group.aria",
                "chapterStrip.more"):
        assert EN.get(key), f"missing catalogue string: {key}"


def test_the_high_card_keeps_the_measured_sentence():
    """D-547 measured 41.6% of billed output as hidden thinking on a whole book.
    The card carries that figure; the price badge beside it is what it comes to
    on the book in front of the reader. Neither replaces the other."""
    meta = EN["adv.openaiReasoning.card.high.meta"]
    assert "42%" in meta, "the measured share left the card"
    assert "$" not in meta, \
        "a dollar figure hardcoded into the card copy — it belongs in the badge"


def test_the_receipt_states_the_error_bar_where_the_arithmetic_is_read():
    """The chip states a figure to act on; this panel is where "how sure is
    this?" is being asked."""
    assert "20%" in EN["estimate.receipt.foot"]


# ── 4. The commit line answers the other three questions ────────────────────
#
# Cost was answered six ways and the rest not at all: how long it takes, what a
# mid-run failure costs, what is irreversible
# (docs/investigations/translate-redesign.md §0.2). The label, the figure and
# the two notes below it are that answer, and these hold the properties that
# make it safe rather than merely present.

def test_the_commit_line_is_four_spans_in_one_paragraph():
    """No div may join them. Two sibling suites read this row as
    `split('<div class="start-row">')[1].split('</div>')[0]`, so a nested div
    truncates what they can see and every assertion about which buttons live in
    the row starts passing or failing for an unrelated reason."""
    p = re.search(r'<p id="start-hint".*?</p>', HTML, re.S)
    assert p, "the commit line is no longer one paragraph"
    block = p.group(0)
    assert "<div" not in block, "a div inside the hint blinds the row's readers"
    for wanted in ('id="start-hint-label"', 'id="start-hint-text"',
                   'id="start-hint-forecast"', 'id="start-hint-safety"'):
        assert wanted in block, f"{wanted} is not in the commit line"


def test_the_label_appears_only_where_there_is_a_figure_to_label():
    """"THIS RUN" over "Add an API key in Settings first" would be labelling a
    refusal as a price. Gated on the same `showInfo` the caret and the "?" are,
    read the same way, so the three cannot drift apart."""
    fn = _fn(TS, "function renderStartHint(")
    assert 'label.hidden = !opts.showInfo' in fn, \
        "the label is gated on something other than 'this branch has a figure'"


def test_a_branch_with_no_figure_still_says_how_long_and_what_a_stop_keeps():
    """The two notes are hidden by EMPTINESS, not by the figure's branch: a run
    quoted as "free" or as "cost varies by model" has no error bar and still has
    a duration, and still keeps its chapters."""
    fn = _fn(TS, "function renderStartHint(")
    assert "forecast.hidden = !opts.forecast" in fn
    assert "safety.hidden = !opts.safety" in fn
    body = _fn(TS, "function updateStartBtnState(")
    # Every branch that reaches a run — free, priced, unpriced — carries them;
    # the blocker branch is the one that must not.
    assert body.count("commitSafetyNote()") == 3, (
        "one of the three run branches stopped saying what a stop keeps "
        "(or the blocker branch started)"
    )
    assert body.count("commitForecastNote(") == 3


def test_only_a_branch_with_a_figure_claims_an_error_bar():
    """"about ±20%" beside "Cost varies by model" is an error bar on a number
    that is not there."""
    body = _fn(TS, "function updateStartBtnState(")
    assert body.count("commitForecastNote({ spread: true })") == 1, \
        "the spread is claimed by more than the one branch that quotes a figure"
    assert body.count("commitForecastNote({ spread: false })") == 2


def test_the_duration_is_history_and_refuses_a_small_sample():
    """`time_by_mode` is an average per BOOK per mode over the user's own runs.
    It cannot forecast THIS book — a novella and an omnibus are averaged
    together in it — so the line reports history, and says nothing at all below
    a sample that would read as a measurement without being one."""
    fn = _fn(TS, "function pastRunsNote(")
    assert "books < MIN_TIMED_BOOKS" in fn, "the sample-size floor is gone"
    assert "MIN_TIMED_BOOKS = 3" in TS
    # Batch is one named mode and realtime is everything else. Two eras of the
    # app wrote two different words for the same thing ("standard", "realtime"),
    # so matching realtime BY NAME silently drops half a library.
    assert '(r.mode === "batch") === batched' in fn, \
        "realtime is being matched by name instead of as 'not batch'"
    assert '"realtime"' not in fn and '"standard"' not in fn


def test_the_timings_are_read_once_and_can_never_break_the_button():
    """Shaped like `refreshTranslateBalance`: cached in a module global, the one
    writer called when it lands. `updateStartBtnState` is synchronous and runs
    on every control change, so it cannot await anything."""
    fn = _fn(TS, "async function refreshTranslateTimings(")
    assert "if (translateTimingsAsked) return" in fn, "asked on every render"
    assert "catch" in fn, "a stats failure can break the commit line"
    assert "updateStartBtnState()" in fn


def test_the_safety_sentence_is_the_one_the_pipeline_can_keep():
    """Both halves were read out of the engine rather than assumed. Chapters are
    written one file at a time and the resume-skip is `xhtml_path.exists()` on
    both paths, so "kept and reused free" is true of a failure, a cancel and a
    quit. Batch carries the second clause because the provider bills for what it
    finishes once the book is sent."""
    for key in ("start.hint.safetyRealtime", "start.hint.safetyBatch",
                "start.hint.label", "start.hint.amount", "start.hint.amountRange",
                "start.hint.spread", "start.hint.batchBound",
                "start.hint.pastBatch_other", "start.hint.pastRealtime_other",
                "job.stat.spentOfQuote"):
        assert EN.get(key), f"missing catalogue string: {key}"
    assert "provider" in EN["start.hint.safetyBatch"], \
        "the batch sentence stopped naming what happens once the book is sent"
    jobs = (REPO / "app" / "jobs.py").read_text(encoding="utf-8")
    assert "xhtml_path.exists()" in jobs, (
        "the resume-skip this sentence promises is not in the pipeline any more"
    )


# ── 5. One filled action per screen ─────────────────────────────────────────

def test_every_terminal_screen_names_exactly_one_primary():
    """A recoverable failure offered two filled accent buttons side by side —
    "Recover in Library →" and "Start over" — while the hint above named one
    next step. The buttons have to agree with the words."""
    render = _fn(TS, "function render(next: AppState)")
    for case in ('case "completed"', 'case "failed"', 'case "cancelled"'):
        i = render.index(case)
        branch = render[i:i + 4000]
        assert "setResultPrimary(" in branch, f"{case} sets no primary"
    fn = _fn(TS, "function setResultPrimary(")
    assert 'btn.classList.toggle("btn-primary", isPrimary)' in fn
    assert 'btn.classList.toggle("btn-secondary", !isPrimary)' in fn, \
        "a button demoted from primary keeps no class at all"
    # The one that must never be the default action on a screen that has any
    # other: it throws the result away and, on a recoverable failure, re-pays.
    assert 'setResultPrimary(next.outputPath ? "reveal-btn" : "restart-btn")' in TS
    assert '!goToLibraryBtn.hidden ? "go-to-library-btn"' in TS


# ── 6. The running screen states the quote it was started on ────────────────

def test_the_running_spend_is_read_against_the_quote():
    """The figure the user agreed to was on the screen they pressed Start on and
    nowhere after it, so the spend had nothing to be read against until it
    passed 1.25x and turned amber. That threshold is right for an ALARM and
    useless as an answer to "am I on track"."""
    fn = _fn(TS, "function updateLiveMeta(")
    assert 't("job.stat.spentOfQuote"' in fn
    assert "{{quote}}" in EN["job.stat.spentOfQuote"]
    # …and the alarm still reads the ceiling, not the point (D-534).
    assert "OVER_ESTIMATE_FACTOR" in fn


def test_both_modes_get_the_strip_and_only_one_spend_line():
    """The strip was realtime-only, so a batch run's spend stayed in the 148px
    identity column — where its label and its figure landed on two lines, on
    every batch run."""
    fn = _fn(TS, "function initJobProgress(")
    assert "runStatsOn = true" in fn, "the strip is realtime-only again"
    assert ".is-journey .progress-cost { display: none; }" in CSS, \
        "the batch run shows its spend twice"
    assert ".is-runlive .chapter-current-label { display: none; }" in CSS, \
        "the realtime run names the current chapter twice"
    # The elapsed clock differs per mode and the two are not interchangeable.
    paint = _fn(TS, "function paintRunStats(")
    assert "currentJobIsBatch ? jobStartedAt : realtimeStartedAt" in paint
    # An ETA extrapolated from a rate is meaningless when nothing is landing.
    assert "currentJobIsBatch || realtimeStartedAt == null ? null" in paint
