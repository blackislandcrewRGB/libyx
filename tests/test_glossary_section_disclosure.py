"""Glossary, names & style: the collapsed section, its summary line, and the
one rule Minimalism may not break.

The section holds five optional settings that used to be scattered across both
columns of the Translate view. Collapsing them behind one disclosure is only
safe because two other things are true, and both are the kind of thing that
goes quietly wrong:

  1. **The summary line tells the truth.** A closed section that hides its own
     state is worse than the sprawl it replaced — the user would have to open it
     to find out what it is doing. The line therefore names every non-default
     choice, and it is composed from t() fragments rather than built as an
     English string (D-319 found a hardcoded label table in renderVoiceProfile
     that no catalogue sweep could see, because the strings were tuples).

  2. **Minimalism cannot hide the way in.** `body.is-minimal` strips help
     buttons, descriptions and hints app-wide. With the section shipping
     closed, hiding its opener would leave a Minimalism user with a header they
     cannot open and five settings they cannot reach. Same for the one line
     under a disabled card saying what would enable it: dimmed, unexplained and
     un-openable is the worst state a control can be in.

The sweeps here are text-level over index.html / main.ts / styles.css, which is
this repo's idiom for frontend invariants — there is no DOM harness, and the
failure mode being guarded against is "someone edits one of the three files and
not the others".
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src/styles.css").read_text(encoding="utf-8")
EN = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))


def _fn(src: str, header: str) -> str:
    start = src.index(header)
    return src[start:src.index("\n}", start)]


# ── 1. The disclosure ───────────────────────────────────────────────────────

def test_the_section_ships_closed():
    """aria-expanded=false in the markup, and the boot read defaults to closed.
    A section that ships open on first paint and then collapses is a flash of
    the thing the collapse exists to avoid."""
    btn = HTML[HTML.index('id="glossary-disclosure-btn"'):][:400]
    assert 'aria-expanded="false"' in btn, \
        "the disclosure button no longer ships in the closed state"


def test_the_stored_value_is_read_three_ways():
    """absent → closed (the new default) · "0" → open · "1" → closed.

    The key is the old Minimize button's (libyx.glossaryCompact), reinterpreted
    rather than migrated: it used to mean "descriptions hidden" and now means
    "section closed", which is a strictly stronger reading of the same wish.
    The discipline that matters is the middle case — someone who pressed
    "Show more" expressed a preference for MORE, and flipping the default must
    not overwrite it. `=== "1"` (the old reading) would collapse that case into
    the default and lose it, so the test pins the `!== "0"` form."""
    call = re.search(r"applyGlossaryDisclosure\(localStorage\.getItem\("
                     r"LS_KEY_GLOSSARY_COMPACT\) ([!=]==) \"0\"\)", TS)
    assert call, (
        "the boot read of the disclosure state is gone or reshaped — it must be "
        '`!== "0"`, so that a missing key means closed and an explicit "0" '
        "means the user asked for it open")
    assert call.group(1) == "!==", "an explicit \"0\" no longer keeps the section open"


def test_the_disclosure_is_not_the_density_button():
    """.section-collapse-btn is hidden by Minimalism, legitimately: it only hid
    descriptions, and Minimalism is already hiding those. Reusing that class
    for a control that is the ONLY route to five settings would ship the family
    closed with no way in."""
    btn = HTML[HTML.index('id="glossary-disclosure-btn"'):][:400]
    assert "section-collapse-btn" not in btn, \
        "the disclosure uses the Minimalism-hidden density class"
    assert "disclosure-btn" in btn


def test_the_disclosure_label_is_not_on_the_button_itself():
    """applySpec writes textContent for a bare data-i18n key, which would wipe
    the chevron <svg> out of the button on the first translateDOM()."""
    btn_open = HTML.index('id="glossary-disclosure-btn"')
    btn = HTML[btn_open:HTML.index("</button>", btn_open)]
    head = btn[:btn.index(">")]
    assert "data-i18n" not in head, \
        "data-i18n is on the disclosure button — translateDOM would delete its icon"
    assert 'id="glossary-disclosure-label" data-i18n=' in btn, \
        "the disclosure label span lost its data-i18n"


# ── 2. The summary line ─────────────────────────────────────────────────────

def test_every_setting_in_the_section_reaches_the_summary():
    """The sweep that fails when a seventh control joins the section without a
    clause. Each reader below is the SAME getter the submit payload uses, so
    the line cannot describe a different run than the one that would start."""
    fn = _fn(TS, "function renderGlossarySummary(")
    for reader in ("glossaryToggle.checked", "deepAnalysisToggle.checked",
                   "selectedSeriesSeed()", "effectiveNamePolicy()",
                   "reviewBeforeTranslateToggle.checked",
                   "effectiveGlossaryFastModel()"):
        assert reader in fn, \
            f"the summary line does not read {reader} — that setting is invisible " \
            f"while the section is closed"


def test_the_summary_is_composed_from_catalogue_fragments():
    """Not a constructed English string, and not a module-level label table.
    D-319: renderVoiceProfile built visible text from a tuple array that no
    catalogue sweep could see. Module-level tables have a second problem — they
    are evaluated once at load, so they freeze the boot language.

    The line renders as chips rather than a joined sentence now, so what is
    pinned is the rule, not the join: every part still originates in the
    catalogue, and the renderer is still the single exit."""
    fn = _fn(TS, "function renderGlossarySummary(")
    assert "renderSummaryChips(glossarySummaryEl, parts)" in fn, \
        "the summary no longer ends in the chip renderer"
    # Every pushed value is a t() lookup or a model label, never a literal.
    for push in re.findall(r"parts\.push\(([^\n]*)", fn):
        assert 't("' in push or "labelForModelValue" in push, \
            f"the summary pushes a non-catalogue string: {push.strip()}"


def test_the_chips_never_take_a_string_as_markup():
    """The chip labels come from a 42-language catalogue and one of them
    interpolates a book title the user did not write."""
    fn = _fn(TS, "function renderSummaryChips(")
    assert "innerHTML" not in fn, "the chip renderer assigns innerHTML"
    assert "textContent" in fn, "the chip renderer stopped writing textContent"


def test_the_chip_price_is_read_from_the_badge_that_owns_it():
    """Not a second estimate call. D-321 §2: one total rendered from two places
    showed $3.03 on one surface and $2.73 on the other. Reading the badge also
    inherits the harder judgement it already makes — an unpriced model
    (OpenRouter, a custom endpoint) has no figure to quote, and `hidden` is how
    renderOptionCostBadges says so."""
    fn = _fn(TS, "function summaryChipCost(")
    assert "estimateTotalUsd" not in fn and "estimateJobCostUsd" not in fn, \
        "the chip cost re-estimates instead of quoting the badge"
    assert "el.hidden" in fn, \
        "the chip cost ignores the badge's hidden state — it would quote a " \
        "price for an unpriced model"
    # …and it must refresh when the badge does, or a chip quotes a stale figure.
    badges = _fn(TS, "function renderOptionCostBadges(")
    assert "renderGlossarySummary();" in badges, \
        "the badges no longer refresh the chips that quote them"


def test_the_all_default_line_states_the_names_policy():
    """Names is the one setting here that applies with everything else off — the
    directive reaches the translation prompt regardless. A closed section that
    left it unmentioned would hide an always-active setting, which is worse than
    the scattered layout this replaces."""
    fn = _fn(TS, "function renderGlossarySummary(")
    tail = fn[fn.index("if (parts.length === 0)"):]
    assert 't("glossary.summary.off")' in tail
    assert 't("glossary.summary.namesAuto")' in tail
    assert EN["glossary.summary.off"] == "Off"
    assert EN["glossary.summary.namesAuto"] == "names judged by the translator"


def test_every_summary_key_is_in_the_catalogue():
    fn = _fn(TS, "function renderGlossarySummary(")
    keys = set(re.findall(r't\("(glossary\.summary\.[^"]+)"', fn))
    assert keys, "no summary keys found — did the function move?"
    missing = sorted(k for k in keys if k not in EN)
    assert not missing, f"summary fragments render as raw keys: {missing}"


def test_the_summary_survives_a_programmatic_restore():
    """restoreLastRunToggles assigns .checked directly, which fires no change
    event. Without a render after the restores, a returning user reads the
    defaults' summary over their own settings."""
    boot = TS[TS.index("restoreLastRunSettings();"):]
    boot = boot[:boot.index("// ── Boot key statuses")]
    assert "renderGlossarySummary();" in boot, \
        "nothing renders the summary after the boot restores"


def test_the_naming_radios_have_a_listener():
    """They had none before the section collapsed — nothing on screen depended
    on the value, because it was only read at submit time. The summary depends
    on it now."""
    assert re.search(r"input\[name=\"name-policy\"\][^\n]*\n\s*\.forEach\(radio => "
                     r"radio\.addEventListener\(\"change\", renderGlossarySummary\)",
                     TS), \
        "the name-policy radios no longer refresh the summary line"


# ── 3. Enablement hints ─────────────────────────────────────────────────────

def test_the_enable_hint_sits_outside_the_card_it_explains():
    """A disabled .option-card is at 50 % opacity. The one line that has to stay
    readable cannot be inside it."""
    for card_id, hint_id in (("review-before-translate-card", "review-enable-hint"),
                             ("series-option-card", "series-enable-hint")):
        card_open = HTML.index(f'id="{card_id}"')
        card_close = HTML.index("</label>", card_open)
        hint = HTML.index(f'id="{hint_id}"')
        assert hint > card_close, \
            f"#{hint_id} is inside the card it explains — it inherits the dimming"


def test_the_enable_hint_is_shown_by_the_disabled_state_itself():
    """CSS on `:has(input:disabled)`, so there is no JS flag saying "is it
    disabled" that can drift from the one that sets it.

    There are two selectors, because the two hints sit at different distances
    from their card: the series hint is the card's next sibling, while the
    review hint moved one level out when the family grid split each peer into
    label / card / tail rows (a line of text under the card inside the shared
    card row shortened the card by its own height). Both still read
    `input:disabled` off the card — which is the property under test. Asserted
    per hint rather than on one literal selector string, so the rule may be
    re-expressed but not replaced by a JS flag."""
    # Comments stripped first: the rule's own comment explains both forms in
    # prose, and prose has commas in it.
    css = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
    rule = re.search(r"([^{}]*?)\{\s*display: block;\s*\}",
                     css[css.index(".option-card:has(input:disabled)"):])
    assert rule, "the enable-hint display rule is gone"
    selectors = [s.strip() for s in rule.group(1).split(",")]
    assert all("input:disabled" in s for s in selectors), \
        f"a selector shows the hint without reading the card's disabled state: {selectors}"

    # The series hint, adjacent to its card.
    assert any(re.fullmatch(r"\.option-card:has\(input:disabled\) \+ \.enable-hint", s)
               for s in selectors), \
        "the adjacent-sibling form is gone — the series hint has no rule"
    # The review hint, one level out, still keyed on the card and not on the
    # wrapper's own state (`.option-group-card:disabled` would be meaningless).
    assert any(s.startswith(".option-group-card:has(.option-card input:disabled)")
               and s.endswith(".enable-hint:first-child") for s in selectors), \
        "the review hint is no longer driven by its card's disabled state"


def test_the_hint_names_the_reason_that_applies():
    """Two ways each control can be unavailable, and they are different facts.
    'Choose a book first' is wrong on a reuse run, which has a book."""
    review = _fn(TS, "function applyReviewBeforeState(")
    assert '!fresh ? "glossary.needsBook" : "glossary.review.needs"' in review, \
        "the review hint no longer distinguishes 'no book' from 'no prerequisite'"
    assert 'reusing ? "glossary.series.needsFresh" : "glossary.needsBook"' in TS, \
        "the series hint no longer distinguishes a reuse run from an empty screen"
    for key in ("glossary.needsBook", "glossary.review.needs",
                "glossary.series.needsFresh"):
        assert key in EN, f"{key} renders as a raw key"


def test_the_shared_no_book_reason_is_stated_once():
    """Both cards in the Review & reuse column disable for the same reason on an
    empty screen, and each carried its own copy of it — two greyed cards 20px
    apart, each separately saying "Choose a book first." That is the section's
    first impression on a fresh app.

    Suppressed from applyReviewBeforeState, which is the function that knows
    `fresh`; the series hint's OTHER reason (a reuse run) has to keep showing,
    so the class may only be driven by that term."""
    review = _fn(TS, "function applyReviewBeforeState(")
    assert 'seriesEnableHint.classList.toggle("is-duplicate-reason", !fresh)' in review, \
        "the duplicate no-book hint is back, or is driven by something other " \
        "than the term that makes it a duplicate"
    css = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
    hide = re.search(r"([^{}]*is-duplicate-reason[^{}]*)\{\s*display: none;\s*\}", css)
    assert hide, "the suppressing rule no longer hides the hint"
    selectors = [s.strip() for s in hide.group(1).split(",")]
    # Specificity, not source order. This was shipped once as a bare
    # `.enable-hint.is-duplicate-reason` and silently did nothing: `:has()` takes
    # the specificity of its argument, so the show-rule scores (0,3,1) against
    # the short form's (0,2,0) and wins wherever it sits. Each suppressing
    # selector must therefore be one of the show-selectors plus the class.
    for base in (".option-card:has(input:disabled) + .enable-hint",
                 ".option-group-card:has(.option-card input:disabled) "
                 "+ .option-group-rest > .enable-hint"):
        assert any(s.startswith(base) and "is-duplicate-reason" in s
                   for s in selectors), \
            f"no suppressing selector outranks the show-rule '{base}' — a bare " \
            f".enable-hint.is-duplicate-reason loses to it on specificity"
    assert hide.start() > css.index(".option-card:has(input:disabled) + .enable-hint"), \
        "the suppressing rule sits above the rule it ties with on specificity"


def test_no_hint_in_this_section_points_with_a_direction():
    """"Worth a strong model, unlike the extraction ABOVE" — but the two peers
    sit side by side from 1000px up, so the word was true only in the narrow
    stack. It dated from when Voice & style was its own section further down the
    page, and survived the move into the grid unnoticed.

    A positional word is a claim about layout made in a string that no layout
    change can reach, so the rule is simply: name the thing, don't point at
    it.

    `glossary.collect.*` is exempt, and the exemption is not a loophole: those
    strings live inside the What-to-collect DIALOG, which owns its own vertical
    layout and never reflows into columns. "The passage below" is true there at
    every width. The rule bites where a control's neighbour depends on the
    viewport — which is the whole of this section."""
    keys = [k for k in EN
            if k.startswith(("glossary.", "names."))
            and not k.startswith("glossary.collect.")
            and k.endswith(("Hint", "hint", ".desc", ".body", ".meta", ".does"))]
    assert keys, "no hint keys found — did the catalogue's naming change?"
    for key in keys:
        for word in (" above", " below", " on the left", " on the right"):
            assert word not in EN[key].lower(), \
                f"{key} points at another control by position: {EN[key]!r}"


# ── 4. The Minimalism boundary ──────────────────────────────────────────────

def test_minimalism_hides_neither_the_way_in_nor_the_reason_out():
    """docs/ui-design-patterns.md §4, as a test.

    Minimalism may hide decoration and elaboration. It may never hide the sole
    affordance for reaching a control, or the sole explanation of why one is
    disabled. Both failures are one CSS line away and neither shows up in normal
    mode, which is where they would be found."""
    # Comments first — the rule's own comment NAMES both exempt classes, and a
    # slice that starts at the comment would fail on the documentation of the
    # thing it is checking.
    css = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
    block = css[css.index("body.is-minimal .info-btn"):]
    block = block[:block.index("\n}")]
    for cls in (".disclosure-btn", ".enable-hint"):
        assert cls not in block, (
            f"body.is-minimal hides {cls}. That is the rule in "
            f"docs/ui-design-patterns.md §4 — with the section shipping closed, "
            f"hiding it leaves settings a Minimalism user cannot reach.")
    # And the elaboration it IS allowed to hide is still hidden, so the test
    # cannot pass by Minimalism having quietly stopped working.
    assert ".option-card-desc" in block and ".sub-hint" in block, \
        "Minimalism no longer strips descriptions — this test proves nothing now"


# ── 5. The cards say what they do ───────────────────────────────────────────

def test_the_auto_glossary_card_says_what_it_does():
    """Its only description was "Not recommended for most books — it often costs
    more than it gives back." So a ticked, accent-bordered card's one line was
    an argument against ticking it, and what the money actually buys was
    reachable only through the "?" modal."""
    card = HTML[HTML.index('id="glossary-option-card"'):]
    card = card[:card.index("</label>")]
    assert 'data-i18n="glossary.auto.does"' in card, \
        "the Auto-glossary card no longer states what the pass does"
    assert card.index('glossary.auto.does') < card.index('glossary.auto.body'), \
        "the recommendation comes before the description of the feature"
    does = EN["glossary.auto.does"]
    assert "glossary" not in does.lower(), \
        "the card explains 'glossary' with the word 'glossary'"


def test_the_recommendation_belongs_to_the_decision_not_the_feature():
    """D-303's measured "not recommended" is real and stays — but only while the
    card is off, which is when it is being decided. CSS, not a JS writer: the
    checked state is already in the DOM and a second owner of it is how two
    surfaces drift apart."""
    card = HTML[HTML.index('id="glossary-option-card"'):]
    card = card[:card.index("</label>")]
    assert 'class="option-card-desc option-card-when-off"' in card, \
        "the recommendation is no longer gated on the card being off"
    css = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
    assert re.search(r"\.option-card:has\(input:checked\) \.option-card-when-off\s*\{"
                     r"\s*display: none;\s*\}", css), \
        "the off-state description is not hidden when the card is checked"
    # It must stay an .option-card-desc, which is what keeps the Minimalism
    # boundary honest without a third state to reason about.
    assert "option-card-desc option-card-when-off" in HTML, \
        "the off-state line dropped .option-card-desc — Minimalism now leaves " \
        "it on screen after stripping the line above it"
    # And no JS writer may take the decision back over.
    assert "option-card-when-off" not in TS, \
        "main.ts now writes the off-state description — CSS owns this"


def test_no_column_states_its_own_name_twice():
    """"GLOSSARY" sat 20px above a card titled "Auto-glossary"; "VOICE & STYLE
    ANALYSIS" above "Analyse voice & style". The label rows are gone and the "?"
    moved into the card title, where the thing it explains is."""
    body = HTML[HTML.index('<div class="family-grid">'):
                HTML.index("<!-- /.family-grid -->")]
    assert "option-group-label-row" not in body, \
        "a label row is back inside the family grid — check it does not merely " \
        "repeat the title of the card below it"
    for btn_id in ("glossary-info-btn", "voice-style-info-btn"):
        pos = body.index(f'id="{btn_id}"')
        title_open = body.rindex('<div class="option-card-title">', 0, pos)
        title_close = body.index("</div>", title_open)
        assert pos < title_close, f"#{btn_id} is no longer inside a card title"
    # Names keeps its label row: it sits OUTSIDE the grid and "Names" is not the
    # title of any card under it.
    assert 'id="names-info-btn"' in HTML


def test_the_help_control_inside_a_card_stays_a_button():
    """The "?" now sits inside <label class="option-card">, and a click anywhere
    in a label activates the labelled control. It does not here for exactly one
    reason: HTML skips a label's activation behaviour for events targeted at
    interactive-content descendants, and a <button> is interactive content.
    Verified in the browser — clicking "?" leaves the checkbox untouched.

    Demote either one to a <span> or a <div> with a click handler and opening
    the help silently bills a glossary pass the user did not ask for."""
    body = HTML[HTML.index('<div class="family-grid">'):
                HTML.index("<!-- /.family-grid -->")]
    for btn_id in ("glossary-info-btn", "voice-style-info-btn"):
        decl = body[body.rindex("<", 0, body.index(f'id="{btn_id}"')):]
        assert decl.startswith('<button type="button"'), \
            f"#{btn_id} is no longer a <button> — inside a label, anything else " \
            f"toggles the checkbox when the user asks for help"


def test_the_family_grid_has_two_shared_rows_not_three():
    """The label row was its own shared track (row 1) so that three labels of
    unequal height could not push their cards out of line — D-321 §1. With the
    labels gone the cards ARE row 1, and nothing above them can misalign them."""
    css = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
    grid = css[css.index(".family-grid {"):css.index("@media (max-width: 1000px)")]
    assert "option-group-label-row" not in grid, \
        "the grid still places a label row it no longer has"
    card_rule = re.search(r"\.family-grid > \.option-group-card\s*\{([^}]*)\}", grid)
    assert card_rule and "grid-row: 1" in card_rule.group(1), \
        "the lead cards are not the grid's first row"
    assert re.search(r"\.family-grid > \.option-group-rest\s*\{[^}]*grid-row: 2", grid), \
        "the tails are not the grid's second row"
    # The grid sets align-items:start; row 1 has to opt back in, or the three
    # cards size to their own text and come out ragged — which is the visible
    # symptom the whole row split exists to prevent.
    assert "align-self: stretch" in card_rule.group(1), \
        "the lead cards no longer stretch to the tallest one — unequal heights"
    # The narrow stack must release every row it assigns, or the items place
    # themselves into implicit columns the template never declared (the failure
    # recorded in .family-grid's own comment).
    stack = css[css.index("@media (max-width: 1000px)"):]
    stack = stack[:stack.index("\n}\n")]
    for part in ("option-group-card", "option-group-rest"):
        assert part in stack, f"the narrow stack no longer releases .{part}'s row"


def test_the_checked_card_is_a_border_not_a_wash():
    """With all three peers on — an ordinary state — an accent FILL on every
    card tints the whole section and stops distinguishing anything. The checkbox
    and the border both still say "on" when every card is on.

    Names' radio cards are deliberately NOT included: exactly one of three is
    ever selected, so the fill there is doing real work."""
    css = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
    rule = re.search(r"\.option-card:has\(input:checked\)\s*\{([^}]*)\}", css)
    assert rule, "the checked-card rule is gone"
    assert "border-color: var(--accent)" in rule.group(1), \
        "the checked card lost the border that is now its only fill-free signal"
    assert "var(--accent-soft)" not in rule.group(1), \
        "the checked card is washed in accent again"
    assert re.search(r"\.speed-card:has\(input:checked\)\s*\{[^}]*var\(--accent-soft\)", css), \
        "the Names cards lost their fill too — one-of-three needs it"
