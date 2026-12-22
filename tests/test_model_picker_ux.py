"""Translation model: the selection stays visible, and the signals earn their ink.

Six invariants, all frontend, all text-level sweeps over index.html / main.ts /
styles.css / en.json — this repo's idiom for UI rules (there is no DOM harness,
and the failure being guarded against is "someone edits one file and not the
others").

The one that matters most in the long run is section 6: model copy carries
dates, and a date is the one kind of fact that becomes a lie without anybody
touching the file. The suite fails on the day the copy starts lying, which is
exactly when a person should look at it.
"""
from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src/styles.css").read_text(encoding="utf-8")
EN = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))

# Comment-free CSS: several rules below are ABOUT strings that also appear in
# the prose explaining them.
CSS_BARE = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)


def _fn(src: str, header: str) -> str:
    start = src.index(header)
    return src[start:src.index("\n}", start)]


# ── 1. Libyx does not point at models ───────────────────────────────────────

def test_no_model_is_marked_recommended():
    """The user's call, and the badge could not lose anyway: two cards carried
    it in the OpenAI panel, and tier view collected three of them into "Best"
    side by side. A mark that everything has answers no question."""
    assert "model-card-badge--recommended" not in HTML, \
        "a model card is marked Recommended again"
    assert "model.badge.recommended" not in EN, \
        "the Recommended badge string is back in the catalogue"
    assert ".model-card-badge--recommended" not in CSS_BARE, \
        "the Recommended badge style is back"


def test_no_model_is_marked_best_value():
    """The same principle one step further, on the user's call: quality per
    dollar is a JUDGEMENT, not a property of the model. The card already
    carries the two facts it was derived from — the stars and the price — and
    the reader can weigh them for their own book and budget."""
    assert "model-card-badge--value" not in HTML, \
        "a model card is marked Best value again"
    assert "model.badge.value" not in EN, \
        "the Best value badge string is back in the catalogue"
    assert ".model-card-badge--value" not in CSS_BARE, \
        "the Best value badge style is back"
    # Its colour tokens had no other consumer, so leaving them behind would be
    # dead paint waiting for the badge to be revived by accident.
    for token in ("--value-fg", "--value-bg"):
        assert f"{token}:" not in CSS_BARE, f"{token} is still defined"


def test_no_model_option_calls_itself_recommended():
    """The badge is only half of it — three <option> labels said it in text,
    and labelForModelValue used to strip the suffix back off for display."""
    for opt in re.findall(r"<option[^>]*>(.*?)</option>", HTML, re.S):
        assert "recommend" not in opt.lower(), \
            f"an option label recommends a model: {opt.strip()[:80]}"
    for key, val in EN.items():
        if key.startswith(("model.", "polish.model.", "openrouter.model.")):
            assert "recommend" not in val.lower(), \
                f"{key} recommends a model: {val[:80]}"


def test_the_help_text_does_not_explain_a_badge_that_is_gone():
    """li4 described the gold badge, li3 the green one. A help entry for a
    control the user cannot find anywhere is worse than no entry."""
    for gone in ("prose.howLibyx.model.li3", "prose.howLibyx.model.li4"):
        assert gone not in EN, f"{gone} is back in the catalogue"
        assert gone not in HTML, f"{gone} is back in the markup"
    # The entries describing signals that DO still exist must survive, or this
    # test would pass by the whole list having been deleted.
    for key in ("prose.howLibyx.model.li1", "prose.howLibyx.model.li2"):
        assert key in EN and key in HTML, f"{key} went with them"


def test_the_help_text_does_not_promise_picks_it_no_longer_makes():
    """The surrounding prose named the badges too — the section was titled
    "stars, tiers & value" and the caveat paragraph explained where "the value
    picks" came from. Removing the badge and leaving the promise would be the
    same broken reference one paragraph out.

    Checked on the bare word rather than on the phrases that happened to be
    there: the section title was "Choosing a model — stars, tiers & value",
    which names the badge without saying "best value" or "value picks" and slid
    straight past a phrase-level check. In this section "value" only ever
    referred to the badge, so the word itself is the signal."""
    for key in ("prose.howLibyx.model.name", "prose.howLibyx.model.p1",
                "prose.howLibyx.model.p2"):
        assert "value" not in EN[key].lower(), \
            f"{key} still refers to the Best value badge: {EN[key][:90]}"


# ── 2. The current selection is always on screen ────────────────────────────

def test_the_chip_quotes_the_badge_and_never_re_estimates():
    """One total rendered from two places showed $3.03 on one surface and $2.73
    on the other (D-321 §2). The badge also decides the harder question of
    whether there IS a figure — an unpriced model keeps its $/$$ glyph, and a
    free-tier Google run says "Free" — so the `--est` class is the marker for
    "this is a real price"."""
    fn = _fn(TS, "function renderModelChoiceChip(")
    assert "estimateTotalUsd" not in fn and "estimateJobCostUsd" not in fn, \
        "the chip re-estimates instead of quoting the card's badge"
    assert "model-card-price--est" in fn, \
        "the chip reads the price slot without checking it holds an estimate — " \
        "it will quote the static $/$$ tier glyph as a price"
    # …and it must refresh when the badges do.
    badges = _fn(TS, "function annotateModelCards(")
    assert "renderModelChoiceChip();" in badges, \
        "the card annotator no longer refreshes the chip that quotes it"


def test_the_chip_follows_the_selection_with_no_book_picked():
    """annotateModelCards returns early with no book, so it cannot be the only
    caller — the model NAME has to track the selection from the first render."""
    assert "renderModelChoiceChip();" in _fn(TS, "function handleModelChange("), \
        "the chip does not follow a model change before a book is picked"


def test_the_chip_reveals_the_panel_the_selection_lives_in():
    """The point of the chip: the selection can be parked on a hidden tab. It
    must route through the two existing switchers, because provider view and
    tier view have different notions of which panel holds a model."""
    fn = _fn(TS, "function revealSelectedModel(")
    assert "switchTier(" in fn and "switchFamily(" in fn, \
        "reveal no longer handles both groupings"
    assert 'dataset.view === "tier"' in fn, \
        "reveal does not branch on the active grouping"
    # The listener itself, not merely the existence of the two names — both
    # appear inside renderModelChoiceChip and this function, so a looser check
    # passes with the chip wired to nothing.
    assert re.search(r'getElementById\("model-choice-chip"\)\s*\n?\s*'
                     r'\?\.addEventListener\("click", revealSelectedModel\)', TS), \
        "the chip is not wired to reveal anything"


def test_the_selected_card_is_found_wherever_it_is_parked():
    """Not scoped to the active panel — that is the bug the chip exists for."""
    fn = _fn(TS, "function selectedModelCard(")
    assert ".family-panel" not in fn and "active" not in fn, \
        "the selected-card lookup is scoped to the visible panel"


# ── 3. The grouping toggle is scoped to the pickers it drives ───────────────

def test_the_grouping_toggle_cannot_be_fired_by_another_view_toggle():
    """`.view-toggle` is a shared idiom: the What-to-collect modal's
    Swedish/Russian illustration switch uses it too. Both the click wiring and
    the active-state sync ran a BARE `.view-toggle-btn` over the whole
    document, and those buttons carry no data-view-mode — so `?? "provider"`
    fell out and picking "Russian" reset the model picker to By provider and
    persisted it to localStorage."""
    for selector_use in re.findall(r'querySelectorAll<[^>]*>\("([^"]*view-toggle-btn[^"]*)"\)', TS):
        assert "[data-model-grouping]" in selector_use, \
            f"an unscoped view-toggle selector is back: {selector_use}"
    # Both grouping toggles must actually carry the attribute, or the scoping
    # above silently matches nothing and the toggle stops working. Counted on
    # TAGS, not on the raw text — the comment explaining the attribute contains
    # its name too.
    marked = re.findall(r"<div[^>]*\bdata-model-grouping\b[^>]*>", HTML)
    assert len(marked) == 2, \
        f"expected exactly two grouping toggles (translate + polish) to be " \
        f"marked, found {len(marked)}"
    # The collect-modal switch must NOT be marked — it is the thing being
    # excluded.
    demo = HTML[HTML.index('id="collect-demo-target"'):]
    demo = demo[:demo.index("</div>")]
    assert "data-model-grouping" not in demo


def test_the_grouping_toggle_left_the_picker_body():
    """It was a full-width two-button row stacked directly on top of the
    provider tabs — two near-identical pill rows, with the preference a user
    sets once sitting above the control they use every run."""
    picker = HTML[HTML.index('<div class="model-picker" data-view="provider"'):]
    picker = picker[:picker.index("<!-- /model-picker -->")]
    assert 'class="view-toggle' not in picker, \
        "the group-by toggle is back inside the translate picker body"
    # It is in the section header instead, and compact there.
    assert "view-toggle--compact" in HTML and ".view-toggle--compact" in CSS_BARE


# ── 4. Reasoning is a group fact, marked quietly ────────────────────────────

def test_the_reasoning_pill_is_not_stamped_on_every_card():
    """thinkingBadgeLevel matches o3 + every GPT-5.x + every Gemini 3.x, so the
    identical pill landed on 8 of 10 OpenAI cards and 4 of 4 Google ones."""
    fn = _fn(TS, "function tagThinkingModels(")
    assert "model-card-badge--reasoning" not in fn, \
        "the per-card reasoning PILL is back — it marks almost every card in " \
        "two panels, which distinguishes nothing"
    assert "model-card-thinking" in fn, "the quiet reasoning mark is gone"
    # It must stay one writer for both pickers, or translate and polish drift.
    assert 'input[name="model-radio"], input[name="polish-model-radio"]' in fn, \
        "the two pickers no longer share one reasoning-mark writer"


def test_the_quiet_mark_still_says_what_it_means():
    """A bare ✦ with no title is a worse signal than the pill it replaced."""
    # Comments stripped: the line explaining WHY the aria-label is there names
    # it, so a bare substring check survives deleting the code and keeping the
    # comment (it did).
    fn = re.sub(r"//[^\n]*", "", _fn(TS, "function tagThinkingModels("))
    assert "mark.title" in fn, "the reasoning mark lost its explanation"
    assert 'mark.setAttribute("aria-label"' in fn, \
        "a bare glyph reads as nothing to a screen reader"
    assert "modelCard.reasoningBadge.title" in EN
    assert "modelCard.reasoningBadge" in EN


def test_minimalism_strips_the_mark_with_the_other_signals():
    block = CSS_BARE[CSS_BARE.index("body.is-minimal .info-btn"):]
    block = block[:block.index("\n}")]
    assert ".model-card-thinking" in block, \
        "Minimalism strips the stars and badges but leaves the reasoning mark"


# ── 5. Every signal on a card can be explained ──────────────────────────────

def test_the_star_rating_says_what_it_measures():
    """Prices have "$ Prices", reasoning has "✦ Reasoning" — the stars had an
    aria-label that only repeated the count. Under D-204 (objective facts, no
    unexplained quality claims) they were the odd one out."""
    stars = re.findall(r'<span class="model-card-stars"[^>]*>', HTML)
    assert stars, "no star ratings found — did the markup change?"
    for span in stars:
        assert "[title]modelCard.stars.title" in span, \
            f"a star rating carries no explanation: {span[:110]}"
    assert "modelCard.stars.title" in EN
    text = EN["modelCard.stars.title"].lower()
    # It must not promise more than the ratings can deliver — the caveat
    # paragraph in "How Libyx works" is explicit that they are drawn from
    # published benchmarks, several of them estimated.
    assert "guide" in text or "not a measurement" in text, \
        "the stars tooltip states a quality claim without its caveat"


# ── 6. Price copy: one source per fact, and no date that rots in silence ─────

# Every string a model card can show. Deliberately includes the polish picker:
# it carries a parallel set of the same copy and had the same four date formats.
_COPY_KEYS = [k for k in EN if k.startswith(("model.desc.", "polish.model.desc.",
                                             "price.", "model.badge."))]

# The one date format allowed in model copy: "14 October 2026". Chosen over
# "Oct 14, 2026" / "October 14, 2026" / "31 Aug 2026" / "2026-08-31" — all four
# of which were live in neighbouring strings — because day-first is unambiguous
# in every locale this app ships to, and a spelled month survives translation.
_DATE_OK = re.compile(
    r"\b\d{1,2} (?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December) (20\d\d)\b")
# Anything else that looks like a date.
_DATE_ANY = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}"
    r"|(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? ?\d{1,2},? ?20\d\d"
    r"|\d{1,2} [A-Z][a-z]+ 20\d\d)\b")


def test_model_copy_uses_one_date_format():
    for key in _COPY_KEYS:
        for hit in _DATE_ANY.finditer(EN[key]):
            assert _DATE_OK.fullmatch(hit.group(0)), \
                f"{key} writes a date as {hit.group(0)!r} — model copy uses " \
                f"'14 October 2026' throughout"


def test_no_model_copy_states_a_date_that_has_already_passed():
    """The self-detecting half. A deprecation date or an intro-pricing window is
    a fact that becomes a LIE with nobody touching the file — "Intro pricing …
    through 31 Aug 2026" was three weeks from false when this was written, and
    nothing in the app would ever have noticed.

    When this fails, the fix is not to bump the date: go and find out what the
    provider actually did, then correct or delete the claim."""
    today = _dt.date.today()
    stale = []
    for key in _COPY_KEYS:
        for hit in _DATE_OK.finditer(EN[key]):
            when = _dt.datetime.strptime(hit.group(0), "%d %B %Y").date()
            if when < today:
                stale.append(f"{key}: {hit.group(0)!r} ({EN[key][:70]}…)")
    assert not stale, (
        "model copy states a date that is now in the past — the claim around it "
        "is probably no longer true:\n  " + "\n  ".join(stale))


def test_a_rate_is_not_printed_twice_on_one_card():
    """The ⓘ exists to hold exact numbers; a desc repeating them is two places
    to update and one to forget.

    Checked against the CATALOGUE, not the HTML. The static markup is only a
    pre-boot fallback — translateDOM overwrites every one of these strings from
    en.json, so a duplicate introduced there is what the user actually reads.
    An earlier version of this test read the markup and passed while the
    catalogue said something else."""
    money = re.compile(r"\$\d[\d.]*\s*/\s*\$\d[\d.]*")
    pairs = [(k, "model.desc." + k[len("price."):]) for k in EN if k.startswith("price.")]
    checked = 0
    for price_key, desc_key in pairs:
        if desc_key not in EN:
            continue
        checked += 1
        shared = set(money.findall(EN[price_key])) & set(money.findall(EN[desc_key]))
        assert not shared, (
            f"{price_key} and {desc_key} both state {sorted(shared)} — exact "
            f"numbers belong in the ⓘ, capability in the description")
    assert checked >= 5, \
        f"only {checked} card(s) had both an ⓘ and a description — this test " \
        f"proves nothing if the key naming changed"


def test_the_same_fact_is_marked_the_same_way_on_sibling_cards():
    """GPT-4.1 got the Deprecating badge; GPT-4.1 Mini stated the identical fact
    in prose only, so one was scannable and one was not."""
    for name in ("GPT-4.1 Mini", "GPT-4.1<"):
        idx = HTML.index(f'<div class="model-card-name">{name}')
        card = HTML[idx:idx + 700]
        assert "model-card-badge--deprecating" in card, \
            f"{name.rstrip('<')} no longer carries the retirement badge its sibling has"
