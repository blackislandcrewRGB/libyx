"""Rhythm rules for the Stats tab — the ones that break silently.

None of these is a computation, which is why none of them had a test and why
each was wrong in a way that reads as a fact about the data:

  * ten cards in one colour made "what has this cost me" a card you had to
    find — first two of them were lifted to display size, then (DESIGN.md
    §4, §12.4) exactly one keeps the accent and the rest became ink beside it
    or a line beneath; and `flex: 1 1 0` once stretched whichever card ended a
    row, so the last one on a line looked more important than its neighbours;
  * a value column narrower than a duration ("3h 05m") pushed figures out of
    alignment down the page, and columns that do not align do not compare;
  * one bar colour for money and counts alike meant the two data types on one
    page could only be told apart by reading a label;
  * the cost range drew two bars, which is a comparison against the larger of
    exactly two values — while the cheap end, often a hundredth of the dear one,
    rendered as a sliver of nothing.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src/styles.css").read_text(encoding="utf-8")
INDEX_HTML = (REPO / "index.html").read_text(encoding="utf-8")


def _fn_body(src: str, header: str) -> str:
    start = src.index(header)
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


def _rule(selector: str) -> str:
    block = CSS[CSS.index(selector + " {"):]
    return block[:block.index("}")]


STATS = _fn_body(MAIN_TS, "function renderStats(")


def test_exactly_one_figure_carries_the_accent():
    """DESIGN.md §4, third rule: a read-only view may give the accent to the
    single most important figure — one, not a class of them. Ten KPI cards
    shared it (§12.4). The total leads; every other figure is ink."""
    hero = STATS[STATS.index('hero.className = "stats-hero"'):]
    hero = hero[:hero.index("statsBody.appendChild(hero)")]
    assert "leadValue.textContent = fmtSummaryAmount(s.total_cost_usd)" in hero
    # The book count is the total's denominator and rides in its label — the
    # Library already states it as a headline one tab away.
    assert 't("stats.label.books", { count: s.books_translated })' in hero
    assert "var(--accent)" in _rule(".stats-lead-value")
    assert "var(--text)" in _rule(".stats-figure-value")
    # Exactly one Stats rule paints a figure in the accent, and it is the lead.
    stats_css = CSS[CSS.index("/* ── Stats view"):CSS.index("/* ── Quality rating")]
    accented = re.findall(r"(\.stats-[\w-]+(?:-value|-label))\s*\{[^}]*color: var\(--accent", stats_css)
    assert accented == [".stats-lead-value"], accented
    # Display size from the scale, not a literal — 30px was off it.
    assert "font-size: var(--text-xl)" in _rule(".stats-lead-value")
    assert "font-size: var(--text-md)" in _rule(".stats-figure-value")
    # 700 / 500, the weight scale; 600 is the one not to reach for.
    assert "font-weight: 700" in _rule(".stats-lead-value")
    assert "font-weight: 500" in _rule(".stats-figure-value")
    assert "font-weight: 600" not in stats_css[:stats_css.index(".stats-context")]


def test_scale_is_a_line_not_four_cards():
    """Chapters, tokens, time and the polish count are scale, not decisions;
    each used to cost a card of the same weight as the total."""
    for cut in ('"stats.card.chapters"', '"stats.card.tokens"',
                '"stats.card.total_time"', '"stats.card.polished"',
                '"stats.card.books_translated"'):
        assert cut not in STATS, f"{cut} is a card again"
    ctx = STATS[STATS.index('context.className = "stats-context"'):]
    for key in ("stats.context.chapters", "stats.context.tokens",
                "stats.context.time", "stats.context.polished"):
        assert f't("{key}"' in ctx, key
    # The clocks and tokens keep the tooltips their cards carried.
    assert 't("stats.card.total_time.title")' in ctx
    assert 't("stats.card.tokens.title"' in ctx
    # An empty line is not appended: a first run with zero of everything has no
    # scale to report.
    assert "if (context.childNodes.length > 0) statsBody.appendChild(context)" in ctx


def test_no_figure_is_stretched_into_looking_important():
    """`flex: 1 1 0` on a wrapping row gives the last card on each line all the
    slack, so it renders at twice the width of its neighbours."""
    rule = _rule(".stats-figures")
    assert "display: grid" in rule, "the figure row is a flex row again"
    assert "repeat(auto-fill" in rule, "the columns are not uniform"
    # The lead is the only box on the first screen — that is what makes it
    # read first — and it takes the house chrome, not literals.
    lead = _rule(".stats-lead")
    assert "border: 0.5px solid var(--border)" in lead
    assert "border-radius: var(--radius-modal)" in lead
    assert "box-shadow: var(--card-shadow)" in lead
    assert "background: var(--surface-2)" in lead


def test_values_share_one_column_width_down_the_page():
    rule = _rule(".stats-bar-value")
    assert "font-variant-numeric: tabular-nums" in rule
    width = re.search(r"flex: 0 0 ([\d.]+)rem", rule)
    assert width, rule
    assert float(width.group(1)) >= 4.0, (
        f"the value column is {width.group(1)}rem — too narrow for a duration "
        "like '3h 05m', which wraps or shoves the bar out of alignment"
    )
    # Every figure on the page is a number in a column, so every one of them.
    for sel in (".stats-lead-value", ".stats-figure-value", ".stats-context",
                ".stats-section-meta", ".stats-extreme-value", ".stats-computed"):
        assert "tabular-nums" in _rule(sel), sel


def test_money_and_counts_are_two_tones():
    assert "--stats-cost:" in CSS
    assert "stats-fill-cost" in _fn_body(MAIN_TS, "function statsBarRow(")
    # Both themes, or the distinction exists only in one of them.
    dark = CSS[CSS.index("@media (prefers-color-scheme: dark) {"):]
    dark = dark[:dark.index("/* ── Paper-grain overlay")]
    for token in ("--stats-cost:", "--stats-track:"):
        assert token in dark, f"{token} has no dark-mode value"
    # …and the money tone is used for money sections only.
    for money_sec in ("cost_by_model", "polish_cost_by_model"):
        block = STATS[STATS.index(f'id: "{money_sec}"'):][:120]
        assert 'tone: "cost"' in block, money_sec


def test_the_track_is_visible_against_its_fill():
    """`--track` is an alias of `--accent-soft`, a hair off the card surface: a
    bar at 4 % of its section's max was indistinguishable from an empty row."""
    rule = _rule(".stats-bar-track")
    assert "var(--stats-track)" in rule, "the bar track is back on the old alias"
    assert "border-radius: 999px" in rule
    assert "border-radius: 999px" in _rule(".stats-bar-fill")


def test_the_cost_range_is_two_cards_not_two_bars():
    assert 'pair.className = "stats-extremes"' in STATS
    assert "stats-extreme-title" in STATS
    # Clickable, since the point of naming a book is being able to go to it.
    extremes = STATS[STATS.index('pair.className = "stats-extremes"'):][:1400]
    assert 'statsDrillTo("book"' in extremes
    assert "cursor: pointer" in _rule(".stats-extreme")


def test_the_privacy_line_is_not_a_caption():
    """Every figure on this tab is derived from the user's own files and none of
    it is sent anywhere. That sentence was 12px muted text below a heading."""
    rule = _rule(".stats-note")
    assert "background: var(--surface)" in rule
    assert "border:" in rule
    # The lock is markup, not injected at boot: a language switch re-runs
    # translateDOM, which rewrites the text of every [data-i18n] node — so the
    # icon has to be a SIBLING of the translated span, never inside it.
    note = INDEX_HTML[INDEX_HTML.index('<p class="stats-note">'):]
    note = note[:note.index("</p>")]
    assert "<svg" in note and 'data-i18n="stats.note"' in note
    assert note.index("<svg") < note.index('data-i18n="stats.note"'), \
        "the lock icon is inside the translated node and will be wiped"


def test_refresh_carries_an_icon_and_a_timestamp_beside_it():
    """A Refresh button implies the figures can be stale, and nothing said
    whether they were."""
    head = INDEX_HTML[INDEX_HTML.index('<div class="library-header stats-header">'):]
    head = head[:head.index("</div>")]
    assert 'id="stats-computed-at"' in head
    assert "<svg" in head[head.index('id="stats-refresh-btn"'):], \
        "the refresh button lost its icon"
    body = _fn_body(MAIN_TS, "function _statsStampComputedAt(")
    assert 't("stats.computedAt"' in body
    load = _fn_body(MAIN_TS, "async function loadStats(")
    assert "_statsStampComputedAt(s.books_translated > 0)" in load, (
        "the timestamp is stamped unconditionally — on the empty-library screen "
        "that is a receipt for a transaction that did not happen"
    )


def test_sections_breathe_more_between_than_within():
    """Grouping has to read before a single label does."""
    sec = _rule(".stats-section")
    outer = re.search(r"margin: 0 0 ([\d.]+)rem", sec)
    row = re.search(r"margin: ([\d.]+)rem 0", _rule(".stats-bar-row"))
    assert outer and row, (sec, _rule(".stats-bar-row"))
    assert float(outer.group(1)) > float(row.group(1)) * 4, \
        "sections are no longer separated more than the rows inside them"
    assert "min-height" in _rule(".stats-bar-row"), \
        "row heights vary with whether a label wrapped"


def test_a_share_is_computed_and_explained_against_one_denominator():
    """The percentage on a row is `count / section sum`. The tooltip beside it
    used `books_translated`, which is a different number: the by-model tally
    drops a summary that describes a polish and the headline card does not, so
    the reference library read "33 of your 71 books · 47 %" where 47 % is
    33/70."""
    section = _fn_body(MAIN_TS, "function renderStatsSection(")
    assert "opts.titleFor?.(r.key, r.count, share, total)" in section, \
        "titleFor no longer receives the denominator the share was computed with"
    assert "s.books_translated" not in STATS[STATS.index("const shareTip"):][:400], \
        "the share tooltip is back on the headline count"
