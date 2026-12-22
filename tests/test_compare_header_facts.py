"""The header's run facts, ranked and formatted like the rest of the app.

Six facts in one type size, ending in "≈ 72321 words" — an ungrouped five-digit
number, printed to five significant figures under an "≈" that disclaims exactly
that precision in the same breath.
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
EN_JSON = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))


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


def test_money_leads_the_facts_that_vary():
    """Same order as the Library card's money line: the cost is the figure a
    reader looks FOR, not one they read past on the way to something else."""
    body = _fn_body(MAIN_TS, "function compareRunLine(")
    cost = body.index("run.cost_usd")
    minutes = body.index("compare.meta.minutes")
    chapters = body.index("compare.meta.chapters")
    assert cost < minutes < chapters, \
        "the run facts are no longer ordered money → time → scope"


def test_the_cost_uses_the_apps_money_formatter():
    """`$${x.toFixed(2)}` prints a real sub-cent run as $0.00 — the same defect
    fixed on the Library card and in Stats."""
    body = _fn_body(MAIN_TS, "function compareRunLine(")
    assert "fmtSummaryAmount(run.cost_usd)" in body, \
        "the compare header hand-formats money again"
    assert "toFixed(2)" not in body


def test_the_word_count_is_rounded_to_what_the_squiggle_promises():
    """Three significant figures, grouped. The lower digits were never measured
    to be right — the count is a tokenizer's opinion offered as an order of
    magnitude."""
    body = _fn_body(MAIN_TS, "function _fmtApproxWords(")
    assert "Math.log10(n)) - 2" in body, "no longer rounded to three significant figures"
    # The grouping itself moved into `_fmtGrouped`: Proof & Fix prints an EXACT
    # word count and needs the same separator without the rounding, and two
    # copies of a formatting rule is where the two copies drift apart.
    assert "_fmtGrouped(" in body, "the rounded count is no longer grouped at all"
    # A NARROW NO-BREAK space (U+202F), not a plain one: it groups the digits
    # without letting "72 300" break across two lines of the header.
    assert "replace(/,/g, \" \")" in _fn_body(MAIN_TS, "function _fmtGrouped("), \
        "the digits are not grouped with a non-breaking separator"


def test_the_word_count_does_not_ride_on_i18nexts_plural_slot():
    """`count` selects a plural form. A pre-formatted string handed to it is not
    a number to pluralise on — hence a separate placeholder, and a NEW key: the
    other locales still carry the old one, and renaming a placeholder inside an
    existing key would leave them rendering it literally until the release
    sweep."""
    assert "compare.meta.wordsApprox" in EN_JSON
    assert "{{words}}" in EN_JSON["compare.meta.wordsApprox"]
    assert "compare.meta.words" not in EN_JSON, \
        "the superseded key is still in en.json — the sweep would translate a dead string"
    body = _fn_body(MAIN_TS, "function compareRenderMeta(")
    assert 'words: _fmtApproxWords(words)' in body
