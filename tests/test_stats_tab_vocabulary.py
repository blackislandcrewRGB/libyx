"""The Stats tab must name things the way the rest of the app names them.

Three drifts lived here, all of the D-331 shape — a surface that answers a
question with its own private vocabulary while an authority for that vocabulary
already exists elsewhere:

  * modes were rendered with `_titleCase` on the raw persisted value, so this
    tab was the only place in the app calling Realtime "Standard";
  * models were rendered through `_modelLabel`, which resolves ids against the
    model MENUS — i.e. what the app offers today — so a retired model fell back
    to its raw id and two truncated ids became indistinguishable;
  * cost-range values shipped without the `$` every other figure carries.

None of these is a computation error, which is why none of them had a test.
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
DB_RS = (REPO / "src-tauri/src/db.rs").read_text(encoding="utf-8")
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


def test_modes_are_named_by_the_shared_map():
    """`_MODE_LABELS` is the Details panel's map: standard → "Realtime". Stats
    rendering the raw value meant one app, two names for one thing."""
    body = _fn_body(MAIN_TS, "function renderStats(")
    assert "_enLabel(_MODE_LABELS, m)" in body, \
        "Stats no longer names modes through the shared _MODE_LABELS map"
    assert "_titleCase(tm.mode)" not in body, \
        "the mode is being title-cased from its raw persisted value again"
    # Guards the premise: if the map stops saying Realtime, the fix above buys
    # nothing and this file should be revisited rather than quietly passing.
    assert "bookdetails.mode.realtime" in MAIN_TS
    assert EN_JSON["bookdetails.mode.realtime"] == "Realtime"


def test_models_are_named_by_their_own_record_first():
    """The menus carry what the app offers TODAY. A model rotated out of them
    resolved to a raw id — and the label column truncates, so two long ids
    sharing a prefix (gemini-2.5-pro at $0.09, gemini-2.5-flash at $0.29) were
    displayed identically."""
    body = _fn_body(MAIN_TS, "function _statsModelLabel(")
    recorded = body.index("s.model_labels")
    menus = body.index("_modelLabel(")
    assert recorded < menus, \
        "the model menus are consulted before the run's own recorded label"
    stats = _fn_body(MAIN_TS, "function renderStats(")
    assert "_modelLabel(" not in stats, \
        "a Stats section is naming a model through the menus directly"
    # The backend half of the bridge — same field name on both sides.
    assert "pub struct ModelLabel {" in DB_RS
    assert "pub model_labels: Vec<ModelLabel>," in DB_RS
    assert "model_labels: ModelLabel[];" in MAIN_TS


def test_by_model_section_has_a_label_mapper():
    """It was the only distribution rendered with the default identity mapper,
    which is why it showed `claude-haiku-4-5-20251001` while the cost table
    beside it showed `Haiku 4.5`."""
    body = _fn_body(MAIN_TS, "function renderStats(")
    line = next(l for l in body.splitlines() if "stats.section.by_model" in l)
    assert "_statsModelLabel" in line, f"by_model renders raw ids: {line.strip()}"


def test_every_money_figure_in_stats_carries_its_currency():
    """`fmtSummaryAmount` is the app's money formatter (it also keeps a real
    sub-cent charge from printing as $0.00). The cost-range rows formatted bare
    numbers beside $-prefixed ones."""
    body = _fn_body(MAIN_TS, "function renderStats(")
    bare = re.findall(r"display: `?\$?\{?[\w.]*\.toFixed\(2\)", body)
    assert not bare, f"a Stats value is hand-formatted instead of via fmtSummaryAmount: {bare}"
    for figure in ("cheapest_book.cost_usd", "priciest_book.cost_usd"):
        assert f"fmtSummaryAmount(s.{figure})" in body, \
            f"{figure} is not formatted as money"


def test_the_caching_card_shows_which_way_it_went():
    """Rendering only when positive turned a measurement into a claim: the
    reference library's balance is −$0.68, so the one surface that could have
    said caching had net cost the user money was the one hiding it."""
    body = _fn_body(MAIN_TS, "function renderStats(")
    assert "s.total_cache_savings_usd !== 0" in body, \
        "the caching card is gated on being positive again"
    # The exact call: `stats.card.caching_net_cost.title` contains the label key
    # as a substring, so a looser check stays green with the tooltip explaining
    # a net cost above a card still headed "Saved by caching".
    assert 't("stats.card.caching_net_cost")' in body, \
        "a negative balance has no label of its own"
    # The negative label must name the mechanism, not just flip a sign — the
    # user needs to know a cache write costs more than a normal input token.
    assert "twice a normal input token" in EN_JSON["stats.card.caching_net_cost.title"]


def test_a_free_book_does_not_win_cheapest():
    """Two books on the reference library cost exactly $0.00 (free OpenRouter
    models). "Cheapest — X 0.00" is a permanent, uninformative winner."""
    assert "if bc.cost_usd > 0.0" in DB_RS, \
        "zero-cost books can win the cheapest-book race again"
