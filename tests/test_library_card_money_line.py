"""The Library row's amount must quote the same figure as the pane beside it.

The row says what a book cost. That is a third consumer of one number, joining
the detail pane and the Stats view, and the history of this repo is that the
third consumer is where they start to disagree (D-288: the panel read one field
of a pair and showed $0.63 for a run that billed $2.19; D-310; D-331).

The SURFACE moved in the Library redesign and these rules did not: the row used
to carry a whole receipt — a model name and a figure per pass, plus their total
— and now carries the total alone, in a column beside the status chip, with the
per-pass detail in the pane's journey where it always also was. So the checks
below read `_libRowAmount` for the row and `renderLibraryDetail` for the pane;
what they check is unchanged.

So the rules pinned here are about OWNERSHIP, not about text:

  * `summaryTotalCost` is the only place that knows "USD wins over the legacy
    EUR key" and "the glossary pass is part of the translation". Both surfaces
    call it; neither re-implements it.
  * `summaryModelLabel` is the only place that knows `model_label` beats a
    lookup on the raw id, so one run cannot be named two ways.
  * The polish call passes NO glossary term. `_attach_glossary_stats` is never
    called from `_save_polish_summary`, so adding it there would bill the
    glossary twice on any book that has one.
  * The card's fields exist under the SAME names on the Rust struct that fills
    them — the D-331 failure was two literals that agreed with each other while
    nobody checked that the keys could match.
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
DB_RS = (REPO / "src-tauri/src/db.rs").read_text(encoding="utf-8")
EN_JSON = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
STYLES = (REPO / "src/styles.css").read_text(encoding="utf-8")


def _fn_body(src: str, header: str) -> str:
    """Body of a `function name(` declaration, by brace matching.

    The opening brace is the first one that ENDS a line — matching the first
    brace outright can return a return-type annotation instead of the body.
    Same helper as test_cost_surfaces_stay_in_lockstep.py.
    """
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


def _rust_struct_fields(name: str) -> set[str]:
    """`pub <field>:` names declared in a Rust struct. serde serializes these
    verbatim (no rename_all on LibraryEntry), so they ARE the JSON keys."""
    start = DB_RS.index(f"pub struct {name} {{")
    end = DB_RS.index("\n}", start)
    return set(re.findall(r"^\s*pub (\w+):", DB_RS[start:end], re.M))


def _ts_interface_fields(name: str) -> set[str]:
    start = MAIN_TS.index(f"interface {name} {{")
    end = MAIN_TS.index("\n}", start)
    return set(re.findall(r"^\s*(\w+):", MAIN_TS[start:end], re.M))


MONEY_FIELDS = {
    "translate_cost_usd",
    "translate_cost_eur",
    "glossary_cost_usd",
    "translate_model",
    "translate_model_label",
    "polish_cost_usd",
    "polish_cost_eur",
    "polish_model",
    "polish_model_label",
    "glossary_only_cost_usd",
    "glossary_only_model",
}


def test_the_money_fields_have_the_same_names_on_both_sides():
    """The bridge, not two literals. A field renamed on one side alone reads as
    `undefined` on the card — a silently missing figure, not an error."""
    rust = _rust_struct_fields("LibraryEntry")
    ts = _ts_interface_fields("LibraryEntry")
    missing_rust = MONEY_FIELDS - rust
    missing_ts = MONEY_FIELDS - ts
    assert not missing_rust, f"LibraryEntry (Rust) is missing {sorted(missing_rust)}"
    assert not missing_ts, f"LibraryEntry (TS) is missing {sorted(missing_ts)}"


def test_the_row_sums_through_the_shared_helper():
    """Not with its own `+`. The sum has one owner; a second one drifts."""
    body = _fn_body(MAIN_TS, "function _libRowAmount(")
    assert "_libTotalSpend(b)" in body, \
        "the row no longer reads its cost through _libTotalSpend"
    for own_sum in ("glossary_cost_usd +", "+ b.glossary_cost_usd", "polish_cost_usd +"):
        assert own_sum not in body, \
            "the row is adding the passes itself instead of asking _libTotalSpend"


def test_the_pane_names_both_models_through_the_shared_helper():
    """The per-pass detail the row gave up. Checking that the helper appears
    *somewhere* in the function passes while one of the two has slipped back to
    a raw-id lookup, which is how two surfaces start naming one run two ways.
    The glossary-only step is excluded on purpose — glossary.json's
    `extracted_by` map carries a bare model id with no label to prefer."""
    body = _fn_body(MAIN_TS, "function renderLibraryDetail(")
    for pass_name in ("translate", "polish"):
        call = f"summaryModelLabel(b.{pass_name}_model_label, b.{pass_name}_model)"
        assert call in body, f"the {pass_name} model is no longer named through {call}"


def test_the_details_panel_sums_through_the_same_helper():
    """The surface the card must agree with. If this stops calling the helper,
    the two can differ again by exactly the glossary — the D-288 bug."""
    body = _fn_body(MAIN_TS, "function _renderSummarySection(")
    assert "summaryTotalCost(" in body, \
        "the Details panel no longer reads its cost through summaryTotalCost"
    assert "summaryModelLabel(" in body, \
        "the Details panel no longer names its model through summaryModelLabel"


def test_the_visible_totals_have_one_owner():
    """Three surfaces now show a total for one book — the row's money line, the
    pane's journey, and (as an ordering) the cost sort. The first two must be
    the SAME number, so both read `_libTotalSpend`, which itself sums through
    `summaryTotalCost` rather than re-adding the raw fields."""
    total = _fn_body(MAIN_TS, "function _libTotalSpend(")
    assert total.count("summaryTotalCost(") == 2, (
        "_libTotalSpend no longer routes both priced passes through the shared "
        "helper — it is re-implementing 'USD wins' or 'the glossary belongs to "
        "the translation' for a third time"
    )
    for surface in ("function _libRowAmount(", "function renderLibraryDetail("):
        assert "_libTotalSpend(b)" in _fn_body(MAIN_TS, surface), (
            f"{surface} computes its own total instead of reading _libTotalSpend"
        )


def test_euros_are_never_added_to_dollars():
    """A book whose translate summary predates the USD switch and whose polish
    does not has two figures in two currencies. There is no single number, and
    printing one would be D-288 wearing a plus sign."""
    body = _fn_body(MAIN_TS, "function _libTotalSpend(")
    assert "p.currency !== currency" in body and "return null" in body, (
        "_libTotalSpend sums across currencies instead of declining to answer"
    )
    pane = _fn_body(MAIN_TS, "function renderLibraryDetail(")
    assert 'finished.currency === "USD"' in pane, (
        "the live run's USD figure is added to a total that may be in euros"
    )


def test_the_row_prints_no_figure_it_cannot_stand_behind():
    """`_libTotalSpend` answers null for a book with nothing spent and for one
    whose passes are in two currencies. Either way the row shows NOTHING, which
    is the only honest reading — a "$0.00" for the first and an invented sum for
    the second are both statements the app cannot support."""
    body = _fn_body(MAIN_TS, "function _libRowAmount(")
    assert "if (!total) return null;" in body, (
        "the row renders an element even when there is no honest total"
    )


def test_usd_wins_over_the_legacy_euro_key():
    """Legacy summaries carry BOTH keys with divergent values (one holds
    cost_eur 0.0 against cost_usd 0.85), so the order of these branches is the
    whole rule."""
    body = _fn_body(MAIN_TS, "function summaryTotalCost(")
    usd = body.index('"USD"')
    eur = body.index('"EUR"')
    assert usd < eur, "the EUR fallback is being read before the canonical USD figure"


def test_the_polish_segment_carries_no_glossary_term():
    """`_attach_glossary_stats` is called from the translate summary and the
    job-completion cost, never from `_save_polish_summary` — so a glossary term
    on the polish side is not a rounding difference, it is the pass billed
    twice."""
    body = _fn_body(MAIN_TS, "function renderLibraryDetail(")
    call = re.search(
        r"summaryTotalCost\(\s*b\.polish_cost_usd\s*,\s*b\.polish_cost_eur\s*([,)])",
        body,
    )
    assert call, "the polish segment no longer reads exactly (usd, eur)"
    assert call.group(1) == ")", \
        "a third argument was added to the polish cost — that double-counts the glossary"


def test_a_translated_book_shows_no_separate_glossary_segment():
    """On a translated book the glossary is already inside the translate figure.
    Rust enforces it by leaving the field None; this pins the frontend's half —
    the segment is gated on that field and nothing else."""
    body = _fn_body(MAIN_TS, "function renderLibraryDetail(")
    assert 'typeof b.glossary_only_cost_usd === "number"' in body, \
        "the glossary segment is no longer gated on the glossary-only field"
    call = re.search(
        r"summaryTotalCost\(\s*b\.translate_cost_usd\s*,\s*b\.translate_cost_eur\s*,"
        r"\s*(b\.\w+)\s*,?\s*\)",
        body,
    )
    assert call, "the translate segment no longer reads (usd, eur, glossary)"
    assert call.group(1) == "b.glossary_cost_usd", (
        f"the translate cost is being summed with {call.group(1)} — the glossary-only "
        "figure belongs to books with no translation, and adding it here would bill "
        "the same passes on both lines"
    )


def test_a_real_charge_never_rounds_down_to_nothing():
    """Two decimals is the colophon's print rule. On screen it prints $0.00 for
    a book that really cost $0.0018 — a false statement, and exactly on the
    cheap models the app exists to make usable."""
    body = _fn_body(MAIN_TS, "function fmtSummaryAmount(")
    assert "abs > 0 && abs < 0.01" in body, \
        "the sub-cent escape hatch is gone; small real charges will print as $0.00"
    assert "toFixed(digits)" in body, "the precision choice is no longer applied"


def test_a_negative_balance_reads_as_a_negative_amount():
    """Costs are never negative, but the prompt-cache BALANCE can be — a write
    that no later read amortized. It must render "−$0.68", not "$-0.68"."""
    body = _fn_body(MAIN_TS, "function fmtSummaryAmount(")
    assert 'amount < 0 ? "−" : ""' in body, "the sign no longer leads"
    assert "Math.abs(amount)" in body, \
        "precision is chosen from the signed value, so a small negative misprints"


def test_the_ghost_rate_button_is_gone_with_its_strings():
    """It opened the Details modal, which is the button beside it. Removing the
    control but leaving the keys would leave a string nothing can reach — and
    the next release would translate it into 42 languages."""
    assert 't("library.action.rate")' not in MAIN_TS, "the Rate button is back"
    for key in ("library.action.rate", "library.action.rate.title"):
        assert key not in EN_JSON, f"{key} is a dead string — nothing renders it"


def test_the_row_amount_is_set_to_align_down_the_column():
    """A column of figures whose digits do not line up is a column you cannot
    read down, and reading down it is the entire reason the amount left the
    sentence under the title and became a column. DESIGN.md §5.4 gives two
    mechanisms for that and asks which one is meant: this is the mono one — a
    figure set as printed matter, not one rewritten in place."""
    block = STYLES[STYLES.index(".library-amount {"):]
    block = block[:block.index("}")]
    assert "var(--font-mono)" in block, \
        "the row's amount is no longer monospaced, so its digits stop aligning"
    assert "font-size: 11px" in block, \
        "the amount should stay at the meta-row size, not grow"
