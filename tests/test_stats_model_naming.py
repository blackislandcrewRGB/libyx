"""The Stats tab must not print a model id where a name exists.

`_statsModelLabel` asks the run's own recorded `model_label` first — correct,
and pinned by `test_stats_tab_vocabulary.py`, because the model menus only know
what the app offers TODAY. What that order missed is that the recorded answer is
sometimes the question restated: `app/jobs.py` writes

    COLOPHON_MODEL_LABELS.get(model, model.split("/")[-1])

so a model missing from that map persists its own id-tail as its "friendly
name" — and the tab returned it without ever reaching the menus, which knew the
name perfectly well.

Measured on the 71-book reference library: six of twenty-one distinct ids
displayed raw, and one id ("gemini/gemini-3.5-flash-lite") carried an echo on
one book and a real name on another, so which of the two the tab showed came
down to which book `compute_stats` read first (`or_insert_with`).
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
JOBS_PY = (REPO / "app/jobs.py").read_text(encoding="utf-8")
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


def test_an_echoed_label_is_treated_as_no_label():
    """The whole fix: a recorded label that only says the id again must not
    short-circuit the lookup."""
    body = _fn_body(MAIN_TS, "function _statsModelLabel(")
    assert "_statsLabelIsIdEcho(recorded, id)" in body, (
        "the recorded label is trusted unconditionally again — 'gpt-5.4' was in "
        "the model picker as 'GPT-5.4' the whole time this tab printed the id"
    )
    # And the order the sibling test pins is still the order: record, menus, id.
    assert body.index("s.model_labels") < body.index("_modelLabel(")


def test_the_echo_test_mirrors_the_writers_own_fallback():
    """This can be an equality test rather than a pattern match ONLY because
    the writer's fallback expression is known. If `app/jobs.py` stops deriving
    the fallback from the id's last path segment, the detector goes stale
    silently and this pairing is the only thing that would notice."""
    assert 'model.split("/")[-1]' in JOBS_PY, (
        "app/jobs.py no longer derives its model_label fallback from the id "
        "tail — _statsLabelIsIdEcho in src/main.ts is now guessing"
    )
    body = _fn_body(MAIN_TS, "function _statsLabelIsIdEcho(")
    assert 'raw.split("/").pop()' in body, "the detector stopped mirroring the tail rule"
    assert "l === raw" in body, "an id echoed whole (no slash) is not detected"


def test_an_unknown_id_is_prettified_rather_than_printed_raw():
    """A user-managed OpenRouter id is in no menu and no colophon map by
    construction — nothing can name it, so the last resort must still be
    readable rather than `openrouter/qwen/qwen3-8b`."""
    body = _fn_body(MAIN_TS, "function _statsModelLabel(")
    assert "_prettifyModelId(id)" in body, "the raw id is the fallback again"
    assert body.rstrip().endswith("_prettifyModelId(id);\n}".rstrip("}").rstrip()) or \
        "return _prettifyModelId(id);" in body.splitlines()[-2], \
        "prettifying is not the LAST resort"

    pretty = _fn_body(MAIN_TS, "function _prettifyModelId(")
    # The version is the half that must survive — two ids differing only in
    # their version must not render alike.
    assert "split(/[-_]/)" in pretty, "the id is no longer split into tokens"
    assert "toUpperCase" in pretty


def test_the_vendor_path_is_dropped_but_the_provenance_is_not():
    """Stripping "openrouter/" from the label is only honest if something else
    says where the model came from — otherwise a custom id and a first-class
    one look identical."""
    pretty = _fn_body(MAIN_TS, "function _prettifyModelId(")
    assert 'id.split("/")' in pretty, "vendor path segments are kept in the label"
    via = _fn_body(MAIN_TS, "function _statsModelVia(")
    assert '"openrouter/"' in via
    assert 't("stats.label.via_openrouter")' in via, \
        "the provenance suffix is a hardcoded string"
    assert "OpenRouter" in EN_JSON["stats.label.via_openrouter"]


def test_every_model_bearing_section_carries_the_provenance():
    """One naming convention across the whole view, or none: a model named in
    the cost table and the same model named in the distribution below it must
    agree about whether it is a custom entry."""
    body = _fn_body(MAIN_TS, "function renderStats(")
    for where in ("costRowsFor", "errRowsFor"):
        block = _fn_body(MAIN_TS, f"const {where} = ") if f"const {where} = (" not in body \
            else body[body.index(f"const {where} = "):]
        assert "_statsModelVia" in block[:600], f"{where} rows drop the provenance"
    assert "subFor: k => _statsModelVia(k)" in body, \
        "the by-model distribution drops the provenance the cost table carries"


def test_a_sub_cent_figure_does_not_out_precision_the_column():
    """`fmtSummaryAmount` widens to four decimals below a cent so a real charge
    never prints as $0.00. In a column of two-decimal figures that makes the
    least significant number the widest and most precise-looking one."""
    body = _fn_body(MAIN_TS, "function _statsMoney(")
    assert "fmtSummaryAmount(amount)" in body, \
        "the exact figure is no longer produced by the app's money formatter"
    assert "abs < 0.01" in body
    assert 't("stats.money.underCent")' in body
    assert EN_JSON["stats.money.underCent"] == "<$0.01"
    # The exact value has to survive into the tooltip — the display is a
    # rounding, and a rounding that loses the number is a lie about a charge.
    assert "exact" in body


def test_counts_are_shown_against_the_whole_they_came_from():
    """"34" says nothing that "34 · 48 %" does not say better, and each of these
    distributions partitions a book set, so the whole is the column sum."""
    body = _fn_body(MAIN_TS, "function renderStatsSection(")
    assert "rows.reduce((n, r) => n + r.count, 0)" in body, \
        "the share is computed against something other than the section's own sum"
    assert 't("stats.value.countShare"' in body
    for token in ("{{count}}", "{{pct}}"):
        assert token in EN_JSON["stats.value.countShare"]


def test_bars_scale_against_their_own_section():
    """A bar's length is only ever a claim about its neighbours. One renderer
    now, so there is one place this can be got wrong."""
    body = _fn_body(MAIN_TS, "function renderStatsRows(")
    assert "Math.max(...rows.map(r => r.value), Number.EPSILON)" in body
    row = _fn_body(MAIN_TS, "function statsBarRow(")
    assert "(r.value / max)" in row
    assert "max: number" in MAIN_TS[MAIN_TS.index("function statsBarRow("):
                                    MAIN_TS.index("function statsBarRow(") + 200], \
        "the row no longer takes its scale from the caller"
