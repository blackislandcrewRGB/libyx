"""The glossary estimate has to price every call the glossary phase makes.

D-251 corrected PASS1A_INPUT_TOKS from 5 000 to 30 000 because the estimate was
2.6x low on the tier above the default — an error sitting on exactly the line a
user reads while deciding whether a stronger extraction model is affordable. The
same session then added two more calls on that same model inside
build_glossary_fast, and neither reached the estimate.

These pin the coupling: the code makes three calls, the estimate prices three
calls, and the constants stay inside the band that was measured over the real
64-book library (session 201, D-260) rather than drifting back to a guess.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MAIN_TS = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")
GLOSSARY_PY = (ROOT / "app" / "glossary.py").read_text(encoding="utf-8")


def _const(name: str) -> int:
    m = re.search(rf"const {name}\s*=\s*([\d_]+);", MAIN_TS)
    assert m, f"{name} not found in src/main.ts"
    return int(m.group(1).replace("_", ""))


def test_pass_1a_is_still_the_measured_value() -> None:
    """Guards the regex above: if this drifts, every band below is vacuous."""
    assert _const("PASS1A_INPUT_TOKS") == 30_000
    assert _const("PASS1A_OUTPUT_TOKS") == 3_000


@pytest.mark.parametrize("name,low,high", [
    # MEASURED over 64 books: candidate-pass prompt median 1 366, p90 1 883;
    # top-up prompt median 553, p90 855. Both prompts are built by pure code, so
    # the input side is exact. The bands allow a re-measurement to move the
    # numbers, not a future edit to zero them.
    ("GLOSSARY_CANDIDATE_INPUT_TOKS", 1_000, 2_500),
    ("GLOSSARY_TOPUP_INPUT_TOKS", 500, 1_500),
    # Output is one JSON row per entry: top-up median 64 rows x ~28 tok, p90
    # ~4 k; candidate pass bounded by its merge cap of 40 rows x ~40 tok.
    ("GLOSSARY_CANDIDATE_OUTPUT_TOKS", 1_000, 4_000),
    ("GLOSSARY_TOPUP_OUTPUT_TOKS", 1_000, 4_000),
])
def test_the_supplement_constants_stay_in_the_measured_band(name, low, high) -> None:
    assert low <= _const(name) <= high


def test_the_glossary_line_prices_the_supplements() -> None:
    """The constants existing is not the fix — being summed into the estimate is."""
    m = re.search(r"const glossary = glossaryFastModel\s*\?(.*?):\s*0;",
                  MAIN_TS, re.S)
    assert m, "the glossary estimate expression was not found"
    expr = m.group(1)
    assert "PASS1A_INPUT_TOKS" in expr and "PASS1A_OUTPUT_TOKS" in expr
    assert "GLOSSARY_SUPPLEMENT_INPUT_TOKS" in expr, (
        "the estimate prices Pass 1a only; the candidate pass and the name-form "
        "top-up run on the same model on nearly every book"
    )
    assert "GLOSSARY_SUPPLEMENT_OUTPUT_TOKS" in expr


def test_the_supplement_totals_are_the_sum_of_their_parts() -> None:
    """No third hand-maintained number to drift."""
    for total, parts in (
        ("GLOSSARY_SUPPLEMENT_INPUT_TOKS",
         ("GLOSSARY_CANDIDATE_INPUT_TOKS", "GLOSSARY_TOPUP_INPUT_TOKS")),
        ("GLOSSARY_SUPPLEMENT_OUTPUT_TOKS",
         ("GLOSSARY_CANDIDATE_OUTPUT_TOKS", "GLOSSARY_TOPUP_OUTPUT_TOKS")),
    ):
        m = re.search(rf"const {total} =\s*(.*?);", MAIN_TS, re.S)
        assert m, f"{total} not found"
        for part in parts:
            assert part in m.group(1), f"{total} does not add {part}"


def test_the_two_calls_being_priced_actually_happen() -> None:
    """The other half of the coupling: if a supplement is ever removed from
    build_glossary_fast, this estimate becomes an over-charge and this test says
    where to look."""
    m = re.search(r"async def build_glossary_fast\(.*?\n    return result",
                  GLOSSARY_PY, re.S)
    assert m, "build_glossary_fast not found"
    body = m.group(0)
    assert "classify_candidates(" in body
    assert "top_up_name_renderings(" in body
