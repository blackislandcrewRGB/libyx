"""The address a dismissed hint travels under exists twice, on purpose.

Python owns the store (`app/proof_flags.py`); TypeScript has to recognise what
comes back out of it, because the review queue filters its own detected flags
against the list the backend returns. Routing detection through the sidecar
just to compute a key would mean a spawn per open, so the duplication is the
lesser evil — but a key that changes on one side and not the other fails in the
worst possible way: the queue looks right for the session and asks the same
question again on the next open, which is precisely the defect the store was
added to fix.

Compares the two literals plus the arithmetic, the same shape as
`test_balance_endpoints_mirror.py` (D-240: five hand-mirrored places, three of
them failing silently).
"""

import re
from pathlib import Path

from app.proof_flags import FLAG_EXCERPT, FLAG_SEP, flag_key

_ROOT = Path(__file__).resolve().parents[1]
_MAIN = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")


def _ts_constant(name: str) -> str:
    match = re.search(rf"^const {name} = (.+);$", _MAIN, re.M)
    assert match, f"{name} is gone from main.ts — the TS side no longer keys its flags"
    return match.group(1)


def _ts_key_body() -> str:
    body = _MAIN[_MAIN.index("function proofFlagKey("):]
    return body[: body.index("\n}\n")]


def test_the_ts_side_was_actually_found() -> None:
    assert "function proofFlagKey(" in _MAIN
    assert "function proofCollapse(" in _MAIN


def test_both_sides_cut_the_excerpt_at_the_same_length() -> None:
    assert _ts_constant("PROOF_FLAG_EXCERPT") == str(FLAG_EXCERPT)


def test_both_sides_join_with_the_same_separator() -> None:
    literal = _ts_constant("PROOF_FLAG_SEP").strip('"')
    assert literal.encode().decode("unicode_escape") == FLAG_SEP, (
        "the two sides would build different keys — every judgement the reader "
        "records would come back unrecognised on the next open"
    )


def test_both_sides_take_the_halves_nearest_the_seam() -> None:
    """The END of the upper and the START of the lower. Reversed on one side,
    every key still looks plausible and none of them matches."""
    body = _ts_key_body()
    assert "slice(-PROOF_FLAG_EXCERPT)" in body, "the upper half is no longer its tail"
    assert "slice(0, PROOF_FLAG_EXCERPT)" in body, "the lower half is no longer its head"
    assert body.index("slice(-PROOF_FLAG_EXCERPT)") < body.index("slice(0, PROOF_FLAG_EXCERPT)")


def test_both_sides_normalise_whitespace_before_measuring() -> None:
    """A correction that only re-wraps a paragraph must not read as a different
    paragraph — and the collapse has to happen BEFORE the cut, or the two sides
    count different characters."""
    assert 'replace(/\\s+/g, " ").trim()' in _MAIN
    body = _ts_key_body()
    assert body.count("proofCollapse(") == 2


def test_the_python_key_is_what_the_ts_arithmetic_would_produce() -> None:
    """One worked example, computed here the way the TS does it."""
    upper = "x" * 200 + "ending here"
    lower = "  starting  there" + "y" * 200
    collapsed_upper = " ".join(upper.split())
    collapsed_lower = " ".join(lower.split())
    expected = FLAG_SEP.join((
        "c1",
        collapsed_upper[-FLAG_EXCERPT:],
        collapsed_lower[:FLAG_EXCERPT],
    ))
    assert flag_key("c1", upper, lower) == expected
