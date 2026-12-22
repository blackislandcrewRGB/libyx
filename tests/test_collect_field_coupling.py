"""Each box says what it finds, and points at it.

Ticking a box changed the picture, but the reader had to diff two pictures to
see what changed — the control and its consequence never touched. Two couplings
close that, and both have the same failure mode if done carelessly: a second
source of truth.

  * **The counts** come off the same walk that draws the highlights, so the
    number beside a checkbox and the marks in the passage cannot tell different
    stories. A count computed from `DEMO_FORMS` instead would be a second
    reading — and would disagree the moment a form table and the passage drift.
  * **The hover** is presentation only. It sets a class and changes no state, so
    pointing at a box can never alter what a run collects.
"""

from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TS = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")
_CSS = (_ROOT / "src" / "styles.css").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    start = _TS.index(f"function {name}(")
    return _TS[start:_TS.index("\n}", start)]


def test_the_counts_come_off_the_passage_walk():
    """One producer. The walk that lights the passage is the walk that counts,
    so a highlight without a count (or the reverse) is impossible."""
    body = _fn("renderCollectDemo")
    walk = body[body.index("for (const para of DEMO_PASSAGE)"):body.index('setText("collect-demo-count"')]
    assert "seen[box].add(" in walk, \
        "the per-box counts are no longer accumulated during the passage walk"
    assert "DEMO_FORMS" not in walk, \
        "the counts are being derived from the form tables — a second source"


def test_the_counts_are_distinct_entries_not_occurrences():
    """`cope` appears three times in the sample and is one thing to decide. The
    header badge counts occurrences; a box counting the same way would put two
    different units side by side under one presentation."""
    body = _fn("renderCollectDemo")
    assert "Set<string>" in body and ".toLowerCase()" in body, \
        "the per-box counts no longer de-duplicate"


def test_an_unticked_box_shows_no_count():
    """A "0" reads as "this sample contains none" when it means "you asked for
    none" — and the sample demonstrably contains them, which is the whole point
    of showing it."""
    body = _fn("renderCollectDemo")
    assert 'seen[box].size ? String(seen[box].size) : ""' in body, \
        "an unticked box renders a zero instead of nothing"
    # EVERY rule that paints the pill has to be guarded, not just one of them:
    # the hover rule carries the same substring, so checking that `:not(:empty)`
    # appears somewhere stays green with the base rule painting empty pills.
    unguarded = [
        sel.strip()
        for sel in re.findall(r"([^{}]*\.collect-field-count[^{}]*)\{", _CSS)
        if ":not(:empty)" not in sel
    ]
    assert not unguarded, \
        f"these rules paint a count pill that may be empty: {unguarded}"


def test_a_sense_bearing_name_counts_as_a_name_in_the_passage():
    """It travels through the terms channel, but in the passage it is a name on
    a page. The reader hovering "Names" is pointing at words, not at a routing
    decision."""
    body = _fn("renderCollectDemo")
    assert 'const box = kind === "m" ? "terms" : kind === "i" ? "idioms" : "names";' in body, \
        "the passage's box attribution changed — check the sense-bearing case"


def test_the_hover_changes_nothing_but_presentation():
    """Pointing at a control must not be able to alter what a run collects."""
    start = _TS.index("const focusKind = (kind: string | null)")
    handler = _TS[start:_TS.index("collectFieldsHost?.addEventListener(\"pointerleave\"", start)]
    assert "classList.toggle" in handler, "the hover no longer works by class"
    for forbidden in ("checked", "collectFieldsFromForm", "refreshCollectFields", "renderCollectDemo"):
        assert forbidden not in handler, \
            f"the hover path touches {forbidden} — it is no longer presentation-only"


def test_the_hover_dims_the_others_rather_than_recolouring_the_one():
    """The sent/held marks are the passage's only colour vocabulary and are
    deliberately two KINDS for colourblind safety. Recolouring on hover would
    add a third mark to a legend that names two."""
    block = _CSS[_CSS.index('.collect-passage[class*="is-focus-"]'):]
    block = block[:block.index("}") + 1]
    assert "opacity" in block, "the focus effect is not a dim"
    assert "color" not in block and "background" not in block, \
        "hover recolours the marks instead of dimming the others"


def test_every_row_declares_its_kind():
    """The delegated handler reads `data-kind`; a row without one silently
    stops responding."""
    for kind in ("names", "terms", "idioms"):
        assert f'data-kind="{kind}"' in _HTML, f"the {kind} row declares no kind"
        assert f'id="collect-count-{kind}"' in _HTML, f"the {kind} row has no count slot"
