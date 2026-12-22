"""The illustration's two stations: what is kept, and what is sent.

The old layout filed "Names — held back" INSIDE the "Reaches the translation"
card, dimmed — a negative statement in a positive container, and the reader had
to parse a dim style plus a sub-heading to learn that the card's own heading did
not apply to its first list.

The redesign's one rule, pinned here: **the sent station renders only `sent`
routing states.** What never leaves the glossary says so in the glossary
station, with a tag whose tooltip carries the measured claim that justifies the
routing (bare names inert on same-alphabet targets, D-244/D-267 — measured
three times). Position does the explaining, which is why the "Why two columns"
paragraph could be deleted rather than compressed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TS = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")
_EN = json.loads((_ROOT / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _fn(name: str) -> str:
    start = _TS.index(f"function {name}(")
    return _TS[start:_TS.index("\n}", start)]


def _modal() -> str:
    start = _HTML.index('<dialog id="collect-modal"')
    return _HTML[start:_HTML.index("</dialog>", start)]


def _sent_section() -> str:
    """The sent-station part of the renderer, from its comment to the counter."""
    body = _fn("renderCollectDemo")
    return body[body.index("Station 2"):body.index('setText("collect-demo-c-collected"')]


def test_the_sent_station_holds_no_negatives():
    """Every group appended to `sent` corresponds to a routing state of `sent`.
    The held-back group is the one this forbids: its existence in that panel is
    the bug, not its styling."""
    sent = _sent_section()
    assert "groupNamesHeld" not in sent, \
        "held-back names are filed inside the sent station again"
    assert "groupNamesHeld" not in _TS and "groupNamesHeld" not in _EN, \
        "the held-back group survives somewhere — a dead string for the sweep, or a live regression"
    # The name spellings row is gated on the routing that means "sent".
    assert "if (r.names && r.nonLatin)" in sent, \
        "name spellings are no longer gated on the non-Latin (sent) route"


def test_what_stays_says_so_where_it_is():
    """The tag renders in the GLOSSARY station, gated on the routing's own
    `held` verdict — not on a re-reading of the checkboxes (D-305's rule extends
    to the tag)."""
    body = _fn("renderCollectDemo")
    station1 = body[body.index("Station 1"):body.index("Station 2")]
    assert 'r.n === "held" ? staysAlphabet : undefined' in station1, \
        "the plain-name group no longer tags itself from the routing verdict"
    assert 'r.s !== "held" ? undefined : r.terms ? staysRule : staysAlphabet' in station1, \
        "the sense group's tag no longer distinguishes its two held reasons"


def test_the_tag_carries_the_measured_claim():
    """Deleting the "Why two columns" paragraph is only honest if its measured
    claim survives — on the tag's tooltip, where the entries are."""
    title = _EN["glossary.collect.demo.stays.title"]
    assert "measured" in title and "three times" in title, \
        "the tag tooltip lost the measurement that justifies the routing"
    rule = _EN["glossary.collect.demo.stays.rule"]
    assert "book-wide rule" in rule, \
        "the preserve-policy tag lost its distinct reason"


def test_the_two_held_reasons_are_different_sentences():
    """A sense-bearing name under `preserve` stays for a different reason than a
    bare name on a same-alphabet target. One tooltip for both would attribute
    the wrong measurement to one of them."""
    assert _EN["glossary.collect.demo.stays.title"] != _EN["glossary.collect.demo.stays.rule"]


def test_the_why_two_columns_paragraph_is_gone_everywhere():
    """The stations say it with position now. The paragraph surviving anywhere —
    markup, catalog — would explain a layout that no longer exists."""
    assert "caveatColumns" not in _HTML, "the paragraph is still in the markup"
    assert "glossary.collect.demo.caveatColumns" not in _EN, \
        "the dead string is still in en.json — the sweep would translate it"


def test_the_flow_divider_sits_between_the_stations():
    """The direction is the explanation, so it has to be drawn between the two
    cards — a header above both would label the pile, not the flow."""
    modal = _modal()
    collected = modal.index('id="collect-demo-collected"')
    flow = modal.index('class="collect-station-flow"')
    sent = modal.index('id="collect-demo-sent"')
    assert collected < flow < sent, "the flow divider is not between the stations"
    assert 'data-i18n="glossary.collect.demo.flow"' in modal
    assert "glossary.collect.demo.flow" in _EN


def test_the_station_headings_name_the_stations():
    """"Reaches the translation" as a heading forced the held-group
    contradiction; "Sent with every chapter" states what the station holds and
    when it travels."""
    assert _EN["glossary.collect.demo.collectedTitle"] == "Your glossary"
    assert _EN["glossary.collect.demo.sentTitle"] == "Sent with every chapter"


def test_the_dim_style_died_with_its_group():
    """`is-dim` existed to soften the negative-in-a-positive-container. With the
    container honest, a surviving dim path is an invitation to file the next
    negative the same way."""
    assert "is-dim" not in _TS, "demoGroup can still render a dimmed group"
    styles = (_ROOT / "src" / "styles.css").read_text(encoding="utf-8")
    assert ".dgroup.is-dim" not in styles
