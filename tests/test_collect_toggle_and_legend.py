"""The toggle teaches the rule it switches, and the legend names the stations.

`nonLatin = demoTarget === "ru"` is the whole variable this illustration turns
on — a target that shares the alphabet holds bare names back, one that does not
sends them as spellings. The toggle said only "Swedish | Russian", keeping that
fact a secret which the sent-note and a caveat paragraph then had to reveal in
prose, twice.

The legend has the matching problem at the other end: it named two marks
("reaches the translation" / "collected, not sent") at the bottom of the passage
while the two stations it corresponds to sat opposite under different words.
"""

from __future__ import annotations

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")
_TS = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
_EN = json.loads((_ROOT / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _modal() -> str:
    start = _HTML.index('<dialog id="collect-modal"')
    return _HTML[start:_HTML.index("</dialog>", start)]


def test_the_toggle_states_the_rule_not_just_the_language():
    """The sublabel is the demonstration. Without it the toggle is two proper
    nouns and the reader has to be told elsewhere what they stand for."""
    modal = _modal()
    assert 'data-i18n="glossary.collect.demo.targetSvRule"' in modal
    assert 'data-i18n="glossary.collect.demo.targetRuRule"' in modal
    assert "alphabet" in _EN["glossary.collect.demo.targetSvRule"]
    assert "script" in _EN["glossary.collect.demo.targetRuRule"]


def test_the_toggle_still_carries_the_value_the_handler_reads():
    """The buttons gained children; `data-v` is what both the click handler and
    the sync read, and it lives on the button itself."""
    modal = _modal()
    assert 'data-v="sv"' in modal and 'data-v="ru"' in modal
    assert 'closest("button")' in _TS, \
        "the click handler no longer resolves from a nested element to its button"


def test_the_legend_names_the_two_stations():
    """A mark in the passage and a station opposite are the same fact seen
    twice. Different words for them made the reader do the mapping."""
    assert _EN["glossary.collect.demo.legendSent"] == "sent with every chapter"
    assert _EN["glossary.collect.demo.legendHeld"] == "glossary only"
    # …and those ARE the station headings, so the mapping is nominal.
    assert _EN["glossary.collect.demo.sentTitle"].lower().startswith("sent with every chapter")
    assert "glossary" in _EN["glossary.collect.demo.collectedTitle"].lower()


def test_the_legend_sits_with_the_heading():
    """Under the passage it was below a scrolling region — introduced after the
    thing it explains, and out of view whenever the passage was scrolled."""
    modal = _modal()
    head = modal.index('data-i18n="glossary.collect.demo.passageTitle"')
    legend = modal.index('id="collect-demo-legend"')
    passage = modal.index('id="collect-demo-text"')
    assert head < legend < passage, "the legend is no longer in the passage heading"


def test_the_mark_count_names_its_unit():
    """It counts marks in the passage; the station badges count entries. Two
    quantities under one presentation read as one quantity."""
    assert _EN["glossary.collect.demo.highlighted"] == "{{n}} marks"
    assert _EN["glossary.collect.demo.entries"] == "{{n}} entries"
