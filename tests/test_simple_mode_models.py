"""Simple mode's curated model per provider must be a model the app still ships.

Simple mode asks for a provider, not a model: each provider card commits one
hand-picked id (SIMPLE_PROVIDERS in src/main.ts). That id is the only thing
standing between a first-time user and a run, and it reaches the picker through
`applySavedModel`, whose contract is to do NOTHING when the id is unknown — so a
retired model does not fail loudly here, it fails as a Start button that stays
grey with no reason on screen.

Model ids retire on a schedule the app does not control (two cards carry a
"Retiring 14 October 2026" badge as this is written), so "we will remember to
update it" is not a plan. This is the reminder: the suite fails the day the id
leaves the picker, not the day a user meets it.

Three things are checked, because the failure has three shapes:
  1. the id is still an <option> of #model-select — the app knows the model;
  2. it still has a radio card in the translate picker — applySavedModel can
     select it (an OpenRouter id is an option but has no card, and would leave
     the family tab on whatever was there before);
  3. the card sits in the family panel Simple claims it does — a card that
     moved provider would light up the wrong row.
"""
from __future__ import annotations

import pathlib
import re

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_MAIN = (_ROOT / "src/main.ts").read_text(encoding="utf-8")
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")

_ENTRY = re.compile(
    r'\{\s*family:\s*"([a-z]+)",\s*label:\s*"[^"]+",\s*model:\s*"([^"]+)"',
)


def _simple_providers() -> list[tuple[str, str]]:
    block = _MAIN[_MAIN.index("const SIMPLE_PROVIDERS"):]
    block = block[: block.index("];")]
    return _ENTRY.findall(block)


def _translate_picker() -> str:
    """The translate model picker only — the polish picker repeats every card
    under a different radio name, and matching it would pass a model that
    Simple's own picker no longer offers."""
    start = _HTML.index('data-radio-name="model-radio"')
    return _HTML[start : _HTML.index('data-radio-name="polish-model-radio"', start)]


def test_the_table_is_not_empty() -> None:
    """A regex that silently matches nothing would make every test below pass."""
    assert len(_simple_providers()) >= 5


def test_every_simple_model_is_a_shipped_option() -> None:
    select = _HTML[_HTML.index('id="model-select"'):]
    select = select[: select.index("</select>")]
    missing = [m for _f, m in _simple_providers() if f'value="{m}"' not in select]
    assert not missing, (
        f"Simple mode commits model ids that #model-select no longer offers: {missing}. "
        "applySavedModel is a no-op on an unknown id, so this ships as a Start "
        "button that stays grey. Pick the replacement card for that provider."
    )


def test_every_simple_model_has_a_radio_card() -> None:
    picker = _translate_picker()
    missing = [
        m for _f, m in _simple_providers()
        if not re.search(r'input type="radio" name="model-radio" value="%s"' % re.escape(m), picker)
    ]
    assert not missing, (
        f"Simple mode commits model ids with no card in the translate picker: {missing}. "
        "applySavedModel selects a FAMILY TAB from the card, so an id without one "
        "leaves the picker pointed at whatever was selected before."
    )


def test_every_simple_model_sits_in_the_family_it_claims() -> None:
    picker = _translate_picker()
    panels = {
        m.group(1): m.group(0)
        for m in re.finditer(
            r'<div class="family-panel[^"]*" data-family="([a-z]+)".*?(?=<div class="family-panel|\Z)',
            picker, re.S,
        )
    }
    wrong = []
    for family, model in _simple_providers():
        panel = panels.get(family, "")
        if f'value="{model}"' not in panel:
            wrong.append(f"{family} → {model}")
    assert not wrong, (
        f"Simple mode files these models under a provider whose panel does not "
        f"contain them: {wrong}. The card decides which provider row lights up."
    )
