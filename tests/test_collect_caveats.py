"""The qualifications are demoted, not deleted.

Three paragraphs of bottom-matter met the reader after the picture. All three
were true and earned; none was a headline. "Why two columns" died with the
layout that needed it (the stations say it by position now). These two are
different: they qualify what the picture CAN show, so a reader has to meet the
short form before trusting it — and the full form has to stay reachable, because
"six times denser" and "asks, not gets" are measured claims, not softeners.
"""

from __future__ import annotations

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")
_EN = json.loads((_ROOT / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _modal() -> str:
    start = _HTML.index('<dialog id="collect-modal"')
    return _HTML[start:_HTML.index("</dialog>", start)]


def test_the_short_line_carries_both_qualifications():
    """One line, both facts. A summary that dropped either would leave the
    reader trusting the picture for a reason it does not support."""
    short = _EN["glossary.collect.demo.caveatShort"]
    assert "denser" in short, "the density qualification is missing from the summary"
    assert "asks" in short, "the asks-vs-gets qualification is missing from the summary"


def test_the_full_paragraphs_survive_behind_the_disclosure():
    """Both are measured claims. Compressing them out of the app entirely would
    delete the numbers that justify the summary line."""
    modal = _modal()
    assert 'data-i18n-html="glossary.collect.demo.caveatDensity"' in modal
    assert 'data-i18n-html="glossary.collect.demo.caveatAsks"' in modal
    assert "3,600 characters" in _EN["glossary.collect.demo.caveatDensity"], \
        "the density paragraph lost its measurement"
    # …and they are inside the disclosure, not beside it.
    det = modal[modal.index('<details class="collect-caveat-more">'):]
    det = det[:det.index("</details>")]
    for key in ("caveatDensity", "caveatAsks"):
        assert key in det, f"{key} is not inside the disclosure"


def test_the_summary_line_is_outside_the_disclosure():
    """It is the part a reader must meet without asking; behind the toggle it
    would qualify nothing."""
    modal = _modal()
    short = modal.index("glossary.collect.demo.caveatShort")
    details = modal.index('<details class="collect-caveat-more">')
    assert short < details, "the summary line is hidden inside the disclosure"


def test_the_disclosure_uses_the_apps_own_idiom():
    """`<details>` is what the glossary-help accordion uses. A bespoke
    show/hide here would be a second disclosure idiom in one app."""
    modal = _modal()
    assert '<details class="collect-caveat-more">' in modal
    assert '<summary data-i18n="glossary.collect.demo.caveatMore">' in modal
    assert "glossary.collect.demo.caveatMore" in _EN
