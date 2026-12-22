"""The language picker carries its own caveat, and the caveat is not dead chrome.

The 42 non-English catalogues are produced by `scripts/i18n-translate.mjs`, a
paid sweep run once per release rather than per change (memory: never inside a
feature change). So the interface trails the English source by design — and
without saying so, a user who switches language and meets an English button
concludes the app is half-finished. The "!" beside `#ui-lang-select` says it.

Wiring is hand-mirrored ids across index.html and src/main.ts, the same shape
`test_help_modal_wiring.py` gates: the failure mode is a control that is
present, looks right, and does nothing. It cannot be caught in the Vite preview
either — the preview aborts before the DOMContentLoaded handler runs, so any
verification there is layout only (D-235).

One extra rule for THIS control: it explains why translations lag, so it must
never claim the books are affected. That is a different, much more alarming
sentence, and the footer exists to rule it out.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "index.html"
MAIN_TS = ROOT / "src" / "main.ts"
EN_JSON = ROOT / "src" / "i18n" / "locales" / "en.json"
I18N_SCRIPT = ROOT / "scripts" / "i18n-translate.mjs"

_TRIPLE = ("ui-lang-caveat-btn", "ui-lang-caveat-popover", "ui-lang-caveat-close")


def _html() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


def _popover_triples() -> list[tuple[str, ...]]:
    """Every registerInfoPopover(...) call site, as its three element ids."""
    src = MAIN_TS.read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r"registerInfoPopover\(\s*\n?\s*document\.getElementById", src):
        ids = re.findall(r'getElementById\("([^"]+)"\)', src[m.start():m.start() + 400])
        assert len(ids) >= 3, f"registerInfoPopover call site parsed as {ids}"
        out.append(tuple(ids[:3]))
    return out


def test_the_marker_is_wired_to_its_popover() -> None:
    assert _TRIPLE in _popover_triples(), (
        "the language caveat is not registered — the '!' would open nothing. "
        f"Wired: {_popover_triples()}"
    )


def test_the_three_ids_exist_in_the_markup() -> None:
    ids = set(re.findall(r'id="([^"]+)"', _html()))
    missing = [i for i in _TRIPLE if i not in ids]
    assert not missing, f"src/main.ts references ids index.html lacks: {missing}"


def test_the_marker_sits_next_to_the_language_picker() -> None:
    """"Next to" is the whole point — a caveat parked elsewhere in the header
    explains nothing about the control it belongs to."""
    html = _html()
    select_end = html.index("</select>", html.index('id="ui-lang-select"'))
    marker = html.index('id="ui-lang-caveat-btn"')
    assert select_end < marker, "the marker moved above the picker"
    # From the picker's closing tag up to the marker's OWN opening tag.
    between = html[select_end:html.rindex("<button", select_end, marker)]
    for control in ("<button", "<select", "<input"):
        assert control not in between, (
            f"a {control} slipped between the picker and its caveat marker")


def test_the_popover_is_anchored_rather_than_in_the_flow() -> None:
    """The base .info-popover is a flow element with a bottom margin. Dropped
    into the header's flex strip it would either stretch the row or shove the
    tabs down the page."""
    html = _html()
    block = html[html.index('id="ui-lang-caveat-popover"'):][:200]
    assert "info-popover-anchored" in block, "popover lost its anchored variant"
    css = (ROOT / "src" / "styles.css").read_text(encoding="utf-8")
    rule = css.split(".info-popover-anchored {", 1)[1].split("}", 1)[0]
    assert "position: absolute" in rule, rule
    # <header> is the positioning context it hangs from; if that goes, the
    # popover escapes to the viewport corner.
    header_rule = css.split("\nheader {", 1)[1].split("}", 1)[0]
    assert "position: relative" in header_rule, header_rule


def test_every_key_it_references_is_in_the_catalog() -> None:
    """A missing key renders as the raw key string, not the inline English
    (src/i18n/index.ts::applySpec)."""
    catalog = json.loads(EN_JSON.read_text(encoding="utf-8"))
    html = _html()
    block = html[html.index('id="ui-lang-caveat-btn"'):
                 html.index("</header>")]
    keys = set()
    for spec in re.findall(r'data-i18n(?:-html)?="([^"]+)"', block):
        for seg in spec.split(";"):
            attr = re.match(r"^\[([^\]]+)\](.+)$", seg.strip())
            keys.add(attr.group(2) if attr else seg.strip())
    keys.add("header.uiLang.caveat.aria")   # on the button itself
    missing = sorted(k for k in keys if k not in catalog)
    assert not missing, f"missing from en.json: {missing}"


def test_the_copy_does_not_worry_the_user_about_their_books() -> None:
    catalog = json.loads(EN_JSON.read_text(encoding="utf-8"))
    footer = catalog["prose.pop.uiLang.footer"].lower()
    assert "books you translate" in footer and "full quality" in footer, (
        "the footer no longer separates the app's own UI from the user's books "
        "— without it, 'translations are behind' reads as a warning about the "
        "translation the user is paying for")


def test_the_language_count_matches_the_sweep() -> None:
    """The copy names a number. It is read from the sweep's own target list, so
    adding a language and forgetting the sentence fails here."""
    targets = I18N_SCRIPT.read_text(encoding="utf-8") \
        .split("const TARGETS = {", 1)[1].split("\n};", 1)[0]
    n = len(re.findall(r'["\w-]+:\s*"', targets))
    claimed = json.loads(EN_JSON.read_text(encoding="utf-8"))["prose.pop.uiLang.p1"]
    assert f"{n} languages" in claimed, (
        f"the sweep covers {n} languages; the copy says something else: {claimed}")
