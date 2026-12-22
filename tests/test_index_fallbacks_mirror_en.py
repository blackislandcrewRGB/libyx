"""index.html's English fallbacks must be what en.json says today.

Every `data-i18n` / `data-i18n-html` element in index.html carries English text
inline as well as in the catalog, and only the catalog is what renders:
`translateDOM` overwrites all of it on the first paint. The inline copy is the
fallback for the milliseconds before that, and — because nothing rendered it —
it drifted. Session 348 measured the damage: 18 text nodes, 10 attributes and 7
innerHTML blocks behind en.json. Most were merely tired ("42 languages" when
there are 55; `o3` in two temperature notes long after o3 left the picker). Two
were worse. A VISIBLE <select> in Advanced options still read "Off — the
default, and the only setting we tested" after High became DeepSeek's default,
and Sonnet 5's price tooltip still promised a rise to $3/$15 that Anthropic
cancelled. Both are statements a screenshot could be taken of.

This file is the gate that keeps them equal. It has a cost, and it is the point:
an en.json edit now REQUIRES the matching index.html edit, which is exactly the
double-edit that not doing it let slide for months.

Two deliberate exemptions, both narrow and both listed below.
"""
from __future__ import annotations

import html as htmlmod
import json
import pathlib
import re

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_EN = json.loads((_ROOT / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")

# Keys the code fills through i18next interpolation. Mirroring the catalog
# string would put a literal {{count}} / {{provider}} on screen in the moment
# before the JS that supplies the value runs — a worse fallback than a slightly
# generic one, which is the only reason a fallback exists at all.
INTERPOLATED = {
    "compare.find.undo",             # "Undo those {{count}}"
    "translate.inlineOptions.heading",  # "{{provider}} options"
}

_TEXT_EL = re.compile(r'(<(\w+)[^>]*?data-i18n="([^"\[\];]+)"[^>]*>)(.*?)(</\2>)', re.S)
_HTML_EL = re.compile(r'(<(\w+)[^>]*?data-i18n-html="([^"\[\];]+)"[^>]*>)(.*?)(</\2>)', re.S)
_ATTR_EL = re.compile(r'<\w+[^>]*data-i18n(?:-html)?="([^"]*\[[^"]*)"[^>]*>')
_SPEC = re.compile(r"^\[([^\]]+)\](.+)$")


def _flat(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _drifted(kind: str, key: str, have: str, want: str) -> str:
    return (f"{kind} fallback for {key!r} is not what en.json says.\n"
            f"  index.html: {have[:200]}\n"
            f"  en.json   : {want[:200]}")


def test_text_fallbacks_mirror_the_catalog() -> None:
    bad = []
    for pre, _tag, key, inner, _post in _TEXT_EL.findall(_HTML):
        if key in INTERPOLATED or key not in _EN:
            continue
        have = _flat(htmlmod.unescape(inner))
        want = _flat(_EN[key])
        if have != want:
            bad.append(_drifted("text", key, have, want))
    assert not bad, "\n\n".join(bad)


def test_innerhtml_fallbacks_mirror_the_catalog() -> None:
    """Same rule for the markup-bearing strings, tags included: `data-i18n-html`
    writes innerHTML, so the tags are part of the string, not decoration."""
    bad = []
    for pre, _tag, key, inner, _post in _HTML_EL.findall(_HTML):
        if key in INTERPOLATED or key not in _EN:
            continue
        if _flat(inner) != _flat(_EN[key]):
            bad.append(_drifted("innerHTML", key, _flat(inner), _flat(_EN[key])))
    assert not bad, "\n\n".join(bad)


def test_attribute_fallbacks_mirror_the_catalog_where_they_exist() -> None:
    """An ABSENT attribute is allowed; a WRONG one is not.

    A `title` fallback only buys a hover in the milliseconds before
    translateDOM, so writing 250 characters onto 23 model cards to have one
    (`modelCard.stars.title`) is bloat rather than a fix. A stale one, on the
    other hand, is a wrong sentence that will be read by whoever hovers first.
    """
    bad = []
    for tag in _ATTR_EL.finditer(_HTML):
        for seg in tag.group(1).split(";"):
            spec = _SPEC.match(seg.strip())
            if not spec:
                continue
            attr, key = spec.group(1), spec.group(2)
            if key in INTERPOLATED or key not in _EN:
                continue
            present = re.search(r'\b%s="([^"]*)"' % re.escape(attr), tag.group(0))
            if not present:
                continue
            have = _flat(htmlmod.unescape(present.group(1)))
            want = _flat(_EN[key])
            if have != want:
                bad.append(_drifted(f"[{attr}]", key, have, want))
    assert not bad, "\n\n".join(bad)


def test_the_exemption_list_stays_earned() -> None:
    """An exemption is for a key the CODE interpolates. If a key on the list
    stops carrying a placeholder, the reason it is exempt is gone with it."""
    for key in INTERPOLATED:
        assert key in _EN, f"{key} is exempted from a rule it no longer meets — it is not in en.json"
        assert "{{" in _EN[key], (
            f"{key} no longer interpolates, so it has no claim on an exemption — "
            f"mirror it in index.html and drop it from INTERPOLATED."
        )
