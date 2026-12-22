"""The 42 generated catalogs cannot invent an interpolation the code never passes.

Bug-hunt part 10, R7 — docs/FRONTEND_RENDERING_REVIEW_INVESTIGATION.md.

Every non-English catalog is machine output (`scripts/i18n-translate.mjs`), and
the sweep model occasionally writes something that *looks* like i18next syntax.
Danish had `passage{{count, plural}}` in two strings — an invented plural form —
and neither call site passes `count`. i18next's default `skipOnVariables: true`
leaves an unresolvable placeholder in the string verbatim, so the screen read:

    "…poleringen omarbejdede de markerede passage{{count, plural}} men…"

one of them through `innerHTML`. `scripts/i18n-fix-tags.mjs` repairs a *missing*
placeholder and a dropped tag; nothing looked for an EXTRA one, which is why
this survived a repair pass.

The English catalog is the contract: a translation may drop a placeholder (a
language may not need to repeat it) but may never introduce one, because the
call site is written against the English.
"""
from __future__ import annotations

import json
import pathlib
import re

LOCALES = pathlib.Path(__file__).resolve().parents[1] / "src" / "i18n" / "locales"
EN = json.loads((LOCALES / "en.json").read_text(encoding="utf-8"))

_PLACEHOLDER = re.compile(r"\{\{([^}]*)\}\}")


def _names(value: str) -> set[str]:
    """Placeholder names in a catalog value, formatter suffix included.

    The suffix is deliberately NOT stripped: `{{count, plural}}` is a different
    placeholder from `{{count}}` as far as the interpolator is concerned, and it
    is exactly the shape this file exists to catch.
    """
    return {m.strip() for m in _PLACEHOLDER.findall(value or "")}


def _catalogs():
    for path in sorted(LOCALES.glob("*.json")):
        if path.name.startswith(".") or path.name == "en.json":
            continue
        yield path.stem, json.loads(path.read_text(encoding="utf-8"))


def test_no_catalog_introduces_a_placeholder_english_does_not_have():
    offenders: list[str] = []
    for code, cat in _catalogs():
        for key, value in cat.items():
            if key not in EN or not isinstance(value, str):
                continue
            extra = _names(value) - _names(EN[key])
            if extra:
                offenders.append(f"{code}/{key}: {sorted(extra)}")
    assert not offenders, (
        "catalog values carry placeholders the call site never passes — i18next "
        "leaves these on screen verbatim:\n  " + "\n  ".join(offenders)
    )


def test_every_catalog_parses_and_is_flat_strings():
    """`keySeparator`/`nsSeparator` are disabled (src/i18n/index.ts), so a nested
    object would be silently unreachable rather than an error."""
    for code, cat in _catalogs():
        assert isinstance(cat, dict), f"{code}.json is not an object"
        bad = [k for k, v in cat.items() if not isinstance(v, str)]
        assert not bad, f"{code}.json has non-string values: {bad[:5]}"


# ── markup can only reach the DOM through data-i18n-html ────────────────────
_INDEX = pathlib.Path(__file__).resolve().parents[1] / "index.html"
_TEXT_SPEC = re.compile(r'data-i18n="([^"\[\];]+)"')
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")


def test_no_text_bound_key_carries_markup() -> None:
    """`data-i18n` writes textContent; `data-i18n-html` writes innerHTML.

    Bind a key whose value holds `<strong>…</strong>` with the first and the
    tags render as visible characters — in every language at once, because each
    catalog was generated from the tagged English. Two API-help bullets did
    exactly that until 2026-09-05, reading

        <strong>Batch mode is not free.</strong>

    on screen, angle brackets and all. Nothing caught it: the audit only asks
    whether a string is covered, and the catalog check only compares English to
    its translations — both were satisfied by a string that rendered wrong in
    all 56 languages.
    """
    html = _INDEX.read_text(encoding="utf-8")
    offenders = sorted({
        key for key in _TEXT_SPEC.findall(html)
        if key in EN and _TAG.search(EN[key])
    })
    assert not offenders, (
        "these keys hold markup but are bound with data-i18n, so their tags "
        f"will be printed as text: {offenders}. Use data-i18n-html."
    )
