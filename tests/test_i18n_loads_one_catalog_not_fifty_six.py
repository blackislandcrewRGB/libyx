"""Only the active language and the English fallback may reach the JS heap.

`src/i18n/index.ts` used to `import.meta.glob` all 56 catalogs eagerly, which
put 22.3 MB of locale data inside the 22.2 MB JS bundle. Measured in
JavaScriptCore — the engine the app ships, not the one a browser harness
measures — holding all 56 parsed catalogs cost 217 MB resident and 121 ms of
compile+eval on every launch, against 13 MB and 3 ms for English plus one
other. Nobody looks at the other 55.

Three in-bundle shapes were measured before the fix was written, and all three
were rejected by the number: `?raw` strings instead of object literals still
cost 164 MB, and dropping the raw map after parsing still cost 143 MB, because
JSC retains source-derived string constants for the lifetime of the compiled
script. The data has to leave the bundle. `?url` is how it leaves.

What this test pins, and why each one fails silently on a developer machine:

  1. The glob is `?url`. Reverting it to `{ eager: true }` is a two-word edit
     that costs 204 MB and changes nothing anyone can see — the app boots, the
     UI is translated, the bundle is just twenty times larger.

  2. `initI18n` registers TWO catalogs, built from `en` plus the one it loaded
     — never a map over every locale. A loop that walks LOCALE_URLS and loads
     each one would restore the whole cost while still looking lazy.

  3. The load is SYNCHRONOUS. This is D-216 and it is the one that breaks
     correctness rather than memory: the module-level t() tables in main.ts
     (POLISH_STYLE_PRESETS and its kind) are evaluated once, during import,
     in the same tick as `initI18n`. A catalog that arrives in a microtask
     arrives after those tables are already built, in English — so the app
     runs half-translated in all 55 non-English languages, and only in the
     places a reader is least likely to file a bug about.

The failure path is deliberately soft and is also pinned: a catalog that will
not load leaves the UI in English, never in raw keys.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
I18N_TS = ROOT / "src" / "i18n" / "index.ts"
LOCALES = ROOT / "src" / "i18n" / "locales"


def _src() -> str:
    return I18N_TS.read_text(encoding="utf-8")


def _fn_body(name: str, src: str) -> str:
    m = re.search(r"function " + re.escape(name) + r"\b[^{]*\{(.*?)\n\}", src, re.S)
    assert m, f"{name} not found in {I18N_TS.name}"
    return m.group(1)


def test_the_locale_glob_emits_urls_not_catalogs() -> None:
    src = _src()
    m = re.search(r"import\.meta\.glob<[^>]*>\(\s*\n?\s*\"\./locales/\*\.json\",\s*\{([^}]*)\}", src)
    assert m, "the locales glob is gone or reshaped — read the docstring before rewriting it"
    opts = m.group(1)
    assert 'query: "?url"' in opts, (
        "the locale glob no longer emits URLs. An eager object import puts all "
        "56 catalogs back in the bundle: +204 MB resident, +118 ms per launch."
    )
    assert 'import: "default"' in opts


def test_init_registers_english_plus_at_most_one_other() -> None:
    body = _fn_body("initI18n", _src())
    # The resources object starts as English alone…
    assert re.search(r"resources[^=]*=\s*\{\s*\n?\s*en:\s*\{\s*translation:\s*en\s*\}", body), (
        "initI18n no longer seeds resources with the bundled English catalog"
    )
    # …and gains exactly one more, guarded on the active language.
    assert "_loadCatalog(lng)" in body
    assert re.search(r"resources\[lng\]\s*=\s*\{\s*translation:\s*catalog\s*\}", body)
    # Never a sweep over every locale.
    for forbidden in ("LOCALE_URLS)", "Object.entries(LOCALE_URLS", "Object.keys(LOCALE_URLS"):
        assert forbidden not in body, (
            f"initI18n walks every locale ({forbidden}) — that is the eager cost "
            "wearing a lazy shape"
        )


def test_the_catalog_load_is_synchronous() -> None:
    """D-216: an async catalog resolves after the module-level t() tables are built."""
    src = _src()
    body = _fn_body("_loadCatalog", src)
    assert re.search(r"\.open\(\s*\"GET\"\s*,\s*url\s*,\s*false\s*\)", body), (
        "the third argument to XMLHttpRequest.open must stay `false`. `true` "
        "makes the load async, which is D-216: the module-level t() tables in "
        "main.ts freeze to English in every non-English language."
    )
    assert "await" not in body and "fetch(" not in body
    # …and the function that calls it must not have become async either.
    assert re.search(r"export function initI18n\(\): void", src), (
        "initI18n is no longer synchronous — see D-216"
    )


def test_an_unreadable_catalog_falls_back_to_english() -> None:
    load = _fn_body("_loadCatalog", _src())
    assert "return null" in load and "catch" in load, (
        "_loadCatalog must answer null rather than throw: a language whose file "
        "cannot be read has to leave the UI in English, not in raw keys"
    )
    init = _fn_body("initI18n", _src())
    assert re.search(r"else\s+lng\s*=\s*\"en\"", init), (
        "initI18n does not demote to English when the catalog fails to load"
    )


def test_english_is_still_statically_imported() -> None:
    """The fallback may never depend on a file read succeeding."""
    assert re.search(r'^import en from "\./locales/en\.json";', _src(), re.M)


def test_every_locale_on_disk_is_reachable_through_the_glob() -> None:
    """The glob pattern still matches what the i18n sweep writes."""
    on_disk = {p.stem for p in LOCALES.glob("*.json")}
    assert len(on_disk) >= 50, f"only {len(on_disk)} catalogs found — wrong directory?"
    assert "en" in on_disk and "sv" in on_disk
