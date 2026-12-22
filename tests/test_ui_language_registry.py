"""The UI-language list is mirrored by hand in three places. Guard the seams.

Libyx's own interface is offered in English plus every language the target
picker offers, so a reader can drive the app in the language they are
translating *into*. That claim is spread across three hand-written lists and a
directory of files, and every one of the seams fails quietly:

  * `UI_LANGUAGES` (src/i18n/index.ts) — the switcher. A row whose catalog does
    not exist still appears in the dropdown; picking it lands on English
    (`initI18n` resolves an unknown code to `en`), so the control looks broken
    rather than absent.
  * `TARGETS` (scripts/i18n-translate.mjs) — what the sweep generates. A
    language missing here is simply never translated, and nothing says so.
  * `TARGETS` (scripts/i18n-verify.mjs) — what the verifier checks. A language
    missing *here* is the worst of the three: the sweep writes it and the
    verifier reports a clean run over a file it never opened.

Written while adding the thirteen languages the target picker gained in
D-522..D-525 (Albanian, Belarusian, Bosnian, Icelandic, Macedonian, Malayalam,
Traditional Mandarin, Nynorsk, both Serbian alphabets, Tamil, Telugu, Urdu),
which had to touch all three by hand — the same shape that hid a ninth stale
mirror in `test_target_language_registry.py`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.epub import _ENGLISH_TO_BCP47
from app.models import TARGET_LANGUAGES

ROOT = Path(__file__).resolve().parents[1]
INDEX_TS = ROOT / "src" / "i18n" / "index.ts"
LOCALES = ROOT / "src" / "i18n" / "locales"
TRANSLATE_MJS = ROOT / "scripts" / "i18n-translate.mjs"
VERIFY_MJS = ROOT / "scripts" / "i18n-verify.mjs"


def _js_targets(path: Path) -> dict[str, str]:
    """The `TARGETS` object literal, as {code: name given to the model}."""
    src = path.read_text(encoding="utf-8")
    block = src.split("const TARGETS = {", 1)[1].split("\n};", 1)[0]
    body = "\n".join(
        line for line in block.splitlines() if not line.strip().startswith("//")
    )
    return dict(re.findall(r'"?([A-Za-z-]+)"?\s*:\s*"([^"]+)"', body))


def _ui_languages() -> list[tuple[str, str]]:
    """`UI_LANGUAGES`, as [(code, switcher label), ...] in declaration order."""
    src = INDEX_TS.read_text(encoding="utf-8")
    block = src.split("export const UI_LANGUAGES", 1)[1].split("\n];", 1)[0]
    body = "\n".join(
        line for line in block.splitlines() if not line.strip().startswith("//")
    )
    return re.findall(r'\{\s*code:\s*"([^"]+)",\s*name:\s*"([^"]+)"\s*\}', body)


def _rtl_codes() -> set[str]:
    src = INDEX_TS.read_text(encoding="utf-8")
    block = src.split("const RTL_CODES = new Set(", 1)[1].split(")", 1)[0]
    return set(re.findall(r'"([^"]+)"', block))


SWEEP = _js_targets(TRANSLATE_MJS)
UI = _ui_languages()
UI_CODES = [code for code, _ in UI]

# Where a UI locale code is deliberately NOT the code the EPUB writes.
#
#   fil/tl  — the same language under two valid tags. The catalog file has been
#             `fil.json` since the UI was internationalized; the EPUB writes
#             `tl`. `LOCALE_TO_TARGET` already carries both.
#   pt      — the target picker splits Brazilian and European Portuguese
#             because the prose differs; the *interface* strings do not carry
#             that split, so both targets resolve to one catalog.
_UI_CODE_FOR_TARGET = {"Filipino": "fil", "Portuguese (Brazil)": "pt",
                       "Portuguese (Portugal)": "pt"}


def _ui_code_for(language: str) -> str:
    return _UI_CODE_FOR_TARGET.get(language) or _ENGLISH_TO_BCP47[language]


# ── The three mirrors ────────────────────────────────────────────────────────


def test_the_sweep_and_the_verifier_agree():
    """A language the verifier does not know is written and never checked — the
    run reports clean over a file it never opened."""
    assert SWEEP == _js_targets(VERIFY_MJS)


def test_the_switcher_matches_the_sweep_exactly():
    """Same members and the same order: English, then the sweep's list."""
    assert UI_CODES == ["en", *SWEEP]


def test_no_duplicate_codes_or_labels():
    labels = [name for _, name in UI]
    assert len(UI_CODES) == len(set(UI_CODES))
    # Two rows reading the same is worse than a missing row: the user cannot
    # tell which one they picked, and one of them is unreachable.
    assert len(labels) == len(set(labels)), "two switcher rows carry one label"


# ── The mirror that is a directory ───────────────────────────────────────────


@pytest.mark.parametrize("code", [c for c in UI_CODES if c != "en"])
def test_every_switcher_row_has_a_catalog(code: str):
    """A row with no catalog is not absent — it is present and lands on English."""
    assert (LOCALES / f"{code}.json").exists(), (
        f"{code} is offered in the switcher with no {code}.json behind it"
    )


def test_no_orphaned_catalogs():
    """A catalog no row offers is dead weight bundled into main.js — and, after
    a rename, the evidence that the old file was never removed."""
    # Not `glob("*.json")` alone: pathlib, unlike the shell, returns dotfiles,
    # and `.i18n-cache.json` lives in this directory — it would have failed this
    # test forever, on a name that is not a catalog at all.
    on_disk = {p.stem for p in LOCALES.glob("*.json") if not p.name.startswith(".")}
    assert on_disk == set(UI_CODES)


# ── The design claim: read the app in what you translate into ────────────────


@pytest.mark.parametrize(
    "language", [name for name, _ in TARGET_LANGUAGES if name != "English"]
)
def test_every_target_language_is_also_an_interface_language(language: str):
    assert _ui_code_for(language) in UI_CODES, (
        f"Libyx translates into {language} but cannot be read in it"
    )


@pytest.mark.parametrize("code", [c for c in UI_CODES if c != "en"])
def test_every_interface_language_is_also_a_target(code: str):
    reachable = {_ui_code_for(name) for name, _ in TARGET_LANGUAGES}
    assert code in reachable, (
        f"the interface offers {code}, which names no target language"
    )


# ── Direction ────────────────────────────────────────────────────────────────


def test_the_rtl_set_is_exactly_the_right_to_left_scripts():
    assert _rtl_codes() == {"ar", "he", "fa", "ur"}


def test_urdu_is_right_to_left():
    """Urdu is written in the Perso-Arabic script. Left out of RTL_CODES it
    renders as a wall of correctly-translated, wrongly-ordered text."""
    assert "ur" in _rtl_codes()


# ── The four pairs that differ only by script ────────────────────────────────

_SCRIPT_PAIRS = [("zh-Hans", "zh-Hant"), ("sr-Cyrl", "sr-Latn")]


@pytest.mark.parametrize("code", [c for pair in _SCRIPT_PAIRS for c in pair])
def test_a_script_pair_names_its_script_to_the_model(code: str):
    """`TARGETS[code]` is prompt text, not a label. If it does not say which
    script, the model writes both halves in the majority one and the two
    catalogs come out identical."""
    name = SWEEP[code]
    script = {"zh-Hans": "SIMPLIFIED", "zh-Hant": "TRADITIONAL",
              "sr-Cyrl": "CYRILLIC", "sr-Latn": "LATIN"}[code]
    assert script in name, f"{code} is described to the model as {name!r}"


@pytest.mark.parametrize("left,right", _SCRIPT_PAIRS)
def test_a_script_pair_actually_came_back_in_two_scripts(left: str, right: str):
    """The check the prompt wording exists to pass. Compared on the catalogs
    themselves, because a correct prompt that the model ignored looks exactly
    like a correct one that it obeyed."""
    a = json.loads((LOCALES / f"{left}.json").read_text(encoding="utf-8"))
    b = json.loads((LOCALES / f"{right}.json").read_text(encoding="utf-8"))
    shared = [k for k in a if k in b]
    assert shared, "the two catalogs share no keys"
    same = [k for k in shared if a[k] == b[k]]
    # Identical strings are expected where a value is a brand name, a number or
    # a bare placeholder — but not for most of a 2900-key catalog.
    assert len(same) < len(shared) * 0.5, (
        f"{len(same)} of {len(shared)} keys are byte-identical between {left} "
        f"and {right} — one script was written twice"
    )


def test_neither_norwegian_row_is_the_unmarked_one():
    """Bokmål and Nynorsk hold equal official status (D-525), so neither can be
    the row simply labelled "Norsk"."""
    labels = dict(UI)
    assert labels["nb"] != "Norsk" and labels["nn"] != "Norsk"
    assert "bokmål" in labels["nb"].lower()
    assert "nynorsk" in labels["nn"].lower()


# ── The mirror outside the app: what the website advertises ──────────────────
#
# `website/index.html` is deployed on every push to main (D-512), so a stale
# list there is live long before the release that would have caught it. It had
# been wrong since the Portuguese split (D-240): 43 names against 44 targets,
# then 43 against 57. Nothing read it, and it is the first place a prospective
# user looks to find out whether their language is supported.

WEBSITE = ROOT / "website" / "index.html"


def _website_languages() -> list[str]:
    html = WEBSITE.read_text(encoding="utf-8")
    start = html.index('<p class="lang-list">') + len('<p class="lang-list">')
    return [n.strip() for n in html[start:html.index("</p>", start)].split(",")]


def test_the_website_lists_every_target_language():
    assert _website_languages() == sorted({name for name, _ in TARGET_LANGUAGES})


def test_the_website_count_matches_the_list_it_shows():
    """Three separate literals name the number — the meta description, the
    JSON-LD blob and the disclosure summary — and search results quote the
    first two long after the page itself is fixed."""
    html = WEBSITE.read_text(encoding="utf-8")
    n = len(_website_languages())
    assert html.count(f"into {n} languages") == 2, "meta and JSON-LD disagree"
    assert f"<summary>{n} languages</summary>" in html


# ── The bookkeeping mirror: keys English no longer has ───────────────────────
#
# `i18n-verify.mjs` asks whether every English key is PRESENT in a catalog. The
# opposite question had no owner: a key the catalog carries that English has
# dropped. Nothing reads one — i18next only resolves keys the code asks for —
# but the sweep's cache is committed, and it had drifted 82 keys per language
# (3444 in all) past en.json, which reads as a defect to whoever measures it.
#
# Two faults, hiding each other: the catalog prune ran BEFORE the "up to date"
# return, which writes nothing, so a release that only removed English keys
# threw its own prune away; and the cache was never pruned at all.

def _en_keys() -> set[str]:
    return set(json.loads((LOCALES / "en.json").read_text(encoding="utf-8")))


@pytest.mark.parametrize("code", [c for c in UI_CODES if c != "en"])
def test_no_catalog_carries_a_key_english_dropped(code: str):
    keys = set(json.loads((LOCALES / f"{code}.json").read_text(encoding="utf-8")))
    assert not keys - _en_keys()
