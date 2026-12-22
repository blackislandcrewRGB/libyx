"""The target-language list is mirrored by hand in five places. Guard the seams.

`app.models.TARGET_LANGUAGES` carries the instruction "Mirrors
#target-language-select in index.html … keep the two in sync", and nothing
enforced it. The other three mirrors are worse than cosmetic if they drift,
because each one fails *quietly*:

  * `app.epub._ENGLISH_TO_BCP47` — a miss means `apply_translation_metadata`
    writes no `lang=` for the book, so the EPUB never declares what it is.
  * `app.colophon._L10N` — a miss falls back to English (`_L10N_FALLBACK`), so
    the colophon page silently ships in the wrong language.
  * `app.typography._QUOTE_STYLES` — a miss leaves canonical ASCII quotes. This
    one is *allowed* to be sparse by design (the table is deliberately
    conservative), so it is asserted differently from the rest.

Written while splitting "Portuguese" into its Brazilian and European variants,
which had to touch every one of these by hand.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import app.colophon as colophon_module
from app.colophon import _L10N, _get_l10n, bcp47_to_english_name
from app.epub import _ENGLISH_TO_BCP47
from app.glossary import target_uses_non_latin_script
from app.language_check import language_code
from app.models import TARGET_LANGUAGES
from app.typography import _QUOTE_STYLES, has_style

_INDEX_HTML = Path(__file__).resolve().parents[1] / "index.html"
_LANGUAGES = [name for name, _ in TARGET_LANGUAGES]


def _html_target_options() -> list[str]:
    """The <option> values inside #target-language-select."""
    html = _INDEX_HTML.read_text(encoding="utf-8")
    start = html.index('<select id="target-language-select"')
    end = html.index("</select>", start)
    return re.findall(r'<option value="([^"]+)"', html[start:end])


# ── The five mirrors ─────────────────────────────────────────────────────────


def test_html_and_python_lists_match_exactly():
    """Same members and same order — the Python list claims to mirror the HTML."""
    assert _html_target_options() == _LANGUAGES


def test_target_languages_have_no_duplicates():
    assert len(_LANGUAGES) == len(set(_LANGUAGES))


@pytest.mark.parametrize("language", _LANGUAGES)
def test_every_target_language_has_a_bcp47_code(language: str):
    assert language in _ENGLISH_TO_BCP47, (
        f"{language!r} has no BCP-47 code — the output EPUB would declare no language"
    )


@pytest.mark.parametrize("language", _LANGUAGES)
def test_every_target_language_has_colophon_strings(language: str):
    """A miss here is invisible: _get_l10n falls back to English silently."""
    assert language in _L10N, f"{language!r} would ship an English colophon"


@pytest.mark.parametrize("language", _LANGUAGES)
def test_colophon_lang_attribute_matches_the_bcp47_map(language: str):
    """The colophon page's own `lang` must agree with the book's."""
    assert _get_l10n(language)["lang"] == _ENGLISH_TO_BCP47[language]


def test_quote_styles_only_contains_real_targets():
    """The table is allowed to be sparse, but never to hold a dead key.

    Keys are lowercased target names. An entry that matches no selectable
    language is either a typo or a leftover, and in both cases it silently
    never applies.
    """
    selectable = {name.lower() for name in _LANGUAGES}
    # Values retired from the picker keep their entry on purpose so an older
    # book re-finalizes exactly as it was first typeset.
    retired = {"portuguese", "norwegian"}
    unknown = set(_QUOTE_STYLES) - selectable - retired
    assert not unknown, f"_QUOTE_STYLES has keys matching no target language: {unknown}"


# ── The Portuguese split specifically ────────────────────────────────────────


def test_both_portuguese_variants_are_selectable():
    assert "Portuguese (Brazil)" in _LANGUAGES
    assert "Portuguese (Portugal)" in _LANGUAGES


def test_bare_portuguese_is_no_longer_selectable():
    """Forcing the choice is the point; the value stays mapped for old books."""
    assert "Portuguese" not in _LANGUAGES
    assert "Portuguese" in _ENGLISH_TO_BCP47
    assert "Portuguese" in _L10N


def test_variants_carry_their_region_subtag():
    assert _ENGLISH_TO_BCP47["Portuguese (Brazil)"] == "pt-BR"
    assert _ENGLISH_TO_BCP47["Portuguese (Portugal)"] == "pt-PT"


def test_brazilian_and_european_quotes_actually_differ():
    """The reason the split was worth doing.

    Before it, one "portuguese" entry gave every Brazilian book European
    guillemets — a mark Brazilian publishing does not use.
    """
    br = _QUOTE_STYLES["portuguese (brazil)"]
    pt = _QUOTE_STYLES["portuguese (portugal)"]
    assert br == ("“", "”")
    assert pt == ("«", "»")
    assert br != pt
    assert has_style("Portuguese (Brazil)") and has_style("Portuguese (Portugal)")


def test_colophon_strings_are_regionally_correct():
    """Not a copy of each other — the EP forms would read wrong in Brazil."""
    br, pt = _get_l10n("Portuguese (Brazil)"), _get_l10n("Portuguese (Portugal)")
    assert br["sections_preserved"] == "Seções preservadas:"
    assert pt["sections_preserved"] == "Secções preservadas:"
    assert br["cache_saved"] == "economizado"
    assert pt["cache_saved"] == "poupado"
    assert "arquivo fonte" in br["auto_norm_no_source"]
    assert "ficheiro fonte" in pt["auto_norm_no_source"]


@pytest.mark.parametrize(
    "code,expected",
    [
        ("pt-BR", "Portuguese (Brazil)"),
        ("pt-PT", "Portuguese (Portugal)"),
        ("pt-br", "Portuguese (Brazil)"),
        ("pt", "Portuguese"),          # bare code keeps the parent label
        ("en-US", "English"),          # every other region still shares a label
        ("nb-NO", "Norwegian (Bokmål)"),  # a standard Libyx now offers by name
    ],
)
def test_bcp47_to_english_name_resolves_variants(code: str, expected: str):
    assert bcp47_to_english_name(code) == expected


@pytest.mark.parametrize(
    "language", ["Portuguese (Brazil)", "Portuguese (Portugal)", "Portuguese"],
)
def test_wrong_language_guard_reduces_variants_to_one_detector_code(language: str):
    """py3langid classifies languages, not locales — all three must give "pt"."""
    assert language_code(language) == "pt"


# ── The mirror that cannot be checked after import ───────────────────────────
#
# Every test above reads the *evaluated* tables. A dict literal with the same key
# twice evaluates to one entry, so a collision is invisible to all of them: Python
# keeps the last block and drops the earlier one without a word. `_L10N` carried
# `"Mandarin (Simplified)"` twice — 46 blocks, 45 languages — with genuinely
# different strings on both sides ("作者不详"/"佚名", "原文语言："/"源语言："), and the
# dead half sat there unread. The only place the collision still exists is the
# source text, so that is what this reads.


def _l10n_literal_keys() -> list[tuple[str, int]]:
    """The keys as WRITTEN, with line numbers, before Python collapses any."""
    source = Path(colophon_module.__file__).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        target = None
        if isinstance(node, ast.AnnAssign):
            target = getattr(node.target, "id", None)
        elif isinstance(node, ast.Assign) and node.targets:
            target = getattr(node.targets[0], "id", None)
        if target == "_L10N" and isinstance(node.value, ast.Dict):
            return [(key.value, key.lineno) for key in node.value.keys]
    raise AssertionError("_L10N is no longer a single dict literal named _L10N")


def test_colophon_table_has_no_duplicate_language_blocks():
    written = _l10n_literal_keys()
    names = [name for name, _ in written]
    seen: set[str] = set()
    duplicated = {n for n in names if n in seen or seen.add(n)}
    collisions = {
        name: [line for n, line in written if n == name] for name in duplicated
    }
    assert not collisions, (
        f"_L10N declares a language more than once: {collisions}. Python keeps "
        f"only the LAST block, so every earlier one is dead text nobody reads — "
        f"and the evaluated table looks fine, which is why no other test here "
        f"can see it. {len(names)} blocks written for {len(set(names))} languages."
    )


def test_the_duplicate_check_reads_the_source_not_the_dict():
    """Guard the guard: the evaluated dict can never show a collision.

    If this drifts, the check above has silently started measuring the same
    thing every other test in this file already measures, and is worth nothing.
    """
    assert len(_l10n_literal_keys()) == len(_L10N), (
        "literal-key count drifted from the evaluated table — either a duplicate "
        "crept back in, or _L10N stopped being a single literal"
    )


# ── Both Han scripts ─────────────────────────────────────────────────────────


def test_both_mandarin_scripts_are_selectable():
    assert "Mandarin (Simplified)" in _LANGUAGES
    assert "Mandarin (Traditional)" in _LANGUAGES


def test_each_han_script_carries_its_script_subtag():
    """A bare "zh" would leave one of the two guessable, which is the whole bug.

    The scripts share codepoints whose glyph forms differ, so a reading system
    that has to guess renders one of them with the other's forms.
    """
    assert _ENGLISH_TO_BCP47["Mandarin (Simplified)"] == "zh-Hans"
    assert _ENGLISH_TO_BCP47["Mandarin (Traditional)"] == "zh-Hant"


def test_traditional_and_simplified_quotes_actually_differ():
    """The typographic reason the pair is worth splitting.

    Taiwan/Hong Kong typesetting uses corner brackets; the Mainland uses the
    fullwidth curly pair. One entry for "Chinese" would have given every Taiwan
    book a mark its publishers do not use — the pt-BR/pt-PT mistake again.
    """
    simplified = _QUOTE_STYLES["mandarin (simplified)"]
    traditional = _QUOTE_STYLES["mandarin (traditional)"]
    assert simplified == ("“", "”")
    assert traditional == ("「", "」")
    assert simplified != traditional
    assert has_style("Mandarin (Simplified)") and has_style("Mandarin (Traditional)")


def test_colophon_strings_are_not_a_character_conversion():
    """Taiwan vocabulary, not Mainland vocabulary in Traditional glyphs.

    Each pair below is a real lexical split, not a glyph variant: converting
    characters alone would leave the Mainland word standing and read as a bad
    translation to the reader it is for.
    """
    simplified, traditional = (
        _get_l10n("Mandarin (Simplified)"),
        _get_l10n("Mandarin (Traditional)"),
    )
    assert simplified["cache"] == "缓存："
    assert traditional["cache"] == "快取："
    assert "运行" in simplified["runtime"]
    assert "執行" in traditional["runtime"]
    assert "人工智能" in simplified["intro"]
    assert "人工智慧" in traditional["intro"]
    assert "文件" in simplified["auto_norm_no_source"]
    assert "檔案" in traditional["auto_norm_no_source"]


@pytest.mark.parametrize(
    "code,expected",
    [
        ("zh-Hant", "Mandarin (Traditional)"),
        ("zh-hant", "Mandarin (Traditional)"),
        ("zh-Hans", "Mandarin (Simplified)"),
        ("zh", "Mandarin (Simplified)"),   # unqualified: the world's default
        ("zh-TW", "Mandarin (Simplified)"),  # region without script: parent label
    ],
)
def test_bcp47_to_english_name_resolves_han_scripts(code: str, expected: str):
    assert bcp47_to_english_name(code) == expected


@pytest.mark.parametrize(
    "language", ["Mandarin (Simplified)", "Mandarin (Traditional)"],
)
def test_wrong_language_guard_reduces_han_scripts_to_one_detector_code(language: str):
    """py3langid has one "zh" class — the script subtag must not reach it."""
    assert language_code(language) == "zh"


# ── The sixth mirror: the non-Latin script gate ──────────────────────────────
#
# Not in the module docstring's list of five because it was not known to be a
# mirror. `_NON_LATIN_SCRIPT_LANGUAGES` (app/glossary.py) enumerates language
# NAMES, and it listed five plausible spellings of Chinese — "chinese",
# "mandarin", "mandarin chinese", "simplified chinese", "traditional chinese" —
# and not the one Libyx actually uses. So the gate read False for the only
# Chinese target that existed, and a Han-script book got no transliteration
# instruction at all: exactly the case N2 exists for, silently off. A miss here
# is invisible in the same way the colophon's is.

_NON_LATIN_TARGETS = [
    "Arabic", "Belarusian", "Bengali", "Bulgarian", "Greek", "Hebrew", "Hindi",
    "Japanese", "Korean", "Macedonian", "Malayalam", "Mandarin (Simplified)",
    "Mandarin (Traditional)", "Marathi", "Persian", "Russian",
    "Serbian (Cyrillic)", "Tamil", "Telugu", "Thai", "Ukrainian", "Urdu",
]


@pytest.mark.parametrize("language", _NON_LATIN_TARGETS)
def test_non_latin_targets_trip_the_transliteration_gate(language: str):
    assert language in _LANGUAGES, f"{language!r} is not a selectable target"
    assert target_uses_non_latin_script(language), (
        f"{language!r} is written in a non-Latin script but the gate reads False "
        f"— name_renderings will stay empty and names will drift across chapters"
    )


def test_every_other_target_is_latin_script():
    """The complement, so a new non-Latin target cannot be added and forgotten."""
    for language in _LANGUAGES:
        if language in _NON_LATIN_TARGETS:
            continue
        assert not target_uses_non_latin_script(language), (
            f"{language!r} trips the non-Latin gate but is not listed as one — "
            f"add it to _NON_LATIN_TARGETS here if that is correct"
        )


# ── Serbian: one language, two alphabets, both selectable ────────────────────


def test_both_serbian_alphabets_are_selectable():
    assert "Serbian (Cyrillic)" in _LANGUAGES
    assert "Serbian (Latin)" in _LANGUAGES


def test_bare_serbian_is_a_source_value_only():
    """Which alphabet a SOURCE book is set in changes nothing downstream — the
    detector reduces both to "sr" — so the source picker keeps the plain name.
    On the target side the edition has to declare what it is."""
    assert "Serbian" not in _LANGUAGES
    assert "Serbian" in _ENGLISH_TO_BCP47
    assert _ENGLISH_TO_BCP47["Serbian"] == "sr"


def test_each_serbian_alphabet_carries_its_script_subtag():
    assert _ENGLISH_TO_BCP47["Serbian (Cyrillic)"] == "sr-Cyrl"
    assert _ENGLISH_TO_BCP47["Serbian (Latin)"] == "sr-Latn"


def test_only_the_cyrillic_serbian_trips_the_transliteration_gate():
    """The one language here whose script is a choice, not a property.

    Transliterating names into the target script is meaningless for the Latin
    edition, and the gate has to tell the two apart — which is exactly what a
    single "serbian" entry could not do.
    """
    assert target_uses_non_latin_script("Serbian (Cyrillic)")
    assert not target_uses_non_latin_script("Serbian (Latin)")


def test_the_two_serbian_colophons_are_the_same_text_in_two_alphabets():
    """Written once and transliterated, so they cannot drift apart in meaning.

    Serbian's alphabets map 1:1, so any pair that fails to round-trip is a typo
    in one of them rather than a translation choice.
    """
    cyrillic, latin = _get_l10n("Serbian (Cyrillic)"), _get_l10n("Serbian (Latin)")
    table = {
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "đ", "е": "e",
        "ж": "ž", "з": "z", "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "lj",
        "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s",
        "т": "t", "ћ": "ć", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "č",
        "џ": "dž", "ш": "š",
    }
    table.update({
        k.upper(): (v.capitalize() if len(v) > 1 else v.upper())
        for k, v in table.items()
    })
    for key in cyrillic:
        if key == "lang":
            continue
        expected = "".join(table.get(ch, ch) for ch in cyrillic[key])
        assert latin[key] == expected, (
            f"{key!r} is not the transliteration of the Cyrillic block: "
            f"{latin[key]!r} != {expected!r}"
        )


def test_serbian_and_bosnian_share_the_regional_quote_pair():
    """All three BCS standards typeset „…“ — the split is not typographic."""
    for language in ("Serbian (Cyrillic)", "Serbian (Latin)", "Bosnian", "Croatian"):
        assert _QUOTE_STYLES[language.lower()] == ("„", "“"), language


# ── The source picker, which nothing was reading ─────────────────────────────


def _html_source_options() -> list[str]:
    html = _INDEX_HTML.read_text(encoding="utf-8")
    start = html.index('<select class="lang-select" id="source-language-select"')
    end = html.index("</select>", start)
    return re.findall(r'<option value="([^"]+)"', html[start:end])


@pytest.mark.parametrize("language", _html_source_options())
def test_every_source_language_has_a_bcp47_code(language: str):
    """`language_code` resolves the source through the same map the EPUB writer
    uses. A source option missing from it returns None, and the wrong-language
    guard — the pipeline's only semantic check — goes quiet for that book."""
    assert language in _ENGLISH_TO_BCP47, (
        f"{language!r} is offered as a source but has no BCP-47 code"
    )
    assert language_code(language) is not None


# ── The seventh mirror: the code that comes BACK ─────────────────────────────
#
# `_ENGLISH_TO_BCP47` turns a name into a code and every test above watches it.
# `_BCP47_TO_ENGLISH` turns a code back into a name, and nothing did — an
# unmapped code passes through verbatim, so the colophon of a book translated
# FROM that language printed "Source language: sq" at the reader instead of
# "Albanian". Adding seven languages left all seven unresolved and every test in
# this file stayed green.


@pytest.mark.parametrize(
    "language", sorted(set(_html_source_options()) | set(_LANGUAGES))
)
def test_every_selectable_language_survives_the_round_trip(language: str):
    """name → code → name. The middle step is what a source EPUB actually
    carries, so this is the path a real book takes."""
    code = _ENGLISH_TO_BCP47[language]
    resolved = bcp47_to_english_name(code)
    assert resolved != code, (
        f"{language!r} maps to {code!r}, which the reverse map does not know — "
        f"the colophon would print the raw code where the language belongs"
    )
    assert resolved in set(_LANGUAGES) | set(_html_source_options()), resolved


def test_an_unqualified_code_takes_the_plain_label():
    """The three languages Libyx splits all keep a parent entry, so a source
    book that declines to say which variant it is still gets named."""
    assert bcp47_to_english_name("pt") == "Portuguese"
    assert bcp47_to_english_name("zh") == "Mandarin (Simplified)"
    assert bcp47_to_english_name("sr") == "Serbian"
    # A region subtag is not a script subtag: it falls through to the parent.
    assert bcp47_to_english_name("sr-RS") == "Serbian"


# ── Norwegian: two written standards, neither of them a default ──────────────


def test_both_norwegian_standards_are_selectable():
    assert "Norwegian (Bokmål)" in _LANGUAGES
    assert "Norwegian (Nynorsk)" in _LANGUAGES


def test_bare_norwegian_left_the_target_picker():
    """Bokmål and Nynorsk have equal official status, so neither can be the
    unlabelled default. "no" is the macrolanguage tag and names neither; it
    stays mapped for the source picker and for books typeset before the split.
    """
    assert "Norwegian" not in _LANGUAGES
    assert _ENGLISH_TO_BCP47["Norwegian"] == "no"
    assert "Norwegian" in _L10N


def test_each_norwegian_standard_carries_its_own_primary_subtag():
    """Not region subtags of "no" — nb and nn are primary language codes."""
    assert _ENGLISH_TO_BCP47["Norwegian (Bokmål)"] == "nb"
    assert _ENGLISH_TO_BCP47["Norwegian (Nynorsk)"] == "nn"


def test_the_two_norwegian_colophons_are_actually_different_norwegian():
    """The retired block always WAS Bokmål; only the label was silent about it.

    Each pair below is a real Nynorsk/Bokmål form, so a block that drifted into
    the other standard fails here rather than reaching a reader.
    """
    bokmal, nynorsk = _get_l10n("Norwegian (Bokmål)"), _get_l10n("Norwegian (Nynorsk)")
    assert bokmal["page_title"] == "Om denne oversettelsen"
    assert nynorsk["page_title"] == "Om denne omsetjinga"
    assert bokmal["created"] == "Opprettet:"
    assert nynorsk["created"] == "Oppretta:"
    assert bokmal["translation"] == "Oversettelse"
    assert nynorsk["translation"] == "Omsetjing"
    assert "utgaven" in bokmal["intro"] and "boken" in bokmal["book_fallback"]
    assert "utgåva" in nynorsk["intro"] and "boka" in nynorsk["book_fallback"]


def test_the_retired_norwegian_block_still_reads_as_bokmal():
    """A book translated before the split re-finalizes exactly as it was."""
    assert _get_l10n("Norwegian") == {**_get_l10n("Norwegian (Bokmål)"), "lang": "no"}


@pytest.mark.parametrize(
    "language,code",
    [("Norwegian (Bokmål)", "nb"), ("Norwegian (Nynorsk)", "nn"),
     ("Norwegian", "no")],
)
def test_the_guard_can_tell_the_norwegian_standards_apart(language: str, code: str):
    """Unlike pt and zh, py3langid carries nb and nn as separate classes, so
    these do NOT collapse to one detector code the way the other splits do."""
    assert language_code(language) == code


# ── The ninth mirror: the locale a first-run user arrives with ───────────────
#
# `LOCALE_TO_TARGET` / `LOCALE_TAG_TO_TARGET` in src/main.ts turn the OS locale
# into a preselected target, and nothing read them. They were already stale by
# eight languages when this was written, and the Bokmål/Nynorsk split would have
# made it worse in a way staleness alone does not: `nb` still pointed at
# "Norwegian", a value the picker no longer offers, so a Norwegian system would
# have been handed an option that does not exist. A value here that names no
# option is silent — the select simply keeps the Swedish HTML default.

_TS = _INDEX_HTML.parent / "src" / "main.ts"


def _locale_map(name: str) -> dict[str, str]:
    source = _TS.read_text(encoding="utf-8")
    block = source.split(f"const {name}: Record<string, string> = {{", 1)[1]
    block = block.split("};", 1)[0]
    # Strip comments first: they contain quoted language names.
    body = "\n".join(
        line for line in block.splitlines() if not line.strip().startswith("//")
    )
    return dict(re.findall(r'"?([A-Za-z-]+)"?\s*:\s*"([^"]+)"', body))


@pytest.mark.parametrize("map_name", ["LOCALE_TO_TARGET", "LOCALE_TAG_TO_TARGET"])
def test_every_locale_default_names_a_real_target(map_name: str):
    mapping = _locale_map(map_name)
    assert mapping, f"{map_name} parsed empty — the map moved or was renamed"
    unknown = {code: name for code, name in mapping.items() if name not in _LANGUAGES}
    assert not unknown, (
        f"{map_name} points at options the picker does not offer: {unknown}. "
        f"A first-run user on that locale silently keeps the HTML default."
    )


def test_the_locale_map_covers_the_languages_libyx_can_detect_a_system_in():
    """Not every target needs an entry — but a language whose ISO code a system
    actually reports should not be missing one, or that user lands on Swedish.
    """
    mapping = _locale_map("LOCALE_TO_TARGET")
    covered = set(mapping.values())
    # Variants are reached through the whole-tag map or their own subtag.
    missing = sorted(
        language for language in _LANGUAGES
        if language not in covered
        and language not in set(_locale_map("LOCALE_TAG_TO_TARGET").values())
        and language != "English"      # deliberately absent: same-language pair
    )
    assert not missing, (
        f"no locale maps to {missing} — a system set to one of those gets the "
        f"Swedish default instead"
    )


# ── No module may substitute a language for a missing target ─────────────────
#
# There were 15 hardcoded "Swedish" fallbacks in the pipeline — the developer's
# own language, which for every other user could only ever be wrong, and wrong
# *silently*: the job succeeds, the EPUB is well-formed, and only the words are
# in a language nobody asked for. Three shapes, in rising order of harm:
# payload.get("target", ...) at the sidecar's front door, a parameter default in
# the library core, and meta.get("target_language") or ... in the batch glossary
# — the worst, because there the glossary would be built for one language while
# the book went into another and NEITHER half would fail.
#
# **English is exempt, and the distinction is the point.** `_L10N_FALLBACK` and
# `inject_colophon` already fall back to English by design, and that is a
# different act: it decides what an INTERFACE STRING says when the language is
# unknown, not what language a book is translated into. English is the neutral
# choice there and the alternative — no colophon at all — is worse. Substituting
# any *other* language is a claim about the book, and always a guess.

_SOURCE_ROOTS = ("app", "cli")


def _prose_lines(source: str) -> set[int]:
    """Line numbers belonging to a DOCSTRING or a comment — prose, not code.

    The modules this rule fixed explain it by quoting the very patterns it looks
    for, and grepping cannot tell an explanation from a violation.

    Docstrings specifically, not string literals: skipping every line that holds
    a string would skip every line this scans, since the pattern IS two string
    literals side by side. The first version did exactly that and passed
    everything — `test_the_scanner_can_actually_see_one` caught it, which is
    what that test is for.
    """
    import io
    import tokenize

    covered: set[int] = set()
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                covered.add(token.start[0])
    except tokenize.TokenError:
        pass
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return covered
    for node in ast.walk(tree):
        # A docstring is a bare string expression statement.
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            covered.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    return covered


def _substitution_hits(language: str) -> list[str]:
    """Lines where `language` is substituted for a missing target language."""
    patterns = (
        f'"target", "{language}"',
        f'target_language: str = "{language}"',
        f'or "{language}"',
        f'target_language="{language}")',
    )
    root = _INDEX_HTML.parent
    hits: list[str] = []
    for directory in _SOURCE_ROOTS:
        for path in sorted((root / directory).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            skip = _prose_lines(source)
            for number, line in enumerate(source.splitlines(), start=1):
                if number in skip:
                    continue
                if any(pattern in line for pattern in patterns):
                    hits.append(f"{directory}/{path.name}:{number}: {line.strip()}")
    return hits


def test_no_module_substitutes_a_language_for_a_missing_target():
    """Every selectable target except English, so a new one cannot slip in."""
    offenders = {}
    for language in _LANGUAGES:
        if language == "English":
            continue
        hits = _substitution_hits(language)
        if hits:
            offenders[language] = hits
    assert not offenders, (
        "a target language is being substituted when one is missing:\n  "
        + "\n  ".join(f"{k}: {v}" for k, v in offenders.items())
        + "\n\nA default here can only ever be right for the person who wrote "
        "it, and it fails silently — the job succeeds and only the language is "
        "somebody else's. Require the value, or return nothing and say so."
    )


def test_the_scanner_can_actually_see_one():
    """Guard the guard: a scanner matching nothing passes everything forever."""
    probe = _INDEX_HTML.parent / "app" / "_substitution_probe_tmp.py"
    probe.write_text('x = payload.get("target", "Swedish")\n', encoding="utf-8")
    try:
        assert _substitution_hits("Swedish"), "the scanner missed a planted fallback"
    finally:
        probe.unlink()


def test_the_scanner_does_not_read_a_docstring_as_a_violation():
    """The two modules that were fixed explain the rule by quoting the pattern.

    Without the tokenizer, cli/sidecar.py and app/glossary_batch.py both report
    themselves and the gate is unusable on the very code it protects.
    """
    assert not _substitution_hits("Swedish")


def test_english_is_exempt_because_it_is_an_interface_fallback():
    """Not an oversight — a different act, and it must stay reachable.

    The colophon has always shipped English when it does not recognise the
    language, which decides what a PAGE SAYS rather than what language a BOOK is
    in. Substituting any other language is a claim about the book.
    """
    assert _get_l10n("Klingon") is _L10N["English"]
