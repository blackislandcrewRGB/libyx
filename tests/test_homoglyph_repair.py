"""Tests for Cyrillic-homoglyph repair (app.translator).

Background: when translating into a Latin-script language, LLMs occasionally
slip into Cyrillic mid-word — usually on an inflectional suffix — emitting
phonetically/visually equivalent Cyrillic letters that spell the correct word
in the wrong script (e.g. Slovenian "Praskал" instead of "Praskal"). These are
valid UTF-8 codepoints, so they survive to disk. The repair transliterates the
stray Cyrillic letters of a *mixed* token back to Latin.
"""

from lxml import etree

from app.translator import (
    repair_cyrillic_homoglyphs,
    repair_mixed_script_in_tree,
)


# Real mixed-script tokens observed in a Sonnet-translated Slovenian EPUB,
# mapped to their intended Latin form.
REAL_CASES = [
    ("Praskал", "Praskal"),       # а л  (suffix)
    ("zastokал", "zastokal"),
    ("koboldом", "koboldom"),     # о м
    ("koboldа", "kobolda"),
    ("talismanов", "talismanov"), # о в
    ("izострiti", "izostriti"),   # о с т р mid-word
    ("kована", "kovana"),         # mostly Cyrillic, single Latin 'k'
    ("Dvoглava", "Dvoglava"),     # capitalised, г л mid-word
    ("vedohlепnimi", "vedohlepnimi"),
    ("staromodно", "staromodno"),
    ("nasmehнila", "nasmehnila"),
    ("breztelesен", "breztelesen"),
    ("mrožа", "mrožа".replace("а", "a")),  # keeps Latin ž, fixes Cyrillic а
    ("prhnил", "prhnil"),         # и л
]


def test_real_world_cases():
    for corrupt, expected in REAL_CASES:
        assert repair_cyrillic_homoglyphs(corrupt) == expected, corrupt


def test_no_cyrillic_is_identity():
    s = "Pred letom dni se je to zdelo bolj vznemirljivo, kot se zdaj."
    assert repair_cyrillic_homoglyphs(s) is s  # fast-path returns the same obj


def test_diacritics_preserved():
    # Slovenian Latin diacritics must survive untouched.
    s = "čudovita žival, ščinkavec"
    assert repair_cyrillic_homoglyphs(s) == s


def test_pure_cyrillic_token_left_intact():
    # A genuinely Cyrillic word (no Latin letters) is not transliterated —
    # we only repair tokens that *mix* scripts.
    s = "привет"  # all Cyrillic
    assert repair_cyrillic_homoglyphs(s) == s


def test_pure_cyrillic_among_latin_left_intact():
    # Latin sentence quoting a whole Cyrillic word: the Cyrillic word is its
    # own token (space-separated) and stays untouched.
    s = "rekel je привет in odšel"
    assert repair_cyrillic_homoglyphs(s) == s


def test_bail_safe_on_unmappable_letter():
    # 'ѕ' (U+0455, Cyrillic DZE) is not in the map → whole token unchanged
    # rather than producing garbage.
    token = "miѕa"
    assert repair_cyrillic_homoglyphs(token) == token


def test_multichar_and_capitalisation():
    # ж→ž, щ→šč ; uppercase Cyrillic capitalises the Latin result.
    assert repair_cyrillic_homoglyphs("kжa") == "kža"
    assert repair_cyrillic_homoglyphs("Жivali") == "Živali"
    assert repair_cyrillic_homoglyphs("borщa") == "boršča"


def test_multiple_tokens_in_one_string():
    s = "Praskал se je po roki s koboldом."
    assert repair_cyrillic_homoglyphs(s) == "Praskal se je po roki s koboldom."


# ─── tree-level ──────────────────────────────────────────────────────────────


def _frag(xml: str):
    return etree.fromstring(xml)


def test_tree_repairs_text_and_tail():
    root = _frag("<p>Praskал <em>se</em> koboldом je.</p>")
    # corrupt the tail too
    root[0].tail = " zastokал tukaj"
    changed = repair_mixed_script_in_tree(root, "Slovenian")
    assert changed >= 1
    assert "Praskal" in root.text
    assert "koboldом" not in (root.text or "")
    assert "zastokal" in root[0].tail


def test_tree_noop_for_cyrillic_target():
    # For a Cyrillic-script target, output containing Cyrillic is correct and
    # must be left alone — even a mixed token (embedded Latin brand).
    root = _frag("<p>iPhoneом je dober telefon привет</p>")
    before = root.text
    changed = repair_mixed_script_in_tree(root, "Russian")
    assert changed == 0
    assert root.text == before


def test_tree_noop_for_serbian_cyrillic_edition():
    # The picker says "Serbian (Cyrillic)", not "serbian": the gate missed it
    # and Latinised the Cyrillic suffix of a mixed token inside a Cyrillic book
    # (docs/I18N_INVESTIGATION.md F5.1).
    root = _frag("<p>Facebookом и Twitterу</p>")
    before = root.text
    assert repair_mixed_script_in_tree(root, "Serbian (Cyrillic)") == 0
    assert root.text == before
    # The Latin edition is a Latin target and keeps the repair.
    root = _frag("<p>Facebookом</p>")
    assert repair_mixed_script_in_tree(root, "Serbian (Latin)") == 1
    assert root.text == "Facebookom"


def test_tree_target_case_insensitive():
    root = _frag("<p>тест Praskал</p>")
    # 'russian' lowercase still recognised as Cyrillic-script → no-op
    assert repair_mixed_script_in_tree(root, "russian") == 0


def test_tree_empty_target_defaults_to_repair():
    # Unknown/empty target language is treated as Latin-script (repair on).
    root = _frag("<p>Praskал</p>")
    assert repair_mixed_script_in_tree(root, "") == 1
    assert root.text == "Praskal"
