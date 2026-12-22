"""Unit tests for `_apply_output_language`: per-document language + reading
direction on the root <html> of translated/polished EPUB content documents.

EPUB Reading Systems 3.3 forbids inferring a content document's language from
the package `dc:language`, so each document MUST declare its own
`lang`/`xml:lang`. Before this, the source-language attribute (`lang="en"`)
was carried over onto translated prose, so assistive tech announced the wrong
language and readers hyphenated wrongly. RTL targets also get `dir="rtl"`
(paired with the spine's page-progression-direction, set in
`apply_translation_metadata`).
"""

from __future__ import annotations

from lxml import etree

from app.translator import _apply_output_language

_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
_XHTML = "http://www.w3.org/1999/xhtml"


def _html(xml: str) -> etree._Element:
    return etree.fromstring(xml.encode("utf-8"))


class TestApplyOutputLanguage:
    def test_latin_sets_lang_no_dir(self) -> None:
        root = _html(f'<html xmlns="{_XHTML}"><body><p>x</p></body></html>')
        _apply_output_language(root, "Swedish")
        assert root.get("lang") == "sv"
        assert root.get(_XML_LANG) == "sv"
        assert root.get("dir") is None

    def test_overwrites_carried_over_source_language(self) -> None:
        # The source `lang="en"` inherited onto translated prose must be
        # replaced, not left — this is the bug the change fixes.
        root = _html(
            f'<html xmlns="{_XHTML}" lang="en" xml:lang="en"><body/></html>'
        )
        _apply_output_language(root, "German")
        assert root.get("lang") == "de"
        assert root.get(_XML_LANG) == "de"

    def test_rtl_sets_dir_and_lang(self) -> None:
        # Shipped RTL targets (Urdu is in _RTL_LANGUAGES but is not an offered
        # target language, so it has no BCP-47 mapping — excluded here).
        for lang, code in (("Arabic", "ar"), ("Hebrew", "he"), ("Persian", "fa")):
            root = _html(f'<html xmlns="{_XHTML}"><body/></html>')
            _apply_output_language(root, lang)
            assert root.get("lang") == code, lang
            assert root.get("dir") == "rtl", lang

    def test_ltr_target_gets_no_dir(self) -> None:
        for lang in ("Swedish", "Japanese", "Russian"):
            root = _html(f'<html xmlns="{_XHTML}"><body/></html>')
            _apply_output_language(root, lang)
            assert root.get("dir") is None, lang

    def test_finds_nested_html_element(self) -> None:
        root = _html(f'<wrapper xmlns="{_XHTML}"><html><body/></html></wrapper>')
        _apply_output_language(root, "Swedish")
        html_el = root.find(f".//{{{_XHTML}}}html")
        assert html_el is not None and html_el.get("lang") == "sv"

    def test_unknown_language_leaves_attrs_untouched(self) -> None:
        # No BCP-47 mapping → graceful no-op on lang (never crashes); all 43
        # shipped targets ARE mapped, so this only guards the edge.
        root = _html(f'<html xmlns="{_XHTML}" lang="en"><body/></html>')
        _apply_output_language(root, "Klingon")
        assert root.get("lang") == "en"
        assert root.get("dir") is None

    def test_missing_html_element_is_noop(self) -> None:
        root = _html('<body><p>orphan fragment</p></body>')
        _apply_output_language(root, "Swedish")  # must not raise
        assert root.find(".//p") is not None

    def test_xml_lang_serialises_with_prefix(self) -> None:
        root = _html(f'<html xmlns="{_XHTML}"><body/></html>')
        _apply_output_language(root, "Swedish")
        out = etree.tostring(root, encoding="unicode")
        assert 'xml:lang="sv"' in out
        assert 'lang="sv"' in out
