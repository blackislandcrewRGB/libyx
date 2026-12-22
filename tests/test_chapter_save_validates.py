"""A translated chapter is validated on its way to disk, never silently broken.

**The pipeline downstream assumes a saved chapter parses as XML and is not
defensive about being wrong** — `app.asterisk_normalize` returns `None` and its
caller skips the chapter, which is how one book shipped its markdown emphasis
as literal asterisks with nothing in the log (D-658). The loud-skip work made
that audible where it is consumed; this makes it audible where it is created.

Measured over the 85 work directories before the change: **14 of 3 183 saved
chapters in 9 books were not well-formed XML** — `Entity 'nbsp' not defined`
(11), an undeclared `xlink` prefix (2) and a bare `&` reading as an entity (1).
The narrow repair fixes 12; the 2 namespace cases are saved and logged.
"""
from __future__ import annotations

import logging

import pytest
from lxml import etree

from app.storage import _numericise_html_entities, save_chapter_xhtml

WELL_FORMED = '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Hej.</p></body></html>'


def parses(text: str) -> bool:
    try:
        etree.fromstring(text.encode("utf-8"),
                         etree.XMLParser(resolve_entities=False, no_network=True))
        return True
    except etree.XMLSyntaxError:
        return False


def test_a_chapter_that_already_parses_is_written_byte_for_byte(tmp_path):
    """The one invariant that matters: we do not rewrite good markup.

    Reserialising a chapter through a parser to normalise it is the ebooklib
    mistake in a new place — it touches documents that were already fine.
    Measured over the corpus: the repair would alter **0** of the 3 169
    chapters that already parse.
    """
    path = tmp_path / "ch.xhtml"
    assert save_chapter_xhtml(path, WELL_FORMED) is True
    assert path.read_text(encoding="utf-8") == WELL_FORMED


def test_an_html_entity_is_repaired_without_changing_a_character(tmp_path):
    """`&nbsp;` becomes `&#160;` — the same character, spelled with no DTD."""
    path = tmp_path / "ch.xhtml"
    source = WELL_FORMED.replace("Hej.", "Hej&nbsp;då.")
    assert not parses(source)
    assert save_chapter_xhtml(path, source) is True
    written = path.read_text(encoding="utf-8")
    assert "&#160;" in written and "&nbsp;" not in written
    root = etree.fromstring(written.encode("utf-8"))
    assert " " in "".join(root.itertext())


def test_a_bare_ampersand_that_reads_as_an_entity_is_escaped(tmp_path):
    """`TF&D;` — measured in one chapter. The `&` is text and is escaped."""
    path = tmp_path / "ch.xhtml"
    source = WELL_FORMED.replace("Hej.", "TF&D; Simon")
    assert not parses(source)
    assert save_chapter_xhtml(path, source) is True
    assert "&amp;D;" in path.read_text(encoding="utf-8")


def test_an_unrepairable_chapter_is_saved_anyway_and_logged_loudly(tmp_path, caplog):
    """Losing a paid translation to a validator is worse than the markup.

    The two chapters the repair cannot fix are an undeclared namespace prefix,
    which is not an entity question and is not guessed at.
    """
    path = tmp_path / "ch.xhtml"
    source = ('<html xmlns="http://www.w3.org/1999/xhtml"><body>'
              '<image xlink:href="a.png"/></body></html>')
    assert not parses(source)
    with caplog.at_level(logging.WARNING, logger="app.storage"):
        assert save_chapter_xhtml(path, source, book="b", chapter="c") is False
    assert path.read_text(encoding="utf-8") == source, "the translation is kept"
    message = caplog.records[-1].getMessage()
    assert "NOT well-formed" in message and "b" in message and "c" in message


def test_the_validator_does_not_catch_a_legal_but_wrong_element_name(tmp_path):
    """Stated as a test because it is the limit of what this buys.

    A model that writes `<` before a word produces `<är/>`, which is a
    **legal XML element name** — the document is well-formed and passes here.
    That corruption is a separate question about sanitising model output
    (D-662), and pretending this function covers it would be worse than the
    gap.
    """
    path = tmp_path / "ch.xhtml"
    source = WELL_FORMED.replace("Hej.", "Sommaren <är/>kall")
    assert parses(source), "the corruption is well-formed XML"
    assert save_chapter_xhtml(path, source) is True
    assert path.read_text(encoding="utf-8") == source


@pytest.mark.parametrize("text", ["&amp;", "&lt;", "&gt;", "&quot;", "&apos;"])
def test_xmls_own_five_entities_are_left_alone(text):
    assert _numericise_html_entities(f"<p>{text}</p>") == f"<p>{text}</p>"
