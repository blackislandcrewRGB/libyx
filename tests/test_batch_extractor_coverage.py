"""What the batch extractor is allowed to miss.

Two changes are pinned here, and the guard the older rule existed for is pinned
alongside them so a later widening cannot quietly undo it.

  * `aside` / `figcaption` are translatable on the batch path. They always were
    on the realtime path (`translator._BLOCK_SELECTOR_NS`), so a sidebar or an
    image caption came back translated or untouched depending on which speed
    mode the user picked.
  * An EMPTY translatable descendant no longer disqualifies its ancestor. Umbra
    nests `<p>` inside `<p>` with nothing in the inner one, which cost the whole
    book: 19 spine documents, one leaf, 13 marked characters, 0 % translated on
    batch against 100 % on realtime.

Corpus diff over the 1 003-book library: 935 books byte-identical, 65 gained
text, 0 lost, and no leaf ended up nested inside another leaf in any of them.
docs/STRANDED_TEXT_INVESTIGATION.md.
"""

from __future__ import annotations

from lxml import etree

from app.batch_marker import _find_leaves, extract_chapter_markers

XHTML = "http://www.w3.org/1999/xhtml"


def parse(body: str):
    return etree.fromstring(
        f'<html xmlns="{XHTML}"><head><title>t</title></head>'
        f"<body>{body}</body></html>".encode("utf-8")
    )


def leaf_tags(body: str) -> list[str]:
    return [el.tag.split("}")[-1] for el in _find_leaves(parse(body))]


PROSE = "She read the same paragraph four times without taking any of it in."


# ── the two widenings ────────────────────────────────────────────────────────

def test_aside_is_translatable():
    assert leaf_tags(f"<p>{PROSE}</p><aside>{PROSE}</aside>") == ["p", "aside"]


def test_figcaption_is_translatable():
    body = f"<p>{PROSE}</p><figure><img src='x.png'/><figcaption>{PROSE}</figcaption></figure>"
    assert leaf_tags(body) == ["p", "figcaption"]


def test_aside_wrapping_paragraphs_is_not_itself_a_leaf():
    # The leaf rule still applies to the new tags: an <aside> that wraps real
    # paragraphs must yield the paragraphs, not itself and them.
    assert leaf_tags(f"<aside><p>{PROSE}</p><p>{PROSE}</p></aside>") == ["p", "p"]


def test_empty_nested_block_does_not_hide_its_parent():
    # The Umbra shape.
    body = f'<p class="outer"><span>{PROSE}</span><span><p class="inner"/></span></p>'
    leaves = _find_leaves(parse(body))
    assert [el.get("class") for el in leaves] == ["outer"]
    assert PROSE in "".join(leaves[0].itertext())


def test_whitespace_only_nested_block_counts_as_empty():
    body = f'<p class="outer">{PROSE}<p class="inner">   </p></p>'
    assert [el.get("class") for el in _find_leaves(parse(body))] == ["outer"]


# ── the guard the rule exists for ────────────────────────────────────────────

def test_a_nested_block_with_text_still_hides_its_parent():
    # The regression the strict rule was written for: a container that wraps
    # real blocks must not be listed alongside them, or the chapter goes to the
    # model twice.
    body = f'<div class="outer"><section><p>{PROSE}</p><p>{PROSE}</p></section></div>'
    assert leaf_tags(body) == ["p", "p"]


def test_no_leaf_is_ever_inside_another_leaf():
    body = (
        f'<div><aside>{PROSE}</aside></div>'
        f'<p class="outer"><span>{PROSE}</span><span><p/></span></p>'
        f'<li>{PROSE}<ul><li>{PROSE}</li></ul></li>'
        f'<figure><figcaption>{PROSE}</figcaption></figure>'
    )
    leaves = _find_leaves(parse(body))
    ids = {id(el) for el in leaves}
    nested = [el for el in leaves for d in el.iterdescendants() if id(d) in ids]
    assert nested == [], "a leaf inside a leaf sends the same text twice"


def test_text_reaches_the_payload_exactly_once():
    body = f'<p class="outer"><span>{PROSE}</span><span><p class="inner"/></span></p>'
    _els, marked, _root = extract_chapter_markers(
        f'<html xmlns="{XHTML}"><body>{body}</body></html>'.encode("utf-8")
    )
    assert marked.count(PROSE) == 1


def test_extraction_does_not_touch_the_tree():
    # `bilingual.apply_bilingual_expansion` requires the translated chapter to
    # hold exactly the block elements the source did — it logs an error and
    # drops to monolingual otherwise, and fidelity skips the chapter. Extraction
    # must therefore stay read-only on the document.
    raw = (f'<html xmlns="{XHTML}"><body><p class="outer">{PROSE}'
           f'<p class="inner"/></p></body></html>').encode("utf-8")
    before = etree.tostring(etree.fromstring(raw))
    _els, _marked, root = extract_chapter_markers(raw)
    assert etree.tostring(root) == before
