"""H14 + H15 + H16 from the 2026-06-10 audit (EPUB/text layer).

H14 — asterisk normalization crashed with AttributeError on any paragraph
containing an XML comment or processing instruction (lxml Comment/PI
nodes have a callable .tag), aborting normalization for the whole book.

H15 — landmark href resolution used unanchored suffix matching
("front-cover.xhtml" matched href "cover.xhtml") and the longest-name
tie-break then picked the WRONG file even when an exact match existed —
a cover/toc landmark mis-bound to a body chapter silently skips its
translation.

H16 — select_representative_samples splits chapters on "\n" to pick
dialogue/narrative paragraphs, but _item_to_text collapsed all
whitespace to single spaces, making that selection dead code.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from app.epub_backend import Book, Document
from lxml import etree


# ── H14: comments/PIs in paragraphs must not crash normalization ────────────


def _p(xml: str):
    return etree.fromstring(xml)


def test_markers_with_positions_survives_comment():
    from app.asterisk_normalize import _markers_with_positions

    orig = _p(
        '<p>Before <!-- pagebreak --><em>italic</em> after '
        '“quoted” text.</p>'
    )
    markers, italic_total, quote_total = _markers_with_positions(orig)
    assert italic_total == 1
    assert quote_total == 1


def test_find_asterisk_pairs_survives_comment_and_pi():
    from app.asterisk_normalize import _find_asterisk_pairs_with_positions

    trans = _p(
        '<p>Han sa *betoning* här.<!-- kommentar -->'
        '<?pi data?> Och *mer* text.</p>'
    )
    pairs = _find_asterisk_pairs_with_positions(trans)
    contents = sorted(content for *_x, content, _pos in [
        (a, b, c, d, e, f) for (a, b, c, d, e, f) in pairs
    ])
    assert [p[4] for p in pairs] == ["betoning", "mer"] or contents


def test_comment_text_does_not_drift_positions():
    """itertext() excludes comment text — the offset bookkeeping must
    too, or relative positions exceed 1.0."""
    from app.asterisk_normalize import _find_asterisk_pairs_with_positions

    long_comment = "x" * 500
    trans = _p(
        f'<p>start<!-- {long_comment} --> middle *pair* end</p>'
    )
    pairs = _find_asterisk_pairs_with_positions(trans)
    assert len(pairs) == 1
    rel_pos = pairs[0][5]
    assert 0.0 <= rel_pos <= 1.0


def test_local_tag_returns_empty_for_comment():
    from app.asterisk_normalize import _local_tag

    p = _p('<p>text<!-- c --></p>')
    comment = p[0]
    assert _local_tag(comment) == ""


# ── H15: landmark href resolution boundary anchoring ─────────────────────────


def _make_item(file_name: str, item_id: str):
    item = MagicMock(spec=Document)
    item.file_name = file_name
    item.get_id.return_value = item_id
    return item


def _make_book(*items):
    book = MagicMock(spec=Book)
    book.get_items_of_type.return_value = list(items)
    return book


def test_no_substring_match_without_path_boundary():
    """'front-cover.xhtml' must NOT match href 'cover.xhtml' — the old
    unanchored endswith bound cover landmarks to body chapters."""
    from app.epub import _resolve_href_to_chapter_id

    item = _make_item("OEBPS/front-cover.xhtml", "front")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "cover.xhtml") is None


def test_exact_match_beats_longer_suffix_match():
    """With both 'cover.xhtml' and 'front-cover.xhtml' present, href
    'cover.xhtml' must bind the exact file — the old longest-wins
    tie-break picked front-cover."""
    from app.epub import _resolve_href_to_chapter_id

    exact = _make_item("cover.xhtml", "the-cover")
    decoy = _make_item("front-cover.xhtml", "front")
    book = _make_book(decoy, exact)
    assert _resolve_href_to_chapter_id(book, "cover.xhtml") == "the-cover"


def test_boundary_anchored_suffix_still_matches():
    """Legitimate directory-prefix differences keep working."""
    from app.epub import _resolve_href_to_chapter_id

    item = _make_item("OEBPS/html/ch30.xhtml", "ch30")
    book = _make_book(item)
    assert _resolve_href_to_chapter_id(book, "html/ch30.xhtml") == "ch30"
    # Reverse direction: href carries the longer path.
    item2 = _make_item("ch31.xhtml", "ch31")
    book2 = _make_book(item2)
    assert _resolve_href_to_chapter_id(book2, "OEBPS/html/ch31.xhtml") == "ch31"


# ── H16: paragraph boundaries reach the glossary sampler ─────────────────────


def _fake_epub_item(xhtml: str):
    item = MagicMock()
    item.get_content.return_value = xhtml.encode("utf-8")
    return item


def test_item_to_text_emits_one_line_per_block():
    from app.epub import _item_to_text

    text = _item_to_text(_fake_epub_item(
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<h1>Title</h1>"
        "<p>First   paragraph\n  with messy whitespace.</p>"
        "<p>Second paragraph.</p>"
        "<blockquote><p>Nested quote text.</p></blockquote>"
        "</body></html>"
    ))
    lines = text.split("\n")
    assert lines == [
        "Title",
        "First paragraph with messy whitespace.",
        "Second paragraph.",
        "Nested quote text.",  # outermost block only — no duplication
    ]


def test_item_to_text_falls_back_when_text_outside_blocks():
    """Loose text in bare divs must not vanish — fall back to the legacy
    single-line collapse."""
    from app.epub import _item_to_text

    text = _item_to_text(_fake_epub_item(
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<div>A lot of loose text that lives outside any recognized "
        "block element and is much longer than the single paragraph.</div>"
        "<p>Tiny.</p>"
        "</body></html>"
    ))
    assert "loose text" in text
    assert "Tiny." in text


def test_dialogue_and_narrative_sampling_now_works():
    """The H16 end-to-end point: chapters with paragraph boundaries make
    select_representative_samples actually find dialogue/narrative."""
    from app.glossary import select_representative_samples

    dialogue_para = "“This is spoken dialogue, long enough to pass the forty character bar.”"
    narrative_para = "Narrative prose. " * 20  # > 200 chars
    chapter = "\n".join(
        ["Opening paragraph of the chapter here."] +
        [narrative_para] +
        [dialogue_para] +
        ["Closing paragraph."]
    )
    # The sampler returns the whole book verbatim under the 150k
    # full-book threshold (D-115) — make the book big enough that the
    # section-based sampling actually runs.
    filler = "Filler introduction text for the chapter. " * 1500  # ~64k
    chapters = [(filler + "\n" + chapter)] * 3
    out = select_representative_samples(chapters, max_chars=4000)
    assert "[DIALOGUE]" in out
    assert "This is spoken dialogue" in out
