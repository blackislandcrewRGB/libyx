"""The batch path removed navigation anchors and never put them back.

`_strip_empty_page_anchors` drops empty `<a id="page_72"/>` elements from the
marker payload so the model isn't billed for markup it cannot translate. That
is a token optimisation. Nothing restored them afterwards, so every inline page
anchor in a batch-translated book was silently deleted — measured at 4.86 % of
blocks across 45 batch books against 0.74 % across 9 realtime ones, which
restore via `_try_apply_translation`.

d5df90d ("put back the navigation anchors both passes drop") reached realtime
translate and polish. It did not reach here.

No LLM calls.
"""
from __future__ import annotations

from lxml import etree

from app.batch_marker import extract_chapter_markers, reinsert_translations

_CHAPTER = (
    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    '<p><a id="page_72"></a>A handful of them put up a stall in Port Amsel, '
    'which was <a id="page_73"></a>rained upon by seagulls.</p>'
    "</body></html>"
)


def _run(translated_text: str):
    elements, _marked, root = extract_chapter_markers(_CHAPTER.encode("utf-8"))
    copy, _new, missing = reinsert_translations(
        root, elements, {0: translated_text}
    )
    return etree.tostring(copy, encoding="unicode"), missing


def test_stripped_anchors_come_back_after_reinsert():
    """The model never saw them — they were stripped on the way out — so it
    cannot return them, and nothing else was going to."""
    out, missing = _run(
        "Ett litet gäng av dem ställde upp ett stånd i Port Amsel, som "
        "fick besök av ett litet gäng måsar."
    )
    assert missing == []
    assert 'id="page_72"' in out
    assert 'id="page_73"' in out


def test_translated_text_survives_the_restore():
    out, _missing = _run("Ett litet gäng av dem ställde upp ett stånd i Port Amsel.")
    assert "Port Amsel" in out
    assert "handful of them" not in out


def test_a_block_with_no_anchors_is_untouched():
    chapter = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<p>A paragraph with no anchors at all.</p></body></html>"
    )
    elements, _marked, root = extract_chapter_markers(chapter.encode("utf-8"))
    copy, _new, missing = reinsert_translations(
        root, elements, {0: "Ett stycke helt utan ankare."}
    )
    out = etree.tostring(copy, encoding="unicode")
    assert missing == []
    assert "<a" not in out
    assert "Ett stycke helt utan ankare." in out
