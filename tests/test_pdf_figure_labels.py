"""A chart is one block, not one block per label inside it.

WHAT THIS PROTECTS. A table or a chart is not text and does not read as text.
Its cells and its axis are set at 7pt against a 10.5pt body, they share
baselines across columns, and reading order takes them in whatever order the
typesetter emitted them — so Marlow's *Rule by Many* delivered Aristotle's forms
of government as ten paragraphs, of which one was "Rulers" and another
"Government", and a scatter plot as fourteen, of which nine were the numbers up
its own axis.

Nothing here can put those back in their cells. The columns were merged a stage
earlier, by `_merge_baseline_fragments`, and that join is what makes ordinary
prose readable at all. What this does is stop the figure being read as a dozen
stray paragraphs OF THE BOOK — which is what a reader sees in Proof & Fix, what
a translator is billed for one fragment at a time, and what the paragraph count
on the chapter card is counting.

Three things a later change could quietly undo, each pinned below:

  1. THE CAPTION IS THE EVIDENCE. Small type alone is not enough: the same book
     sets its whole copyright page at 7pt, 29 blocks of it, and that page is
     front matter and not a figure. What says "these lines belong to a picture"
     is the caption printed under them.
  2. THE RUN STOPS AT THE BODY. Every member must be set smaller than the body,
     so the walk backwards halts at the first line of prose. It cannot reach a
     sentence.
  3. THE CAPTION STAYS ITS OWN BLOCK. It is the one part of a figure a reader
     reads, and a translator should have it as a sentence.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_extract import (  # noqa: E402
    Block,
    Typography,
    _join_figure_labels,
)

TYPO = Typography(body_left=60.0, right_edge=338.4, justified=True,
                  indent_x=70.5, leading=14.0, para_gap=6.0, body_size=10.5,
                  signals=("indent", "gap", "measure"),
                  body_font="minionpro-regular")

PROSE = Block("paragraph", "Figure 2.1 sorts these kettles into a grid. "
                           "Here, as in the shop, a “row” does not "
                           "mean that every shelf is full.", 33, size=10.5)
CELLS = [Block("paragraph", text, 33, size=7.0) for text in [
    "The Tin The Iron The Copper", "“True” Form:",
    "Kettles/Double-walled Teapots for the Saucepan Skillet",
    "Teapots", "Upper Shelf", "“Dented” Form:",
    "Teapots for the", "Cauldrons/Buckets Colanders Strainers",
    "Corners of the", "Cellar"]]
CAPTION = Block("paragraph", "Figure 2.1 Bergman’s Forms of Kettle", 33,
                size=10.0)
NEXT_PAGE = Block("paragraph", "it means shops in which only about 20 percent "
                               "of the counters are ever staffed before the "
                               "bell.", 34, size=10.5)

TABLE_PAGE = [PROSE, *CELLS, CAPTION, NEXT_PAGE]


def test_the_cells_of_one_table_become_one_block():
    out = _join_figure_labels(TABLE_PAGE, TYPO)
    assert len(out) == 4
    assert out[1].text.startswith("The Tin The Iron The Copper “True” Form:")
    assert out[1].text.endswith("Cellar")
    assert out[1].size == 7.0


def test_the_caption_is_left_alone():
    out = _join_figure_labels(TABLE_PAGE, TYPO)
    assert out[2] == CAPTION


def test_the_prose_above_is_left_alone():
    out = _join_figure_labels(TABLE_PAGE, TYPO)
    assert out[0] == PROSE
    assert out[3] == NEXT_PAGE


def test_no_word_is_added_or_lost():
    before = sorted(" ".join(b.text for b in TABLE_PAGE).split())
    after = sorted(" ".join(b.text for b in
                            _join_figure_labels(TABLE_PAGE, TYPO)).split())
    assert before == after


def test_a_page_of_small_print_with_no_caption_under_it_is_untouched():
    """The publisher's copyright page — 29 blocks at 7pt, and front matter."""
    page = [Block("paragraph", t, 4, size=7.0) for t in [
        "© Oxford University Press 2023",
        "All rights reserved. No part of this publication may be reproduced,",
        "Library of Congress Cataloging-in-Publication Data",
        "Names: Marlow, Jason, 1979– author."]]
    page.append(Block("heading", "Contents", 5, size=18.0))
    assert _join_figure_labels(page, TYPO) == page


def test_a_run_on_another_page_than_its_caption_is_not_its_caption_s():
    page = [Block("paragraph", "a label", 32, size=7.0),
            Block("paragraph", "another label", 32, size=7.0),
            CAPTION]
    assert _join_figure_labels(page, TYPO) == page


def test_a_sentence_about_a_table_is_not_a_caption():
    """"Table 3 shows that…" opens with the same two words and runs on into
    prose. The length cap refuses it, and its size would too."""
    long_caption = Block(
        "paragraph",
        "Table 3 shows that the difference between the two groups persisted "
        "across every specification we tried, and that the effect is larger "
        "among the youngest cohort than among any other, which is what the "
        "next section takes up in detail.", 33, size=10.5)
    page = [*CELLS, long_caption]
    assert _join_figure_labels(page, TYPO) == page


def test_one_label_alone_is_not_joined_to_anything():
    page = [PROSE, Block("paragraph", "n = 1,204", 33, size=7.0), CAPTION]
    assert _join_figure_labels(page, TYPO) == page


def test_a_book_whose_body_size_is_unknown_is_untouched():
    blind = Typography(body_left=0.0, right_edge=0.0, justified=False,
                       indent_x=None, leading=0.0, para_gap=None,
                       body_size=0.0, signals=(), body_font="")
    assert _join_figure_labels(TABLE_PAGE, blind) == TABLE_PAGE
