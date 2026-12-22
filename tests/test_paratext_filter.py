"""A copyright page announces itself in words — stop reading it into the glossary.

The prose filter already excluded imprint pages by DIGIT RATIO, calibrated on
terse ones at 9-10 %. A user's glossary came back carrying `ISBN`, `ES`, `S&S`,
`Tor Books`, `Baen Books`; they all came from one 796-char copyright page sitting
at **5.3 %** digits, because "All rights reserved" and "registered trademarks of
LanternStory.com, Inc." dilute the ISBNs below the threshold. Measured, that
page shape slips through on **38 of 85 books** in a real library.

The rule is TWO markers, and the number is calibrated, not chosen: across every
chapter of that library, chapters with >=2 markers run ~1-2k chars and were
paratext in every one sampled, while chapters with exactly one run ~4.6k and are
real prose (a biography saying "first published", a novel chapter, an
introduction). Keeping a copyright page is cheap; dropping a real chapter costs
the book its names.
"""
from __future__ import annotations

import pytest

from app.glossary import _is_prose_chapter

# The page from the field report, verbatim in shape.
COPYRIGHT_PAGE = (
    "CROWS DISCOVER FIRE AND OTHER STORIES\n"
    "Copyright © 1993 by Tomas Bergen. All rights reserved.\n"
    "Original publication: Tor Books, 1993.\n"
    "Ebook edition of Crows Discover Fire and Other Stories copyright © 2000 by "
    "LanternStory.com, Inc.\n"
    "ePub ISBN: 978-0-00-000080-7\n"
    "Kindle ISBN: 978-0-00-000070-8\n"
    "LanternStory.com and the LS design are registered trademarks of "
    "LanternStory.com, Inc.\n" + "Padding to clear the length floor. " * 12
)


def test_the_reported_copyright_page_is_rejected():
    assert len(COPYRIGHT_PAGE) > 500, "must clear the length floor to be a real test"
    digits = sum(c.isdigit() for c in COPYRIGHT_PAGE) / len(COPYRIGHT_PAGE)
    assert digits < 0.08, (
        f"digit ratio {digits:.1%} — this page has to pass the OLD check for the "
        "new one to be what rejects it"
    )
    assert _is_prose_chapter(COPYRIGHT_PAGE) is False


def test_prose_with_a_single_marker_survives():
    """The measured boundary: one marker is a mention, not a masthead."""
    prose = (
        "At the age of twenty Halvard came home from the harbour's Old Pilot "
        "Academy and was posted to Ceylon, where the heat pressed down like a hand. "
        "His account was first published in a slim volume nobody read. " * 6
    )
    assert _is_prose_chapter(prose) is True


@pytest.mark.parametrize("page", [
    "Copyright © 2016 by Cal Newbury\nCover design by Elizabeth Turner\n"
    "All rights reserved. No part of this book may be reproduced.\n" + "x y z " * 120,
    "FIRST VINTAGE BOOKS EDITION, JUNE 2003\nCopyright © 1955 by Peter K. Dane\n"
    "All rights reserved. Published in the United States by Vintage.\n" + "x y z " * 120,
    "Simon & Schuster\n1230 Avenue of the Americas\nNew York, NY 10020\n"
    "Copyright © 2011\nLibrary of Congress Cataloging-in-Publication Data\n" + "x y z " * 120,
])
def test_real_imprint_pages_from_the_library_are_rejected(page):
    assert _is_prose_chapter(page) is False


def test_a_novel_chapter_that_merely_mentions_copyright_survives():
    """A book ABOUT publishing must not lose its chapters."""
    text = ("She slid the contract across the table. The copyright would revert in "
            "seven years, her agent said, and the ISBN was already assigned. " * 12)
    assert _is_prose_chapter(text) is True


def test_the_length_floor_still_applies_first():
    assert _is_prose_chapter("Copyright © 2020. All rights reserved.") is False


def test_markers_are_only_read_from_the_opening():
    """A long chapter whose copyright notice sits at the END is still prose —
    the window keeps a back-matter notice from disqualifying the book's text."""
    text = ("Real narrative prose that goes on for a considerable while. " * 40
            + "Copyright © 2001. All rights reserved. ISBN 978-0-00-000000-0.")
    assert len(text[:1200]) == 1200
    assert _is_prose_chapter(text) is True


# ─── the publisher's catalogue, under all its headings ──────────────────────
#
# Only "also by" was covered. MEASURED over 87 library books / 3 103 spine
# documents: `books by` (3), `novels by` (4) and `praise for` (5) were being
# KEPT, and all twelve are paratext. Serenin's *The Watcher* carried two catalogue
# pages that put eleven of his novel titles into that book's `names` — and the
# novel itself contains none of them. Across the library, 100 glossary entries
# occur ONLY on a page this now drops.

@pytest.mark.parametrize("page", [
    # Verbatim shapes from the library (letter-spaced caps included: the EPUB
    # text layer emits "V ADIM S ERENIN" for a small-caps run).
    "BOOKS BY Vadim Serenin\nNOVELS\nMary\nQueen, Knave, Jack\nThe Defence Match\n"
    "The Watcher\nGlory\nLaughter in the Hall\nDespair\n" + "Invitation to a Reckoning\n" * 20,
    "BOOKS BY V ADIM S ERENIN\nAVA, OR ARDOUR\nAva, or Ardour follows two rival "
    "clockmakers, and turns halfway into a ghost tale.\n" * 12,
    "NOVELS BY PETER K. DANE\nClans of the Amber Moon\nConfessions of a Tram "
    "Artist\nThe Cosmic Marionettes\nCounter-Clock Earth\n" * 12,
    "Novels by Peter K. Dane\nClans of the Amber Moon\n" * 30,
    "Praise for M. Calder & the 31st Precinct\n“Brisk and unsparing…The villains are "
    "truly vile, and the heroes are worse.” — a national newspaper\n" * 10,
    "Other books by this author\nThe First One\nThe Second One\n" * 30,
    "By the same author\nA Novel\nAnother Novel\n" * 30,
])
def test_the_publishers_catalogue_is_rejected_under_every_heading(page):
    assert _is_prose_chapter(page) is False


def test_a_chapter_that_merely_cites_a_book_title_survives():
    """The negative that keeps this a paratext filter and not a title purge.

    *Grey Pill* discusses `Feast of the Short Candles` inside a real chapter, and
    that IS the class §9.4 wants routed into TERMS with an established target
    title rather than excluded. The filter must only reach pages whose whole
    content is a catalogue.
    """
    text = ("There was some argument about where to put them. He kept citing the "
            "Feast of the Short Candles as though it were a manual. " * 20)
    assert _is_prose_chapter(text) is True


def test_the_heading_must_open_the_chapter():
    """A novel whose prose happens to contain the phrase later is untouched —
    the prefix window is what separates a catalogue page from a mention."""
    text = ("The narrator walked on through the rain and thought about nothing. " * 20
            + "Books by the dozen lay stacked against the wall.")
    assert _is_prose_chapter(text) is True
