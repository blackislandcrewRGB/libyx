"""A Calibre split run ends where the book says a chapter starts.

`build_chapter_entries` merges consecutive spine documents sharing a
`_split_NNN` base, because Calibre splits any source document over ~260 KB and
`chapter1.xhtml` + `chapter1_split_001.xhtml` are one chapter, not two rows.

The rule had no upper bound, and Calibre has a second shape: a book converted
from ONE source document gets split end to end, so every fragment shares one
base and the loop finds no boundary anywhere. A reported book put 27 of its 28
spine documents into a single 456 811-character row — the picker read "1 of 2"
under a badge reading "Chapters checked: 22". 231 of the reference library's
1 003 books have that shape; the worst collapses 900 of 901.

Two things were needed, and they fix different books:

  * the TOC ends a coalesce run (169 of the 231 recover real boundaries), which
    first required `_build_toc_title_map` to survive a percent-encoded href;
  * a merged row takes the section of its first TRANSLATED member, not of
    whichever page heads the group — otherwise a book whose fragments start with
    its cover files the whole body as front matter and `detect_monolith` cannot
    see it, which is the only route back for the 62 books whose TOC names
    nothing.

Measured across the library: 781 books byte-identical, 206 recovered, **0 lost
rows**. See docs/CHAPTER_COALESCING_INVESTIGATION.md.
"""

from __future__ import annotations

from app.chapter_detect import detect_monolith
from app.epub import _toc_href_keys
from app.translatability import _toc_target_names, build_chapter_entries


def _xhtml(body: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        "<head><title>Stub</title></head>\n"
        f"<body>{body}</body>\n"
        "</html>\n"
    ).encode("utf-8")


def _prose(words: int = 120) -> bytes:
    return _xhtml(f"<p>{'word ' * words}</p>")


# ── the percent-encoded href ────────────────────────────────────────────────


def test_a_percent_encoded_toc_href_is_registered_decoded_too() -> None:
    """`toc.ncx` may percent-encode any character; `item.get_name()` is the
    literal ZIP path. One real book spells the same file `CR%21…` in its TOC and
    `CR!…` in the manifest, and lost all 25 of its TOC titles to the mismatch."""
    keys = _toc_href_keys("CR%21R3HC_split_009.html")
    assert "CR!R3HC_split_009.html" in keys
    # The raw spelling stays a key. A file LITERALLY named `a%21b.html` whose TOC
    # says so verbatim matches today; decoding instead of adding would break it.
    assert "CR%21R3HC_split_009.html" in keys


def test_an_unencoded_href_registers_exactly_one_key() -> None:
    assert _toc_href_keys("text/chapter1.xhtml") == ("text/chapter1.xhtml",)


def test_a_malformed_escape_keeps_the_raw_key() -> None:
    """A bad escape must cost the lookup, never the entry."""
    assert "text/100%.xhtml" in _toc_href_keys("text/100%.xhtml")


def test_toc_targets_cover_either_spelling() -> None:
    """A `toc_map` carrying only the ENCODED key still yields the decoded name —
    `_build_toc_title_map` registers both, but this must not depend on it."""
    targets = _toc_target_names({"CR%21a_split_002.html": "Foreword"})
    assert "CR!a_split_002.html" in targets
    assert "CR%21a_split_002.html" in targets
    assert "CR!a_split_003.html" not in targets
    assert _toc_target_names({}) == frozenset()


def test_toc_targets_are_full_paths_not_basenames() -> None:
    """Two directories can hold the same filename. A boundary invented from that
    coincidence is worse than one missed."""
    assert "partB/ch.xhtml" not in _toc_target_names({"partA/ch.xhtml": "One"})


# ── the coalesce run ────────────────────────────────────────────────────────


def test_the_toc_ends_a_coalesce_run() -> None:
    """The whole-book split: every fragment shares one base, so only the TOC can
    say where the chapters are."""
    doc_items = [
        ("i0", "bk_split_000.html", _prose()),
        ("i1", "bk_split_001.html", _prose()),
        ("i2", "bk_split_002.html", _prose()),
        ("i3", "bk_split_003.html", _prose()),
    ]
    toc_map = {"bk_split_000.html": "Cover", "bk_split_002.html": "Chapter Two"}
    entries = build_chapter_entries(doc_items, [(False, None)] * 4, toc_map=toc_map)

    # Two rows: the run breaks at _002, which the TOC names. _001 and _003 are
    # unnamed continuations and fold into the row before them.
    assert len(entries) == 2
    assert [list(e.ids) for e in entries] == [["i0", "i1"], ["i2", "i3"]]
    assert entries[1].label == "Chapter Two"


def test_a_toc_entry_on_the_group_head_splits_nothing() -> None:
    """The head is not a boundary — there is nothing before it to break from.
    Without this the cover, which real books DO name in the TOC, would be read as
    a boundary against the document preceding it."""
    doc_items = [
        ("i0", "bk_split_000.html", _prose()),
        ("i1", "bk_split_001.html", _prose()),
    ]
    entries = build_chapter_entries(
        doc_items, [(False, None)] * 2, toc_map={"bk_split_000.html": "Cover"})
    assert len(entries) == 1
    assert list(entries[0].ids) == ["i0", "i1"]


def test_overflow_fragments_still_coalesce() -> None:
    """The original case, untouched: Calibre split ONE oversized chapter, the TOC
    names only its head, and the parts are one row. This is the half that must
    not change — 781 of 1 003 library books are byte-identical after the fix."""
    doc_items = [
        ("c1", "text/chapter1.xhtml", _prose()),
        ("c1a", "text/chapter1_split_001.xhtml", _prose()),
        ("c1b", "text/chapter1_split_002.xhtml", _prose()),
    ]
    toc_map = {"text/chapter1.xhtml": "Chapter One"}
    entries = build_chapter_entries(doc_items, [(False, None)] * 3, toc_map=toc_map)
    assert len(entries) == 1
    assert list(entries[0].ids) == ["c1", "c1a", "c1b"]
    assert entries[0].label == "Chapter One"


def test_a_book_with_no_toc_coalesces_exactly_as_before() -> None:
    """No TOC is no evidence, so the old behaviour stands — and `detect_monolith`
    is what carries such a book (see the monolith test below)."""
    doc_items = [(f"i{k}", f"bk_split_{k:03d}.html", _prose()) for k in range(5)]
    entries = build_chapter_entries(doc_items, [(False, None)] * 5, toc_map={})
    assert len(entries) == 1
    assert len(entries[0].ids) == 5


# ── the section a merged row reports ────────────────────────────────────────


def test_a_merged_row_takes_its_first_translated_members_section() -> None:
    """The reported book's fragments begin with its cover. Reading the section
    off the group head filed 22 body chapters and 68 650 words as front matter."""
    doc_items = [
        ("cov", "bk_split_000.html", _xhtml("<p>cover</p>")),
        ("c1", "bk_split_001.html", _prose()),
        ("c2", "bk_split_002.html", _prose()),
    ]
    # The cover is skipped, so _derive_sections calls it "front" and the two
    # prose docs "body". All three coalesce (no TOC to break them).
    classifications = [(True, "cover"), (False, None), (False, None)]
    entries = build_chapter_entries(doc_items, classifications, toc_map={})
    assert len(entries) == 1
    assert entries[0].section == "body", "the row is filed as front matter again"
    assert entries[0].default_skip is False


def test_an_all_skipped_row_keeps_its_head_section() -> None:
    """No translated member to take a section from, and front matter is what it
    is — the fallback must not quietly relabel real front matter as body."""
    doc_items = [
        ("cov", "bk_split_000.html", _xhtml("<p>cover</p>")),
        ("t", "bk_split_001.html", _xhtml("<p>title page</p>")),
        ("c1", "other.xhtml", _prose()),
    ]
    classifications = [(True, "cover"), (True, "front_matter"), (False, None)]
    entries = build_chapter_entries(doc_items, classifications, toc_map={})
    assert entries[0].default_skip is True
    assert entries[0].section == "front"


def test_the_monolith_rescue_can_see_a_cover_headed_book() -> None:
    """The end of the chain, and the reason the section fix is not cosmetic:
    `detect_monolith` only considers body rows, so the mislabel hid a 15 000+
    word single row from the one feature built to re-split it. Both of its
    thresholds already passed."""
    doc_items = [
        ("cov", "bk_split_000.html", _xhtml("<p>cover</p>")),
        ("body", "bk_split_001.html", _prose(20_000)),
    ]
    classifications = [(True, "cover"), (False, None)]
    entries = build_chapter_entries(doc_items, classifications, toc_map={})
    report = detect_monolith(doc_items, entries)
    assert report.is_monolith, "a cover-headed monolith is invisible again"
    assert report.body_docs == 1
    assert report.total_words >= 15_000
