"""Tests for the chapter-selection panel data (app.translatability.ChapterEntry
and build_chapter_entries) — the per-chapter rows the drop-time UI renders.

Defaults mirror the job's skip classification; labels fall back TOC → heading →
filename → id; Calibre split fragments coalesce to one row; Part headers are
confidence-gated. See docs/CHAPTER_SELECTION_INVESTIGATION.md.
"""

from __future__ import annotations

from app.epub_backend import TocLink, TocSection

from app.jobs import _apply_chapter_override
from app.translatability import (
    ChapterEntry,
    _chapter_label,
    _derive_part_map,
    _humanize_filename,
    _looks_codey,
    _short_title,
    assess_book,
    build_chapter_entries,
)
from cli.sidecar import _parse_chapter_overrides


def _xhtml(body: str, *, title: str = "Stub") -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        f'<head><title>{title}</title></head>\n'
        f'<body>{body}</body>\n'
        '</html>\n'
    ).encode("utf-8")


def _prose(n: int = 4) -> bytes:
    return _xhtml("".join(f"<p>{'word ' * 40}</p>" for _ in range(n)))


# ── labels ────────────────────────────────────────────────────────────────


def test_label_prefers_toc_then_heading_then_filename_then_id() -> None:
    assert _chapter_label("c1", "x.xhtml", _prose(), "Chapter One") == "Chapter One"
    # No TOC title → first heading.
    h = _xhtml("<h1>The Awakening</h1><p>x</p>")
    assert _chapter_label("c2", "x.xhtml", h, None) == "The Awakening"
    # No heading → humanized filename.
    assert _chapter_label("c3", "text/the_long_road.xhtml", _xhtml("<p>x</p>"), None) \
        == "the long road"
    # Opaque id-like filename → fall through to the manifest id.
    assert _chapter_label("idXYZ", "id1.xhtml", _xhtml("<p>x</p>"), None) == "idXYZ"


def test_humanize_filename_strips_split_and_extension() -> None:
    assert _humanize_filename("text/chapter_07_split_003.xhtml") == "chapter 07"
    assert _humanize_filename("OEBPS/feedbooks.xml") == "feedbooks"


def test_bare_number_heading_becomes_chapter_n() -> None:
    # Calibre often makes the chapter heading just the number ("<h1>1</h1>").
    assert _chapter_label("c", "ch.xhtml", _xhtml("<h1>1</h1><p>x</p>"), None) \
        == "Chapter 1"
    assert _chapter_label("c", "ch.xhtml", _xhtml("<h1>12</h1><p>x</p>"), None) \
        == "Chapter 12"
    # A year-like 4-digit title is a real title, left untouched.
    assert _chapter_label("c", "ch.xhtml", _xhtml("<h1>1984</h1><p>x</p>"), None) \
        == "1984"
    # A bare-number TOC title is promoted too.
    assert _chapter_label("c", "ch.xhtml", _xhtml("<p>x</p>"), "3") == "Chapter 3"


def test_preview_and_words_populated() -> None:
    body = "<h1>1</h1>" + "<p>His job, as always, bored him completely.</p>" \
        + "".join(f"<p>{'word ' * 20}</p>" for _ in range(3))
    doc_items = [("c1", "text/ch1.xhtml", _xhtml(body))]
    report = assess_book(doc_items, landmarks_map={})
    row = report.chapters[0]
    assert row.preview.startswith("His job, as always, bored him")
    assert row.words > 50          # heading + four paragraphs of prose
    assert row.label == "Chapter 1"


def test_looks_codey() -> None:
    assert _looks_codey("id116")                     # manifest id
    assert _looks_codey("cvi1")                       # publisher code
    assert _looks_codey("Dick 9780307496744 epub cvi r1")  # ISBN dump
    assert _looks_codey("x7")                          # too few letters
    assert not _looks_codey("The Awakening")
    assert not _looks_codey("Chapter One")


def test_short_title_truncates_on_word_boundary() -> None:
    t = _short_title("Praise for K. Ashgrove's The Dark Spire the Iron Crown seven", limit=30)
    assert t.endswith("…")
    assert len(t) <= 31
    assert " " in t and not t.endswith(" …")


def test_opaque_id_chapter_promotes_prose_to_title() -> None:
    # No TOC title, no heading, opaque id filename → the first prose line becomes
    # the title and is NOT repeated as the excerpt.
    doc_items = [
        ("id116", "id116.xhtml",
         _xhtml("<p>PRAISE FOR THE DARK TOWER and its many readers.</p>"
                + "<p>" + "word " * 30 + "</p>")),
    ]
    entries = build_chapter_entries(doc_items, [(False, None)], toc_map={})
    assert entries[0].label.startswith("PRAISE FOR THE DARK TOWER")
    assert entries[0].preview == ""          # promoted → not shown twice
    assert entries[0].words > 30


def test_isbn_filename_is_not_used_as_label() -> None:
    # An ISBN/code-dump filename must not surface as the label; with no prose it
    # falls back to the manifest id (the frontend renders the reason instead).
    doc_items = [("cvi", "Dick 9780307496744 epub cvi r1.xhtml", _xhtml("<p>x</p>"))]
    entries = build_chapter_entries(doc_items, [(True, "image-only-trivial-text")], toc_map={})
    assert "9780307496744" not in entries[0].label


def test_coalesced_row_sums_words_keeps_first_preview() -> None:
    head = _xhtml("<h1>1</h1><p>The opening line of the chapter here.</p>"
                  + "<p>" + "alpha " * 30 + "</p>")
    tail = _xhtml("<p>" + "beta " * 40 + "</p>")
    doc_items = [
        ("c1a", "text/chapter1.xhtml", head),
        ("c1b", "text/chapter1_split_001.xhtml", tail),
    ]
    entries = build_chapter_entries(doc_items, [(False, None)] * 2, toc_map={})
    assert len(entries) == 1
    assert entries[0].preview.startswith("The opening line")
    # words summed across both fragments (~30 + ~40 + heading/first line)
    assert entries[0].words > 65


# ── defaults + sections ─────────────────────────────────────────────────────


def test_defaults_and_sections_via_assess_book() -> None:
    doc_items = [
        ("cov", "cover.xhtml", _xhtml("<p>cover</p>")),
        ("ttl", "title.xhtml", _xhtml("<p>title</p>")),
        ("c1", "text/ch1.xhtml", _prose()),
        ("c2", "text/ch2.xhtml", _prose()),
        ("idx", "back/index.xhtml", _prose()),
    ]
    landmarks = {"cov": "cover", "ttl": "titlepage", "idx": "index"}
    report = assess_book(doc_items, landmarks, toc_map={
        "text/ch1.xhtml": "Chapter 1", "text/ch2.xhtml": "Chapter 2",
    })
    chs = report.chapters
    assert len(chs) == 5
    # cover/title skipped (front), chapters translated (body), index skipped (back)
    assert [c.default_skip for c in chs] == [True, True, False, False, True]
    assert [c.section for c in chs] == ["front", "front", "body", "body", "back"]
    assert chs[2].label == "Chapter 1"
    assert chs[0].skip_reason and "cover" in chs[0].skip_reason
    # A skipped row carries a reason; a translated one does not.
    assert chs[2].skip_reason is None
    # Each row maps to exactly one spine id here (no splits).
    assert all(len(c.ids) == 1 for c in chs)


# ── Calibre split coalescing ────────────────────────────────────────────────


def test_split_fragments_coalesce_to_one_row() -> None:
    doc_items = [
        ("c1a", "text/chapter1.xhtml", _prose(2)),
        ("c1b", "text/chapter1_split_001.xhtml", _prose(2)),
        ("c1c", "text/chapter1_split_002.xhtml", _prose(2)),
        ("c2", "text/chapter2.xhtml", _prose(2)),
    ]
    classifications = [(False, None)] * 4
    entries = build_chapter_entries(doc_items, classifications, toc_map={})
    # chapter1 + its two split fragments → one row covering 3 ids; chapter2 alone.
    assert len(entries) == 2
    assert entries[0].ids == ("c1a", "c1b", "c1c")
    assert entries[1].ids == ("c2",)
    # chars are summed across the coalesced fragments.
    assert entries[0].chars == sum(len(doc_items[i][2]) for i in range(3))


def test_non_split_chapters_are_not_merged() -> None:
    doc_items = [
        ("a", "text/a.xhtml", _prose()),
        ("b", "text/b.xhtml", _prose()),
    ]
    entries = build_chapter_entries(doc_items, [(False, None)] * 2, toc_map={})
    assert [e.ids for e in entries] == [("a",), ("b",)]


# ── confidence-gated Part headers ───────────────────────────────────────────


def _book_toc_two_parts():
    """TOC: a loose front entry, then two named Parts each with two chapters."""
    return [
        TocLink("title.xhtml", "Title", "ttl"),
        (TocSection("Part One"),
         [TocLink("ch1.xhtml", "Ch 1", "c1"), TocLink("ch2.xhtml", "Ch 2", "c2")]),
        (TocSection("Part Two"),
         [TocLink("ch3.xhtml", "Ch 3", "c3"), TocLink("ch4.xhtml", "Ch 4", "c4")]),
    ]


def test_part_headers_applied_when_toc_maps_cleanly() -> None:
    doc_items = [
        ("ttl", "title.xhtml", _xhtml("<p>t</p>")),
        ("c1", "ch1.xhtml", _prose()),
        ("c2", "ch2.xhtml", _prose()),
        ("c3", "ch3.xhtml", _prose()),
        ("c4", "ch4.xhtml", _prose()),
    ]
    skip_flags = [True, False, False, False, False]
    part_map = _derive_part_map(_book_toc_two_parts(), doc_items, skip_flags)
    assert part_map.get(1) == "Part One"
    assert part_map.get(2) == "Part One"
    assert part_map.get(3) == "Part Two"
    assert part_map.get(4) == "Part Two"
    # Front matter (idx 0) is before the first Part → no part.
    assert 0 not in part_map


def test_part_headers_suppressed_when_body_precedes_first_part() -> None:
    # Many body chapters sit BEFORE the first named Part → TOC isn't a clean
    # Part/Chapter tree, so the overlay must fall back to flat (empty map).
    doc_items = [("ttl", "title.xhtml", _xhtml("<p>t</p>"))]
    for k in range(1, 9):
        doc_items.append((f"b{k}", f"body{k}.xhtml", _prose()))
    doc_items += [("c3", "ch3.xhtml", _prose()), ("c4", "ch4.xhtml", _prose())]
    skip_flags = [d[0] == "ttl" for d in doc_items]
    toc = [
        (TocSection("Part Two"),
         [TocLink("ch3.xhtml", "Ch 3", "c3"), TocLink("ch4.xhtml", "Ch 4", "c4")]),
        (TocSection("Appendix"), [TocLink("ch4.xhtml", "Ch 4", "c4")]),
    ]
    assert _derive_part_map(toc, doc_items, skip_flags) == {}


def test_parts_map_when_calibre_split_the_whole_book_out_of_one_file() -> None:
    # D-722. Calibre split one source file into fragments, and the TOC names the
    # fragments themselves. Every fragment shares one split base, so a base-only
    # lookup put every Part's start at the first fragment and the LAST Part title
    # over the whole book. Measured on 8 of 429 library books.
    stem = "OEBPS/book_split_"
    doc_items = [(f"f{k}", f"{stem}{k:03d}.xhtml", _prose()) for k in range(6)]
    skip_flags = [True, False, False, False, False, False]
    toc = [
        TocLink(f"{stem}000.xhtml", "Title", "f0"),
        (TocSection("Part One"),
         [TocLink(f"{stem}001.xhtml", "Ch 1", "f1"), TocLink(f"{stem}002.xhtml", "Ch 2", "f2")]),
        (TocSection("Part Two"),
         [TocLink(f"{stem}003.xhtml", "Ch 3", "f3"), TocLink(f"{stem}004.xhtml#x", "Ch 4", "f4"),
          TocLink(f"{stem}005.xhtml", "Ch 5", "f5")]),
    ]
    part_map = _derive_part_map(toc, doc_items, skip_flags)
    assert [part_map.get(i) for i in range(6)] == [
        None, "Part One", "Part One", "Part Two", "Part Two", "Part Two"]


def test_parts_still_reach_a_split_head_file_by_its_base() -> None:
    # The base lookup's own job: the TOC names the head file, the spine holds
    # only its `_split_N` fragments.
    doc_items = [
        ("t", "title.xhtml", _xhtml("<p>t</p>")),
        ("a0", "ch1_split_000.xhtml", _prose()), ("a1", "ch1_split_001.xhtml", _prose()),
        ("b0", "ch2_split_000.xhtml", _prose()), ("b1", "ch2_split_001.xhtml", _prose()),
    ]
    toc = [
        (TocSection("Part One"), [TocLink("ch1.xhtml", "Ch 1", "a")]),
        (TocSection("Part Two"), [TocLink("ch2.xhtml", "Ch 2", "b")]),
    ]
    part_map = _derive_part_map(toc, doc_items, [True, False, False, False, False])
    assert [part_map.get(i) for i in range(5)] == [
        None, "Part One", "Part One", "Part Two", "Part Two"]


def test_no_parts_when_fewer_than_two_named_sections() -> None:
    doc_items = [("c1", "ch1.xhtml", _prose())]
    flat_toc = [TocLink("ch1.xhtml", "Ch 1", "c1")]
    assert _derive_part_map(flat_toc, doc_items, [False]) == {}
    assert _derive_part_map(None, doc_items, [False]) == {}


def test_part_only_on_body_entries_via_build() -> None:
    doc_items = [
        ("ttl", "title.xhtml", _xhtml("<p>t</p>")),
        ("c1", "ch1.xhtml", _prose()),
        ("c2", "ch2.xhtml", _prose()),
        ("c3", "ch3.xhtml", _prose()),
        ("c4", "ch4.xhtml", _prose()),
    ]
    classifications = [(True, "titlepage"), (False, None), (False, None),
                       (False, None), (False, None)]
    entries = build_chapter_entries(
        doc_items, classifications, toc_map={}, toc_tree=_book_toc_two_parts())
    by_id = {e.ids[0]: e for e in entries}
    assert by_id["c1"].part == "Part One"
    assert by_id["c3"].part == "Part Two"
    # The skipped front-matter row never gets a Part label.
    assert by_id["ttl"].part is None


# ── override application (job side) ─────────────────────────────────────────


def test_apply_chapter_override_forces_on_and_off() -> None:
    # Force a default-skipped chapter ON → translate.
    assert _apply_chapter_override("c", (True, "cover"), {"c": True}) == (False, None)
    # Force a default-translate chapter OFF → skip with a user reason.
    assert _apply_chapter_override("c", (False, None), {"c": False}) \
        == (True, "user-skipped")


def test_apply_chapter_override_absent_or_empty_is_passthrough() -> None:
    default = (True, "index")
    assert _apply_chapter_override("c", default, None) == default
    assert _apply_chapter_override("c", default, {}) == default
    # An id not present in the map keeps its heuristic default.
    assert _apply_chapter_override("c", default, {"other": True}) == default


# ── override parsing (sidecar side) ─────────────────────────────────────────


def test_parse_chapter_overrides_filters_and_normalizes() -> None:
    assert _parse_chapter_overrides({"chapter_overrides": {"a": True, "b": False}}) \
        == {"a": True, "b": False}
    # Non-bool values are dropped; non-dict / empty / absent → None.
    assert _parse_chapter_overrides({"chapter_overrides": {"a": True, "b": "x"}}) \
        == {"a": True}
    assert _parse_chapter_overrides({"chapter_overrides": {}}) is None
    assert _parse_chapter_overrides({"chapter_overrides": "nope"}) is None
    assert _parse_chapter_overrides({}) is None
