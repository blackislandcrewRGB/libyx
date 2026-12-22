"""Bug-hunt finding F12 — the TOC pass was paid for at every rebuild.

`translate_book_toc` is a real LLM call with no persistence of its own, and
it sat at the bottom of every rebuild path. The report lists five ways that
cost the user money:

  a. every translate rebuild, including a resume that translated 0 chapters
  b. again at the polish rebuild — twice per chained translate→polish, because
     source-aware polish rebuilds from the SOURCE-language EPUB
  c. on every polish re-run, and *after* the usage snapshot, so the spend
     appeared in no summary and `_preserve_resume_accounting` hid it entirely
  d. a one-chapter preview translated the whole book's TOC (spine was pruned,
     `book.toc` was not)
  e. on the ≥50 %-failure path it ran before the verdict decided the job had
     failed — money spent on a translation about to be declared a write-off

(a)–(c) are closed by persisting what the pass produced (`BookPaths.toc_titles`)
and by moving the call above the snapshot; (d) by pruning the preview's TOC;
(e) by computing the D-021 verdict before the rebuild instead of after.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from app.epub import prune_toc_to_href
from app.epub_backend import (
    TocHeading, TocLeaf, from_backend, navigation_is_empty)
from app.translator import _load_toc_cache, _save_toc_cache, translate_book_toc


class _Link:
    """Stands in for a TOC leaf — title + href is all we touch."""

    def __init__(self, href: str, title: str) -> None:
        self.href = href
        self.title = title


class _Section(_Link):
    pass


class _Book:
    def __init__(self, toc) -> None:
        self.toc = toc


def _book() -> _Book:
    return _Book([
        _Link("ch1.xhtml", "The Beginning"),
        _Link("ch2.xhtml", "A Long Walk"),
        _Link("ch3.xhtml", "The End"),
    ])


def _echo(prefix: str = "SV: "):
    """A fake _post_blocks_to_llm that translates by prefixing, and records
    exactly which titles it was asked about."""
    seen: list[list[str]] = []

    async def _call(blocks, _system, _model, caller=None):
        seen.append([b["html"] for b in blocks])
        return [{"id": b["id"], "html": prefix + b["html"]} for b in blocks]

    return _call, seen


def _run(book, cache_path, call):
    with (
        patch("app.translator._post_blocks_to_llm", side_effect=call),
        patch("app.translator._fix_toc_titles_from_nav"),
    ):
        asyncio.run(translate_book_toc(
            book, "svenska", "test/model", None, cache_path=cache_path,
        ))


# ── (a) (b) (c): the same titles are paid for once ──────────────────────


def test_second_run_pays_nothing(tmp_path: Path) -> None:
    """The core of F12. Run the pass twice over the same book — the second
    run must not reach the model at all."""
    cache = tmp_path / "toc_titles.json"
    call, seen = _echo()

    first = _book()
    _run(first, cache, call)
    assert [e.title for e in first.toc] == [
        "SV: The Beginning", "SV: A Long Walk", "SV: The End",
    ]
    assert len(seen) == 1

    second = _book()
    _run(second, cache, call)
    assert len(seen) == 1, "the second run called the model again"
    assert [e.title for e in second.toc] == [
        "SV: The Beginning", "SV: A Long Walk", "SV: The End",
    ], "cached titles were not applied"


def test_only_the_new_titles_are_sent(tmp_path: Path) -> None:
    """A book whose TOC grew — a re-split, a series merge — pays for the
    delta, not the tree."""
    cache = tmp_path / "toc_titles.json"
    call, seen = _echo()
    _run(_book(), cache, call)

    grown = _Book([
        _Link("ch1.xhtml", "The Beginning"),
        _Link("ch2.xhtml", "A Long Walk"),
        _Link("ch2b.xhtml", "An Unexpected Detour"),
        _Link("ch3.xhtml", "The End"),
    ])
    _run(grown, cache, call)
    assert seen[1] == ["An Unexpected Detour"], (
        f"sent {seen[1]} — should have sent only the new title"
    )
    assert [e.title for e in grown.toc] == [
        "SV: The Beginning", "SV: A Long Walk",
        "SV: An Unexpected Detour", "SV: The End",
    ]


def test_a_second_target_language_does_not_reuse_the_first(tmp_path: Path) -> None:
    """The whole file is keyed by target language. Translating the same book
    into a second language must pay again rather than ship Swedish titles on
    a German book."""
    cache = tmp_path / "toc_titles.json"
    call, seen = _echo()
    _run(_book(), cache, call)

    book = _book()
    with (
        patch("app.translator._post_blocks_to_llm", side_effect=call),
        patch("app.translator._fix_toc_titles_from_nav"),
    ):
        asyncio.run(translate_book_toc(
            book, "tyska", "test/model", None, cache_path=cache,
        ))
    assert len(seen) == 2
    assert seen[1] == ["The Beginning", "A Long Walk", "The End"]


def test_the_cache_stores_source_titles_not_translated_ones(
    tmp_path: Path,
) -> None:
    """The write-back mutates `obj.title` in place, so the cache key has to be
    read before that happens. Get it wrong and run two caches
    translated→translated, missing every real title and paying again."""
    cache = tmp_path / "toc_titles.json"
    call, _seen = _echo()
    _run(_book(), cache, call)

    data = json.loads(cache.read_text(encoding="utf-8"))
    assert data["target_language"] == "svenska"
    assert data["titles"] == {
        "The Beginning": "SV: The Beginning",
        "A Long Walk": "SV: A Long Walk",
        "The End": "SV: The End",
    }


def test_a_failed_call_leaves_titles_alone_and_writes_no_cache(
    tmp_path: Path,
) -> None:
    """The pass's standing contract: an LLM failure must never block the
    build. It must also not poison the cache."""
    cache = tmp_path / "toc_titles.json"

    async def _boom(*_a, **_kw):
        raise RuntimeError("provider down")

    book = _book()
    _run(book, cache, _boom)
    assert [e.title for e in book.toc] == [
        "The Beginning", "A Long Walk", "The End",
    ]
    assert not cache.exists()


def test_a_partial_cache_survives_a_failed_call(tmp_path: Path) -> None:
    """Known titles still get applied when the call for the new ones fails —
    a half-translated TOC beats an untranslated one."""
    cache = tmp_path / "toc_titles.json"
    call, _seen = _echo()
    _run(_book(), cache, call)

    async def _boom(*_a, **_kw):
        raise RuntimeError("provider down")

    grown = _Book([
        _Link("ch1.xhtml", "The Beginning"),
        _Link("ch9.xhtml", "Brand New"),
    ])
    _run(grown, cache, _boom)
    assert [e.title for e in grown.toc] == ["SV: The Beginning", "Brand New"]


def test_a_malformed_cache_file_just_means_pay_once_more(tmp_path: Path) -> None:
    cache = tmp_path / "toc_titles.json"
    cache.write_text("{not json", encoding="utf-8")
    assert _load_toc_cache(cache, "svenska") == {}

    cache.write_text(json.dumps({"titles": "nope"}), encoding="utf-8")
    assert _load_toc_cache(cache, "svenska") == {}

    assert _load_toc_cache(None, "svenska") == {}
    _save_toc_cache(None, "svenska", {"a": "b"})  # must not raise


# ── (d): the preview's TOC is pruned with its spine ─────────────────────


def test_prune_toc_keeps_only_the_previewed_chapter() -> None:
    toc = [
        _Link("cover.xhtml", "Cover"),
        _Link("ch1.xhtml", "One"),
        _Link("ch2.xhtml", "Two"),
        _Link("ch3.xhtml", "Three"),
    ]
    assert [e.title for e in prune_toc_to_href(toc, "ch2.xhtml")] == ["Two"]


def test_prune_toc_matches_across_a_fragment() -> None:
    toc = [_Link("ch2.xhtml#sec1", "Two, part one"),
           _Link("ch9.xhtml", "Nine")]
    assert [e.title for e in prune_toc_to_href(toc, "ch2.xhtml")] == [
        "Two, part one",
    ]


def test_prune_toc_drops_a_section_that_ends_up_empty() -> None:
    """A part-title whose every child is gone must go too, or the preview
    ships a heading pointing at nothing."""
    toc = [
        (_Section("part1.xhtml", "Part One"),
         [_Link("ch1.xhtml", "One"), _Link("ch2.xhtml", "Two")]),
        (_Section("part2.xhtml", "Part Two"),
         [_Link("ch3.xhtml", "Three")]),
    ]
    pruned = prune_toc_to_href(toc, "ch3.xhtml")
    assert len(pruned) == 1
    heading = pruned[0]
    assert heading.title == "Part Two"
    assert [c.title for c in heading.children] == ["Three"]



# ── the matched section becomes a real entry (D-623) ───────────────────────


def _foreign_shapes(entries) -> list:
    """Every node in `entries`, at any depth, that is NOT an owned entry.

    The predecessor of this helper counted bare `Section`s, the one shape the
    previous backend's writers dropped in silence (D-620). The owned type has
    no such shape — every `TocLeaf` and every `TocHeading` is written — so the
    question the pruner's callers can still get wrong is the wider one: did a
    stub, a tuple or a bare node leak past `from_backend` into what reaches
    the writer.
    """
    out = []
    for n in entries:
        if isinstance(n, TocHeading):
            out.extend(_foreign_shapes(n.children))
        elif not isinstance(n, TocLeaf):
            out.append(n)
    return out


def test_prune_converts_the_matched_section_into_a_link() -> None:
    """The previewed chapter IS the section's own page. Today's bare `Section`
    reaches the written file in no form, so the one entry that points at the
    one chapter the preview contains was the entry being dropped."""
    toc = [(_Section("part1.xhtml", "Part One"),
            [_Link("ch1.xhtml", "One")])]
    pruned = prune_toc_to_href(toc, "part1.xhtml")

    assert len(pruned) == 1
    assert isinstance(pruned[0], TocLeaf), (
        "a heading with nothing under it is written as a `sep_N` navPoint "
        "carrying no destination — the entry must come back as a leaf, built "
        "even from this module's duck-typed stub")
    assert pruned[0].title == "Part One"
    assert pruned[0].href == "part1.xhtml"
    assert pruned[0].uid is None, (
        "uid is ensure_toc_uids' business — synthesising one here would put a "
        "second producer of toc_ ids in the tree")


def test_prune_converts_a_section_nested_under_a_surviving_part() -> None:
    """`prune_toc_to_href` appends the matched section wherever it finds it, so
    the shape is not confined to the top level — and a nested one is dropped by
    the writer just as silently."""
    toc = [(_Section("vol1.xhtml", "Volume One"),
            [(_Section("part1.xhtml", "Part One"),
              [_Link("ch1.xhtml", "One")])])]
    pruned = prune_toc_to_href(toc, "part1.xhtml")

    assert _foreign_shapes(pruned) == []
    volume = pruned[0]
    assert volume.title == "Volume One"
    assert [c.title for c in volume.children] == ["Part One"]


def test_prune_drops_a_matched_section_with_no_title() -> None:
    """An untitled `Link` writes a navPoint with an empty `<text>`: it reaches
    navigation while having nothing to translate, which is the asymmetry D-621
    pinned. Converting an untitled section would manufacture exactly that, so
    it keeps being dropped."""
    for empty in ("", "   ", None):
        toc = [(_Section("part1.xhtml", empty), [_Link("ch1.xhtml", "One")])]
        assert prune_toc_to_href(toc, "part1.xhtml") == [], (
            f"a section titled {empty!r} must not become a leaf")


def test_no_bare_section_survives_pruning_from_any_shape() -> None:
    """The invariant the conversion buys, stated over every arrangement the
    pruner can meet — this is what lets the owned TOC type drop the
    `(Section, [])` / bare-`Section` distinction entirely.

    Owned entries in, owned entries out: the pruner may convert, reorder and
    drop, but nothing it hands the writer may be a shape the writer does not
    have a case for.
    """
    def leaf(href, title):
        return TocLeaf(href, title, None)

    shapes = [
        [TocHeading("P", "p.xhtml", [leaf("ch1.xhtml", "One")])],
        [TocHeading("P", "p.xhtml",
                    [TocHeading("Q", "q.xhtml", [leaf("ch1.xhtml", "One")])])],
        [leaf("p.xhtml", "Loose"),
         TocHeading("P2", "p.xhtml", [leaf("ch1.xhtml", "One")])],
        [TocHeading("P", "p.xhtml#frag", [leaf("ch1.xhtml", "One")])],
    ]
    for toc in shapes:
        pruned = prune_toc_to_href(toc, "p.xhtml")
        assert pruned, "the matched section must survive in some form"
        assert _foreign_shapes(pruned) == [], toc


def test_the_converted_href_is_spelled_the_way_d619_spells_one() -> None:
    """Both this and `_synthesise_minimal_toc` mint an entry for one chapter of
    a one-chapter preview, so they must name it identically.

    The fragment goes: 441 of these sections carry one, the preview holds a
    single file, and a fragment whose target did not survive the prune is an
    epubcheck RSC-012 that the dropped `Section` never produced. The path is
    percent-encoded: a TOC href is a URI, 5 sections in the library carry a
    literal space, and emitting one raw is an RSC-020.
    """
    toc = [(_Section("part 1.xhtml#pa1", "Part One"), [_Link("ch1.xhtml", "One")])]
    pruned = prune_toc_to_href(toc, "part 1.xhtml")
    assert pruned[0].href == "part%201.xhtml"


def test_a_converted_section_is_counted_because_it_is_written() -> None:
    """D-620 stopped counting the bare `Section` because the writer dropped it.
    The converted `Link` IS written, so it is counted again — and the entry the
    model is now billed for is one the reader actually sees."""
    from app.translator import _collect_toc_items

    toc = [(_Section("part1.xhtml", "Part One"), [_Link("ch1.xhtml", "One")])]
    pruned = prune_toc_to_href(toc, "part1.xhtml")
    assert [i.title for i in _collect_toc_items(pruned)] == ["Part One"]
    assert not navigation_is_empty(pruned), (
        "the D-621 guard must stand down: this book has its own entry now")


# ── the count matches what is written (D-620, D-626) ───────────────────────


def test_a_bare_section_cannot_be_built_at_all() -> None:
    """D-620 stopped counting the bare `Section` because the writer dropped it.
    The owned type removes the question: there is no owned entry the writer
    renders as nothing.

    This replaces a test that fed bare `Section`s to `_collect_toc_items` and
    asserted it returned nothing. That assertion was true and had stopped
    saying anything: the shape it fed is one no producer builds (D-623 removed
    the last one) and one `book.toc` can no longer hold. The property worth
    pinning moved from the counter to the type, so the question moves with it.
    """
    shapes = [
        [TocLeaf("a.xhtml", "A", "a")],
        [TocLeaf("a.xhtml", None, None)],
        [TocHeading("P", "p.xhtml")],                       # no children
        [TocHeading("P", "")],                              # no href either
        [TocHeading("P", "p.xhtml", [TocLeaf("a.xhtml", "A", "a")])],
        [TocHeading("V", "v.xhtml", [TocHeading("P", "p.xhtml")])],
    ]
    for entries in shapes:
        assert _foreign_shapes(from_backend(entries)) == [], entries

    # And a heading spelled the old way — `TocSection(title, href)` with no
    # tuple around it — is the same owned heading, childless and written,
    # rather than the dropped shape it used to become.
    from app.epub_backend import TocSection
    converted = from_backend([TocSection("Part One", "part.xhtml")])
    assert converted == [TocHeading("Part One", "part.xhtml", [])]
    assert _foreign_shapes(converted) == []


def test_a_childless_heading_is_written_and_therefore_counted() -> None:
    """The shape that DOES survive the type change, and the reason a heading
    needs no third state: the NCX writer gives it a navPoint of its own and
    the nav writer an `<li><a>T</a><ol/></li>`. It is written, so it is
    counted."""
    from app.translator import _collect_toc_items

    got = _collect_toc_items([TocHeading("Part", "p.xhtml")])
    assert [i.title for i in got] == ["Part"]


def test_a_heading_over_children_is_still_counted() -> None:
    """The same class, paired with children, IS written — as a navPoint whose
    id the writer numbers itself."""
    from app.translator import _collect_toc_items

    got = _collect_toc_items(
        [TocHeading("Part", "p.xhtml", [TocLeaf("a.xhtml", "A", "a")])])
    assert [i.title for i in got] == ["Part", "A"]


def test_the_count_matches_the_navpoints_written(tmp_path: Path) -> None:
    """The point of the change, stated as the invariant it restores.

    The old form of this test put a bare `Section` in `book.toc` and asserted
    it was neither counted nor written. That entry is now unconstructible, so
    the pairing is made on the shape that remains and used to be confused with
    it: a heading with no children, which IS written and IS counted.
    """
    import zipfile

    from app.epub import epub_safe_write
    from app.epub_backend import new_book, new_document, new_ncx, new_nav
    from app.translator import _collect_toc_items

    book = new_book()
    book.set_identifier("x"); book.set_title("T"); book.set_language("en")
    ch = new_document(uid="c1", file_name="c1.xhtml", title="One")
    ch.set_content(b'<?xml version="1.0" encoding="utf-8"?><html '
                   b'xmlns="http://www.w3.org/1999/xhtml"><head><title>One'
                   b"</title></head><body><p>x</p></body></html>")
    book.add_item(ch); book.add_item(new_ncx()); book.add_item(new_nav())
    book.spine = ["nav", ch]
    book.toc = [TocLeaf("c1.xhtml", "One", "u1"),
                TocHeading("Childless", "c1.xhtml")]

    out = tmp_path / "out.epub"
    epub_safe_write(book, out)
    with zipfile.ZipFile(out) as zf:
        ncx = zf.read(next(n for n in zf.namelist() if n.endswith(".ncx")))

    assert ncx.count(b"<navPoint") == len(_collect_toc_items(book.toc)) == 2
    assert b"Childless" in ncx


# ── an encoded href and a decoded name are one destination (D-628) ─────────


def test_prune_matches_an_encoded_toc_href_against_the_decoded_zip_path() -> None:
    """`keep_href` is `item.get_name()`, the literal ZIP path (D-480). A TOC
    href is a URI, so a book may percent-encode any character in it. Comparing
    the two raw dropped every entry for the previewed chapter in 16 books of
    the reference library — which emptied their table of contents outright and
    sent them to `_synthesise_minimal_toc` for a generic title the book had
    already named.

    `_build_toc_title_map` has matched both spellings since the day one book
    lost all 25 of its TOC titles to exactly this (`_toc_href_keys`);
    `prune_toc_to_href` never did.
    """
    toc = [_Link("Text/CR%21R3HC_split_009.html", "Chapter One"),
           _Link("Text/other.html", "Elsewhere")]
    pruned = prune_toc_to_href(toc, "Text/CR!R3HC_split_009.html")
    assert [e.title for e in pruned] == ["Chapter One"]
    assert not navigation_is_empty(pruned)


def test_prune_still_matches_a_file_literally_named_with_a_percent() -> None:
    """The other direction, and the reason both spellings are compared rather
    than one being decoded: a file *literally* named `a%21b.html` whose TOC
    says so verbatim matched before and must keep matching. `_toc_href_keys`
    returns both keys for this reason, so the match can only gain a hit."""
    toc = [_Link("a%21b.html", "Literal")]
    assert [e.title for e in prune_toc_to_href(toc, "a%21b.html")] == ["Literal"]


def test_prune_does_not_collapse_two_different_files_onto_one() -> None:
    """A widened match must not merge destinations that merely look alike."""
    toc = [_Link("ch1.html", "One"), _Link("ch2.html", "Two")]
    assert [e.title for e in prune_toc_to_href(toc, "ch2.html")] == ["Two"]


# ── a pruned tree carries no id the writer cannot spell (D-629) ─────────────


def test_a_surviving_entry_drops_a_uid_that_is_not_an_xml_name() -> None:
    """An NCX `<navPoint id>` is an XML `ID` and must be a Name. D-627 left the
    books' own invalid ids alone — rewriting them changes bytes to fix nothing
    Libyx broke — but a pruned tree is a table of contents Libyx ASSEMBLES, and
    carrying the id into it makes Libyx the author of the error.

    Found by D-628's epubcheck gate: 4 of the 16 books that gained an entry
    produced a fresh RSC-005, because the entry the prune had been dropping
    carried an id starting with a digit. Dropping the uid lets
    `ensure_toc_uids` mint a valid one, exactly as the D-623 conversion in the
    same function already does.
    """
    from app.epub_backend import TocLeaf

    bad = TocLeaf("ch1.html", "One", "9f3b-not-a-name")
    (kept,) = prune_toc_to_href([bad], "ch1.html")
    assert kept.uid is None
    assert (kept.href, kept.title) == ("ch1.html", "One")


def test_a_surviving_entry_keeps_a_uid_that_is_a_valid_name() -> None:
    """The other side: an id the writer can spell comes across untouched, so
    this cannot become a blanket re-minting of every preview's ids."""
    from app.epub_backend import TocLeaf

    good = TocLeaf("ch1.html", "One", "chapter_1")
    (kept,) = prune_toc_to_href([good], "ch1.html")
    assert kept.uid == "chapter_1"


def test_the_full_book_path_still_keeps_the_books_own_invalid_ids() -> None:
    """D-627 stays intact: only the prune drops them, and the prune is the
    preview's alone. 2 462 ids in the previewable space are the books' own."""
    from app.epub import ensure_toc_uids
    from app.epub_backend import TocLeaf, new_book

    book = new_book()
    book.toc = [TocLeaf("a.xhtml", "A", "9f3b-not-a-name")]
    ensure_toc_uids(book)
    assert book.toc[0].uid == "9f3b-not-a-name"
