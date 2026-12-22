"""Tests for `translate_book_toc` in `app.translator`.

Verifies that TOC Link/Section titles are translated in-place while hrefs
are left untouched, that empty/None titles are skipped, that nested
structures are recursed fully, and that LLM failures degrade gracefully
(log warning, preserve originals, no crash).

The production flow: translate_book_toc is called after _try_inject_colophon
and before epub_safe_write at all three rebuild sites in jobs.py.

Async tests are wrapped with asyncio.run() — this project's convention for
testing async helpers without requiring pytest-asyncio.
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, patch

from app.epub_backend import Book, new_book, new_nav, TocHeading, TocLeaf

from app.translator import _collect_toc_items, translate_book_toc


# ── Helpers ────────────────────────────────────────────────────────────────


def _make_book_with_toc(toc: list) -> Book:
    """Minimal EpubBook with an arbitrary toc list."""
    book = new_book()
    book.set_identifier("test-id")
    book.set_title("Test Book")
    book.set_language("en")
    book.toc = toc
    return book


def _run(coro):
    """Run an async coroutine synchronously — project convention."""
    return asyncio.run(coro)


def _mock_post(mapping: dict[str, str]):
    """Return an AsyncMock for _post_blocks_to_llm.

    Maps original title → translated title via `mapping`. Titles absent from
    the mapping are returned unchanged (simulating no change needed).
    """
    async def _fake(blocks_payload, system_text, model, caller):
        return [
            {"id": b["id"], "html": mapping.get(b["html"], b["html"])}
            for b in blocks_payload
        ]
    return AsyncMock(side_effect=_fake)


# ── 1. Flat TOC — 3 Links ──────────────────────────────────────────────────


def test_flat_toc_titles_translated() -> None:
    """Three Link entries — all titles translated, hrefs untouched."""
    toc = [
        TocLeaf("ch1.xhtml", "Chapter One", "ch1"),
        TocLeaf("ch2.xhtml", "Chapter Two", "ch2"),
        TocLeaf("ch3.xhtml", "Epilogue", "ch3"),
    ]
    book = _make_book_with_toc(toc)
    mapping = {
        "Chapter One": "Kapitel ett",
        "Chapter Two": "Kapitel två",
        "Epilogue": "Epilog",
    }
    with patch("app.translator._post_blocks_to_llm", _mock_post(mapping)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    assert book.toc[0].title == "Kapitel ett"
    assert book.toc[1].title == "Kapitel två"
    assert book.toc[2].title == "Epilog"
    # hrefs must not be changed
    assert book.toc[0].href == "ch1.xhtml"
    assert book.toc[1].href == "ch2.xhtml"
    assert book.toc[2].href == "ch3.xhtml"


# ── 2. Nested TOC — Section + Links ───────────────────────────────────────


def test_nested_toc_section_and_children_translated() -> None:
    """[leaf, heading over two leaves, leaf] — 5 titles."""
    toc = [
        TocLeaf("intro.xhtml", "Introduction", "intro"),
        TocHeading("Part I", children=[
            TocLeaf("ch1.xhtml", "Chapter One", "ch1"),
            TocLeaf("ch2.xhtml", "Chapter Two", "ch2"),
        ]),
        TocLeaf("epilogue.xhtml", "Epilogue", "ep"),
    ]
    book = _make_book_with_toc(toc)
    mapping = {
        "Introduction": "Inledning",
        "Part I": "Del I",
        "Chapter One": "Kapitel ett",
        "Chapter Two": "Kapitel två",
        "Epilogue": "Epilog",
    }
    with patch("app.translator._post_blocks_to_llm", _mock_post(mapping)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    assert book.toc[0].title == "Inledning"
    heading = book.toc[1]
    assert heading.title == "Del I"
    assert heading.children[0].title == "Kapitel ett"
    assert heading.children[1].title == "Kapitel två"
    assert book.toc[2].title == "Epilog"


# ── 3. Deeply nested TOC — 3 levels ───────────────────────────────────────


def test_deeply_nested_toc_three_levels() -> None:
    """Three levels of nesting: heading > heading > leaf."""
    inner_leaf = TocLeaf("deep.xhtml", "Deep Chapter", "deep")
    inner_heading = TocHeading("Inner Part", children=[inner_leaf])
    toc = [TocHeading("Mid Part", children=[inner_heading])]
    book = _make_book_with_toc(toc)
    mapping = {
        "Mid Part": "Mellannivå",
        "Inner Part": "Inre del",
        "Deep Chapter": "Djupt kapitel",
    }
    with patch("app.translator._post_blocks_to_llm", _mock_post(mapping)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    mid = book.toc[0]
    assert mid.title == "Mellannivå"
    inner = mid.children[0]
    assert inner.title == "Inre del"
    assert inner.children[0].title == "Djupt kapitel"


# ── 4. Empty title is skipped ──────────────────────────────────────────────


def test_empty_title_skipped() -> None:
    """An entry with title='' must not appear in the batch payload and the
    other entries must still be translated."""
    toc = [
        TocLeaf("ch1.xhtml", "Chapter One", "ch1"),
        TocLeaf("ch2.xhtml", "", "ch2"),   # empty — must be skipped
        TocLeaf("ch3.xhtml", "Epilogue", "ch3"),
    ]
    book = _make_book_with_toc(toc)

    captured: list[list[dict]] = []

    async def _capture(blocks_payload, system_text, model, caller):
        captured.append(list(blocks_payload))
        return [
            {"id": b["id"], "html": b["html"] + " SV"}
            for b in blocks_payload
        ]

    with patch("app.translator._post_blocks_to_llm", AsyncMock(side_effect=_capture)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    # Only 2 titles should have been sent (the empty one is skipped).
    assert len(captured[0]) == 2, (
        f"expected 2 entries in batch (empty title filtered); got {captured[0]}"
    )
    # Empty title must remain empty.
    assert book.toc[1].title == ""


# ── 5. None title is skipped ──────────────────────────────────────────────


def test_none_title_skipped() -> None:
    """An entry where .title is None must not appear in the batch."""
    link = TocLeaf("ch1.xhtml", "Chapter One", "ch1")
    link_none = TocLeaf("ch2.xhtml", "Placeholder", "ch2")
    link_none.title = None   # Force None after construction

    toc = [link, link_none]
    book = _make_book_with_toc(toc)

    sent_ids: list[int] = []

    async def _capture(blocks_payload, system_text, model, caller):
        sent_ids.extend(b["id"] for b in blocks_payload)
        return [{"id": b["id"], "html": b["html"]} for b in blocks_payload]

    with patch("app.translator._post_blocks_to_llm", AsyncMock(side_effect=_capture)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    # Only the non-None title should have been sent.
    assert len(sent_ids) == 1, f"expected 1 batch entry; got {sent_ids}"


# ── 6. LLM failure — warning logged, originals preserved ──────────────────


def test_llm_exception_preserves_original_titles(caplog) -> None:
    """If _post_blocks_to_llm raises, translate_book_toc must log a
    warning and leave all titles unchanged — body translation output is
    never blocked."""
    toc = [
        TocLeaf("ch1.xhtml", "Chapter One", "ch1"),
        TocLeaf("ch2.xhtml", "Chapter Two", "ch2"),
    ]
    book = _make_book_with_toc(toc)

    async def _raise(*args, **kwargs):
        raise RuntimeError("LLM timed out")

    with patch("app.translator._post_blocks_to_llm", AsyncMock(side_effect=_raise)):
        with caplog.at_level(logging.WARNING, logger="app.translator"):
            _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    assert book.toc[0].title == "Chapter One", "original title was overwritten on failure"
    assert book.toc[1].title == "Chapter Two", "original title was overwritten on failure"
    assert any("TOC translation failed" in r.message for r in caplog.records), (
        "no warning logged on LLM failure"
    )


def test_llm_returns_none_preserves_original_titles(caplog) -> None:
    """If _post_blocks_to_llm returns None (unparseable response), originals
    must be preserved and a warning logged."""
    toc = [TocLeaf("ch1.xhtml", "Chapter One", "ch1")]
    book = _make_book_with_toc(toc)

    with patch(
        "app.translator._post_blocks_to_llm", AsyncMock(return_value=None)
    ):
        with caplog.at_level(logging.WARNING, logger="app.translator"):
            _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    assert book.toc[0].title == "Chapter One"
    assert any("no parseable result" in r.message for r in caplog.records), (
        "no warning logged when result is None"
    )


# ── 6b. Malformed per-entry response — degrade, never crash (part-3 T3) ─────
# _post_blocks_to_llm does not shape-validate the TOC path, so a model can
# return html:number / html:null / a dict missing 'html'. The write-back must
# keep the original title for that entry instead of crashing (which would skip
# epub_safe_write at the caller and lose the whole book export).


def test_numeric_html_does_not_crash() -> None:
    """A numeric title returned as a JSON *number* (the prompt says 'keep
    numbers unchanged') keeps its original title; valid siblings still apply."""
    toc = [
        TocLeaf("ch1.xhtml", "5", "ch1"),
        TocLeaf("ch2.xhtml", "Chapter Two", "ch2"),
    ]
    book = _make_book_with_toc(toc)

    async def _numeric(blocks_payload, system_text, model, caller):
        out = []
        for b in blocks_payload:
            if b["html"] == "5":
                out.append({"id": b["id"], "html": 5})   # number, not "5"
            else:
                out.append({"id": b["id"], "html": "Kapitel två"})
        return out

    with patch("app.translator._post_blocks_to_llm", AsyncMock(side_effect=_numeric)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    assert book.toc[0].title == "5", "numeric entry must keep its original title"
    assert book.toc[1].title == "Kapitel två", "valid sibling entries still applied"


def test_null_and_missing_html_do_not_crash() -> None:
    """html:null and a dict missing 'html' both degrade to keep-original rather
    than raising AttributeError / KeyError out of the write-back."""
    toc = [
        TocLeaf("ch1.xhtml", "Chapter One", "ch1"),
        TocLeaf("ch2.xhtml", "Chapter Two", "ch2"),
    ]
    book = _make_book_with_toc(toc)

    async def _malformed(blocks_payload, system_text, model, caller):
        return [
            {"id": 0, "html": None},   # null html
            {"id": 1},                 # missing html key
        ]

    with patch("app.translator._post_blocks_to_llm", AsyncMock(side_effect=_malformed)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    assert book.toc[0].title == "Chapter One"
    assert book.toc[1].title == "Chapter Two"


# ── 7. Idempotency ────────────────────────────────────────────────────────


def test_two_consecutive_calls_same_result() -> None:
    """Running translate_book_toc twice on fresh book instances (simulating
    a resumed job that re-reads source and rebuilds toc) produces the same
    translated titles on both runs."""
    def _make_toc():
        return [
            TocLeaf("ch1.xhtml", "Chapter One", "ch1"),
            TocLeaf("ch2.xhtml", "Epilogue", "ch2"),
        ]
    mapping = {"Chapter One": "Kapitel ett", "Epilogue": "Epilog"}

    book1 = _make_book_with_toc(_make_toc())
    with patch("app.translator._post_blocks_to_llm", _mock_post(mapping)):
        _run(translate_book_toc(book1, "Swedish", "claude-3-sonnet"))

    book2 = _make_book_with_toc(_make_toc())
    with patch("app.translator._post_blocks_to_llm", _mock_post(mapping)):
        _run(translate_book_toc(book2, "Swedish", "claude-3-sonnet"))

    assert book1.toc[0].title == book2.toc[0].title == "Kapitel ett"
    assert book1.toc[1].title == book2.toc[1].title == "Epilog"


# ── 8. Glossary consistency ───────────────────────────────────────────────


def test_glossary_passed_to_system_prompt() -> None:
    """The glossary dict must be forwarded to _build_toc_system_prompt so
    that term mappings are visible to the model. Verified by asserting the
    suggested_translation appears in the captured system_text."""
    toc = [TocLeaf("ch1.xhtml", "The Contentment Files", "ch1")]
    book = _make_book_with_toc(toc)
    glossary = {
        "terms": [
            {"term": "The Contentment Files", "suggested_translation": "Lyckoakterna"},
        ]
    }

    captured_system: list[str] = []

    async def _capture(blocks_payload, system_text, model, caller):
        captured_system.append(system_text)
        return [{"id": b["id"], "html": "Lyckoakterna"} for b in blocks_payload]

    with patch("app.translator._post_blocks_to_llm", AsyncMock(side_effect=_capture)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet", glossary=glossary))

    assert captured_system, "system prompt was not captured"
    assert "Lyckoakterna" in captured_system[0], (
        f"glossary term not found in system prompt: {captured_system[0][:500]!r}"
    )
    assert book.toc[0].title == "Lyckoakterna"


# ── 9. _collect_toc_items helper unit tests ────────────────────────────────


def test_collect_toc_items_flat() -> None:
    """Flat list of Links — all collected."""
    toc = [
        TocLeaf("a.xhtml", "A", "a"),
        TocLeaf("b.xhtml", "B", "b"),
    ]
    items = _collect_toc_items(toc)
    assert len(items) == 2
    assert [i.title for i in items] == ["A", "B"]


def test_collect_toc_items_skips_empty() -> None:
    """Links with empty string titles are not collected."""
    toc = [
        TocLeaf("a.xhtml", "A", "a"),
        TocLeaf("b.xhtml", "", "b"),
        TocLeaf("c.xhtml", "C", "c"),
    ]
    items = _collect_toc_items(toc)
    assert len(items) == 2
    assert [i.title for i in items] == ["A", "C"]


def test_collect_toc_items_nested_section() -> None:
    """Heading title and child leaves all collected."""
    toc = [
        TocHeading("Part I", children=[
            TocLeaf("ch1.xhtml", "Chapter One", "ch1"),
            TocLeaf("ch2.xhtml", "Chapter Two", "ch2"),
        ])
    ]
    items = _collect_toc_items(toc)
    assert [i.title for i in items] == ["Part I", "Chapter One", "Chapter Two"]


# ── 10. Empty toc — no call made ─────────────────────────────────────────


def test_empty_toc_no_llm_call() -> None:
    """If book.toc is empty, no LLM call should be made."""
    book = _make_book_with_toc([])

    with patch(
        "app.translator._post_blocks_to_llm", AsyncMock()
    ) as mock_post:
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    mock_post.assert_not_called()


# ── 11. Inline-HTML truncation fix (D-097) ────────────────────────────────


def _make_book_with_inline_html_nav(
    nav_href: str, nav_full_title: str, toc_href: str
) -> Book:
    """Return an EpubBook that mimics the ebooklib truncation bug.

    The nav.xhtml contains `<a href="..."><span>Full Title</span></a>` so
    ebooklib reads only the empty direct-text node and sets item.title = "".
    We replicate that by setting the toc Link title to "" while the EpubNav
    item's raw bytes still carry the full title inside <span>.
    """
    book = new_book()
    book.set_identifier("test-inline-html")
    book.set_title("Inline HTML Test")
    book.set_language("en")

    # TOC entry with empty title — replicating ebooklib truncation
    link = TocLeaf(toc_href, "", "ch1")
    book.toc = [link]

    # Minimal XHTML nav with inline-styled title
    nav_content = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"'
        ' xmlns:epub="http://www.idpf.org/2007/ops">'
        "<body>"
        '<nav epub:type="toc">'
        "<ol>"
        f'<li><a href="{nav_href}"><span>{nav_full_title}</span></a></li>'
        "</ol>"
        "</nav>"
        "</body></html>"
    ).encode("utf-8")

    nav_item = new_nav()
    nav_item.set_content(nav_content)
    book.add_item(nav_item)

    return book


def test_inline_html_nav_titles_translated() -> None:
    """Titles ebooklib truncates to '' due to inline HTML must be recovered
    and translated — not left in source language.

    The bug: _fix_toc_titles_from_nav was called inside epub_safe_write,
    AFTER translate_book_toc had already skipped the empty entries. Fix:
    _fix_toc_titles_from_nav now runs at the start of translate_book_toc.
    """
    book = _make_book_with_inline_html_nav(
        nav_href="ch1.xhtml",
        nav_full_title="Chapter One",
        toc_href="ch1.xhtml",
    )
    assert book.toc[0].title == "", "precondition: title must be empty before call"

    mapping = {"Chapter One": "Kapitel ett"}
    with patch("app.translator._post_blocks_to_llm", _mock_post(mapping)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    assert book.toc[0].title == "Kapitel ett", (
        f"expected translated title 'Kapitel ett'; got {book.toc[0].title!r} — "
        "likely _fix_toc_titles_from_nav still runs after translate_book_toc"
    )


def test_inline_html_nav_titles_translated_with_dir_prefix() -> None:
    """Same fix, but nav href has a directory prefix while toc href uses
    just the basename — the basename-fallback lookup must bridge the gap.
    """
    book = _make_book_with_inline_html_nav(
        nav_href="text/ch1.xhtml",   # nav stores dir-prefixed path
        nav_full_title="Chapter One",
        toc_href="text/ch1.xhtml",   # book.toc matches nav
    )
    mapping = {"Chapter One": "Kapitel ett"}
    with patch("app.translator._post_blocks_to_llm", _mock_post(mapping)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    assert book.toc[0].title == "Kapitel ett"


def test_epub2_ncx_only_no_nav_item_is_noop() -> None:
    """EPUB2-only books have no EpubNav item — _fix_toc_titles_from_nav must
    be a no-op and translate_book_toc must still translate normally.
    """
    # No EpubNav added — EPUB2/NCX-only scenario
    book = _make_book_with_toc([
        TocLeaf("ch1.xhtml", "Chapter One", "ch1"),
    ])
    mapping = {"Chapter One": "Kapitel ett"}
    with patch("app.translator._post_blocks_to_llm", _mock_post(mapping)):
        _run(translate_book_toc(book, "Swedish", "claude-3-sonnet"))

    assert book.toc[0].title == "Kapitel ett"
