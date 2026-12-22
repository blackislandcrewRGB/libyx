"""Tests for `_find_paragraphs` block-selector extension.

Verifies the selector tuned in `docs/BLOCK_SELECTION_INVESTIGATION.md`:
matches `<p>` plus headings, list items (innermost only), blockquotes
without nested `<p>`, and figcaptions; avoids double-matching when a
container already holds a `<p>`-descendant.

Bug guarded against: previous selector was `//x:p` only, so a chapter
with `<h1>Introduction</h1>` followed by `<p>...</p>` translated only
the prose, leaving the heading in the source language. Awareness alone
had 116 such headings (34% of its block structure).
"""

from __future__ import annotations

from lxml import etree

from app.translator import _find_paragraphs

XHTML_NS = "http://www.w3.org/1999/xhtml"


# ── Helpers ────────────────────────────────────────────────────────────────


def _wrap_xhtml(body_inner: str, *, with_namespace: bool = True) -> bytes:
    """Wrap a body fragment in a parseable XHTML document.

    `with_namespace=True` produces the canonical EPUB-style document
    (xmlns on <html>); `False` produces an HTML5-style document with no
    namespace, exercising the fallback path in `_find_paragraphs`.
    """
    if with_namespace:
        html_open = f'<html xmlns="{XHTML_NS}">'
    else:
        html_open = "<html>"
    return (
        f'<?xml version="1.0" encoding="utf-8"?>\n'
        f"{html_open}\n"
        f"<head></head>\n"
        f"<body>{body_inner}</body>\n"
        f"</html>\n"
    ).encode("utf-8")


def _local_names(elements) -> list[str]:
    return [etree.QName(e).localname for e in elements]


def _find(body_inner: str, *, with_namespace: bool = True):
    root = etree.fromstring(_wrap_xhtml(body_inner, with_namespace=with_namespace))
    return _find_paragraphs(root)


# ── 1. Each new category is matched ────────────────────────────────────────


def test_matches_paragraph_baseline() -> None:
    """The unchanged base case — a <p> still matches. Guards against a
    refactor accidentally narrowing the selector."""
    blocks = _find("<p>Hello.</p>")
    assert _local_names(blocks) == ["p"]


def test_matches_headings_h1_through_h6() -> None:
    """315 such elements in the sample library; this is the dominant
    category P0#2 was missing. h4–h6 are 0 in sample but cheap to
    include and the spec allows them."""
    body = "".join(f"<h{n}>Heading {n}</h{n}>" for n in range(1, 7))
    blocks = _find(body)
    assert _local_names(blocks) == ["h1", "h2", "h3", "h4", "h5", "h6"]


def test_matches_li_without_p_or_li() -> None:
    """Bare <li> with direct text — the Contentment Papers Yes/No-questionnaire
    pattern. 45 such items in the sample."""
    blocks = _find(
        '<ol><li>First item.</li><li>Second item.</li></ol>'
    )
    assert _local_names(blocks) == ["li", "li"]


def test_matches_blockquote_without_p() -> None:
    """Bare <blockquote> with direct text — Calibre-TOC-style or
    minimalistic quote markup."""
    blocks = _find('<blockquote>Quoted phrase.</blockquote>')
    assert _local_names(blocks) == ["blockquote"]


def test_matches_aside_without_p() -> None:
    """Bare <aside> footnote with direct text (no wrapping <p>)."""
    blocks = _find('<aside>Footnote text.</aside>')
    assert _local_names(blocks) == ["aside"]


def test_aside_with_p_descendant_skips_aside_takes_p_only() -> None:
    """When <aside> wraps a <p>, the <p> matches and the aside is skipped
    — same double-match avoidance as blockquote and li."""
    blocks = _find('<aside><p>Footnote text.</p></aside>')
    assert _local_names(blocks) == ["p"]


def test_matches_figcaption() -> None:
    """Edge category — only 2 in sample but trivial to support and
    spec-compliant."""
    blocks = _find(
        '<figure><img src="x.jpg" alt="x"/><figcaption>Caption.</figcaption></figure>'
    )
    assert _local_names(blocks) == ["figcaption"]


# ── 2. Double-match avoidance ──────────────────────────────────────────────


def test_li_with_p_descendant_skips_li_takes_p_only() -> None:
    """When `<li>` wraps a `<p>`, the selector must skip the `<li>` and
    return the inner `<p>`. Without this, the same text would be sent to
    the LLM twice (once as `<p>` payload, once as `<li>`-inner-html)
    and the second translation would overwrite the first.

    9 cases of this pattern in chapter-body of Contentment Papers; 60 in
    Contagion. See investigation report's dubbelmatch-analys.
    """
    blocks = _find('<ul><li><p>Inner paragraph.</p></li></ul>')
    assert _local_names(blocks) == ["p"], (
        f"expected only the inner <p> to match; got {_local_names(blocks)!r}"
    )


def test_blockquote_with_p_descendant_skips_blockquote_takes_p_only() -> None:
    """Same shape as the <li> case: <blockquote><p>...</p></blockquote>
    → only the <p> matches, not the wrapper."""
    blocks = _find('<blockquote><p>Quoted prose.</p></blockquote>')
    assert _local_names(blocks) == ["p"]


def test_nested_li_takes_innermost_only() -> None:
    """For nested lists, the outer <li> never matches as a whole. It has
    a <li> descendant and is therefore filtered by the `not(.//x:li)`
    clause; this prevents translating the outer-text PLUS the inner-text
    as a single block (which would also include the inner <li>'s full
    markup as inline-HTML — a parse failure waiting to happen).

    The outer item's OWN text is not lost any more: since D-563 the
    stranded-run wrapper gives it an inline span of its own, which the
    selector's `span[@data-libyx-run]` arm matches — so the run comes
    first, then the inner item, and the outer <li> still never appears.
    """
    blocks = _find(
        '<ul><li>Outer text<ul><li>Inner item.</li></ul></li></ul>'
    )
    assert _local_names(blocks) == ["span", "li"]
    assert (blocks[0].text or "") == "Outer text"
    assert "Inner item" in (blocks[1].text or "")


# ── 3. Realistic chapter-mix patterns from sample ──────────────────────────


def test_awareness_pattern_5_h1_plus_10_p() -> None:
    """Awareness-style chapter: many short headings interleaved with
    short paragraphs (transcribed lectures). Pre-fix this would have
    found 10 blocks; post-fix finds 15.
    """
    body = ""
    for i in range(5):
        body += f"<h1>Section {i}</h1>"
        body += f"<p>First p {i}.</p><p>Second p {i}.</p>"
    blocks = _find(body)
    names = _local_names(blocks)
    assert names.count("h1") == 5
    assert names.count("p") == 10
    assert len(blocks) == 15


def test_happiness_files_pattern_questionnaire_plus_prose() -> None:
    """Happiness-Files-style fackbok-chapter: a questionnaire (5 <li>
    direct-text items) interleaved with 3 prose paragraphs. Result must
    be 8 blocks total — no <ol>/<ul> double-matches, no <li>+<p>
    duplication.
    """
    body = (
        "<p>Para before.</p>"
        '<ol class="ol">'
        '<li class="NL" value="1">First Q.</li>'
        '<li class="NL">Second Q.</li>'
        '<li class="NL">Third Q.</li>'
        '<li class="NL">Fourth Q.</li>'
        '<li class="NLLL">Fifth Q.</li>'
        "</ol>"
        "<p>Para mid.</p>"
        "<p>Para after.</p>"
    )
    blocks = _find(body)
    names = _local_names(blocks)
    assert names.count("p") == 3
    assert names.count("li") == 5
    assert len(blocks) == 8, (
        f"expected 8 blocks (3 p + 5 li); got {len(blocks)}: {names!r}"
    )


def test_galactic_pot_healer_short_numeric_heading() -> None:
    """`<h1>1</h1>` — Galactic-Pot-Healer-style chapter marker. The
    selector must match it; the system-prompt update tells the model
    to translate even single-character blocks instead of skipping or
    padding them. Translation behaviour itself is not tested here —
    just that the block reaches the payload.
    """
    blocks = _find('<h1>1</h1><p>It was a Tuesday.</p>')
    assert _local_names(blocks) == ["h1", "p"]
    assert blocks[0].text == "1"


# ── 4. Fallback path — no XHTML namespace ──────────────────────────────────


def test_fallback_selector_when_no_xhtml_namespace() -> None:
    """Documents that lack `xmlns="http://www.w3.org/1999/xhtml"` on
    <html> need the no-namespace fallback. Older calibre output and
    some hand-rolled EPUBs ship body content as plain HTML5; the x:
    prefix XPath returns nothing on those, so we re-run without a
    namespace prefix.
    """
    body = (
        "<h1>No namespace.</h1>"
        "<p>Body text.</p>"
        "<ol><li>Item.</li></ol>"
        "<blockquote>Quote.</blockquote>"
        "<aside>Footnote.</aside>"
        '<figure><img src="x"/><figcaption>Cap.</figcaption></figure>'
    )
    blocks = _find(body, with_namespace=False)
    names = _local_names(blocks)
    assert names == ["h1", "p", "li", "blockquote", "aside", "figcaption"], (
        f"fallback selector missed elements; got {names!r}"
    )


def test_namespaced_path_takes_precedence_over_fallback() -> None:
    """A doc with the namespace declared must be matched via the x:
    XPath, not via the fallback. We verify by giving namespace-bearing
    document the full set of elements and confirming we get all of
    them — the fallback would also find them but the order of attempts
    matters: ns-first preserves correct nsmap on returned elements,
    which downstream code (`_build_wrap_str`) reads to keep epub:type
    etc. attributes intact.
    """
    body = "<p>p</p><h2>h</h2><li>l</li>"
    blocks = _find(body, with_namespace=True)
    # Each returned element should have the XHTML namespace in its tag.
    assert all(elem.tag.startswith(f"{{{XHTML_NS}}}") for elem in blocks), (
        "namespaced selector returned elements lacking xmlns context"
    )


# ── 5. Document-order preservation ─────────────────────────────────────────


def test_blocks_returned_in_document_order() -> None:
    """LLM payload uses the list-index as block_id and the rebuild
    pipeline relies on iteration order matching reading order. lxml
    union XPath is documented to return document-order — this test is
    a guard against a future regression that switches to one of the
    less-ordered XPath flavours.
    """
    body = (
        "<h1>One</h1>"
        "<p>Two</p>"
        "<h2>Three</h2>"
        "<p>Four</p>"
        '<ul><li>Five</li></ul>'
        "<blockquote>Six</blockquote>"
        "<p>Seven</p>"
    )
    blocks = _find(body)
    texts = ["".join(b.itertext()).strip() for b in blocks]
    assert texts == ["One", "Two", "Three", "Four", "Five", "Six", "Seven"]


# ── 6. Translatable-text filtering still works for new shapes ──────────────


def test_short_li_text_passes_translatable_filter() -> None:
    """`_has_translatable_text` is the gate before sending a block to
    the LLM. Single-word and single-number list items must pass this
    filter — the regex `<[^>]+>` strip would only block them if they
    were structural-only (img/br). Empirical from sample: all 45 li-no-p
    were textbearing; this test pins that contract.
    """
    from app.translator import _has_translatable_text, _inner_html
    blocks = _find('<ol><li>Yes</li><li>No</li><li>1</li></ol>')
    assert len(blocks) == 3
    for b in blocks:
        assert _has_translatable_text(_inner_html(b)), (
            f"short list item filtered out unexpectedly: {_inner_html(b)!r}"
        )


def test_short_heading_text_passes_translatable_filter() -> None:
    """`<h1>1</h1>` — must reach the LLM, otherwise Galactic-Pot-Healer
    keeps every chapter marker in source language."""
    from app.translator import _has_translatable_text, _inner_html
    blocks = _find('<h1>1</h1><h2>Introduction</h2>')
    assert len(blocks) == 2
    for b in blocks:
        assert _has_translatable_text(_inner_html(b))


# ── 7. <td> table cell extraction ─────────────────────────────────────────


def test_bare_td_is_extracted() -> None:
    """A <td> with direct text is a translatable block (D-095).
    Pattern confirmed on 42 books: questionnaires, dialogue cells,
    philosophical scenarios — all prose-bearing cells that had no <p>."""
    blocks = _find(
        '<table><tr>'
        '<td>I tend to notice small changes in the harbour.</td>'
        '<td>Other people\'s boats delay me.</td>'
        '</tr></table>'
    )
    assert _local_names(blocks) == ["td", "td"]


def test_td_with_p_descendant_skips_td_takes_p_only() -> None:
    """When a <td> wraps a <p>, the selector must skip the <td> and
    return the inner <p>. Without this, the same text is sent twice —
    once as the <td> payload and once as the <p> payload — and the
    second translation overwrites the first.

    Mirrors the existing not(.//x:p) guard on <li> and <blockquote>."""
    blocks = _find(
        '<table><tr>'
        '<td><p>Prose inside a paragraph cell.</p></td>'
        '</tr></table>'
    )
    assert _local_names(blocks) == ["p"], (
        f"expected only inner <p>, got {_local_names(blocks)!r}"
    )


def test_td_mixed_with_p_cells_and_bare_cells() -> None:
    """A table where some cells wrap <p> (covered by their <p>) and
    others are bare: only bare <td>s and the inner <p>s appear."""
    blocks = _find(
        '<table>'
        '<tr>'
        '<td>Bare cell prose.</td>'
        '<td><p>Cell with paragraph.</p></td>'
        '</tr>'
        '</table>'
    )
    names = _local_names(blocks)
    assert "td" in names, "bare <td> must be extracted"
    assert "p" in names, "inner <p> from wrapped cell must be extracted"
    # The <td> that wraps the <p> must NOT appear
    assert names.count("td") == 1, (
        f"only the bare <td> should appear, not the <p>-wrapped one; "
        f"got {names!r}"
    )


def test_td_fallback_selector_no_namespace() -> None:
    """The no-namespace fallback path also extracts bare <td>."""
    blocks = _find(
        '<table><tr><td>Cell prose without namespace.</td></tr></table>',
        with_namespace=False,
    )
    assert _local_names(blocks) == ["td"]


# ── Leaf <div> body text (publisher-EPUB fix) ──────────────────────────────
# Some EPUBs (e.g. Penguin .oeb: The Killer Next Door) put ALL body prose in
# <div class="…"> with no <p>. The batch translator already treats these as
# blocks; adding leaf-<div> here makes realtime translate + polish consistent
# so polish stops silently no-op'ing on such books.


def test_bare_div_is_extracted() -> None:
    """A leaf <div> carrying direct text is a translatable block."""
    blocks = _find('<div class="cst">The evolution of murder.</div>')
    assert _local_names(blocks) == ["div"]


def test_div_with_block_descendant_skips_div_takes_inner_only() -> None:
    """A container <div> that wraps a <p> must NOT match — only the inner <p>
    does. This strict-leaf rule is what makes <div> safe to add: no container
    is ever double-counted alongside its own children."""
    blocks = _find('<div class="ct"><p>Prose inside a wrapper div.</p></div>')
    assert _local_names(blocks) == ["p"], (
        f"expected only inner <p>, got {_local_names(blocks)!r}"
    )


def test_nested_divs_take_innermost_only() -> None:
    """An outer container div holding two leaf text-divs yields only the two
    leaves — the outer is skipped (has div descendants), so its text isn't
    counted twice."""
    blocks = _find(
        '<div class="chapter">'
        '<div class="ct">Chapter Two</div>'
        '<div class="body">Some body prose here.</div>'
        '</div>'
    )
    assert _local_names(blocks) == ["div", "div"]


def test_publisher_div_body_pattern() -> None:
    """The real-world failure mode: a heading div + several body divs, no <p>
    anywhere. All leaf divs (and the h1) are reachable — the whole body, not
    just the heading."""
    body = (
        '<h1>Chapter One</h1>'
        + "".join(f'<div class="para">Paragraph {i} of the body.</div>'
                  for i in range(5))
    )
    blocks = _find(body)
    assert _local_names(blocks) == ["h1"] + ["div"] * 5


def test_bare_div_fallback_selector_no_namespace() -> None:
    """The no-namespace fallback path also extracts leaf <div>."""
    blocks = _find('<div>Body prose without namespace.</div>',
                   with_namespace=False)
    assert _local_names(blocks) == ["div"]


def test_bare_th_is_extracted() -> None:
    """<th> header cells that carry prose are blocks too (mirrors <td>)."""
    blocks = _find('<table><tr><th>Header prose in a cell.</th></tr></table>')
    assert _local_names(blocks) == ["th"]
