"""Tests for `<title>` element matching in `_find_paragraphs`.

Verifies that `<head><title>` is included in the block selector so that
chapter document titles are translated alongside body content, while
SVG `<title>` elements (accessibility labels inside figures) are excluded.

Context: browser-based readers (Calibre web, Thorium) and some e-readers
display the XHTML document title in their window title bar or tab. Without
translating `<head><title>`, these readers show the original English title
even after the body text has been fully translated.

The `[ancestor::x:head]` XPath condition is the key guard: SVG `<title>`
elements sit inside `<body>/<figure>/<svg>`, not inside `<head>`, so they
fail the ancestor test and are excluded.
"""

from __future__ import annotations

from lxml import etree

from app.translator import _find_paragraphs

XHTML_NS = "http://www.w3.org/1999/xhtml"


# ── Helpers (same as test_block_selection.py) ──────────────────────────────


def _wrap_xhtml(body_inner: str = "", *, head_inner: str | None = None, with_namespace: bool = True) -> bytes:
    """head_inner=None → use placeholder <title>t</title>; head_inner="" → empty <head>."""
    ns_attr = f' xmlns="{XHTML_NS}"' if with_namespace else ""
    head_content = head_inner if head_inner is not None else "<title>t</title>"
    return (
        f'<?xml version="1.0" encoding="utf-8"?>\n'
        f"<html{ns_attr}>\n"
        f"<head>{head_content}</head>\n"
        f"<body>{body_inner}</body>\n"
        f"</html>\n"
    ).encode("utf-8")


def _local_names(elements) -> list[str]:
    return [etree.QName(e).localname for e in elements]


def _text(elements) -> list[str]:
    return [(e.text or "").strip() for e in elements]


def _find(body_inner: str = "", *, head_inner: str | None = None, with_namespace: bool = True):
    root = etree.fromstring(_wrap_xhtml(body_inner, head_inner=head_inner, with_namespace=with_namespace))
    return _find_paragraphs(root)


# ── 1. Title is matched ────────────────────────────────────────────────────


def test_head_title_is_matched() -> None:
    """The basic case: a chapter with a non-empty `<head><title>` must
    produce one 'title' block in the selector output."""
    blocks = _find(head_inner="<title>Chapter One</title>", body_inner="<p>Body.</p>")
    names = _local_names(blocks)
    assert "title" in names, f"expected 'title' in matched blocks; got {names!r}"


def test_head_title_text_is_accessible() -> None:
    """The matched `<title>` element must carry the original text so that
    `_inner_html` can build the LLM payload and `_set_inner_html` can
    reinsert the translation."""
    blocks = _find(head_inner="<title>Chapter One</title>")
    title_blocks = [b for b in blocks if etree.QName(b).localname == "title"]
    assert len(title_blocks) == 1
    assert title_blocks[0].text == "Chapter One"


# ── 2. No title / empty title → no error ──────────────────────────────────


def test_no_title_element_no_error() -> None:
    """Chapter XHTML where `<head>` has no `<title>` at all must not
    raise and must still return body blocks normally."""
    blocks = _find(head_inner="", body_inner="<p>Body.</p>")
    names = _local_names(blocks)
    assert "title" not in names
    assert "p" in names


def test_empty_title_is_excluded_by_translatable_filter() -> None:
    """An empty `<title></title>` is matched by the selector (the XPath
    does not require text content), but `_has_translatable_text('')` will
    return False, so it must not reach the LLM payload in practice.

    This test verifies the selector match itself — the translatable-text
    gate is tested separately; we just confirm there is no crash and the
    element is found (or not found if the selector opts to exclude it)."""
    from app.translator import _has_translatable_text, _inner_html
    blocks = _find(head_inner="<title></title>", body_inner="<p>Body.</p>")
    title_blocks = [b for b in blocks if etree.QName(b).localname == "title"]
    # If matched, _has_translatable_text must correctly gate it out.
    for b in title_blocks:
        inner = _inner_html(b)
        # Empty title should not be translatable.
        assert not _has_translatable_text(inner), (
            f"empty <title> incorrectly flagged as translatable: {inner!r}"
        )


# ── 3. Title and body elements both matched ────────────────────────────────


def test_title_and_h1_both_matched() -> None:
    """Both `<head><title>` and `<body><h1>` must appear as separate
    blocks. They carry independent text and must be translated independently."""
    blocks = _find(
        head_inner="<title>Chapter One</title>",
        body_inner="<h1>Chapter One</h1><p>First paragraph.</p>",
    )
    names = _local_names(blocks)
    assert "title" in names, f"title missing from {names!r}"
    assert "h1" in names, f"h1 missing from {names!r}"
    assert "p" in names, f"p missing from {names!r}"


def test_title_comes_before_body_in_document_order() -> None:
    """lxml's union XPath returns elements in document order. `<head>`
    precedes `<body>` in the tree, so `<title>` must appear first in
    the returned list (index 0)."""
    blocks = _find(
        head_inner="<title>Chapter One</title>",
        body_inner="<h1>Chapter One</h1><p>Para.</p>",
    )
    assert etree.QName(blocks[0]).localname == "title", (
        f"expected title first in document order; got {_local_names(blocks)!r}"
    )


# ── 4. SVG <title> inside body is NOT matched ─────────────────────────────


def test_svg_title_inside_body_is_excluded() -> None:
    """SVG `<title>` elements serve as accessibility labels for inline
    graphics. They live inside `<body>/<figure>/<svg>`, not inside
    `<head>`, so `ancestor::x:head` must exclude them.

    This guards against accidentally translating an SVG accessibility
    label as if it were a chapter title, which would corrupt the SVG
    structure (SVG titles should remain in the original or use an
    alt-text approach, not be replaced mid-translation)."""
    body_with_svg = (
        '<figure>'
        '<svg xmlns="http://www.w3.org/2000/svg" role="img">'
        '<title>Diagram title</title>'
        '<rect width="100" height="100"/>'
        '</svg>'
        '</figure>'
        '<p>Body text.</p>'
    )
    blocks = _find(head_inner="<title>Chapter Title</title>", body_inner=body_with_svg)
    title_blocks = [b for b in blocks if etree.QName(b).localname == "title"]
    # Exactly one title: the head title. The SVG title must be excluded.
    assert len(title_blocks) == 1, (
        f"expected only head <title>; got {len(title_blocks)} title elements: "
        + str([(b.text, b.getparent().tag if b.getparent() is not None else None) for b in title_blocks])
    )
    assert title_blocks[0].text == "Chapter Title"


# ── 5. No-namespace fallback ───────────────────────────────────────────────


def test_fallback_selector_includes_title() -> None:
    """The no-namespace fallback path (for calibre-style EPUBs without
    `xmlns="http://www.w3.org/1999/xhtml"` on `<html>`) must also match
    `<title[ancestor::head]>`."""
    blocks = _find(
        head_inner="<title>No-NS Chapter</title>",
        body_inner="<p>Body.</p>",
        with_namespace=False,
    )
    names = _local_names(blocks)
    assert "title" in names, (
        f"fallback selector missed <title> in no-namespace document; got {names!r}"
    )


def test_fallback_svg_title_also_excluded() -> None:
    """SVG `<title>` must also be excluded on the no-namespace path."""
    body_with_svg = (
        '<figure>'
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<title>SVG label</title>'
        '</svg>'
        '</figure>'
        '<p>Para.</p>'
    )
    blocks = _find(
        head_inner="<title>Doc Title</title>",
        body_inner=body_with_svg,
        with_namespace=False,
    )
    title_blocks = [b for b in blocks if etree.QName(b).localname == "title"]
    assert len(title_blocks) == 1, (
        f"expected only head <title> in no-namespace doc; got {len(title_blocks)}: "
        + str([b.text for b in title_blocks])
    )
